/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * All rights reserved.
 *
 * Licensed under the MIT License (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * https://opensource.org/license/mit
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <faiss/npu/impl/IVFBase.h>

#include <algorithm>
#include <cstdint>

#include <faiss/IndexFlat.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/invlists/InvertedLists.h>
#include <faiss/npu/impl/IndexUtils.h>
#include <faiss/npu/utils/DeviceUtils.h>

namespace faiss {
namespace npu {

// Construct the IVF base index: initializes inverted list storage and aicpu
// stream.
IVFBase::IVFBase(
        NpuResources* resources,
        int dim,
        idx_t nlist,
        faiss::MetricType metric,
        float metricArg,
        bool interleavedLayout,
        bool useResidual,
        IndicesOptions indicesOptions,
        MemorySpace space)
        : resources_(resources),
          metric_(metric),
          metricArg_(metricArg),
          dim_(dim),
          numLists_(nlist),
          useResidual_(useResidual),
          interleavedLayout_(interleavedLayout),
          indicesOptions_(indicesOptions),
          space_(space),
          device_(getCurrentDevice()),
          deviceListDataPointers_(
                  resources,
                  AllocInfo(
                          AllocType::IVFLists,
                          getCurrentDevice(),
                          space,
                          resources->getDefaultStreamCurrentDevice())),
          deviceListIndexPointers_(
                  resources,
                  AllocInfo(
                          AllocType::IVFLists,
                          getCurrentDevice(),
                          space,
                          resources->getDefaultStreamCurrentDevice())),
          deviceListLengths_(
                  resources,
                  AllocInfo(
                          AllocType::IVFLists,
                          getCurrentDevice(),
                          space,
                          resources->getDefaultStreamCurrentDevice())),
          centroidsSqrSum_(
                  resources,
                  AllocInfo(
                          AllocType::TemporaryMemoryBuffer,
                          getCurrentDevice(),
                          space,
                          resources->getDefaultStreamCurrentDevice())),
          maxListLength_(0),
          streamAicpu_(nullptr),
          streamAicpuInitialized_(false) {
    initStreamAicpu_();
    reset();
}

// Destructor: destroy the aicpu stream if it was created.
IVFBase::~IVFBase() {
    if (streamAicpuInitialized_) {
        DeviceScope scope(device_);
        auto ret = aclrtDestroyStream(streamAicpu_);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT(
                    "aclrtDestroyStream failed in IVFBase::~IVFBase. ERROR: %d\n",
                    ret);
        }
        streamAicpu_ = nullptr;
        streamAicpuInitialized_ = false;
    }
}

// Initialize the separate aicpu stream (used for topk operators).
bool IVFBase::initStreamAicpu_() {
    if (streamAicpuInitialized_) {
        return true;
    }
    DeviceScope scope(device_);
    ACL_VERIFY(aclrtCreateStream(&streamAicpu_));
    streamAicpuInitialized_ = true;
    return true;
}

// Reset: clear all inverted lists, indices, and device-side info.
void IVFBase::reset() {
    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();

    listVecNum_.clear();
    listVecNum_.resize(numLists_, 0);

    deviceListIndices_.clear();
    deviceListIndices_.resize(numLists_);
    deviceListIndexSlabs_.clear();
    deviceListIndexPointersHost_.clear();
    deviceListIndexPointersHost_.resize(numLists_, nullptr);

    deviceListDataPointers_.clear();
    deviceListIndexPointers_.clear();
    deviceListLengths_.clear();
    listOffsetToUserIndex_.clear();

    deviceListDataPointers_.resize(numLists_, stream);
    deviceListDataPointers_.setAll(nullptr, stream);

    deviceListIndexPointers_.resize(numLists_, stream);
    deviceListIndexPointers_.setAll(nullptr, stream);

    deviceListLengths_.resize(numLists_, stream);
    deviceListLengths_.setAll(0, stream);

    maxListLength_ = 0;
}

DeviceVector<idx_t>& IVFBase::getOrCreateDeviceListIndices_(
        idx_t listId,
        aclrtStream stream) {
    FAISS_ASSERT(listId >= 0 && listId < numLists_);
    auto& list = deviceListIndices_[listId];
    if (!list) {
        list = std::make_unique<DeviceVector<idx_t>>(
                resources_,
                AllocInfo(
                        AllocType::IVFLists,
                        getCurrentDevice(),
                        space_,
                        stream));
    }
    return *list;
}

idx_t* IVFBase::getDeviceListIndicesData_(idx_t listId) const {
    if (listId >= 0 &&
        static_cast<size_t>(listId) < deviceListIndexPointersHost_.size() &&
        deviceListIndexPointersHost_[listId] != nullptr) {
        return deviceListIndexPointersHost_[listId];
    }
    if (listId >= 0 &&
        static_cast<size_t>(listId) < deviceListIndices_.size() &&
        deviceListIndices_[listId]) {
        return deviceListIndices_[listId]->data();
    }
    return nullptr;
}

// Pre-allocate index storage for the expected number of vectors.
void IVFBase::reserveMemory(idx_t numVecs) {
    auto stream = resources_->getDefaultStreamCurrentDevice();

    auto vecsPerList = numVecs / numLists_;
    if (vecsPerList < 1) {
        return;
    }

    for (idx_t listId = 0; listId < numLists_; ++listId) {
        auto& list = getOrCreateDeviceListIndices_(listId, stream);
        if (list.capacity() < static_cast<size_t>(vecsPerList)) {
            list.reserve(static_cast<size_t>(vecsPerList), stream);
        }
    }

    refreshBaseSpans_();
    updateDeviceListInfo_(stream);
}

// Reclaim unused device memory from all inverted lists.
size_t IVFBase::reclaimMemory() {
    auto stream = resources_->getDefaultStreamCurrentDevice();

    size_t totalReclaimed = reclaimListDataMemory_(stream);

    for (auto& list : deviceListIndices_) {
        if (list) {
            totalReclaimed += list->reclaim(true, stream);
        }
    }

    refreshBaseSpans_();
    updateDeviceListInfo_(stream);

    return totalReclaimed;
}

idx_t IVFBase::getDim() const {
    return dim_;
}

idx_t IVFBase::getNumLists() const {
    return numLists_;
}

// Return the number of vectors in a given list.
idx_t IVFBase::getListLength(idx_t listId) const {
    FAISS_THROW_IF_NOT_FMT(
            listId < numLists_,
            "IVF list %ld is out of bounds (%ld lists total)",
            listId,
            numLists_);
    return listVecNum_[listId];
}

// Copy vector IDs from a given list to host and return them.
std::vector<idx_t> IVFBase::getListIndices(idx_t listId) const {
    FAISS_THROW_IF_NOT_FMT(
            listId < numLists_,
            "IVF list %ld is out of bounds (%ld lists total)",
            listId,
            numLists_);

    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();

    size_t listSize = listVecNum_[listId];
    if (listSize == 0) {
        return {};
    }

    idx_t* idsDev = getDeviceListIndicesData_(listId);
    FAISS_ASSERT(idsDev != nullptr);

    std::vector<idx_t> out(listSize);
    ACL_VERIFY(aclrtMemcpyChunked(
            out.data(),
            out.size() * sizeof(idx_t),
            idsDev,
            out.size() * sizeof(idx_t),
            ACL_MEMCPY_DEVICE_TO_HOST));
    return out;
}

// Copy PQ code data (or raw vector data) from a given list to host.
std::vector<uint8_t> IVFBase::getListVectorData(idx_t listId, bool npuFormat)
        const {
    FAISS_THROW_IF_NOT_FMT(
            listId < numLists_,
            "IVF list %ld is out of bounds (%ld lists total)",
            listId,
            numLists_);

    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();

    size_t totalVecsInList = listVecNum_[listId];
    if (totalVecsInList == 0) {
        return {};
    }

    size_t codeSizePerVector = getCodeSize_();
    size_t totalBytes = totalVecsInList * codeSizePerVector;
    std::vector<uint8_t> reshaped(totalBytes);

    const size_t copied =
            copyListDataTo_(listId, reshaped.data(), totalBytes, stream);
    FAISS_THROW_IF_NOT_FMT(
            copied == totalBytes,
            "IVF list %ld: copied %zu bytes, expected %zu",
            listId,
            copied,
            totalBytes);

    return reshaped;
}

// Copy inverted list data from a CPU InvertedLists into device storage.
void IVFBase::copyInvertedListsFrom(const InvertedLists* ivf) {
    idx_t nlist = ivf ? ivf->nlist : 0;
    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();

    for (idx_t i = 0; i < nlist; ++i) {
        auto listSize = ivf->list_size(i);
        if (listSize == 0) {
            continue;
        }

        auto ids = ivf->get_ids(i);

        copyListCodesFrom_(ivf, i, stream);

        auto& listIndices = getOrCreateDeviceListIndices_(i, stream);
        listIndices.reserve(listSize, stream);
        listIndices.resize(listSize, stream);
        deviceListIndexPointersHost_[i] = listIndices.data();
        ACL_VERIFY(aclrtMemcpyChunked(
                deviceListIndexPointersHost_[i],
                listSize * sizeof(idx_t),
                ids,
                listSize * sizeof(idx_t),
                ACL_MEMCPY_HOST_TO_DEVICE));

        listVecNum_[i] = listSize;
        maxListLength_ = std::max(static_cast<idx_t>(listSize), maxListLength_);
    }

    refreshBaseSpans_();
    updateDeviceListInfo_(stream);
}

void IVFBase::refreshBaseSpans_() {}

// Copy inverted list data from device storage to a CPU InvertedLists.
void IVFBase::copyInvertedListsTo(InvertedLists* ivf) {
    for (idx_t i = 0; i < numLists_; ++i) {
        auto listIndices = getListIndices(i);
        auto listData = getListVectorData(i, false);

        ivf->add_entries(
                i, listIndices.size(), listIndices.data(), listData.data());
    }
}

// Synchronize the coarse quantizer centroids to device storage.
void IVFBase::updateQuantizer(Index* quantizer) {
    FAISS_THROW_IF_NOT(quantizer->is_trained);
    FAISS_THROW_IF_NOT(quantizer->d == getDim());
    FAISS_THROW_IF_NOT(quantizer->ntotal == getNumLists());

    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();

    auto vecs = std::vector<float>(getNumLists() * getDim());
    quantizer->reconstruct_n(0, quantizer->ntotal, vecs.data());
    ivfCentroidsHost_ = vecs;

    ivfCentroids_ = DeviceTensor<float, 2, true>(
            resources_,
            makeDevAlloc(AllocType::IVFLists, stream),
            {getNumLists(), getDim()});
    ACL_VERIFY(aclrtMemcpy(
            ivfCentroids_.data(),
            getNumLists() * getDim() * sizeof(float),
            vecs.data(),
            getNumLists() * getDim() * sizeof(float),
            ACL_MEMCPY_HOST_TO_DEVICE));

    centroidsSqrSumHost_.assign(getNumLists(), 0.0f);
    for (idx_t i = 0; i < getNumLists(); i++) {
        float sum = 0.0f;
        for (int j = 0; j < dim_; j++) {
            float val = vecs[i * dim_ + j];
            sum += val * val;
        }
        centroidsSqrSumHost_[i] = sum;
    }

    centroidsSqrSum_.resize(getNumLists(), stream);
    ACL_VERIFY(aclrtMemcpy(
            centroidsSqrSum_.data(),
            getNumLists() * sizeof(float),
            centroidsSqrSumHost_.data(),
            getNumLists() * sizeof(float),
            ACL_MEMCPY_HOST_TO_DEVICE));

    ACL_VERIFY(aclrtSynchronizeStream(stream));
}

// Set IVF centroids from a host pointer and compute squared norms.
void IVFBase::setIVFCentroids(const float* centroids, idx_t nlist) {
    FAISS_ASSERT(nlist == numLists_);

    if (!centroids) {
        return;
    }

    ivfCentroidsHost_.assign(
            centroids, centroids + static_cast<size_t>(nlist) * dim_);

    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();

    ivfCentroids_ = DeviceTensor<float, 2, true>(
            resources_,
            makeDevAlloc(AllocType::IVFLists, stream),
            {nlist, dim_});
    ACL_VERIFY(aclrtMemcpy(
            ivfCentroids_.data(),
            nlist * dim_ * sizeof(float),
            centroids,
            nlist * dim_ * sizeof(float),
            ACL_MEMCPY_HOST_TO_DEVICE));

    centroidsSqrSumHost_.assign(nlist, 0.0f);
    for (idx_t i = 0; i < nlist; i++) {
        float sum = 0.0f;
        for (int j = 0; j < dim_; j++) {
            float val = centroids[i * dim_ + j];
            sum += val * val;
        }
        centroidsSqrSumHost_[i] = sum;
    }

    centroidsSqrSum_.resize(nlist, stream);
    ACL_VERIFY(aclrtMemcpy(
            centroidsSqrSum_.data(),
            getNumLists() * sizeof(float),
            centroidsSqrSumHost_.data(),
            getNumLists() * sizeof(float),
            ACL_MEMCPY_HOST_TO_DEVICE));

    ACL_VERIFY(aclrtSynchronizeStream(stream));
}

// Sync the device-side list info for all lists.
void IVFBase::updateDeviceListInfo_(aclrtStream stream) {
    std::vector<idx_t> hostListLengths(numLists_);
    std::vector<void*> hostDataPointers(numLists_);
    std::vector<void*> hostIndexPointers(numLists_);
    for (idx_t i = 0; i < numLists_; ++i) {
        hostListLengths[i] = listVecNum_[i];
        hostIndexPointers[i] = getDeviceListIndicesData_(i);
        hostDataPointers[i] = getListDataPointer_(i);
    }

    const size_t lengthBytes = static_cast<size_t>(numLists_) * sizeof(idx_t);
    const size_t pointerBytes = static_cast<size_t>(numLists_) * sizeof(void*);
    ACL_VERIFY(aclrtMemcpy(
            deviceListLengths_.data(),
            lengthBytes,
            hostListLengths.data(),
            lengthBytes,
            ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_VERIFY(aclrtMemcpy(
            deviceListDataPointers_.data(),
            pointerBytes,
            hostDataPointers.data(),
            pointerBytes,
            ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_VERIFY(aclrtMemcpy(
            deviceListIndexPointers_.data(),
            pointerBytes,
            hostIndexPointers.data(),
            pointerBytes,
            ACL_MEMCPY_HOST_TO_DEVICE));
}

// Sync the device-side list info for a subset of lists (incremental update).
void IVFBase::updateDeviceListInfo_(
        const std::vector<idx_t>& listIds,
        aclrtStream stream) {
    idx_t listSize = listIds.size();

    if (listSize > 1024) {
        updateDeviceListInfo_(stream);
        return;
    }

    std::vector<idx_t> hostNewListLength(listSize);
    std::vector<void*> hostNewDataPointers(listSize);
    std::vector<void*> hostNewIndexPointers(listSize);

    for (idx_t i = 0; i < listSize; ++i) {
        auto listId = listIds[i];

        hostNewListLength[i] = listVecNum_[listId];
        hostNewIndexPointers[i] = getDeviceListIndicesData_(listId);

        hostNewDataPointers[i] = getListDataPointer_(listId);
    }

    for (idx_t i = 0; i < listSize; ++i) {
        auto listId = listIds[i];
        deviceListLengths_.setAt(listId, hostNewListLength[i], stream);
        deviceListDataPointers_.setAt(listId, hostNewDataPointers[i], stream);
        deviceListIndexPointers_.setAt(listId, hostNewIndexPointers[i], stream);
    }
}

// Run the coarse quantizer search on CPU: computes distances and residuals.
void IVFBase::searchCoarseQuantizer_(
        Index* coarseQuantizer,
        int nprobe,
        Tensor<float, 2, true>& vecs,
        Tensor<float, 2, true>& distances,
        Tensor<idx_t, 2, true>& indices,
        Tensor<float, 3, true>* residuals,
        Tensor<float, 3, true>* centroids) {
    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();

    // Copy query vectors to host.
    std::vector<float> cpuVecs(vecs.numElements());
    ACL_VERIFY(aclrtMemcpy(
            cpuVecs.data(),
            cpuVecs.size() * sizeof(float),
            vecs.data(),
            cpuVecs.size() * sizeof(float),
            ACL_MEMCPY_DEVICE_TO_HOST));
    ACL_VERIFY(aclrtSynchronizeStream(stream));

    // Run CPU coarse quantizer search.
    std::vector<float> cpuDistances(vecs.getSize(0) * nprobe);
    std::vector<idx_t> cpuIndices(vecs.getSize(0) * nprobe);

    coarseQuantizer->search(
            vecs.getSize(0),
            cpuVecs.data(),
            nprobe,
            cpuDistances.data(),
            cpuIndices.data());

    // Copy distances back to device.
    ACL_VERIFY(aclrtMemcpy(
            distances.data(),
            cpuDistances.size() * sizeof(float),
            cpuDistances.data(),
            cpuDistances.size() * sizeof(float),
            ACL_MEMCPY_HOST_TO_DEVICE));

    // Compute and copy residuals if requested.
    if (residuals) {
        std::vector<float> cpuResiduals(vecs.getSize(0) * nprobe * dim_);

        coarseQuantizer->compute_residual_n(
                vecs.getSize(0) * nprobe,
                cpuVecs.data(),
                cpuResiduals.data(),
                cpuIndices.data());

        ACL_VERIFY(aclrtMemcpy(
                residuals->data(),
                cpuResiduals.size() * sizeof(float),
                cpuResiduals.data(),
                cpuResiduals.size() * sizeof(float),
                ACL_MEMCPY_HOST_TO_DEVICE));
    }

    // Copy centroids if requested.
    if (centroids) {
        std::vector<float> cpuCentroids(vecs.getSize(0) * nprobe * dim_);

        coarseQuantizer->reconstruct_batch(
                vecs.getSize(0) * nprobe,
                cpuIndices.data(),
                cpuCentroids.data());

        ACL_VERIFY(aclrtMemcpy(
                centroids->data(),
                cpuCentroids.size() * sizeof(float),
                cpuCentroids.data(),
                cpuCentroids.size() * sizeof(float),
                ACL_MEMCPY_HOST_TO_DEVICE));
    }

    // Copy indices back to device.
    ACL_VERIFY(aclrtMemcpy(
            indices.data(),
            cpuIndices.size() * sizeof(idx_t),
            cpuIndices.data(),
            cpuIndices.size() * sizeof(idx_t),
            ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_VERIFY(aclrtSynchronizeStream(stream));
}

} // namespace npu
} // namespace faiss
