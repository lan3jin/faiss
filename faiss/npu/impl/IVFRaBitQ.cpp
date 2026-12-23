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

#include <faiss/npu/impl/IVFRaBitQ.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <unordered_set>

#include <faiss/impl/FaissAssert.h>
#include <faiss/npu/NpuResources.h>
#include <faiss/npu/utils/CopyUtils.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/GemmUtils.h>

namespace faiss {
namespace npu {

IVFRaBitQ::IVFRaBitQ(
        NpuResources* resources,
        int dim,
        idx_t nlist,
        faiss::MetricType metric,
        float metricArg,
        IndicesOptions indicesOptions,
        MemorySpace space)
        : IVFBase(resources,
                  dim,
                  nlist,
                  metric,
                  metricArg,
                  /*interleavedLayout=*/false,
                  /*useResidual=*/true,
                  indicesOptions,
                  space) {
    hostLists_.resize(static_cast<size_t>(nlist));
    idsDev_.resize(static_cast<size_t>(nlist));
    listCodeOffsets_.assign(static_cast<size_t>(nlist), 0);
    listFactorOffsets_.assign(static_cast<size_t>(nlist), 0);
    listIdsPtrs_.assign(static_cast<size_t>(nlist), 0);
    orthogonalMatrix_.assign(static_cast<size_t>(dim) * dim, 0.0f);
    for (int i = 0; i < dim; ++i) {
        orthogonalMatrix_[static_cast<size_t>(i) * dim + i] = 1.0f;
    }
}

AllocInfo IVFRaBitQ::listAlloc_() const {
    return AllocInfo(
            AllocType::IVFLists,
            getCurrentDevice(),
            space_,
            resources_->getDefaultStreamCurrentDevice());
}

void IVFRaBitQ::markDeviceListsDirty_() {
    deviceListsDirty_ = true;
    deviceListsReady_ = false;
}

void IVFRaBitQ::reset() {
    IVFBase::reset();
    for (auto& list : hostLists_) {
        list.codes.clear();
        list.l2.clear();
        list.l1.clear();
        list.ids.clear();
    }
    for (auto& ids : idsDev_) {
        ids.reset();
    }
    codesDev_.reset();
    l2Dev_.reset();
    l1Dev_.reset();
    dummyIdsDev_.reset();
    lutBDev_.reset();
    centroidLutDev_.reset();
    lutBReady_ = false;
    centroidLutReady_ = false;
    centroidLutDirty_ = true;
    markDeviceListsDirty_();
}

void IVFRaBitQ::copyInvertedListsFrom(const InvertedLists* ivf) {
    (void)ivf;
    FAISS_THROW_MSG(
            "IVFRaBitQ stores codes outside IVFBase; "
            "copyInvertedListsFrom is not supported");
}

void IVFRaBitQ::setIVFCentroids(const float* centroids, idx_t nlist) {
    IVFBase::setIVFCentroids(centroids, nlist);
    centroidLutDirty_ = true;
    centroidLutReady_ = false;
}

size_t IVFRaBitQ::getCodeSize_() const {
    return packedCodeSize();
}

void IVFRaBitQ::setOrthogonalMatrix(const float* matrix, int dim) {
    FAISS_THROW_IF_NOT(dim == dim_);
    FAISS_THROW_IF_NOT(matrix);
    orthogonalMatrix_.assign(matrix, matrix + static_cast<size_t>(dim) * dim);
}

void IVFRaBitQ::getOrthogonalMatrix(std::vector<float>& out) const {
    out = orthogonalMatrix_;
}

const IVFRaBitQ::ListStorage& IVFRaBitQ::hostList(idx_t listId) const {
    FAISS_THROW_IF_NOT(listId >= 0 && listId < numLists_);
    return hostLists_[static_cast<size_t>(listId)];
}

IVFRaBitQ::ListStorage& IVFRaBitQ::hostList(idx_t listId) {
    FAISS_THROW_IF_NOT(listId >= 0 && listId < numLists_);
    return hostLists_[static_cast<size_t>(listId)];
}

void IVFRaBitQ::addSplitEncodedVectors(
        idx_t listId,
        size_t numVecs,
        const uint8_t* codes,
        const float* l2,
        const float* l1,
        const idx_t* indices) {
    FAISS_THROW_IF_NOT(listId >= 0 && listId < numLists_);
    if (numVecs == 0) {
        return;
    }
    FAISS_THROW_IF_NOT(codes && l2 && l1 && indices);
    auto& list = hostLists_[static_cast<size_t>(listId)];
    const size_t codePart = codePartBytes();
    list.codes.insert(list.codes.end(), codes, codes + numVecs * codePart);
    list.l2.insert(list.l2.end(), l2, l2 + numVecs);
    list.l1.insert(list.l1.end(), l1, l1 + numVecs);
    list.ids.insert(list.ids.end(), indices, indices + numVecs);
    listVecNum_[static_cast<size_t>(listId)] = list.ids.size();
    maxListLength_ =
            std::max(maxListLength_, static_cast<idx_t>(list.ids.size()));
    markDeviceListsDirty_();
}

void IVFRaBitQ::addEncodedVectors(
        idx_t listId,
        size_t numVecs,
        const uint8_t* packedCodes,
        const idx_t* indices) {
    FAISS_THROW_IF_NOT(listId >= 0 && listId < numLists_);
    if (numVecs == 0) {
        return;
    }
    FAISS_THROW_IF_NOT(packedCodes && indices);
    const size_t codePart = codePartBytes();
    const size_t packed = packedCodeSize();
    std::vector<uint8_t> codes(numVecs * codePart);
    std::vector<float> l2(numVecs);
    std::vector<float> l1(numVecs);
    for (size_t i = 0; i < numVecs; ++i) {
        const uint8_t* src = packedCodes + i * packed;
        std::memcpy(codes.data() + i * codePart, src, codePart);
        std::memcpy(&l2[i], src + codePart, sizeof(float));
        std::memcpy(&l1[i], src + codePart + sizeof(float), sizeof(float));
    }
    addSplitEncodedVectors(
            listId, numVecs, codes.data(), l2.data(), l1.data(), indices);
}

size_t IVFRaBitQ::removeIds(idx_t listId, const std::vector<idx_t>& ids) {
    auto& list = hostList(listId);
    if (list.ids.empty() || ids.empty()) {
        return 0;
    }
    std::unordered_set<idx_t> drop(ids.begin(), ids.end());
    const size_t codePart = codePartBytes();
    ListStorage kept;
    kept.codes.reserve(list.codes.size());
    kept.l2.reserve(list.l2.size());
    kept.l1.reserve(list.l1.size());
    kept.ids.reserve(list.ids.size());
    size_t removed = 0;
    for (size_t i = 0; i < list.ids.size(); ++i) {
        if (drop.count(list.ids[i])) {
            ++removed;
            continue;
        }
        kept.ids.push_back(list.ids[i]);
        kept.l2.push_back(list.l2[i]);
        kept.l1.push_back(list.l1[i]);
        kept.codes.insert(
                kept.codes.end(),
                list.codes.begin() + static_cast<std::ptrdiff_t>(i * codePart),
                list.codes.begin() +
                        static_cast<std::ptrdiff_t>((i + 1) * codePart));
    }
    list = std::move(kept);
    listVecNum_[static_cast<size_t>(listId)] = list.ids.size();
    idx_t maxLen = 0;
    for (const auto& item : hostLists_) {
        maxLen = std::max(maxLen, static_cast<idx_t>(item.ids.size()));
    }
    maxListLength_ = maxLen;
    markDeviceListsDirty_();
    return removed;
}

std::vector<uint8_t> IVFRaBitQ::getListVectorData(idx_t listId, bool npuFormat)
        const {
    const auto& list = hostList(listId);
    const size_t n = list.ids.size();
    const size_t codePart = codePartBytes();
    if (npuFormat) {
        std::vector<uint8_t> out(n * codePart + 2 * n * sizeof(float));
        if (n == 0) {
            return out;
        }
        uint8_t* dst = out.data();
        std::memcpy(dst, list.codes.data(), n * codePart);
        dst += n * codePart;
        std::memcpy(dst, list.l2.data(), n * sizeof(float));
        dst += n * sizeof(float);
        std::memcpy(dst, list.l1.data(), n * sizeof(float));
        return out;
    }
    std::vector<uint8_t> out(n * packedCodeSize());
    for (size_t i = 0; i < n; ++i) {
        uint8_t* dst = out.data() + i * packedCodeSize();
        std::memcpy(dst, list.codes.data() + i * codePart, codePart);
        std::memcpy(dst + codePart, &list.l2[i], sizeof(float));
        std::memcpy(dst + codePart + sizeof(float), &list.l1[i], sizeof(float));
    }
    return out;
}

std::vector<idx_t> IVFRaBitQ::getListIndices(idx_t listId) const {
    return hostList(listId).ids;
}

size_t IVFRaBitQ::ntotal() const {
    size_t n = 0;
    for (const auto& list : hostLists_) {
        n += list.ids.size();
    }
    return n;
}

namespace {

template <typename T>
void uploadVector(
        std::unique_ptr<DeviceVector<T>>& dest,
        NpuResources* resources,
        const AllocInfo& alloc,
        const T* src,
        size_t n,
        aclrtStream stream) {
    dest = std::make_unique<DeviceVector<T>>(resources, alloc);
    dest->resize(n, stream);
    if (n > 0) {
        ACL_VERIFY(aclrtMemcpy(
                dest->data(),
                n * sizeof(T),
                src,
                n * sizeof(T),
                ACL_MEMCPY_HOST_TO_DEVICE));
    }
}

void buildLutExpansionMatrix(int dim, std::vector<float>& B) {
    // 0/1 expansion scaled by 2 so FaissDistIvfRabitqFp32L2 matches CPU NotQ:
    //   final_dot = (2/sqrt(d)) * <q-c, bits> - sum(q-c)/sqrt(d)
    //   dist = ||o-c||^2 + ||q-c||^2 - 2 * L1 * final_dot
    // Kernel: tmp = gather(q_lut-c_lut) * (2/sqrt(d)) + sumQuery; dist = L2 -
    // tmp*L1 + ||q-c||^2 With B[bit]=2 else 0, gather = 2*<q-c,bits> and
    // sumQuery = -2*sum(q-c)/sqrt(d), so tmp*L1 = 2*L1*final_dot.
    const int groups = dim / 8;
    const int lutCols = groups * 256;
    B.assign(static_cast<size_t>(dim) * lutCols, 0.0f);
    for (int g = 0; g < groups; ++g) {
        for (int p = 0; p < 256; ++p) {
            for (int b = 0; b < 8; ++b) {
                if ((p >> b) & 1) {
                    B[static_cast<size_t>(g * 8 + b) * lutCols + g * 256 + p] =
                            2.0f;
                }
            }
        }
    }
}

} // namespace

void IVFRaBitQ::rebuildDeviceLists_() {
    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();
    const AllocInfo alloc = listAlloc_();
    const size_t nlist = static_cast<size_t>(numLists_);
    const size_t hostCodePart = codePartBytes();
    const size_t deviceCodePart = deviceCodePartBytes();
    const float l1Scale = deviceL1Scale();

    size_t totalVecs = 0;
    idx_t maxLen = 0;
    for (const auto& list : hostLists_) {
        totalVecs += list.ids.size();
        maxLen = std::max(maxLen, static_cast<idx_t>(list.ids.size()));
    }
    maxListLength_ = maxLen;

    size_t allocVecs = std::max(totalVecs, static_cast<size_t>(64));
    if (maxLen > 0) {
        const size_t aligned = (static_cast<size_t>(maxLen) + 63) / 64 * 64;
        allocVecs = std::max(allocVecs, aligned);
    }
    std::vector<uint8_t> codesHost(allocVecs * deviceCodePart, 0);
    std::vector<float> l2Host(allocVecs, 0.0f);
    std::vector<float> l1Host(allocVecs, 0.0f);
    listCodeOffsets_.assign(nlist, 0);
    listFactorOffsets_.assign(nlist, 0);
    listIdsPtrs_.assign(nlist, 0);

    size_t vecOff = 0;
    for (size_t listId = 0; listId < nlist; ++listId) {
        const auto& list = hostLists_[listId];
        const size_t n = list.ids.size();
        listCodeOffsets_[listId] = vecOff * deviceCodePart;
        listFactorOffsets_[listId] = vecOff * sizeof(float);
        if (n > 0) {
            if (deviceCodePart == hostCodePart) {
                std::memcpy(
                        codesHost.data() + vecOff * deviceCodePart,
                        list.codes.data(),
                        n * hostCodePart);
            } else {
                for (size_t i = 0; i < n; ++i) {
                    std::memcpy(
                            codesHost.data() + (vecOff + i) * deviceCodePart,
                            list.codes.data() + i * hostCodePart,
                            hostCodePart);
                }
            }
            std::memcpy(
                    l2Host.data() + vecOff, list.l2.data(), n * sizeof(float));
            if (l1Scale == 1.0f) {
                std::memcpy(
                        l1Host.data() + vecOff,
                        list.l1.data(),
                        n * sizeof(float));
            } else {
                for (size_t i = 0; i < n; ++i) {
                    l1Host[vecOff + i] = list.l1[i] * l1Scale;
                }
            }
            idsDev_[listId] =
                    std::make_unique<DeviceVector<idx_t>>(resources_, alloc);
            idsDev_[listId]->resize(n, stream);
            ACL_VERIFY(aclrtMemcpy(
                    idsDev_[listId]->data(),
                    n * sizeof(idx_t),
                    list.ids.data(),
                    n * sizeof(idx_t),
                    ACL_MEMCPY_HOST_TO_DEVICE));
            listIdsPtrs_[listId] = static_cast<int64_t>(
                    reinterpret_cast<uintptr_t>(idsDev_[listId]->data()));
            vecOff += n;
        } else {
            idsDev_[listId].reset();
        }
    }

    uploadVector(
            codesDev_,
            resources_,
            alloc,
            codesHost.data(),
            codesHost.size(),
            stream);
    uploadVector(
            l2Dev_, resources_, alloc, l2Host.data(), l2Host.size(), stream);
    uploadVector(
            l1Dev_, resources_, alloc, l1Host.data(), l1Host.size(), stream);

    idx_t dummy = -1;
    uploadVector(dummyIdsDev_, resources_, alloc, &dummy, 1, stream);
    const int64_t dummyPtr = static_cast<int64_t>(
            reinterpret_cast<uintptr_t>(dummyIdsDev_->data()));
    for (size_t listId = 0; listId < nlist; ++listId) {
        if (hostLists_[listId].ids.empty()) {
            listIdsPtrs_[listId] = dummyPtr;
        }
    }

    deviceListsDirty_ = false;
    deviceListsReady_ = true;
}

void IVFRaBitQ::rebuildLutTables_() {
    FAISS_THROW_IF_NOT(dim_ % 8 == 0);
    FAISS_THROW_IF_NOT(ivfCentroids_.data());
    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();
    const AllocInfo alloc = listAlloc_();
    const int kDim = kernelDim();
    const int groups = kDim / 8;
    const int lutCols = groups * 256;

    buildLutExpansionMatrix(kDim, hostLutB_);
    uploadVector(
            lutBDev_,
            resources_,
            alloc,
            hostLutB_.data(),
            hostLutB_.size(),
            stream);
    lutBReady_ = true;

    std::vector<float> centroidsHost(static_cast<size_t>(numLists_) * dim_);
    ACL_VERIFY(aclrtMemcpy(
            centroidsHost.data(),
            centroidsHost.size() * sizeof(float),
            ivfCentroids_.data(),
            centroidsHost.size() * sizeof(float),
            ACL_MEMCPY_DEVICE_TO_HOST));

    std::vector<float> centroidsPadded(
            static_cast<size_t>(numLists_) * kDim, 0.0f);
    if (kDim == dim_) {
        centroidsPadded = centroidsHost;
    } else {
        for (idx_t i = 0; i < numLists_; ++i) {
            std::memcpy(
                    centroidsPadded.data() + static_cast<size_t>(i) * kDim,
                    centroidsHost.data() + static_cast<size_t>(i) * dim_,
                    static_cast<size_t>(dim_) * sizeof(float));
        }
    }

    std::vector<float> centroidLut(
            static_cast<size_t>(numLists_) * lutCols, 0.0f);
    gemmNxDTimesDxC(
            numLists_,
            kDim,
            lutCols,
            centroidsPadded.data(),
            hostLutB_.data(),
            centroidLut.data());
    uploadVector(
            centroidLutDev_,
            resources_,
            alloc,
            centroidLut.data(),
            centroidLut.size(),
            stream);
    centroidLutDirty_ = false;
    centroidLutReady_ = true;
}

void IVFRaBitQ::syncDeviceSearchState() {
    FAISS_THROW_IF_NOT(dim_ % 8 == 0);
    if (deviceListsDirty_ || !deviceListsReady_) {
        rebuildDeviceLists_();
    }
    if (centroidLutDirty_ || !centroidLutReady_ || !lutBReady_) {
        rebuildLutTables_();
    }
}

} // namespace npu
} // namespace faiss
