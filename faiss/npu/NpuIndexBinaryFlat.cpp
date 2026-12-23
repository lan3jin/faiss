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

#include <faiss/impl/FaissAssert.h>
#include <faiss/npu/NpuIndexBinaryFlat.h>
#include <faiss/npu/NpuResources.h>
#include <faiss/npu/impl/BinaryFlatIndex.h>
#include <faiss/npu/utils/CopyUtils.h>
#include <faiss/npu/utils/DeviceTensor.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/Float16.h>
#include <faiss/npu/utils/MathUtils.h>
#include <faiss/npu/utils/NpuLog.h>

#include <algorithm>
#include <limits>

namespace faiss {
namespace npu {

/// Input size threshold for paged copies (bounds device buffers).
constexpr size_t kMinPageSize = (size_t)256 * 1024 * 1024;

namespace {

/// Max top-k supported by binary flat search.
constexpr int kMaxKSelect = 100000;

void validateKSelectBinaryFlat(idx_t k) {
    FAISS_THROW_IF_NOT_FMT(
            k > 0 && k <= kMaxKSelect,
            "NPU binary flat only supports top-k in [1, %d] (requested %zd)",
            kMaxKSelect,
            k);
}

} // namespace

NpuIndexBinaryFlat::NpuIndexBinaryFlat(
        NpuResourcesProvider* provider,
        const faiss::IndexBinaryFlat* index,
        NpuIndexBinaryFlatConfig config)
        : IndexBinary(index->d),
          resources_(provider->getResources()),
          binaryFlatConfig_(std::move(config)),
          logCfg_(binaryFlatConfig_.log) {
    // Reject invalid devices before any DeviceScope can select them.
    validateNpuDevice(binaryFlatConfig_.device, "NpuIndexBinaryFlat");

    FAISS_THROW_IF_NOT_FMT(
            this->d == 256 || this->d == 512 || this->d == 1024,
            "NpuIndexBinaryFlat requires dim in {256, 512, 1024} "
            "(tiling constraint), passed %d",
            this->d);

    // Flat index doesn't need training
    this->is_trained = true;

    copyFrom(index);
}

NpuIndexBinaryFlat::NpuIndexBinaryFlat(
        NpuResourcesProvider* provider,
        int dims,
        NpuIndexBinaryFlatConfig config)
        : IndexBinary(dims),
          resources_(provider->getResources()),
          binaryFlatConfig_(std::move(config)),
          logCfg_(binaryFlatConfig_.log) {
    // Reject invalid devices before any DeviceScope can select them.
    validateNpuDevice(binaryFlatConfig_.device, "NpuIndexBinaryFlat");

    DeviceScope scope(binaryFlatConfig_.device);

    FAISS_THROW_IF_NOT_FMT(
            this->d == 256 || this->d == 512 || this->d == 1024,
            "NpuIndexBinaryFlat requires dim in {256, 512, 1024} "
            "(tiling constraint), passed %d",
            this->d);

    // Flat index doesn't need training
    this->is_trained = true;

    // Construct index
    data_.reset(new BinaryFlatIndex(
            resources_.get(),
            this->d,
            binaryFlatConfig_.memorySpace,
            &logCfg_));
}

int NpuIndexBinaryFlat::getDevice() const {
    return binaryFlatConfig_.device;
}

NpuLogCfg NpuIndexBinaryFlat::getLogCfg() const {
    return logCfg_;
}

void NpuIndexBinaryFlat::setLogCfg(const NpuLogCfg& log) {
    logCfg_ = log;
}

std::shared_ptr<NpuResources> NpuIndexBinaryFlat::getResources() {
    return resources_;
}

void NpuIndexBinaryFlat::copyFrom(const faiss::IndexBinaryFlat* index) {
    DeviceScope scope(binaryFlatConfig_.device);

    FAISS_THROW_IF_NOT_FMT(
            index->d == 256 || index->d == 512 || index->d == 1024,
            "NpuIndexBinaryFlat::copyFrom requires dim in {256, 512, 1024} "
            "(tiling constraint), passed %d",
            index->d);

    this->d = index->d;
    this->code_size = this->d / 8;
    this->ntotal = index->ntotal;

    // destroy old first before allocating new
    data_.reset();
    data_.reset(new BinaryFlatIndex(
            resources_.get(),
            this->d,
            binaryFlatConfig_.memorySpace,
            &logCfg_));

    // The index could be empty
    if (index->ntotal > 0) {
        data_->add(
                index->xb.data(),
                index->ntotal,
                resources_->getDefaultStream(binaryFlatConfig_.device));
    }
}

void NpuIndexBinaryFlat::copyTo(faiss::IndexBinaryFlat* index) const {
    DeviceScope scope(binaryFlatConfig_.device);

    index->d = this->d;
    index->code_size = index->d / 8;
    index->ntotal = this->ntotal;

    FAISS_ASSERT(data_);
    FAISS_ASSERT(data_->getSize() == this->ntotal);
    index->xb.resize(this->ntotal * (size_t)(this->d / 8));

    if (this->ntotal > 0) {
        auto stream = resources_->getDefaultStream(binaryFlatConfig_.device);
        data_->reconstruct(0, this->ntotal, index->xb.data(), stream);
    }
}

void NpuIndexBinaryFlat::add(idx_t n, const uint8_t* x) {
    DeviceScope scope(binaryFlatConfig_.device);

    // CPU IndexBinaryFlat::add(0) is a no-op; keep non-positive counts from
    // touching ntotal or the device storage.
    if (n <= 0) {
        return;
    }

    data_->add(x, n, resources_->getDefaultStream(binaryFlatConfig_.device));
    this->ntotal += n;
}

void NpuIndexBinaryFlat::reset() {
    DeviceScope scope(binaryFlatConfig_.device);

    // Free the underlying memory
    data_->reset();
    this->ntotal = 0;
}

void NpuIndexBinaryFlat::reconstruct(faiss::idx_t key, uint8_t* out) const {
    DeviceScope scope(binaryFlatConfig_.device);

    FAISS_THROW_IF_NOT_MSG(
            key >= 0 && key < this->ntotal, "index out of bounds");
    auto stream = resources_->getDefaultStream(binaryFlatConfig_.device);

    data_->reconstruct(key, 1, out, stream);
}

void NpuIndexBinaryFlat::search(
        idx_t n,
        const uint8_t* x,
        idx_t k,
        int32_t* distances,
        faiss::idx_t* labels,
        const SearchParameters* params) const {
    DeviceScope scope(binaryFlatConfig_.device);

    // Match the CPU IndexBinaryFlat checks: k is validated before the
    // zero-query no-op, and a plain SearchParameters (no selector) is accepted.
    validateKSelectBinaryFlat(k);

    if (n <= 0) {
        return;
    }

    // The CPU index applies params->sel as a filter; filtering is not
    // implemented here, so only a requested selector is rejected.
    FAISS_THROW_IF_NOT_MSG(
            !params || !params->sel,
            "NpuIndexBinaryFlat does not support IDSelector filtering");

    FAISS_NPU_LOG(
            FAISS_NPU_LVL_VERBOSE,
            logCfg_.mask,
            "NpuIndexBinaryFlat::search: n=%lld k=%lld ntotal=%lld",
            static_cast<long long>(n),
            static_cast<long long>(k),
            static_cast<long long>(this->ntotal));

    if (this->ntotal == 0) {
        // Match the CPU IndexBinaryFlat behavior: searching an empty index
        // returns -1 labels with worst-case (maximum) Hamming distances.
        std::fill(labels, labels + n * k, -1);
        std::fill(
                distances,
                distances + n * k,
                std::numeric_limits<int32_t>::max());
        return;
    }

    // Inputs are always host pointers (no getDeviceForAddress yet); large
    // inputs are paged so device buffers stay bounded.
    size_t dataSize = n * (size_t)(this->code_size) * sizeof(uint8_t);

    if (dataSize >= kMinPageSize) {
        searchFromCpuPaged_(n, x, k, distances, labels);
    } else {
        searchNonPaged_(n, x, k, distances, labels);
    }

    // Slots the device pipeline leaves empty when k > ntotal keep the -1
    // label; normalize their distance to the worst-case Hamming distance,
    // matching the CPU IndexBinaryFlat output.
    const idx_t resultCount = n * k;
    for (idx_t i = 0; i < resultCount; ++i) {
        if (labels[i] == -1) {
            distances[i] = std::numeric_limits<int32_t>::max();
        }
    }
}

void NpuIndexBinaryFlat::searchNonPaged_(
        idx_t n,
        const uint8_t* x,
        int k,
        int32_t* outDistancesData,
        idx_t* outIndicesData) const {
    auto stream = resources_->getDefaultStream(binaryFlatConfig_.device);

    // Make sure arguments are on the device we desire; use temporary
    // memory allocations to move it if necessary
    auto vecs = toDeviceTemporary<uint8_t, 2>(
            resources_.get(),
            binaryFlatConfig_.device,
            const_cast<uint8_t*>(x),
            stream,
            {n, (idx_t)this->code_size});

    data_->query(vecs.data(), n, k, outDistancesData, outIndicesData, stream);
}

void NpuIndexBinaryFlat::searchFromCpuPaged_(
        idx_t n,
        const uint8_t* x,
        int k,
        int32_t* outDistancesData,
        idx_t* outIndicesData) const {
    idx_t vectorSize = sizeof(uint8_t) * (idx_t)this->code_size;

    // Copy and compute do not overlap. Keep idx_t / idx_t division so that
    // nextHighestPowerOf2 deduces idx_t; otherwise std::min(batchSize,
    // n - cur) below fails to type-check.
    auto batchSize =
            utils::nextHighestPowerOf2(((idx_t)kMinPageSize / vectorSize));

    for (idx_t cur = 0; cur < n; cur += batchSize) {
        auto num = std::min(batchSize, n - cur);

        auto outDistancesSlice = outDistancesData + cur * (idx_t)k;
        auto outIndicesSlice = outIndicesData + cur * (idx_t)k;

        searchNonPaged_(
                num,
                x + cur * (idx_t)(this->code_size),
                k,
                outDistancesSlice,
                outIndicesSlice);
    }
}

void NpuIndexBinaryFlat::searchFloat(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        faiss::idx_t* labels) const {
    DeviceScope scope(binaryFlatConfig_.device);

    // Same validation order as search(): k first, then the zero-query no-op.
    validateKSelectBinaryFlat(k);

    if (n <= 0) {
        return;
    }

    FAISS_NPU_LOG(
            FAISS_NPU_LVL_VERBOSE,
            logCfg_.mask,
            "NpuIndexBinaryFlat::searchFloat: n=%lld k=%lld ntotal=%lld",
            static_cast<long long>(n),
            static_cast<long long>(k),
            static_cast<long long>(this->ntotal));

    if (this->ntotal == 0) {
        // Empty index: -1 labels with worst-case (minimum) similarity,
        // following the CPU empty-index convention.
        std::fill(labels, labels + n * k, -1);
        std::fill(
                distances,
                distances + n * k,
                -std::numeric_limits<float>::max());
        return;
    }

    // Large float batches are paged the same way as search().
    size_t dataSize = n * (size_t)(this->d) * sizeof(float);

    if (dataSize >= kMinPageSize) {
        idx_t vectorSize = (idx_t)sizeof(float) * (idx_t)this->d;
        auto batchSize =
                utils::nextHighestPowerOf2((idx_t)kMinPageSize / vectorSize);

        for (idx_t cur = 0; cur < n; cur += batchSize) {
            auto num = std::min(batchSize, n - cur);

            searchFloatBatch_(
                    num,
                    x + cur * (idx_t)(this->d),
                    static_cast<int>(k),
                    distances + cur * (idx_t)k,
                    labels + cur * (idx_t)k);
        }
    } else {
        searchFloatBatch_(n, x, static_cast<int>(k), distances, labels);
    }

    // Slots the device pipeline leaves empty when k > ntotal keep the -1
    // label; normalize their distance to the worst-case similarity, matching
    // the empty-index convention.
    const idx_t resultCount = n * k;
    for (idx_t i = 0; i < resultCount; ++i) {
        if (labels[i] == -1) {
            distances[i] = -std::numeric_limits<float>::max();
        }
    }
}

void NpuIndexBinaryFlat::searchFloatBatch_(
        idx_t n,
        const float* x,
        int k,
        float* distances,
        idx_t* labels) const {
    auto stream = resources_->getDefaultStream(binaryFlatConfig_.device);

    // Convert the batch to fp16 on the host, then upload to the device.
    std::vector<Half> queriesHost((size_t)n * (size_t)(this->d));
    floatToHalfArray(queriesHost.data(), x, (size_t)n * (size_t)(this->d));

    // Real scores must stay above device TopK's -65504 padding; queries
    // outside this bound use AICPU TopK.
    const Half maxComponent = aclFloatToFloat16(32752.0f / this->d);
    const bool boundedScores = std::all_of(
            queriesHost.begin(), queriesHost.end(), [maxComponent](Half value) {
                return (value & 0x7fffU) <= maxComponent;
            });

    auto queriesDev = toDeviceTemporary<Half, 2>(
            resources_.get(),
            binaryFlatConfig_.device,
            queriesHost.data(),
            stream,
            {n, (idx_t)(this->d)});

    data_->queryFloat(
            queriesDev.data(), n, k, distances, labels, boundedScores, stream);
}

} // namespace npu
} // namespace faiss
