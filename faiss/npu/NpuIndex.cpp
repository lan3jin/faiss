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

#include <faiss/IndexFlat.h>
#include <faiss/IndexHNSW.h>
#include <faiss/npu/NpuIndex.h>
#include <faiss/npu/utils/CopyUtils.h>
#include <faiss/npu/utils/DeviceTensor.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/Float16.h>

#include <algorithm>
#include <cstring>
#include <vector>

namespace faiss {
namespace npu {

namespace {
// Default size for which we page add (bytes).
// Kept conservative.
constexpr idx_t kAddPageSizeBytes = (idx_t)256 * 1024 * 1024;

// Maximum number of vectors per page (cap).
constexpr idx_t kAddVecSize = (idx_t)512 * 1024;

// Fallback host staging buffer size used for float32->fp16 conversion in
// FlatIndex. This mirrors the fallback in `faiss::npu::FlatIndex::add`.
constexpr size_t kAddStagingFallbackBytes = 4 * 1024 * 1024;
} // namespace

NpuIndex::NpuIndex(
        std::shared_ptr<NpuResources> resources,
        int dims,
        faiss::MetricType metric,
        float metricArg,
        NpuIndexConfig config)
        : faiss::Index(dims, metric),
          resources_(std::move(resources)),
          config_(config),
          logCfg_(config.log),
          minPagedSize_(256 * 1024 * 1024) {
    metric_arg = metricArg;
    FAISS_THROW_IF_NOT_MSG(resources_, "NpuIndex requires non-null resources");
    // Reject invalid devices before any DeviceScope can select them. Device
    // count is queried once at construction, not per add/search call.
    validateNpuDevice(config_.device, "NpuIndex");
}

int NpuIndex::getDevice() const {
    return config_.device;
}

NpuLogCfg NpuIndex::getLogCfg() const {
    return logCfg_;
}

void NpuIndex::setLogCfg(const NpuLogCfg& log) {
    logCfg_ = log;
}

std::shared_ptr<NpuResources> NpuIndex::getResources() {
    return resources_;
}

void NpuIndex::setMinPagingSize(size_t size) {
    minPagedSize_ = size;
}

size_t NpuIndex::getMinPagingSize() const {
    return minPagedSize_;
}

void NpuIndex::add(idx_t n, const float* x) {
    add_with_ids(n, x, nullptr);
}

void NpuIndex::add_with_ids(idx_t n, const float* x, const idx_t* ids) {
    DeviceScope scope(config_.device);
    FAISS_THROW_IF_NOT_MSG(this->is_trained, "Index not trained");

    if (n == 0) {
        return;
    }

    std::vector<idx_t> generatedIds;

    // Generate IDs if we need them
    if (!ids && addImplRequiresIDs_()) {
        generatedIds.resize((size_t)n);
        for (idx_t i = 0; i < n; ++i) {
            generatedIds[(size_t)i] = this->ntotal + i;
        }
    }

    addPaged_(n, x, ids ? ids : generatedIds.data());
}

void NpuIndex::addPaged_(idx_t n, const float* x, const idx_t* ids) {
    FAISS_THROW_IF_NOT_MSG(this->is_trained, "Index not trained");

    FAISS_THROW_IF_NOT_MSG(n >= 0, "n must be >= 0");
    if (n == 0) {
        return;
    }
    FAISS_THROW_IF_NOT_MSG(x, "x is null");

    std::vector<idx_t> generatedIds;
    const idx_t* idsToUse = ids;

    if (!idsToUse && addImplRequiresIDs_()) {
        generatedIds.resize((size_t)n);
        for (idx_t i = 0; i < n; ++i) {
            generatedIds[(size_t)i] = this->ntotal + i;
        }
        idsToUse = generatedIds.data();
    }

    // Decide whether to page based on total input size.
    idx_t totalBytes = n * (idx_t)this->d * (idx_t)sizeof(float);
    bool usePaged = (totalBytes > kAddPageSizeBytes || n > kAddVecSize);

    // Additional cap: ensure a single page fits in the host fp16 staging buffer
    // so we don't need to further chunk inside FlatIndex::add.
    // We use pinned memory if configured; otherwise fall back to a modest
    // buffer.
    size_t stagingBytes = kAddStagingFallbackBytes;
    {
        auto pinned = resources_->getPinnedMemory();
        if (pinned.first && pinned.second > 0) {
            stagingBytes = pinned.second;
        }
    }
    size_t stagingElems = stagingBytes / sizeof(Half);
    stagingElems = (stagingElems / (size_t)this->d) * (size_t)this->d;
    FAISS_THROW_IF_NOT_MSG(
            stagingElems >= (size_t)this->d, "Pinned/staging buffer too small");
    idx_t maxVecsForStaging = (idx_t)(stagingElems / (size_t)this->d);

    // Compute page size in vectors.
    idx_t maxVecsForPageBytes =
            kAddPageSizeBytes / ((idx_t)this->d * (idx_t)sizeof(float));
    maxVecsForPageBytes = std::max<idx_t>(maxVecsForPageBytes, 1);

    idx_t tileSize = std::min(n, maxVecsForPageBytes);
    tileSize = std::min(tileSize, maxVecsForStaging);
    tileSize = std::min(tileSize, kAddVecSize);

    if (!usePaged) {
        // Single page
        addImpl_(n, x, idsToUse);
        return;
    }

    for (idx_t i = 0; i < n; i += tileSize) {
        idx_t cur = std::min(tileSize, n - i);
        const float* xi = x + (size_t)i * (size_t)this->d;
        const idx_t* idsi = idsToUse ? (idsToUse + i) : nullptr;

        addImpl_(cur, xi, idsi);
    }
}

void NpuIndex::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params) const {
    DeviceScope scope(config_.device);
    FAISS_THROW_IF_NOT_MSG(this->is_trained, "Index not trained");
    // k must be positive even when the query batch is empty.
    FAISS_THROW_IF_NOT_MSG(k > 0, "k must be > 0");

    if (n == 0) {
        return;
    }

    FAISS_THROW_IF_NOT_MSG(x, "x is null");
    FAISS_THROW_IF_NOT_MSG(distances, "distances is null");
    FAISS_THROW_IF_NOT_MSG(labels, "labels is null");

    resources_->initializeForDevice(config_.device);
    auto stream = resources_->getDefaultStream(config_.device);

    bool usePaged = false;

    // For NPU, we assume input is always on CPU (no getDeviceForAddress yet).
    // Check if we need to page based on data size.
    size_t dataSize = (size_t)n * this->d * sizeof(float);

    if (dataSize >= minPagedSize_) {
        searchFromCpuPaged_(n, x, k, distances, labels, params);
        usePaged = true;
    }

    if (!usePaged) {
        searchNonPaged_(n, x, k, distances, labels, params);
    }
}

void NpuIndex::searchNonPaged_(
        idx_t n,
        const float* x,
        int k,
        float* outDistancesData,
        idx_t* outIndicesData,
        const SearchParameters* params) const {
    auto stream = resources_->getDefaultStream(config_.device);

    // Convert host float32 to host fp16, then copy to device.
    // Host fp16 staging buffer.
    size_t stagingBytes = 4 * 1024 * 1024;
    Half* stagingPtr = nullptr;
    {
        auto pinned = resources_->getPinnedMemory();
        if (pinned.first && pinned.second > 0) {
            stagingPtr = (Half*)pinned.first;
            stagingBytes = pinned.second;
        }
    }

    size_t pageHalfBytes = (size_t)n * (size_t)this->d * sizeof(Half);
    std::vector<Half> ownedHalf;
    if (!stagingPtr || stagingBytes < pageHalfBytes) {
        ownedHalf.resize((size_t)n * (size_t)this->d);
        stagingPtr = ownedHalf.data();
    }

    // Convert float32 -> fp16 on host.
    floatToHalfArray(stagingPtr, x, (size_t)n * (size_t)this->d);

    // Copy to device temporary buffer.
    auto qHalf = toDeviceTemporary<Half, 2>(
            resources_.get(),
            config_.device,
            stagingPtr,
            stream,
            {n, (idx_t)this->d});

    // Call searchImpl_ with device Half* data.
    searchImpl_(n, qHalf.data(), k, outDistancesData, outIndicesData, params);
}

void NpuIndex::searchFromCpuPaged_(
        idx_t n,
        const float* x,
        int k,
        float* outDistancesData,
        idx_t* outIndicesData,
        const SearchParameters* params) const {
    auto stream = resources_->getDefaultStream(config_.device);

    // Paging constants.
    constexpr idx_t kSearchPageIdeal = 2048;
    constexpr idx_t kSearchPageMin = 32;
    constexpr size_t kHostStagingFallbackBytes = 4 * 1024 * 1024;

    // Host fp16 staging capacity.
    size_t stagingBytes = kHostStagingFallbackBytes;
    Half* stagingPtr = nullptr;
    {
        auto pinned = resources_->getPinnedMemory();
        if (pinned.first && pinned.second > 0) {
            stagingPtr = (Half*)pinned.first;
            stagingBytes = pinned.second;
        }
    }

    size_t stagingElems = stagingBytes / sizeof(Half);
    stagingElems = (stagingElems / (size_t)this->d) * (size_t)this->d;
    FAISS_THROW_IF_NOT_MSG(
            stagingElems >= (size_t)this->d, "Pinned/staging buffer too small");
    idx_t maxVecsForStaging = (idx_t)(stagingElems / (size_t)this->d);

    // Device temporary capacity for query fp16 buffer.
    size_t tempAvail = resources_->getTempMemoryAvailable(config_.device);
    const size_t bytesPerQueryDev = (size_t)this->d * sizeof(Half);
    idx_t maxVecsByTemp =
            bytesPerQueryDev > 0 ? (idx_t)(tempAvail / bytesPerQueryDev) : n;
    if (maxVecsByTemp <= 0) {
        maxVecsByTemp = kSearchPageMin;
    }

    idx_t pageSize = std::min<idx_t>(
            n, std::min<idx_t>(kSearchPageIdeal, maxVecsByTemp));
    pageSize = std::max<idx_t>(pageSize, kSearchPageMin);
    pageSize = std::min<idx_t>(pageSize, maxVecsForStaging);
    pageSize = std::max<idx_t>(pageSize, (idx_t)1);

    idx_t done = 0;
    while (done < n) {
        idx_t cur = std::min<idx_t>(pageSize, n - done);
        const float* xCur = x + (size_t)done * (size_t)this->d;

        // Host fp16 buffer for this page.
        Half* pageHalf = stagingPtr;
        size_t pageHalfBytes = (size_t)cur * (size_t)this->d * sizeof(Half);
        std::vector<Half> ownedHalf;
        if (!pageHalf || stagingBytes < pageHalfBytes) {
            ownedHalf.resize((size_t)cur * (size_t)this->d);
            pageHalf = ownedHalf.data();
        }
        floatToHalfArray(pageHalf, xCur, (size_t)cur * (size_t)this->d);

        // Device temporary buffer for fp16 queries (per page).
        auto qHalf = toDeviceTemporary<Half, 2>(
                resources_.get(),
                config_.device,
                pageHalf,
                stream,
                {cur, (idx_t)this->d});

        // Output slices for this page.
        float* outDistancesSlice = outDistancesData + (size_t)done * (size_t)k;
        idx_t* outIndicesSlice = outIndicesData + (size_t)done * (size_t)k;

        // Call searchImpl_ with device Half* data.
        searchImpl_(
                cur,
                qHalf.data(),
                k,
                outDistancesSlice,
                outIndicesSlice,
                params);

        done += cur;
    }
}

void NpuIndex::addPage_(idx_t n, const float* x, const idx_t* ids) {
    // For NPU, addPage_ is the same as addImpl_ since we handle paging at a
    // higher level
    addImpl_(n, x, ids);
}

void NpuIndex::assign(idx_t n, const float* x, idx_t* labels, idx_t k) const {
    DeviceScope scope(config_.device);
    FAISS_THROW_IF_NOT_MSG(this->is_trained, "Index not trained");
    FAISS_THROW_IF_NOT_MSG(k > 0, "k must be > 0");

    if (n == 0) {
        return;
    }

    FAISS_THROW_IF_NOT_MSG(x, "x is null");
    FAISS_THROW_IF_NOT_MSG(labels, "labels is null");

    // We need to create a throw-away buffer for distances, which we don't use
    // but which we do need for the search call
    resources_->initializeForDevice(config_.device);
    auto stream = resources_->getDefaultStream(config_.device);

    std::vector<float> distances((size_t)n * (size_t)k);
    search(n, x, k, distances.data(), labels);
}

void NpuIndex::search_and_reconstruct(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        float* recons,
        const SearchParameters* params) const {
    FAISS_THROW_IF_NOT_MSG(k > 0, "k must be > 0");

    search(n, x, k, distances, labels, params);
    // Unfilled result slots (key < 0) are filled with NaNs instead of being
    // passed to reconstruct, which rejects negative keys.
    for (idx_t i = 0; i < n; ++i) {
        for (idx_t j = 0; j < k; ++j) {
            idx_t ij = i * k + j;
            idx_t key = labels[ij];
            float* reconstructed = recons + ij * d;
            if (key < 0) {
                // Fill with NaNs
                memset(reconstructed, -1, sizeof(*reconstructed) * d);
            } else {
                reconstruct(key, reconstructed);
            }
        }
    }
}

void NpuIndex::compute_residual(const float* x, float* residual, idx_t key)
        const {
    reconstruct(key, residual);
    for (size_t i = 0; i < d; i++) {
        residual[i] = x[i] - residual[i];
    }
}

void NpuIndex::compute_residual_n(
        idx_t n,
        const float* xs,
        float* residuals,
        const idx_t* keys) const {
#pragma omp parallel for
    for (idx_t i = 0; i < n; ++i) {
        compute_residual(&xs[i * d], &residuals[i * d], keys[i]);
    }
}

void NpuIndex::copyFrom(const faiss::Index* index) {
    d = index->d;
    metric_type = index->metric_type;
    metric_arg = index->metric_arg;
    ntotal = index->ntotal;
    is_trained = index->is_trained;
}

void NpuIndex::copyTo(faiss::Index* index) const {
    index->d = d;
    index->metric_type = metric_type;
    index->metric_arg = metric_arg;
    index->ntotal = ntotal;
    index->is_trained = is_trained;
}

NpuIndex* tryCastNpuIndex(faiss::Index* index) {
    return dynamic_cast<NpuIndex*>(index);
}

bool isNpuIndex(faiss::Index* index) {
    return tryCastNpuIndex(index) != nullptr;
}

bool isNpuIndexImplemented(faiss::Index* index) {
#define CHECK_INDEX(TYPE)                 \
    do {                                  \
        if (dynamic_cast<TYPE*>(index)) { \
            return true;                  \
        }                                 \
    } while (false)

    CHECK_INDEX(faiss::IndexFlat);
    CHECK_INDEX(faiss::IndexHNSWCagra);

    return false;
}

} // namespace npu

// This is the one defined in utils.cpp
extern std::string& ref_npu_compile_options();

struct InitNpuCompileOptions {
    InitNpuCompileOptions() {
        ref_npu_compile_options() = std::string("NPU ");
    }
};

InitNpuCompileOptions InitNpuCompileOptions_instance;

} // namespace faiss
