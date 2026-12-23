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

/**
 * Minimal NPU IndexFlat implementation.
 */

#include <faiss/IndexFlat.h>
#include <faiss/npu/NpuIndexFlat.h>
#include <faiss/npu/impl/IndexUtils.h>
#include <faiss/npu/impl/Int8FlatIndex.h>
#include <faiss/npu/utils/CopyUtils.h>
#include <faiss/npu/utils/DeviceTensor.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/Float16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace faiss {
namespace npu {
namespace {

void validateFlatConfig(const NpuIndexFlatConfig& config) {
    if (config.storageType == NpuFlatStorageFloat16) {
        return;
    } else if (config.storageType == NpuFlatStorageInt8) {
        // Explicit INT8-only configuration is supported for compatibility.
        // The actual INT8 add/search path is selected by NumericType::Int8.
        // No quantization scale is used by the index.
        return;
    }
    FAISS_THROW_FMT(
            "invalid NpuIndexFlat storageType %d; supported values are "
            "NpuFlatStorageFloat16 (0) and NpuFlatStorageInt8 (1)",
            static_cast<int>(config.storageType));
}

std::vector<Half> computeInt8QueryInvNorms(const int8_t* x, idx_t n, int dim) {
    const size_t padded = (size_t)(((n + 15) / 16) * 16);
    std::vector<float> norms(padded, 0.0f);
    for (idx_t i = 0; i < n; ++i) {
        const int8_t* query = x + (size_t)i * (size_t)dim;
        int32_t norm = 0;
        for (int d = 0; d < dim; ++d) {
            const int8_t v = query[d];
            norm += (int32_t)v * (int32_t)v;
        }
        norms[(size_t)i] = norm > 0 ? (1.0f / std::sqrt((float)norm)) : 0.0f;
    }

    std::vector<Half> out(padded);
    floatToHalfArray(out.data(), norms.data(), norms.size());
    return out;
}

// 空索引（ntotal == 0）搜索结果：与 CPU IndexFlat 的 heap_heapify
// 初值保持一致， 即 label 全为 -1，距离取对应度量的极值（L2 -> FLT_MAX，IP ->
// -FLT_MAX）。 不这样做的话，fp16 路径会返回从未写入的结果缓冲，int8
// 路径会直接抛异常。
void fillEmptyIndexSearchResult(
        MetricType metricType,
        idx_t n,
        idx_t k,
        float* distances,
        idx_t* labels) {
    std::fill(labels, labels + n * k, static_cast<idx_t>(-1));
    const float neutral = metricType == METRIC_INNER_PRODUCT
            ? std::numeric_limits<float>::lowest()
            : std::numeric_limits<float>::max();
    std::fill(distances, distances + n * k, neutral);
}

// k > ntotal 时设备 top-k 的空槽位 label 为 UINT32_MAX，距离为 fp16 极值；
// 与 CPU IndexFlat 的 heap_heapify 初值对齐为 label -1、距离取度量极值。
void normalizeMissingFlatResults(
        MetricType metricType,
        idx_t count,
        float* distances,
        idx_t* labels) {
    const idx_t kInvalidLabel =
            static_cast<idx_t>(std::numeric_limits<uint32_t>::max());
    const float neutral = metricType == METRIC_INNER_PRODUCT
            ? std::numeric_limits<float>::lowest()
            : std::numeric_limits<float>::max();
    for (idx_t i = 0; i < count; ++i) {
        if (labels[i] == kInvalidLabel) {
            labels[i] = -1;
            distances[i] = neutral;
        }
    }
}

} // namespace

NpuIndexFlat::NpuIndexFlat(
        NpuResourcesProvider* provider,
        const faiss::IndexFlat* index,
        NpuIndexFlatConfig config)
        : NpuIndex(
                  provider->getResources(),
                  index->d,
                  index->metric_type,
                  index->metric_arg,
                  config),
          flatConfig_(config) {
    validateFlatConfig(flatConfig_);
    // Flat index doesn't need training
    this->is_trained = true;
    resetIndex_(index->d);
    copyFrom(index);
}

NpuIndexFlat::NpuIndexFlat(
        std::shared_ptr<NpuResources> resources,
        const faiss::IndexFlat* index,
        NpuIndexFlatConfig config)
        : NpuIndex(
                  std::move(resources),
                  index->d,
                  index->metric_type,
                  index->metric_arg,
                  config),
          flatConfig_(config) {
    validateFlatConfig(flatConfig_);
    // Flat index doesn't need training
    this->is_trained = true;
    resetIndex_(index->d);
    copyFrom(index);
}

NpuIndexFlat::NpuIndexFlat(
        NpuResourcesProvider* provider,
        int dims,
        MetricType metric,
        NpuIndexFlatConfig config)
        : NpuIndex(provider->getResources(), dims, metric, 0.0f, config),
          flatConfig_(config) {
    validateFlatConfig(flatConfig_);
    resetIndex_(dims);
}

NpuIndexFlat::NpuIndexFlat(
        std::shared_ptr<NpuResources> resources,
        int dims,
        MetricType metric,
        NpuIndexFlatConfig config)
        : NpuIndex(std::move(resources), dims, metric, 0.0f, config),
          flatConfig_(config) {
    validateFlatConfig(flatConfig_);
    resetIndex_(dims);
}

void NpuIndexFlat::resetIndex_(int dims) {
    DeviceScope scope(flatConfig_.device);
    resources_->initializeForDevice(flatConfig_.device);
    auto stream = resources_->getDefaultStream(flatConfig_.device);

    if (flatConfig_.storageType == NpuFlatStorageInt8) {
        flatData_.reset();
        int8Data_ = std::make_unique<Int8FlatIndex>(
                resources_.get(), dims, flatConfig_.memorySpace, &logCfg_);
        int8Data_->reserve(this->ntotal, stream);
    } else {
        int8Data_.reset();
        flatData_ = std::make_unique<FlatIndex>(
                resources_.get(),
                dims,
                /*useFloat16=*/true,
                flatConfig_.memorySpace,
                this->metric_type,
                &logCfg_);
        flatData_->reserve(this->ntotal, stream);
    }
    hasActiveNumericType_ = false;
}

void NpuIndexFlat::reset() {
    DeviceScope scope(flatConfig_.device);
    if (int8Data_) {
        int8Data_->reset();
    }
    if (flatData_) {
        flatData_->reset();
    }
    hasActiveNumericType_ = false;
    this->ntotal = 0;
}

void NpuIndexFlat::setActiveNumericType_(NumericType numericType) {
    if (!hasActiveNumericType_) {
        activeNumericType_ = numericType;
        hasActiveNumericType_ = true;
        return;
    }

    FAISS_THROW_IF_NOT_MSG(
            activeNumericType_ == numericType,
            "NpuIndexFlat cannot mix different input numeric types");
}

void NpuIndexFlat::ensureInt8Data_(aclrtStream stream) {
    if (!int8Data_) {
        int8Data_ = std::make_unique<Int8FlatIndex>(
                resources_.get(), this->d, flatConfig_.memorySpace, &logCfg_);
        int8Data_->reserve(this->ntotal, stream);
    }
}

void NpuIndexFlat::train(idx_t /*n*/, const float* /*x*/) {
    // Flat indices do not require training.
}

void NpuIndexFlat::copyFrom(const faiss::IndexFlat* index) {
    FAISS_THROW_IF_NOT_MSG(index, "copyFrom: index is null");
    FAISS_THROW_IF_NOT_FMT(
            index->d == this->d,
            "copyFrom: dimension mismatch (src %d vs dst %d)",
            index->d,
            this->d);

    // Copy common Index fields (NpuIndex doesn't have copyFrom, so we do it
    // here)
    this->metric_type = index->metric_type;
    this->metric_arg = index->metric_arg;
    this->is_trained = index->is_trained;

    // Reset our internal storage and rebuild impl with updated metric
    resetIndex_(this->d);
    reset();

    if (index->ntotal > 0) {
        FAISS_THROW_IF_NOT_MSG(
                flatConfig_.storageType != NpuFlatStorageInt8,
                "copyFrom from float IndexFlat is not supported for INT8 "
                "NpuIndexFlat; use add_ex/search_ex with externally "
                "quantized int8 data");
        add(index->ntotal, index->get_xb());
    }
}

void NpuIndexFlat::copyTo(faiss::IndexFlat* index) const {
    FAISS_THROW_IF_NOT_MSG(index, "copyTo: index is null");
    FAISS_THROW_IF_NOT_FMT(
            index->d == this->d,
            "copyTo: dimension mismatch (src %d vs dst %d)",
            this->d,
            index->d);

    // Copy common Index fields
    index->metric_type = this->metric_type;
    index->metric_arg = this->metric_arg;
    index->is_trained = this->is_trained;

    // IndexFlat stores data in `codes` (bytes) with `code_size = d *
    // sizeof(float)`
    index->code_size = sizeof(float) * this->d;
    index->ntotal = this->ntotal;
    index->codes.resize((size_t)this->ntotal * (size_t)index->code_size);

    if (this->ntotal > 0) {
        reconstruct_n(0, this->ntotal, index->get_xb());
    }
}

void NpuIndexFlat::add(idx_t n, const float* x) {
    DeviceScope scope(flatConfig_.device);

    FAISS_THROW_IF_NOT_MSG(this->is_trained, "Index not trained");

    if (n == 0) {
        return;
    }

    // Basic validation
    FAISS_THROW_IF_NOT_MSG(n >= 0, "n must be >= 0");
    FAISS_THROW_IF_NOT_MSG(x, "x is null");
    FAISS_THROW_IF_NOT_MSG(
            flatConfig_.storageType != NpuFlatStorageInt8,
            "INT8 NpuIndexFlat requires add_ex with Int8 input data");
    setActiveNumericType_(NumericType::Float32);

    validateFlatConfig(flatConfig_);

    // Reserve upfront to reduce reallocations.
    resources_->initializeForDevice(flatConfig_.device);
    auto stream = resources_->getDefaultStream(flatConfig_.device);
    FAISS_ASSERT(flatData_);
    flatData_->reserve(this->ntotal + n, stream);

    // Explicitly use the generic paged add framework.
    addPaged_(n, x, nullptr);
}

void NpuIndexFlat::add_ex(idx_t n, const void* x, NumericType numeric_type) {
    if (numeric_type == NumericType::Float32) {
        add(n, static_cast<const float*>(x));
        return;
    }

    FAISS_THROW_IF_NOT_MSG(
            numeric_type == NumericType::Int8,
            "NpuIndexFlat supports only Float32 or Int8 input data");

    DeviceScope scope(flatConfig_.device);

    FAISS_THROW_IF_NOT_MSG(this->is_trained, "Index not trained");

    if (n == 0) {
        return;
    }

    FAISS_THROW_IF_NOT_MSG(n >= 0, "n must be >= 0");
    FAISS_THROW_IF_NOT_MSG(x, "x is null");
    if (hasActiveNumericType_) {
        setActiveNumericType_(NumericType::Int8);
    }

    validateFlatConfig(flatConfig_);

    resources_->initializeForDevice(flatConfig_.device);
    auto stream = resources_->getDefaultStream(flatConfig_.device);
    ensureInt8Data_(stream);
    FAISS_ASSERT(int8Data_);
    int8Data_->reserve(this->ntotal + n, stream);
    int8Data_->add(static_cast<const int8_t*>(x), n, stream);
    this->ntotal += n;
    if (!hasActiveNumericType_) {
        setActiveNumericType_(NumericType::Int8);
    }
}

void NpuIndexFlat::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params) const {
    FAISS_THROW_IF_NOT_MSG(
            !hasActiveNumericType_ ||
                    activeNumericType_ == NumericType::Float32,
            "INT8 NpuIndexFlat requires search_ex with Int8 input data");
    NpuIndex::search(n, x, k, distances, labels, params);
}

void NpuIndexFlat::search_ex(
        idx_t n,
        const void* x,
        NumericType numeric_type,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params) const {
    if (numeric_type == NumericType::Float32) {
        search(n, static_cast<const float*>(x), k, distances, labels, params);
        return;
    }

    FAISS_THROW_IF_NOT_MSG(
            numeric_type == NumericType::Int8,
            "NpuIndexFlat supports only Float32 or Int8 input data");

    DeviceScope scope(flatConfig_.device);
    FAISS_THROW_IF_NOT_MSG(this->is_trained, "Index not trained");
    FAISS_THROW_IF_NOT_MSG(n >= 0, "n must be >= 0");
    FAISS_THROW_IF_NOT_MSG(k > 0, "k must be > 0");

    if (n == 0) {
        return;
    }

    FAISS_THROW_IF_NOT_MSG(x, "x is null");
    FAISS_THROW_IF_NOT_MSG(distances, "distances is null");
    FAISS_THROW_IF_NOT_MSG(labels, "labels is null");
    FAISS_THROW_IF_NOT_MSG(
            !params, "INT8 NpuIndexFlat does not support SearchParameters yet");
    FAISS_THROW_IF_NOT_MSG(
            this->metric_type == METRIC_L2 ||
                    this->metric_type == METRIC_INNER_PRODUCT,
            "INT8 Flat supports METRIC_L2 and METRIC_INNER_PRODUCT");

    validateKSelect((int)k);

    // 空索引：与 CPU IndexFlat 语义对齐（label = -1；L2 用 FLT_MAX，IP 用
    // -FLT_MAX）， 而不是抛 "cannot search empty INT8 Flat index"。
    if (this->ntotal == 0) {
        fillEmptyIndexSearchResult(this->metric_type, n, k, distances, labels);
        return;
    }

    FAISS_THROW_IF_NOT_MSG(
            hasActiveNumericType_ && activeNumericType_ == NumericType::Int8,
            "INT8 NpuIndexFlat search requires an INT8 index");

    resources_->initializeForDevice(flatConfig_.device);
    auto stream = resources_->getDefaultStream(flatConfig_.device);

    // query一次性上传：batch拆分由INT8距离算子在kernel内完成
    // 避免重复支付H2D拷贝、norm计算与算子launch的固定开销
    auto queryDev = toDeviceTemporary<int8_t, 2>(
            resources_.get(),
            flatConfig_.device,
            const_cast<int8_t*>(static_cast<const int8_t*>(x)),
            stream,
            {n, (idx_t)this->d});

    const Half* queryNormsDev = nullptr;
    DeviceTensor<Half, 1, true> queryNormDev;
    if (this->metric_type == METRIC_INNER_PRODUCT) {
        std::vector<Half> queryNormHost = computeInt8QueryInvNorms(
                static_cast<const int8_t*>(x), n, this->d);
        queryNormDev = toDeviceTemporary<Half, 1>(
                resources_.get(),
                flatConfig_.device,
                queryNormHost.data(),
                stream,
                {(idx_t)queryNormHost.size()});
        queryNormsDev = queryNormDev.data();
    }

    FAISS_ASSERT(int8Data_);
    int8Data_->query(
            queryDev.data(),
            queryNormsDev,
            n,
            (int)k,
            this->metric_type,
            this->metric_arg,
            distances,
            labels,
            stream);
    normalizeMissingFlatResults(this->metric_type, n * k, distances, labels);
}

bool NpuIndexFlat::addImplRequiresIDs_() const {
    // Flat index does not store custom IDs in this minimal implementation.
    return false;
}

void NpuIndexFlat::addImpl_(idx_t n, const float* x, const idx_t* ids) {
    // Ensure resources are initialized for this device.
    DeviceScope scope(flatConfig_.device);
    resources_->initializeForDevice(flatConfig_.device);
    auto stream = resources_->getDefaultStream(flatConfig_.device);

    // We do not support add_with_ids in this minimal Flat index.
    FAISS_THROW_IF_NOT_MSG(!ids, "add_with_ids not supported");
    FAISS_THROW_IF_NOT_MSG(
            flatConfig_.storageType != NpuFlatStorageInt8,
            "INT8 NpuIndexFlat requires add_ex with Int8 input data");
    setActiveNumericType_(NumericType::Float32);

    FAISS_ASSERT(flatData_);
    flatData_->add(x, n, stream);
    this->ntotal += n;
}

void NpuIndexFlat::searchImpl_(
        idx_t n,
        const Half* x,
        int k,
        float* distances,
        idx_t* labels,
        const SearchParameters* /*params*/) const {
    // current device already set
    // n/k already validated
    // x points to device memory containing Half (fp16) data
    FAISS_THROW_IF_NOT_MSG(
            !hasActiveNumericType_ ||
                    activeNumericType_ == NumericType::Float32,
            "INT8 NpuIndexFlat requires search_ex with Int8 input data");
    validateKSelect((int)k);

    // 空索引：与 CPU IndexFlat 语义对齐（label = -1；L2 用 FLT_MAX，IP 用
    // -FLT_MAX）， 避免把从未写入的 topk 结果缓冲返回给调用方。
    if (this->ntotal == 0) {
        fillEmptyIndexSearchResult(this->metric_type, n, k, distances, labels);
        return;
    }

    DeviceScope scope(flatConfig_.device);
    resources_->initializeForDevice(flatConfig_.device);
    auto stream = resources_->getDefaultStream(flatConfig_.device);

    FAISS_ASSERT(flatData_);
    flatData_->query(x, n, (int)k, distances, labels, stream);
    normalizeMissingFlatResults(
            this->metric_type, n * (idx_t)k, distances, labels);
}

void NpuIndexFlat::reconstruct(idx_t key, float* out) const {
    DeviceScope scope(flatConfig_.device);
    resources_->initializeForDevice(flatConfig_.device);
    auto stream = resources_->getDefaultStream(flatConfig_.device);

    FAISS_THROW_IF_NOT_MSG(out, "out is null");
    FAISS_THROW_IF_NOT_FMT(
            key >= 0 && key < this->ntotal,
            "index %zd out of bounds (ntotal %zd)",
            key,
            this->ntotal);

    if (hasActiveNumericType_ && activeNumericType_ == NumericType::Int8) {
        FAISS_ASSERT(int8Data_);
        int8Data_->reconstruct(key, 1, out, stream);
    } else {
        FAISS_ASSERT(flatData_);
        flatData_->reconstruct(key, 1, out, stream);
    }
}

void NpuIndexFlat::reconstruct_batch(idx_t n, const idx_t* keys, float* out)
        const {
    DeviceScope scope(flatConfig_.device);
    resources_->initializeForDevice(flatConfig_.device);
    auto stream = resources_->getDefaultStream(flatConfig_.device);

    FAISS_THROW_IF_NOT_MSG(n >= 0, "n must be >= 0");
    if (n == 0) {
        return;
    }
    FAISS_THROW_IF_NOT_MSG(keys, "keys is null");
    FAISS_THROW_IF_NOT_MSG(out, "out is null");

    // Validate keys first for clearer error messages.
    for (idx_t i = 0; i < n; ++i) {
        FAISS_THROW_IF_NOT_FMT(
                keys[i] >= 0 && keys[i] < this->ntotal,
                "index %zd out of bounds (ntotal %zd)",
                keys[i],
                this->ntotal);
    }

    if (hasActiveNumericType_ && activeNumericType_ == NumericType::Int8) {
        FAISS_ASSERT(int8Data_);
        int8Data_->reconstruct_batch(n, keys, out, stream);
    } else {
        FAISS_ASSERT(flatData_);
        flatData_->reconstruct_batch(n, keys, out, stream);
    }
}

void NpuIndexFlat::reconstruct_n(idx_t i0, idx_t n, float* out) const {
    FAISS_THROW_IF_NOT_MSG(n >= 0, "n must be >= 0");
    if (n == 0) {
        return;
    }

    DeviceScope scope(flatConfig_.device);
    resources_->initializeForDevice(flatConfig_.device);
    auto stream = resources_->getDefaultStream(flatConfig_.device);

    FAISS_THROW_IF_NOT_MSG(out, "out is null");
    FAISS_THROW_IF_NOT_FMT(
            i0 >= 0 && i0 + n <= this->ntotal,
            "range [%zd,%zd) out of bounds (ntotal %zd)",
            i0,
            i0 + n,
            this->ntotal);

    if (hasActiveNumericType_ && activeNumericType_ == NumericType::Int8) {
        FAISS_ASSERT(int8Data_);
        int8Data_->reconstruct(i0, n, out, stream);
    } else {
        FAISS_ASSERT(flatData_);
        flatData_->reconstruct(i0, n, out, stream);
    }
}

size_t NpuIndexFlat::getNumVecs() const {
    return this->ntotal;
}

/**********************************************************
 * NpuIndexFlatL2 implementation
 **********************************************************/

NpuIndexFlatL2::NpuIndexFlatL2(
        NpuResourcesProvider* provider,
        faiss::IndexFlatL2* index,
        NpuIndexFlatConfig config)
        : NpuIndexFlat(provider, index, config) {}

NpuIndexFlatL2::NpuIndexFlatL2(
        std::shared_ptr<NpuResources> resources,
        faiss::IndexFlatL2* index,
        NpuIndexFlatConfig config)
        : NpuIndexFlat(std::move(resources), index, config) {}

NpuIndexFlatL2::NpuIndexFlatL2(
        NpuResourcesProvider* provider,
        int dims,
        NpuIndexFlatConfig config)
        : NpuIndexFlat(provider, dims, faiss::METRIC_L2, config) {}

NpuIndexFlatL2::NpuIndexFlatL2(
        std::shared_ptr<NpuResources> resources,
        int dims,
        NpuIndexFlatConfig config)
        : NpuIndexFlat(std::move(resources), dims, faiss::METRIC_L2, config) {}

void NpuIndexFlatL2::copyFrom(faiss::IndexFlat* index) {
    FAISS_THROW_IF_NOT_MSG(
            index->metric_type == metric_type,
            "Cannot copy a NpuIndexFlatL2 from an index of "
            "different metric_type");
    NpuIndexFlat::copyFrom(index);
}

void NpuIndexFlatL2::copyTo(faiss::IndexFlat* index) {
    FAISS_THROW_IF_NOT_MSG(
            index->metric_type == metric_type,
            "Cannot copy a NpuIndexFlatL2 to an index of "
            "different metric_type");
    NpuIndexFlat::copyTo(index);
}

/**********************************************************
 * NpuIndexFlatIP implementation
 **********************************************************/

NpuIndexFlatIP::NpuIndexFlatIP(
        NpuResourcesProvider* provider,
        faiss::IndexFlatIP* index,
        NpuIndexFlatConfig config)
        : NpuIndexFlat(provider, index, config) {}

NpuIndexFlatIP::NpuIndexFlatIP(
        std::shared_ptr<NpuResources> resources,
        faiss::IndexFlatIP* index,
        NpuIndexFlatConfig config)
        : NpuIndexFlat(std::move(resources), index, config) {}

NpuIndexFlatIP::NpuIndexFlatIP(
        NpuResourcesProvider* provider,
        int dims,
        NpuIndexFlatConfig config)
        : NpuIndexFlat(provider, dims, faiss::METRIC_INNER_PRODUCT, config) {}

NpuIndexFlatIP::NpuIndexFlatIP(
        std::shared_ptr<NpuResources> resources,
        int dims,
        NpuIndexFlatConfig config)
        : NpuIndexFlat(
                  std::move(resources),
                  dims,
                  faiss::METRIC_INNER_PRODUCT,
                  config) {}

void NpuIndexFlatIP::copyFrom(faiss::IndexFlat* index) {
    FAISS_THROW_IF_NOT_MSG(
            index->metric_type == metric_type,
            "Cannot copy a NpuIndexFlatIP from an index of "
            "different metric_type");
    NpuIndexFlat::copyFrom(index);
}

void NpuIndexFlatIP::copyTo(faiss::IndexFlat* index) {
    FAISS_THROW_IF_NOT_MSG(
            index->metric_type == metric_type,
            "Cannot copy a NpuIndexFlatIP to an index of "
            "different metric_type");
    NpuIndexFlat::copyTo(index);
}

} // namespace npu
} // namespace faiss
