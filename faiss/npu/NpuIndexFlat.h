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
 * Minimal NPU IndexFlat (wrapper).
 *
 * For minimal usability:
 * - vectors are stored on NPU device memory
 * - search is a CPU fallback implemented in FlatIndex
 */

#pragma once

#include <faiss/Index.h>
#include <faiss/IndexFlat.h>
#include <faiss/npu/NpuIndex.h>
#include <faiss/npu/impl/FlatIndex.h>
#include <faiss/npu/impl/Int8FlatIndex.h>

#include <memory>

namespace faiss {
namespace npu {

enum NpuFlatStorageType {
    NpuFlatStorageFloat16 = 0,
    NpuFlatStorageInt8 = 1,
};

/// Configuration for the NPU Flat index (minimal version).
struct NpuIndexFlatConfig : public NpuIndexConfig {
    /// Storage/computation backend for Flat data.
    ///
    /// Float16 is the default and the only float storage path supported by
    /// search. Int8 keeps compatibility with explicit INT8-only configuration.
    /// Independent of this field, INT8 input is selected by passing
    /// NumericType::Int8 to add_ex/search_ex; Python add/search dispatches to
    /// those paths automatically for np.int8 arrays.
    NpuFlatStorageType storageType = NpuFlatStorageFloat16;

    /// Memory space for storing vectors on device.
    ///
    /// Note: currently only `MemorySpace::Device` is supported in the NPU
    /// implementation.
    MemorySpace memorySpace = MemorySpace::Device;
};

/// NPU Flat index, exposed with the `faiss::Index` interface.
class NpuIndexFlat : public NpuIndex {
   public:
    /// Construct from a pre-existing faiss::IndexFlat instance, copying
    /// data over to the given NPU
    NpuIndexFlat(
            NpuResourcesProvider* provider,
            const faiss::IndexFlat* index,
            NpuIndexFlatConfig config = NpuIndexFlatConfig());

    NpuIndexFlat(
            std::shared_ptr<NpuResources> resources,
            const faiss::IndexFlat* index,
            NpuIndexFlatConfig config = NpuIndexFlatConfig());

    /// Creates an empty Flat index.
    NpuIndexFlat(
            NpuResourcesProvider* provider,
            int dims,
            MetricType metric,
            NpuIndexFlatConfig config = NpuIndexFlatConfig());

    NpuIndexFlat(
            std::shared_ptr<NpuResources> resources,
            int dims,
            MetricType metric,
            NpuIndexFlatConfig config = NpuIndexFlatConfig());

    ~NpuIndexFlat() override = default;

    /// Initializes this NPU index from a CPU `faiss::IndexFlat`.
    /// Overwrites all existing data in this instance.
    void copyFrom(const faiss::IndexFlat* index);

    /// Copies this NPU index into a CPU `faiss::IndexFlat`.
    /// Overwrites all existing data in `index`.
    void copyTo(faiss::IndexFlat* index) const;

    /// Returns the number of vectors we contain.
    size_t getNumVecs() const;

    /// Clears all vectors from this index.
    void reset() override;

    /// Flat indexes do not require training.
    void train(idx_t n, const float* x) override;

    /// Adds vectors to the index.
    void add(idx_t n, const float* x) override;

    /// Adds vectors with an explicit input numeric type.
    void add_ex(idx_t n, const void* x, NumericType numeric_type) override;

    /// Searches the index.
    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    /// Searches with an explicit input numeric type.
    void search_ex(
            idx_t n,
            const void* x,
            NumericType numeric_type,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    /// Reconstructs one vector (writes to host memory).
    void reconstruct(idx_t key, float* out) const override;

    /// Reconstructs a range of vectors (writes to host memory).
    void reconstruct_n(idx_t i0, idx_t n, float* out) const override;

    /// Batch reconstruction method (writes to host memory).
    void reconstruct_batch(idx_t n, const idx_t* keys, float* out)
            const override;

    /// Returns internal FP FlatIndex (for future NPU kernel
    /// paths/optimizations).
    inline FlatIndex* getNpuData() {
        return flatData_.get();
    }

   protected:
    void resetIndex_(int dims);

    /// Flat index does not require IDs as there is no storage available for
    /// them
    bool addImplRequiresIDs_() const override;
    void addImpl_(idx_t n, const float* x, const idx_t* ids) override;
    void searchImpl_(
            idx_t n,
            const Half* x,
            int k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params) const override;

   private:
    void setActiveNumericType_(NumericType numericType);
    void ensureInt8Data_(aclrtStream stream);

    NpuIndexFlatConfig flatConfig_;
    std::unique_ptr<FlatIndex> flatData_;
    std::unique_ptr<Int8FlatIndex> int8Data_;
    bool hasActiveNumericType_ = false;
    NumericType activeNumericType_ = NumericType::Float32;
};

/// Convenience wrapper for L2.
class NpuIndexFlatL2 : public NpuIndexFlat {
   public:
    /// Construct from a pre-existing faiss::IndexFlatL2 instance, copying
    /// data over to the given NPU
    NpuIndexFlatL2(
            NpuResourcesProvider* provider,
            faiss::IndexFlatL2* index,
            NpuIndexFlatConfig config = NpuIndexFlatConfig());

    NpuIndexFlatL2(
            std::shared_ptr<NpuResources> resources,
            faiss::IndexFlatL2* index,
            NpuIndexFlatConfig config = NpuIndexFlatConfig());

    /// Construct an empty instance that can be added to
    NpuIndexFlatL2(
            NpuResourcesProvider* provider,
            int dims,
            NpuIndexFlatConfig config = NpuIndexFlatConfig());

    NpuIndexFlatL2(
            std::shared_ptr<NpuResources> resources,
            int dims,
            NpuIndexFlatConfig config = NpuIndexFlatConfig());

    /// Initialize ourselves from the given CPU index; will overwrite
    /// all data in ourselves
    void copyFrom(faiss::IndexFlat* index);

    /// Copy ourselves to the given CPU index; will overwrite all data
    /// in the index instance
    void copyTo(faiss::IndexFlat* index);
};

/// Convenience wrapper for inner product (IP).
class NpuIndexFlatIP : public NpuIndexFlat {
   public:
    /// Construct from a pre-existing faiss::IndexFlatIP instance, copying
    /// data over to the given NPU
    NpuIndexFlatIP(
            NpuResourcesProvider* provider,
            faiss::IndexFlatIP* index,
            NpuIndexFlatConfig config = NpuIndexFlatConfig());

    NpuIndexFlatIP(
            std::shared_ptr<NpuResources> resources,
            faiss::IndexFlatIP* index,
            NpuIndexFlatConfig config = NpuIndexFlatConfig());

    /// Construct an empty instance that can be added to
    NpuIndexFlatIP(
            NpuResourcesProvider* provider,
            int dims,
            NpuIndexFlatConfig config = NpuIndexFlatConfig());

    NpuIndexFlatIP(
            std::shared_ptr<NpuResources> resources,
            int dims,
            NpuIndexFlatConfig config = NpuIndexFlatConfig());

    /// Initialize ourselves from the given CPU index; will overwrite
    /// all data in ourselves
    void copyFrom(faiss::IndexFlat* index);

    /// Copy ourselves to the given CPU index; will overwrite all data
    /// in the index instance
    void copyTo(faiss::IndexFlat* index);
};

} // namespace npu
} // namespace faiss
