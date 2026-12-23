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

#pragma once

#include <faiss/Clustering.h>
#include <faiss/IndexIVF.h>
#include <faiss/npu/NpuIndex.h>
#include <faiss/npu/NpuIndexFlat.h>
#include <faiss/npu/impl/IVFBase.h>
#include <memory>
#include <vector>

namespace faiss {
namespace npu {

class IVFBase;

/// Configuration options for NPU IVF indices.
struct NpuIndexIVFConfig : public NpuIndexConfig {
    /// Memory space for IVF data (Device or Host).
    MemorySpace memorySpace = MemorySpace::Device;

    /// How indices are stored in the inverted lists.
    IndicesOptions indicesOptions = INDICES_64_BIT;

    /// Whether to allow the coarse quantizer to remain on the CPU.
    /// When true, the coarse quantizer runs on CPU instead of being
    /// copied to the device.
    bool allowCpuCoarseQuantizer = false;
};

/// IVF (Inverted File) index for the NPU.
/// Provides the base for IVF-flat, IVF-PQ, and other IVF variants.
class NpuIndexIVF : public NpuIndex, public IndexIVFInterface {
   public:
    /// Constructs a new instance with an empty flat quantizer.
    NpuIndexIVF(
            NpuResourcesProvider* provider,
            int dims,
            faiss::MetricType metric,
            float metricArg,
            idx_t nlist,
            NpuIndexIVFConfig config = NpuIndexIVFConfig());

    /// Constructs a new instance with a provided coarse quantizer.
    NpuIndexIVF(
            NpuResourcesProvider* provider,
            Index* coarseQuantizer,
            int dims,
            faiss::MetricType metric,
            float metricArg,
            idx_t nlist,
            NpuIndexIVFConfig config = NpuIndexIVFConfig());

    ~NpuIndexIVF() override;

   private:
    /// Shared initialization logic.
    void init_();

   public:
    /// Copy data from a CPU IndexIVF into this NPU index.
    void copyFrom(const faiss::IndexIVF* index);

    /// Copy data from this NPU index to a CPU IndexIVF.
    void copyTo(faiss::IndexIVF* index) const;

    /// Update the coarse quantizer on the device (pure virtual, must be
    /// overridden by subclasses to update variant-specific data).
    virtual void updateQuantizer() = 0;

    /// Return the number of inverted lists.
    virtual idx_t getNumLists() const;

    /// Return the number of vectors in a given list.
    virtual idx_t getListLength(idx_t listId) const;

    /// Return raw vector data for a given list.
    virtual std::vector<uint8_t> getListVectorData(
            idx_t listId,
            bool npuFormat = false) const;

    /// Return indices for a given list.
    virtual std::vector<idx_t> getListIndices(idx_t listId) const;

    /// Search with pre-assigned coarse quantization centroids/distances.
    void search_preassigned(
            idx_t n,
            const float* x,
            idx_t k,
            const idx_t* assign,
            const float* centroid_dis,
            float* distances,
            idx_t* labels,
            bool store_pairs,
            const SearchParametersIVF* params = nullptr,
            IndexIVFStats* stats = nullptr) const override;

    /// Range search with pre-assigned coarse quantization results.
    void range_search_preassigned(
            idx_t nx,
            const float* x,
            float radius,
            const idx_t* keys,
            const float* coarse_dis,
            RangeSearchResult* result,
            bool store_pairs = false,
            const IVFSearchParameters* params = nullptr,
            IndexIVFStats* stats = nullptr) const override;

    /// Train the coarse quantizer.
    void train(idx_t n, const float* x) override;

   protected:
    /// Extract nprobe from the search parameters or fall back to the default.
    int getCurrentNProbe_(const SearchParameters* params) const;

    /// Validate IVF configuration settings.
    void verifyIVFSettings_() const;

    /// Do our indices require IDs?
    bool addImplRequiresIDs_() const override;

    /// Train the coarse quantizer on the given data.
    virtual void trainQuantizer_(idx_t n, const float* x);

    /// Replace the coarse quantizer's contents with [nlist, d] host centroids.
    void setCoarseCentroids_(const std::vector<float>& centroids);

    /// Add vectors: coarse quantize and store in inverted lists.
    void addImpl_(idx_t n, const float* x, const idx_t* ids) override;

    /// Search: IVF flow using the base index (coarse quantizer + IVF lists).
    void searchImpl_(
            idx_t n,
            const Half* x,
            int k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params) const override;

   protected:
    /// Our IVF configuration.
    const NpuIndexIVFConfig ivfConfig_;

    /// The underlying IVF base impl (owns inverted lists and centroids).
    std::shared_ptr<IVFBase> baseIndex_;
};

} // namespace npu
} // namespace faiss
