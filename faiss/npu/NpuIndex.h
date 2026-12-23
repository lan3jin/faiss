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

#include <faiss/Index.h>
#include <faiss/npu/NpuResources.h>
#include <faiss/npu/utils/Float16.h>
#include <faiss/npu/utils/NpuLogCfg.h>

#include <memory>

namespace faiss {
namespace npu {

/// Base configuration for NPU indices.
///
/// Minimal setup only requires selecting a target `device`.
struct NpuIndexConfig {
    /// NPU device id for this index.
    int device = 0;

    /// Runtime log configuration copied into the index at construction.
    NpuLogCfg log = cfg;
};

/// Base class for NPU indices.
///
/// Responsibilities:
/// - Own shared `NpuResources` and store per-index configuration (e.g.,
/// device).
/// - Provide a common place for future host/device input handling and paging.
class NpuIndex : public faiss::Index {
   public:
    NpuIndex(
            std::shared_ptr<NpuResources> resources,
            int dims,
            faiss::MetricType metric,
            float metricArg,
            NpuIndexConfig config);

    ~NpuIndex() override = default;

    /// Returns the device that this index is resident on
    int getDevice() const;

    /// Returns a copy of this index's runtime logging configuration.
    /// Changes to the copy take effect only after calling setLogCfg().
    NpuLogCfg getLogCfg() const;

    /// Replaces this index's runtime logging configuration.
    virtual void setLogCfg(const NpuLogCfg& log);

    /// Returns a reference to our NpuResources object that manages memory,
    /// stream and handle resources on the NPU
    std::shared_ptr<NpuResources> getResources();

    /// Set the minimum data size for searches (in bytes) for which we use
    /// CPU -> NPU paging
    void setMinPagingSize(size_t size);

    /// Returns the current minimum data size for paged searches
    size_t getMinPagingSize() const;

    /// `x` can be resident on the CPU; copies are performed as needed
    /// Handles paged adds if the add set is too large; calls addImpl_
    void add(idx_t n, const float* x) override;

    /// `x` and `ids` can be resident on the CPU; copies are performed as needed
    /// Handles paged adds if the add set is too large; calls addImpl_
    void add_with_ids(idx_t n, const float* x, const idx_t* ids) override;

    /// `x` and `labels` can be resident on the CPU; copies are performed as
    /// needed
    void assign(idx_t n, const float* x, idx_t* labels, idx_t k = 1)
            const override;

    /// `x`, `distances` and `labels` can be resident on the CPU; copies are
    /// performed as needed
    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    /// `x`, `distances` and `labels` and `recons` can be resident on the CPU;
    /// copies are performed as needed
    void search_and_reconstruct(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            float* recons,
            const SearchParameters* params = nullptr) const override;

    /// Generic implementation based on reconstruct().
    void compute_residual(const float* x, float* residual, idx_t key)
            const override;

    /// Generic implementation based on reconstruct().
    void compute_residual_n(
            idx_t n,
            const float* xs,
            float* residuals,
            const idx_t* keys) const override;

   protected:
    /// Copy what we need from the CPU equivalent
    void copyFrom(const faiss::Index* index);

    /// Copy what we have to the CPU equivalent
    void copyTo(faiss::Index* index) const;

    /// Does addImpl_ require IDs? If so, and no IDs are provided, we will
    /// generate them sequentially based on the order in which the IDs are added
    virtual bool addImplRequiresIDs_() const = 0;

    /// Overridden to actually perform the add
    /// All data is guaranteed to be resident on our device
    virtual void addImpl_(idx_t n, const float* x, const idx_t* ids) = 0;

    /// Overridden to actually perform the search
    /// All data is guaranteed to be resident on our device
    /// For NPU, `x` points to device memory containing Half (fp16) data.
    virtual void searchImpl_(
            idx_t n,
            const Half* x,
            int k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params) const = 0;

   protected:
    /// Handles paged adds if the add set is too large, passes to
    /// addImpl_ to actually perform the add for the current page
    void addPaged_(idx_t n, const float* x, const idx_t* ids);

    /// Calls addImpl_ for a single page of NPU-resident data
    void addPage_(idx_t n, const float* x, const idx_t* ids);

    /// Calls searchImpl_ for a single page of NPU-resident data
    void searchNonPaged_(
            idx_t n,
            const float* x,
            int k,
            float* outDistancesData,
            idx_t* outIndicesData,
            const SearchParameters* params) const;

    /// Calls searchImpl_ for a single page of NPU-resident data,
    /// handling paging of the data and copies from the CPU
    void searchFromCpuPaged_(
            idx_t n,
            const float* x,
            int k,
            float* outDistancesData,
            idx_t* outIndicesData,
            const SearchParameters* params) const;

   protected:
    /// Manages streams, memory pools and scratch memory for devices
    std::shared_ptr<NpuResources> resources_;

    /// Our configuration options
    const NpuIndexConfig config_;

    /// Runtime log configuration used by this index and its implementation.
    NpuLogCfg logCfg_;

    /// Size above which we page copies from the CPU to NPU
    size_t minPagedSize_;
};

/// If the given index is an NPU index, this returns the index instance
NpuIndex* tryCastNpuIndex(faiss::Index* index);

/// Is the given index instance an NPU index?
bool isNpuIndex(faiss::Index* index);

/// Does the given CPU index instance have a corresponding NPU implementation?
bool isNpuIndexImplemented(faiss::Index* index);

} // namespace npu
} // namespace faiss
