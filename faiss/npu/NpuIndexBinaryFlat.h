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

#include <faiss/IndexBinaryFlat.h>
#include <faiss/npu/NpuIndex.h>
#include <faiss/npu/NpuResources.h>
#include <faiss/npu/impl/BinaryFlatIndex.h>

#include <memory>

namespace faiss {
namespace npu {

/// Configuration for the NPU BinaryFlat index.
struct NpuIndexBinaryFlatConfig : public NpuIndexConfig {
    /// Memory space for vectors (only `MemorySpace::Device` is supported).
    MemorySpace memorySpace = MemorySpace::Device;
};

/// An NPU version of IndexBinaryFlat for brute-force comparison of bit vectors
/// via Hamming distance.
class NpuIndexBinaryFlat : public IndexBinary {
   public:
    /// Construct from a pre-existing faiss::IndexBinaryFlat instance, copying
    /// data over to the given NPU.
    NpuIndexBinaryFlat(
            NpuResourcesProvider* provider,
            const faiss::IndexBinaryFlat* index,
            NpuIndexBinaryFlatConfig config = NpuIndexBinaryFlatConfig());

    /// Construct an empty instance that can be added to.
    NpuIndexBinaryFlat(
            NpuResourcesProvider* provider,
            int dims,
            NpuIndexBinaryFlatConfig config = NpuIndexBinaryFlatConfig());

    ~NpuIndexBinaryFlat() override = default;

    /// Returns the device that this index is resident on.
    int getDevice() const;

    /// Returns this index's runtime logging configuration.
    NpuLogCfg getLogCfg() const;

    /// Replaces this index's runtime logging configuration. The mask is atomic
    /// and may be changed while index operations are running.
    void setLogCfg(const NpuLogCfg& log);

    /// Returns a reference to our NpuResources object that manages memory,
    /// stream and handle resources on the NPU.
    std::shared_ptr<NpuResources> getResources();

    /// Initialize ourselves from the given CPU index; will overwrite
    /// all data in ourselves.
    void copyFrom(const faiss::IndexBinaryFlat* index);

    /// Copy ourselves to the given CPU index; will overwrite all data
    /// in the index instance.
    void copyTo(faiss::IndexBinaryFlat* index) const;

    void add(faiss::idx_t n, const uint8_t* x) override;

    void reset() override;

    void reconstruct(faiss::idx_t key, uint8_t* recons) const override;

    void search(
            idx_t n,
            const uint8_t* x,
            idx_t k,
            int32_t* distances,
            faiss::idx_t* labels,
            const faiss::SearchParameters* params = nullptr) const override;

    /// Float-query search against the binary database. `distances` gets the
    /// raw similarity scores (larger = more similar), `labels` the vector
    /// ids (-1 for unfilled slots). Not an overload of `search` because
    /// IndexBinary's dispatch assumes uint8 queries and int32 distances.
    void searchFloat(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            faiss::idx_t* labels) const;

   protected:
    /// Paged search for large CPU-resident inputs.
    void searchFromCpuPaged_(
            idx_t n,
            const uint8_t* x,
            int k,
            int32_t* outDistancesData,
            idx_t* outIndicesData) const;

    void searchNonPaged_(
            idx_t n,
            const uint8_t* x,
            int k,
            int32_t* outDistancesData,
            idx_t* outIndicesData) const;

    /// Converts one batch of float queries to fp16 and runs it; outputs
    /// are host pointers.
    void searchFloatBatch_(
            idx_t n,
            const float* x,
            int k,
            float* distances,
            idx_t* labels) const;

    /// Manages streams, operator handles and scratch memory for devices.
    std::shared_ptr<NpuResources> resources_;

    /// Configuration options.
    const NpuIndexBinaryFlatConfig binaryFlatConfig_;

    /// Shared by this index and its implementation object.
    NpuLogCfg logCfg_;

    /// Holds our NPU data containing the list of vectors.
    std::unique_ptr<BinaryFlatIndex> data_;
};

} // namespace npu
} // namespace faiss
