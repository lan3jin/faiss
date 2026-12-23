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
#include <faiss/MetricType.h>
#include <faiss/npu/NpuResources.h>
#include <faiss/npu/utils/DeviceTensor.h>
#include <faiss/npu/utils/DeviceVector.h>

#include <memory>
#include <vector>

namespace faiss {
struct InvertedLists;
}

namespace faiss {
namespace npu {

/// Indices storage options for NPU IVF indices.
/// Matches the semantics used in the faiss GPU implementation.
enum IndicesOptions {
    INDICES_64_BIT = 0, // store 64-bit indices
    INDICES_32_BIT = 1, // store 32-bit indices
    INDICES_IVF = 2,    // store in IVF list (no separate index storage)
};

class NpuResources;

/// Base class for NPU IVF index implementations.
///
/// Manages the inverted lists, IVF centroids, and common utilities
/// (list info sync, coarse quantizer search). Subclasses (IVFPQ, etc.)
/// provide the specific encoding and search logic.
class IVFBase {
   public:
    IVFBase(NpuResources* resources,
            int dim,
            idx_t nlist,
            faiss::MetricType metric,
            float metricArg,
            bool interleavedLayout,
            bool useResidual,
            IndicesOptions indicesOptions,
            MemorySpace space);

    virtual ~IVFBase();

    /// Pre-allocate memory for the inverted lists for the given number of
    /// vectors.
    virtual void reserveMemory(idx_t numVecs);

    /// Clear all inverted lists.
    virtual void reset();

    /// Return the vector dimension.
    idx_t getDim() const;

    /// Reclaim unused device memory. Returns bytes reclaimed.
    virtual size_t reclaimMemory();

    /// Return the number of inverted lists.
    idx_t getNumLists() const;

    /// Return the number of vectors in a given list.
    virtual idx_t getListLength(idx_t listId) const;

    /// Return the vector IDs in a given list.
    virtual std::vector<idx_t> getListIndices(idx_t listId) const;

    /// Return raw vector data (in NPU or CPU format) for a given list.
    virtual std::vector<uint8_t> getListVectorData(idx_t listId, bool npuFormat)
            const;

    /// Copy inverted list data from a CPU IndexIVF.
    virtual void copyInvertedListsFrom(const InvertedLists* ivf);

    /// Copy inverted list data to a CPU IndexIVF.
    virtual void copyInvertedListsTo(InvertedLists* ivf);

    /// Update the coarse centroids reference on the device.
    virtual void updateQuantizer(Index* quantizer);

    /// Set IVF centroids (coarse quantizer) from host data.
    virtual void setIVFCentroids(const float* centroids, idx_t nlist);

   protected:
    /// Return the number of bytes per encoded vector (subclass-specific).
    virtual size_t getCodeSize_() const = 0;

    /// Reclaim unused device memory of subclass-owned per-list data storage.
    /// Returns bytes reclaimed.
    virtual size_t reclaimListDataMemory_(aclrtStream stream) {
        return 0;
    }

    /// Return the device pointer of the first data block of a list's encoded
    /// vector storage (nullptr when the list has no blocks). Used to build
    /// the device-side per-list data pointer table.
    virtual void* getListDataPointer_(idx_t listId) const {
        return nullptr;
    }

    /// Copy a single list's encoded vector data from a CPU InvertedLists into
    /// subclass-owned storage. Label storage is handled by the caller.
    virtual void copyListCodesFrom_(
            const InvertedLists* ivf,
            idx_t listId,
            aclrtStream stream) {}

    /// Copy a list's encoded vector data from subclass-owned storage to a
    /// host buffer. Returns the number of bytes actually copied.
    virtual size_t copyListDataTo_(
            idx_t listId,
            uint8_t* dest,
            size_t bytes,
            aclrtStream stream) const {
        (void)listId;
        (void)dest;
        (void)bytes;
        (void)stream;
        return 0;
    }

    /// Recompute device address spans (subclass hooks extend this).
    virtual void refreshBaseSpans_();

    /// Run the coarse quantizer on the device to select the top-nprobe lists.
    void searchCoarseQuantizer_(
            Index* coarseQuantizer,
            int nprobe,
            Tensor<float, 2, true>& vecs,
            Tensor<float, 2, true>& distances,
            Tensor<idx_t, 2, true>& indices,
            Tensor<float, 3, true>* residuals,
            Tensor<float, 3, true>* centroids);

    /// Sync list lengths and pointers to the device for all lists.
    void updateDeviceListInfo_(aclrtStream stream);

    /// Sync list info for a subset of lists (e.g., after incremental add).
    void updateDeviceListInfo_(
            const std::vector<idx_t>& listIds,
            aclrtStream stream);

    idx_t* getDeviceListIndicesData_(idx_t listId) const;

   protected:
    /// NPU resources (streams, memory manager, etc.).
    NpuResources* resources_;

    /// Distance metric (L2 or IP).
    faiss::MetricType metric_;
    float metricArg_;

    /// Vector dimensionality.
    const int dim_;

    /// Number of inverted lists.
    const idx_t numLists_;

    /// Whether to use residual vectors (x - centroid) for encoding.
    bool useResidual_;

    /// IVF centroids on device [nlist, dim].
    DeviceTensor<float, 2, true> ivfCentroids_;

    /// IVF centroids on host [nlist, dim], used to prepare residual queries.
    std::vector<float> ivfCentroidsHost_;

    /// Whether interleaved layout is used (stub, always false).
    bool interleavedLayout_;

    /// How indices are stored.
    const IndicesOptions indicesOptions_;

    /// Memory space for data allocation.
    const MemorySpace space_;

    /// Device on which this impl and its auxiliary streams were created.
    const int device_;

    /// Device-side pointers to each list's data buffer.
    DeviceVector<void*> deviceListDataPointers_;

    /// Device-side pointers to each list's index buffer.
    DeviceVector<void*> deviceListIndexPointers_;

    /// Device-side list lengths.
    DeviceVector<idx_t> deviceListLengths_;

    /// Maximum list length across all lists.
    idx_t maxListLength_;

    /// Precomputed squared-norm of each centroid (for L2 distance).
    DeviceVector<float> centroidsSqrSum_;

    std::vector<float> centroidsSqrSumHost_;

    /// Number of vectors per list.
    std::vector<size_t> listVecNum_;

    /// Per-list index (label) storage.
    std::vector<std::unique_ptr<DeviceVector<idx_t>>> deviceListIndices_;

    /// Bulk-imported label slabs. These avoid one device allocation per list
    /// when copying a large CPU IVF index to NPU.
    std::vector<std::unique_ptr<DeviceVector<idx_t>>> deviceListIndexSlabs_;
    std::vector<idx_t*> deviceListIndexPointersHost_;

    /// Materialize owned per-list label storage on first mutation.
    DeviceVector<idx_t>& getOrCreateDeviceListIndices_(
            idx_t listId,
            aclrtStream stream);

    std::vector<std::vector<idx_t>> listOffsetToUserIndex_;

    /// AICPU stream for topk operators (separate from aicore stream).
    aclrtStream streamAicpu_;
    bool streamAicpuInitialized_;

    /// Initialize the AICPU stream.
    bool initStreamAicpu_();
};

} // namespace npu
} // namespace faiss
