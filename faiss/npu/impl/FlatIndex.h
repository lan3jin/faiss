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
#include <faiss/npu/impl/Distance.h>
#include <faiss/npu/impl/IndexUtils.h>
#include <faiss/npu/impl/SelectK.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/DeviceVector.h>
#include <faiss/npu/utils/Float16.h>
#include <faiss/npu/utils/MathUtils.h>
#include <faiss/npu/utils/NpuLogCfg.h>
#include <faiss/npu/utils/Tensor.h>

#include <array>
#include <memory>
#include <vector>

namespace faiss {
namespace npu {

// Forward declaration
class DistanceFlatIPCalculator;

/// Internal Flat index data structure for NPU.
class FlatIndex {
   public:
    /// Creates an empty FlatIndex.
    FlatIndex(
            NpuResources* resources,
            int dim,
            bool useFloat16,
            MemorySpace space,
            MetricType metric,
            const NpuLogCfg* logCfg = nullptr);

    /// Whether or not this flat index primarily stores data in float16.
    bool getUseFloat16() const;

    /// Returns the number of vectors in the index.
    idx_t getSize() const;

    /// Returns the dimensionality of the vectors.
    int getDim() const;

    /// Reserve storage that can contain at least this many vectors.
    void reserve(idx_t numVecs, aclrtStream stream);

    /// Query entry that consumes device queries (fp16). Per-batch sizing on
    /// device is controlled by `searchBatchSizes_`.
    virtual void query(
            const Half* queriesDev,
            idx_t nq,
            int k,
            float* outDistances,
            idx_t* outLabels,
            aclrtStream stream) const;

    /// Reconstructs vectors in range [start, start+n) into host memory.
    void reconstruct(idx_t start, idx_t n, float* out, aclrtStream stream)
            const;

    /// Reconstructs vectors for an explicit list of ids (writes to host
    /// memory). Output is packed row-major as [n, dim].
    void reconstruct_batch(
            idx_t n,
            const idx_t* keys,
            float* out,
            aclrtStream stream) const;

    /// Adds vectors to the index (input is float32; stored as fp16 or fp32
    /// based on useFloat16_, row-major).
    void add(const float* x, idx_t n, aclrtStream stream);

    /// Clears all vectors and releases storage.
    void reset();

    /// Block size (max vectors per block) for `rawData16Blocks_` or
    /// `rawData32Blocks_`.
    idx_t getBlockSize() const {
        return blockSize_;
    }

    /// Number of allocated blocks.
    size_t getNumBlocks() const {
        if (useFloat16_) {
            return rawData16Blocks_.size();
        } else {
            return rawData32Blocks_.size();
        }
    }

    /// Number of allocated norm blocks. Intended for focused tests.
    size_t getNormBlockCount() const {
        return normsBlocks_.size();
    }

    /// Whether a given norm block exists.
    bool hasNormBlock(size_t block) const {
        return block < normsBlocks_.size() && normsBlocks_[block] != nullptr;
    }

    /// Size of a given norm block in elements.
    size_t getNormBlockSize(size_t block) const {
        FAISS_THROW_IF_NOT_FMT(
                block < normsBlocks_.size() && normsBlocks_[block] != nullptr,
                "norm block %zu is not available",
                block);
        return normsBlocks_[block]->size();
    }

    // Add a virtual destructor to avoid warnings
    // Defined in .cpp to avoid requiring DistanceFlatIPCalculator definition in
    // header
    virtual ~FlatIndex();

   private:
    int logMask() const;

    /// Collection of NPU resources that we use
    NpuResources* resources_;
    const NpuLogCfg* logCfg_;

    /// Dimensionality of our vectors
    const int dim_;

    /// Float16 data format
    const bool useFloat16_;

    /// Memory space for our allocations
    MemorySpace space_;

    /// Metric bound to this storage backend.
    MetricType metric_;

    /// How many vectors we have
    idx_t num_;

    /// Allocation information for device memory
    AllocInfo allocInfo_;

    /// Store database vectors in blocks (fp16), split into blocks.
    /// Used when useFloat16_ == true.
    /// - `rawData16Blocks_[i]` holds up to `blockSize_` vectors (row-major
    /// fp16).
    /// - Vector `id` maps to:
    ///     block = id / blockSize_
    ///     offset = id % blockSize_
    std::vector<std::unique_ptr<DeviceVector<Half>>> rawData16Blocks_;

    /// Store database vectors in blocks (fp32), split into blocks.
    /// Used when useFloat16_ == false.
    /// - `rawData32Blocks_[i]` holds up to `blockSize_` vectors (row-major
    /// fp32).
    /// - Vector `id` maps to:
    ///     block = id / blockSize_
    ///     offset = id % blockSize_
    std::vector<std::unique_ptr<DeviceVector<float>>> rawData32Blocks_;

    /// Precomputed L2 norm squared per vector (fp16), one block per data block.
    /// normsBlocks_[b] has the same number of vectors as in rawData*Blocks_[b].
    /// Stored as fp16 because the faiss_dist_flat_l2 operator requires fp16
    /// l2PreNorm.
    std::vector<std::unique_ptr<DeviceVector<Half>>> normsBlocks_;

    idx_t blockSize_ = DEFAULT_BLOCK_SIZE;
    idx_t pageSize_ = DEFAULT_BLOCK_SIZE * 16;

    /// Device-side batch sizing (currently unused, reserved for future NPU
    /// kernel implementation).
    std::vector<int> searchBatchSizes_ =
            {48, 36, 32, 30, 24, 18, 16, 12, 8, 6, 4, 2, 1};

    /// Stream for AICPU
    aclrtStream streamAicpu_ = nullptr;
    bool streamAicpuInitialized_ = false;
    bool initStreamAicpu();

    /// DistanceFlatIP calculator (created on demand, supports IP distance
    /// calculation)
    mutable std::unique_ptr<DistanceFlatIPCalculator> distanceCalculator_;

    /// Get or create distance calculator (lazy initialization)
    DistanceFlatIPCalculator* getDistanceCalculator() const;

    size_t getDbBlockCapacityElems_(size_t vecNumInBlock, size_t curSizeElems)
            const;
};

} // namespace npu
} // namespace faiss
