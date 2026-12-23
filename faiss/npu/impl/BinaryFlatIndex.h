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

#include <faiss/npu/NpuResources.h>
#include <faiss/npu/impl/IndexUtils.h>
#include <faiss/npu/utils/AclTensorUtils.h>
#include <faiss/npu/utils/DeviceTensor.h>
#include <faiss/npu/utils/DeviceVector.h>
#include <faiss/npu/utils/Float16.h>
#include <faiss/npu/utils/NpuLogCfg.h>

#include <map>
#include <memory>
#include <utility>
#include <vector>

namespace faiss {
namespace npu {

/// BinaryFlat index backend: stores vectors in the operators' z-region
/// layout (public interface stays row-major) and computes Hamming or
/// float-similarity distances with the AscendC kernels.
class BinaryFlatIndex {
   public:
    BinaryFlatIndex(
            NpuResources* resources,
            int dim,
            MemorySpace space,
            const NpuLogCfg* logCfg = nullptr);
    virtual ~BinaryFlatIndex();

    /// Returns the number of vectors we contain.
    idx_t getSize() const;

    /// Returns the dimensionality (number of bits).
    int getDim() const;

    /// Reserve storage that can contain at least this many vectors.
    void reserve(idx_t numVecs, aclrtStream stream);

    /// Add vectors to ourselves; the pointer passed is on the host.
    void add(const uint8_t* x, idx_t n, aclrtStream stream);

    /// Free all storage.
    void reset();

    /// Hamming search with device-resident uint8 queries. Outputs are host
    /// pointers; batches over the 256-query operator limit are split.
    void query(
            const uint8_t* queriesDev,
            idx_t nq,
            int k,
            int32_t* outDistances,
            idx_t* outLabels,
            aclrtStream stream) const;

    /// Float search with device-resident fp16 queries (binary database,
    /// float queries). Outputs are host pointers: raw similarity scores
    /// (larger = more similar) and vector ids (-1 for unfilled slots).
    /// `boundedScores` is required for the device TopK path; batches over
    /// the 256-query operator limit are split.
    void queryFloat(
            const Half* queriesDev,
            idx_t nq,
            int k,
            float* outDistances,
            idx_t* outLabels,
            bool boundedScores,
            aclrtStream stream) const;

    /// Reconstructs vectors in range [start, start+n) into host memory.
    void reconstruct(idx_t start, idx_t n, uint8_t* out, aclrtStream stream)
            const;

    /// Reconstructs vectors for an explicit list of ids (writes to host
    /// memory). Output is packed row-major.
    void reconstruct_batch(
            idx_t n,
            const idx_t* keys,
            uint8_t* out,
            aclrtStream stream) const;

   private:
    bool initStreamAicpu();
    int logMask() const;

    /// Query scratch reused across calls with the same (nq, k); cleared by
    /// add()/reserve()/reset(). Not thread-safe.
    struct QueryScratch {
        // Device allocations; blockMDistBuf carries a 512-byte tail for
        // aligned writes.
        // {maxBlocks, nq, blockSize}
        DeviceTensor<uint16_t, 3, true> blockDistBuf;
        DeviceTensor<uint16_t, 1, true> blockMDistBuf;   // flat + tail padding
        DeviceTensor<uint8_t, 1, true> continuousMem;    // {flag+size+attrs}
        DeviceTensor<uint8_t, 1, true> topkScratch;      // device TopK scratch
        DeviceTensor<int64_t, 2, true> deviceTopkLabels; // {nq, k}
        DeviceTensor<uint16_t, 2, true> topkDistBuf;     // {nq, k}
        DeviceTensor<uint32_t, 2, true> topkLabelsBuf;   // {nq, k} (AICPU path)

        /// Byte layout of continuousMem (flag | size | attrs regions).
        uint32_t opFlagSize = 0;
        uint32_t opSizeLen = 0;
        uint32_t continuousMemSize = 0;
        /// Bytes reserved for device TopK; 0 on the AICPU path.
        idx_t topkScratchBytes = 0;
        /// Host mirror of continuousMem (uploaded once per page).
        std::vector<uint8_t> continuousValue;
        std::vector<bool> pageUploaded;
        /// Host staging for topk distances.
        std::vector<uint16_t> resultDistsHost;
        std::vector<AclTensorGuard> baseTensors; // one per global block
        std::vector<AclTensorGuard> distViews;   // per in-page block
        std::vector<AclTensorGuard> mDistViews;
        std::vector<AclTensorGuard> actualSizeViews;
        std::vector<AclTensorGuard> flagViews;
        AclTensorGuard topkDistTensor; // AICPU topk output descriptors
        AclTensorGuard topkLabelsTensor;
    };

    /// Returns the scratch for (nq, k), rebuilding on shape change.
    /// Returns nullptr if a descriptor cannot be created.
    QueryScratch* getQueryScratch(idx_t nq, int k, idx_t topkScratchBytes)
            const;

    /// Single-slice workers; nq must be <= kMaxQuerySlice.
    void queryImpl(
            const uint8_t* queriesDev,
            idx_t nq,
            int k,
            int32_t* outDistances,
            idx_t* outLabels,
            aclrtStream stream) const;

    void queryFloatImpl(
            const Half* queriesDev,
            idx_t nq,
            int k,
            float* outDistances,
            idx_t* outLabels,
            bool boundedScores,
            aclrtStream stream) const;

    /// Scratch cache keyed by (nq, k): query splitting alternates between
    /// at most two keys per call. Cleared by add()/reserve()/reset().
    mutable std::map<std::pair<idx_t, int>, std::unique_ptr<QueryScratch>>
            scratchCache_;

    // --- Resources and index configuration ---
    NpuResources* resources_;
    const NpuLogCfg* logCfg_;
    const int dim_;
    const int code_size_; // = dim_ / 8
    MemorySpace space_;
    AllocInfo allocInfo_;

    // --- Database storage (block-partitioned z-region layout) ---
    idx_t num_ = 0;
    idx_t blockSize_ = DEFAULT_BLOCK_SIZE;
    idx_t pageSize_ = DEFAULT_BLOCK_SIZE * 16;

    /// The 4D tensor view handed to the kernels is this exact memory layout.
    std::vector<std::unique_ptr<DeviceVector<uint8_t>>> rawDataBlocks_;

    // --- AICPU stream used by the topk operator ---
    aclrtStream streamAicpu_ = nullptr;
    bool streamAicpuInitialized_ = false;
};

} // namespace npu
} // namespace faiss
