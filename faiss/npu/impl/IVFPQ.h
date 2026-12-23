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
#include <faiss/npu/impl/IVFBase.h>
#include <faiss/npu/utils/DeviceVector.h>
#include <faiss/npu/utils/Float16.h>

#include <memory>
#include <vector>

namespace faiss {
struct InvertedLists;
}

namespace faiss {
namespace npu {

/// Product Quantizer (PQ) IVF index implementation for the NPU.
///
/// This is the impl-layer counterpart of NpuIndexIVFPQ.
/// It manages PQ codebooks, inverted lists, and the three-stage search
/// pipeline (L1 coarse quantization, L2 subspace distance, L3 PQ scanning).
class IVFPQ : public IVFBase {
   public:
    /// Construct an IVFPQ index.
    IVFPQ(NpuResources* resources,
          int dim,
          idx_t nlist,
          faiss::MetricType metric,
          float metricArg,
          int numSubQuantizers,
          int bitsPerSubQuantizer,
          bool useFloat16LookupTables,
          bool useResidual,
          IndicesOptions indicesOptions,
          MemorySpace space);

    ~IVFPQ() override;

    /// Clear all inverted lists and PQ centroids.
    void reset() override;

    /// Pre-allocate memory for the given number of vectors.
    void reserveMemory(idx_t numVecs);

    /// Return total number of vectors across all lists.
    idx_t getSize() const;

    /// Set PQ centroids (codebook) from host data.
    void setPQCentroids(const float* data);

    /// Train PQ codebook from residual vectors using CPU Clustering.
    void trainPQ(idx_t n, const float* residuals);

    /// Add a batch of PQ codes + indices to one inverted list.
    /// Resizes the per-list PQ block storage, copies codes host→device into
    /// the right block offset, and appends indices.
    /// Used by NpuIndexIVFPQ::copyVectorToDevice_.
    void addPQCodes(
            idx_t listId,
            size_t numVecs,
            const uint8_t* pqCodes,
            const idx_t* indices);

    /// Bulk-copy PQ codes and IDs from CPU inverted lists. Used by copyFrom to
    /// avoid one device ID allocation per list for very large nlist.
    void addPQCodesBulk(
            const std::vector<idx_t>& listIds,
            const faiss::InvertedLists* invlists);

    /// Finalize a batched set of per-list additions. Recomputes address spans
    /// once and synchronizes the touched list metadata to the device.
    void finalizeAdd(const std::vector<idx_t>& listIds);
    /// Add vectors: compute residuals, encode PQ codes,
    /// and store into inverted lists.
    void addVectors(
            idx_t n,
            const float* x,
            const idx_t* ivfAssign,
            const idx_t* ids);

    /// Three-stage search: L1 (coarse), L2 (subspace), L3 (PQ scan + topk).
    void search(
            idx_t n,
            const Half* queriesDev,
            int nprobe,
            int k,
            float* outDistances,
            idx_t* outIndices) const;

    /// Search with pre-assigned coarse quantization results (skip L1).
    void searchPreassigned(
            idx_t n,
            const Half* queriesDev,
            const float* ivfDistancesDev,
            const idx_t* ivfAssignmentsDev,
            int nprobe,
            int k,
            bool coarseDistancesAreL2,
            float* outDistances,
            idx_t* outIndices) const;

    /// Return a 3D tensor view of the PQ centroids [M, ksub, dsub].
    DeviceTensor<float, 3, true> getPQCentroids() const;

    /// Enable or disable pre-computed codes. The quantizer is needed to gather
    /// the IVF centroids for use.
    void setPrecomputedCodes(Index* coarseQuantizer, bool enable);

    /// Compatibility entry point for the shared NPU K-means trainer.
    /// Train coarse quantizer (or a sub-quantizer) on NPU using K-means with
    /// NPU operators. Reused for both coarse quantizer training (dim=D,
    /// nlist=nlist) and each sub-quantizer training (dim=dsub,
    /// nlist=ksub=2^nbits). The caller owns any subsampling policy; this
    /// function consumes every vector in `x[0:n)`. On success, `centroidsOut`
    /// is resized to dim*nlist and filled with the trained centroids.
    static void trainKMeansOnNpu(
            NpuResources* resources,
            idx_t n,
            const float* x,
            int dim,
            int nlist,
            std::vector<float>& centroidsOut,
            int niter,
            int nredo,
            int64_t seed,
            bool spherical,
            int64_t assignmentMetric,
            bool verbose);

    /// Compatibility entry point for the distributed NPU K-means trainer.
    static void trainKMeansOnNpuDistributed(
            const std::vector<NpuResources*>& resources,
            const std::vector<int>& devices,
            idx_t n,
            const float* x,
            int dim,
            int nlist,
            std::vector<float>& centroidsOut,
            int niter,
            int nredo,
            int64_t seed,
            bool spherical,
            int64_t assignmentMetric,
            bool verbose);

    /// Assign vectors to resident IVF centroids using cached instance
    /// workspaces. Intended for addL1 fast path.
    void assignCentroidOnDevice(
            idx_t n,
            const float* x,
            std::vector<int64_t>& assignments);

    /// Encode residual PQ codes on device.
    bool encodeResidualsOnDevice(
            idx_t n,
            const float* x,
            const idx_t* assignments,
            uint8_t* codes);

    /// Release temporary buffers used only while assigning vectors in add().
    void releaseAddWorkspace();

    /// Release add inputs while retaining the reusable operator workspace.
    void releaseAddInputBuffers();

   private:
    size_t getCodeSize_() const override;
    void resetListData_();
    size_t reclaimListDataMemory_(aclrtStream stream) override;
    void* getListDataPointer_(idx_t listId) const override;
    void copyListCodesFrom_(
            const InvertedLists* ivf,
            idx_t listId,
            aclrtStream stream) override;
    size_t copyListDataTo_(
            idx_t listId,
            uint8_t* dest,
            size_t bytes,
            aclrtStream stream) const override;
    void refreshBaseSpans_() override;

    /// Initialize search batch sizes (multi-level batching).
    void initSearchParams_();

    /// Return the largest search batch that fits the L3 temporary buffers.
    size_t getSearchBatchCap_() const;

    /// Encode vectors to PQ codes using the trained codebook (CPU).
    void encodeVectors_(idx_t n, const float* x, uint8_t* codes) const;

    /// L1+L2: coarse quantization + nprobe selection + subspace distances.
    /// Residual L2 lookup tables are prepared per selected list in L3.
    void searchStageL1_(
            idx_t n,
            const Half* queriesDev,
            int nprobe,
            float* coarseDistancesDev,
            idx_t* coarseIndicesDev,
            float* subspaceDistsDev) const;

    /// L2: non-residual subspace distance computation.
    void searchStageL2_(
            idx_t n,
            const Half* queriesDev,
            float* subspaceDistsDev) const;

    /// L3: PQ code scanning + distance accumulation + top-k selection.
    void searchStageL3_(
            idx_t n,
            const Half* queriesDev,
            bool coarseDistancesAreL2,
            const float* coarseDistancesDev,
            const idx_t* coarseIndicesDev,
            const float* subspaceDistsDev,
            int nprobe,
            int k,
            float* outDistances,
            idx_t* outIndices) const;

    // ============================================================
    // L3 data preparation and multi-core tiling
    // ============================================================

    /// Prepares offset/size/labelOffset tensors for the L3 distance operator.
    /// For each query and each nprobe-selected list, computes:
    ///   - codeOffset: codebook byte offset for each (batch, block) tile
    ///   - baseSize: number of vectors in each tile
    ///   - labelOffset: index label byte offset for each tile
    /// The coarseIndices must be on host (copied from device after L1).
    /// Results are written directly to device buffers.
    void fillL3InputData_(
            int batch,
            const idx_t* coarseIndicesHost,
            int nprobe,
            DeviceVector<int64_t>& offsetDev,
            DeviceVector<int64_t>& baseSizeDev,
            DeviceVector<int64_t>& labelOffsetDev,
            DeviceVector<int64_t>& attrsDev,
            const std::vector<int>& launchTiles,
            const std::vector<int>& launchSegments,
            const std::vector<int>& launchChunks,
            int coreNum,
            size_t scanChunkSize) const;

    /// Append PQ codes + indices to an inverted list (block-based storage).
    void addPQCodes_(
            idx_t listId,
            size_t numVecs,
            const uint8_t* pqCodes,
            const idx_t* indices);

    /// Compute the capacity needed for a PQ block given vector count.
    size_t getPQVecCapacity_(size_t vecNum, size_t size, int M) const;

    /// Resize an inverted list's PQ block storage to accommodate new vectors.
    void resizeBasePQ_(idx_t listId, size_t numVecs);

    /// Initialize the L1 distance operator (FaissDistFlatExtremaFp32).
    void resetL1DistOp_(int batch) const;

    /// Initialize the L1 topk operator (FaissTopkFlatFp32Cpu).
    void resetL1TopkOp_(int batch) const;

    /// Initialize the L2 subspace distance operator.
    void resetL2DistOp_(int batch) const;

    /// Initialize the L3 PQ search distance operator.
    void resetL3DistOp_(int batch) const;

    /// Initialize the L3 topk merge operator (FaissTopkIvfpqL3Cpu).
    void resetL3TopkOp_(int batch) const;

    /// Execute the L1 distance operator.
    void runL1DistOp_(
            int batch,
            float* queries,
            float* centroidsDev,
            float* centroidsSqrSum,
            int64_t metricType,
            float* dists,
            float* vmdists,
            uint16_t* opFlag) const;

    /// Execute the L1 topk operator.
    void runL1TopkOp_(
            int batch,
            float* dists,
            float* vmdists,
            uint32_t* sizes,
            uint16_t* flags,
            int64_t* attrs,
            int nprobe,
            float* outdists,
            idx_t* outlabel) const;

    /// Execute the L2 subspace distance operator.
    void runL2DistOp_(int batch, float* queries, float* codeBook, float* dists)
            const;

    /// Execute the L3 PQ search distance operator.
    /// @param codeBaseSize  Total bytes in codeBase (for tensor shape)
    /// @param labelBaseSize Total uint64 elements in labelBase (for tensor
    ///                      shape)
    void runL3DistOp_(
            int batch,
            int codeBlockNum,
            size_t codeBaseSize,
            size_t labelBaseSize,
            float* queryPQ,
            uint8_t* codeBase,
            int64_t* offset,
            int64_t* baseSize,
            float* coarseBias,
            int computeTopk,
            int32_t* topk,
            uint64_t* labelBase,
            int64_t* labelOffset,
            int32_t* topkIndex,
            float* topkValue,
            uint64_t* topkIndexFinal,
            float* topkValueFinal,
            uint16_t* opFlag,
            DeviceVector<uint8_t>& workspaceDev) const;

    /// Execute the L3 topk merge operator.
    void runL3TopkOp_(
            uint64_t* topkIndex,
            float* topkValue,
            uint16_t* flags,
            int64_t* attrs,
            int64_t tileNum,
            int64_t batch,
            float* outdists,
            uint64_t* outlabel,
            DeviceVector<uint8_t>& workspaceDev) const;

   private:
    /// Number of sub-quantizers (M).
    const int numSubQuantizers_;

    /// Bits per sub-quantizer code.
    const int bitsPerSubQuantizer_;

    /// Number of codes per sub-quantizer (2^bitsPerSubQuantizer).
    const int numSubQuantizerCodes_;

    /// Dimensions per sub-quantizer (dim / M).
    const int dimPerSubQuantizer_;

    /// Whether to store PQ centroids in float16 (reduced memory/bandwidth).
    const bool useFloat16LookupTables_;

    /// PQ codebook centroids on device (float32).
    DeviceVector<float> pqCentroidsDev_;

    /// PQ codebook centroids on device (float16, used when
    /// useFloat16LookupTables_).
    DeviceVector<Half> pqCentroidsHalfDev_;

    /// PQ code storage: [listId][blockIndex] = contiguous block of PQ codes.
    std::vector<std::vector<std::unique_ptr<DeviceVector<uint8_t>>>>
            basePQCoder_;

    /// Bulk-imported PQ code slabs. These avoid one device allocation per
    /// list/block when copying a large CPU IVF index to NPU.
    std::vector<std::unique_ptr<DeviceVector<uint8_t>>> basePQCodeSlabs_;

    /// Size of a PQ code block in vectors.
    int blockSize_;

    /// Base address (minimum) of all PQ code blocks.
    uint8_t* pBasePQCoder_;

    /// Total span (bytes) from pBasePQCoder_ to the end of the last code
    /// block. Used as the codeBase tensor shape for L3 distance operator.
    size_t totalCodeSpan_;

    /// Base address (minimum) of all label buffers.
    idx_t* pBaseLabels_;

    /// Total span (in idx_t elements) from pBaseLabels_ to the end of the
    /// last label buffer. Used as the labelBase tensor shape for L3 operator.
    size_t totalLabelSpan_;

    /// Multi-level batch sizes for search (64, 32, 16, ... 1).
    std::vector<int> searchBatchSizes_;

    /// Number of AIV cores for parallel processing.
    int blockNum_;

    /// Maximum topk value supported.
    int maxTopk_;

    /// Whether precomputed codes are enabled.
    bool precomputedCodes_ = false;

    mutable std::unique_ptr<DeviceVector<int64_t>> l3OffsetDev_;
    mutable std::unique_ptr<DeviceVector<int64_t>> l3BaseSizeDev_;
    mutable std::unique_ptr<DeviceVector<int64_t>> l3LabelOffsetDev_;
    mutable std::unique_ptr<DeviceVector<int64_t>> l3AttrsDev_;
    mutable std::unique_ptr<DeviceVector<uint16_t>> l3OpFlagDev_;
    mutable std::unique_ptr<DeviceVector<int32_t>> l3TopkDev_;
    mutable std::unique_ptr<DeviceVector<int32_t>> l3TopkIndexDev_;
    mutable std::unique_ptr<DeviceVector<float>> l3TopkValueDev_;
    mutable std::unique_ptr<DeviceVector<uint64_t>> l3TopkIndexFinalDev_;
    mutable std::unique_ptr<DeviceVector<float>> l3TopkValueFinalDev_;
    mutable std::unique_ptr<DeviceVector<float>> l3OutDistDev_;
    mutable std::unique_ptr<DeviceVector<uint64_t>> l3OutLabelDev_;
    mutable std::unique_ptr<DeviceVector<uint8_t>> l3DistWorkspaceDev_;
    mutable std::unique_ptr<DeviceVector<uint8_t>> l3TopkWorkspaceDev_;

    mutable std::unique_ptr<DeviceVector<float>> assignDataDev_;
    // L1 add path writes one int32 centroid id per input vector.  Keeping this
    // separate from the search L1 buffers prevents add from materializing the
    // batch x nlist distance matrix.
    mutable std::unique_ptr<DeviceVector<int32_t>> assignLabelsDev_;
    mutable std::unique_ptr<DeviceVector<uint8_t>> assignWorkspaceDev_;

    mutable std::unique_ptr<DeviceVector<float>> assignZeroCentroidNormsDev_;
    mutable std::unique_ptr<DeviceVector<float>> encodeDataDev_;
    mutable std::unique_ptr<DeviceVector<int32_t>> encodeAssignmentsDev_;
    mutable std::unique_ptr<DeviceVector<int32_t>> encodeCodesDev_;
    mutable std::unique_ptr<DeviceVector<uint8_t>> encodeWorkspaceDev_;

    // Lazy initialization flags for the 5 operators.
    mutable bool l1DistOpInitialized_ = false;
    mutable bool l1TopkOpInitialized_ = false;
    mutable bool l2DistOpInitialized_ = false;
    mutable bool l3DistOpInitialized_ = false;
    mutable bool l3TopkOpInitialized_ = false;

    /// AICPU stream used by the topk operators (FaissTopkFlatFp32Cpu,
    /// FaissTopkIvfpqL3Cpu). Lazily created on first use.
    mutable aclrtStream streamAicpu_ = nullptr;
    mutable bool streamAicpuInitialized_ = false;

    /// Lazily create the AICPU stream on first use. Returns the stream.
    aclrtStream ensureAicpuStream_() const;
};

} // namespace npu
} // namespace faiss
