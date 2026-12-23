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

#ifndef FAISS_ASSIGN_IVFPQ_COARSE_H
#define FAISS_ASSIGN_IVFPQ_COARSE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/matmul.h"

#include "faiss_assign_ivfpq_coarse_tiling_data.h"

using namespace AscendC;

namespace AscendC {

// Metric type values of the op attr `metric_type`, mirroring
// faiss::METRIC_INNER_PRODUCT(0) / faiss::METRIC_L2(1). The kernel cannot
// include faiss headers, so keep the mapping explicit here.
constexpr int32_t kMetricInnerProduct = 0;
constexpr int32_t kMetricL2 = 1;

// Fused exact coarse assignment for the IVFPQ add path. L2 uses
// |q - c|^2; IP uses -q.c so the same argmin reduction selects the largest
// inner product without norm accumulation or cancellation. The score matrix
// is computed on the Cube and reduced in AIV, but never materialized in GM.
// At the end only one int32 centroid label per query is written back.
//
// Tie-break: strictly-less comparison while scanning centroids in increasing
// id order (segments within a tile, then tiles in ascending order) keeps the
// smallest centroid id among equidistant minima, mirroring the "first
// occurrence" argmin semantics of the previous pipeline.
template <typename T>
class FaissAssignIvfpqCoarse {
   public:
    __aicore__ inline FaissAssignIvfpqCoarse() {}
    __aicore__ inline void InitTilingInfo(
            const FaissAssignIvfpqCoarseTilingData& tiling_data) {
        this->blockIdx = GetBlockIdx();
        this->formerCoreNum = tiling_data.formerCoreNum;
        this->formerCoreLength = tiling_data.formerCoreLength;
        this->formerTileNum = tiling_data.formerTileNum;
        this->formerTileLength = tiling_data.formerTileLength;
        this->formerLastTileLength = tiling_data.formerLastTileLength;
        this->tailCoreNum = tiling_data.tailCoreNum;
        this->tailCoreLength = tiling_data.tailCoreLength;
        this->tailTileNum = tiling_data.tailTileNum;
        this->tailTileLength = tiling_data.tailTileLength;
        this->tailLastTileLength = tiling_data.tailLastTileLength;
        this->codesTileNum = tiling_data.codesTileNum;
        this->codesTileLength = tiling_data.codesTileLength;
        this->codesLastTileLength = tiling_data.codesLastTileLength;
        this->queryNumLength = tiling_data.queryNumLength;
        this->codesNumLength = tiling_data.codesNumLength;
        this->dimLength = tiling_data.dimLength;
        this->bufferSize = tiling_data.bufferSize;
        this->metricType = tiling_data.metricType;
    }

    __aicore__ inline void InitBuffer(
            GM_ADDR query,
            GM_ADDR centroids,
            GM_ADDR centroidsSqr,
            GM_ADDR labels,
            GM_ADDR usrWorkspace) {
        if (this->blockIdx < this->formerCoreNum) {
            this->tileNum = this->formerTileNum;
            this->tileLength = this->formerTileLength;
            this->lastTileLength = this->formerLastTileLength;
            this->queryCoreOffset = this->blockIdx * this->formerCoreLength;
            queryGlobal.SetGlobalBuffer(
                    (__gm__ T*)query + this->queryCoreOffset * this->dimLength,
                    this->formerCoreLength * this->dimLength);
        } else {
            this->tileNum = this->tailTileNum;
            this->tileLength = this->tailTileLength;
            this->lastTileLength = this->tailLastTileLength;
            this->queryCoreOffset =
                    this->formerCoreNum * this->formerCoreLength +
                    (this->blockIdx - this->formerCoreNum) *
                            this->tailCoreLength;
            queryGlobal.SetGlobalBuffer(
                    (__gm__ T*)query + this->queryCoreOffset * this->dimLength,
                    this->tailCoreLength * this->dimLength);
        }
        codesGlobal.SetGlobalBuffer(
                (__gm__ T*)centroids, this->codesNumLength * this->dimLength);
        codesDoubleGlobal.SetGlobalBuffer(
                (__gm__ T*)centroidsSqr, this->codesNumLength);
        labelsGlobal.SetGlobalBuffer(
                (__gm__ int32_t*)labels, this->queryNumLength);
        workspaceGlobal.SetGlobalBuffer(
                (__gm__ T*)usrWorkspace + this->bufferSize * 2 * this->blockIdx,
                this->bufferSize * 2);

        pipe.InitBuffer(
                inQueueQuery,
                1,
                this->formerTileLength * this->dimLength * sizeof(T));
        pipe.InitBuffer(
                inQueueCodesDouble, 1, this->codesTileLength * sizeof(T));
        pipe.InitBuffer(
                inQueueWorkspace,
                1,
                this->formerTileLength * this->codesTileLength * sizeof(T));
        pipe.InitBuffer(
                distResultQueue,
                1,
                this->formerTileLength * this->codesTileLength * sizeof(T));
        pipe.InitBuffer(
                minResultQueue,
                1,
                this->formerTileLength *
                        ((this->codesTileLength + this->mask - 1) / this->mask *
                         2) *
                        sizeof(T));
        pipe.InitBuffer(
                processBuf, this->formerTileLength * this->mask * sizeof(T));
        // Per-query running argmin state kept across all code tiles: the
        // running minimum distance and the global centroid id that attains it.
        pipe.InitBuffer(runningMinBuf, this->formerTileLength * sizeof(T));
        pipe.InitBuffer(
                runningIdxBuf, this->formerTileLength * sizeof(int32_t));
    }

    __aicore__ inline void ProcessCore(int32_t pIdx) {
        LocalTensor<T> processLocal = processBuf.Get<T>();
        SetProcessLength(pIdx - 1);
        if ((pIdx - 1) % this->codesTileNum == 0) {
            LocalTensor<T> queryLocal = inQueueQuery.AllocTensor<T>();
            DataCopy(
                    queryLocal,
                    queryGlobal
                            [(pIdx - 1) / this->codesTileNum *
                             this->formerTileLength * this->dimLength],
                    this->queryLength * this->dimLength);
            inQueueQuery.EnQue(queryLocal);
            queryLocal = inQueueQuery.DeQue<T>();
            Mul(queryLocal,
                queryLocal,
                queryLocal,
                this->queryLength * this->dimLength);
            PipeBarrier<PIPE_V>();
            Duplicate(
                    processLocal,
                    this->zero_float,
                    this->queryLength * this->mask);
            PipeBarrier<PIPE_V>();
            if (this->dimLength > 64) {
                int32_t maskNum = this->dimLength / this->mask;
                for (int32_t j = 0; j < this->queryLength; j++) {
                    Add(processLocal[j * this->mask],
                        queryLocal[j * this->dimLength],
                        processLocal[j * this->mask],
                        this->mask,
                        maskNum,
                        {1, 1, 1, 0, 8, 0});
                }
                PipeBarrier<PIPE_V>();
                WholeReduceSum<T>(
                        processLocal,
                        processLocal,
                        this->mask,
                        this->queryLength,
                        1,
                        1,
                        8);
                PipeBarrier<PIPE_V>();
            } else {
                WholeReduceSum<T>(
                        processLocal,
                        queryLocal,
                        this->dimLength,
                        this->queryLength,
                        1,
                        1,
                        this->dimLength / 8);
                PipeBarrier<PIPE_V>();
            }
            inQueueQuery.FreeTensor(queryLocal);
            // First code tile of this query tile: start the running argmin
            // from +inf so the first real distance always wins.
            LocalTensor<T> runningMinLocal = runningMinBuf.Get<T>();
            LocalTensor<int32_t> runningIdxLocal = runningIdxBuf.Get<int32_t>();
            Duplicate(runningMinLocal, this->inf_float, this->queryLength);
            PipeBarrier<PIPE_V>();
            Duplicate(runningIdxLocal, 0, this->queryLength);
            PipeBarrier<PIPE_V>();
        }
        WaitGemmQB();
        VecProcess(
                (pIdx - 1) / this->codesTileNum,
                (pIdx - 1) % this->codesTileNum,
                processLocal,
                (pIdx - 1) % 2);
        if ((pIdx - 1) % this->codesTileNum == this->codesTileNum - 1) {
            CopyLabels((pIdx - 1) / this->codesTileNum);
        }
    }

    __aicore__ inline void Process() {
        for (int32_t i = 0; i < this->tileNum * this->codesTileNum + 1; i++) {
            if (i < this->tileNum * this->codesTileNum) {
                SetProcessLength(i);
                LaunchGemmQB(
                        i / this->codesTileNum, i % this->codesTileNum, i % 2);
            }
            if (i > 0) {
                ProcessCore(i);
            }
        }
        if (this->tileNum > 0) {
            gemm_qb.End();
        }
    }

   public:
    TPipe pipe;
    using QueryType =
            matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T>;
    using BaseType =
            matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T, true>;
    using OutType =
            matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T>;
    using BiasType =
            matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T>;
    using mm_qb = matmul::Matmul<QueryType, BaseType, OutType, BiasType>;
    mm_qb gemm_qb;

   private:
    __aicore__ inline void VecProcess(
            int32_t queryProcess,
            int32_t codesProcess,
            LocalTensor<T> processLocal,
            int32_t pingPongId) {
        CopyIn(queryProcess, codesProcess, pingPongId);
        Compute(processLocal);
        ReduceTile(queryProcess, codesProcess);
    }

    __aicore__ inline void CopyIn(
            int32_t queryProcess,
            int32_t codesProcess,
            int32_t pingPongId) {
        LocalTensor<T> codesDoubleLocal = inQueueCodesDouble.AllocTensor<T>();
        DataCopy(
                codesDoubleLocal,
                codesDoubleGlobal[codesProcess * this->codesTileLength],
                this->codesLength);
        inQueueCodesDouble.EnQue(codesDoubleLocal);
        LocalTensor<T> workspaceLocal = inQueueWorkspace.AllocTensor<T>();
        DataCopy(
                workspaceLocal,
                workspaceGlobal[pingPongId * this->bufferSize],
                this->queryLength * this->codesLength);
        inQueueWorkspace.EnQue(workspaceLocal);
    }

    __aicore__ inline void Compute(LocalTensor<T> processLocal) {
        LocalTensor<T> codesDoubleLocal = inQueueCodesDouble.DeQue<T>();
        LocalTensor<T> workspaceLocal = inQueueWorkspace.DeQue<T>();
        LocalTensor<T> distResultLocal = distResultQueue.AllocTensor<T>();
        LocalTensor<T> minResultLocal = minResultQueue.AllocTensor<T>();
        if (this->metricType == kMetricInnerProduct) {
            Duplicate(
                    distResultLocal,
                    this->zero_float,
                    this->queryLength * this->codesLength);
            PipeBarrier<PIPE_V>();
            Sub(distResultLocal,
                distResultLocal,
                workspaceLocal,
                this->queryLength * this->codesLength);
        } else {
            uint32_t nShape[2] = {static_cast<uint32_t>(this->queryLength), 1};
            uint32_t nBroadShape[2] = {
                    static_cast<uint32_t>(this->queryLength),
                    static_cast<uint32_t>(this->codesLength)};
            BroadCast<T, 2, 1>(
                    distResultLocal, processLocal, nBroadShape, nShape);
            PipeBarrier<PIPE_V>();
            for (int32_t i = 0; i < this->queryLength; i++) {
                Add(distResultLocal[i * this->codesLength],
                    codesDoubleLocal,
                    distResultLocal[i * this->codesLength],
                    this->codesLength);
            }
            PipeBarrier<PIPE_V>();
            Sub(distResultLocal,
                distResultLocal,
                workspaceLocal,
                this->queryLength * this->codesLength);
            PipeBarrier<PIPE_V>();
            Sub(distResultLocal,
                distResultLocal,
                workspaceLocal,
                this->queryLength * this->codesLength);
        }
        PipeBarrier<PIPE_V>();
        // First stage: one (min, segment-local index) pair per 64 centroids.
        const uint32_t minColsPerRow =
                (this->codesLength + this->mask - 1) / this->mask * 2;
        const uint32_t fullSegs = this->codesLength / this->mask;
        const uint32_t tailLen = this->codesLength % this->mask;
        for (int32_t i = 0; i < this->queryLength; i++) {
            if (fullSegs != 0) {
                WholeReduceMin(
                        minResultLocal[i * minColsPerRow],
                        distResultLocal[i * this->codesLength],
                        this->mask,
                        fullSegs,
                        1,
                        1,
                        8);
            }
        }
        if (tailLen != 0) {
            PipeBarrier<PIPE_V>();
            for (int32_t i = 0; i < this->queryLength; i++) {
                WholeReduceMin(
                        minResultLocal[i * minColsPerRow + fullSegs * 2],
                        distResultLocal
                                [i * this->codesLength + fullSegs * this->mask],
                        tailLen,
                        1,
                        1,
                        1,
                        8);
            }
        }
        distResultQueue.EnQue(distResultLocal);
        minResultQueue.EnQue(minResultLocal);
        inQueueCodesDouble.FreeTensor(codesDoubleLocal);
        inQueueWorkspace.FreeTensor(workspaceLocal);
    }

    // Second stage: fold this tile's (min, index) pairs into the running
    // argmin. The index is stored as uint32 bits in the second float-sized
    // output slot, and is the offset within its 64-centroid segment. The
    // global centroid id is
    //   codesProcess*codesTileLength + seg*64 + idxInSeg.
    // Strictly-less comparison keeps the earliest (smallest-id) minimum on
    // ties, consistent across tiles because tiles are scanned in order.
    __aicore__ inline void ReduceTile(
            int32_t queryProcess,
            int32_t codesProcess) {
        LocalTensor<T> minResultLocal = minResultQueue.DeQue<T>();
        LocalTensor<T> distResultLocal = distResultQueue.DeQue<T>();
        LocalTensor<uint32_t> minResultIndex =
                minResultLocal.template ReinterpretCast<uint32_t>();
        LocalTensor<T> runningMinLocal = runningMinBuf.Get<T>();
        LocalTensor<int32_t> runningIdxLocal = runningIdxBuf.Get<int32_t>();
        const uint32_t minColsPerRow =
                (this->codesLength + this->mask - 1) / this->mask * 2;
        const int32_t segNum = static_cast<int32_t>(minColsPerRow / 2);
        for (int32_t r = 0; r < this->queryLength; r++) {
            float bestMin = runningMinLocal.GetValue(r);
            int32_t bestIdx = runningIdxLocal.GetValue(r);
            for (int32_t seg = 0; seg < segNum; seg++) {
                const float segMin =
                        minResultLocal.GetValue(r * minColsPerRow + seg * 2);
                if (segMin < bestMin) {
                    bestMin = segMin;
                    const uint32_t idxInSeg = minResultIndex.GetValue(
                            r * minColsPerRow + seg * 2 + 1);
                    bestIdx = codesProcess * this->codesTileLength +
                            seg * this->mask + static_cast<int32_t>(idxInSeg);
                }
            }
            runningMinLocal.SetValue(r, bestMin);
            runningIdxLocal.SetValue(r, bestIdx);
        }
        minResultQueue.FreeTensor(minResultLocal);
        distResultQueue.FreeTensor(distResultLocal);
    }

    __aicore__ inline void CopyLabels(int32_t queryProcess) {
        LocalTensor<int32_t> runningIdxLocal = runningIdxBuf.Get<int32_t>();
        // ReduceTile writes runningIdxLocal with scalar SetValue. Synchronize
        // that producer with MTE3 before the tail tile is copied to GM.
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        DataCopyExtParams labelCopyParams;
        labelCopyParams.blockCount = 1;
        labelCopyParams.blockLen = this->queryLength * sizeof(int32_t);
        labelCopyParams.srcStride = 0;
        labelCopyParams.dstStride = 0;
        labelCopyParams.rsv = 0;
        // queryProcess is indexed by full tiles. The last tile may be shorter,
        // but its output starts after all preceding formerTileLength-sized
        // tiles.
        DataCopyPad(
                labelsGlobal
                        [this->queryCoreOffset +
                         queryProcess * this->formerTileLength],
                runningIdxLocal,
                labelCopyParams);
    }

    __aicore__ inline void LaunchGemmQB(
            int32_t queryProcess,
            int32_t codesProcess,
            int32_t pingPongId) {
        gemm_qb.SetTail(this->queryLength, this->codesLength, this->dimLength);
        gemm_qb.SetTensorA(queryGlobal
                                   [queryProcess * this->formerTileLength *
                                    this->dimLength]);
        gemm_qb.SetTensorB(
                codesGlobal
                        [codesProcess * this->codesTileLength *
                         this->dimLength],
                true);
        gemm_qb.template IterateAll<false>(
                workspaceGlobal[pingPongId * this->bufferSize], 0, false, true);
    }

    __aicore__ inline void WaitGemmQB() {
        gemm_qb.WaitIterateAll();
    }

    __aicore__ inline void SetProcessLength(int32_t process) {
        this->queryLength = this->formerTileLength;
        if (process / this->codesTileNum == this->tileNum - 1) {
            this->queryLength = this->lastTileLength;
        }
        this->codesLength = this->codesTileLength;
        if (process % this->codesTileNum == this->codesTileNum - 1) {
            this->codesLength = this->codesLastTileLength;
        }
    }

   private:
    GlobalTensor<T> queryGlobal;
    GlobalTensor<T> codesGlobal;
    GlobalTensor<T> codesDoubleGlobal;
    GlobalTensor<int32_t> labelsGlobal;
    GlobalTensor<T> workspaceGlobal;

    TQue<QuePosition::VECIN, 1> inQueueQuery, inQueueCodesDouble,
            inQueueWorkspace;
    TQue<QuePosition::VECOUT, 1> distResultQueue, minResultQueue;

    TBuf<TPosition::VECCALC> processBuf;
    TBuf<TPosition::VECCALC> runningMinBuf;
    TBuf<TPosition::VECCALC> runningIdxBuf;

    int32_t blockIdx = 0;
    int32_t formerCoreNum;
    int32_t formerCoreLength;
    int32_t formerTileNum;
    int32_t formerTileLength;
    int32_t formerLastTileLength;
    int32_t tailCoreNum;
    int32_t tailCoreLength;
    int32_t tailTileNum;
    int32_t tailTileLength;
    int32_t tailLastTileLength;
    int32_t codesTileNum;
    int32_t codesTileLength;
    int32_t codesLastTileLength;
    int32_t queryNumLength;
    int32_t codesNumLength;
    int32_t dimLength;
    int32_t bufferSize;
    int32_t metricType;
    int32_t tileNum;
    int32_t tileLength;
    int32_t lastTileLength;
    int32_t queryLength;
    int32_t codesLength;
    int32_t queryCoreOffset;
    constexpr static int32_t mask = 64;
    constexpr static float zero_float = 0.0f;
    // FLT_MAX: any real squared distance is far below this, so the first
    // scanned centroid always wins the initial running minimum.
    constexpr static float inf_float = 3.402823e38f;
};

} // namespace AscendC

#endif // FAISS_ASSIGN_IVFPQ_COARSE_H
