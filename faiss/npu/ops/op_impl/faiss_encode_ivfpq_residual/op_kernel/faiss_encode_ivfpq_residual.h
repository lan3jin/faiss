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

#ifndef FAISS_ENCODE_IVFPQ_RESIDUAL_H
#define FAISS_ENCODE_IVFPQ_RESIDUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/matmul.h"

#include "faiss_encode_ivfpq_residual_tiling_data.h"

using namespace AscendC;

namespace AscendC {
class FaissEncodeIvfpqResidual {
   public:
    __aicore__ inline void Init(
            GM_ADDR query,
            GM_ADDR centroids,
            GM_ADDR assignments,
            GM_ADDR codebook,
            GM_ADDR codes,
            const FaissEncodeIvfpqResidualTilingData& tilingData) {
        batch_ = tilingData.batch;
        dim_ = tilingData.dim;
        nlist_ = tilingData.nlist;
        subSpaceNum_ = tilingData.subSpaceNum;
        dSub_ = tilingData.dSub;
        vectorTile_ = tilingData.vectorTile;
        taskNum_ = tilingData.taskNum;
        usedCoreNum_ = tilingData.usedCoreNum;
        vectorCoreIdx_ = GetBlockIdx();
        vectorCoreNum_ = usedCoreNum_ * 2;
        queryGm_.SetGlobalBuffer((__gm__ float*)query);
        centroidsGm_.SetGlobalBuffer((__gm__ float*)centroids);
        assignmentsGm_.SetGlobalBuffer((__gm__ int32_t*)assignments);
        codebookGm_.SetGlobalBuffer((__gm__ float*)codebook);
        codesGm_.SetGlobalBuffer((__gm__ int32_t*)codes);

        pipe_.InitBuffer(queryQueue_, 1, dSub_ * sizeof(float));
        pipe_.InitBuffer(centroidQueue_, 1, dSub_ * sizeof(float));
        pipe_.InitBuffer(
                codebookQueue_, 1, kSubquantizerCodes * dSub_ * sizeof(float));
        pipe_.InitBuffer(residualBuf_, dSub_ * sizeof(float));
        pipe_.InitBuffer(diffBuf_, dSub_ * sizeof(float));
        pipe_.InitBuffer(distanceBuf_, kSubquantizerCodes * sizeof(float));
        pipe_.InitBuffer(minResultBuf_, 8 * sizeof(float));
        pipe_.InitBuffer(codeBuf_, 32);
    }

    __aicore__ inline void Process() {
        for (uint32_t task = vectorCoreIdx_; task < taskNum_;
             task += vectorCoreNum_) {
            EncodeTile(task);
        }
    }

   private:
    __aicore__ inline void EncodeTile(uint32_t task) {
        const uint32_t vectorTileNum = (batch_ - 1) / vectorTile_ + 1;
        const uint32_t subspaceIdx = task / vectorTileNum;
        const uint32_t vectorBegin = (task % vectorTileNum) * vectorTile_;
        const uint32_t vectorRemaining = batch_ - vectorBegin;
        const uint32_t vectorEnd = vectorBegin +
                (vectorRemaining < vectorTile_ ? vectorRemaining : vectorTile_);

        LocalTensor<float> codebookLocal = codebookQueue_.AllocTensor<float>();
        DataCopy(
                codebookLocal,
                codebookGm_
                        [static_cast<uint64_t>(subspaceIdx) *
                         kSubquantizerCodes * dSub_],
                kSubquantizerCodes * dSub_);
        PipeBarrier<PIPE_ALL>();
        codebookQueue_.EnQue(codebookLocal);
        codebookLocal = codebookQueue_.DeQue<float>();
        for (uint32_t vectorIdx = vectorBegin; vectorIdx < vectorEnd;
             ++vectorIdx) {
            EncodeVector(vectorIdx, subspaceIdx, codebookLocal);
        }
        codebookQueue_.FreeTensor(codebookLocal);
    }

    __aicore__ inline void EncodeVector(
            uint32_t vectorIdx,
            uint32_t subspaceIdx,
            LocalTensor<float> codebookLocal) {
        const int32_t centroidIdx = assignmentsGm_.GetValue(vectorIdx);
        if (centroidIdx < 0 || centroidIdx >= static_cast<int32_t>(nlist_)) {
            WriteCode(vectorIdx, subspaceIdx, -1);
            return;
        }

        LocalTensor<float> queryLocal = queryQueue_.AllocTensor<float>();
        LocalTensor<float> centroidLocal = centroidQueue_.AllocTensor<float>();
        DataCopy(
                queryLocal,
                queryGm_
                        [static_cast<uint64_t>(vectorIdx) * dim_ +
                         static_cast<uint64_t>(subspaceIdx) * dSub_],
                dSub_);
        DataCopy(
                centroidLocal,
                centroidsGm_
                        [static_cast<uint64_t>(centroidIdx) * dim_ +
                         static_cast<uint64_t>(subspaceIdx) * dSub_],
                dSub_);
        PipeBarrier<PIPE_ALL>();
        queryQueue_.EnQue(queryLocal);
        centroidQueue_.EnQue(centroidLocal);
        queryLocal = queryQueue_.DeQue<float>();
        centroidLocal = centroidQueue_.DeQue<float>();

        LocalTensor<float> residualLocal = residualBuf_.Get<float>();
        Sub(residualLocal, queryLocal, centroidLocal, dSub_);
        PipeBarrier<PIPE_V>();

        LocalTensor<float> diffLocal = diffBuf_.Get<float>();
        LocalTensor<float> distanceLocal = distanceBuf_.Get<float>();
        for (uint32_t code = 0; code < kSubquantizerCodes; ++code) {
            Sub(diffLocal, residualLocal, codebookLocal[code * dSub_], dSub_);
            PipeBarrier<PIPE_V>();
            Mul(diffLocal, diffLocal, diffLocal, dSub_);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(
                    distanceLocal[code], diffLocal, dSub_, 1, 1, 1, dSub_ / 8);
            PipeBarrier<PIPE_V>();
        }

        LocalTensor<float> minResultLocal = minResultBuf_.Get<float>();
        WholeReduceMin(
                minResultLocal,
                distanceLocal,
                kMinReduceWidth,
                kSubquantizerCodes / kMinReduceWidth,
                1,
                1,
                8);
        PipeBarrier<PIPE_V>();
        LocalTensor<uint32_t> minResultIndex =
                minResultLocal.template ReinterpretCast<uint32_t>();
        float bestDistance = __FLT_MAX__;
        int32_t bestCode = 0;
        for (uint32_t segment = 0;
             segment < kSubquantizerCodes / kMinReduceWidth;
             ++segment) {
            const float distance = minResultLocal.GetValue(segment * 2);
            if (distance < bestDistance) {
                bestDistance = distance;
                bestCode = static_cast<int32_t>(
                        segment * kMinReduceWidth +
                        minResultIndex.GetValue(segment * 2 + 1));
            }
        }
        WriteCode(vectorIdx, subspaceIdx, bestCode);

        queryQueue_.FreeTensor(queryLocal);
        centroidQueue_.FreeTensor(centroidLocal);
    }

    __aicore__ inline void WriteCode(
            uint32_t vectorIdx,
            uint32_t subspaceIdx,
            int32_t code) {
        LocalTensor<int32_t> codeLocal = codeBuf_.Get<int32_t>();
        codeLocal.SetValue(0, code);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        DataCopyExtParams codeCopyParams;
        codeCopyParams.blockCount = 1;
        codeCopyParams.blockLen = sizeof(int32_t);
        codeCopyParams.srcStride = 0;
        codeCopyParams.dstStride = 0;
        codeCopyParams.rsv = 0;
        DataCopyPad(
                codesGm_
                        [static_cast<uint64_t>(vectorIdx) * subSpaceNum_ +
                         subspaceIdx],
                codeLocal,
                codeCopyParams);
    }

   private:
    static constexpr uint32_t kSubquantizerCodes = 256;
    static constexpr uint32_t kMinReduceWidth = 64;

    TPipe pipe_;
    GlobalTensor<float> queryGm_;
    GlobalTensor<float> centroidsGm_;
    GlobalTensor<int32_t> assignmentsGm_;
    GlobalTensor<float> codebookGm_;
    GlobalTensor<int32_t> codesGm_;
    TQue<QuePosition::VECIN, 1> queryQueue_;
    TQue<QuePosition::VECIN, 1> centroidQueue_;
    TQue<QuePosition::VECIN, 1> codebookQueue_;
    TBuf<TPosition::VECCALC> residualBuf_;
    TBuf<TPosition::VECCALC> diffBuf_;
    TBuf<TPosition::VECCALC> distanceBuf_;
    TBuf<TPosition::VECCALC> minResultBuf_;
    TBuf<TPosition::VECCALC> codeBuf_;
    uint32_t batch_ = 0;
    uint32_t dim_ = 0;
    uint32_t nlist_ = 0;
    uint32_t subSpaceNum_ = 0;
    uint32_t dSub_ = 0;
    uint32_t vectorTile_ = 0;
    uint32_t taskNum_ = 0;
    uint32_t usedCoreNum_ = 0;
    uint32_t vectorCoreIdx_ = 0;
    uint32_t vectorCoreNum_ = 0;
};
} // namespace AscendC

#endif // FAISS_ENCODE_IVFPQ_RESIDUAL_H
