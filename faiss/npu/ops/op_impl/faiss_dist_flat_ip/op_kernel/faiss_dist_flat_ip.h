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

#ifndef FAISS_DIST_FLAT_IP_H
#define FAISS_DIST_FLAT_IP_H

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/matmul.h"

#include "../op_kernel_common.h"
#include "faiss_dist_flat_ip_tiling_data.h"

using namespace AscendC;
using namespace matmul;

namespace {
constexpr uint32_t BURST_LEN_HIGH = 64;
}

namespace IndexOps {
class FaissDistFlatIp {
   public:
    __aicore__ inline FaissDistFlatIp(
            const FaissDistFlatIpTilingData& tilingData)
            : queryNum(tilingData.queryNum),
              codeNum(tilingData.codeNum),
              dim(tilingData.dim),
              vecCoreNum(tilingData.vecCoreNum),
              blockIdx(GetBlockIdx()),
              tiling(tilingData.cubeTilingData) {}

    __aicore__ inline void Init(
            GM_ADDR query,
            GM_ADDR mask,
            GM_ADDR shaped,
            GM_ADDR actualSize,
            GM_ADDR dist,
            GM_ADDR maxDist,
            GM_ADDR flag,
            GM_ADDR workspace);

    __aicore__ inline void Process();

   private:
    __aicore__ inline void GetActualSize();

    __aicore__ inline void SetFlag(uint32_t blockIdx);

    __aicore__ inline void ComputeLoopParameters();

    __aicore__ inline void CopyDist2GM(
            const LocalTensor<half>& distTensor,
            uint32_t codeMoveOffset,
            uint32_t codeMoveNum,
            uint32_t queryMoveOffset,
            uint32_t queryMoveNum);

    __aicore__ inline void DistanceComputeLoop(
            uint32_t aicoreMoveOffset,
            uint32_t aicoreCodeNum,
            uint32_t queryMoveOffset,
            uint32_t queryMoveNum,
            bool isTail);

    __aicore__ inline void CubeComputeLoop(
            uint32_t codeMoveOffset,
            uint32_t codeMoveNum,
            uint32_t queryMoveOffset,
            uint32_t queryMoveNum,
            bool isTail);

    __aicore__ inline void ComputeExtremum(
            const LocalTensor<half>& dist,
            uint32_t codeMoveNum,
            uint32_t queryMoveNum,
            LocalTensor<half>& distExtremum);

    __aicore__ inline void CopyDistExtremum2GM(
            const LocalTensor<half>& distExtremum,
            uint32_t codeMoveOffset,
            uint32_t codeMoveNum,
            uint32_t queryMoveOffset,
            uint32_t queryMoveNum);

    __aicore__ inline void GetMaskParameters(GM_ADDR actualSize);

    __aicore__ inline void DoMask(
            uint32_t codeMoveOffset,
            uint32_t codeMoveNum,
            uint32_t queryMoveOffset,
            uint32_t queryMoveNum,
            LocalTensor<half>& dist);

   private:
    uint32_t queryNum;
    uint32_t codeNum;
    uint32_t dim;
    uint32_t vecCoreNum;
    uint32_t blockIdx;
    TCubeTiling tiling;

    uint32_t burstSizeOfBlock{0};
    uint32_t burstSizeEachLoop{0};

    uint32_t actualCodeNum{0};
    uint32_t burstLen{0};
    uint32_t codeNumEachCore{0};
    uint32_t aicoreCodeMoveOffset{0};
    uint32_t queryNumEachLoop{0};
    uint32_t codeNumEachLoop{0};
    uint32_t maskLenEachLoop{0};
    uint32_t maskBlockOffset{0};
    uint32_t maskLen{0};
    uint32_t maskFlag{0};
    uint32_t selectLoopTime{0};
    uint8_t selectRemainder{0};

    // A/B matrices input from GM, computation amount per loop set in op_host
    // cube tiling parameters auto-computed, controls L1 space usage
    using MatmulTypeA = MatmulType<TPosition::GM, CubeFormat::ND, half>;
    // true: B matrix needs transpose
    using MatmulTypeB = MatmulType<TPosition::GM, CubeFormat::ND, half, true>;
    using MatmulTypeC = MatmulType<TPosition::VECCALC, CubeFormat::ND, half>;
    Matmul<MatmulTypeA, MatmulTypeB, MatmulTypeC> matmulObj;

    GlobalTensor<half> queryGM;
    GlobalTensor<uint8_t> maskGM;
    GlobalTensor<half> codeGM;
    GlobalTensor<half> distGM;
    GlobalTensor<uint32_t> actualSizeGM;
    GlobalTensor<uint16_t> flagGM;
    GlobalTensor<half> distMaxGM;

    TPipe pipe;

    TSCM<TPosition::GM, 1> querySCM;
    TQue<QuePosition::VECIN, 1> maskQue;
    TQue<QuePosition::VECOUT, 1> distQueue;
    TQue<QuePosition::VECOUT, 1> distExtremumQueue;
};

__aicore__ inline void FaissDistFlatIp::SetFlag(uint32_t blockIdx) {
    // Set flag after copying dist and vmdist to GM (MET3)
    pipe_barrier(PIPE_MTE3);

    TBuf<> flagBuf;
    pipe.InitBuffer(flagBuf, DEFAULT_C0_SIZE);
    LocalTensor<uint16_t> flagLocal =
            flagBuf.Get<uint16_t>(DEFAULT_C0_SIZE / sizeof(uint16_t));
    // Set first element of flag to 1
    flagLocal.SetValue(0, 1);
    // Wait for SetValue(PIPE_S) to complete before copying flag to GM (MET3)
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);

    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    DataCopy(
            flagGM[blockIdx * Utils::CUBE_ALIGN],
            flagLocal,
            flagLocal.GetSize());
}

__aicore__ inline void FaissDistFlatIp::GetActualSize() {
    TBuf<> actualSizeBuf;
    pipe.InitBuffer(actualSizeBuf, DEFAULT_C0_SIZE);
    // Only first element of actualSize is valid, copy 32B
    LocalTensor<uint32_t> actualSizeLocal =
            actualSizeBuf.Get<uint32_t>(DEFAULT_C0_SIZE / sizeof(uint32_t));
    DataCopy(actualSizeLocal, actualSizeGM, actualSizeLocal.GetSize());
    // actualSize copy is MTE2 stream, wait for it to reach UB before issuing
    // GetValue via PIPE_S
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);

    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    actualCodeNum = actualSizeLocal.GetValue(0);
}

__aicore__ inline void FaissDistFlatIp::GetMaskParameters(GM_ADDR actualSize) {
    maskBlockOffset =
            *(reinterpret_cast<__gm__ uint32_t*>(actualSize) +
              Utils::MASK_BLOCK_OFFSET_IDX);
    maskLen =
            *(reinterpret_cast<__gm__ uint32_t*>(actualSize) +
              Utils::MASK_LEN_IDX);
    maskFlag =
            *(reinterpret_cast<__gm__ uint32_t*>(actualSize) +
              Utils::MASK_FLAG_IDX);
}

__aicore__ inline void FaissDistFlatIp::ComputeLoopParameters() {
    // Get actual number of databases to compute
    GetActualSize();

    burstLen = BURST_LEN_HIGH;
    // Get query and code block parameters from tiling, set in op_host
    queryNumEachLoop = tiling.M;
    codeNumEachLoop = tiling.N;

    // Evenly distribute databases according to each loop's computation amount,
    // tail block handled by last core
    uint32_t totalLoopTime = actualCodeNum / codeNumEachLoop;
    uint32_t leftCode = actualCodeNum % codeNumEachLoop;
    uint32_t eachCoreLoopTime = totalLoopTime / vecCoreNum;
    uint32_t leftLoopTime = totalLoopTime % vecCoreNum;
    if (leftLoopTime != 0) {
        if (blockIdx < leftLoopTime) {
            // Distribute remaining loops evenly among preceding cores
            codeNumEachCore = (eachCoreLoopTime + 1) *
                    codeNumEachLoop; // blockIdx: [0, leftLoopTime)
            aicoreCodeMoveOffset = blockIdx * codeNumEachCore;
        } else {
            codeNumEachCore = eachCoreLoopTime *
                    codeNumEachLoop; // blockIdx: [leftLoopTime, 47)
            aicoreCodeMoveOffset =
                    leftLoopTime * (eachCoreLoopTime + 1) * codeNumEachLoop +
                    (blockIdx - leftLoopTime) * codeNumEachCore;
        }
    } else {
        // Distribute loops evenly across all cores
        codeNumEachCore = eachCoreLoopTime *
                codeNumEachLoop; // blockIdx: [leftLoopTime, 47)
        aicoreCodeMoveOffset = blockIdx * codeNumEachCore;
    }
    // Tail block handled by last core
    if (blockIdx == vecCoreNum - 1) {
        codeNumEachCore = codeNumEachCore + leftCode; // blockIdx: [48]
        aicoreCodeMoveOffset = actualCodeNum - codeNumEachCore;
    }

    // Ensure alignment when allocating space, codeNum divisible by burstLen
    // Burst size per block, 1 burst contains 2 half data (value and index)
    burstSizeOfBlock = codeNum / burstLen * Utils::BURST_BLOCK_RATIO;
    // Burst size per loop
    burstSizeEachLoop = codeNumEachLoop / burstLen * Utils::BURST_BLOCK_RATIO;

    // Mask size per loop
    maskLenEachLoop = codeNumEachLoop / Utils::MASK_BIT_NUM;
    // Select repeat times per loop
    uint32_t validResultVecRepeats =
            queryNumEachLoop * codeNumEachLoop / Utils::VIC_HALF_FULL_MASK;
    selectLoopTime = validResultVecRepeats / Utils::SELECT_REPEAT_TIME;
    selectRemainder = static_cast<uint8_t>(
            validResultVecRepeats % Utils::SELECT_REPEAT_TIME);
}

__aicore__ inline void FaissDistFlatIp::Init(
        GM_ADDR query,
        GM_ADDR mask,
        GM_ADDR shaped,
        GM_ADDR actualSize,
        GM_ADDR dist,
        GM_ADDR maxDist,
        GM_ADDR flag,
        GM_ADDR workspace) {
    actualSizeGM.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint32_t*>(actualSize), DEFAULT_C0_SIZE);

    GetMaskParameters(actualSize);
    ComputeLoopParameters();

    queryGM.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(query), queryNum * dim);
    // mask is offset by query in searchPaged, maskBlockOffset is the offset of
    // computed databases in current searchPaged
    maskGM.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint8_t*>(mask) +
            maskBlockOffset / Utils::MASK_BIT_NUM);
    codeGM.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(shaped), dim * codeNum);
    distGM.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(dist), queryNum * codeNum);
    flagGM.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint16_t*>(flag),
            vecCoreNum * Utils::CUBE_ALIGN);
    distMaxGM.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(maxDist),
            queryNum * burstSizeOfBlock);
}

__aicore__ inline void FaissDistFlatIp::Process() {
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), matmulObj);

    // When databases are few, some cores may have zero computation
    if (codeNumEachCore == 0) {
        SetFlag(blockIdx);
        return;
    }

    // Allocate space in blocks, maximum UB usage per loop
    // dist count per loop: queryNumEachLoop * codeNumEachLoop
    // vmDist count per loop: queryNumEachLoop * burstSizeEachLoop
    pipe.InitBuffer(
            distQueue, 1, queryNumEachLoop * codeNumEachLoop * sizeof(half));
    pipe.InitBuffer(
            distExtremumQueue,
            1,
            queryNumEachLoop * burstSizeEachLoop * sizeof(half));
    pipe.InitBuffer(
            maskQue, 1, queryNumEachLoop * maskLenEachLoop * sizeof(uint8_t));

    matmulObj.Init(&tiling);

    // Query block loop iterations
    uint32_t queryLoopTime = queryNum / queryNumEachLoop;
    // Process query blocks
    for (uint32_t queryLoopIdx = 0; queryLoopIdx < queryLoopTime;
         queryLoopIdx++) {
        DistanceComputeLoop(
                aicoreCodeMoveOffset,
                codeNumEachCore,
                queryLoopIdx * queryNumEachLoop,
                queryNumEachLoop,
                false);
    }

    // Process query tail block
    uint32_t queryLastNum = queryNum % queryNumEachLoop;
    if (queryLastNum > 0) {
        DistanceComputeLoop(
                aicoreCodeMoveOffset,
                codeNumEachCore,
                queryLoopTime * queryNumEachLoop,
                queryLastNum,
                true);
    }

    matmulObj.End();

    SetFlag(blockIdx);
}

__aicore__ inline void FaissDistFlatIp::DistanceComputeLoop(
        uint32_t aicoreMoveOffset,
        uint32_t aicoreCodeNum,
        uint32_t queryMoveOffset,
        uint32_t queryMoveNum,
        bool isTail) {
    // Set query start position based on query offset
    GlobalTensor<half> curQueryGM = queryGM[queryMoveOffset * dim];
    matmulObj.SetTensorA(curQueryGM);

    // Code block loop iterations
    uint32_t codeLoopTime = aicoreCodeNum / codeNumEachLoop;
    // Process code blocks
    for (uint32_t codeLoopIdx = 0; codeLoopIdx < codeLoopTime; codeLoopIdx++) {
        CubeComputeLoop(
                aicoreMoveOffset + codeLoopIdx * codeNumEachLoop,
                codeNumEachLoop,
                queryMoveOffset,
                queryMoveNum,
                isTail);
    }

    // Process code tail block
    uint32_t codeLastNum = aicoreCodeNum % codeNumEachLoop;
    if (codeLastNum > 0) {
        CubeComputeLoop(
                aicoreMoveOffset + codeLoopTime * codeNumEachLoop,
                codeLastNum,
                queryMoveOffset,
                queryMoveNum,
                true);
    }
}

__aicore__ inline void FaissDistFlatIp::CopyDist2GM(
        const LocalTensor<half>& distTensor,
        uint32_t codeMoveOffset,
        uint32_t codeMoveNum,
        uint32_t queryMoveOffset,
        uint32_t queryMoveNum) {
    uint32_t startOffset = queryMoveOffset * codeNum + codeMoveOffset;
    uint16_t nBlock =
            static_cast<uint16_t>(Utils::DivUp(codeMoveNum, Utils::CUBE_ALIGN));
    DataCopyParams copyParam = {
            static_cast<uint16_t>(queryMoveNum),
            nBlock,
            static_cast<uint16_t>(
                    (codeNumEachLoop / Utils::CUBE_ALIGN) - nBlock),
            static_cast<uint16_t>((codeNum - codeMoveNum) / Utils::CUBE_ALIGN)};
    DataCopy(distGM[startOffset], distTensor, copyParam);
}

__aicore__ inline void FaissDistFlatIp::ComputeExtremum(
        const LocalTensor<half>& dist,
        uint32_t codeMoveNum,
        uint32_t queryMoveNum,
        LocalTensor<half>& distExtremum) {
    half zero = 0;
    Duplicate(distExtremum, zero, distExtremum.GetSize());
    uint32_t srcRepStride = burstLen * sizeof(half) / DEFAULT_C0_SIZE;
    uint32_t repeatTimes = codeMoveNum / burstLen;
    if (repeatTimes > 0) {
        for (uint32_t j = 0; j < queryMoveNum; j++) {
            WholeReduceMax(
                    distExtremum[j * burstSizeEachLoop],
                    dist[j * codeNumEachLoop],
                    burstLen,
                    repeatTimes,
                    1,
                    1,
                    srcRepStride);
        }
    }

    uint32_t lastNum = codeMoveNum % burstLen;
    if (lastNum > 0) {
        for (uint32_t j = 0; j < queryMoveNum; j++) {
            WholeReduceMax(
                    distExtremum
                            [j * burstSizeEachLoop +
                             repeatTimes * Utils::BURST_BLOCK_RATIO],
                    dist[j * codeNumEachLoop + repeatTimes * burstLen],
                    lastNum,
                    1,
                    1,
                    1,
                    srcRepStride);
        }
    }
}

__aicore__ inline void FaissDistFlatIp::CopyDistExtremum2GM(
        const LocalTensor<half>& distExtremum,
        uint32_t codeMoveOffset,
        uint32_t codeMoveNum,
        uint32_t queryMoveOffset,
        uint32_t queryMoveNum) {
    uint32_t dstOffset = queryMoveOffset * burstSizeOfBlock +
            codeMoveOffset / burstLen * Utils::BURST_BLOCK_RATIO;
    uint32_t burstNum = Utils::DivUp(codeMoveNum, burstLen);
    uint32_t blocks = Utils::DivUp(
            burstNum * Utils::BURST_BLOCK_RATIO, Utils::CUBE_ALIGN);
    DataCopyParams copyParam = {
            static_cast<uint16_t>(queryMoveNum),
            static_cast<uint16_t>(blocks),
            static_cast<uint16_t>(
                    burstSizeEachLoop / Utils::CUBE_ALIGN - blocks),
            static_cast<uint16_t>(
                    burstSizeOfBlock / Utils::CUBE_ALIGN - blocks)};
    DataCopy(distMaxGM[dstOffset], distExtremum, copyParam);
}

__aicore__ inline void FaissDistFlatIp::DoMask(
        uint32_t codeMoveOffset,
        uint32_t codeMoveNum,
        uint32_t queryMoveOffset,
        uint32_t queryMoveNum,
        LocalTensor<half>& dist) {
    if (maskFlag == 0) {
        return;
    }
    auto maskLocal = maskQue.AllocTensor<uint8_t>();
    // Mask offset for computed query: queryMoveOffset * maskLen
    // Mask offset for computed code: codeMoveOffset / Utils::MASK_BIT_NUM
    uint64_t maskOffset = queryMoveOffset * static_cast<uint64_t>(maskLen) +
            codeMoveOffset / Utils::MASK_BIT_NUM;

    for (uint32_t i = 0; i < queryMoveNum; i++) {
        DataCopy(
                maskLocal[i * maskLenEachLoop],
                maskGM[i * static_cast<uint64_t>(maskLen) + maskOffset],
                maskLenEachLoop);
    }
    maskQue.EnQue(maskLocal);
    maskLocal = maskQue.DeQue<uint8_t>();
    // dstBlkStride,src0BlkStride,src1BlkStride 1
    // dstRepStride,src0RepStride,src1RepStride 8
    BinaryRepeatParams param{1, 1, 1, 8, 8, 8};

    const uint32_t distOffset =
            Utils::SELECT_REPEAT_TIME * Utils::VIC_HALF_FULL_MASK;
    const uint32_t maskRepateOffset = distOffset / Utils::MASK_BIT_NUM;
    for (uint32_t i = 0; i < selectLoopTime; i++) {
        Select(dist[i * distOffset],
               maskLocal[i * maskRepateOffset],
               dist[i * distOffset],
               Utils::HALF_MIN,
               SELMODE::VSEL_TENSOR_SCALAR_MODE,
               Utils::VIC_HALF_FULL_MASK,
               Utils::SELECT_REPEAT_TIME,
               param);
    }
    if (selectRemainder != 0) {
        Select(dist[selectLoopTime * distOffset],
               maskLocal[selectLoopTime * maskRepateOffset],
               dist[selectLoopTime * distOffset],
               Utils::HALF_MIN,
               SELMODE::VSEL_TENSOR_SCALAR_MODE,
               Utils::VIC_HALF_FULL_MASK,
               selectRemainder,
               param);
    }

    maskQue.FreeTensor(maskLocal);
}

__aicore__ inline void FaissDistFlatIp::CubeComputeLoop(
        uint32_t codeMoveOffset,
        uint32_t codeMoveNum,
        uint32_t queryMoveOffset,
        uint32_t queryMoveNum,
        bool isTail) {
    LocalTensor<half> distTensor = distQueue.AllocTensor<half>();
    LocalTensor<half> distExtremumensor = distExtremumQueue.AllocTensor<half>();

    GlobalTensor<half> curLoopCodeGM = codeGM[codeMoveOffset * dim];
    matmulObj.SetTensorB(curLoopCodeGM, true);

    // Reset matmul internal state for each loop (singleCoreM/singleCoreN)
    matmulObj.SetTail(queryMoveNum, codeMoveNum, dim);

    matmulObj.IterateAll(distTensor);

    distQueue.EnQue(distTensor);
    distTensor = distQueue.DeQue<half>();

    DoMask(codeMoveOffset,
           codeMoveNum,
           queryMoveOffset,
           queryMoveNum,
           distTensor);

    ComputeExtremum(distTensor, codeMoveNum, queryMoveNum, distExtremumensor);

    // Destination pipeline Cast is PIPE_V, source pipeline DataCopy is
    // PIPE_MTE3 Cast and ReduceMax are vector instructions, executed serially
    // Wait for vector instructions to complete before copying dist and maxDist
    // to GM
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    CopyDist2GM(
            distTensor,
            codeMoveOffset,
            codeMoveNum,
            queryMoveOffset,
            queryMoveNum);
    CopyDistExtremum2GM(
            distExtremumensor,
            codeMoveOffset,
            codeMoveNum,
            queryMoveOffset,
            queryMoveNum);

    distQueue.FreeTensor(distTensor);
    distExtremumQueue.FreeTensor(distExtremumensor);

    // Destination pipeline DataCopy is PIPE_V, source pipeline DataCopy is
    // PIPE_MTE3 Matmul copies data from GM using MTE2, outputs via MTE3, avoid
    // overwriting results if matmul completes too fast
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
}
} // namespace IndexOps
#endif
