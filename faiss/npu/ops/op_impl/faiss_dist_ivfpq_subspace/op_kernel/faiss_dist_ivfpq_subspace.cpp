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

#define ASCENDC_CUBE_ONLY

#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#include "faiss_dist_ivfpq_subspace_tiling_data.h"

using namespace AscendC;
using namespace matmul;

namespace {
constexpr uint32_t CONST_ONE = 1;
constexpr uint32_t CONST_TWO = 2;
constexpr uint32_t FLOAT_DATA_BLOCK_SIZE = 8;
constexpr uint16_t IP_READY_ID = 1;
constexpr float SCALAR = -2.0;
constexpr uint8_t SYNC_MODE2 = 2;
constexpr uint32_t METRIC_INNER_PRODUCT = 0;
constexpr uint32_t METRIC_L2 = 1;

__aicore__ inline uint32_t AlignUpFloatBlock(uint32_t value) {
    return (value + FLOAT_DATA_BLOCK_SIZE - 1) / FLOAT_DATA_BLOCK_SIZE *
            FLOAT_DATA_BLOCK_SIZE;
}
} // namespace

namespace IndexOps {

class FaissDistIvfpqSubspace {
   public:
    __aicore__ inline FaissDistIvfpqSubspace(){};
    __aicore__ inline ~FaissDistIvfpqSubspace(){};
    __aicore__ inline void Init(
            GM_ADDR query,
            GM_ADDR codeBook,
            GM_ADDR distance,
            GM_ADDR workspace,
            const FaissDistIvfpqSubspaceTilingData* __restrict tilingData,
            TPipe* tPipe);
    __aicore__ inline void InitPad(
            GM_ADDR query,
            GM_ADDR codeBook,
            GM_ADDR distance,
            const FaissDistIvfpqSubspaceTilingData* __restrict tilingData,
            TPipe* tPipe);
    __aicore__ inline void Process();
    __aicore__ inline void ProcessPad();

   private:
    __aicore__ inline void ParseTilingData(
            const FaissDistIvfpqSubspaceTilingData* __restrict tilingData);
    __aicore__ inline void ComputeQueryL2Norm(
            uint32_t subSpaceIdx,
            uint32_t batchOffset);
    __aicore__ inline void CopyQueryPad(
            uint32_t subSpaceIdx,
            uint32_t batchOffset);
    __aicore__ inline void ComputeQueryL2NormPad(
            uint32_t subSpaceIdx,
            uint32_t batchOffset);
    __aicore__ inline void ComputeDistance(
            uint64_t taskIdx,
            uint32_t subSpaceIdx,
            uint32_t baseBlockIdx,
            uint32_t batchOffset);
    __aicore__ inline void ComputeDistancePad(
            uint64_t taskIdx,
            uint32_t subSpaceIdx,
            uint32_t baseBlockIdx,
            uint32_t batchOffset);
    __aicore__ inline void ComputeCodeBookL2Norm(uint64_t codeBookOffset);
    __aicore__ inline void CopyCodeBookPad(uint64_t codeBookOffset);
    __aicore__ inline void ComputeCodeBookL2NormPad(uint64_t codeBookOffset);
    __aicore__ inline void ComputeInnerProductPad();
    __aicore__ inline void ComputeIpMuls(uint64_t ipOffset);
    __aicore__ inline void CopyOutInnerProduct(
            uint64_t ipOffset,
            uint64_t nBlockOffset,
            uint32_t subSpaceIdx,
            uint32_t batchOffset);
    __aicore__ inline void AddDistance();
    __aicore__ inline void CopyOutDistance(
            uint64_t nBlockOffset,
            uint32_t subSpaceIdx,
            uint32_t batchOffset);
    __aicore__ inline uint16_t GetDistanceDstGap();

   private:
    TPipe pipe;

    GlobalTensor<float> queryGm;
    GlobalTensor<float> codeBookGm;
    GlobalTensor<float> distanceGm;
    GlobalTensor<float> ipGm;

    LocalTensor<float>
            queryNormBrcbUb; // UB上batch条query广播后的L2Norm数据[batch,
                             // nBlockTile/2]
    LocalTensor<float> ipUb; // UB上每个vector核的内积结果[batch, nBlockTile/2]
    LocalTensor<float>
            distanceEnqueUb; // UB上每个vector核计算的的L2距离结果[batch,
                             // nBlockTile/2]
    LocalTensor<float> queryPadUb;
    LocalTensor<float> codeBookPadUb;
    LocalTensor<float> ipMulTmpUb;

    // 输入query的队列
    TQue<AscendC::TPosition::VECIN, CONST_ONE> queryQueue;
    TQue<AscendC::TPosition::VECIN, CONST_ONE> codeBookQueue;
    TQue<AscendC::TPosition::VECIN, CONST_ONE> ipQueue;
    TQue<AscendC::TPosition::VECOUT, CONST_ONE> distResultQueue;

    TBuf<AscendC::TPosition::VECCALC> queryNormBuf;
    TBuf<AscendC::TPosition::VECCALC> queryNormBrcbBuf;

    TBuf<AscendC::TPosition::VECCALC> codeBookNormBuf;
    TBuf<AscendC::TPosition::VECCALC> queryPadBuf;
    TBuf<AscendC::TPosition::VECCALC> codeBookPadBuf;
    TBuf<AscendC::TPosition::VECCALC> ipMulTmpBuf;
    TBuf<AscendC::TPosition::VECCALC> ipResultBuf;
    int64_t blockIdx = 0;
    uint32_t batch = 0;
    uint32_t dim = 0;
    uint32_t subSpaceNum = 0;
    uint32_t kSub = 0;
    uint32_t dSub = 0;
    uint32_t dSubPad = 0;
    uint32_t metricType = METRIC_INNER_PRODUCT;
    uint32_t nBlockTile = 0;
    uint32_t nBlockTilePerVec = 0;
    uint32_t nBlockNum = 0;
    uint32_t totalTaskNum = 0;
    uint32_t usedCoreNum = 0;
};

__aicore__ inline void FaissDistIvfpqSubspace::Init(
        GM_ADDR query,
        GM_ADDR codeBook,
        GM_ADDR distance,
        GM_ADDR workspace,
        const FaissDistIvfpqSubspaceTilingData* __restrict tilingData,
        TPipe* tPipe) {
    this->blockIdx = GetBlockIdx();
    this->pipe = *tPipe;
    ParseTilingData(tilingData);
    this->nBlockTilePerVec = this->nBlockTile / CONST_TWO;

    this->queryGm.SetGlobalBuffer((__gm__ float*)query);
    this->codeBookGm.SetGlobalBuffer((__gm__ float*)codeBook);
    this->distanceGm.SetGlobalBuffer((__gm__ float*)distance);

    pipe.InitBuffer(
            queryQueue, CONST_ONE, this->batch * this->dSub * sizeof(float));
    pipe.InitBuffer(
            codeBookQueue,
            CONST_ONE,
            this->nBlockTilePerVec * this->dSub * sizeof(float));
    pipe.InitBuffer(
            ipQueue,
            CONST_ONE,
            this->batch * this->nBlockTilePerVec * sizeof(float));
    pipe.InitBuffer(
            distResultQueue,
            CONST_ONE,
            this->batch * this->nBlockTilePerVec * sizeof(float));

    pipe.InitBuffer(queryNormBuf, this->batch * sizeof(float));
    pipe.InitBuffer(
            queryNormBrcbBuf,
            this->batch * this->nBlockTilePerVec * sizeof(float));

    pipe.InitBuffer(codeBookNormBuf, this->nBlockTilePerVec * sizeof(float));

    queryNormBrcbUb = queryNormBrcbBuf.Get<float>();
    ipGm.SetGlobalBuffer((__gm__ float*)workspace);
}

__aicore__ inline void FaissDistIvfpqSubspace::InitPad(
        GM_ADDR query,
        GM_ADDR codeBook,
        GM_ADDR distance,
        const FaissDistIvfpqSubspaceTilingData* __restrict tilingData,
        TPipe* tPipe) {
    this->blockIdx = GetBlockIdx();
    this->pipe = *tPipe;
    ParseTilingData(tilingData);
    this->nBlockTilePerVec = this->nBlockTile / CONST_TWO;
    this->dSubPad = AlignUpFloatBlock(this->dSub);

    this->queryGm.SetGlobalBuffer((__gm__ float*)query);
    this->codeBookGm.SetGlobalBuffer((__gm__ float*)codeBook);
    this->distanceGm.SetGlobalBuffer((__gm__ float*)distance);

    pipe.InitBuffer(
            distResultQueue,
            CONST_ONE,
            this->batch * this->nBlockTilePerVec * sizeof(float));
    pipe.InitBuffer(
            queryNormBuf, AlignUpFloatBlock(this->batch) * sizeof(float));
    pipe.InitBuffer(
            queryNormBrcbBuf,
            this->batch * this->nBlockTilePerVec * sizeof(float));
    pipe.InitBuffer(
            codeBookNormBuf,
            AlignUpFloatBlock(this->nBlockTilePerVec) * sizeof(float));
    pipe.InitBuffer(queryPadBuf, this->batch * this->dSubPad * sizeof(float));
    pipe.InitBuffer(
            codeBookPadBuf,
            this->nBlockTilePerVec * this->dSubPad * sizeof(float));
    uint32_t ipMulRows = this->batch > this->nBlockTilePerVec
            ? this->batch
            : this->nBlockTilePerVec;
    pipe.InitBuffer(ipMulTmpBuf, ipMulRows * this->dSubPad * sizeof(float));
    pipe.InitBuffer(
            ipResultBuf, this->batch * this->nBlockTilePerVec * sizeof(float));

    queryNormBrcbUb = queryNormBrcbBuf.Get<float>();
    queryPadUb = queryPadBuf.Get<float>();
    codeBookPadUb = codeBookPadBuf.Get<float>();
    ipMulTmpUb = ipMulTmpBuf.Get<float>();
    ipUb = ipResultBuf.Get<float>();
}

__aicore__ inline void FaissDistIvfpqSubspace::ParseTilingData(
        const FaissDistIvfpqSubspaceTilingData* __restrict tilingData) {
    this->subSpaceNum = tilingData->subSpaceNum;
    this->batch = tilingData->batchTile;
    this->dim = tilingData->dim;
    this->kSub = tilingData->kSub;
    this->dSub = tilingData->dSub;
    this->metricType = tilingData->metricType;
    this->nBlockTile = tilingData->nBlockTile;
    this->nBlockNum = tilingData->nBlockNum;
    this->totalTaskNum = tilingData->totalTaskNum;
    this->usedCoreNum = tilingData->usedCoreNum;
}

__aicore__ inline void FaissDistIvfpqSubspace::Process() {
    uint64_t totalVecTaskNum = static_cast<uint64_t>(totalTaskNum) * CONST_TWO;
    uint64_t coreStep = static_cast<uint64_t>(usedCoreNum) * CONST_TWO;
    uint64_t taskNumPerBatch = static_cast<uint64_t>(subSpaceNum) * nBlockNum;
    for (uint64_t taskIdx = blockIdx; taskIdx < totalVecTaskNum;
         taskIdx += coreStep) {
        uint64_t curAicIdx = taskIdx / CONST_TWO;
        uint64_t taskInBatch = curAicIdx % taskNumPerBatch;
        uint32_t batchOffset = static_cast<uint32_t>(
                curAicIdx / taskNumPerBatch * this->batch);
        curAicIdx = taskInBatch;
        uint32_t subSpaceIdx = static_cast<uint32_t>(
                curAicIdx / nBlockNum); // 当前AICORE处理的子空间idx
        uint32_t nBlockIdx = static_cast<uint32_t>(
                curAicIdx % nBlockNum); // 当前AICORE处理的码本基本块idx
        // Vector: 将nBlockTile条codeBook拆成两份, 每个Vector负责处理
        // nBlockTile/2 条码本数据的计算
        ComputeDistance(taskIdx, subSpaceIdx, nBlockIdx, batchOffset);
    }
    AscendC::SyncAll();
}

__aicore__ inline void FaissDistIvfpqSubspace::ProcessPad() {
    uint64_t totalVecTaskNum = static_cast<uint64_t>(totalTaskNum) * CONST_TWO;
    uint64_t coreStep = static_cast<uint64_t>(usedCoreNum) * CONST_TWO;
    uint64_t taskNumPerBatch = static_cast<uint64_t>(subSpaceNum) * nBlockNum;
    for (uint64_t taskIdx = blockIdx; taskIdx < totalVecTaskNum;
         taskIdx += coreStep) {
        uint64_t curAicIdx = taskIdx / CONST_TWO;
        uint64_t taskInBatch = curAicIdx % taskNumPerBatch;
        uint32_t batchOffset = static_cast<uint32_t>(
                curAicIdx / taskNumPerBatch * this->batch);
        curAicIdx = taskInBatch;
        uint32_t subSpaceIdx = static_cast<uint32_t>(curAicIdx / nBlockNum);
        uint32_t nBlockIdx = static_cast<uint32_t>(curAicIdx % nBlockNum);
        ComputeDistancePad(taskIdx, subSpaceIdx, nBlockIdx, batchOffset);
    }
    AscendC::SyncAll();
}

__aicore__ inline void FaissDistIvfpqSubspace::ComputeDistance(
        uint64_t taskIdx,
        uint32_t subSpaceIdx,
        uint32_t baseBlockIdx,
        uint32_t batchOffset) {
    // AI Core上Vector核的ID
    uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
    uint64_t codeBookOffset = static_cast<uint64_t>(subSpaceIdx) * kSub * dSub +
            static_cast<uint64_t>(baseBlockIdx) * nBlockTile * dSub;
    uint64_t curAicIdx = taskIdx / CONST_TWO;
    uint64_t ipOffset = curAicIdx * batch * nBlockTile;
    uint64_t nBlockOffset = static_cast<uint64_t>(baseBlockIdx) * nBlockTile;
    if (subBlockIdx == CONST_ONE) {
        codeBookOffset += nBlockTilePerVec * dSub;
        ipOffset += nBlockTilePerVec;
        nBlockOffset += nBlockTilePerVec;
    }

    if (metricType == METRIC_INNER_PRODUCT) {
        AscendC::CrossCoreWaitFlag(IP_READY_ID);
        CopyOutInnerProduct(ipOffset, nBlockOffset, subSpaceIdx, batchOffset);
        return;
    }

    // step1: 将当前子空间的batch条query搬入UB, 并计算L2Norm, 且broadcast
    ComputeQueryL2Norm(
            subSpaceIdx,
            batchOffset); // -> queryNormBrcbUb[batch, nBlockTilePerVec]
    AscendC::PipeBarrier<PIPE_V>();

    // step2: 将当前子空间的NBlockTile/2 条码本搬入UB, 并计算L2Norm, 且broadcast
    ComputeCodeBookL2Norm(
            codeBookOffset); // -> distanceEnqueUb[batch, nBlockTilePerVec]
    AscendC::PipeBarrier<PIPE_V>();

    // step3: 等待cube计算完ipGm [batch, nBlockTile]
    AscendC::CrossCoreWaitFlag(IP_READY_ID);

    // step4: 将当前vec负责的一半内积结果搬入UB, 并逐元素乘-2
    ComputeIpMuls(ipOffset); // -> ipUb[batch, nBlockTilePerVec]
    AscendC::PipeBarrier<PIPE_V>();

    // step5: 计算Add: distanceEnqueUb + queryNormBrcbUb + ipUb
    AddDistance(); // -> distanceUb[batch, nBlockTilePerVec]

    // step6: 将计算出来的 distance[batch, nBlockTile]的结果, 按照目标格式,
    // 搬出到GM上
    CopyOutDistance(nBlockOffset, subSpaceIdx, batchOffset); // -> distanceGm
}

__aicore__ inline void FaissDistIvfpqSubspace::ComputeDistancePad(
        uint64_t taskIdx,
        uint32_t subSpaceIdx,
        uint32_t baseBlockIdx,
        uint32_t batchOffset) {
    (void)taskIdx;
    uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
    uint64_t codeBookOffset = static_cast<uint64_t>(subSpaceIdx) * kSub * dSub +
            static_cast<uint64_t>(baseBlockIdx) * nBlockTile * dSub;
    uint64_t nBlockOffset = static_cast<uint64_t>(baseBlockIdx) * nBlockTile;
    if (subBlockIdx == CONST_ONE) {
        codeBookOffset += nBlockTilePerVec * dSub;
        nBlockOffset += nBlockTilePerVec;
    }

    if (metricType == METRIC_INNER_PRODUCT) {
        CopyQueryPad(subSpaceIdx, batchOffset);
        CopyCodeBookPad(codeBookOffset);
        ComputeInnerProductPad();
        AscendC::PipeBarrier<PIPE_V>();

        distanceEnqueUb = distResultQueue.AllocTensor<float>();
        AscendC::Adds(
                distanceEnqueUb, ipUb, 0.0f, this->batch * nBlockTilePerVec);
        AscendC::PipeBarrier<PIPE_V>();
        distResultQueue.EnQue(distanceEnqueUb);
    } else {
        ComputeQueryL2NormPad(subSpaceIdx, batchOffset);
        AscendC::PipeBarrier<PIPE_V>();

        ComputeCodeBookL2NormPad(codeBookOffset);
        AscendC::PipeBarrier<PIPE_V>();

        ComputeInnerProductPad();
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Muls(ipUb, ipUb, SCALAR, this->batch * nBlockTilePerVec);
        AscendC::PipeBarrier<PIPE_V>();
        AddDistance();
    }

    CopyOutDistance(nBlockOffset, subSpaceIdx, batchOffset);
}

__aicore__ inline void FaissDistIvfpqSubspace::ComputeQueryL2Norm(
        uint32_t subSpaceIdx,
        uint32_t batchOffset) {
    // copyin
    LocalTensor<float> queryEnqueUb = queryQueue.AllocTensor<float>();
    uint16_t blockCount = static_cast<uint16_t>(this->batch);
    uint16_t blockLen =
            static_cast<uint16_t>(this->dSub / FLOAT_DATA_BLOCK_SIZE);
    uint16_t srcGap = static_cast<uint16_t>(
            (static_cast<uint64_t>(this->dim) - this->dSub) /
            FLOAT_DATA_BLOCK_SIZE);
    uint16_t dstGap = 0;
    DataCopyParams repeatParams{blockCount, blockLen, srcGap, dstGap};
    AscendC::DataCopy(
            queryEnqueUb,
            queryGm[static_cast<uint64_t>(batchOffset) * this->dim +
                    static_cast<uint64_t>(subSpaceIdx) * this->dSub],
            repeatParams);
    AscendC::PipeBarrier<PIPE_ALL>();
    queryQueue.EnQue(queryEnqueUb);

    // 计算L2Norm
    LocalTensor<float> queryDequeUb = queryQueue.DeQue<float>();

    // Mul
    AscendC::Mul(
            queryDequeUb, queryDequeUb, queryDequeUb, this->batch * this->dSub);
    AscendC::PipeBarrier<PIPE_V>();

    // ReduceSum
    AscendC::LocalTensor<float> reduceSumResult = queryNormBuf.Get<float>();
    AscendC::WholeReduceSum<float>(
            reduceSumResult,                     // dst
            queryDequeUb,                        // src
            this->dSub,                          // mask
            this->batch,                         // repeatTime
            1,                                   // dstRepStride
            1,                                   // srcBlkStride
            this->dSub / FLOAT_DATA_BLOCK_SIZE); // srcRepStride
    AscendC::PipeBarrier<PIPE_V>();

    // Broadcast
    const uint32_t dstShape_[] = {this->batch, nBlockTilePerVec};
    const uint32_t srcShape_[] = {this->batch, CONST_ONE};
    AscendC::Broadcast<float, CONST_TWO, CONST_ONE>(
            queryNormBrcbUb, reduceSumResult, dstShape_, srcShape_);
    AscendC::PipeBarrier<PIPE_V>();
    queryQueue.FreeTensor(queryDequeUb);
}

__aicore__ inline void FaissDistIvfpqSubspace::CopyQueryPad(
        uint32_t subSpaceIdx,
        uint32_t batchOffset) {
    AscendC::Duplicate(queryPadUb, 0.0f, this->batch * this->dSubPad);
    AscendC::PipeBarrier<PIPE_V>();

    DataCopyExtParams copyParams;
    copyParams.blockCount = static_cast<uint16_t>(this->batch);
    copyParams.blockLen = static_cast<uint32_t>(this->dSub * sizeof(float));
    copyParams.srcStride =
            static_cast<uint32_t>((this->dim - this->dSub) * sizeof(float));
    copyParams.dstStride = 0;
    DataCopyPadExtParams<float> padParams{
            true, 0, static_cast<uint8_t>(this->dSubPad - this->dSub), 0.0f};
    AscendC::DataCopyPad(
            queryPadUb,
            queryGm[static_cast<uint64_t>(batchOffset) * this->dim +
                    static_cast<uint64_t>(subSpaceIdx) * this->dSub],
            copyParams,
            padParams);
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void FaissDistIvfpqSubspace::ComputeQueryL2NormPad(
        uint32_t subSpaceIdx,
        uint32_t batchOffset) {
    CopyQueryPad(subSpaceIdx, batchOffset);
    AscendC::Mul(
            ipMulTmpUb, queryPadUb, queryPadUb, this->batch * this->dSubPad);
    AscendC::PipeBarrier<PIPE_V>();

    LocalTensor<float> reduceSumResult = queryNormBuf.Get<float>();
    AscendC::WholeReduceSum<float>(
            reduceSumResult,
            ipMulTmpUb,
            this->dSubPad,
            this->batch,
            1,
            1,
            this->dSubPad / FLOAT_DATA_BLOCK_SIZE);
    AscendC::PipeBarrier<PIPE_V>();

    const uint32_t dstShape[] = {this->batch, nBlockTilePerVec};
    const uint32_t srcShape[] = {this->batch, CONST_ONE};
    AscendC::Broadcast<float, CONST_TWO, CONST_ONE>(
            queryNormBrcbUb, reduceSumResult, dstShape, srcShape);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void FaissDistIvfpqSubspace::ComputeCodeBookL2Norm(
        uint64_t codeBookOffset) {
    // copyin
    LocalTensor<float> codeBookEnqueUb = codeBookQueue.AllocTensor<float>();
    AscendC::DataCopy(
            codeBookEnqueUb,
            codeBookGm[codeBookOffset],
            nBlockTilePerVec * dSub);
    AscendC::PipeBarrier<PIPE_ALL>();
    codeBookQueue.EnQue(codeBookEnqueUb);

    // 计算L2Norm
    LocalTensor<float> codeBookDequeUb = codeBookQueue.DeQue<float>();

    // Mul
    AscendC::Mul(
            codeBookDequeUb,
            codeBookDequeUb,
            codeBookDequeUb,
            nBlockTilePerVec * dSub);
    AscendC::PipeBarrier<PIPE_V>();

    // ReduceSum
    AscendC::LocalTensor<float> codeBookNormResult =
            codeBookNormBuf.Get<float>();
    AscendC::WholeReduceSum<float>(
            codeBookNormResult,                  // dst
            codeBookDequeUb,                     // src
            this->dSub,                          // mask
            this->nBlockTilePerVec,              // repeatTime
            1,                                   // dstRepStride
            1,                                   // srcBlkStride
            this->dSub / FLOAT_DATA_BLOCK_SIZE); // srcRepStride
    AscendC::PipeBarrier<PIPE_V>();

    // Broadcast
    const uint32_t dstShape_[] = {this->batch, nBlockTilePerVec};
    const uint32_t srcShape_[] = {CONST_ONE, nBlockTilePerVec};
    distanceEnqueUb = distResultQueue.AllocTensor<float>();
    AscendC::Broadcast<float, CONST_TWO, 0>(
            distanceEnqueUb, codeBookNormResult, dstShape_, srcShape_);
    AscendC::PipeBarrier<PIPE_V>();
    codeBookQueue.FreeTensor(codeBookDequeUb);
}

__aicore__ inline void FaissDistIvfpqSubspace::CopyCodeBookPad(
        uint64_t codeBookOffset) {
    AscendC::Duplicate(codeBookPadUb, 0.0f, nBlockTilePerVec * this->dSubPad);
    AscendC::PipeBarrier<PIPE_V>();

    DataCopyExtParams copyParams;
    copyParams.blockCount = static_cast<uint16_t>(nBlockTilePerVec);
    copyParams.blockLen = static_cast<uint32_t>(this->dSub * sizeof(float));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPadExtParams<float> padParams{
            true, 0, static_cast<uint8_t>(this->dSubPad - this->dSub), 0.0f};
    AscendC::DataCopyPad(
            codeBookPadUb, codeBookGm[codeBookOffset], copyParams, padParams);
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void FaissDistIvfpqSubspace::ComputeCodeBookL2NormPad(
        uint64_t codeBookOffset) {
    CopyCodeBookPad(codeBookOffset);
    LocalTensor<float> codeBookNormResult = codeBookNormBuf.Get<float>();
    AscendC::Mul(
            ipMulTmpUb,
            codeBookPadUb,
            codeBookPadUb,
            nBlockTilePerVec * this->dSubPad);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum<float>(
            codeBookNormResult,
            ipMulTmpUb,
            this->dSubPad,
            this->nBlockTilePerVec,
            1,
            1,
            this->dSubPad / FLOAT_DATA_BLOCK_SIZE);
    AscendC::PipeBarrier<PIPE_V>();

    const uint32_t dstShape[] = {this->batch, nBlockTilePerVec};
    const uint32_t srcShape[] = {CONST_ONE, nBlockTilePerVec};
    distanceEnqueUb = distResultQueue.AllocTensor<float>();
    AscendC::Broadcast<float, CONST_TWO, 0>(
            distanceEnqueUb, codeBookNormResult, dstShape, srcShape);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void FaissDistIvfpqSubspace::ComputeInnerProductPad() {
    AscendC::Duplicate(ipUb, 0.0f, this->batch * nBlockTilePerVec);
    AscendC::PipeBarrier<PIPE_ALL>();
    for (uint32_t batchIdx = 0; batchIdx < this->batch; batchIdx++) {
        for (uint32_t codeIdx = 0; codeIdx < nBlockTilePerVec; codeIdx++) {
            float sum = 0.0f;
            for (uint32_t dimIdx = 0; dimIdx < this->dSub; dimIdx++) {
                sum += queryPadUb.GetValue(batchIdx * this->dSubPad + dimIdx) *
                        codeBookPadUb.GetValue(
                                codeIdx * this->dSubPad + dimIdx);
            }
            ipUb.SetValue(batchIdx * nBlockTilePerVec + codeIdx, sum);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void FaissDistIvfpqSubspace::ComputeIpMuls(
        uint64_t ipOffset) {
    // copyin
    LocalTensor<float> ipEnqueUb = ipQueue.AllocTensor<float>();
    AscendC::DataCopyParams copyParams{
            static_cast<uint16_t>(this->batch),
            static_cast<uint16_t>(nBlockTilePerVec / FLOAT_DATA_BLOCK_SIZE),
            static_cast<uint16_t>(
                    (this->nBlockTile - nBlockTilePerVec) /
                    FLOAT_DATA_BLOCK_SIZE),
            0};
    AscendC::DataCopy(ipEnqueUb, ipGm[ipOffset], copyParams);
    AscendC::PipeBarrier<PIPE_ALL>();
    ipQueue.EnQue(ipEnqueUb);
    // muls -2
    ipUb = ipQueue.DeQue<float>();
    AscendC::Muls(ipUb, ipUb, SCALAR, this->batch * nBlockTilePerVec);
    AscendC::PipeBarrier<PIPE_V>();
    ipQueue.FreeTensor(ipEnqueUb);
}

__aicore__ inline void FaissDistIvfpqSubspace::CopyOutInnerProduct(
        uint64_t ipOffset,
        uint64_t nBlockOffset,
        uint32_t subSpaceIdx,
        uint32_t batchOffset) {
    LocalTensor<float> ipEnqueUb = ipQueue.AllocTensor<float>();
    AscendC::DataCopyParams inParams{
            static_cast<uint16_t>(this->batch),
            static_cast<uint16_t>(nBlockTilePerVec / FLOAT_DATA_BLOCK_SIZE),
            static_cast<uint16_t>(
                    (this->nBlockTile - nBlockTilePerVec) /
                    FLOAT_DATA_BLOCK_SIZE),
            0};
    AscendC::DataCopy(ipEnqueUb, ipGm[ipOffset], inParams);
    AscendC::PipeBarrier<PIPE_ALL>();
    ipQueue.EnQue(ipEnqueUb);

    uint64_t distanceOffset = static_cast<uint64_t>(batchOffset) *
                    this->subSpaceNum * this->kSub +
            nBlockOffset + static_cast<uint64_t>(subSpaceIdx) * this->kSub;
    LocalTensor<float> ipDequeUb = ipQueue.DeQue<float>();
    AscendC::DataCopyParams outParams{
            static_cast<uint16_t>(this->batch),
            static_cast<uint16_t>(nBlockTilePerVec / FLOAT_DATA_BLOCK_SIZE),
            0,
            GetDistanceDstGap()};
    AscendC::DataCopy(distanceGm[distanceOffset], ipDequeUb, outParams);
    AscendC::PipeBarrier<PIPE_ALL>();
    ipQueue.FreeTensor(ipDequeUb);
}

__aicore__ inline uint16_t FaissDistIvfpqSubspace::GetDistanceDstGap() {
    return static_cast<uint16_t>(
            (static_cast<uint64_t>(this->subSpaceNum) * this->kSub -
             nBlockTilePerVec) /
            FLOAT_DATA_BLOCK_SIZE);
}

__aicore__ inline void FaissDistIvfpqSubspace::AddDistance() {
    AscendC::Add(
            distanceEnqueUb,
            distanceEnqueUb,
            queryNormBrcbUb,
            nBlockTilePerVec * this->batch);
    AscendC::PipeBarrier<PIPE_V>();
    // + ipUb
    AscendC::Add(
            distanceEnqueUb,
            distanceEnqueUb,
            ipUb,
            nBlockTilePerVec * this->batch);
    AscendC::PipeBarrier<PIPE_V>();
    distResultQueue.EnQue(distanceEnqueUb);
}

__aicore__ inline void FaissDistIvfpqSubspace::CopyOutDistance(
        uint64_t nBlockOffset,
        uint32_t subSpaceIdx,
        uint32_t batchOffset) {
    uint64_t distanceOffset = static_cast<uint64_t>(batchOffset) *
                    this->subSpaceNum * this->kSub +
            nBlockOffset + static_cast<uint64_t>(subSpaceIdx) * this->kSub;
    LocalTensor<float> distanceDequeUb = distResultQueue.DeQue<float>();
    AscendC::DataCopyParams copyParams{
            static_cast<uint16_t>(this->batch), // blockCount
            static_cast<uint16_t>(
                    nBlockTilePerVec / FLOAT_DATA_BLOCK_SIZE), // blockLen
            0,                                                 // srcGap
            GetDistanceDstGap()};                              // dstGap
    AscendC::DataCopy(distanceGm[distanceOffset], distanceDequeUb, copyParams);
    AscendC::PipeBarrier<PIPE_ALL>();
    distResultQueue.FreeTensor(distanceDequeUb);
}

class IvfpqSubspaceDistanceMatmul {
   public:
    __aicore__ inline IvfpqSubspaceDistanceMatmul(){};
    __aicore__ inline void Init(
            GM_ADDR query,
            GM_ADDR codeBook,
            GM_ADDR workspace,
            const FaissDistIvfpqSubspaceTilingData* __restrict tilingData,
            const TCubeTiling& tiling);
    __aicore__ inline void Process();
    __aicore__ inline void ParseTilingData(
            const FaissDistIvfpqSubspaceTilingData* __restrict tilingData);
    __aicore__ inline void ComputeInnerProduct(
            uint64_t taskIdx,
            uint32_t subSpaceIdx,
            uint32_t baseBlockIdx,
            uint32_t batchOffset);

    using AType = MatmulType<TPosition::GM, CubeFormat::ND, float>;
    using BType = MatmulType<TPosition::GM, CubeFormat::ND, float, true>;
    using CType = MatmulType<TPosition::GM, CubeFormat::ND, float>;
    Matmul<AType, BType, CType> matmulObj;

    GlobalTensor<float> queryGm;
    GlobalTensor<float> codeBookGm;
    GlobalTensor<float> mmResGm;

    TCubeTiling cubeTiling;

    int64_t blockIdx = 0;
    uint32_t batch = 0;
    uint32_t subSpaceNum = 0;
    uint32_t dim = 0;
    uint32_t kSub = 0;
    uint32_t dSub = 0;

    uint32_t nBlockTile = 0;
    uint32_t nBlockNum = 0;
    uint32_t totalTaskNum = 0;
    uint32_t usedCoreNum = 0;
};

__aicore__ inline void IvfpqSubspaceDistanceMatmul::Init(
        GM_ADDR query,
        GM_ADDR codeBook,
        GM_ADDR workspace,
        const FaissDistIvfpqSubspaceTilingData* __restrict tilingData,
        const TCubeTiling& tiling) {
    this->blockIdx = GetBlockIdx();
    this->cubeTiling = tiling;
    ParseTilingData(tilingData);

    this->queryGm.SetGlobalBuffer((__gm__ float*)query);
    this->codeBookGm.SetGlobalBuffer((__gm__ float*)codeBook);
    this->mmResGm.SetGlobalBuffer((__gm__ float*)workspace);

    matmulObj.SetOrgShape(this->batch, this->nBlockTile, this->dim, this->dSub);
}

__aicore__ inline void IvfpqSubspaceDistanceMatmul::ParseTilingData(
        const FaissDistIvfpqSubspaceTilingData* __restrict tilingData) {
    this->batch = tilingData->batchTile;
    this->subSpaceNum = tilingData->subSpaceNum;
    this->dim = tilingData->dim;
    this->kSub = tilingData->kSub;
    this->dSub = tilingData->dSub;
    this->nBlockTile = tilingData->nBlockTile;
    this->nBlockNum = tilingData->nBlockNum;
    this->totalTaskNum = tilingData->totalTaskNum;
    this->usedCoreNum = tilingData->usedCoreNum;
}

__aicore__ inline void IvfpqSubspaceDistanceMatmul::Process() {
    uint64_t taskNumPerBatch = static_cast<uint64_t>(subSpaceNum) * nBlockNum;
    for (uint64_t taskIdx = blockIdx; taskIdx < totalTaskNum;
         taskIdx += usedCoreNum) {
        uint32_t subSpaceIdx = static_cast<uint32_t>(
                taskIdx / nBlockNum); // 当前AICORE处理的子空间idx
        uint64_t taskInBatch = taskIdx % taskNumPerBatch;
        uint32_t batchOffset =
                static_cast<uint32_t>(taskIdx / taskNumPerBatch * this->batch);
        subSpaceIdx = static_cast<uint32_t>(taskInBatch / nBlockNum);
        uint32_t baseBlockIdx = static_cast<uint32_t>(taskInBatch % nBlockNum);
        ComputeInnerProduct(taskIdx, subSpaceIdx, baseBlockIdx, batchOffset);
        AscendC::CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(IP_READY_ID);
    }
    matmulObj.End();
}

__aicore__ inline void IvfpqSubspaceDistanceMatmul::ComputeInnerProduct(
        uint64_t taskIdx,
        uint32_t subSpaceIdx,
        uint32_t baseBlockIdx,
        uint32_t batchOffset) {
    uint64_t queryGmOffset = static_cast<uint64_t>(batchOffset) * this->dim +
            static_cast<uint64_t>(subSpaceIdx) * this->dSub;
    uint64_t codeBookGmOffset =
            (static_cast<uint64_t>(subSpaceIdx) * this->kSub +
             static_cast<uint64_t>(baseBlockIdx) * this->nBlockTile) *
            this->dSub;
    uint64_t mmResGmOffset = taskIdx * this->batch * this->nBlockTile;

    matmulObj.SetSingleShape(this->batch, this->nBlockTile, this->dSub);
    matmulObj.SetTensorA(queryGm[queryGmOffset]);
    matmulObj.SetTensorB(codeBookGm[codeBookGmOffset], true);
    matmulObj.template IterateAll(mmResGm[mmResGmOffset]);
}

} // namespace IndexOps

extern "C" __global__ __aicore__ void faiss_dist_ivfpq_subspace(
        GM_ADDR query,
        GM_ADDR codeBook,
        GM_ADDR distance,
        GM_ADDR workspace,
        GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    TPipe tPipe;
    REGISTER_TILING_DEFAULT(FaissDistIvfpqSubspaceTilingData);
    GET_TILING_DATA_WITH_STRUCT(
            FaissDistIvfpqSubspaceTilingData, tiling_data, tiling);
    TCubeTiling tCubeTiling;

    if (TILING_KEY_IS(0)) {
        const bool usePadPath = tiling_data.dSub < FLOAT_DATA_BLOCK_SIZE;
        if ASCEND_IS_AIC {
            if (!usePadPath) {
                tCubeTiling = tiling_data.cubeTiling;
                IndexOps::IvfpqSubspaceDistanceMatmul matmulOp;
                matmulOp.Init(
                        query, codeBook, workspace, &tiling_data, tCubeTiling);
                REGIST_MATMUL_OBJ(
                        &tPipe,
                        GetSysWorkSpacePtr(),
                        matmulOp.matmulObj,
                        &matmulOp.cubeTiling);
                matmulOp.Process();
            } else {
                AscendC::SyncAll();
            }
        }
        if ASCEND_IS_AIV {
            IndexOps::FaissDistIvfpqSubspace op;
            if (usePadPath) {
                op.InitPad(query, codeBook, distance, &tiling_data, &tPipe);
                op.ProcessPad();
            } else {
                op.Init(query,
                        codeBook,
                        distance,
                        workspace,
                        &tiling_data,
                        &tPipe);
                op.Process();
            }
        }
    }
}
