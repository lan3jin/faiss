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

#ifndef FAISS_DIST_FLAT_IP_WITH950_H
#define FAISS_DIST_FLAT_IP_WITH950_H

// CUBE_ONLY：matmul 仅在 AIC 上执行，AIV 完全不调用 matmul API，
// 从而可以用裸 CrossCore flag 做显式同步，消除 AIC 覆盖 AIV 正在读的 GM
// 槽的竞争。
#define ASCENDC_CUBE_ONLY

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/matmul.h"

#include "../op_kernel_common.h"
#include "faiss_dist_flat_ip_with950_tiling_data.h"

using namespace AscendC;
using namespace matmul;

namespace {
constexpr uint32_t BURST_LEN_HIGH = 64;

constexpr uint16_t FLATIP_CUBE_READY_ID = 1;
constexpr uint16_t FLATIP_AIV_READ_DONE_ID = 2;
constexpr uint8_t SYNC_MODE2 = 2;
constexpr uint32_t FLATIP_CUBE_SLOT_NUM = 2;
} // namespace

namespace IndexOps {
class FaissDistFlatIpWith950 {
   public:
    __aicore__ inline FaissDistFlatIpWith950(
            const FaissDistFlatIpWith950TilingData& tilingData)
            : queryNum(tilingData.queryNum),
              codeNum(tilingData.codeNum),
              dim(tilingData.dim),
              vecCoreNum(tilingData.vecCoreNum),
              cubeCoreNum(tilingData.cubeCoreNum),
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
            GM_ADDR usrWorkspace);

    __aicore__ inline void Process();

   private:
    __aicore__ inline void SetFlag(uint32_t aivBlkIdx);

    __aicore__ inline void SetDistSlot(uint32_t iterIdx);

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
    uint32_t cubeCoreNum;
    uint32_t blockIdx; // cube 组号 0..cubeCoreNum-1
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

    // A/B 矩阵均从 GM 输入，op_host 中设置每次循环的计算量给 singleCore 的参数
    using MatmulTypeA = MatmulType<TPosition::GM, CubeFormat::ND, half>;
    // true: B 矩阵需要转置
    using MatmulTypeB = MatmulType<TPosition::GM, CubeFormat::ND, half, true>;
    // Ascend950: Cube 输出写 GM，AIV 从 GM 搬回 UB 做后处理
    using MatmulTypeC = MatmulType<TPosition::GM, CubeFormat::ND, half>;
    Matmul<MatmulTypeA, MatmulTypeB, MatmulTypeC> matmulObj;

    GlobalTensor<half> queryGM;
    GlobalTensor<uint8_t> maskGM;
    GlobalTensor<half> codeGM;
    GlobalTensor<half> distGM;
    GlobalTensor<uint16_t> flagGM;
    GlobalTensor<half> distMaxGM;

    // matmul 结果暂存于 GM user workspace，每个 block 分配一段独立缓冲区
    GlobalTensor<half> distGm;

    __gm__ half* distSlotBase{nullptr};
    uint32_t distSlotElemCnt{0};
    uint32_t distSlotIterIdx{0};

    TPipe pipe;

    TSCM<TPosition::GM, 1> querySCM;
    TQue<QuePosition::VECIN, 1> maskQue;
    TQue<QuePosition::VECOUT, 1> distQueue;
    TQue<QuePosition::VECOUT, 1> distExtremumQueue;
};

__aicore__ inline void FaissDistFlatIpWith950::SetFlag(uint32_t aivBlkIdx) {
    // 声明 KERNEL_TYPE_MIX_AIC_1_2 后 GetBlockIdx() 返回 cube 组号
    // 0..cubeCoreNum-1 SyncAll 后由 blockIdx==0 统一写所有 vecCoreNum 个 flag
    // 每个 flag 占 CUBE_ALIGN(32B=16 个 uint16)，stride 与 topk AICPU 的
    // FLAG_SIZE=16 对齐
    uint32_t flagElemCnt =
            vecCoreNum * Utils::CUBE_ALIGN; // 56 * 16 = 896 uint16_t
    TBuf<> flagBuf;
    pipe.InitBuffer(flagBuf, flagElemCnt * sizeof(uint16_t));
    LocalTensor<uint16_t> flagLocal = flagBuf.Get<uint16_t>(flagElemCnt);
    uint16_t padValue = 0;
    Duplicate(flagLocal, padValue, flagElemCnt);
    for (uint32_t i = 0; i < vecCoreNum; i++) {
        flagLocal.SetValue(i * Utils::CUBE_ALIGN, 1);
    }
    // S→MTE3: 等 SetValue(S 流)完成再 DataCopy(MTE3)
    auto evtSMte3 = static_cast<int32_t>(
            GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_MTE3));
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evtSMte3);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evtSMte3);
    DataCopy(flagGM, flagLocal, flagElemCnt);
}

__aicore__ inline void FaissDistFlatIpWith950::GetMaskParameters(
        GM_ADDR actualSize) {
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

__aicore__ inline void FaissDistFlatIpWith950::ComputeLoopParameters() {
    burstLen = BURST_LEN_HIGH;
    // 从 tiling 中获取 query 和 code 分块的参数，在 op_host 中设置的
    queryNumEachLoop = tiling.M;
    codeNumEachLoop = tiling.N;

    // 声明 KERNEL_TYPE_MIX_AIC_1_2 后 GetBlockIdx() 返回 cube 组号
    // 0..cubeCoreNum-1 2 个 AIV 通过 GetSubBlockIdx() 分割 query
    // 段做后处理，写不同最终 GM 地址
    uint32_t totalLoopTime = actualCodeNum / codeNumEachLoop;
    uint32_t leftCode = actualCodeNum % codeNumEachLoop;
    uint32_t blockCount = cubeCoreNum; // cube 组分活
    uint32_t eachBlockLoopTime = totalLoopTime / blockCount;
    uint32_t leftLoopTime = totalLoopTime % blockCount;
    if (leftLoopTime != 0) {
        if (blockIdx < leftLoopTime) {
            codeNumEachCore = (eachBlockLoopTime + 1) * codeNumEachLoop;
            aicoreCodeMoveOffset = blockIdx * codeNumEachCore;
        } else {
            codeNumEachCore = eachBlockLoopTime * codeNumEachLoop;
            aicoreCodeMoveOffset =
                    leftLoopTime * (eachBlockLoopTime + 1) * codeNumEachLoop +
                    (blockIdx - leftLoopTime) * codeNumEachCore;
        }
    } else {
        codeNumEachCore = eachBlockLoopTime * codeNumEachLoop;
        aicoreCodeMoveOffset = blockIdx * codeNumEachCore;
    }
    if (blockIdx == blockCount - 1) {
        codeNumEachCore = codeNumEachCore + leftCode;
        aicoreCodeMoveOffset = actualCodeNum - codeNumEachCore;
    }

    // cpp 申请空间的时候保证对齐，codeNum 能被 burstLen 整除
    burstSizeOfBlock = codeNum / burstLen * Utils::BURST_BLOCK_RATIO;
    burstSizeEachLoop = codeNumEachLoop / burstLen * Utils::BURST_BLOCK_RATIO;

    maskLenEachLoop = codeNumEachLoop / Utils::MASK_BIT_NUM;
    uint32_t validResultVecRepeats =
            queryNumEachLoop * codeNumEachLoop / Utils::VIC_HALF_FULL_MASK;
    selectLoopTime = validResultVecRepeats / Utils::SELECT_REPEAT_TIME;
    selectRemainder = static_cast<uint8_t>(
            validResultVecRepeats % Utils::SELECT_REPEAT_TIME);
}

__aicore__ inline void FaissDistFlatIpWith950::Init(
        GM_ADDR query,
        GM_ADDR mask,
        GM_ADDR shaped,
        GM_ADDR actualSize,
        GM_ADDR dist,
        GM_ADDR maxDist,
        GM_ADDR flag,
        GM_ADDR usrWorkspace) {
    actualCodeNum = *(reinterpret_cast<__gm__ uint32_t*>(actualSize));

    // AIV 核：GetBlockIdx() 对 AIV 返回 2*cubeGroupIdx（0,2,4,...,54），除以 2
    // 映射回 cube 组号 同 cube 组的 2 个 AIV 共享同一个 GetBlockIdx() 值，通过
    // GetSubBlockIdx() 区分
    if ASCEND_IS_AIV {
        blockIdx = GetBlockIdx() / 2;
    }

    // Mask 参数与循环参数计算：所有核共用相同循环参数
    GetMaskParameters(actualSize);
    ComputeLoopParameters();

    // GM 地址映射：所有核（AIC 和 AIV）均需执行
    queryGM.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(query), queryNum * dim);
    // mask 是已经在 searchPaged 中对 query 偏移后的，maskBlockOffset 是当前
    // searchPaged 中已计算过的底库偏移量
    maskGM.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint8_t*>(mask) +
            maskBlockOffset / Utils::MASK_BIT_NUM);
    codeGM.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(shaped), dim * codeNum);
    distGM.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(dist), queryNum * codeNum);
    // flag：vecCoreNum 个 flag 区域，每个 CUBE_ALIGN(32B=16 个 uint16)，由
    // blockIdx==0 统一写
    flagGM.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint16_t*>(flag),
            vecCoreNum * Utils::CUBE_ALIGN);
    distMaxGM.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(maxDist),
            queryNum * burstSizeOfBlock);

    // host 侧 userWorkspaceSize 必须按 FLATIP_CUBE_SLOT_NUM 倍槽位分配（见
    // op_host）。 workspace 参数已经是 GetUserWorkspace(workspace) 返回的用户
    // workspace 地址
    distSlotElemCnt = queryNumEachLoop * codeNumEachLoop;
    distSlotBase = reinterpret_cast<__gm__ half*>(usrWorkspace) +
            blockIdx * (FLATIP_CUBE_SLOT_NUM * distSlotElemCnt);
    distSlotIterIdx = 0;
    SetDistSlot(0);
}

__aicore__ inline void FaissDistFlatIpWith950::SetDistSlot(uint32_t iterIdx) {
    distGm.SetGlobalBuffer(
            distSlotBase + (iterIdx % FLATIP_CUBE_SLOT_NUM) * distSlotElemCnt,
            distSlotElemCnt);
}

__aicore__ inline void FaissDistFlatIpWith950::Process() {
    // 初始化由该宏完成，不在计算循环内调用 Init。
    if ASCEND_IS_AIC {
        REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), matmulObj, &tiling);
    }

    // AIV 只做后处理(vector 指令)：mask + extremum + 搬回 GM，UB 缓冲仅在 AIV
    // 侧分配
    if ASCEND_IS_AIV {
        pipe.InitBuffer(
                distQueue,
                1,
                queryNumEachLoop * codeNumEachLoop * sizeof(half));
        pipe.InitBuffer(
                distExtremumQueue,
                1,
                queryNumEachLoop * burstSizeEachLoop * sizeof(half));
        pipe.InitBuffer(
                maskQue,
                1,
                queryNumEachLoop * maskLenEachLoop * sizeof(uint8_t));
    }

    if (codeNumEachCore > 0) {
        // query 分块的循环计算次数（AIC 和 AIV 同步执行相同的循环结构）
        uint32_t queryLoopTime = queryNum / queryNumEachLoop;
        for (uint32_t queryLoopIdx = 0; queryLoopIdx < queryLoopTime;
             queryLoopIdx++) {
            DistanceComputeLoop(
                    aicoreCodeMoveOffset,
                    codeNumEachCore,
                    queryLoopIdx * queryNumEachLoop,
                    queryNumEachLoop,
                    false);
        }

        uint32_t queryLastNum = queryNum % queryNumEachLoop;
        if (queryLastNum > 0) {
            DistanceComputeLoop(
                    aicoreCodeMoveOffset,
                    codeNumEachCore,
                    queryLoopTime * queryNumEachLoop,
                    queryLastNum,
                    true);
        }
    }

    SyncAll();
    // flag 由 AIV block 0 统一写全部 vecCoreNum 个，其余核不写；CUBE_ONLY 下
    // AIC 同样满足 GetBlockIdx()==0， 故必须用 ASCEND_IS_AIV 守卫，避免 AIC0
    // 重复执行 InitBuffer/Duplicate/DataCopy(flagGlobal)。
    if ASCEND_IS_AIV {
        if (GetBlockIdx() == 0) {
            SetFlag(0);
        }
    }
}

__aicore__ inline void FaissDistFlatIpWith950::DistanceComputeLoop(
        uint32_t aicoreMoveOffset,
        uint32_t aicoreCodeNum,
        uint32_t queryMoveOffset,
        uint32_t queryMoveNum,
        bool isTail) {
    // SetTensorA：CUBE_ONLY 下 matmul 只在 AIC 上执行，AIV 不调用任何 matmul
    // API
    if ASCEND_IS_AIC {
        GlobalTensor<half> curQueryGM = queryGM[queryMoveOffset * dim];
        matmulObj.SetTensorA(curQueryGM);
    }

    // code 分块的循环计算次数
    uint32_t codeLoopTime = aicoreCodeNum / codeNumEachLoop;
    for (uint32_t codeLoopIdx = 0; codeLoopIdx < codeLoopTime; codeLoopIdx++) {
        CubeComputeLoop(
                aicoreMoveOffset + codeLoopIdx * codeNumEachLoop,
                codeNumEachLoop,
                queryMoveOffset,
                queryMoveNum,
                isTail);
    }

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

__aicore__ inline void FaissDistFlatIpWith950::CopyDist2GM(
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

__aicore__ inline void FaissDistFlatIpWith950::ComputeExtremum(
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

__aicore__ inline void FaissDistFlatIpWith950::CopyDistExtremum2GM(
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

__aicore__ inline void FaissDistFlatIpWith950::DoMask(
        uint32_t codeMoveOffset,
        uint32_t codeMoveNum,
        uint32_t queryMoveOffset,
        uint32_t queryMoveNum,
        LocalTensor<half>& dist) {
    if (maskFlag == 0) {
        return;
    }
    auto maskLocal = maskQue.AllocTensor<uint8_t>();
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

    // dstBlkStride,src0BlkStride,src1BlkStride 1 /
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

__aicore__ inline void FaissDistFlatIpWith950::CubeComputeLoop(
        uint32_t codeMoveOffset,
        uint32_t codeMoveNum,
        uint32_t queryMoveOffset,
        uint32_t queryMoveNum,
        bool isTail) {
    if ASCEND_IS_AIC {
        AscendC::CrossCoreWaitFlag(FLATIP_AIV_READ_DONE_ID);
        SetDistSlot(distSlotIterIdx);

        GlobalTensor<half> curLoopCodeGM = codeGM[codeMoveOffset * dim];
        matmulObj.SetTensorB(curLoopCodeGM, true);

        // Reset matmul internal state for each loop (singleCoreM/singleCoreN)
        matmulObj.SetTail(queryMoveNum, codeMoveNum, dim);

        matmulObj.IterateAll<false>(distGm, 0, false, true);
        matmulObj.End();

        AscendC::CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(FLATIP_CUBE_READY_ID);
    }

    if ASCEND_IS_AIV {
        AscendC::CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE2>(
                FLATIP_AIV_READ_DONE_ID);
        AscendC::CrossCoreWaitFlag(FLATIP_CUBE_READY_ID);
        SetDistSlot(distSlotIterIdx);

        if (GetSubBlockIdx() == 1) {
            LocalTensor<half> distTensor = distQueue.AllocTensor<half>();
            LocalTensor<half> distExtremumensor =
                    distExtremumQueue.AllocTensor<half>();

            // GM→UB 搬运 matmul 结果
            // 拷贝长度必须按 codeNumEachLoop(循环步长)而非
            // codeMoveNum(实际数量)：matmul 写 GM 的行距是
            // orgN=codeNumEachLoop， 且下游 ComputeExtremum/CopyDist2GM 均按
            // codeNumEachLoop 行距索引；尾块(codeMoveNum<codeNumEachLoop)时
            // 若按实际数量拷贝，UB 高行不会被填充，导致尾部 query 结果错误(与
            // L2 内核的 queryProcNum*codeSizeEachLoop 保持一致)。
            DataCopy(distTensor, distGm, queryMoveNum * codeNumEachLoop);
            // MTE2→S: 等 DataCopy(GM→UB) 完成
            auto evtMte2S = static_cast<int32_t>(
                    GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evtMte2S);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evtMte2S);

            DoMask(codeMoveOffset,
                   codeMoveNum,
                   queryMoveOffset,
                   queryMoveNum,
                   distTensor);

            ComputeExtremum(
                    distTensor, codeMoveNum, queryMoveNum, distExtremumensor);

            // V→MTE3: 等 Vector(DoMask+WholeReduceMax)完成再搬回 GM
            auto evtVMte3 = static_cast<int32_t>(
                    GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evtVMte3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evtVMte3);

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

            // MTE3→MTE2: 等 UB→GM 搬运完成再进入下一轮 MTE2
            auto evtMte3Mte2 = static_cast<int32_t>(
                    GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2));
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evtMte3Mte2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evtMte3Mte2);
        } // end if (GetSubBlockIdx() == 1)
    } // end if ASCEND_IS_AIV

    distSlotIterIdx++;
}
} // namespace IndexOps
#endif // FAISS_DIST_FLAT_IP_WITH950_H
