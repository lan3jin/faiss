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

#ifndef FAISS_DIST_FLAT_INT8_L2_WITH950_H
#define FAISS_DIST_FLAT_INT8_L2_WITH950_H

#include <algorithm>
#include <cstdio>
#include <type_traits>

// CUBE_ONLY：matmul 仅在 AIC 上执行，AIV 完全不调用 matmul API。
// 只有这样 AIC/AIV 之间才能用裸 CrossCore flag 做显式同步(与
// faiss_dist_flat_l2_with950 一致)： AIC 写 cube 结果到 GM 槽后置
// CUBE_READY，AIV 读完置 AIV_READ_DONE，AIC 收到后才写下一槽，
// 从而彻底消除「AIC 覆盖 AIV 正在读的槽」的竞争。 必须在任何 matmul 头被
// include 之前定义，且本文件为独立翻译单元，避免宏串扰。
#define ASCENDC_CUBE_ONLY

#include "../op_kernel_common.h"
#include "faiss_dist_flat_int8_l2_with950_tiling_data.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/matmul.h"

using namespace AscendC;
using namespace matmul;

namespace {
constexpr uint32_t BUFFER_NUM = 1;
constexpr uint32_t BLOCK_BYTE_SIZE = 32;
constexpr uint32_t MIN_BATCH = 64;
// 每个 burst(64条code)在极值输出里占 2 个元素：[最小值, burst内argmin]
constexpr uint32_t BURST_BLOCK_RATIO = 2;
// 每核处理的code粒度，必须为 MIN_BATCH(64) 的整数倍。
// 【跨文件强约束】必须与 op_host/faiss_dist_flat_int8_l2_with950_tiling.cpp 的
// CODE_PROC_PER_LOOP_MAX 严格相等(均为512)：
// 一轮产出 CORE_PROC_CODE_GRAIN/MIN_BATCH 个burst(极值pair)，其字节数必须 ==
// 该轮目的地址步进， 才能消除相邻codeLoop之间的GM地址重叠与行末越界补零。即
//   codeBatchSize(=AlignUp(CORE_PROC_CODE_GRAIN/MIN_BATCH, CUBE_ALIGN/2))
// 必须等于 codeCopyOutBatchOffset(=DivUp(codeSizeEachLoop, MIN_BATCH))，
// 该等式仅在两个常量同为512时成立(均为8)。
constexpr uint32_t CORE_PROC_CODE_GRAIN = 512;
constexpr uint16_t FLATL2_CUBE_READY_ID = 1;
constexpr uint16_t FLATL2_AIV_READ_DONE_ID = 2;
constexpr uint8_t SYNC_MODE2 = 2;
constexpr uint32_t FLATL2_CUBE_SLOT_NUM = 2;
} // namespace

namespace IndexOps {
class FaissDistFlatInt8L2With950 {
   public:
    using DataType = int8_t;         // query/codes 输入
    using UpGradeDataType = int32_t; // matmul 的 C 类型 / int 累加 / norm 类型
    using OutDataType = half;        // dist / minDist 输出精度

    __aicore__ inline FaissDistFlatInt8L2With950() = default;
    __aicore__ inline void Init(
            GM_ADDR inputQueries,
            GM_ADDR mask,
            GM_ADDR inputCodes,
            GM_ADDR inputL2PreNorm,
            GM_ADDR inputActualSize,
            GM_ADDR outputL2Dist,
            GM_ADDR outputL2DistMin,
            GM_ADDR outputflag,
            const FaissDistFlatInt8L2With950TilingData* __restrict tiling,
            GM_ADDR usrWorkspace);
    __aicore__ inline void SetFlagReady();

    __aicore__ inline void RegisterMatmul();
    __aicore__ inline void ProcessCube();
    __aicore__ inline void InitVectorBuffer();
    __aicore__ inline void ProcessVector();
    __aicore__ inline void Finish();

   private:
    __aicore__ inline void LoadCodePreNorm(
            uint32_t codeLoopIdx,
            LocalTensor<UpGradeDataType>& codePreNormLocal);

    __aicore__ inline void Compute(
            uint32_t queryLoopIdx,
            uint32_t codeLoopIdx,
            uint32_t queryProcNum,
            uint32_t codeProcNum,
            uint32_t normOffset,
            LocalTensor<UpGradeDataType>& queryL2NormAllLocal,
            LocalTensor<UpGradeDataType>& codePreNormLocal);
    __aicore__ inline void ComputeQueryNormCube(
            uint32_t queryOffset,
            uint32_t queryProcNum,
            bool isTail);
    __aicore__ inline void QueryNormPostProcess(
            uint32_t normOffset,
            uint32_t queryProcNum,
            LocalTensor<UpGradeDataType>& queryL2NormAllLocal);
    __aicore__ inline void SetIpSlot(uint32_t iterIdx);
    __aicore__ inline void SetNormSlot(uint32_t iterIdx);
    __aicore__ inline void ComputeL2NormSum(
            uint32_t queryProcNum,
            uint32_t normOffset,
            LocalTensor<UpGradeDataType>& l2NormSumLocal,
            LocalTensor<UpGradeDataType>& queryL2NormAllLocal,
            LocalTensor<UpGradeDataType>& codePreNormLocal);
    __aicore__ inline void ComputeInnerProduct(
            uint32_t codeLoopIdx,
            uint32_t queryProcNum,
            uint32_t codeProcNum);
    __aicore__ inline void ComputeL2Distance(
            uint32_t queryProcNum,
            LocalTensor<OutDataType>& l2DistanceTensor,
            LocalTensor<UpGradeDataType>& l2DistanceLocal);
    __aicore__ inline void ComputeL2DistanceMin(
            uint32_t queryProcNum,
            uint32_t codeProcNum,
            LocalTensor<OutDataType>& l2DistanceLocal,
            LocalTensor<OutDataType>& l2DistanceLocalMin);
    __aicore__ inline void CopyOutL2Dist(
            uint32_t queryLoopIdx,
            uint32_t codeLoopIdx,
            uint32_t queryProcNum,
            uint32_t codeProcNum,
            LocalTensor<OutDataType>& l2DistanceLocal);

    __aicore__ inline void CopyOutL2DistMin(
            uint32_t queryLoopIdx,
            uint32_t codeLoopIdx,
            uint32_t queryProcNum,
            LocalTensor<OutDataType>& l2DistanceLocalMin);

    __aicore__ inline void GetMaskParameters(GM_ADDR inputActualSize);

    __aicore__ inline void InitShapeInfoFormGm(GM_ADDR inputActualSize);

    __aicore__ inline void InitCoreProcInfo();

    __aicore__ inline void InitGlobalTensor(
            GM_ADDR inputQueries,
            GM_ADDR mask,
            GM_ADDR inputCodes,
            GM_ADDR inputL2PreNorm,
            GM_ADDR outputL2Dist,
            GM_ADDR outputL2DistMin,
            GM_ADDR outputflag,
            GM_ADDR usrWorkspace);

    __aicore__ inline void InitTilingArgs();

    __aicore__ inline void DoMask(
            uint32_t queryLoopIdx,
            uint32_t codeLoopIdx,
            uint32_t queryProcNum,
            uint32_t codeProcNum,
            LocalTensor<half>& l2DistanceLocal);

   private:
    using MatMulTypeQueryA =
            MatmulType<TPosition::GM, CubeFormat::ND, DataType>;
    using MatMulTypeCode =
            MatmulType<TPosition::GM, CubeFormat::ND, DataType, true>;
    using MatMulTypeIp =
            MatmulType<TPosition::GM, CubeFormat::ND, UpGradeDataType>;
    Matmul<MatMulTypeQueryA, MatMulTypeCode, MatMulTypeIp> matmulObjIp;

    using MatMulTypeQueryB =
            MatmulType<TPosition::GM, CubeFormat::ND, DataType, true>;
    using MatMulTypeResult =
            MatmulType<TPosition::GM, CubeFormat::ND, UpGradeDataType>;
    Matmul<MatMulTypeQueryA, MatMulTypeQueryB, MatMulTypeResult>
            matmulObjL2Norm;

    GlobalTensor<DataType> querysGlobal;
    GlobalTensor<uint8_t> maskGlobal;
    GlobalTensor<DataType> codesGlobal;
    GlobalTensor<UpGradeDataType> codePreNormGlobal;
    GlobalTensor<OutDataType> l2distGlobal;
    GlobalTensor<OutDataType> l2distMinGlobal;
    GlobalTensor<uint16_t> flagGlobal;
    GlobalTensor<UpGradeDataType> innerProductGloabal;
    GlobalTensor<UpGradeDataType> queryDotQueryGlobal;
    __gm__ UpGradeDataType* ipSlotBase{nullptr};
    __gm__ UpGradeDataType* normSlotBase{nullptr};
    uint32_t ipSlotElemCnt{0};
    uint32_t normSlotElemCnt{0};

    TPipe pipe;
    TQue<QuePosition::VECOUT, BUFFER_NUM> queryL2NormQue;
    TQue<QuePosition::VECIN, BUFFER_NUM> queryDotQueryQue;
    TSCM<QuePosition::GM, BUFFER_NUM> codeInQue;
    TQue<QuePosition::VECIN, BUFFER_NUM> codePreNormQue;
    TQue<QuePosition::VECIN, BUFFER_NUM> innerProductQue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> l2DistanceQue;
    TQue<QuePosition::VECIN, BUFFER_NUM> l2DistanceLocalQue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> l2DistanceMinQue;
    TQue<QuePosition::VECIN, BUFFER_NUM> maskQue;
    TBuf<QuePosition::VECCALC> signMaskBuf;

    uint32_t codeSize{0}; // 本block实际参与计算的code数(来自ActualNum)
    uint32_t blockSize{
            0}; // 整块block的code数，作为输出行距基准(来自tiling codeSize)
    uint32_t querySize{0};
    uint32_t dimSize{0};
    // 数据从int32转换为float16时，为避免精度丢失需缩放的系数(与基算子/tik 一致)
    float scale{0.0};

    uint32_t usedCoreNum{0};
    uint32_t coreId{0};
    uint32_t coreNum{0};
    uint32_t corePorcCodeSize{0};
    uint32_t coreProcCodeOffset{0};

    uint32_t querySizeEachLoop{0};
    uint32_t querySizeLastLoop{0};
    uint32_t queryAlign{
            0}; // 后处理分块的 M 对齐尺寸(=AlignUp(querySizeEachLoop,16))
    uint32_t queryAlignAll{
            0}; // 全量 query 的 M 对齐尺寸(=AlignUp(querySize,16))，用于 query
                // 范数缓冲
    uint32_t queryLoopTimes{0};
    uint32_t queryCopyOutOffset{0};
    uint32_t queryCopyOutBatchOffset{0};
    uint32_t codeSizeEachLoop{0};
    uint32_t codeSizeLastLoop{0};
    uint32_t codeLoopTimes{0};
    uint32_t codeBatchSize{0};
    uint32_t codeBatchSizeTotal{0};
    uint32_t codeCopyOutBatchOffset{0};

    uint32_t maskLenEachLoop{0};
    uint32_t maskBlockOffset{0};
    uint32_t maskLen{0};
    uint32_t maskFlag{0};
    uint32_t selectLoopTime{0};
    uint8_t selectRemainder{0};

    TCubeTiling cubeTilingIp;
    TCubeTiling cubeTilingL2Norm;
    GM_ADDR flagBaseAddr{nullptr};

    const FaissDistFlatInt8L2With950TilingData* __restrict pTilingDevice{
            nullptr};
};

__aicore__ inline void FaissDistFlatInt8L2With950::GetMaskParameters(
        GM_ADDR inputActualSize) {
    maskBlockOffset =
            *(reinterpret_cast<__gm__ uint32_t*>(inputActualSize) +
              Utils::MASK_BLOCK_OFFSET_IDX);
    maskLen =
            *(reinterpret_cast<__gm__ uint32_t*>(inputActualSize) +
              Utils::MASK_LEN_IDX);
    maskFlag =
            *(reinterpret_cast<__gm__ uint32_t*>(inputActualSize) +
              Utils::MASK_FLAG_IDX);
}

__aicore__ inline void FaissDistFlatInt8L2With950::InitShapeInfoFormGm(
        GM_ADDR inputActualSize) {
    codeSize = *(reinterpret_cast<__gm__ uint32_t*>(inputActualSize));
    blockSize = pTilingDevice->codeSize;
    querySize = pTilingDevice->querySize;
    dimSize = pTilingDevice->dimSize;
    uint32_t scaleTmp = Utils::Min(
            dimSize / 64,
            Utils::Max(dimSize / 128 + 1, static_cast<uint32_t>(4)));
    scale = 0.01f / static_cast<float>(scaleTmp); // scale最大值为0.01
}

__aicore__ inline void FaissDistFlatInt8L2With950::InitCoreProcInfo() {
    coreNum = pTilingDevice->aicNum;
    if ASCEND_IS_AIV {
        coreId = GetBlockIdx() / 2;
    } else {
        coreId = GetBlockIdx();
    }
    uint32_t taskNum = Utils::DivUp(codeSize, CORE_PROC_CODE_GRAIN);
    usedCoreNum = Utils::Min(taskNum, coreNum);

    uint32_t taskNumEachCore = taskNum / usedCoreNum;
    uint32_t taskpaddingNumEachCore = taskNumEachCore + 1;
    uint32_t paddingIdx = taskNum % usedCoreNum;

    if (coreId >= usedCoreNum) {
        corePorcCodeSize = 0;
    } else if (coreId != (usedCoreNum - 1)) {
        if (coreId < paddingIdx) {
            corePorcCodeSize = taskpaddingNumEachCore * CORE_PROC_CODE_GRAIN;
            coreProcCodeOffset =
                    (coreId * taskpaddingNumEachCore) * CORE_PROC_CODE_GRAIN;
        } else {
            corePorcCodeSize = taskNumEachCore * CORE_PROC_CODE_GRAIN;
            coreProcCodeOffset = (paddingIdx * taskpaddingNumEachCore +
                                  (coreId - paddingIdx) * taskNumEachCore) *
                    CORE_PROC_CODE_GRAIN;
        }
    } else {
        coreProcCodeOffset = (paddingIdx * taskpaddingNumEachCore +
                              (coreId - paddingIdx) * taskNumEachCore) *
                CORE_PROC_CODE_GRAIN;
        corePorcCodeSize = codeSize - coreProcCodeOffset;
    }
}

__aicore__ inline void FaissDistFlatInt8L2With950::InitGlobalTensor(
        GM_ADDR inputQueries,
        GM_ADDR mask,
        GM_ADDR inputCodes,
        GM_ADDR inputL2PreNorm,
        GM_ADDR outputL2Dist,
        GM_ADDR outputL2DistMin,
        GM_ADDR outputflag,
        GM_ADDR usrWorkspace) {
    querysGlobal.SetGlobalBuffer((__gm__ DataType*)inputQueries);
    maskGlobal.SetGlobalBuffer(
            (__gm__ uint8_t*)mask +
            (maskBlockOffset + coreProcCodeOffset) / Utils::MASK_BIT_NUM);
    codesGlobal.SetGlobalBuffer(
            (__gm__ DataType*)inputCodes + coreProcCodeOffset * dimSize);
    // norm 输入为 int32(=UpGradeDataType)，直接按 int32 寻址，无需 Cast
    codePreNormGlobal.SetGlobalBuffer(
            (__gm__ UpGradeDataType*)inputL2PreNorm + coreProcCodeOffset);
    l2distGlobal.SetGlobalBuffer(
            (__gm__ OutDataType*)outputL2Dist + coreProcCodeOffset);
    l2distMinGlobal.SetGlobalBuffer(
            (__gm__ OutDataType*)outputL2DistMin +
            (coreProcCodeOffset / MIN_BATCH) * 2);
    flagBaseAddr = outputflag;
    // AIV block 0统一写全部flag，其余核不写。
    flagGlobal.SetGlobalBuffer(
            (__gm__ uint16_t*)outputflag,
            pTilingDevice->aivNum * Utils::CUBE_ALIGN);

    // 直接从kernel入口的workspace参数获取用户workspace地址。
    // MIX 1:2模式下，同cube组（AIC + 2个AIV）必须共享同一块workspace，
    // 因为matmul由AIV发起、AIC执行Cube计算，C张量输出地址必须一致。
    uint32_t workIdx = 2 * coreId;

    ipSlotElemCnt = queryAlign * codeSizeEachLoop;
    normSlotElemCnt = queryAlign * queryAlign;
    auto groupBase = (__gm__ UpGradeDataType*)usrWorkspace +
            workIdx *
                    (FLATL2_CUBE_SLOT_NUM * ipSlotElemCnt +
                     FLATL2_CUBE_SLOT_NUM * normSlotElemCnt);
    ipSlotBase = groupBase;
    normSlotBase = groupBase + FLATL2_CUBE_SLOT_NUM * ipSlotElemCnt;
    SetIpSlot(0);
    SetNormSlot(0);
}

__aicore__ inline void FaissDistFlatInt8L2With950::SetIpSlot(uint32_t iterIdx) {
    innerProductGloabal.SetGlobalBuffer(
            ipSlotBase + (iterIdx % FLATL2_CUBE_SLOT_NUM) * ipSlotElemCnt,
            ipSlotElemCnt);
}

__aicore__ inline void FaissDistFlatInt8L2With950::SetNormSlot(
        uint32_t iterIdx) {
    queryDotQueryGlobal.SetGlobalBuffer(
            normSlotBase + (iterIdx % FLATL2_CUBE_SLOT_NUM) * normSlotElemCnt,
            normSlotElemCnt);
}

__aicore__ inline void FaissDistFlatInt8L2With950::InitTilingArgs() {
    // query tiling
    querySizeEachLoop = pTilingDevice->querySizeEachLoop;
    queryLoopTimes = pTilingDevice->queryLoopTimes;
    querySizeLastLoop = pTilingDevice->querySizeLastLoop; // 尾部数据
    queryAlign = AlignUp(querySizeEachLoop, Utils::CUBE_ALIGN);
    queryAlignAll = AlignUp(querySize, Utils::CUBE_ALIGN);
    codeSizeEachLoop = pTilingDevice->codeSizeEachLoop;
    codeLoopTimes = Utils::DivUp(corePorcCodeSize, codeSizeEachLoop);
    codeSizeLastLoop = corePorcCodeSize -
            (codeLoopTimes - 1) * codeSizeEachLoop; // 尾部数据
    codeBatchSize =
            AlignUp(CORE_PROC_CODE_GRAIN / MIN_BATCH, Utils::CUBE_ALIGN / 2);
    codeCopyOutBatchOffset = Utils::DivUp(codeSizeEachLoop, MIN_BATCH);
    codeBatchSizeTotal = (blockSize + MIN_BATCH - 1) /
            MIN_BATCH; // 整块code可分的batch数(输出行距基准)
    queryCopyOutOffset = querySizeEachLoop *
            blockSize; // 每轮query在输出中的行偏移(按整块blockSize)
    queryCopyOutBatchOffset = querySizeEachLoop *
            codeBatchSizeTotal; // 每轮query在极值输出中的行偏移
    cubeTilingIp = pTilingDevice->cubeTilingIp;
    cubeTilingL2Norm = pTilingDevice->cubeTilingL2Norm;

    // 每次循环计算时，mask的长度
    maskLenEachLoop = codeSizeEachLoop / Utils::MASK_BIT_NUM;
    // 每次循环计算时，select的重复次数
    uint32_t validResultVecRepeats =
            querySizeEachLoop * codeSizeEachLoop / Utils::VIC_HALF_FULL_MASK;
    selectLoopTime = validResultVecRepeats / Utils::SELECT_REPEAT_TIME;
    selectRemainder = static_cast<uint8_t>(
            validResultVecRepeats % Utils::SELECT_REPEAT_TIME);
}

__aicore__ inline void FaissDistFlatInt8L2With950::InitVectorBuffer() {
    // AIV 侧后处理所需的 UB 缓冲（CUBE_ONLY 下不再要求与 AIC 缓冲尺寸一致）
    pipe.InitBuffer(
            queryDotQueryQue,
            BUFFER_NUM,
            queryAlign * queryAlign * sizeof(UpGradeDataType));
    // query 范数缓冲覆盖全部 query(queryAlignAll)，一次分配后分块写入
    pipe.InitBuffer(
            queryL2NormQue,
            BUFFER_NUM,
            queryAlignAll * sizeof(UpGradeDataType));
    // code 预归一化(norm)为 int32，直接以 int32 载入，无需 Cast
    pipe.InitBuffer(
            codePreNormQue,
            BUFFER_NUM,
            codeSizeEachLoop * sizeof(UpGradeDataType));
    pipe.InitBuffer(
            innerProductQue,
            BUFFER_NUM,
            querySizeEachLoop * codeSizeEachLoop * sizeof(UpGradeDataType));
    pipe.InitBuffer(
            l2DistanceQue,
            BUFFER_NUM,
            querySizeEachLoop * codeSizeEachLoop * sizeof(OutDataType));
    pipe.InitBuffer(
            l2DistanceLocalQue,
            BUFFER_NUM,
            querySizeEachLoop * codeSizeEachLoop * sizeof(UpGradeDataType));
    pipe.InitBuffer(
            l2DistanceMinQue,
            BUFFER_NUM,
            codeBatchSize * querySizeEachLoop * BURST_BLOCK_RATIO *
                    sizeof(OutDataType));
    pipe.InitBuffer(
            maskQue,
            BUFFER_NUM,
            querySizeEachLoop * maskLenEachLoop * sizeof(uint8_t));
    // 950 归约符号还原掩码(int16=0x7FFF)：清除 pair 索引槽取负后残留的符号位
    pipe.InitBuffer(
            signMaskBuf,
            querySizeEachLoop * codeBatchSize * BURST_BLOCK_RATIO *
                    sizeof(int16_t));
    LocalTensor<int16_t> signMask = signMaskBuf.Get<int16_t>(
            querySizeEachLoop * codeBatchSize * BURST_BLOCK_RATIO);
    Duplicate(
            signMask,
            static_cast<int16_t>(0x7FFF),
            querySizeEachLoop * codeBatchSize * BURST_BLOCK_RATIO);
}

__aicore__ inline void FaissDistFlatInt8L2With950::Init(
        GM_ADDR inputQueries,
        GM_ADDR mask,
        GM_ADDR inputCodes,
        GM_ADDR inputL2PreNorm,
        GM_ADDR inputActualSize,
        GM_ADDR outputL2Dist,
        GM_ADDR outputL2DistMin,
        GM_ADDR outputflag,
        const FaissDistFlatInt8L2With950TilingData* __restrict tiling,
        GM_ADDR usrWorkspace) {
    pTilingDevice = tiling;
    InitShapeInfoFormGm(inputActualSize);
    GetMaskParameters(inputActualSize);
    InitCoreProcInfo();
    InitTilingArgs();
    InitGlobalTensor(
            inputQueries,
            mask,
            inputCodes,
            inputL2PreNorm,
            outputL2Dist,
            outputL2DistMin,
            outputflag,
            usrWorkspace);
}

__aicore__ inline void FaissDistFlatInt8L2With950::LoadCodePreNorm(
        uint32_t codeLoopIdx,
        LocalTensor<UpGradeDataType>& codePreNormLocal) {
    auto copyOffset = codeLoopIdx * codeSizeEachLoop;
    codePreNormLocal = codePreNormQue.AllocTensor<UpGradeDataType>();
    DataCopy(codePreNormLocal, codePreNormGlobal[copyOffset], codeSizeEachLoop);
    codePreNormQue.EnQue<UpGradeDataType>(codePreNormLocal);
    codePreNormLocal = codePreNormQue.DeQue<UpGradeDataType>();
}

__aicore__ inline void FaissDistFlatInt8L2With950::ComputeL2NormSum(
        uint32_t queryProcNum,
        uint32_t normOffset,
        LocalTensor<UpGradeDataType>& l2NormSumLocal,
        LocalTensor<UpGradeDataType>& queryL2NormAllLocal,
        LocalTensor<UpGradeDataType>& codePreNormLocal) {
    // Ascend950: Scalar/Vector share PIPE_S, no inter-pipe flag needed.
    for (uint32_t i = 0; i < queryProcNum; i++) {
        auto querySquare = queryL2NormAllLocal.GetValue(normOffset + i);
        Adds(l2NormSumLocal[i * codeSizeEachLoop],
             codePreNormLocal,
             querySquare,
             codeSizeEachLoop);
    }
}

__aicore__ inline void FaissDistFlatInt8L2With950::ComputeInnerProduct(
        uint32_t codeLoopIdx,
        uint32_t queryProcNum,
        uint32_t codeProcNum) {
    matmulObjIp.SetTail(queryProcNum, codeProcNum, dimSize);

    auto codeOffset = codeLoopIdx * codeSizeEachLoop * dimSize;
    matmulObjIp.SetTensorB(codesGlobal[codeOffset], true);

    matmulObjIp.IterateAll<false>(innerProductGloabal, 0, false, true);
    matmulObjIp.End();
}

__aicore__ inline void FaissDistFlatInt8L2With950::ComputeL2Distance(
        uint32_t queryProcNum,
        LocalTensor<OutDataType>& l2DistanceTensor,
        LocalTensor<UpGradeDataType>& l2DistanceLocal) {
    auto innerProductLocal = innerProductQue.AllocTensor<UpGradeDataType>();
    // C 矩阵即本轮 query 分块(M=queryProcNum)的结果，从偏移 0 读回。
    // R2：拷贝长度必须用循环步长 codeSizeEachLoop（即 code 维的循环粒度），
    // 不能用本轮实际 code 数(codeProcNum)——下游(含尾块)一律按循环步长索引，
    // 只拷实际数会导致高位行未填充。
    DataCopy(
            innerProductLocal,
            innerProductGloabal,
            queryProcNum * codeSizeEachLoop);

    // Ascend950 MIX 1:2：使用动态事件ID避免与Matmul内部事件冲突
    auto evtMte2S = static_cast<int32_t>(
            GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S));
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evtMte2S);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evtMte2S);

    // l2DistanceLocal 已持有 (query^2 + code_norm^2)(int32)，此处累加 -2*dot
    UpGradeDataType neg2 = -2;
    Muls(innerProductLocal,
         innerProductLocal,
         neg2,
         queryProcNum * codeSizeEachLoop);
    Add(l2DistanceLocal,
        l2DistanceLocal,
        innerProductLocal,
        queryProcNum * codeSizeEachLoop);

    // int32 -> fp32 -> *scale -> fp16（复用 l2DistanceLocal 的 UB 作为 fp32
    // 暂存）
    auto distFloatLocal = l2DistanceLocal.ReinterpretCast<float>();
    Cast(distFloatLocal,
         l2DistanceLocal,
         RoundMode::CAST_NONE,
         queryProcNum * codeSizeEachLoop);
    Muls(distFloatLocal,
         distFloatLocal,
         scale,
         queryProcNum * codeSizeEachLoop);
    Cast(l2DistanceTensor,
         distFloatLocal,
         RoundMode::CAST_NONE,
         queryProcNum * codeSizeEachLoop);

    innerProductQue.FreeTensor(innerProductLocal);
}

// 逐burst(64条code)产出 (最小值, burst内argmin) 的交错pair，供 host 的 quick
// heap 使用。
//
// AICPU 侧（faiss_topk_flat_cpu_aicpu.cpp, quickTopk_==1）的 stage-one 直接用
//   outdists[0] = vmdists[i*2]、outlabel[0] = burstLen_*i + vmlabel[i*2+1]
// 更新堆，因此 pair 的值槽必须是"该 burst(64条code)的最小距离"，索引槽必须是
// burst 内真实 argmin(0..63)， 否则 label = burstLen*i + 索引 + 基址
// 会系统性越过 ntotal。
//
// 【950 关键约束】本 build 上 `WholeReduceMin` 的 [值,索引] pair
// 输出为静默空实现
//   （值槽/索引槽恒为0），而 `WholeReduceMax`
//   正常。故这里在"负距离域"上求最小：
//       max(-d) == -min(d)，且 argmax(-d) == argmin(d)。
//   调用方(Compute)已先把源取负；本函数用 WholeReduceMax 产出 [-min, argmin]
//   pair， 随后由调用方把值槽还原为 min、索引槽按位清符号位还原为 argmin。
__aicore__ inline void FaissDistFlatInt8L2With950::ComputeL2DistanceMin(
        uint32_t queryProcNum,
        uint32_t codeProcNum,
        LocalTensor<OutDataType>& l2DistanceLocal,
        LocalTensor<OutDataType>& l2DistanceLocalMin) {
    OutDataType zero = 0;
    Duplicate(l2DistanceLocalMin, zero, l2DistanceLocalMin.GetSize());

    // 一次归约处理 MIN_BATCH 个元素；srcRepStride 以 32B DataBlock 为单位
    constexpr uint32_t srcRepStride =
            MIN_BATCH * sizeof(OutDataType) / BLOCK_BYTE_SIZE;

    uint32_t repeatTimes = codeProcNum / MIN_BATCH;
    if (repeatTimes != 0) {
        for (uint32_t i = 0; i < queryProcNum; i++) {
            WholeReduceMax<OutDataType>(
                    l2DistanceLocalMin[i * codeBatchSize * BURST_BLOCK_RATIO],
                    l2DistanceLocal[i * codeSizeEachLoop],
                    MIN_BATCH,
                    repeatTimes,
                    1,
                    1,
                    srcRepStride);
        }
    }

    uint32_t lastNum = codeProcNum % MIN_BATCH;
    if (lastNum != 0) {
        for (uint32_t i = 0; i < queryProcNum; i++) {
            WholeReduceMax<OutDataType>(
                    l2DistanceLocalMin
                            [(i * codeBatchSize + repeatTimes) *
                             BURST_BLOCK_RATIO],
                    l2DistanceLocal
                            [i * codeSizeEachLoop + repeatTimes * MIN_BATCH],
                    lastNum,
                    1,
                    1,
                    1,
                    srcRepStride);
        }
    }
}

__aicore__ inline void FaissDistFlatInt8L2With950::CopyOutL2Dist(
        uint32_t queryLoopIdx,
        uint32_t codeLoopIdx,
        uint32_t queryProcNum,
        uint32_t codeProcNum,
        LocalTensor<OutDataType>& l2DistanceLocal) {
    auto copyOffset =
            queryLoopIdx * queryCopyOutOffset + codeLoopIdx * codeSizeEachLoop;

    // 按循环步长(codeSizeEachLoop)搬运，不能用本轮实际 code 数(codeProcNum)：
    // blockLen/srcStride/dstStride 均以 32B 为单位且各自向下取整，codeProcNum
    // 非 16 的倍数时(如 ntotal=10001，尾块 273 个 code)会丢尾元素并逐行错位。
    // UB 每行固定 codeSizeEachLoop 宽、GM 每行固定 blockSize 宽，按整轮宽度搬运
    // 行步进精确；多搬的尾部 padding 落在 [ntotal, blockSize) 内，不越界。
    DataCopyParams copyParams;
    copyParams.blockCount = queryProcNum;
    copyParams.blockLen =
            codeSizeEachLoop * sizeof(OutDataType) / BLOCK_BYTE_SIZE;
    copyParams.srcStride = 0;
    copyParams.dstStride = (blockSize - codeSizeEachLoop) *
            sizeof(OutDataType) / BLOCK_BYTE_SIZE;
    DataCopy(l2distGlobal[copyOffset], l2DistanceLocal, copyParams);
}

__aicore__ inline void FaissDistFlatInt8L2With950::CopyOutL2DistMin(
        uint32_t queryLoopIdx,
        uint32_t codeLoopIdx,
        uint32_t queryProcNum,
        LocalTensor<OutDataType>& l2DistanceLocalMin) {
    // 每轮极值对(pair)数 = codeSizeEachLoop/MIN_BATCH = codeCopyOutBatchOffset
    // = codeBatchSize = 8， 该等式依赖 CORE_PROC_CODE_GRAIN == host
    // CODE_PROC_PER_LOOP_MAX == 512(见文件头常量注释，勿单独调整)； 写入长度
    // blockLen(codeBatchSize个pair = 16个half = 32B = 1个DataBlock)
    // 与该轮目的地址步进 (codeCopyOutBatchOffset个pair = 16个half) 完全一致 ⇒
    // 各轮写入区间互不重叠，无需atomic累加。
    auto copyOffset = (queryLoopIdx * queryCopyOutBatchOffset +
                       codeLoopIdx * codeCopyOutBatchOffset) *
            2;

    DataCopyParams copyParams;
    copyParams.blockCount = queryProcNum;
    copyParams.blockLen =
            codeBatchSize * 2 * sizeof(OutDataType) / BLOCK_BYTE_SIZE;
    copyParams.srcStride = 0;
    copyParams.dstStride = (codeBatchSizeTotal - codeBatchSize) * 2 *
            sizeof(OutDataType) / BLOCK_BYTE_SIZE;
    DataCopy(l2distMinGlobal[copyOffset], l2DistanceLocalMin, copyParams);
}

__aicore__ inline void FaissDistFlatInt8L2With950::SetFlagReady() {
    // 每个flag占CUBE_ALIGN(32B=16个uint16)，stride与topk
    // AICPU的FLAG_SIZE=16对齐
    uint32_t flagElemCnt = pTilingDevice->aivNum * Utils::CUBE_ALIGN;

    TBuf<> flagBuf;
    pipe.InitBuffer(flagBuf, flagElemCnt * sizeof(uint16_t));
    LocalTensor<uint16_t> flagLocal = flagBuf.Get<uint16_t>(flagElemCnt);

    uint16_t zero = 0;
    Duplicate(flagLocal, zero, flagElemCnt);

    uint16_t readyFlag = 1;
    for (uint32_t i = 0; i < pTilingDevice->aivNum; i++) {
        flagLocal.SetValue(i * Utils::CUBE_ALIGN, readyFlag);
    }

    // S→MTE3: 等SetValue(S流)完成再DataCopy(MTE3)
    auto evtSMte3 = static_cast<int32_t>(
            GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_MTE3));
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evtSMte3);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evtSMte3);
    DataCopy(flagGlobal, flagLocal, flagElemCnt);

    auto evtMte3S = static_cast<int32_t>(
            GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_S));
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(evtMte3S);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evtMte3S);
}

__aicore__ inline void FaissDistFlatInt8L2With950::DoMask(
        uint32_t queryLoopIdx,
        uint32_t codeLoopIdx,
        uint32_t queryProcNum,
        uint32_t codeProcNum,
        LocalTensor<half>& l2DistanceLocal) {
    if (maskFlag == 0) {
        return;
    }
    auto maskLocal = maskQue.AllocTensor<uint8_t>();
    uint64_t maskOffset =
            queryLoopIdx * querySizeEachLoop * static_cast<uint64_t>(maskLen) +
            codeLoopIdx * codeSizeEachLoop / Utils::MASK_BIT_NUM;

    for (uint32_t i = 0; i < queryProcNum; i++) {
        DataCopy(
                maskLocal[i * maskLenEachLoop],
                maskGlobal[i * static_cast<uint64_t>(maskLen) + maskOffset],
                maskLenEachLoop);
    }
    maskQue.EnQue(maskLocal);
    maskLocal = maskQue.DeQue<uint8_t>();
    BinaryRepeatParams param{1, 1, 1, 8, 8, 8};

    const uint32_t distOffset =
            Utils::SELECT_REPEAT_TIME * Utils::VIC_HALF_FULL_MASK;
    const uint32_t maskRepateOffset = distOffset / Utils::MASK_BIT_NUM;
    for (uint32_t i = 0; i < selectLoopTime; i++) {
        Select(l2DistanceLocal[i * distOffset],
               maskLocal[i * maskRepateOffset],
               l2DistanceLocal[i * distOffset],
               Utils::HALF_MAX,
               SELMODE::VSEL_TENSOR_SCALAR_MODE,
               Utils::VIC_HALF_FULL_MASK,
               Utils::SELECT_REPEAT_TIME,
               param);
    }
    if (selectRemainder != 0) {
        Select(l2DistanceLocal[selectLoopTime * distOffset],
               maskLocal[selectLoopTime * maskRepateOffset],
               l2DistanceLocal[selectLoopTime * distOffset],
               Utils::HALF_MAX,
               SELMODE::VSEL_TENSOR_SCALAR_MODE,
               Utils::VIC_HALF_FULL_MASK,
               selectRemainder,
               param);
    }

    maskQue.FreeTensor(maskLocal);
}

__aicore__ inline void FaissDistFlatInt8L2With950::Compute(
        uint32_t queryLoopIdx,
        uint32_t codeLoopIdx,
        uint32_t queryProcNum,
        uint32_t codeProcNum,
        uint32_t normOffset,
        LocalTensor<UpGradeDataType>& queryL2NormAllLocal,
        LocalTensor<UpGradeDataType>& codePreNormLocal) {
    auto l2DistanceTensor = l2DistanceQue.AllocTensor<OutDataType>();
    {
        {
            auto l2DistanceLocal =
                    l2DistanceLocalQue.AllocTensor<UpGradeDataType>();
            ComputeL2NormSum(
                    queryProcNum,
                    normOffset,
                    l2DistanceLocal,
                    queryL2NormAllLocal,
                    codePreNormLocal);
            ComputeL2Distance(queryProcNum, l2DistanceTensor, l2DistanceLocal);
            l2DistanceLocalQue.FreeTensor(l2DistanceLocal);
        };
    }

    DoMask(queryLoopIdx,
           codeLoopIdx,
           queryProcNum,
           codeProcNum,
           l2DistanceTensor);

    auto l2DistanceMinTensor = l2DistanceMinQue.AllocTensor<OutDataType>();
    const uint32_t distanceNum = queryProcNum * codeSizeEachLoop;
    const uint32_t pairNum = queryProcNum * codeBatchSize * BURST_BLOCK_RATIO;
    const OutDataType negOne = static_cast<OutDataType>(-1);

    Muls(l2DistanceTensor, l2DistanceTensor, negOne, distanceNum);
    ComputeL2DistanceMin(
            queryProcNum, codeProcNum, l2DistanceTensor, l2DistanceMinTensor);

    Muls(l2DistanceTensor, l2DistanceTensor, negOne, distanceNum);

    Muls(l2DistanceMinTensor, l2DistanceMinTensor, negOne, pairNum);
    {
        auto pairInt16 = l2DistanceMinTensor.ReinterpretCast<int16_t>();
        auto signMask = signMaskBuf.Get<int16_t>(pairNum);
        And(pairInt16, pairInt16, signMask, pairNum);
    }

    auto evtVMte3 = static_cast<int32_t>(
            GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evtVMte3);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evtVMte3);
    CopyOutL2Dist(
            queryLoopIdx,
            codeLoopIdx,
            queryProcNum,
            codeProcNum,
            l2DistanceTensor);
    CopyOutL2DistMin(
            queryLoopIdx, codeLoopIdx, queryProcNum, l2DistanceMinTensor);

    l2DistanceQue.FreeTensor(l2DistanceTensor);
    l2DistanceMinQue.FreeTensor(l2DistanceMinTensor);
    auto evtMte3Mte2 = static_cast<int32_t>(
            GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2));
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evtMte3Mte2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evtMte3Mte2);
}

__aicore__ inline void FaissDistFlatInt8L2With950::ComputeQueryNormCube(
        uint32_t queryOffset,
        uint32_t queryProcNum,
        bool isTail) {
    if (isTail) {
        matmulObjL2Norm.SetTail(querySizeLastLoop, querySizeLastLoop, dimSize);
    }

    matmulObjL2Norm.SetTensorA(querysGlobal[queryOffset]);
    matmulObjL2Norm.SetTensorB(querysGlobal[queryOffset], true);

    matmulObjL2Norm.IterateAll<false>(queryDotQueryGlobal, 0, false, true);
    matmulObjL2Norm.End();
}

__aicore__ inline void FaissDistFlatInt8L2With950::QueryNormPostProcess(
        uint32_t normOffset,
        uint32_t queryProcNum,
        LocalTensor<UpGradeDataType>& queryL2NormAllLocal) {
    auto queryDotQueryLocal = queryDotQueryQue.AllocTensor<UpGradeDataType>();
    DataCopy(queryDotQueryLocal, queryDotQueryGlobal, queryAlign * queryAlign);
    queryDotQueryQue.EnQue<UpGradeDataType>(queryDotQueryLocal);
    queryDotQueryLocal = queryDotQueryQue.DeQue<UpGradeDataType>();
    auto evtMte2S = static_cast<int32_t>(
            GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S));
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(evtMte2S);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evtMte2S);
    for (uint32_t i = 0; i < queryProcNum; i++) {
        auto querySquareSum = queryDotQueryLocal.GetValue(i * queryAlign + i);
        queryL2NormAllLocal.SetValue(normOffset + i, querySquareSum);
    }
    queryDotQueryQue.FreeTensor(queryDotQueryLocal);
}

__aicore__ inline void FaissDistFlatInt8L2With950::RegisterMatmul() {
    REGIST_MATMUL_OBJ(
            &pipe,
            GetSysWorkSpacePtr(),
            matmulObjIp,
            &cubeTilingIp,
            matmulObjL2Norm,
            &cubeTilingL2Norm);
}

__aicore__ inline void FaissDistFlatInt8L2With950::ProcessCube() {
    if (corePorcCodeSize == 0) {
        return;
    }
    for (uint32_t queryLoopIdx = 0; queryLoopIdx < queryLoopTimes;
         queryLoopIdx++) {
        bool isQueryTail = (queryLoopIdx == (queryLoopTimes - 1));
        uint32_t queryProcNum =
                isQueryTail ? querySizeLastLoop : querySizeEachLoop;
        uint32_t queryOffset = queryLoopIdx * querySizeEachLoop * dimSize;

        AscendC::CrossCoreWaitFlag(FLATL2_AIV_READ_DONE_ID);
        SetNormSlot(queryLoopIdx);
        ComputeQueryNormCube(queryOffset, queryProcNum, isQueryTail);
        AscendC::CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(FLATL2_CUBE_READY_ID);
    }
    uint32_t iterIdx = 0;
    for (uint32_t codeLoopIdx = 0; codeLoopIdx < codeLoopTimes; codeLoopIdx++) {
        uint32_t codeProcNum = (codeLoopIdx != (codeLoopTimes - 1))
                ? codeSizeEachLoop
                : codeSizeLastLoop;
        for (uint32_t queryLoopIdx = 0; queryLoopIdx < queryLoopTimes;
             queryLoopIdx++) {
            bool isQueryTail = (queryLoopIdx == (queryLoopTimes - 1));
            uint32_t queryProcNum =
                    isQueryTail ? querySizeLastLoop : querySizeEachLoop;
            uint32_t queryOffset = queryLoopIdx * querySizeEachLoop * dimSize;

            AscendC::CrossCoreWaitFlag(FLATL2_AIV_READ_DONE_ID);
            SetIpSlot(iterIdx);
            matmulObjIp.SetTensorA(querysGlobal[queryOffset]);
            ComputeInnerProduct(codeLoopIdx, queryProcNum, codeProcNum);
            AscendC::CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(
                    FLATL2_CUBE_READY_ID);
            iterIdx++;
        }
    }
}

__aicore__ inline void FaissDistFlatInt8L2With950::ProcessVector() {
    if (corePorcCodeSize == 0) {
        return;
    }

    LocalTensor<UpGradeDataType> queryL2NormAllLocal;
    if (GetSubBlockIdx() == 1) {
        queryL2NormAllLocal = queryL2NormQue.AllocTensor<UpGradeDataType>();
    }
    for (uint32_t queryLoopIdx = 0; queryLoopIdx < queryLoopTimes;
         queryLoopIdx++) {
        bool isQueryTail = (queryLoopIdx == (queryLoopTimes - 1));
        uint32_t queryProcNum =
                isQueryTail ? querySizeLastLoop : querySizeEachLoop;
        uint32_t normOffset = queryLoopIdx * querySizeEachLoop;

        AscendC::CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE2>(
                FLATL2_AIV_READ_DONE_ID);
        AscendC::CrossCoreWaitFlag(FLATL2_CUBE_READY_ID);
        SetNormSlot(queryLoopIdx);
        if (GetSubBlockIdx() == 1) {
            QueryNormPostProcess(normOffset, queryProcNum, queryL2NormAllLocal);
        }
    }
    uint32_t iterIdx = 0;
    for (uint32_t codeLoopIdx = 0; codeLoopIdx < codeLoopTimes; codeLoopIdx++) {
        uint32_t codeProcNum = (codeLoopIdx != (codeLoopTimes - 1))
                ? codeSizeEachLoop
                : codeSizeLastLoop;
        LocalTensor<UpGradeDataType> codePreNormLocal;

        for (uint32_t queryLoopIdx = 0; queryLoopIdx < queryLoopTimes;
             queryLoopIdx++) {
            bool isQueryTail = (queryLoopIdx == (queryLoopTimes - 1));
            uint32_t queryProcNum =
                    isQueryTail ? querySizeLastLoop : querySizeEachLoop;
            uint32_t normOffset = queryLoopIdx * querySizeEachLoop;

            AscendC::CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE2>(
                    FLATL2_AIV_READ_DONE_ID);
            AscendC::CrossCoreWaitFlag(FLATL2_CUBE_READY_ID);
            SetIpSlot(iterIdx);
            if (GetSubBlockIdx() == 1) {
                if (queryLoopIdx == 0) {
                    LoadCodePreNorm(codeLoopIdx, codePreNormLocal);
                }
                Compute(queryLoopIdx,
                        codeLoopIdx,
                        queryProcNum,
                        codeProcNum,
                        normOffset,
                        queryL2NormAllLocal,
                        codePreNormLocal);
            }
            iterIdx++;
        }

        if (GetSubBlockIdx() == 1) {
            codePreNormQue.FreeTensor(codePreNormLocal);
        }
    }

    if (GetSubBlockIdx() == 1) {
        queryL2NormQue.FreeTensor(queryL2NormAllLocal);
    }
}

__aicore__ inline void FaissDistFlatInt8L2With950::Finish() {
    if ASCEND_IS_AIV {
        if (GetSubBlockIdx() == 1) {
            // 最后一轮Vector结果必须先写回GM，不能只等待Scalar到达核间屏障。
            auto evtMte3S = static_cast<int32_t>(
                    GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_S));
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(evtMte3S);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(evtMte3S);
        }
    }

    SyncAll();
    if ASCEND_IS_AIV {
        if (GetBlockIdx() == 0) {
            SetFlagReady();
        }
    }
}
} // namespace IndexOps
#endif // FAISS_DIST_FLAT_INT8_L2_WITH950_H
