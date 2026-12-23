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

#ifndef FAISS_DIST_IVFPQ_L2_TOPK_H
#define FAISS_DIST_IVFPQ_L2_TOPK_H
#include <limits>
#include "kernel_operator.h"

#include "faiss_dist_ivfpq_l2_tiling_data.h"

using namespace AscendC;

namespace IndexOps {
constexpr uint32_t IVFPQ_FLAG_ALIGN = 16;
constexpr uint32_t IVFPQ_DIST_REDUCE_NUM = 128;
constexpr uint32_t IVFPQ_DIST_REDUCE_NUM_BIG_SUBSPACE = 32;
constexpr uint32_t IVFPQ_DIST_REDUCE_NUM_M32 = 16;
constexpr uint8_t IVFPQ_UNROLL_FACTOR = 4;
constexpr uint32_t IVFPQ_CODE_BLOCK_SIZE = 262144;

constexpr uint32_t IVFPQ_TRANS_FRACT_ELENS = 16;
constexpr uint32_t IVFPQ_TRANS_FRACT_HALF_ELENS = 8;
constexpr uint32_t IVFPQ_TRANS_LIST_NUM = 16;
constexpr uint32_t IVFPQ_TRANS_REPEAT_TWO = 2;

constexpr float IVFPQ_MAX_FLOAT = std::numeric_limits<float>::max();
constexpr float IVFPQ_MIN_FLOAT = -std::numeric_limits<float>::max();

template <uint8_t NumSubQuantizers>
__aicore__ inline float SearchTableSumV1(
        const __ubuf__ float* queryPQ,
        const __gm__ uint8_t* codeBase,
        int64_t curBlockIndex,
        uint32_t taskIdx,
        uint32_t ksub) {
    // 使用数组存储索引
    uint8_t codeBookIndices[IVFPQ_UNROLL_FACTOR];
    float sumDist = 0;
    uint8_t codeBookIndex = 0;
    uint8_t m = 0;
#pragma unroll
    for (; m + IVFPQ_UNROLL_FACTOR <= NumSubQuantizers;
         m += IVFPQ_UNROLL_FACTOR) {
// 先批量读取indices，让后续访问可以并行，按照固定长度展开
#pragma unroll
        for (uint8_t i = 0; i < IVFPQ_UNROLL_FACTOR; i++) {
            codeBookIndices[i] = codeBase
                    [curBlockIndex + taskIdx * NumSubQuantizers + m + i];
        }
// 再批量访问queryPQ和累加，减少数据依赖
#pragma unroll
        for (int i = 0; i < IVFPQ_UNROLL_FACTOR; i++) {
            sumDist += queryPQ[(m + i) * ksub + codeBookIndices[i]];
        }
    }

// 处理剩余部分，如果存在尾块
#pragma unroll
    for (; m < NumSubQuantizers; m++) {
        codeBookIndex =
                codeBase[curBlockIndex + taskIdx * NumSubQuantizers + m];
        sumDist += queryPQ[m * ksub + codeBookIndex];
    }
    return sumDist;
}

__aicore__ inline void SearchGatherV1(
        const __ubuf__ int32_t* topkMergeEndDisIndex,
        const __gm__ int64_t* labelOffsetGm,
        const __gm__ uint64_t* labelBaseGm,
        __gm__ uint64_t* topkMergeEndLabel,
        uint32_t topk) {
    for (uint32_t i = 0; i < topk; i++) {
        // 获取归并后的topk索引
        int32_t topkIndex = topkMergeEndDisIndex[i];
        // 对block大小进行取整，得到label所在的label block下标
        int32_t labelBlockId = topkIndex / IVFPQ_CODE_BLOCK_SIZE;
        // 对block大小进行取余，得到label再label block内的位置
        int32_t labelInnerBlockId = topkIndex % IVFPQ_CODE_BLOCK_SIZE;
        // 获取label block对label base的偏移地址
        int64_t labelOffset = labelOffsetGm[labelBlockId];
        // 设置结果，通过对label base 的
        // block间的偏移地址+block内的偏移地址获取到对应的label值。
        topkMergeEndLabel[i] = labelBaseGm[labelOffset + labelInnerBlockId];
    }

    AscendC::PipeBarrier<PIPE_V>();
}

class AscendcIvfpqSearchDistanceTopK {
   public:
    __aicore__ inline AscendcIvfpqSearchDistanceTopK(){};
    __aicore__ inline ~AscendcIvfpqSearchDistanceTopK(){};
    __aicore__ inline void
    Init(GM_ADDR queryPQ,
         GM_ADDR codeBase,
         GM_ADDR codeOffset,
         GM_ADDR codeSize,
         GM_ADDR topk,
         GM_ADDR labelBase,
         GM_ADDR labelOffset,
         GM_ADDR topkIndex,
         GM_ADDR topkValue,
         GM_ADDR topkLabelFinal,
         GM_ADDR topkValueFinal,
         GM_ADDR flag,
         GM_ADDR workspace,
         const AscendcIvfpqSearchDistanceTopKTilingData* __restrict tilingData,
         TPipe* tPipe);
    __aicore__ inline void Process();
    __aicore__ inline void ProcessMerge();

   private:
    __aicore__ inline void ParseTilingData(
            const AscendcIvfpqSearchDistanceTopKTilingData* __restrict tilingData);
    __aicore__ inline void InitReduceUbTensor();
    __aicore__ inline void WholeBlockTopK(
            LocalTensor<float> dist_local_value,
            LocalTensor<int32_t> dist_local_index,
            LocalTensor<float> src_local_value,
            LocalTensor<int32_t> src_local_index,
            LocalTensor<uint8_t> tmp_local,
            int innerBlockindex);
    __aicore__ inline void SingleBlockTopKAndIndexAlign(
            LocalTensor<float> dst_local_value,
            LocalTensor<int32_t> dst_local_index,
            LocalTensor<float> distResultUb,
            LocalTensor<uint8_t> tmp_local,
            int innerBlockindex);
    __aicore__ inline void DistCompute(
            LocalTensor<float> queryPQUb,
            LocalTensor<float> distResultUb,
            uint32_t innerBlockindex,
            uint32_t blockIndex,
            uint32_t batchIndex);

   private:
    TPipe pipe;

    GlobalTensor<float> queryPQGm;
    GlobalTensor<uint8_t> codeBaseGm;
    GlobalTensor<int64_t> codeOffsetGm;
    GlobalTensor<int64_t> codeSizeGm;

    GlobalTensor<uint64_t> labelBaseGm;
    GlobalTensor<int64_t> labelOffsetGm;

    GlobalTensor<int32_t> topkIndexGm;
    GlobalTensor<float> topkValueGm;

    GlobalTensor<uint64_t> topkLabelFinalGm;
    GlobalTensor<float> topkValueFinalGm;

    GlobalTensor<uint16_t> flagGm;

    TQue<AscendC::TPosition::VECIN, 1> distResultQueue, queryPQUbQueue;

    AscendC::TBuf<AscendC::TPosition::VECCALC> top_k_tmp_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> top_k_result_value_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> top_k_result_index_buf;

    AscendC::TBuf<AscendC::TPosition::VECCALC> top_k_result_value_buf_whole;
    AscendC::TBuf<AscendC::TPosition::VECCALC> top_k_result_index_buf_whole;

    AscendC::TBuf<AscendC::TPosition::VECCALC> dist_code_tmp_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> dist_add_const_tmp_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> dist_gather_offset_tmp_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> dist_gather_result_tmp_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> dist_trans_tmp_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> dist_add_value_tmp_buf;

    // 从gm获取block内的topk结果
    TQue<AscendC::TPosition::VECIN, 1> top_k_merge_src_value_que;
    TQue<AscendC::TPosition::VECIN, 1> top_k_merge_src_index_que;

    // 用于存储首轮topk的结果，包括尾块
    AscendC::TBuf<AscendC::TPosition::VECCALC> top_k_merge_begin_dst_value_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> top_k_merge_begin_dst_index_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> top_k_merge_begin_temp_buf;

    // 用于存储尾轮归并结果
    AscendC::TBuf<AscendC::TPosition::VECCALC> top_k_merge_end_dst_value_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> top_k_merge_end_dst_index_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> top_k_merge_end_temp_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> top_k_merge_end_label_buf;

    int64_t blockIdx = 0;
    uint32_t aivNum = 0;
    uint32_t usedAivNum = 0;

    uint32_t reduceMode = 0;
    uint32_t subSpaceNum = 0;
    uint32_t ksub = 0;
    uint32_t codeBaseSize = 0;
    uint32_t codeBlockNum = 0;
    uint32_t queryPQBlockNum = 1;
    float distResultInitValue = 0;
    uint32_t perCoreInnerBlockDealSize = 0;
    uint32_t dist_compute_reduce_num = IVFPQ_DIST_REDUCE_NUM;

    uint32_t min_size = 0;
    uint32_t single_core_total_block = 0;

    TopkTiling topkTilingData;
    TopkTiling topkTilingDataWhole;
    TopkTiling topkTilingDataSingle;

    uint32_t topk = 0;
    uint32_t topk_outter_num = 0;

    uint32_t top_k_result_value_buf_num = 0;
    uint32_t top_k_result_value_single_num = 0;

    TopkTiling topkTilingDataMergeBegin;
    TopkTiling topkTilingDataMergeBeginTail;
    TopkTiling topkTilingDataMergeEnd;

    uint32_t mergeBeginTopNumInLoop = 0;
    uint32_t mergeBeginTailTopNumInLoop = 0;
    uint32_t mergeBeginBlockLoopTime = 0;
    uint32_t mergeBeginTailBlockLoopTime = 0;
    uint32_t minSizeMergeBegin = 0;
    uint32_t minSizeMergeEnd = 0;

    uint32_t batch = 0;
    bool isLargest;
};

__aicore__ inline void AscendcIvfpqSearchDistanceTopK::Init(
        GM_ADDR queryPQ,
        GM_ADDR codeBase,
        GM_ADDR codeOffset,
        GM_ADDR codeSize,
        GM_ADDR topk,
        GM_ADDR labelBase,
        GM_ADDR labelOffset,
        GM_ADDR topkIndex,
        GM_ADDR topkValue,
        GM_ADDR topkLabelFinal,
        GM_ADDR topkValueFinal,
        GM_ADDR flag,
        GM_ADDR workspace,
        const AscendcIvfpqSearchDistanceTopKTilingData* __restrict tilingData,
        TPipe* tPipe) {
    blockIdx = GetBlockIdx();
    if (tPipe == nullptr || tilingData == nullptr) {
        return;
    }
    pipe = *tPipe;

    this->queryPQGm.SetGlobalBuffer((__gm__ float*)queryPQ);
    this->codeBaseGm.SetGlobalBuffer((__gm__ uint8_t*)codeBase);
    this->codeOffsetGm.SetGlobalBuffer((__gm__ int64_t*)codeOffset);
    this->codeSizeGm.SetGlobalBuffer((__gm__ int64_t*)codeSize);
    this->topkIndexGm.SetGlobalBuffer((__gm__ int32_t*)topkIndex);
    this->topkValueGm.SetGlobalBuffer((__gm__ float*)topkValue);
    this->flagGm.SetGlobalBuffer((__gm__ uint16_t*)flag);

    this->labelBaseGm.SetGlobalBuffer((__gm__ uint64_t*)labelBase);
    this->labelOffsetGm.SetGlobalBuffer((__gm__ int64_t*)labelOffset);
    this->topkLabelFinalGm.SetGlobalBuffer((__gm__ uint64_t*)topkLabelFinal);
    this->topkValueFinalGm.SetGlobalBuffer((__gm__ float*)topkValueFinal);

    ParseTilingData(tilingData);
    InitReduceUbTensor();
}

__aicore__ inline void AscendcIvfpqSearchDistanceTopK::ParseTilingData(
        const AscendcIvfpqSearchDistanceTopKTilingData* __restrict tilingData) {
    this->usedAivNum = tilingData->usedAivNum;

    this->reduceMode = tilingData->reduceMode;
    this->subSpaceNum = tilingData->subSpaceNum;
    this->ksub = tilingData->ksub;
    this->codeBaseSize = tilingData->codeBaseSize;
    this->codeBlockNum = tilingData->codeBlockNum;
    this->queryPQBlockNum = tilingData->queryPQBlockNum;
    this->perCoreInnerBlockDealSize = tilingData->perCoreInnerBlockDealSize;
    if (this->subSpaceNum >= 32) {
        this->dist_compute_reduce_num = IVFPQ_DIST_REDUCE_NUM_M32;
    } else if (this->subSpaceNum >= 16) {
        this->dist_compute_reduce_num = IVFPQ_DIST_REDUCE_NUM_BIG_SUBSPACE;
    }

    if (reduceMode == 0) {
        this->distResultInitValue = IVFPQ_MAX_FLOAT;
        this->isLargest = false;
    } else {
        this->distResultInitValue = IVFPQ_MIN_FLOAT;
        this->isLargest = true;
    }

    this->min_size = tilingData->minSize;

    this->single_core_total_block = tilingData->singleCoretotalBlock;

    this->topkTilingData = tilingData->topkTilingData;
    this->topkTilingDataWhole = tilingData->topkTilingDataWhole;
    this->topkTilingDataSingle = tilingData->topkTilingDataSingle;

    this->topk = tilingData->topk;
    this->topk_outter_num = tilingData->topkOutterNum;
    this->top_k_result_value_buf_num = topk * (single_core_total_block + 1);
    this->top_k_result_value_single_num = topk * single_core_total_block;

    this->topkTilingDataMergeBegin = tilingData->topkTilingDataMergeBegin;
    this->topkTilingDataMergeBeginTail =
            tilingData->topkTilingDataMergeBeginTail;
    this->topkTilingDataMergeEnd = tilingData->topkTilingDataMergeEnd;

    this->mergeBeginTopNumInLoop = tilingData->mergeBeginTopNumInLoop;
    this->mergeBeginTailTopNumInLoop = tilingData->mergeBeginTailTopNumInLoop;
    this->mergeBeginBlockLoopTime = tilingData->mergeBeginBlockLoopTime;
    this->mergeBeginTailBlockLoopTime = tilingData->mergeBeginTailBlockLoopTime;
    this->minSizeMergeBegin = tilingData->minSizeMergeBegin;
    this->minSizeMergeEnd = tilingData->minSizeMergeEnd;
    this->batch = tilingData->batch;
}

__aicore__ inline void AscendcIvfpqSearchDistanceTopK::InitReduceUbTensor() {
    pipe.InitBuffer(
            top_k_result_value_buf, top_k_result_value_buf_num * sizeof(float));
    pipe.InitBuffer(
            top_k_result_index_buf,
            top_k_result_value_buf_num * sizeof(int32_t));

    pipe.InitBuffer(top_k_result_value_buf_whole, topk * sizeof(float));
    pipe.InitBuffer(top_k_result_index_buf_whole, topk * sizeof(int32_t));

    // M>=32 uses scalar LUT sum only; skip Gather/Reduce temps to free UB for
    // the 32KB LUT.
    if (this->subSpaceNum < 32) {
        pipe.InitBuffer(
                dist_code_tmp_buf,
                this->dist_compute_reduce_num * this->subSpaceNum *
                        sizeof(uint8_t));
        pipe.InitBuffer(
                dist_add_const_tmp_buf,
                this->dist_compute_reduce_num * this->subSpaceNum *
                        sizeof(int32_t));
        pipe.InitBuffer(
                dist_gather_offset_tmp_buf,
                this->dist_compute_reduce_num * this->subSpaceNum *
                        sizeof(int32_t));
        pipe.InitBuffer(
                dist_gather_result_tmp_buf,
                this->dist_compute_reduce_num * this->subSpaceNum *
                        sizeof(float));
        pipe.InitBuffer(
                dist_trans_tmp_buf,
                this->dist_compute_reduce_num * this->subSpaceNum *
                        sizeof(float));
        pipe.InitBuffer(
                dist_add_value_tmp_buf,
                this->dist_compute_reduce_num * sizeof(float));
    }

    pipe.InitBuffer(
            queryPQUbQueue, 1, this->ksub * this->subSpaceNum * sizeof(float));
    pipe.InitBuffer(
            distResultQueue,
            1,
            this->perCoreInnerBlockDealSize * sizeof(float));

    pipe.InitBuffer(top_k_tmp_buf, this->min_size * sizeof(uint8_t));
}

__aicore__ inline void AscendcIvfpqSearchDistanceTopK::
        SingleBlockTopKAndIndexAlign(
                LocalTensor<float> dst_local_value,
                LocalTensor<int32_t> dst_local_index,
                LocalTensor<float> distResultUb,
                LocalTensor<uint8_t> tmp_local,
                int innerBlockindex) {
    for (uint32_t index = 0; index < this->single_core_total_block; index++) {
        LocalTensor<int32_t> src_local_index; // 源索引缓冲区（不需要输入）
        LocalTensor<bool> src_local_finish; // 源完成标志（不需要输入）

        TopKInfo topKInfo;
        topKInfo.outter = 1;                    // 外层循环次数
        topKInfo.inner = this->topk_outter_num; // 内层块大小
        topKInfo.n = this->topk_outter_num;     // 数据总数

        AscendC::TopK<
                float,
                false,
                false,
                false,
                AscendC::TopKMode::TOPK_NORMAL>(
                dst_local_value[index * topk],
                dst_local_index[index * topk],
                distResultUb[index * this->topk_outter_num],
                src_local_index,
                src_local_finish,
                tmp_local,
                this->topk,
                this->topkTilingData,
                topKInfo,
                this->isLargest);
    }
    AscendC::PipeBarrier<PIPE_V>();

    for (uint32_t index = 0; index < this->single_core_total_block; index++) {
        const int64_t indexOffset =
                static_cast<int64_t>(index) * this->topk_outter_num +
                static_cast<int64_t>(innerBlockindex) *
                        this->perCoreInnerBlockDealSize;
        AscendC::Adds(
                dst_local_index[index * this->topk],
                dst_local_index[index * this->topk],
                static_cast<int32_t>(indexOffset),
                this->topk);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void AscendcIvfpqSearchDistanceTopK::WholeBlockTopK(
        LocalTensor<float> dist_local_value,
        LocalTensor<int32_t> dist_local_index,
        LocalTensor<float> src_local_value,
        LocalTensor<int32_t> src_local_index,
        LocalTensor<uint8_t> tmp_local,
        int innerBlockindex) {
    if (innerBlockindex > 0) {
        // 需要两次对比
        TopKInfo topKInfoWhole;
        topKInfoWhole.outter = 1;
        topKInfoWhole.inner = this->top_k_result_value_buf_num;
        topKInfoWhole.n = this->top_k_result_value_buf_num;
        LocalTensor<bool> src_local_finish_whole;

        AscendC::
                TopK<float, true, false, false, AscendC::TopKMode::TOPK_NORMAL>(
                        dist_local_value,
                        dist_local_index,
                        src_local_value,
                        src_local_index,
                        src_local_finish_whole,
                        tmp_local,
                        topk,
                        this->topkTilingDataWhole,
                        topKInfoWhole,
                        this->isLargest);
    } else {
        // 只对比当前轮次
        TopKInfo topKInfoWhole;
        topKInfoWhole.outter = 1; // 外层循环次数
        topKInfoWhole.inner = top_k_result_value_single_num; // 内层块大小
        topKInfoWhole.n = top_k_result_value_single_num;     // 数据总数
        LocalTensor<bool> src_local_finish_whole; // TopK临时缓冲区

        AscendC::
                TopK<float, true, false, false, AscendC::TopKMode::TOPK_NORMAL>(
                        dist_local_value,
                        dist_local_index,
                        src_local_value,
                        src_local_index,
                        src_local_finish_whole,
                        tmp_local,
                        topk,
                        this->topkTilingDataSingle,
                        topKInfoWhole,
                        this->isLargest);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void AscendcIvfpqSearchDistanceTopK::DistCompute(
        LocalTensor<float> queryPQUb,
        LocalTensor<float> distResultUb,
        uint32_t innerBlockindex,
        uint32_t blockIndex,
        uint32_t batchIndex) {
    __ubuf__ float* queryPQ = (__ubuf__ float*)queryPQUb.GetPhyAddr();
    __gm__ uint8_t* codeBase = (__gm__ uint8_t*)this->codeBaseGm.GetPhyAddr();
    __gm__ int64_t* codeSizeGmAddr =
            (__gm__ int64_t*)this->codeSizeGm.GetPhyAddr();
    __gm__ int64_t* codeOffsetGmAddr =
            (__gm__ int64_t*)this->codeOffsetGm.GetPhyAddr();

    // 根据block下标获取实际有效行数，获取任务起点与终点
    uint32_t curBlockNum = static_cast<uint32_t>(
            codeSizeGmAddr[batchIndex * this->codeBlockNum + blockIndex]);
    uint32_t startTaskId = perCoreInnerBlockDealSize * innerBlockindex;
    uint32_t endtaskId = AscendC::Std::min(
            perCoreInnerBlockDealSize * (innerBlockindex + 1), curBlockNum);
    uint32_t curTaskNum = endtaskId - startTaskId;
    uint64_t curBlockOffset = static_cast<uint64_t>(
            codeOffsetGmAddr[batchIndex * this->codeBlockNum + blockIndex]);

    // batch分批处理
    uint32_t batchNum = curTaskNum / this->dist_compute_reduce_num;
    // M=32 temporary ReduceSum/Gather path overflows UB on current tiling; use
    // scalar LUT sum
    if (this->subSpaceNum >= 32) {
        batchNum = 0;
    }
    uint32_t processedNum = 0;
    if (batchNum > 0) {
        LocalTensor<uint8_t> dist_code_tmp = dist_code_tmp_buf.Get<uint8_t>();
        LocalTensor<int32_t> dist_add_const_tmp =
                dist_add_const_tmp_buf.Get<int32_t>();

        LocalTensor<int32_t> dist_code_int32_tmp =
                dist_gather_offset_tmp_buf.Get<int32_t>();
        LocalTensor<uint32_t> dist_gather_offset_tmp =
                dist_gather_offset_tmp_buf.Get<uint32_t>();

        LocalTensor<half> dist_code_half_tmp =
                dist_gather_result_tmp_buf.Get<half>();
        LocalTensor<float> dist_gather_result_tmp =
                dist_gather_result_tmp_buf.Get<float>();

        LocalTensor<float> dist_trans_tmp = dist_trans_tmp_buf.Get<float>();
        LocalTensor<float> dist_add_value_tmp =
                dist_add_value_tmp_buf.Get<float>();

        uint32_t batchCodeSize =
                this->dist_compute_reduce_num * this->subSpaceNum;
        uint32_t reduceShape[] = {
                this->dist_compute_reduce_num, this->subSpaceNum};
        for (uint32_t batchidx = 0; batchidx < batchNum; batchidx++) {
            uint64_t curBatchGmOffset = curBlockOffset +
                    (startTaskId + processedNum) * this->subSpaceNum;
            LocalTensor<float> curBatchDistResult = distResultUb[processedNum];

            DataCopy(
                    dist_code_tmp,
                    this->codeBaseGm[curBatchGmOffset],
                    batchCodeSize);
            AscendC::PipeBarrier<PIPE_ALL>();
            Cast(dist_code_half_tmp,
                 dist_code_tmp,
                 RoundMode::CAST_NONE,
                 batchCodeSize);
            AscendC::PipeBarrier<PIPE_V>();
            Cast(dist_code_int32_tmp,
                 dist_code_half_tmp,
                 RoundMode::CAST_ROUND,
                 batchCodeSize);
            AscendC::PipeBarrier<PIPE_V>();

            Add(dist_code_int32_tmp,
                dist_code_int32_tmp,
                dist_add_const_tmp,
                (int32_t)batchCodeSize);
            AscendC::PipeBarrier<PIPE_V>();
            Muls(dist_code_int32_tmp,
                 dist_code_int32_tmp,
                 (int32_t)sizeof(float),
                 (int32_t)batchCodeSize);
            AscendC::PipeBarrier<PIPE_V>();
            Gather(dist_gather_result_tmp,
                   queryPQUb,
                   dist_gather_offset_tmp,
                   0,
                   batchCodeSize);
            AscendC::PipeBarrier<PIPE_V>();

            if (this->subSpaceNum >= 8) {
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(
                        curBatchDistResult,
                        dist_gather_result_tmp,
                        dist_code_tmp,
                        reduceShape,
                        true);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                // shape转换：(16,8,m) => (8,m,16)
                AscendC::TransDataTo5HDParams transDataParams;
                transDataParams.dstHighHalf = false;
                transDataParams.srcHighHalf = false;
                transDataParams.repeatTimes = this->subSpaceNum;
                transDataParams.dstRepStride = IVFPQ_TRANS_FRACT_ELENS;
                transDataParams.srcRepStride = 1;
                AscendC::LocalTensor<float> srcLocalList[IVFPQ_TRANS_LIST_NUM];
                for (int i = 0; i < IVFPQ_TRANS_LIST_NUM; i++) {
                    srcLocalList[i] = dist_gather_result_tmp
                            [IVFPQ_TRANS_FRACT_HALF_ELENS * this->subSpaceNum *
                             i];
                }
                AscendC::LocalTensor<float> dstLocalList[IVFPQ_TRANS_LIST_NUM];
                for (int i = 0; i < IVFPQ_TRANS_LIST_NUM; i++) {
                    dstLocalList[i] =
                            dist_trans_tmp[IVFPQ_TRANS_FRACT_HALF_ELENS * i];
                }
                AscendC::TransDataTo5HD(
                        dstLocalList, srcLocalList, transDataParams);
                AscendC::PipeBarrier<PIPE_V>();

                // 子空间批量累加：(8,m,16) => (8,16)
                AscendC::Duplicate<float>(
                        dist_add_value_tmp,
                        0.0f,
                        this->dist_compute_reduce_num);
                AscendC::PipeBarrier<PIPE_V>();
                for (int i = 0; i < IVFPQ_TRANS_FRACT_HALF_ELENS; i++) {
                    for (int j = 0; j < this->subSpaceNum; j++) {
                        Add(dist_add_value_tmp[i * IVFPQ_TRANS_FRACT_ELENS],
                            dist_add_value_tmp[i * IVFPQ_TRANS_FRACT_ELENS],
                            dist_trans_tmp
                                    [i * IVFPQ_TRANS_FRACT_ELENS *
                                             this->subSpaceNum +
                                     j * IVFPQ_TRANS_FRACT_ELENS],
                            IVFPQ_TRANS_FRACT_ELENS);
                    }
                }
                AscendC::PipeBarrier<PIPE_V>();

                // shape转换：(8,16) => (16,8)
                transDataParams.repeatTimes = IVFPQ_TRANS_REPEAT_TWO;
                transDataParams.dstRepStride = IVFPQ_TRANS_FRACT_HALF_ELENS;
                transDataParams.srcRepStride = 1;

                for (int i = 0; i < IVFPQ_TRANS_FRACT_HALF_ELENS; i++) {
                    srcLocalList[i] =
                            dist_add_value_tmp[i * IVFPQ_TRANS_FRACT_ELENS];
                }
                for (int i = IVFPQ_TRANS_FRACT_HALF_ELENS;
                     i < IVFPQ_TRANS_LIST_NUM;
                     i++) {
                    srcLocalList[i] = dist_add_value_tmp
                            [(i - IVFPQ_TRANS_FRACT_HALF_ELENS) *
                             IVFPQ_TRANS_FRACT_ELENS]; // 不参与计算，仅占位
                }
                for (int i = 0; i < IVFPQ_TRANS_LIST_NUM; i += 2) {
                    dstLocalList[i] = curBatchDistResult
                            [IVFPQ_TRANS_FRACT_HALF_ELENS * i / 2];
                }
                for (int i = 1; i < IVFPQ_TRANS_LIST_NUM; i += 2) {
                    dstLocalList[i] = dist_trans_tmp
                            [IVFPQ_TRANS_FRACT_HALF_ELENS * i /
                             2]; // 不参与计算，仅占位
                }
                AscendC::TransDataTo5HD(
                        dstLocalList, srcLocalList, transDataParams);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            processedNum += this->dist_compute_reduce_num;
        }
    } // batchNum > 0

    while (processedNum < curTaskNum) {
        uint32_t taskIdx = startTaskId + processedNum;
        if (this->subSpaceNum == 2) {
            distResultUb(processedNum) = SearchTableSumV1<2>(
                    queryPQ, codeBase, curBlockOffset, taskIdx, this->ksub);
        } else if (this->subSpaceNum == 4) {
            distResultUb(processedNum) = SearchTableSumV1<4>(
                    queryPQ, codeBase, curBlockOffset, taskIdx, this->ksub);
        } else if (this->subSpaceNum == 8) {
            distResultUb(processedNum) = SearchTableSumV1<8>(
                    queryPQ, codeBase, curBlockOffset, taskIdx, this->ksub);
        } else if (this->subSpaceNum == 16) {
            distResultUb(processedNum) = SearchTableSumV1<16>(
                    queryPQ, codeBase, curBlockOffset, taskIdx, this->ksub);
        } else if (this->subSpaceNum == 32) {
            distResultUb(processedNum) = SearchTableSumV1<32>(
                    queryPQ, codeBase, curBlockOffset, taskIdx, this->ksub);
        }
        processedNum++;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void AscendcIvfpqSearchDistanceTopK::Process() {
    // 单核处理的batch内的block数量
    uint32_t perCoreBlockNum = (codeBlockNum + usedAivNum - 1) / usedAivNum;
    // block大小按照perCoreInnerBlockDealSize进行切分后的个数
    uint32_t perCoreInnerBlockLoopNum = 0;
    // 用于存放单轮topk结果的ub空间，实际长度是（16384/4096）* （topk + 1）
    LocalTensor<float> dst_local_value =
            top_k_result_value_buf.Get<float>(); // TopK结果值
    // 用于存放单轮topk索引的ub空间，实际长度是（16384/4096）* （topk + 1）
    LocalTensor<int32_t> dst_local_index =
            top_k_result_index_buf.Get<int32_t>(); // TopK结果索引
    // 用作存放临时块内topk结果
    LocalTensor<float> dst_local_value_whole =
            top_k_result_value_buf_whole.Get<float>(); // TopK结果值
    LocalTensor<int32_t> dst_local_index_whole =
            top_k_result_index_buf_whole.Get<int32_t>(); // TopK结果索引
    // tiling侧计算出来的topk的临时空间大小
    LocalTensor<uint8_t> tmp_local = top_k_tmp_buf.Get<uint8_t>();

    LocalTensor<int32_t> dist_add_const_tmp;
    if (this->subSpaceNum < 32) {
        dist_add_const_tmp = dist_add_const_tmp_buf.Get<int32_t>();
        // 每行均为 0, ksub, 2*ksub, ... (subSpaceNum-1)*ksub 的等差序列，
        // 用向量化 ArithProgression 代替逐元素 SetValue
        for (uint32_t v = 0; v < this->dist_compute_reduce_num; v++) {
            AscendC::ArithProgression<int32_t>(
                    dist_add_const_tmp[v * this->subSpaceNum],
                    0,
                    static_cast<int32_t>(this->ksub),
                    this->subSpaceNum);
        }
    }
    // batch分摊到各核
    for (int batchIndex = 0; batchIndex < batch; batchIndex++) {
        __gm__ uint8_t* codeBase =
                (__gm__ uint8_t*)this->codeBaseGm.GetPhyAddr();
        __gm__ int64_t* codeSize =
                (__gm__ int64_t*)this->codeSizeGm[batchIndex * codeBlockNum]
                        .GetPhyAddr();
        __gm__ int64_t* codeOffset =
                (__gm__ int64_t*)this->codeOffsetGm[batchIndex * codeBlockNum]
                        .GetPhyAddr();
        // 各核处理其负责的block
        for (int blockIndex = 0; blockIndex < perCoreBlockNum; blockIndex++) {
            // 获取当前block的实际有效行数
            uint32_t blockOffsetNum = blockIdx + blockIndex * usedAivNum;
            if (blockOffsetNum >= codeBlockNum) {
                break;
            }
            int64_t codeBlockSizeTmp = codeSize[blockOffsetNum];
            perCoreInnerBlockLoopNum =
                    (codeBlockSizeTmp + this->perCoreInnerBlockDealSize - 1) /
                    this->perCoreInnerBlockDealSize;
            // 有效行数不为0，此时需要进行距离计算，以及block内topk排序
            // 有效行数为0，此时只需要赋初始值，保证不影响后续block间topk排序
            if (codeBlockSizeTmp != 0) {
                // Non-residual queries share one LUT across blocks. Residual
                // L2 queries provide one LUT for each probe/code block.
                const uint32_t queryBlockIndex =
                        this->queryPQBlockNum == 1 ? 0 : blockOffsetNum;
                LocalTensor<float> queryPQEnqueUb =
                        queryPQUbQueue.AllocTensor<float>();
                const int64_t queryPQOffset =
                        (static_cast<int64_t>(batchIndex) *
                                 this->queryPQBlockNum +
                         queryBlockIndex) *
                        this->ksub * this->subSpaceNum;
                AscendC::DataCopy(
                        queryPQEnqueUb,
                        queryPQGm[queryPQOffset],
                        this->ksub * this->subSpaceNum);
                queryPQUbQueue.EnQue(queryPQEnqueUb);
                LocalTensor<float> queryPQDequeUb =
                        queryPQUbQueue.DeQue<float>();
                // 按照块对block进行切分，此处默认16384
                for (int innerBlockindex = 0;
                     innerBlockindex < perCoreInnerBlockLoopNum;
                     innerBlockindex++) {
                    // 申请距离计算UB空间，用于存放距离结果
                    LocalTensor<float> distResultUb =
                            distResultQueue.AllocTensor<float>();
                    // 赋初始值
                    AscendC::Duplicate<float>(
                            distResultUb,
                            this->distResultInitValue,
                            this->perCoreInnerBlockDealSize);
                    AscendC::PipeBarrier<PIPE_V>();
                    // 距离计算
                    DistCompute(
                            queryPQDequeUb,
                            distResultUb,
                            innerBlockindex,
                            blockOffsetNum,
                            batchIndex);
                    // 按照4096为单位，对块内数据进行topk排序，并保证索引正确性
                    SingleBlockTopKAndIndexAlign(
                            dst_local_value,
                            dst_local_index,
                            distResultUb,
                            tmp_local,
                            innerBlockindex);
                    // 对topk结果进行进一步排序
                    WholeBlockTopK(
                            dst_local_value_whole,
                            dst_local_index_whole,
                            dst_local_value,
                            dst_local_index,
                            tmp_local,
                            innerBlockindex);
                    // 对整块排序结果进行数据拷贝，将整块topk结果放到额外空间中
                    AscendC::DataCopy(
                            dst_local_value[top_k_result_value_single_num],
                            dst_local_value_whole,
                            topk);
                    AscendC::DataCopy(
                            dst_local_index[top_k_result_value_single_num],
                            dst_local_index_whole,
                            topk);
                    distResultQueue.FreeTensor(distResultUb);
                }
                // block数据计算完成后，将block的排序结果放到gm中
                AscendC::DataCopy(
                        topkValueGm
                                [static_cast<int64_t>(batchIndex) * topk *
                                         codeBlockNum +
                                 blockOffsetNum * topk],
                        dst_local_value_whole,
                        topk);
                AscendC::DataCopy(
                        topkIndexGm
                                [static_cast<int64_t>(batchIndex) * topk *
                                         codeBlockNum +
                                 blockOffsetNum * topk],
                        dst_local_index_whole,
                        topk);
                queryPQUbQueue.FreeTensor(queryPQDequeUb);
            } else {
                // 同步信号，vector等mte3，等上次的数据搬运结束，避免数据干扰
                int32_t eventIDMTE3ToV =
                        static_cast<int32_t>(GetTPipePtr()->FetchEventID(
                                AscendC::HardEvent::MTE3_V));
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
                // 进行数据赋初始值，vector流水
                AscendC::Duplicate<float>(
                        dst_local_value_whole, this->distResultInitValue, topk);
                AscendC::Duplicate<int32_t>(dst_local_index_whole, 0, topk);
                // 同步信号，mte3等Vector，等vector赋值结束，避免数据干扰
                int32_t eventIDVToMTE3 =
                        static_cast<int32_t>(GetTPipePtr()->FetchEventID(
                                AscendC::HardEvent::V_MTE3));
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
                // 数据拷贝到GM，mte3流水
                AscendC::DataCopy(
                        topkValueGm
                                [static_cast<int64_t>(batchIndex) * topk *
                                         codeBlockNum +
                                 blockOffsetNum * topk],
                        dst_local_value_whole,
                        topk);
                AscendC::DataCopy(
                        topkIndexGm
                                [static_cast<int64_t>(batchIndex) * topk *
                                         codeBlockNum +
                                 blockOffsetNum * topk],
                        dst_local_index_whole,
                        topk);
            }
        }
    }
    AscendC::SyncAll();
}

__aicore__ inline void AscendcIvfpqSearchDistanceTopK::ProcessMerge() {
    // 资源释放
    pipe.Reset();
    // 初始化UB空间
    pipe.InitBuffer(
            top_k_merge_src_value_que,
            1,
            topk * mergeBeginTopNumInLoop * sizeof(float));
    pipe.InitBuffer(
            top_k_merge_src_index_que,
            1,
            topk * mergeBeginTopNumInLoop * sizeof(int32_t));

    pipe.InitBuffer(
            top_k_merge_begin_dst_value_buf,
            topk * (mergeBeginBlockLoopTime + mergeBeginTailBlockLoopTime) *
                    sizeof(float));
    pipe.InitBuffer(
            top_k_merge_begin_dst_index_buf,
            topk * (mergeBeginBlockLoopTime + mergeBeginTailBlockLoopTime) *
                    sizeof(int32_t));
    pipe.InitBuffer(
            top_k_merge_begin_temp_buf, minSizeMergeBegin * sizeof(uint8_t));

    pipe.InitBuffer(top_k_merge_end_dst_value_buf, topk * sizeof(float));
    pipe.InitBuffer(top_k_merge_end_dst_index_buf, topk * sizeof(int32_t));
    pipe.InitBuffer(
            top_k_merge_end_temp_buf, minSizeMergeEnd * sizeof(uint8_t));

    pipe.InitBuffer(top_k_merge_end_label_buf, topk * sizeof(int64_t));

    LocalTensor<float> top_k_merge_begin_dst_value_buf_local =
            top_k_merge_begin_dst_value_buf.Get<float>();
    LocalTensor<int32_t> top_k_merge_begin_dst_index_buf_local =
            top_k_merge_begin_dst_index_buf.Get<int32_t>();

    LocalTensor<float> top_k_merge_end_dst_value_buf_local =
            top_k_merge_end_dst_value_buf.Get<float>();
    LocalTensor<int32_t> top_k_merge_end_dst_index_buf_local =
            top_k_merge_end_dst_index_buf.Get<int32_t>();

    LocalTensor<uint8_t> top_k_merge_begin_temp_buf_local =
            top_k_merge_begin_temp_buf.Get<uint8_t>();
    LocalTensor<uint8_t> top_k_merge_end_temp_buf_local =
            top_k_merge_end_temp_buf.Get<uint8_t>();
    LocalTensor<int64_t> top_k_merge_end_label_buf_local =
            top_k_merge_end_label_buf.Get<int64_t>();

    LocalTensor<bool> src_local_finish; // 源完成标志（不需要输入）
    // 按核切batch
    for (int batchIndex = blockIdx; batchIndex < batch;
         batchIndex += usedAivNum) {
        // 获取label基地址地址
        __gm__ uint64_t* labelBaseGmAddr =
                (__gm__ uint64_t*)this->labelBaseGm.GetPhyAddr();
        // 获取label偏移量
        __gm__ int64_t* labelOffsetGmAddr =
                (__gm__ int64_t*)this->labelOffsetGm[batchIndex * codeBlockNum]
                        .GetPhyAddr();
        // 获取codeSize基地址，供循环内裸指针读取有效行数
        __gm__ int64_t* codeSizeGmAddr =
                (__gm__ int64_t*)this->codeSizeGm.GetPhyAddr();
        // 获取输出地址
        __gm__ uint64_t* topkLabelFinalGmAddr =
                (__gm__ uint64_t*)this->topkLabelFinalGm[batchIndex * topk]
                        .GetPhyAddr();
        // 按照 首轮+尾轮 总轮次进行循环，对batch内，block间的topk结果进行归并
        for (int i = 0;
             i < (mergeBeginBlockLoopTime + mergeBeginTailBlockLoopTime);
             i++) {
            // 首轮每轮处理mergeBeginTopNumInLoop个block，尾轮处理mergeBeginTailTopNumInLoop个
            const uint32_t curTopNumInLoop = (i < mergeBeginBlockLoopTime)
                    ? mergeBeginTopNumInLoop
                    : mergeBeginTailTopNumInLoop;
            // 当前轮次处理的block起始下标
            const uint32_t blockStart = i * mergeBeginTopNumInLoop;
            // 获取当前轮次的首个block的实际有效行数
            int64_t codeBlockSizeTmp =
                    codeSizeGmAddr[batchIndex * codeBlockNum + blockStart];
            // 如果不为0，则需要进行归并排序
            // 如果为0，则只需要进行复初始制
            if (codeBlockSizeTmp != 0) {
                // topk结果搬运到UB上
                LocalTensor<float> top_k_merge_src_value =
                        top_k_merge_src_value_que.AllocTensor<float>();
                LocalTensor<int32_t> top_k_merge_src_index =
                        top_k_merge_src_index_que.AllocTensor<int32_t>();
                AscendC::DataCopy(
                        top_k_merge_src_value,
                        topkValueGm
                                [static_cast<int64_t>(batchIndex) *
                                         codeBlockNum * topk +
                                 blockStart * topk],
                        topk * curTopNumInLoop);
                AscendC::DataCopy(
                        top_k_merge_src_index,
                        topkIndexGm
                                [static_cast<int64_t>(batchIndex) *
                                         codeBlockNum * topk +
                                 blockStart * topk],
                        topk * curTopNumInLoop);

                top_k_merge_src_value_que.EnQue(top_k_merge_src_value);
                top_k_merge_src_index_que.EnQue(top_k_merge_src_index);

                LocalTensor<float> top_k_merge_src_value_deque =
                        top_k_merge_src_value_que.DeQue<float>();
                LocalTensor<int32_t> top_k_merge_src_index_deque =
                        top_k_merge_src_index_que.DeQue<int32_t>();
                // 对索引进行偏移校正（尾轮仅校正mergeBeginTailTopNumInLoop个）
                for (int indexId = 0; indexId < curTopNumInLoop; indexId++) {
                    AscendC::Adds(
                            top_k_merge_src_index_deque[indexId * this->topk],
                            top_k_merge_src_index_deque[indexId * this->topk],
                            static_cast<int32_t>(
                                    IVFPQ_CODE_BLOCK_SIZE *
                                    (i * mergeBeginTopNumInLoop + indexId)),
                            this->topk);
                }
                AscendC::PipeBarrier<PIPE_V>();
                // 首轮、尾轮实际的内轴长度不一致
                if (i != mergeBeginBlockLoopTime) {
                    TopKInfo topKInfo;
                    topKInfo.outter = 1;
                    topKInfo.inner = topk * mergeBeginTopNumInLoop;
                    topKInfo.n = topk * mergeBeginTopNumInLoop;
                    AscendC::TopK<
                            float,
                            true,
                            false,
                            false,
                            AscendC::TopKMode::TOPK_NORMAL>(
                            top_k_merge_begin_dst_value_buf_local[i * topk],
                            top_k_merge_begin_dst_index_buf_local[i * topk],
                            top_k_merge_src_value_deque,
                            top_k_merge_src_index_deque,
                            src_local_finish,
                            top_k_merge_begin_temp_buf_local,
                            topk,
                            this->topkTilingDataMergeBegin,
                            topKInfo,
                            this->isLargest);
                } else {
                    TopKInfo topKInfo;
                    topKInfo.outter = 1;
                    topKInfo.inner = topk * mergeBeginTailTopNumInLoop;
                    topKInfo.n = topk * mergeBeginTailTopNumInLoop;
                    AscendC::TopK<
                            float,
                            true,
                            false,
                            false,
                            AscendC::TopKMode::TOPK_NORMAL>(
                            top_k_merge_begin_dst_value_buf_local[i * topk],
                            top_k_merge_begin_dst_index_buf_local[i * topk],
                            top_k_merge_src_value_deque,
                            top_k_merge_src_index_deque,
                            src_local_finish,
                            top_k_merge_begin_temp_buf_local,
                            topk,
                            this->topkTilingDataMergeBeginTail,
                            topKInfo,
                            this->isLargest);
                }
                AscendC::PipeBarrier<PIPE_V>();
                top_k_merge_src_value_que.FreeTensor(
                        top_k_merge_src_value_deque);
                top_k_merge_src_index_que.FreeTensor(
                        top_k_merge_src_index_deque);
            } else {
                // 赋值即可
                AscendC::Duplicate<float>(
                        top_k_merge_begin_dst_value_buf_local[i * topk],
                        this->distResultInitValue,
                        topk);
                AscendC::Duplicate<int32_t>(
                        top_k_merge_begin_dst_index_buf_local[i * topk],
                        0,
                        topk);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        // 进行最终归并
        // 内轴长度为 topk*（首轮+尾轮的个数）
        TopKInfo topKInfo;
        topKInfo.outter = 1;
        topKInfo.inner =
                topk * (mergeBeginBlockLoopTime + mergeBeginTailBlockLoopTime);
        topKInfo.n =
                topk * (mergeBeginBlockLoopTime + mergeBeginTailBlockLoopTime);

        AscendC::
                TopK<float, true, false, false, AscendC::TopKMode::TOPK_NORMAL>(
                        top_k_merge_end_dst_value_buf_local,
                        top_k_merge_end_dst_index_buf_local,
                        top_k_merge_begin_dst_value_buf_local,
                        top_k_merge_begin_dst_index_buf_local,
                        src_local_finish,
                        top_k_merge_end_temp_buf_local,
                        topk,
                        this->topkTilingDataMergeEnd,
                        topKInfo,
                        this->isLargest);
        AscendC::PipeBarrier<PIPE_ALL>();

        // 获取最终归并索引的物理地址
        __ubuf__ int32_t* top_k_merge_end_dst_index_buf_local_addr =
                (__ubuf__ int32_t*)
                        top_k_merge_end_dst_index_buf_local.GetPhyAddr();
        // 进行gather操作，并对GM的label赋值
        SearchGatherV1(
                top_k_merge_end_dst_index_buf_local_addr,
                labelOffsetGmAddr,
                labelBaseGmAddr,
                topkLabelFinalGmAddr,
                topk);
        AscendC::PipeBarrier<PIPE_V>();
        // 最终归并结果拷贝到GM
        AscendC::DataCopy(
                topkValueFinalGm[batchIndex * topk],
                top_k_merge_end_dst_value_buf_local,
                topk);
    }
    AscendC::SyncAll();

    if (blockIdx == 0) {
        // 初始化同步信号
        AscendC::InitGlobalMemory(
                flagGm, static_cast<uint64_t>(IVFPQ_FLAG_ALIGN), (uint16_t)1);
    }
}

} // namespace IndexOps
#endif // FAISS_DIST_IVFPQ_L2_TOPK_H
