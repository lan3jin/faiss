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

#include <cstdint>
#include <limits>
#include "faiss_dist_ivf_rabitq_fp32_l2_tiling_data.h"

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;

namespace kernels {
constexpr float IVFRABITQ_MAX_FLOAT = std::numeric_limits<float>::max();
constexpr float IVFRABITQ_MIN_FLOAT = std::numeric_limits<float>::lowest();
constexpr int32_t METRIC_L2 = 0;
constexpr int32_t METRIC_INNER_PRODUCT = 1;
constexpr int64_t RABITQ_ID_FILTER_RANGE = 1;
constexpr int64_t RABITQ_ID_FILTER_SORTED_PREFIX = 4;
constexpr int64_t RABITQ_ID_FILTER_BITMAP = 3;
constexpr int64_t RABITQ_SORTED_PREFIX_MAGIC = 0x5242515052465831;
constexpr int32_t RABITQ_PAYLOAD_MAGIC_IDX = 0;
constexpr int32_t RABITQ_PAYLOAD_SORTED_COUNT_IDX = 1;
constexpr int32_t RABITQ_PAYLOAD_SORTED_OFFSET_IDX = 2;
constexpr int32_t RABITQ_PAYLOAD_PREFIX_SHIFT_IDX = 4;
constexpr int32_t RABITQ_PAYLOAD_PREFIX_BUCKET_COUNT_IDX = 5;
constexpr int32_t RABITQ_PAYLOAD_PREFIX_OFFSET_IDX = 6;

template <typename T>
class FaissDistIvfRabitqFp32L2 {
   public:
    TPipe* pipe_;
    FaissDistIvfRabitqFp32L2TilingData tiling_;

   public:
    __aicore__ inline FaissDistIvfRabitqFp32L2(TPipe* pipe_in) {
        pipe_ = pipe_in;
    };
    __aicore__ inline void Init(
            GM_ADDR queryl2,
            GM_ADDR querylut,
            GM_ADDR centroidslut,
            GM_ADDR queryid,
            GM_ADDR centroidsid,
            GM_ADDR centroidsl2,
            GM_ADDR base,
            GM_ADDR offset,
            GM_ADDR actual_size,
            GM_ADDR indexl2,
            GM_ADDR indexl1,
            GM_ADDR indexl2offset,
            GM_ADDR indexl1offset,
            GM_ADDR ids,
            GM_ADDR filter_attrs,
            GM_ADDR result,
            GM_ADDR min_result,
            GM_ADDR flag,
            GM_ADDR topk_ids,
            GM_ADDR usrWorkspace,
            const FaissDistIvfRabitqFp32L2TilingData* tiling_data) {
        this->blockIdx = get_block_idx();
        tiling_ = *tiling_data;
        this->dimLength = tiling_.dimLength;
        this->codeBlockLength = tiling_.codeBlockLength;
        this->lutDimLength = tiling_.lutDimLength;
        this->lutLength = tiling_.lutLength;
        this->lutTileNum = tiling_.lutTileNum;
        this->lutTileLength = tiling_.lutTileLength;
        this->lastLutTileLength = tiling_.lastLutTileLength;
        this->nJobs = tiling_.nJobs > 0 ? tiling_.nJobs : 1;
        this->metric = tiling_.metricType;
        this->topk = tiling_.topk;
        this->topkStride = 0;
        if (this->topk > 0) {
            this->topkStride = this->RoundUp(this->topk, 8);
        }
        if (this->metric == METRIC_L2) {
            this->reduceCmpInitValue = IVFRABITQ_MAX_FLOAT;
        } else {
            this->reduceCmpInitValue = IVFRABITQ_MIN_FLOAT;
        }
        this->maskNum = this->dimLength / this->mask;
        this->multiplier =
                static_cast<T>(2) / sqrt(static_cast<T>(this->dimLength));
        this->codeTileLength = tiling_.codeTileLength;
        this->distTileLength = tiling_.distTileLength;
        this->queryLutResident = tiling_.queryLutResident;
        this->burstMaskNum =
                (this->codeBlockLength + this->mask - 1) / this->mask;
        this->blockWorkspaceBytes =
                this->burstMaskNum * static_cast<int32_t>(sizeof(uint64_t));

        queryl2_addr_ = queryl2;
        querylut_addr_ = querylut;
        centroidslut_addr_ = centroidslut;
        queryid_addr_ = queryid;
        centroidsid_addr_ = centroidsid;
        centroidsl2_addr_ = centroidsl2;
        base_addr_ = base;
        offset_addr_ = offset;
        actual_size_addr_ = actual_size;
        indexl2_addr_ = indexl2;
        indexl1_addr_ = indexl1;
        indexl2offset_addr_ = indexl2offset;
        indexl1offset_addr_ = indexl1offset;
        ids_addr_ = ids;
        filter_attrs_addr_ = filter_attrs;
        result_addr_ = result;
        min_result_addr_ = min_result;
        flag_addr_ = flag;
        topk_ids_addr_ = topk_ids;
        usr_workspace_addr_ = usrWorkspace;

        burst_mask_gm_.SetGlobalBuffer(
                (__gm__ uint64_t*)(usrWorkspace +
                                   static_cast<uint64_t>(this->blockIdx) *
                                           static_cast<uint64_t>(
                                                   this->blockWorkspaceBytes)));
    }

    __aicore__ inline void BindJob(int32_t job) {
        queryid_gm_.SetGlobalBuffer((__gm__ uint32_t*)queryid_addr_);
        uint32_t cur_queryid = queryid_gm_.GetValue(job);
        queryl2_gm_.SetGlobalBuffer((__gm__ T*)queryl2_addr_);
        cur_queryl2 = queryl2_gm_.GetValue(cur_queryid);
        cur_queryl2 = cur_queryl2 * (-1);
        querylut_gm_.SetGlobalBuffer(
                (__gm__ T*)querylut_addr_ +
                        this->lutLength * this->lutDimLength * cur_queryid,
                this->lutLength * this->lutDimLength);

        centroidsid_gm_.SetGlobalBuffer((__gm__ uint32_t*)centroidsid_addr_);
        uint32_t cur_centroidsid = centroidsid_gm_.GetValue(job);
        centroidsl2_gm_.SetGlobalBuffer((__gm__ T*)centroidsl2_addr_);
        cur_centroidsl2 = centroidsl2_gm_.GetValue(job);
        cur_centroidslut_gm_.SetGlobalBuffer(
                (__gm__ T*)centroidslut_addr_ +
                        this->lutLength * this->lutDimLength * cur_centroidsid,
                this->lutLength * this->lutDimLength);

        offset_gm_.SetGlobalBuffer((__gm__ uint64_t*)offset_addr_);
        actual_size_gm_.SetGlobalBuffer((__gm__ uint32_t*)actual_size_addr_);
        uint64_t code_offset = offset_gm_.GetValue(job);
        this->actualSizeVal = actual_size_gm_.GetValue(job);
        code_gm_.SetGlobalBuffer((__gm__ uint8_t*)(base_addr_ + code_offset));

        indexl1_offset_gm_.SetGlobalBuffer(
                (__gm__ uint64_t*)indexl1offset_addr_);
        indexl2_offset_gm_.SetGlobalBuffer(
                (__gm__ uint64_t*)indexl2offset_addr_);
        uint64_t l1Offset = indexl1_offset_gm_.GetValue(job);
        uint64_t l2Offset = indexl2_offset_gm_.GetValue(job);
        indexl1_gm_.SetGlobalBuffer((__gm__ T*)(indexl1_addr_ + l1Offset));
        indexl2_gm_.SetGlobalBuffer((__gm__ T*)(indexl2_addr_ + l2Offset));

        ids_ptr_gm_.SetGlobalBuffer((__gm__ int64_t*)ids_addr_);
        uint64_t idsAddr = static_cast<uint64_t>(ids_ptr_gm_.GetValue(job));
        ids_gm_.SetGlobalBuffer((__gm__ int64_t*)idsAddr);
        filter_attrs_gm_.SetGlobalBuffer((__gm__ int64_t*)filter_attrs_addr_);
        this->filterMode = filter_attrs_gm_.GetValue(0);
        this->filterAux0 = filter_attrs_gm_.GetValue(2);
        this->filterAux1 = filter_attrs_gm_.GetValue(3);
        this->filterNegate = filter_attrs_gm_.GetValue(4);
        uint64_t bitmapAddr =
                static_cast<uint64_t>(filter_attrs_gm_.GetValue(1));
        this->enableBitmapFilter =
                (this->filterMode == RABITQ_ID_FILTER_BITMAP &&
                 bitmapAddr != 0);
        this->enableRangeFilter = (this->filterMode == RABITQ_ID_FILTER_RANGE);
        this->enablePrefixFilter =
                (this->filterMode == RABITQ_ID_FILTER_SORTED_PREFIX &&
                 bitmapAddr != 0);
        if (this->enableBitmapFilter) {
            bitmap_gm_.SetGlobalBuffer((__gm__ uint8_t*)bitmapAddr);
        }
        if (this->enablePrefixFilter) {
            prefix_payload_gm_.SetGlobalBuffer((__gm__ int64_t*)bitmapAddr);
            if (prefix_payload_gm_.GetValue(RABITQ_PAYLOAD_MAGIC_IDX) ==
                RABITQ_SORTED_PREFIX_MAGIC) {
                this->prefixSortedCount = prefix_payload_gm_.GetValue(
                        RABITQ_PAYLOAD_SORTED_COUNT_IDX);
                this->prefixShift = prefix_payload_gm_.GetValue(
                        RABITQ_PAYLOAD_PREFIX_SHIFT_IDX);
                this->prefixBucketCount = prefix_payload_gm_.GetValue(
                        RABITQ_PAYLOAD_PREFIX_BUCKET_COUNT_IDX);
                uint64_t sortedOffset =
                        static_cast<uint64_t>(prefix_payload_gm_.GetValue(
                                RABITQ_PAYLOAD_SORTED_OFFSET_IDX));
                uint64_t prefixOffset =
                        static_cast<uint64_t>(prefix_payload_gm_.GetValue(
                                RABITQ_PAYLOAD_PREFIX_OFFSET_IDX));
                prefix_sorted_gm_.SetGlobalBuffer(
                        (__gm__ int64_t*)(bitmapAddr + sortedOffset));
                prefix_offsets_gm_.SetGlobalBuffer(
                        (__gm__ uint32_t*)(bitmapAddr + prefixOffset));
            } else {
                this->prefixSortedCount = 0;
                this->prefixBucketCount = 0;
            }
        }
        this->filterIdsMissing = IsPrefilterEnabled() && idsAddr == 0;

        if (this->topk > 0) {
            result_gm_.SetGlobalBuffer(
                    (__gm__ T*)result_addr_ + job * this->topk);
            topk_ids_gm_.SetGlobalBuffer(
                    (__gm__ int64_t*)topk_ids_addr_ + job * this->topk);
        } else {
            result_gm_.SetGlobalBuffer(
                    (__gm__ T*)result_addr_ + job * this->codeBlockLength);
        }
        min_res_gm_.SetGlobalBuffer(
                (__gm__ T*)min_result_addr_ +
                (this->codeBlockLength + this->mask - 1) / this->mask * 2 *
                        job);
        flag_gm_.SetGlobalBuffer((__gm__ uint16_t*)flag_addr_ + job * 32);

        this->sumQuery = 0.0;
        this->codeTileNum = (actualSizeVal + this->codeTileLength - 1) /
                this->codeTileLength;
        this->lastCodeTileLength = actualSizeVal % this->codeTileLength;
        if (this->lastCodeTileLength == 0) {
            this->lastCodeTileLength = this->codeTileLength;
        }
        this->distTileNum = (actualSizeVal + this->distTileLength - 1) /
                this->distTileLength;
        this->lastDistTileLength = actualSizeVal % this->distTileLength;
        if (this->lastDistTileLength == 0) {
            this->lastDistTileLength = this->distTileLength;
        }
    }

    __aicore__ inline void InitFirstPhaseBuffers() {
        if (this->topk > 0) {
            pipe_->InitBuffer(
                    heap_dist_buf_,
                    RoundUp(this->topkStride * sizeof(T), 32) + 256);
            pipe_->InitBuffer(
                    heap_id_buf_,
                    RoundUp(this->topkStride *
                                    static_cast<int32_t>(sizeof(int64_t)),
                            32) +
                            256);
        }
        const int32_t lutRows = (this->queryLutResident != 0)
                ? this->lutLength
                : this->lutTileLength;
        pipe_->InitBuffer(
                in_querylut_que,
                1,
                RoundUp(lutRows * this->lutDimLength * sizeof(T), 64));
        pipe_->InitBuffer(
                codes_in_que,
                1,
                RoundUp(this->dimLength / 8 * this->codeTileLength, 64));
        pipe_->InitBuffer(
                codes_half_que,
                1,
                RoundUp(this->dimLength / 8 * this->codeTileLength *
                                sizeof(half),
                        64));
        pipe_->InitBuffer(
                codes_int32_que,
                1,
                RoundUp(this->dimLength / 8 * this->codeTileLength *
                                sizeof(int32_t),
                        64));
        pipe_->InitBuffer(
                idx_calc_que,
                1,
                RoundUp(this->dimLength / 8 * sizeof(int32_t), 64));
        pipe_->InitBuffer(
                select_out_que,
                1,
                RoundUp(this->dimLength / 8 * this->codeTileLength * sizeof(T),
                        64));
        pipe_->InitBuffer(
                ip_out_que, 1, RoundUp(this->codeTileLength * sizeof(T), 64));
        pipe_->InitBuffer(
                burst_mask_buf_,
                RoundUp(this->burstMaskNum * sizeof(uint64_t), 32));
        pipe_->InitBuffer(
                in_indexl1_que,
                1,
                RoundUp(this->codeTileLength * sizeof(T), 64));
        pipe_->InitBuffer(
                in_indexl2_que,
                1,
                RoundUp(this->codeTileLength * sizeof(T), 64));
        pipe_->InitBuffer(
                dist_result_que,
                1,
                RoundUp(this->codeTileLength * sizeof(T), 32));
        pipe_->InitBuffer(
                min_result_que,
                1,
                RoundUp(this->codeTileLength * 2 * sizeof(T), 32));
        pipe_->InitBuffer(
                bitmap_valid_buf_,
                RoundUp(this->codeTileLength * sizeof(uint8_t), 32));
    }

    __aicore__ inline int32_t RoundUp(int32_t length, int32_t align) {
        return (length + align - 1) / align * align;
    }

    __aicore__ inline void SecondInit() {
        pipe_->Reset();
        pipe_->InitBuffer(
                in_mat_res_que,
                1,
                RoundUp(this->distTileLength * sizeof(T), 64));
        pipe_->InitBuffer(
                in_indexl1_que,
                1,
                RoundUp(this->distTileLength * sizeof(T), 64));
        pipe_->InitBuffer(
                in_indexl2_que,
                1,
                RoundUp(this->distTileLength * sizeof(T), 64));
        pipe_->InitBuffer(
                dist_result_que,
                1,
                RoundUp(this->distTileLength * sizeof(T), 32));
        pipe_->InitBuffer(
                min_result_que,
                1,
                RoundUp(this->distTileLength * this->mask * sizeof(T), 32));
        pipe_->InitBuffer(
                bitmap_valid_buf_,
                RoundUp(this->distTileLength * sizeof(uint8_t), 32));
    }

    __aicore__ inline void Process() {
        const int32_t aivNum = get_block_num();
        pipe_->Reset();
        InitFirstPhaseBuffers();
        for (int32_t job = this->blockIdx; job < this->nJobs; job += aivNum) {
            BindJob(job);
            if (this->topk > 0) {
                HeapInit();
            }
            if (this->codeTileNum > 0) {
                if (this->queryLutResident != 0) {
                    QuerySubtractCentroid();
                    PipeBarrier<PIPE_ALL>();
                    LookUpTableAndSum();
                } else {
                    LookUpTableAndSumStreamed();
                }
            }
            PipeBarrier<PIPE_ALL>();
            if (this->topk > 0) {
                HeapCopyOut();
            } else {
                AscendC::InitGlobalMemory(
                        flag_gm_, static_cast<uint64_t>(32), (uint16_t)1);
            }
        }
    }

   private:
    __aicore__ inline void QuerySubtractCentroid() {
        CopyInForQueryLUT();
        LocalTensor<T> querylutLocal = in_querylut_que.DeQue<T>();
        for (int32_t i = 0; i < this->lutTileNum; i++) {
            int32_t computeLutLength = (i == this->lutTileNum - 1)
                    ? this->lastLutTileLength
                    : this->lutTileLength;
            CopyInForCentroidsLUT(i, computeLutLength);
            LocalTensor<T> centroidslutLocal = select_out_que.DeQue<T>();
            Sub(querylutLocal[i * this->lutDimLength * this->lutTileLength],
                querylutLocal[i * this->lutDimLength * this->lutTileLength],
                centroidslutLocal,
                computeLutLength * this->lutDimLength);
            select_out_que.FreeTensor(centroidslutLocal);
        }
        PipeBarrier<PIPE_ALL>();
        for (int i = 0; i < this->lutLength; i++) {
            this->sumQuery += querylutLocal.GetValue(
                    i * this->lutDimLength + this->lutDimLength - 1);
        }
        this->sumQuery = this->sumQuery /
                sqrt(static_cast<T>(this->dimLength)) * (T)(-1);
        PipeBarrier<PIPE_ALL>();
        in_querylut_que.EnQue(querylutLocal);
    }

    __aicore__ inline void CopyInForQueryLUT() {
        LocalTensor<T> querylutLocal = in_querylut_que.AllocTensor<T>();
        DataCopy(
                querylutLocal,
                querylut_gm_,
                this->lutLength * this->lutDimLength);
        in_querylut_que.EnQue(querylutLocal);
    }

    __aicore__ inline void CopyInForCentroidsLUT(
            int32_t progress,
            int32_t copyLength) {
        LocalTensor<T> centroidslutLocal = select_out_que.AllocTensor<T>();
        DataCopy(
                centroidslutLocal,
                cur_centroidslut_gm_
                        [progress * this->lutDimLength * this->lutTileLength],
                copyLength * this->lutDimLength);
        select_out_que.EnQue(centroidslutLocal);
    }

    __aicore__ inline void LookUpTableAndSum() {
        BuildAllBurstMasks();
        LocalTensor<T> querylutLocal = in_querylut_que.DeQue<T>();
        LocalTensor<int32_t> idxLocal = idx_calc_que.AllocTensor<int32_t>();
        CreateVecIndex(idxLocal, 0, this->dimLength / 8);
        PipeBarrier<PIPE_V>();
        ShiftLeft(idxLocal, idxLocal, 8, this->dimLength / 8);
        PipeBarrier<PIPE_ALL>();
        for (int32_t i = 0; i < this->codeTileNum; i++) {
            int32_t copyLength = this->codeTileLength;
            if (i == this->codeTileNum - 1) {
                copyLength = this->lastCodeTileLength;
            }
            if (!HasStoredMaskAny(i * this->codeTileLength, copyLength)) {
                LocalTensor<T> ipSkip = ip_out_que.AllocTensor<T>();
                Duplicate(ipSkip, static_cast<T>(0), copyLength);
                FuseDistFromIp(i, copyLength, ipSkip);
                ip_out_que.FreeTensor(ipSkip);
                continue;
            }
            CopyInForCode(i, copyLength);
            SelectAndReduceSum(i, copyLength, querylutLocal, idxLocal);
        }
        PipeBarrier<PIPE_ALL>();
        in_querylut_que.FreeTensor(querylutLocal);
        idx_calc_que.FreeTensor(idxLocal);
    }

    __aicore__ inline void LookUpTableAndSumStreamed() {
        BuildAllBurstMasks();
        this->sumQuery = 0.0;
        for (int32_t tile = 0; tile < this->lutTileNum; tile++) {
            int32_t computeLutLength = (tile == this->lutTileNum - 1)
                    ? this->lastLutTileLength
                    : this->lutTileLength;
            LocalTensor<T> querylutLocal = in_querylut_que.AllocTensor<T>();
            DataCopy(
                    querylutLocal,
                    querylut_gm_
                            [tile * this->lutTileLength * this->lutDimLength],
                    computeLutLength * this->lutDimLength);
            in_querylut_que.EnQue(querylutLocal);
            querylutLocal = in_querylut_que.DeQue<T>();
            CopyInForCentroidsLUT(tile, computeLutLength);
            LocalTensor<T> centroidslutLocal = select_out_que.DeQue<T>();
            Sub(querylutLocal,
                querylutLocal,
                centroidslutLocal,
                computeLutLength * this->lutDimLength);
            select_out_que.FreeTensor(centroidslutLocal);
            PipeBarrier<PIPE_ALL>();
            for (int32_t i = 0; i < computeLutLength; i++) {
                this->sumQuery += querylutLocal.GetValue(
                        i * this->lutDimLength + this->lutDimLength - 1);
            }
            in_querylut_que.FreeTensor(querylutLocal);
        }
        this->sumQuery = this->sumQuery /
                sqrt(static_cast<T>(this->dimLength)) * (T)(-1);

        LocalTensor<int32_t> idxLocal = idx_calc_que.AllocTensor<int32_t>();
        for (int32_t i = 0; i < this->codeTileNum; i++) {
            int32_t copyLength = this->codeTileLength;
            if (i == this->codeTileNum - 1) {
                copyLength = this->lastCodeTileLength;
            }
            if (!HasStoredMaskAny(i * this->codeTileLength, copyLength)) {
                LocalTensor<T> ipResultLocal = ip_out_que.AllocTensor<T>();
                Duplicate(ipResultLocal, static_cast<T>(0), copyLength);
                FuseDistFromIp(i, copyLength, ipResultLocal);
                ip_out_que.FreeTensor(ipResultLocal);
                continue;
            }
            LocalTensor<T> ipResultLocal = ip_out_que.AllocTensor<T>();
            Duplicate(ipResultLocal, static_cast<T>(0), copyLength);
            PipeBarrier<PIPE_V>();
            for (int32_t tile = 0; tile < this->lutTileNum; tile++) {
                int32_t computeLutLength = (tile == this->lutTileNum - 1)
                        ? this->lastLutTileLength
                        : this->lutTileLength;
                LocalTensor<T> querylutLocal = in_querylut_que.AllocTensor<T>();
                DataCopy(
                        querylutLocal,
                        querylut_gm_
                                [tile * this->lutTileLength *
                                 this->lutDimLength],
                        computeLutLength * this->lutDimLength);
                in_querylut_que.EnQue(querylutLocal);
                querylutLocal = in_querylut_que.DeQue<T>();
                CopyInForCentroidsLUT(tile, computeLutLength);
                LocalTensor<T> centroidslutLocal = select_out_que.DeQue<T>();
                Sub(querylutLocal,
                    querylutLocal,
                    centroidslutLocal,
                    computeLutLength * this->lutDimLength);
                select_out_que.FreeTensor(centroidslutLocal);
                PipeBarrier<PIPE_V>();
                CreateVecIndex(idxLocal, 0, computeLutLength);
                PipeBarrier<PIPE_V>();
                ShiftLeft(idxLocal, idxLocal, 8, computeLutLength);
                PipeBarrier<PIPE_ALL>();
                SelectAndReduceSumAddTile(
                        i,
                        copyLength,
                        tile,
                        computeLutLength,
                        querylutLocal,
                        idxLocal,
                        ipResultLocal);
                in_querylut_que.FreeTensor(querylutLocal);
            }
            FuseDistFromIp(i, copyLength, ipResultLocal);
            ip_out_que.FreeTensor(ipResultLocal);
        }
        idx_calc_que.FreeTensor(idxLocal);
    }

    __aicore__ inline void SelectAndReduceSumAddTile(
            int32_t progress,
            int32_t copyLength,
            int32_t lutTile,
            int32_t computeLutLength,
            LocalTensor<T> vecsLocal,
            LocalTensor<int32_t> idxLocal,
            LocalTensor<T> ipAccLocal) {
        CopyInForCode(progress, copyLength);
        LocalTensor<uint8_t> codesLocal = codes_in_que.DeQue<uint8_t>();
        LocalTensor<half> codesHalfLocal = codes_half_que.AllocTensor<half>();
        LocalTensor<int32_t> codesInt32Local =
                codes_int32_que.AllocTensor<int32_t>();
        LocalTensor<T> selResultLocal = select_out_que.AllocTensor<T>();
        LocalTensor<T> ipTileLocal = dist_result_que.AllocTensor<T>();

        const int32_t rowBytes = this->dimLength / 8;
        const int32_t tileStart = lutTile * this->lutTileLength;
        uint32_t codeSize = static_cast<uint32_t>(rowBytes * copyLength);
        Cast(codesHalfLocal, codesLocal, RoundMode::CAST_NONE, codeSize);
        PipeBarrier<PIPE_V>();
        Cast(codesInt32Local, codesHalfLocal, RoundMode::CAST_ROUND, codeSize);
        PipeBarrier<PIPE_V>();
        uint32_t addNum = static_cast<uint32_t>(computeLutLength);
        int32_t addTileNum = (static_cast<int32_t>(addNum) + 63) / 64;
        uint8_t repeatStride = static_cast<uint8_t>(rowBytes / 8);
        for (int32_t k = 0; k < addTileNum; k++) {
            uint64_t maskLen = 64;
            if (k == addTileNum - 1) {
                maskLen = addNum % 64;
                if (maskLen == 0) {
                    maskLen = 64;
                }
            }
            for (int32_t i = 0; i < copyLength; i += 255) {
                int32_t len = copyLength - i;
                if (len > 255)
                    len = 255;
                Add(codesInt32Local[i * rowBytes + tileStart + k * 64],
                    idxLocal[k * 64],
                    codesInt32Local[i * rowBytes + tileStart + k * 64],
                    maskLen,
                    len,
                    {1, 1, 1, repeatStride, 0, repeatStride});
            }
        }
        PipeBarrier<PIPE_V>();
        for (int32_t v = 0; v < copyLength; ++v) {
            ShiftLeft(
                    codesInt32Local[v * rowBytes + tileStart],
                    codesInt32Local[v * rowBytes + tileStart],
                    2,
                    computeLutLength);
        }
        PipeBarrier<PIPE_V>();
        for (int32_t v = 0; v < copyLength; ++v) {
            Gather(selResultLocal[v * computeLutLength],
                   vecsLocal,
                   codesInt32Local[v * rowBytes + tileStart]
                           .ReinterpretCast<uint32_t>(),
                   (uint32_t)0,
                   computeLutLength);
        }
        PipeBarrier<PIPE_V>();
        uint8_t reduceStride = static_cast<uint8_t>((computeLutLength + 7) / 8);
        if (reduceStride < 1) {
            reduceStride = 1;
        }
        for (int32_t i = 0; i < copyLength; i += 255) {
            int32_t len = copyLength - i;
            if (len > 255)
                len = 255;
            WholeReduceSum<T>(
                    ipTileLocal[i],
                    selResultLocal[computeLutLength * i],
                    computeLutLength,
                    len,
                    1,
                    1,
                    reduceStride);
        }
        PipeBarrier<PIPE_V>();
        Add(ipAccLocal, ipAccLocal, ipTileLocal, copyLength);
        PipeBarrier<PIPE_V>();
        dist_result_que.FreeTensor(ipTileLocal);
        select_out_que.FreeTensor(selResultLocal);
        codes_int32_que.FreeTensor(codesInt32Local);
        codes_in_que.FreeTensor(codesLocal);
        codes_half_que.FreeTensor(codesHalfLocal);
    }

    __aicore__ inline void CopyInForCode(int32_t progress, int32_t copyLength) {
        LocalTensor<uint8_t> codesLocal = codes_in_que.AllocTensor<uint8_t>();

        uint8_t paddingBytes = RoundUp(this->dimLength / 8 * copyLength, 32) -
                this->dimLength / 8 * copyLength;
        DataCopyPadExtParams<uint8_t> padParams{true, 0, paddingBytes, 0};
        DataCopyExtParams copyParams1{
                1,
                (uint32_t)(this->dimLength / 8 * copyLength * sizeof(uint8_t)),
                0,
                0,
                0};
        DataCopyPad(
                codesLocal,
                code_gm_[this->dimLength / 8 * progress * this->codeTileLength],
                copyParams1,
                padParams);
        codes_in_que.EnQue(codesLocal);
    }

    __aicore__ inline void SelectAndReduceSum(
            int32_t progress,
            int32_t copyLength,
            LocalTensor<T> vecsLocal,
            LocalTensor<int32_t> idxLocal) {
        LocalTensor<uint8_t> codesLocal = codes_in_que.DeQue<uint8_t>();
        LocalTensor<half> codesHalfLocal = codes_half_que.AllocTensor<half>();
        LocalTensor<int32_t> codesInt32Local =
                codes_int32_que.AllocTensor<int32_t>();

        LocalTensor<T> selResultLocal = select_out_que.AllocTensor<T>();
        LocalTensor<T> ipResultLocal = ip_out_que.AllocTensor<T>();

        uint32_t codeSize = this->dimLength / 8 * copyLength;
        Cast(codesHalfLocal, codesLocal, RoundMode::CAST_NONE, codeSize);
        PipeBarrier<PIPE_V>();
        Cast(codesInt32Local, codesHalfLocal, RoundMode::CAST_ROUND, codeSize);
        PipeBarrier<PIPE_V>();
        uint32_t addNum = this->dimLength / 8;
        int32_t addTileNum = (addNum + 63) / 64;
        uint8_t repeatStride = addNum / 8;
        for (int32_t k = 0; k < addTileNum; k++) {
            uint64_t maskLen = 64;
            if (k == addTileNum - 1) {
                maskLen = addNum % 64;
                if (maskLen == 0) {
                    maskLen = 64;
                }
            }
            for (int32_t i = 0; i < copyLength; i += 255) {
                int32_t len = copyLength - i;
                if (len > 255)
                    len = 255;
                Add(codesInt32Local[i * this->dimLength / 8 + k * 64],
                    idxLocal[k * 64],
                    codesInt32Local[i * this->dimLength / 8 + k * 64],
                    maskLen,
                    len,
                    {1, 1, 1, repeatStride, 0, repeatStride});
            }
        }
        PipeBarrier<PIPE_V>();
        ShiftLeft(codesInt32Local, codesInt32Local, 2, codeSize);
        PipeBarrier<PIPE_V>();
        Gather(selResultLocal,
               vecsLocal,
               codesInt32Local.ReinterpretCast<uint32_t>(),
               (uint32_t)0,
               codeSize);
        PipeBarrier<PIPE_V>();

        codes_int32_que.FreeTensor(codesInt32Local);
        if (this->dimLength / 8 > 64) {
            LocalTensor<uint8_t> tmpLocal =
                    codes_int32_que.AllocTensor<uint8_t>();
            uint32_t shape[] = {
                    static_cast<uint32_t>(this->codeTileLength),
                    static_cast<uint32_t>(this->dimLength / 8)};
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(
                    ipResultLocal, selResultLocal, tmpLocal, shape, true);
            PipeBarrier<PIPE_V>();
            codes_int32_que.FreeTensor(tmpLocal);
        } else {
            for (int32_t i = 0; i < copyLength; i += 255) {
                int32_t len = copyLength - i;
                if (len > 255)
                    len = 255;
                WholeReduceSum<T>(
                        ipResultLocal[i],
                        selResultLocal[this->dimLength / 8 * i],
                        this->dimLength / 8,
                        len,
                        1,
                        1,
                        repeatStride);
            }
            PipeBarrier<PIPE_V>();
        }

        PipeBarrier<PIPE_ALL>();
        FuseDistFromIp(progress, copyLength, ipResultLocal);
        ip_out_que.FreeTensor(ipResultLocal);
        select_out_que.FreeTensor(selResultLocal);
        codes_in_que.FreeTensor(codesLocal);
        codes_half_que.FreeTensor(codesHalfLocal);
    }

    __aicore__ inline void FuseDistFromIp(
            int32_t progress,
            int32_t copyLength,
            LocalTensor<T> ipResLocal) {
        LocalTensor<uint8_t> bitmapValidLocal =
                bitmap_valid_buf_.Get<uint8_t>();
        bool anySelected = LoadBurstMaskValidity(
                progress * this->codeTileLength, copyLength, bitmapValidLocal);
        LocalTensor<T> distResultLocal = dist_result_que.AllocTensor<T>();
        if (!anySelected) {
            Duplicate(distResultLocal, this->reduceCmpInitValue, copyLength);
            dist_result_que.EnQue(distResultLocal);
            distResultLocal = dist_result_que.DeQue<T>();
            if (this->topk <= 0) {
                DataCopyExtParams distCopy{
                        1, (uint32_t)(copyLength * sizeof(T)), 0, 0, 0};
                DataCopyPad(
                        result_gm_[progress * this->codeTileLength],
                        distResultLocal,
                        distCopy);
                WriteBurstExtremaFromLocal(
                        progress, copyLength, distResultLocal);
            }
            dist_result_que.FreeTensor(distResultLocal);
            return;
        }

        LocalTensor<T> indexL1Local = in_indexl1_que.AllocTensor<T>();
        LocalTensor<T> indexL2Local = in_indexl2_que.AllocTensor<T>();
        DataCopyExtParams copyParams{
                1, (uint32_t)(copyLength * sizeof(T)), 0, 0, 0};
        uint8_t paddingNum =
                (RoundUp(copyLength * sizeof(T), 32) - copyLength * sizeof(T)) /
                4;
        DataCopyPadExtParams<T> padParams{true, 0, paddingNum, 0};
        DataCopyPad(
                indexL1Local,
                indexl1_gm_[progress * this->codeTileLength],
                copyParams,
                padParams);
        DataCopyPad(
                indexL2Local,
                indexl2_gm_[progress * this->codeTileLength],
                copyParams,
                padParams);
        in_indexl1_que.EnQue(indexL1Local);
        in_indexl2_que.EnQue(indexL2Local);
        indexL1Local = in_indexl1_que.DeQue<T>();
        indexL2Local = in_indexl2_que.DeQue<T>();

        Muls(ipResLocal, ipResLocal, this->multiplier, copyLength);
        PipeBarrier<PIPE_V>();
        Adds(ipResLocal, ipResLocal, this->sumQuery, copyLength);
        PipeBarrier<PIPE_V>();
        Mul(ipResLocal, ipResLocal, indexL1Local, copyLength);
        PipeBarrier<PIPE_V>();
        Sub(distResultLocal, indexL2Local, ipResLocal, copyLength);
        PipeBarrier<PIPE_V>();
        Adds(distResultLocal, distResultLocal, cur_centroidsl2, copyLength);
        PipeBarrier<PIPE_V>();
        if (this->metric == METRIC_INNER_PRODUCT) {
            Adds(distResultLocal,
                 distResultLocal,
                 this->cur_queryl2,
                 copyLength);
            PipeBarrier<PIPE_V>();
            Muls(distResultLocal,
                 distResultLocal,
                 static_cast<float>(-0.5),
                 copyLength);
            PipeBarrier<PIPE_V>();
        }
        ApplyBitmapFilter(copyLength, distResultLocal, bitmapValidLocal);
        dist_result_que.EnQue(distResultLocal);
        distResultLocal = dist_result_que.DeQue<T>();
        if (this->topk > 0) {
            UpdateHeapFromDist(
                    progress, copyLength, distResultLocal, bitmapValidLocal);
        } else {
            DataCopyExtParams distCopy{
                    1, (uint32_t)(copyLength * sizeof(T)), 0, 0, 0};
            DataCopyPad(
                    result_gm_[progress * this->codeTileLength],
                    distResultLocal,
                    distCopy);
            WriteBurstExtremaFromLocal(progress, copyLength, distResultLocal);
        }
        dist_result_que.FreeTensor(distResultLocal);
        in_indexl1_que.FreeTensor(indexL1Local);
        in_indexl2_que.FreeTensor(indexL2Local);
    }

    __aicore__ inline bool DistBetterThan(T dist, T other) {
        if (this->metric == METRIC_L2) {
            return dist < other;
        }
        return dist > other;
    }

    __aicore__ inline void HeapInit() {
        LocalTensor<T> heapDist = heap_dist_buf_.Get<T>();
        LocalTensor<int64_t> heapId = heap_id_buf_.Get<int64_t>();
        for (int32_t i = 0; i < this->topkStride; ++i) {
            heapDist.SetValue(i, this->reduceCmpInitValue);
            heapId.SetValue(i, static_cast<int64_t>(-1));
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void HeapReplaceTop(
            LocalTensor<T> heapDist,
            LocalTensor<int64_t> heapId,
            T val,
            int64_t id) {
        const int32_t k = this->topk;
        int32_t i = 0;
        while (true) {
            int32_t i1 = 2 * i + 1;
            int32_t i2 = i1 + 1;
            if (i1 >= k) {
                break;
            }
            int32_t child = i1;
            if (i2 < k) {
                T v1 = heapDist.GetValue(i1);
                T v2 = heapDist.GetValue(i2);
                if (this->metric == METRIC_L2) {
                    if (v2 > v1) {
                        child = i2;
                    }
                } else if (v2 < v1) {
                    child = i2;
                }
            }
            T childVal = heapDist.GetValue(child);
            if (!DistBetterThan(val, childVal)) {
                break;
            }
            heapDist.SetValue(i, childVal);
            heapId.SetValue(i, heapId.GetValue(child));
            i = child;
        }
        heapDist.SetValue(i, val);
        heapId.SetValue(i, id);
    }

    __aicore__ inline void HeapTryInsert(
            LocalTensor<T> heapDist,
            LocalTensor<int64_t> heapId,
            T dist,
            int64_t id) {
        if (id < 0) {
            return;
        }
        T root = heapDist.GetValue(0);
        if (!DistBetterThan(dist, root)) {
            return;
        }
        HeapReplaceTop(heapDist, heapId, dist, id);
    }

    __aicore__ inline void UpdateHeapFromDist(
            int32_t progress,
            int32_t copyLength,
            LocalTensor<T> distLocal,
            LocalTensor<uint8_t> bitmapValidLocal) {
        LocalTensor<T> heapDist = heap_dist_buf_.Get<T>();
        LocalTensor<int64_t> heapId = heap_id_buf_.Get<int64_t>();
        const int32_t start = progress * this->codeTileLength;
        const int32_t nBurst = copyLength / this->mask;
        if (nBurst > 0) {
            LocalTensor<T> minLocal = min_result_que.AllocTensor<T>();
            for (int32_t i = 0; i < nBurst; i += 255) {
                int32_t len = nBurst - i;
                if (len > 255) {
                    len = 255;
                }
                if (this->metric == METRIC_L2) {
                    WholeReduceMin(
                            minLocal[i * 2],
                            distLocal[i * this->mask],
                            this->mask,
                            len,
                            1,
                            1,
                            8);
                } else {
                    WholeReduceMax(
                            minLocal[i * 2],
                            distLocal[i * this->mask],
                            this->mask,
                            len,
                            1,
                            1,
                            8);
                }
            }
            PipeBarrier<PIPE_ALL>();
            for (int32_t b = 0; b < nBurst; ++b) {
                T extremum = minLocal.GetValue(b * 2);
                T root = heapDist.GetValue(0);
                if (!DistBetterThan(extremum, root)) {
                    continue;
                }
                const int32_t base = start + b * this->mask;
                for (int32_t lane = 0; lane < this->mask; ++lane) {
                    if (IsPrefilterEnabled() &&
                        bitmapValidLocal.GetValue(b * this->mask + lane) == 0) {
                        continue;
                    }
                    HeapTryInsert(
                            heapDist,
                            heapId,
                            distLocal.GetValue(b * this->mask + lane),
                            static_cast<int64_t>(base + lane));
                }
            }
            min_result_que.FreeTensor(minLocal);
        }
        for (int32_t i = nBurst * this->mask; i < copyLength; ++i) {
            if (IsPrefilterEnabled() && bitmapValidLocal.GetValue(i) == 0) {
                continue;
            }
            HeapTryInsert(
                    heapDist,
                    heapId,
                    distLocal.GetValue(i),
                    static_cast<int64_t>(start + i));
        }
    }

    __aicore__ inline void HeapCopyOut() {
        LocalTensor<T> heapDist = heap_dist_buf_.Get<T>();
        LocalTensor<int64_t> heapId = heap_id_buf_.Get<int64_t>();
        PipeBarrier<PIPE_ALL>();
        // Scalar SetValue on these GM outputs does not land; copy the packed
        // topk (not the 8-wide local stride) with a pad copy.
        DataCopyExtParams distCopy{
                1, (uint32_t)(this->topk * sizeof(T)), 0, 0, 0};
        DataCopyPad(result_gm_, heapDist, distCopy);
        DataCopyExtParams idCopy{
                1, (uint32_t)(this->topk * sizeof(int64_t)), 0, 0, 0};
        DataCopyPad(topk_ids_gm_, heapId, idCopy);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void CopyOutForDistResFused(
            int32_t progress,
            int32_t copyLength) {
        LocalTensor<T> distResultLocal = dist_result_que.DeQue<T>();
        DataCopyExtParams copyParams{
                1, (uint32_t)(copyLength * sizeof(T)), 0, 0, 0};
        DataCopyPad(
                result_gm_[progress * this->codeTileLength],
                distResultLocal,
                copyParams);
        dist_result_que.FreeTensor(distResultLocal);
    }

    __aicore__ inline void WriteBurstExtremaFromLocal(
            int32_t progress,
            int32_t copyLength,
            LocalTensor<T> distLocal) {
        const int32_t start = progress * this->codeTileLength;
        const int32_t nBurst = copyLength / this->mask;
        if (nBurst <= 0) {
            return;
        }
        LocalTensor<T> minLocal = min_result_que.AllocTensor<T>();
        for (int32_t i = 0; i < nBurst; i += 255) {
            int32_t len = nBurst - i;
            if (len > 255)
                len = 255;
            if (this->metric == METRIC_L2) {
                WholeReduceMin(
                        minLocal[i * 2],
                        distLocal[i * this->mask],
                        this->mask,
                        len,
                        1,
                        1,
                        8);
            } else {
                WholeReduceMax(
                        minLocal[i * 2],
                        distLocal[i * this->mask],
                        this->mask,
                        len,
                        1,
                        1,
                        8);
            }
        }
        PipeBarrier<PIPE_V>();
        min_result_que.EnQue(minLocal);
        minLocal = min_result_que.DeQue<T>();
        DataCopyExtParams copyParams{
                1, (uint32_t)(nBurst * 2 * sizeof(T)), 0, 0, 0};
        DataCopyPad(
                min_res_gm_[(start / this->mask) * 2], minLocal, copyParams);
        min_result_que.FreeTensor(minLocal);
    }

    __aicore__ inline void DistCompute() {
        LocalTensor<T> minResultLocal = min_result_que.AllocTensor<T>();
        LocalTensor<uint8_t> bitmapValidLocal =
                bitmap_valid_buf_.Get<uint8_t>();
        Duplicate(
                minResultLocal,
                this->reduceCmpInitValue,
                this->distTileLength * this->mask);
        this->minNum = 0;
        for (int32_t i = 0; i < this->distTileNum; i++) {
            int32_t copyLength = (i == this->distTileNum - 1)
                    ? this->lastDistTileLength
                    : this->distTileLength;
            bool anySelected = LoadBurstMaskValidity(
                    i * this->distTileLength, copyLength, bitmapValidLocal);
            if (anySelected) {
                CopyInForMatResAndIndexL1(i, copyLength);
            }
            Compute(i,
                    copyLength,
                    minResultLocal,
                    anySelected,
                    bitmapValidLocal);
            CopyOutForDistRes(i, copyLength);
        }
        PipeBarrier<PIPE_ALL>();
        min_result_que.FreeTensor(minResultLocal);
    }

    __aicore__ inline void CopyInForMatResAndIndexL1(
            int32_t progress,
            int32_t copyLength) {
        LocalTensor<T> matResLocal = in_mat_res_que.AllocTensor<T>();
        LocalTensor<T> indexL1Local = in_indexl1_que.AllocTensor<T>();

        DataCopyExtParams copyParams{
                1, (uint32_t)(copyLength * sizeof(T)), 0, 0, 0};
        uint8_t paddingNum =
                (RoundUp(copyLength * sizeof(T), 32) - copyLength * sizeof(T)) /
                4;
        DataCopyPadExtParams<T> padParams{true, 0, paddingNum, 0};

        DataCopyPad(
                matResLocal,
                result_gm_[progress * this->distTileLength],
                copyParams,
                padParams);
        DataCopyPad(
                indexL1Local,
                indexl1_gm_[progress * this->distTileLength],
                copyParams,
                padParams);
        in_mat_res_que.EnQue(matResLocal);
        in_indexl1_que.EnQue(indexL1Local);
    }

    __aicore__ inline void CopyInForIndexL2(
            int32_t progress,
            int32_t copyLength) {
        LocalTensor<T> indexL2Local = in_indexl2_que.AllocTensor<T>();
        DataCopyExtParams copyParams{
                1, (uint32_t)(copyLength * sizeof(T)), 0, 0, 0};
        uint8_t paddingNum =
                (RoundUp(copyLength * sizeof(T), 32) - copyLength * sizeof(T)) /
                4;
        DataCopyPadExtParams<T> padParams{true, 0, paddingNum, 0};
        DataCopyPad(
                indexL2Local,
                indexl2_gm_[progress * this->distTileLength],
                copyParams,
                padParams);
        in_indexl2_que.EnQue(indexL2Local);
    }

    __aicore__ inline void Compute(
            int32_t progress,
            int32_t copyLength,
            LocalTensor<T> minResultLocal,
            bool anySelected,
            LocalTensor<uint8_t> bitmapValidLocal) {
        LocalTensor<T> distResultLocal = dist_result_que.AllocTensor<T>();
        if (!anySelected) {
            Duplicate(distResultLocal, this->reduceCmpInitValue, copyLength);
            ComputeMinResult(progress, minResultLocal);
            dist_result_que.EnQue(distResultLocal);
            return;
        }
        LocalTensor<T> ipResLocal = in_mat_res_que.DeQue<T>();
        LocalTensor<T> indexL1Local = in_indexl1_que.DeQue<T>();

        // dist l2: ||o - q||^2 = ||o - c||^2 + ||q - c||^2 - 2 <q - c, o - c>
        Muls(ipResLocal, ipResLocal, this->multiplier, copyLength);
        PipeBarrier<PIPE_V>();
        Adds(ipResLocal, ipResLocal, this->sumQuery, copyLength);
        PipeBarrier<PIPE_V>();
        Mul(ipResLocal, ipResLocal, indexL1Local, copyLength);
        CopyInForIndexL2(progress, copyLength);
        PipeBarrier<PIPE_V>();
        LocalTensor<T> indexL2Local = in_indexl2_que.DeQue<T>();
        Sub(distResultLocal, indexL2Local, ipResLocal, copyLength);
        PipeBarrier<PIPE_V>();
        Adds(distResultLocal, distResultLocal, cur_centroidsl2, copyLength);
        PipeBarrier<PIPE_V>();
        if (this->metric ==
            METRIC_INNER_PRODUCT) { // dist ip: - 2 <q, o> = ||o - q||^2 -
                                    // ||q||^2 - ||o||^2
            PipeBarrier<PIPE_V>();
            Adds(distResultLocal,
                 distResultLocal,
                 this->cur_queryl2,
                 copyLength);
            PipeBarrier<PIPE_V>();
            Muls(distResultLocal,
                 distResultLocal,
                 static_cast<float>(-0.5),
                 copyLength);
            PipeBarrier<PIPE_V>();
        }
        ApplyBitmapFilter(copyLength, distResultLocal, bitmapValidLocal);

        int copyNum = copyLength / this->mask;
        int lastCodesLength = copyLength % this->mask;
        for (int32_t i = 0; i < copyNum; i += 255) {
            int32_t num = copyNum - i;
            if (num > 255)
                num = 255;
            Copy(minResultLocal
                         [(progress % this->mask) * this->distTileLength +
                          i * this->mask],
                 distResultLocal[i * this->mask],
                 this->mask,
                 num,
                 {1, 1, 8, 8});
        }
        if (lastCodesLength != 0) {
            Copy(minResultLocal
                         [(progress % this->mask) * this->distTileLength +
                          (copyLength - lastCodesLength)],
                 distResultLocal[copyLength - lastCodesLength],
                 lastCodesLength,
                 1,
                 {1, 1, 8, 8});
        }

        ComputeMinResult(progress, minResultLocal);

        dist_result_que.EnQue(distResultLocal);
        in_mat_res_que.FreeTensor(ipResLocal);
        in_indexl1_que.FreeTensor(indexL1Local);
        in_indexl2_que.FreeTensor(indexL2Local);
    }

    __aicore__ inline bool IsSelectedByFilter(int32_t localIdx) {
        if (this->filterIdsMissing) {
            return false;
        }
        bool selected = true;
        if (this->enablePrefixFilter) {
            int64_t id = ids_gm_.GetValue(localIdx);
            selected = PrefixContains(id);
        } else if (this->enableBitmapFilter) {
            int64_t id = ids_gm_.GetValue(localIdx);
            selected = false;
            if (id >= 0 && id < this->filterAux0) {
                uint8_t val =
                        bitmap_gm_.GetValue(static_cast<uint64_t>(id) >> 3);
                selected = (val &
                            (static_cast<uint8_t>(1U)
                             << (static_cast<uint32_t>(id) & 7U))) != 0;
            }
        } else if (this->enableRangeFilter) {
            int64_t id = ids_gm_.GetValue(localIdx);
            selected = id >= this->filterAux0 && id < this->filterAux1;
        }
        return (this->filterNegate != 0) ? !selected : selected;
    }

    __aicore__ inline bool PrefixContains(int64_t id) {
        if (id < 0 || this->prefixSortedCount <= 0 ||
            this->prefixBucketCount <= 0) {
            return false;
        }
        uint64_t prefix = static_cast<uint64_t>(id) >>
                static_cast<uint64_t>(this->prefixShift);
        if (prefix >= static_cast<uint64_t>(this->prefixBucketCount)) {
            return false;
        }
        uint32_t begin = prefix_offsets_gm_.GetValue(prefix);
        uint32_t end = prefix_offsets_gm_.GetValue(prefix + 1);
        if (begin > end ||
            static_cast<int64_t>(end) > this->prefixSortedCount) {
            return false;
        }
        for (uint32_t i = begin; i < end; ++i) {
            int64_t cur = prefix_sorted_gm_.GetValue(i);
            if (cur == id) {
                return true;
            }
            if (cur > id) {
                return false;
            }
        }
        return false;
    }

    __aicore__ inline void BuildAllBurstMasks() {
        if (!IsPrefilterEnabled()) {
            return;
        }
        LocalTensor<uint64_t> burstMaskLocal = burst_mask_buf_.Get<uint64_t>();
        int32_t activeMaskNum =
                (static_cast<int32_t>(this->actualSizeVal) + this->mask - 1) /
                this->mask;
        for (int32_t burstIdx = 0; burstIdx < activeMaskNum; ++burstIdx) {
            int32_t start = burstIdx * this->mask;
            int32_t length = static_cast<int32_t>(this->actualSizeVal) - start;
            if (length > this->mask) {
                length = this->mask;
            }
            uint64_t maskValue = 0;
            for (int32_t lane = 0; lane < length; ++lane) {
                if (IsSelectedByFilter(start + lane)) {
                    maskValue |=
                            (static_cast<uint64_t>(1)
                             << static_cast<uint32_t>(lane));
                }
            }
            burstMaskLocal.SetValue(burstIdx, maskValue);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams copyParams{
                1, (uint32_t)(activeMaskNum * sizeof(uint64_t)), 0, 0, 0};
        DataCopyPad(burst_mask_gm_, burstMaskLocal, copyParams);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline bool HasStoredMaskAny(int32_t start, int32_t length) {
        if (!IsPrefilterEnabled()) {
            return true;
        }
        int32_t end = start + length;
        int32_t firstBurst = start / this->mask;
        int32_t lastBurst = (end - 1) / this->mask;
        for (int32_t burstIdx = firstBurst; burstIdx <= lastBurst; ++burstIdx) {
            uint64_t maskValue = burst_mask_gm_.GetValue(burstIdx);
            int32_t beginLane =
                    (burstIdx == firstBurst) ? (start % this->mask) : 0;
            int32_t endLane = (burstIdx == lastBurst)
                    ? ((end - 1) % this->mask + 1)
                    : this->mask;
            for (int32_t lane = beginLane; lane < endLane; ++lane) {
                if ((maskValue &
                     (static_cast<uint64_t>(1)
                      << static_cast<uint32_t>(lane))) != 0) {
                    return true;
                }
            }
        }
        return false;
    }

    __aicore__ inline bool LoadBurstMaskValidity(
            int32_t start,
            int32_t length,
            LocalTensor<uint8_t> bitmapValidLocal) {
        if (!IsPrefilterEnabled()) {
            return true;
        }
        bool anySelected = false;
        int32_t end = start + length;
        int32_t firstBurst = start / this->mask;
        int32_t lastBurst = (end - 1) / this->mask;
        int32_t localOffset = 0;
        for (int32_t burstIdx = firstBurst; burstIdx <= lastBurst; ++burstIdx) {
            uint64_t maskValue = burst_mask_gm_.GetValue(burstIdx);
            int32_t beginLane =
                    (burstIdx == firstBurst) ? (start % this->mask) : 0;
            int32_t endLane = (burstIdx == lastBurst)
                    ? ((end - 1) % this->mask + 1)
                    : this->mask;
            for (int32_t lane = beginLane; lane < endLane; ++lane) {
                uint8_t selected = ((maskValue &
                                     (static_cast<uint64_t>(1)
                                      << static_cast<uint32_t>(lane))) != 0)
                        ? 1
                        : 0;
                bitmapValidLocal.SetValue(localOffset, selected);
                anySelected = anySelected || (selected != 0);
                ++localOffset;
            }
        }
        return anySelected;
    }

    __aicore__ inline void ApplyBitmapFilter(
            int32_t length,
            LocalTensor<T> distResultLocal,
            LocalTensor<uint8_t> bitmapValidLocal) {
        if (!IsPrefilterEnabled()) {
            return;
        }
        for (int32_t i = 0; i < length; ++i) {
            if (bitmapValidLocal.GetValue(i) == 0) {
                distResultLocal.SetValue(i, this->reduceCmpInitValue);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline bool IsPrefilterEnabled() {
        return this->enableBitmapFilter || this->enablePrefixFilter ||
                this->enableRangeFilter;
    }

    __aicore__ inline void ComputeMinResult(
            int32_t progress,
            LocalTensor<T> minResultLocal) {
        if (progress == this->distTileNum - 1) {
            int32_t minLength =
                    (this->actualSizeVal -
                     this->minNum * this->mask * this->distTileLength +
                     this->mask - 1) /
                    this->mask;
            PipeBarrier<PIPE_V>();
            for (int32_t i = 0; i < minLength; i += 255) {
                int32_t len = minLength - i;
                if (len > 255)
                    len = 255;
                if (this->metric == METRIC_L2) {
                    WholeReduceMin(
                            minResultLocal[i * 2],
                            minResultLocal[i * this->mask],
                            this->mask,
                            len,
                            1,
                            1,
                            8);
                } else {
                    WholeReduceMax(
                            minResultLocal[i * 2],
                            minResultLocal[i * this->mask],
                            this->mask,
                            len,
                            1,
                            1,
                            8);
                }
            }
            min_result_que.EnQue(minResultLocal);
            PipeBarrier<PIPE_V>();
            CopyOutMin(progress, minLength);
        } else if ((progress + 1) % this->mask == 0) {
            int32_t minLength = this->distTileLength;
            PipeBarrier<PIPE_V>();
            for (int32_t i = 0; i < minLength; i += 255) {
                int32_t len = minLength - i;
                if (len > 255)
                    len = 255;
                if (this->metric == METRIC_L2) {
                    WholeReduceMin(
                            minResultLocal[i * 2],
                            minResultLocal[i * this->mask],
                            this->mask,
                            len,
                            1,
                            1,
                            8);
                } else {
                    WholeReduceMax(
                            minResultLocal[i * 2],
                            minResultLocal[i * this->mask],
                            this->mask,
                            len,
                            1,
                            1,
                            8);
                }
            }
            min_result_que.EnQue(minResultLocal);
            PipeBarrier<PIPE_V>();
            CopyOutMin(progress, minLength);
            PipeBarrier<PIPE_ALL>();
            Duplicate(
                    minResultLocal,
                    this->reduceCmpInitValue,
                    this->distTileLength * this->mask);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void CopyOutForDistRes(
            int32_t progress,
            int32_t copyLength) {
        LocalTensor<T> distResultLocal = dist_result_que.DeQue<T>();
        DataCopyExtParams copyParams{
                1, (uint32_t)(copyLength * sizeof(T)), 0, 0, 0};
        DataCopyPad(
                result_gm_[progress * this->distTileLength],
                distResultLocal,
                copyParams);
        dist_result_que.FreeTensor(distResultLocal);
    }

    __aicore__ inline void CopyOutMin(int32_t progress, int32_t minLength) {
        LocalTensor<T> minResultLocal = min_result_que.DeQue<T>();
        int32_t minOffset =
                (this->codeBlockLength + this->mask - 1) / this->mask;
        DataCopyExtParams copyParams{
                1, (uint32_t)(minLength * 2 * sizeof(T)), 0, 0, 0};
        DataCopyPad(
                min_res_gm_[this->minNum * this->distTileLength * 2],
                minResultLocal,
                copyParams);
        this->minNum = this->minNum + 1;
    }

   private:
    TQue<QuePosition::VECIN, 1> in_querylut_que;
    TQue<QuePosition::VECIN, 1> codes_in_que;
    TQue<QuePosition::VECIN, 1> select_out_que;
    TQue<QuePosition::VECCALC, 1> codes_half_que, codes_int32_que, idx_calc_que;
    TQue<QuePosition::VECOUT, 1> ip_out_que;
    TBuf<TPosition::VECCALC> burst_mask_buf_;
    TBuf<TPosition::VECCALC> bitmap_valid_buf_;
    TBuf<TPosition::VECCALC> heap_dist_buf_;
    TBuf<TPosition::VECCALC> heap_id_buf_;

    TQue<QuePosition::VECIN, 1> in_mat_res_que, in_indexl1_que, in_indexl2_que;
    TQue<QuePosition::VECOUT, 1> dist_result_que, min_result_que;

    GlobalTensor<T> queryl2_gm_;
    GlobalTensor<T> querylut_gm_;
    GlobalTensor<T> cur_centroidslut_gm_;
    GlobalTensor<uint32_t> queryid_gm_;
    GlobalTensor<uint32_t> centroidsid_gm_;
    GlobalTensor<T> centroidsl2_gm_;

    GlobalTensor<uint8_t> code_gm_;
    GlobalTensor<uint64_t> offset_gm_;
    GlobalTensor<uint32_t> actual_size_gm_;

    GlobalTensor<T> indexl1_gm_;
    GlobalTensor<uint64_t> indexl1_offset_gm_;
    GlobalTensor<T> indexl2_gm_;
    GlobalTensor<uint64_t> indexl2_offset_gm_;

    GlobalTensor<int64_t> ids_ptr_gm_;
    GlobalTensor<int64_t> ids_gm_;
    GlobalTensor<int64_t> filter_attrs_gm_;
    GlobalTensor<uint8_t> bitmap_gm_;
    GlobalTensor<int64_t> prefix_payload_gm_;
    GlobalTensor<int64_t> prefix_sorted_gm_;
    GlobalTensor<uint32_t> prefix_offsets_gm_;
    GlobalTensor<uint64_t> burst_mask_gm_;

    GlobalTensor<T> result_gm_;
    GlobalTensor<T> min_res_gm_;
    GlobalTensor<uint16_t> flag_gm_;
    GlobalTensor<int64_t> topk_ids_gm_;

    GM_ADDR queryl2_addr_ = nullptr;
    GM_ADDR querylut_addr_ = nullptr;
    GM_ADDR centroidslut_addr_ = nullptr;
    GM_ADDR queryid_addr_ = nullptr;
    GM_ADDR centroidsid_addr_ = nullptr;
    GM_ADDR centroidsl2_addr_ = nullptr;
    GM_ADDR base_addr_ = nullptr;
    GM_ADDR offset_addr_ = nullptr;
    GM_ADDR actual_size_addr_ = nullptr;
    GM_ADDR indexl2_addr_ = nullptr;
    GM_ADDR indexl1_addr_ = nullptr;
    GM_ADDR indexl2offset_addr_ = nullptr;
    GM_ADDR indexl1offset_addr_ = nullptr;
    GM_ADDR ids_addr_ = nullptr;
    GM_ADDR filter_attrs_addr_ = nullptr;
    GM_ADDR result_addr_ = nullptr;
    GM_ADDR min_result_addr_ = nullptr;
    GM_ADDR flag_addr_ = nullptr;
    GM_ADDR topk_ids_addr_ = nullptr;
    GM_ADDR usr_workspace_addr_ = nullptr;

    int32_t blockIdx;
    int32_t nJobs = 1;
    uint32_t actualSizeVal;
    int32_t lutLength;
    int32_t lutDimLength;

    int32_t lutTileLength;
    int32_t lutTileNum;
    int32_t lastLutTileLength;

    int32_t queryLutResident = 1;

    int32_t codeTileNum;
    int32_t codeTileLength;
    int32_t lastCodeTileLength;

    int32_t distTileNum;
    int32_t distTileLength;
    int32_t lastDistTileLength;

    int32_t dimLength;
    int32_t codeBlockLength;
    int32_t minNum;

    int32_t metric;
    int32_t topk = 0;
    int32_t topkStride = 0;
    int32_t blockWorkspaceBytes = 0;
    int64_t filterMode = 0;
    int64_t filterAux0 = 0;
    int64_t filterAux1 = 0;
    int64_t filterNegate = 0;
    bool enableBitmapFilter = false;
    bool enablePrefixFilter = false;
    bool enableRangeFilter = false;
    bool filterIdsMissing = false;
    int64_t prefixSortedCount = 0;
    int64_t prefixShift = 0;
    int64_t prefixBucketCount = 0;
    int32_t burstMaskNum = 0;

    int32_t mask = 64;
    int32_t maskNum;
    float32_t oneFloat = 1.0;
    float32_t zeroFloat = 0.0;
    float32_t reduceCmpInitValue = 0.0;
    T cur_centroidsl2;
    T cur_queryl2;
    T multiplier = 0.0;
    T sumQuery = 0.0;
};

} // namespace kernels

extern "C" __global__ __aicore__ void faiss_dist_ivf_rabitq_fp32_l2(
        GM_ADDR queryl2,
        GM_ADDR querylut,
        GM_ADDR centroidslut,
        GM_ADDR queryid,
        GM_ADDR centroidsid,
        GM_ADDR centroidsl2,
        GM_ADDR base,
        GM_ADDR offset,
        GM_ADDR actual_size,
        GM_ADDR indexl2,
        GM_ADDR indexl1,
        GM_ADDR indexl2offset,
        GM_ADDR indexl1offset,
        GM_ADDR ids,
        GM_ADDR filter_attrs,
        GM_ADDR result,
        GM_ADDR min_result,
        GM_ADDR flag,
        GM_ADDR topk_ids,
        GM_ADDR workspace,
        GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(FaissDistIvfRabitqFp32L2TilingData);
    GET_TILING_DATA_WITH_STRUCT(
            FaissDistIvfRabitqFp32L2TilingData, tiling_data, tiling);
    GM_ADDR usrWorkspace = GetUserWorkspace(workspace);
    TPipe pipe;
    kernels::FaissDistIvfRabitqFp32L2<float32_t> op(&pipe);
    op.Init(queryl2,
            querylut,
            centroidslut,
            queryid,
            centroidsid,
            centroidsl2,
            base,
            offset,
            actual_size,
            indexl2,
            indexl1,
            indexl2offset,
            indexl1offset,
            ids,
            filter_attrs,
            result,
            min_result,
            flag,
            topk_ids,
            usrWorkspace,
            &tiling_data);
    op.Process();
}
