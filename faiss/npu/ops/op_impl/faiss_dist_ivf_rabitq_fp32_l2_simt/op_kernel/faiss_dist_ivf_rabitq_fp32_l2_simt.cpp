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

#include <limits>
#include "faiss_dist_ivf_rabitq_fp32_l2_simt_tiling_data.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/matmul.h"
using namespace AscendC;
namespace kernels {
constexpr uint8_t UNROLL_FACTOR = 16; // dim/8
constexpr float IVFRABITQ_MAX_FLOAT = std::numeric_limits<float>::max();
constexpr float IVFRABITQ_MIN_FLOAT = std::numeric_limits<float>::lowest();
constexpr int32_t METRIC_L2 = 0;
constexpr int32_t METRIC_INNER_PRODUCT = 1;
template <uint8_t NumSubQuantizers>
__aicore__ inline float SimtSearchTableSum(
        __ubuf__ float* queryLutUb,
        __gm__ uint8_t* codeBase,
        uint32_t taskIdx,
        uint32_t ksub) {
    uint8_t codeBookIndices[UNROLL_FACTOR];
    float sumDist = 0;
    uint8_t codeBookIndex = 0;
    uint8_t m = 0;
#pragma unroll
    for (; m + UNROLL_FACTOR <= NumSubQuantizers; m += UNROLL_FACTOR) {
#pragma unroll
        for (uint8_t i = 0; i < UNROLL_FACTOR; i++) {
            codeBookIndices[i] = codeBase[taskIdx * NumSubQuantizers + m + i];
        }
#pragma unroll
        for (int i = 0; i < UNROLL_FACTOR; i++) {
            sumDist += queryLutUb[(m + i) * ksub + codeBookIndices[i]];
        }
    }
#pragma unroll
    for (; m < NumSubQuantizers; m++) {
        codeBookIndex = codeBase[taskIdx * NumSubQuantizers + m];
        sumDist += queryLutUb[m * ksub + codeBookIndex];
    }
    return sumDist;
}
template <int NumSubQuantizers>
__aicore__ inline void SimtSearchCompute(
        __ubuf__ float* queryLutUb,
        __gm__ float* distResultGM,
        uint32_t codeSize,
        __gm__ uint8_t* codeBase,
        uint32_t ksub) {
    for (uint32_t taskIdx = 0; taskIdx < codeSize; ++taskIdx) {
        distResultGM[taskIdx] = SimtSearchTableSum<NumSubQuantizers>(
                queryLutUb, codeBase, taskIdx, ksub);
    }
}
template <typename T>
class FaissDistIvfRabitqFp32L2Simt {
   public:
    TPipe* pipe_;
    FaissDistIvfRabitqFp32L2SimtTilingData tiling_;

   public:
    __aicore__ inline FaissDistIvfRabitqFp32L2Simt(TPipe* pipe_in) {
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
            GM_ADDR usrWorkspace,
            const FaissDistIvfRabitqFp32L2SimtTilingData* tiling_data) {
        // SIMT keeps IDSelector filtering in the TopK fallback path. L2
        // prefilter is implemented by the non-SIMT kernel path.
        (void)ids;
        (void)filter_attrs;
        this->blockIdx = get_block_idx();
        tiling_ = *tiling_data;
        this->dimLength = tiling_.dimLength;
        this->codeBlockLength = tiling_.codeBlockLength;
        this->lutDimLength = tiling_.lutDimLength;
        this->lutLength = tiling_.lutLength; // = this->dimLength / 8
        this->lutTileNum = tiling_.lutTileNum;
        this->lutTileLength = tiling_.lutTileLength;
        this->lastLutTileLength = tiling_.lastLutTileLength;
        this->metric = tiling_.metricType;
        if (this->metric == METRIC_L2) {
            this->reduceCmpInitValue = IVFRABITQ_MAX_FLOAT;
        } else {
            this->reduceCmpInitValue = IVFRABITQ_MIN_FLOAT;
        }
        this->multiplier =
                static_cast<T>(2) / sqrt(static_cast<T>(this->dimLength));
        queryid_gm_.SetGlobalBuffer((__gm__ uint32_t*)queryid);
        uint32_t cur_queryid = queryid_gm_.GetValue(this->blockIdx);
        queryl2_gm_.SetGlobalBuffer((__gm__ T*)queryl2);
        cur_queryl2 = queryl2_gm_.GetValue(cur_queryid);
        cur_queryl2 = cur_queryl2 * (-1);
        querylut_gm_.SetGlobalBuffer(
                (__gm__ T*)querylut +
                        this->lutLength * this->lutDimLength * cur_queryid,
                this->lutLength * this->lutDimLength);
        centroidsid_gm_.SetGlobalBuffer((__gm__ uint32_t*)centroidsid);
        uint32_t cur_centroidsid = centroidsid_gm_.GetValue(this->blockIdx);
        centroidsl2_gm_.SetGlobalBuffer((__gm__ T*)centroidsl2);
        cur_centroidsl2 = centroidsl2_gm_.GetValue(this->blockIdx);
        cur_centroidslut_gm_.SetGlobalBuffer(
                (__gm__ T*)centroidslut +
                        this->lutLength * this->lutDimLength * cur_centroidsid,
                this->lutLength * this->lutDimLength);
        offset_gm_.SetGlobalBuffer((__gm__ uint64_t*)offset);
        actual_size_gm_.SetGlobalBuffer((__gm__ uint32_t*)actual_size);
        uint64_t code_offset = offset_gm_.GetValue(this->blockIdx);
        this->actualSizeVal = actual_size_gm_.GetValue(this->blockIdx);
        if (this->actualSizeVal >
            static_cast<uint32_t>(this->codeBlockLength)) {
            this->actualSizeVal = static_cast<uint32_t>(this->codeBlockLength);
        }
        code_gm_.SetGlobalBuffer((__gm__ uint8_t*)(base + code_offset));
        indexl1_offset_gm_.SetGlobalBuffer((__gm__ uint64_t*)indexl1offset);
        indexl2_offset_gm_.SetGlobalBuffer((__gm__ uint64_t*)indexl2offset);
        uint64_t l1Offset = indexl1_offset_gm_.GetValue(this->blockIdx);
        uint64_t l2Offset = indexl2_offset_gm_.GetValue(this->blockIdx);
        indexl1_gm_.SetGlobalBuffer((__gm__ T*)(indexl1 + l1Offset));
        indexl2_gm_.SetGlobalBuffer((__gm__ T*)(indexl2 + l2Offset));
        result_gm_.SetGlobalBuffer(
                (__gm__ T*)result + this->blockIdx * this->codeBlockLength);
        min_res_gm_.SetGlobalBuffer(
                (__gm__ T*)min_result +
                (this->codeBlockLength + this->mask - 1) / this->mask * 2 *
                        this->blockIdx);
        flag_gm_.SetGlobalBuffer((__gm__ uint16_t*)flag + this->blockIdx * 32);
        int32_t mmoutBufferSize = tiling_.mmoutBufferSize;
        mm_out_gm_.SetGlobalBuffer(
                (__gm__ T*)(usrWorkspace + mmoutBufferSize * this->blockIdx));
        this->distTileLength = tiling_.distTileLength;
        this->distTileNum = (actualSizeVal + this->distTileLength - 1) /
                this->distTileLength;
        this->lastDistTileLength = actualSizeVal % this->distTileLength;
        if (this->lastDistTileLength == 0) {
            this->lastDistTileLength = this->distTileLength;
        }
        pipe_->InitBuffer(
                in_querylut_que,
                1,
                RoundUp(this->lutLength * this->lutDimLength * sizeof(T), 64));
        pipe_->InitBuffer(
                in_centroidslut_que,
                1,
                RoundUp(this->lutTileLength * this->lutDimLength * sizeof(T),
                        64));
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
    }
    __aicore__ inline void Process() {
        if (this->actualSizeVal > 0) {
            QuerySubtractCentroid();
            PipeBarrier<PIPE_ALL>();
            LookUpTableAndSumSimt();
            PipeBarrier<PIPE_ALL>();
            SecondInit();
            DistCompute();
            PipeBarrier<PIPE_ALL>();
        }
        PipeBarrier<PIPE_ALL>();
        AscendC::InitGlobalMemory(
                flag_gm_, static_cast<uint64_t>(32), (uint16_t)1);
    }

   private:
    __aicore__ inline int32_t RoundUp(int32_t length, int32_t align) {
        return (length + align - 1) / align * align;
    }
    __aicore__ inline void QuerySubtractCentroid() {
        CopyInForQueryLUT();
        LocalTensor<T> querylutLocal = in_querylut_que.DeQue<T>();
        for (int32_t i = 0; i < this->lutTileNum; i++) {
            int32_t computeLutLength = (i == this->lutTileNum - 1)
                    ? this->lastLutTileLength
                    : this->lutTileLength;
            CopyInForCentroidsLUT(i, computeLutLength);
            LocalTensor<T> centroidslutLocal = in_centroidslut_que.DeQue<T>();
            Sub(querylutLocal[i * this->lutDimLength * this->lutTileLength],
                querylutLocal[i * this->lutDimLength * this->lutTileLength],
                centroidslutLocal,
                computeLutLength * this->lutDimLength);
            in_centroidslut_que.FreeTensor(centroidslutLocal);
        }
        PipeBarrier<PIPE_V>();
        for (int i = 0; i < this->lutLength; i++) {
            this->sumQuery += querylutLocal.GetValue(
                    i * this->lutDimLength + this->lutDimLength - 1);
        }
        this->sumQuery = this->sumQuery /
                sqrt(static_cast<T>(this->dimLength)) * (T)(-1);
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
            int32_t copyCodesLength) {
        LocalTensor<T> centroidslutLocal = in_centroidslut_que.AllocTensor<T>();
        DataCopy(
                centroidslutLocal,
                cur_centroidslut_gm_
                        [progress * this->lutDimLength * this->lutTileLength],
                copyCodesLength * this->lutDimLength);
        in_centroidslut_que.EnQue(centroidslutLocal);
    }
    __aicore__ inline void LookUpTableAndSumSimt() {
        LocalTensor<float> distResultLocal =
                in_centroidslut_que.AllocTensor<float>();
        LocalTensor<T> querylutLocal = in_querylut_que.DeQue<T>();
        PipeBarrier<PIPE_ALL>();
        ProcessDistResult(querylutLocal);
        in_querylut_que.FreeTensor(querylutLocal);
    }
    __aicore__ inline void ProcessDistResult(LocalTensor<float> querylutLocal) {
        __ubuf__ float* queryLutUb =
                (__ubuf__ float*)querylutLocal.GetPhyAddr();
        __gm__ float* distResultGM =
                (__gm__ float*)this->mm_out_gm_.GetPhyAddr();
        __gm__ uint8_t* codeBase = (__gm__ uint8_t*)this->code_gm_.GetPhyAddr();
        SimtSearchCompute<16>(
                queryLutUb,
                distResultGM,
                this->actualSizeVal,
                codeBase,
                this->ksub);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void DistCompute() {
        LocalTensor<T> minResultLocal = min_result_que.AllocTensor<T>();
        Duplicate(
                minResultLocal,
                this->reduceCmpInitValue,
                this->distTileLength * this->mask);
        this->minNum = 0;
        for (int32_t i = 0; i < this->distTileNum; i++) {
            int32_t copyLength = (i == this->distTileNum - 1)
                    ? this->lastDistTileLength
                    : this->distTileLength;
            CopyInForMatResAndIndexL1(i, copyLength);
            Compute(i, copyLength, minResultLocal);
            CopyOutForDistRes(i, copyLength);
        }
        PipeBarrier<PIPE_ALL>();
        min_result_que.FreeTensor(minResultLocal);
    }
    __aicore__ inline void CopyInForMatResAndIndexL1(
            int32_t progress,
            int32_t copyCodesLength) {
        LocalTensor<T> matResLocal = in_mat_res_que.AllocTensor<T>();
        LocalTensor<T> indexL1Local = in_indexl1_que.AllocTensor<T>();
        DataCopyExtParams copyParams{
                1, (uint32_t)(copyCodesLength * sizeof(T)), 0, 0, 0};
        uint8_t paddingNum = (RoundUp(copyCodesLength * sizeof(T), 32) -
                              copyCodesLength * sizeof(T)) /
                4;
        DataCopyPadExtParams<T> padParams{true, 0, paddingNum, 0};
        DataCopyPad(
                matResLocal,
                mm_out_gm_[progress * this->distTileLength],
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
            int32_t copyCodesLength) {
        LocalTensor<T> indexL2Local = in_indexl2_que.AllocTensor<T>();
        DataCopyExtParams copyParams{
                1, (uint32_t)(copyCodesLength * sizeof(T)), 0, 0, 0};
        uint8_t paddingNum = (RoundUp(copyCodesLength * sizeof(T), 32) -
                              copyCodesLength * sizeof(T)) /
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
            int32_t computeCodesLength,
            LocalTensor<T> minResultLocal) {
        LocalTensor<T> distResultLocal = dist_result_que.AllocTensor<T>();
        LocalTensor<T> matResLocal = in_mat_res_que.DeQue<T>();
        LocalTensor<T> indexL1Local = in_indexl1_que.DeQue<T>();
        Muls(matResLocal, matResLocal, this->multiplier, computeCodesLength);
        PipeBarrier<PIPE_V>();
        Adds(matResLocal, matResLocal, this->sumQuery, computeCodesLength);
        PipeBarrier<PIPE_V>();
        Mul(matResLocal, matResLocal, indexL1Local, computeCodesLength);
        CopyInForIndexL2(progress, computeCodesLength);
        PipeBarrier<PIPE_V>();
        LocalTensor<T> indexL2Local = in_indexl2_que.DeQue<T>();
        Sub(distResultLocal, indexL2Local, matResLocal, computeCodesLength);
        PipeBarrier<PIPE_V>();
        Adds(distResultLocal,
             distResultLocal,
             cur_centroidsl2,
             computeCodesLength);
        PipeBarrier<PIPE_V>();
        if (this->metric ==
            METRIC_INNER_PRODUCT) { // dist ip: - 2 <q, o> = ||o - q||^2 -
                                    // ||q||^2 - ||o||^2
            PipeBarrier<PIPE_V>();
            Adds(distResultLocal,
                 distResultLocal,
                 this->cur_queryl2,
                 computeCodesLength);
            PipeBarrier<PIPE_V>();
            Muls(distResultLocal,
                 distResultLocal,
                 static_cast<float>(-0.5),
                 computeCodesLength);
            PipeBarrier<PIPE_V>();
        }
        int copyNum = computeCodesLength / this->mask;
        int lastCodesLength = computeCodesLength % this->mask;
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
                          (computeCodesLength - lastCodesLength)],
                 distResultLocal[computeCodesLength - lastCodesLength],
                 lastCodesLength,
                 1,
                 {1, 1, 8, 8});
        }
        ComputeMinResult(progress, minResultLocal);
        dist_result_que.EnQue(distResultLocal);
        in_mat_res_que.FreeTensor(matResLocal);
        in_indexl1_que.FreeTensor(indexL1Local);
        in_indexl2_que.FreeTensor(indexL2Local);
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
            int32_t copyCodesLength) {
        LocalTensor<T> distResultLocal = dist_result_que.DeQue<T>();
        DataCopyExtParams copyParams{
                1, (uint32_t)(copyCodesLength * sizeof(T)), 0, 0, 0};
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
    TQue<QuePosition::VECIN, 1> in_querylut_que, in_centroidslut_que;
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
    GlobalTensor<T> result_gm_;
    GlobalTensor<T> min_res_gm_;
    GlobalTensor<uint16_t> flag_gm_;
    GlobalTensor<T> mm_out_gm_;
    int32_t blockIdx;
    uint32_t actualSizeVal;
    int32_t lutLength;
    int32_t lutDimLength;
    int32_t lutTileLength;
    int32_t lutTileNum;
    int32_t lastLutTileLength;
    int32_t distTileNum;
    int32_t distTileLength;
    int32_t lastDistTileLength;
    int32_t dimLength;
    int32_t codeBlockLength;
    int32_t minNum;
    uint32_t subSpaceNum = 16;
    uint32_t ksub = 256;
    int32_t metric;
    int32_t mask = 64;
    float32_t oneFloat = 1.0;
    float32_t zeroFloat = 0.0;
    float32_t reduceCmpInitValue = 0.0;
    T cur_centroidsl2;
    T cur_queryl2;
    T multiplier;
    T sumQuery = 0.0;
};
} // namespace kernels
extern "C" __global__ __aicore__ void faiss_dist_ivf_rabitq_fp32_l2_simt(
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
        GM_ADDR workspace,
        GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(FaissDistIvfRabitqFp32L2SimtTilingData);
    GET_TILING_DATA_WITH_STRUCT(
            FaissDistIvfRabitqFp32L2SimtTilingData, tiling_data, tiling);
    GM_ADDR usrWorkspace = GetUserWorkspace(workspace);
    TPipe pipe;
    kernels::FaissDistIvfRabitqFp32L2Simt<float32_t> op(&pipe);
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
            usrWorkspace,
            &tiling_data);
    op.Process();
}
