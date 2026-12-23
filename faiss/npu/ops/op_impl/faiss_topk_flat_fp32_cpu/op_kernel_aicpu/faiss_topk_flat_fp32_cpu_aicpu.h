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

#ifndef AICPU_FAISS_TOPK_FLAT_FP32_CPU_KERNEL_H
#define AICPU_FAISS_TOPK_FLAT_FP32_CPU_KERNEL_H

#include <arm_fp16.h>
#include <sys/time.h>

#include "common/kernel_tensor.h"
#include "cpu_kernel.h"

namespace aicpu {
class FaissTopkFlatFp32CpuKernel : public CpuKernel {
    struct Inputs {
        Tensor* indists = nullptr;
        Tensor* vmdists = nullptr;
        Tensor* size = nullptr;
        Tensor* opflag = nullptr;
        Tensor* attr = nullptr;
    };

    struct Outputs {
        Tensor* outdists = nullptr;
        Tensor* outlabels = nullptr;
    };

   public:
    FaissTopkFlatFp32CpuKernel() = default;

    ~FaissTopkFlatFp32CpuKernel() override = default;

    uint32_t Compute(CpuKernelContext& ctx) override;

   private:
    uint32_t GetInOutAndCheck(
            const CpuKernelContext& ctx,
            Inputs& inputs,
            Outputs& outputs) const;

    uint32_t CheckInputShapes(const Inputs& inputs);
    uint32_t GetAndCheckInOut(
            CpuKernelContext& ctx,
            Inputs& inputs,
            Outputs& outputs);

    void UpdateOutputsShape(Outputs& outputs);

    template <typename T>
    void InitTopkHeap(Outputs& outputs) const;

    template <typename T, typename C>
    void DoCompute(
            size_t start,
            size_t end,
            const Inputs& inputs,
            Outputs& outputs,
            C&& cmp);

    template <typename T, typename C>
    void ReorderLastBlock(float* outdists, T* outlabel, C&& cmp);

    template <typename T, typename C>
    void updateHeapByBurst(
            size_t n,
            float* outdists,
            T* outlabel,
            int64_t blockIdx,
            C&& cmp,
            KernelTensor<float>& indistsTensor);

    template <typename T, typename C>
    void ComputeBlock(
            size_t n,
            int64_t blockIdx,
            KernelTensor<float>& indistsTensor,
            KernelTensor<float>& vmdistsTensor,
            KernelTensor<uint32_t>& sizeTensor,
            KernelTensor<float>& outdistsTensor,
            KernelTensor<T>& outlabelsTensor,
            bool reorder,
            C&& cmp);
    template <typename T, typename C>
    void UpdateHeapByBurst(
            size_t n,
            int64_t blockIdx,
            int64_t burstSize,
            int64_t totalBaseoffset,
            float* outdists,
            float* vmdists,
            T* outlabel,
            uint32_t* vmlabel,
            KernelTensor<float>& indistsTensor,
            C&& cmp);
    template <typename T, typename C>
    void UpdateHeapByPos(
            int64_t outdisPos,
            float* outdists,
            int64_t indisPos,
            float* indists,
            int64_t outlabelPos,
            T outLabelValue,
            T* outlabel,
            int64_t index,
            C&& cmp);
    int64_t nq_ = 0;
    int64_t blockSize_ = 0;
    int64_t coreNum_ = 0;
    int64_t flagSize_ = 0;

    int64_t asc_ = 1;
    int64_t k_ = 0;
    int64_t burstLen_ = 0;
    int64_t blockNum_ = 0;
    int64_t pageIdx_ = 0;
    int64_t pageNum_ = 0;
    int64_t pageSize_ = 0;
    int64_t quickTopk_ = 0;

    DataType labelType_ = DT_INT64;
};
} // namespace aicpu
#endif
