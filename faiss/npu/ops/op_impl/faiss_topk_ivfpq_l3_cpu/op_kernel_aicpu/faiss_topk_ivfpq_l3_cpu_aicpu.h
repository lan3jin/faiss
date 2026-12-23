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

#ifndef AICPU_FAISS_TOPK_IVFPQ_L3_CPU_AICPU_H
#define AICPU_FAISS_TOPK_IVFPQ_L3_CPU_AICPU_H

#include <arm_fp16.h>

#include "common/kernel_tensor.h"
#include "cpu_kernel.h"

namespace aicpu {
class FaissTopkIvfpqL3CpuKernel : public CpuKernel {
    struct Inputs {
        Tensor* topkLabels = nullptr;
        Tensor* topkDists = nullptr;
        Tensor* opflag = nullptr;
        Tensor* attr = nullptr;
    };

    struct Outputs {
        Tensor* outdists = nullptr;
        Tensor* outlabels = nullptr;
    };

   public:
    FaissTopkIvfpqL3CpuKernel() = default;

    ~FaissTopkIvfpqL3CpuKernel() override = default;

    uint32_t Compute(CpuKernelContext& ctx) override;

   private:
    uint32_t GetInOutAndCheck(
            const CpuKernelContext& ctx,
            Inputs& inputs,
            Outputs& outputs) const;

    uint32_t CheckInputShapes(const Inputs& inputs);

    void UpdateInOutShape(Inputs& inputs, Outputs& outputs) const;

    void InitTopkHeap(Outputs& outputs) const;

    template <typename C>
    void DoCompute(
            size_t startQidx,
            size_t queryCount,
            const Inputs& inputs,
            Outputs& outputs,
            C&& cmp);

    template <typename C>
    void ComputeBlock(
            int64_t qidx,
            int64_t tidx,
            KernelTensor<int64_t>& topkLabelsTensor,
            KernelTensor<float>& topkDistsTensor,
            KernelTensor<float>& outdistsTensor,
            KernelTensor<int64_t>& outlabelsTensor,
            bool isLastTile,
            C&& cmp);

    template <typename T, typename C>
    void UpdateHeapByPos(
            int64_t outdisPos,
            float* outdists,
            int64_t indisPos,
            float* topkDists,
            int64_t outlabelPos,
            T outLabelValue,
            T* outlabel,
            int64_t index,
            C&& cmp);

   private:
    int64_t nq_ = 0;
    int64_t flagSize_ = 16;

    int64_t asc_ = 1;
    int64_t k_ = 0;
    int64_t tileNum_ = 0;
    int64_t flagNum_ = 1;
};
} // namespace aicpu
#endif
