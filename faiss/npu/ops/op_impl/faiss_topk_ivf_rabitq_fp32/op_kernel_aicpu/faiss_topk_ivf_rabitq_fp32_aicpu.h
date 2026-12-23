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

#ifndef AICPU_FAISS_TOPK_IVF_RABITQ_FP32_AICPU_H
#define AICPU_FAISS_TOPK_IVF_RABITQ_FP32_AICPU_H

#include "common/kernel_shared_def.h"
#include "common/kernel_tensor.h"
#include "cpu_kernel.h"

#include <vector>

namespace aicpu {
class FaissTopkIvfRabitqFp32CpuKernel : public CpuKernel {
    struct Inputs {
        Tensor* indists = nullptr;
        Tensor* vmdists = nullptr;
        Tensor* ids = nullptr;
        Tensor* size = nullptr;
        Tensor* blocknums = nullptr;
        Tensor* opflag = nullptr;
        Tensor* attr = nullptr;
    };

    struct Outputs {
        Tensor* outdists = nullptr;
        Tensor* outlabels = nullptr;
    };

   public:
    FaissTopkIvfRabitqFp32CpuKernel() = default;
    ~FaissTopkIvfRabitqFp32CpuKernel() override = default;

    uint32_t Compute(CpuKernelContext& ctx) override;

   private:
    uint32_t GetInOutAndCheck(
            const CpuKernelContext& ctx,
            Inputs& inputs,
            Outputs& outputs) const;
    uint32_t CheckInputShapes(const Inputs& inputs);
    uint32_t UpdateInOutShape(Inputs& inputs, Outputs& outputs) const;
    void InitTopkHeap(Outputs& outputs) const;

    template <typename C>
    void DoCompute(
            size_t tcnt,
            size_t tid,
            const Inputs& inputs,
            Outputs& outputs,
            C&& cmp);

    template <typename C, typename Pred>
    void RunQueries(
            size_t tcnt,
            size_t tid,
            KernelTensor<float>& indists,
            KernelTensor<float>& vmdists,
            KernelTensor<int64_t>& ids,
            KernelTensor<uint32_t>& size,
            KernelTensor<int64_t>& blocknums,
            KernelTensor<uint16_t>& opflag,
            KernelTensor<float>& outdists,
            KernelTensor<int64_t>& outlabels,
            C&& cmp,
            Pred&& isSelected);

    template <typename C, typename Pred>
    void ComputeQuery(
            int64_t qidx,
            int64_t bidx,
            KernelTensor<float>& indistsTensor,
            KernelTensor<float>& vmdistsTensor,
            KernelTensor<int64_t>& idsTensor,
            KernelTensor<uint32_t>& sizeTensor,
            KernelTensor<float>& outdistsTensor,
            KernelTensor<int64_t>& outlabelsTensor,
            C&& cmp,
            Pred&& isSelected);

    template <typename C>
    void Reorder(
            int64_t qidx,
            KernelTensor<float>& outdistsTensor,
            KernelTensor<int64_t>& outlabelsTensor,
            C&& cmp);

    int64_t nq_ = 0;
    int64_t flagSize_ = 0;
    int64_t asc_ = 1;
    int64_t k_ = 0;
    int64_t burstLen_ = 0;
    int64_t core_ = 0;
    RabitqIdFilterMode selMode_ = RABITQ_ID_FILTER_NONE;
    int64_t selNegate_ = 0;
    int64_t selAux0_ = 0;
    int64_t selAux1_ = 0;
    const int64_t* selSorted_ = nullptr;
    const uint8_t* selBitmap_ = nullptr;
    std::vector<int64_t> blockOffset_;
};
} // namespace aicpu
#endif
