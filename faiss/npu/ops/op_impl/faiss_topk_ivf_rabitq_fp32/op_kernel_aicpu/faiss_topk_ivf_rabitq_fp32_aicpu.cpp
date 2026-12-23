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

#include <algorithm>
#include <limits>
#include <string>

#include "cpu_kernel.h"
#include "cpu_kernel_utils.h"

#include "common/kernel_shared_def.h"
#include "common/kernel_tensor.h"
#include "common/kernel_utils.h"
#include "faiss_topk_ivf_rabitq_fp32_aicpu.h"

namespace {
const char* TOPK_IVF_RABITQ_FP32 = "FaissTopkIvfRabitqFp32";
}

namespace aicpu {

uint32_t FaissTopkIvfRabitqFp32CpuKernel::Compute(CpuKernelContext& ctx) {
    Inputs inputs;
    Outputs outputs;
    auto ret = GetInOutAndCheck(ctx, inputs, outputs);
    if (ret != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("Failed to get inputs or outputs");
        return ret;
    }
    ret = CheckInputShapes(inputs);
    if (ret != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("Failed to check input shapes");
        return ret;
    }

    blockOffset_.resize(nq_ + 1);
    KernelTensor<int64_t> blocknums(inputs.blocknums);
    int64_t offset = 0;
    for (int64_t qidx = 0; qidx < nq_; qidx++) {
        blockOffset_[qidx] = offset;
        offset += *(blocknums.GetSubTensorDim0(qidx));
    }
    blockOffset_[nq_] = offset;

    ret = UpdateInOutShape(inputs, outputs);
    if (ret != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("Failed to check output shape");
        return ret;
    }
    InitTopkHeap(outputs);

    auto funcLess = [](float a, float b) -> bool { return a < b; };
    auto funcGreater = [](float a, float b) -> bool { return a > b; };

#ifdef AICPU_UTEST
    uint32_t core = 1;
#else
    uint32_t core = std::min(
            {CpuKernelUtils::GetCPUNum(ctx), static_cast<uint32_t>(nq_)});
#endif
    auto computeFunc = [&](size_t start, size_t end) {
        (void)end;
        if (asc_ != 0) {
            DoCompute(core, start, inputs, outputs, funcGreater);
        } else {
            DoCompute(core, start, inputs, outputs, funcLess);
        }
    };
#ifdef AICPU_UTEST
    computeFunc(0, 1);
#else
    CpuKernelUtils::ParallelFor(ctx, core, 1, computeFunc);
#endif
    return KERNEL_STATUS_OK;
}

uint32_t FaissTopkIvfRabitqFp32CpuKernel::GetInOutAndCheck(
        const CpuKernelContext& ctx,
        Inputs& inputs,
        Outputs& outputs) const {
    inputs.indists = ctx.Input(INPUT_NUM0);
    inputs.vmdists = ctx.Input(INPUT_NUM1);
    inputs.ids = ctx.Input(INPUT_NUM2);
    inputs.size = ctx.Input(INPUT_NUM3);
    inputs.blocknums = ctx.Input(INPUT_NUM4);
    inputs.opflag = ctx.Input(INPUT_NUM5);
    inputs.attr = ctx.Input(INPUT_NUM6);
    outputs.outdists = ctx.Output(INPUT_NUM0);
    outputs.outlabels = ctx.Output(INPUT_NUM1);
    KERNEL_CHECK_NULLPTR(
            inputs.indists, KERNEL_STATUS_PARAM_INVALID, "indists");
    KERNEL_CHECK_NULLPTR(
            inputs.vmdists, KERNEL_STATUS_PARAM_INVALID, "vmdists");
    KERNEL_CHECK_NULLPTR(inputs.ids, KERNEL_STATUS_PARAM_INVALID, "ids");
    KERNEL_CHECK_NULLPTR(inputs.size, KERNEL_STATUS_PARAM_INVALID, "size");
    KERNEL_CHECK_NULLPTR(
            inputs.blocknums, KERNEL_STATUS_PARAM_INVALID, "blocknums");
    KERNEL_CHECK_NULLPTR(inputs.opflag, KERNEL_STATUS_PARAM_INVALID, "opflag");
    KERNEL_CHECK_NULLPTR(inputs.attr, KERNEL_STATUS_PARAM_INVALID, "attr");
    KERNEL_CHECK_NULLPTR(
            outputs.outdists, KERNEL_STATUS_PARAM_INVALID, "outdists");
    KERNEL_CHECK_NULLPTR(
            outputs.outlabels, KERNEL_STATUS_PARAM_INVALID, "outlabels");
    return KERNEL_STATUS_OK;
}

uint32_t FaissTopkIvfRabitqFp32CpuKernel::CheckInputShapes(
        const Inputs& inputs) {
    auto shapeIndists = inputs.indists->GetTensorShape();
    auto shapeBlocknums = inputs.blocknums->GetTensorShape();
    auto shapeOpflag = inputs.opflag->GetTensorShape();
    auto shapeAttr = inputs.attr->GetTensorShape();

    KERNEL_CHECK_TRUE(
            shapeIndists->GetDims() == INPUT_NUM2,
            KERNEL_STATUS_PARAM_INVALID,
            "indists must be 2D");
    KERNEL_CHECK_TRUE(
            shapeBlocknums->GetDims() == INPUT_NUM1,
            KERNEL_STATUS_PARAM_INVALID,
            "blocknums must be 1D");
    KERNEL_CHECK_TRUE(
            shapeAttr->GetDims() == INPUT_NUM1,
            KERNEL_STATUS_PARAM_INVALID,
            "attr must be 1D");
    KERNEL_CHECK_TRUE(
            shapeOpflag->GetDims() == INPUT_NUM2,
            KERNEL_STATUS_PARAM_INVALID,
            "opflag must be 2D");

    flagSize_ = shapeOpflag->GetDimSize(INPUT_NUM1);
    nq_ = shapeBlocknums->GetDimSize(INPUT_NUM0);

    auto attrCount = shapeAttr->GetDimSize(INPUT_NUM0);
    KERNEL_CHECK_TRUE(
            attrCount == TOPK_IVF_RABITQ_ATTR_IDX_COUNT,
            KERNEL_STATUS_PARAM_INVALID,
            "attr length");

    auto attr = static_cast<int64_t*>(inputs.attr->GetData());
    asc_ = *(attr + TOPK_IVF_RABITQ_ATTR_ASC_IDX);
    k_ = *(attr + TOPK_IVF_RABITQ_ATTR_K_IDX);
    burstLen_ = *(attr + TOPK_IVF_RABITQ_ATTR_BURST_LEN_IDX);
    core_ = *(attr + TOPK_IVF_RABITQ_ATTR_CORE_NUM_IDX);
    selMode_ = static_cast<RabitqIdFilterMode>(
            *(attr + TOPK_IVF_RABITQ_ATTR_SEL_MODE_IDX));
    selNegate_ = *(attr + TOPK_IVF_RABITQ_ATTR_SEL_NEGATE_IDX);
    selAux0_ = *(attr + TOPK_IVF_RABITQ_ATTR_SEL_AUX0_IDX);
    selAux1_ = *(attr + TOPK_IVF_RABITQ_ATTR_SEL_AUX1_IDX);
    const int64_t selPtr = *(attr + TOPK_IVF_RABITQ_ATTR_SEL_PTR_IDX);
    selSorted_ = nullptr;
    selBitmap_ = nullptr;

    KERNEL_CHECK_TRUE(
            k_ > 0 && burstLen_ > 0 && core_ > 0 && nq_ > 0,
            KERNEL_STATUS_PARAM_INVALID,
            "k/burst/core/nq");
    KERNEL_CHECK_TRUE(
            selMode_ == RABITQ_ID_FILTER_NONE ||
                    selMode_ == RABITQ_ID_FILTER_RANGE ||
                    selMode_ == RABITQ_ID_FILTER_SORTED ||
                    selMode_ == RABITQ_ID_FILTER_BITMAP,
            KERNEL_STATUS_PARAM_INVALID,
            "selMode");

    if (selMode_ == RABITQ_ID_FILTER_SORTED && selAux0_ > 0 && selPtr != 0) {
        selSorted_ = reinterpret_cast<const int64_t*>(selPtr);
    }
    if (selMode_ == RABITQ_ID_FILTER_BITMAP && selAux0_ > 0 && selPtr != 0) {
        selBitmap_ = reinterpret_cast<const uint8_t*>(selPtr);
    }
    return KERNEL_STATUS_OK;
}

uint32_t FaissTopkIvfRabitqFp32CpuKernel::UpdateInOutShape(
        Inputs& inputs,
        Outputs& outputs) const {
    int64_t allBlock = (blockOffset_[nq_] + core_ - 1) / core_ * core_;

    auto patchDim0 = [](Tensor* t, int dim0) {
        auto shape = t->GetTensorShape();
        std::vector<int64_t> dims = shape->GetDimSizes();
        dims[0] = dim0;
        shape->SetDimSizes(dims);
    };
    patchDim0(inputs.indists, allBlock);
    patchDim0(inputs.vmdists, allBlock);
    patchDim0(inputs.ids, allBlock);
    patchDim0(inputs.size, allBlock);
    patchDim0(inputs.opflag, allBlock);

    auto outDists = outputs.outdists->GetTensorShape();
    auto outLabels = outputs.outlabels->GetTensorShape();
    KERNEL_CHECK_TRUE(
            outDists != nullptr && outLabels != nullptr &&
                    outDists->GetDims() == INPUT_NUM2 &&
                    outLabels->GetDims() == INPUT_NUM2 &&
                    outDists->GetDimSize(INPUT_NUM0) == nq_ &&
                    outLabels->GetDimSize(INPUT_NUM0) == nq_ &&
                    outDists->GetDimSize(INPUT_NUM1) == k_ &&
                    outLabels->GetDimSize(INPUT_NUM1) == k_,
            KERNEL_STATUS_PARAM_INVALID,
            "output shape must match nq and k");
    return KERNEL_STATUS_OK;
}

void FaissTopkIvfRabitqFp32CpuKernel::InitTopkHeap(Outputs& outputs) const {
    float* outdists = static_cast<float*>(outputs.outdists->GetData());
    int64_t* outlabels = static_cast<int64_t*>(outputs.outlabels->GetData());
    std::fill_n(outlabels, nq_ * k_, static_cast<int64_t>(-1));
    if (asc_ != 0) {
        std::fill_n(outdists, nq_ * k_, std::numeric_limits<float>::max());
    } else {
        std::fill_n(outdists, nq_ * k_, std::numeric_limits<float>::lowest());
    }
}

template <typename C, typename Pred>
void FaissTopkIvfRabitqFp32CpuKernel::RunQueries(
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
        Pred&& isSelected) {
    for (int64_t qidx = tid; qidx < nq_; qidx += tcnt) {
        size_t offset = blockOffset_[qidx];
        int64_t thisBlockNum = *(blocknums.GetSubTensorDim0(qidx));
        for (int64_t blkidx = 0; blkidx < thisBlockNum; blkidx++) {
            if (*(size.GetSubTensorDim0(offset + blkidx)) == 0) {
                continue;
            }
            auto flagPtr = opflag.GetSubTensorDim0(offset + blkidx);
            WAITING_FLAG_READY(*(flagPtr), TIMEOUT_CHECK_TICK, TIMEOUT_MS);
            ComputeQuery(
                    qidx,
                    offset + blkidx,
                    indists,
                    vmdists,
                    ids,
                    size,
                    outdists,
                    outlabels,
                    cmp,
                    isSelected);
        }
        Reorder(qidx, outdists, outlabels, cmp);
    }
}

template <typename C>
void FaissTopkIvfRabitqFp32CpuKernel::DoCompute(
        size_t tcnt,
        size_t tid,
        const Inputs& inputs,
        Outputs& outputs,
        C&& cmp) {
    KernelTensor<float> indists(inputs.indists);
    KernelTensor<float> vmdists(inputs.vmdists);
    KernelTensor<int64_t> ids(inputs.ids);
    KernelTensor<uint32_t> size(inputs.size);
    KernelTensor<int64_t> blocknums(inputs.blocknums);
    KernelTensor<uint16_t> opflag(inputs.opflag);
    KernelTensor<float> outdists(outputs.outdists);
    KernelTensor<int64_t> outlabels(outputs.outlabels);

    const bool negate = selNegate_ != 0;
    switch (selMode_) {
        case RABITQ_ID_FILTER_NONE:
            RunQueries(
                    tcnt,
                    tid,
                    indists,
                    vmdists,
                    ids,
                    size,
                    blocknums,
                    opflag,
                    outdists,
                    outlabels,
                    cmp,
                    [](int64_t) { return true; });
            break;
        case RABITQ_ID_FILTER_RANGE: {
            const int64_t lo = selAux0_;
            const int64_t hi = selAux1_;
            RunQueries(
                    tcnt,
                    tid,
                    indists,
                    vmdists,
                    ids,
                    size,
                    blocknums,
                    opflag,
                    outdists,
                    outlabels,
                    cmp,
                    [lo, hi, negate](int64_t id) {
                        const bool in = id >= lo && id < hi;
                        return negate ? !in : in;
                    });
            break;
        }
        case RABITQ_ID_FILTER_SORTED: {
            const int64_t* sorted = selSorted_;
            const int64_t n = selAux0_;
            RunQueries(
                    tcnt,
                    tid,
                    indists,
                    vmdists,
                    ids,
                    size,
                    blocknums,
                    opflag,
                    outdists,
                    outlabels,
                    cmp,
                    [sorted, n, negate](int64_t id) {
                        if (sorted == nullptr || n <= 0) {
                            return negate;
                        }
                        const bool hit =
                                std::binary_search(sorted, sorted + n, id);
                        return negate ? !hit : hit;
                    });
            break;
        }
        case RABITQ_ID_FILTER_BITMAP: {
            const uint8_t* bitmap = selBitmap_;
            const int64_t nbits = selAux0_;
            RunQueries(
                    tcnt,
                    tid,
                    indists,
                    vmdists,
                    ids,
                    size,
                    blocknums,
                    opflag,
                    outdists,
                    outlabels,
                    cmp,
                    [bitmap, nbits, negate](int64_t id) {
                        if (bitmap == nullptr) {
                            return negate;
                        }
                        if (id < 0 || id >= nbits) {
                            return negate;
                        }
                        const bool hit =
                                ((bitmap[id >> 3] >> (id & 7)) & 1) != 0;
                        return negate ? !hit : hit;
                    });
            break;
        }
        default:
            RunQueries(
                    tcnt,
                    tid,
                    indists,
                    vmdists,
                    ids,
                    size,
                    blocknums,
                    opflag,
                    outdists,
                    outlabels,
                    cmp,
                    [](int64_t) { return false; });
            break;
    }
}

template <typename C, typename Pred>
void FaissTopkIvfRabitqFp32CpuKernel::ComputeQuery(
        int64_t qidx,
        int64_t blkidx,
        KernelTensor<float>& indistsTensor,
        KernelTensor<float>& vmdistsTensor,
        KernelTensor<int64_t>& idsTensor,
        KernelTensor<uint32_t>& sizeTensor,
        KernelTensor<float>& outdistsTensor,
        KernelTensor<int64_t>& outlabelsTensor,
        C&& cmp,
        Pred&& isSelected) {
    float* indists = indistsTensor.GetSubTensorDim0(blkidx);
    float* vmdists = vmdistsTensor.GetSubTensorDim0(blkidx);
    // Each block stores a device pointer to that list's int64 ids, not the
    // ids themselves. Indexing the pointer table reads neighboring metadata.
    int64_t* idSlot = idsTensor.GetSubTensorDim0(blkidx);
    uint32_t* size = sizeTensor.GetSubTensorDim0(blkidx);
    float* outdists = outdistsTensor.GetSubTensorDim0(qidx);
    int64_t* outlabel = outlabelsTensor.GetSubTensorDim0(qidx);

    int64_t ntotal = static_cast<int64_t>(*size);
    if (ntotal <= 0 || idSlot == nullptr || *idSlot == 0) {
        return;
    }
    int64_t* id = reinterpret_cast<int64_t*>(static_cast<uintptr_t>(*idSlot));
    int64_t idx = 0;

    int64_t burstSize = ntotal / burstLen_;
    for (int64_t i = 0; i < burstSize; ++i) {
        if (!cmp(outdists[0], vmdists[i * 2])) {
            idx += burstLen_;
            continue;
        }
        for (int64_t j = 0; j < burstLen_ && idx < ntotal; ++j, ++idx) {
            const int64_t candId = *(id + idx);
            if (!isSelected(candId)) {
                continue;
            }
            if (cmp(outdists[0], indists[idx])) {
                outdists[0] = indists[idx];
                outlabel[0] = candId;
                UpdateHeap(outdists, outlabel, k_, 0, cmp);
            }
        }
    }
    while (idx < ntotal) {
        const int64_t candId = *(id + idx);
        if (isSelected(candId) && cmp(outdists[0], indists[idx])) {
            outdists[0] = indists[idx];
            outlabel[0] = candId;
            UpdateHeap(outdists, outlabel, k_, 0, cmp);
        }
        ++idx;
    }
}

template <typename C>
void FaissTopkIvfRabitqFp32CpuKernel::Reorder(
        int64_t qidx,
        KernelTensor<float>& outdistsTensor,
        KernelTensor<int64_t>& outlabelsTensor,
        C&& cmp) {
    float* outdists = outdistsTensor.GetSubTensorDim0(qidx);
    int64_t* outlabel = outlabelsTensor.GetSubTensorDim0(qidx);
    for (int64_t i = k_ - 1; i >= 1; --i) {
        std::swap(outdists[0], outdists[i]);
        std::swap(outlabel[0], outlabel[i]);
        UpdateHeap(outdists, outlabel, i, 0, cmp);
    }
}

REGISTER_CPU_KERNEL(TOPK_IVF_RABITQ_FP32, FaissTopkIvfRabitqFp32CpuKernel);
} // namespace aicpu
