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
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#include <arm_neon.h>
#endif
#include "cpu_kernel.h"
#include "cpu_kernel_utils.h"

#include "common/kernel_shared_def.h"
#include "common/kernel_tensor.h"
#include "common/kernel_utils.h"
#include "faiss_topk_flat_cpu_aicpu.h"

namespace {
const char* TOPK_FLAT = "FaissTopkFlatCpu";

// stage two 里对 TopK burst 的软件预取提前量（单位：条 burst）。
// TopK burst 按距离降序排列，地址落点随机；每条 burst 64×fp16 = 128B。
constexpr int64_t PREFETCH_DIST = 4;

// 打包排序开关在 attrs[7] 中的位偏移（attrs[7] 低 16 位仍是 quickTopk）。
// 不改 attr 槽位数量，避免 host / .om 之间的版本偏差。
constexpr int64_t FLAG_SHIFT_PACKED_REORDER = 32;
constexpr int64_t FLAG_SHIFT_PACKED_BURST_SORT = 33;

// fp16 位型 -> 单调递增的 uint16 键（总序：-inf < ... < -0 < +0 < ... <
// +inf）， 使无比较器的整数排序等价于按 fp16 数值排序。
inline uint16_t fp16OrderKey(float16_t value) {
    uint16_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x8000u) ? static_cast<uint16_t>(~bits)
                            : static_cast<uint16_t>(bits | 0x8000u);
}

inline uint32_t orderKey(float16_t value, bool keepSmallest) {
    const uint16_t key = fp16OrderKey(value);
    return keepSmallest ? key : static_cast<uint16_t>(0xffffu - key);
}
} // namespace

namespace aicpu {
uint32_t FaissTopkFlatCpuKernel::Compute(CpuKernelContext& ctx) {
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

    UpdateOutputsShape(outputs);

    if (pageIdx_ == 0) {
        if (labelType_ == DT_INT64) {
            InitTopkHeap<int64_t>(outputs);
        } else if (labelType_ == DT_UINT16) {
            InitTopkHeap<uint16_t>(outputs);
        } else if (labelType_ == DT_UINT32) {
            InitTopkHeap<uint32_t>(outputs);
        } else {
            KERNEL_LOG_ERROR("Invalid datatype");
        }
    }

    auto funcLess = [](const float16_t a, const float16_t b) -> bool {
        return a < b;
    };
    auto funcGreater = [](const float16_t a, const float16_t b) -> bool {
        return a > b;
    };

    auto computeFunc = [&](size_t start, size_t end) {
        if (asc_ != 0) {
            // put greatest one to top of heap
            if (labelType_ == DT_INT64) {
                DoCompute<int64_t>(start, end, inputs, outputs, funcGreater);
            } else if (labelType_ == DT_UINT16) {
                DoCompute<uint16_t>(start, end, inputs, outputs, funcGreater);
            } else if (labelType_ == DT_UINT32) {
                DoCompute<uint32_t>(start, end, inputs, outputs, funcGreater);
            } else {
                KERNEL_LOG_ERROR("Invalid datatype");
            }
        } else {
            // put least one to top of heap
            if (labelType_ == DT_INT64) {
                DoCompute<int64_t>(start, end, inputs, outputs, funcLess);
            } else if (labelType_ == DT_UINT16) {
                DoCompute<uint16_t>(start, end, inputs, outputs, funcLess);
            } else if (labelType_ == DT_UINT32) {
                DoCompute<uint32_t>(start, end, inputs, outputs, funcLess);
            } else {
                KERNEL_LOG_ERROR("Invalid datatype");
            }
        }
    };
#ifdef AICPU_UTEST
    computeFunc(0, nq_);
#else
    const uint32_t cpuNum = CpuKernelUtils::GetCPUNum(ctx);
    if (nq_ == 1) {
        computeFunc(0, 1);
        return KERNEL_STATUS_OK;
    }
    uint32_t core = std::min({cpuNum, static_cast<uint32_t>(nq_)});
    int64_t perUnitSize = (nq_ + core - 1) / core;
    CpuKernelUtils::ParallelFor(ctx, nq_, perUnitSize, computeFunc);
#endif

    return KERNEL_STATUS_OK;
}

uint32_t FaissTopkFlatCpuKernel::GetInOutAndCheck(
        const CpuKernelContext& ctx,
        Inputs& inputs,
        Outputs& outputs) const {
    KERNEL_LOG_INFO("FaissTopkFlatCpuKernel GetInOutAndCheck begin");

    inputs.indists = ctx.Input(INPUT_NUM0);
    inputs.vmdists = ctx.Input(INPUT_NUM1);
    inputs.size = ctx.Input(INPUT_NUM2);
    inputs.opflag = ctx.Input(INPUT_NUM3);
    inputs.attr = ctx.Input(INPUT_NUM4);
    outputs.outdists = ctx.Output(INPUT_NUM0);
    outputs.outlabels = ctx.Output(INPUT_NUM1);

    KERNEL_CHECK_NULLPTR(
            inputs.indists,
            KERNEL_STATUS_PARAM_INVALID,
            "Get input[0], name[indists] failed");
    KERNEL_CHECK_NULLPTR(
            inputs.vmdists,
            KERNEL_STATUS_PARAM_INVALID,
            "Get input[1], name[vmdists] failed");
    KERNEL_CHECK_NULLPTR(
            inputs.size,
            KERNEL_STATUS_PARAM_INVALID,
            "Get input[2], name[size] failed");
    KERNEL_CHECK_NULLPTR(
            inputs.opflag,
            KERNEL_STATUS_PARAM_INVALID,
            "Get input[3], name[opflag] failed");
    KERNEL_CHECK_NULLPTR(
            inputs.attr,
            KERNEL_STATUS_PARAM_INVALID,
            "Get input[4], name[attr] failed");
    KERNEL_CHECK_NULLPTR(
            outputs.outdists,
            KERNEL_STATUS_PARAM_INVALID,
            "Get output[0], name[outdists] failed");
    KERNEL_CHECK_NULLPTR(
            outputs.outlabels,
            KERNEL_STATUS_PARAM_INVALID,
            "Get output[1], name[outlabels] failed");

    KERNEL_LOG_INFO(
            "Shape of input[0][indists] is %s",
            ShapeToString(inputs.indists->GetTensorShape()->GetDimSizes())
                    .c_str());
    KERNEL_LOG_INFO(
            "Shape of input[1][vmdists] is %s",
            ShapeToString(inputs.vmdists->GetTensorShape()->GetDimSizes())
                    .c_str());
    KERNEL_LOG_INFO(
            "Shape of input[2][size] is %s",
            ShapeToString(inputs.size->GetTensorShape()->GetDimSizes())
                    .c_str());
    KERNEL_LOG_INFO(
            "Shape of input[3][opflag] is %s",
            ShapeToString(inputs.opflag->GetTensorShape()->GetDimSizes())
                    .c_str());
    KERNEL_LOG_INFO(
            "Shape of input[4][attr] is %s",
            ShapeToString(inputs.attr->GetTensorShape()->GetDimSizes())
                    .c_str());

    return KERNEL_STATUS_OK;
}

uint32_t FaissTopkFlatCpuKernel::CheckInputShapes(const Inputs& inputs) {
    KERNEL_LOG_INFO("FaissTopkFlatCpuKernel CheckInputShapes begin");

    auto shapeIndists = inputs.indists->GetTensorShape();
    auto shapeVmdists = inputs.vmdists->GetTensorShape();
    auto shapeSize = inputs.size->GetTensorShape();
    auto shapeOpflag = inputs.opflag->GetTensorShape();
    auto shapeAttr = inputs.attr->GetTensorShape();

    KERNEL_CHECK_TRUE(
            shapeIndists->GetDims() == INPUT_NUM3,
            KERNEL_STATUS_PARAM_INVALID,
            "Dims of input[0][indists] must be 3");
    KERNEL_CHECK_TRUE(
            shapeVmdists->GetDims() == INPUT_NUM3,
            KERNEL_STATUS_PARAM_INVALID,
            "Dims of input[0][vmdists] must be 3");
    KERNEL_CHECK_TRUE(
            shapeSize->GetDims() == INPUT_NUM3,
            KERNEL_STATUS_PARAM_INVALID,
            "Dims of input[0][size] must be 3");
    KERNEL_CHECK_TRUE(
            shapeOpflag->GetDims() == INPUT_NUM3,
            KERNEL_STATUS_PARAM_INVALID,
            "Dims of input[0][opflag] must be 3");
    KERNEL_CHECK_TRUE(
            shapeAttr->GetDims() == INPUT_NUM1,
            KERNEL_STATUS_PARAM_INVALID,
            "Dims of input[0][attr] must be 1");

    auto nq0 = shapeIndists->GetDimSize(INPUT_NUM1);
    auto nq1 = shapeVmdists->GetDimSize(INPUT_NUM1);
    KERNEL_CHECK_TRUE(
            nq0 == nq1,
            KERNEL_STATUS_PARAM_INVALID,
            "Nq of inputs must be same");
    nq_ = nq0;

    auto coreNum0 = shapeSize->GetDimSize(INPUT_NUM1);

    coreNum_ = coreNum0;

    flagSize_ = shapeOpflag->GetDimSize(INPUT_NUM2);

    auto attrCount = shapeAttr->GetDimSize(INPUT_NUM0);
    KERNEL_CHECK_TRUE(
            attrCount == TOPK_FLAT_ATTR_IDX_COUNT,
            KERNEL_STATUS_PARAM_INVALID,
            "Num of attrs must be %d",
            TOPK_FLAT_ATTR_IDX_COUNT);

    auto attr = static_cast<int64_t*>(inputs.attr->GetData());
    asc_ = *(attr + TOPK_FLAT_ATTR_ASC_IDX);
    k_ = *(attr + TOPK_FLAT_ATTR_K_IDX);
    burstLen_ = *(attr + TOPK_FLAT_ATTR_BURST_LEN_IDX);
    blockNum_ = *(attr + TOPK_FLAT_ATTR_BLOCK_NUM_IDX);
    pageIdx_ = *(attr + TOPK_FLAT_ATTR_PAGE_IDX);
    pageNum_ = *(attr + TOPK_FLAT_ATTR_PAGE_NUM_IDX);
    pageSize_ = *(attr + TOPK_FLAT_ATTR_PAGE_SIZE_IDX);
    // attrs[7] 低 16 位仍是 quickTopk，高位携带 host 侧的打包排序开关
    const int64_t quickAttr = *(attr + TOPK_FLAT_ATTR_QUICK_HEAP);
    quickTopk_ = quickAttr & 0xffff;
    blockSize_ = *(attr + TOPK_FLAT_ATTR_BLOCK_SIZE);
    usePackedReorder_ = ((quickAttr >> FLAG_SHIFT_PACKED_REORDER) & 1) != 0;
    usePackedBurstSort_ =
            ((quickAttr >> FLAG_SHIFT_PACKED_BURST_SORT) & 1) != 0;

    KERNEL_CHECK_TRUE(
            k_ > 0 && burstLen_ > 0 && asc_ >= 0 && blockNum_ > 0,
            KERNEL_STATUS_PARAM_INVALID,
            "Value of asc, k, bustLen, blockNum must ge 0");
    KERNEL_CHECK_TRUE(
            pageIdx_ >= 0 && pageNum_ > pageIdx_ && pageSize_ >= 0,
            KERNEL_STATUS_PARAM_INVALID,
            "Value of pageIdx, pageNum, pageSize is invalid");

    return KERNEL_STATUS_OK;
}

void FaissTopkFlatCpuKernel::UpdateOutputsShape(Outputs& outputs) {
    KERNEL_LOG_INFO("FaissTopkFlatCpuKernel UpdateOutputsShape begin");

    auto shapeOutdists = outputs.outdists->GetTensorShape();
    std::vector<int64_t> dimOutdists;
    dimOutdists.push_back(nq_);
    dimOutdists.push_back(k_);
    shapeOutdists->SetDimSizes(dimOutdists);

    auto shapeOutlabels = outputs.outlabels->GetTensorShape();
    std::vector<int64_t> dimOutlabels;
    dimOutlabels.push_back(nq_);
    dimOutlabels.push_back(k_);
    shapeOutlabels->SetDimSizes(dimOutlabels);

    labelType_ = outputs.outlabels->GetDataType();
}

template <typename T, typename C>
void FaissTopkFlatCpuKernel::UpdateTopkHeap(
        float16_t* dists,
        T* labels,
        int64_t len,
        C&& cmp) {
    const float16_t value = dists[0];
    const T label = labels[0];
    int64_t index = 0;
    while (2 * index + 1 < len) {
        int64_t child = 2 * index + 1;
        // Preserve the existing left-first comparison, including ties.
        int64_t next = cmp(dists[child], value) ? child : index;
        if (child + 1 < len &&
            cmp(dists[child + 1], next == index ? value : dists[child])) {
            next = child + 1;
        }
        if (next == index) {
            break;
        }
        dists[index] = dists[next];
        labels[index] = labels[next];
        index = next;
    }
    dists[index] = value;
    labels[index] = label;
}

// Stride 2: interleaved burst extrema/labels; stride 1: contiguous distances.
template <int Stride, typename T, typename C>
void FaissTopkFlatCpuKernel::SelectCandidates(
        const float16_t* vmdists,
        int64_t count,
        int64_t baseOffset,
        float16_t* dists,
        T* labels,
        C&& cmp) {
    const auto* burstLabels = reinterpret_cast<const uint16_t*>(vmdists);
    int64_t i = 0;
    for (; i + 8 <= count; i += 8) {
        // The threshold only improves as candidates enter the heap. A
        // rejected candidate cannot become eligible later in this group.
        const float16_t threshold = dists[0];
        uint32_t mask = 0;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        const float16x8_t values = vreinterpretq_f16_u16(
                Stride == 2 ? vld2q_u16(burstLabels + i * 2).val[0]
                            : vld1q_u16(burstLabels + i));
        const float32x4_t limit = vdupq_n_f32(static_cast<float>(threshold));
        const float32x4_t low = vcvt_f32_f16(vget_low_f16(values));
        const float32x4_t high = vcvt_f32_f16(vget_high_f16(values));
        const uint32x4_t lowMask =
                cmp(0.0f, 1.0f) ? vcgtq_f32(low, limit) : vcgtq_f32(limit, low);
        const uint32x4_t highMask = cmp(0.0f, 1.0f) ? vcgtq_f32(high, limit)
                                                    : vcgtq_f32(limit, high);
        const uint16x8_t candidates =
                vcombine_u16(vmovn_u32(lowMask), vmovn_u32(highMask));
        const uint16x8_t bits = {1, 2, 4, 8, 16, 32, 64, 128};
        mask = vaddvq_u16(vandq_u16(candidates, bits));
#else
        for (int lane = 0; lane < 8; ++lane) {
            mask |= static_cast<uint32_t>(
                            cmp(threshold, vmdists[(i + lane) * Stride]))
                    << lane;
        }
#endif
        while (mask != 0) {
            const int lane = __builtin_ctz(mask);
            mask &= mask - 1;
            const int64_t candidate = i + lane;
            if (cmp(dists[0], vmdists[candidate * Stride])) {
                dists[0] = vmdists[candidate * Stride];
                labels[0] = static_cast<T>(
                        baseOffset +
                        (Stride == 2 ? candidate * burstLen_ +
                                         burstLabels[candidate * 2 + 1]
                                     : candidate));
                UpdateTopkHeap<T>(dists, labels, k_, cmp);
            }
        }
    }
    for (; i < count; ++i) {
        if (cmp(dists[0], vmdists[i * Stride])) {
            dists[0] = vmdists[i * Stride];
            labels[0] = static_cast<T>(
                    baseOffset +
                    (Stride == 2 ? i * burstLen_ + burstLabels[i * 2 + 1] : i));
            UpdateTopkHeap<T>(dists, labels, k_, cmp);
        }
    }
}

template <typename T, typename C>
void FaissTopkFlatCpuKernel::ReorderLastBlock(
        float16_t* outdists,
        T* outlabel,
        TopkBlockScratch<T>& scratch,
        C&& cmp) {
    if (usePackedReorder_) {
        // asc_ != 0 对应 funcGreater（保留最小的 k 个，输出距离升序）；
        // asc_ == 0 对应 funcLess（保留最大的 k 个，输出距离降序）。
        ReorderLastBlockPacked<T>(outdists, outlabel, asc_ != 0, scratch);
        return;
    }
    for (int64_t i = k_ - 1; i >= 1; --i) {
        std::swap(outdists[0], outdists[i]);
        std::swap(outlabel[0], outlabel[i]);
        UpdateTopkHeap<T, C>(outdists, outlabel, i, cmp);
    }
}

template <typename T>
void FaissTopkFlatCpuKernel::ReorderLastBlockPacked(
        float16_t* outdists,
        T* outlabel,
        bool keepSmallest,
        TopkBlockScratch<T>& scratch) {
    const int64_t n = k_;
    if (n <= 1) {
        return;
    }
    auto& packed = scratch.packed;
    packed.resize(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        // 高 32 位是距离键（升序即输出顺序），低 32
        // 位是原槽位（保证并列时确定）。
        packed[i] = (static_cast<uint64_t>(orderKey(outdists[i], keepSmallest))
                     << 32) |
                static_cast<uint64_t>(static_cast<uint32_t>(i));
    }
    // 键里已经编码了全部顺序信息，因此不需要比较器（也就没有函数对象间接调用）。
    std::sort(packed.begin(), packed.end());

    auto& distCopy = scratch.packDists;
    auto& labelCopy = scratch.packLabels;
    distCopy.assign(outdists, outdists + n);
    labelCopy.assign(outlabel, outlabel + n);
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t slot = static_cast<uint32_t>(packed[i] & 0xffffffffu);
        outdists[i] = distCopy[slot];
        outlabel[i] = labelCopy[slot];
    }
}

template <typename T>
void FaissTopkFlatCpuKernel::SortBurstsPacked(
        std::vector<std::pair<float16_t, int64_t>>& bursts,
        bool keepSmallest,
        TopkBlockScratch<T>& scratch) {
    const int64_t n = static_cast<int64_t>(bursts.size());
    if (n <= 1) {
        return;
    }
    auto& packed = scratch.packed;
    packed.resize(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        packed[i] =
                (static_cast<uint64_t>(orderKey(bursts[i].first, keepSmallest))
                 << 32) |
                static_cast<uint64_t>(static_cast<uint32_t>(i));
    }
    std::sort(packed.begin(), packed.end());

    auto& tmp = scratch.burstsTmp;
    tmp.assign(bursts.begin(), bursts.end());
    for (int64_t i = 0; i < n; ++i) {
        bursts[i] = tmp[packed[i] & 0xffffffffu];
    }
}

template <typename T, typename C>
void FaissTopkFlatCpuKernel::DoCompute(
        size_t start,
        size_t end,
        const Inputs& inputs,
        Outputs& outputs,
        C&& cmp) {
    KernelTensor<float16_t> indists(inputs.indists);
    KernelTensor<float16_t> vmdists(inputs.vmdists);
    KernelTensor<uint32_t> size(inputs.size);
    KernelTensor<uint16_t> opflag(inputs.opflag);

    KernelTensor<float16_t> outdists(outputs.outdists);
    KernelTensor<T> outlabels(outputs.outlabels);

    // 复用同一份 scratch（每个线程一条，跨 query/block 复用），避免在循环里
    // 反复 malloc/realloc。bursts 预留 k_ 后 emplace_back 不再扩容；打包排序
    // 工作区由 resize/assign 按需增长后即保持容量。
    TopkBlockScratch<T> scratch;
    scratch.bursts.reserve(static_cast<size_t>(k_));
    scratch.burstsTmp.reserve(static_cast<size_t>(k_));
    scratch.packed.reserve(static_cast<size_t>(k_));
    scratch.packDists.reserve(static_cast<size_t>(k_));
    scratch.packLabels.reserve(static_cast<size_t>(k_));

    for (int64_t i = 0; i < blockNum_; i++) {
        auto flagPtr = opflag.GetSubTensorDim0(i);
        for (int64_t j = 0; j < coreNum_; j++) {
            WAITING_FLAG_READY(
                    *(flagPtr + j * flagSize_), TIMEOUT_CHECK_TICK, TIMEOUT_MS);
        }
        bool reorder =
                (pageIdx_ + 1 == pageNum_ &&
                 i + 1 == blockNum_); // reorder only last page and last block
        for (size_t j = start; j < end; j++) {
            ComputeBlock<T, C>(
                    j,
                    i,
                    indists,
                    vmdists,
                    size,
                    outdists,
                    outlabels,
                    scratch,
                    reorder,
                    cmp);
        }
    }
}

template <typename T>
void FaissTopkFlatCpuKernel::InitTopkHeap(Outputs& outputs) const {
    uint16_t* outdists = static_cast<uint16_t*>(outputs.outdists->GetData());
    T* outlabels = static_cast<T*>(outputs.outlabels->GetData());
    // Set initial outlables vaule -1
    std::fill_n(outlabels, nq_ * k_, 0xffffffffffffffff);
    if (asc_ != 0) {
        std::fill_n(outdists, nq_ * k_, 0x7bff);
    } else {
        std::fill_n(outdists, nq_ * k_, 0xfbff);
    }
}

template <typename T, typename C>
void FaissTopkFlatCpuKernel::ComputeBlock(
        size_t n,
        int64_t blockIdx,
        KernelTensor<float16_t>& indistsTensor,
        KernelTensor<float16_t>& vmdistsTensor,
        KernelTensor<uint32_t>& sizeTensor,
        KernelTensor<float16_t>& outdistsTensor,
        KernelTensor<T>& outlabelsTensor,
        TopkBlockScratch<T>& scratch,
        bool reorder,
        C&& cmp) {
    float16_t* indists = indistsTensor.GetSubTensorDim1(blockIdx, n);
    float16_t* vmdists = vmdistsTensor.GetSubTensorDim1(blockIdx, n);
    uint32_t* size = sizeTensor.GetSubTensorDim0(blockIdx);
    float16_t* outdists = outdistsTensor.GetSubTensorDim0(n);
    T* outlabel = outlabelsTensor.GetSubTensorDim0(n);

    int64_t baseOffset = blockIdx * blockSize_;
    int64_t ntotal = static_cast<int64_t>(*size);
    int64_t idx = 0;
    int64_t burstIdx = 0;
    int64_t burstSize = ntotal / burstLen_;
    int64_t totalBaseoffset = pageIdx_ * pageSize_ + baseOffset;

    if (!quickTopk_) {
        for (int64_t i = burstIdx; i < burstSize; ++i) {
            if (!cmp(outdists[0], vmdists[i * 2])) { // vmdists[i*2] is dists,
                                                     // vmdists[i*2+1] is label
                // skip one burst
                idx += burstLen_;
                continue;
            }
            for (int64_t j = 0; j < burstLen_ && idx < ntotal; ++j, ++idx) {
                if (cmp(outdists[0], indists[idx])) {
                    outdists[0] = indists[idx];
                    outlabel[0] = static_cast<T>(
                            baseOffset + idx + pageIdx_ * pageSize_);
                    UpdateTopkHeap<T, C>(outdists, outlabel, k_, cmp);
                }
            }
        }
    } else {
        // Stage one : update heap by vcmin/vcmax
        SelectCandidates<2, T, C>(
                vmdists, burstSize, totalBaseoffset, outdists, outlabel, cmp);

        // Stage two:update heap by Topk burst
        if (blockIdx + 1 == blockNum_) {
            int64_t pageOffset = pageIdx_ * pageSize_;
            int64_t blockOffset = 0;
            int64_t currentIdx = 0;

            // H2: 复用调用方传入的 scratch，避免每条 query 都构造/扩容一次
            // std::vector。
            auto& topkBurstIdx = scratch.bursts;
            topkBurstIdx.clear();
            std::pair<int64_t, int64_t> currentPostion;

            for (int i = 0; i < k_; ++i) {
                currentIdx = static_cast<int64_t>(outlabel[i]) - pageOffset;
                if (currentIdx >= 0) {
                    topkBurstIdx.emplace_back(outdists[i], currentIdx);
                }
            }
            // 按 cmp 降序（asc_==0 -> 距离降序；asc_!=0 -> 距离升序）
            const bool keepSmallest = (asc_ != 0);
            if (usePackedBurstSort_) {
                SortBurstsPacked<T>(topkBurstIdx, keepSmallest, scratch);
            } else {
                // H2: 比较器改为按 const 引用收参数，避免每次比较拷贝 16 字节。
                std::sort(
                        topkBurstIdx.begin(),
                        topkBurstIdx.end(),
                        [&cmp](const std::pair<float16_t, int64_t>& p1,
                               const std::pair<float16_t, int64_t>& p2)
                                -> bool { return cmp(p2.first, p1.first); });
            }

            // The first vaule is BlockIdx, the second vaule BurstIdx
            for (size_t i = 0; i < topkBurstIdx.size(); ++i) {
                // H1: 后面第 PREFETCH_DIST 条 burst 的地址与当前无关（按距离
                // 降序，落点随机），提前把它的 128B（64×fp16 = 2 条 cache
                // line）拉进 cache。单条处理耗时约 200ns 量级，提前 4 条
                // （≈800ns）才有足够余量盖住访存延迟。
                if (i + PREFETCH_DIST < topkBurstIdx.size()) {
                    const int64_t aheadIdx = i + PREFETCH_DIST;
                    const int64_t aheadOffsetInBlock =
                            topkBurstIdx[aheadIdx].second % blockSize_;
                    float16_t* aheadSrc = indistsTensor.GetSubTensorDim1(
                            topkBurstIdx[aheadIdx].second / blockSize_, n);
                    const int64_t aheadBurst =
                            (aheadOffsetInBlock / burstLen_) * burstLen_;
                    __builtin_prefetch(aheadSrc + aheadBurst);
                    __builtin_prefetch(aheadSrc + aheadBurst + 32);
                }
                // Idx in current block
                blockOffset = topkBurstIdx[i].second % blockSize_;
                // blockIdx in current page
                currentPostion.first = topkBurstIdx[i].second / blockSize_;
                // burst in current block
                currentPostion.second = blockOffset / burstLen_;

                float16_t* indistsSrc =
                        indistsTensor.GetSubTensorDim1(currentPostion.first, n);

                if (!cmp(outdists[0], topkBurstIdx[i].first)) {
                    break;
                }
                // Reset the vcmin/vcmax to avoid update heap twice
                indistsSrc[blockOffset] = outdists[0];
                blockOffset = topkBurstIdx[i].second - blockOffset;
                currentIdx = currentPostion.second * burstLen_;
                SelectCandidates<1, T, C>(
                        indistsSrc + currentIdx,
                        burstLen_,
                        pageOffset + blockOffset + currentIdx,
                        outdists,
                        outlabel,
                        cmp);
            }
        }
        idx = burstSize * burstLen_;
    }
    // process tail data
    while (idx < ntotal) {
        if (cmp(outdists[0], indists[idx])) {
            outdists[0] = indists[idx];
            outlabel[0] =
                    static_cast<T>(baseOffset + idx + pageIdx_ * pageSize_);
            UpdateTopkHeap<T, C>(outdists, outlabel, k_, cmp);
        }
        ++idx;
    }
    // reorder dist result in last block
    if (reorder) {
        ReorderLastBlock<T, C>(outdists, outlabel, scratch, cmp);
    }
}

REGISTER_CPU_KERNEL(TOPK_FLAT, FaissTopkFlatCpuKernel);
} // namespace aicpu
