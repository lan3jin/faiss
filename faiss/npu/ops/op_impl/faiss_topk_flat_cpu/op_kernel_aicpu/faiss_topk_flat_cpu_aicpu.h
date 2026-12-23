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

#ifndef AICPU_FAISS_TOPK_FLAT_CPU_KERNEL_H
#define AICPU_FAISS_TOPK_FLAT_CPU_KERNEL_H

#include <arm_fp16.h>
#include <sys/time.h>

#include <cstdint>
#include <utility>
#include <vector>

#include "common/kernel_tensor.h"
#include "cpu_kernel.h"

namespace aicpu {
// 每个 AICPU 线程一份、跨 query/block 复用的工作区。
// 与堆实现不同，这里不再逐候选做 sift-down，而是把 (距离, 槽位) 打包成
// uint64 后交给无比较器的 std::sort（PR 523 的 packed introsort 思路）。
template <typename T>
struct TopkBlockScratch {
    // stage two 的 (burst 距离, burst 页内下标)，按 cmp 降序排列
    std::vector<std::pair<float16_t, int64_t>> bursts;
    // 打包排序工作区
    std::vector<uint64_t> packed;
    std::vector<float16_t> packDists;
    std::vector<T> packLabels;
    std::vector<std::pair<float16_t, int64_t>> burstsTmp;
};

class FaissTopkFlatCpuKernel : public CpuKernel {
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
    FaissTopkFlatCpuKernel() = default;

    ~FaissTopkFlatCpuKernel() override = default;

    uint32_t Compute(CpuKernelContext& ctx) override;

   private:
    uint32_t GetInOutAndCheck(
            const CpuKernelContext& ctx,
            Inputs& inputs,
            Outputs& outputs) const;

    uint32_t CheckInputShapes(const Inputs& inputs);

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
    void ReorderLastBlock(
            float16_t* outdists,
            T* outlabel,
            TopkBlockScratch<T>& scratch,
            C&& cmp);

    // 用 (距离键, 槽位) 打包成 uint64 的无比较器排序直接产出 cmp 降序结果
    // （funcLess -> 距离降序；funcGreater -> 距离升序）。
    template <typename T>
    void ReorderLastBlockPacked(
            float16_t* outdists,
            T* outlabel,
            bool keepSmallest,
            TopkBlockScratch<T>& scratch);

    // 同上，但排序对象是 stage two 的 (burst 距离, burst 页内下标) 列表
    template <typename T>
    void SortBurstsPacked(
            std::vector<std::pair<float16_t, int64_t>>& bursts,
            bool keepSmallest,
            TopkBlockScratch<T>& scratch);

    template <typename T, typename C>
    void UpdateTopkHeap(float16_t* dists, T* labels, int64_t len, C&& cmp);

    // Stride 2: interleaved burst extrema/labels; stride 1: contiguous
    // distances.
    template <int Stride, typename T, typename C>
    void SelectCandidates(
            const float16_t* vmdists,
            int64_t count,
            int64_t baseOffset,
            float16_t* dists,
            T* labels,
            C&& cmp);

    template <typename T, typename C>
    void ComputeBlock(
            size_t n,
            int64_t blockIdx,
            KernelTensor<float16_t>& indistsTensor,
            KernelTensor<float16_t>& vmdistsTensor,
            KernelTensor<uint32_t>& sizeTensor,
            KernelTensor<float16_t>& outdistsTensor,
            KernelTensor<T>& outlabelsTensor,
            TopkBlockScratch<T>& scratch,
            bool reorder,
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
    bool usePackedReorder_ = true;
    bool usePackedBurstSort_ = true;

    DataType labelType_ = DT_INT64;
};
} // namespace aicpu
#endif
