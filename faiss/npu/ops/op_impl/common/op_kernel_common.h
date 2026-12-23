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

// 修改 kernel_src_copy 将此头文件复制到 tbe/ascendc
#ifndef ASCENDC_OP_KERNEL_COMMON_H
#define ASCENDC_OP_KERNEL_COMMON_H

#ifndef ALLOC_LOCAL_TENSOR
#define ALLOC_LOCAL_TENSOR(localTensor, TensorSize, TensorDtype, position) \
    TBuf<QuePosition::position> localTensor##Buf;                          \
    pipe.InitBuffer(localTensor##Buf, (TensorSize) * sizeof(TensorDtype)); \
    auto(localTensor) = localTensor##Buf.Get<TensorDtype>()
#endif

namespace Utils {
constexpr uint32_t CUBE_ALIGN = 16;
constexpr uint32_t BURST_BLOCK_RATIO = 2;
constexpr uint32_t MASK_BLOCK_OFFSET_IDX = 1;
constexpr uint32_t MASK_LEN_IDX = 2;
constexpr uint32_t MASK_FLAG_IDX = 3;
constexpr uint32_t MASK_BIT_NUM = 8;
constexpr uint64_t VIC_HALF_FULL_MASK = 128;
constexpr half HALF_MAX = 65504.0;
constexpr half HALF_MIN = -65504.0;
constexpr uint32_t SELECT_REPEAT_TIME =
        224; // 要求<=255(uint8_t)，且是32B的整数倍
constexpr uint32_t BLOCK_HALF_NUM = 16;
constexpr uint32_t ALIGN_16 = 16;

template <typename U, typename V>
__aicore__ constexpr auto DivUp(U a, V b) -> decltype(a + b) {
    return ((a + b - 1) / b);
}

template <typename U, typename V>
__aicore__ constexpr auto RoundUp(U a, V b) -> decltype(a + b) {
    return DivUp(a, b) * b;
}

template <typename T>
__aicore__ constexpr auto Min(T a, T b) -> decltype(a) {
    return a < b ? a : b;
}

template <typename T>
__aicore__ inline auto Max(T a, T b) -> decltype(a) {
    return (a > b) ? a : b;
}
} // namespace Utils

#endif // ASCENDC_OP_KERNEL_COMMON_H
