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

#ifndef ASCENDC_OP_HOST_OP_HOST_COMMON_H
#define ASCENDC_OP_HOST_OP_HOST_COMMON_H

#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace Utils {
constexpr uint32_t CUBE_ALIGN = 16;
constexpr uint32_t KB = 1024;

template <typename T>
constexpr auto Min(T a, T b) -> decltype(a) {
    return a < b ? a : b;
}

template <typename T>
constexpr auto Max(T a, T b) -> decltype(a) {
    return a > b ? a : b;
}

template <typename U, typename V>
constexpr auto DivUp(U a, V b) -> decltype(a + b) {
    return ((a + b - 1) / b);
}

template <typename U, typename V>
constexpr auto RoundUp(U a, V b) -> decltype(a + b) {
    return DivUp(a, b) * b;
}
} // namespace Utils

namespace ge {
ge::graphStatus ShapeCheck(
        gert::InferShapeContext* context,
        const std::vector<size_t>& inputDimShape,
        const std::vector<size_t>& outputDimShape);

ge::graphStatus DataTypeCheck(
        gert::InferDataTypeContext* context,
        const std::vector<ge::DataType>& inputDataType,
        const std::vector<ge::DataType>& outputDataType);
} // namespace ge
#endif // ASCENDC_OP_HOST_OP_HOST_COMMON_H
