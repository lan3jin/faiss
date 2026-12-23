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

#include "op_host/op_host_common.h"

namespace ge {
ge::graphStatus ShapeCheck(
        gert::InferShapeContext* context,
        const std::vector<size_t>& inputDimShape,
        const std::vector<size_t>& outputDimShape) {
    if (context == nullptr) {
        return GRAPH_FAILED;
    }

    // 获取算子的输入个数
    size_t inputNums = context->GetComputeNodeInputNum();
    // 检查输入Tensor个数是否正确
    if (inputNums != inputDimShape.size()) {
        return GRAPH_FAILED;
    }
    // 遍历检查输入Tensor的shape
    for (size_t i = 0; i < inputNums; ++i) {
        if ((context->GetInputShape(i) == nullptr) ||
            (context->GetInputShape(i)->GetDimNum() != inputDimShape[i])) {
            return GRAPH_FAILED;
        }
    }

    // 检查输出Tensor个数是否正确
    size_t outputNums = context->GetComputeNodeOutputNum();
    if (outputNums != outputDimShape.size()) {
        return GRAPH_FAILED;
    }
    // 遍历检查输出Tensor的shape
    // context->GetOutputShape(i)->GetDimNum()输出全是0
    return GRAPH_SUCCESS;
}

ge::graphStatus DataTypeCheck(
        gert::InferDataTypeContext* context,
        const std::vector<ge::DataType>& inputDataType,
        const std::vector<ge::DataType>& outputDataType) {
    if (context == nullptr) {
        return GRAPH_FAILED;
    }

    // 获取算子的输入个数
    size_t inputNums = context->GetComputeNodeInputNum();
    // 检查输入Tensor个数是否正确
    if (inputNums != inputDataType.size()) {
        return GRAPH_FAILED;
    }
    // 遍历检查输入Tensor的DataType
    for (size_t i = 0; i < inputNums; ++i) {
        if (context->GetInputDataType(i) != inputDataType[i]) {
            return GRAPH_FAILED;
        }
    }

    // 检查输出Tensor个数是否正确
    size_t outputNums = context->GetComputeNodeOutputNum();
    if (outputNums != outputDataType.size()) {
        return GRAPH_FAILED;
    }
    // 遍历检查输出Tensor的DataType
    for (size_t i = 0; i < outputNums; ++i) {
        if (context->GetOutputDataType(i) != outputDataType[i]) {
            return GRAPH_FAILED;
        }
    }
    return GRAPH_SUCCESS;
}
} // namespace ge
