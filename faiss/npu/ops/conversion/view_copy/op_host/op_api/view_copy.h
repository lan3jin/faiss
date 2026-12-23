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

/*!
 * \file view_copy.h
 * \brief
 */
#ifndef OP_API_INC_LEVEL0_VIEW_COPY_H
#define OP_API_INC_LEVEL0_VIEW_COPY_H

#include "opdev/common_types.h"
#include "opdev/op_def.h"

namespace l0op {

const aclTensor* ViewCopy(
        const aclTensor* y,
        const aclTensor* dstSize,
        const aclTensor* dstStride,
        const aclTensor* dstOffset,
        const aclTensor* x,
        const aclTensor* srcSize,
        const aclTensor* srcStride,
        const aclTensor* srcOffset,
        aclOpExecutor* executor);
const aclTensor* ViewCopy(
        const aclTensor* y,
        const op::Shape& dstSize,
        const op::Strides& dstStride,
        int64_t dstOffset,
        const aclTensor* x,
        const op::Shape& srcSize,
        const op::Strides& srcStride,
        int64_t srcOffset,
        aclOpExecutor* executor);

} // namespace l0op

#endif // OP_API_INC_LEVEL0_VIEW_COPY_H
