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

#ifndef OP_API_INC_LEVEL0_STRIDED_SLICE_H
#define OP_API_INC_LEVEL0_STRIDED_SLICE_H

#include "opdev/op_def.h"

namespace l0op {

const aclTensor* StridedSlice(
        const aclTensor* x,
        const aclTensor* y,
        const aclTensor* begin,
        const aclTensor* end,
        const aclTensor* stride,
        aclOpExecutor* executor);

} // namespace l0op

#endif // OP_API_INC_LEVEL0_STRIDED_SLICE_H
