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

#ifndef _FAISS_TOPK_FLAT_FP32_CPU_H_
#define _FAISS_TOPK_FLAT_FP32_CPU_H_

#include "opdev/op_executor.h"

namespace l0op {
const std::pair<const aclTensor*, const aclTensor*> FaissTopkFlatFp32Cpu(
        const aclTensor* indists,
        const aclTensor* vmdists,
        const aclTensor* size,
        const aclTensor* opflag,
        const aclTensor* attr,
        const int64_t topk,
        op::DataType labelDtype,
        aclOpExecutor* executor);
}

#endif // _FAISS_TOPK_FLAT_FP32_CPU_H_
