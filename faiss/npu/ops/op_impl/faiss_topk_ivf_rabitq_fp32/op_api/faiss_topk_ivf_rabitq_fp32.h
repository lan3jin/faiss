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

#ifndef FAISS_TOPK_IVF_RABITQ_FP32_H
#define FAISS_TOPK_IVF_RABITQ_FP32_H

#include "opdev/op_executor.h"

namespace l0op {
const std::pair<const aclTensor*, const aclTensor*> FaissTopkIvfRabitqFp32(
        const aclTensor* indists,
        const aclTensor* vmdists,
        const aclTensor* ids,
        const aclTensor* size,
        const aclTensor* blocknums,
        const aclTensor* opflag,
        const aclTensor* attr,
        int64_t k,
        aclOpExecutor* executor);
}

#endif // FAISS_TOPK_IVF_RABITQ_FP32_H
