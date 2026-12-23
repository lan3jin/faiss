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

#include <utility>
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

#include "faiss_topk_ivf_rabitq_fp32.h"

using namespace op;
namespace l0op {

OP_TYPE_REGISTER(FaissTopkIvfRabitqFp32);

const std::pair<const aclTensor*, const aclTensor*> FaissTopkIvfRabitqFp32(
        const aclTensor* indists,
        const aclTensor* vmdists,
        const aclTensor* ids,
        const aclTensor* size,
        const aclTensor* blocknums,
        const aclTensor* opflag,
        const aclTensor* attr,
        int64_t k,
        aclOpExecutor* executor) {
    L0_DFX(FaissTopkIvfRabitqFp32,
           indists,
           vmdists,
           ids,
           size,
           blocknums,
           opflag,
           attr,
           k);

    auto nq = blocknums->GetViewShape().GetDim(0);
    CHECK_RET(k > 0, std::make_pair(nullptr, nullptr));
    op::Shape kShape{nq, k};
    auto outdists = executor->AllocTensor(kShape, op::DataType::DT_FLOAT);
    CHECK_RET(outdists != nullptr, std::make_pair(nullptr, nullptr));
    auto outlabels = executor->AllocTensor(kShape, op::DataType::DT_INT64);
    CHECK_RET(outlabels != nullptr, std::make_pair(nullptr, nullptr));

    static internal::AicpuTaskSpace space("FaissTopkIvfRabitqFp32");
    auto ret = ADD_TO_LAUNCHER_LIST_AICPU(
            FaissTopkIvfRabitqFp32,
            OP_ATTR_NAMES(),
            OP_INPUT(indists, vmdists, ids, size, blocknums, opflag, attr),
            OP_OUTPUT(outdists, outlabels));
    CHECK_RET(ret == ACLNN_SUCCESS, std::make_pair(nullptr, nullptr));
    return std::make_pair(outdists, outlabels);
}
} // namespace l0op
