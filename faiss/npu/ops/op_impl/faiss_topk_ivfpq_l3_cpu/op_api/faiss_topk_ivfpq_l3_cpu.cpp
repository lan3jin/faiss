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

#include "faiss_topk_ivfpq_l3_cpu.h"

using namespace op;
namespace l0op {

OP_TYPE_REGISTER(FaissTopkIvfpqL3Cpu);

const std::pair<const aclTensor*, const aclTensor*> FaissTopkIvfpqL3Cpu(
        const aclTensor* topkLabels, // int64 [tileNum, nq, k]
        const aclTensor* topkDists,  // float  [tileNum, nq, k]
        const aclTensor* opflag,     // uint16 [tileNum, coreNum, flagSize]
        const aclTensor* attr,       // int64  [4]
        aclOpExecutor*
                executor) { // outdists float [nq, k], outlabels int64 [nq, k]
    L0_DFX(FaissTopkIvfpqL3Cpu, topkLabels, topkDists, opflag, attr);

    auto topkLabelsShape = topkLabels->GetViewShape();
    int64_t k = topkLabelsShape.GetDim(2);
    int64_t nq = topkLabelsShape.GetDim(1);

    op::Shape outShape{nq, k};
    auto outdists = executor->AllocTensor(outShape, op::DataType::DT_FLOAT);
    CHECK_RET(outdists != nullptr, std::make_pair(nullptr, nullptr));
    auto outlabels = executor->AllocTensor(outShape, op::DataType::DT_INT64);
    CHECK_RET(outlabels != nullptr, std::make_pair(nullptr, nullptr));

    // Launch kernel
    static internal::AicpuTaskSpace space("FaissTopkIvfpqL3Cpu");
    auto ret = ADD_TO_LAUNCHER_LIST_AICPU(
            FaissTopkIvfpqL3Cpu,
            OP_ATTR_NAMES(),
            OP_INPUT(topkLabels, topkDists, opflag, attr),
            OP_OUTPUT(outdists, outlabels));
    CHECK_RET(ret == ACLNN_SUCCESS, std::make_pair(nullptr, nullptr));

    return std::make_pair(outdists, outlabels);
}
} // namespace l0op
