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

#include "faiss_topk_flat_cpu.h"

using namespace op;
namespace l0op {

OP_TYPE_REGISTER(FaissTopkFlatCpu);

const std::pair<const aclTensor*, const aclTensor*> FaissTopkFlatCpu(
        const aclTensor* indists, // float16 [blockNum, nq, blockSize]
        const aclTensor* vmdists, // float16 [blockNum, nq, 2 * burstSize]
        const aclTensor* size,    // uint32  [blockNum, coreNum, sizeAlign]
        const aclTensor* opflag,  // uint16  [blockNum, coreNum, flagSize]
        const aclTensor* attr,    // int64   [9]
        const int64_t topk,
        op::DataType labelDtype,   // outdists  float16    [nq, k]
        aclOpExecutor* executor) { // outlabels labelDtype [nq, k]
    L0_DFX(FaissTopkFlatCpu, indists, vmdists, size, opflag, attr, labelDtype);

    auto indistsShape = indists->GetViewShape();
    CHECK_RET(indistsShape.GetDim(1) >= 0, std::make_pair(nullptr, nullptr));
    int64_t nq = indistsShape.GetDim(1);

    op::Shape outShape{nq, topk};
    auto outdists = executor->AllocTensor(outShape, op::DataType::DT_FLOAT16);
    CHECK_RET(outdists != nullptr, std::make_pair(nullptr, nullptr));
    auto outlabels = executor->AllocTensor(outShape, labelDtype);
    CHECK_RET(outlabels != nullptr, std::make_pair(nullptr, nullptr));

    // Launch kernel
    static internal::AicpuTaskSpace space("FaissTopkFlatCpu");
    auto ret = ADD_TO_LAUNCHER_LIST_AICPU(
            FaissTopkFlatCpu,
            OP_ATTR_NAMES(),
            OP_INPUT(indists, vmdists, size, opflag, attr),
            OP_OUTPUT(outdists, outlabels));
    CHECK_RET(ret == ACLNN_SUCCESS, std::make_pair(nullptr, nullptr));

    return std::make_pair(outdists, outlabels);
}
} // namespace l0op
