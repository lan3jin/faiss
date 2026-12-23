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

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

#include "aclnn_faiss_topk_ivf_rabitq_fp32.h"
#include "faiss_topk_ivf_rabitq_fp32.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static const std::initializer_list<op::DataType> FP32_SUPPORT = {
        op::DataType::DT_FLOAT};
static const std::initializer_list<op::DataType> I64_SUPPORT = {
        op::DataType::DT_INT64};
static const std::initializer_list<op::DataType> U32_SUPPORT = {
        op::DataType::DT_UINT32};
static const std::initializer_list<op::DataType> U16_SUPPORT = {
        op::DataType::DT_UINT16};

static bool CheckNotNull(
        const aclTensor* indists,
        const aclTensor* vmdists,
        const aclTensor* ids,
        const aclTensor* size,
        const aclTensor* blocknums,
        const aclTensor* opflag,
        const aclTensor* attr,
        aclTensor* outdists,
        aclTensor* outlabels) {
    OP_CHECK_NULL(indists, return false);
    OP_CHECK_NULL(vmdists, return false);
    OP_CHECK_NULL(ids, return false);
    OP_CHECK_NULL(size, return false);
    OP_CHECK_NULL(blocknums, return false);
    OP_CHECK_NULL(opflag, return false);
    OP_CHECK_NULL(attr, return false);
    OP_CHECK_NULL(outdists, return false);
    OP_CHECK_NULL(outlabels, return false);
    return true;
}

static aclnnStatus CheckParams(
        const aclTensor* indists,
        const aclTensor* vmdists,
        const aclTensor* ids,
        const aclTensor* size,
        const aclTensor* blocknums,
        const aclTensor* opflag,
        const aclTensor* attr,
        aclTensor* outdists,
        aclTensor* outlabels) {
    CHECK_RET(
            CheckNotNull(
                    indists,
                    vmdists,
                    ids,
                    size,
                    blocknums,
                    opflag,
                    attr,
                    outdists,
                    outlabels),
            ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_DTYPE_NOT_SUPPORT(
            indists, FP32_SUPPORT, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(
            vmdists, FP32_SUPPORT, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(
            ids, I64_SUPPORT, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(
            size, U32_SUPPORT, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(
            blocknums, I64_SUPPORT, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(
            opflag, U16_SUPPORT, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(
            attr, I64_SUPPORT, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(
            outdists, op::DataType::DT_FLOAT, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(
            outlabels, op::DataType::DT_INT64, return ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFaissTopkIvfRabitqFp32GetWorkspaceSize(
        const aclTensor* indists,
        const aclTensor* vmdists,
        const aclTensor* ids,
        const aclTensor* size,
        const aclTensor* blocknums,
        const aclTensor* opflag,
        const aclTensor* attr,
        aclTensor* outdists,
        aclTensor* outlabels,
        uint64_t* workspaceSize,
        aclOpExecutor** executor) {
    L2_DFX_PHASE_1(
            aclnnFaissTopkIvfRabitqFp32,
            DFX_IN(indists, vmdists, ids, size, blocknums, opflag, attr),
            DFX_OUT(outdists, outlabels));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto ret = CheckParams(
            indists,
            vmdists,
            ids,
            size,
            blocknums,
            opflag,
            attr,
            outdists,
            outlabels);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    auto indistsC = l0op::Contiguous(indists, uniqueExecutor.get());
    auto vmdistsC = l0op::Contiguous(vmdists, uniqueExecutor.get());
    auto idsC = l0op::Contiguous(ids, uniqueExecutor.get());
    auto sizeC = l0op::Contiguous(size, uniqueExecutor.get());
    auto blocknumsC = l0op::Contiguous(blocknums, uniqueExecutor.get());
    auto opflagC = l0op::Contiguous(opflag, uniqueExecutor.get());
    auto attrC = l0op::Contiguous(attr, uniqueExecutor.get());

    const int64_t k = outdists->GetViewShape().GetDim(1);
    CHECK_RET(k > 0, ACLNN_ERR_PARAM_INVALID);

    auto result = l0op::FaissTopkIvfRabitqFp32(
            indistsC,
            vmdistsC,
            idsC,
            sizeC,
            blocknumsC,
            opflagC,
            attrC,
            k,
            uniqueExecutor.get());
    CHECK_RET(
            result.first != nullptr && result.second != nullptr,
            ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyDist =
            l0op::ViewCopy(result.first, outdists, uniqueExecutor.get());
    auto viewCopyLabel =
            l0op::ViewCopy(result.second, outlabels, uniqueExecutor.get());
    CHECK_RET(
            viewCopyDist != nullptr && viewCopyLabel != nullptr,
            ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFaissTopkIvfRabitqFp32(
        void* workspace,
        uint64_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream) {
    L2_DFX_PHASE_2(aclnnFaissTopkIvfRabitqFp32);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
