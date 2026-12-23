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

#include "aclnn_faiss_topk_flat_cpu.h"
#include "faiss_topk_flat_cpu.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

// 支持的输入数据类型
static const std::initializer_list<op::DataType> INPUT_DTYPE_SUPPORT_LIST = {
        op::DataType::DT_FLOAT16};

static const std::initializer_list<op::DataType> LABEL_DTYPE_SUPPORT_LIST = {
        op::DataType::DT_INT64,
        op::DataType::DT_UINT32,
        op::DataType::DT_UINT16};

static const std::initializer_list<op::DataType> SIZE_DTYPE_SUPPORT_LIST = {
        op::DataType::DT_INT32,
        op::DataType::DT_UINT32};

static bool CheckNotNull(
        const aclTensor* indists,
        const aclTensor* vmdists,
        const aclTensor* size,
        const aclTensor* opflag,
        const aclTensor* outdists,
        const aclTensor* outlabels,
        const aclTensor* attr) {
    OP_CHECK_NULL(indists, return false);
    OP_CHECK_NULL(vmdists, return false);
    OP_CHECK_NULL(size, return false);
    OP_CHECK_NULL(opflag, return false);
    OP_CHECK_NULL(outdists, return false);
    OP_CHECK_NULL(outlabels, return false);
    OP_CHECK_NULL(attr, return false);
    return true;
}

static bool CheckDtype(
        const aclTensor* indists,
        const aclTensor* vmdists,
        const aclTensor* size,
        const aclTensor* opflag,
        const aclTensor* outdists,
        const aclTensor* outlabels,
        const aclTensor* attr) {
    OP_CHECK_DTYPE_NOT_SUPPORT(indists, INPUT_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(vmdists, INPUT_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(size, SIZE_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_MATCH(opflag, op::DataType::DT_UINT16, return false);
    OP_CHECK_DTYPE_NOT_MATCH(outdists, op::DataType::DT_FLOAT16, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(
            outlabels, LABEL_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_MATCH(attr, op::DataType::DT_INT64, return false);
    OP_CHECK(
            attr->GetViewShape().GetDimNum() == 1,
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "attr must be 1D"),
            return false);

    return true;
}

static bool CheckShape(
        const aclTensor* indists,
        const aclTensor* vmdists,
        const aclTensor* size,
        const aclTensor* opflag) {
    auto shapeIndists = indists->GetViewShape();
    auto shapeVmdists = vmdists->GetViewShape();
    auto shapeSize = size->GetViewShape();
    auto shapeOpflag = opflag->GetViewShape();

    OP_CHECK(
            shapeIndists.GetDimNum() == 3,
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "indists must be 3D"),
            return false);
    int64_t blockNum = shapeIndists.GetDim(0);
    int64_t nq = shapeIndists.GetDim(1);

    OP_CHECK(
            shapeVmdists.GetDimNum() == 3 &&
                    shapeVmdists.GetDim(0) == blockNum &&
                    shapeVmdists.GetDim(1) == nq,
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "vmdists shape mismatch"),
            return false);

    OP_CHECK(
            shapeSize.GetDimNum() == 3 && shapeSize.GetDim(0) == blockNum,
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "size shape must be 3D"),
            return false);

    OP_CHECK(
            shapeOpflag.GetDimNum() == 3 && shapeOpflag.GetDim(0) == blockNum,
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "opflag dim0 must equal blockNum"),
            return false);

    return true;
}

static aclnnStatus CheckParams(
        const aclTensor* indists,
        const aclTensor* vmdists,
        const aclTensor* size,
        const aclTensor* opflag,
        const aclTensor* attr,
        aclTensor* outdists,
        aclTensor* outlabels) {
    CHECK_RET(
            CheckNotNull(
                    indists, vmdists, size, opflag, outdists, outlabels, attr),
            ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(
            CheckDtype(
                    indists, vmdists, size, opflag, outdists, outlabels, attr),
            ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(
            CheckShape(indists, vmdists, size, opflag),
            ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFaissTopkFlatCpuGetWorkspaceSize(
        const aclTensor* indists,
        const aclTensor* vmdists,
        const aclTensor* size,
        const aclTensor* opflag,
        const aclTensor* attr,
        const int64_t topk,
        aclTensor* outdists,
        aclTensor* outlabels,
        uint64_t* workspaceSize,
        aclOpExecutor** executor) {
    L2_DFX_PHASE_1(
            aclnnFaissTopkFlatCpu,
            DFX_IN(indists, vmdists, size, opflag, attr),
            DFX_OUT(outdists, outlabels));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto ret = CheckParams(
            indists, vmdists, size, opflag, attr, outdists, outlabels);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    auto indistsContig = l0op::Contiguous(indists, uniqueExecutor.get());
    auto vmdistsContig = l0op::Contiguous(vmdists, uniqueExecutor.get());
    auto sizeContig = l0op::Contiguous(size, uniqueExecutor.get());
    auto attrContig = l0op::Contiguous(attr, uniqueExecutor.get());
    auto opflagContig = l0op::Contiguous(opflag, uniqueExecutor.get());

    // 调用 L0 算子
    auto result = l0op::FaissTopkFlatCpu(
            indistsContig,
            vmdistsContig,
            sizeContig,
            opflagContig,
            attrContig,
            topk,
            outlabels->GetDataType(),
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

aclnnStatus aclnnFaissTopkFlatCpu(
        void* workspace,
        uint64_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream) {
    L2_DFX_PHASE_2(aclnnFaissTopkFlatCpu);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
