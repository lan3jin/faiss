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

#include "aclnn_faiss_topk_ivfpq_l3_cpu.h"
#include "faiss_topk_ivfpq_l3_cpu.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

// 支持的输入数据类型
static const std::initializer_list<op::DataType> LABEL_DTYPE_SUPPORT_LIST = {
        op::DataType::DT_INT64};

static const std::initializer_list<op::DataType> DIST_DTYPE_SUPPORT_LIST = {
        op::DataType::DT_FLOAT};

static const std::initializer_list<op::DataType> OPFLAG_DTYPE_SUPPORT_LIST = {
        op::DataType::DT_UINT16};

static const std::initializer_list<op::DataType> ATTR_DTYPE_SUPPORT_LIST = {
        op::DataType::DT_INT64};

static bool CheckNotNull(
        const aclTensor* topkLabels,
        const aclTensor* topkDists,
        const aclTensor* opflag,
        const aclTensor* attr,
        aclTensor* outdists,
        aclTensor* outlabels) {
    OP_CHECK_NULL(topkLabels, return false);
    OP_CHECK_NULL(topkDists, return false);
    OP_CHECK_NULL(opflag, return false);
    OP_CHECK_NULL(attr, return false);
    OP_CHECK_NULL(outdists, return false);
    OP_CHECK_NULL(outlabels, return false);
    return true;
}

static bool CheckDtype(
        const aclTensor* topkLabels,
        const aclTensor* topkDists,
        const aclTensor* opflag,
        const aclTensor* attr,
        aclTensor* outdists,
        aclTensor* outlabels) {
    OP_CHECK_DTYPE_NOT_SUPPORT(
            topkLabels, LABEL_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(
            topkDists, DIST_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(opflag, OPFLAG_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(attr, ATTR_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_MATCH(outdists, op::DataType::DT_FLOAT, return false);
    OP_CHECK_DTYPE_NOT_MATCH(outlabels, op::DataType::DT_INT64, return false);

    // attr 必须是 1D 张量
    OP_CHECK(
            attr->GetViewShape().GetDimNum() == 1,
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "attr must be 1D"),
            return false);
    return true;
}

static bool CheckShape(
        const aclTensor* topkLabels,
        const aclTensor* topkDists,
        const aclTensor* opflag,
        const aclTensor* attr) {
    auto shapeLabels = topkLabels->GetViewShape();
    auto shapeDists = topkDists->GetViewShape();
    auto shapeOpflag = opflag->GetViewShape();
    auto shapeAttr = attr->GetViewShape();

    // 输入张量必须是 3D
    OP_CHECK(
            shapeLabels.GetDimNum() == 3,
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "topkLabels must be 3D"),
            return false);
    OP_CHECK(
            shapeDists.GetDimNum() == 3,
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "topkDists must be 3D"),
            return false);
    OP_CHECK(
            shapeOpflag.GetDimNum() == 3,
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "opflag must be 3D"),
            return false);

    // 第0维 (tileNum) 必须相同
    int64_t tileNum = shapeLabels.GetDim(0);
    OP_CHECK(
            shapeDists.GetDim(0) == tileNum && shapeOpflag.GetDim(0) == tileNum,
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Dim0 of inputs must be equal"),
            return false);

    // topkLabels 和 topkDists 的第1维 (nq) 和第2维 (k) 必须相同
    OP_CHECK(
            shapeLabels.GetDim(1) == shapeDists.GetDim(1),
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "Dim1 of topkLabels and topkDists must be equal"),
            return false);
    OP_CHECK(
            shapeLabels.GetDim(2) == shapeDists.GetDim(2),
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "Dim2 of topkLabels and topkDists must be equal"),
            return false);

    // attr 的长度必须正确
    const int64_t EXPECTED_ATTR_COUNT = 4;
    OP_CHECK(
            shapeAttr.GetDim(0) == EXPECTED_ATTR_COUNT,
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "attr length must be %d",
                    EXPECTED_ATTR_COUNT),
            return false);

    return true;
}

static aclnnStatus CheckParams(
        const aclTensor* topkLabels,
        const aclTensor* topkDists,
        const aclTensor* opflag,
        const aclTensor* attr,
        aclTensor* outdists,
        aclTensor* outlabels) {
    CHECK_RET(
            CheckNotNull(
                    topkLabels, topkDists, opflag, attr, outdists, outlabels),
            ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(
            CheckDtype(
                    topkLabels, topkDists, opflag, attr, outdists, outlabels),
            ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(
            CheckShape(topkLabels, topkDists, opflag, attr),
            ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFaissTopkIvfpqL3CpuGetWorkspaceSize(
        const aclTensor* topkLabels,
        const aclTensor* topkDists,
        const aclTensor* opflag,
        const aclTensor* attr,
        aclTensor* outdists,
        aclTensor* outlabels,
        uint64_t* workspaceSize,
        aclOpExecutor** executor) {
    L2_DFX_PHASE_1(
            aclnnFaissTopkIvfpqL3Cpu,
            DFX_IN(topkLabels, topkDists, opflag, attr),
            DFX_OUT(outdists, outlabels));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto ret = CheckParams(
            topkLabels, topkDists, opflag, attr, outdists, outlabels);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 确保输入是连续的
    auto labelsContig = l0op::Contiguous(topkLabels, uniqueExecutor.get());
    auto distsContig = l0op::Contiguous(topkDists, uniqueExecutor.get());
    auto opflagContig = l0op::Contiguous(opflag, uniqueExecutor.get());
    auto attrContig = l0op::Contiguous(attr, uniqueExecutor.get());

    // 调用 L0 算子
    auto result = l0op::FaissTopkIvfpqL3Cpu(
            labelsContig,
            distsContig,
            opflagContig,
            attrContig,
            uniqueExecutor.get());
    CHECK_RET(
            result.first != nullptr && result.second != nullptr,
            ACLNN_ERR_INNER_NULLPTR);

    // 处理输出视图拷贝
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

aclnnStatus aclnnFaissTopkIvfpqL3Cpu(
        void* workspace,
        uint64_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream) {
    L2_DFX_PHASE_2(aclnnFaissTopkIvfpqL3Cpu);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
