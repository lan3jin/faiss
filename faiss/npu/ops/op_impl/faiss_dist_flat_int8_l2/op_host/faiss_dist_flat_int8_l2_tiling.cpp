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

#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"

#include "common/op_host_common.h"
#include "faiss_dist_flat_int8_l2/op_kernel/faiss_dist_flat_int8_l2_tiling_data.h"

using namespace matmul_tiling;

namespace {
constexpr uint32_t QUERY_MAX_SIZE = 48;
constexpr uint32_t CODE_MAX_SIZE = 256;
constexpr uint32_t MIN_BATCH = 64;
} // namespace

namespace optiling {
using namespace matmul_tiling;
using namespace Utils;

static ge::graphStatus TilingSetInputShapeInfo(
        gert::TilingContext* context,
        FaissDistFlatInt8L2TilingData& tiling) {
    // 算子输入第0个tensor为查询向量query，第2个tensor为底库向量
    if ((context->GetInputShape(0) == nullptr) ||
        (context->GetInputShape(2) == nullptr)) {
        return ge::GRAPH_FAILED;
    }

    // 算子输入第0个tensor为查询向量query,tensor维度为(querySize, dim)
    auto queryShape = context->GetInputShape(0)->GetStorageShape();
    uint32_t querySize =
            static_cast<uint32_t>(queryShape.GetDim(0)); // 第0维取querySize
    uint32_t dim =
            static_cast<uint32_t>(queryShape.GetDim(1)); // 第1维取querySize

    // 算子输入第2个tensor为底库向量,tensor维度为(codeBlockSize / 16, dim / 32,
    // 16, 32)
    auto codeShape = context->GetInputShape(2)->GetStorageShape();
    // 第0维 * 第2维得到codeBlockSize
    uint32_t codeBlockSize = static_cast<uint32_t>(codeShape.GetDim(0)) *
            static_cast<uint32_t>(codeShape.GetDim(2));

    tiling.querySize = querySize;
    tiling.dim = dim;
    tiling.codeBlockSize = codeBlockSize;

    auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto aicNum = ascendcPlatform.GetCoreNumAic();
    auto aivNum = ascendcPlatform.GetCoreNumAiv();
    if (aicNum == 0 || aivNum == 0) {
        return ge::GRAPH_FAILED;
    }

    context->SetBlockDim(aicNum);
    tiling.aivNum = aivNum;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingSetCubeTiling(
        gert::TilingContext* context,
        FaissDistFlatInt8L2TilingData& tiling) {
    uint32_t querySize = tiling.querySize;
    uint32_t querySizeEachLoop = Min(QUERY_MAX_SIZE, querySize);
    uint32_t codeSizeEachLoop = CODE_MAX_SIZE;

    uint32_t dim = tiling.dim;

    // 设置matmul的tiling参数
    auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());

    // square tiling参数
    MatmulApiTiling cubeTilingSquare(ascendcPlatform);
    cubeTilingSquare.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_INT8);
    cubeTilingSquare.SetBType(
            TPosition::GM, CubeFormat::ND, DataType::DT_INT8, true);
    cubeTilingSquare.SetCType(
            TPosition::LCM, CubeFormat::ND, DataType::DT_INT32);
    cubeTilingSquare.SetShape(querySizeEachLoop, querySizeEachLoop, dim);
    cubeTilingSquare.SetOrgShape(querySizeEachLoop, querySizeEachLoop, dim);
    cubeTilingSquare.SetBufferSpace(-1, -1, -1);
    int ret = cubeTilingSquare.GetTiling(tiling.cubeTilingSquare);
    if (ret == -1) {
        return ge::GRAPH_FAILED;
    }

    // ip tiling参数
    MatmulApiTiling cubeTilingIp(ascendcPlatform);
    cubeTilingIp.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_INT8);
    cubeTilingIp.SetBType(
            TPosition::GM, CubeFormat::ND, DataType::DT_INT8, true);
    cubeTilingIp.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_INT32);
    cubeTilingIp.SetShape(querySizeEachLoop, codeSizeEachLoop, dim);
    cubeTilingIp.SetOrgShape(querySizeEachLoop, codeSizeEachLoop, dim);
    cubeTilingIp.SetBufferSpace(-1, -1, -1);
    ret = cubeTilingIp.GetTiling(tiling.cubeTilingIp);
    if (ret == -1) {
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    FaissDistFlatInt8L2TilingData* tiling =
            context->GetTilingData<FaissDistFlatInt8L2TilingData>();
    auto ret = TilingSetInputShapeInfo(context, *tiling);
    if (ret != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    ret = TilingSetCubeTiling(context, *tiling);
    if (ret != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint32_t querySize = tiling->querySize;
    uint32_t querySizeEachLoop = Min(QUERY_MAX_SIZE, querySize);
    const size_t userWorkspaceSize = querySizeEachLoop * CODE_MAX_SIZE *
            tiling->aivNum * sizeof(int32_t);
    auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = userWorkspaceSize + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(FaissDistFlatInt8L2).Tiling(TilingFunc);
} // namespace optiling
