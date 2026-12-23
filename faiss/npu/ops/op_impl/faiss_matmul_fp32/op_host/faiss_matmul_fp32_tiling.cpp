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

#include <cstring>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

#include "faiss_matmul_fp32/op_kernel/faiss_matmul_fp32_tiling_data.h"
using namespace matmul_tiling;

namespace optiling {
/**
 * @brief  Generate matmul tiling.
 * @param  context: Tiling kernel context.
 * @retval Status of GetTiling (GRAPH_SUCCESS or GRAPH_FAILED).
 */
static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    if (context->GetInputShape(0) == nullptr ||
        context->GetInputShape(1) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto& shape_a = context->GetInputShape(0)->GetStorageShape();
    const auto& shape_b = context->GetInputShape(1)->GetStorageShape();
    int32_t M = shape_a.GetDim(0);
    int32_t N = shape_b.GetDim(1);
    int32_t K = shape_a.GetDim(1);
    MultiCoreMatmulTiling cubeTiling(ascendcPlatform);
    const bool is310p = ascendcPlatform.GetSocVersion() ==
            platform_ascendc::SocVersion::ASCEND310P;
    const int32_t coreNum = is310p ? 2 : 1;
    cubeTiling.SetDim(coreNum);
    cubeTiling.SetAType(
            TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    cubeTiling.SetBType(
            TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    cubeTiling.SetCType(
            TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    cubeTiling.SetShape(M, N, K);
    cubeTiling.SetOrgShape(M, N, K);
    cubeTiling.SetFixSplit(
            -1, -1, -1); // Set to default value adaptive to different shapes.
    cubeTiling.SetBias(false);
    cubeTiling.SetBufferSpace(-1, -1, -1);
    FaissMatmulFp32TilingData tiling;
    if (cubeTiling.GetTiling(tiling.cubeTilingData) == -1) {
        return ge::GRAPH_FAILED;
    }

    uint64_t localMemSize;
    ascendcPlatform.GetCoreMemSize(
            platform_ascendc::CoreMemType::UB, localMemSize);
    tiling.localMemSize = localMemSize;

    context->SetBlockDim(coreNum);
    context->SetTilingKey(is310p ? 2 : 1);

    if (context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }

    std::memcpy(
            context->GetRawTilingData()->GetData(), &tiling, sizeof(tiling));

    context->GetRawTilingData()->SetDataSize(sizeof(tiling));
    size_t userWorkspaceSize = 0;
    size_t systemWorkspaceSize =
            static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = userWorkspaceSize + systemWorkspaceSize;

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context) {
    const gert::Shape* shape_a = context->GetInputShape(0);
    const gert::Shape* shape_b = context->GetInputShape(1);
    gert::Shape* out_shape = context->GetOutputShape(0);
    if (shape_a == nullptr || shape_b == nullptr || out_shape == nullptr) {
        return GRAPH_FAILED;
    }
    // C = A[M, K] * B[K, N] -> [M, N]
    gert::Shape shape_c({shape_a->GetDim(0), shape_b->GetDim(1)});
    *out_shape = shape_c;
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
    auto data_type = context->GetInputDataType(0);
    context->SetOutputDataType(0, data_type);
    return GRAPH_SUCCESS;
}
} // namespace ge

IMPL_OP_OPTILING(FaissMatmulFp32)
        .Tiling(optiling::TilingFunc)
        .InferShape(ge::InferShape)
        .InferDataType(ge::InferDataType);
