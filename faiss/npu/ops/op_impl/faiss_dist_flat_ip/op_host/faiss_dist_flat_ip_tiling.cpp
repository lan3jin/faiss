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
#include "faiss_dist_flat_ip/op_kernel/faiss_dist_flat_ip_tiling_data.h"

namespace optiling {
using namespace matmul_tiling;

static ge::graphStatus TilingSetInputShapeInfo(
        gert::TilingContext* context,
        FaissDistFlatIpTilingData& tiling) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // Input 0: query
    if (context->GetInputTensor(0) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape& queriesShape =
            context->GetInputTensor(0)->GetStorageShape();
    // Input 2: code
    if (context->GetInputTensor(2) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape& shapedShape =
            context->GetInputTensor(2)->GetStorageShape();

    uint32_t queryNum = static_cast<uint32_t>(queriesShape[0]);
    uint32_t dim = static_cast<uint32_t>(queriesShape[1]);
    uint32_t codeNum = static_cast<uint32_t>(shapedShape[0]) *
            static_cast<uint32_t>(shapedShape[2]);

    auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t vecCoreNum = ascendcPlatform.GetCoreNumAiv();
    if (vecCoreNum == 0) {
        return ge::GRAPH_FAILED;
    }

    tiling.queryNum = queryNum;
    tiling.codeNum = codeNum;
    tiling.dim = dim;
    tiling.vecCoreNum = vecCoreNum;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingSetCubeTiling(
        gert::TilingContext* context,
        FaissDistFlatIpTilingData& tiling) {
    tiling.cubeTilingData.usedCoreNum = 1;

    // Tiling parameters: queryLoopLimit=128, codeNumEachLoop=512
    // queryNumEachLoop limited to 128 for performance
    // codeNumEachLoop=512 aligned with burstLen=64 (8 bursts of 32B each)
    constexpr uint32_t queryLoopLimit = 128;
    constexpr uint32_t codeNumEachLoop = 512;

    // Align queryNumEachLoop to CUBE_ALIGN
    uint32_t dim = tiling.dim;
    uint32_t queryNum = tiling.queryNum;
    uint32_t queryNumEachLoop = Utils::Min(queryNum, queryLoopLimit);
    queryNumEachLoop = Utils::DivUp(queryNumEachLoop, Utils::CUBE_ALIGN) *
            Utils::CUBE_ALIGN;

    // Setup matmul tiling
    auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    MatmulApiTiling cubeTiling(ascendcPlatform);
    cubeTiling.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16);
    cubeTiling.SetBType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16);
    cubeTiling.SetCType(
            TPosition::VECCALC, CubeFormat::ND, DataType::DT_FLOAT16);
    cubeTiling.SetShape(queryNumEachLoop, codeNumEachLoop, dim);
    cubeTiling.SetOrgShape(queryNumEachLoop, codeNumEachLoop, dim);
    cubeTiling.SetBufferSpace(-1, -1, -1);

    int64_t ret = cubeTiling.GetTiling(tiling.cubeTilingData);
    if (ret == -1) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    if (context == nullptr || context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }

    FaissDistFlatIpTilingData* tiling =
            context->GetTilingData<FaissDistFlatIpTilingData>();
    auto ret = TilingSetInputShapeInfo(context, *tiling);
    if (ret != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    ret = TilingSetCubeTiling(context, *tiling);
    if (ret != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t cubeCoreNum = ascendcPlatform.GetCoreNumAic();
    if (cubeCoreNum == 0) {
        return ge::GRAPH_FAILED;
    }
    // Set number of cube cores to use
    context->SetBlockDim(cubeCoreNum);

    // Workspace required for async matmul
    const size_t userWorkspaceSize = 0;
    const uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = userWorkspaceSize + sysWorkspaceSize;

    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(FaissDistFlatIp).Tiling(TilingFunc);
} // namespace optiling
