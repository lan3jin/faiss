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
#include "faiss_dist_flat_int8_cos/op_kernel/faiss_dist_flat_int8_cos_tiling_data.h"

using namespace matmul_tiling;
using namespace Utils;

namespace {
// kernel内query分批上限，batch拆分在算子kernel内进行，host一次性传入全部query
constexpr uint32_t QUERY_MAX_SIZE = 128;
} // namespace

namespace optiling {
static ge::graphStatus TilingFillParam(
        FaissDistFlatInt8CosTilingData& tiling,
        gert::TilingContext* context) {
    // 算子固定第0个tensor为查询向量，第2个tensor为底库向量
    if ((context->GetInputTensor(0) == nullptr) ||
        (context->GetInputTensor(2) == nullptr)) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape& queryShape =
            context->GetInputTensor(0)
                    ->GetStorageShape(); // 算子固定第0个tensor为查询向量
    const gert::Shape& shapedShape =
            context->GetInputTensor(2)
                    ->GetStorageShape(); // 算子固定第2个tensor为底库向量
    auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    context->SetBlockDim(ascendcPlatform.GetCoreNumAic());

    uint32_t queryNum = static_cast<uint32_t>(
            queryShape[0]); // 查询向量为[queryNum, dim]，queryNum取第0维
    uint32_t dim = static_cast<uint32_t>(
            queryShape[1]); // 查询向量为[queryNum, dim]，dim取第1维
    // 底库向量为[blockSize/16, dim/32, 16, 32]
    // 因此blockSize为第0维和第2维的乘积
    uint32_t baseBlockSize = static_cast<uint32_t>(shapedShape[0]) *
            static_cast<uint32_t>(shapedShape[2]);
    uint32_t vecCoreNum = ascendcPlatform.GetCoreNumAiv();
    if (vecCoreNum == 0) {
        return ge::GRAPH_FAILED;
    }

    tiling.queryNum = queryNum;
    tiling.dim = dim;
    tiling.baseBlockSize = baseBlockSize;
    tiling.vecCoreNum = vecCoreNum;
    // 实测512性能最佳；且受限于maxBurst为64得到2个数（极值和索引），以及搬运最小数量为16字节，其最小值为16/2*64=512
    const uint32_t onceComputeBaseNum = 512;
    tiling.onceComputeBaseNum = onceComputeBaseNum;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFillCubeTiling(
        FaissDistFlatInt8CosTilingData& tiling,
        gert::TilingContext* context) {
    auto onceComputeBaseNum = tiling.onceComputeBaseNum;
    auto queryNum = tiling.queryNum;
    auto dim = tiling.dim;
    auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    MatmulApiTiling cubeTiling(ascendcPlatform);
    tiling.cubeTilingData.usedCoreNum = 1; // 算子内部已经按核tiling
    uint32_t querySizeEachLoop = Min(QUERY_MAX_SIZE, queryNum);
    cubeTiling.SetAType(
            TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_INT8);
    cubeTiling.SetBType(
            TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_INT8);
    cubeTiling.SetCType(
            TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16);
    cubeTiling.SetShape(querySizeEachLoop, onceComputeBaseNum, dim);
    cubeTiling.SetOrgShape(querySizeEachLoop, onceComputeBaseNum, dim);
    cubeTiling.SetBufferSpace(-1, -1, -1);
    cubeTiling.SetDequantType(DequantType::SCALAR);
    int ret = cubeTiling.GetTiling(tiling.cubeTilingData);
    if (ret == -1) {
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    FaissDistFlatInt8CosTilingData* tiling =
            context->GetTilingData<FaissDistFlatInt8CosTilingData>();
    auto ret = TilingFillParam(*tiling, context);
    if (ret != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    ret = TilingFillCubeTiling(*tiling, context);
    if (ret != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t vecCoreNum = ascendcPlatform.GetCoreNumAiv();
    auto onceComputeBaseNum = tiling->onceComputeBaseNum;
    // workspace按单轮query批次分配（kernel内多轮query循环复用同一槽位），
    // 与kernel侧cubeOutGlobal偏移coreIdx*tiling.M*onceComputeBaseNum保持一致；
    // 直接取GetTiling产出的cubeTilingData.M，避免与TilingFillCubeTiling公式漂移
    uint32_t queryEachLoop = tiling->cubeTilingData.M;
    const size_t userWorkspaceSize =
            queryEachLoop * onceComputeBaseNum * sizeof(uint16_t) * vecCoreNum;
    const uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace =
            context->GetWorkspaceSizes(1); // 按照算子样例代码设置为1
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = userWorkspaceSize + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(FaissDistFlatInt8Cos).Tiling(TilingFunc);
} // namespace optiling
