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

#include <algorithm>

#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"

#include "common/op_host_common.h"
#include "faiss_dist_flat_ip/op_kernel/faiss_dist_flat_ip_with950_tiling_data.h"

namespace {
// N 维分块基本单位，与 FP32 参考路径保持一致
constexpr uint32_t BASE_N = 128;
// Cube 结果在 user workspace 上的双缓冲槽数
constexpr size_t CUBE_SLOT_NUM = 2;
} // namespace

namespace optiling {
using namespace matmul_tiling;

static ge::graphStatus TilingSetInputShapeInfo(
        gert::TilingContext* context,
        FaissDistFlatIpWith950TilingData& tiling) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // 输入的第 0 个是 query
    if (context->GetInputTensor(0) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape& queriesShape =
            context->GetInputTensor(0)->GetStorageShape();
    // 输入的第 2 个是 code
    if (context->GetInputTensor(2) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape& shapedShape =
            context->GetInputTensor(2)->GetStorageShape();

    // query 的 0 维是 queryNum
    uint32_t queryNum = static_cast<uint32_t>(queriesShape[0]);
    // query 的 1 维是 dim
    uint32_t dim = static_cast<uint32_t>(queriesShape[1]);
    // codeNum 即 blockSize，等于 shapedShape 的第 0 维 * 第 2 维
    uint32_t codeNum = static_cast<uint32_t>(shapedShape[0]) *
            static_cast<uint32_t>(shapedShape[2]);

    auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    // vector core 个数
    uint32_t vecCoreNum = ascendcPlatform.GetCoreNumAiv();
    // cube core 个数，MIX 1:2 下 GetBlockIdx() 返回 0..cubeCoreNum-1
    uint32_t cubeCoreNum = ascendcPlatform.GetCoreNumAic();
    if (vecCoreNum == 0 || cubeCoreNum == 0) {
        return ge::GRAPH_FAILED;
    }

    tiling.queryNum = queryNum;
    tiling.codeNum = codeNum;
    tiling.dim = dim;
    tiling.vecCoreNum = vecCoreNum;
    tiling.cubeCoreNum = cubeCoreNum;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingSetCubeTiling(
        gert::TilingContext* context,
        FaissDistFlatIpWith950TilingData& tiling,
        uint64_t l1Size,
        uint64_t l0cSize) {
    tiling.cubeTilingData.usedCoreNum = 1;

    // query 循环量限制最大为 128
    constexpr uint32_t queryLoopLimit = 128;
    // 由于 burstLen=64，因此 512/64=8，这样得到的 8 个 burst 大小是 32B 的倍数
    constexpr uint32_t codeNumEachLoop = 512;

    // 限制和对齐 queryNumEachLoop
    uint32_t dim = tiling.dim;
    uint32_t queryNum = tiling.queryNum;
    uint32_t queryNumEachLoop = Utils::Min(queryNum, queryLoopLimit);
    queryNumEachLoop = Utils::DivUp(queryNumEachLoop, Utils::CUBE_ALIGN) *
            Utils::CUBE_ALIGN;

    // 设置 matmul 的 tiling 参数
    auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    MatmulApiTiling cubeTiling(ascendcPlatform);
    cubeTiling.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16);
    // true: B 矩阵需转置，与 kernel 侧 MatmulTypeB<..., true> 和
    // SetTensorB(..., true) 保持一致
    cubeTiling.SetBType(
            TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16, true);
    // GM 输出模式：Cube 结果写入 GM，AIV 从 GM 搬回 UB 做后处理，与
    // FaissDistFlatL2 保持一致
    cubeTiling.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16);
    cubeTiling.SetShape(queryNumEachLoop, codeNumEachLoop, dim);
    cubeTiling.SetOrgShape(queryNumEachLoop, codeNumEachLoop, dim);
    // 固定 K 轴分块为 1，N 轴分块不超过 BASE_N，避免小维度场景下分块非法
    cubeTiling.SetFixSplit(1, std::min(BASE_N, codeNumEachLoop), -1);
    cubeTiling.SetBias(false);
    // 使用实际 L1/L0C 大小优化内存分配，避免 -1 导致的保守分配
    cubeTiling.SetBufferSpace(l1Size, l0cSize);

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

    FaissDistFlatIpWith950TilingData* tiling =
            context->GetTilingData<FaissDistFlatIpWith950TilingData>();

    auto ret = TilingSetInputShapeInfo(context, *tiling);
    if (ret != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t cubeCoreNum = ascendcPlatform.GetCoreNumAic();
    uint32_t vecCoreNum = ascendcPlatform.GetCoreNumAiv();
    if (cubeCoreNum == 0 || vecCoreNum == 0) {
        return ge::GRAPH_FAILED;
    }

    // 获取 L1 和 L0C 实际大小，用于 MatmulApiTiling 优化内存分配
    uint64_t l1Size = 0;
    uint64_t l0cSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
    ascendcPlatform.GetCoreMemSize(
            platform_ascendc::CoreMemType::L0_C, l0cSize);

    ret = TilingSetCubeTiling(context, *tiling, l1Size, l0cSize);
    if (ret != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // 设置使用的 cube core 的个数：MIX 1:2 下 SetBlockDim 用 cubeCoreNum
    context->SetBlockDim(cubeCoreNum);

    uint32_t queryNum = tiling->queryNum;
    constexpr uint32_t queryLoopLimit = 128;
    constexpr uint32_t codeNumEachLoop = 512;
    uint32_t queryNumEachLoop = Utils::Min(queryNum, queryLoopLimit);
    queryNumEachLoop = Utils::DivUp(queryNumEachLoop, Utils::CUBE_ALIGN) *
            Utils::CUBE_ALIGN;

    // matmul 结果暂存于 user workspace，每槽
    // queryNumEachLoop*codeNumEachLoop，共 CUBE_SLOT_NUM 槽
    const size_t userWorkspaceSize = CUBE_SLOT_NUM *
            static_cast<size_t>(queryNumEachLoop) * codeNumEachLoop *
            sizeof(uint16_t) * cubeCoreNum;
    const uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = userWorkspaceSize + sysWorkspaceSize;

    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(FaissDistFlatIpWith950).Tiling(TilingFunc);
} // namespace optiling
