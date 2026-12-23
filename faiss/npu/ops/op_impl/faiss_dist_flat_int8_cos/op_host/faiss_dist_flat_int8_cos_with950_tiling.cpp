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
#include "faiss_dist_flat_int8_cos/op_kernel/faiss_dist_flat_int8_cos_with950_tiling_data.h"

using namespace matmul_tiling;
using namespace Utils;
namespace {

// kernel 内 query 分块粒度上限：每轮最多处理 QUERY_MAX_SIZE 个 query。
// 它对 UB 用量做上界保护，UB 不再随总 nq 增长：
//   UB ≈ 1024*M(result) + 32*M(resultMax) + 64*M(mask) + 2*M(queryNorm) + 2048
// 其中 M = RoundUp(querySizeEachLoop, CUBE_ALIGN)；取 32 时总占用约
// 37KB，远小于 256KB。
constexpr uint32_t QUERY_MAX_SIZE = 32;
} // namespace

namespace optiling {

static ge::graphStatus TilingFillParam(
        FaissDistFlatInt8CosWith950TilingData* tiling,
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

    uint32_t queryNum = static_cast<uint32_t>(
            queryShape[0]); // 查询向量为[queryNum, dim]，queryNum取第0维
    uint32_t dim = static_cast<uint32_t>(
            queryShape[1]); // 查询向量为[queryNum, dim]，dim取第1维
    // 底库向量为 [blockSize/zregionHeight, dim/32, zregionHeight, 32]。
    // R1：整块 code 数(输出行距基准)必须用 shape[0]*shape[2]，绝不能用 shape[0]
    // 乘一个写死的对齐值。
    uint32_t baseBlockSize = static_cast<uint32_t>(shapedShape[0]) *
            static_cast<uint32_t>(shapedShape[2]);
    uint32_t vecCoreNum = ascendcPlatform.GetCoreNumAiv();
    auto aicNum = ascendcPlatform.GetCoreNumAic();
    if (aicNum == 0 || vecCoreNum != 2 * aicNum) {
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(aicNum);
    tiling->queryNum = queryNum;
    tiling->dim = dim;
    tiling->baseBlockSize = baseBlockSize;
    tiling->vecCoreNum = vecCoreNum;
    tiling->aicNum = aicNum;
    // 实测512性能最佳；且受限于maxBurst为64得到2个数（极值和索引），以及搬运最小数量为16字节，其最小值为16/2*64=512
    const uint32_t onceComputeBaseNum = 512;
    tiling->onceComputeBaseNum = onceComputeBaseNum;
    // kernel 内 query 分批：每轮处理 querySizeEachLoop 个 query（保证
    // CUBE_ALIGN 对齐， nq<16 时抬到 16），尾轮处理 querySizeLastLoop 个，共
    // queryLoopTimes 轮。
    uint32_t querySizeEachLoop =
            RoundUp(Min(QUERY_MAX_SIZE, queryNum), CUBE_ALIGN);
    uint32_t queryLoopTimes = DivUp(queryNum, querySizeEachLoop);
    uint32_t querySizeLastLoop =
            queryNum - (queryLoopTimes - 1) * querySizeEachLoop;
    tiling->querySizeEachLoop = querySizeEachLoop;
    tiling->queryLoopTimes = queryLoopTimes;
    tiling->querySizeLastLoop = querySizeLastLoop;
    context->SetTilingKey(0);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFillCubeTiling(
        FaissDistFlatInt8CosWith950TilingData& tiling,
        gert::TilingContext* context) {
    auto onceComputeBaseNum = tiling.onceComputeBaseNum;
    auto dim = tiling.dim;
    // matmul 的 M 使用有界值（每轮 query 数按 CUBE_ALIGN 对齐），不再是整批
    // queryNumAlign16， 从而让 UB 占用不随总 nq 增长；实际参与计算的 query
    // 行数由 kernel 侧 SetTail 校正。
    uint32_t queryAlignEpi = RoundUp(tiling.querySizeEachLoop, CUBE_ALIGN);
    auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    MatmulApiTiling cubeTiling(ascendcPlatform);
    tiling.cubeTilingData.usedCoreNum =
            1; // 算子内部已经按核tiling，因此这里只需1个核
    cubeTiling.SetAType(
            TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_INT8);
    cubeTiling.SetBType(
            TPosition::GM,
            CubeFormat::ND,
            matmul_tiling::DataType::DT_INT8,
            true);
    cubeTiling.SetCType(
            TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16);
    cubeTiling.SetShape(queryAlignEpi, onceComputeBaseNum, dim);
    cubeTiling.SetOrgShape(queryAlignEpi, onceComputeBaseNum, dim);
    cubeTiling.SetBufferSpace(-1, -1, -1);
    cubeTiling.SetDequantType(DequantType::SCALAR);
    int ret = cubeTiling.GetTiling(tiling.cubeTilingData);
    if (ret == -1) {
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    if (context == nullptr || context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }

    FaissDistFlatInt8CosWith950TilingData* tiling =
            context->GetTilingData<FaissDistFlatInt8CosWith950TilingData>();

    auto ret = TilingFillParam(tiling, context);
    if (ret != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    ret = TilingFillCubeTiling(*tiling, context);
    if (ret != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto aicNum = ascendcPlatform.GetCoreNumAic();
    auto onceComputeBaseNum = tiling->onceComputeBaseNum;
    // AIC 与其配对的 2 个 AIV 共享 Matmul 结果 workspace，偏移与 kernel 侧
    // cubeOutGlobal(coreIdx * tiling.M * onceComputeBaseNum) 保持一致。
    // 直接取 GetTiling 产出的 cubeTilingData.M（有界），避免与 kernel 的
    // tiling.M 漂移。
    const size_t userWorkspaceSize =
            static_cast<size_t>(tiling->cubeTilingData.M) * onceComputeBaseNum *
            sizeof(uint16_t) * aicNum;
    const uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace =
            context->GetWorkspaceSizes(1); // 按照算子样例代码设置为1
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = userWorkspaceSize + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(FaissDistFlatInt8CosWith950).Tiling(TilingFunc);
} // namespace optiling
