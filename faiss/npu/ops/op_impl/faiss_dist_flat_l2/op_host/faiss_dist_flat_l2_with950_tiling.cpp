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
#include "faiss_dist_flat_l2/op_kernel/faiss_dist_flat_l2_with950_tiling_data.h"

namespace {
constexpr uint32_t INPUT_IDX_QUERY = 0;
constexpr uint32_t INPUT_IDX_CODE = 2;
constexpr uint32_t DIM0 = 0;
constexpr uint32_t DIM1 = 1;
constexpr uint32_t DIM2 = 2;
constexpr uint32_t TOTAL_INPUT_NUM = 4;
constexpr uint32_t TOTAL_OUTPUT_NUM = 3;

// 注意：querySizeEachLoop*codeSizeEachLoop 由 12288 变为 16384，UB 占用增加约
// 48KB(innerProduct/l2Distance 等)。
constexpr uint32_t QUERY_MAX_SIZE = 32;
// 每轮 code 粒度。必须为 BURST_LEN(64)*8=512：一轮恰好 8 个 burst，极值占 8 个
// pair=16 个 half=32B， 正好是一次 DataCopy
// 的最小长度，使极值拷贝的写入长度与该轮目的地址步进一致，避免相邻轮次 GM
// 地址重叠。 【跨文件强约束】本常量必须与
// op_kernel/faiss_dist_flat_l2_with950.h 的 CORE_PROC_CODE_GRAIN 严格相等(均为
// 512)。
constexpr uint32_t CODE_PROC_PER_LOOP_MAX = 512;
constexpr uint32_t MIN_BATCH = 64;
constexpr uint32_t BASE_N = 128;
constexpr size_t CUBE_SLOT_NUM = 2;
enum class DIR { INPUT = 0, OUTPUT = 1 };
} // namespace

namespace optiling {

static ge::graphStatus TilingGetDimSizeByIndex(
        gert::TilingContext* context,
        uint32_t index,
        uint32_t dim,
        DIR dir,
        uint32_t& dim_size) {
    if ((dir == DIR::INPUT && index >= TOTAL_INPUT_NUM) ||
        (dir == DIR::OUTPUT && index >= TOTAL_OUTPUT_NUM)) {
        return ge::GRAPH_FAILED;
    }

    auto shape_ptr = (dir == DIR::INPUT) ? context->GetInputShape(index)
                                         : context->GetOutputShape(index);
    if (shape_ptr == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto shape_val = shape_ptr->GetStorageShape();
    if (dim > shape_val.GetDimNum()) {
        return ge::GRAPH_FAILED;
    }

    dim_size = static_cast<uint32_t>(shape_val.GetDim(dim));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingBasic(
        gert::TilingContext* context,
        FaissDistFlatL2With950TilingData& tiling) {
    uint32_t querySize = 0;
    uint32_t dimsSize = 0;
    uint32_t codeSize = 0;
    // codes 张量第 2 维 = 调用方构造 4D codes 时使用的 cubeAlign(见
    // impl/FlatIndex.cpp)。
    uint32_t codeAlign = 0;

    ge::graphStatus ret = ge::GRAPH_FAILED;
    ret = TilingGetDimSizeByIndex(
            context, INPUT_IDX_QUERY, DIM0, DIR::INPUT, querySize);
    if (ret != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    ret = TilingGetDimSizeByIndex(
            context, INPUT_IDX_QUERY, DIM1, DIR::INPUT, dimsSize);
    if (ret != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    ret = TilingGetDimSizeByIndex(
            context, INPUT_IDX_CODE, DIM0, DIR::INPUT, codeSize);
    if (ret != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    ret = TilingGetDimSizeByIndex(
            context, INPUT_IDX_CODE, DIM2, DIR::INPUT, codeAlign);
    if (ret != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    tiling.querySize = querySize;
    tiling.dimSize = dimsSize;
    // codes 的 4D 形状为 {divUp(blockSize,cubeAlign), divUp(dim,cubeAlign),
    // cubeAlign, cubeAlign}， 因此 shape[0]*shape[2] == blockSize，即整块 code
    // 数(输出行距基准)。 必须用 shape[0]*shape[2] 而非
    // shape[0]*CUBE_ALIGN：后者隐式假设调用方 cubeAlign == CUBE_ALIGN(16)，
    // 一旦调用方用 32 就会得到 blockSize/2 的行距，导致 topk 按 blockSize
    // 读取时行错位(与 ip_with950 一致)。
    tiling.codeSize = codeSize * codeAlign;
    context->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}

// 不涉及 actual num 的都是静态 tiling 信息，涉及 actual num 的需要在 kernel
// 侧计算
static ge::graphStatus TilingProcStaticInfo(
        gert::TilingContext* context,
        FaissDistFlatL2With950TilingData& tiling) {
    auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto aicNum = ascendcPlatform.GetCoreNumAic();
    auto aivNum = ascendcPlatform.GetCoreNumAiv();
    if (aicNum == 0 || aivNum == 0) {
        return ge::GRAPH_FAILED;
    }

    context->SetBlockDim(aicNum);
    tiling.aivNum = aivNum;
    tiling.aicNum = aicNum;

    uint32_t querySize = tiling.querySize;

    uint32_t querySizeEachLoop =
            Utils::Min(static_cast<uint32_t>(QUERY_MAX_SIZE), querySize);
    uint32_t queryLoopTimes = Utils::DivUp(querySize, querySizeEachLoop);
    uint32_t querySizeLastLoop =
            querySize - (queryLoopTimes - 1) * querySizeEachLoop; // 尾部数据
    uint32_t codeSizeEachLoop = CODE_PROC_PER_LOOP_MAX;

    tiling.queryLoopTimes = queryLoopTimes;
    tiling.querySizeEachLoop = querySizeEachLoop;
    tiling.querySizeLastLoop = querySizeLastLoop;
    tiling.codeSizeEachLoop = codeSizeEachLoop;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingCube(
        gert::TilingContext* context,
        FaissDistFlatL2With950TilingData& tiling) {
    using namespace matmul_tiling;

    uint32_t querySizeEachLoop = tiling.querySizeEachLoop;
    uint32_t codeSizeEachLoop = tiling.codeSizeEachLoop;
    uint32_t dimSize = tiling.dimSize;
    // Ascend950 MIX 1:2：matmul tiling 的 M 必须是 CUBE_ALIGN(16) 的整数倍，
    // 否则 Cube 会按 16 向上取整导致 C 矩阵按填充后的 M
    // 写出，越界污染相邻缓冲区。 实际参与计算的 query 行数仍由 kernel 侧的
    // SetTail 校正为真实值。
    uint32_t queryAlignEpi =
            Utils::DivUp(querySizeEachLoop, Utils::CUBE_ALIGN) *
            Utils::CUBE_ALIGN;

    auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    MatmulApiTiling cubeTilingIp(ascendcPlatform);
    cubeTilingIp.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16);
    cubeTilingIp.SetBType(
            TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16, true);
    cubeTilingIp.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT);
    cubeTilingIp.SetShape(queryAlignEpi, codeSizeEachLoop, dimSize);
    cubeTilingIp.SetOrgShape(queryAlignEpi, codeSizeEachLoop, dimSize);
    // 固定 K 轴分块为 1，N 轴分块不超过 BASE_N，避免小维度场景下分块非法(与
    // ip_with950 一致)
    cubeTilingIp.SetFixSplit(1, Utils::Min(BASE_N, codeSizeEachLoop), -1);
    cubeTilingIp.SetBufferSpace(-1, -1, -1);
    int ret = cubeTilingIp.GetTiling(tiling.cubeTilingIp);
    if (ret == -1) {
        return ge::GRAPH_FAILED;
    }

    MatmulApiTiling cubeTilingL2Norm(ascendcPlatform);
    cubeTilingL2Norm.SetAType(
            TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16);
    cubeTilingL2Norm.SetBType(
            TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT16, true);
    cubeTilingL2Norm.SetCType(
            TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT);
    cubeTilingL2Norm.SetShape(queryAlignEpi, queryAlignEpi, dimSize);
    cubeTilingL2Norm.SetOrgShape(queryAlignEpi, queryAlignEpi, dimSize);
    cubeTilingL2Norm.SetBufferSpace(-1, -1, -1);
    ret = cubeTilingL2Norm.GetTiling(tiling.cubeTilingL2Norm);
    if (ret == -1) {
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    if (context == nullptr || context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }

    FaissDistFlatL2With950TilingData* tiling =
            context->GetTilingData<FaissDistFlatL2With950TilingData>();

    auto ret = TilingBasic(context, *tiling);
    if (ret != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // tiling 处理静态信息
    ret = TilingProcStaticInfo(context, *tiling);
    if (ret != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    ret = TilingCube(context, *tiling);
    if (ret != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // workspace：Ip 与 L2Norm 中间结果均需双缓冲槽位
    size_t queryAlignEpi =
            Utils::DivUp(tiling->querySizeEachLoop, Utils::CUBE_ALIGN) *
            Utils::CUBE_ALIGN;
    size_t userSize = CUBE_SLOT_NUM *
            (queryAlignEpi * CODE_PROC_PER_LOOP_MAX +
             queryAlignEpi * queryAlignEpi) *
            tiling->aivNum * sizeof(float);
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    currentWorkspace[0] =
            static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize()) +
            userSize;

    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(FaissDistFlatL2With950).Tiling(TilingFunc);
} // namespace optiling
