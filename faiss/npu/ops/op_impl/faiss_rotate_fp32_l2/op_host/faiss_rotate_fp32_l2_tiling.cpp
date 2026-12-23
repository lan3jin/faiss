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

#include "faiss_rotate_fp32_l2/op_kernel/faiss_rotate_fp32_l2_tiling_data.h"

namespace {
static const int64_t FLOAT32_BYTES = 4;
static const int32_t MAX_PER_LOOP_PROCESS_LEN = 4096;

// GEMM LibApi tiling M must match per-core SetTail(vecLength), not global
// vec_num.
static int32_t GetMaxVecPerCore(int32_t vecNum, int32_t blockNum) {
    if (vecNum <= 0 || blockNum <= 0) {
        return 0;
    }
    if (vecNum < blockNum) {
        return 1;
    }
    if (vecNum % blockNum == 0) {
        return vecNum / blockNum;
    }
    return vecNum / blockNum + 1;
}
} // namespace

namespace optiling {
static ge::graphStatus DoLibApiTiling(
        FaissRotateFp32L2TilingData& tiling,
        uint64_t l1_size,
        uint64_t l0c_size) {
    matmul_tiling::MatmulApiTiling gemm_qb_tiling;
    gemm_qb_tiling.SetAType(
            matmul_tiling::TPosition::GM,
            matmul_tiling::CubeFormat::ND,
            matmul_tiling::DataType::DT_FLOAT);
    gemm_qb_tiling.SetBType(
            matmul_tiling::TPosition::GM,
            matmul_tiling::CubeFormat::ND,
            matmul_tiling::DataType::DT_FLOAT,
            true);
    gemm_qb_tiling.SetCType(
            matmul_tiling::TPosition::GM,
            matmul_tiling::CubeFormat::ND,
            matmul_tiling::DataType::DT_FLOAT);
    gemm_qb_tiling.SetBias(false);
    gemm_qb_tiling.SetOrgShape(
            tiling.vecNumLength, tiling.dimLength, tiling.dimLength);
    gemm_qb_tiling.SetShape(
            tiling.vecNumLength, tiling.dimLength, tiling.dimLength);
    gemm_qb_tiling.SetBufferSpace(l1_size, l0c_size);
    if (gemm_qb_tiling.GetTiling(tiling.gemm_qb_tiling) == -1) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    FaissRotateFp32L2TilingData tiling;
    ASCENDC_RETURN_IF_NOT(context != nullptr, ge::GRAPH_FAILED);
    const auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ub_size = 0;
    uint64_t l1_size = 0;
    uint64_t l0c_size = 0;
    int32_t aicube_num = static_cast<int32_t>(ascendcPlatform.GetCoreNumAic());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1_size);
    ascendcPlatform.GetCoreMemSize(
            platform_ascendc::CoreMemType::L0_C, l0c_size);
    int32_t vec_num = context->GetInputShape(0)->GetStorageShape().GetDim(0);
    int32_t dim_len = context->GetInputShape(0)->GetStorageShape().GetDim(1);
    // L2 reduction uses a fixed 64-wide mask and drops a non-aligned tail.
    if (dim_len <= 0 || dim_len % 64 != 0) {
        return ge::GRAPH_FAILED;
    }

    tiling.vecNumLength = vec_num;
    tiling.dimLength = dim_len;

    int32_t tileLength = (ub_size - 2048) /
            (dim_len * FLOAT32_BYTES * 2 + FLOAT32_BYTES * 2) / 16 * 16;

    if (tileLength > MAX_PER_LOOP_PROCESS_LEN) {
        tileLength = MAX_PER_LOOP_PROCESS_LEN;
    }
    // Raising a too-small tile to 16 would still launch when one row does not
    // fit in UB.
    if (tileLength <= 0) {
        return ge::GRAPH_FAILED;
    }
    tiling.tileLength = tileLength;
    context->SetBlockDim(aicube_num);

    const int32_t gemmM = GetMaxVecPerCore(vec_num, aicube_num);
    tiling.vecNumLength = gemmM;
    ASCENDC_RETURN_IF_NOT(
            ge::GRAPH_SUCCESS == DoLibApiTiling(tiling, l1_size, l0c_size),
            ge::GRAPH_FAILED);
    tiling.vecNumLength = vec_num;

    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    size_t usrSize = 0;
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    if (context == nullptr || context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    std::memcpy(
            context->GetRawTilingData()->GetData(), &tiling, sizeof(tiling));
    context->GetRawTilingData()->SetDataSize(sizeof(tiling));
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context) {
    const gert::Shape* shape = context->GetInputShape(0); // vec*dim
    uint32_t numVec = shape->GetDim(0);
    gert::Shape shape1({numVec});
    gert::Shape* out_shape0 = context->GetOutputShape(0);
    gert::Shape* out_shape1 = context->GetOutputShape(1);
    *out_shape0 = *shape;
    *out_shape1 = shape1;
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
    auto data_type = context->GetInputDataType(0);
    context->SetOutputDataType(0, data_type);
    context->SetOutputDataType(1, data_type);
    return GRAPH_SUCCESS;
}
} // namespace ge

IMPL_OP_OPTILING(FaissRotateFp32L2)
        .Tiling(optiling::TilingFunc)
        .InferShape(ge::InferShape)
        .InferDataType(ge::InferDataType);

/* input:
 *      vectors: n * d
 *      matrix: d * d
 * output:
 *      rotate_result: vectors * matrix -> n * d
 *      l2_result: ||vectors||^2 -> n
 */
