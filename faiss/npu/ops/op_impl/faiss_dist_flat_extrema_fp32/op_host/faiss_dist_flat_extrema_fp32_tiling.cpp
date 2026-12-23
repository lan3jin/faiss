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

#include "common/op_host_common.h"
#include "faiss_dist_flat_extrema_fp32/op_kernel/faiss_dist_flat_extrema_fp32_tiling_data.h"
#include "register/op_def_registry.h"
#include "tiling/matrix/matmul_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

namespace {
constexpr int64_t FLOAT32_BYTES = 4;
constexpr int32_t BASE_N = 128;
constexpr int32_t BASE_CODE = 4096;
constexpr int32_t REDUCE_SIZE = 64;
constexpr int64_t METRIC_INNER_PRODUCT = 0;
constexpr int64_t METRIC_L2 = 1;
} // namespace

namespace optiling {

static ge::graphStatus DoLibApiTiling(
        FaissDistFlatExtremaFp32TilingData& tiling,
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
            tiling.formerTileLength,
            tiling.baseCodesNumLength,
            tiling.dimLength);
    gemm_qb_tiling.SetShape(
            tiling.formerTileLength,
            tiling.baseCodesNumLength,
            tiling.dimLength);
    gemm_qb_tiling.SetFixSplit(
            1, std::min(BASE_N, tiling.baseCodesNumLength), -1);
    gemm_qb_tiling.SetBufferSpace(l1_size, l0c_size);
    if (gemm_qb_tiling.GetTiling(tiling.gemm_qb_tiling) == -1) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static void SetKernelInfo(
        FaissDistFlatExtremaFp32TilingData& tiling,
        int32_t codesNumLength,
        int32_t baseCodesNumLength) {
    int32_t codesTileNum = 0;
    int32_t codesTileLength = 0;
    int32_t codesLastTileLength = 0;
    if (codesNumLength % baseCodesNumLength == 0) {
        codesTileNum = codesNumLength / baseCodesNumLength;
        codesTileLength = baseCodesNumLength;
        codesLastTileLength = baseCodesNumLength;
    } else {
        codesTileNum = codesNumLength / baseCodesNumLength + 1;
        codesTileLength = baseCodesNumLength;
        codesLastTileLength = codesNumLength % baseCodesNumLength;
    }
    tiling.codesTileNum = codesTileNum;
    tiling.codesTileLength = codesTileLength;
    tiling.codesLastTileLength = codesLastTileLength;
}

static int32_t CalculateTileLength(
        int32_t ub_size,
        int32_t baseCodesNumLength,
        int32_t dimLength) {
    // Calculate query tile length per AICORE based on UB size
    return (ub_size - 2048 - 8192 - baseCodesNumLength * FLOAT32_BYTES) /
            (dimLength * FLOAT32_BYTES +
             baseCodesNumLength * FLOAT32_BYTES * 2 +
             REDUCE_SIZE * FLOAT32_BYTES +
             baseCodesNumLength * FLOAT32_BYTES / 64 * 2);
}

static void SetTilingInfo(
        FaissDistFlatExtremaFp32TilingData& tiling,
        int32_t aivec_num,
        int32_t ub_size,
        int32_t queryNumLength,
        int32_t baseCodesNumLength) {
    int32_t formerCoreNum = 0;
    int32_t formerCoreLength = 0;
    int32_t formerTileNum = 0;
    int32_t formerTileLength = 0;
    int32_t formerLastTileLength = 0;
    int32_t tailCoreNum = 0;
    int32_t tailCoreLength = 0;
    int32_t tailTileNum = 0;
    int32_t tailTileLength = 0;
    int32_t tailLastTileLength = 0;
    int32_t tileLength =
            CalculateTileLength(ub_size, baseCodesNumLength, tiling.dimLength);
    if (queryNumLength <= aivec_num) {
        formerCoreNum = queryNumLength;
        formerCoreLength = 1;
        formerTileNum = 1;
        formerTileLength = 1;
        formerLastTileLength = 1;
        tailCoreNum = aivec_num - formerCoreNum;
    } else {
        formerCoreNum = queryNumLength % aivec_num;
        if (formerCoreNum == 0) {
            formerCoreNum = aivec_num;
            formerCoreLength = (queryNumLength + aivec_num - 1) / aivec_num;
            formerTileNum = (formerCoreLength + tileLength - 1) / tileLength;
            formerTileLength = tileLength;
            formerLastTileLength =
                    formerCoreLength - (formerTileNum - 1) * tileLength;
        } else {
            formerCoreLength = (queryNumLength + aivec_num - 1) / aivec_num;
            formerTileNum = (formerCoreLength + tileLength - 1) / tileLength;
            formerTileLength = tileLength;
            formerLastTileLength =
                    formerCoreLength - (formerTileNum - 1) * tileLength;
            tailCoreNum = aivec_num - formerCoreNum;
            tailCoreLength = queryNumLength / aivec_num;
            tailTileNum = (tailCoreLength + tileLength - 1) / tileLength;
            tailTileLength = tileLength;
            tailLastTileLength =
                    tailCoreLength - (tailTileNum - 1) * tileLength;
        }
    }
    tiling.formerCoreNum = formerCoreNum;
    tiling.formerCoreLength = formerCoreLength;
    tiling.formerTileNum = formerTileNum;
    tiling.formerTileLength = formerTileLength;
    tiling.formerLastTileLength = formerLastTileLength;
    tiling.tailCoreNum = tailCoreNum;
    tiling.tailCoreLength = tailCoreLength;
    tiling.tailTileNum = tailTileNum;
    tiling.tailTileLength = tailTileLength;
    tiling.tailLastTileLength = tailLastTileLength;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    if (context == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetInputShape(1) == nullptr ||
        context->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }

    FaissDistFlatExtremaFp32TilingData* tiling =
            context->GetTilingData<FaissDistFlatExtremaFp32TilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto metricType = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    if (metricType == nullptr ||
        (*metricType != METRIC_INNER_PRODUCT && *metricType != METRIC_L2)) {
        return ge::GRAPH_FAILED;
    }
    tiling->metricType = static_cast<int32_t>(*metricType);

    const auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ub_size = 0;
    uint64_t l1_size = 0;
    uint64_t l0c_size = 0;
    uint32_t aivec_num = ascendcPlatform.GetCoreNumAiv();
    uint32_t aicube_num = ascendcPlatform.GetCoreNumAic();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1_size);
    ascendcPlatform.GetCoreMemSize(
            platform_ascendc::CoreMemType::L0_C, l0c_size);

    int32_t queryNumLength =
            context->GetInputShape(0)->GetStorageShape().GetDim(0);
    int32_t codesNumLength =
            context->GetInputShape(1)->GetStorageShape().GetDim(0);
    int32_t dimLength = context->GetInputShape(0)->GetStorageShape().GetDim(1);

    if (codesNumLength % REDUCE_SIZE != 0) {
        return ge::GRAPH_FAILED;
    }

    int32_t baseCodesNumLength = std::min(BASE_CODE, codesNumLength);
    int32_t tileLength =
            CalculateTileLength(ub_size, baseCodesNumLength, dimLength);
    if (tileLength <= 0) {
        return ge::GRAPH_FAILED;
    }

    tiling->queryNumLength = queryNumLength;
    tiling->codesNumLength = codesNumLength;
    tiling->dimLength = dimLength;
    tiling->baseCodesNumLength = baseCodesNumLength;

    SetTilingInfo(
            *tiling, aivec_num, ub_size, queryNumLength, baseCodesNumLength);
    SetKernelInfo(*tiling, codesNumLength, baseCodesNumLength);

    auto ret = DoLibApiTiling(*tiling, l1_size, l0c_size);
    if (ret != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    context->SetBlockDim(aicube_num);
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }

    int32_t bufferSize = tiling->formerTileLength * baseCodesNumLength;
    tiling->bufferSize = bufferSize;
    size_t usrSize = static_cast<size_t>(aivec_num) *
            static_cast<size_t>(bufferSize) * 2 *
            static_cast<size_t>(FLOAT32_BYTES);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;

    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(FaissDistFlatExtremaFp32).Tiling(TilingFunc);
} // namespace optiling
