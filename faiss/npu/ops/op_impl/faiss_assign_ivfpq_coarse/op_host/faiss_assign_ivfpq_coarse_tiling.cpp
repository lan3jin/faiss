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
#include <limits>

#include "register/op_def_registry.h"
#include "tiling/matrix/matmul_tiling.h"
#include "tiling/platform/platform_ascendc.h"

#include "faiss_assign_ivfpq_coarse/op_kernel/faiss_assign_ivfpq_coarse_tiling_data.h"
#include "tiling/tiling_api.h"
namespace {
constexpr int32_t kBaseN = 128;
constexpr int32_t kBaseCode = 4096;
constexpr int32_t kReduceSize = 64;
constexpr int32_t kFloatBytes = 4;
constexpr int32_t kMetricInnerProduct = 0;
constexpr int32_t kMetricL2 = 1;
} // namespace

namespace optiling {

static ge::graphStatus SetMatmulTiling(
        FaissAssignIvfpqCoarseTilingData& tiling,
        uint64_t l1Size,
        uint64_t l0cSize) {
    matmul_tiling::MatmulApiTiling matmulTiling;
    matmulTiling.SetAType(
            matmul_tiling::TPosition::GM,
            matmul_tiling::CubeFormat::ND,
            matmul_tiling::DataType::DT_FLOAT);
    matmulTiling.SetBType(
            matmul_tiling::TPosition::GM,
            matmul_tiling::CubeFormat::ND,
            matmul_tiling::DataType::DT_FLOAT,
            true);
    matmulTiling.SetCType(
            matmul_tiling::TPosition::GM,
            matmul_tiling::CubeFormat::ND,
            matmul_tiling::DataType::DT_FLOAT);
    matmulTiling.SetBias(false);
    matmulTiling.SetOrgShape(
            tiling.formerTileLength,
            tiling.baseCodesNumLength,
            tiling.dimLength);
    matmulTiling.SetShape(
            tiling.formerTileLength,
            tiling.baseCodesNumLength,
            tiling.dimLength);
    matmulTiling.SetFixSplit(
            1, std::min(kBaseN, tiling.baseCodesNumLength), -1);
    matmulTiling.SetBufferSpace(l1Size, l0cSize);
    return matmulTiling.GetTiling(tiling.gemmQbTiling) == -1
            ? ge::GRAPH_FAILED
            : ge::GRAPH_SUCCESS;
}

static int32_t CalculateQueryTile(
        uint64_t ubSize,
        int32_t codeTile,
        int32_t dim) {
    // Query, centroid norms, matmul result, distance, 64-way min pairs, and
    // the per-query running (distance, index) state all reside in UB.
    const int64_t numerator = static_cast<int64_t>(ubSize) - 2048 - 8192 -
            static_cast<int64_t>(codeTile) * kFloatBytes;
    const int64_t denominator = static_cast<int64_t>(dim) * kFloatBytes +
            static_cast<int64_t>(codeTile) * kFloatBytes * 2 +
            kReduceSize * kFloatBytes +
            static_cast<int64_t>(codeTile) * kFloatBytes / kReduceSize * 2 +
            3 * kFloatBytes;
    return denominator <= 0 ? 0 : static_cast<int32_t>(numerator / denominator);
}

static void SetQuerySplit(
        FaissAssignIvfpqCoarseTilingData& tiling,
        int32_t aivNum,
        int32_t queryNum,
        int32_t tileLength) {
    if (queryNum <= aivNum) {
        tiling.formerCoreNum = queryNum;
        tiling.formerCoreLength = 1;
        tiling.formerTileNum = 1;
        tiling.formerTileLength = 1;
        tiling.formerLastTileLength = 1;
        tiling.tailCoreNum = aivNum - queryNum;
        tiling.tailCoreLength = 0;
        tiling.tailTileNum = 0;
        tiling.tailTileLength = 0;
        tiling.tailLastTileLength = 0;
        return;
    }

    const int32_t remainder = queryNum % aivNum;
    tiling.formerCoreNum = remainder == 0 ? aivNum : remainder;
    tiling.formerCoreLength = (queryNum + aivNum - 1) / aivNum;
    tiling.formerTileNum =
            (tiling.formerCoreLength + tileLength - 1) / tileLength;
    tiling.formerTileLength = tileLength;
    tiling.formerLastTileLength =
            tiling.formerCoreLength - (tiling.formerTileNum - 1) * tileLength;
    tiling.tailCoreNum = remainder == 0 ? 0 : aivNum - remainder;
    tiling.tailCoreLength = remainder == 0 ? 0 : queryNum / aivNum;
    tiling.tailTileNum = tiling.tailCoreLength == 0
            ? 0
            : (tiling.tailCoreLength + tileLength - 1) / tileLength;
    tiling.tailTileLength = tiling.tailCoreLength == 0 ? 0 : tileLength;
    tiling.tailLastTileLength = tiling.tailCoreLength == 0
            ? 0
            : tiling.tailCoreLength - (tiling.tailTileNum - 1) * tileLength;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    if (context == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetInputShape(1) == nullptr ||
        context->GetInputShape(2) == nullptr ||
        context->GetOutputShape(0) == nullptr ||
        context->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto* tiling = context->GetTilingData<FaissAssignIvfpqCoarseTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto metricType = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    if (metricType == nullptr ||
        (*metricType != kMetricInnerProduct && *metricType != kMetricL2)) {
        return ge::GRAPH_FAILED;
    }

    const auto queryShape = context->GetInputShape(0)->GetStorageShape();
    const auto centroidShape = context->GetInputShape(1)->GetStorageShape();
    const auto centroidSqrShape = context->GetInputShape(2)->GetStorageShape();
    const auto labelShape = context->GetOutputShape(0)->GetStorageShape();
    if (queryShape.GetDimNum() != 2 || centroidShape.GetDimNum() != 2 ||
        centroidSqrShape.GetDimNum() != 1 || labelShape.GetDimNum() != 1) {
        return ge::GRAPH_FAILED;
    }
    const int64_t queryNum = queryShape.GetDim(0);
    const int64_t dim = queryShape.GetDim(1);
    const int64_t nlist = centroidShape.GetDim(0);
    if (queryNum <= 0 || dim <= 0 || nlist <= 0 || dim % 8 != 0 ||
        (dim > kReduceSize && dim % kReduceSize != 0) ||
        centroidShape.GetDim(1) != dim || centroidSqrShape.GetDim(0) != nlist ||
        labelShape.GetDim(0) != queryNum || nlist % kReduceSize != 0 ||
        queryNum > std::numeric_limits<int32_t>::max() ||
        dim > std::numeric_limits<int32_t>::max() ||
        nlist > std::numeric_limits<int32_t>::max()) {
        return ge::GRAPH_FAILED;
    }

    const auto platform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ubSize = 0;
    uint64_t l1Size = 0;
    uint64_t l0cSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cSize);

    const int32_t aivNum = static_cast<int32_t>(platform.GetCoreNumAiv());
    const int32_t aicNum = static_cast<int32_t>(platform.GetCoreNumAic());
    if (aivNum <= 0 || aicNum <= 0) {
        return ge::GRAPH_FAILED;
    }

    tiling->queryNumLength = static_cast<int32_t>(queryNum);
    tiling->codesNumLength = static_cast<int32_t>(nlist);
    tiling->dimLength = static_cast<int32_t>(dim);
    tiling->baseCodesNumLength = std::min(kBaseCode, tiling->codesNumLength);
    const int32_t queryTile = CalculateQueryTile(
            ubSize, tiling->baseCodesNumLength, tiling->dimLength);
    if (queryTile <= 0) {
        return ge::GRAPH_FAILED;
    }
    tiling->codesTileNum =
            (tiling->codesNumLength + tiling->baseCodesNumLength - 1) /
            tiling->baseCodesNumLength;
    tiling->codesTileLength = tiling->baseCodesNumLength;
    tiling->codesLastTileLength = tiling->codesNumLength -
            (tiling->codesTileNum - 1) * tiling->codesTileLength;
    tiling->metricType = static_cast<int32_t>(*metricType);
    SetQuerySplit(*tiling, aivNum, tiling->queryNumLength, queryTile);
    if (SetMatmulTiling(*tiling, l1Size, l0cSize) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    tiling->bufferSize = tiling->formerTileLength * tiling->baseCodesNumLength;
    context->SetBlockDim(aicNum);
    size_t* workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaceSizes[0] = platform.GetLibApiWorkSpaceSize() +
            static_cast<size_t>(aivNum) *
                    static_cast<size_t>(tiling->bufferSize) * 2 * kFloatBytes;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FaissAssignIvfpqCoarse).Tiling(TilingFunc);
} // namespace optiling
