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
#include "faiss_dist_ivf_rabitq_fp32_l2_simt/op_kernel/faiss_dist_ivf_rabitq_fp32_l2_simt_tiling_data.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
namespace {
static const int32_t METRIC_L2 = 0;
static const int32_t METRIC_INNER_PRODUCT = 1;
static const int32_t QUERYLUT = 1;
static const int32_t BASE = 6;
static const int32_t ACTUAL_SIZE = 8;
static const int32_t CODE_DIM = 128;
static const int32_t FLOAT32_BYTES = 4;
static const int32_t GM_ALIGN = 512;
static const uint32_t MAX_SHARE_MEM = 1024 * 216;
} // namespace
namespace optiling {
static void SetLutAndCodeTilingInfo(
        gert::TilingContext* context,
        FaissDistIvfRabitqFp32L2SimtTilingData& tiling,
        int32_t /*ubSize*/) {
    if (!context->GetInputTensor(0)) {
        return;
    }
    if (!context->GetInputTensor(QUERYLUT)) {
        return;
    }
    int32_t dimLength = tiling.dimLength;
    int32_t lutLength = dimLength / 8;
    int32_t lutDimLength =
            context->GetInputShape(QUERYLUT)->GetStorageShape().GetDim(1);
    int32_t lutTileNum = 0;
    int32_t lutTileLength = 0;
    int32_t lastLutTileLength = 0;
    int32_t lut_tile_length = 64;
    if (lutLength < lut_tile_length) {
        lutTileNum = 1;
        lutTileLength = lutLength;
        lastLutTileLength = lutLength;
    } else if (lutLength % lut_tile_length == 0) {
        lutTileNum = lutLength / lut_tile_length;
        lutTileLength = lut_tile_length;
        lastLutTileLength = lut_tile_length;
    } else {
        lutTileNum = lutLength / lut_tile_length + 1;
        lutTileLength = lut_tile_length;
        lastLutTileLength = lutLength % lut_tile_length;
    }
    tiling.lutLength = lutLength;
    tiling.lutDimLength = lutDimLength;
    tiling.lutTileNum = lutTileNum;
    tiling.lutTileLength = lutTileLength;
    tiling.lastLutTileLength = lastLutTileLength;
}
static void SetDistTilingInfo(
        gert::TilingContext* /*context*/,
        FaissDistIvfRabitqFp32L2SimtTilingData& tiling,
        int32_t ubSize) {
    uint64_t remainingSize = (ubSize * 9 / 10);
    int32_t dist_tile_length =
            remainingSize / ((64 + 1 + 1 + 1 + 1) * FLOAT32_BYTES) / 16 * 16;
    tiling.distTileLength = dist_tile_length;
}
static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    FaissDistIvfRabitqFp32L2SimtTilingData tiling;
    ASCENDC_RETURN_IF_NOT(context != nullptr, ge::GRAPH_FAILED);
    int metricType = *(context->GetAttrs()->GetAttrPointer<int>(0));
    if (metricType != METRIC_L2 && metricType != METRIC_INNER_PRODUCT) {
        return ge::GRAPH_FAILED;
    }
    tiling.metricType = metricType;
    const auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    int32_t aiCubeNum = ascendcPlatform.GetCoreNumAic();
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (aiCubeNum == 0 || ubSize == 0) {
        return ge::GRAPH_FAILED;
    }
    if (!context->GetInputTensor(0)) {
        return ge::GRAPH_FAILED;
    }
    const auto* baseShape = context->GetInputShape(BASE);
    const auto* jobShape = context->GetInputShape(ACTUAL_SIZE);
    if (baseShape == nullptr || jobShape == nullptr ||
        baseShape->GetStorageShape().GetDimNum() != 2 ||
        jobShape->GetStorageShape().GetDimNum() < 1) {
        return ge::GRAPH_FAILED;
    }
    int32_t packedDim = baseShape->GetStorageShape().GetDim(1);
    if (packedDim <= 0 || packedDim * 8 != CODE_DIM) {
        return ge::GRAPH_FAILED;
    }
    int32_t nJobs = jobShape->GetStorageShape().GetDim(0);
    if (nJobs <= 0) {
        return ge::GRAPH_FAILED;
    }
    tiling.dimLength = CODE_DIM;
    SetLutAndCodeTilingInfo(context, tiling, ubSize);
    SetDistTilingInfo(context, tiling, ubSize);
    context->SetLocalMemorySize(MAX_SHARE_MEM);
    int32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    int32_t blockDim = aivNum < nJobs ? aivNum : nJobs;
    if (blockDim <= 0) {
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(blockDim);
    int32_t codeBlockLength = baseShape->GetStorageShape().GetDim(0);
    if (codeBlockLength <= 0) {
        return ge::GRAPH_FAILED;
    }
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    int32_t mmoutBufferSize = (codeBlockLength * FLOAT32_BYTES + GM_ALIGN - 1) /
            GM_ALIGN * GM_ALIGN;
    tiling.mmoutBufferSize = mmoutBufferSize;
    tiling.codeBlockLength = codeBlockLength;
    size_t usrSize = static_cast<size_t>(blockDim) *
            static_cast<size_t>(mmoutBufferSize);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    if (context->GetRawTilingData() == nullptr) {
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
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const gert::Shape* base = context->GetInputShape(BASE);
    const gert::Shape* jobs = context->GetInputShape(ACTUAL_SIZE);
    if (base == nullptr || jobs == nullptr || base->GetDimNum() != 2 ||
        jobs->GetDimNum() < 1) {
        return GRAPH_FAILED;
    }
    int64_t n = base->GetDim(0);
    int64_t nJobs = jobs->GetDim(0);
    if (n <= 0 || nJobs <= 0 || base->GetDim(1) * 8 != CODE_DIM) {
        return GRAPH_FAILED;
    }
    gert::Shape* result = context->GetOutputShape(0);
    gert::Shape* minResult = context->GetOutputShape(1);
    gert::Shape* flag = context->GetOutputShape(2);
    if (result == nullptr || minResult == nullptr || flag == nullptr) {
        return GRAPH_FAILED;
    }
    const int64_t perMin = ((n + 63) / 64) * 2;
    result->SetDimNum(1);
    result->SetDim(0, nJobs * n);
    minResult->SetDimNum(1);
    minResult->SetDim(0, nJobs * perMin);
    flag->SetDimNum(1);
    flag->SetDim(0, nJobs * 32);
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
    auto data_type = context->GetInputDataType(0);
    context->SetOutputDataType(0, data_type);
    context->SetOutputDataType(1, data_type);
    context->SetOutputDataType(2, ge::DataType::DT_UINT16);
    return GRAPH_SUCCESS;
}
} // namespace ge
IMPL_OP_OPTILING(FaissDistIvfRabitqFp32L2Simt)
        .Tiling(optiling::TilingFunc)
        .InferShape(ge::InferShape)
        .InferDataType(ge::InferDataType);
