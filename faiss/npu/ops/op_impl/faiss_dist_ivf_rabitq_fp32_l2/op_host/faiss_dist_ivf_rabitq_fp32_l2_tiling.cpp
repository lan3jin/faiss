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

#include "faiss_dist_ivf_rabitq_fp32_l2/op_kernel/faiss_dist_ivf_rabitq_fp32_l2_tiling_data.h"

namespace {
static const int32_t METRIC_L2 = 0;
static const int32_t METRIC_INNER_PRODUCT = 1;
static const int32_t QUERYLUT = 1;
static const int32_t QUERYID = 3;
static const int32_t BASE = 6;
static const int32_t FLOAT32_BYTES = 4;
static const int32_t INT8_BYTES = 1;
static const int32_t HALF_BYTES = 2;
static const int32_t INT32_BYTES = 4;
static const int32_t MIN_CODE_TILE = 16;
static const int32_t MAX_AIV_HEAP_K = 1024;
// 910B1/B2 与 910_93 的 AIV 上限是 48。SetBlockDim 不超过该值。
static const int32_t kMaxAivCores = 48;
// 每个 job 的 flag 槽位数，与后续 kernel 的 job * 32 写出一致。
static const int32_t kFlagElemsPerJob = 32;
} // namespace
namespace optiling {

static bool SetLutAndCodeTilingInfo(
        gert::TilingContext* context,
        FaissDistIvfRabitqFp32L2TilingData& tiling,
        int32_t ubSize,
        int32_t topk) {
    int32_t dimLength = tiling.dimLength;
    int32_t lutLength = dimLength / 8;
    int32_t lutDimLength =
            context->GetInputShape(QUERYLUT)->GetStorageShape().GetDim(1);

    int32_t codeBlockLength =
            context->GetInputShape(BASE)->GetStorageShape().GetDim(0);
    const int32_t maskLength = 64;
    int32_t burstMaskSize = ((codeBlockLength + maskLength - 1) / maskLength) *
            static_cast<int32_t>(sizeof(uint64_t));

    int32_t budget =
            static_cast<int32_t>(static_cast<int64_t>(ubSize) * 9 / 10) -
            burstMaskSize;
    int32_t fullLutSize = lutDimLength * lutLength * FLOAT32_BYTES;
    if (budget <= 0 || lutLength <= 0 || lutDimLength <= 0) {
        return false;
    }

    int32_t queryLutResident = (fullLutSize <= budget / 2) ? 1 : 0;
    int32_t lutBufSize = fullLutSize;
    int32_t lutTileLength = lutLength;
    if (queryLutResident == 0) {
        int32_t maxLutBytes = budget / 5;
        if (maxLutBytes < lutDimLength * FLOAT32_BYTES) {
            maxLutBytes = lutDimLength * FLOAT32_BYTES;
        }
        lutTileLength = maxLutBytes / (lutDimLength * FLOAT32_BYTES);
        if (lutTileLength < 1) {
            lutTileLength = 1;
        }
        if (lutTileLength > lutLength) {
            lutTileLength = lutLength;
        }
        lutBufSize = lutTileLength * lutDimLength * FLOAT32_BYTES;
    }

    int32_t remainSize = budget - lutBufSize;
    int32_t heapBytes = 0;
    if (topk > 0) {
        int32_t topkStride = (topk + 7) / 8 * 8;
        heapBytes = topkStride * FLOAT32_BYTES +
                topkStride * static_cast<int32_t>(sizeof(int64_t)) + 512;
    }
    // idx_calc + min burst (64*2 floats) + bitmap slack + optional AIV heap
    int32_t fixed = lutLength * INT32_BYTES + maskLength * 2 * FLOAT32_BYTES +
            256 + heapBytes;
    // per vector in a code tile: codes u8/half/i32, gather out, ip, l1, l2,
    // dist, bitmap byte
    int32_t perVec = lutLength *
                    (INT8_BYTES + HALF_BYTES + INT32_BYTES + FLOAT32_BYTES) +
            FLOAT32_BYTES * 4 + 1;
    if (perVec <= 0 || remainSize <= fixed) {
        return false;
    }
    int32_t code_tile_length = (remainSize - fixed) / perVec;
    if (code_tile_length >= 64) {
        code_tile_length = code_tile_length / 64 * 64;
    } else {
        code_tile_length = code_tile_length / MIN_CODE_TILE * MIN_CODE_TILE;
    }
    if (code_tile_length < MIN_CODE_TILE) {
        return false;
    }
    tiling.codeTileLength = code_tile_length;
    tiling.queryLutResident = queryLutResident;

    int32_t lutTileNum = 1;
    int32_t lastLutTileLength = lutLength;
    if (queryLutResident == 1) {
        int32_t lut_tile_from_select =
                dimLength / 8 * code_tile_length / lutDimLength;
        if (lut_tile_from_select < 1) {
            lut_tile_from_select = 1;
        }
        if (lutLength < lut_tile_from_select) {
            lutTileNum = 1;
            lutTileLength = lutLength;
            lastLutTileLength = lutLength;
        } else if (lutLength % lut_tile_from_select == 0) {
            lutTileNum = lutLength / lut_tile_from_select;
            lutTileLength = lut_tile_from_select;
            lastLutTileLength = lut_tile_from_select;
        } else {
            lutTileNum = lutLength / lut_tile_from_select + 1;
            lutTileLength = lut_tile_from_select;
            lastLutTileLength = lutLength % lut_tile_from_select;
        }
    } else {
        if (lutLength % lutTileLength == 0) {
            lutTileNum = lutLength / lutTileLength;
            lastLutTileLength = lutTileLength;
        } else {
            lutTileNum = lutLength / lutTileLength + 1;
            lastLutTileLength = lutLength % lutTileLength;
        }
    }

    tiling.lutLength = lutLength;
    tiling.lutDimLength = lutDimLength;
    tiling.lutTileNum = lutTileNum;
    tiling.lutTileLength = lutTileLength;
    tiling.lastLutTileLength = lastLutTileLength;
    return true;
}

static void SetDistTilingInfo(FaissDistIvfRabitqFp32L2TilingData& tiling) {
    // Dist is fused into the code-tile loop; keep distTileLength aligned with
    // code tiles.
    tiling.distTileLength = tiling.codeTileLength;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    FaissDistIvfRabitqFp32L2TilingData tiling;
    ASCENDC_RETURN_IF_NOT(context != nullptr, ge::GRAPH_FAILED);

    int metricType = *(context->GetAttrs()->GetAttrPointer<int>(0));
    if (metricType != METRIC_L2 && metricType != METRIC_INNER_PRODUCT) {
        return ge::GRAPH_FAILED;
    }
    tiling.metricType = metricType;
    int32_t topk = 0;
    if (context->GetAttrs() != nullptr &&
        context->GetAttrs()->GetAttrNum() > 1) {
        topk = *(context->GetAttrs()->GetAttrPointer<int>(1));
    }
    if (topk < 0 || topk > MAX_AIV_HEAP_K) {
        return ge::GRAPH_FAILED;
    }
    tiling.topk = topk;

    const auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (ubSize == 0) {
        return ge::GRAPH_FAILED;
    }
    if (!context->GetInputTensor(BASE)) {
        return ge::GRAPH_FAILED;
    }
    int32_t dimLength =
            context->GetInputShape(BASE)->GetStorageShape().GetDim(1);
    tiling.dimLength = dimLength * 8;
    if (!SetLutAndCodeTilingInfo(
                context, tiling, static_cast<int32_t>(ubSize), topk)) {
        return ge::GRAPH_FAILED;
    }
    SetDistTilingInfo(tiling);
    int32_t aivNum = static_cast<int32_t>(ascendcPlatform.GetCoreNumAiv());
    if (aivNum <= 0 || aivNum > kMaxAivCores) {
        aivNum = kMaxAivCores;
    }
    context->SetBlockDim(aivNum);
    int32_t nJobs = aivNum;
    if (context->GetInputShape(QUERYID) != nullptr) {
        nJobs = static_cast<int32_t>(
                context->GetInputShape(QUERYID)->GetStorageShape().GetDim(0));
        if (nJobs <= 0) {
            nJobs = aivNum;
        }
    }
    tiling.nJobs = nJobs;
    int32_t codeBlockLength =
            context->GetInputShape(BASE)->GetStorageShape().GetDim(0);
    tiling.codeBlockLength = codeBlockLength;
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    const int32_t maskLength = 64;
    size_t usrSize = static_cast<size_t>(aivNum) *
            static_cast<size_t>(
                             (codeBlockLength + maskLength - 1) / maskLength) *
            sizeof(uint64_t);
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
    const gert::Shape* input_shape = context->GetInputShape(BASE);
    if (input_shape == nullptr || input_shape->GetDimNum() != 2) {
        return GRAPH_FAILED;
    }
    int64_t n = input_shape->GetDim(0);
    if (n <= 0) {
        return GRAPH_FAILED;
    }
    int64_t nJobs = n;
    const gert::Shape* qidShape = context->GetInputShape(QUERYID);
    if (qidShape != nullptr && qidShape->GetDimNum() >= 1) {
        if (qidShape->GetDim(0) <= 0) {
            return GRAPH_FAILED;
        }
        nJobs = qidShape->GetDim(0);
    }
    gert::Shape* result = context->GetOutputShape(0);
    gert::Shape* minResult = context->GetOutputShape(1);
    gert::Shape* flag = context->GetOutputShape(2);
    if (result == nullptr || minResult == nullptr || flag == nullptr) {
        return GRAPH_FAILED;
    }
    const int64_t minPerJob = ((n + 63) / 64) * 2;
    result->SetDimNum(1);
    result->SetDim(0, nJobs * n);
    minResult->SetDimNum(1);
    minResult->SetDim(0, nJobs * minPerJob);
    flag->SetDimNum(1);
    flag->SetDim(0, nJobs * kFlagElemsPerJob);

    int64_t topk = 0;
    const int* topkAttr = nullptr;
    if (context->GetAttrs() != nullptr &&
        context->GetAttrs()->GetAttrNum() > 1) {
        topkAttr = context->GetAttrs()->GetAttrPointer<int>(1);
    }
    if (topkAttr != nullptr) {
        topk = *topkAttr;
    }
    gert::Shape* ids = context->GetOutputShape(3);
    if (ids != nullptr) {
        if (topk > 0) {
            result->SetDimNum(2);
            result->SetDim(0, nJobs);
            result->SetDim(1, topk);
            ids->SetDimNum(2);
            ids->SetDim(0, nJobs);
            ids->SetDim(1, topk);
        } else {
            ids->SetDimNum(1);
            ids->SetDim(0, 1);
        }
    }
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
    auto data_type = context->GetInputDataType(0);
    context->SetOutputDataType(0, data_type);
    context->SetOutputDataType(1, data_type);
    context->SetOutputDataType(2, ge::DataType::DT_UINT16);
    context->SetOutputDataType(3, ge::DataType::DT_INT64);
    return GRAPH_SUCCESS;
}
} // namespace ge

IMPL_OP_OPTILING(FaissDistIvfRabitqFp32L2)
        .Tiling(optiling::TilingFunc)
        .InferShape(ge::InferShape)
        .InferDataType(ge::InferDataType);
/* input:
 *      queryl2: batch
 *      querylut: batch * d / 4 * 16
 *      centroidslut: nlist * d / 4 * 16
 *      centroidsid: corenum
 *      base: ni * d/8
 *      offset: corenum
 *      actual_size: corenum
 *      indexl2: ni
 *      indexl1: ni
 *      indexesoffset: corenum
 * output:
 *      result: ||o - q||^2 = ||o - c||^2 + ||q - c||^2 - 2 <q - c, o - c>
 * max_result: 分块排序 flag:
 */
