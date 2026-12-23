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

#include "faiss_encode_rabitq_precompute/op_kernel/faiss_encode_rabitq_precompute_tiling_data.h"

namespace {
static const int64_t FLOAT32_BYTES = 4;
static const int64_t UINT8_BYTES = 1;
static const int32_t MAX_PER_LOOP_PROCESS_LEN = 4096; // 每个循环处理的最大长度
} // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    FaissEncodeRabitqPrecomputeTilingData tiling;
    std::memset(&tiling, 0, sizeof(tiling));
    ASCENDC_RETURN_IF_NOT(context != nullptr, ge::GRAPH_FAILED);

    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int* metric = attrs->GetAttrPointer<int>(0);
    if (metric == nullptr) {
        return ge::GRAPH_FAILED;
    }
    int metricType = *metric;
    if (metricType != 0 && metricType != 1) { // 0: L2, 1: IP
        return ge::GRAPH_FAILED;
    }
    tiling.metricType = metricType;

    const auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ub_size = 0;
    int32_t aivector_num =
            static_cast<int32_t>(ascendcPlatform.GetCoreNumAiv());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
    // 从context中获取 vec_num、dim_len
    if (!context->GetInputShape(1)) {
        return ge::GRAPH_FAILED;
    }
    int32_t vec_num = context->GetInputShape(1)->GetStorageShape().GetDim(0);
    int32_t dim_len = context->GetInputShape(1)->GetStorageShape().GetDim(1);
    if (dim_len <= 0 || dim_len % 8 != 0 || dim_len % 64 != 0) {
        return ge::GRAPH_FAILED;
    }

    tiling.vecNumLength = vec_num;
    tiling.dimLength = dim_len;

    int32_t needCores = vec_num > 0 ? vec_num : 1;
    int32_t blockDim = aivector_num < needCores ? aivector_num : needCores;
    context->SetBlockDim(blockDim);

    // 根据 dim_len 等，确定tileLength：表示每次循环处理的向量数量
    int32_t tileLength = (ub_size - 2048) /
            (dim_len * FLOAT32_BYTES * 10 * 2 + FLOAT32_BYTES * 2) / 16 * 16;
    int32_t tileLengthStage1 = (ub_size - 2048 - dim_len * FLOAT32_BYTES) /
            (dim_len * FLOAT32_BYTES * 2 + dim_len / 8 * UINT8_BYTES +
             FLOAT32_BYTES * 2) /
            16 * 16;
    int32_t tileLengthStage2 = (ub_size - 2048 - FLOAT32_BYTES * 2) /
            (5 * FLOAT32_BYTES * 2) / 16 * 16;

    if (tileLengthStage1 > MAX_PER_LOOP_PROCESS_LEN) {
        tileLengthStage1 = MAX_PER_LOOP_PROCESS_LEN;
    }
    if (tileLengthStage2 > MAX_PER_LOOP_PROCESS_LEN) {
        tileLengthStage2 = MAX_PER_LOOP_PROCESS_LEN;
    }
    if (tileLength <= 0 || tileLengthStage1 <= 0 || tileLengthStage2 <= 0) {
        return ge::GRAPH_FAILED;
    }

    tiling.tileLengthStage1 = tileLengthStage1;
    tiling.tileLengthStage2 = tileLengthStage2;
    tiling.tileLength = tileLength;

    // 设置工作空间大小和分块数据。
    if (!context->GetWorkspaceSizes(1)) {
        return ge::GRAPH_FAILED;
    }
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    size_t usrSize = 0;
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    if (context == nullptr || context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }

    if (sizeof(tiling) > context->GetRawTilingData()->GetCapacity()) {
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
    const gert::Shape* shape = context->GetInputShape(1); // vec*dim
    if (shape == nullptr || shape->GetDimNum() < 2) {
        return GRAPH_FAILED;
    }
    uint32_t numCode = shape->GetDim(0);
    uint32_t dim = shape->GetDim(1);
    if (dim == 0 || dim % 8 != 0 || dim % 64 != 0) {
        return GRAPH_FAILED;
    }
    gert::Shape shape1({numCode, dim / 8});
    gert::Shape shape2({numCode});

    gert::Shape* out_shape0 = context->GetOutputShape(0);
    gert::Shape* out_shape1 = context->GetOutputShape(1);
    gert::Shape* out_shape2 = context->GetOutputShape(2);
    if (out_shape0 == nullptr || out_shape1 == nullptr ||
        out_shape2 == nullptr) {
        return GRAPH_FAILED;
    }
    *out_shape0 = shape1;
    *out_shape1 = shape2;
    *out_shape2 = shape2;

    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
    auto data_type = context->GetInputDataType(1);
    context->SetOutputDataType(0, ge::DataType::DT_UINT8);
    context->SetOutputDataType(1, data_type);
    context->SetOutputDataType(2, data_type);

    return GRAPH_SUCCESS;
}
} // namespace ge

IMPL_OP_OPTILING(FaissEncodeRabitqPrecompute)
        .Tiling(optiling::TilingFunc)
        .InferShape(ge::InferShape)
        .InferDataType(ge::InferDataType);

/* input:
 *      indexes: n * d
 *      centroid: 1 * d
 *      centroidl2: 1
 * output:
 *      codes_result: indexes - centroid 取符号 -> n * d/8
 *      l2_result: ||indexes - centroid||^2 = ||indexes||^2 - 2<indexes,
 * centroid> + ||centroid||^2 -> n  (IP: ||indexes
 * - centroid||^2 - ||indexes||^2) l1_result: 2||indexes - centroid||^2 *
 * sqrt(d) / ||indexes - centroid||1 -> n
 */
