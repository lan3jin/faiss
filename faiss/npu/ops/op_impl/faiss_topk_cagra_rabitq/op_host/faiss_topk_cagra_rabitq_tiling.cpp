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
#include <cmath>
#include <cstdint>
#include <limits>

#include "faiss_topk_cagra_rabitq/op_kernel/faiss_topk_cagra_rabitq_tiling_data.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
constexpr uint32_t CAGRA_INDEX_INTERNAL_TOPK = 64;
constexpr uint32_t CAGRA_MAX_TOPK = 1024;
constexpr uint32_t CAGRA_MAX_BLOCK_DIM = 65535;
constexpr int64_t CAGRA_PRECOMPUTE_ELEMENTS = 4;
constexpr uint64_t CAGRA_TILING_KEY_SCALE = 10000;

uint32_t RoundUpPowerOfTwo(uint32_t value) {
    uint32_t result = 1;
    while (result < value) {
        result <<= 1;
    }
    return result;
}

bool IsSupportedDim(uint32_t value) {
    return value % CAGRA_RABITQ_DIM_ALIGNMENT == 0 &&
            (value == 64 || value == 128 || value == 256 || value == 512 ||
             value == 1024 || value == 1536 || value == 3072);
}

bool IsSupportedGraphDegree(uint32_t value) {
    return value == 64 || value == 128 || value == 256 || value == 512;
}
} // namespace

ge::graphStatus TilingFunc(gert::TilingContext* context) {
    if (context == nullptr || context->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0; i < 7; ++i) {
        if (context->GetInputShape(i) == nullptr) {
            return ge::GRAPH_FAILED;
        }
    }
    for (uint32_t i = 0; i < 2; ++i) {
        if (context->GetOutputShape(i) == nullptr) {
            return ge::GRAPH_FAILED;
        }
    }
    auto ascendPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    size_t systemWorkspacesSize = ascendPlatform.GetLibApiWorkSpaceSize();
    currentWorkspace[0] = systemWorkspacesSize;

    const auto queryShape = context->GetInputShape(0)->GetStorageShape();
    const auto graphShape = context->GetInputShape(1)->GetStorageShape();
    const auto baseShape = context->GetInputShape(3)->GetStorageShape();
    if (queryShape.GetDimNum() != 2 || graphShape.GetDimNum() != 2 ||
        baseShape.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const int64_t rawBlockNumber = queryShape.GetDim(0);
    const int64_t rawDim = queryShape.GetDim(1);
    const int64_t rawGraphRows = graphShape.GetDim(0);
    const int64_t rawGraphDegree = graphShape.GetDim(1);
    const int64_t rawBaseNumber = baseShape.GetDim(0);
    const int64_t rawBaseDim = baseShape.GetDim(1);
    const auto* top_k_attr = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    if (top_k_attr == nullptr || rawBlockNumber <= 0 || rawDim <= 0 ||
        rawGraphRows <= 1 || rawGraphDegree <= 0 || rawBaseNumber <= 1 ||
        rawBaseDim <= 0 || rawGraphRows != rawBaseNumber ||
        rawDim != rawBaseDim ||
        rawBlockNumber > std::numeric_limits<uint32_t>::max() ||
        rawDim > std::numeric_limits<uint32_t>::max() ||
        rawGraphDegree > std::numeric_limits<uint32_t>::max() ||
        rawBaseNumber > std::numeric_limits<uint32_t>::max() ||
        *top_k_attr <= 0 ||
        *top_k_attr > std::numeric_limits<uint32_t>::max()) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t block_number = static_cast<uint32_t>(rawBlockNumber);
    const uint32_t dim = static_cast<uint32_t>(rawDim);
    const uint32_t graph_degree = static_cast<uint32_t>(rawGraphDegree);
    uint32_t top_k = static_cast<uint32_t>(*top_k_attr);
    const uint32_t number_of_base = static_cast<uint32_t>(rawBaseNumber);
    if (block_number == 0 || block_number > CAGRA_MAX_BLOCK_DIM ||
        !IsSupportedDim(dim) || !IsSupportedGraphDegree(graph_degree) ||
        number_of_base <= 1 || top_k == 0 || top_k > CAGRA_MAX_TOPK ||
        top_k > number_of_base) {
        return ge::GRAPH_FAILED;
    }
    const auto visitedShape = context->GetInputShape(2)->GetStorageShape();
    const auto precomputeShape = context->GetInputShape(4)->GetStorageShape();
    const auto codeShape = context->GetInputShape(5)->GetStorageShape();
    const auto rotatedShape = context->GetInputShape(6)->GetStorageShape();
    const auto distancesShape = context->GetOutputShape(0)->GetStorageShape();
    const auto indicesShape = context->GetOutputShape(1)->GetStorageShape();
    if (visitedShape.GetDimNum() != 2 || precomputeShape.GetDimNum() != 1 ||
        codeShape.GetDimNum() != 1 || rotatedShape.GetDimNum() != 1 ||
        distancesShape.GetDimNum() != 2 || indicesShape.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const int64_t hashWords = (rawBaseNumber + 31) / 32;
    const int64_t queryCodeBytes = (rawDim + 7) / 8 * CAGRA_RABITQ_QUERY_BITS;
    const int64_t baseCodeBytes =
            queryCodeBytes + CAGRA_PRECOMPUTE_ELEMENTS * sizeof(float);
    // Query precomputes/codes and base codes use the flattened Host layout.
    // Visited rows may include unused capacity, but the row stride is exact.
    if (visitedShape.GetDim(0) < rawBlockNumber ||
        visitedShape.GetDim(1) != hashWords ||
        precomputeShape.GetDim(0) !=
                rawBlockNumber * CAGRA_PRECOMPUTE_ELEMENTS ||
        codeShape.GetDim(0) != rawBaseNumber * baseCodeBytes ||
        rotatedShape.GetDim(0) != rawBlockNumber * queryCodeBytes ||
        distancesShape.GetDim(0) != rawBlockNumber ||
        distancesShape.GetDim(1) != top_k ||
        indicesShape.GetDim(0) != rawBlockNumber ||
        indicesShape.GetDim(1) != top_k) {
        return ge::GRAPH_FAILED;
    }
    uint32_t internal_top_k =
            RoundUpPowerOfTwo(std::max(top_k, CAGRA_INDEX_INTERNAL_TOPK));
    if (FaissTopkCagraRabitqLocalMemoryBytes(
                dim, graph_degree, internal_top_k) >
        CAGRA_RABITQ_LOCAL_MEMORY_SIZE) {
        return ge::GRAPH_FAILED;
    }
    auto* tiling = context->GetTilingData<FaissTopkCagraRabitqTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // Each query owns one logical block; do not clamp to physical core count.
    context->SetBlockDim(block_number);
    context->SetTilingKey(
            static_cast<uint64_t>(graph_degree) * CAGRA_TILING_KEY_SCALE +
            internal_top_k);
    context->SetLocalMemorySize(CAGRA_RABITQ_LOCAL_MEMORY_SIZE);

    tiling->size = number_of_base;
    tiling->dim = dim;
    tiling->graphDegree = graph_degree;
    tiling->topK = top_k;
    tiling->internalTopK = internal_top_k;

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace optiling {
IMPL_OP_OPTILING(FaissTopkCagraRabitq).Tiling(TilingFunc);
} // namespace optiling
