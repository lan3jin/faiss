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
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

#include "faiss_encode_ivfpq_residual/op_kernel/faiss_encode_ivfpq_residual_tiling_data.h"

namespace {
constexpr int64_t kSubquantizerCodes = 256;
constexpr size_t kFloatBytes = sizeof(float);
constexpr uint32_t kVectorsPerTask = 128;
constexpr size_t kUbReserveBytes = 1024;
} // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    if (context == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetInputShape(1) == nullptr ||
        context->GetInputShape(2) == nullptr ||
        context->GetInputShape(3) == nullptr ||
        context->GetOutputShape(0) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto* tiling = context->GetTilingData<FaissEncodeIvfpqResidualTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto queryShape = context->GetInputShape(0)->GetStorageShape();
    const auto centroidShape = context->GetInputShape(1)->GetStorageShape();
    const auto assignmentShape = context->GetInputShape(2)->GetStorageShape();
    const auto codebookShape = context->GetInputShape(3)->GetStorageShape();
    const auto codeShape = context->GetOutputShape(0)->GetStorageShape();
    if (queryShape.GetDimNum() != 2 || centroidShape.GetDimNum() != 2 ||
        assignmentShape.GetDimNum() != 1 || codebookShape.GetDimNum() != 3 ||
        codeShape.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }

    const int64_t batch = queryShape.GetDim(0);
    const int64_t dim = queryShape.GetDim(1);
    const int64_t nlist = centroidShape.GetDim(0);
    const int64_t subSpaceNum = codebookShape.GetDim(0);
    const int64_t ksub = codebookShape.GetDim(1);
    const int64_t dsub = codebookShape.GetDim(2);
    if (batch <= 0 || dim <= 0 || nlist <= 0 || subSpaceNum <= 0 ||
        ksub != kSubquantizerCodes || dsub <= 0 || dsub % 8 != 0 ||
        centroidShape.GetDim(1) != dim || assignmentShape.GetDim(0) != batch ||
        codeShape.GetDim(0) != batch || codeShape.GetDim(1) != subSpaceNum ||
        dim != subSpaceNum * dsub ||
        batch > std::numeric_limits<uint32_t>::max() ||
        dim > std::numeric_limits<uint32_t>::max() ||
        nlist > std::numeric_limits<uint32_t>::max() ||
        subSpaceNum > std::numeric_limits<uint32_t>::max()) {
        return ge::GRAPH_FAILED;
    }

    const auto platform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    const uint64_t requiredUb = (kSubquantizerCodes + 4) *
                    static_cast<uint64_t>(dsub) * kFloatBytes +
            (kSubquantizerCodes + 8) * kFloatBytes + kUbReserveBytes;
    const uint32_t aicNum = platform.GetCoreNumAic();
    if (aicNum == 0 || requiredUb > ubSize) {
        return ge::GRAPH_FAILED;
    }

    const uint64_t vectorTileNum =
            (static_cast<uint64_t>(batch) + kVectorsPerTask - 1) /
            kVectorsPerTask;
    const uint64_t taskNum = vectorTileNum * subSpaceNum;
    if (taskNum > std::numeric_limits<uint32_t>::max()) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t aicNeeded = (taskNum + 1) / 2;
    tiling->batch = static_cast<uint32_t>(batch);
    tiling->dim = static_cast<uint32_t>(dim);
    tiling->nlist = static_cast<uint32_t>(nlist);
    tiling->subSpaceNum = static_cast<uint32_t>(subSpaceNum);
    tiling->dSub = static_cast<uint32_t>(dsub);
    tiling->vectorTile = kVectorsPerTask;
    tiling->taskNum = static_cast<uint32_t>(taskNum);
    tiling->usedCoreNum = static_cast<uint32_t>(
            std::min<uint64_t>(std::max<uint64_t>(aicNeeded, 1), aicNum));
    context->SetBlockDim(tiling->usedCoreNum);

    size_t* workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaceSizes[0] = platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FaissEncodeIvfpqResidual).Tiling(TilingFunc);
} // namespace optiling
