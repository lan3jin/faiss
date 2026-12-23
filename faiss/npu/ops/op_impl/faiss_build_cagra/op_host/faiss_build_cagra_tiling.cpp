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
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>

#include "faiss_build_cagra/op_kernel/faiss_build_cagra_tiling_data.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint32_t kThreadsPerBlock = 512;
constexpr uint32_t kDistanceTeamSize = 8;
constexpr uint32_t kPruneTeamSize = 32;
// Keep the graph-build limits below synchronized with
// tools/cagra_build_generate_model.py.
constexpr uint32_t kMaxPruneIntermediateDegree = 128;
constexpr uint32_t kMaxBuildDim = 3072;
constexpr uint32_t kMaxSampleDegree = 32;
constexpr uint32_t kSizeEntryCount = 4;
constexpr uint32_t kMaxNodeNum =
        static_cast<uint32_t>(std::numeric_limits<int32_t>::max());

struct TilingArgs {
    uint32_t nodeNum = 0;
    uint32_t dim = 0;
    uint32_t intermediateDegree = 0;
    uint32_t sampleDegree = 0;
    uint32_t candidateDegree = 0;
    uint32_t outputDegree = 0;
};

bool ToPositiveUint32(int64_t value, uint32_t& result) {
    if (value <= 0 ||
        value > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    result = static_cast<uint32_t>(value);
    return true;
}

template <typename Shape>
bool HasShape(const Shape* tensor, std::initializer_list<int64_t> dimensions) {
    if (tensor == nullptr ||
        tensor->GetStorageShape().GetDimNum() != dimensions.size()) {
        return false;
    }
    size_t index = 0;
    for (int64_t dimension : dimensions) {
        if (tensor->GetStorageShape().GetDim(index++) != dimension) {
            return false;
        }
    }
    return true;
}

bool HasDegreeAttr(gert::TilingContext* context, uint32_t degree) {
    const auto* attrs = context->GetAttrs();
    const auto* value =
            attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(0);
    return value != nullptr && *value == static_cast<int64_t>(degree);
}

ge::graphStatus SetTiling(
        gert::TilingContext* context,
        const TilingArgs& args,
        uint32_t rowsPerBlock = kThreadsPerBlock) {
    if (context == nullptr || args.nodeNum < 2 || args.nodeNum > kMaxNodeNum ||
        rowsPerBlock == 0) {
        return ge::GRAPH_FAILED;
    }
    const auto platform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t aivNum = platform.GetCoreNumAiv();
    if (aivNum == 0) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t requiredBlocks = (args.nodeNum - 1) / rowsPerBlock + 1;
    const uint32_t blockNum = std::min(aivNum, requiredBlocks);

    auto* tiling = context->GetTilingData<CagraBuildTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling->nodeNum = args.nodeNum;
    tiling->dim = args.dim;
    tiling->intermediateDegree = args.intermediateDegree;
    tiling->sampleDegree = args.sampleDegree;
    tiling->candidateDegree = args.candidateDegree;
    tiling->outputDegree = args.outputDegree;
    tiling->blockNum = blockNum;
    context->SetBlockDim(blockNum);

    size_t* workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NndInitTiling(gert::TilingContext* context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* data = context->GetInputShape(0);
    const auto* graph = context->GetOutputShape(0);
    if (data == nullptr || graph == nullptr ||
        data->GetStorageShape().GetDimNum() != 2 ||
        graph->GetStorageShape().GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    TilingArgs args;
    if (!ToPositiveUint32(data->GetStorageShape().GetDim(0), args.nodeNum) ||
        !ToPositiveUint32(data->GetStorageShape().GetDim(1), args.dim) ||
        !ToPositiveUint32(
                graph->GetStorageShape().GetDim(1), args.intermediateDegree) ||
        args.nodeNum > kMaxNodeNum || args.dim > kMaxBuildDim ||
        args.intermediateDegree > kMaxPruneIntermediateDegree ||
        args.intermediateDegree >= args.nodeNum) {
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(graph, {args.nodeNum, args.intermediateDegree}) ||
        !HasShape(
                context->GetOutputShape(1),
                {args.nodeNum, args.intermediateDegree}) ||
        !HasDegreeAttr(context, args.intermediateDegree)) {
        return ge::GRAPH_FAILED;
    }
    return SetTiling(context, args);
}

ge::graphStatus NndSampleReverseTiling(gert::TilingContext* context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* graph = context->GetInputShape(0);
    const auto* forwardNew = context->GetOutputShape(0);
    if (graph == nullptr || forwardNew == nullptr ||
        graph->GetStorageShape().GetDimNum() != 2 ||
        forwardNew->GetStorageShape().GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    TilingArgs args;
    if (!ToPositiveUint32(graph->GetStorageShape().GetDim(0), args.nodeNum) ||
        !ToPositiveUint32(
                graph->GetStorageShape().GetDim(1), args.intermediateDegree) ||
        !ToPositiveUint32(
                forwardNew->GetStorageShape().GetDim(1), args.sampleDegree) ||
        args.nodeNum > kMaxNodeNum ||
        args.intermediateDegree > kMaxPruneIntermediateDegree ||
        args.intermediateDegree >= args.nodeNum ||
        args.sampleDegree > kMaxSampleDegree ||
        args.sampleDegree > args.intermediateDegree) {
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0; i < 4; ++i) {
        if (!HasShape(
                    context->GetOutputShape(i),
                    {args.nodeNum, args.sampleDegree})) {
            return ge::GRAPH_FAILED;
        }
    }
    if (!HasShape(
                context->GetOutputShape(4), {args.nodeNum, kSizeEntryCount})) {
        return ge::GRAPH_FAILED;
    }
    return SetTiling(context, args);
}

ge::graphStatus NndLocalJoinTiling(gert::TilingContext* context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* data = context->GetInputShape(0);
    const auto* forwardNew = context->GetInputShape(1);
    const auto* candidates = context->GetOutputShape(0);
    if (data == nullptr || forwardNew == nullptr || candidates == nullptr ||
        data->GetStorageShape().GetDimNum() != 2 ||
        forwardNew->GetStorageShape().GetDimNum() != 2 ||
        candidates->GetStorageShape().GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    TilingArgs args;
    if (!ToPositiveUint32(data->GetStorageShape().GetDim(0), args.nodeNum) ||
        !ToPositiveUint32(data->GetStorageShape().GetDim(1), args.dim) ||
        !ToPositiveUint32(
                forwardNew->GetStorageShape().GetDim(1), args.sampleDegree) ||
        !ToPositiveUint32(
                candidates->GetStorageShape().GetDim(1),
                args.candidateDegree) ||
        args.nodeNum > kMaxNodeNum || args.dim > kMaxBuildDim ||
        args.sampleDegree > kMaxSampleDegree ||
        args.candidateDegree > kMaxPruneIntermediateDegree ||
        args.sampleDegree > args.candidateDegree ||
        args.candidateDegree >= args.nodeNum) {
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 1; i <= 4; ++i) {
        if (!HasShape(
                    context->GetInputShape(i),
                    {args.nodeNum, args.sampleDegree})) {
            return ge::GRAPH_FAILED;
        }
    }
    if (!HasShape(context->GetInputShape(5), {args.nodeNum, kSizeEntryCount}) ||
        !HasShape(candidates, {args.nodeNum, args.candidateDegree}) ||
        !HasShape(
                context->GetOutputShape(1),
                {args.nodeNum, args.candidateDegree}) ||
        !HasShape(context->GetOutputShape(2), {args.nodeNum}) ||
        !HasDegreeAttr(context, args.candidateDegree)) {
        return ge::GRAPH_FAILED;
    }
    return SetTiling(context, args, kThreadsPerBlock / kDistanceTeamSize);
}

ge::graphStatus NndUpdateTiling(gert::TilingContext* context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* graph = context->GetInputShape(0);
    const auto* forwardNew = context->GetInputShape(2);
    const auto* candidates = context->GetInputShape(4);
    if (graph == nullptr || forwardNew == nullptr || candidates == nullptr ||
        graph->GetStorageShape().GetDimNum() != 2 ||
        forwardNew->GetStorageShape().GetDimNum() != 2 ||
        candidates->GetStorageShape().GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    TilingArgs args;
    if (!ToPositiveUint32(graph->GetStorageShape().GetDim(0), args.nodeNum) ||
        !ToPositiveUint32(
                graph->GetStorageShape().GetDim(1), args.intermediateDegree) ||
        !ToPositiveUint32(
                forwardNew->GetStorageShape().GetDim(1), args.sampleDegree) ||
        !ToPositiveUint32(
                candidates->GetStorageShape().GetDim(1),
                args.candidateDegree) ||
        args.nodeNum > kMaxNodeNum ||
        args.intermediateDegree > kMaxPruneIntermediateDegree ||
        args.intermediateDegree >= args.nodeNum ||
        args.sampleDegree > kMaxSampleDegree ||
        args.sampleDegree > args.intermediateDegree ||
        args.candidateDegree != args.intermediateDegree) {
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(
                context->GetInputShape(1),
                {args.nodeNum, args.intermediateDegree}) ||
        !HasShape(forwardNew, {args.nodeNum, args.sampleDegree}) ||
        !HasShape(context->GetInputShape(3), {args.nodeNum, kSizeEntryCount}) ||
        !HasShape(candidates, {args.nodeNum, args.candidateDegree}) ||
        !HasShape(
                context->GetInputShape(5),
                {args.nodeNum, args.candidateDegree}) ||
        !HasShape(context->GetInputShape(6), {args.nodeNum}) ||
        !HasShape(
                context->GetOutputShape(0),
                {args.nodeNum, args.intermediateDegree}) ||
        !HasShape(
                context->GetOutputShape(1),
                {args.nodeNum, args.intermediateDegree}) ||
        !HasShape(context->GetOutputShape(2), {1})) {
        return ge::GRAPH_FAILED;
    }
    return SetTiling(context, args);
}

ge::graphStatus PruneReverseTiling(gert::TilingContext* context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* input = context->GetInputShape(0);
    const auto* output = context->GetOutputShape(0);
    if (input == nullptr || output == nullptr ||
        input->GetStorageShape().GetDimNum() != 2 ||
        output->GetStorageShape().GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    TilingArgs args;
    if (!ToPositiveUint32(input->GetStorageShape().GetDim(0), args.nodeNum) ||
        !ToPositiveUint32(
                input->GetStorageShape().GetDim(1), args.intermediateDegree) ||
        !ToPositiveUint32(
                output->GetStorageShape().GetDim(1), args.outputDegree) ||
        args.nodeNum > kMaxNodeNum ||
        args.outputDegree > args.intermediateDegree ||
        args.outputDegree >= args.nodeNum ||
        args.intermediateDegree >= args.nodeNum ||
        args.intermediateDegree > kMaxPruneIntermediateDegree) {
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(output, {args.nodeNum, args.outputDegree}) ||
        !HasShape(
                context->GetOutputShape(1),
                {args.nodeNum, args.outputDegree}) ||
        !HasShape(context->GetOutputShape(2), {args.nodeNum}) ||
        !HasDegreeAttr(context, args.outputDegree)) {
        return ge::GRAPH_FAILED;
    }
    // Sixteen independent 32-thread teams share a 512-thread block; each team
    // owns one row.
    return SetTiling(context, args, kThreadsPerBlock / kPruneTeamSize);
}

ge::graphStatus MergeTiling(gert::TilingContext* context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* input = context->GetInputShape(0);
    if (input == nullptr || input->GetStorageShape().GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    TilingArgs args;
    if (!ToPositiveUint32(input->GetStorageShape().GetDim(0), args.nodeNum) ||
        !ToPositiveUint32(
                input->GetStorageShape().GetDim(1), args.outputDegree) ||
        args.nodeNum > kMaxNodeNum ||
        args.outputDegree > kMaxPruneIntermediateDegree ||
        args.outputDegree >= args.nodeNum) {
        return ge::GRAPH_FAILED;
    }
    if (!HasShape(
                context->GetInputShape(1), {args.nodeNum, args.outputDegree}) ||
        !HasShape(context->GetInputShape(2), {args.nodeNum}) ||
        !HasShape(
                context->GetOutputShape(0),
                {args.nodeNum, args.outputDegree})) {
        return ge::GRAPH_FAILED;
    }
    return SetTiling(context, args);
}

} // namespace

namespace optiling {
IMPL_OP_OPTILING(FaissCagraNndInit).Tiling(NndInitTiling);
IMPL_OP_OPTILING(FaissCagraNndSampleReverse).Tiling(NndSampleReverseTiling);
IMPL_OP_OPTILING(FaissCagraNndLocalJoin).Tiling(NndLocalJoinTiling);
IMPL_OP_OPTILING(FaissCagraNndUpdate).Tiling(NndUpdateTiling);
IMPL_OP_OPTILING(FaissCagraPruneReverse).Tiling(PruneReverseTiling);
IMPL_OP_OPTILING(FaissCagraMerge).Tiling(MergeTiling);
} // namespace optiling
