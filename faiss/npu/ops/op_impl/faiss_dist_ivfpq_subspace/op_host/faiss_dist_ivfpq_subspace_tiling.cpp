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

#include <limits>
#include "register/op_def_registry.h"
#include "tiling/matrix/matmul_tiling.h"
#include "tiling/matrix/matmul_tilingdata.h"
#include "tiling/platform/platform_ascendc.h"

#include "faiss_dist_ivfpq_subspace/op_kernel/faiss_dist_ivfpq_subspace_tiling_data.h"
#include "tiling/tiling_api.h"

namespace {
constexpr uint32_t N_BLOCK_BASE_SIZE = 128;
constexpr uint32_t ONE = 1;
constexpr uint32_t BATCH_MIN = 1;
constexpr uint32_t BATCH_MAX = 256;
constexpr uint32_t BATCH_TILE_SIZE = 16;
constexpr uint32_t KSUB_DEFAULT = 256;
constexpr uint32_t FLOAT_DATA_BLOCK_SIZE = 8;
constexpr uint32_t MAX_SUBSPACE_NUM_FOR_DATACOPY_GAP = 2048;
constexpr uint32_t MAX_UINT16_VALUE = std::numeric_limits<uint16_t>::max();
constexpr int64_t METRIC_INNER_PRODUCT = 0;
constexpr int64_t METRIC_L2 = 1;
} // namespace

using namespace matmul_tiling;

namespace optiling {

class IvfpqSubspaceTiling {
   public:
    ge::graphStatus ProcessTiling(
            gert::TilingContext* context,
            FaissDistIvfpqSubspaceTilingData& tilingData);

   private:
    ge::graphStatus GetNpuInfo();
    ge::graphStatus ProcessInput();
    ge::graphStatus Split();
    ge::graphStatus FillTilingData();
    ge::graphStatus SetExtraConfig();
    ge::graphStatus CubeTiling();

   private:
    gert::TilingContext* context_ = nullptr;
    FaissDistIvfpqSubspaceTilingData* tilingData_ = nullptr;

    uint32_t workSpaceSize_ = 0;
    uint64_t tilingKey_ = 0;

    uint32_t batch_ = 0;
    uint32_t dim_ = 0;
    uint32_t subSpaceNum_ = 0;
    uint32_t kSub_ = 0;
    uint32_t dSub_ = 0;
    uint32_t metricType_ = METRIC_L2;

    uint32_t nBlockTile_ = 0;
    uint32_t nBlockNum_ = 0;
    uint32_t batchTile_ = 0;
    uint32_t totalTaskNum_ = 0;

    uint32_t aicNum_ = 0;
    uint32_t usedAicNum_ = 0;
};

ge::graphStatus IvfpqSubspaceTiling::GetNpuInfo() {
    auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    aicNum_ = ascendcPlatform.GetCoreNumAic();
    workSpaceSize_ = ascendcPlatform.GetLibApiWorkSpaceSize();

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IvfpqSubspaceTiling::ProcessInput() {
    // InTensor
    if (context_->GetInputShape(0) == nullptr ||
        context_->GetInputShape(1) == nullptr ||
        context_->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto queryShape =
            context_->GetInputShape(0)->GetStorageShape(); // 第0个输入 query
    auto queryDimNum = queryShape.GetDimNum();
    auto codeBookShape =
            context_->GetInputShape(1)->GetStorageShape(); // 第1个输入 codeBook
    auto codeBookDimNum = codeBookShape.GetDimNum();
    if (queryDimNum != 2U || codeBookDimNum != 3U) {
        return ge::GRAPH_FAILED;
    }

    int64_t batch = queryShape.GetDim(0);
    int64_t dim = queryShape.GetDim(1);
    int64_t subSpaceNum = codeBookShape.GetDim(0);
    int64_t kSub = codeBookShape.GetDim(1);
    int64_t dSub = codeBookShape.GetDim(2);
    if (batch < BATCH_MIN || batch > BATCH_MAX || dim <= 0 ||
        subSpaceNum <= 0 || kSub <= 0 || dSub <= 0 ||
        dim > std::numeric_limits<uint32_t>::max() ||
        subSpaceNum > std::numeric_limits<uint32_t>::max() ||
        kSub > std::numeric_limits<uint32_t>::max() ||
        dSub > std::numeric_limits<uint32_t>::max()) {
        return ge::GRAPH_FAILED;
    }

    auto metricType = context_->GetAttrs()->GetAttrPointer<int64_t>(0);
    if (metricType == nullptr ||
        (*metricType != METRIC_INNER_PRODUCT && *metricType != METRIC_L2)) {
        return ge::GRAPH_FAILED;
    }

    if (kSub != KSUB_DEFAULT ||
        subSpaceNum > std::numeric_limits<int64_t>::max() /
                        static_cast<int64_t>(dSub) ||
        dim != subSpaceNum * dSub ||
        (dSub >= FLOAT_DATA_BLOCK_SIZE && dSub % FLOAT_DATA_BLOCK_SIZE != 0) ||
        kSub % N_BLOCK_BASE_SIZE != 0) {
        return ge::GRAPH_FAILED;
    }

    batch_ = static_cast<uint32_t>(batch);
    dim_ = static_cast<uint32_t>(dim);
    subSpaceNum_ = static_cast<uint32_t>(subSpaceNum);
    kSub_ = static_cast<uint32_t>(kSub);
    dSub_ = static_cast<uint32_t>(dSub);
    metricType_ = static_cast<uint32_t>(*metricType);

    uint64_t dSubBlocks = static_cast<uint64_t>(dSub_) / FLOAT_DATA_BLOCK_SIZE;
    uint64_t querySrcGap =
            static_cast<uint64_t>(dim_ - dSub_) / FLOAT_DATA_BLOCK_SIZE;
    uint64_t distanceDstGap = (static_cast<uint64_t>(subSpaceNum_) * kSub_ -
                               N_BLOCK_BASE_SIZE / 2) /
            FLOAT_DATA_BLOCK_SIZE;
    bool usesAlignedCubePath = dSub_ >= FLOAT_DATA_BLOCK_SIZE;
    if (subSpaceNum_ > MAX_SUBSPACE_NUM_FOR_DATACOPY_GAP ||
        distanceDstGap > MAX_UINT16_VALUE ||
        (usesAlignedCubePath &&
         (dSubBlocks > MAX_UINT16_VALUE || querySrcGap > MAX_UINT16_VALUE))) {
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IvfpqSubspaceTiling::Split() {
    nBlockTile_ = N_BLOCK_BASE_SIZE;
    nBlockNum_ = kSub_ / nBlockTile_;
    batchTile_ = batch_ > BATCH_TILE_SIZE && batch_ % BATCH_TILE_SIZE == 0
            ? BATCH_TILE_SIZE
            : batch_;
    totalTaskNum_ = subSpaceNum_ * nBlockNum_ * (batch_ / batchTile_);
    usedAicNum_ = std::max(std::min(totalTaskNum_, aicNum_), ONE);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IvfpqSubspaceTiling::CubeTiling() {
    auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    MatmulApiTiling cubeTiling(ascendcPlatform);
    cubeTiling.SetAType(
            TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    cubeTiling.SetBType(
            TPosition::GM,
            CubeFormat::ND,
            matmul_tiling::DataType::DT_FLOAT,
            true);
    cubeTiling.SetCType(
            TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    cubeTiling.SetShape(batchTile_, nBlockTile_, dSub_);
    cubeTiling.SetOrgShape(batchTile_, nBlockTile_, dim_, dSub_);
    cubeTiling.SetBufferSpace(-1, -1, -1);
    int ret = cubeTiling.GetTiling(tilingData_->cubeTiling);
    if (ret == -1) {
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IvfpqSubspaceTiling::FillTilingData() {
    tilingData_->batch = batch_;
    tilingData_->batchTile = batchTile_;
    tilingData_->subSpaceNum = subSpaceNum_;
    tilingData_->dim = dim_;
    tilingData_->kSub = kSub_;
    tilingData_->dSub = dSub_;
    tilingData_->metricType = metricType_;

    tilingData_->nBlockTile = nBlockTile_;
    tilingData_->nBlockNum = nBlockNum_;
    tilingData_->totalTaskNum = totalTaskNum_;

    tilingData_->usedCoreNum = usedAicNum_;
    tilingData_->tilingKey = tilingKey_;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IvfpqSubspaceTiling::SetExtraConfig() {
    context_->SetBlockDim(tilingData_->usedCoreNum);
    context_->SetTilingKey(tilingData_->tilingKey);

    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    size_t userSize = 0;
    if (dSub_ >= FLOAT_DATA_BLOCK_SIZE) {
        userSize = static_cast<size_t>(batchTile_) * nBlockTile_ *
                totalTaskNum_ *
                sizeof(float); // M * N * totalTaskNum * dataTypeSize
    }
    currentWorkspace[0] = static_cast<size_t>(workSpaceSize_) + userSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IvfpqSubspaceTiling::ProcessTiling(
        gert::TilingContext* context,
        FaissDistIvfpqSubspaceTilingData& tilingData) {
    context_ = context;
    tilingData_ = &tilingData;
    if (GetNpuInfo() != ge::GRAPH_SUCCESS ||
        ProcessInput() != ge::GRAPH_SUCCESS || Split() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (dSub_ >= FLOAT_DATA_BLOCK_SIZE && CubeTiling() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (FillTilingData() != ge::GRAPH_SUCCESS ||
        SetExtraConfig() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static bool IsTilingContextReady(gert::TilingContext* context) {
    return context != nullptr && context->GetRawTilingData() != nullptr;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    if (!IsTilingContextReady(context)) {
        return ge::GRAPH_FAILED;
    }

    IvfpqSubspaceTiling ivfpqSubTiling;
    FaissDistIvfpqSubspaceTilingData* tilingData =
            context->GetTilingData<FaissDistIvfpqSubspaceTilingData>();
    if (tilingData == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto ret = ivfpqSubTiling.ProcessTiling(context, *tilingData);
    if (ret != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(FaissDistIvfpqSubspace).Tiling(TilingFunc);
} // namespace optiling
