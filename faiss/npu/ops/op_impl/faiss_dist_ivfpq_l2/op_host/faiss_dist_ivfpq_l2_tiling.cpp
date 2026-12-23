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

#include "faiss_dist_ivfpq_l2_tiling.h"

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    if (context == nullptr || context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }

    IvfpqSearchDistanceL2Tiling ivfpqTiling;
    AscendcIvfpqSearchDistanceTopKTilingData* tilingData =
            context->GetTilingData<AscendcIvfpqSearchDistanceTopKTilingData>();
    if (tilingData == nullptr) {
        return ge::GRAPH_FAILED;
    }

    return ivfpqTiling.ProcessTiling(context, *tilingData, ReduceMode::L2);
}
IMPL_OP_OPTILING(FaissDistIvfpqL2).Tiling(TilingFunc);
} // namespace optiling
