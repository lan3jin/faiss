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

#include "faiss_dist_flat_l2.h"

extern "C" __global__ __aicore__ void faiss_dist_flat_l2(
        GM_ADDR queries,
        GM_ADDR mask,
        GM_ADDR shaped,
        GM_ADDR l2PreNorm,
        GM_ADDR actualSize,
        GM_ADDR l2Distance,
        GM_ADDR l2DistanceMin,
        GM_ADDR flag,
        GM_ADDR workspace,
        GM_ADDR tiling) {
    if (workspace == nullptr) {
        return;
    }

    REGISTER_TILING_DEFAULT(FaissDistFlatL2TilingData);
    GET_TILING_DATA_WITH_STRUCT(FaissDistFlatL2TilingData, tilingData, tiling);
    const FaissDistFlatL2TilingData* __restrict pTilingDevice = &tilingData;
    IndexOps::FaissDistFlatL2<half> op;
    if ASCEND_IS_AIV {
        op.Init(queries,
                mask,
                shaped,
                l2PreNorm,
                actualSize,
                l2Distance,
                l2DistanceMin,
                flag,
                pTilingDevice);
    }
    op.process();
}
