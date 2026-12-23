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

#include "faiss_dist_flat_int8_l2.h"

extern "C" __global__ __aicore__ void faiss_dist_flat_int8_l2(
        GM_ADDR queries,
        GM_ADDR mask,
        GM_ADDR codes,
        GM_ADDR norm,
        GM_ADDR actualSize,
        GM_ADDR distance,
        GM_ADDR distanceMin,
        GM_ADDR flag,
        GM_ADDR workspace,
        GM_ADDR tiling) {
    if (workspace == nullptr) {
        return;
    }

    REGISTER_TILING_DEFAULT(FaissDistFlatInt8L2TilingData);
    GET_TILING_DATA_WITH_STRUCT(
            FaissDistFlatInt8L2TilingData, tilingData, tiling);
    IndexOps::FaissDistFlatInt8L2 op(tilingData, false);
    if ASCEND_IS_AIV {
        op.Init(queries,
                mask,
                codes,
                norm,
                actualSize,
                distance,
                distanceMin,
                flag);
    }
    op.Process();
}
