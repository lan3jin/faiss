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

#include "faiss_encode_ivfpq_residual.h"

extern "C" __global__ __aicore__ void faiss_encode_ivfpq_residual(
        GM_ADDR query,
        GM_ADDR centroids,
        GM_ADDR assignments,
        GM_ADDR codebook,
        GM_ADDR codes,
        GM_ADDR workspace,
        GM_ADDR tiling) {
    (void)workspace;
    REGISTER_TILING_DEFAULT(FaissEncodeIvfpqResidualTilingData);
    GET_TILING_DATA_WITH_STRUCT(
            FaissEncodeIvfpqResidualTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIV {
        AscendC::FaissEncodeIvfpqResidual op;
        op.Init(query, centroids, assignments, codebook, codes, tilingData);
        op.Process();
    }
}
