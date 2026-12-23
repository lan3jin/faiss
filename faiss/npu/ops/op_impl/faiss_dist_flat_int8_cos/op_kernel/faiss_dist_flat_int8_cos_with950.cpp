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

#include "faiss_dist_flat_int8_cos_with950.h"

extern "C" __global__ __aicore__ void faiss_dist_flat_int8_cos_with950(
        GM_ADDR queryData,
        GM_ADDR mask,
        GM_ADDR baseData,
        GM_ADDR queryNormData,
        GM_ADDR baseNormData,
        GM_ADDR actualSize,
        GM_ADDR result,
        GM_ADDR resultMax,
        GM_ADDR flag,
        GM_ADDR workspace,
        GM_ADDR tiling) {
    if (workspace == nullptr) {
        return;
    }

    // 声明MIX 1:2模型：aicNum个AIC + 2*aicNum个AIV
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    REGISTER_TILING_DEFAULT(FaissDistFlatInt8CosWith950TilingData);
    GET_TILING_DATA_WITH_STRUCT(
            FaissDistFlatInt8CosWith950TilingData, tilingData, tiling);

    IndexOps::FaissDistFlatInt8CosWith950 op(tilingData);

    // Matmul 结果 workspace 由 AIC 与其配对的 2 个 AIV 共享。
    GM_ADDR usrWorkspace = GetUserWorkspace(workspace);
    op.Init(queryData,
            mask,
            baseData,
            queryNormData,
            baseNormData,
            actualSize,
            result,
            resultMax,
            flag,
            usrWorkspace);
    op.Process();
}
