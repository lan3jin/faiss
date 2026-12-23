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

#include "faiss_dist_flat_l2_with950.h"

extern "C" __global__ __aicore__ void faiss_dist_flat_l2_with950(
        GM_ADDR queries,
        GM_ADDR mask,
        GM_ADDR codes,
        GM_ADDR l2PreNorm,
        GM_ADDR actualNum,
        GM_ADDR l2Distance,
        GM_ADDR l2DistanceMin,
        GM_ADDR flag,
        GM_ADDR workspace,
        GM_ADDR tiling) {
    if (workspace == nullptr) {
        return;
    }

    // 声明MIX 1:2模型：aicNum个AIC + 2*aicNum个AIV
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    REGISTER_TILING_DEFAULT(FaissDistFlatL2With950TilingData);
    GET_TILING_DATA_WITH_STRUCT(
            FaissDistFlatL2With950TilingData, tilingData, tiling);
    const FaissDistFlatL2With950TilingData* __restrict pTilingDevice =
            &tilingData;

    GM_ADDR usrWorkspace = GetUserWorkspace(workspace);

    IndexOps::FaissDistFlatL2With950<half> op;
    op.Init(queries,
            mask,
            codes,
            l2PreNorm,
            actualNum,
            l2Distance,
            l2DistanceMin,
            flag,
            pTilingDevice,
            usrWorkspace);

    if ASCEND_IS_AIC {
        op.RegisterMatmul();
        op.ProcessCube();
    }
    if ASCEND_IS_AIV {
        op.InitVectorBuffer();
        op.ProcessVector();
    }
    // 所有核共同收尾（SyncAll 是全局屏障，AIC/AIV 都必须参与）
    op.Finish();
}
