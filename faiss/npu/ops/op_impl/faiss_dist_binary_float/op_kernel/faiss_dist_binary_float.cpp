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

#include "faiss_dist_binary_float.h"

extern "C" __global__ __aicore__ void faiss_dist_binary_float(
        GM_ADDR queries,
        GM_ADDR shaped,
        GM_ADDR actualSize,
        GM_ADDR dist,
        GM_ADDR maxDist,
        GM_ADDR flag,
        GM_ADDR workspace,
        GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if (GetSysWorkSpacePtr() == nullptr) {
        return;
    }
    REGISTER_TILING_DEFAULT(FaissDistBinaryFloatTilingData);
    GET_TILING_DATA_WITH_STRUCT(
            FaissDistBinaryFloatTilingData, tilingData, tiling);
    IndexOps::FaissDistBinaryFloatKernel<
            FaissDistBinaryFloatTilingData,
            false,
            false>
            op(tilingData);
    if ASCEND_IS_AIV {
        op.Init(queries,
                shaped,
                actualSize,
                nullptr,
                nullptr,
                dist,
                maxDist,
                flag);
    }
    op.Process();
}
