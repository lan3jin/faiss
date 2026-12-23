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

#include "faiss_dist_flat_ip_with950.h"

extern "C" __global__ __aicore__ void faiss_dist_flat_ip_with950(
        GM_ADDR query,
        GM_ADDR mask,
        GM_ADDR shaped,
        GM_ADDR actualSize,
        GM_ADDR dist,
        GM_ADDR maxDist,
        GM_ADDR flag,
        GM_ADDR workspace,
        GM_ADDR tiling) {
    if (GetSysWorkSpacePtr() == nullptr) {
        return;
    }

    // 声明 MIX 1:2 模型：cubeCoreNum 个 AIC + 2*cubeCoreNum 个 AIV，
    // GetBlockIdx() 返回 cube 组号 0..cubeCoreNum-1
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    REGISTER_TILING_DEFAULT(FaissDistFlatIpWith950TilingData);
    GET_TILING_DATA_WITH_STRUCT(
            FaissDistFlatIpWith950TilingData, tilingData, tiling);

    // 必须从 extern 函数的 workspace 参数获取用户 workspace，不能用
    // GetSysWorkSpacePtr()
    GM_ADDR usrWorkspace = GetUserWorkspace(workspace);
    IndexOps::FaissDistFlatIpWith950 op(tilingData);
    op.Init(query, mask, shaped, actualSize, dist, maxDist, flag, usrWorkspace);
    op.Process();
}
