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

#include "faiss_dist_ivfpq_ip_topk.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void faiss_dist_ivfpq_ip(
        GM_ADDR queryPQ,
        GM_ADDR codeBase,
        GM_ADDR codeOffset,
        GM_ADDR codeSize,
        GM_ADDR coarseBias,
        GM_ADDR topk,
        GM_ADDR labelBase,
        GM_ADDR labelOffset,
        GM_ADDR topkIndex,
        GM_ADDR topkValue,
        GM_ADDR topkLabelFinal,
        GM_ADDR topkValueFinal,
        GM_ADDR flag,
        GM_ADDR workspace,
        GM_ADDR tiling) {
    TPipe tPipe;
    REGISTER_TILING_DEFAULT(AscendcIvfpqSearchDistanceTopKTilingData);
    GET_TILING_DATA_WITH_STRUCT(
            AscendcIvfpqSearchDistanceTopKTilingData, tiling_data, tiling);
    IndexOps::AscendcIvfpqSearchDistanceTopK op;
    op.Init(queryPQ,
            codeBase,
            codeOffset,
            codeSize,
            coarseBias,
            topk,
            labelBase,
            labelOffset,
            topkIndex,
            topkValue,
            topkLabelFinal,
            topkValueFinal,
            flag,
            workspace,
            &tiling_data,
            &tPipe);
    op.Process();
    op.ProcessMerge();
}
