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

#include "faiss_dist_flat_extrema_fp32.h"

extern "C" __global__ __aicore__ void faiss_dist_flat_extrema_fp32(
        GM_ADDR query,
        GM_ADDR codes,
        GM_ADDR codes_double,
        GM_ADDR dist_result,
        GM_ADDR min_result,
        GM_ADDR flag_shape,
        GM_ADDR workspace,
        GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(FaissDistFlatExtremaFp32TilingData);
    GET_TILING_DATA_WITH_STRUCT(
            FaissDistFlatExtremaFp32TilingData, tilingData, tiling);

    GM_ADDR usrWorkspace = GetUserWorkspace(workspace);
    FaissDistFlatExtremaFp32<float32_t> op;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGIST_MATMUL_OBJ(
            &op.pipe,
            GetSysWorkSpacePtr(),
            op.gemm_qb,
            &tilingData.gemm_qb_tiling);
    op.InitTilingInfo(tilingData);
    op.InitBuffer(
            query,
            codes,
            codes_double,
            dist_result,
            min_result,
            flag_shape,
            usrWorkspace);
    op.Process();
}
