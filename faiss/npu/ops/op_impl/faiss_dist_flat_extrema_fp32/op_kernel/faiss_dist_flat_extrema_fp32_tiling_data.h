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

#ifndef FAISS_DIST_FLAT_EXTREMA_FP32_TILING_DATA_H
#define FAISS_DIST_FLAT_EXTREMA_FP32_TILING_DATA_H

struct FaissDistFlatExtremaFp32TilingData {
    TCubeTiling gemm_qb_tiling;
    int32_t metricType; // 0 = INNER_PRODUCT, 1 = L2
    int32_t queryNumLength;
    int32_t codesNumLength;
    int32_t dimLength;
    int32_t baseCodesNumLength;
    int32_t formerCoreNum;
    int32_t formerCoreLength;
    int32_t formerTileNum;
    int32_t formerTileLength;
    int32_t formerLastTileLength;
    int32_t tailCoreNum;
    int32_t tailCoreLength;
    int32_t tailTileNum;
    int32_t tailTileLength;
    int32_t tailLastTileLength;
    int32_t codesTileNum;
    int32_t codesTileLength;
    int32_t codesLastTileLength;
    int32_t bufferSize;
};

#endif // FAISS_DIST_FLAT_EXTREMA_FP32_TILING_DATA_H
