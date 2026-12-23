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

#ifndef FAISS_DIST_IVF_RABITQ_FP32_L2_SIMT_TILING_DATA_H
#define FAISS_DIST_IVF_RABITQ_FP32_L2_SIMT_TILING_DATA_H
#include <cstdint>
#define ASCENDC_RETURN_IF_NOT(X, ERRCODE) \
    do {                                  \
        if (!(X)) {                       \
            return ERRCODE;               \
        }                                 \
    } while (false)
struct FaissDistIvfRabitqFp32L2SimtTilingData {
    int32_t dimLength;
    int32_t lutLength;
    int32_t lutDimLength;
    int32_t lutTileNum;
    int32_t lutTileLength;
    int32_t lastLutTileLength;
    int32_t distTileNum;
    int32_t distTileLength;
    int32_t lastDistTileLength;
    int32_t codeBlockLength;
    int32_t mmoutBufferSize;
    int32_t metricType;
};
#endif
