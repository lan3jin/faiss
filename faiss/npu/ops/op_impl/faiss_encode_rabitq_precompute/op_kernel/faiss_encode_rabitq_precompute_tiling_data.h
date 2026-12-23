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

#ifndef FAISS_ENCODE_RABITQ_PRECOMPUTE_TILING_DATA_H
#define FAISS_ENCODE_RABITQ_PRECOMPUTE_TILING_DATA_H

#include <cstdint>

#define ASCENDC_RETURN_IF_NOT(X, ERRCODE) \
    do {                                  \
        if (!(X)) {                       \
            return ERRCODE;               \
        }                                 \
    } while (false)

struct FaissEncodeRabitqPrecomputeTilingData {
    TCubeTiling gemm_qb_tiling;
    int32_t tileLength;
    int32_t tileLengthStage1;
    int32_t tileLengthStage2;
    int32_t vecNumLength;
    int32_t dimLength;
    int32_t metricType;
};

#endif
