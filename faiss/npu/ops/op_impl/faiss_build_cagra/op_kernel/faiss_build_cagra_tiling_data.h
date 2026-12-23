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

#ifndef FAISS_BUILD_CAGRA_TILING_DATA_H
#define FAISS_BUILD_CAGRA_TILING_DATA_H

#include <cstdint>

struct CagraBuildTilingData {
    uint32_t nodeNum;
    uint32_t dim;
    uint32_t intermediateDegree;
    uint32_t sampleDegree;
    uint32_t candidateDegree;
    uint32_t outputDegree;
    uint32_t blockNum;
};

#endif
