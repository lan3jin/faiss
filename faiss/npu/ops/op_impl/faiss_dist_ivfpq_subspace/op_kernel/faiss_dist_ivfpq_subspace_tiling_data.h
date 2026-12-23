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

#ifndef FAISS_DIST_IVFPQ_SUBSPACE_TILING_DATA_H
#define FAISS_DIST_IVFPQ_SUBSPACE_TILING_DATA_H

struct FaissDistIvfpqSubspaceTilingData {
    uint32_t batch;
    uint32_t batchTile;
    uint32_t subSpaceNum;
    uint32_t dim;
    uint32_t kSub;
    uint32_t dSub;
    uint32_t usedCoreNum;
    uint32_t metricType;
    uint32_t nBlockTile;
    uint32_t nBlockNum;
    uint32_t totalTaskNum;
    uint32_t tilingKey;
    TCubeTiling cubeTiling;
};

#endif // FAISS_DIST_IVFPQ_SUBSPACE_TILING_DATA_H
