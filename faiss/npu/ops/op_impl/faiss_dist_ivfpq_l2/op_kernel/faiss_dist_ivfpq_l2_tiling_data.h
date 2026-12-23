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

#ifndef FAISS_DIST_IVFPQ_L2_TILING_DATA_H
#define FAISS_DIST_IVFPQ_L2_TILING_DATA_H

#include <cstdint>

struct AscendcIvfpqSearchDistanceTopKTilingData {
    uint32_t subSpaceNum;
    uint32_t ksub;
    uint32_t codeBaseSize;
    uint32_t codeBlockSize;
    uint32_t codeBlockNum;
    uint32_t usedAivNum;
    uint32_t reduceMode;
    uint32_t tilingKey;
    uint32_t minSize;
    uint32_t singleCoretotalBlock;
    uint32_t topk;
    uint32_t perCoreInnerBlockDealSize;
    uint32_t topkOutterNum;
    alignas(8) TopkTiling topkTilingData;
    alignas(8) TopkTiling topkTilingDataWhole;
    alignas(8) TopkTiling topkTilingDataSingle;
    uint32_t mergeBeginTopNumInLoop;
    uint32_t mergeBeginTailTopNumInLoop;
    uint32_t mergeBeginBlockLoopTime;
    uint32_t mergeBeginTailBlockLoopTime;
    uint32_t minSizeMergeBegin;
    uint32_t minSizeMergeBeginTail;
    uint32_t minSizeMergeEnd;
    alignas(8) TopkTiling topkTilingDataMergeBegin;
    alignas(8) TopkTiling topkTilingDataMergeBeginTail;
    alignas(8) TopkTiling topkTilingDataMergeEnd;
    uint32_t batch;
    uint32_t queryPQBlockNum;
};

#endif // FAISS_DIST_IVFPQ_L2_TILING_DATA_H
