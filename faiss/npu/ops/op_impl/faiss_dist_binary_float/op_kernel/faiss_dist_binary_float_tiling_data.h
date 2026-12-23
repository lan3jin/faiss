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

#ifndef FAISS_DIST_BINARY_FLOAT_TILING_H
#define FAISS_DIST_BINARY_FLOAT_TILING_H

struct FaissDistBinaryFloatTilingData {
    uint32_t queryNum;
    uint32_t codeNum;
    uint32_t dim;
    uint32_t codeBytes;
    uint32_t shapedGroupRows;
    uint32_t shapedChunkBytes;
    uint32_t maskRows;
    uint32_t vecCoreNum;
    uint32_t queryTile;
    uint32_t codeTile;
    TCubeTiling cubeTilingData;
};

#endif // FAISS_DIST_BINARY_FLOAT_TILING_H
