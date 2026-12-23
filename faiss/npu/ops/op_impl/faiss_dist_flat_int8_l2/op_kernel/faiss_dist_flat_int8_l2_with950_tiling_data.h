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

#ifndef FAISS_DIST_FLAT_INT8_L2_WITH950_TILING_DATA_H
#define FAISS_DIST_FLAT_INT8_L2_WITH950_TILING_DATA_H

struct FaissDistFlatInt8L2With950TilingData {
    uint32_t aivNum;
    uint32_t aicNum;
    uint32_t querySize;
    uint32_t codeSize; // 整块 block 的 code
                       // 数(=codesShape[0]*codesShape[2])，作为输出行距基准
    uint32_t dimSize;
    uint32_t queryLoopTimes;
    uint32_t querySizeEachLoop;
    uint32_t querySizeLastLoop;
    uint32_t codeSizeEachLoop;
    TCubeTiling cubeTilingIp;
    TCubeTiling cubeTilingL2Norm;
};
#endif // FAISS_DIST_FLAT_INT8_L2_WITH950_TILING_DATA_H
