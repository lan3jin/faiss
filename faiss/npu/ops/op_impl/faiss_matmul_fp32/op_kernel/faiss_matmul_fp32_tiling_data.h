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

#ifndef FAISS_MATMUL_FP32_TILING_DATA_H
#define FAISS_MATMUL_FP32_TILING_DATA_H

#include <cstdint>

struct FaissMatmulFp32TilingData {
    uint64_t localMemSize;
    TCubeTiling cubeTilingData;
};

#endif // FAISS_MATMUL_FP32_TILING_DATA_H
