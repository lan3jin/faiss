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

#ifndef FAISS_TOPK_CAGRA_RABITQ_TILING_DATA_H
#define FAISS_TOPK_CAGRA_RABITQ_TILING_DATA_H

#include <cstdint>

constexpr uint32_t CAGRA_RABITQ_LOCAL_MEMORY_SIZE = 64 * 1024;
constexpr uint32_t CAGRA_RABITQ_QUERY_BITS = 6;
constexpr uint32_t CAGRA_RABITQ_DIM_ALIGNMENT = 8 * sizeof(uint32_t);
constexpr uint32_t CAGRA_RABITQ_SEARCH_WIDTH = 1;
constexpr uint32_t CAGRA_RABITQ_DATASET_BLOCK_DIM = 128;

constexpr uint64_t FaissTopkCagraRabitqRadixScratchWords(
        uint64_t internalTopK) {
    return 2 * internalTopK + 2048 + 8;
}

// Upper bound for the buffer layout in faiss_topk_cagra_rabitq.cpp, including
// radix scratch.
constexpr uint64_t FaissTopkCagraRabitqLocalMemoryBytes(
        uint64_t dim,
        uint64_t graphDegree,
        uint64_t internalTopK) {
    const uint64_t queryElements = (dim + CAGRA_RABITQ_DATASET_BLOCK_DIM - 1) /
            CAGRA_RABITQ_DATASET_BLOCK_DIM * CAGRA_RABITQ_DATASET_BLOCK_DIM;
    const uint64_t candidates = CAGRA_RABITQ_SEARCH_WIDTH * graphDegree;
    const uint64_t resultElements = (internalTopK + candidates + 31) / 32 * 32;
    const uint64_t reductionElements = (candidates + 31) / 32;
    const uint64_t pairBytes = sizeof(uint32_t) + sizeof(float);
    // Three topk words, terminate/count flags and one distance flag.
    constexpr uint64_t metadataWords = 6;
    return queryElements * sizeof(float) +
            (dim + 7) / 8 * CAGRA_RABITQ_QUERY_BITS +
            (resultElements + candidates + reductionElements) * pairBytes +
            CAGRA_RABITQ_SEARCH_WIDTH * sizeof(uint32_t) +
            (metadataWords +
             FaissTopkCagraRabitqRadixScratchWords(internalTopK)) *
            sizeof(uint32_t);
}

struct FaissTopkCagraRabitqTilingData {
    uint32_t size;
    uint32_t dim;
    uint32_t graphDegree;
    uint32_t topK;
    uint32_t internalTopK;
};
#endif // FAISS_TOPK_CAGRA_RABITQ_TILING_DATA_H
