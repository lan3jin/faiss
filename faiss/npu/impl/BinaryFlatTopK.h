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

#pragma once

#include <acl/acl.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace faiss {
namespace npu {
namespace BinaryFlatTopK {

// Workspace reserve; Select allocates more via ACLNN when needed.
constexpr size_t WORKSPACE = 16 * 1024 * 1024;
constexpr uint32_t MAX_PAGE = 7340032;

inline size_t Align(size_t bytes) {
    return (bytes + 511) / 512 * 512;
}

inline uint32_t Width(uint32_t total) {
    return ((total + 127) / 128 + 15) / 16 * 16;
}

inline uint32_t Selected(uint32_t total, uint32_t k) {
    return std::min(k, (total + 127) / 128);
}

inline uint32_t CandidateWidth(uint32_t total, uint32_t k) {
    return std::max(Selected(total, k) * 128u, (k + 127u) / 128u * 128u);
}

// Scratch layout for Select; keep in sync with the slicing in Select().
inline size_t ScratchSize(uint32_t batch, uint32_t total, uint32_t k) {
    const uint32_t selected = Selected(total, k);
    return Align(batch * Width(total) * sizeof(uint16_t)) +
            Align(batch * selected * sizeof(uint16_t)) +
            Align(batch * selected * sizeof(int64_t)) +
            Align(batch * CandidateWidth(total, k) * sizeof(uint16_t)) +
            Align(batch * k * sizeof(int64_t)) +
            Align(batch * k * sizeof(uint16_t)) +
            Align(batch * k * sizeof(int64_t)) + WORKSPACE;
}

/// Returns true when the AscendC TopK kernels library has been loaded.
bool IsAvailable();

/// Device TopK pipeline (prepare -> topk -> gather -> topk -> labels ->
/// merge), then synchronizes `stream`. `dist` and `pairs` are the fp16
/// outputs of the distance kernels; `scratch` must hold at least
/// `ScratchSize(batch, total, k)` bytes. Throws on failure.
void Select(
        void* dist,
        void* pairs,
        void* outScores,
        void* outLabels,
        void* scratch,
        uint32_t batch,
        uint32_t total,
        uint32_t k,
        uint64_t pageOffset,
        aclrtStream stream,
        uint32_t coreCount);

} // namespace BinaryFlatTopK
} // namespace npu
} // namespace faiss
