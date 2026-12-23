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

#include <aclnn/acl_meta.h>
#include <faiss/Index.h>
#include <cstddef>
#include <vector>

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

namespace faiss {
namespace npu {

// Default FlatIndex database block size (vectors per block).
// Kept in a shared header so other NPU indices can reuse it.
constexpr idx_t DEFAULT_BLOCK_SIZE = 262144;

/// Returns the maximum supported k for top-k selection in NPU kernels.
///
/// Notes:
/// - Phase 1 uses a CPU fallback for selectK, so this is a forward-looking
///   limit for future NPU kernel implementations.
int getMaxKSelection();

/// Validates the k parameter for search/top-k selection.
/// Throws if k is unsupported.
void validateKSelect(int k);

/// Validates IVF nprobe (used by IVF indices).
void validateNProbe(std::size_t nprobe);

/// Computes the number of training vectors to sample per centroid.
idx_t computeTrainSize(idx_t numCentroids, idx_t n, int samplesPerCentroid);

/// Samples `count` training vectors out of `n`; reproducible when
/// `seed >= 0`, otherwise seeded from a high-resolution clock.
/// Throws FaissException if `x` is null, `n <= 0`, `count <= 0`,
/// `count > n`, `dim <= 0`, or if `count * dim` overflows `size_t`.
std::vector<float> sampleTrainData(
        const float* x,
        idx_t n,
        int dim,
        idx_t count,
        int64_t seed);

int64_t GetShapeSize(const std::vector<int64_t>& shape);

int CreateAclTensorFromDevice(
        void* deviceData,
        const std::vector<int64_t>& shape,
        aclDataType dataType,
        aclTensor** tensor);

} // namespace npu
} // namespace faiss
