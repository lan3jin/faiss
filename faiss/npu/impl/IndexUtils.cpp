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

#include <faiss/impl/FaissAssert.h>
#include <faiss/npu/impl/IndexUtils.h>
#include <faiss/utils/random.h>

#include <algorithm>
#include <chrono>
#include <limits>

namespace faiss {
namespace npu {

int getMaxKSelection() {
    // Phase 1: we still use a CPU fallback for selectK, so there is no strict
    // kernel-imposed limit yet. We return a conservative default that can be
    // raised when NPU top-k kernels land.
    return 2048;
}

void validateKSelect(int k) {
    FAISS_THROW_IF_NOT_FMT(
            k > 0 && k <= getMaxKSelection(),
            "NPU index only supports top-k selection up to %d (requested %d)",
            getMaxKSelection(),
            k);
}

void validateNProbe(std::size_t nprobe) {
    FAISS_THROW_IF_NOT_FMT(
            nprobe > 0 && nprobe <= (size_t)getMaxKSelection(),
            "NPU IVF index only supports nprobe up to %d (requested %zu)",
            getMaxKSelection(),
            nprobe);
}

idx_t computeTrainSize(idx_t numCentroids, idx_t n, int samplesPerCentroid) {
    FAISS_THROW_IF_NOT_MSG(
            samplesPerCentroid > 0, "samples per centroid must be positive");

    const idx_t perCentroidCap =
            numCentroids > std::numeric_limits<idx_t>::max() /
                            static_cast<idx_t>(samplesPerCentroid)
            ? std::numeric_limits<idx_t>::max()
            : numCentroids * static_cast<idx_t>(samplesPerCentroid);
    const idx_t count = n > perCentroidCap ? perCentroidCap : n;
    FAISS_THROW_IF_NOT_FMT(
            count >= numCentroids,
            "sampled training set (%ld) must contain at least one vector per "
            "centroid (%ld)",
            static_cast<long>(count),
            static_cast<long>(numCentroids));
    return count;
}

std::vector<float> sampleTrainData(
        const float* x,
        idx_t n,
        int dim,
        idx_t count,
        int64_t seed) {
    FAISS_THROW_IF_NOT_MSG(x != nullptr, "training data must not be null");
    FAISS_THROW_IF_NOT_MSG(
            n > 0 && count > 0 && count <= n, "invalid sample size");
    FAISS_THROW_IF_NOT_MSG(dim > 0, "training dimension must be positive");
    FAISS_THROW_IF_NOT_MSG(
            static_cast<uint64_t>(count) <= std::numeric_limits<size_t>::max() /
                            static_cast<size_t>(dim),
            "sampled training tensor is too large");

    std::vector<float> sampled(
            static_cast<size_t>(count) * static_cast<size_t>(dim));
    if (count == n) {
        std::copy(
                x,
                x + static_cast<size_t>(n) * static_cast<size_t>(dim),
                sampled.begin());
        return sampled;
    }

    FAISS_THROW_IF_NOT_MSG(
            n <= std::numeric_limits<int>::max(),
            "training set too large for rand_perm subsampling");
    const int64_t actualSeed = seed >= 0
            ? seed
            : static_cast<int64_t>(std::chrono::high_resolution_clock::now()
                                           .time_since_epoch()
                                           .count());
    std::vector<int> perm(static_cast<size_t>(n));
    faiss::rand_perm(perm.data(), static_cast<size_t>(n), actualSeed);

#pragma omp parallel for if (count > 1000)
    for (idx_t i = 0; i < count; ++i) {
        const float* src = x +
                static_cast<size_t>(perm[static_cast<size_t>(i)]) *
                        static_cast<size_t>(dim);
        float* dst = sampled.data() + static_cast<size_t>(i) * dim;
        std::copy(src, src + dim, dst);
    }
    return sampled;
}

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t shape_size = 1;
    for (auto i : shape) {
        shape_size *= i;
    }
    return shape_size;
}

int CreateAclTensorFromDevice(
        void* deviceData,
        const std::vector<int64_t>& shape,
        aclDataType dataType,
        aclTensor** tensor) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(
            shape.data(),
            shape.size(),
            dataType,
            strides.data(),
            0,
            ACL_FORMAT_ND,
            shape.data(),
            shape.size(),
            deviceData);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed!\n");
              return ACL_ERROR_INVALID_PARAM);
    return 0;
}

} // namespace npu
} // namespace faiss
