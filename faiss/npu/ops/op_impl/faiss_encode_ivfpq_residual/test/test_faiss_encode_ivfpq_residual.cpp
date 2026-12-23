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

#include <acl/acl.h>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

#include "aclnn_faiss_encode_ivfpq_residual.h"

namespace {
constexpr int64_t kBatch = 7;
constexpr int64_t kDim = 32;
constexpr int64_t kNlist = 64;
constexpr int64_t kSubspaceNum = 2;
constexpr int64_t kDsub = kDim / kSubspaceNum;
constexpr int64_t kKsub = 256;

std::vector<int64_t> Strides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    return strides;
}

struct Tensor {
    aclTensor* tensor = nullptr;
    void* data = nullptr;

    ~Tensor() {
        if (tensor != nullptr) {
            aclDestroyTensor(tensor);
        }
        if (data != nullptr) {
            aclrtFree(data);
        }
    }
};

template <typename T>
bool CreateTensor(
        const std::vector<T>& host,
        const std::vector<int64_t>& shape,
        aclDataType type,
        Tensor& output) {
    const size_t bytes = host.size() * sizeof(T);
    if (aclrtMalloc(&output.data, bytes, ACL_MEM_MALLOC_HUGE_FIRST) !=
        ACL_SUCCESS) {
        return false;
    }
    if (aclrtMemcpy(
                output.data,
                bytes,
                host.data(),
                bytes,
                ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        return false;
    }
    const auto strides = Strides(shape);
    output.tensor = aclCreateTensor(
            shape.data(),
            shape.size(),
            type,
            strides.data(),
            0,
            ACL_FORMAT_ND,
            shape.data(),
            shape.size(),
            output.data);
    return output.tensor != nullptr;
}

int32_t CpuEncode(
        const std::vector<float>& query,
        const std::vector<float>& centroids,
        const std::vector<int32_t>& assignments,
        const std::vector<float>& codebook,
        int64_t vectorIdx,
        int64_t subspaceIdx) {
    float bestDistance = std::numeric_limits<float>::infinity();
    int32_t bestCode = 0;
    for (int64_t code = 0; code < kKsub; ++code) {
        float distance = 0.0F;
        for (int64_t dim = 0; dim < kDsub; ++dim) {
            const int64_t dimOffset = subspaceIdx * kDsub + dim;
            const float residual = query[vectorIdx * kDim + dimOffset] -
                    centroids[assignments[vectorIdx] * kDim + dimOffset];
            const float diff = residual -
                    codebook[(subspaceIdx * kKsub + code) * kDsub + dim];
            distance += diff * diff;
        }
        if (distance < bestDistance) {
            bestDistance = distance;
            bestCode = static_cast<int32_t>(code);
        }
    }
    return bestCode;
}
} // namespace

int main() {
    std::vector<float> query(kBatch * kDim);
    std::vector<float> centroids(kNlist * kDim);
    std::vector<int32_t> assignments(kBatch);
    std::vector<float> codebook(kSubspaceNum * kKsub * kDsub);
    std::vector<int32_t> codes(kBatch * kSubspaceNum, -2);
    for (size_t i = 0; i < query.size(); ++i) {
        query[i] = static_cast<float>((i * 17) % 101) / 37.0F;
    }
    for (size_t i = 0; i < centroids.size(); ++i) {
        centroids[i] = static_cast<float>((i * 13) % 97) / 43.0F;
    }
    for (int64_t i = 0; i < kBatch; ++i) {
        assignments[i] = static_cast<int32_t>((i * 9) % kNlist);
    }
    assignments[3] = static_cast<int32_t>(kNlist);
    assignments[5] = -1;
    for (size_t i = 0; i < codebook.size(); ++i) {
        codebook[i] = static_cast<float>((i * 7) % 89) / 41.0F;
    }
    std::vector<int32_t> expected(codes.size());
    for (int64_t i = 0; i < kBatch; ++i) {
        for (int64_t m = 0; m < kSubspaceNum; ++m) {
            if (assignments[i] < 0 || assignments[i] >= kNlist) {
                expected[i * kSubspaceNum + m] = -1;
            } else {
                expected[i * kSubspaceNum + m] = CpuEncode(
                        query, centroids, assignments, codebook, i, m);
            }
        }
    }

    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) {
        std::cerr << "ACL initialization failed" << std::endl;
        return 1;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
        std::cerr << "Stream creation failed" << std::endl;
        aclrtResetDevice(0);
        aclFinalize();
        return 1;
    }

    int result = 1;
    void* workspace = nullptr;
    {
        Tensor queryTensor;
        Tensor centroidTensor;
        Tensor assignmentTensor;
        Tensor codebookTensor;
        Tensor codeTensor;
        if (!CreateTensor(query, {kBatch, kDim}, ACL_FLOAT, queryTensor) ||
            !CreateTensor(
                    centroids, {kNlist, kDim}, ACL_FLOAT, centroidTensor) ||
            !CreateTensor(assignments, {kBatch}, ACL_INT32, assignmentTensor) ||
            !CreateTensor(
                    codebook,
                    {kSubspaceNum, kKsub, kDsub},
                    ACL_FLOAT,
                    codebookTensor) ||
            !CreateTensor(
                    codes, {kBatch, kSubspaceNum}, ACL_INT32, codeTensor)) {
            std::cerr << "Tensor creation failed" << std::endl;
        } else {
            uint64_t workspaceSize = 0;
            aclOpExecutor* executor = nullptr;
            auto ret = aclnnFaissEncodeIvfpqResidualGetWorkspaceSize(
                    queryTensor.tensor,
                    centroidTensor.tensor,
                    assignmentTensor.tensor,
                    codebookTensor.tensor,
                    codeTensor.tensor,
                    &workspaceSize,
                    &executor);
            if (ret == ACL_SUCCESS && workspaceSize != 0) {
                ret = aclrtMalloc(
                        &workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            }
            if (ret == ACL_SUCCESS) {
                ret = aclnnFaissEncodeIvfpqResidual(
                        workspace, workspaceSize, executor, stream);
            }
            if (ret == ACL_SUCCESS) {
                ret = aclrtSynchronizeStream(stream);
            }
            if (ret == ACL_SUCCESS) {
                ret = aclrtMemcpy(
                        codes.data(),
                        codes.size() * sizeof(int32_t),
                        codeTensor.data,
                        codes.size() * sizeof(int32_t),
                        ACL_MEMCPY_DEVICE_TO_HOST);
            }
            if (ret != ACL_SUCCESS) {
                std::cerr << "Operator execution failed: " << ret << std::endl;
            } else {
                result = 0;
                for (size_t i = 0; i < codes.size(); ++i) {
                    if (codes[i] != expected[i]) {
                        std::cerr << "code " << i << ": expected "
                                  << expected[i] << ", got " << codes[i]
                                  << std::endl;
                        result = 1;
                    }
                }
            }
        }
    }

    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    if (result == 0) {
        std::cout << "FaissEncodeIvfpqResidual test passed" << std::endl;
    }
    return result;
}
