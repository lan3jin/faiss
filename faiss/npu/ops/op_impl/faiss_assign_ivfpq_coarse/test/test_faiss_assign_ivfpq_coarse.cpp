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
#include "aclnn_faiss_assign_ivfpq_coarse.h"

namespace {
constexpr int64_t kQueryNum = 41;
constexpr int64_t kNlist = 4160;
constexpr int64_t kDim = 1024;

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
} // namespace

int main() {
    std::vector<float> query(kQueryNum * kDim, 0.0F);
    std::vector<float> centroids(kNlist * kDim, 1000.0F);
    std::vector<int32_t> expected(kQueryNum);
    for (int64_t i = 0; i < kQueryNum; ++i) {
        expected[i] = static_cast<int32_t>(i);
    }
    expected[39] = 2048;
    expected[40] = 4159;
    for (int64_t i = 0; i < kQueryNum; ++i) {
        query[i * kDim + i] = static_cast<float>(i + 1);
        for (int64_t j = 0; j < kDim; ++j) {
            centroids[static_cast<int64_t>(expected[i]) * kDim + j] =
                    query[i * kDim + j];
        }
    }
    for (int64_t j = 0; j < kDim; ++j) {
        centroids[4097 * kDim + j] = centroids[j];
    }
    std::vector<float> centroidNorm(kNlist, 0.0F);
    for (int64_t i = 0; i < kNlist; ++i) {
        for (int64_t j = 0; j < kDim; ++j) {
            const float value = centroids[i * kDim + j];
            centroidNorm[i] += value * value;
        }
    }
    std::vector<float> zeroCentroidNorm(kNlist, 0.0F);
    std::vector<int32_t> expectedIp(kQueryNum, 0);
    for (int64_t i = 0; i < kQueryNum; ++i) {
        float best = -std::numeric_limits<float>::infinity();
        for (int64_t c = 0; c < kNlist; ++c) {
            float score = 0.0F;
            for (int64_t j = 0; j < kDim; ++j) {
                score += query[i * kDim + j] * centroids[c * kDim + j];
            }
            if (score > best) {
                best = score;
                expectedIp[i] = static_cast<int32_t>(c);
            }
        }
    }
    std::vector<int32_t> labels(kQueryNum, -1);
    std::vector<int32_t> ipLabels(kQueryNum, -1);
    if (aclInit(nullptr) != ACL_SUCCESS) {
        std::cerr << "aclInit failed" << std::endl;
        return 1;
    }
    if (aclrtSetDevice(0) != ACL_SUCCESS) {
        std::cerr << "aclrtSetDevice failed" << std::endl;
        aclFinalize();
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
        Tensor normTensor;
        Tensor labelTensor;
        Tensor zeroNormTensor;
        Tensor ipLabelTensor;
        if (!CreateTensor(query, {kQueryNum, kDim}, ACL_FLOAT, queryTensor) ||
            !CreateTensor(
                    centroids, {kNlist, kDim}, ACL_FLOAT, centroidTensor) ||
            !CreateTensor(centroidNorm, {kNlist}, ACL_FLOAT, normTensor) ||
            !CreateTensor(labels, {kQueryNum}, ACL_INT32, labelTensor) ||
            !CreateTensor(
                    zeroCentroidNorm, {kNlist}, ACL_FLOAT, zeroNormTensor) ||
            !CreateTensor(ipLabels, {kQueryNum}, ACL_INT32, ipLabelTensor)) {
            std::cerr << "Tensor creation failed" << std::endl;
        } else {
            uint64_t workspaceSize = 0;
            aclOpExecutor* executor = nullptr;
            auto ret = aclnnFaissAssignIvfpqCoarseGetWorkspaceSize(
                    queryTensor.tensor,
                    centroidTensor.tensor,
                    normTensor.tensor,
                    1,
                    labelTensor.tensor,
                    &workspaceSize,
                    &executor);
            if (ret == ACL_SUCCESS && workspaceSize != 0) {
                ret = aclrtMalloc(
                        &workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            }
            if (ret == ACL_SUCCESS) {
                ret = aclnnFaissAssignIvfpqCoarse(
                        workspace, workspaceSize, executor, stream);
            }
            if (ret == ACL_SUCCESS) {
                ret = aclrtSynchronizeStream(stream);
            }
            if (ret == ACL_SUCCESS) {
                ret = aclrtMemcpy(
                        labels.data(),
                        labels.size() * sizeof(int32_t),
                        labelTensor.data,
                        labels.size() * sizeof(int32_t),
                        ACL_MEMCPY_DEVICE_TO_HOST);
            }
            if (ret != ACL_SUCCESS) {
                std::cerr << "Operator execution failed: " << ret << std::endl;
            } else {
                result = 0;
                for (int32_t i = 0; i < kQueryNum; ++i) {
                    if (labels[i] != expected[i]) {
                        std::cerr << "query " << i << ": expected "
                                  << expected[i] << ", got " << labels[i]
                                  << std::endl;
                        result = 1;
                    }
                }
                workspaceSize = 0;
                executor = nullptr;
                ret = aclnnFaissAssignIvfpqCoarseGetWorkspaceSize(
                        queryTensor.tensor,
                        centroidTensor.tensor,
                        zeroNormTensor.tensor,
                        0,
                        ipLabelTensor.tensor,
                        &workspaceSize,
                        &executor);
                if (ret == ACL_SUCCESS) {
                    ret = aclnnFaissAssignIvfpqCoarse(
                            workspace, workspaceSize, executor, stream);
                }
                if (ret == ACL_SUCCESS) {
                    ret = aclrtSynchronizeStream(stream);
                }
                if (ret == ACL_SUCCESS) {
                    ret = aclrtMemcpy(
                            ipLabels.data(),
                            ipLabels.size() * sizeof(int32_t),
                            ipLabelTensor.data,
                            ipLabels.size() * sizeof(int32_t),
                            ACL_MEMCPY_DEVICE_TO_HOST);
                }
                if (ret != ACL_SUCCESS) {
                    std::cerr << "Inner-product execution failed: " << ret
                              << std::endl;
                    result = 1;
                } else {
                    for (int32_t i = 0; i < kQueryNum; ++i) {
                        if (ipLabels[i] != expectedIp[i]) {
                            std::cerr << "IP query " << i << ": expected "
                                      << expectedIp[i] << ", got "
                                      << ipLabels[i] << std::endl;
                            result = 1;
                        }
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
        std::cout << "FaissAssignIvfpqCoarse test passed" << std::endl;
    }
    return result;
}
