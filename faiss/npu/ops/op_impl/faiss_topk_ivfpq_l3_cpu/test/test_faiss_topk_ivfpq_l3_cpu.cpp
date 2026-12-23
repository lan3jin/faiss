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

#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnn_faiss_topk_ivfpq_l3_cpu.h"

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

struct TopkIvfpqConfig {
    int64_t tileNum;
    int64_t nq;
    int64_t k;
    int64_t asc;
    int64_t coreNum;
    int64_t flagSize;
};

TopkIvfpqConfig load_meta(const std::string& filename) {
    TopkIvfpqConfig config = {0, 0, 0, 0, 0, 0};

    std::ifstream file(filename);
    if (!file.is_open()) {
        LOG_PRINT("Error: Cannot open config file '%s'\n", filename.c_str());
        exit(EXIT_FAILURE);
    }

    std::string line;
    while (std::getline(file, line)) {
        size_t pos = line.find('=');
        if (pos != std::string::npos) {
            std::string key = line.substr(0, pos);
            int64_t value = std::stoll(line.substr(pos + 1));

            if (key == "tileNum")
                config.tileNum = value;
            else if (key == "nq")
                config.nq = value;
            else if (key == "k")
                config.k = value;
            else if (key == "asc")
                config.asc = value;
            else if (key == "coreNum")
                config.coreNum = value;
            else if (key == "flagSize")
                config.flagSize = value;
        }
    }
    file.close();

    if (config.tileNum <= 0 || config.nq <= 0 || config.k <= 0) {
        LOG_PRINT("Error: Invalid config values\n");
        exit(EXIT_FAILURE);
    }

    return config;
}

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t shape_size = 1;
    for (auto i : shape) {
        shape_size *= i;
    }
    return shape_size;
}

int Init(int32_t deviceId, aclrtStream* stream) {
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret);
              return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret);
              return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret);
              return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(
        const std::vector<T>& hostData,
        const std::vector<int64_t>& shape,
        void** deviceAddr,
        aclDataType dataType,
        aclTensor** tensor) {
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret);
              return ret);
    ret = aclrtMemcpy(
            *deviceAddr,
            size,
            hostData.data(),
            size,
            ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret);
              return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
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
            *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed!\n");
              return ACL_ERROR_INVALID_PARAM);
    return 0;
}

int main() {
    TopkIvfpqConfig config = load_meta("../../topk_ivfpq_meta.txt");

    LOG_PRINT(
            "\n=================================================================\n");
    LOG_PRINT("              TopK IVFPQ L3 CPU 算子测试\n");
    LOG_PRINT("配置参数:\n");
    LOG_PRINT("  tileNum  = %ld\n", config.tileNum);
    LOG_PRINT("  nq       = %ld\n", config.nq);
    LOG_PRINT("  k        = %ld\n", config.k);
    LOG_PRINT("  asc      = %ld\n", config.asc);
    LOG_PRINT("  coreNum  = %ld\n", config.coreNum);
    LOG_PRINT("  flagSize = %ld\n", config.flagSize);
    LOG_PRINT(
            "\n=================================================================\n");

    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret);
              return ret);

    std::vector<int64_t> topkLabelsHost;
    std::vector<float> topkDistsHost;

    std::ifstream labelsFile("../../topkLabels.bin", std::ios::binary);
    labelsFile.seekg(0, std::ios::end);
    size_t labelsSize = labelsFile.tellg() / sizeof(int64_t);
    labelsFile.seekg(0, std::ios::beg);
    topkLabelsHost.resize(labelsSize);
    labelsFile.read(
            reinterpret_cast<char*>(topkLabelsHost.data()),
            labelsSize * sizeof(int64_t));
    labelsFile.close();

    std::ifstream distsFile("../../topkDists.bin", std::ios::binary);
    distsFile.seekg(0, std::ios::end);
    size_t distsSize = distsFile.tellg() / sizeof(float);
    distsFile.seekg(0, std::ios::beg);
    topkDistsHost.resize(distsSize);
    distsFile.read(
            reinterpret_cast<char*>(topkDistsHost.data()),
            distsSize * sizeof(float));
    distsFile.close();

    std::vector<uint16_t> opflagHost(
            config.tileNum * config.coreNum * config.flagSize, 1);
    std::vector<int64_t> attrHost = {
            config.asc, config.k, config.tileNum, config.nq};
    std::vector<float> outdistsHost(config.nq * config.k, 0.0f);
    std::vector<int64_t> outlabelsHost(config.nq * config.k, 0);

    void* topkLabelsDev = nullptr;
    void* topkDistsDev = nullptr;
    void* opflagDev = nullptr;
    void* attrDev = nullptr;
    void* outdistsDev = nullptr;
    void* outlabelsDev = nullptr;

    aclTensor* topkLabels = nullptr;
    aclTensor* topkDists = nullptr;
    aclTensor* opflag = nullptr;
    aclTensor* attr = nullptr;
    aclTensor* outdists = nullptr;
    aclTensor* outlabels = nullptr;

    ret = CreateAclTensor(
            topkLabelsHost,
            {config.tileNum, config.nq, config.k},
            &topkLabelsDev,
            ACL_INT64,
            &topkLabels);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            topkDistsHost,
            {config.tileNum, config.nq, config.k},
            &topkDistsDev,
            ACL_FLOAT,
            &topkDists);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            opflagHost,
            {config.tileNum, config.coreNum, config.flagSize},
            &opflagDev,
            ACL_UINT16,
            &opflag);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(attrHost, {4}, &attrDev, ACL_INT64, &attr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            outdistsHost,
            {config.nq, config.k},
            &outdistsDev,
            ACL_FLOAT,
            &outdists);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            outlabelsHost,
            {config.nq, config.k},
            &outlabelsDev,
            ACL_INT64,
            &outlabels);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnFaissTopkIvfpqL3CpuGetWorkspaceSize(
            topkLabels,
            topkDists,
            opflag,
            attr,
            outdists,
            outlabels,
            &workspaceSize,
            &executor);
    CHECK_RET(
            ret == ACL_SUCCESS,
            LOG_PRINT(
                    "aclnnFaissTopkIvfpqL3CpuGetWorkspaceSize failed. ERROR: %d\n",
                    ret);
            return ret);

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("aclrtMalloc workspace failed. ERROR: %d\n", ret);
                  return ret);
    }

    ret = aclnnFaissTopkIvfpqL3Cpu(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnFaissTopkIvfpqL3Cpu failed. ERROR: %d\n", ret);
              return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
              return ret);

    std::vector<float> resultDists(config.nq * config.k);
    ret = aclrtMemcpy(
            resultDists.data(),
            resultDists.size() * sizeof(float),
            outdistsDev,
            resultDists.size() * sizeof(float),
            ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("copy outdists failed. ERROR: %d\n", ret);
              return ret);

    std::vector<int64_t> resultLabels(config.nq * config.k);
    ret = aclrtMemcpy(
            resultLabels.data(),
            resultLabels.size() * sizeof(int64_t),
            outlabelsDev,
            resultLabels.size() * sizeof(int64_t),
            ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("copy outlabels failed. ERROR: %d\n", ret);
              return ret);

    LOG_PRINT(
            "\n=================================================================\n");
    LOG_PRINT("NPU TopK IVFPQ L3 结果 (前 10 个):\n");
    for (int i = 0; i < std::min(10, (int)(config.nq * config.k)); ++i) {
        LOG_PRINT(
                "  [%d] dist = %.6f, label = %ld\n",
                i,
                resultDists[i],
                (long)resultLabels[i]);
    }

    std::ofstream("../../outdists_ivfpq_cpp.bin", std::ios::binary)
            .write(reinterpret_cast<char*>(resultDists.data()),
                   resultDists.size() * sizeof(float));
    std::ofstream("../../outlabels_ivfpq_cpp.bin", std::ios::binary)
            .write(reinterpret_cast<char*>(resultLabels.data()),
                   resultLabels.size() * sizeof(int64_t));

    aclDestroyTensor(topkLabels);
    aclDestroyTensor(topkDists);
    aclDestroyTensor(opflag);
    aclDestroyTensor(attr);
    aclDestroyTensor(outdists);
    aclDestroyTensor(outlabels);

    aclrtFree(topkLabelsDev);
    aclrtFree(topkDistsDev);
    aclrtFree(opflagDev);
    aclrtFree(attrDev);
    aclrtFree(outdistsDev);
    aclrtFree(outlabelsDev);
    if (workspaceSize > 0) {
        aclrtFree(workspace);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
