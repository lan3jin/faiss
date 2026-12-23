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
#include "aclnn_faiss_topk_flat_fp32_cpu.h"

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

inline int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t size = 1;
    for (auto dim : shape) {
        size *= dim;
    }
    return size;
}

inline std::vector<int64_t> MakeContiguousStrides(
        const std::vector<int64_t>& shape) {
    if (shape.empty())
        return {};
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

inline int InitAcl(int32_t deviceId, aclrtStream* stream) {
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
    return ACL_SUCCESS;
}

inline void FinalizeAcl(int32_t deviceId, aclrtStream stream) {
    if (stream != nullptr) {
        aclrtDestroyStream(stream);
    }
    aclrtResetDevice(deviceId);
    aclFinalize();
}

template <typename T>
void ReadBinFile(const char* filename, std::vector<T>& vec) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        fprintf(stderr, "Error: Cannot open file '%s'\n", filename);
        exit(EXIT_FAILURE);
    }

    file.seekg(0, std::ios::end);
    std::streampos fileSize = file.tellg();
    if (fileSize < 0 || fileSize % sizeof(T) != 0) {
        fprintf(stderr,
                "Error: Invalid file size for '%s': %ld bytes\n",
                filename,
                (long)fileSize);
        exit(EXIT_FAILURE);
    }

    size_t numElements = static_cast<size_t>(fileSize) / sizeof(T);
    file.seekg(0, std::ios::beg);

    vec.resize(numElements);
    if (numElements > 0) {
        file.read(reinterpret_cast<char*>(vec.data()), fileSize);
    }
    file.close();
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
    auto strides = MakeContiguousStrides(shape);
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
    return ACL_SUCCESS;
}

inline void DestroyAclTensor(aclTensor* tensor, void* deviceAddr) {
    if (tensor != nullptr) {
        aclDestroyTensor(tensor);
    }
    if (deviceAddr != nullptr) {
        aclrtFree(deviceAddr);
    }
}

struct AclRuntimeGuard {
    AclRuntimeGuard(int32_t deviceId, aclrtStream stream)
            : deviceId(deviceId), stream(stream) {}

    AclRuntimeGuard(const AclRuntimeGuard&) = delete;
    AclRuntimeGuard& operator=(const AclRuntimeGuard&) = delete;

    ~AclRuntimeGuard() {
        FinalizeAcl(deviceId, stream);
    }

    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
};

struct AclTensorGuard {
    AclTensorGuard() = default;
    AclTensorGuard(const AclTensorGuard&) = delete;
    AclTensorGuard& operator=(const AclTensorGuard&) = delete;

    ~AclTensorGuard() {
        DestroyAclTensor(tensor, deviceAddr);
    }

    void* deviceAddr = nullptr;
    aclTensor* tensor = nullptr;
};

struct AclWorkspaceGuard {
    AclWorkspaceGuard() = default;
    AclWorkspaceGuard(const AclWorkspaceGuard&) = delete;
    AclWorkspaceGuard& operator=(const AclWorkspaceGuard&) = delete;

    ~AclWorkspaceGuard() {
        if (addr != nullptr) {
            aclrtFree(addr);
        }
    }

    void* addr = nullptr;
};

struct TopkConfig {
    int64_t block_num;
    int64_t nq;
    int64_t ni;
    int64_t burst_len;
    int64_t k;
    int64_t asc;
};

TopkConfig load_meta(const std::string& filename) {
    TopkConfig config = {0, 0, 0, 0, 0, 0};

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

            if (key == "block_num")
                config.block_num = value;
            else if (key == "nq")
                config.nq = value;
            else if (key == "ni")
                config.ni = value;
            else if (key == "burst_len")
                config.burst_len = value;
            else if (key == "k")
                config.k = value;
            else if (key == "asc")
                config.asc = value;
        }
    }
    file.close();

    if (config.block_num <= 0 || config.nq <= 0 || config.ni <= 0 ||
        config.k <= 0) {
        LOG_PRINT("Error: Invalid config values\n");
        exit(EXIT_FAILURE);
    }

    return config;
}

int main() {
    TopkConfig config = load_meta("../../topk_meta.txt");

    LOG_PRINT(
            "\n=================================================================\n");
    LOG_PRINT("              TopK Flat FP32 CPU 算子测试\n");
    LOG_PRINT("配置参数:\n");
    LOG_PRINT("  block_num = %ld\n", config.block_num);
    LOG_PRINT("  nq        = %ld\n", config.nq);
    LOG_PRINT("  ni        = %ld\n", config.ni);
    LOG_PRINT("  burst_len = %ld\n", config.burst_len);
    LOG_PRINT("  k         = %ld\n", config.k);
    LOG_PRINT("  asc       = %ld\n", config.asc);
    LOG_PRINT(
            "\n=================================================================\n");

    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = InitAcl(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    AclRuntimeGuard aclRuntimeGuard(deviceId, stream);

    const int64_t nv = (config.ni + config.burst_len - 1) / config.burst_len;
    const int64_t pageIdx = 0;
    const int64_t pageNum = 1;
    const int64_t pageSize = config.block_num * config.ni;
    const int64_t quickTopk = 1;
    const int64_t flagSize = 1;

    std::vector<float> indistsHost;
    std::vector<float> vmdistsHost;
    ReadBinFile("../../indists.bin", indistsHost);
    ReadBinFile("../../vmdists.bin", vmdistsHost);

    std::vector<uint32_t> sizeHost(config.block_num * config.nq, config.ni);
    std::vector<uint16_t> opflagHost(
            config.block_num * config.nq * flagSize, 1);
    std::vector<int64_t> attrHost = {
            config.asc,
            config.k,
            config.burst_len,
            config.block_num,
            pageIdx,
            pageNum,
            pageSize,
            quickTopk,
            config.ni};
    std::vector<float> outdistsHost(config.nq * config.k, 0);
    std::vector<int64_t> outlabelsHost(config.nq * config.k, 0);

    AclTensorGuard indists;
    AclTensorGuard vmdists;
    AclTensorGuard size;
    AclTensorGuard attr;
    AclTensorGuard opflag;
    AclTensorGuard outdists;
    AclTensorGuard outlabels;

    ret = CreateAclTensor(
            indistsHost,
            {config.block_num, config.nq, config.ni},
            &indists.deviceAddr,
            ACL_FLOAT,
            &indists.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            vmdistsHost,
            {config.block_num, config.nq, nv * 2},
            &vmdists.deviceAddr,
            ACL_FLOAT,
            &vmdists.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            sizeHost,
            {config.block_num, config.nq, 1},
            &size.deviceAddr,
            ACL_UINT32,
            &size.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            opflagHost,
            {config.block_num, config.nq, flagSize},
            &opflag.deviceAddr,
            ACL_UINT16,
            &opflag.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            attrHost, {9}, &attr.deviceAddr, ACL_INT64, &attr.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            outdistsHost,
            {config.nq, config.k},
            &outdists.deviceAddr,
            ACL_FLOAT,
            &outdists.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            outlabelsHost,
            {config.nq, config.k},
            &outlabels.deviceAddr,
            ACL_INT64,
            &outlabels.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnFaissTopkFlatFp32CpuGetWorkspaceSize(
            indists.tensor,
            vmdists.tensor,
            size.tensor,
            opflag.tensor,
            attr.tensor,
            config.k,
            outdists.tensor,
            outlabels.tensor,
            &workspaceSize,
            &executor);
    CHECK_RET(
            ret == ACL_SUCCESS,
            LOG_PRINT(
                    "aclnnFaissTopkFlatFp32CpuGetWorkspaceSize failed. ERROR: %d\n",
                    ret);
            return ret);

    AclWorkspaceGuard workspace;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(
                &workspace.addr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("aclrtMalloc workspace failed. ERROR: %d\n", ret);
                  return ret);
    }

    ret = aclnnFaissTopkFlatFp32Cpu(
            workspace.addr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnFaissTopkFlatFp32Cpu failed. ERROR: %d\n", ret);
              return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
              return ret);

    std::vector<float> resultDists(config.nq * config.k);
    ret = aclrtMemcpy(
            resultDists.data(),
            resultDists.size() * sizeof(float),
            outdists.deviceAddr,
            resultDists.size() * sizeof(float),
            ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("copy outdists failed. ERROR: %d\n", ret);
              return ret);

    std::vector<int64_t> resultLabels(config.nq * config.k);
    ret = aclrtMemcpy(
            resultLabels.data(),
            resultLabels.size() * sizeof(int64_t),
            outlabels.deviceAddr,
            resultLabels.size() * sizeof(int64_t),
            ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("copy outlabels failed. ERROR: %d\n", ret);
              return ret);

    LOG_PRINT(
            "\n=================================================================\n");
    LOG_PRINT("NPU TopK 结果 (前 10 个):\n");
    for (int i = 0; i < std::min(10, (int)(config.nq * config.k)); ++i) {
        LOG_PRINT(
                "  [%d] dist = %.4f, label = %ld\n",
                i,
                resultDists[i],
                resultLabels[i]);
    }

    std::ofstream("../../outdists_cpp.bin", std::ios::binary)
            .write(reinterpret_cast<char*>(resultDists.data()),
                   resultDists.size() * sizeof(float));
    std::ofstream("../../outlabels_cpp.bin", std::ios::binary)
            .write(reinterpret_cast<char*>(resultLabels.data()),
                   resultLabels.size() * sizeof(int64_t));

    return 0;
}
