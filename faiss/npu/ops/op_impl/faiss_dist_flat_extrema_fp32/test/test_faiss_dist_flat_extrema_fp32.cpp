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

// test_faiss_dist_flat_extrema_fp32.cpp
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnn_faiss_dist_flat_extrema_fp32.h"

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

struct L2MinsConfig {
    int64_t CODE_NUM;
    int64_t dim;
    int64_t query_num;
};

L2MinsConfig load_meta(const std::string& filename) {
    L2MinsConfig config = {0, 0, 0};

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

            if (key == "CODE_NUM")
                config.CODE_NUM = value;
            else if (key == "dim")
                config.dim = value;
            else if (key == "query_num")
                config.query_num = value;
        }
    }
    file.close();

    if (config.CODE_NUM <= 0 || config.dim <= 0 || config.query_num <= 0) {
        LOG_PRINT("Error: Invalid config values\n");
        exit(EXIT_FAILURE);
    }

    return config;
}

int main() {
    L2MinsConfig config = load_meta("../../mins_meta.txt");

    LOG_PRINT(
            "\n=================================================================\n");
    LOG_PRINT("              Distance Flat L2 Mins At Fp32 算子测试\n");
    LOG_PRINT("配置参数:\n");
    LOG_PRINT("  CODE_NUM       = %ld\n", config.CODE_NUM);
    LOG_PRINT("  dim            = %ld\n", config.dim);
    LOG_PRINT("  query_num      = %ld\n", config.query_num);
    LOG_PRINT(
            "\n=================================================================\n");

    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = InitAcl(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    AclRuntimeGuard aclRuntimeGuard(deviceId, stream);

    std::vector<float> queriesHost;
    std::vector<float> codesHost;
    std::vector<float> codesDoubleHost;
    ReadBinFile("../../mins_queries.bin", queriesHost);
    ReadBinFile("../../mins_codes.bin", codesHost);
    ReadBinFile("../../mins_codes_double.bin", codesDoubleHost);

    const int64_t reduceSize = 64;
    const int64_t nv = (config.CODE_NUM + reduceSize - 1) / reduceSize;
    std::vector<float> minResultHost(config.query_num * nv * 2, 0);

    const int64_t coreNum = 40;
    std::vector<uint16_t> flagHost(coreNum * 16, 0);

    AclTensorGuard queries;
    AclTensorGuard codes;
    AclTensorGuard codesDouble;
    AclTensorGuard distResult;
    AclTensorGuard minResult;
    AclTensorGuard flag;

    ret = CreateAclTensor(
            queriesHost,
            {config.query_num, config.dim},
            &queries.deviceAddr,
            ACL_FLOAT,
            &queries.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            codesHost,
            {config.CODE_NUM, config.dim},
            &codes.deviceAddr,
            ACL_FLOAT,
            &codes.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            codesDoubleHost,
            {config.CODE_NUM},
            &codesDouble.deviceAddr,
            ACL_FLOAT,
            &codesDouble.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<float> distResultHost(config.query_num * config.CODE_NUM, 0);
    ret = CreateAclTensor(
            distResultHost,
            {config.query_num, config.CODE_NUM},
            &distResult.deviceAddr,
            ACL_FLOAT,
            &distResult.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            minResultHost,
            {config.query_num, nv * 2},
            &minResult.deviceAddr,
            ACL_FLOAT,
            &minResult.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            flagHost,
            {coreNum, 16},
            &flag.deviceAddr,
            ACL_UINT16,
            &flag.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    // metricType: 1 = L2 (existing test semantics; IP=0 outputs inner
    // products directly). L2 reference data is generated by the Python
    // generate script, so keep L2 mode here.
    ret = aclnnFaissDistFlatExtremaFp32GetWorkspaceSize(
            queries.tensor,
            codes.tensor,
            codesDouble.tensor,
            1,
            distResult.tensor,
            minResult.tensor,
            flag.tensor,
            &workspaceSize,
            &executor);
    CHECK_RET(
            ret == ACL_SUCCESS,
            LOG_PRINT(
                    "aclnnFaissDistFlatExtremaFp32GetWorkspaceSize failed. ERROR: %d\n",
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

    ret = aclnnFaissDistFlatExtremaFp32(
            workspace.addr, workspaceSize, executor, stream);
    CHECK_RET(
            ret == ACL_SUCCESS,
            LOG_PRINT("aclnnFaissDistFlatExtremaFp32 failed. ERROR: %d\n", ret);
            return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
              return ret);

    std::vector<float> resultDist(config.query_num * config.CODE_NUM);
    ret = aclrtMemcpy(
            resultDist.data(),
            resultDist.size() * sizeof(float),
            distResult.deviceAddr,
            resultDist.size() * sizeof(float),
            ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("copy dist_result failed. ERROR: %d\n", ret);
              return ret);

    LOG_PRINT(
            "\n=================================================================\n");
    LOG_PRINT("NPU Distance L2 Mins At Fp32 结果 (前 20 个):\n");
    for (int i = 0; i < std::min(20, (int)resultDist.size()); ++i) {
        LOG_PRINT("  [%d] dist = %.6f\n", i, resultDist[i]);
    }

    std::ofstream("../../mins_dist_cpp.bin", std::ios::binary)
            .write(reinterpret_cast<char*>(resultDist.data()),
                   resultDist.size() * sizeof(float));
    LOG_PRINT("\n结果已保存到 mins_dist_cpp.bin\n");

    // ==================== IP 模式 (metric_type=0) ====================
    // IP 模式直接输出内积 <query, codes>，codes_double 用零占位。
    LOG_PRINT(
            "\n=================================================================\n");
    LOG_PRINT("运行 IP 模式 (metric_type=0): 输出内积 <query, codes>\n");

    AclTensorGuard ipCodesDouble;
    AclTensorGuard ipDistResult;
    AclTensorGuard ipMinResult;
    AclTensorGuard ipFlag;
    std::vector<float> zeroCodesDouble(config.CODE_NUM, 0.0f);
    ret = CreateAclTensor(
            zeroCodesDouble,
            {config.CODE_NUM},
            &ipCodesDouble.deviceAddr,
            ACL_FLOAT,
            &ipCodesDouble.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            distResultHost,
            {config.query_num, config.CODE_NUM},
            &ipDistResult.deviceAddr,
            ACL_FLOAT,
            &ipDistResult.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            minResultHost,
            {config.query_num, nv * 2},
            &ipMinResult.deviceAddr,
            ACL_FLOAT,
            &ipMinResult.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            flagHost,
            {coreNum, 16},
            &ipFlag.deviceAddr,
            ACL_UINT16,
            &ipFlag.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t ipWorkspaceSize = 0;
    aclOpExecutor* ipExecutor = nullptr;
    ret = aclnnFaissDistFlatExtremaFp32GetWorkspaceSize(
            queries.tensor,
            codes.tensor,
            ipCodesDouble.tensor,
            0,
            ipDistResult.tensor,
            ipMinResult.tensor,
            ipFlag.tensor,
            &ipWorkspaceSize,
            &ipExecutor);
    CHECK_RET(
            ret == ACL_SUCCESS,
            LOG_PRINT(
                    "aclnnFaissDistFlatExtremaFp32GetWorkspaceSize (IP) failed. ERROR: %d\n",
                    ret);
            return ret);

    AclWorkspaceGuard ipWorkspace;
    if (ipWorkspaceSize > 0) {
        ret = aclrtMalloc(
                &ipWorkspace.addr, ipWorkspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(
                ret == ACL_SUCCESS,
                LOG_PRINT("aclrtMalloc IP workspace failed. ERROR: %d\n", ret);
                return ret);
    }

    ret = aclnnFaissDistFlatExtremaFp32(
            ipWorkspace.addr, ipWorkspaceSize, ipExecutor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT(
                      "aclnnFaissDistFlatExtremaFp32 (IP) failed. ERROR: %d\n",
                      ret);
              return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtSynchronizeStream (IP) failed. ERROR: %d\n", ret);
              return ret);

    std::vector<float> resultIp(config.query_num * config.CODE_NUM);
    ret = aclrtMemcpy(
            resultIp.data(),
            resultIp.size() * sizeof(float),
            ipDistResult.deviceAddr,
            resultIp.size() * sizeof(float),
            ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("copy IP dist_result failed. ERROR: %d\n", ret);
              return ret);

    LOG_PRINT("NPU Distance IP 结果 (前 20 个):\n");
    for (int i = 0; i < std::min(20, (int)resultIp.size()); ++i) {
        LOG_PRINT("  [%d] ip = %.6f\n", i, resultIp[i]);
    }

    std::ofstream("../../mins_dist_ip_cpp.bin", std::ios::binary)
            .write(reinterpret_cast<char*>(resultIp.data()),
                   resultIp.size() * sizeof(float));
    LOG_PRINT("\nIP 结果已保存到 mins_dist_ip_cpp.bin\n");

    return 0;
}
