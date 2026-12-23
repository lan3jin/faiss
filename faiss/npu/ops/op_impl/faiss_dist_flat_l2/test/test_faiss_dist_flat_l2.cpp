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
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnn_faiss_dist_flat_l2.h"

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
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed, error: %d\n", ret);
              return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtSetDevice failed, error: %d\n", ret);
              return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtCreateStream failed, error: %d\n", ret);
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
void ReadBinFile(const std::string& filename, std::vector<T>& data) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        LOG_PRINT("Cannot open file: %s\n", filename.c_str());
        std::exit(EXIT_FAILURE);
    }

    file.seekg(0, std::ios::end);
    const std::streamoff fileSize = file.tellg();
    if (fileSize < 0 ||
        fileSize % static_cast<std::streamoff>(sizeof(T)) != 0) {
        LOG_PRINT("Invalid file size: %s\n", filename.c_str());
        std::exit(EXIT_FAILURE);
    }

    data.resize(static_cast<size_t>(fileSize) / sizeof(T));
    file.seekg(0, std::ios::beg);
    if (!data.empty()) {
        file.read(
                reinterpret_cast<char*>(data.data()),
                static_cast<std::streamsize>(fileSize));
    }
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

inline int AllocateWorkspace(uint64_t workspaceSize, void** workspace) {
    *workspace = nullptr;
    if (workspaceSize == 0) {
        return ACL_SUCCESS;
    }
    auto ret = aclrtMalloc(workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtMalloc workspace failed, error: %d\n", ret);
              return ret);
    return ACL_SUCCESS;
}

template <typename T>
int CreateAclTensor(
        const std::vector<T>& hostData,
        const std::vector<int64_t>& shape,
        void** deviceAddr,
        aclDataType dataType,
        aclTensor** tensor) {
    const size_t size = static_cast<size_t>(GetShapeSize(shape)) * sizeof(T);
    if (hostData.size() * sizeof(T) != size) {
        LOG_PRINT("Host data size does not match tensor shape.\n");
        return ACL_ERROR_INVALID_PARAM;
    }

    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtMalloc failed, error: %d\n", ret);
              return ret);

    ret = aclrtMemcpy(
            *deviceAddr,
            size,
            hostData.data(),
            size,
            ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtMemcpy H2D failed, error: %d\n", ret);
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
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n");
              return ACL_ERROR_INVALID_PARAM);
    return ACL_SUCCESS;
}

template <typename T>
int CopyDeviceToHost(void* deviceAddr, std::vector<T>& hostData) {
    const size_t size = hostData.size() * sizeof(T);
    auto ret = aclrtMemcpy(
            hostData.data(), size, deviceAddr, size, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtMemcpy D2H failed, error: %d\n", ret);
              return ret);
    return ACL_SUCCESS;
}

inline std::map<std::string, int64_t> LoadMeta(const std::string& filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        LOG_PRINT("Cannot open meta file: %s\n", filename.c_str());
        std::exit(EXIT_FAILURE);
    }

    std::map<std::string, int64_t> meta;
    std::string line;
    while (std::getline(file, line)) {
        const auto pos = line.find('=');
        if (pos == std::string::npos) {
            continue;
        }
        meta[line.substr(0, pos)] = std::stoll(line.substr(pos + 1));
    }
    return meta;
}

inline int64_t RequireMeta(
        const std::map<std::string, int64_t>& meta,
        const std::string& key) {
    const auto it = meta.find(key);
    if (it == meta.end()) {
        LOG_PRINT("Missing meta key: %s\n", key.c_str());
        std::exit(EXIT_FAILURE);
    }
    return it->second;
}

int main() {
    const auto meta = LoadMeta("../../l2_meta.txt");
    const int64_t CODE_NUM = RequireMeta(meta, "CODE_NUM");
    const int64_t dim = RequireMeta(meta, "dim");
    const int64_t query_num = RequireMeta(meta, "query_num");
    const int64_t zregion_height = RequireMeta(meta, "zregion_height");
    const int64_t core_num = RequireMeta(meta, "core_num");
    const int64_t total_iter = RequireMeta(meta, "total_iter");

    LOG_PRINT(
            "\n=================================================================\n");
    LOG_PRINT("              Distance Flat L2 算子测试\n");
    LOG_PRINT("配置参数:\n");
    LOG_PRINT("  CODE_NUM       = %lld\n", static_cast<long long>(CODE_NUM));
    LOG_PRINT("  dim            = %lld\n", static_cast<long long>(dim));
    LOG_PRINT("  query_num      = %lld\n", static_cast<long long>(query_num));
    LOG_PRINT(
            "  zregion_height = %lld\n",
            static_cast<long long>(zregion_height));
    LOG_PRINT("  core_num       = %lld\n", static_cast<long long>(core_num));
    LOG_PRINT("  total_iter     = %lld\n", static_cast<long long>(total_iter));
    LOG_PRINT(
            "\n=================================================================\n");

    // === 1. 初始化 ===
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = InitAcl(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    AclRuntimeGuard aclRuntimeGuard(deviceId, stream);

    // === 2. 构造输入数据 ===
    std::vector<uint16_t> queriesHost;
    std::vector<uint16_t> shapedHost;
    std::vector<uint16_t> l2PreNormHost;
    ReadBinFile("../../l2_queries.bin", queriesHost);
    ReadBinFile("../../l2_shaped.bin", shapedHost);
    ReadBinFile("../../l2_prenorm.bin", l2PreNormHost);

    const int64_t maskSize = (CODE_NUM + 7) / 8;
    std::vector<uint8_t> maskHost(query_num * maskSize, 0xFF);

    std::vector<uint32_t> actualSizeHost(core_num * 8, 0);
    actualSizeHost[0] = static_cast<uint32_t>(CODE_NUM);

    const int64_t burstLen = 64;
    const int64_t nv = (CODE_NUM + burstLen - 1) / burstLen;
    std::vector<uint16_t> minDistHost(query_num * nv * 2, 0);

    std::vector<uint16_t> flagHost(core_num * 16, 0);

    // === 3. 创建 Device Tensor ===
    AclTensorGuard queries;
    AclTensorGuard mask;
    AclTensorGuard shaped;
    AclTensorGuard l2PreNorm;
    AclTensorGuard actualSize;
    AclTensorGuard dist;
    AclTensorGuard minDist;
    AclTensorGuard flag;

    ret = CreateAclTensor(
            queriesHost,
            {query_num, dim},
            &queries.deviceAddr,
            ACL_FLOAT16,
            &queries.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            maskHost,
            {query_num, maskSize},
            &mask.deviceAddr,
            ACL_UINT8,
            &mask.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            shapedHost,
            {CODE_NUM / zregion_height, dim / 16, zregion_height, 16},
            &shaped.deviceAddr,
            ACL_FLOAT16,
            &shaped.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            l2PreNormHost,
            {CODE_NUM},
            &l2PreNorm.deviceAddr,
            ACL_FLOAT16,
            &l2PreNorm.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            actualSizeHost,
            {core_num, 8},
            &actualSize.deviceAddr,
            ACL_UINT32,
            &actualSize.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<uint16_t> distHost(query_num * CODE_NUM, 0);
    ret = CreateAclTensor(
            distHost,
            {query_num, CODE_NUM},
            &dist.deviceAddr,
            ACL_FLOAT16,
            &dist.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            minDistHost,
            {query_num, nv * 2},
            &minDist.deviceAddr,
            ACL_FLOAT16,
            &minDist.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            flagHost,
            {core_num, 16},
            &flag.deviceAddr,
            ACL_UINT16,
            &flag.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // === 4. 调用 Distance Flat L2 ===
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnFaissDistFlatL2GetWorkspaceSize(
            queries.tensor,
            mask.tensor,
            shaped.tensor,
            l2PreNorm.tensor,
            actualSize.tensor,
            dist.tensor,
            minDist.tensor,
            flag.tensor,
            &workspaceSize,
            &executor);
    CHECK_RET(
            ret == ACL_SUCCESS,
            LOG_PRINT(
                    "aclnnFaissDistFlatL2GetWorkspaceSize failed, error: %d\n",
                    ret);
            return ret);

    AclWorkspaceGuard workspace;
    ret = AllocateWorkspace(workspaceSize, &workspace.addr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclnnFaissDistFlatL2(workspace.addr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnFaissDistFlatL2 failed, error: %d\n", ret);
              return ret);

    // === 5. 同步 & 拷贝结果 ===
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtSynchronizeStream failed, error: %d\n", ret);
              return ret);

    std::vector<uint16_t> resultDist(query_num * CODE_NUM);
    ret = CopyDeviceToHost(dist.deviceAddr, resultDist);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 打印结果
    LOG_PRINT(
            "\n=================================================================\n");
    LOG_PRINT("NPU Distance L2 结果 (前 20 个):\n");
    for (int i = 0; i < std::min(20, (int)resultDist.size()); ++i) {
        float val = static_cast<float>(aclFloat16ToFloat(resultDist[i]));
        LOG_PRINT("  [%d] dist = %.4f (0x%04x)\n", i, val, resultDist[i]);
    }

    // Save to bin file
    std::ofstream("../../l2_dist_cpp.bin", std::ios::binary)
            .write(reinterpret_cast<char*>(resultDist.data()),
                   resultDist.size() * sizeof(uint16_t));
    LOG_PRINT("\n结果已保存到 l2_dist_cpp.bin\n");

    return 0;
}
