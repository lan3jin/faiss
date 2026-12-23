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
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn_faiss_rotate_fp32_l2.h"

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

namespace {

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

inline std::string JoinedPath(const std::string& dir, const std::string& name) {
    return dir + "/" + name;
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
        if (tensor != nullptr) {
            aclDestroyTensor(tensor);
        }
        if (deviceAddr != nullptr) {
            aclrtFree(deviceAddr);
        }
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

template <typename T>
void ReadBinFile(const std::string& filename, std::vector<T>& data) {
    std::ifstream file(filename, std::ios::binary);
    CHECK_RET(file.is_open(),
              LOG_PRINT("Cannot open file: %s\n", filename.c_str());
              std::exit(EXIT_FAILURE));

    file.seekg(0, std::ios::end);
    const std::streamoff fileSize = file.tellg();
    CHECK_RET(fileSize >= 0 &&
                      fileSize % static_cast<std::streamoff>(sizeof(T)) == 0,
              LOG_PRINT("Invalid file size: %s\n", filename.c_str());
              std::exit(EXIT_FAILURE));

    data.resize(static_cast<size_t>(fileSize) / sizeof(T));
    file.seekg(0, std::ios::beg);
    if (!data.empty()) {
        file.read(
                reinterpret_cast<char*>(data.data()),
                static_cast<std::streamsize>(fileSize));
    }
}

template <typename T>
void SaveBinFile(const std::string& path, const std::vector<T>& data) {
    std::ofstream file(path, std::ios::binary);
    CHECK_RET(file.is_open(),
              LOG_PRINT("Cannot write file: %s\n", path.c_str());
              std::exit(EXIT_FAILURE));
    if (!data.empty()) {
        file.write(
                reinterpret_cast<const char*>(data.data()),
                static_cast<std::streamsize>(data.size() * sizeof(T)));
    }
}

inline std::map<std::string, int64_t> LoadMeta(const std::string& filename) {
    std::ifstream file(filename);
    CHECK_RET(file.is_open(),
              LOG_PRINT("Cannot open meta file: %s\n", filename.c_str());
              std::exit(EXIT_FAILURE));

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
    CHECK_RET(it != meta.end(),
              LOG_PRINT("Missing meta key: %s\n", key.c_str());
              std::exit(EXIT_FAILURE));
    return it->second;
}

template <typename T>
int CreateAclTensor(
        const std::vector<T>& hostData,
        const std::vector<int64_t>& shape,
        aclDataType dataType,
        AclTensorGuard& guard) {
    const size_t bytes = static_cast<size_t>(GetShapeSize(shape)) * sizeof(T);
    CHECK_RET(hostData.size() * sizeof(T) == bytes,
              LOG_PRINT("Host data size does not match tensor shape.\n");
              return ACL_ERROR_INVALID_PARAM);

    auto ret = aclrtMalloc(&guard.deviceAddr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtMalloc failed, error: %d\n", ret);
              return ret);
    if (bytes != 0) {
        ret = aclrtMemcpy(
                guard.deviceAddr,
                bytes,
                hostData.data(),
                bytes,
                ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("aclrtMemcpy H2D failed, error: %d\n", ret);
                  return ret);
    }

    const auto strides = MakeContiguousStrides(shape);
    guard.tensor = aclCreateTensor(
            shape.data(),
            shape.size(),
            dataType,
            strides.data(),
            0,
            ACL_FORMAT_ND,
            shape.data(),
            shape.size(),
            guard.deviceAddr);
    CHECK_RET(guard.tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n");
              return ACL_ERROR_INVALID_PARAM);
    return ACL_SUCCESS;
}

template <typename T>
int CopyDeviceToHost(
        const AclTensorGuard& guard,
        size_t count,
        std::vector<T>& hostData) {
    hostData.resize(count);
    if (count == 0) {
        return ACL_SUCCESS;
    }
    auto ret = aclrtMemcpy(
            hostData.data(),
            count * sizeof(T),
            guard.deviceAddr,
            count * sizeof(T),
            ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtMemcpy D2H failed, error: %d\n", ret);
              return ret);
    return ACL_SUCCESS;
}

int RunCase(const std::string& caseDir, aclrtStream stream) {
    const auto meta = LoadMeta(JoinedPath(caseDir, "meta.txt"));
    const int64_t n = RequireMeta(meta, "n");
    const int64_t d = RequireMeta(meta, "d");

    LOG_PRINT(
            "\n--- case: %s (n=%lld d=%lld) ---\n",
            caseDir.c_str(),
            static_cast<long long>(n),
            static_cast<long long>(d));

    std::vector<float> vectors;
    std::vector<float> matrix;
    std::vector<int32_t> vectorSize(1, static_cast<int32_t>(n));

    ReadBinFile(JoinedPath(caseDir, "vectors.bin"), vectors);
    ReadBinFile(JoinedPath(caseDir, "matrix.bin"), matrix);

    AclTensorGuard vectorsT;
    AclTensorGuard vecSizeT;
    AclTensorGuard matrixT;
    AclTensorGuard rotateT;
    AclTensorGuard l2T;

    auto ret = CreateAclTensor(vectors, {n, d}, ACL_FLOAT, vectorsT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(vectorSize, {1}, ACL_INT32, vecSizeT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(matrix, {d, d}, ACL_FLOAT, matrixT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<float> rotateOut(static_cast<size_t>(n * d), 0.0f);
    std::vector<float> l2Out(static_cast<size_t>(n), 0.0f);
    ret = CreateAclTensor(rotateOut, {n, d}, ACL_FLOAT, rotateT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(l2Out, {n}, ACL_FLOAT, l2T);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnFaissRotateFp32L2GetWorkspaceSize(
            vectorsT.tensor,
            vecSizeT.tensor,
            matrixT.tensor,
            rotateT.tensor,
            l2T.tensor,
            &workspaceSize,
            &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("GetWorkspaceSize failed, error: %d\n", ret);
              return ret);

    AclWorkspaceGuard workspaceBuffer;
    if (workspaceSize != 0) {
        ret = aclrtMalloc(
                &workspaceBuffer.addr,
                workspaceSize,
                ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("aclrtMalloc workspace failed, error: %d\n", ret);
                  return ret);
    }

    ret = aclnnFaissRotateFp32L2(
            workspaceBuffer.addr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnFaissRotateFp32L2 failed, error: %d\n", ret);
              return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtSynchronizeStream failed, error: %d\n", ret);
              return ret);

    std::vector<float> rotateRes;
    std::vector<float> l2Res;
    ret = CopyDeviceToHost(rotateT, static_cast<size_t>(n * d), rotateRes);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CopyDeviceToHost(l2T, static_cast<size_t>(n), l2Res);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    SaveBinFile(JoinedPath(caseDir, "npu_rotate.bin"), rotateRes);
    SaveBinFile(JoinedPath(caseDir, "npu_l2.bin"), l2Res);

    return ACL_SUCCESS;
}

} // namespace

int main() {
    const std::string caseRoot = "../../cases";
    std::vector<std::string> caseNames;
    {
        std::ifstream file(JoinedPath(caseRoot, "cases.txt"));
        CHECK_RET(file.is_open(), LOG_PRINT("Cannot open cases.txt\n");
                  return -1);
        std::string line;
        while (std::getline(file, line)) {
            if (!line.empty()) {
                caseNames.push_back(line);
            }
        }
    }

    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = InitAcl(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    AclRuntimeGuard aclRuntimeGuard(deviceId, stream);

    for (const auto& name : caseNames) {
        ret = RunCase(JoinedPath(caseRoot, name), stream);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("case %s failed, error: %d\n", name.c_str(), ret);
                  return ret);
    }

    LOG_PRINT("\nAll %zu cases executed.\n", caseNames.size());
    return 0;
}
