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

#include "aclnn_faiss_dist_ivfpq_subspace.h"

#include <acl/acl.h>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <string>
#include <vector>

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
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
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

inline int GetDeviceIdFromEnv() {
    const char* value = std::getenv("ASCEND_DEVICE_ID");
    if (value == nullptr || value[0] == '\0') {
        return 0;
    }
    return std::atoi(value);
}

inline int InitAcl(int32_t deviceId, aclrtStream* stream) {
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS,
              std::cerr << "aclInit failed, error: " << ret << std::endl;
              return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS,
              std::cerr << "aclrtSetDevice failed, error: " << ret << std::endl;
              aclFinalize();
              return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              std::cerr << "aclrtCreateStream failed, error: " << ret
                        << std::endl;
              aclrtResetDevice(deviceId);
              aclFinalize();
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
        std::cerr << "Cannot open file: " << filename << std::endl;
        std::exit(EXIT_FAILURE);
    }

    file.seekg(0, std::ios::end);
    const std::streamoff fileSize = file.tellg();
    if (fileSize < 0 ||
        fileSize % static_cast<std::streamoff>(sizeof(T)) != 0) {
        std::cerr << "Invalid file size: " << filename << std::endl;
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

template <typename T>
void WriteBinFile(const std::string& filename, const std::vector<T>& data) {
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Cannot write file: " << filename << std::endl;
        std::exit(EXIT_FAILURE);
    }
    if (!data.empty()) {
        file.write(
                reinterpret_cast<const char*>(data.data()),
                static_cast<std::streamsize>(data.size() * sizeof(T)));
    }
}

inline std::map<std::string, int64_t> LoadMeta(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Cannot open meta file: " << filename << std::endl;
        std::exit(EXIT_FAILURE);
    }

    file.seekg(0, std::ios::end);
    const std::streamoff fileSize = file.tellg();
    if (fileSize < 0) {
        std::cerr << "Invalid meta file size: " << filename << std::endl;
        std::exit(EXIT_FAILURE);
    }
    std::string content(static_cast<size_t>(fileSize), '\0');
    file.seekg(0, std::ios::beg);
    if (!content.empty()) {
        file.read(&content[0], static_cast<std::streamsize>(fileSize));
    }

    std::map<std::string, int64_t> meta;
    size_t pos = 0;
    while ((pos = content.find('"', pos)) != std::string::npos) {
        const auto keyEnd = content.find('"', pos + 1);
        if (keyEnd == std::string::npos) {
            break;
        }
        const std::string key = content.substr(pos + 1, keyEnd - pos - 1);
        const auto colon = content.find(':', keyEnd + 1);
        if (colon == std::string::npos) {
            break;
        }
        pos = colon + 1;
        while (pos < content.size() &&
               std::isspace(static_cast<unsigned char>(content[pos]))) {
            ++pos;
        }
        const size_t valueBegin = pos;
        if (pos < content.size() && content[pos] == '-') {
            ++pos;
        }
        while (pos < content.size() &&
               std::isdigit(static_cast<unsigned char>(content[pos]))) {
            ++pos;
        }
        if (valueBegin == pos ||
            (content[valueBegin] == '-' && valueBegin + 1 == pos)) {
            std::cerr << "Invalid meta value for key: " << key << std::endl;
            std::exit(EXIT_FAILURE);
        }
        meta[key] = std::stoll(content.substr(valueBegin, pos - valueBegin));
    }
    if (meta.empty()) {
        std::cerr << "No meta values found in: " << filename << std::endl;
        std::exit(EXIT_FAILURE);
    }
    return meta;
}

inline int64_t RequireMeta(
        const std::map<std::string, int64_t>& meta,
        const std::string& key) {
    const auto it = meta.find(key);
    if (it == meta.end()) {
        std::cerr << "Missing meta key: " << key << std::endl;
        std::exit(EXIT_FAILURE);
    }
    return it->second;
}

template <typename T>
int CreateAclTensor(
        const std::vector<T>& hostData,
        const std::vector<int64_t>& shape,
        void** deviceAddr,
        aclDataType dataType,
        aclTensor** tensor) {
    if (deviceAddr == nullptr || tensor == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    *deviceAddr = nullptr;
    *tensor = nullptr;

    const size_t size = static_cast<size_t>(GetShapeSize(shape)) * sizeof(T);
    if (hostData.size() * sizeof(T) != size) {
        std::cerr << "Host data size does not match tensor shape." << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }

    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS,
              std::cerr << "aclrtMalloc failed, error: " << ret << std::endl;
              return ret);

    ret = aclrtMemcpy(
            *deviceAddr,
            size,
            hostData.data(),
            size,
            ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(
            ret == ACL_SUCCESS,
            std::cerr << "aclrtMemcpy H2D failed, error: " << ret << std::endl;
            aclrtFree(*deviceAddr);
            *deviceAddr = nullptr;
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
    CHECK_RET(*tensor != nullptr,
              std::cerr << "aclCreateTensor failed." << std::endl;
              aclrtFree(*deviceAddr);
              *deviceAddr = nullptr;
              return ACL_ERROR_INVALID_PARAM);
    return ACL_SUCCESS;
}

template <typename T>
int CopyDeviceToHost(void* deviceAddr, std::vector<T>& hostData) {
    const size_t size = hostData.size() * sizeof(T);
    auto ret = aclrtMemcpy(
            hostData.data(), size, deviceAddr, size, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(
            ret == ACL_SUCCESS,
            std::cerr << "aclrtMemcpy D2H failed, error: " << ret << std::endl;
            return ret);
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

inline int AllocateWorkspace(uint64_t workspaceSize, void** workspace) {
    *workspace = nullptr;
    if (workspaceSize == 0) {
        return ACL_SUCCESS;
    }
    auto ret = aclrtMalloc(workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS,
              std::cerr << "aclrtMalloc workspace failed, error: " << ret
                        << std::endl;
              return ret);
    return ACL_SUCCESS;
}

int main() {
    const auto meta = LoadMeta("../../ivfpq_subspace_meta.json");
    const int64_t batch = RequireMeta(meta, "batch");
    const int64_t dim = RequireMeta(meta, "dim");
    const int64_t subSpaceNum = RequireMeta(meta, "m");
    const int64_t ksub = RequireMeta(meta, "ksub");
    const int64_t dsub = RequireMeta(meta, "dsub");
    const int64_t metricType = RequireMeta(meta, "metric_type");

    std::cout << "FaissDistIvfpqSubspace test: batch=" << batch
              << ", dim=" << dim << ", m=" << subSpaceNum << ", ksub=" << ksub
              << ", dsub=" << dsub << ", metric_type=" << metricType
              << std::endl;

    std::vector<float> queryHost;
    std::vector<float> codeBookHost;
    ReadBinFile("../../ivfpq_subspace_query.bin", queryHost);
    ReadBinFile("../../ivfpq_subspace_codebook.bin", codeBookHost);
    std::vector<float> distanceHost(batch * subSpaceNum * ksub, 0.0f);

    int32_t deviceId = GetDeviceIdFromEnv();
    aclrtStream stream = nullptr;
    auto ret = InitAcl(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    void* queryDev = nullptr;
    void* codeBookDev = nullptr;
    void* distanceDev = nullptr;
    aclTensor* query = nullptr;
    aclTensor* codeBook = nullptr;
    aclTensor* distance = nullptr;
    void* workspace = nullptr;

    auto cleanup = [&]() {
        if (workspace != nullptr) {
            aclrtFree(workspace);
            workspace = nullptr;
        }
        DestroyAclTensor(distance, distanceDev);
        distance = nullptr;
        distanceDev = nullptr;
        DestroyAclTensor(codeBook, codeBookDev);
        codeBook = nullptr;
        codeBookDev = nullptr;
        DestroyAclTensor(query, queryDev);
        query = nullptr;
        queryDev = nullptr;
        FinalizeAcl(deviceId, stream);
        stream = nullptr;
    };
    auto returnWithCleanup = [&](int error) {
        cleanup();
        return error;
    };

    ret = CreateAclTensor(
            queryHost, {batch, dim}, &queryDev, ACL_FLOAT, &query);
    CHECK_RET(ret == ACL_SUCCESS, return returnWithCleanup(ret));
    ret = CreateAclTensor(
            codeBookHost,
            {subSpaceNum, ksub, dsub},
            &codeBookDev,
            ACL_FLOAT,
            &codeBook);
    CHECK_RET(ret == ACL_SUCCESS, return returnWithCleanup(ret));
    ret = CreateAclTensor(
            distanceHost,
            {batch, subSpaceNum, ksub},
            &distanceDev,
            ACL_FLOAT,
            &distance);
    CHECK_RET(ret == ACL_SUCCESS, return returnWithCleanup(ret));

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnFaissDistIvfpqSubspaceGetWorkspaceSize(
            query, codeBook, metricType, distance, &workspaceSize, &executor);
    CHECK_RET(
            ret == ACL_SUCCESS,
            std::cerr << "GetWorkspaceSize failed, error: " << ret << std::endl;
            return returnWithCleanup(ret));

    ret = AllocateWorkspace(workspaceSize, &workspace);
    CHECK_RET(ret == ACL_SUCCESS, return returnWithCleanup(ret));

    ret = aclnnFaissDistIvfpqSubspace(
            workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
              std::cerr << "Run op failed, error: " << ret << std::endl;
              return returnWithCleanup(ret));

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              std::cerr << "aclrtSynchronizeStream failed, error: " << ret
                        << std::endl;
              return returnWithCleanup(ret));

    ret = CopyDeviceToHost(distanceDev, distanceHost);
    CHECK_RET(ret == ACL_SUCCESS, return returnWithCleanup(ret));
    cleanup();
    WriteBinFile("../../ivfpq_subspace_distance_cpp.bin", distanceHost);

    std::cout << "Saved ivfpq_subspace_distance_cpp.bin" << std::endl;
    return 0;
}
