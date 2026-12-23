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
#include "aclnn_faiss_dist_ivf_rabitq_fp32_l2.h"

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

template <typename T>
void SaveBinFile(const std::string& path, const std::vector<T>& data) {
    std::ofstream file(path, std::ios::binary);
    if (!file.is_open()) {
        LOG_PRINT("Cannot write file: %s\n", path.c_str());
        std::exit(EXIT_FAILURE);
    }
    if (!data.empty()) {
        file.write(
                reinterpret_cast<const char*>(data.data()),
                static_cast<std::streamsize>(data.size() * sizeof(T)));
    }
}

inline std::string JoinedPath(const std::string& dir, const std::string& name) {
    return dir + "/" + name;
}

int RunCase(const std::string& caseDir, aclrtStream stream) {
    const auto meta = LoadMeta(JoinedPath(caseDir, "meta.txt"));
    const int64_t metric = RequireMeta(meta, "metric");
    const int64_t topk = RequireMeta(meta, "topk");
    const int64_t dim = RequireMeta(meta, "dim");
    const int64_t groups = RequireMeta(meta, "groups");
    const int64_t nQueries = RequireMeta(meta, "n_queries");
    const int64_t nlist = RequireMeta(meta, "nlist");
    const int64_t nJob = RequireMeta(meta, "n_job");
    const int64_t listLen = RequireMeta(meta, "list_len");
    const int64_t nLists = RequireMeta(meta, "n_lists");
    const int64_t codeBlock = RequireMeta(meta, "code_block");
    const int64_t minW = RequireMeta(meta, "min_w");
    const int64_t factorLen = nLists * listLen;

    LOG_PRINT(
            "\n--- case: %s (dim=%lld metric=%lld topk=%lld jobs=%lld) ---\n",
            caseDir.c_str(),
            static_cast<long long>(dim),
            static_cast<long long>(metric),
            static_cast<long long>(topk),
            static_cast<long long>(nJob));

    std::vector<float> queryL2;
    std::vector<float> queryLut;
    std::vector<float> centroidLut;
    std::vector<uint32_t> queryId;
    std::vector<uint32_t> centroidId;
    std::vector<float> centroidL2;
    std::vector<uint8_t> base;
    std::vector<uint64_t> offset;
    std::vector<uint32_t> actualSize;
    std::vector<float> indexL2;
    std::vector<float> indexL1;
    std::vector<uint64_t> indexL2Offset;
    std::vector<uint64_t> indexL1Offset;
    std::vector<int64_t> ids;
    std::vector<int64_t> filterAttrs;

    ReadBinFile(JoinedPath(caseDir, "queryl2.bin"), queryL2);
    ReadBinFile(JoinedPath(caseDir, "querylut.bin"), queryLut);
    ReadBinFile(JoinedPath(caseDir, "centroidslut.bin"), centroidLut);
    ReadBinFile(JoinedPath(caseDir, "queryid.bin"), queryId);
    ReadBinFile(JoinedPath(caseDir, "centroidsid.bin"), centroidId);
    ReadBinFile(JoinedPath(caseDir, "centroidsl2.bin"), centroidL2);
    ReadBinFile(JoinedPath(caseDir, "base.bin"), base);
    ReadBinFile(JoinedPath(caseDir, "offset.bin"), offset);
    ReadBinFile(JoinedPath(caseDir, "actual_size.bin"), actualSize);
    ReadBinFile(JoinedPath(caseDir, "indexl2.bin"), indexL2);
    ReadBinFile(JoinedPath(caseDir, "indexl1.bin"), indexL1);
    ReadBinFile(JoinedPath(caseDir, "indexl2offset.bin"), indexL2Offset);
    ReadBinFile(JoinedPath(caseDir, "indexl1offset.bin"), indexL1Offset);
    ReadBinFile(JoinedPath(caseDir, "ids.bin"), ids);
    ReadBinFile(JoinedPath(caseDir, "filter_attrs.bin"), filterAttrs);

    AclTensorGuard queryL2T;
    AclTensorGuard queryLutT;
    AclTensorGuard centroidLutT;
    AclTensorGuard queryIdT;
    AclTensorGuard centroidIdT;
    AclTensorGuard centroidL2T;
    AclTensorGuard baseT;
    AclTensorGuard offsetT;
    AclTensorGuard actualT;
    AclTensorGuard indexL2T;
    AclTensorGuard indexL1T;
    AclTensorGuard indexL2OffT;
    AclTensorGuard indexL1OffT;
    AclTensorGuard idsT;
    AclTensorGuard filterT;
    AclTensorGuard resultT;
    AclTensorGuard minT;
    AclTensorGuard flagT;
    AclTensorGuard topkIdsT;

    auto ret = CreateAclTensor(queryL2, {nQueries}, ACL_FLOAT, queryL2T);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            queryLut, {nQueries * groups, 256}, ACL_FLOAT, queryLutT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            centroidLut, {nlist * groups, 256}, ACL_FLOAT, centroidLutT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(queryId, {nJob}, ACL_UINT32, queryIdT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(centroidId, {nJob}, ACL_UINT32, centroidIdT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(centroidL2, {nJob}, ACL_FLOAT, centroidL2T);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(base, {codeBlock, groups}, ACL_UINT8, baseT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(offset, {nJob}, ACL_UINT64, offsetT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(actualSize, {nJob}, ACL_UINT32, actualT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(indexL2, {factorLen}, ACL_FLOAT, indexL2T);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(indexL1, {factorLen}, ACL_FLOAT, indexL1T);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(indexL2Offset, {nJob}, ACL_UINT64, indexL2OffT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(indexL1Offset, {nJob}, ACL_UINT64, indexL1OffT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(ids, {nJob}, ACL_INT64, idsT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(filterAttrs, {5}, ACL_INT64, filterT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    const int64_t outK = topk > 0 ? topk : codeBlock;
    const int64_t idW = topk > 0 ? topk : 1;
    std::vector<float> resultHost(static_cast<size_t>(nJob * outK), 0.0f);
    std::vector<float> minHost(static_cast<size_t>(nJob * minW), 0.0f);
    std::vector<uint16_t> flagHost(static_cast<size_t>(nJob * 32), 0);
    std::vector<int64_t> topkIdHost(static_cast<size_t>(nJob * idW), 0);

    ret = CreateAclTensor(resultHost, {nJob, outK}, ACL_FLOAT, resultT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(minHost, {nJob, minW}, ACL_FLOAT, minT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(flagHost, {nJob, 32}, ACL_UINT16, flagT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(topkIdHost, {nJob, idW}, ACL_INT64, topkIdsT);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnFaissDistIvfRabitqFp32L2GetWorkspaceSize(
            queryL2T.tensor,
            queryLutT.tensor,
            centroidLutT.tensor,
            queryIdT.tensor,
            centroidIdT.tensor,
            centroidL2T.tensor,
            baseT.tensor,
            offsetT.tensor,
            actualT.tensor,
            indexL2T.tensor,
            indexL1T.tensor,
            indexL2OffT.tensor,
            indexL1OffT.tensor,
            idsT.tensor,
            filterT.tensor,
            metric,
            topk,
            resultT.tensor,
            minT.tensor,
            flagT.tensor,
            topkIdsT.tensor,
            &workspaceSize,
            &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("GetWorkspaceSize failed, error: %d\n", ret);
              return ret);

    void* workspace = nullptr;
    if (workspaceSize != 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("aclrtMalloc workspace failed, error: %d\n", ret);
                  return ret);
    }

    ret = aclnnFaissDistIvfRabitqFp32L2(
            workspace, workspaceSize, executor, stream);
    CHECK_RET(
            ret == ACL_SUCCESS,
            LOG_PRINT("aclnnFaissDistIvfRabitqFp32L2 failed, error: %d\n", ret);
            if (workspace != nullptr) { aclrtFree(workspace); } return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(
            ret == ACL_SUCCESS,
            LOG_PRINT("aclrtSynchronizeStream failed, error: %d\n", ret);
            if (workspace != nullptr) { aclrtFree(workspace); } return ret);

    std::vector<float> resultOut;
    std::vector<float> minOut;
    std::vector<uint16_t> flagOut;
    std::vector<int64_t> topkIdOut;
    ret = CopyDeviceToHost(
            resultT, static_cast<size_t>(nJob * outK), resultOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CopyDeviceToHost(minT, static_cast<size_t>(nJob * minW), minOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CopyDeviceToHost(flagT, static_cast<size_t>(nJob * 32), flagOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CopyDeviceToHost(
            topkIdsT, static_cast<size_t>(nJob * idW), topkIdOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    SaveBinFile(JoinedPath(caseDir, "npu_result.bin"), resultOut);
    SaveBinFile(JoinedPath(caseDir, "npu_min.bin"), minOut);
    SaveBinFile(JoinedPath(caseDir, "npu_flag.bin"), flagOut);
    SaveBinFile(JoinedPath(caseDir, "npu_topk_ids.bin"), topkIdOut);

    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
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
