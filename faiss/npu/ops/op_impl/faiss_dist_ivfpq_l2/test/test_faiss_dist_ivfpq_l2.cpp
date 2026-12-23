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

#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include <acl/acl.h>
#include "aclnn_faiss_dist_ivfpq_l2.h"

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

// flag 完成标记张量长度，对应 kernel 侧契约 IVFPQ_FLAG_ALIGN
// (op_kernel/faiss_dist_ivfpq_l2_topk.h)
constexpr size_t kFlagAlign = 16;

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

inline int GetDeviceIdFromEnv() {
    const char* value = std::getenv("ASCEND_DEVICE_ID");
    if (value == nullptr || value[0] == '\0') {
        return 0;
    }
    return std::atoi(value);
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

template <typename T>
void WriteBinFile(const std::string& filename, const std::vector<T>& data) {
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        LOG_PRINT("Cannot write file: %s\n", filename.c_str());
        std::exit(EXIT_FAILURE);
    }
    if (!data.empty()) {
        file.write(
                reinterpret_cast<const char*>(data.data()),
                static_cast<std::streamsize>(data.size() * sizeof(T)));
    }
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
int CopyDeviceToHost(const void* deviceAddr, std::vector<T>& hostData) {
    const size_t size = hostData.size() * sizeof(T);
    auto ret = aclrtMemcpy(
            hostData.data(), size, deviceAddr, size, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtMemcpy D2H failed, error: %d\n", ret);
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

int main() {
    const auto meta = LoadMeta("../../ivfpq_search_meta.txt");
    const int64_t batch = RequireMeta(meta, "batch");
    const int64_t subSpaceNum = RequireMeta(meta, "m");
    const int64_t ksub = RequireMeta(meta, "ksub");
    const int64_t codeBlockNum = RequireMeta(meta, "code_block_num");
    const int64_t queryPQBlockNum = RequireMeta(meta, "query_pq_block_num");
    const int64_t codeSize = RequireMeta(meta, "code_size");
    const int64_t topk = RequireMeta(meta, "topk");

    LOG_PRINT(
            "FaissDistIvfpqL2 test: batch=%lld, m=%lld, ksub=%lld, code_block_num=%lld, code_size=%lld, topk=%lld\n",
            static_cast<long long>(batch),
            static_cast<long long>(subSpaceNum),
            static_cast<long long>(ksub),
            static_cast<long long>(codeBlockNum),
            static_cast<long long>(codeSize),
            static_cast<long long>(topk));

    std::vector<float> queryPQHost;
    std::vector<uint8_t> codeBaseHost;
    std::vector<int64_t> codeOffsetHost;
    std::vector<int64_t> codeSizeHost;
    std::vector<int32_t> topkInputHost;
    std::vector<uint64_t> labelBaseHost;
    std::vector<int64_t> labelOffsetHost;
    ReadBinFile("../../ivfpq_search_query_pq.bin", queryPQHost);
    ReadBinFile("../../ivfpq_search_code_base.bin", codeBaseHost);
    ReadBinFile("../../ivfpq_search_code_offset.bin", codeOffsetHost);
    ReadBinFile("../../ivfpq_search_code_size.bin", codeSizeHost);
    ReadBinFile("../../ivfpq_search_topk_input.bin", topkInputHost);
    ReadBinFile("../../ivfpq_search_label_base.bin", labelBaseHost);
    ReadBinFile("../../ivfpq_search_label_offset.bin", labelOffsetHost);

    std::vector<int32_t> topkIndexHost(batch * codeBlockNum * topk, 0);
    std::vector<float> topkValueHost(batch * codeBlockNum * topk, 0.0f);
    std::vector<uint64_t> topkLabelFinalHost(batch * topk, 0);
    std::vector<float> topkValueFinalHost(batch * topk, 0.0f);
    std::vector<uint16_t> flagHost(kFlagAlign, 0);

    int32_t deviceId = GetDeviceIdFromEnv();
    aclrtStream stream = nullptr;
    auto ret = InitAcl(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    AclRuntimeGuard aclRuntimeGuard(deviceId, stream);

    AclTensorGuard queryPQ;
    AclTensorGuard codeBase;
    AclTensorGuard codeOffset;
    AclTensorGuard codeSizeTensor;
    AclTensorGuard topkInput;
    AclTensorGuard labelBase;
    AclTensorGuard labelOffset;
    AclTensorGuard topkIndex;
    AclTensorGuard topkValue;
    AclTensorGuard topkLabelFinal;
    AclTensorGuard topkValueFinal;
    AclTensorGuard flag;

    const std::vector<int64_t> queryPQShape = {
            batch, queryPQBlockNum, subSpaceNum, ksub};
    ret = CreateAclTensor(
            queryPQHost,
            queryPQShape,
            &queryPQ.deviceAddr,
            ACL_FLOAT,
            &queryPQ.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            codeBaseHost,
            {static_cast<int64_t>(codeBaseHost.size())},
            &codeBase.deviceAddr,
            ACL_UINT8,
            &codeBase.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            codeOffsetHost,
            {batch, codeBlockNum},
            &codeOffset.deviceAddr,
            ACL_INT64,
            &codeOffset.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            codeSizeHost,
            {batch, codeBlockNum},
            &codeSizeTensor.deviceAddr,
            ACL_INT64,
            &codeSizeTensor.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            topkInputHost,
            {topk},
            &topkInput.deviceAddr,
            ACL_INT32,
            &topkInput.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            labelBaseHost,
            {static_cast<int64_t>(labelBaseHost.size())},
            &labelBase.deviceAddr,
            ACL_UINT64,
            &labelBase.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            labelOffsetHost,
            {batch, codeBlockNum},
            &labelOffset.deviceAddr,
            ACL_INT64,
            &labelOffset.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            topkIndexHost,
            {batch, codeBlockNum, topk},
            &topkIndex.deviceAddr,
            ACL_INT32,
            &topkIndex.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            topkValueHost,
            {batch, codeBlockNum, topk},
            &topkValue.deviceAddr,
            ACL_FLOAT,
            &topkValue.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            topkLabelFinalHost,
            {batch, topk},
            &topkLabelFinal.deviceAddr,
            ACL_UINT64,
            &topkLabelFinal.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            topkValueFinalHost,
            {batch, topk},
            &topkValueFinal.deviceAddr,
            ACL_FLOAT,
            &topkValueFinal.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            flagHost, {kFlagAlign}, &flag.deviceAddr, ACL_UINT16, &flag.tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnFaissDistIvfpqL2GetWorkspaceSize(
            queryPQ.tensor,
            codeBase.tensor,
            codeOffset.tensor,
            codeSizeTensor.tensor,
            topkInput.tensor,
            labelBase.tensor,
            labelOffset.tensor,
            topkIndex.tensor,
            topkValue.tensor,
            topkLabelFinal.tensor,
            topkValueFinal.tensor,
            flag.tensor,
            &workspaceSize,
            &executor);
    if (ret != ACL_SUCCESS) {
        const char* detail = aclGetRecentErrMsg();
        LOG_PRINT(
                "GetWorkspaceSize failed, error: %d, detail: %s\n",
                ret,
                detail == nullptr ? "<none>" : detail);
        return ret;
    }

    AclWorkspaceGuard workspace;
    ret = AllocateWorkspace(workspaceSize, &workspace.addr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclnnFaissDistIvfpqL2(
            workspace.addr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Run op failed, error: %d\n", ret);
              return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtSynchronizeStream failed, error: %d\n", ret);
              return ret);

    ret = CopyDeviceToHost(topkIndex.deviceAddr, topkIndexHost);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CopyDeviceToHost(topkValue.deviceAddr, topkValueHost);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CopyDeviceToHost(topkLabelFinal.deviceAddr, topkLabelFinalHost);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CopyDeviceToHost(topkValueFinal.deviceAddr, topkValueFinalHost);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CopyDeviceToHost(flag.deviceAddr, flagHost);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    WriteBinFile("../../ivfpq_search_topk_index_cpp.bin", topkIndexHost);
    WriteBinFile("../../ivfpq_search_topk_value_cpp.bin", topkValueHost);
    WriteBinFile(
            "../../ivfpq_search_topk_label_final_cpp.bin", topkLabelFinalHost);
    WriteBinFile(
            "../../ivfpq_search_topk_value_final_cpp.bin", topkValueFinalHost);
    WriteBinFile("../../ivfpq_search_flag_cpp.bin", flagHost);

    LOG_PRINT("Saved IVFPQ search output files.\n");
    return 0;
}
