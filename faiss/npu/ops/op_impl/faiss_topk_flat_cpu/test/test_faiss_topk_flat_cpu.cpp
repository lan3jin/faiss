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
#include "aclnn_faiss_topk_flat_cpu.h"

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

    // 验证必要参数
    if (config.block_num <= 0 || config.nq <= 0 || config.ni <= 0 ||
        config.k <= 0) {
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

// 初始化 ACL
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
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret);
              return ret);
    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(
            *deviceAddr,
            size,
            hostData.data(),
            size,
            ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret);
              return ret);
    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    // 调用aclCreateTensor接口创建aclTensor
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

void ReadBinUint16(const char* filename, std::vector<uint16_t>& vec) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        fprintf(stderr, "Error: Cannot open file '%s'\n", filename);
        exit(EXIT_FAILURE);
    }

    file.seekg(0, std::ios::end);
    std::streampos fileSize = file.tellg();
    if (fileSize < 0 || fileSize % sizeof(uint16_t) != 0) {
        fprintf(stderr,
                "Error: Invalid file size for '%s': %ld bytes\n",
                filename,
                (long)fileSize);
        exit(EXIT_FAILURE);
    }

    size_t numElements = static_cast<size_t>(fileSize) / sizeof(uint16_t);
    file.seekg(0, std::ios::beg);

    vec.resize(numElements);
    if (numElements > 0) {
        file.read(reinterpret_cast<char*>(vec.data()), fileSize);
    }
}

int main() {
    TopkConfig config = load_meta("../../topk_meta.txt");

    LOG_PRINT(
            "\n=================================================================\n");
    LOG_PRINT("              TopK Flat CPU 算子测试\n");
    LOG_PRINT("配置参数:\n");
    LOG_PRINT("  block_num = %ld\n", config.block_num);
    LOG_PRINT("  nq        = %ld\n", config.nq);
    LOG_PRINT("  ni        = %ld\n", config.ni);
    LOG_PRINT("  burst_len = %ld\n", config.burst_len);
    LOG_PRINT("  k         = %ld\n", config.k);
    LOG_PRINT("  asc       = %ld\n", config.asc);
    LOG_PRINT(
            "\n=================================================================\n");

    // === 1. 初始化 ===
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret);
              return ret);

    // === 2. 构造输入数据 ===
    const int64_t nv = (config.ni + config.burst_len - 1) / config.burst_len;
    const int64_t pageIdx = 0;
    const int64_t pageNum = 1;
    const int64_t pageSize = config.block_num * config.ni;
    const int64_t quickTopk = 1;
    // 与 host 侧 attrs[7] 的高位编码保持一致：默认开启两条打包排序路径
    const int64_t topkFastFlags = (int64_t{1} << 32) | (int64_t{1} << 33);
    const int64_t flagSize = 1;

    std::vector<uint16_t> indistsHost;
    std::vector<uint16_t> vmdistsHost;
    ReadBinUint16("../../indists.bin", indistsHost);
    ReadBinUint16("../../vmdists.bin", vmdistsHost);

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
            quickTopk | topkFastFlags,
            config.ni};
    std::vector<uint16_t> outdistsHost(config.nq * config.k, 0);
    std::vector<uint32_t> outlabelsHost(config.nq * config.k, 0);

    // === 3. 创建 Device Tensor ===
    void* indistsDev = nullptr;
    void* vmdistsDev = nullptr;
    void* sizeDev = nullptr;
    void* attrDev = nullptr;
    void* opflagDev = nullptr;
    void* outdistsDev = nullptr;
    void* outlabelsDev = nullptr;

    aclTensor* indists = nullptr;
    aclTensor* vmdists = nullptr;
    aclTensor* size = nullptr;
    aclTensor* attr = nullptr;
    aclTensor* opflag = nullptr;
    aclTensor* outdists = nullptr;
    aclTensor* outlabels = nullptr;

    ret = CreateAclTensor(
            indistsHost,
            {config.block_num, config.nq, config.ni},
            &indistsDev,
            ACL_FLOAT16,
            &indists);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            vmdistsHost,
            {config.block_num, config.nq, nv * 2},
            &vmdistsDev,
            ACL_FLOAT16,
            &vmdists);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            sizeHost,
            {config.block_num, config.nq, 1},
            &sizeDev,
            ACL_UINT32,
            &size);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            opflagHost,
            {config.block_num, config.nq, flagSize},
            &opflagDev,
            ACL_UINT16,
            &opflag);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(attrHost, {9}, &attrDev, ACL_INT64, &attr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            outdistsHost,
            {config.nq, config.k},
            &outdistsDev,
            ACL_FLOAT16,
            &outdists);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            outlabelsHost,
            {config.nq, config.k},
            &outlabelsDev,
            ACL_UINT32,
            &outlabels);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // === 4. 调用 FaissTopkFlatCpu ===
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    // 调用aclnn第一段接口
    ret = aclnnFaissTopkFlatCpuGetWorkspaceSize(
            indists,
            vmdists,
            size,
            opflag,
            attr,
            config.k,
            outdists,
            outlabels,
            &workspaceSize,
            &executor);
    CHECK_RET(
            ret == ACL_SUCCESS,
            LOG_PRINT(
                    "aclnnFaissTopkFlatCpuGetWorkspaceSize failed. ERROR: %d\n",
                    ret);
            return ret);

    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("aclrtMalloc workspace failed. ERROR: %d\n", ret);
                  return ret);
    }

    // 调用aclnn第二段接口
    ret = aclnnFaissTopkFlatCpu(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnFaissTopkFlatCpu failed. ERROR: %d\n", ret);
              return ret);

    // === 5. 同步 & 拷贝结果 ===
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
              return ret);

    // 拷贝 outdists (float16)
    std::vector<uint16_t> resultDists(config.nq * config.k);
    ret = aclrtMemcpy(
            resultDists.data(),
            resultDists.size() * sizeof(uint16_t),
            outdistsDev,
            resultDists.size() * sizeof(uint16_t),
            ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("copy outdists failed. ERROR: %d\n", ret);
              return ret);

    // 拷贝 outlabels
    std::vector<uint32_t> resultLabels(config.nq * config.k);
    ret = aclrtMemcpy(
            resultLabels.data(),
            resultLabels.size() * sizeof(uint32_t),
            outlabelsDev,
            resultLabels.size() * sizeof(uint32_t),
            ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("copy outlabels failed. ERROR: %d\n", ret);
              return ret);

    // 打印结果
    LOG_PRINT(
            "\n=================================================================\n");
    LOG_PRINT("NPU TopK 结果 (前 10 个):\n");
    for (int i = 0; i < std::min(10, (int)(config.nq * config.k)); ++i) {
        float val = static_cast<float>(aclFloat16ToFloat(resultDists[i]));
        LOG_PRINT(
                "  [%d] dist = %.4f (0x%04x), label = %d\n",
                i,
                val,
                resultDists[i],
                resultLabels[i]);
    }

    // Save to bin files
    std::ofstream("../../outdists_cpp.bin", std::ios::binary)
            .write(reinterpret_cast<char*>(resultDists.data()),
                   resultDists.size() * sizeof(uint16_t));
    std::ofstream("../../outlabels_cpp.bin", std::ios::binary)
            .write(reinterpret_cast<char*>(resultLabels.data()),
                   resultLabels.size() * sizeof(uint32_t));

    // === 6. 释放资源 ===
    aclDestroyTensor(indists);
    aclDestroyTensor(vmdists);
    aclDestroyTensor(size);
    aclDestroyTensor(attr);
    aclDestroyTensor(opflag);
    aclDestroyTensor(outdists);
    aclDestroyTensor(outlabels);

    aclrtFree(indistsDev);
    aclrtFree(vmdistsDev);
    aclrtFree(sizeDev);
    aclrtFree(attrDev);
    aclrtFree(opflagDev);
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
