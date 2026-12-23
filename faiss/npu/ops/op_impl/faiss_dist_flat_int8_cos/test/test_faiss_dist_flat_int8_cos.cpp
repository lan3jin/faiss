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

#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>
#include "acl/acl.h"
#include "aclnn_faiss_dist_flat_int8_cos.h"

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

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t shape_size = 1;
    for (auto i : shape) {
        shape_size *= i;
    }
    return shape_size;
}

std::unordered_map<std::string, int> LoadMeta(const std::string& filename) {
    std::unordered_map<std::string, int> meta;
    std::ifstream f(filename);
    if (!f) {
        LOG_PRINT("LoadMeta: cannot open %s\n", filename.c_str());
        return meta;
    }
    std::string line;
    while (std::getline(f, line)) {
        auto pos = line.find('=');
        if (pos != std::string::npos) {
            meta[line.substr(0, pos)] = std::stoi(line.substr(pos + 1));
        }
    }
    return meta;
}

int Init(int32_t deviceId, aclrtStream* stream) {
    // 固定写法，AscendCL初始化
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

int main() {
    // 1. （固定写法）device/stream初始化, 参考AscendCL对外接口列表
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret);
              return ret);

    // 2. 构造输入与输出，参数从 generate.py
    // 输出的元数据文件读取，保证与测试数据一致
    auto meta = LoadMeta("../../int8_cos_meta.txt");
    int32_t CODE_NUM = meta.at("CODE_NUM");
    int32_t dim = meta.at("dim");
    int32_t query_num = meta.at("query_num");
    int32_t zregion_height = meta.at("zregion_height");
    int32_t core_num = meta.at("core_num");

    std::vector<int64_t> queriesShape = {query_num, dim};
    std::vector<int64_t> maskShape = {query_num, (CODE_NUM + 7) / 8};
    std::vector<int64_t> baseShape = {
            CODE_NUM / zregion_height, dim / 32, zregion_height, 32};
    std::vector<int64_t> queryNormShape = {
            (query_num + zregion_height - 1) / zregion_height * zregion_height};
    std::vector<int64_t> baseNormShape = {CODE_NUM};
    std::vector<int64_t> attrShape = {core_num, 16};
    std::vector<int64_t> distShape = {query_num, CODE_NUM};
    std::vector<int64_t> minDistShape = {query_num, (CODE_NUM + 63) / 64 * 2};
    std::vector<int64_t> flagShape = {core_num, 16};

    // Host 数据（示例）
    // Query: [1, 0, 0, ..., 0]
    std::vector<int8_t> queriesHost(dim, 0);
    queriesHost[0] = 1;
    // Base: one-hot vectors with value=1. The INT8 kernels consume GM as
    // row-major [CODE_NUM, dim], while the 4D tensor shape is tiling metadata.
    std::vector<int8_t> baseHost(CODE_NUM * dim, 0);
    for (int64_t i = 0; i < CODE_NUM; ++i) {
        int64_t col = i % dim;
        baseHost[i * dim + col] = 1;
    }
    // Norms: reciprocal norm 1.0 in float16 = 0x3C00
    const uint16_t NORM_1_FP16 = 0x3C00;
    std::vector<uint16_t> queryNormHost(
            GetShapeSize(queryNormShape), NORM_1_FP16);
    std::vector<uint16_t> baseNormHost(CODE_NUM, NORM_1_FP16);
    std::vector<uint8_t> maskHost(GetShapeSize(maskShape), 0xFF);
    std::vector<uint32_t> attrHost(GetShapeSize(attrShape), 0);
    attrHost[0] = CODE_NUM;
    attrHost[1] = 0;
    attrHost[2] = maskShape[1];
    attrHost[3] = 0;
    // Outputs
    std::vector<uint16_t> distHost(GetShapeSize(distShape), 0);
    std::vector<uint16_t> minDistHost(GetShapeSize(minDistShape), 0);
    std::vector<uint16_t> flagHost(GetShapeSize(flagShape), 0);

    // Device 内存地址
    void* queriesDeviceAddr = nullptr;
    void* maskDeviceAddr = nullptr;
    void* baseDeviceAddr = nullptr;
    void* queryNormDeviceAddr = nullptr;
    void* baseNormDeviceAddr = nullptr;
    void* attrDeviceAddr = nullptr;
    void* distDeviceAddr = nullptr;
    void* minDistDeviceAddr = nullptr;
    void* flagDeviceAddr = nullptr;

    // ACL Tensor 指针
    aclTensor* queries = nullptr;
    aclTensor* mask = nullptr;
    aclTensor* base = nullptr;
    aclTensor* queryNorm = nullptr;
    aclTensor* baseNorm = nullptr;
    aclTensor* attr = nullptr;
    aclTensor* dist = nullptr;
    aclTensor* minDist = nullptr;
    aclTensor* flag = nullptr;

    // 创建输入 tensors
    ret = CreateAclTensor(
            queriesHost, queriesShape, &queriesDeviceAddr, ACL_INT8, &queries);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            maskHost, maskShape, &maskDeviceAddr, ACL_UINT8, &mask);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            baseHost, baseShape, &baseDeviceAddr, ACL_INT8, &base);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            queryNormHost,
            queryNormShape,
            &queryNormDeviceAddr,
            ACL_FLOAT16,
            &queryNorm);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            baseNormHost,
            baseNormShape,
            &baseNormDeviceAddr,
            ACL_FLOAT16,
            &baseNorm);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            attrHost, attrShape, &attrDeviceAddr, ACL_UINT32, &attr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 创建输出 tensors
    ret = CreateAclTensor(
            distHost, distShape, &distDeviceAddr, ACL_FLOAT16, &dist);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            minDistHost,
            minDistShape,
            &minDistDeviceAddr,
            ACL_FLOAT16,
            &minDist);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
            flagHost, flagShape, &flagDeviceAddr, ACL_UINT16, &flag);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用CANN算子库API，需要修改为具体的算子接口
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    // 调用aclnn第一段接口
    ret = aclnnFaissDistFlatInt8CosGetWorkspaceSize(
            queries,
            mask,
            base,
            queryNorm,
            baseNorm,
            attr,
            dist,
            minDist,
            flag,
            &workspaceSize,
            &executor);
    CHECK_RET(
            ret == ACL_SUCCESS,
            LOG_PRINT(
                    "aclnnFaissDistFlatInt8CosGetWorkspaceSize failed. ERROR: %d\n",
                    ret);
            return ret);

    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(
                &workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret);
                  return ret);
    }

    // 调用aclnn第二段接口
    ret = aclnnFaissDistFlatInt8Cos(
            workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnFaissDistFlatInt8Cos failed. ERROR: %d\n", ret);
              return ret);

    // 4.（固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
              return ret);

    // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧
    auto flagSize = GetShapeSize(flagShape);
    std::vector<uint16_t> hostFlag(flagSize);
    ret = aclrtMemcpy(
            hostFlag.data(),
            hostFlag.size() * sizeof(hostFlag[0]),
            flagDeviceAddr,
            flagSize * sizeof(uint16_t),
            ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(
            ret == ACL_SUCCESS,
            LOG_PRINT(
                    "copy result from device to host failed. ERROR: %d\n", ret);
            return ret);

    std::vector<uint16_t> hostDist(GetShapeSize(distShape));
    ret = aclrtMemcpy(
            hostDist.data(),
            hostDist.size() * sizeof(uint16_t),
            distDeviceAddr,
            hostDist.size() * sizeof(uint16_t),
            ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(
            ret == ACL_SUCCESS,
            LOG_PRINT("copy dist from device to host failed. ERROR: %d\n", ret);
            return ret);
    std::ofstream ofs("../../int8_cos_dist_cpp.bin", std::ios::binary);
    ofs.write(
            reinterpret_cast<char*>(hostDist.data()),
            hostDist.size() * sizeof(uint16_t));
    if (!ofs) {
        LOG_PRINT("write int8_cos_dist_cpp.bin failed\n");
        return 1;
    }
    // 打印输出
    for (int i = 0; i < 5; ++i) {
        uint16_t raw = hostDist[i];
        float scaled_cos_sim = aclFloat16ToFloat(raw); // = cos_sim * 0.01
        float cos_sim = scaled_cos_sim / 0.01f;
        float cosine_dist = 1.0f - cos_sim;
        printf("scaled_cos_sim: %.4f, cosine_dist: %.2f\n",
               scaled_cos_sim,
               cosine_dist);
    }

    // 6. 释放aclTensor，需要根据具体API的接口定义修改
    aclDestroyTensor(queries);
    aclDestroyTensor(mask);
    aclDestroyTensor(base);
    aclDestroyTensor(queryNorm);
    aclDestroyTensor(baseNorm);
    aclDestroyTensor(attr);
    aclDestroyTensor(dist);
    aclDestroyTensor(minDist);
    aclDestroyTensor(flag);

    // 7. 释放device资源
    aclrtFree(queriesDeviceAddr);
    aclrtFree(maskDeviceAddr);
    aclrtFree(baseDeviceAddr);
    aclrtFree(queryNormDeviceAddr);
    aclrtFree(baseNormDeviceAddr);
    aclrtFree(attrDeviceAddr);
    aclrtFree(distDeviceAddr);
    aclrtFree(minDistDeviceAddr);
    aclrtFree(flagDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
