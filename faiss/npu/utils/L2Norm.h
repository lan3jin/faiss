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

#pragma once

#include <acl/acl.h>
#include <aclnn/aclnn_base.h>
#include <aclnnop/aclnn_mul.h>
#include <aclnnop/aclnn_reduce_sum.h>
#include <faiss/Index.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/npu/NpuResources.h>
#include <faiss/npu/utils/DeviceTensor.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/DeviceVector.h>
#include <faiss/npu/utils/Float16.h>
#include <cstdint>
#include <memory>
#include <vector>

namespace faiss {
namespace npu {

/**
 * L2Norm calculator: 批量向量的 L2 范数平方（每行 sum of squares，不做 sqrt）
 *
 * 使用 aclnnMul + aclnnReduceSum 实现：
 * 输入 2D DeviceTensor [m, k] -> 逐元素平方 -> 按行求和 -> 输出 1D DeviceTensor
 * [m]
 *
 * Flat L2 检索用 ||q-x||² = ||q||² + ||x||² - 2q·x，预计算只需
 * ||x||²，不需要开方。
 */
class L2NormCalculator {
   public:
    /**
     * @param resources NPU resource manager
     * @param deviceId Device ID, default -1 (get current device)
     */
    explicit L2NormCalculator(NpuResources* resources, int deviceId = -1);
    ~L2NormCalculator();

    L2NormCalculator(const L2NormCalculator&) = delete;
    L2NormCalculator& operator=(const L2NormCalculator&) = delete;

    /**
     * 计算批量向量的 L2 范数平方（每行平方和，不做 sqrt）
     *
     * @param input 2D device tensor [m, k]，m 条向量，k 维
     * @param output 1D device tensor [m]，输出每条的 ||x||²（sum of squares）
     * @param stream NPU stream，nullptr 时使用 resources 默认 stream
     * @param sync 是否在返回前同步 stream
     * @return 是否成功
     */
    template <
            typename InputType,
            typename OutputType,
            bool InnerContigIn = false,
            bool InnerContigOut = false>
    bool compute(
            const DeviceTensor<
                    InputType,
                    2,
                    InnerContigIn,
                    idx_t,
                    traits::DefaultPtrTraits>& input,
            DeviceTensor<
                    OutputType,
                    1,
                    InnerContigOut,
                    idx_t,
                    traits::DefaultPtrTraits>& output,
            aclrtStream stream = nullptr,
            bool sync = false);

   private:
    template <typename T>
    struct TypeTraits;

    NpuResources* resources_;
    int deviceId_;
};

template <>
struct L2NormCalculator::TypeTraits<Half> {
    static constexpr aclDataType aclType = ACL_FLOAT16;
};

template <>
struct L2NormCalculator::TypeTraits<float> {
    static constexpr aclDataType aclType = ACL_FLOAT;
};

template <
        typename InputType,
        typename OutputType,
        bool InnerContigIn,
        bool InnerContigOut>
bool L2NormCalculator::compute(
        const DeviceTensor<
                InputType,
                2,
                InnerContigIn,
                idx_t,
                traits::DefaultPtrTraits>& input,
        DeviceTensor<
                OutputType,
                1,
                InnerContigOut,
                idx_t,
                traits::DefaultPtrTraits>& output,
        aclrtStream stream,
        bool sync) {
    if (stream == nullptr) {
        stream = resources_->getDefaultStream(deviceId_);
    }

    const idx_t m = input.getSize(0);
    const idx_t k = input.getSize(1);
    FAISS_THROW_IF_NOT_MSG(
            output.getSize(0) == m,
            "L2Norm: output size must equal input rows m");

    const aclDataType inputDtype = TypeTraits<InputType>::aclType;
    const aclDataType outputDtype = TypeTraits<OutputType>::aclType;
    int64_t shape2d[2] = {(int64_t)m, (int64_t)k};
    int64_t shape1d[1] = {(int64_t)m};

    aclTensor* inputTensor = aclCreateTensor(
            shape2d,
            2,
            inputDtype,
            nullptr,
            0,
            ACL_FORMAT_ND,
            shape2d,
            2,
            input.getVoidData());
    if (!inputTensor) {
        return false;
    }

    const size_t squaredBytes = (size_t)m * (size_t)k * sizeof(InputType);
    AllocRequest reqSquared(
            makeTempAlloc(AllocType::TemporaryMemoryBuffer, stream),
            squaredBytes);
    void* squaredBuf = resources_->allocMemory(reqSquared);
    if (!squaredBuf) {
        aclDestroyTensor(inputTensor);
        return false;
    }

    aclTensor* squaredTensor = aclCreateTensor(
            shape2d,
            2,
            inputDtype,
            nullptr,
            0,
            ACL_FORMAT_ND,
            shape2d,
            2,
            squaredBuf);
    if (!squaredTensor) {
        resources_->deallocMemory(deviceId_, squaredBuf);
        aclDestroyTensor(inputTensor);
        return false;
    }

    uint64_t mulWorkspaceSize = 0;
    aclOpExecutor* mulExecutor = nullptr;
    aclError ret = aclnnMulGetWorkspaceSize(
            inputTensor,
            inputTensor,
            squaredTensor,
            &mulWorkspaceSize,
            &mulExecutor);
    if (ret != ACL_SUCCESS || !mulExecutor) {
        aclDestroyTensor(squaredTensor);
        resources_->deallocMemory(deviceId_, squaredBuf);
        aclDestroyTensor(inputTensor);
        return false;
    }

    void* mulWorkspace = nullptr;
    if (mulWorkspaceSize > 0) {
        AllocRequest reqMul(
                makeTempAlloc(AllocType::TemporaryMemoryBuffer, stream),
                mulWorkspaceSize);
        mulWorkspace = resources_->allocMemory(reqMul);
        if (!mulWorkspace) {
            aclDestroyTensor(squaredTensor);
            resources_->deallocMemory(deviceId_, squaredBuf);
            aclDestroyTensor(inputTensor);
            return false;
        }
    }

    ret = aclnnMul(mulWorkspace, mulWorkspaceSize, mulExecutor, stream);
    if (ret != ACL_SUCCESS) {
        if (mulWorkspace)
            resources_->deallocMemory(deviceId_, mulWorkspace);
        aclDestroyTensor(squaredTensor);
        resources_->deallocMemory(deviceId_, squaredBuf);
        aclDestroyTensor(inputTensor);
        return false;
    }
    if (mulWorkspace) {
        resources_->deallocMemory(deviceId_, mulWorkspace);
    }

    aclTensor* outputTensor = aclCreateTensor(
            shape1d,
            1,
            outputDtype,
            nullptr,
            0,
            ACL_FORMAT_ND,
            shape1d,
            1,
            output.getVoidData());
    if (!outputTensor) {
        aclDestroyTensor(squaredTensor);
        resources_->deallocMemory(deviceId_, squaredBuf);
        aclDestroyTensor(inputTensor);
        return false;
    }

    int64_t dimsData[1] = {1};
    aclIntArray* dims = aclCreateIntArray(dimsData, 1);
    if (!dims) {
        aclDestroyTensor(outputTensor);
        aclDestroyTensor(squaredTensor);
        resources_->deallocMemory(deviceId_, squaredBuf);
        aclDestroyTensor(inputTensor);
        return false;
    }

    uint64_t sumWorkspaceSize = 0;
    aclOpExecutor* sumExecutor = nullptr;
    ret = aclnnReduceSumGetWorkspaceSize(
            squaredTensor,
            dims,
            false,
            outputDtype,
            outputTensor,
            &sumWorkspaceSize,
            &sumExecutor);
    aclDestroyTensor(squaredTensor);
    resources_->deallocMemory(deviceId_, squaredBuf);
    aclDestroyTensor(inputTensor);
    if (ret != ACL_SUCCESS || !sumExecutor) {
        aclDestroyIntArray(dims);
        aclDestroyTensor(outputTensor);
        return false;
    }

    void* sumWorkspace = nullptr;
    if (sumWorkspaceSize > 0) {
        AllocRequest reqSum(
                makeTempAlloc(AllocType::TemporaryMemoryBuffer, stream),
                sumWorkspaceSize);
        sumWorkspace = resources_->allocMemory(reqSum);
        if (!sumWorkspace) {
            aclDestroyIntArray(dims);
            aclDestroyTensor(outputTensor);
            return false;
        }
    }

    ret = aclnnReduceSum(sumWorkspace, sumWorkspaceSize, sumExecutor, stream);
    if (sumWorkspace)
        resources_->deallocMemory(deviceId_, sumWorkspace);
    aclDestroyIntArray(dims);
    aclDestroyTensor(outputTensor);
    if (ret != ACL_SUCCESS) {
        return false;
    }

    if (sync) {
        ret = aclrtSynchronizeStream(stream);
        if (ret != ACL_SUCCESS) {
            return false;
        }
    }

    return true;
}

/**
 * Compute L2 norm squared for vectors in range [startId, startId+n) stored in
 * block-based device memory. Writes results into the corresponding norm blocks.
 * Generic utility for any block-based vector storage (e.g. FlatIndex, IVF).
 *
 * @param dataBlocks  Block-based vector data (fp16 or fp32)
 * @param normsBlocks Output blocks for ||x||^2 per vector (must match block
 * layout)
 * @param blockSize   Vectors per block
 * @param dim         Vector dimension
 * @param startId     First vector id (global)
 * @param n           Number of vectors
 * @param resources   NPU resources (for L2NormCalculator)
 * @param stream      ACL stream
 */
template <typename T, typename NormType>
inline void computeL2NormsForBlockRange(
        const std::vector<std::unique_ptr<DeviceVector<T>>>& dataBlocks,
        std::vector<std::unique_ptr<DeviceVector<NormType>>>& normsBlocks,
        idx_t blockSize,
        int dim,
        idx_t startId,
        idx_t n,
        NpuResources* resources,
        aclrtStream stream) {
    L2NormCalculator l2Calc(resources, getCurrentDevice());
    const idx_t startBlock = startId / blockSize;
    const idx_t endBlock = (startId + n - 1) / blockSize;
    for (idx_t b = startBlock; b <= endBlock; ++b) {
        const idx_t startRowInBlock =
                (b == startBlock) ? (startId % blockSize) : 0;
        const idx_t endRowInBlock = (b == endBlock)
                ? ((startId + n - 1) % blockSize + 1)
                : blockSize;
        const idx_t numNewInBlock = endRowInBlock - startRowInBlock;
        T* dataPtr = dataBlocks[(size_t)b]->data() +
                (size_t)startRowInBlock * (size_t)dim;
        NormType* normsPtr =
                normsBlocks[(size_t)b]->data() + (size_t)startRowInBlock;
        DeviceTensor<T, 2, true> dataView(
                dataPtr, {(idx_t)numNewInBlock, (idx_t)dim});
        DeviceTensor<NormType, 1, true> normsView(normsPtr, {numNewInBlock});
        bool ok =
                l2Calc.compute<T, NormType>(dataView, normsView, stream, false);
        FAISS_THROW_IF_NOT_MSG(ok, "L2Norm compute failed");
    }
}

} // namespace npu
} // namespace faiss
