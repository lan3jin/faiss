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
#include <faiss/Index.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/npu/NpuResources.h>
#include <faiss/npu/utils/AclTensorUtils.h>
#include <faiss/npu/utils/DeviceTensor.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/Float16.h>
#include <cstdint>
#include <memory>

namespace faiss {
namespace npu {

using aclnnDistanceFlatIPGetWorkspaceSizeFuncType = aclError (*)(
        const aclTensor* queries,
        const aclTensor* base,
        const aclTensor* actualSize,
        const aclTensor* dist,
        const aclTensor* maxDist,
        const aclTensor* flag,
        size_t* workspaceSize,
        aclOpExecutor** executor);

using aclnnDistanceFlatIPFuncType = aclError (*)(
        void* workspace,
        size_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream);

/**
 * RAII class that encapsulates all input/output aclTensors for DistanceFlatIP
 * operator Can be constructed from DeviceTensor objects Accepts DeviceTensor
 * with any InnerContig value
 */
template <
        typename InputType,
        bool InnerContigQ,
        bool InnerContigB,
        bool InnerContigA,
        bool InnerContigD,
        bool InnerContigF,
        bool InnerContigM>
class DistanceFlatIPTensors {
   public:
    /**
     * Construct from DeviceTensor objects
     * Input tensors (queries, base) use InputType
     * Output tensors (dist, maxDist) always use float
     */
    DistanceFlatIPTensors(
            const DeviceTensor<
                    InputType,
                    2,
                    InnerContigQ,
                    idx_t,
                    traits::DefaultPtrTraits>& queries,
            const DeviceTensor<
                    InputType,
                    2,
                    InnerContigB,
                    idx_t,
                    traits::DefaultPtrTraits>& base,
            const DeviceTensor<
                    uint32_t,
                    2,
                    InnerContigA,
                    idx_t,
                    traits::DefaultPtrTraits>& actualSize,
            const DeviceTensor<
                    float,
                    2,
                    InnerContigD,
                    idx_t,
                    traits::DefaultPtrTraits>& dist,
            const DeviceTensor<
                    uint16_t,
                    2,
                    InnerContigF,
                    idx_t,
                    traits::DefaultPtrTraits>& flag,
            const DeviceTensor<
                    float,
                    2,
                    InnerContigM,
                    idx_t,
                    traits::DefaultPtrTraits>& maxDist,
            aclDataType inputDataType) {
        // Get shapes from input tensors
        idx_t queryNum = queries.getSize(0);
        idx_t dim = queries.getSize(1);
        idx_t blockSize = base.getSize(0);

        int64_t queryDims[2] = {(int64_t)queryNum, (int64_t)dim};
        int64_t baseDims[2] = {(int64_t)blockSize, (int64_t)dim};
        int64_t actualSizeDims[2] = {
                (int64_t)actualSize.getSize(0), (int64_t)actualSize.getSize(1)};
        int64_t distDims[2] = {(int64_t)queryNum, (int64_t)blockSize};
        int64_t flagDims[2] = {
                (int64_t)flag.getSize(0), (int64_t)flag.getSize(1)};
        int64_t maxDistDims[2] = {
                (int64_t)queryNum, (int64_t)maxDist.getSize(1)};

        // Create aclTensors
        // Input tensors use inputDataType
        queryTensor_ = aclCreateTensor(
                queryDims,
                2,
                inputDataType,
                nullptr,
                0,
                ACL_FORMAT_ND,
                queryDims,
                2,
                queries.getVoidData());

        baseTensor_ = aclCreateTensor(
                baseDims,
                2,
                inputDataType,
                nullptr,
                0,
                ACL_FORMAT_ND,
                baseDims,
                2,
                base.getVoidData());

        actualSizeTensor_ = aclCreateTensor(
                actualSizeDims,
                2,
                ACL_UINT32,
                nullptr,
                0,
                ACL_FORMAT_ND,
                actualSizeDims,
                2,
                actualSize.getVoidData());

        // Output tensors always use ACL_FLOAT (float32)
        distTensor_ = aclCreateTensor(
                distDims,
                2,
                ACL_FLOAT,
                nullptr,
                0,
                ACL_FORMAT_ND,
                distDims,
                2,
                dist.getVoidData());

        flagTensor_ = aclCreateTensor(
                flagDims,
                2,
                ACL_UINT16,
                nullptr,
                0,
                ACL_FORMAT_ND,
                flagDims,
                2,
                flag.getVoidData());

        maxDistTensor_ = aclCreateTensor(
                maxDistDims,
                2,
                ACL_FLOAT,
                nullptr,
                0,
                ACL_FORMAT_ND,
                maxDistDims,
                2,
                maxDist.getVoidData());
    }

    ~DistanceFlatIPTensors() {
        if (queryTensor_)
            aclDestroyTensor(queryTensor_);
        if (baseTensor_)
            aclDestroyTensor(baseTensor_);
        if (actualSizeTensor_)
            aclDestroyTensor(actualSizeTensor_);
        if (distTensor_)
            aclDestroyTensor(distTensor_);
        if (flagTensor_)
            aclDestroyTensor(flagTensor_);
        if (maxDistTensor_)
            aclDestroyTensor(maxDistTensor_);
    }

    // Disable copy
    DistanceFlatIPTensors(const DistanceFlatIPTensors&) = delete;
    DistanceFlatIPTensors& operator=(const DistanceFlatIPTensors&) = delete;

    // Allow move
    DistanceFlatIPTensors(DistanceFlatIPTensors&& other) noexcept
            : queryTensor_(other.queryTensor_),
              baseTensor_(other.baseTensor_),
              actualSizeTensor_(other.actualSizeTensor_),
              distTensor_(other.distTensor_),
              flagTensor_(other.flagTensor_),
              maxDistTensor_(other.maxDistTensor_) {
        other.queryTensor_ = nullptr;
        other.baseTensor_ = nullptr;
        other.actualSizeTensor_ = nullptr;
        other.distTensor_ = nullptr;
        other.flagTensor_ = nullptr;
        other.maxDistTensor_ = nullptr;
    }

    DistanceFlatIPTensors& operator=(DistanceFlatIPTensors&& other) noexcept {
        if (this != &other) {
            // Destroy current tensors
            if (queryTensor_)
                aclDestroyTensor(queryTensor_);
            if (baseTensor_)
                aclDestroyTensor(baseTensor_);
            if (actualSizeTensor_)
                aclDestroyTensor(actualSizeTensor_);
            if (distTensor_)
                aclDestroyTensor(distTensor_);
            if (flagTensor_)
                aclDestroyTensor(flagTensor_);
            if (maxDistTensor_)
                aclDestroyTensor(maxDistTensor_);

            // Move from other
            queryTensor_ = other.queryTensor_;
            baseTensor_ = other.baseTensor_;
            actualSizeTensor_ = other.actualSizeTensor_;
            distTensor_ = other.distTensor_;
            flagTensor_ = other.flagTensor_;
            maxDistTensor_ = other.maxDistTensor_;

            other.queryTensor_ = nullptr;
            other.baseTensor_ = nullptr;
            other.actualSizeTensor_ = nullptr;
            other.distTensor_ = nullptr;
            other.flagTensor_ = nullptr;
            other.maxDistTensor_ = nullptr;
        }
        return *this;
    }

    // Check if all tensors are valid
    bool isValid() const {
        return queryTensor_ && baseTensor_ && actualSizeTensor_ &&
                distTensor_ && flagTensor_ && maxDistTensor_;
    }

    // Accessors
    aclTensor* queryTensor() const {
        return queryTensor_;
    }
    aclTensor* baseTensor() const {
        return baseTensor_;
    }
    aclTensor* actualSizeTensor() const {
        return actualSizeTensor_;
    }
    aclTensor* distTensor() const {
        return distTensor_;
    }
    aclTensor* flagTensor() const {
        return flagTensor_;
    }
    aclTensor* maxDistTensor() const {
        return maxDistTensor_;
    }

   private:
    aclTensor* queryTensor_ = nullptr;
    aclTensor* baseTensor_ = nullptr;
    aclTensor* actualSizeTensor_ = nullptr;
    aclTensor* distTensor_ = nullptr;
    aclTensor* flagTensor_ = nullptr;
    aclTensor* maxDistTensor_ = nullptr;
};

/**
 * DistanceFlatIP calculator, encapsulates DistanceFlatIP operator for computing
 * inner product distance
 *
 * Features:
 * - Supports batch query and block base
 * - Executor reuse for performance optimization
 * - Automatic workspace management
 */
class DistanceFlatIPCalculator {
   public:
    /**
     * Constructor
     *
     * @param resources NPU resource manager
     * @param deviceId Device ID, default -1 (get current device)
     */
    explicit DistanceFlatIPCalculator(
            NpuResources* resources,
            int deviceId = -1);
    ~DistanceFlatIPCalculator();

    // Disable copy
    DistanceFlatIPCalculator(const DistanceFlatIPCalculator&) = delete;
    DistanceFlatIPCalculator& operator=(const DistanceFlatIPCalculator&) =
            delete;

    /**
     * Compute distance (template method, supports Half and float types)
     *
     * @param queries Query vectors (queryNum, dim)
     * @param base Base vectors (blockSize, dim), blockSize is specified by
     * constructor parameter
     * @param actualSize Actual size parameter (coreNum, 8) - uint32_t type,
     * prepared by caller
     * @param dist Output distances (queryNum, blockSize)
     * @param flag Flags (coreNum, 16) - uint16_t type, prepared by caller
     * @param maxDist Output extremum distances (queryNum,
     * blockSize/burstLen*burstBlockRatio), required
     * @param stream NPU stream
     * @param sync Whether to synchronize stream internally. If false, caller
     * must ensure stream is synchronized before accessing results or releasing
     * resources.
     *
     * @return Whether successful
     */
    template <
            typename InputType,
            bool InnerContigQ = false,
            bool InnerContigB = false,
            bool InnerContigA = false,
            bool InnerContigD = false,
            bool InnerContigF = false,
            bool InnerContigM = false>
    bool compute(
            const DeviceTensor<
                    InputType,
                    2,
                    InnerContigQ,
                    idx_t,
                    traits::DefaultPtrTraits>& queries,
            const DeviceTensor<
                    InputType,
                    2,
                    InnerContigB,
                    idx_t,
                    traits::DefaultPtrTraits>& base,
            const DeviceTensor<
                    uint32_t,
                    2,
                    InnerContigA,
                    idx_t,
                    traits::DefaultPtrTraits>& actualSize,
            DeviceTensor<
                    float,
                    2,
                    InnerContigD,
                    idx_t,
                    traits::DefaultPtrTraits>& dist,
            DeviceTensor<
                    uint16_t,
                    2,
                    InnerContigF,
                    idx_t,
                    traits::DefaultPtrTraits>& flag,
            DeviceTensor<
                    float,
                    2,
                    InnerContigM,
                    idx_t,
                    traits::DefaultPtrTraits>& maxDist,
            aclrtStream stream = nullptr,
            bool sync = false);

   private:
    // Type traits: get ACL data type from C++ type
    template <typename T>
    struct TypeTraits;

   private:
    NpuResources* resources_;
    int deviceId_;
    aclnnDistanceFlatIPGetWorkspaceSizeFuncType getWorkspaceSize_ = nullptr;
    aclnnDistanceFlatIPFuncType run_ = nullptr;
};

// Type traits specialization
template <>
struct DistanceFlatIPCalculator::TypeTraits<Half> {
    static constexpr aclDataType aclType = ACL_FLOAT16;
};

template <>
struct DistanceFlatIPCalculator::TypeTraits<float> {
    static constexpr aclDataType aclType = ACL_FLOAT;
};

// Template method implementation
template <
        typename InputType,
        bool InnerContigQ,
        bool InnerContigB,
        bool InnerContigA,
        bool InnerContigD,
        bool InnerContigF,
        bool InnerContigM>
bool DistanceFlatIPCalculator::compute(
        const DeviceTensor<
                InputType,
                2,
                InnerContigQ,
                idx_t,
                traits::DefaultPtrTraits>& queries,
        const DeviceTensor<
                InputType,
                2,
                InnerContigB,
                idx_t,
                traits::DefaultPtrTraits>& base,
        const DeviceTensor<
                uint32_t,
                2,
                InnerContigA,
                idx_t,
                traits::DefaultPtrTraits>& actualSize,
        DeviceTensor<float, 2, InnerContigD, idx_t, traits::DefaultPtrTraits>&
                dist,
        DeviceTensor<
                uint16_t,
                2,
                InnerContigF,
                idx_t,
                traits::DefaultPtrTraits>& flag,
        DeviceTensor<float, 2, InnerContigM, idx_t, traits::DefaultPtrTraits>&
                maxDist,
        aclrtStream stream,
        bool sync) {
    // Note: Caller must ensure device context is set correctly before calling
    // compute. We don't create DeviceScope here to avoid device context
    // switching during async operations.

    if (stream == nullptr) {
        stream = resources_->getDefaultStream(deviceId_);
    }

    // Parameter validation - get shapes from input tensors
    idx_t queryNum = queries.getSize(0);
    idx_t dim = queries.getSize(1);
    idx_t blockSize = base.getSize(0); // Get from input tensor
    // Get input data type
    aclDataType inputDataType = TypeTraits<InputType>::aclType;

    // Create all tensors from DeviceTensor objects
    // Input tensors use InputType, output tensors always use float
    DistanceFlatIPTensors<
            InputType,
            InnerContigQ,
            InnerContigB,
            InnerContigA,
            InnerContigD,
            InnerContigF,
            InnerContigM>
            tensors(queries,
                    base,
                    actualSize,
                    dist,
                    flag,
                    maxDist,
                    inputDataType);

    FAISS_THROW_IF_NOT_MSG(tensors.isValid(), "Failed to create aclTensors");

    // Get workspace size and create executor (no cache - create new each time)
    size_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclError ret = getWorkspaceSize_(
            tensors.queryTensor(),
            tensors.baseTensor(),
            tensors.actualSizeTensor(),
            tensors.distTensor(),
            tensors.maxDistTensor(),
            tensors.flagTensor(),
            &workspaceSize,
            &executor);

    if (ret != ACL_SUCCESS || !executor) {
        // Tensors will be automatically destroyed by RAII
        return false;
    }

    // Allocate workspace using resources_ (temporary memory for single-use)
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        AllocRequest req(
                makeTempAlloc(AllocType::TemporaryMemoryBuffer, stream),
                workspaceSize);
        workspace = resources_->allocMemory(req);
        if (!workspace) {
            // Tensors will be automatically destroyed by RAII
            return false;
        }
    }

    // Execute operator (async)
    ret = run_(workspace, workspaceSize, executor, stream);

    if (ret != ACL_SUCCESS) {
        // Clean up on error
        if (workspace != nullptr) {
            resources_->deallocMemory(deviceId_, workspace);
        }
        // Tensors will be automatically destroyed by RAII
        return false;
    }

    // Synchronize stream if requested
    // If sync=false, caller must ensure stream is synchronized before accessing
    // results. Workspace and tensors can be safely freed after async submission
    // (tensors are just metadata, actual data is managed by DeviceTensor;
    // workspace is temporary memory).
    if (sync) {
        ret = aclrtSynchronizeStream(stream);
        if (ret != ACL_SUCCESS) {
            // Clean up on error
            if (workspace != nullptr) {
                resources_->deallocMemory(deviceId_, workspace);
            }
            // Tensors will be automatically destroyed by RAII
            return false;
        }
    }

    // Clean up: free workspace
    // Safe to free after async submission (tensors are metadata, workspace is
    // temporary) Note: executor is managed by ACL and will be destroyed
    // automatically Tensors will be automatically destroyed by RAII when they
    // go out of scope
    if (workspace != nullptr) {
        resources_->deallocMemory(deviceId_, workspace);
    }

    return true;
}

} // namespace npu
} // namespace faiss
