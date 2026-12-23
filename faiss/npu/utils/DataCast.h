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
#include <aclnnop/aclnn_cast.h>
#include <faiss/npu/utils/DeviceTensor.h>
#include <faiss/npu/utils/Float16.h>

#include <cstdint>
#include <vector>

namespace faiss {
namespace npu {

/**
 * DataCastParams structure
 *
 * Contains all parameters needed for the data cast operation.
 */
struct DataCastParams {
    void* srcPtr;        // Source data pointer (already allocated)
    aclDataType srcType; // Source data type
    bool isSrcHost;      // Whether source pointer is on host (true) or device
                         // (false)
    void* dstPtr;        // Destination data pointer (already allocated)
    aclDataType dstType; // Destination data type
    bool isDstHost; // Whether destination pointer is on host (true) or device
                    // (false)
    size_t length;  // Number of elements to cast
};

/**
 * DataCast utility class for ACLNN Cast operations
 *
 * This is a pure static class that provides interfaces
 * to use the ACLNN Cast operator for data type conversions on Ascend NPU
 * devices.
 *
 * No instantiation is allowed.
 */
class DataCast {
   public:
    /**
     * Device-to-device cast: float -> half.
     * Both src and dst must be contiguous device tensors; src and dst must have
     * the same number of elements.
     *
     * @param stream ACL runtime stream for execution
     * @param src Device float tensor (1D, contiguous)
     * @param dst Device half tensor (1D, contiguous)
     * @return ACL_SUCCESS if successful, otherwise an ACL error code
     */
    static aclError cast(
            aclrtStream stream,
            const DeviceTensor<float, 1, true>& src,
            DeviceTensor<Half, 1, true>& dst);

    /**
     * Static method for one-shot data cast operation with explicit location
     * control
     *
     * This method provides explicit control over source and destination
     * locations.
     *
     * @param stream ACL runtime stream for execution
     * @param params DataCastParams structure containing cast parameters
     * @return ACL_SUCCESS if successful, otherwise an ACL error code
     */
    static aclError cast(aclrtStream stream, const DataCastParams& params);

   private:
    /**
     * Create ACL tensors for cast operation
     *
     * @param srcPtr Source data pointer
     * @param srcType Source data type
     * @param dstPtr Destination data pointer
     * @param dstType Destination data type
     * @param length Number of elements
     * @param srcTensor Output parameter for source tensor
     * @param dstTensor Output parameter for destination tensor
     * @return ACL_SUCCESS if successful, otherwise an ACL error code
     */
    static aclError createTensors(
            void* srcPtr,
            aclDataType srcType,
            void* dstPtr,
            aclDataType dstType,
            size_t length,
            aclTensor*& srcTensor,
            aclTensor*& dstTensor);

    /**
     * Get size of data type in bytes
     *
     * @param type ACL data type
     * @return Size in bytes, or 0 for unknown types
     */
    static size_t sizeofDataType(aclDataType type);

    // Disable instantiation
    DataCast() = delete;
    ~DataCast() = delete;
    DataCast(const DataCast&) = delete;
    DataCast& operator=(const DataCast&) = delete;
};

} // namespace npu
} // namespace faiss
