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

#include "DataCast.h"

#include <faiss/impl/FaissAssert.h>

namespace faiss {
namespace npu {

aclError DataCast::cast(
        aclrtStream stream,
        const DeviceTensor<float, 1, true>& src,
        DeviceTensor<Half, 1, true>& dst) {
    FAISS_THROW_IF_NOT_MSG(
            src.numElements() == dst.numElements(),
            "DataCast device tensors must have same number of elements");
    const size_t n = (size_t)src.numElements();
    DataCastParams params;
    params.srcPtr = src.data();
    params.srcType = ACL_FLOAT;
    params.isSrcHost = false;
    params.dstPtr = dst.data();
    params.dstType = ACL_FLOAT16;
    params.isDstHost = false;
    params.length = n;
    return cast(stream, params);
}

aclError DataCast::createTensors(
        void* srcPtr,
        aclDataType srcType,
        void* dstPtr,
        aclDataType dstType,
        size_t length,
        aclTensor*& srcTensor,
        aclTensor*& dstTensor) {
    // Create 1D shape for the tensor
    int64_t dims[1] = {(int64_t)length};

    // Create source tensor
    srcTensor = aclCreateTensor(
            dims, 1, srcType, nullptr, 0, ACL_FORMAT_ND, dims, 1, srcPtr);

    if (srcTensor == nullptr) {
        return ACL_ERROR_FAILURE;
    }

    // Create destination tensor
    dstTensor = aclCreateTensor(
            dims, 1, dstType, nullptr, 0, ACL_FORMAT_ND, dims, 1, dstPtr);

    if (dstTensor == nullptr) {
        aclDestroyTensor(srcTensor);
        return ACL_ERROR_FAILURE;
    }

    return ACL_SUCCESS;
}

aclError DataCast::cast(aclrtStream stream, const DataCastParams& params) {
    aclError ret = ACL_SUCCESS;
    void* tmpSrcDev = nullptr;

    // Validate parameters
    if (params.isSrcHost && params.isDstHost) {
        // Not supported yet: host to host conversion
        return ACL_ERROR_INVALID_PARAM;
    }

    if (params.isDstHost) {
        // Not supported yet: device to host or host to host conversion
        return ACL_ERROR_INVALID_PARAM;
    }

    void* srcPtr = params.srcPtr;

    // Handle host to device conversion
    if (params.isSrcHost) {
        // Calculate source data type size
        size_t srcSize = 0;
        switch (params.srcType) {
            case ACL_FLOAT:
                srcSize = sizeof(float);
                break;
            case ACL_FLOAT16:
                srcSize = sizeof(uint16_t);
                break;
            default:
                return ACL_ERROR_INVALID_PARAM;
        }

        // Source is on host, need to copy to temporary device buffer first
        ret = aclrtMalloc(
                &tmpSrcDev, params.length * srcSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            return ret;
        }

        // Copy host to device
        ret = aclrtMemcpy(
                tmpSrcDev,
                params.length * srcSize,
                params.srcPtr,
                params.length * srcSize,
                ACL_MEMCPY_HOST_TO_DEVICE);
        if (ret != ACL_SUCCESS) {
            aclrtFree(tmpSrcDev);
            return ret;
        }

        // Update srcPtr to point to temporary device buffer
        srcPtr = tmpSrcDev;
    }

    // Create tensors
    aclTensor* srcTensor = nullptr;
    aclTensor* dstTensor = nullptr;
    ret = createTensors(
            srcPtr,
            params.srcType,
            params.dstPtr,
            params.dstType,
            params.length,
            srcTensor,
            dstTensor);
    if (ret != ACL_SUCCESS) {
        if (tmpSrcDev != nullptr) {
            aclrtFree(tmpSrcDev);
        }
        return ret;
    }

    // Get workspace size
    size_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnCastGetWorkspaceSize(
            srcTensor, params.dstType, dstTensor, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        aclDestroyTensor(srcTensor);
        aclDestroyTensor(dstTensor);
        if (tmpSrcDev != nullptr) {
            aclrtFree(tmpSrcDev);
        }
        return ret;
    }

    // Allocate workspace if needed
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            aclDestroyTensor(srcTensor);
            aclDestroyTensor(dstTensor);
            if (tmpSrcDev != nullptr) {
                aclrtFree(tmpSrcDev);
            }
            return ret;
        }
    }

    // Execute cast operation (async)
    ret = aclnnCast(workspace, workspaceSize, executor, stream);

    // Note: aclnnCast is an async operation. According to ACL design:
    // - Workspace and tensors can be freed immediately after submission,
    //   as ACL internally handles their lifecycle
    // - However, source and destination data pointers (srcPtr, dstPtr) must
    // remain
    //   valid until the operation completes.
    // We synchronize the stream here to ensure the operation completes before
    // returning, making the API safer and easier to use.

    if (ret == ACL_SUCCESS) {
        // Synchronize stream to ensure operation completes before returning.
        // This ensures that:
        // 1. For host-to-device case: tmpSrcDev can be safely freed
        // 2. For device-to-device case: srcPtr and dstPtr are no longer needed
        //    by the operation, so callers can safely free them after cast
        //    returns
        aclError syncRet = aclrtSynchronizeStream(stream);
        if (syncRet != ACL_SUCCESS) {
            // If sync fails, the cast operation may still succeed, but we
            // return the sync error to indicate that synchronization failed
            ret = syncRet;
        }
    }

    // Free workspace if allocated (safe to free after async submission)
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }

    // Destroy tensors (safe to destroy after async submission)
    aclDestroyTensor(srcTensor);
    aclDestroyTensor(dstTensor);

    // Free temporary device buffer if used (safe after sync)
    if (tmpSrcDev != nullptr) {
        aclrtFree(tmpSrcDev);
    }

    return ret;
}

} // namespace npu
} // namespace faiss
