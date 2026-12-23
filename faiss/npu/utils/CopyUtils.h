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

#include <faiss/Index.h> // idx_t
#include <faiss/impl/FaissAssert.h>
#include <faiss/npu/NpuResources.h>
#include <faiss/npu/utils/DeviceTensor.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/DeviceVector.h>
#include <faiss/npu/utils/Float16.h>
#include <faiss/npu/utils/Tensor.h>

#include <acl/acl_rt.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <type_traits>
#include <vector>

namespace faiss {
namespace npu {

// Workaround for namespace resolution: in faiss::npu namespace,
// faiss::FaissException in macros is incorrectly resolved.
// Redefine macros to use ::faiss::FaissException.
#undef FAISS_THROW_MSG
#undef FAISS_THROW_FMT
#undef FAISS_THROW_IF_MSG
#undef FAISS_THROW_IF_NOT_MSG

#define FAISS_THROW_MSG(MSG)                                   \
    do {                                                       \
        throw ::faiss::FaissException(                         \
                MSG, __PRETTY_FUNCTION__, __FILE__, __LINE__); \
    } while (false)

#define FAISS_THROW_FMT(FMT, ...)                              \
    do {                                                       \
        std::string __s;                                       \
        int __size = snprintf(nullptr, 0, FMT, __VA_ARGS__);   \
        __s.resize(__size + 1);                                \
        snprintf(&__s[0], __s.size(), FMT, __VA_ARGS__);       \
        throw ::faiss::FaissException(                         \
                __s, __PRETTY_FUNCTION__, __FILE__, __LINE__); \
    } while (false)

#define FAISS_THROW_IF_MSG(X, MSG)                           \
    do {                                                     \
        if (X) {                                             \
            FAISS_THROW_FMT("Error: '%s' failed: " MSG, #X); \
        }                                                    \
    } while (false)

#define FAISS_THROW_IF_NOT_MSG(X, MSG) FAISS_THROW_IF_MSG(!(X), MSG)

/// Ensure the memory at `src` is on `dstDevice`; if not, copy it to the device
/// in a new temporary allocation.
///
/// Notes:
/// - We use synchronous `aclrtMemcpy` only (per project simplification).
/// - At the moment, we only support host pointers for `src`.
template <typename T, int Dim>
DeviceTensor<T, Dim, true> toDeviceTemporary(
        NpuResources* resources,
        int dstDevice,
        T* src,
        aclrtStream stream,
        std::initializer_list<idx_t> sizes) {
    FAISS_ASSERT(resources);

    DeviceScope scope(dstDevice);

    DeviceTensor<T, Dim, true, idx_t, traits::DefaultPtrTraits> srcT(
            src, sizes);

    DeviceTensor<T, Dim, true, idx_t, traits::DefaultPtrTraits> out(
            resources, makeTempAlloc(AllocType::Other, stream), sizes);

    size_t bytes = (size_t)out.numElements() * sizeof(T);
    if (bytes > 0) {
        ACL_VERIFY(aclrtMemcpy(
                out.data(),
                bytes,
                srcT.data(),
                bytes,
                ACL_MEMCPY_HOST_TO_DEVICE));
    }

    return out;
}

/// Ensure the memory at `src` is on `dstDevice`; if not, copy it to the device
/// in a new non-temporary allocation (device memory).
template <typename T, int Dim>
DeviceTensor<T, Dim, true> toDeviceNonTemporary(
        NpuResources* resources,
        int dstDevice,
        T* src,
        aclrtStream stream,
        std::initializer_list<idx_t> sizes) {
    FAISS_ASSERT(resources);

    DeviceScope scope(dstDevice);

    DeviceTensor<T, Dim, true, idx_t, traits::DefaultPtrTraits> srcT(
            src, sizes);

    DeviceTensor<T, Dim, true, idx_t, traits::DefaultPtrTraits> out(
            resources, makeDevAlloc(AllocType::Other, stream), sizes);

    size_t bytes = (size_t)out.numElements() * sizeof(T);
    if (bytes > 0) {
        ACL_VERIFY(aclrtMemcpy(
                out.data(),
                bytes,
                srcT.data(),
                bytes,
                ACL_MEMCPY_HOST_TO_DEVICE));
    }

    return out;
}

/// Copies data to the CPU (host) from a host pointer.
template <typename T, int Dim>
std::vector<T> toHostVector(
        T* src,
        aclrtStream /*stream*/,
        std::initializer_list<idx_t> sizes) {
    Tensor<T, Dim, true> t(src, sizes);
    size_t num = (size_t)t.numElements();
    std::vector<T> out(num);

    if (num == 0) {
        return out;
    }

    std::memcpy(out.data(), src, num * sizeof(T));

    return out;
}

/// Copy device memory `src` into host `dst` (D2H).
template <typename T>
inline void fromDevice(
        const T* src,
        T* dst,
        size_t num,
        aclrtStream /*stream*/) {
    if (src == dst || num == 0) {
        return;
    }

    size_t bytes = num * sizeof(T);
    ACL_VERIFY(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
}

/// Copy host memory `src` into device `dst` (H2D).
template <typename T>
inline void toDevice(const T* src, T* dst, size_t num, aclrtStream /*stream*/) {
    if (src == dst || num == 0) {
        return;
    }

    size_t bytes = num * sizeof(T);
    ACL_VERIFY(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
}

/// Tensor overload (assumes src is host pointer and dst is device pointer).
template <typename T, int Dim>
inline void toDevice(
        const T* src,
        Tensor<T, Dim, true>& dst,
        aclrtStream stream) {
    FAISS_ASSERT(dst.isContiguous());
    toDevice(src, dst.data(), (size_t)dst.numElements(), stream);
}

/// Tensor overload
template <typename T, int Dim>
inline void fromDevice(Tensor<T, Dim, true>& src, T* dst, aclrtStream stream) {
    FAISS_ASSERT(src.isContiguous());
    fromDevice(src.data(), dst, (size_t)src.numElements(), stream);
}

/// Copies a contiguous fp16 buffer into block-split fp16 storage:
/// - blocks are contiguous row-major [blockSize, dim] (in elements)
/// - the destination write starts at global vector id `startId`
///
/// Note: this uses synchronous `aclrtMemcpy` today.
inline void copyFp16ToBlocks(
        std::vector<std::unique_ptr<DeviceVector<Half>>>& rawData16Blocks,
        idx_t blockSize,
        int dim,
        idx_t startId,
        const Half* src,
        size_t srcElems,
        aclrtMemcpyKind kind,
        aclrtStream /*stream*/) {
    FAISS_THROW_IF_NOT_MSG(blockSize > 0, "blockSize must be > 0");
    FAISS_THROW_IF_NOT_MSG(dim > 0, "dim must be > 0");
    if (srcElems == 0) {
        return;
    }
    FAISS_THROW_IF_NOT_MSG(src, "src is null");

    const size_t dimSz = (size_t)dim;
    FAISS_THROW_IF_NOT_MSG(
            srcElems % dimSz == 0, "srcElems must be a multiple of dim");

    size_t copiedElems = 0;
    while (copiedElems < srcElems) {
        const idx_t curId = startId + (idx_t)(copiedElems / dimSz);
        const idx_t block = curId / blockSize;
        const idx_t off = curId % blockSize;

        const idx_t vecsLeftInBlock = blockSize - off;
        const idx_t vecsLeftTotal = (idx_t)((srcElems - copiedElems) / dimSz);
        const idx_t runVecs = std::min(vecsLeftInBlock, vecsLeftTotal);

        FAISS_THROW_IF_NOT_MSG(block >= 0, "negative block index");
        FAISS_THROW_IF_NOT_MSG(
                (size_t)block < rawData16Blocks.size(),
                "block index out of range");
        FAISS_THROW_IF_NOT_MSG(
                rawData16Blocks[(size_t)block], "block pointer is null");

        Half* dstDev =
                rawData16Blocks[(size_t)block]->data() + (size_t)off * dimSz;
        const size_t runElems = (size_t)runVecs * dimSz;
        const size_t runBytes = runElems * sizeof(Half);
        ACL_VERIFY(aclrtMemcpy(
                dstDev, runBytes, src + copiedElems, runBytes, kind));

        copiedElems += runElems;
    }
}

/// Copies a contiguous fp32 buffer into block-split fp32 storage:
/// - blocks are contiguous row-major [blockSize, dim] (in elements)
/// - the destination write starts at global vector id `startId`
///
/// Note: this uses synchronous `aclrtMemcpy` today.
inline void copyFp32ToBlocks(
        std::vector<std::unique_ptr<DeviceVector<float>>>& rawData32Blocks,
        idx_t blockSize,
        int dim,
        idx_t startId,
        const float* src,
        size_t srcElems,
        aclrtMemcpyKind kind,
        aclrtStream /*stream*/) {
    FAISS_THROW_IF_NOT_MSG(blockSize > 0, "blockSize must be > 0");
    FAISS_THROW_IF_NOT_MSG(dim > 0, "dim must be > 0");
    if (srcElems == 0) {
        return;
    }
    FAISS_THROW_IF_NOT_MSG(src, "src is null");

    const size_t dimSz = (size_t)dim;
    FAISS_THROW_IF_NOT_MSG(
            srcElems % dimSz == 0, "srcElems must be a multiple of dim");

    size_t copiedElems = 0;
    while (copiedElems < srcElems) {
        const idx_t curId = startId + (idx_t)(copiedElems / dimSz);
        const idx_t block = curId / blockSize;
        const idx_t off = curId % blockSize;

        const idx_t vecsLeftInBlock = blockSize - off;
        const idx_t vecsLeftTotal = (idx_t)((srcElems - copiedElems) / dimSz);
        const idx_t runVecs = std::min(vecsLeftInBlock, vecsLeftTotal);

        FAISS_THROW_IF_NOT_MSG(block >= 0, "negative block index");
        FAISS_THROW_IF_NOT_MSG(
                (size_t)block < rawData32Blocks.size(),
                "block index out of range");
        FAISS_THROW_IF_NOT_MSG(
                rawData32Blocks[(size_t)block], "block pointer is null");

        float* dstDev =
                rawData32Blocks[(size_t)block]->data() + (size_t)off * dimSz;
        const size_t runElems = (size_t)runVecs * dimSz;
        const size_t runBytes = runElems * sizeof(float);
        ACL_VERIFY(aclrtMemcpy(
                dstDev, runBytes, src + copiedElems, runBytes, kind));

        copiedElems += runElems;
    }
}

} // namespace npu
} // namespace faiss
