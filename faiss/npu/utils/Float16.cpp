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

#include <faiss/npu/utils/Float16.h>

#include <faiss/impl/FaissAssert.h>
#include <faiss/npu/NpuResources.h>
#include <faiss/npu/utils/DeviceUtils.h>

#include <aclnnop/aclnn_cast.h>

#include <cstdint>
#include <cstring>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__F16C__) || defined(__AVX__) || defined(__AVX2__) || \
        defined(__SSE2__)
#include <immintrin.h>
#endif

namespace faiss {
namespace npu {

namespace {
// Only parallelize above this many elements to avoid thread overhead.
constexpr size_t kOmpThresholdElems = 1 << 16; // 65536

inline void floatToHalfArrayScalar(Half* dst, const float* src, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = aclFloatToFloat16(src[i]);
    }
}

inline void halfToFloatArrayScalar(float* dst, const Half* src, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = aclFloat16ToFloat(src[i]);
    }
}

// Helper function to create a 1D ACL tensor
aclTensor* create1DTensor(
        const void* data,
        aclDataType dtype,
        int64_t numElements) {
    std::vector<int64_t> shape = {numElements};
    std::vector<int64_t> strides = {1};
    return aclCreateTensor(
            shape.data(),
            shape.size(),
            dtype,
            strides.data(),
            0,
            ACL_FORMAT_ND,
            shape.data(),
            shape.size(),
            const_cast<void*>(data));
}

// Helper function to perform cast on device
void castOnDevice(
        NpuResources* resources,
        aclrtStream stream,
        const void* srcDevice,
        aclDataType srcType,
        void* dstDevice,
        aclDataType dstType,
        size_t numElements) {
    FAISS_ASSERT(resources);
    FAISS_ASSERT(srcDevice);
    FAISS_ASSERT(dstDevice);
    FAISS_ASSERT(numElements > 0);

    // Create input tensor
    aclTensor* srcTensor = create1DTensor(srcDevice, srcType, numElements);
    FAISS_ASSERT(srcTensor);

    // Create output tensor
    aclTensor* dstTensor = create1DTensor(dstDevice, dstType, numElements);
    FAISS_ASSERT(dstTensor);

    // Get workspace size
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret = aclnnCastGetWorkspaceSize(
            srcTensor, dstType, dstTensor, &workspaceSize, &executor);
    // Note: aclnnStatus return codes are compatible with ACL_SUCCESS (0)
    FAISS_ASSERT_FMT(
            ret == 0,
            "aclnnCastGetWorkspaceSize failed with status %d",
            (int)ret);

    // Allocate workspace if needed (RAII 自动管理)
    NpuMemoryReservation workspaceReservation;
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        AllocRequest req(
                makeTempAlloc(AllocType::Other, stream), workspaceSize);
        workspaceReservation = resources->allocMemoryHandle(req);
        workspace = workspaceReservation.get();
        FAISS_ASSERT(workspace);
    }

    // Execute cast
    ret = aclnnCast(workspace, workspaceSize, executor, stream);
    FAISS_ASSERT_FMT(ret == 0, "aclnnCast failed with status %d", (int)ret);

    // Cleanup
    aclDestroyTensor(srcTensor);
    aclDestroyTensor(dstTensor);
    // workspaceReservation 析构时自动归还内存
}

} // namespace

// CPU conversion implementation (internal)
void floatToHalfArrayCpu(Half* dst, const float* src, size_t n) {
    FAISS_ASSERT(dst || n == 0);
    FAISS_ASSERT(src || n == 0);

    if (n == 0) {
        return;
    }

    // We only assume fp16 is 2 bytes; if ACL changes this, fall back to scalar.
    if (sizeof(Half) != sizeof(uint16_t)) {
        floatToHalfArrayScalar(dst, src, n);
        return;
    }

#if defined(_OPENMP)
    // OpenMP parallel conversion for large buffers.
    if (n >= kOmpThresholdElems) {
#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            const int nt = omp_get_num_threads();
            size_t begin = (n * (size_t)tid) / (size_t)nt;
            size_t end = (n * (size_t)(tid + 1)) / (size_t)nt;

#if defined(__F16C__) && (defined(__AVX__) || defined(__AVX2__))
            size_t i = begin;
            size_t vecEnd = begin + ((end - begin) / 8) * 8;
            for (; i < vecEnd; i += 8) {
                __m256 v = _mm256_loadu_ps(src + i);
                __m128i h = _mm256_cvtps_ph(v, 0);
                std::memcpy((uint16_t*)dst + i, &h, 8 * sizeof(uint16_t));
            }
            for (; i < end; ++i) {
                dst[i] = aclFloatToFloat16(src[i]);
            }
#elif defined(__F16C__) && defined(__SSE2__)
            size_t i = begin;
            size_t vecEnd = begin + ((end - begin) / 4) * 4;
            for (; i < vecEnd; i += 4) {
                __m128 v = _mm_loadu_ps(src + i);
                __m128i h = _mm_cvtps_ph(v, 0);
                std::memcpy((uint16_t*)dst + i, &h, 4 * sizeof(uint16_t));
            }
            for (; i < end; ++i) {
                dst[i] = aclFloatToFloat16(src[i]);
            }
#else
            for (size_t i = begin; i < end; ++i) {
                dst[i] = aclFloatToFloat16(src[i]);
            }
#endif
        }
        return;
    }
#endif // _OPENMP

    // Single-threaded path (still benefits from SIMD when available).
#if defined(__F16C__) && (defined(__AVX__) || defined(__AVX2__))
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(src + i);
        __m128i h = _mm256_cvtps_ph(v, 0);
        std::memcpy((uint16_t*)dst + i, &h, 8 * sizeof(uint16_t));
    }
    for (; i < n; ++i) {
        dst[i] = aclFloatToFloat16(src[i]);
    }
    return;
#elif defined(__F16C__) && defined(__SSE2__)
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m128 v = _mm_loadu_ps(src + i);
        __m128i h = _mm_cvtps_ph(v, 0);
        std::memcpy((uint16_t*)dst + i, &h, 4 * sizeof(uint16_t));
    }
    for (; i < n; ++i) {
        dst[i] = aclFloatToFloat16(src[i]);
    }
    return;
#else
    floatToHalfArrayScalar(dst, src, n);
    return;
#endif
}

// CPU conversion implementation (internal)
void halfToFloatArrayCpu(float* dst, const Half* src, size_t n) {
    FAISS_ASSERT(dst || n == 0);
    FAISS_ASSERT(src || n == 0);

    if (n == 0) {
        return;
    }

    if (sizeof(Half) != sizeof(uint16_t)) {
        halfToFloatArrayScalar(dst, src, n);
        return;
    }

#if defined(_OPENMP)
    if (n >= kOmpThresholdElems) {
#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            const int nt = omp_get_num_threads();
            size_t begin = (n * (size_t)tid) / (size_t)nt;
            size_t end = (n * (size_t)(tid + 1)) / (size_t)nt;

#if defined(__F16C__) && (defined(__AVX__) || defined(__AVX2__))
            size_t i = begin;
            size_t vecEnd = begin + ((end - begin) / 8) * 8;
            for (; i < vecEnd; i += 8) {
                __m128i h;
                std::memcpy(&h, (const uint16_t*)src + i, 8 * sizeof(uint16_t));
                __m256 v = _mm256_cvtph_ps(h);
                _mm256_storeu_ps(dst + i, v);
            }
            for (; i < end; ++i) {
                dst[i] = aclFloat16ToFloat(src[i]);
            }
#elif defined(__F16C__) && defined(__SSE2__)
            size_t i = begin;
            size_t vecEnd = begin + ((end - begin) / 4) * 4;
            for (; i < vecEnd; i += 4) {
                __m128i h;
                std::memcpy(&h, (const uint16_t*)src + i, 4 * sizeof(uint16_t));
                __m128 v = _mm_cvtph_ps(h);
                _mm_storeu_ps(dst + i, v);
            }
            for (; i < end; ++i) {
                dst[i] = aclFloat16ToFloat(src[i]);
            }
#else
            for (size_t i = begin; i < end; ++i) {
                dst[i] = aclFloat16ToFloat(src[i]);
            }
#endif
        }
        return;
    }
#endif // _OPENMP

#if defined(__F16C__) && (defined(__AVX__) || defined(__AVX2__))
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i h;
        std::memcpy(&h, (const uint16_t*)src + i, 8 * sizeof(uint16_t));
        __m256 v = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dst + i, v);
    }
    for (; i < n; ++i) {
        dst[i] = aclFloat16ToFloat(src[i]);
    }
    return;
#elif defined(__F16C__) && defined(__SSE2__)
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m128i h;
        std::memcpy(&h, (const uint16_t*)src + i, 4 * sizeof(uint16_t));
        __m128 v = _mm_cvtph_ps(h);
        _mm_storeu_ps(dst + i, v);
    }
    for (; i < n; ++i) {
        dst[i] = aclFloat16ToFloat(src[i]);
    }
    return;
#else
    halfToFloatArrayScalar(dst, src, n);
    return;
#endif
}

// NPU conversion implementation (internal)
void floatToHalfArrayNpuImpl(
        NpuResources* resources,
        aclrtStream stream,
        const float* srcDevice,
        Half* dstDevice,
        size_t n) {
    FAISS_ASSERT(resources);
    FAISS_ASSERT(srcDevice);
    FAISS_ASSERT(dstDevice);
    FAISS_ASSERT(n > 0);

    if (n == 0) {
        return;
    }

    int device = getCurrentDevice();
    DeviceScope scope(device);

    // Perform cast on device (both input and output are on device)
    castOnDevice(
            resources, stream, srcDevice, ACL_FLOAT, dstDevice, ACL_FLOAT16, n);
}

// NPU conversion implementation (internal)
void halfToFloatArrayNpuImpl(
        NpuResources* resources,
        aclrtStream stream,
        const Half* srcDevice,
        float* dstDevice,
        size_t n) {
    FAISS_ASSERT(resources);
    FAISS_ASSERT(srcDevice);
    FAISS_ASSERT(dstDevice);
    FAISS_ASSERT(n > 0);

    if (n == 0) {
        return;
    }

    int device = getCurrentDevice();
    DeviceScope scope(device);

    // Perform cast on device (both input and output are on device)
    castOnDevice(
            resources, stream, srcDevice, ACL_FLOAT16, dstDevice, ACL_FLOAT, n);
}

// Unified public interface
void floatToHalfArray(
        Half* dst,
        const float* src,
        size_t n,
        NpuResources* resources,
        aclrtStream stream) {
    FAISS_ASSERT(dst || n == 0);
    FAISS_ASSERT(src || n == 0);

    if (n == 0) {
        return;
    }

    // Use NPU if resources is provided, otherwise use CPU
    if (resources != nullptr) {
        FAISS_ASSERT(stream != nullptr);
        floatToHalfArrayNpuImpl(resources, stream, src, dst, n);
    } else {
        floatToHalfArrayCpu(dst, src, n);
    }
}

// Unified public interface
void halfToFloatArray(
        float* dst,
        const Half* src,
        size_t n,
        NpuResources* resources,
        aclrtStream stream) {
    FAISS_ASSERT(dst || n == 0);
    FAISS_ASSERT(src || n == 0);

    if (n == 0) {
        return;
    }

    // Use NPU if resources is provided, otherwise use CPU
    if (resources != nullptr) {
        FAISS_ASSERT(stream != nullptr);
        halfToFloatArrayNpuImpl(resources, stream, src, dst, n);
    } else {
        halfToFloatArrayCpu(dst, src, n);
    }
}

} // namespace npu
} // namespace faiss
