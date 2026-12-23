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

/**
 * Tests for host-side float32 <-> fp16 conversion utilities.
 */

#include <faiss/Index.h> // idx_t
#include <faiss/npu/StandardNpuResources.h>
#include <faiss/npu/test/TestUtils.h>
#include <faiss/npu/utils/CopyUtils.h>
#include <faiss/npu/utils/DataCast.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/Float16.h>

#include <gtest/gtest.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace faiss::npu;

static bool halfEqual(const Half& a, const Half& b) {
    if (sizeof(Half) == sizeof(uint16_t)) {
        uint16_t ua = 0, ub = 0;
        std::memcpy(&ua, &a, sizeof(uint16_t));
        std::memcpy(&ub, &b, sizeof(uint16_t));
        return ua == ub;
    }
    // Fallback: compare via float conversion
    return aclFloat16ToFloat(a) == aclFloat16ToFloat(b);
}

// n exceeds Float16.cpp's kOmpThresholdElems (1 << 16 == 65536) and is not a
// multiple of any vector width, so both the OpenMP-parallel body and its
// scalar tail are compared element-by-element against the scalar reference.
TEST(TestNpuFloat16, FloatToHalfArrayMatchesScalar) {
    const size_t n = 65539;
    std::vector<float> src(n);
    for (size_t i = 0; i < n; ++i) {
        // deterministic values spanning a reasonable range
        src[i] = (float)((int)(i % 997) - 500) * 0.01f;
    }

    std::vector<Half> ref(n);
    for (size_t i = 0; i < n; ++i) {
        ref[i] = aclFloatToFloat16(src[i]);
    }

    std::vector<Half> out(n);
    floatToHalfArray(out.data(), src.data(), n);

    for (size_t i = 0; i < n; ++i) {
        ASSERT_TRUE(halfEqual(out[i], ref[i])) << "i=" << i;
    }
}

// Same element count rationale as FloatToHalfArrayMatchesScalar: above the
// OpenMP threshold, with every element verified.
TEST(TestNpuFloat16, HalfToFloatArrayMatchesScalar) {
    const size_t n = 65539;
    std::vector<float> srcF(n);
    for (size_t i = 0; i < n; ++i) {
        srcF[i] = (float)((int)(i % 997) - 500) * 0.01f;
    }

    std::vector<Half> srcH(n);
    for (size_t i = 0; i < n; ++i) {
        srcH[i] = aclFloatToFloat16(srcF[i]);
    }

    std::vector<float> ref(n);
    for (size_t i = 0; i < n; ++i) {
        ref[i] = aclFloat16ToFloat(srcH[i]);
    }

    std::vector<float> out(n);
    halfToFloatArray(out.data(), srcH.data(), n);

    for (size_t i = 0; i < n; ++i) {
        ASSERT_EQ(out[i], ref[i]) << "i=" << i;
    }
}

TEST(TestNpuFloat16, ZeroLengthNoCrash) {
    floatToHalfArray(nullptr, nullptr, 0);
    halfToFloatArray(nullptr, nullptr, 0);
}

TEST(TestNpuFloat16, DataCastRejectsUnsupportedHostLocations) {
    DataCastParams params{};
    params.srcPtr = reinterpret_cast<void*>(0x1);
    params.dstPtr = reinterpret_cast<void*>(0x2);
    params.srcType = ACL_FLOAT;
    params.dstType = ACL_FLOAT16;
    params.length = 1;

    // Host-to-host and device-to-host conversions are deliberately not part
    // of DataCast's device-to-device contract and must fail before ACL calls.
    params.isSrcHost = true;
    params.isDstHost = true;
    EXPECT_EQ(DataCast::cast(nullptr, params), ACL_ERROR_INVALID_PARAM);

    params.isSrcHost = false;
    params.isDstHost = true;
    EXPECT_EQ(DataCast::cast(nullptr, params), ACL_ERROR_INVALID_PARAM);

    // An unsupported source type is rejected before attempting a device
    // allocation, so this negative contract remains runnable without an NPU.
    params.isSrcHost = true;
    params.isDstHost = false;
    params.srcType = static_cast<aclDataType>(-1);
    EXPECT_EQ(DataCast::cast(nullptr, params), ACL_ERROR_INVALID_PARAM);
}

// Test CPU vs NPU conversion results match
TEST(TestNpuFloat16, CpuNpuConversionMatch) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    aclrtStream stream = resources->getDefaultStream(device);

    // Test different data sizes
    std::vector<size_t> testSizes = {100, 1000, 10000, 100000, 1000000};

    for (size_t n : testSizes) {
        // Generate test data
        std::vector<float> src(n);
        for (size_t i = 0; i < n; ++i) {
            // Use deterministic values spanning a reasonable range
            src[i] = (float)((int)(i % 997) - 500) * 0.01f;
        }

        // CPU conversion: float32 -> fp16
        std::vector<Half> cpuHalf(n);
        floatToHalfArray(cpuHalf.data(), src.data(), n);

        // NPU conversion: float32 -> fp16 (device)
        // Copy src to device
        auto srcDev = toDeviceTemporary<float, 1>(
                resources.get(), device, src.data(), stream, {(faiss::idx_t)n});
        // Allocate device output
        DeviceTensor<Half, 1> dstDev(
                resources.get(),
                makeTempAlloc(AllocType::Other, stream),
                {(faiss::idx_t)n});

        // Convert on device
        floatToHalfArray(
                dstDev.data(), srcDev.data(), n, resources.get(), stream);

        // Sync stream
        ACL_VERIFY(aclrtSynchronizeStream(stream));

        // Copy result back to host
        std::vector<Half> npuHalf(n);
        fromDevice(dstDev.data(), npuHalf.data(), n, stream);

        // Compare results
        for (size_t i = 0; i < n; ++i) {
            ASSERT_TRUE(halfEqual(cpuHalf[i], npuHalf[i]))
                    << "float32->fp16 mismatch at index " << i << " (n=" << n
                    << ")";
        }

        // CPU conversion: fp16 -> float32
        std::vector<float> cpuFloat(n);
        halfToFloatArray(cpuFloat.data(), cpuHalf.data(), n);

        // NPU conversion: fp16 -> float32 (device)
        // Allocate device output
        DeviceTensor<float, 1> dstFloatDev(
                resources.get(),
                makeTempAlloc(AllocType::Other, stream),
                {(faiss::idx_t)n});

        // Convert on device
        halfToFloatArray(
                dstFloatDev.data(), dstDev.data(), n, resources.get(), stream);

        // Sync stream
        ACL_VERIFY(aclrtSynchronizeStream(stream));

        // Copy result back to host
        std::vector<float> npuFloat(n);
        fromDevice(dstFloatDev.data(), npuFloat.data(), n, stream);

        // Compare results (allow small floating point differences)
        constexpr float kEps = 1e-5f;
        for (size_t i = 0; i < n; ++i) {
            EXPECT_NEAR(cpuFloat[i], npuFloat[i], kEps)
                    << "fp16->float32 mismatch at index " << i << " (n=" << n
                    << ")";
        }
    }
}

// Performance comparison between CPU and NPU conversion
TEST(TestNpuFloat16, CpuNpuPerformanceComparison) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    aclrtStream stream = resources->getDefaultStream(device);

    // Test different data sizes
    std::vector<size_t> testSizes = {1000, 10000, 100000, 1000000, 10000000};

    printf("\n=== Float16 Conversion Performance Comparison ===\n");
    printf("%-12s %-15s %-15s %-10s\n",
           "Size",
           "CPU (ms)",
           "NPU (ms)",
           "Speedup");
    printf("------------------------------------------------------------\n");

    for (size_t n : testSizes) {
        // Generate test data
        std::vector<float> src(n);
        for (size_t i = 0; i < n; ++i) {
            src[i] = (float)((int)(i % 997) - 500) * 0.01f;
        }

        // CPU conversion: float32 -> fp16
        std::vector<Half> cpuHalf(n);
        auto cpuStart = std::chrono::high_resolution_clock::now();
        floatToHalfArray(cpuHalf.data(), src.data(), n);
        auto cpuEnd = std::chrono::high_resolution_clock::now();
        auto cpuTime = std::chrono::duration_cast<std::chrono::microseconds>(
                               cpuEnd - cpuStart)
                               .count() /
                1000.0;

        // NPU conversion: float32 -> fp16
        auto srcDev = toDeviceTemporary<float, 1>(
                resources.get(), device, src.data(), stream, {(faiss::idx_t)n});
        DeviceTensor<Half, 1> dstDev(
                resources.get(),
                makeTempAlloc(AllocType::Other, stream),
                {(faiss::idx_t)n});

        auto npuStart = std::chrono::high_resolution_clock::now();
        floatToHalfArray(
                dstDev.data(), srcDev.data(), n, resources.get(), stream);
        ACL_VERIFY(aclrtSynchronizeStream(stream));
        auto npuEnd = std::chrono::high_resolution_clock::now();
        auto npuTime = std::chrono::duration_cast<std::chrono::microseconds>(
                               npuEnd - npuStart)
                               .count() /
                1000.0;

        double speedup = cpuTime / npuTime;
        printf("%-12zu %-15.3f %-15.3f %.2fx\n", n, cpuTime, npuTime, speedup);
    }

    printf("\n");

    // Test fp16 -> float32 conversion
    printf("\n=== Float16->Float32 Conversion Performance Comparison ===\n");
    printf("%-12s %-15s %-15s %-10s\n",
           "Size",
           "CPU (ms)",
           "NPU (ms)",
           "Speedup");
    printf("------------------------------------------------------------\n");

    for (size_t n : testSizes) {
        // Generate test data (fp16)
        std::vector<Half> srcHalf(n);
        for (size_t i = 0; i < n; ++i) {
            float val = (float)((int)(i % 997) - 500) * 0.01f;
            srcHalf[i] = aclFloatToFloat16(val);
        }

        // CPU conversion: fp16 -> float32
        std::vector<float> cpuFloat(n);
        auto cpuStart = std::chrono::high_resolution_clock::now();
        halfToFloatArray(cpuFloat.data(), srcHalf.data(), n);
        auto cpuEnd = std::chrono::high_resolution_clock::now();
        auto cpuTime = std::chrono::duration_cast<std::chrono::microseconds>(
                               cpuEnd - cpuStart)
                               .count() /
                1000.0;

        // NPU conversion: fp16 -> float32
        auto srcHalfDev = toDeviceTemporary<Half, 1>(
                resources.get(),
                device,
                srcHalf.data(),
                stream,
                {(faiss::idx_t)n});
        DeviceTensor<float, 1> dstFloatDev(
                resources.get(),
                makeTempAlloc(AllocType::Other, stream),
                {(faiss::idx_t)n});

        auto npuStart = std::chrono::high_resolution_clock::now();
        halfToFloatArray(
                dstFloatDev.data(),
                srcHalfDev.data(),
                n,
                resources.get(),
                stream);
        ACL_VERIFY(aclrtSynchronizeStream(stream));
        auto npuEnd = std::chrono::high_resolution_clock::now();
        auto npuTime = std::chrono::duration_cast<std::chrono::microseconds>(
                               npuEnd - npuStart)
                               .count() /
                1000.0;

        double speedup = cpuTime / npuTime;
        printf("%-12zu %-15.3f %-15.3f %.2fx\n", n, cpuTime, npuTime, speedup);
    }

    printf("\n");
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
