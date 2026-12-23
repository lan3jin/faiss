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

#include <faiss/npu/StandardNpuResources.h>
#include <faiss/npu/test/TestUtils.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/DeviceVector.h>
#include <gtest/gtest.h>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

using namespace faiss::npu;

// Global StandardNpuResources instance to ensure ACL stays initialized
static std::unique_ptr<StandardNpuResources> g_testResources;

static void ensureGlobalResources() {
    if (getNumDevices() > 0) {
        if (!g_testResources) {
            g_testResources = std::make_unique<StandardNpuResources>();
        }
        setCurrentDevice(0);
    }
}

TEST(TestNpuDeviceVector, BasicCreation) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);
    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);

    DeviceVector<float> vec(resources.get(), info);
    EXPECT_EQ(vec.size(), 0);
    EXPECT_EQ(vec.capacity(), 0);
    EXPECT_EQ(vec.data(), nullptr);
}

TEST(TestNpuDeviceVector, AppendFromHost) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);
    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);

    DeviceVector<float> vec(resources.get(), info);

    // Append data from host
    std::vector<float> hostData = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    bool reallocated = vec.append(hostData.data(), hostData.size(), stream);

    EXPECT_TRUE(reallocated); // First append should reallocate
    EXPECT_EQ(vec.size(), 5);
    EXPECT_GE(vec.capacity(), 5);
    EXPECT_NE(vec.data(), nullptr);

    // Synchronize to ensure copy completes
    ACL_VERIFY(aclrtSynchronizeStream(stream));
}

TEST(TestNpuDeviceVector, AppendFromDevice) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);
    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);

    DeviceVector<float> vec1(resources.get(), info);
    DeviceVector<float> vec2(resources.get(), info);

    // Append to vec1
    std::vector<float> hostData = {1.0f, 2.0f, 3.0f};
    vec1.append(hostData.data(), hostData.size(), stream);
    ACL_VERIFY(aclrtSynchronizeStream(stream));

    // Append vec1's data to vec2 (device-to-device)
    vec2.append(vec1.data(), vec1.size(), stream);
    ACL_VERIFY(aclrtSynchronizeStream(stream));

    EXPECT_EQ(vec2.size(), 3);
}

TEST(TestNpuDeviceVector, Resize) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);
    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);

    DeviceVector<float> vec(resources.get(), info);

    // Resize to larger size
    bool reallocated = vec.resize(100, stream);
    EXPECT_TRUE(reallocated);
    EXPECT_EQ(vec.size(), 100);
    EXPECT_GE(vec.capacity(), 100);

    // Resize to smaller size (should not reallocate)
    reallocated = vec.resize(50, stream);
    EXPECT_FALSE(reallocated);
    EXPECT_EQ(vec.size(), 50);
    EXPECT_GE(vec.capacity(), 100); // Capacity should not decrease
}

TEST(TestNpuDeviceVector, Reserve) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);
    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);

    DeviceVector<float> vec(resources.get(), info);

    // Reserve capacity
    bool reallocated = vec.reserve(1000, stream);
    EXPECT_TRUE(reallocated);
    EXPECT_EQ(vec.size(), 0);
    EXPECT_GE(vec.capacity(), 1000);

    // Reserve again with smaller size (should not reallocate)
    reallocated = vec.reserve(500, stream);
    EXPECT_FALSE(reallocated);
    EXPECT_GE(vec.capacity(), 1000);
}

TEST(TestNpuDeviceVector, CopyToHost) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);
    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);

    DeviceVector<float> vec(resources.get(), info);

    // Append data
    std::vector<float> hostData = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    vec.append(hostData.data(), hostData.size(), stream);

    // Copy to host (caller must synchronize)
    auto result = vec.copyToHost<float>(stream);
    ACL_VERIFY(aclrtSynchronizeStream(stream));

    EXPECT_EQ(result.size(), 5);
    for (size_t i = 0; i < result.size(); ++i) {
        EXPECT_FLOAT_EQ(result[i], hostData[i]);
    }
}

TEST(TestNpuDeviceVector, SetAll) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);
    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);

    DeviceVector<float> vec(resources.get(), info);

    // Resize and set all to zero
    vec.resize(100, stream);
    vec.setAll(0.0f, stream);
    ACL_VERIFY(aclrtSynchronizeStream(stream));

    auto result = vec.copyToHost<float>(stream);
    ACL_VERIFY(aclrtSynchronizeStream(stream));

    EXPECT_EQ(result.size(), 100);
    for (size_t i = 0; i < result.size(); ++i) {
        EXPECT_FLOAT_EQ(result[i], 0.0f);
    }

    // Set all to a non-zero value
    vec.setAll(42.0f, stream);
    ACL_VERIFY(aclrtSynchronizeStream(stream));

    result = vec.copyToHost<float>(stream);
    ACL_VERIFY(aclrtSynchronizeStream(stream));

    for (size_t i = 0; i < result.size(); ++i) {
        EXPECT_FLOAT_EQ(result[i], 42.0f);
    }

    // 300 floats exceed the 1024-byte stack-buffer limit and exercise the
    // heap-backed non-zero fill path.
    vec.resize(300, stream);
    vec.setAll(7.0f, stream);
    ACL_VERIFY(aclrtSynchronizeStream(stream));
    result = vec.copyToHost<float>(stream);
    ACL_VERIFY(aclrtSynchronizeStream(stream));
    ASSERT_EQ(result.size(), 300);
    EXPECT_FLOAT_EQ(result.front(), 7.0f);
    EXPECT_FLOAT_EQ(result[result.size() / 2], 7.0f);
    EXPECT_FLOAT_EQ(result.back(), 7.0f);
}

TEST(TestNpuDeviceVector, SetAt) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);
    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);

    DeviceVector<float> vec(resources.get(), info);

    vec.resize(10, stream);
    vec.setAll(0.0f, stream);

    // Set specific indices
    vec.setAt(0, 1.0f, stream);
    vec.setAt(5, 2.0f, stream);
    vec.setAt(9, 3.0f, stream);
    ACL_VERIFY(aclrtSynchronizeStream(stream));

    auto result = vec.copyToHost<float>(stream);
    ACL_VERIFY(aclrtSynchronizeStream(stream));

    EXPECT_FLOAT_EQ(result[0], 1.0f);
    EXPECT_FLOAT_EQ(result[5], 2.0f);
    EXPECT_FLOAT_EQ(result[9], 3.0f);
    for (size_t i = 1; i < 5; ++i) {
        EXPECT_FLOAT_EQ(result[i], 0.0f);
    }
    for (size_t i = 6; i < 9; ++i) {
        EXPECT_FLOAT_EQ(result[i], 0.0f);
    }
}

TEST(TestNpuDeviceVector, GetAt) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);
    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);

    DeviceVector<float> vec(resources.get(), info);

    std::vector<float> hostData = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    vec.append(hostData.data(), hostData.size(), stream);
    ACL_VERIFY(aclrtSynchronizeStream(stream));

    // GetAt synchronizes internally
    EXPECT_FLOAT_EQ(vec.getAt(0, stream), 1.0f);
    EXPECT_FLOAT_EQ(vec.getAt(2, stream), 3.0f);
    EXPECT_FLOAT_EQ(vec.getAt(4, stream), 5.0f);
}

TEST(TestNpuDeviceVector, Reclaim) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);
    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);

    DeviceVector<float> vec(resources.get(), info);

    // Reserve large capacity
    vec.reserve(1000, stream);
    EXPECT_GE(vec.capacity(), 1000);

    // Resize to small size
    vec.resize(100, stream);
    EXPECT_EQ(vec.size(), 100);

    // Reclaim memory (exact)
    size_t reclaimed = vec.reclaim(true, stream);
    EXPECT_GT(reclaimed, 0);
    EXPECT_EQ(vec.capacity(), 100); // Should be exactly the size

    // Resize again and reclaim (non-exact)
    vec.resize(50, stream);
    reclaimed = vec.reclaim(false, stream);
    // May or may not reclaim depending on threshold
}

TEST(TestNpuDeviceVector, Clear) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);
    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);

    DeviceVector<float> vec(resources.get(), info);

    vec.resize(100, stream);
    EXPECT_EQ(vec.size(), 100);
    EXPECT_GE(vec.capacity(), 100);

    vec.clear();
    EXPECT_EQ(vec.size(), 0);
    EXPECT_EQ(vec.capacity(), 0);
    EXPECT_EQ(vec.data(), nullptr);
}

TEST(TestNpuDeviceVector, AppendReserveExact) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);
    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);

    DeviceVector<float> vec(resources.get(), info);

    std::vector<float> hostData = {1.0f, 2.0f, 3.0f};

    // Append with reserveExact = true
    bool reallocated =
            vec.append(hostData.data(), hostData.size(), stream, true);
    EXPECT_TRUE(reallocated);
    EXPECT_EQ(vec.size(), 3);
    EXPECT_EQ(vec.capacity(), 3); // Should be exactly the size needed
}

TEST(TestNpuDeviceVector, GrowthStrategy) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);
    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);

    DeviceVector<float> vec(resources.get(), info);

    // Small allocations should use power-of-2 growth
    vec.resize(100, stream);
    size_t cap1 = vec.capacity();

    vec.resize(200, stream);
    size_t cap2 = vec.capacity();

    // Capacity should grow but not necessarily double
    EXPECT_GE(cap2, 200);
}

TEST(TestNpuDeviceVector, CoversEmptyExternalByteAndConservativeReclaimPaths) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    constexpr int device = 0;
    resources->initializeForDevice(device);
    aclrtStream stream = resources->getDefaultStream(device);
    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);

    DeviceVector<float> empty(resources.get(), info);
    EXPECT_FALSE(empty.append(nullptr, 0, stream));
    EXPECT_TRUE(empty.copyToHost<float>(stream).empty());
    // setAll on an empty vector takes the num == 0 fast path.
    EXPECT_NO_THROW(empty.setAll(0.0f, stream));

    std::array<float, 3> externalData = {1.0f, 2.0f, 3.0f};
    DeviceVector<float> external(
            resources.get(), info, externalData.data(), externalData.size());
    EXPECT_EQ(external.size(), externalData.size());
    EXPECT_EQ(external.data(), externalData.data());
    external.clear();
    EXPECT_EQ(external.size(), 0U);
    EXPECT_EQ(external.data(), nullptr);

    DeviceVector<uint8_t> bytes(resources.get(), info);
    EXPECT_TRUE(bytes.reserveUninitialized(16, stream));
    EXPECT_FALSE(bytes.reserveUninitialized(16, stream));
    EXPECT_FALSE(bytes.reserve(16, stream));
    bytes.resize(16, stream);
    bytes.setAll(static_cast<uint8_t>(0), stream);
    bytes.setAll(static_cast<uint8_t>(0xab), stream);
    ACL_VERIFY(aclrtSynchronizeStream(stream));
    const auto byteValues = bytes.copyToHost<uint8_t>(stream);
    ASSERT_EQ(byteValues.size(), 16U);
    for (uint8_t value : byteValues) {
        EXPECT_EQ(value, static_cast<uint8_t>(0xab));
    }

    // int8_t is a separate DeviceVector instantiation from uint8_t, so both
    // the zero and the non-zero single-byte fill paths must stay compiled and
    // executed for it as well.
    DeviceVector<int8_t> signedBytes(resources.get(), info);
    signedBytes.resize(64, stream);
    signedBytes.setAll(static_cast<int8_t>(0), stream);
    signedBytes.setAll(static_cast<int8_t>(-42), stream);
    ACL_VERIFY(aclrtSynchronizeStream(stream));
    const auto signedValues = signedBytes.copyToHost<int8_t>(stream);
    ASSERT_EQ(signedValues.size(), 64U);
    for (int8_t value : signedValues) {
        EXPECT_EQ(value, static_cast<int8_t>(-42));
    }

    DeviceVector<float> conservative(resources.get(), info);
    conservative.reserve(100, stream);
    conservative.resize(100, stream);
    EXPECT_EQ(conservative.reclaim(false, stream), 0U);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    faiss::npu::setTestSeed(100);
    return RUN_ALL_TESTS();
}
