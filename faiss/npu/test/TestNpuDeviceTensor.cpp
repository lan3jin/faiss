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
#include <faiss/npu/utils/DeviceTensor.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <gtest/gtest.h>
#include <cstdint>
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

template <typename T, int Dim, bool InnerContig>
static void expectHostTensorView(
        std::initializer_list<faiss::idx_t> sizes,
        size_t elements) {
    T data[8]{};
    std::unique_ptr<DeviceTensorBase> base =
            std::make_unique<DeviceTensor<T, Dim, InnerContig>>(data, sizes);
    EXPECT_EQ(base->getVoidData(), static_cast<void*>(data));
    EXPECT_EQ(base->getSizeInBytes(), elements * sizeof(T));
}

TEST(TestNpuDeviceTensor, HostViewsExposePointerAndByteSizeForSupportedTypes) {
    // Host-backed views exercise the explicitly instantiated DeviceTensor
    // types without allocating device memory, so this contract test also runs
    // in a CANN environment with no available NPU.
    expectHostTensorView<int8_t, 2, true>({2, 2}, 4);
    expectHostTensorView<uint8_t, 1, true>({4}, 4);
    expectHostTensorView<uint8_t, 2, true>({2, 2}, 4);
    expectHostTensorView<int, 1, true>({4}, 4);
    expectHostTensorView<uint32_t, 1, true>({4}, 4);
    expectHostTensorView<uint32_t, 2, true>({2, 2}, 4);
    expectHostTensorView<faiss::idx_t, 1, true>({4}, 4);

    expectHostTensorView<uint16_t, 1, false>({8}, 8);
    expectHostTensorView<uint16_t, 1, true>({8}, 8);
    expectHostTensorView<uint16_t, 2, true>({2, 4}, 8);
    expectHostTensorView<uint16_t, 3, true>({2, 2, 2}, 8);

    expectHostTensorView<float, 1, false>({8}, 8);
    expectHostTensorView<float, 1, true>({8}, 8);
    expectHostTensorView<float, 2, false>({2, 4}, 8);
    expectHostTensorView<float, 2, true>({2, 4}, 8);
    expectHostTensorView<float, 3, false>({2, 2, 2}, 8);
    expectHostTensorView<float, 3, true>({2, 2, 2}, 8);
}

TEST(TestNpuDeviceTensor, BasicCreation) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);
    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);

    // Create a 1D tensor
    DeviceTensor<float, 1> tensor(resources.get(), info, {100});
    EXPECT_NE(tensor.data(), nullptr);
    EXPECT_EQ(tensor.getSize(0), 100);
}

TEST(TestNpuDeviceTensor, MultiDimensional) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);
    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);

    // Create a 2D tensor
    DeviceTensor<float, 2> tensor(resources.get(), info, {10, 20});
    EXPECT_NE(tensor.data(), nullptr);
    EXPECT_EQ(tensor.getSize(0), 10);
    EXPECT_EQ(tensor.getSize(1), 20);
    EXPECT_EQ(tensor.numElements(), 200);
}

TEST(TestNpuDeviceTensor, ZeroOperation) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);
    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);

    DeviceTensor<float, 1> tensor(resources.get(), info, {100});

    // Zero out the tensor
    tensor.zero(stream);

    // Synchronize to ensure operation completes
    ACL_VERIFY(aclrtSynchronizeStream(stream));

    // Copy to host and verify all zeros
    // Note: Tensor's copyToHost() uses memcpy which won't work for device
    // memory For DeviceTensor, we need to manually copy using ACL
    std::vector<float> hostData(100);
    ACL_VERIFY(aclrtMemcpy(
            hostData.data(),
            100 * sizeof(float),
            tensor.data(),
            100 * sizeof(float),
            ACL_MEMCPY_DEVICE_TO_HOST));

    EXPECT_EQ(hostData.size(), 100);
    for (size_t i = 0; i < hostData.size(); ++i) {
        EXPECT_FLOAT_EQ(hostData[i], 0.0f);
    }
}

TEST(TestNpuDeviceTensor, FillAndCopySupportSyncAsyncAndEmptyViews) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    // Empty views must be harmless for operations whose implementation has a
    // data/element-count fast path.
    DeviceTensor<float, 1> empty;
    EXPECT_NO_THROW(empty.zero(nullptr));
    EXPECT_NO_THROW(empty.fill(1.0f, nullptr));
    EXPECT_NO_THROW(empty.copyFrom(empty, nullptr));

    StandardNpuResources res;
    auto resources = res.getResources();
    constexpr int device = 0;
    resources->initializeForDevice(device);
    aclrtStream stream = resources->getDefaultStream(device);

    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);
    DeviceTensor<float, 1> source(resources.get(), info, {8});
    DeviceTensor<float, 1> destination(resources.get(), info, {8});
    source.fill(3.5f, stream);
    destination.zero(stream);

    // Exercise both explicit copy modes. The second copy follows an async
    // stream submission and is synchronized before inspecting the result.
    destination.copyFrom(source, stream, false);
    source.copyTo(destination, stream, true);
    ACL_VERIFY(aclrtSynchronizeStream(stream));

    std::vector<float> result(8, 0.0f);
    ACL_VERIFY(aclrtMemcpy(
            result.data(),
            result.size() * sizeof(float),
            destination.data(),
            result.size() * sizeof(float),
            ACL_MEMCPY_DEVICE_TO_HOST));
    for (float value : result) {
        EXPECT_FLOAT_EQ(value, 3.5f);
    }
}

TEST(TestNpuDeviceTensor, DefaultConstructor) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    // Test default constructor
    DeviceTensor<float, 1> tensor;
    EXPECT_EQ(tensor.data(), nullptr);
    EXPECT_EQ(tensor.getSize(0), 0);
}

TEST(TestNpuDeviceTensor, MoveConstructor) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);
    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);

    DeviceTensor<float, 1> tensor1(resources.get(), info, {100});
    void* data1 = tensor1.data();

    // Move constructor
    DeviceTensor<float, 1> tensor2(std::move(tensor1));
    EXPECT_EQ(tensor2.data(), data1);
    EXPECT_EQ(tensor2.getSize(0), 100);
    EXPECT_EQ(tensor1.data(), nullptr); // Moved from
}

TEST(TestNpuDeviceTensor, MoveAssignment) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);
    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);

    DeviceTensor<float, 1> tensor1(resources.get(), info, {100});
    void* data1 = tensor1.data();

    DeviceTensor<float, 1> tensor2;
    tensor2 = std::move(tensor1);

    EXPECT_EQ(tensor2.data(), data1);
    EXPECT_EQ(tensor2.getSize(0), 100);
    EXPECT_EQ(tensor1.data(), nullptr); // Moved from
}

TEST(TestNpuDeviceTensor, ConstructorWithSizesArray) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);
    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);

    faiss::idx_t sizes[2] = {10, 20};
    DeviceTensor<float, 2> tensor(resources.get(), info, sizes);
    EXPECT_NE(tensor.data(), nullptr);
    EXPECT_EQ(tensor.getSize(0), 10);
    EXPECT_EQ(tensor.getSize(1), 20);
}

TEST(TestNpuDeviceTensor, ConstructorWithDataPointer) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);
    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);

    // Create a tensor that owns memory
    DeviceTensor<float, 1> tensor1(resources.get(), info, {100});
    void* dataPtr = tensor1.data();

    // Create a tensor that references the same memory (doesn't own it)
    DeviceTensor<float, 1> tensor2((float*)dataPtr, {100});
    EXPECT_EQ(tensor2.data(), dataPtr);
    EXPECT_EQ(tensor2.getSize(0), 100);
}

TEST(TestNpuDeviceTensor, ConstructorWithDataAndStrides) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);
    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);

    DeviceTensor<float, 2> tensor1(resources.get(), info, {10, 20});
    void* dataPtr = tensor1.data();

    faiss::idx_t sizes[2] = {10, 20};
    faiss::idx_t strides[2] = {20, 1}; // Row-major
    DeviceTensor<float, 2> tensor2((float*)dataPtr, sizes, strides);
    EXPECT_EQ(tensor2.data(), dataPtr);
    EXPECT_EQ(tensor2.getSize(0), 10);
    EXPECT_EQ(tensor2.getSize(1), 20);
    EXPECT_EQ(tensor2.getStride(0), 20);
    EXPECT_EQ(tensor2.getStride(1), 1);
}

TEST(TestNpuDeviceTensor, CopyFromTensor) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);
    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);

    // Create source tensor on host with data
    std::vector<float> sourceData(10);
    for (int i = 0; i < 10; ++i) {
        sourceData[i] = (float)i;
    }

    Tensor<float, 1> sourceTensor(sourceData.data(), {10});

    // Create device tensor from source
    DeviceTensor<float, 1> deviceTensor(resources.get(), info, sourceTensor);
    EXPECT_NE(deviceTensor.data(), nullptr);
    EXPECT_EQ(deviceTensor.getSize(0), 10);

    // Synchronize and verify data
    ACL_VERIFY(aclrtSynchronizeStream(stream));

    // Manually copy from device to host
    std::vector<float> result(10);
    ACL_VERIFY(aclrtMemcpy(
            result.data(),
            10 * sizeof(float),
            deviceTensor.data(),
            10 * sizeof(float),
            ACL_MEMCPY_DEVICE_TO_HOST));

    EXPECT_EQ(result.size(), 10);
    for (int i = 0; i < 10; ++i) {
        EXPECT_FLOAT_EQ(result[i], (float)i);
    }
}

TEST(TestNpuDeviceTensor, ThreeDimensional) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);
    AllocInfo info = makeDevAlloc(AllocType::FlatData, stream);

    DeviceTensor<float, 3> tensor(resources.get(), info, {5, 10, 15});
    EXPECT_NE(tensor.data(), nullptr);
    EXPECT_EQ(tensor.getSize(0), 5);
    EXPECT_EQ(tensor.getSize(1), 10);
    EXPECT_EQ(tensor.getSize(2), 15);
    EXPECT_EQ(tensor.numElements(), 5 * 10 * 15);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    faiss::npu::setTestSeed(100);
    return RUN_ALL_TESTS();
}
