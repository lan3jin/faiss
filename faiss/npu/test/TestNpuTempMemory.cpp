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
 * Tests for NPU temporary memory usage across streams/devices.
 *
 * These are device-dependent and will be skipped if no NPU device is available.
 */

#include <faiss/impl/FaissException.h>
#include <faiss/npu/StandardNpuResources.h>
#include <faiss/npu/test/TestUtils.h>
#include <faiss/npu/utils/CopyUtils.h>
#include <faiss/npu/utils/DeviceTensor.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/StackDeviceMemory.h>
#include <faiss/npu/utils/Tensor.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

using namespace faiss::npu;

static std::unique_ptr<StandardNpuResources> g_testResources;

static void ensureGlobalResources() {
    if (getNumDevices() > 0) {
        if (!g_testResources) {
            g_testResources = std::make_unique<StandardNpuResources>();
        }
        setCurrentDevice(0);
    }
}

static void fillHost(std::vector<float>& v, float base) {
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = base + (float)i * 0.01f;
    }
}

TEST(TestNpuTempMemory, TemporaryTensorsOnDifferentStreamsAreIndependent) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();

    const int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    auto s0 = resources->getDefaultStream(device);
    auto alts = resources->getAlternateStreams(device);
    ASSERT_FALSE(alts.empty());
    auto s1 = alts[0];

    const faiss::idx_t n = 1024;

    std::vector<float> h0((size_t)n);
    std::vector<float> h1((size_t)n);
    fillHost(h0, 1.0f);
    fillHost(h1, 1000.0f);

    // Avoid calling raw ACL APIs in tests; use our copy utils instead.
    auto t0 = toDeviceTemporary<float, 1>(
            resources.get(), device, h0.data(), s0, {n});
    auto t1 = toDeviceTemporary<float, 1>(
            resources.get(), device, h1.data(), s1, {n});
    ASSERT_NE(t0.data(), nullptr);
    ASSERT_NE(t1.data(), nullptr);
    EXPECT_NE(t0.data(), t1.data());

    std::vector<float> out0((size_t)n, -1.0f);
    std::vector<float> out1((size_t)n, -1.0f);
    fromDevice(t0, out0.data(), s0);
    fromDevice(t1, out1.data(), s1);

    EXPECT_EQ(out0, h0);
    EXPECT_EQ(out1, h1);
}

TEST(TestNpuTempMemory, TensorViewsRemainValidAsLongAsOwnerLives) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();

    const int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);
    auto stream = resources->getDefaultStream(device);

    const faiss::idx_t n = 512;
    const size_t bytes = (size_t)(2 * n) * sizeof(float);

    // Own the temporary buffer via a reservation.
    auto owner = resources->allocMemoryHandle(AllocRequest(
            makeTempAlloc(AllocType::TemporaryMemoryBuffer, stream), bytes));
    ASSERT_NE(owner.get(), nullptr);

    float* dev = (float*)owner.get();
    Tensor<float, 1, true> bView(dev + (size_t)n, {n});

    std::vector<float> aHost((size_t)n);
    std::vector<float> bHost((size_t)n);
    fillHost(aHost, 10.0f);
    fillHost(bHost, 20.0f);

    {
        // A view is scoped smaller; destroying it must not invalidate bView.
        Tensor<float, 1, true> aView(dev, {n});
        toDevice(aHost.data(), aView, stream);
        toDevice(bHost.data(), bView, stream);
    }

    std::vector<float> bOut((size_t)n, -1.0f);
    fromDevice(bView, bOut.data(), stream);
    EXPECT_EQ(bOut, bHost);
}

TEST(TestNpuTempMemory, TempPoolReusesMemoryAfterStreamCompletes) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    // Make the pool small and deterministic for this test.
    res.setTempMemory(8ull * 1024 * 1024);
    auto resources = res.getResources();
    auto* impl = dynamic_cast<StandardNpuResourcesImpl*>(resources.get());
    ASSERT_NE(impl, nullptr);

    const int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);
    auto stream = resources->getDefaultStream(device);

    const faiss::idx_t n = 1024;
    const size_t bytes = (size_t)n * sizeof(float);

    void* p0 = nullptr;
    {
        DeviceTensor<float, 1, true> t(
                resources.get(), {n}, /*temporary=*/true, stream);
        ASSERT_NE(t.data(), nullptr);
        p0 = (void*)t.data();
        if (!impl->isTempPoolPointer(device, p0)) {
            GTEST_SKIP()
                    << "Temp pool allocation fell back to overflow; cannot assert reuse";
        }

        std::vector<float> host((size_t)n);
        fillHost(host, 3.0f);
        toDevice(host.data(), t, stream);
    }
    // Use resources helper instead of direct aclrtSynchronizeStream.
    resources->syncDefaultStream(device);

    // After stream completion and tensor destruction, the next allocation of
    // the same size should reuse the same address (stack allocator behavior).
    {
        DeviceTensor<float, 1, true> t(
                resources.get(), {n}, /*temporary=*/true, stream);
        ASSERT_NE(t.data(), nullptr);
        EXPECT_EQ((void*)t.data(), p0);
        resources->syncDefaultStream(device);
    }
}

TEST(TestNpuTempMemory, TempPoolRequiresLifoFreeOrder) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    res.setTempMemory(8ull * 1024 * 1024);
    auto resources = res.getResources();
    auto* impl = dynamic_cast<StandardNpuResourcesImpl*>(resources.get());
    ASSERT_NE(impl, nullptr);

    const int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);
    auto stream = resources->getDefaultStream(device);

    const size_t bytes = 1024 * sizeof(float);

    // Allocate two reservations from the temp pool.
    auto r0 = resources->allocMemoryHandle(AllocRequest(
            makeTempAlloc(AllocType::TemporaryMemoryBuffer, stream), bytes));
    auto r1 = resources->allocMemoryHandle(AllocRequest(
            makeTempAlloc(AllocType::TemporaryMemoryBuffer, stream), bytes));
    ASSERT_NE(r0.get(), nullptr);
    ASSERT_NE(r1.get(), nullptr);
    ASSERT_NE(r0.get(), r1.get());
    if (!impl->isTempPoolPointer(device, r0.get()) ||
        !impl->isTempPoolPointer(device, r1.get())) {
        GTEST_SKIP()
                << "Temp pool allocation fell back to overflow; cannot assert LIFO-only behavior";
    }

    // Freeing out of order must fail (stack semantics).
    bool threw = false;
    try {
        r0.release();
    } catch (const faiss::FaissException&) {
        threw = true;
    }
    EXPECT_TRUE(threw);

    // Correct order should succeed.
    EXPECT_NO_THROW(r1.release());
    EXPECT_NO_THROW(r0.release());
}

TEST(TestNpuTempMemory, TempPoolDisabledFallsBackToOverflow) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    res.setTempMemory(0); // disable pool
    auto resources = res.getResources();

    const int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);
    auto stream = resources->getDefaultStream(device);

    auto* impl = dynamic_cast<StandardNpuResourcesImpl*>(resources.get());
    ASSERT_NE(impl, nullptr);
    EXPECT_EQ(impl->getTempPoolSize(device), (size_t)0);

    const size_t bytes = 1024 * sizeof(float);
    auto r = resources->allocMemoryHandle(AllocRequest(
            makeTempAlloc(AllocType::TemporaryMemoryBuffer, stream), bytes));
    ASSERT_NE(r.get(), nullptr);
    EXPECT_FALSE(impl->isTempPoolPointer(device, r.get()));
    EXPECT_NO_THROW(r.release());
}

TEST(TestNpuTempMemory, TempPoolOverflowAllocationWorks) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    res.setTempMemory(1ull * 1024 * 1024); // small pool
    auto resources = res.getResources();

    const int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);
    auto stream = resources->getDefaultStream(device);

    auto* impl = dynamic_cast<StandardNpuResourcesImpl*>(resources.get());
    ASSERT_NE(impl, nullptr);

    // Request larger than the pool; should allocate overflow.
    const size_t bytes = 32ull * 1024 * 1024;
    auto r = resources->allocMemoryHandle(AllocRequest(
            makeTempAlloc(AllocType::TemporaryMemoryBuffer, stream), bytes));
    ASSERT_NE(r.get(), nullptr);
    EXPECT_FALSE(impl->isTempPoolPointer(device, r.get()));
    EXPECT_NO_THROW(r.release());
}

TEST(TestNpuTempMemory, TempPoolMultipleTensorsAllFromPoolWhenEnough) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    // Pool is large enough for multiple tensors.
    res.setTempMemory(64ull * 1024 * 1024);
    auto resources = res.getResources();
    auto* impl = dynamic_cast<StandardNpuResourcesImpl*>(resources.get());
    ASSERT_NE(impl, nullptr);

    const int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);
    auto stream = resources->getDefaultStream(device);

    const faiss::idx_t n = 1024;
    std::vector<std::unique_ptr<DeviceTensor<float, 1, true>>> tensors;
    tensors.reserve(10);

    for (int i = 0; i < 10; ++i) {
        tensors.push_back(std::make_unique<DeviceTensor<float, 1, true>>(
                resources.get(),
                std::initializer_list<faiss::idx_t>{n},
                /*temporary=*/true,
                stream));
        ASSERT_NE(tensors.back()->data(), nullptr);

        if (!impl->isTempPoolPointer(device, tensors.back()->data())) {
            GTEST_SKIP()
                    << "Temp pool allocation fell back to overflow; cannot assert pooled multi-tensor behavior";
        }
    }

    // Sanity: all pointers should be distinct and from the pool.
    for (int i = 0; i < 10; ++i) {
        EXPECT_TRUE(
                impl->isTempPoolPointer(device, tensors[(size_t)i]->data()));
        for (int j = i + 1; j < 10; ++j) {
            EXPECT_NE(tensors[(size_t)i]->data(), tensors[(size_t)j]->data());
        }
    }

    // Destroy in reverse order to satisfy LIFO semantics.
    for (int i = 9; i >= 0; --i) {
        tensors[(size_t)i].reset();
    }
    resources->syncDefaultStream(device);
}

TEST(TestNpuTempMemory,
     TempPoolMultipleTensorsFallsBackToOverflowWhenInsufficient) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    // Small pool so we force overflow for some allocations.
    res.setTempMemory(1ull * 1024 * 1024);
    auto resources = res.getResources();
    auto* impl = dynamic_cast<StandardNpuResourcesImpl*>(resources.get());
    ASSERT_NE(impl, nullptr);

    const int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);
    auto stream = resources->getDefaultStream(device);

    // Each tensor ~256 KiB.
    const size_t bytesPerTensor = 256ull * 1024ull;
    const faiss::idx_t n = (faiss::idx_t)(bytesPerTensor / sizeof(float));
    ASSERT_GT(n, (faiss::idx_t)0);

    std::vector<std::unique_ptr<DeviceTensor<float, 1, true>>> tensors;
    tensors.reserve(20);

    size_t pooled = 0;
    size_t overflow = 0;

    for (int i = 0; i < 20; ++i) {
        tensors.push_back(std::make_unique<DeviceTensor<float, 1, true>>(
                resources.get(),
                std::initializer_list<faiss::idx_t>{n},
                /*temporary=*/true,
                stream));
        ASSERT_NE(tensors.back()->data(), nullptr);

        if (impl->isTempPoolPointer(device, tensors.back()->data())) {
            ++pooled;
        } else {
            ++overflow;
        }
    }

    // If the pool couldn't be created at all, we may get overflow only; skip to
    // avoid flakiness.
    if (pooled == 0) {
        GTEST_SKIP()
                << "Temp pool unavailable; all allocations fell back to overflow";
    }
    EXPECT_GT(overflow, (size_t)0);

    // Destroy in reverse order to satisfy pooled LIFO semantics.
    for (int i = 19; i >= 0; --i) {
        tensors[(size_t)i].reset();
    }
    resources->syncDefaultStream(device);
}

TEST(TestNpuTempMemory, TempPoolDoesNotReuseBeforeStreamCompletes) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    res.setTempMemory(8ull * 1024 * 1024);
    auto resources = res.getResources();
    auto* impl = dynamic_cast<StandardNpuResourcesImpl*>(resources.get());
    ASSERT_NE(impl, nullptr);

    const int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);
    auto stream = resources->getDefaultStream(device);

    const faiss::idx_t n = 1024;
    const size_t bytes = (size_t)n * sizeof(float);

    void* p0 = nullptr;
    auto r0 = resources->allocMemoryHandle(AllocRequest(
            makeTempAlloc(AllocType::TemporaryMemoryBuffer, stream), bytes));
    ASSERT_NE(r0.get(), nullptr);
    p0 = (void*)r0.get();
    if (!impl->isTempPoolPointer(device, p0)) {
        GTEST_SKIP()
                << "Temp pool allocation fell back to overflow; cannot assert non-reuse-before-complete";
    }

    // Record a marker after real asynchronous work to observe completion.
    ACL_VERIFY(aclrtMemsetAsync(r0.get(), bytes, 1, bytes, stream));
    aclrtEvent marker = nullptr;
    ACL_VERIFY(aclrtCreateEvent(&marker));
    ACL_VERIFY(aclrtRecordEvent(marker, stream));

    EXPECT_NO_THROW(r0.release());

    // Work may finish without an explicit sync; inspect its status below.
    void* p1 = nullptr;
    auto r1 = resources->allocMemoryHandle(AllocRequest(
            makeTempAlloc(AllocType::TemporaryMemoryBuffer, stream), bytes));
    ASSERT_NE(r1.get(), nullptr);
    p1 = (void*)r1.get();
    aclrtEventRecordedStatus status = ACL_EVENT_RECORDED_STATUS_NOT_READY;
    ACL_VERIFY(aclrtQueryEventStatus(marker, &status));
    if (!impl->isTempPoolPointer(device, p1)) {
        resources->syncDefaultStream(device);
        ACL_VERIFY(aclrtDestroyEvent(marker));
        GTEST_SKIP()
                << "Second allocation fell back to overflow; cannot assert pool non-reuse semantics";
    }
    if (status == ACL_EVENT_RECORDED_STATUS_NOT_READY) {
        EXPECT_NE(p1, p0);
    } else {
        EXPECT_EQ(status, ACL_EVENT_RECORDED_STATUS_COMPLETE);
    }

    // After stream completes and stack unwinds, we should be able to reuse p0.
    resources->syncDefaultStream(device);
    ACL_VERIFY(aclrtDestroyEvent(marker));
    EXPECT_NO_THROW(r1.release());
    resources->syncDefaultStream(device);

    void* p2 = nullptr;
    auto r2 = resources->allocMemoryHandle(AllocRequest(
            makeTempAlloc(AllocType::TemporaryMemoryBuffer, stream), bytes));
    ASSERT_NE(r2.get(), nullptr);
    p2 = (void*)r2.get();
    if (!impl->isTempPoolPointer(device, p2)) {
        GTEST_SKIP()
                << "Third allocation fell back to overflow; cannot assert pool reuse-after-complete";
    }
    EXPECT_EQ(p2, p0);
    resources->syncDefaultStream(device);
    EXPECT_NO_THROW(r2.release());
    resources->syncDefaultStream(device);
}

TEST(TestNpuTempMemory, SetTempMemoryDisallowedWithOutstandingPooledAllocs) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    res.setTempMemory(8ull * 1024 * 1024);
    auto resources = res.getResources();
    auto* impl = dynamic_cast<StandardNpuResourcesImpl*>(resources.get());
    ASSERT_NE(impl, nullptr);

    const int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);
    auto stream = resources->getDefaultStream(device);

    auto r = resources->allocMemoryHandle(AllocRequest(
            makeTempAlloc(AllocType::TemporaryMemoryBuffer, stream), 1024));
    ASSERT_NE(r.get(), nullptr);
    if (!impl->isTempPoolPointer(device, r.get())) {
        GTEST_SKIP()
                << "Temp pool allocation fell back to overflow; cannot assert resize guard";
    }

    EXPECT_THROW(res.setTempMemory(16ull * 1024 * 1024), faiss::FaissException);
    EXPECT_NO_THROW(r.release());
    EXPECT_NO_THROW(res.setTempMemory(16ull * 1024 * 1024));
}

TEST(TestNpuTempMemory, PinnedMemorySetAfterAllocationMustMatchSize) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    res.setPinnedMemory(4ull * 1024 * 1024);
    auto resources = res.getResources();

    auto pinned = resources->getPinnedMemory();
    if (!pinned.first || pinned.second == 0) {
        GTEST_SKIP()
                << "Pinned host allocation failed/unavailable; cannot assert setPinnedMemory behavior";
    }

    EXPECT_THROW(
            res.setPinnedMemory(8ull * 1024 * 1024), faiss::FaissException);
    EXPECT_NO_THROW(res.setPinnedMemory(4ull * 1024 * 1024));
}

TEST(TestNpuTempMemory, TemporaryMemoryOnDifferentDevicesIsIsolated) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int num = getNumDevices();
    if (num < 2) {
        std::fprintf(
                stderr,
                "WARNING: skipping NPU multi-device temp-memory test (need >= 2 devices, got %d)\n",
                num);
        GTEST_SKIP()
                << "Need >= 2 NPU devices to validate multi-device temporary memory behavior";
    }

    StandardNpuResources res;
    auto resources = res.getResources();

    const faiss::idx_t n = 256;
    const size_t bytes = (size_t)n * sizeof(float);

    for (int device = 0; device < 2; ++device) {
        setCurrentDevice(device);
        resources->initializeForDevice(device);
        auto stream = resources->getDefaultStream(device);

        DeviceTensor<float, 1, true> t(
                resources.get(), {n}, /*temporary=*/true, stream);
        ASSERT_NE(t.data(), nullptr);

        std::vector<float> host((size_t)n);
        fillHost(host, (float)(device * 100.0f));

        toDevice(host.data(), t, stream);
        resources->syncDefaultStream(device);

        std::vector<float> out((size_t)n, -1.0f);
        fromDevice(t, out.data(), stream);
        EXPECT_EQ(out, host);
    }
}

TEST(TestNpuTempMemory, StackAllocatorValidatesEmptyOutsideAndCapacityPaths) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    constexpr int device = 0;
    StandardNpuResources resources;
    resources.getResources()->initializeForDevice(device);
    const auto stream = resources.getResources()->getDefaultStream(device);

    StackDeviceMemory empty(device, 0);
    EXPECT_EQ(empty.getSize(), 0U);
    EXPECT_EQ(empty.getBase(), nullptr);
    EXPECT_FALSE(empty.ownsPointer(nullptr));
    EXPECT_EQ(empty.alloc(0, stream), nullptr);
    EXPECT_TRUE(empty.dealloc(nullptr, stream));

    StackDeviceMemory pool(device, 4096, 128);
    ASSERT_NE(pool.getBase(), nullptr);
    EXPECT_EQ(pool.alloc(0, stream), nullptr);
    void* first = pool.alloc(512, stream);
    ASSERT_NE(first, nullptr);
    EXPECT_TRUE(pool.ownsPointer(first));
    EXPECT_FALSE(pool.ownsPointer(reinterpret_cast<void*>(
            reinterpret_cast<uintptr_t>(pool.getBase()) + pool.getSize())));
    EXPECT_FALSE(pool.dealloc(
            reinterpret_cast<void*>(
                    reinterpret_cast<uintptr_t>(pool.getBase()) + 1),
            stream));
    EXPECT_FALSE(pool.dealloc(reinterpret_cast<void*>(0x1), stream));
    EXPECT_EQ(pool.alloc(pool.getSize(), stream), nullptr);
    EXPECT_TRUE(pool.dealloc(first, stream));
    resources.getResources()->syncDefaultStream(device);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    faiss::npu::setTestSeed(100);
    return RUN_ALL_TESTS();
}
