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

#include <faiss/npu/NpuResources.h>
#include <faiss/npu/StandardNpuResources.h>
#include <faiss/npu/test/TestUtils.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <gtest/gtest.h>
#include <memory>
#include <utility>
#include <vector>

using namespace faiss::npu;

// Global StandardNpuResources instance to ensure ACL stays initialized
// throughout all tests. It will be destroyed at program exit, calling
// aclFinalize only once at the end.
static std::unique_ptr<StandardNpuResources> g_testResources;

// Helper function to ensure global instance exists and device is set
static void ensureGlobalResources() {
    if (getNumDevices() > 0) {
        if (!g_testResources) {
            g_testResources = std::make_unique<StandardNpuResources>();
        }
        // Ensure device 0 is set for all tests
        setCurrentDevice(0);
    }
}

// Note: aclInit and aclFinalize are now handled automatically by
// StandardNpuResourcesImpl constructor/destructor.
// We use a global instance to ensure ACL is initialized once and
// finalized only at program exit.

TEST(TestNpuResources, BasicInitialization) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();

    // Test initialization for device 0
    // Set device before calling initializeForDevice (which uses DeviceScope
    // internally)
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    // Test getting default stream
    aclrtStream stream = resources->getDefaultStream(device);
    EXPECT_NE(stream, nullptr);

    // Test getting alternate streams
    std::vector<aclrtStream> altStreams =
            resources->getAlternateStreams(device);
    EXPECT_GE(altStreams.size(), 0);

    // Test getting async copy stream
    aclrtStream asyncStream = resources->getAsyncCopyStream(device);
    EXPECT_NE(asyncStream, nullptr);
}

TEST(TestNpuResources, MemoryAllocation) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();

    int device = 0;
    // Set device before calling initializeForDevice (which uses DeviceScope
    // internally)
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);

    // Test memory allocation
    size_t allocSize = 1024 * 1024; // 1MB
    AllocRequest req(
            AllocType::FlatData,
            device,
            MemorySpace::Device,
            stream,
            allocSize);

    void* ptr = resources->allocMemory(req);
    EXPECT_NE(ptr, nullptr);

    // Test deallocation
    resources->deallocMemory(device, ptr);
}

TEST(TestNpuResources, MemoryReservation) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();

    int device = 0;
    // Set device before calling initializeForDevice (which uses DeviceScope
    // internally)
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);

    // Test RAII memory reservation
    {
        size_t allocSize = 512 * 1024; // 512KB
        AllocRequest req(
                AllocType::TemporaryMemoryBuffer,
                device,
                MemorySpace::Device,
                stream,
                allocSize);

        NpuMemoryReservation reservation = resources->allocMemoryHandle(req);
        EXPECT_NE(reservation.get(), nullptr);
        EXPECT_EQ(reservation.size, allocSize);

        // Reservation should be automatically released when going out of scope
    }
}

TEST(TestNpuResources, StreamManagement) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();

    int device = 0;
    // Set device before calling initializeForDevice (which uses DeviceScope
    // internally)
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    // Get default stream
    aclrtStream defaultStream = resources->getDefaultStream(device);
    EXPECT_NE(defaultStream, nullptr);

    // Test setting a custom stream (if supported)
    // Note: This depends on ACL API support
    // For now, we just verify we can get the stream

    // Test sync
    resources->syncDefaultStream(device);
    // Ensure device is set before calling CurrentDevice method
    setCurrentDevice(device);
    resources->syncDefaultStreamCurrentDevice();
    EXPECT_NO_THROW(resources->getAlternateStreamsCurrentDevice());
    EXPECT_NE(resources->getAsyncCopyStreamCurrentDevice(), nullptr);
}

TEST(TestNpuResources, PinnedMemory) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();

    // Test getting pinned memory (may return nullptr if not allocated)
    auto [ptr, size] = resources->getPinnedMemory();
    // Pinned memory may not be allocated by default, so we just check
    // that the function doesn't crash
}

TEST(TestNpuResources, TempMemoryAvailable) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();

    int device = 0;
    // Set device before calling initializeForDevice (which uses DeviceScope
    // internally)
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    // Test getting available temp memory
    size_t available = resources->getTempMemoryAvailable(device);
    EXPECT_GT(available, static_cast<size_t>(0));

    // Ensure device is set before calling CurrentDevice method
    setCurrentDevice(device);
    size_t availableCurrent = resources->getTempMemoryAvailableCurrentDevice();
    EXPECT_GT(availableCurrent, static_cast<size_t>(0));
}

TEST(TestNpuResources, AllocTypeToString) {
    EXPECT_EQ(allocTypeToString(AllocType::Other), "Other");
    EXPECT_EQ(allocTypeToString(AllocType::FlatData), "FlatData");
    EXPECT_EQ(allocTypeToString(AllocType::IVFLists), "IVFLists");
    EXPECT_EQ(allocTypeToString(AllocType::Quantizer), "Quantizer");
    EXPECT_EQ(
            allocTypeToString(AllocType::TemporaryMemoryBuffer),
            "TemporaryMemoryBuffer");
    EXPECT_EQ(
            allocTypeToString(AllocType::TemporaryMemoryOverflow),
            "TemporaryMemoryOverflow");
    EXPECT_EQ(allocTypeToString(static_cast<AllocType>(-1)), "Unknown");
}

TEST(TestNpuResources, MemorySpaceToString) {
    EXPECT_EQ(memorySpaceToString(MemorySpace::Temporary), "Temporary");
    EXPECT_EQ(memorySpaceToString(MemorySpace::Device), "Device");
    EXPECT_EQ(memorySpaceToString(MemorySpace::Unified), "Unified");
    EXPECT_EQ(memorySpaceToString(static_cast<MemorySpace>(-1)), "Unknown");
}

// Full RAII contract of NpuMemoryReservation: move construction and move
// assignment transfer ownership and null out the source, release() is
// idempotent enough to leave an empty handle behind, self-move is a no-op,
// and releasing a default-constructed (empty) handle must not throw. The
// host-only empty-handle checks run first so they are exercised even when the
// device-backed part of the test is skipped.
TEST(TestNpuResources, MemoryReservationMoveSelfMoveAndRelease) {
    NpuMemoryReservation reservation;
    EXPECT_EQ(reservation.get(), nullptr);
    EXPECT_EQ(&(reservation = std::move(reservation)), &reservation);
    EXPECT_NO_THROW(reservation.release());
    EXPECT_EQ(reservation.get(), nullptr);

    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    setCurrentDevice(0);
    resources->initializeForDevice(0);
    auto stream = resources->getDefaultStream(0);
    AllocRequest req(
            AllocType::TemporaryMemoryBuffer,
            0,
            MemorySpace::Device,
            stream,
            4096);

    auto first = resources->allocMemoryHandle(req);
    ASSERT_NE(first.get(), nullptr);
    NpuMemoryReservation moved(std::move(first));
    EXPECT_EQ(first.get(), nullptr);
    ASSERT_NE(moved.get(), nullptr);
    moved.release();
    EXPECT_EQ(moved.get(), nullptr);

    auto second = resources->allocMemoryHandle(req);
    ASSERT_NE(second.get(), nullptr);
    NpuMemoryReservation assigned;
    assigned = std::move(second);
    EXPECT_EQ(second.get(), nullptr);
    assigned.release();
}

TEST(TestNpuResources, AllocInfoHelpers) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    // Set device 0 before getting current device
    setCurrentDevice(0);
    int device = getCurrentDevice();
    aclrtStream stream = nullptr; // Can be nullptr for testing

    // Test makeDevAlloc
    AllocInfo devAlloc = makeDevAlloc(AllocType::FlatData, stream);
    EXPECT_EQ(devAlloc.type, AllocType::FlatData);
    EXPECT_EQ(devAlloc.device, device);
    EXPECT_EQ(devAlloc.space, MemorySpace::Device);
    EXPECT_EQ(devAlloc.stream, stream);

    // Test makeTempAlloc
    AllocInfo tempAlloc =
            makeTempAlloc(AllocType::TemporaryMemoryBuffer, stream);
    EXPECT_EQ(tempAlloc.type, AllocType::TemporaryMemoryBuffer);
    EXPECT_EQ(tempAlloc.device, device);
    EXPECT_EQ(tempAlloc.space, MemorySpace::Temporary);
    EXPECT_EQ(tempAlloc.stream, stream);

    // Test makeSpaceAlloc
    AllocInfo spaceAlloc =
            makeSpaceAlloc(AllocType::IVFLists, MemorySpace::Unified, stream);
    EXPECT_EQ(spaceAlloc.type, AllocType::IVFLists);
    EXPECT_EQ(spaceAlloc.device, device);
    EXPECT_EQ(spaceAlloc.space, MemorySpace::Unified);
    EXPECT_EQ(spaceAlloc.stream, stream);
}

TEST(TestNpuResources, ResourcesProvider) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources1 = res.getResources();
    auto resources2 = res.getResources();

    // Should return the same shared_ptr instance
    EXPECT_EQ(resources1, resources2);
}

TEST(TestNpuResources, ResourcesProviderFromInstance) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    auto impl = std::make_shared<StandardNpuResourcesImpl>();
    NpuResourcesProviderFromInstance provider(impl);

    auto resources = provider.getResources();
    EXPECT_NE(resources, nullptr);
    EXPECT_EQ(resources, impl);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);

    // Set a fixed test seed for reproducibility
    faiss::npu::setTestSeed(100);

    return RUN_ALL_TESTS();
}
