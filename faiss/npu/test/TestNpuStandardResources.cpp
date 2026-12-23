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
#define private public
#include <faiss/npu/StandardNpuResources.h>
#undef private
#include <faiss/npu/test/TestUtils.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <gtest/gtest.h>
#include <memory>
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

// A temporary-buffer request always pairs these two enumerators.
static AllocRequest tempRequest(int device, aclrtStream stream, size_t bytes) {
    return AllocRequest(
            AllocType::TemporaryMemoryBuffer,
            device,
            MemorySpace::Temporary,
            stream,
            bytes);
}

// Note: aclInit and aclFinalize are now handled automatically by
// StandardNpuResourcesImpl constructor/destructor.
// We use a global instance to ensure ACL is initialized once and
// finalized only at program exit.

TEST(TestNpuStandardResources, CreatesValidResourcesInstance) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    EXPECT_NE(resources, nullptr);
}

TEST(TestNpuStandardResources, InitializeForDeviceSetsUpStreams) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();

    int device = 0;
    // Set device before calling initializeForDevice (which uses DeviceScope
    // internally)
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    // Verify we can get streams after initialization
    aclrtStream defaultStream = resources->getDefaultStream(device);
    EXPECT_NE(defaultStream, nullptr);
}

TEST(TestNpuStandardResources, GetDefaultAndAlternateStreams) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();

    int device = 0;
    // Set device before calling initializeForDevice (which uses DeviceScope
    // internally)
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    // Test default stream
    aclrtStream defaultStream = resources->getDefaultStream(device);
    EXPECT_NE(defaultStream, nullptr);

    // Test alternate streams
    std::vector<aclrtStream> altStreams =
            resources->getAlternateStreams(device);
    EXPECT_GE(altStreams.size(), 0);

    // Test async copy stream
    aclrtStream asyncStream = resources->getAsyncCopyStream(device);
    EXPECT_NE(asyncStream, nullptr);
}

TEST(TestNpuStandardResources, AllocatesAndDeallocatesMemory) {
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

TEST(TestNpuStandardResources, ReservesMemoryWithRAII) {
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

// Boundaries of the NpuResources allocation/stream interface that are not
// covered by the pooled paths elsewhere: an empty request short-circuits
// before ACL, an oversized IVF-list request bypasses the small-list arena, a
// cross-device query restores the caller's current device, and the
// default-stream override is observable through getDefaultStream().
TEST(TestNpuStandardResources, CoversAllocationBoundariesAndStreamOverride) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    auto impl = std::dynamic_pointer_cast<StandardNpuResourcesImpl>(resources);
    ASSERT_NE(impl, nullptr);

    constexpr int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);
    aclrtStream stream = resources->getDefaultStream(device);

    // A zero-sized request is a documented no-op and must not call ACL malloc.
    AllocRequest empty(
            AllocType::FlatData, device, MemorySpace::Device, stream, 0);
    EXPECT_EQ(resources->allocMemory(empty), nullptr);

    // An IVF-list request larger than the arena limit takes the raw-device
    // allocation path instead of the small-list pool.
    AllocRequest largeList(
            AllocType::IVFLists,
            device,
            MemorySpace::Device,
            stream,
            2 * 1024 * 1024);
    void* direct = resources->allocMemory(largeList);
    ASSERT_NE(direct, nullptr);
    EXPECT_FALSE(impl->isIVFListPoolPointer(device, direct));
    resources->deallocMemory(device, direct);

    // Querying another device exercises the save/restore branch and must
    // leave the caller's current device untouched.
    if (getNumDevices() > 1) {
        EXPECT_NO_THROW(resources->getTempMemoryAvailable(1));
        EXPECT_EQ(getCurrentDevice(), device);
    }

    auto alternate = resources->getAlternateStreams(device);
    ASSERT_FALSE(alternate.empty());
    resources->setDefaultStream(device, alternate.front());
    EXPECT_EQ(resources->getDefaultStream(device), alternate.front());
}

TEST(TestNpuStandardResources, HandlesMultipleAllocations) {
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

    // Allocate multiple memory blocks
    const int numAllocs = 10;
    std::vector<void*> ptrs;
    size_t allocSize = 64 * 1024; // 64KB each

    for (int i = 0; i < numAllocs; ++i) {
        AllocRequest req(
                AllocType::FlatData,
                device,
                MemorySpace::Device,
                stream,
                allocSize);
        void* ptr = resources->allocMemory(req);
        EXPECT_NE(ptr, nullptr);
        ptrs.push_back(ptr);
    }

    // Deallocate all
    for (void* ptr : ptrs) {
        resources->deallocMemory(device, ptr);
    }
}

TEST(TestNpuStandardResources, PoolsSmallIVFListAllocations) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    auto impl = std::dynamic_pointer_cast<StandardNpuResourcesImpl>(resources);
    ASSERT_NE(impl, nullptr);
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);
    auto ivfRequest = [&](size_t bytes) {
        return AllocRequest(
                AllocType::IVFLists,
                device,
                MemorySpace::Device,
                stream,
                bytes);
    };

    // A zero-sized request never reaches the arena, and a null pointer is
    // never reported as pool-owned.
    EXPECT_EQ(resources->allocMemory(ivfRequest(0)), nullptr);
    EXPECT_FALSE(impl->isIVFListPoolPointer(device, nullptr));

    // Logging is enabled around a successful allocate/free pair so the
    // bookkeeping branches run at least once.
    res.setLogMemoryAllocations(true);

    AllocRequest req(
            AllocType::IVFLists,
            device,
            MemorySpace::Device,
            resources->getDefaultStream(device),
            256);
    void* ptr = resources->allocMemory(req);
    ASSERT_NE(ptr, nullptr);
    EXPECT_TRUE(impl->isIVFListPoolPointer(device, ptr));

    void* next = resources->allocMemory(req);
    ASSERT_NE(next, nullptr);
    EXPECT_TRUE(impl->isIVFListPoolPointer(device, next));

    // An interior pointer is not a registered allocation and is rejected
    // before anything is returned to the arena.
    void* interior = static_cast<char*>(ptr) + 16;
    EXPECT_FAISS_THROW(resources->deallocMemory(device, interior));

    resources->deallocMemory(device, next);
    resources->deallocMemory(device, ptr);
    res.setLogMemoryAllocations(false);

    // Freeing both adjacent blocks merges them, so the combined size is
    // served from the first block's address.
    AllocRequest mergedReq(
            AllocType::IVFLists,
            device,
            MemorySpace::Device,
            resources->getDefaultStream(device),
            512);
    void* reused = resources->allocMemory(mergedReq);
    ASSERT_NE(reused, nullptr);
    EXPECT_EQ(reused, ptr);
    resources->deallocMemory(device, reused);
}

TEST(TestNpuStandardResources, SynchronizesDefaultStream) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();

    int device = 0;
    // Set device before calling initializeForDevice (which uses DeviceScope
    // internally)
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    // Test stream synchronization
    resources->syncDefaultStream(device);
    // Ensure device is set before calling CurrentDevice method
    setCurrentDevice(device);
    resources->syncDefaultStreamCurrentDevice();
}

TEST(TestNpuStandardResources,
     UsesDefaultStreamFallbackAndReleasesUntrackedMemory) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    auto impl = std::dynamic_pointer_cast<StandardNpuResourcesImpl>(resources);
    ASSERT_NE(impl, nullptr);
    constexpr int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    AllocRequest temporary = tempRequest(device, nullptr, 513);
    void* pooledOrOverflow = resources->allocMemory(temporary);
    ASSERT_NE(pooledOrOverflow, nullptr);
    resources->deallocMemory(device, pooledOrOverflow);
    EXPECT_EQ(impl->getTempPoolOutstandingAllocs(device), (size_t)0);

    EXPECT_NO_THROW(resources->deallocMemory(device, nullptr));
    // An ACL allocation not registered by the resource manager follows the
    // unknown-pointer path and is still released through ACL.
    void* untracked = nullptr;
    ASSERT_EQ(
            aclrtMalloc(&untracked, 513, ACL_MEM_MALLOC_HUGE_FIRST),
            ACL_SUCCESS);
    EXPECT_NO_THROW(resources->deallocMemory(device, untracked));
}

TEST(TestNpuStandardResources, GetsAvailableTempMemory) {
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
    EXPECT_GE(available, 0);

    // Ensure device is set before calling CurrentDevice method
    setCurrentDevice(device);
    size_t availableCurrent = resources->getTempMemoryAvailableCurrentDevice();
    EXPECT_GE(availableCurrent, 0);
}

TEST(TestNpuStandardResources, InitializesResourcesForAllDevices) {
    ensureGlobalResources();
    int numDevices = getNumDevices();

    if (numDevices < 2) {
        GTEST_SKIP() << "Need at least 2 NPU devices for this test";
    }

    StandardNpuResources res;
    auto resources = res.getResources();

    // Initialize resources for all devices
    for (int device = 0; device < numDevices; ++device) {
        // Set device before calling initializeForDevice (which uses DeviceScope
        // internally)
        setCurrentDevice(device);
        resources->initializeForDevice(device);

        aclrtStream stream = resources->getDefaultStream(device);
        EXPECT_NE(stream, nullptr);
    }
}

TEST(TestNpuStandardResources, ReturnsSameResourcesInstance) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources1 = res.getResources();
    auto resources2 = res.getResources();

    // Should return the same shared_ptr instance
    EXPECT_EQ(resources1, resources2);
}

TEST(TestNpuStandardResources, ProvidesResourcesFromInstance) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    auto impl = std::make_shared<StandardNpuResourcesImpl>();
    NpuResourcesProviderFromInstance provider(impl);

    auto resources = provider.getResources();
    EXPECT_NE(resources, nullptr);
    EXPECT_EQ(resources, impl);
}

TEST(TestNpuStandardResources, ConvertsAllocTypeToString) {
    // Test AllocType string conversion
    EXPECT_EQ(allocTypeToString(AllocType::Other), "Other");
    EXPECT_EQ(allocTypeToString(AllocType::FlatData), "FlatData");
    EXPECT_EQ(allocTypeToString(AllocType::IVFLists), "IVFLists");
    EXPECT_EQ(allocTypeToString(AllocType::Quantizer), "Quantizer");
    EXPECT_EQ(
            allocTypeToString(AllocType::TemporaryMemoryBuffer),
            "TemporaryMemoryBuffer");
}

TEST(TestNpuStandardResources, ConvertsMemorySpaceToString) {
    // Test MemorySpace string conversion
    EXPECT_EQ(memorySpaceToString(MemorySpace::Temporary), "Temporary");
    EXPECT_EQ(memorySpaceToString(MemorySpace::Device), "Device");
    EXPECT_EQ(memorySpaceToString(MemorySpace::Unified), "Unified");
}

TEST(TestNpuStandardResources, CreatesAllocInfoHelpers) {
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

TEST(TestNpuStandardResources, ResourceBoundaryAndExceptionGuards) {
    // The global instance must be alive before the local resources object is
    // created: otherwise this test can hold the last ACL reference and its
    // destructor finalizes ACL in the middle of the run.
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();
    StandardNpuResources res;
    auto resources = res.getResources();
    auto impl = std::dynamic_pointer_cast<StandardNpuResourcesImpl>(resources);
    ASSERT_NE(impl, nullptr);

    res.setLogMemoryAllocations(true);
    // initializeForDevice uses DeviceScope internally; the device must be set.
    setCurrentDevice(0);
    impl->initializeForDevice(0);
    aclrtStream stream = impl->getDefaultStream(0);

    // Temp memory pool queries & null checks
    EXPECT_GT(impl->getTempPoolSize(0), 0);
    EXPECT_EQ(impl->getTempPoolOutstandingAllocs(0), 0);
    EXPECT_EQ(impl->getTempPoolSize(-1), 0);
    EXPECT_EQ(impl->getTempPoolOutstandingAllocs(-1), 0);
    EXPECT_FALSE(impl->isTempPoolPointer(0, nullptr));
    EXPECT_FALSE(impl->isTempPoolPointer(-1, nullptr));

    // Allocating temp memory & resizing while outstanding throws
    AllocRequest req;
    req.device = 0;
    req.type = AllocType::TemporaryMemoryBuffer;
    req.space = MemorySpace::Temporary;
    req.size = 256;
    req.stream = stream;

    void* p1 = impl->allocMemory(req);
    EXPECT_NE(p1, nullptr);
    EXPECT_TRUE(impl->isTempPoolPointer(0, p1));
    EXPECT_EQ(impl->getTempPoolOutstandingAllocs(0), 1);

    // Resizing pool while outstanding throws
    EXPECT_FAISS_THROW(res.setTempMemory(32 * 1024 * 1024));

    // Allocating a second buffer
    void* p2 = impl->allocMemory(req);
    EXPECT_NE(p2, nullptr);
    EXPECT_EQ(impl->getTempPoolOutstandingAllocs(0), 2);

    // LIFO violation: deallocating p1 before p2 throws!
    EXPECT_FAISS_THROW(impl->deallocMemory(0, p1));

    // Untracked pooled pointer throws
    char* offsetP = static_cast<char*>(p2) + 16;
    EXPECT_FAISS_THROW(impl->deallocMemory(0, offsetP));

    // Deallocate in correct LIFO order: p2 then p1
    impl->deallocMemory(0, p2);
    EXPECT_EQ(impl->getTempPoolOutstandingAllocs(0), 1);
    impl->deallocMemory(0, p1);
    EXPECT_EQ(impl->getTempPoolOutstandingAllocs(0), 0);

    // Resizing temp memory when device is already initialized. The pool is
    // clamped to the memory actually available and halved on allocation
    // failure, so the request is an upper bound rather than an exact size.
    EXPECT_NO_THROW(res.setTempMemory(64 * 1024 * 1024));
    EXPECT_LE(impl->getTempPoolSize(0), static_cast<size_t>(64 * 1024 * 1024));
    EXPECT_GT(impl->getTempPoolSize(0), static_cast<size_t>(0));
}

TEST(TestNpuStandardResources, RejectsInconsistentTemporaryAllocationCount) {
    // See ResourceBoundaryAndExceptionGuards: the global instance must own an
    // ACL reference before a test-local resources object is destroyed.
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();
    StandardNpuResources res;
    // initializeTestResources calls initializeForDevice, which uses
    // DeviceScope internally, so device 0 must be current first.
    setCurrentDevice(0);
    auto holder = initializeTestResources(res);
    auto stream = holder->getDefaultStream(0);

    auto impl = std::dynamic_pointer_cast<StandardNpuResourcesImpl>(holder);
    ASSERT_NE(impl, nullptr);

    // Reject an inconsistent temporary allocation count.
    void* p1 = holder->allocMemory(tempRequest(0, stream, 1024));
    ASSERT_TRUE(impl->isTempPoolPointer(0, p1));
    impl->tempOutstandingAllocs_[0] = 0;
    EXPECT_FAISS_THROW(impl->deallocMemory(0, p1));
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);

    // Set a fixed test seed for reproducibility
    faiss::npu::setTestSeed(100);

    return RUN_ALL_TESTS();
}
