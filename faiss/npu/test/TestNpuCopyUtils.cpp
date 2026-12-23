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

#include <faiss/impl/FaissException.h>
#include <faiss/npu/StandardNpuResources.h>
#include <faiss/npu/test/TestUtils.h>
#include <faiss/npu/utils/CopyUtils.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/Float16.h>

#include <gtest/gtest.h>

#include <cstring>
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

TEST(TestNpuCopyUtils, HostHelpersHandleEmptyAndAliasedBuffers) {
    std::vector<int> source = {3, 5, 8};

    // Host conversion must preserve data and accept an empty null view.
    EXPECT_EQ(
            (toHostVector<int, 1>(
                    source.data(), nullptr, {(faiss::idx_t)source.size()})),
            source);
    EXPECT_TRUE((toHostVector<int, 1>(nullptr, nullptr, {0})).empty());

    // Same-address and zero-length copies are explicit no-ops and must not
    // invoke ACL memory-copy APIs.
    int untouched = 13;
    EXPECT_NO_THROW(fromDevice<int>(
            source.data(), source.data(), source.size(), nullptr));
    EXPECT_NO_THROW(fromDevice<int>(source.data(), &untouched, 0, nullptr));
    EXPECT_NO_THROW(toDevice<int>(
            source.data(), source.data(), source.size(), nullptr));
    EXPECT_NO_THROW(toDevice<int>(source.data(), &untouched, 0, nullptr));
    EXPECT_EQ(untouched, 13);
}

TEST(TestNpuCopyUtils, ChunkedAclHelpersValidateCapacityBeforeRuntime) {
    int source = 7;
    int destination = 0;
    constexpr size_t size = sizeof(int);

    // Empty transfers are host-side no-ops even with null pointers. A short
    // destination is rejected before aclrtMemcpy is reached.
    EXPECT_EQ(
            aclrtMemcpyChunked(nullptr, 0, nullptr, 0, ACL_MEMCPY_HOST_TO_HOST),
            ACL_SUCCESS);
    const auto shortDestination = aclrtMemcpyChunked(
            &destination, size, &source, size + 1, ACL_MEMCPY_HOST_TO_HOST);
    EXPECT_EQ(shortDestination, kAclChunkedInvalidArg);
    EXPECT_EQ(aclrtMemsetChunked(nullptr, 0, 0, 0), ACL_SUCCESS);
    EXPECT_EQ(
            aclrtMemsetChunked(&destination, size, 0, size + 1),
            kAclChunkedInvalidArg);
}

template <typename T, auto Copy>
static void checkBlockCopyHostArguments() {
    constexpr faiss::idx_t blockSize = 4;
    constexpr int dim = 2;
    const T source[2] = {};
    std::vector<std::unique_ptr<DeviceVector<T>>> blocks;
    auto copy = [&blocks](
                        faiss::idx_t size,
                        int width,
                        faiss::idx_t startId,
                        const T* src,
                        size_t elems) {
        Copy(blocks,
             size,
             width,
             startId,
             src,
             elems,
             ACL_MEMCPY_HOST_TO_DEVICE,
             nullptr);
    };

    // These checks happen before ACL memory access, so they remain valid in a
    // host-only run as well as on an NPU runner.
    EXPECT_FAISS_THROW(copy(0, dim, 0, source, 2));
    EXPECT_FAISS_THROW(copy(blockSize, 0, 0, source, 2));
    EXPECT_NO_THROW(copy(blockSize, dim, 0, nullptr, 0));
    EXPECT_FAISS_THROW(copy(blockSize, dim, 0, nullptr, 2));
    EXPECT_FAISS_THROW(copy(blockSize, dim, 0, source, 1));
    EXPECT_FAISS_THROW(copy(blockSize, dim, -blockSize, source, 2));
    EXPECT_FAISS_THROW(copy(blockSize, dim, blockSize, source, 2));

    blocks.resize(1);
    EXPECT_FAISS_THROW(copy(blockSize, dim, 0, source, 2));
}

TEST(TestNpuCopyUtils, BlockCopyValidatesHostArgumentsAcrossPrecisions) {
    checkBlockCopyHostArguments<Half, copyFp16ToBlocks>();
    checkBlockCopyHostArguments<float, copyFp32ToBlocks>();
}

TEST(TestNpuCopyUtils, HostToDeviceTemporaryAndBack) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);

    aclrtStream stream = resources->getDefaultStream(device);

    std::vector<float> hostIn(128);
    for (int i = 0; i < (int)hostIn.size(); ++i) {
        hostIn[i] = (float)i;
    }

    auto dev = toDeviceTemporary<float, 2>(
            resources.get(),
            device,
            hostIn.data(),
            stream,
            {1, (faiss::idx_t)hostIn.size()});

    std::vector<float> hostOut(hostIn.size(), -1.0f);
    fromDevice<float>(dev.data(), hostOut.data(), hostOut.size(), stream);

    ASSERT_EQ(hostOut.size(), hostIn.size());
    for (size_t i = 0; i < hostOut.size(); ++i) {
        EXPECT_FLOAT_EQ(hostOut[i], hostIn[i]);
    }
}

// Copies six dim-2 vectors into two blocks holding four vectors each:
// vectors 0..3 fill block 0 and vectors 4..5 land at the front of block 1.
// The blocks are read back and compared bitwise against the source, so a
// wrong block index or intra-block offset cannot pass. The production copy is
// a plain memcpy, which makes bitwise equality the exact contract for both
// precisions; the tail of block 1 must stay untouched.
template <typename T, auto Copy>
static void checkBlockCopyReadsBack(
        NpuResources* resources,
        aclrtStream stream,
        const std::vector<T>& host) {
    constexpr faiss::idx_t blockSize = 4;
    constexpr int dim = 2;
    const size_t blockElems = (size_t)blockSize * dim;
    ASSERT_EQ(host.size(), blockElems + (size_t)2 * dim);

    const AllocInfo alloc(
            AllocType::TemporaryMemoryBuffer, 0, MemorySpace::Device, stream);
    std::vector<std::unique_ptr<DeviceVector<T>>> blocks;
    for (int i = 0; i < 2; ++i) {
        blocks.emplace_back(
                std::make_unique<DeviceVector<T>>(resources, alloc));
        blocks.back()->resize(blockElems, stream);
        blocks.back()->setAll(T{}, stream);
    }

    ASSERT_NO_THROW(
            Copy(blocks,
                 blockSize,
                 dim,
                 0,
                 host.data(),
                 host.size(),
                 ACL_MEMCPY_HOST_TO_DEVICE,
                 stream));
    ACL_VERIFY(aclrtSynchronizeStream(stream));

    const auto block0 = blocks[0]->template copyToHost<T>(stream);
    const auto block1 = blocks[1]->template copyToHost<T>(stream);
    ASSERT_EQ(block0.size(), blockElems);
    ASSERT_EQ(block1.size(), blockElems);

    // Block 0 holds the first blockSize vectors verbatim.
    EXPECT_EQ(
            std::memcmp(block0.data(), host.data(), blockElems * sizeof(T)), 0);

    // Block 1 starts with the vectors that did not fit into block 0.
    const size_t carried = host.size() - blockElems;
    EXPECT_EQ(
            std::memcmp(
                    block1.data(),
                    host.data() + blockElems,
                    carried * sizeof(T)),
            0);

    // The remainder of block 1 was never written and still reads as zero.
    const std::vector<T> untouched(blockElems - carried, T{});
    EXPECT_EQ(
            std::memcmp(
                    block1.data() + carried,
                    untouched.data(),
                    untouched.size() * sizeof(T)),
            0);
}

TEST(TestNpuCopyUtils, CopiesAcrossBlocksInBothPrecisions) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();
    StandardNpuResources res;
    auto resources = initializeTestResources(res);
    aclrtStream stream = resources->getDefaultStream(0);

    // copyFp16ToBlocks and copyFp32ToBlocks are two separate non-template
    // production functions, so both precisions are exercised.
    std::vector<float> values(12);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = (float)(i + 1);
    }
    std::vector<Half> halfValues(values.size());
    floatToHalfArray(halfValues.data(), values.data(), values.size());

    checkBlockCopyReadsBack<Half, copyFp16ToBlocks>(
            resources.get(), stream, halfValues);
    checkBlockCopyReadsBack<float, copyFp32ToBlocks>(
            resources.get(), stream, values);
}

TEST(TestNpuCopyUtils, ExtendedToFromDeviceAndTensorOverloads) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    constexpr int device = 0;
    setCurrentDevice(device);
    resources->initializeForDevice(device);
    aclrtStream stream = resources->getDefaultStream(device);

    std::vector<float> hostIn = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> hostOut(4, 0.0f);

    // 1. toDeviceNonTemporary (both non-empty and empty)
    auto nonTemp = toDeviceNonTemporary<float, 2>(
            resources.get(), device, hostIn.data(), stream, {2, 2});
    EXPECT_EQ(nonTemp.numElements(), 4);

    auto emptyNonTemp = toDeviceNonTemporary<float, 2>(
            resources.get(), device, hostIn.data(), stream, {0, 0});
    EXPECT_EQ(emptyNonTemp.numElements(), 0);

    // 2. toDeviceTemporary (empty)
    auto emptyTemp = toDeviceTemporary<float, 2>(
            resources.get(), device, hostIn.data(), stream, {0, 0});
    EXPECT_EQ(emptyTemp.numElements(), 0);

    // 3. toHostVector (both non-empty and empty)
    auto hostVec = toHostVector<float, 2>(hostIn.data(), stream, {2, 2});
    EXPECT_EQ(hostVec.size(), 4);
    EXPECT_FLOAT_EQ(hostVec[0], 1.0f);

    auto emptyHostVec = toHostVector<float, 2>(hostIn.data(), stream, {0, 0});
    EXPECT_TRUE(emptyHostVec.empty());

    // 4. fromDevice and toDevice early returns (num == 0 or src == dst)
    fromDevice<float>(nonTemp.data(), hostOut.data(), 0, stream);
    fromDevice<float>(nonTemp.data(), nonTemp.data(), 4, stream);

    toDevice<float>(hostIn.data(), nonTemp.data(), 0, stream);
    toDevice<float>(hostIn.data(), hostIn.data(), 4, stream);

    // 5. Tensor overloads for toDevice and fromDevice
    Tensor<float, 2, true> hostTensor(hostIn.data(), {2, 2});
    DeviceTensor<float, 2, true> devTensor(
            resources.get(), makeDevAlloc(AllocType::Other, stream), {2, 2});

    toDevice(hostIn.data(), devTensor, stream);
    fromDevice(devTensor, hostOut.data(), stream);
    EXPECT_FLOAT_EQ(hostOut[0], 1.0f);
    EXPECT_FLOAT_EQ(hostOut[3], 4.0f);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    faiss::npu::setTestSeed(101);
    return RUN_ALL_TESTS();
}
