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
 * Unit tests for faiss::npu::Tensor (host-side view + shape/stride metadata).
 *
 * These tests do NOT require an NPU device.
 */

#include <faiss/npu/utils/Tensor.h>

#include <gtest/gtest.h>

#include <array>
#include <vector>

using namespace faiss::npu;

TEST(TestNpuTensor, DefaultConstructor) {
    Tensor<float, 2, true> t;
    EXPECT_EQ(t.data(), nullptr);
    EXPECT_EQ(t.getSize(0), 0);
    EXPECT_EQ(t.getSize(1), 0);
    EXPECT_EQ(t.numElements(), 0);
    // A default-constructed higher-rank tensor with size==0 and stride==1 is
    // not considered contiguous by our contiguity rules.
    EXPECT_FALSE(t.isContiguous());
}

TEST(TestNpuTensor, DefaultConstructor1DIsContiguous) {
    Tensor<float, 1, true> t;
    EXPECT_EQ(t.data(), nullptr);
    EXPECT_EQ(t.getSize(0), 0);
    EXPECT_EQ(t.numElements(), 0);
    EXPECT_TRUE(t.isContiguous());
}

TEST(TestNpuTensor, SizesAndStridesConstructor) {
    std::array<float, 6> buf{};
    faiss::idx_t sizes[2] = {2, 3};
    faiss::idx_t strides[2] = {3, 1};

    // Note: inner-contiguous tensors do not allow explicit stride construction.
    // Use InnerContig=false when testing the explicit stride constructor.
    Tensor<float, 2, false> t(buf.data(), sizes, strides);
    EXPECT_EQ(t.data(), buf.data());
    EXPECT_EQ(t.getSize(0), 2);
    EXPECT_EQ(t.getSize(1), 3);
    EXPECT_EQ(t.getStride(0), 3);
    EXPECT_EQ(t.getStride(1), 1);
    EXPECT_EQ(t.numElements(), 6);
    EXPECT_TRUE(t.isContiguous());
}

TEST(TestNpuTensor, SetSizeRecomputesContiguousStrides) {
    std::array<float, 12> buf{};
    faiss::idx_t sizes[2] = {3, 4};
    Tensor<float, 2, true> t(buf.data(), sizes);

    // Change shape to 2x6
    faiss::idx_t newSizes[2] = {2, 6};
    t.setSize(newSizes);

    EXPECT_EQ(t.getSize(0), 2);
    EXPECT_EQ(t.getSize(1), 6);
    EXPECT_EQ(t.getStride(1), 1);
    EXPECT_EQ(t.getStride(0), 6);
    EXPECT_TRUE(t.isContiguous());
}

TEST(TestNpuTensor, SetSizeAndStrideNonContiguous) {
    // Create a non-contiguous view over a larger buffer (like a column slice)
    std::array<float, 16> buf{};
    faiss::idx_t sizes[2] = {4, 2};
    faiss::idx_t strides[2] = {
            4, 2}; // step 2 in the inner dimension => non-contiguous

    Tensor<float, 2, false> t(buf.data(), sizes, strides);
    EXPECT_EQ(t.getSize(0), 4);
    EXPECT_EQ(t.getSize(1), 2);
    EXPECT_EQ(t.getStride(0), 4);
    EXPECT_EQ(t.getStride(1), 2);
    EXPECT_FALSE(t.isContiguous());

    // Update to another non-contiguous layout
    faiss::idx_t sizes2[2] = {2, 3};
    faiss::idx_t strides2[2] = {8, 2};
    t.setSizeAndStride(sizes2, strides2);
    EXPECT_EQ(t.getSize(0), 2);
    EXPECT_EQ(t.getSize(1), 3);
    EXPECT_EQ(t.getStride(0), 8);
    EXPECT_EQ(t.getStride(1), 2);
}

TEST(TestNpuTensor, Indexing1DContiguousReadWrite) {
    std::array<int, 5> buf{{0, 0, 0, 0, 0}};
    faiss::idx_t sizes[1] = {5};
    Tensor<int, 1, true> t(buf.data(), sizes);

    t[2] = 123;
    EXPECT_EQ(t[2], 123);
    EXPECT_EQ(buf[2], 123);
}

TEST(TestNpuTensor, SubTensorIndexing2D) {
    // 2x3 matrix in row-major
    std::array<float, 6> buf{{0, 1, 2, 3, 4, 5}};
    faiss::idx_t sizes[2] = {2, 3};
    Tensor<float, 2, true> t(buf.data(), sizes);

    // Row 1 should be {3,4,5}
    auto row1 = t[(faiss::idx_t)1];
    EXPECT_EQ(row1.getSize(0), 3);
    EXPECT_EQ(row1.getStride(0), 1);
    EXPECT_FLOAT_EQ(row1[(faiss::idx_t)0], 3.0f);
    EXPECT_FLOAT_EQ(row1[(faiss::idx_t)1], 4.0f);
    EXPECT_FLOAT_EQ(row1[(faiss::idx_t)2], 5.0f);
}

TEST(TestNpuTensor, CopyToAndCopyToHost) {
    std::array<float, 6> srcBuf{{0, 1, 2, 3, 4, 5}};
    std::array<float, 6> dstBuf{{-1, -1, -1, -1, -1, -1}};
    faiss::idx_t sizes[2] = {2, 3};

    Tensor<float, 2, true> src(srcBuf.data(), sizes);
    Tensor<float, 2, true> dst(dstBuf.data(), sizes);

    src.copyTo(dst);
    for (int i = 0; i < 6; ++i) {
        EXPECT_FLOAT_EQ(dstBuf[i], srcBuf[i]);
    }

    auto host = src.copyToHost();
    ASSERT_EQ(host.size(), 6);
    for (int i = 0; i < 6; ++i) {
        EXPECT_FLOAT_EQ(host[(size_t)i], srcBuf[(size_t)i]);
    }
}

TEST(TestNpuTensor, IsSameChecksDataShapeAndStride) {
    std::array<float, 8> buf{};

    Tensor<float, 2, false> sameA(buf.data(), {2, 3}, {3, 1});
    Tensor<float, 2, false> sameB(buf.data(), {2, 3}, {3, 1});
    EXPECT_TRUE(sameA.isSame(sameB));

    // A different base pointer is not the same tensor even when metadata
    // matches.
    Tensor<float, 2, false> differentData(buf.data() + 1, {2, 3}, {3, 1});
    EXPECT_FALSE(sameA.isSame(differentData));

    // isSame() rejects on size or stride inside one combined condition, so
    // each is varied on its own here: differentSize keeps sameA's strides and
    // differentStride keeps sameA's sizes.
    Tensor<float, 2, false> differentSize(buf.data(), {1, 3}, {3, 1});
    EXPECT_FALSE(sameA.isSame(differentSize));
    Tensor<float, 2, false> differentStride(buf.data(), {2, 3}, {4, 1});
    EXPECT_FALSE(sameA.isSame(differentStride));
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
