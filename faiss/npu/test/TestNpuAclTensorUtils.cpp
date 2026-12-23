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

#include <faiss/npu/test/TestUtils.h>
#include <faiss/npu/utils/AclTensorUtils.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <utility>

namespace faiss {
namespace npu {
namespace {

aclTensor* makeTestTensor(float* data, int64_t n) {
    int64_t dims[1] = {n};
    return aclCreateTensor(
            dims, 1, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, dims, 1, data);
}

} // namespace

TEST(TestNpuAclTensorUtils, GuardOwnsTensorAndSupportsMove) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    float storage[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    aclTensor* tensor = makeTestTensor(storage, 4);
    ASSERT_NE(tensor, nullptr);

    AclTensorGuard guard(tensor);
    EXPECT_TRUE(static_cast<bool>(guard));
    EXPECT_EQ(guard.get(), tensor);

    AclTensorGuard moved(std::move(guard));
    EXPECT_FALSE(static_cast<bool>(guard));
    EXPECT_EQ(guard.get(), nullptr);
    EXPECT_TRUE(static_cast<bool>(moved));
    EXPECT_EQ(moved.get(), tensor);
}

TEST(TestNpuAclTensorUtils, PutResetsAndAcceptsNewTensor) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    float storageA[2] = {1.0f, 2.0f};
    float storageB[3] = {3.0f, 4.0f, 5.0f};

    AclTensorGuard guard(makeTestTensor(storageA, 2));
    ASSERT_NE(guard.get(), nullptr);

    aclTensor* first = guard.get();

    // Self move-assignment on a NON-empty guard must keep ownership: without
    // the `this != &other` check the tensor would be destroyed and tensor_
    // left dangling.
    guard = std::move(guard);
    EXPECT_EQ(guard.get(), first);

    // put() releases the held tensor before handing out its slot.
    *guard.put() = makeTestTensor(storageB, 3);

    ASSERT_NE(guard.get(), nullptr);
    EXPECT_NE(guard.get(), first);
}

} // namespace npu
} // namespace faiss

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    faiss::npu::setTestSeed(102);
    return RUN_ALL_TESTS();
}
