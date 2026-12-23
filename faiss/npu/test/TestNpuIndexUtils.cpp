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
#include <faiss/npu/impl/IndexUtils.h>
#include <faiss/npu/test/TestUtils.h>
#include <faiss/npu/utils/MathUtils.h>

#include <acl/acl.h>
#include <gtest/gtest.h>

#include <limits>

TEST(TestNpuIndexUtils, ValidateKSelect) {
    // valid
    EXPECT_NO_THROW(faiss::npu::validateKSelect(1));
    EXPECT_NO_THROW(
            faiss::npu::validateKSelect(faiss::npu::getMaxKSelection()));

    // invalid
    EXPECT_THROW(faiss::npu::validateKSelect(0), faiss::FaissException);
    EXPECT_THROW(
            faiss::npu::validateKSelect(faiss::npu::getMaxKSelection() + 1),
            faiss::FaissException);
}

TEST(TestNpuIndexUtils, ValidateNProbe) {
    EXPECT_NO_THROW(faiss::npu::validateNProbe(1));
    EXPECT_NO_THROW(faiss::npu::validateNProbe(faiss::npu::getMaxKSelection()));
    EXPECT_THROW(faiss::npu::validateNProbe(0), faiss::FaissException);
    EXPECT_THROW(
            faiss::npu::validateNProbe(
                    static_cast<std::size_t>(faiss::npu::getMaxKSelection()) +
                    1),
            faiss::FaissException);
}

TEST(TestNpuIndexUtils, ShapeSizeAndArithmeticHelpers) {
    EXPECT_EQ(faiss::npu::GetShapeSize({}), 1);
    EXPECT_EQ(faiss::npu::GetShapeSize({2, 3, 4}), 24);

    using namespace faiss::npu::utils;

    EXPECT_EQ(divDown(7, 3), 2);
    EXPECT_EQ(divDown(7, 0), std::numeric_limits<int>::max());
    EXPECT_EQ(divUp(7, 3), 3);
    EXPECT_EQ(divUp(7, 0), std::numeric_limits<int>::max());
    EXPECT_EQ(mod(7, 3), 1);
    EXPECT_EQ(mod(7, 0), 7);
    EXPECT_EQ(roundDown(7, 3), 6);
    EXPECT_EQ(roundUp(7, 3), 9);
    EXPECT_TRUE(isPowerOf2(8));
    EXPECT_FALSE(isPowerOf2(7));
    EXPECT_EQ(nextHighestPowerOf2(0U), 1U);
    EXPECT_EQ(nextHighestPowerOf2(8U), 16U);
    EXPECT_EQ(nextHighestPowerOf2(9U), 16U);
}

// Only coverage of CreateAclTensorFromDevice in this binary: it checks the
// derived row-major strides path and the success return code.
TEST(TestNpuIndexUtils, CreateAclTensorFromDeviceHelper) {
    float dummy[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    aclTensor* tensor = nullptr;
    int ret = faiss::npu::CreateAclTensorFromDevice(
            dummy, {2, 2}, ACL_FLOAT, &tensor);
    EXPECT_EQ(ret, 0);
    EXPECT_NE(tensor, nullptr);
    if (tensor) {
        aclDestroyTensor(tensor);
    }
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
