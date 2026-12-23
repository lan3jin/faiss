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
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/FlatOpApi.h>

#include <gtest/gtest.h>

namespace faiss {
namespace npu {
namespace {

bool allSymbolsPresent(std::initializer_list<const char*> symbols) {
    for (const char* symbol : symbols) {
        if (getOpApiFuncAddr(symbol) == nullptr) {
            return false;
        }
    }
    return true;
}

bool shouldSkip(std::initializer_list<const char*> symbols) {
    return !allSymbolsPresent(symbols);
}

} // namespace

TEST(TestNpuFlatOpApi, LoadsTopkCpuOps) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();
    if (shouldSkip(
                {"aclnnFaissTopkFlatCpuGetWorkspaceSize",
                 "aclnnFaissTopkFlatCpu"})) {
        GTEST_SKIP() << "topk flat cpu op symbols are not available in the "
                     << "current runtime environment";
    }

    const auto& ops = getFlatTopkCpuOps();
    EXPECT_NE(ops.topkFlatCpuGetWorkspaceSize, nullptr);
    EXPECT_NE(ops.topkFlatCpu, nullptr);
}

TEST(TestNpuFlatOpApi, LoadsFloatDistanceOps) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();
    if (shouldSkip(
                {"aclnnFaissDistFlatIpGetWorkspaceSize",
                 "aclnnFaissDistFlatIp",
                 "aclnnFaissDistFlatL2GetWorkspaceSize",
                 "aclnnFaissDistFlatL2"})) {
        GTEST_SKIP() << "float flat distance op symbols are not available in "
                     << "the current runtime environment";
    }

    const auto& ipOps = getFlatDistanceIPOps();
    const auto& l2Ops = getFlatDistanceL2Ops();
    EXPECT_NE(ipOps.distanceFlatIpGetWorkspaceSize, nullptr);
    EXPECT_NE(ipOps.distanceFlatIp, nullptr);
    EXPECT_NE(l2Ops.distanceFlatL2GetWorkspaceSize, nullptr);
    EXPECT_NE(l2Ops.distanceFlatL2, nullptr);
}

TEST(TestNpuFlatOpApi, LoadsInt8DistanceOps) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();
    if (shouldSkip(
                {"aclnnFaissDistFlatInt8L2GetWorkspaceSize",
                 "aclnnFaissDistFlatInt8L2",
                 "aclnnFaissDistFlatInt8CosGetWorkspaceSize",
                 "aclnnFaissDistFlatInt8Cos"})) {
        GTEST_SKIP() << "int8 flat distance op symbols are not available in "
                     << "the current runtime environment";
    }

    const auto& l2Ops = getFlatDistanceInt8L2Ops();
    const auto& cosOps = getFlatDistanceInt8CosOps();
    EXPECT_NE(l2Ops.distanceInt8FlatL2GetWorkspaceSize, nullptr);
    EXPECT_NE(l2Ops.distanceInt8FlatL2, nullptr);
    EXPECT_NE(cosOps.distanceInt8FlatCosGetWorkspaceSize, nullptr);
    EXPECT_NE(cosOps.distanceInt8FlatCos, nullptr);
}

TEST(TestNpuFlatOpApi, ComposesFunctionalGroupsForFloatAndInt8) {
    FlatTopkCpuOps topkOps{};
    FlatDistanceIPOps ipOps{};
    FlatDistanceL2Ops floatL2Ops{};
    FlatDistanceInt8L2Ops int8L2Ops{};
    FlatDistanceInt8CosOps int8CosOps{};

    FlatFloatOps floatOps = {&topkOps, &ipOps, &floatL2Ops};
    FlatInt8Ops int8Ops = {&topkOps, &int8L2Ops, &int8CosOps};

    EXPECT_EQ(floatOps.topk, &topkOps);
    EXPECT_EQ(floatOps.distanceIp, &ipOps);
    EXPECT_EQ(floatOps.distanceL2, &floatL2Ops);
    EXPECT_EQ(int8Ops.topk, &topkOps);
    EXPECT_EQ(int8Ops.distanceL2, &int8L2Ops);
    EXPECT_EQ(int8Ops.distanceCos, &int8CosOps);
}

} // namespace npu
} // namespace faiss

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    faiss::npu::setTestSeed(102);
    return RUN_ALL_TESTS();
}
