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
#include <faiss/npu/test/TestUtils.h>
#include <faiss/npu/utils/OpManager.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

// OpsMngKey currently treats a prefix and the longer key as equivalent.
// This documents the existing comparator limitation; correcting it requires
// updating the comparator and these regression expectations together.
TEST(TestNpuOpManager, KeyPrefixAliasingIsAKnownLimitation) {
    const faiss::npu::OpsMngKey first({1, 2});
    const faiss::npu::OpsMngKey greaterFirst({2});
    const faiss::npu::OpsMngKey greaterSecond({1, 3});
    const faiss::npu::OpsMngKey equal({1, 2});
    const faiss::npu::OpsMngKey prefix({1});

    EXPECT_TRUE(first < greaterFirst);
    EXPECT_FALSE(greaterFirst < first);
    EXPECT_TRUE(first < greaterSecond);
    EXPECT_FALSE(greaterSecond < first);
    EXPECT_FALSE(first < equal);
    EXPECT_FALSE(equal < first);
    // Known defect: {1} and {1, 2} alias each other in the registry map.
    EXPECT_FALSE(first < prefix);
    EXPECT_FALSE(prefix < first);
}
TEST(TestNpuOpManager, CanRegisterOpWithoutInit) {
    faiss::npu::OpsManager mgr;
    mgr.initialize(1);

    faiss::npu::OpsMngKey key({8, 16});

    std::vector<std::pair<aclDataType, std::vector<int64_t>>> input = {
            {ACL_FLOAT, {8}},
            {ACL_FLOAT, {8}},
    };
    std::vector<std::pair<aclDataType, std::vector<int64_t>>> output = {
            {ACL_FLOAT, {8}},
    };

    // initNow=false so this remains a host-only wiring test.
    mgr.resetOp("Add", 0, key, input, output, /*initNow=*/false);
    auto& m = mgr.getOps(0);
    EXPECT_TRUE(m.find(key) != m.end());
}

TEST(TestNpuOpManager, ValidatesGroupsAndDescriptors) {
    faiss::npu::OpsManager mgr;
    mgr.initialize(1);

    faiss::npu::OpsMngKey key({1});
    const std::vector<std::pair<aclDataType, std::vector<int64_t>>> empty;
    const std::vector<std::pair<aclDataType, std::vector<int64_t>>> valid = {
            {ACL_FLOAT, {1}},
    };
    const std::vector<std::pair<aclDataType, std::vector<int64_t>>> emptyDims =
            {{ACL_FLOAT, {}}};

    EXPECT_FAISS_THROW(mgr.getOps(-1));
    EXPECT_FAISS_THROW(mgr.getOps(1));
    EXPECT_FAISS_THROW(mgr.resetOp("Invalid", -1, key, valid, valid, false));
    EXPECT_FAISS_THROW(mgr.resetOp("Invalid", 1, key, valid, valid, false));
    EXPECT_FAISS_THROW(
            mgr.resetOp("InvalidInput", 0, key, emptyDims, valid, false));
    EXPECT_FAISS_THROW(
            mgr.resetOp("InvalidOutput", 0, key, valid, emptyDims, false));
    // Empty input/output descriptor lists are accepted when initNow=false;
    // verify that resetOp preserves this host-side registration contract.
    faiss::npu::OpsMngKey noInputKey({2});
    faiss::npu::OpsMngKey noOutputKey({3});
    EXPECT_NO_THROW(
            mgr.resetOp("NoInputs", 0, noInputKey, empty, valid, false));
    EXPECT_NO_THROW(
            mgr.resetOp("NoOutputs", 0, noOutputKey, valid, empty, false));
    auto& ops = mgr.getOps(0);
    EXPECT_TRUE(ops.find(noInputKey) != ops.end());
    EXPECT_TRUE(ops.find(noOutputKey) != ops.end());

    // Registered-but-uninitialized operators reach Operator::exec and reject
    // execution before any ACL kernel call.
    EXPECT_FAISS_THROW(mgr.runOp(0, noOutputKey, {}, {}, nullptr));

    faiss::npu::OpsMngKey inputNullKey({4});
    faiss::npu::OpsMngKey outputNullKey({5});
    mgr.resetOp("InputNull", 0, inputNullKey, valid, empty, false);
    mgr.resetOp("OutputNull", 0, outputNullKey, empty, valid, false);
    EXPECT_FAISS_THROW(mgr.runOp(0, inputNullKey, {nullptr}, {}, nullptr));
    EXPECT_FAISS_THROW(mgr.runOp(0, outputNullKey, {}, {nullptr}, nullptr));

    faiss::npu::OpsMngKey nullOperatorKey({6});
    ops[nullOperatorKey] = std::unique_ptr<faiss::npu::Operator>();
    EXPECT_FAISS_THROW(mgr.runOp(0, nullOperatorKey, {}, {}, nullptr));

    EXPECT_FAISS_THROW(mgr.runOp(-1, key, {}, {}, nullptr));
    EXPECT_FAISS_THROW(mgr.runOp(1, key, {}, {}, nullptr));
    EXPECT_FAISS_THROW(mgr.runOp(0, key, {}, {}, nullptr));

    mgr.uninitialize();
    EXPECT_FAISS_THROW(mgr.getOps(0));
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    // Fixed seed per test binary.
    faiss::npu::setTestSeed(100);
    return RUN_ALL_TESTS();
}
