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
#include <faiss/npu/utils/Operator.h>

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

TEST(TestNpuOperator, CanConstructOpDesc) {
    // Host-only: validate descriptor creation and RAII destruction.
    faiss::npu::OpDesc desc("Add");
    const int64_t dims[1] = {8};
    desc.addInputTensorDesc(ACL_FLOAT, 1, dims, ACL_FORMAT_ND)
            .addInputTensorDesc(ACL_FLOAT, 1, dims, ACL_FORMAT_ND)
            .addOutputTensorDesc(ACL_FLOAT, 1, dims, ACL_FORMAT_ND);
}

TEST(TestNpuOperator, OpDescMoveAndAccessors) {
    const int64_t inputDims[2] = {2, 4};
    const int64_t outputDims[1] = {8};
    faiss::npu::OpDesc source("MoveOp");
    source.addInputTensorDesc(ACL_FLOAT, 2, inputDims, ACL_FORMAT_ND)
            .addOutputTensorDesc(ACL_FLOAT16, 1, outputDims, ACL_FORMAT_ND);

    faiss::npu::OpDesc moved(std::move(source));
    EXPECT_EQ(moved.opType(), "MoveOp");
    EXPECT_EQ(moved.inputDescs().size(), 1U);
    EXPECT_EQ(moved.outputDescs().size(), 1U);
    EXPECT_EQ(source.opAttr(), nullptr);

    faiss::npu::OpDesc assigned("OldOp");
    const int64_t oldDims[1] = {1};
    assigned.addInputTensorDesc(ACL_FLOAT, 1, oldDims, ACL_FORMAT_ND);
    assigned = std::move(moved);
    EXPECT_EQ(assigned.opType(), "MoveOp");
    EXPECT_EQ(assigned.inputDescs().size(), 1U);
    EXPECT_EQ(assigned.outputDescs().size(), 1U);
    EXPECT_EQ(moved.opAttr(), nullptr);

    // Self move-assignment is explicitly guarded and must preserve ownership.
    assigned = std::move(assigned);
    EXPECT_EQ(assigned.opType(), "MoveOp");
    EXPECT_EQ(assigned.inputDescs().size(), 1U);
    EXPECT_EQ(assigned.outputDescs().size(), 1U);
    EXPECT_NE(assigned.opAttr(), nullptr);
}

TEST(TestNpuOperator, OperatorMetadataAndInitExecValidation) {
    const int64_t dims[2] = {2, 4};
    faiss::npu::OpDesc desc("MetadataOp");
    desc.addInputTensorDesc(ACL_FLOAT, 2, dims, ACL_FORMAT_ND)
            .addOutputTensorDesc(ACL_FLOAT, 2, dims, ACL_FORMAT_ND);
    faiss::npu::Operator op(std::move(desc));

    EXPECT_EQ(op.getInputNumDims(0), 2U);
    EXPECT_EQ(op.getInputDim(0, 0), 2);
    EXPECT_EQ(op.getInputDim(0, 1), 4);
    EXPECT_EQ(op.getInputSizeBytes(0), 2U * 4U * sizeof(float));
    EXPECT_EQ(op.getOutputNumDims(0), 2U);
    EXPECT_EQ(op.getOutputDim(0, 0), 2);
    EXPECT_EQ(op.getOutputDim(0, 1), 4);
    EXPECT_EQ(op.getOutputSizeBytes(0), 2U * 4U * sizeof(float));

    // Exercise both sides of every index bound; the compound predicates use
    // short-circuit evaluation and need separate negative/high cases.
    for (int badIndex : std::array<int, 2>{-1, 1}) {
        SCOPED_TRACE(badIndex);
        EXPECT_FAISS_THROW(op.getInputNumDims(badIndex));
        EXPECT_FAISS_THROW(op.getInputDim(badIndex, 0));
        EXPECT_FAISS_THROW(op.getInputSizeBytes(badIndex));
        EXPECT_FAISS_THROW(op.getOutputNumDims(badIndex));
        EXPECT_FAISS_THROW(op.getOutputDim(badIndex, 0));
        EXPECT_FAISS_THROW(op.getOutputSizeBytes(badIndex));
    }
    for (int badDim : std::array<int, 2>{-1, 2}) {
        SCOPED_TRACE(badDim);
        EXPECT_FAISS_THROW(op.getInputDim(0, badDim));
        EXPECT_FAISS_THROW(op.getOutputDim(0, badDim));
    }
    // exec() before init() is rejected before any ACL kernel call.
    EXPECT_FAISS_THROW(op.exec({}, {}, nullptr));

    // init() on an op type the runtime does not know must report failure
    // rather than leaving a half-built handle behind.
    faiss::npu::OpDesc invalidOpDesc("NonExistentOpXYZ");
    faiss::npu::Operator invalidOp(std::move(invalidOpDesc));
    EXPECT_FAISS_THROW(invalidOp.init());
}

TEST(TestNpuOperator, DataBufferUsesRAII) {
    std::array<uint8_t, 16> data{};
    auto buffer = faiss::npu::makeDataBuffer(data.data(), data.size());
    ASSERT_NE(buffer, nullptr);
    EXPECT_EQ(aclGetDataBufferAddr(buffer.get()), data.data());
    EXPECT_EQ(aclGetDataBufferSize(buffer.get()), data.size());
}

class DummyDeviceTensor : public faiss::npu::DeviceTensorBase {
   public:
    void* getVoidData() const override {
        static float dummy = 0;
        return &dummy;
    }
    size_t getSizeInBytes() const override {
        return sizeof(float);
    }
};

TEST(TestNpuOperator, OpsManagerBuildsBuffersBeforeUninitializedExec) {
    faiss::npu::OpsManager mgr;
    mgr.initialize(1);
    faiss::npu::OpsMngKey key({1, 2, 3, 4});
    std::vector<std::pair<aclDataType, std::vector<int64_t>>> validIn = {
            {ACL_FLOAT, {2, 4}}};
    EXPECT_NO_THROW(mgr.resetOp("Add", 0, key, validIn, validIn, false));
    DummyDeviceTensor dummyTensor;
    EXPECT_FAISS_THROW(
            mgr.runOp(0, key, {&dummyTensor}, {&dummyTensor}, nullptr));
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    // Fixed seed per test binary.
    faiss::npu::setTestSeed(100);
    return RUN_ALL_TESTS();
}
