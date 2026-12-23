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
 * Tests for L2NormCalculator (per-row sum of squares, no sqrt)
 */

// clang-format off
#include <faiss/Index.h>
#include <faiss/impl/FaissException.h>
#include <faiss/npu/utils/L2Norm.h>
#include <faiss/npu/utils/CopyUtils.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/StandardNpuResources.h>
#include <faiss/npu/NpuResources.h>
#include <faiss/npu/test/TestUtils.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>
#include <random>

using namespace faiss::npu;
using faiss::idx_t;

// CPU reference: per-row sum of squares
static void sumSquaresPerRowCPU(
        const float* input,
        idx_t m,
        idx_t k,
        std::vector<float>& output) {
    output.resize(m);
    for (idx_t i = 0; i < m; ++i) {
        float s = 0.0f;
        for (idx_t j = 0; j < k; ++j) {
            float v = input[i * k + j];
            s += v * v;
        }
        output[i] = s;
    }
}

TEST(TestNpuL2Norm, BasicComputeFloat) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    aclrtStream stream = resources->getDefaultStream(device);

    const idx_t m = 4;
    const idx_t k = 2;
    std::vector<float> inputHost = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<float> expected = {1.0f, 13.0f, 41.0f, 85.0f};

    auto inputDev = toDeviceTemporary<float, 2>(
            resources.get(), device, inputHost.data(), stream, {m, k});
    DeviceTensor<float, 1> outputDev(
            resources.get(), makeTempAlloc(AllocType::Other, stream), {m});

    L2NormCalculator calc(resources.get(), device);
    ASSERT_TRUE(calc.compute(inputDev, outputDev, stream, true));

    std::vector<float> outputHost(m);
    fromDevice(outputDev.data(), outputHost.data(), (size_t)m, stream);

    const float tol = 1e-5f;
    for (idx_t i = 0; i < m; ++i) {
        EXPECT_NEAR(outputHost[i], expected[i], tol)
                << "row " << i << " expected " << expected[i] << " got " << outputHost[i];
    }
}

TEST(TestNpuL2Norm, RandomShapesFloat) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    int device = 0;
    setCurrentDevice(device);
    aclrtStream stream = resources->getDefaultStream(device);

    std::vector<std::pair<idx_t, idx_t>> shapes = {{8, 16}, {64, 128}, {256, 64}};
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    L2NormCalculator calc(resources.get(), device);

    for (const auto& p : shapes) {
        idx_t m = p.first;
        idx_t k = p.second;
        std::vector<float> inputHost(m * k);
        for (size_t i = 0; i < inputHost.size(); ++i) {
            inputHost[i] = dist(gen);
        }

        std::vector<float> expected;
        sumSquaresPerRowCPU(inputHost.data(), m, k, expected);

        auto inputDev = toDeviceTemporary<float, 2>(
                resources.get(), device, inputHost.data(), stream, {m, k});
        DeviceTensor<float, 1> outputDev(
                resources.get(), makeTempAlloc(AllocType::Other, stream), {m});

        ASSERT_TRUE(calc.compute(inputDev, outputDev, stream, true));

        std::vector<float> outputHost(m);
        fromDevice(outputDev.data(), outputHost.data(), (size_t)m, stream);

        const float absTol = 1e-5f;
        const float relTol = 1e-4f;
        for (idx_t i = 0; i < m; ++i) {
            float ref = std::max(std::abs(expected[i]), 1e-6f);
            float err = std::abs(outputHost[i] - expected[i]);
            EXPECT_TRUE(err <= absTol || (err / ref) <= relTol)
                    << "m=" << m << " k=" << k << " row " << i
                    << " expected " << expected[i] << " got " << outputHost[i];
        }
    }
}

// clang-format on
TEST(TestNpuL2Norm, ValidatesResourcesAndOutputShape) {
    EXPECT_FAISS_THROW(L2NormCalculator(nullptr, 0));

    FAISS_NPU_SKIP_IF_NO_DEVICE();
    StandardNpuResources resources;
    auto provider = initializeTestResources(resources);
    // The documented default deviceId (-1) resolves to the current device.
    setCurrentDevice(0);
    EXPECT_NO_THROW(L2NormCalculator(provider.get(), -1));
    auto stream = provider->getDefaultStream(0);
    const auto alloc = makeDevAlloc(AllocType::Other, stream);
    DeviceTensor<float, 2, true> input(provider.get(), alloc, {2, 3});
    // compute() requires output.getSize(0) == input rows; a 1-element output
    // for a 2-row input must throw before any ACL call.
    DeviceTensor<float, 1, true> wrongOutput(provider.get(), alloc, {1});
    L2NormCalculator calculator(provider.get(), 0);
    EXPECT_FAISS_THROW(calculator.compute(input, wrongOutput, stream, false));
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
