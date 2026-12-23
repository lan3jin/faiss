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

#pragma once

#include <faiss/impl/FaissAssert.h>
#include <faiss/npu/NpuResources.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <gtest/gtest.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

namespace faiss {
namespace npu {

/// Skip helper for tests that require an NPU device.
/// Prints an explicit WARNING (stderr) so skipped device tests don't go
/// unnoticed.
#define FAISS_NPU_SKIP_IF_NO_DEVICE()                                                      \
    do {                                                                                   \
        if (faiss::npu::getNumDevices() == 0) {                                            \
            const ::testing::TestInfo* _ti =                                               \
                    ::testing::UnitTest::GetInstance()->current_test_info();               \
            const char* _suite =                                                           \
                    _ti ? _ti->test_suite_name() : "<unknown_suite>";                      \
            const char* _name = _ti ? _ti->name() : "<unknown_test>";                      \
            std::fprintf(                                                                  \
                    stderr,                                                                \
                    "WARNING: skipping NPU device test %s.%s (no NPU device available)\n", \
                    _suite,                                                                \
                    _name);                                                                \
            GTEST_SKIP() << "No NPU devices available";                                    \
        }                                                                                  \
    } while (false)

/// Shorthand for the throw assertion used throughout the NPU tests.
#define EXPECT_FAISS_THROW(stmt) EXPECT_THROW(stmt, faiss::FaissException)
#define ASSERT_FAISS_THROW(stmt) ASSERT_THROW(stmt, faiss::FaissException)

/// Skip helper for tests that need more than one NPU device.
#define FAISS_NPU_SKIP_IF_FEWER_DEVICES(count)            \
    do {                                                  \
        if (faiss::npu::getNumDevices() < (count)) {      \
            GTEST_SKIP() << "Need at least " #count       \
                         << " NPU devices for this test"; \
        }                                                 \
    } while (false)

/// Obtain and initialize device 0's delegate; the caller still owns its
/// provider.
inline std::shared_ptr<NpuResources> initializeTestResources(
        NpuResourcesProvider& provider) {
    auto resources = provider.getResources();
    resources->initializeForDevice(0);
    return resources;
}

/// Fills `values` with ((i * mul + add) % mod) / mod: a deterministic,
/// non-constant pattern whose coordinates stay in [0, 1).
inline void fillRatio(
        std::vector<float>& values,
        size_t mul,
        size_t mod,
        size_t add = 0) {
    ASSERT_NE(mod, 0u);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>((i * mul + add) % mod) /
                static_cast<float>(mod);
    }
}

/// Fills `values` with ((i % mod) + 1) * scale.
inline void fillScaled(std::vector<float>& values, size_t mod, float scale) {
    ASSERT_NE(mod, 0u);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>((i % mod) + 1) * scale;
    }
}

/// Fills `values` with libc rand() / RAND_MAX (not randVecs' seed).
inline void fillRand(std::vector<float>& values) {
    for (float& value : values) {
        value = static_cast<float>(rand()) / RAND_MAX;
    }
}

/// Every element is a finite float.
inline void expectAllFinite(const std::vector<float>& values) {
    for (float value : values) {
        EXPECT_TRUE(std::isfinite(value));
    }
}

/// Every label is a real id below `count`, and its distance is finite.
template <typename T>
inline void expectLabelsInRange(
        const std::vector<T>& labels,
        const std::vector<float>& distances,
        T count) {
    ASSERT_EQ(labels.size(), distances.size());
    for (size_t i = 0; i < labels.size(); ++i) {
        EXPECT_GE(labels[i], 0);
        EXPECT_LT(labels[i], count);
        EXPECT_TRUE(std::isfinite(distances[i]));
    }
}

/// Generates and displays a new seed for the test
void newTestSeed();

/// Uses an explicit seed for the test
void setTestSeed(long seed);

/// Returns the relative error in difference between a and b
/// (|a - b| / (0.5 * (|a| + |b|))
float relativeError(float a, float b);

/// Generates a random integer in the range [a, b]
int randVal(int a, int b);

/// Generates a random bool
bool randBool();

/// Select a random value from the given list of values provided as an
/// initializer_list
template <typename T>
T randSelect(std::initializer_list<T> vals) {
    FAISS_ASSERT(vals.size() > 0);
    int sel = randVal(0, static_cast<int>(vals.size()) - 1);
    int i = 0;
    for (auto v : vals) {
        if (i++ == sel) {
            return v;
        }
    }

    // should not get here
    return *vals.begin();
}

/// Generates a collection of random vectors in the range [0, 1]
std::vector<float> randVecs(size_t num, size_t dim);

/// Generates a collection of random bit vectors
std::vector<unsigned char> randBinaryVecs(size_t num, size_t dim);

} // namespace npu
} // namespace faiss
