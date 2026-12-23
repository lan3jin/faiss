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

#include <faiss/IndexFlat.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/npu/NpuCloner.h>
#include <faiss/npu/NpuIndexCagra.h>
#include <faiss/npu/StandardNpuResources.h>
#include <faiss/npu/test/TestUtils.h>
#include <gtest/gtest.h>

#include <acl/acl_rt.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace faiss {
namespace npu {

namespace {

template <typename Call>
void expectErrorDetails(
        Call call,
        std::initializer_list<std::string> expected) {
    try {
        call();
        FAIL() << "Expected a catchable FaissException";
    } catch (const FaissException& error) {
        const std::string message = error.what();
        for (const auto& text : expected) {
            EXPECT_NE(message.find(text), std::string::npos) << message;
        }
    }
}

std::unique_ptr<IndexHNSWCagra> cpuGraph(idx_t count, int dim, size_t degree) {
    auto index = std::make_unique<IndexHNSWCagra>(dim, degree / 2);
    const auto data = randVecs(count, dim);
    index->storage->add(count, data.data());
    index->ntotal = count;
    index->is_trained = true;
    index->hnsw.prepare_level_tab(count, false);
    for (idx_t row = 0; row < count; ++row) {
        size_t begin = 0, end = 0;
        index->hnsw.neighbor_range(row, 0, &begin, &end);
        FAISS_THROW_IF_NOT(end - begin >= degree);
        for (size_t rank = 0; rank < degree; ++rank) {
            index->hnsw.neighbors[begin + rank] = (row + rank + 1) % count;
        }
    }
    return index;
}

void expectValidGraph(
        const std::vector<idx_t>& graph,
        idx_t count,
        size_t degree) {
    ASSERT_EQ(graph.size(), static_cast<size_t>(count) * degree);
    for (idx_t row = 0; row < count; ++row) {
        SCOPED_TRACE(row);
        std::vector<bool> seen(count, false);
        for (size_t rank = 0; rank < degree; ++rank) {
            const idx_t node = graph[static_cast<size_t>(row) * degree + rank];
            ASSERT_GE(node, 0);
            ASSERT_LT(node, count);
            EXPECT_NE(node, row);
            EXPECT_FALSE(seen[node]);
            seen[node] = true;
        }
    }
}

void expectValidResults(
        const std::vector<float>& data,
        int dim,
        idx_t queryCount,
        idx_t topK,
        const std::vector<float>& distances,
        const std::vector<idx_t>& labels) {
    const idx_t count = data.size() / dim;
    ASSERT_EQ(labels.size(), static_cast<size_t>(queryCount * topK));
    ASSERT_EQ(distances.size(), labels.size());
    for (idx_t query = 0; query < queryCount; ++query) {
        SCOPED_TRACE(query);
        std::vector<bool> seen(count, false);
        for (idx_t rank = 0; rank < topK; ++rank) {
            const size_t offset = query * topK + rank;
            const idx_t label = labels[offset];
            ASSERT_GE(label, 0);
            ASSERT_LT(label, count);
            EXPECT_FALSE(seen[label]);
            seen[label] = true;
            EXPECT_TRUE(std::isfinite(distances[offset]));
            if (rank > 0) {
                EXPECT_LE(distances[offset - 1], distances[offset]);
            }
        }
    }
}

} // namespace

TEST(TestCagraHost, ConfigurationDefaults) {
    const NpuIndexCagraConfig config;
    EXPECT_EQ(config.device, 0);
    EXPECT_EQ(config.intermediate_graph_degree, 128U);
    EXPECT_EQ(config.graph_degree, 64U);
    EXPECT_EQ(config.nn_descent_niter, 20U);
    EXPECT_FLOAT_EQ(config.termination_threshold, 0.0001F);
    EXPECT_TRUE(config.guarantee_connectivity);
    EXPECT_FALSE(config.verbose);
}

TEST(TestCagraHost, NullResourcesAreRejectedByAllConstructorOverloads) {
    struct EmptyProvider : NpuResourcesProvider {
        std::shared_ptr<NpuResources> getResources() override {
            return {};
        }
    } provider;
    const std::shared_ptr<NpuResources> missing;
    IndexHNSWCagra cpu(64, 32);
    EXPECT_FAISS_THROW(NpuIndexCagra(missing, 64));
    EXPECT_FAISS_THROW(NpuIndexCagra(missing, &cpu));
    EXPECT_FAISS_THROW(NpuIndexCagra(&provider, 64));
    EXPECT_FAISS_THROW(NpuIndexCagra(&provider, &cpu));
    auto* nullProvider = static_cast<NpuResourcesProvider*>(nullptr);
    expectErrorDetails(
            [&] { NpuIndexCagra index(nullProvider, 64); },
            {"resource provider", "must not be null"});
    expectErrorDetails(
            [&] { NpuIndexCagra index(nullProvider, &cpu); },
            {"resource provider", "must not be null"});
}

TEST(TestCagraHost, EmptyImplementationResetPreservesConfiguration) {
    CagraBuildConfig config;
    config.graphDegree = 128;
    Cagra index(nullptr, 0, 64, config);
    for (int repeat = 0; repeat < 2; ++repeat) {
        EXPECT_EQ(index.size(), 0);
        EXPECT_TRUE(index.dataset().empty());
        EXPECT_TRUE(index.graph().empty());
        EXPECT_EQ(index.graphDegree(), 128U);
        index.reset();
    }
}

TEST(TestCagraHost, MissingResourcesFailBeforeReadingBuildOrLoadBuffers) {
    Cagra index(nullptr, 0, 64, {});
    float value = 0;
    uint32_t node = 0;
    EXPECT_FAISS_THROW(index.build(256, &value));
    EXPECT_FAISS_THROW(index.load(256, &value, &node, 64));
    EXPECT_EQ(index.size(), 0);
}

class CagraDeviceTest : public ::testing::Test {
   protected:
    void SetUp() override {
        FAISS_NPU_SKIP_IF_NO_DEVICE();
        const char* deviceId = std::getenv("CAGRA_DEVICE_ID");
        device_ = deviceId == nullptr ? 0 : std::atoi(deviceId);
        resources_ = std::make_unique<StandardNpuResources>();
    }

    NpuIndexCagraConfig config() const {
        NpuIndexCagraConfig result;
        result.device = device_;
        result.nn_descent_niter = 4;
        return result;
    }

    int device_ = 0;
    std::unique_ptr<StandardNpuResources> resources_;
};

// Validation and CPU graph conversion do not execute A5 custom kernels.
using TestCagraValidation = CagraDeviceTest;

class TestNpuCagra : public CagraDeviceTest {
   protected:
    void SetUp() override {
        CagraDeviceTest::SetUp();
        if (HasFatalFailure() || IsSkipped()) {
            return;
        }
        DeviceScope scope(device_);
        const char* soc = aclrtGetSocName();
        ASSERT_NE(soc, nullptr) << "Cannot query the CAGRA test device SoC";
        ASSERT_STRNE(soc, "") << "CAGRA test device SoC is empty";
        if (std::string(soc).rfind("Ascend950", 0) != 0) {
            GTEST_SKIP() << "CAGRA kernels support Ascend950 only; device "
                         << device_ << " reports " << soc;
        }
    }
};

TEST_F(TestCagraValidation, RejectsInvalidConstructorConfiguration) {
    EXPECT_FAISS_THROW(NpuIndexCagra(
            std::shared_ptr<NpuResources>(), 64, METRIC_L2, config()));
    EXPECT_FAISS_THROW(NpuIndexCagra(
            resources_.get(), 64, METRIC_INNER_PRODUCT, config()));
    if (std::numeric_limits<size_t>::max() >
        std::numeric_limits<uint32_t>::max()) {
        const size_t overflow =
                static_cast<size_t>(std::numeric_limits<uint32_t>::max()) + 1;
        for (int field = 0; field < 3; ++field) {
            auto invalid = config();
            if (field == 0) {
                invalid.intermediate_graph_degree = overflow;
            } else if (field == 1) {
                invalid.graph_degree = overflow;
            } else {
                invalid.nn_descent_niter = overflow;
            }
            EXPECT_FAISS_THROW(
                    NpuIndexCagra(resources_.get(), 64, METRIC_L2, invalid));
        }
    }
}

TEST_F(TestCagraValidation, InvalidDeviceReportsValueAndRangeWithoutAborting) {
    auto invalid = config();
    invalid.device = getNumDevices();
    expectErrorDetails(
            [&] {
                NpuIndexCagra index(resources_.get(), 128, METRIC_L2, invalid);
            },
            {"device=" + std::to_string(invalid.device),
             "[0, " + std::to_string(invalid.device - 1) + "]"});
    NpuIndexCagra valid(resources_.get(), 128, METRIC_L2, config());
    EXPECT_FALSE(valid.is_trained);
    EXPECT_EQ(valid.ntotal, 0);
    invalid.device = -1;
    expectErrorDetails(
            [&] {
                NpuIndexCagra negative(
                        resources_.get(), 128, METRIC_L2, invalid);
            },
            {"device=-1", "nonnegative"});
}

TEST_F(TestCagraValidation, BuildErrorsReportValuesAndSupportedRanges) {
    const std::vector<float> data(256 * 128, 0.0F);
    NpuIndexCagra small(resources_.get(), 128, METRIC_L2, config());
    expectErrorDetails(
            [&] { small.train(10, data.data()); },
            {"n=10", "intermediate_graph_degree=128", "minimum n=129"});
    NpuIndexCagra dimension(resources_.get(), 100, METRIC_L2, config());
    expectErrorDetails(
            [&] { dimension.train(256, data.data()); },
            {"dim=100", "{64, 128, 256, 512, 1024, 1536, 3072}"});
    auto invalid = config();
    invalid.graph_degree = 96;
    NpuIndexCagra degree(resources_.get(), 128, METRIC_L2, invalid);
    expectErrorDetails(
            [&] { degree.train(256, data.data()); },
            {"graph_degree=96", "{64, 128}"});
    invalid = config();
    invalid.intermediate_graph_degree = 129;
    NpuIndexCagra intermediate(resources_.get(), 128, METRIC_L2, invalid);
    expectErrorDetails(
            [&] { intermediate.train(256, data.data()); },
            {"intermediate_graph_degree=129", "<= 128"});
    invalid = config();
    invalid.nn_descent_niter = 0;
    NpuIndexCagra iterations(resources_.get(), 128, METRIC_L2, invalid);
    expectErrorDetails(
            [&] { iterations.train(256, data.data()); },
            {"nn_descent_niter=0", "[1, 4294967295]"});
    invalid = config();
    invalid.termination_threshold = 2;
    NpuIndexCagra threshold(resources_.get(), 128, METRIC_L2, invalid);
    expectErrorDetails(
            [&] { threshold.train(256, data.data()); },
            {"termination_threshold=2", "[0, 1]"});
    expectErrorDetails(
            [&] { small.train(256, nullptr); },
            {"training data x", "must not be null"});
    EXPECT_FALSE(small.is_trained);
    EXPECT_EQ(small.ntotal, 0);
}

TEST_F(TestCagraValidation, RejectsInvalidTrainingData) {
    NpuIndexCagra index(resources_.get(), 64, METRIC_L2, config());
    // The count is rejected before the scalar can be consumed as a dataset.
    const float value = 0.0F;
    for (idx_t count : {-1, 0, 1, 128}) {
        EXPECT_FAISS_THROW(index.train(count, &value));
    }
    EXPECT_FAISS_THROW(index.train(
            static_cast<idx_t>(std::numeric_limits<int32_t>::max()) + 1,
            &value));
    EXPECT_FAISS_THROW(index.add(256, nullptr));
    EXPECT_FALSE(index.is_trained);
    EXPECT_EQ(index.ntotal, 0);
}

TEST_F(TestCagraValidation, RejectsInvalidBuildConfiguration) {
    const float value = 0.0F;
    for (int dim : {0, 100, 3073}) {
        NpuIndexCagra index(resources_.get(), dim, METRIC_L2, config());
        EXPECT_FAISS_THROW(index.train(256, &value));
    }
    for (size_t intermediate : {0U, 32U, 129U}) {
        auto invalid = config();
        invalid.intermediate_graph_degree = intermediate;
        NpuIndexCagra index(resources_.get(), 64, METRIC_L2, invalid);
        EXPECT_FAISS_THROW(index.train(256, &value));
    }
    for (size_t degree : {0U, 32U, 96U, 129U}) {
        auto invalid = config();
        invalid.graph_degree = degree;
        NpuIndexCagra index(resources_.get(), 64, METRIC_L2, invalid);
        EXPECT_FAISS_THROW(index.train(256, &value));
    }
    auto invalid = config();
    invalid.nn_descent_niter = 0;
    NpuIndexCagra index(resources_.get(), 64, METRIC_L2, invalid);
    EXPECT_FAISS_THROW(index.train(256, &value));
    for (float threshold :
         {-0.1F,
          1.1F,
          std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::quiet_NaN()}) {
        invalid = config();
        invalid.termination_threshold = threshold;
        NpuIndexCagra invalidIndex(resources_.get(), 64, METRIC_L2, invalid);
        EXPECT_FAISS_THROW(invalidIndex.train(256, &value));
    }
}

TEST_F(TestCagraValidation, LoadValidatesInputsAndPreservesStateOnFailure) {
    constexpr idx_t count = 129;
    constexpr int dim = 64;
    constexpr uint32_t degree = 64;
    const auto resources = resources_->getResources();
    auto data = randVecs(count, dim);
    std::vector<uint32_t> graph(count * degree);
    for (idx_t row = 0; row < count; ++row) {
        for (uint32_t rank = 0; rank < degree; ++rank) {
            graph[row * degree + rank] = (row + rank + 1) % count;
        }
    }
    Cagra noResources(nullptr, device_, dim, {});
    EXPECT_FAISS_THROW(
            noResources.load(count, data.data(), graph.data(), degree));
    for (int invalidDim : {-1, 0, 100, 3073}) {
        Cagra invalid(resources, device_, invalidDim, {});
        EXPECT_FAISS_THROW(
                invalid.load(count, data.data(), graph.data(), degree));
    }
    Cagra index(resources, device_, dim, {});
    for (idx_t n : std::array<idx_t, 4>{
                 -1, 0, 1, idx_t{std::numeric_limits<int32_t>::max()} + 1}) {
        EXPECT_FAISS_THROW(index.load(n, data.data(), graph.data(), degree));
    }
    for (uint32_t invalidDegree : {0U, 32U, 96U, 129U, 256U, 512U}) {
        EXPECT_FAISS_THROW(
                index.load(count, data.data(), graph.data(), invalidDegree));
    }
    EXPECT_FAISS_THROW(index.load(count, nullptr, graph.data(), degree));
    EXPECT_FAISS_THROW(index.load(count, data.data(), nullptr, degree));
    for (bool populated : {false, true}) {
        if (populated) {
            index.load(count, data.data(), graph.data(), degree);
        }
        const auto oldData = index.dataset();
        const auto oldGraph = index.graph();
        const idx_t oldSize = index.size();
        auto replacement = data;
        replacement.front() += 1.0F;
        for (uint32_t invalidNode :
             {0U, static_cast<uint32_t>(count), UINT32_MAX}) {
            auto invalidGraph = graph;
            invalidGraph[0] = invalidNode;
            EXPECT_FAISS_THROW(index.load(
                    count, replacement.data(), invalidGraph.data(), degree));
            EXPECT_EQ(index.size(), oldSize);
            EXPECT_EQ(index.dataset(), oldData);
            EXPECT_EQ(index.graph(), oldGraph);
            EXPECT_EQ(index.graphDegree(), degree);
        }
    }
}

TEST_F(TestCagraValidation, RejectsUntrainedOperationsAndInvalidCpuImports) {
    NpuIndexCagra index(resources_.get(), 64, METRIC_L2, config());
    EXPECT_FALSE(index.is_trained);
    EXPECT_EQ(index.ntotal, 0);
    std::vector<float> query(64, 0.0F);
    float distance = 0.0F;
    idx_t label = -1;
    // 空索引（ntotal == 0）返回哨兵值而不是抛异常，与 NpuIndexFlat 口径一致。
    index.search(1, query.data(), 1, &distance, &label);
    EXPECT_EQ(label, -1);
    EXPECT_FLOAT_EQ(distance, std::numeric_limits<float>::max());
    EXPECT_FAISS_THROW(index.get_knngraph());
    EXPECT_FAISS_THROW(index.copyFrom(nullptr));
    EXPECT_FAISS_THROW(index.copyTo(nullptr));
    IndexHNSWCagra empty(64, 32);
    EXPECT_FAISS_THROW(index.copyTo(&empty));
    EXPECT_FAISS_THROW(index.copyFrom(&empty));
    empty.ntotal = 160;
    empty.is_trained = false;
    EXPECT_FAISS_THROW(index.copyFrom(&empty));
    for (int dim : {64, 100}) {
        for (int degree : {32, 64, 96}) {
            if (dim == 64 && degree == 64) {
                continue;
            }
            auto data = randVecs(160, dim);
            IndexHNSWCagra cpu(dim, degree / 2);
            cpu.storage->add(160, data.data());
            cpu.ntotal = 160;
            cpu.hnsw.prepare_level_tab(160, false);
            for (idx_t row = 0; row < 160; ++row) {
                size_t begin = 0, end = 0;
                cpu.hnsw.neighbor_range(row, 0, &begin, &end);
                for (int rank = 0; rank < degree; ++rank) {
                    cpu.hnsw.neighbors[begin + rank] = (row + rank + 1) % 160;
                }
            }
            NpuIndexCagra target(resources_.get(), dim, METRIC_L2, config());
            EXPECT_FAISS_THROW(target.copyFrom(&cpu));
            EXPECT_EQ(target.ntotal, 0);
            EXPECT_FALSE(target.is_trained);
        }
    }
}

TEST_F(TestNpuCagra, BuildAndSearch) {
    constexpr idx_t count = 2048;
    constexpr int dim = 64;
    constexpr idx_t queryCount = 8;
    constexpr idx_t topK = 10;
    auto buildConfig = config();
    buildConfig.nn_descent_niter = 10;
    std::vector<float> data = randVecs(count, dim);
    NpuIndexCagra index(resources_.get(), dim, METRIC_L2, buildConfig);
    index.train(count, data.data());
    EXPECT_TRUE(index.is_trained);
    EXPECT_EQ(index.ntotal, count);
    ASSERT_NO_FATAL_FAILURE(expectValidGraph(
            index.get_knngraph(), count, buildConfig.graph_degree));
    // Exercise bitonic/radix boundaries and the previous large-TopK
    // regressions.
    for (idx_t k : std::array<idx_t, 8>{1, topK, 32, 64, 128, 256, 512, 1024}) {
        SCOPED_TRACE(k);
        std::vector<float> distances(queryCount * k);
        std::vector<idx_t> labels(queryCount * k);
        index.search(
                queryCount, data.data(), k, distances.data(), labels.data());
        ASSERT_NO_FATAL_FAILURE(expectValidResults(
                data, dim, queryCount, k, distances, labels));
    }
}

TEST_F(TestNpuCagra, BuildsAndSearchesSupportedDegreePairs) {
    constexpr idx_t count = 256;
    constexpr int dim = 64;
    constexpr idx_t queryCount = 2;
    constexpr idx_t topK = 32;
    const std::array<std::pair<size_t, size_t>, 3> degreePairs = {
            {{64, 64}, {128, 64}, {128, 128}}};
    auto data = randVecs(count, dim);
    for (const auto& degrees : degreePairs) {
        SCOPED_TRACE(
                "M=" + std::to_string(degrees.first) +
                " G=" + std::to_string(degrees.second));
        auto buildConfig = config();
        buildConfig.intermediate_graph_degree = degrees.first;
        buildConfig.graph_degree = degrees.second;
        buildConfig.nn_descent_niter = 1;
        NpuIndexCagra index(resources_.get(), dim, METRIC_L2, buildConfig);
        index.add(count, data.data());
        EXPECT_EQ(index.ntotal, count);
        EXPECT_TRUE(index.is_trained);
        ASSERT_NO_FATAL_FAILURE(
                expectValidGraph(index.get_knngraph(), count, degrees.second));
        std::vector<float> distances(queryCount * topK);
        std::vector<idx_t> labels(queryCount * topK);
        index.search(
                queryCount, data.data(), topK, distances.data(), labels.data());
        ASSERT_NO_FATAL_FAILURE(expectValidResults(
                data, dim, queryCount, topK, distances, labels));
    }
}

TEST_F(TestNpuCagra, IndexSizedCandidatePool) {
    constexpr idx_t count = 1024;
    constexpr int dim = 64;
    // Cover both the full 64-query page and a partially filled final page.
    constexpr idx_t queryCount = 100;
    constexpr idx_t topK = 32;
    auto buildConfig = config();
    std::vector<float> data = randVecs(count, dim);
    NpuIndexCagra index(resources_.get(), dim, METRIC_L2, buildConfig);
    index.add(count, data.data());

    std::vector<float> distances(queryCount * topK);
    std::vector<idx_t> labels(queryCount * topK);
    index.search(
            queryCount, data.data(), topK, distances.data(), labels.data());
    ASSERT_NO_FATAL_FAILURE(
            expectValidResults(data, dim, queryCount, topK, distances, labels));
    std::vector<float> repeatedDistances(distances.size());
    std::vector<idx_t> repeatedLabels(labels.size());
    index.search(
            queryCount,
            data.data(),
            topK,
            repeatedDistances.data(),
            repeatedLabels.data());
    EXPECT_EQ(repeatedLabels, labels);
    EXPECT_EQ(repeatedDistances, distances);
}

TEST_F(TestCagraValidation, RejectsInvalidSearchArgumentsAndHandlesEmptyCalls) {
    constexpr idx_t count = 256;
    constexpr int dim = 64;
    auto cpu = cpuGraph(count, dim, 64);
    const auto* data = dynamic_cast<const IndexFlat*>(cpu->storage)->get_xb();
    NpuIndexCagra index(resources_.get(), dim, METRIC_L2, config());
    index.copyFrom(cpu.get());
    float distance = -123.0F;
    idx_t label = -123;
    for (idx_t k : std::array<idx_t, 3>{-1, count + 1, 1025}) {
        EXPECT_FAISS_THROW(index.search(1, data, k, &distance, &label));
    }
    // 2^32 + 1 would otherwise narrow to 1 before the implementation validates
    // k.
    expectErrorDetails(
            [&] {
                index.search(1, data, (idx_t{1} << 32) + 1, &distance, &label);
            },
            {"k=4294967297",
             "k <= " + std::to_string(std::numeric_limits<int>::max()),
             "integer conversion"});
    EXPECT_FAISS_THROW(index.search(-1, data, 1, &distance, &label));
    EXPECT_FAISS_THROW(index.search(1, nullptr, 1, &distance, &label));
    EXPECT_FAISS_THROW(index.search(1, data, 1, nullptr, &label));
    EXPECT_FAISS_THROW(index.search(1, data, 1, &distance, nullptr));
    expectErrorDetails(
            [&] { index.search(1, data, count + 1, &distance, &label); },
            {"k=257", "ntotal=256", "[1, 256]"});
    expectErrorDetails(
            [&] { index.search(-1, data, 1, &distance, &label); },
            {"n=-1", "n >= 0"});
    expectErrorDetails(
            [&] { index.search(1, nullptr, 1, &distance, &label); },
            {"queries", "must not be null"});
    expectErrorDetails(
            [&] { index.search(1, data, 1, nullptr, &label); },
            {"distances", "must not be null"});
    expectErrorDetails(
            [&] { index.search(1, data, 1, &distance, nullptr); },
            {"labels", "must not be null"});
    SearchParameters params;
    EXPECT_FAISS_THROW(index.search(1, data, 1, &distance, &label, &params));
    EXPECT_NO_THROW(index.search(0, nullptr, 1, &distance, &label));
    EXPECT_FAISS_THROW(index.search(0, nullptr, 0, &distance, &label));
    EXPECT_FAISS_THROW(index.search(1, nullptr, 0, &distance, &label));
    EXPECT_EQ(distance, -123.0F);
    EXPECT_EQ(label, -123);
}

TEST_F(TestCagraValidation, CpuImportsRoundTripSupportedDegreesWithoutA5Ops) {
    for (size_t degree : {64U, 128U}) {
        SCOPED_TRACE(degree);
        auto cpu = cpuGraph(degree + 1, 64, degree);
        const auto resources = resources_->getResources();
        NpuIndexCagra index(resources, cpu.get(), config());
        EXPECT_EQ(index.getDevice(), device_);
        EXPECT_EQ(index.getResources(), resources);
        EXPECT_EQ(index.ntotal, cpu->ntotal);
        ASSERT_NO_FATAL_FAILURE(
                expectValidGraph(index.get_knngraph(), cpu->ntotal, degree));
        IndexHNSWCagra output(32, 16);
        output.storage->add(1, randVecs(1, 32).data());
        index.copyTo(&output);
        EXPECT_EQ(output.d, 64);
        EXPECT_EQ(output.hnsw.nb_neighbors(0), degree);
        EXPECT_EQ(output.ntotal, cpu->ntotal);
        EXPECT_TRUE(output.own_fields);
        EXPECT_TRUE(output.base_level_only);
        const auto* original = dynamic_cast<const IndexFlat*>(cpu->storage);
        const auto* copied = dynamic_cast<const IndexFlatL2*>(output.storage);
        ASSERT_NE(copied, nullptr);
        EXPECT_TRUE(std::equal(
                original->get_xb(),
                original->get_xb() + cpu->ntotal * 64,
                copied->get_xb()));
        NpuIndexCagra restored(resources_.get(), &output, config());
        EXPECT_EQ(restored.get_knngraph(), index.get_knngraph());
    }
}

TEST_F(TestCagraValidation,
       CpuImportRejectsInvalidEdgesAndPreservesExistingGraph) {
    auto cpu = cpuGraph(160, 64, 64);
    NpuIndexCagra index(resources_.get(), cpu.get(), config());
    const auto saved = index.get_knngraph();
    size_t begin = 0, end = 0;
    cpu->hnsw.neighbor_range(0, 0, &begin, &end);
    const auto neighbor = cpu->hnsw.neighbors[begin];
    for (idx_t invalid : {-1, 0, 160}) {
        cpu->hnsw.neighbors[begin] = invalid;
        EXPECT_FAISS_THROW(index.copyFrom(cpu.get()));
        EXPECT_EQ(index.get_knngraph(), saved);
        EXPECT_EQ(index.ntotal, 160);
        EXPECT_TRUE(index.is_trained);
    }
    cpu->hnsw.neighbors[begin] = neighbor;
    EXPECT_NO_THROW(index.copyFrom(cpu.get()));
}

TEST_F(TestCagraValidation, CpuImportRejectsInconsistentStorageAndMetadata) {
    auto cpu = cpuGraph(160, 64, 64);
    NpuIndexCagra index(resources_.get(), cpu.get(), config());
    const auto saved = index.get_knngraph();
    for (int error = 0; error < 7; ++error) {
        SCOPED_TRACE(error);
        auto invalid = cpuGraph(160, 64, 64);
        if (error == 0)
            invalid->metric_type = METRIC_INNER_PRODUCT;
        if (error == 1)
            invalid->ntotal = idx_t{INT32_MAX} + 1;
        if (error == 2)
            invalid->storage->reset();
        if (error == 3 || error == 4) {
            delete invalid->storage;
            invalid->storage = error == 3 ? nullptr : new IndexFlatL2(32);
        }
        if (error == 5)
            invalid = cpuGraph(160, 128, 64);
        if (error == 6) {
            delete invalid->storage;
            invalid->storage = new IndexHNSWFlat(64, 32);
        }
        EXPECT_FAISS_THROW(index.copyFrom(invalid.get()));
        EXPECT_EQ(index.get_knngraph(), saved);
        EXPECT_EQ(index.ntotal, 160);
        EXPECT_TRUE(index.is_trained);
    }
}

TEST_F(TestCagraValidation,
       CpuExportRetainsBorrowedStorageAndGraphSnapshotsAreIndependent) {
    auto cpu = cpuGraph(160, 64, 128);
    auto buildConfig = config();
    buildConfig.intermediate_graph_degree = 64;
    NpuIndexCagra index(resources_.get(), cpu.get(), buildConfig);
    const auto saved = index.get_knngraph();
    auto snapshot = index.get_knngraph();
    snapshot.front() = -1;
    EXPECT_EQ(index.get_knngraph(), saved);
    IndexFlatL2 borrowed(32);
    borrowed.add(2, randVecs(2, 32).data());
    IndexHNSWCagra output(32, 16);
    delete output.storage;
    output.storage = &borrowed;
    output.own_fields = false;
    index.copyTo(&output);
    EXPECT_EQ(borrowed.ntotal, 2);
    EXPECT_NE(output.storage, &borrowed);
    EXPECT_TRUE(output.own_fields);
    index.reset();
    EXPECT_FALSE(index.is_trained);
    EXPECT_EQ(index.ntotal, 0);
    EXPECT_EQ(index.getDevice(), device_);
    EXPECT_NO_THROW(index.copyFrom(&output));
    EXPECT_EQ(index.get_knngraph(), saved);
}

TEST_F(TestCagraValidation,
       UnsupportedExtendedTypesAndMaintenancePreserveState) {
    struct CagraHooks : NpuIndexCagra {
        using NpuIndexCagra::NpuIndexCagra;
        using NpuIndexCagra::searchImpl_;
    };
    auto cpu = cpuGraph(160, 64, 64);
    CagraHooks index(resources_.get(), cpu.get(), config());
    const auto saved = index.get_knngraph();
    float data[64] = {}, distance = -123;
    idx_t label = -123, id = 0;
    for (auto type :
         {NumericType::Float16, NumericType::UInt8, NumericType::Int8}) {
        EXPECT_FAISS_THROW(index.train_ex(1, data, type));
        EXPECT_FAISS_THROW(index.add_ex(1, data, type));
        EXPECT_FAISS_THROW(
                index.search_ex(1, data, type, 1, &distance, &label));
    }
    EXPECT_FAISS_THROW(index.add_with_ids(1, data, &id));
    EXPECT_FAISS_THROW(
            index.searchImpl_(1, nullptr, 1, &distance, &label, nullptr));
    EXPECT_FAISS_THROW(index.reconstruct(0, data));
    IDSelectorAll all;
    EXPECT_FAISS_THROW(index.remove_ids(all));
    EXPECT_EQ(index.get_knngraph(), saved);
    EXPECT_EQ(index.ntotal, 160);
    EXPECT_EQ(distance, -123);
    EXPECT_EQ(label, -123);
}

TEST_F(TestNpuCagra, QuantizedDistancesAreConsistentAcrossTopK) {
    constexpr idx_t count = 2048;
    constexpr int dim = 64;
    constexpr idx_t queryCount = 8;
    constexpr idx_t referenceTopK = 1024;
    auto data = randVecs(count, dim);
    auto queries = randVecs(queryCount, dim);
    NpuIndexCagra index(resources_.get(), dim, METRIC_L2, config());
    index.add(count, data.data());
    std::vector<float> referenceDistances(queryCount * referenceTopK);
    std::vector<idx_t> referenceLabels(queryCount * referenceTopK);
    index.search(
            queryCount,
            queries.data(),
            referenceTopK,
            referenceDistances.data(),
            referenceLabels.data());
    ASSERT_NO_FATAL_FAILURE(expectValidResults(
            data,
            dim,
            queryCount,
            referenceTopK,
            referenceDistances,
            referenceLabels));
    for (idx_t topK : std::array<idx_t, 5>{32, 64, 128, 256, 512}) {
        SCOPED_TRACE(topK);
        std::vector<float> distances(queryCount * topK);
        std::vector<idx_t> labels(queryCount * topK);
        index.search(
                queryCount,
                queries.data(),
                topK,
                distances.data(),
                labels.data());
        ASSERT_NO_FATAL_FAILURE(expectValidResults(
                data, dim, queryCount, topK, distances, labels));
        for (idx_t query = 0; query < queryCount; ++query) {
            SCOPED_TRACE(query);
            std::vector<float> byId(
                    count, std::numeric_limits<float>::quiet_NaN());
            for (idx_t rank = 0; rank < referenceTopK; ++rank) {
                const size_t offset = query * referenceTopK + rank;
                byId[referenceLabels[offset]] = referenceDistances[offset];
            }
            idx_t matched = 0;
            for (idx_t rank = 0; rank < topK; ++rank) {
                const size_t offset = query * topK + rank;
                const float expected = byId[labels[offset]];
                if (std::isfinite(expected)) {
                    EXPECT_FLOAT_EQ(distances[offset], expected);
                    ++matched;
                }
            }
            EXPECT_GT(matched, 0);
        }
    }
}

TEST_F(TestNpuCagra, QuantizationBatchBoundaryPreservesQueriesAndOutputBounds) {
    constexpr idx_t count = 256;
    constexpr int dim = 64;
    constexpr idx_t queryCount = 1025;
    constexpr idx_t topK = 1;
    auto data = randVecs(count, dim);
    auto queries = randVecs(queryCount, dim);
    auto buildConfig = config();
    NpuIndexCagra index(resources_.get(), dim, METRIC_L2, buildConfig);
    index.add(count, data.data());
    std::vector<float> distances(queryCount + 2, -123.0F);
    std::vector<idx_t> labels(queryCount + 2, -123);
    index.search(
            queryCount,
            queries.data(),
            topK,
            distances.data() + 1,
            labels.data() + 1);
    EXPECT_EQ(distances.front(), -123.0F);
    EXPECT_EQ(distances.back(), -123.0F);
    EXPECT_EQ(labels.front(), -123);
    EXPECT_EQ(labels.back(), -123);
    ASSERT_NO_FATAL_FAILURE(expectValidResults(
            data,
            dim,
            queryCount,
            topK,
            std::vector<float>(distances.begin() + 1, distances.end() - 1),
            std::vector<idx_t>(labels.begin() + 1, labels.end() - 1)));
    // Keep each query at the same position within its device page: the random
    // entry points depend on that position.
    for (idx_t begin : std::array<idx_t, 4>{0, 64, 960, 1024}) {
        SCOPED_TRACE(begin);
        const idx_t batch = std::min<idx_t>(64, queryCount - begin);
        std::vector<float> pageDistances(batch);
        std::vector<idx_t> pageLabels(batch);
        index.search(
                batch,
                queries.data() + begin * dim,
                topK,
                pageDistances.data(),
                pageLabels.data());
        for (idx_t row = 0; row < batch; ++row) {
            EXPECT_EQ(labels[begin + row + 1], pageLabels[row]);
            EXPECT_FLOAT_EQ(distances[begin + row + 1], pageDistances[row]);
        }
    }
}

TEST_F(TestNpuCagra, AddRebuildsAndResetClearsState) {
    constexpr int dim = 64;
    auto data = randVecs(256, dim);
    auto buildConfig = config();
    NpuIndexCagra index(resources_.get(), dim, METRIC_L2, buildConfig);
    index.train(256, data.data());
    auto graph = index.get_knngraph();
    const auto savedGraph = graph;
    graph[0] = -1;
    EXPECT_EQ(index.get_knngraph(), savedGraph);

    auto replacement = randVecs(160, dim);
    index.add(160, replacement.data());
    EXPECT_EQ(index.ntotal, 160); // add replaces the full dataset.
    EXPECT_TRUE(index.is_trained);
    ASSERT_NO_FATAL_FAILURE(expectValidGraph(index.get_knngraph(), 160, 64));
    float distance = -1.0F;
    idx_t label = -1;
    index.search(1, replacement.data(), 1, &distance, &label);
    EXPECT_EQ(label, 0);
    EXPECT_TRUE(std::isfinite(distance));
    index.reset();
    index.reset();
    EXPECT_EQ(index.ntotal, 0);
    EXPECT_FALSE(index.is_trained);
    EXPECT_FAISS_THROW(index.get_knngraph());
    // 空索引（reset 后 ntotal == 0、is_trained == false）：与 NpuIndexFlat 口径
    // 一致，返回哨兵值（label = -1、distance = FLT_MAX）而不是抛异常。
    distance = -1.0F;
    label = -1;
    index.search(1, data.data(), 1, &distance, &label);
    EXPECT_EQ(label, -1);
    EXPECT_FLOAT_EQ(distance, std::numeric_limits<float>::max());
    index.add(256, data.data());
    EXPECT_EQ(index.ntotal, 256);
    EXPECT_TRUE(index.is_trained);
    index.search(1, data.data(), 1, &distance, &label);
    EXPECT_EQ(label, 0);
    EXPECT_TRUE(std::isfinite(distance));
}

TEST_F(TestNpuCagra, BuildsWithoutConnectivityRepair) {
    auto buildConfig = config();
    buildConfig.intermediate_graph_degree = 64;
    buildConfig.guarantee_connectivity = false;
    buildConfig.termination_threshold = 1.0F;
    auto data = randVecs(256, 64);
    NpuIndexCagra index(resources_.get(), 64, METRIC_L2, buildConfig);
    index.add(256, data.data());
    ASSERT_NO_FATAL_FAILURE(expectValidGraph(index.get_knngraph(), 256, 64));
    std::vector<float> distances(32);
    std::vector<idx_t> labels(32);
    index.search(1, data.data(), 32, distances.data(), labels.data());
    ASSERT_NO_FATAL_FAILURE(
            expectValidResults(data, 64, 1, 32, distances, labels));
}

TEST_F(TestNpuCagra, CpuConversionPreservesGraphAndSearchResults) {
    constexpr int dim = 64;
    auto data = randVecs(256, dim);
    for (size_t degree : {64U, 128U}) {
        auto buildConfig = config();
        buildConfig.graph_degree = degree;
        NpuIndexCagra source(resources_.get(), dim, METRIC_L2, buildConfig);
        source.add(256, data.data());
        IndexHNSWCagra cpu(dim, 32);
        source.copyTo(&cpu);
        EXPECT_EQ(cpu.ntotal, source.ntotal);
        EXPECT_TRUE(cpu.base_level_only);
        const auto* storage = dynamic_cast<const IndexFlatL2*>(cpu.storage);
        ASSERT_NE(storage, nullptr);
        EXPECT_TRUE(std::equal(data.begin(), data.end(), storage->get_xb()));
        auto importedConfig = config();
        importedConfig.intermediate_graph_degree = 64;
        NpuIndexCagra restored(resources_.get(), &cpu, importedConfig);
        EXPECT_TRUE(restored.is_trained);
        EXPECT_EQ(restored.get_knngraph(), source.get_knngraph());
        std::vector<float> distances(32), expectedDistances(32);
        std::vector<idx_t> labels(32), expectedLabels(32);
        source.search(
                1,
                data.data(),
                32,
                expectedDistances.data(),
                expectedLabels.data());
        restored.search(1, data.data(), 32, distances.data(), labels.data());
        EXPECT_EQ(labels, expectedLabels);
        EXPECT_EQ(distances, expectedDistances);
        std::unique_ptr<Index> cloned(
                index_cpu_to_npu(resources_.get(), device_, &cpu));
        std::unique_ptr<Index> cpuClone(index_npu_to_cpu(cloned.get()));
        EXPECT_EQ(cpuClone->ntotal, 256);
        restored.add(256, data.data());
        EXPECT_EQ(restored.get_knngraph().size(), 256 * degree);
        const auto savedGraph = restored.get_knngraph();
        for (bool trained : {false, true}) {
            cpu.is_trained = trained;
            cpu.ntotal = trained ? 0 : 256;
            EXPECT_FAISS_THROW(restored.copyFrom(&cpu));
            EXPECT_TRUE(restored.is_trained);
            EXPECT_EQ(restored.ntotal, 256);
            EXPECT_EQ(restored.get_knngraph(), savedGraph);
        }
    }
}

TEST_F(TestNpuCagra, Float32ExtendedApisAndTrainReplaceTheCompleteDataset) {
    auto buildConfig = config();
    buildConfig.nn_descent_niter = 1;
    NpuIndexCagra index(resources_->getResources(), 64, METRIC_L2, buildConfig);
    auto first = randVecs(160, 64);
    index.train_ex(160, first.data(), NumericType::Float32);
    EXPECT_EQ(index.ntotal, 160);
    auto replacement = randVecs(192, 64);
    index.add_ex(192, replacement.data(), NumericType::Float32);
    EXPECT_EQ(index.ntotal, 192);
    std::vector<float> distances(32);
    std::vector<idx_t> labels(32);
    index.search_ex(
            1,
            replacement.data(),
            NumericType::Float32,
            32,
            distances.data(),
            labels.data());
    ASSERT_NO_FATAL_FAILURE(
            expectValidResults(replacement, 64, 1, 32, distances, labels));
    IndexHNSWCagra cpu(64, 32);
    index.copyTo(&cpu);
    const auto* storage = dynamic_cast<const IndexFlatL2*>(cpu.storage);
    ASSERT_NE(storage, nullptr);
    EXPECT_TRUE(std::equal(
            replacement.begin(), replacement.end(), storage->get_xb()));
    const auto saved = index.get_knngraph();
    EXPECT_FAISS_THROW(index.train(128, replacement.data()));
    EXPECT_EQ(index.get_knngraph(), saved);
    EXPECT_EQ(index.ntotal, 192);
}

TEST_F(TestNpuCagra, SearchPageEdgesAndTopKSwitchPreserveResultsAndBounds) {
    auto data = randVecs(1024, 64);
    auto queries = randVecs(129, 64);
    NpuIndexCagra index(resources_.get(), 64, METRIC_L2, config());
    index.add(1024, data.data());
    std::vector<float> reference(129 * 32);
    std::vector<idx_t> referenceIds(reference.size());
    index.search(
            129, queries.data(), 32, reference.data(), referenceIds.data());
    for (idx_t count : {1, 63, 64, 65, 127, 128, 129}) {
        SCOPED_TRACE(count);
        std::vector<float> distances(count * 32 + 2, -123);
        std::vector<idx_t> labels(count * 32 + 2, -123);
        index.search(
                count,
                queries.data(),
                32,
                distances.data() + 1,
                labels.data() + 1);
        EXPECT_EQ(distances.front(), -123);
        EXPECT_EQ(distances.back(), -123);
        EXPECT_EQ(labels.front(), -123);
        EXPECT_EQ(labels.back(), -123);
        EXPECT_TRUE(std::equal(
                reference.begin(),
                reference.begin() + count * 32,
                distances.begin() + 1));
        EXPECT_TRUE(std::equal(
                referenceIds.begin(),
                referenceIds.begin() + count * 32,
                labels.begin() + 1));
    }
    std::vector<float> wide(128), repeated(32);
    std::vector<idx_t> wideIds(128), repeatedIds(32);
    index.search(1, queries.data(), 128, wide.data(), wideIds.data());
    index.search(1, queries.data(), 32, repeated.data(), repeatedIds.data());
    EXPECT_TRUE(
            std::equal(repeated.begin(), repeated.end(), reference.begin()));
    EXPECT_TRUE(std::equal(
            repeatedIds.begin(), repeatedIds.end(), referenceIds.begin()));
}

class TestCagraDimensions : public TestNpuCagra,
                            public ::testing::WithParamInterface<int> {};

TEST_P(TestCagraDimensions, BuildAndSearchAtRequiredDimension) {
    const int dim = GetParam();
    constexpr idx_t count = 160;
    auto buildConfig = config();
    buildConfig.graph_degree = 128;
    buildConfig.nn_descent_niter = 1;
    buildConfig.termination_threshold = 0.0F;
    auto data = randVecs(count, dim);
    auto queries = randVecs(1, dim);
    NpuIndexCagra index(resources_.get(), dim, METRIC_L2, buildConfig);
    index.add(count, data.data());
    EXPECT_EQ(index.ntotal, count);
    ASSERT_NO_FATAL_FAILURE(expectValidGraph(index.get_knngraph(), count, 128));
    std::vector<float> distances(32);
    std::vector<idx_t> labels(32);
    index.search(1, queries.data(), 32, distances.data(), labels.data());
    ASSERT_NO_FATAL_FAILURE(
            expectValidResults(data, dim, 1, 32, distances, labels));
}

INSTANTIATE_TEST_SUITE_P(
        RequiredDimensions,
        TestCagraDimensions,
        ::testing::Values(64, 128, 256, 512, 1024, 1536, 3072));

} // namespace npu
} // namespace faiss

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    faiss::npu::setTestSeed(102);
    return RUN_ALL_TESTS();
}
