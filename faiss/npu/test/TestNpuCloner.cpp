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
 * Tests for NPU Cloner functionality.
 *
 * This file tests the conversion between CPU and NPU indices using the
 * NpuCloner API, similar to GPU's GpuCloner.
 *
 * Note: These tests require a working NPU runtime and will be skipped if
 * no NPU device is available.
 */

#include <faiss/IndexFlat.h>
#include <faiss/IndexIDMap.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexIVFPQ.h>
#include <faiss/IndexLSH.h>
#include <faiss/IndexPreTransform.h>
#include <faiss/IndexReplicas.h>
#include <faiss/IndexShards.h>
#include <faiss/VectorTransform.h>
#include <faiss/impl/FaissException.h>
#include <faiss/npu/NpuCloner.h>
#include <faiss/npu/NpuIndexFlat.h>
#include <faiss/npu/NpuIndexIVFPQ.h>
#include <faiss/npu/StandardNpuResources.h>
#include <faiss/npu/impl/FlatIndex.h>
#include <faiss/npu/test/TestUtils.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

using namespace faiss;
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

class TestNpuCloner : public ::testing::Test {
   protected:
    void SetUp() override {
        FAISS_NPU_SKIP_IF_NO_DEVICE();
        ensureGlobalResources();
        setCurrentDevice(0);
    }

    void TearDown() override {}
};

TEST_F(TestNpuCloner, CopyIvfShardSupportsSubsetModes) {
    constexpr int dim = 8;
    constexpr int nlist = 4;
    constexpr int count = 32;

    IndexFlatL2 quantizer(dim);
    IndexIVFFlat source(&quantizer, dim, nlist, METRIC_L2);
    source.cp.niter = 1;
    std::vector<float> vectors(static_cast<size_t>(count) * dim);
    fillRatio(vectors, 1, 17);
    source.train(count, vectors.data());
    source.add(count, vectors.data());

    NpuMultipleClonerOptions options;
    ToNpuClonerMultiple cloner({}, options);

    // Exercise id-modulo, id-range, and inverted-list-range partitioning.
    for (int shardType : {1, 2, 4}) {
        cloner.shard_type = shardType;
        auto target = std::make_unique<IndexIVFFlat>(
                new IndexFlatL2(dim), dim, nlist, METRIC_L2);
        target->own_fields = true;
        EXPECT_NO_THROW(cloner.copy_ivf_shard(&source, target.get(), 2, 0));
        if (shardType == 1 || shardType == 2) {
            EXPECT_EQ(target->ntotal, count / 2);
        } else {
            idx_t expected = 0;
            for (int listId = 0; listId < nlist / 2; ++listId) {
                expected += source.invlists->list_size(listId);
            }
            EXPECT_EQ(target->ntotal, expected);
        }
    }

    // Unsupported values must fail explicitly instead of silently choosing a
    // different partitioning rule.
    IndexIVFFlat target(&quantizer, dim, nlist, METRIC_L2);
    cloner.shard_type = 3;
    EXPECT_FAISS_THROW(cloner.copy_ivf_shard(&source, &target, 2, 0));
}

TEST(TestNpuClonerHost, ToCpuClonerMergesFlatShards) {
    constexpr int dim = 2;
    const std::vector<float> first = {1.0f, 0.0f};
    const std::vector<float> second = {0.0f, 1.0f};

    IndexShards shards(dim, true, true);
    shards.own_indices = true;
    auto* shard0 = new IndexFlatL2(dim);
    auto* shard1 = new IndexFlatL2(dim);
    shard0->add(1, first.data());
    shard1->add(1, second.data());
    shards.add_shard(shard0);
    shards.add_shard(shard1);

    ToCPUCloner cloner;
    std::unique_ptr<Index> merged(cloner.clone_Index(&shards));
    auto* mergedFlat = dynamic_cast<IndexFlatL2*>(merged.get());
    ASSERT_NE(mergedFlat, nullptr);
    EXPECT_EQ(mergedFlat->ntotal, 2);
}

// Test CPU -> NPU -> CPU round trip for IndexFlatL2
TEST_F(TestNpuCloner, IndexFlatL2_RoundTrip) {
    const int d = 64;
    const int nb = 1000;
    const int nq = 10;
    const int k = 5;

    // Create random data
    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
    std::vector<float> xq = faiss::npu::randVecs((size_t)nq, (size_t)d);

    // Create CPU index and add data
    IndexFlatL2 cpuIndex(d);
    cpuIndex.add(nb, xb.data());

    // Search on CPU for round-trip verification
    std::vector<float> cpuDistances((size_t)nq * (size_t)k);
    std::vector<idx_t> cpuLabels((size_t)nq * (size_t)k);
    cpuIndex.search(nq, xq.data(), k, cpuDistances.data(), cpuLabels.data());

    // Convert CPU -> NPU
    NpuClonerOptions options;
    Index* npuIndexPtr =
            index_cpu_to_npu(g_testResources.get(), 0, &cpuIndex, &options);
    ASSERT_NE(npuIndexPtr, nullptr);
    std::unique_ptr<Index> npuIndex(npuIndexPtr);

    // Verify NPU index properties
    EXPECT_EQ(npuIndex->d, d);
    EXPECT_EQ(npuIndex->ntotal, nb);
    EXPECT_EQ(npuIndex->metric_type, METRIC_L2);

    // Convert NPU -> CPU
    Index* cpuIndex2Ptr = index_npu_to_cpu(npuIndex.get());
    ASSERT_NE(cpuIndex2Ptr, nullptr);
    std::unique_ptr<IndexFlatL2> cpuIndex2(
            dynamic_cast<IndexFlatL2*>(cpuIndex2Ptr));
    ASSERT_NE(cpuIndex2, nullptr);

    // Verify CPU index properties
    EXPECT_EQ(cpuIndex2->d, d);
    EXPECT_EQ(cpuIndex2->ntotal, nb);
    EXPECT_EQ(cpuIndex2->metric_type, METRIC_L2);

    // Search on reconstructed CPU index
    std::vector<float> cpu2Distances((size_t)nq * (size_t)k);
    std::vector<idx_t> cpu2Labels((size_t)nq * (size_t)k);
    cpuIndex2->search(
            nq, xq.data(), k, cpu2Distances.data(), cpu2Labels.data());

    // Compare original and reconstructed CPU results
    // Use relative error tolerance for round-trip tests (accounts for float16
    // conversion precision) Allow 0.05% relative error, which is reasonable for
    // float16 round-trip conversions
    for (int i = 0; i < nq * k; ++i) {
        float expected = cpuDistances[(size_t)i];
        float actual = cpu2Distances[(size_t)i];
        float absError = std::abs(expected - actual);
        // Use relative error: max(1e-5 absolute, 0.0005 * |expected|)
        // This handles both small and large distance values appropriately
        float tolerance = std::max(1e-5f, 0.0005f * std::abs(expected));
        EXPECT_LT(absError, tolerance)
                << "Round-trip distance mismatch at position " << i
                << ": expected " << expected << ", got " << actual << ", error "
                << absError << ", tolerance " << tolerance;
        EXPECT_EQ(cpuLabels[(size_t)i], cpu2Labels[(size_t)i])
                << "Round-trip label mismatch at position " << i;
    }
}

// Test CPU -> NPU conversion for IndexFlatIP
TEST_F(TestNpuCloner, IndexFlatIP_CPUToNPU) {
    const int d = 32;
    const int nb = 500;
    const int nq = 5;
    const int k = 3;

    // Create random data
    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
    std::vector<float> xq = faiss::npu::randVecs((size_t)nq, (size_t)d);

    // Create CPU index and add data
    IndexFlatIP cpuIndex(d);
    cpuIndex.add(nb, xb.data());

    // Convert CPU -> NPU
    NpuClonerOptions options;
    Index* npuIndexPtr =
            index_cpu_to_npu(g_testResources.get(), 0, &cpuIndex, &options);
    ASSERT_NE(npuIndexPtr, nullptr);
    std::unique_ptr<Index> npuIndex(npuIndexPtr);

    // Verify NPU index properties
    EXPECT_EQ(npuIndex->d, d);
    EXPECT_EQ(npuIndex->ntotal, nb);
    EXPECT_EQ(npuIndex->metric_type, METRIC_INNER_PRODUCT);
}

// Verify that cloning a 1024-D OPQ+IVFPQ index keeps the transform on the host
// while converting the wrapped IVFPQ index to NPU storage and search kernels.
TEST_F(TestNpuCloner, OPQIVFPQ_Dim1024_CPUToNPU) {
    constexpr int d = 1024;
    constexpr int nlist = 64;
    constexpr int m = 32;
    constexpr int nbits = 8;
    constexpr int nb = 256;
    constexpr int nq = 2;
    constexpr int k = 4;

    std::vector<float> xb = faiss::npu::randVecs(nb, d);
    std::vector<float> xq = faiss::npu::randVecs(nq, d);

    auto* opq = new OPQMatrix(d, m);
    opq->A.assign((size_t)d * d, 0.0f);
    for (int i = 0; i < d; ++i) {
        opq->A[(size_t)i * d + (i + 1) % d] = 1.0f;
    }
    opq->is_orthonormal = true;
    opq->is_trained = true;

    auto* cpuIvfpq = new IndexIVFPQ(
            new IndexFlatIP(d), d, nlist, m, nbits, METRIC_INNER_PRODUCT);
    cpuIvfpq->own_fields = true;
    cpuIvfpq->by_residual = false;
    cpuIvfpq->cp.niter = 1;
    cpuIvfpq->pq.cp.niter = 1;
    auto cpuIndex = std::make_unique<IndexPreTransform>(opq, cpuIvfpq);
    cpuIndex->own_fields = true;
    cpuIndex->train(nb, xb.data());
    cpuIndex->add(nb, xb.data());

    auto* cpuBase = dynamic_cast<IndexIVFPQ*>(cpuIndex->index);
    ASSERT_NE(cpuBase, nullptr);
    cpuBase->nprobe = nlist;

    std::vector<float> cpuDistances((size_t)nq * k);
    std::vector<idx_t> cpuLabels((size_t)nq * k);
    cpuIndex->search(nq, xq.data(), k, cpuDistances.data(), cpuLabels.data());

    NpuClonerOptions options;
    std::unique_ptr<Index> npuIndex(index_cpu_to_npu(
            g_testResources.get(), 0, cpuIndex.get(), &options));
    auto* npuTransform = dynamic_cast<IndexPreTransform*>(npuIndex.get());
    ASSERT_NE(npuTransform, nullptr);
    auto* npuIvfpq = dynamic_cast<NpuIndexIVFPQ*>(npuTransform->index);
    ASSERT_NE(npuIvfpq, nullptr);
    EXPECT_EQ(npuTransform->d, d);
    EXPECT_EQ(npuIvfpq->d, d);
    EXPECT_EQ(npuIvfpq->getNumSubQuantizers(), m);
    EXPECT_EQ(npuIvfpq->getBitsPerCode(), nbits);
    EXPECT_EQ(npuIvfpq->ntotal, nb);

    npuIvfpq->nprobe = nlist;
    std::vector<float> npuDistances((size_t)nq * k);
    std::vector<idx_t> npuLabels((size_t)nq * k);
    npuIndex->search(nq, xq.data(), k, npuDistances.data(), npuLabels.data());

    int matchedLabels = 0;
    for (int q = 0; q < nq; ++q) {
        for (int rank = 0; rank < k; ++rank) {
            const idx_t npuLabel = npuLabels[(size_t)q * k + rank];
            EXPECT_GE(npuLabel, 0);
            EXPECT_TRUE(std::isfinite(npuDistances[(size_t)q * k + rank]));
            if (std::find(
                        cpuLabels.begin() + (size_t)q * k,
                        cpuLabels.begin() + (size_t)(q + 1) * k,
                        npuLabel) != cpuLabels.begin() + (size_t)(q + 1) * k) {
                ++matchedLabels;
            }
        }
    }
    EXPECT_GE(matchedLabels, nq * k * 3 / 4);
}

// Test empty index conversion
TEST_F(TestNpuCloner, EmptyIndex_CPUToNPU) {
    const int d = 16;

    // Create empty CPU index
    IndexFlatL2 cpuIndex(d);

    // Convert CPU -> NPU
    NpuClonerOptions options;
    Index* npuIndexPtr =
            index_cpu_to_npu(g_testResources.get(), 0, &cpuIndex, &options);
    ASSERT_NE(npuIndexPtr, nullptr);
    std::unique_ptr<Index> npuIndex(npuIndexPtr);

    // Verify empty index properties
    EXPECT_EQ(npuIndex->d, d);
    EXPECT_EQ(npuIndex->ntotal, 0);
    EXPECT_EQ(npuIndex->metric_type, METRIC_L2);

    // Convert back to CPU
    Index* cpuIndex2Ptr = index_npu_to_cpu(npuIndex.get());
    ASSERT_NE(cpuIndex2Ptr, nullptr);
    std::unique_ptr<IndexFlatL2> cpuIndex2(
            dynamic_cast<IndexFlatL2*>(cpuIndex2Ptr));
    ASSERT_NE(cpuIndex2, nullptr);

    EXPECT_EQ(cpuIndex2->d, d);
    EXPECT_EQ(cpuIndex2->ntotal, 0);
}

// reserveVecs itself is not observable (reserveMemoryVecs_ has no accessor), so
// this only pins the empty-clone contract when a reservation is requested.
TEST_F(TestNpuCloner, EmptyTrainedIVFPQCloneWithReserveVecsStaysEmpty) {
    constexpr int dim = 8;
    constexpr int nlist = 64;
    constexpr int m = 2;
    constexpr int nbits = 8;
    constexpr int trainCount = 256;

    auto quantizer = std::make_unique<IndexFlatL2>(dim);
    IndexIVFPQ cpuIndex(quantizer.get(), dim, nlist, m, nbits, METRIC_L2);
    cpuIndex.by_residual = false;
    cpuIndex.cp.niter = 1;
    cpuIndex.pq.cp.niter = 1;
    std::vector<float> training(static_cast<size_t>(trainCount) * dim);
    fillRatio(training, 13, 97);
    ASSERT_NO_THROW(cpuIndex.train(trainCount, training.data()));
    ASSERT_EQ(cpuIndex.ntotal, 0);

    NpuClonerOptions options;
    options.reserveVecs = 128;
    options.verbose = true;
    std::unique_ptr<Index> cloned(
            index_cpu_to_npu(g_testResources.get(), 0, &cpuIndex, &options));
    auto* npuIndex = dynamic_cast<NpuIndexIVFPQ*>(cloned.get());
    ASSERT_NE(npuIndex, nullptr);
    EXPECT_EQ(npuIndex->ntotal, 0);
    EXPECT_EQ(npuIndex->getListLength(0), 0);
}

// Test using ToNpuCloner directly
TEST_F(TestNpuCloner, ToNpuCloner_Direct) {
    const int d = 32;
    const int nb = 200;

    // Create CPU index
    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
    IndexFlatL2 cpuIndex(d);
    cpuIndex.add(nb, xb.data());

    // Use ToNpuCloner directly
    NpuClonerOptions options;
    ToNpuCloner cloner(g_testResources.get(), 0, options);
    Index* npuIndexPtr = cloner.clone_Index(&cpuIndex);
    ASSERT_NE(npuIndexPtr, nullptr);
    std::unique_ptr<Index> npuIndex(npuIndexPtr);

    // Verify properties
    EXPECT_EQ(npuIndex->d, d);
    EXPECT_EQ(npuIndex->ntotal, nb);
    EXPECT_EQ(npuIndex->metric_type, METRIC_L2);
}

TEST_F(TestNpuCloner, ToNpuClonerDelegatesIndexIdMapFallback) {
    constexpr int dim = 4;
    IndexFlatL2 base(dim);
    const std::vector<float> values = {
            1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    IndexIDMap idMap(&base);
    const std::vector<idx_t> ids = {41, 43};
    idMap.add_with_ids(2, values.data(), ids.data());

    NpuClonerOptions options;
    ToNpuCloner cloner(g_testResources.get(), 0, options);
    std::unique_ptr<Index> cloned(cloner.clone_Index(&idMap));
    auto* clonedMap = dynamic_cast<IndexIDMap*>(cloned.get());
    ASSERT_NE(clonedMap, nullptr);
    EXPECT_EQ(clonedMap->ntotal, 2);
    EXPECT_EQ(clonedMap->id_map, ids);
}

// Test using ToCPUCloner directly
TEST_F(TestNpuCloner, ToCPUCloner_Direct) {
    const int d = 32;
    const int nb = 200;

    // Create NPU index directly
    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
    auto resources = g_testResources->getResources();
    NpuIndexFlatL2 npuIndex(resources, d);
    npuIndex.add(nb, xb.data());

    // Use ToCPUCloner to convert back
    ToCPUCloner cloner;
    Index* cpuIndexPtr = cloner.clone_Index(&npuIndex);
    ASSERT_NE(cpuIndexPtr, nullptr);
    std::unique_ptr<IndexFlatL2> cpuIndex(
            dynamic_cast<IndexFlatL2*>(cpuIndexPtr));
    ASSERT_NE(cpuIndex, nullptr);

    // Verify properties
    EXPECT_EQ(cpuIndex->d, d);
    EXPECT_EQ(cpuIndex->ntotal, nb);
    EXPECT_EQ(cpuIndex->metric_type, METRIC_L2);
}

// ToCPUCloner picks the CPU IndexFlat subclass from metric_type alone: IP takes
// the IndexFlatIP branch, a metric without a subclass falls back to IndexFlat.
TEST_F(TestNpuCloner, ToCPUClonerSelectsFlatSubclassByMetric) {
    constexpr int dim = 4;
    const std::vector<float> values = {
            1.0f, 2.0f, 3.0f, 4.0f, -1.0f, -2.0f, -3.0f, -4.0f};

    auto resources = g_testResources->getResources();
    for (MetricType metric : {METRIC_L1, METRIC_INNER_PRODUCT}) {
        NpuIndexFlat npuIndex(resources, dim, metric);
        ASSERT_NO_THROW(npuIndex.add(2, values.data()));

        ToCPUCloner cloner;
        std::unique_ptr<Index> cpuIndex(cloner.clone_Index(&npuIndex));
        auto* flat = dynamic_cast<IndexFlat*>(cpuIndex.get());
        ASSERT_NE(flat, nullptr);
        EXPECT_EQ(flat->metric_type, metric);
        EXPECT_EQ(flat->ntotal, 2);
        // Inner product must resolve to IndexFlatIP, not the generic fallback.
        EXPECT_EQ(
                dynamic_cast<IndexFlatIP*>(flat) != nullptr,
                metric == METRIC_INNER_PRODUCT);
    }
}

TEST(TestNpuClonerHost, MultipleClonerRejectsBadProviderCountAndIndexType) {
    NpuMultipleClonerOptions options;
    const std::vector<int> devices = {0};
    EXPECT_FAISS_THROW(ToNpuClonerMultiple({}, devices, options));

    ToNpuClonerMultiple cloner({}, options);
    IndexLSH unsupported(8, 8);
    EXPECT_FAISS_THROW(cloner.clone_Index_to_shards(&unsupported));
}

// One sub-cloner must yield the index unwrapped (no IndexShards/IndexReplicas).
// The delegation count is not observable: sub_cloners holds ToNpuCloner by
// value, so a counting subclass would be sliced. Tail covers nullptr options.
TEST_F(TestNpuCloner, MultipleClonerWithOneSubClonerReturnsUnwrappedIndex) {
    constexpr int dim = 4;
    IndexFlatL2 source(dim);
    const std::vector<float> value = {1.0f, 0.0f, 0.0f, 1.0f};
    source.add(1, value.data());

    NpuClonerOptions subOptions;
    subOptions.log.setMask(NpuLogCfg::compiledMask());
    ToNpuCloner subCloner(g_testResources.get(), 0, subOptions);
    NpuMultipleClonerOptions options;
    options.log.setMask(0);
    ToNpuClonerMultiple cloner({subCloner}, options);
    std::unique_ptr<Index> cloned(cloner.clone_Index(&source));
    auto* flat = dynamic_cast<NpuIndexFlat*>(cloned.get());
    ASSERT_NE(flat, nullptr);
    EXPECT_EQ(flat->getLogCfg().getMask(), 0);
    EXPECT_EQ(flat->ntotal, 1);
    std::vector<float> reconstructed(dim);
    ASSERT_NO_THROW(flat->reconstruct(0, reconstructed.data()));
    EXPECT_EQ(reconstructed, value);

    IndexFlatL2 emptySource(32);
    std::unique_ptr<Index> defaultSingle(
            index_cpu_to_npu(g_testResources.get(), 0, &emptySource, nullptr));
    ASSERT_NE(defaultSingle, nullptr);

    std::vector<NpuResourcesProvider*> providers = {g_testResources.get()};
    std::vector<int> devices = {0};
    std::unique_ptr<Index> defaultMultiple(index_cpu_to_npu_multiple(
            providers, devices, &emptySource, nullptr));
    ASSERT_NE(defaultMultiple, nullptr);
}

// Test error handling: unsupported index type
TEST_F(TestNpuCloner, UnsupportedIndexType) {
    const int d = 32;
    NpuClonerOptions options;
    ToNpuCloner cloner(g_testResources.get(), 0, options);

    // IndexLSH is a valid CPU Index but has no NPU implementation. Verify the
    // cloner rejects it before constructing any device index.
    IndexLSH unsupported(d, d);
    EXPECT_FAISS_THROW({
        std::unique_ptr<Index> npuIndex(cloner.clone_Index(&unsupported));
    });
}

// Test multiple NPU conversion (replication)
TEST_F(TestNpuCloner, MultipleNPU_Replication) {
    if (getNumDevices() < 2) {
        GTEST_SKIP() << "Need at least 2 NPU devices for this test";
    }

    const int d = 32;
    const int nb = 100;

    // Create CPU index
    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
    IndexFlatL2 cpuIndex(d);
    cpuIndex.add(nb, xb.data());

    // Create multiple providers (one per device)
    std::vector<StandardNpuResources> providers(2);
    std::vector<NpuResourcesProvider*> providerPtrs;
    for (auto& p : providers) {
        providerPtrs.push_back(&p);
    }

    std::vector<int> devices = {0, 1};

    // Convert to multiple NPUs (replication mode)
    NpuMultipleClonerOptions options;
    options.shard = false; // replication mode

    Index* multiNpuIndexPtr = index_cpu_to_npu_multiple(
            providerPtrs, devices, &cpuIndex, &options);
    ASSERT_NE(multiNpuIndexPtr, nullptr);
    std::unique_ptr<Index> multiNpuIndex(multiNpuIndexPtr);

    // Should be IndexReplicas
    auto* replicas = dynamic_cast<IndexReplicas*>(multiNpuIndex.get());
    ASSERT_NE(replicas, nullptr);
    EXPECT_EQ(replicas->count(), 2);

    // Verify each replica has correct data
    for (int i = 0; i < 2; ++i) {
        auto* replica = dynamic_cast<NpuIndexFlat*>(replicas->at(i));
        ASSERT_NE(replica, nullptr);
        EXPECT_EQ(replica->d, d);
        EXPECT_EQ(replica->ntotal, nb);
    }
}

// Test multiple NPU replication: add after conversion
TEST_F(TestNpuCloner, MultipleNPU_Replication_AddAfterConversion) {
    if (getNumDevices() < 2) {
        GTEST_SKIP() << "Need at least 2 NPU devices for this test";
    }

    const int d = 32;
    const int nb1 = 100; // Initial vectors
    const int nb2 = 50;  // Additional vectors to add

    // Create CPU index with initial data
    std::vector<float> xb1 = faiss::npu::randVecs((size_t)nb1, (size_t)d);
    IndexFlatL2 cpuIndex(d);
    cpuIndex.add(nb1, xb1.data());

    // Create multiple providers
    std::vector<StandardNpuResources> providers(2);
    std::vector<NpuResourcesProvider*> providerPtrs;
    for (auto& p : providers) {
        providerPtrs.push_back(&p);
    }

    std::vector<int> devices = {0, 1};

    // Convert to multiple NPUs (replication mode)
    NpuMultipleClonerOptions options;
    options.shard = false;

    Index* multiNpuIndexPtr = index_cpu_to_npu_multiple(
            providerPtrs, devices, &cpuIndex, &options);
    ASSERT_NE(multiNpuIndexPtr, nullptr);
    std::unique_ptr<IndexReplicas> replicas(
            dynamic_cast<IndexReplicas*>(multiNpuIndexPtr));
    ASSERT_NE(replicas, nullptr);
    EXPECT_EQ(replicas->count(), 2);

    // Verify initial state
    EXPECT_EQ(replicas->ntotal, nb1);
    for (int i = 0; i < 2; ++i) {
        auto* replica = dynamic_cast<NpuIndexFlat*>(replicas->at(i));
        ASSERT_NE(replica, nullptr);
        EXPECT_EQ(replica->ntotal, nb1);
    }

    // Add more vectors to the replicated index
    std::vector<float> xb2 = faiss::npu::randVecs((size_t)nb2, (size_t)d);
    replicas->add(nb2, xb2.data());

    // Verify all replicas have the new total
    EXPECT_EQ(replicas->ntotal, nb1 + nb2);
    for (int i = 0; i < 2; ++i) {
        // Set device context before accessing replica properties
        setCurrentDevice(devices[i]);
        auto* replica = dynamic_cast<NpuIndexFlat*>(replicas->at(i));
        ASSERT_NE(replica, nullptr);
        EXPECT_EQ(replica->ntotal, nb1 + nb2);
    }
}

// Test multiple NPU with dynamic device count
TEST_F(TestNpuCloner, MultipleNPU_DynamicDeviceCount) {
    int numDevices = getNumDevices();
    if (numDevices < 1) {
        GTEST_SKIP() << "No NPU devices available";
    }

    const int d = 32;
    const int nb = 200;

    // Create CPU index
    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
    IndexFlatL2 cpuIndex(d);
    cpuIndex.add(nb, xb.data());

    // Create providers for all available devices
    std::vector<StandardNpuResources> providers(numDevices);
    std::vector<NpuResourcesProvider*> providerPtrs;
    std::vector<int> devices;
    for (int i = 0; i < numDevices; ++i) {
        providerPtrs.push_back(&providers[i]);
        devices.push_back(i);
    }

    // Convert to multiple NPUs
    NpuMultipleClonerOptions options;
    options.shard = false;

    Index* multiNpuIndexPtr = index_cpu_to_npu_multiple(
            providerPtrs, devices, &cpuIndex, &options);
    ASSERT_NE(multiNpuIndexPtr, nullptr);
    std::unique_ptr<Index> multiNpuIndex(multiNpuIndexPtr);

    // Should be IndexReplicas (or single index if only 1 device)
    if (numDevices == 1) {
        // Single device returns the index directly
        auto* npuIndex = dynamic_cast<NpuIndexFlat*>(multiNpuIndex.get());
        ASSERT_NE(npuIndex, nullptr);
        EXPECT_EQ(npuIndex->d, d);
        EXPECT_EQ(npuIndex->ntotal, nb);

    } else {
        auto* replicas = dynamic_cast<IndexReplicas*>(multiNpuIndex.get());
        ASSERT_NE(replicas, nullptr);
        EXPECT_EQ(replicas->count(), numDevices);

        // Verify each replica has correct data
        for (int i = 0; i < numDevices; ++i) {
            auto* replica = dynamic_cast<NpuIndexFlat*>(replicas->at(i));
            ASSERT_NE(replica, nullptr);
            EXPECT_EQ(replica->d, d);
            EXPECT_EQ(replica->ntotal, nb);
        }
    }
}

// Test multiple NPU sharding for IndexFlat — clone_Index_to_shards
// splits data by id-range across devices and wraps in IndexShards.
TEST_F(TestNpuCloner, MultipleNPU_Sharding_IndexFlat) {
    if (getNumDevices() < 2) {
        GTEST_SKIP() << "Need at least 2 NPU devices for this test";
    }

    const int d = 32;
    const int nb = 200;

    // Create CPU index
    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
    IndexFlatL2 cpuIndex(d);
    cpuIndex.add(nb, xb.data());

    // Create multiple providers
    std::vector<StandardNpuResources> providers(2);
    std::vector<NpuResourcesProvider*> providerPtrs;
    for (auto& p : providers) {
        providerPtrs.push_back(&p);
    }

    std::vector<int> devices = {0, 1};

    NpuMultipleClonerOptions options;
    options.shard = true;
    options.reserveVecs = nb;

    Index* multiNpuIndexPtr = index_cpu_to_npu_multiple(
            providerPtrs, devices, &cpuIndex, &options);
    ASSERT_NE(multiNpuIndexPtr, nullptr);
    std::unique_ptr<Index> multiNpuIndex(multiNpuIndexPtr);

    // Should be IndexShards containing one NpuIndexFlat per device
    auto* shards = dynamic_cast<IndexShards*>(multiNpuIndex.get());
    ASSERT_NE(shards, nullptr);
    EXPECT_EQ(shards->count(), 2);
    EXPECT_EQ(shards->ntotal, nb);
    EXPECT_EQ(shards->d, d);

    for (int i = 0; i < 2; ++i) {
        auto* shard = dynamic_cast<NpuIndexFlat*>(shards->at(i));
        ASSERT_NE(shard, nullptr);
        EXPECT_EQ(shard->d, d);
    }
}

// Test multiple NPU -> CPU conversion
TEST_F(TestNpuCloner, MultipleNPU_ToCPU) {
    if (getNumDevices() < 2) {
        GTEST_SKIP() << "Need at least 2 NPU devices for this test";
    }

    const int d = 32;
    const int nb = 200;
    const int nq = 5;
    const int k = 3;

    // Create CPU index
    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
    std::vector<float> xq = faiss::npu::randVecs((size_t)nq, (size_t)d);
    IndexFlatL2 cpuIndex(d);
    cpuIndex.add(nb, xb.data());

    // Convert to multiple NPUs
    std::vector<StandardNpuResources> providers(2);
    std::vector<NpuResourcesProvider*> providerPtrs;
    for (auto& p : providers) {
        providerPtrs.push_back(&p);
    }

    std::vector<int> devices = {0, 1};
    NpuMultipleClonerOptions options;
    options.shard = false;

    Index* multiNpuIndexPtr = index_cpu_to_npu_multiple(
            providerPtrs, devices, &cpuIndex, &options);
    ASSERT_NE(multiNpuIndexPtr, nullptr);
    std::unique_ptr<IndexReplicas> replicas(
            dynamic_cast<IndexReplicas*>(multiNpuIndexPtr));
    ASSERT_NE(replicas, nullptr);

    // Convert back to CPU
    Index* cpuIndex2Ptr = index_npu_to_cpu(replicas.get());
    ASSERT_NE(cpuIndex2Ptr, nullptr);
    std::unique_ptr<IndexFlatL2> cpuIndex2(
            dynamic_cast<IndexFlatL2*>(cpuIndex2Ptr));
    ASSERT_NE(cpuIndex2, nullptr);

    // Verify properties
    EXPECT_EQ(cpuIndex2->d, d);
    EXPECT_EQ(cpuIndex2->ntotal, nb);

    // Verify search results match
    std::vector<float> cpu1Distances((size_t)nq * (size_t)k);
    std::vector<idx_t> cpu1Labels((size_t)nq * (size_t)k);
    cpuIndex.search(nq, xq.data(), k, cpu1Distances.data(), cpu1Labels.data());

    std::vector<float> cpu2Distances((size_t)nq * (size_t)k);
    std::vector<idx_t> cpu2Labels((size_t)nq * (size_t)k);
    cpuIndex2->search(
            nq, xq.data(), k, cpu2Distances.data(), cpu2Labels.data());

    // Use relative error tolerance for round-trip tests (accounts for float16
    // conversion precision) Allow 0.05% relative error, which is reasonable for
    // float16 round-trip conversions
    for (int i = 0; i < nq * k; ++i) {
        float expected = cpu1Distances[(size_t)i];
        float actual = cpu2Distances[(size_t)i];
        float absError = std::abs(expected - actual);
        // Use relative error: max(1e-5 absolute, 0.0005 * |expected|)
        // This handles both small and large distance values appropriately
        float tolerance = std::max(1e-5f, 0.0005f * std::abs(expected));
        EXPECT_LT(absError, tolerance)
                << "Round-trip distance mismatch at position " << i
                << ": expected " << expected << ", got " << actual << ", error "
                << absError << ", tolerance " << tolerance;
        EXPECT_EQ(cpu1Labels[(size_t)i], cpu2Labels[(size_t)i])
                << "Round-trip label mismatch at position " << i;
    }
}

// Test multiple NPU with mismatched provider/device count
TEST_F(TestNpuCloner, MultipleNPU_MismatchedCounts) {
    if (getNumDevices() < 2) {
        GTEST_SKIP() << "Need at least 2 NPU devices for this test";
    }

    const int d = 32;
    IndexFlatL2 cpuIndex(d);

    // Mismatched provider and device counts should fail
    std::vector<StandardNpuResources> providers(2);
    std::vector<NpuResourcesProvider*> providerPtrs;
    for (auto& p : providers) {
        providerPtrs.push_back(&p);
    }

    std::vector<int> devices = {0}; // Only 1 device, but 2 providers

    NpuMultipleClonerOptions options;
    options.shard = false;

    EXPECT_THROW(
            {
                Index* multiNpuIndexPtr = index_cpu_to_npu_multiple(
                        providerPtrs, devices, &cpuIndex, &options);
                if (multiNpuIndexPtr) {
                    delete multiNpuIndexPtr;
                }
            },
            faiss::FaissException);
}

// Test index_cpu_to_npu_multiple with IndexIVFPQ, shard=false →
// replicateData=true (full copy on each device). Verifies deviceList and search
// correctness.
TEST_F(TestNpuCloner, MultipleNPU_IVFPQ_Replication) {
    if (getNumDevices() < 2) {
        GTEST_SKIP() << "Need at least 2 NPU devices for this test";
    }

    const int d = 128;
    const int nb = 5000;
    const int nq = 32;
    const int k = 10;
    const int nlist = 128;
    const int M = 4;
    const int nbits = 8;

    // Create CPU IndexIVFPQ, train, add
    std::vector<float> xb = randVecs((size_t)nb, (size_t)d);
    for (size_t i = 0; i < (size_t)nb; ++i) {
        float norm = 0.0f;
        for (int j = 0; j < d; ++j)
            norm += xb[i * d + j] * xb[i * d + j];
        norm = std::sqrt(norm);
        if (norm > 1e-6f) {
            for (int j = 0; j < d; ++j)
                xb[i * d + j] /= norm;
        }
    }
    std::vector<float> xq = randVecs((size_t)nq, (size_t)d);

    IndexFlatIP quantizer(d);
    IndexIVFPQ cpuIndex(&quantizer, d, nlist, M, nbits, METRIC_INNER_PRODUCT);
    cpuIndex.by_residual = false;
    cpuIndex.cp.spherical = true;
    cpuIndex.cp.niter = 1;
    cpuIndex.pq.cp.niter = 1;
    cpuIndex.train(nb, xb.data());
    cpuIndex.add(nb, xb.data());
    cpuIndex.nprobe = 32;

    // CPU reference results
    std::vector<float> cpuDist((size_t)nq * (size_t)k);
    std::vector<idx_t> cpuLab((size_t)nq * (size_t)k);
    cpuIndex.search(nq, xq.data(), k, cpuDist.data(), cpuLab.data());

    // Providers for 2 devices
    std::vector<StandardNpuResources> providers(2);
    std::vector<NpuResourcesProvider*> providerPtrs;
    for (auto& p : providers) {
        providerPtrs.push_back(&p);
    }
    std::vector<int> devices = {0, 1};

    // shard=false → replicateData=true (replicated, full copy on each device)
    NpuMultipleClonerOptions options;
    options.shard = false;
    options.useFloat16 = true;
    options.verbose = true;

    Index* npuIndexPtr = index_cpu_to_npu_multiple(
            providerPtrs, devices, &cpuIndex, &options);
    ASSERT_NE(npuIndexPtr, nullptr);
    std::unique_ptr<Index> npuIndex(npuIndexPtr);

    // Must be a single NpuIndexIVFPQ with deviceList = {0, 1}
    auto* ivfpqNpu = dynamic_cast<NpuIndexIVFPQ*>(npuIndex.get());
    ASSERT_NE(ivfpqNpu, nullptr)
            << "Expected NpuIndexIVFPQ for multi-device IVFPQ clone";

    const auto& devList = ivfpqNpu->getDeviceList();
    ASSERT_EQ(devList.size(), 2);
    EXPECT_EQ(devList[0], 0);
    EXPECT_EQ(devList[1], 1);

    EXPECT_EQ(ivfpqNpu->d, d);
    EXPECT_EQ(ivfpqNpu->ntotal, nb);
    ivfpqNpu->nprobe = 32;

    // Verify search results against CPU reference (set overlap)
    std::vector<float> npuDist((size_t)nq * (size_t)k);
    std::vector<idx_t> npuLab((size_t)nq * (size_t)k);
    ivfpqNpu->search(nq, xq.data(), k, npuDist.data(), npuLab.data());

    int totalOverlap = 0;
    for (int64_t q = 0; q < (int64_t)nq; ++q) {
        std::unordered_set<idx_t> cpuSet(
                cpuLab.data() + q * k, cpuLab.data() + (q + 1) * k);
        std::unordered_set<idx_t> npuSet(
                npuLab.data() + q * k, npuLab.data() + (q + 1) * k);
        for (idx_t id : cpuSet) {
            if (npuSet.count(id)) {
                ++totalOverlap;
            }
        }
    }
    EXPECT_GE(totalOverlap, nq * k * 80 / 100)
            << "Replication: set overlap too low (" << totalOverlap << "/"
            << nq * k << ")";
}

// Test index_cpu_to_npu_multiple with IndexIVFPQ, shard=true →
// replicateData=false (inverted lists sharded across devices). Verifies
// deviceList and search correctness.
TEST_F(TestNpuCloner, MultipleNPU_IVFPQ_Sharding) {
    if (getNumDevices() < 2) {
        GTEST_SKIP() << "Need at least 2 NPU devices for this test";
    }

    const int d = 128;
    const int nb = 5000;
    const int nq = 32;
    const int k = 10;
    const int nlist = 128;
    const int M = 4;
    const int nbits = 8;

    // Create CPU IndexIVFPQ, train, add
    std::vector<float> xb = randVecs((size_t)nb, (size_t)d);
    for (size_t i = 0; i < (size_t)nb; ++i) {
        float norm = 0.0f;
        for (int j = 0; j < d; ++j)
            norm += xb[i * d + j] * xb[i * d + j];
        norm = std::sqrt(norm);
        if (norm > 1e-6f) {
            for (int j = 0; j < d; ++j)
                xb[i * d + j] /= norm;
        }
    }
    std::vector<float> xq = randVecs((size_t)nq, (size_t)d);

    IndexFlatIP quantizer(d);
    IndexIVFPQ cpuIndex(&quantizer, d, nlist, M, nbits, METRIC_INNER_PRODUCT);
    cpuIndex.by_residual = false;
    cpuIndex.cp.spherical = true;
    cpuIndex.cp.niter = 1;
    cpuIndex.pq.cp.niter = 1;
    cpuIndex.train(nb, xb.data());
    cpuIndex.add(nb, xb.data());
    cpuIndex.nprobe = 32;

    // CPU reference results
    std::vector<float> cpuDist((size_t)nq * (size_t)k);
    std::vector<idx_t> cpuLab((size_t)nq * (size_t)k);
    cpuIndex.search(nq, xq.data(), k, cpuDist.data(), cpuLab.data());

    // Providers for 2 devices
    std::vector<StandardNpuResources> providers(2);
    std::vector<NpuResourcesProvider*> providerPtrs;
    for (auto& p : providers) {
        providerPtrs.push_back(&p);
    }
    std::vector<int> devices = {0, 1};

    // shard=true → replicateData=false (sharded, lists distributed)
    NpuMultipleClonerOptions options;
    options.shard = true;
    options.useFloat16 = true;

    Index* npuIndexPtr = index_cpu_to_npu_multiple(
            providerPtrs, devices, &cpuIndex, &options);
    ASSERT_NE(npuIndexPtr, nullptr);
    std::unique_ptr<Index> npuIndex(npuIndexPtr);

    // Must be a single NpuIndexIVFPQ with deviceList = {0, 1}
    auto* ivfpqNpu = dynamic_cast<NpuIndexIVFPQ*>(npuIndex.get());
    ASSERT_NE(ivfpqNpu, nullptr)
            << "Expected NpuIndexIVFPQ for multi-device IVFPQ clone";

    const auto& devList = ivfpqNpu->getDeviceList();
    ASSERT_EQ(devList.size(), 2);
    EXPECT_EQ(devList[0], 0);
    EXPECT_EQ(devList[1], 1);

    EXPECT_EQ(ivfpqNpu->d, d);
    EXPECT_EQ(ivfpqNpu->ntotal, nb);
    ivfpqNpu->nprobe = 32;

    // Verify search results against CPU reference (set overlap)
    std::vector<float> npuDist((size_t)nq * (size_t)k);
    std::vector<idx_t> npuLab((size_t)nq * (size_t)k);
    ivfpqNpu->search(nq, xq.data(), k, npuDist.data(), npuLab.data());

    int totalOverlap = 0;
    for (int64_t q = 0; q < (int64_t)nq; ++q) {
        std::unordered_set<idx_t> cpuSet(
                cpuLab.data() + q * k, cpuLab.data() + (q + 1) * k);
        std::unordered_set<idx_t> npuSet(
                npuLab.data() + q * k, npuLab.data() + (q + 1) * k);
        for (idx_t id : cpuSet) {
            if (npuSet.count(id)) {
                ++totalOverlap;
            }
        }
    }
    EXPECT_GE(totalOverlap, nq * k * 80 / 100)
            << "Sharding: set overlap too low (" << totalOverlap << "/"
            << nq * k << ")";
}

// Test that copyFrom and copyTo work correctly through cloner
TEST_F(TestNpuCloner, CopyFromCopyTo_Consistency) {
    const int d = 64;
    const int nb = 500;

    // Create CPU index
    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
    IndexFlatL2 cpuIndex(d);
    cpuIndex.add(nb, xb.data());

    // Convert to NPU
    NpuClonerOptions options;
    Index* npuIndexPtr =
            index_cpu_to_npu(g_testResources.get(), 0, &cpuIndex, &options);
    ASSERT_NE(npuIndexPtr, nullptr);
    std::unique_ptr<NpuIndexFlat> npuIndex(
            dynamic_cast<NpuIndexFlat*>(npuIndexPtr));
    ASSERT_NE(npuIndex, nullptr);

    // Convert back to CPU using copyTo
    IndexFlatL2 cpuIndex2(d);
    npuIndex->copyTo(&cpuIndex2);

    // Verify consistency
    EXPECT_EQ(cpuIndex2.d, d);
    EXPECT_EQ(cpuIndex2.ntotal, nb);
    EXPECT_EQ(cpuIndex2.metric_type, METRIC_L2);

    // Compare data
    const float* cpu1Data = cpuIndex.get_xb();
    const float* cpu2Data = cpuIndex2.get_xb();
    constexpr float kEps = 1e-3f;
    for (int i = 0; i < nb * d; ++i) {
        EXPECT_NEAR(cpu1Data[(size_t)i], cpu2Data[(size_t)i], kEps)
                << "Data mismatch at position " << i;
    }
}

// Test that CPU -> NPU clone preserves base vectors data
TEST_F(TestNpuCloner, CPUToNPU_BaseVectorsConsistency) {
    const int d = 64;
    const int nb = 500;

    // Create CPU index
    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
    IndexFlatL2 cpuIndex(d);
    cpuIndex.add(nb, xb.data());

    // Get original CPU data
    const float* cpuData = cpuIndex.get_xb();

    // Convert to NPU
    NpuClonerOptions options;
    Index* npuIndexPtr =
            index_cpu_to_npu(g_testResources.get(), 0, &cpuIndex, &options);
    ASSERT_NE(npuIndexPtr, nullptr);
    std::unique_ptr<NpuIndexFlat> npuIndex(
            dynamic_cast<NpuIndexFlat*>(npuIndexPtr));
    ASSERT_NE(npuIndex, nullptr);

    // Verify basic properties
    EXPECT_EQ(npuIndex->d, d);
    EXPECT_EQ(npuIndex->ntotal, nb);
    EXPECT_EQ(npuIndex->metric_type, METRIC_L2);

    // Reconstruct all vectors from NPU index
    std::vector<float> npuData((size_t)nb * (size_t)d);
    npuIndex->reconstruct_n(0, nb, npuData.data());

    // Compare base vectors (allowing for fp16 precision differences)
    constexpr float kEps = 1e-3f;
    for (int i = 0; i < nb * d; ++i) {
        EXPECT_NEAR(cpuData[(size_t)i], npuData[(size_t)i], kEps)
                << "Base vector mismatch at position " << i << " (vector "
                << i / d << ", dim " << i % d << ")";
    }
}

// Test that NPU -> CPU clone preserves base vectors data
TEST_F(TestNpuCloner, NPUToCPU_BaseVectorsConsistency) {
    const int d = 32;
    const int nb = 200;

    // Create CPU index
    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
    IndexFlatL2 cpuIndex1(d);
    cpuIndex1.add(nb, xb.data());

    // Get original CPU data
    const float* cpu1Data = cpuIndex1.get_xb();

    // Convert to NPU
    NpuClonerOptions options;
    Index* npuIndexPtr =
            index_cpu_to_npu(g_testResources.get(), 0, &cpuIndex1, &options);
    ASSERT_NE(npuIndexPtr, nullptr);
    std::unique_ptr<Index> npuIndex(npuIndexPtr);

    // Convert back to CPU
    Index* cpuIndex2Ptr = index_npu_to_cpu(npuIndex.get());
    ASSERT_NE(cpuIndex2Ptr, nullptr);
    std::unique_ptr<IndexFlatL2> cpuIndex2(
            dynamic_cast<IndexFlatL2*>(cpuIndex2Ptr));
    ASSERT_NE(cpuIndex2, nullptr);

    // Verify basic properties
    EXPECT_EQ(cpuIndex2->d, d);
    EXPECT_EQ(cpuIndex2->ntotal, nb);
    EXPECT_EQ(cpuIndex2->metric_type, METRIC_L2);

    // Get reconstructed CPU data
    const float* cpu2Data = cpuIndex2->get_xb();

    // Compare base vectors (allowing for fp16 precision differences)
    constexpr float kEps = 1e-3f;
    for (int i = 0; i < nb * d; ++i) {
        EXPECT_NEAR(cpu1Data[(size_t)i], cpu2Data[(size_t)i], kEps)
                << "Base vector mismatch at position " << i << " (vector "
                << i / d << ", dim " << i % d << ")";
    }
}

// Test that round-trip clone preserves base vectors data
TEST_F(TestNpuCloner, RoundTrip_BaseVectorsConsistency) {
    const int d = 48;
    const int nb = 300;

    // Create CPU index
    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
    IndexFlatL2 cpuIndex1(d);
    cpuIndex1.add(nb, xb.data());

    // Get original CPU data
    const float* cpu1Data = cpuIndex1.get_xb();

    // CPU -> NPU -> CPU round trip
    NpuClonerOptions options;
    Index* npuIndexPtr =
            index_cpu_to_npu(g_testResources.get(), 0, &cpuIndex1, &options);
    ASSERT_NE(npuIndexPtr, nullptr);
    std::unique_ptr<Index> npuIndex(npuIndexPtr);

    Index* cpuIndex2Ptr = index_npu_to_cpu(npuIndex.get());
    ASSERT_NE(cpuIndex2Ptr, nullptr);
    std::unique_ptr<IndexFlatL2> cpuIndex2(
            dynamic_cast<IndexFlatL2*>(cpuIndex2Ptr));
    ASSERT_NE(cpuIndex2, nullptr);

    // Get round-trip CPU data
    const float* cpu2Data = cpuIndex2->get_xb();

    // Compare base vectors (allowing for fp16 precision differences)
    constexpr float kEps = 1e-3f;
    for (int i = 0; i < nb * d; ++i) {
        EXPECT_NEAR(cpu1Data[(size_t)i], cpu2Data[(size_t)i], kEps)
                << "Round-trip base vector mismatch at position " << i
                << " (vector " << i / d << ", dim " << i % d << ")";
    }
}

// Test cloner options (storageType)
TEST_F(TestNpuCloner, ClonerOptions_StorageTypeFloat16) {
    const int d = 32;
    const int nb = 100;

    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
    IndexFlatL2 cpuIndex(d);
    cpuIndex.add(nb, xb.data());

    // Test with explicit Float16 storage (default)
    {
        NpuClonerOptions options;
        options.storageType = NpuFlatStorageFloat16;
        Index* npuIndexPtr =
                index_cpu_to_npu(g_testResources.get(), 0, &cpuIndex, &options);
        ASSERT_NE(npuIndexPtr, nullptr);
        std::unique_ptr<Index> npuIndex(npuIndexPtr);
        EXPECT_EQ(npuIndex->d, d);
        EXPECT_EQ(npuIndex->ntotal, nb);
        EXPECT_EQ(npuIndex->metric_type, METRIC_L2);
        auto* flat = dynamic_cast<NpuIndexFlat*>(npuIndex.get());
        ASSERT_NE(flat, nullptr);
        auto* data = flat->getNpuData();
        ASSERT_NE(data, nullptr);
        EXPECT_TRUE(data->getUseFloat16());
        // npuIndex will be automatically deleted when it goes out of scope
    }
}

TEST_F(TestNpuCloner, ClonerRejectsInt8StorageForFloatIndex) {
    constexpr int dim = 8;
    IndexFlatL2 cpuIndex(dim);

    NpuClonerOptions options;
    options.storageType = NpuFlatStorageInt8;
    ToNpuCloner cloner(g_testResources.get(), 0, options);
    EXPECT_FAISS_THROW(cloner.clone_Index(&cpuIndex));
}

// Test IndexShards conversion (NPU -> CPU)
TEST_F(TestNpuCloner, IndexShards_NPUToCPU) {
    const int d = 32;
    const int nb = 200;

    // Create multiple NPU indices manually
    auto resources = g_testResources->getResources();
    std::vector<std::unique_ptr<NpuIndexFlatL2>> npuIndices;
    std::vector<Index*> indexPtrs;

    // Split data across two indices
    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
    int nb1 = nb / 2;
    int nb2 = nb - nb1;

    auto idx1 = std::make_unique<NpuIndexFlatL2>(resources, d);
    idx1->add(nb1, xb.data());
    indexPtrs.push_back(idx1.get());
    npuIndices.push_back(std::move(idx1));

    auto idx2 = std::make_unique<NpuIndexFlatL2>(resources, d);
    idx2->add(nb2, xb.data() + (size_t)nb1 * (size_t)d);
    indexPtrs.push_back(idx2.get());
    npuIndices.push_back(std::move(idx2));

    // Create IndexShards
    // IndexShards(d, threaded, successive_ids): the second argument is
    // `threaded`. Ownership is own_indices (default false), so npuIndices keeps
    // owning the shards.
    IndexShards shards(d, true);
    for (auto* idx : indexPtrs) {
        shards.add_shard(idx);
    }

    // Convert IndexShards to CPU
    Index* cpuIndexPtr = index_npu_to_cpu(&shards);
    ASSERT_NE(cpuIndexPtr, nullptr);
    std::unique_ptr<IndexFlatL2> cpuIndex(
            dynamic_cast<IndexFlatL2*>(cpuIndexPtr));
    ASSERT_NE(cpuIndex, nullptr);

    // Verify merged index
    EXPECT_EQ(cpuIndex->d, d);
    EXPECT_EQ(cpuIndex->ntotal, nb);
}

// Test IndexReplicas conversion (NPU -> CPU)
TEST_F(TestNpuCloner, IndexReplicas_NPUToCPU) {
    const int d = 32;
    const int nb = 100;

    // Create two identical NPU indices
    auto resources = g_testResources->getResources();
    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);

    auto idx1 = std::make_unique<NpuIndexFlatL2>(resources, d);
    idx1->add(nb, xb.data());

    auto idx2 = std::make_unique<NpuIndexFlatL2>(resources, d);
    idx2->add(nb, xb.data());

    // Create IndexReplicas. The second constructor argument is `threaded`, not
    // ownership, so own_indices must be set explicitly before releasing the
    // unique_ptrs or both NPU indices leak.
    IndexReplicas replicas(d, true);
    replicas.own_indices = true;
    replicas.addIndex(idx1.release());
    replicas.addIndex(idx2.release());

    // Convert to CPU (should clone one replica)
    Index* cpuIndexPtr = index_npu_to_cpu(&replicas);
    ASSERT_NE(cpuIndexPtr, nullptr);
    std::unique_ptr<IndexFlatL2> cpuIndex(
            dynamic_cast<IndexFlatL2*>(cpuIndexPtr));
    ASSERT_NE(cpuIndex, nullptr);

    // Verify
    EXPECT_EQ(cpuIndex->d, d);
    EXPECT_EQ(cpuIndex->ntotal, nb);
}

// Test IndexShards conversion (NPU -> CPU) with IndexIVFPQ shards
TEST_F(TestNpuCloner, IndexShards_IVFPQ_NPUToCPU) {
    const int d = 32;
    const int nlist = 64;
    const int M = 4;
    const int nbits = 8;
    const int nb = 40;

    IndexFlatL2 quantizer(d);
    IndexIVFPQ cpuIvf(&quantizer, d, nlist, M, nbits);
    cpuIvf.by_residual = false;
    std::vector<float> trainVecs = faiss::npu::randVecs(300, d);
    cpuIvf.train(300, trainVecs.data());

    NpuIndexIVFPQConfig config;

    // Create two NpuIndexIVFPQ shards
    auto idx1 = std::make_unique<NpuIndexIVFPQ>(
            g_testResources.get(), &cpuIvf, config);
    auto idx2 = std::make_unique<NpuIndexIVFPQ>(
            g_testResources.get(), &cpuIvf, config);

    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
    idx1->add(nb / 2, xb.data());
    idx2->add(nb / 2, xb.data() + (nb / 2) * d);

    for (bool successiveIds : {true, false}) {
        IndexShards shards(d, successiveIds, successiveIds);
        shards.add_shard(idx1.get());
        shards.add_shard(idx2.get());

        Index* cpuIndexPtr = index_npu_to_cpu(&shards);
        ASSERT_NE(cpuIndexPtr, nullptr);
        std::unique_ptr<IndexIVFPQ> cpuIndex(
                dynamic_cast<IndexIVFPQ*>(cpuIndexPtr));
        ASSERT_NE(cpuIndex, nullptr);
        EXPECT_EQ(cpuIndex->ntotal, nb);
    }
}

// Test ToNpuClonerMultiple options, shard types, and clone_Index_to_shards
TEST_F(TestNpuCloner, ToNpuClonerMultiple_ShardTypesAndEdgeBranches) {
    FAISS_NPU_SKIP_IF_FEWER_DEVICES(2);

    std::vector<StandardNpuResources> providers(2);
    std::vector<NpuResourcesProvider*> providerPtrs;
    for (auto& p : providers) {
        providerPtrs.push_back(&p);
    }
    std::vector<int> devices = {0, 1};

    const int d = 16;
    const int nlist = 64;
    const int M = 2;
    const int nbits = 8;
    const int nb = 30;

    IndexFlatIP quantizer(d);
    IndexIVFPQ cpuIvf(&quantizer, d, nlist, M, nbits, METRIC_INNER_PRODUCT);
    cpuIvf.by_residual = false;
    std::vector<float> trainVecs = faiss::npu::randVecs(300, d);
    cpuIvf.train(300, trainVecs.data());
    std::vector<float> xb = faiss::npu::randVecs(nb, d);
    cpuIvf.add(nb, xb.data());

    // Shard a populated IVFPQ with the default shard_type; the explicit
    // id-mod/id-range/list-range modes live in CopyIvfShardSupportsSubsetModes.
    {
        NpuMultipleClonerOptions options;
        options.reserveVecs = 100;
        ToNpuClonerMultiple cloner(providerPtrs, devices, options);
        Index* shardsIndex = cloner.clone_Index_to_shards(&cpuIvf);
        ASSERT_NE(shardsIndex, nullptr);
        std::unique_ptr<Index> holder(shardsIndex);
        EXPECT_EQ(shardsIndex->ntotal, nb);
    }

    // Test clone_Index on an empty IndexIVFPQ with reserveVecs > 0
    {
        IndexFlatIP emptyQuantizer(d);
        IndexIVFPQ emptyIvf(
                &emptyQuantizer, d, nlist, M, nbits, METRIC_INNER_PRODUCT);
        emptyIvf.by_residual = false;
        emptyIvf.train(300, trainVecs.data());
        NpuMultipleClonerOptions options;
        options.reserveVecs = 500;
        ToNpuClonerMultiple cloner(providerPtrs, devices, options);
        Index* multiIdx = cloner.clone_Index(&emptyIvf);
        ASSERT_NE(multiIdx, nullptr);
        std::unique_ptr<Index> holder(multiIdx);
        EXPECT_EQ(multiIdx->ntotal, 0);
    }
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    faiss::npu::setTestSeed(102);
    return RUN_ALL_TESTS();
}
