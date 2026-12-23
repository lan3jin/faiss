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
#include <faiss/IndexIVFPQ.h>
#include <faiss/IndexLSH.h>
#include <faiss/impl/FaissException.h>
#include <faiss/invlists/InvertedLists.h>
#include <faiss/npu/NpuCloner.h>
#include <faiss/npu/NpuIndexFlat.h>
#include <faiss/npu/NpuResources.h>
#include <faiss/npu/StandardNpuResources.h>
#define private public
#define protected public
#include <faiss/npu/NpuIndexIVF.h>
#include <faiss/npu/NpuIndexIVFPQ.h>
#include <faiss/npu/impl/IVFBase.h>
#include <faiss/npu/impl/IVFPQ.h>
#undef protected
#undef private
// Compile the unchanged implementation in this test translation unit so its
// anonymous-namespace sampling helpers are testable without exporting them in
// production headers. The static faiss archive need not supply this object.
#include <faiss/npu/test/TestAclFault.h>
#include <faiss/npu/test/TestAllocationFailure.h>
#include <faiss/npu/test/TestUtils.h>
#include <faiss/npu/utils/CoarseAssignOp.h>
#include <faiss/npu/utils/CopyUtils.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/Float16.h>
#include <faiss/npu/utils/NpuKmeans.h>
#include <faiss/utils/distances.h>
#include <faiss/npu/NpuIndexIVFPQ.cpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace faiss::npu;
using faiss::idx_t;
using faiss::METRIC_INNER_PRODUCT;
using faiss::METRIC_L2;

static std::unique_ptr<StandardNpuResources> g_testResources;

static void ensureGlobalResources() {
    if (getNumDevices() > 0) {
        if (!g_testResources) {
            g_testResources = std::make_unique<StandardNpuResources>();
        }
        setCurrentDevice(0);
    }
}

// C++17 constructs the returned prvalue directly in the caller's local object.
static IVFPQ makeIvfpqForTest(
        NpuResources* resources,
        int dim,
        idx_t nlist,
        int subQuantizers,
        int bitsPerCode,
        bool useFloat16LookupTables = true,
        faiss::MetricType metric = METRIC_L2,
        bool byResidual = false,
        MemorySpace space = MemorySpace::Device) {
    return IVFPQ(
            resources,
            dim,
            nlist,
            metric,
            0.0f,
            subQuantizers,
            bitsPerCode,
            useFloat16LookupTables,
            byResidual,
            INDICES_64_BIT,
            space);
}

// Keep each two-device test's remaining options explicit at its call site.
static NpuIndexIVFPQConfig twoDeviceConfig() {
    NpuIndexIVFPQConfig config;
    config.deviceList = {0, 1};
    return config;
}

// Exercise the existing IVFPQ entry points as well as the shared trainer.
template <class... A>
static void trainKMeans(A&&... a) {
    IVFPQ::trainKMeansOnNpu(std::forward<A>(a)..., METRIC_L2, false);
}

template <class... A>
static void trainKMeansDistributed(A&&... a) {
    IVFPQ::trainKMeansOnNpuDistributed(std::forward<A>(a)..., METRIC_L2, false);
}

// Whole-buffer transfers sized from the host side of the pair.
template <class T>
static void copyHostToDevice(T* device, const std::vector<T>& host) {
    const size_t bytes = host.size() * sizeof(T);
    ACL_VERIFY(aclrtMemcpy(
            device, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
}

template <class T>
static void copyDeviceToHost(std::vector<T>& host, const T* device) {
    const size_t bytes = host.size() * sizeof(T);
    ACL_VERIFY(aclrtMemcpy(
            host.data(), bytes, device, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
}

// ============================================================
// IVFBase impl-layer tests
// ============================================================

class TestNpuIVFBase : public ::testing::Test {
   protected:
    void SetUp() override {
        FAISS_NPU_SKIP_IF_NO_DEVICE();
        ensureGlobalResources();
        resources_ = std::make_shared<StandardNpuResources>();
        setCurrentDevice(0);
        dim_ = 64;
        nlist_ = 64;
    }

    void TearDown() override {
        if (resources_) {
            aclrtStream stream =
                    resources_->getResources().get()->getDefaultStream(0);
            aclrtSynchronizeStream(stream);
        }
    }

    /// The delegate the impl-layer classes take.
    NpuResources* res() const {
        return resources_->getResources().get();
    }

    std::shared_ptr<StandardNpuResources> resources_;
    int dim_;
    idx_t nlist_;
};

TEST_F(TestNpuIVFBase, TestSetIVFCentroids) {
    IVFPQ ivfpq(
            resources_->getResources().get(),
            dim_,
            nlist_,
            faiss::METRIC_L2,
            0.0f,
            8,
            8,
            true,
            false,
            INDICES_64_BIT,
            MemorySpace::Device);

    EXPECT_EQ(ivfpq.getSize(), 0);
    EXPECT_EQ(ivfpq.getNumLists(), nlist_);

    // A null centroid buffer is an explicit no-op.
    EXPECT_NO_THROW(ivfpq.setIVFCentroids(nullptr, nlist_));

    std::vector<float> centroids(nlist_ * dim_);
    for (idx_t i = 0; i < nlist_ * dim_; i++) {
        centroids[i] = static_cast<float>(i) / 100.0f;
    }
    ivfpq.setIVFCentroids(centroids.data(), nlist_);
    EXPECT_EQ(ivfpq.getNumLists(), nlist_);

    // reset() clears the inverted lists but keeps the index usable
    ivfpq.reset();
    EXPECT_EQ(ivfpq.getSize(), 0);
}

TEST_F(TestNpuIVFBase, TestGetListLength) {
    IVFPQ ivfpq(
            resources_->getResources().get(),
            dim_,
            nlist_,
            faiss::METRIC_L2,
            0.0f,
            8,
            8,
            true,
            false,
            INDICES_64_BIT,
            MemorySpace::Device);
    for (idx_t i = 0; i < nlist_; i++) {
        EXPECT_EQ(ivfpq.getListLength(i), 0);
    }

    // The first invalid upper-bound list id must be rejected before indexing
    // host or device list storage. Negative ids are intentionally not passed
    // to the impl layer because its current guard only checks the upper bound.
    EXPECT_FAISS_THROW(ivfpq.getListLength(nlist_));
    EXPECT_FAISS_THROW(ivfpq.getListIndices(nlist_));
    EXPECT_FAISS_THROW(ivfpq.getListVectorData(nlist_, false));

    // Negative list IDs are outside the upstream implementation's checked
    // contract. Exercise its upper-bound checks without an invalid access.

    // Reserving fewer vectors than lists performs no allocation; reclaiming
    // an empty index remains a no-op.
    EXPECT_NO_THROW(ivfpq.reserveMemory(nlist_ - 1));
    EXPECT_EQ(ivfpq.reclaimMemory(), 0U);
}

TEST_F(TestNpuIVFBase, CopiesInvertedListsToAndFromDeviceStorage) {
    constexpr int codeSize = 8;
    std::unique_ptr<IVFBase> base = std::make_unique<IVFPQ>(
            res(),
            dim_,
            nlist_,
            METRIC_L2,
            0.0f,
            codeSize,
            8,
            true,
            false,
            INDICES_64_BIT,
            MemorySpace::Device);
    EXPECT_EQ(base->getDim(), dim_);

    faiss::ArrayInvertedLists source(nlist_, codeSize);
    const std::vector<idx_t> ids0 = {11, 17, 23};
    const std::vector<uint8_t> codes0 = {1,  2,  3,  4,  5,  6,  7,  8,
                                         9,  10, 11, 12, 13, 14, 15, 16,
                                         17, 18, 19, 20, 21, 22, 23, 24};
    const std::vector<idx_t> ids7 = {31, 37};
    const std::vector<uint8_t> codes7 = {
            25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40};
    source.add_entries(0, ids0.size(), ids0.data(), codes0.data());
    source.add_entries(7, ids7.size(), ids7.data(), codes7.data());

    base->copyInvertedListsFrom(&source);
    EXPECT_EQ(base->getListLength(0), (idx_t)ids0.size());
    EXPECT_EQ(base->getListLength(7), (idx_t)ids7.size());
    EXPECT_EQ(base->getListIndices(0), ids0);
    EXPECT_EQ(base->getListIndices(7), ids7);
    EXPECT_EQ(base->getListVectorData(0, false), codes0);
    EXPECT_EQ(base->getListVectorData(7, false), codes7);

    faiss::ArrayInvertedLists destination(nlist_, codeSize);
    base->copyInvertedListsTo(&destination);
    for (idx_t listId : {idx_t(0), idx_t(7)}) {
        ASSERT_EQ(destination.list_size(listId), source.list_size(listId));
        const size_t listSize = source.list_size(listId);
        faiss::InvertedLists::ScopedIds expectedIds(&source, listId);
        faiss::InvertedLists::ScopedIds actualIds(&destination, listId);
        EXPECT_TRUE(std::equal(
                expectedIds.get(),
                expectedIds.get() + listSize,
                actualIds.get()));
        faiss::InvertedLists::ScopedCodes expectedCodes(&source, listId);
        faiss::InvertedLists::ScopedCodes actualCodes(&destination, listId);
        EXPECT_TRUE(std::equal(
                expectedCodes.get(),
                expectedCodes.get() + listSize * codeSize,
                actualCodes.get()));
    }
}

TEST_F(TestNpuIVFBase, CopyNullInvertedListsLeavesEmptyStorage) {
    auto ivfpq = makeIvfpqForTest(res(), dim_, nlist_, 8, 8);

    // A missing CPU inverted-list object represents an empty source in this
    // low-level copy helper and must leave all spans empty.
    EXPECT_NO_THROW(ivfpq.copyInvertedListsFrom(nullptr));
    EXPECT_EQ(ivfpq.getSize(), 0);
    EXPECT_EQ(ivfpq.getListLength(0), 0);
    EXPECT_TRUE(ivfpq.getListIndices(0).empty());
    EXPECT_TRUE(ivfpq.getListVectorData(0, false).empty());
}

TEST_F(TestNpuIVFBase, UpdatesOnlyFromATrainedShapeCompatibleQuantizer) {
    auto ivfpq = makeIvfpqForTest(res(), dim_, nlist_, 8, 8);

    faiss::IndexFlatL2 untrained(dim_);
    untrained.is_trained = false;
    EXPECT_FAISS_THROW(ivfpq.updateQuantizer(&untrained));

    faiss::IndexFlatL2 wrongDimension(dim_ + 1);
    EXPECT_FAISS_THROW(ivfpq.updateQuantizer(&wrongDimension));

    faiss::IndexFlatL2 missingCentroids(dim_);
    EXPECT_FAISS_THROW(ivfpq.updateQuantizer(&missingCentroids));

    faiss::IndexFlatL2 badNtotal(dim_);
    badNtotal.is_trained = true;
    badNtotal.ntotal = nlist_ - 1;
    EXPECT_FAISS_THROW(ivfpq.updateQuantizer(&badNtotal));

    std::vector<float> centroids(static_cast<size_t>(nlist_) * dim_);
    fillRatio(centroids, 1, dim_);
    faiss::IndexFlatL2 quantizer(dim_);
    quantizer.add(nlist_, centroids.data());
    EXPECT_NO_THROW(ivfpq.updateQuantizer(&quantizer));
}

TEST_F(TestNpuIVFBase, CoarseSearchReturnsIdsDistancesAndOptionalVectors) {
    constexpr int dim = 2;
    constexpr idx_t nlist = 2;
    constexpr idx_t nq = 2;
    constexpr int nprobe = 1;
    auto ivfpq = makeIvfpqForTest(res(), dim, nlist, 1, 8, false);

    const std::vector<float> centroidsHost = {0.0f, 0.0f, 10.0f, 10.0f};
    faiss::IndexFlatL2 quantizer(dim);
    quantizer.add(nlist, centroidsHost.data());
    const std::vector<float> queriesHost = {0.25f, -0.5f, 9.5f, 10.25f};

    auto* resources = res();
    aclrtStream stream = resources->getDefaultStreamCurrentDevice();
    const auto alloc = makeDevAlloc(AllocType::Other, stream);
    DeviceTensor<float, 2, true> queries(resources, alloc, {nq, dim});
    DeviceTensor<float, 2, true> distances(resources, alloc, {nq, nprobe});
    DeviceTensor<idx_t, 2, true> indices(resources, alloc, {nq, nprobe});
    DeviceTensor<float, 3, true> residuals(resources, alloc, {nq, nprobe, dim});
    DeviceTensor<float, 3, true> centroids(resources, alloc, {nq, nprobe, dim});
    copyHostToDevice(queries.data(), queriesHost);

    ivfpq.searchCoarseQuantizer_(
            &quantizer,
            nprobe,
            queries,
            distances,
            indices,
            &residuals,
            &centroids);

    std::vector<float> distancesHost(nq * nprobe);
    std::vector<idx_t> indicesHost(nq * nprobe);
    std::vector<float> residualsHost(nq * nprobe * dim);
    std::vector<float> selectedCentroidsHost(nq * nprobe * dim);
    copyDeviceToHost(distancesHost, distances.data());
    copyDeviceToHost(indicesHost, indices.data());
    copyDeviceToHost(residualsHost, residuals.data());
    copyDeviceToHost(selectedCentroidsHost, centroids.data());

    EXPECT_EQ(indicesHost, std::vector<idx_t>({0, 1}));
    EXPECT_NEAR(distancesHost[0], 0.3125f, 1e-6f);
    EXPECT_NEAR(distancesHost[1], 0.3125f, 1e-6f);
    EXPECT_EQ(residualsHost, std::vector<float>({0.25f, -0.5f, -0.5f, 0.25f}));
    EXPECT_EQ(
            selectedCentroidsHost,
            std::vector<float>({0.0f, 0.0f, 10.0f, 10.0f}));

    // Optional outputs may be omitted without changing coarse ids/distances.
    EXPECT_NO_THROW(ivfpq.searchCoarseQuantizer_(
            &quantizer, nprobe, queries, distances, indices, nullptr, nullptr));
}

// ============================================================
// IVFPQ impl-layer tests
// ============================================================

class TestNpuIVFPQ : public ::testing::Test {
   protected:
    /// C++17 constructs the returned prvalue directly in the caller's object.
    template <class Index = NpuIndexIVFPQ>
    Index makeIndex(
            const NpuIndexIVFPQConfig& config,
            faiss::MetricType metric = METRIC_L2,
            bool byResidual = false,
            idx_t nlist = 0) {
        auto* provider = resources_.get();
        const idx_t lists = nlist > 0 ? nlist : nlist_;
        return Index(
                provider, dim_, lists, M_, nbits_, metric, byResidual, config);
    }

    void checkScanBoundary(
            int subQuantizers,
            idx_t vectorCount,
            idx_t firstId,
            int nprobe);

    void checkEmptySearch(
            faiss::MetricType metric,
            bool residual,
            int k,
            float emptyDistance);

    void SetUp() override {
        FAISS_NPU_SKIP_IF_NO_DEVICE();
        ensureGlobalResources();
        resources_ = std::make_shared<StandardNpuResources>();
        setCurrentDevice(0);
        dim_ = 64;
        nlist_ = 64;
        M_ = 8;
        nbits_ = 8;
    }

    void TearDown() override {
        if (resources_) {
            aclrtStream stream =
                    resources_->getResources().get()->getDefaultStream(0);
            aclrtSynchronizeStream(stream);
        }
    }

    /// The delegate the impl-layer classes take.
    NpuResources* res() const {
        return resources_->getResources().get();
    }

    std::shared_ptr<StandardNpuResources> resources_;
    int dim_;
    idx_t nlist_;
    int M_;
    int nbits_;
};

TEST_F(TestNpuIVFPQ, RejectsMalformedCoarseCentroidsBeforeReset) {
    auto index = makeIndex({});
    std::vector<float> centroids(nlist_ * dim_);
    std::iota(centroids.begin(), centroids.end(), 0.0f);
    index.setCoarseCentroids_(centroids);

    // Cover both a partial row and a whole extra centroid.
    for (size_t extra : {size_t{1}, static_cast<size_t>(dim_)}) {
        std::vector<float> malformed(centroids.size() + extra, -1.0f);
        EXPECT_FAISS_THROW(index.setCoarseCentroids_(malformed));
        ASSERT_TRUE(index.quantizer->is_trained);
        ASSERT_EQ(index.quantizer->ntotal, nlist_);
        std::vector<float> stored(centroids.size());
        index.quantizer->reconstruct_n(0, nlist_, stored.data());
        EXPECT_EQ(stored, centroids);
    }
}

TEST_F(TestNpuIVFPQ, RejectsMismatchedCodeSizeBeforeReplacingList) {
    constexpr int codeSize = 8;
    auto ivfpq = makeIvfpqForTest(res(), dim_, nlist_, codeSize, 8);
    const std::vector<uint8_t> originalCode = {1, 2, 3, 4, 5, 6, 7, 8};
    const std::vector<idx_t> originalIds = {11};
    faiss::ArrayInvertedLists source(nlist_, codeSize);
    source.add_entry(0, originalIds.front(), originalCode.data());
    ivfpq.copyInvertedListsFrom(&source);

    for (int width : {codeSize - 1, codeSize + 1}) {
        SCOPED_TRACE(width);
        faiss::ArrayInvertedLists incompatible(nlist_, width);
        const std::vector<uint8_t> replacementCode(width, 0);
        incompatible.add_entry(0, 23, replacementCode.data());
        ASSERT_THROW(
                ivfpq.copyInvertedListsFrom(&incompatible),
                faiss::FaissException);
        EXPECT_EQ(ivfpq.getListLength(0), 1);
        EXPECT_EQ(ivfpq.getListIndices(0), originalIds);
        EXPECT_EQ(ivfpq.getListVectorData(0, false), originalCode);
    }
}

TEST_F(TestNpuIVFPQ, TestConstructor) {
    IVFPQ ivfpq(
            resources_->getResources().get(),
            dim_,
            nlist_,
            faiss::METRIC_L2,
            0.0f,
            M_,
            nbits_,
            true,
            false,
            INDICES_64_BIT,
            MemorySpace::Device);
    EXPECT_EQ(ivfpq.getSize(), 0);
    EXPECT_EQ(ivfpq.getNumLists(), nlist_);
}

TEST_F(TestNpuIVFPQ, CoversMetricAndResidualConstructionStates) {
    auto residual =
            makeIvfpqForTest(res(), dim_, 2, M_, nbits_, true, METRIC_L2, true);
    auto innerProduct = makeIvfpqForTest(
            res(), dim_, 2, M_, nbits_, true, METRIC_INNER_PRODUCT);
    EXPECT_EQ(residual.getNumLists(), 2);
    EXPECT_EQ(innerProduct.getNumLists(), 2);
    EXPECT_EQ(residual.getSize(), 0);
    EXPECT_EQ(innerProduct.getSize(), 0);
}

TEST_F(TestNpuIVFPQ, SearchRejectsUnsupportedTopK) {
    auto ivfpq = makeIvfpqForTest(res(), dim_, nlist_, M_, nbits_);

    aclrtStream stream = res()->getDefaultStreamCurrentDevice();
    DeviceVector<Half> q(
            res(), makeDevAlloc(AllocType::TemporaryMemoryBuffer, stream));
    q.resize(dim_, stream);
    float distance = 0.0f;
    idx_t label = -1;

    EXPECT_FAISS_THROW(ivfpq.search(1, q.data(), 1, 0, &distance, &label));
    EXPECT_FAISS_THROW(ivfpq.search(1, q.data(), 1, 321, &distance, &label));
    EXPECT_FAISS_THROW(ivfpq.searchPreassigned(
            1, q.data(), nullptr, nullptr, 1, 0, false, &distance, &label));
    EXPECT_FAISS_THROW(ivfpq.searchPreassigned(
            1, q.data(), nullptr, nullptr, 1, 321, false, &distance, &label));
}

TEST_F(TestNpuIVFPQ, TestReset) {
    IVFPQ ivfpq(
            resources_->getResources().get(),
            dim_,
            nlist_,
            faiss::METRIC_L2,
            0.0f,
            M_,
            nbits_,
            true,
            false,
            INDICES_64_BIT,
            MemorySpace::Device);

    std::vector<float> centroids(nlist_ * dim_);
    for (idx_t i = 0; i < nlist_ * dim_; i++) {
        centroids[i] = static_cast<float>(i) / 100.0f;
    }
    ivfpq.setIVFCentroids(centroids.data(), nlist_);

    int numCodes = 1 << nbits_;
    int dimPerSub = dim_ / M_;
    std::vector<float> pqCentroids(M_ * numCodes * dimPerSub);
    for (int i = 0; i < M_ * numCodes * dimPerSub; i++) {
        pqCentroids[i] = static_cast<float>(i) / 1000.0f;
    }
    ivfpq.setPQCentroids(pqCentroids.data());

    ivfpq.reset();
    EXPECT_EQ(ivfpq.getSize(), 0);
}

TEST_F(TestNpuIVFPQ, TestSetPQCentroids) {
    IVFPQ ivfpq(
            resources_->getResources().get(),
            dim_,
            nlist_,
            faiss::METRIC_L2,
            0.0f,
            M_,
            nbits_,
            true,
            false,
            INDICES_64_BIT,
            MemorySpace::Device);

    int numCodes = 1 << nbits_;
    int dimPerSub = dim_ / M_;
    std::vector<float> pqCentroids(M_ * numCodes * dimPerSub);
    for (int i = 0; i < M_ * numCodes * dimPerSub; i++) {
        pqCentroids[i] = static_cast<float>(i) / 1000.0f;
    }
    ivfpq.setPQCentroids(pqCentroids.data());
}

TEST_F(TestNpuIVFPQ, TestAddVectors) {
    IVFPQ ivfpq(
            resources_->getResources().get(),
            dim_,
            nlist_,
            faiss::METRIC_L2,
            0.0f,
            M_,
            nbits_,
            true,
            false,
            INDICES_64_BIT,
            MemorySpace::Device);

    std::vector<float> centroids(nlist_ * dim_);
    for (idx_t i = 0; i < nlist_ * dim_; i++) {
        centroids[i] = static_cast<float>(i) / 100.0f;
    }
    ivfpq.setIVFCentroids(centroids.data(), nlist_);

    int numCodes = 1 << nbits_;
    int dimPerSub = dim_ / M_;
    std::vector<float> pqCentroids(M_ * numCodes * dimPerSub);
    for (int m = 0; m < M_; m++) {
        for (int k = 0; k < numCodes; k++) {
            for (int d = 0; d < dimPerSub; d++) {
                pqCentroids[(m * numCodes + k) * dimPerSub + d] =
                        static_cast<float>(m * 100 + k * 10 + d) / 1000.0f;
            }
        }
    }
    ivfpq.setPQCentroids(pqCentroids.data());

    idx_t n = 100;
    std::vector<float> vectors(n * dim_);
    std::vector<idx_t> ivfAssign(n);
    std::vector<idx_t> ids(n);

    for (idx_t i = 0; i < n; i++) {
        for (int d = 0; d < dim_; d++) {
            vectors[i * dim_ + d] = static_cast<float>(i * dim_ + d) / 100.0f;
        }
        ivfAssign[i] = i % nlist_;
        ids[i] = i + 1000;
    }

    ivfpq.addVectors(n, vectors.data(), ivfAssign.data(), ids.data());
    EXPECT_EQ(ivfpq.getSize(), n);

    for (idx_t i = 0; i < nlist_; i++) {
        idx_t expectedLen = (n + nlist_ - 1 - i) / nlist_;
        EXPECT_EQ(ivfpq.getListLength(i), expectedLen);
    }
}

TEST_F(TestNpuIVFPQ, TestAddVectorsRejectsResidualIndex) {
    IVFPQ ivfpq(
            resources_->getResources().get(),
            dim_,
            nlist_,
            faiss::METRIC_INNER_PRODUCT,
            0.0f,
            M_,
            nbits_,
            true,
            true,
            INDICES_64_BIT,
            MemorySpace::Device);

    std::vector<float> vector(dim_, 0.0f);
    const idx_t assignment = 0;
    const idx_t id = 0;
    EXPECT_THROW(
            ivfpq.addVectors(1, vector.data(), &assignment, &id),
            faiss::FaissException);
}

TEST_F(TestNpuIVFPQ, TestResidualEncodingFallsBackForUnalignedDsub) {
    constexpr int kDim = 20;
    constexpr int kSubQuantizers = 2;
    IVFPQ ivfpq(
            resources_->getResources().get(),
            kDim,
            nlist_,
            faiss::METRIC_INNER_PRODUCT,
            0.0f,
            kSubQuantizers,
            nbits_,
            true,
            true,
            INDICES_64_BIT,
            MemorySpace::Device);

    std::vector<float> vector(kDim, 0.0f);
    const idx_t assignment = 0;
    std::vector<uint8_t> codes(kSubQuantizers);
    EXPECT_FALSE(ivfpq.encodeResidualsOnDevice(
            1, vector.data(), &assignment, codes.data()));
}

TEST_F(TestNpuIVFPQ, TestResidualEncodingBatchBoundaries) {
    constexpr int kDim = 16;
    constexpr int kSubQuantizers = 2;
    constexpr int kSubquantizerCodes = 256;
    constexpr int kDsub = kDim / kSubQuantizers;
    IVFPQ ivfpq(
            resources_->getResources().get(),
            kDim,
            nlist_,
            faiss::METRIC_INNER_PRODUCT,
            0.0f,
            kSubQuantizers,
            nbits_,
            true,
            true,
            INDICES_64_BIT,
            MemorySpace::Device);

    std::vector<float> ivfCentroids(static_cast<size_t>(nlist_) * kDim);
    std::vector<float> pqCentroids(
            static_cast<size_t>(kSubQuantizers) * kSubquantizerCodes * kDsub);
    for (idx_t list = 0; list < nlist_; ++list) {
        for (int dim = 0; dim < kDim; ++dim) {
            ivfCentroids[static_cast<size_t>(list) * kDim + dim] =
                    static_cast<float>(list) * 0.01f + dim * 0.001f;
        }
    }
    for (int subspace = 0; subspace < kSubQuantizers; ++subspace) {
        for (int code = 0; code < kSubquantizerCodes; ++code) {
            for (int dim = 0; dim < kDsub; ++dim) {
                pqCentroids
                        [(static_cast<size_t>(subspace) * kSubquantizerCodes +
                          code) * kDsub +
                         dim] = static_cast<float>(code) * 4.0f +
                        subspace * 0.01f + dim * 0.001f;
            }
        }
    }
    ivfpq.setIVFCentroids(ivfCentroids.data(), nlist_);
    ivfpq.setPQCentroids(pqCentroids.data());

    faiss::ProductQuantizer cpuPq(kDim, kSubQuantizers, nbits_);
    cpuPq.centroids = pqCentroids;
    for (idx_t n : {idx_t(8191), idx_t(8192), idx_t(8193)}) {
        std::vector<float> vectors(static_cast<size_t>(n) * kDim);
        std::vector<float> residuals(static_cast<size_t>(n) * kDim);
        std::vector<idx_t> assignments(n);
        for (idx_t vector = 0; vector < n; ++vector) {
            const idx_t list = vector % nlist_;
            assignments[vector] = list;
            for (int subspace = 0; subspace < kSubQuantizers; ++subspace) {
                const int code = static_cast<int>(
                        (vector * 17 + subspace * 29) % kSubquantizerCodes);
                for (int dim = 0; dim < kDsub; ++dim) {
                    const size_t offset = static_cast<size_t>(vector) * kDim +
                            subspace * kDsub + dim;
                    const float residual =
                            pqCentroids
                                    [(static_cast<size_t>(subspace) *
                                              kSubquantizerCodes +
                                      code) * kDsub +
                                     dim] +
                            static_cast<float>((vector + dim) % 3 - 1) * 0.01f;
                    residuals[offset] = residual;
                    vectors[offset] =
                            ivfCentroids
                                    [static_cast<size_t>(list) * kDim +
                                     subspace * kDsub + dim] +
                            residual;
                }
            }
        }

        std::vector<uint8_t> expectedCodes(
                static_cast<size_t>(n) * kSubQuantizers);
        std::vector<uint8_t> actualCodes(
                static_cast<size_t>(n) * kSubQuantizers);
        cpuPq.compute_codes(residuals.data(), expectedCodes.data(), n);
        if (!ivfpq.encodeResidualsOnDevice(
                    n,
                    vectors.data(),
                    assignments.data(),
                    actualCodes.data())) {
            GTEST_SKIP() << "Residual encoder custom op is unavailable";
        }
        EXPECT_EQ(expectedCodes, actualCodes) << "batch=" << n;
    }
}

void TestNpuIVFPQ::checkEmptySearch(
        faiss::MetricType metric,
        bool residual,
        int k,
        float emptyDistance) {
    IVFPQ ivfpq(
            res(),
            dim_,
            nlist_,
            metric,
            0.0f,
            M_,
            nbits_,
            true,
            residual,
            INDICES_64_BIT,
            MemorySpace::Device);

    std::vector<float> ivfCentroids(static_cast<size_t>(nlist_) * dim_, 0.0f);
    std::vector<float> pqCentroids(
            static_cast<size_t>(M_) * (1 << nbits_) * (dim_ / M_), 0.0f);
    ivfpq.setIVFCentroids(ivfCentroids.data(), nlist_);
    ivfpq.setPQCentroids(pqCentroids.data());

    aclrtStream stream = res()->getDefaultStreamCurrentDevice();
    DeviceVector<Half> query(
            res(),
            AllocInfo(
                    AllocType::TemporaryMemoryBuffer,
                    getCurrentDevice(),
                    MemorySpace::Device,
                    stream));
    // A fresh resize zero-fills the query buffer.
    query.resize(dim_, stream);

    std::vector<float> distances(k, 0.0f);
    std::vector<idx_t> labels(k, 0);
    ASSERT_NO_THROW(ivfpq.search(
            1, query.data(), 1, k, distances.data(), labels.data()));
    for (int i = 0; i < k; ++i) {
        EXPECT_EQ(labels[i], -1);
        EXPECT_EQ(distances[i], emptyDistance);
    }
}

TEST_F(TestNpuIVFPQ, TestEmptyInnerProductSearchReturnsLowestDistance) {
    IVFPQ ivfpq(
            resources_->getResources().get(),
            dim_,
            nlist_,
            faiss::METRIC_INNER_PRODUCT,
            0.0f,
            M_,
            nbits_,
            true,
            true,
            INDICES_64_BIT,
            MemorySpace::Device);

    std::vector<float> ivfCentroids(static_cast<size_t>(nlist_) * dim_, 0.0f);
    std::vector<float> pqCentroids(
            static_cast<size_t>(M_) * (1 << nbits_) * (dim_ / M_), 0.0f);
    ivfpq.setIVFCentroids(ivfCentroids.data(), nlist_);
    ivfpq.setPQCentroids(pqCentroids.data());

    aclrtStream stream =
            resources_->getResources().get()->getDefaultStreamCurrentDevice();
    std::vector<Half> queryHost(dim_);
    DeviceVector<Half> queryDev(
            resources_->getResources().get(),
            AllocInfo(
                    AllocType::TemporaryMemoryBuffer,
                    getCurrentDevice(),
                    MemorySpace::Device,
                    stream));
    queryDev.resize(dim_, stream);
    ACL_VERIFY(aclrtMemcpy(
            queryDev.data(),
            queryDev.size() * sizeof(Half),
            queryHost.data(),
            queryHost.size() * sizeof(Half),
            ACL_MEMCPY_HOST_TO_DEVICE));

    constexpr int k = 5;
    std::vector<float> distances(k);
    std::vector<idx_t> labels(k);
    ivfpq.search(1, queryDev.data(), 1, k, distances.data(), labels.data());

    for (int i = 0; i < k; ++i) {
        EXPECT_EQ(labels[i], -1);
        EXPECT_EQ(distances[i], std::numeric_limits<float>::lowest());
    }
}

TEST_F(TestNpuIVFPQ, TestEmptyL2SearchReturnsMaxDistance) {
    checkEmptySearch(METRIC_L2, false, 3, std::numeric_limits<float>::max());
}

TEST_F(TestNpuIVFPQ, SearchHandlesNonMultipleBatchCount) {
    auto ivfpq = makeIvfpqForTest(res(), dim_, nlist_, M_, nbits_);

    // Make list 0 the unique nearest list for the zero query and store enough
    // codes for both the first 64-query batch and the two-query tail to have
    // an observable result.
    std::vector<float> ivfCentroids(static_cast<size_t>(nlist_) * dim_, 2.0f);
    std::fill(ivfCentroids.begin(), ivfCentroids.begin() + dim_, 0.0f);
    ivfpq.setIVFCentroids(ivfCentroids.data(), nlist_);
    std::vector<float> pqCentroids(
            static_cast<size_t>(M_) * (1 << nbits_) * (dim_ / M_), 0.0f);
    for (int m = 0; m < M_; ++m) {
        const size_t codeOne = static_cast<size_t>(m * (1 << nbits_) + 1) *
                static_cast<size_t>(dim_ / M_);
        std::fill_n(pqCentroids.begin() + codeOne, dim_ / M_, 1.0f);
    }
    ivfpq.setPQCentroids(pqCentroids.data());

    constexpr idx_t storedCount = 32;
    const std::vector<uint8_t> codes(static_cast<size_t>(storedCount) * M_, 1);
    std::vector<idx_t> ids(static_cast<size_t>(storedCount));
    std::iota(ids.begin(), ids.end(), 4242);
    ivfpq.addPQCodes(0, storedCount, codes.data(), ids.data());
    ivfpq.finalizeAdd({0});

    aclrtStream stream = res()->getDefaultStreamCurrentDevice();
    DeviceVector<Half> queries(
            res(), makeDevAlloc(AllocType::TemporaryMemoryBuffer, stream));
    constexpr idx_t queryCount = 66;
    // A fresh resize zero-fills the query buffer.
    queries.resize(static_cast<size_t>(queryCount) * dim_, stream);

    std::vector<float> distances(static_cast<size_t>(queryCount));
    std::vector<idx_t> labels(static_cast<size_t>(queryCount), -1);
    ASSERT_NO_THROW(ivfpq.search(
            queryCount, queries.data(), 1, 1, distances.data(), labels.data()));
    for (idx_t i = 0; i < queryCount; ++i) {
        EXPECT_GE(labels[static_cast<size_t>(i)], ids.front());
        EXPECT_LT(labels[static_cast<size_t>(i)], ids.back() + 1);
        EXPECT_TRUE(std::isfinite(distances[static_cast<size_t>(i)]));
    }
}

TEST_F(TestNpuIVFPQ, TestAddVectorsMultipleCalls) {
    IVFPQ ivfpq(
            resources_->getResources().get(),
            dim_,
            nlist_,
            faiss::METRIC_L2,
            0.0f,
            M_,
            nbits_,
            true,
            false,
            INDICES_64_BIT,
            MemorySpace::Device);

    std::vector<float> centroids(nlist_ * dim_);
    for (idx_t i = 0; i < nlist_ * dim_; i++) {
        centroids[i] = static_cast<float>(i) / 100.0f;
    }
    ivfpq.setIVFCentroids(centroids.data(), nlist_);

    int numCodes = 1 << nbits_;
    int dimPerSub = dim_ / M_;
    std::vector<float> pqCentroids(M_ * numCodes * dimPerSub);
    for (int i = 0; i < M_ * numCodes * dimPerSub; i++) {
        pqCentroids[i] = static_cast<float>(i) / 1000.0f;
    }
    ivfpq.setPQCentroids(pqCentroids.data());

    idx_t n1 = 50;
    std::vector<float> vectors1(n1 * dim_);
    std::vector<idx_t> ivfAssign1(n1);
    std::vector<idx_t> ids1(n1);
    for (idx_t i = 0; i < n1; i++) {
        for (int d = 0; d < dim_; d++) {
            vectors1[i * dim_ + d] = static_cast<float>(i * dim_ + d) / 100.0f;
        }
        ivfAssign1[i] = i % nlist_;
        ids1[i] = i;
    }
    ivfpq.addVectors(n1, vectors1.data(), ivfAssign1.data(), ids1.data());
    EXPECT_EQ(ivfpq.getSize(), n1);

    idx_t n2 = 30;
    std::vector<float> vectors2(n2 * dim_);
    std::vector<idx_t> ivfAssign2(n2);
    std::vector<idx_t> ids2(n2);
    for (idx_t i = 0; i < n2; i++) {
        for (int d = 0; d < dim_; d++) {
            vectors2[i * dim_ + d] =
                    static_cast<float>((n1 + i) * dim_ + d) / 100.0f;
        }
        ivfAssign2[i] = i % nlist_;
        ids2[i] = n1 + i;
    }
    ivfpq.addVectors(n2, vectors2.data(), ivfAssign2.data(), ids2.data());
    EXPECT_EQ(ivfpq.getSize(), n1 + n2);
}

void TestNpuIVFPQ::checkScanBoundary(
        int subQuantizers,
        idx_t vectorCount,
        idx_t firstId,
        int nprobe) {
    std::vector<float> ivfCentroids(static_cast<size_t>(nlist_) * dim_, 0.0f);
    std::vector<float> pqCentroids(
            static_cast<size_t>(subQuantizers) * (1 << nbits_) *
            (dim_ / subQuantizers));
    for (int m = 0; m < subQuantizers; ++m) {
        const size_t codeOne = static_cast<size_t>(m * (1 << nbits_) + 1) *
                static_cast<size_t>(dim_ / subQuantizers);
        std::fill_n(pqCentroids.begin() + codeOne, dim_ / subQuantizers, 1.0f);
    }

    auto ivfpq = makeIvfpqForTest(res(), dim_, nlist_, subQuantizers, nbits_);
    ivfpq.setIVFCentroids(ivfCentroids.data(), nlist_);
    ivfpq.setPQCentroids(pqCentroids.data());

    std::vector<uint8_t> codes(
            static_cast<size_t>(vectorCount) * subQuantizers, 0);
    for (idx_t i = 1; i < vectorCount; i += 2) {
        std::fill_n(codes.begin() + i * subQuantizers, subQuantizers, 1);
    }
    std::vector<idx_t> ids(static_cast<size_t>(vectorCount));
    std::iota(ids.begin(), ids.end(), firstId);
    ivfpq.addPQCodes(0, vectorCount, codes.data(), ids.data());
    ivfpq.finalizeAdd({0});
    ASSERT_EQ(ivfpq.getListLength(0), vectorCount);

    aclrtStream stream = res()->getDefaultStreamCurrentDevice();
    const auto alloc = makeDevAlloc(AllocType::TemporaryMemoryBuffer, stream);
    DeviceVector<Half> queryDev(res(), alloc);
    // Fresh storage provides the zero query.
    queryDev.resize(dim_, stream);
    DeviceVector<float> coarseDistanceDev(res(), alloc);
    coarseDistanceDev.resize(nprobe, stream);
    DeviceVector<idx_t> assignmentDev(res(), alloc);
    assignmentDev.resize(nprobe, stream);
    // Fresh storage provides zero coarse distances.
    std::vector<idx_t> assignments(nprobe);
    std::iota(assignments.begin(), assignments.end(), idx_t(0));
    copyHostToDevice(assignmentDev.data(), assignments);

    constexpr int searchK = 4;
    std::vector<float> distances(searchK);
    std::vector<idx_t> labels(searchK, -1);
    ASSERT_NO_THROW(ivfpq.searchPreassigned(
            1,
            queryDev.data(),
            coarseDistanceDev.data(),
            assignmentDev.data(),
            nprobe,
            searchK,
            false,
            distances.data(),
            labels.data()));
    for (int i = 0; i < searchK; ++i) {
        EXPECT_TRUE(std::isfinite(distances[i]));
        EXPECT_GE(labels[i], firstId);
        EXPECT_LT(labels[i], firstId + vectorCount);
    }
}

TEST_F(TestNpuIVFPQ, TestAddVectorsAcrossSmallBlocksAndEmptyBatch) {
    auto ivfpq = makeIvfpqForTest(res(), dim_, nlist_, M_, nbits_);
    // A small block size keeps this test focused on block rollover without
    // allocating the production-sized 262K-vector blocks.
    ivfpq.blockSize_ = 4;

    std::vector<float> centroids(static_cast<size_t>(nlist_) * dim_, 0.0f);
    ivfpq.setIVFCentroids(centroids.data(), nlist_);
    std::vector<float> pqCentroids(
            static_cast<size_t>(M_) * (1 << nbits_) * (dim_ / M_), 0.0f);
    ivfpq.setPQCentroids(pqCentroids.data());

    EXPECT_NO_THROW(ivfpq.addPQCodes(0, 0, nullptr, nullptr));

    constexpr idx_t firstBatch = 6;
    std::vector<float> vectors(
            static_cast<size_t>(firstBatch + 1) * dim_, 0.0f);
    std::vector<idx_t> assignments(firstBatch + 1, 0);
    std::vector<idx_t> ids(firstBatch + 1);
    std::iota(ids.begin(), ids.end(), 100);
    ivfpq.addVectors(
            firstBatch, vectors.data(), assignments.data(), ids.data());
    ivfpq.addVectors(
            1,
            vectors.data() + static_cast<size_t>(firstBatch) * dim_,
            assignments.data() + firstBatch,
            ids.data() + firstBatch);

    EXPECT_EQ(ivfpq.getSize(), firstBatch + 1);
    EXPECT_EQ(ivfpq.getListLength(0), firstBatch + 1);
    EXPECT_EQ(ivfpq.getListIndices(0), ids);
    EXPECT_EQ(
            ivfpq.getListVectorData(0, false).size(),
            static_cast<size_t>(firstBatch + 1) * M_);
}

TEST_F(TestNpuIVFPQ, AddCodesAcrossBlocksThenReclaimAndReset) {
    auto ivfpq = makeIvfpqForTest(res(), dim_, nlist_, M_, nbits_, false);
    ivfpq.blockSize_ = 4;

    std::vector<float> pqCentroids(
            static_cast<size_t>(M_) * (1 << nbits_) * (dim_ / M_), 0.0f);
    ivfpq.setPQCentroids(pqCentroids.data());

    const std::vector<uint8_t> firstCodes(6 * M_, 1);
    const std::vector<idx_t> firstIds = {100, 101, 102, 103, 104, 105};
    ASSERT_NO_THROW(ivfpq.addPQCodes(0, 6, firstCodes.data(), firstIds.data()));
    EXPECT_EQ(ivfpq.getListLength(0), 6);
    EXPECT_EQ(ivfpq.getListIndices(0), firstIds);
    EXPECT_EQ(ivfpq.getListVectorData(0, false), firstCodes);

    const std::vector<uint8_t> secondCodes(2 * M_, 2);
    const std::vector<idx_t> secondIds = {106, 107};
    ASSERT_NO_THROW(
            ivfpq.addPQCodes(0, 2, secondCodes.data(), secondIds.data()));
    std::vector<idx_t> allIds = firstIds;
    allIds.insert(allIds.end(), secondIds.begin(), secondIds.end());
    EXPECT_EQ(ivfpq.getListLength(0), 8);
    EXPECT_EQ(ivfpq.getListIndices(0), allIds);
    EXPECT_EQ(
            ivfpq.getListVectorData(0, false).size(),
            allIds.size() * static_cast<size_t>(M_));

    // reclaimMemory() returns an unsigned byte count, so only its effect on
    // the surviving list contents is worth asserting here.
    EXPECT_NO_THROW(ivfpq.reclaimMemory());
    EXPECT_EQ(ivfpq.getListLength(0), 8);
    EXPECT_EQ(ivfpq.getListIndices(0), allIds);

    ivfpq.reset();
    EXPECT_EQ(ivfpq.getSize(), 0);
    EXPECT_EQ(ivfpq.getListLength(0), 0);
    EXPECT_TRUE(ivfpq.getListIndices(0).empty());
    ASSERT_NO_THROW(
            ivfpq.addPQCodes(0, 2, secondCodes.data(), secondIds.data()));
    EXPECT_EQ(ivfpq.getListVectorData(0, false), secondCodes);
    EXPECT_EQ(ivfpq.getListIndices(0), secondIds);
}

TEST_F(TestNpuIVFPQ, ResidualPreassignedSearchHonorsCoarseMetricFlag) {
    constexpr int dim = 16;
    constexpr int M = 2;
    auto ivfpq = makeIvfpqForTest(
            res(), dim, 2, M, nbits_, true, METRIC_INNER_PRODUCT, true);
    std::vector<float> centroids(2 * dim, 0.0f);
    std::vector<float> pqCentroids(
            static_cast<size_t>(M) * (1 << nbits_) * (dim / M), 0.0f);
    ivfpq.setIVFCentroids(centroids.data(), 2);
    ivfpq.setPQCentroids(pqCentroids.data());

    const std::vector<uint8_t> code(M, 0);
    const idx_t id = 7001;
    ivfpq.addPQCodes(0, 1, code.data(), &id);
    ivfpq.finalizeAdd({0});

    aclrtStream stream = res()->getDefaultStreamCurrentDevice();
    const auto alloc = makeDevAlloc(AllocType::TemporaryMemoryBuffer, stream);
    DeviceVector<Half> query(res(), alloc);
    // A fresh resize zero-fills the query buffer.
    query.resize(dim, stream);

    DeviceVector<float> coarseDistance(res(), alloc);
    DeviceVector<idx_t> assignment(res(), alloc);
    // Fresh buffers contain the zero coarse distance and list assignment.
    coarseDistance.resize(1, stream);
    assignment.resize(1, stream);

    for (bool coarseDistancesAreL2 : {false, true}) {
        float distance = 0.0f;
        idx_t label = -1;
        ASSERT_NO_THROW(ivfpq.searchPreassigned(
                1,
                query.data(),
                coarseDistance.data(),
                assignment.data(),
                1,
                1,
                coarseDistancesAreL2,
                &distance,
                &label));
        EXPECT_EQ(label, id);
        EXPECT_TRUE(std::isfinite(distance));
    }
}

// IVFPQ::addPQCodesBulk: a mixed empty/non-empty request, an all-empty
// request, a rejected null source, and a list whose vectors span several
// blocks. Each case needs its own index, so they only share the codebook.
TEST_F(TestNpuIVFPQ, BulkCopyHandlesEmptyMultiBlockAndNullLists) {
    constexpr int codeSize = 2;
    std::vector<float> pqCentroids(
            static_cast<size_t>(codeSize) * (1 << nbits_) * (dim_ / codeSize));

    auto ivfpq = makeIvfpqForTest(res(), dim_, nlist_, codeSize, nbits_, false);
    faiss::ArrayInvertedLists source(nlist_, codeSize);
    ivfpq.setPQCentroids(pqCentroids.data());
    const std::vector<idx_t> ids = {41};
    const std::vector<uint8_t> codes = {7, 9};
    source.add_entries(0, ids.size(), ids.data(), codes.data());

    // Including an empty list keeps the bulk path's slab allocation and
    // per-list skip branches in the same call.
    EXPECT_NO_THROW(ivfpq.addPQCodesBulk({0, 1}, &source));
    EXPECT_EQ(ivfpq.getListLength(0), 1);
    EXPECT_EQ(ivfpq.getListLength(1), 0);
    EXPECT_EQ(ivfpq.getListIndices(0), ids);
    EXPECT_EQ(ivfpq.getListVectorData(0, false), codes);

    // An all-empty request must not allocate a code or label slab.
    EXPECT_NO_THROW(ivfpq.addPQCodesBulk({1}, &source));
    EXPECT_NO_THROW(ivfpq.finalizeAdd({}));

    // A missing CPU source is rejected before any list is touched.
    auto rejecting = makeIvfpqForTest(res(), dim_, nlist_, M_, nbits_);
    EXPECT_FAISS_THROW(rejecting.addPQCodesBulk({0}, nullptr));
    EXPECT_EQ(rejecting.getSize(), 0);
    EXPECT_TRUE(rejecting.getListIndices(0).empty());

    // Six vectors with blockSize_ = 4 make the bulk copy span two blocks.
    auto multiBlock =
            makeIvfpqForTest(res(), dim_, nlist_, codeSize, nbits_, false);
    multiBlock.blockSize_ = 4;
    multiBlock.setPQCentroids(pqCentroids.data());
    faiss::ArrayInvertedLists blockSource(nlist_, codeSize);
    const std::vector<idx_t> blockIds = {101, 103, 107, 109, 113, 127};
    const std::vector<uint8_t> blockCodes = {
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    blockSource.add_entries(
            0, blockIds.size(), blockIds.data(), blockCodes.data());

    ASSERT_NO_THROW(multiBlock.addPQCodesBulk({0}, &blockSource));
    ASSERT_EQ(multiBlock.getListLength(0), static_cast<idx_t>(blockIds.size()));
    EXPECT_EQ(multiBlock.getListIndices(0), blockIds);
    EXPECT_EQ(multiBlock.getListVectorData(0, false), blockCodes);
}

TEST_F(TestNpuIVFPQ, FinalizeAddUsesFullListInfoUpdateForLargeTouchedSet) {
    auto ivfpq = makeIvfpqForTest(res(), dim_, nlist_, M_, nbits_, false);

    std::vector<float> pqCentroids(
            static_cast<size_t>(M_) * (1U << nbits_) * (dim_ / M_), 0.0f);
    ivfpq.setPQCentroids(pqCentroids.data());
    const std::vector<uint8_t> codes(M_, 0);
    const idx_t id = 12001;
    ASSERT_NO_THROW(ivfpq.addPQCodes(0, 1, codes.data(), &id));

    // Duplicate list ids are valid for the incremental metadata API.  The
    // large vector selects the full-list synchronization path while the
    // observable list contents remain unchanged.
    const std::vector<idx_t> touchedLists(1025, 0);
    ASSERT_NO_THROW(ivfpq.finalizeAdd(touchedLists));
    EXPECT_EQ(ivfpq.getListLength(0), 1);
    EXPECT_EQ(ivfpq.getListIndices(0), std::vector<idx_t>({id}));
}

TEST_F(TestNpuIVFPQ, UnifiedMemoryListStoragePreservesCodesAndIds) {
    auto ivfpq = makeIvfpqForTest(
            res(),
            dim_,
            nlist_,
            M_,
            nbits_,
            true,
            METRIC_L2,
            false,
            MemorySpace::Unified);
    std::vector<float> pqCentroids(
            static_cast<size_t>(M_) * (1U << nbits_) * (dim_ / M_), 0.0f);
    ivfpq.setPQCentroids(pqCentroids.data());

    const std::vector<uint8_t> codes = {1, 2, 3, 4, 5, 6, 7, 8};
    const std::vector<idx_t> ids = {13001};
    ASSERT_NO_THROW(ivfpq.addPQCodes(0, 1, codes.data(), ids.data()));
    ASSERT_NO_THROW(ivfpq.finalizeAdd({0}));
    EXPECT_EQ(ivfpq.getListIndices(0), ids);
    EXPECT_EQ(ivfpq.getListVectorData(0, false), codes);
}

TEST_F(TestNpuIVFPQ, KMeansRejectsInvalidHostContracts) {
    std::vector<float> x(64 * 64, 0.0f);
    std::vector<float> out;
    auto* r = res();
    const auto train = [&](idx_t n, int iter) {
        trainKMeans(r, n, x.data(), 64, 64, out, iter, 1, 0, false);
    };
    const auto trainDistributed = [&](const std::vector<NpuResources*>& rs,
                                      const std::vector<int>& devices,
                                      idx_t n,
                                      const float* data,
                                      int dim,
                                      int iter) {
        trainKMeansDistributed(
                rs, devices, n, data, dim, 64, out, iter, 1, 0, false);
    };

    EXPECT_FAISS_THROW(train(64, 0));
    EXPECT_FAISS_THROW(train(std::numeric_limits<idx_t>::max(), 1));

    const std::vector<NpuResources*> noResources;
    const std::vector<int> noDevices;
    EXPECT_FAISS_THROW(
            trainDistributed(noResources, noDevices, 64, x.data(), 64, 1));

    const std::vector<NpuResources*> oneResource = {r};
    const std::vector<int> twoDevices = {0, 1};
    EXPECT_FAISS_THROW(
            trainDistributed(oneResource, twoDevices, 64, x.data(), 64, 1));
    EXPECT_FAISS_THROW(trainDistributed(oneResource, {0}, 63, x.data(), 64, 1));
    EXPECT_FAISS_THROW(trainDistributed(oneResource, {0}, 64, nullptr, 64, 1));
    EXPECT_FAISS_THROW(trainDistributed(oneResource, {0}, 64, x.data(), 0, 1));
    EXPECT_FAISS_THROW(trainDistributed(oneResource, {0}, 64, x.data(), 64, 0));
}

TEST_F(TestNpuIVFPQ, TrainPQPreservesOneCentroidPerDistinctScalar) {
    constexpr idx_t trainingSize = 256;
    auto ivfpq = makeIvfpqForTest(res(), 1, 1, 1, 8, false);

    std::vector<float> residuals(trainingSize);
    std::iota(residuals.begin(), residuals.end(), 0.0f);
    ivfpq.trainPQ(trainingSize, residuals.data());

    DeviceTensor<float, 3, true> centroids = ivfpq.getPQCentroids();
    ASSERT_EQ(centroids.numElements(), trainingSize);
    std::vector<float> actual(trainingSize);
    copyDeviceToHost(actual, centroids.data());
    std::sort(actual.begin(), actual.end());
    for (idx_t i = 0; i < trainingSize; ++i) {
        EXPECT_NEAR(
                actual[static_cast<size_t>(i)], static_cast<float>(i), 1e-5f);
    }
}

TEST_F(TestNpuIVFPQ, TrainPQUsesSphericalInnerProductClustering) {
    constexpr idx_t trainingSize = 256;
    auto ivfpq =
            makeIvfpqForTest(res(), 1, 1, 1, 8, false, METRIC_INNER_PRODUCT);

    std::vector<float> residuals(trainingSize);
    for (idx_t i = 0; i < trainingSize; ++i) {
        residuals[static_cast<size_t>(i)] =
                static_cast<float>(i + 1) / trainingSize;
    }
    ASSERT_NO_THROW(ivfpq.trainPQ(trainingSize, residuals.data()));

    DeviceTensor<float, 3, true> centroids = ivfpq.getPQCentroids();
    ASSERT_EQ(centroids.numElements(), trainingSize);
    std::vector<float> actual(trainingSize);
    copyDeviceToHost(actual, centroids.data());
    expectAllFinite(actual);
}

TEST_F(TestNpuIVFPQ, TrainKMeansHandlesEmptyClustersAndPaddedDimension) {
    constexpr idx_t n = 128;
    constexpr int dim = 20;
    constexpr int nlist = 64;
    std::vector<float> x(static_cast<size_t>(n) * dim, 0.0f);
    std::vector<float> centroids;

    ASSERT_NO_THROW(trainKMeans(
            res(), n, x.data(), dim, nlist, centroids, 1, 1, 1234, true));
    ASSERT_EQ(centroids.size(), static_cast<size_t>(dim) * nlist);
    for (float centroid : centroids) {
        EXPECT_FLOAT_EQ(centroid, 0.0f);
    }
}

TEST_F(TestNpuIVFPQ, DistributedKMeansSupportsSphericalPadding) {
    FAISS_NPU_SKIP_IF_FEWER_DEVICES(2);

    auto device0Resources = std::make_shared<StandardNpuResources>();
    auto device1Resources = std::make_shared<StandardNpuResources>();
    const std::vector<NpuResources*> rs = {
            device0Resources->getResources().get(),
            device1Resources->getResources().get()};
    const std::vector<int> devices = {0, 1};

    constexpr idx_t n = 128;
    constexpr int dim = 20;
    constexpr int nlist = 64;
    std::vector<float> x(static_cast<size_t>(n) * dim);
    fillRatio(x, 7, 31);
    std::vector<float> centroids;
    ASSERT_NO_THROW(trainKMeansDistributed(
            rs, devices, n, x.data(), dim, nlist, centroids, 1, 1, 1234, true));
    EXPECT_EQ(centroids.size(), static_cast<size_t>(dim) * nlist);
}

// IVFPQ::searchPreassigned across the L3 scan-chunk boundary. The default
// sub-quantizer count and M = 32 use different chunk sizes, so both vector
// counts and probe counts stay as separate cases.

TEST_F(TestNpuIVFPQ, DirectAddAndEncodingPipelines) {
    constexpr int testM = 8;
    const int d = dim_;
    std::vector<float> ivfCentroids(static_cast<size_t>(nlist_) * d, 0.0f);
    fillScaled(ivfCentroids, 17, 0.01f);
    std::vector<float> pqCentroids(
            static_cast<size_t>(testM) * (1 << nbits_) * (d / testM), 0.0f);
    fillScaled(pqCentroids, 23, 0.02f);

    auto ivfpq = makeIvfpqForTest(res(), d, nlist_, testM, nbits_);
    ivfpq.setIVFCentroids(ivfCentroids.data(), nlist_);
    ivfpq.setPQCentroids(pqCentroids.data());

    constexpr idx_t n = 16;
    std::vector<float> x(static_cast<size_t>(n) * d, 0.1f);
    std::vector<int64_t> assignments;

    // 1. assignCentroidOnDevice
    ivfpq.assignCentroidOnDevice(n, x.data(), assignments);
    EXPECT_EQ(assignments.size(), static_cast<size_t>(n));
    for (idx_t a : assignments) {
        EXPECT_GE(a, 0);
        EXPECT_LT(a, nlist_);
    }

    // 2. encodeResidualsOnDevice
    std::vector<uint8_t> codes(static_cast<size_t>(n) * testM);
    bool encodeOk = ivfpq.encodeResidualsOnDevice(
            n, x.data(), assignments.data(), codes.data());
    EXPECT_TRUE(encodeOk);

    // 3. Release workspaces
    ivfpq.releaseAddInputBuffers();
    ivfpq.releaseAddWorkspace();

    // 4. addVectors (requires useResidual_ == false)
    std::vector<idx_t> ids(n);
    std::iota(ids.begin(), ids.end(), 100);
    ivfpq.addVectors(n, x.data(), assignments.data(), ids.data());
    EXPECT_EQ(ivfpq.getSize(), n);

    // 5. addPQCodesBulk using an ArrayInvertedLists
    faiss::ArrayInvertedLists invlists(nlist_, testM);
    std::vector<uint8_t> dummyCode(testM, 1);
    idx_t dummyId = 999;
    invlists.add_entries(0, 1, &dummyId, dummyCode.data());
    std::vector<idx_t> bulkLists = {0};
    ivfpq.addPQCodesBulk(bulkLists, &invlists);
    EXPECT_EQ(ivfpq.getSize(), n + 1);
}

// IVFPQ::search for both metrics across every supported layout: the direct
// three-stage path (L1 coarse, L2 subspace, L3 scan) over one dense list, the
// multi-tile L3 merge, the M >= 32 chunking branch, the sub-quantizer sweep,
// the top-k validation guards, and padded-dimension K-means training.
TEST_F(TestNpuIVFPQ, DirectAndMultiTileSearchAcrossLayouts) {
    struct TestConfig {
        int dim;
        idx_t nlist;
        int M;
        int nprobe;
        int k;
        size_t centroidMod; // fillScaled modulus for the coarse centroids
        idx_t vecsPerList;
        bool singleList; // one dense list holding a single code value
    };
    std::vector<TestConfig> configs = {
            // Direct three-stage search over a single densely filled list
            {64, 64, 8, 4, 4, 17, 128, true},
            // Multi-tile L3 search: nlist = 256, nprobe = 130 > 128 (coreNum)
            // -> tileNum = 2, triggers launchNum >= 2 and runL3TopkOp_
            // candidate merge
            {64, 256, 8, 130, 10, 19, 64, false},
            // M >= 32 with multi-tile triggers L3_SCAN_CHUNK_SIZE_M32 chunking
            // branch and dim2PQ = 2
            {128, 256, 32, 130, 10, 19, 64, false},
            // Sub-quantizer sweeps: M = 2, 4, 16
            {64, 64, 2, 4, 5, 19, 64, false},
            {64, 64, 4, 4, 5, 19, 64, false},
            {64, 64, 16, 4, 5, 19, 64, false},
    };

    for (const auto& cfg : configs) {
        for (auto metric : {METRIC_L2, METRIC_INNER_PRODUCT}) {
            SCOPED_TRACE(cfg.M);
            auto ivfpq = makeIvfpqForTest(
                    res(), cfg.dim, cfg.nlist, cfg.M, nbits_, true, metric);

            std::vector<float> ivfCentroids(
                    static_cast<size_t>(cfg.nlist) * cfg.dim, 0.0f);
            fillScaled(ivfCentroids, cfg.centroidMod, 0.01f);
            int dsub = cfg.dim / cfg.M;
            std::vector<float> pqCentroids(
                    static_cast<size_t>(cfg.M) * (1 << nbits_) * dsub, 0.0f);
            fillScaled(pqCentroids, 23, 0.02f);
            ivfpq.setIVFCentroids(ivfCentroids.data(), cfg.nlist);
            ivfpq.setPQCentroids(pqCentroids.data());

            const std::vector<idx_t> targetLists = cfg.singleList
                    ? std::vector<idx_t>{idx_t(0)}
                    : std::vector<idx_t>{
                              idx_t(0), idx_t(1), idx_t(128), idx_t(129)};
            std::vector<idx_t> updatedLists;
            std::vector<idx_t> expectedIds;
            for (idx_t listId : targetLists) {
                if (listId < cfg.nlist) {
                    std::vector<uint8_t> codes(
                            static_cast<size_t>(cfg.vecsPerList) * cfg.M,
                            cfg.singleList ? uint8_t(1)
                                           : static_cast<uint8_t>(listId + 1));
                    std::vector<idx_t> ids(
                            static_cast<size_t>(cfg.vecsPerList));
                    std::iota(
                            ids.begin(),
                            ids.end(),
                            cfg.singleList ? idx_t(50000) : listId * 1000);
                    expectedIds.insert(
                            expectedIds.end(), ids.begin(), ids.end());
                    ivfpq.addPQCodes(
                            listId, cfg.vecsPerList, codes.data(), ids.data());
                    updatedLists.push_back(listId);
                }
            }
            ivfpq.finalizeAdd(updatedLists);

            aclrtStream stream = res()->getDefaultStreamCurrentDevice();
            DeviceVector<Half> queryDev(
                    res(),
                    makeDevAlloc(AllocType::TemporaryMemoryBuffer, stream));
            constexpr idx_t nq = 2;
            // Fresh storage provides the zero queries.
            queryDev.resize(nq * cfg.dim, stream);

            std::vector<float> dists(
                    nq * cfg.k, std::numeric_limits<float>::quiet_NaN());
            std::vector<idx_t> labels(nq * cfg.k, -2);
            auto search = [&](int k) {
                ivfpq.search(
                        nq,
                        queryDev.data(),
                        cfg.nprobe,
                        k,
                        dists.data(),
                        labels.data());
            };

            ASSERT_NO_THROW(search(cfg.k));
            for (idx_t q = 0; q < nq; ++q) {
                for (int j = 0; j < cfg.k; ++j) {
                    const size_t pos = static_cast<size_t>(q) * cfg.k + j;
                    if (labels[pos] == -1) {
                        EXPECT_GE(
                                metric == METRIC_L2 ? dists[pos] : -dists[pos],
                                std::numeric_limits<float>::max());
                    } else {
                        EXPECT_NE(
                                std::find(
                                        expectedIds.begin(),
                                        expectedIds.end(),
                                        labels[pos]),
                                expectedIds.end());
                        EXPECT_TRUE(std::isfinite(dists[pos]));
                    }
                    if (j > 0) {
                        if (metric == METRIC_L2) {
                            EXPECT_LE(dists[pos - 1], dists[pos]);
                        } else {
                            EXPECT_GE(dists[pos - 1], dists[pos]);
                        }
                    }
                }
            }

            // Unsupported top-k values are rejected for every layout.
            EXPECT_FAISS_THROW(search(0));
            EXPECT_FAISS_THROW(search(2048));
        }
    }

    // Unaligned dim training (dim = 20, alignment = 24 triggers deviceDim !=
    // dim padding) + spherical
    constexpr int padDim = 20;
    constexpr idx_t n = 128;
    std::vector<float> x(static_cast<size_t>(n) * padDim);
    fillScaled(x, 13, 0.05f);
    std::vector<float> out;
    EXPECT_NO_THROW(
            trainKMeans(res(), n, x.data(), padDim, 64, out, 1, 1, 42, true));
}

// ============================================================
// Integration tests — full lifecycle
// ============================================================

class TestNpuIVFPQIntegration : public ::testing::Test {
   protected:
    void checkQueryBatches(idx_t n, std::initializer_list<int> probes);
    void checkResidualNpuTraining(bool distributed);

    void expectListTotal(const NpuIndexIVFPQ& index, idx_t expected) const {
        idx_t total = 0;
        for (idx_t listId = 0; listId < nlist_; ++listId) {
            total += index.getListLength(listId);
        }
        EXPECT_EQ(total, expected);
    }

    // Copy IDs from the first populated list, preserving the list API's
    // release.
    idx_t copyFirstListIds(faiss::InvertedLists* lists, std::vector<idx_t>& ids)
            const {
        for (idx_t listId = 0; listId < nlist_; ++listId) {
            const size_t listSize = lists->list_size(listId);
            if (listSize == 0) {
                continue;
            }
            const idx_t* sourceIds = lists->get_ids(listId);
            ids.assign(sourceIds, sourceIds + listSize);
            lists->release_ids(listId, sourceIds);
            return listId;
        }
        return -1;
    }

    /// C++17 constructs the returned prvalue directly in the caller's object.
    template <class Index = NpuIndexIVFPQ>
    Index makeIndex(
            const NpuIndexIVFPQConfig& config,
            faiss::MetricType metric = METRIC_L2,
            bool byResidual = false,
            idx_t nlist = 0) {
        auto* provider = resources_.get();
        const idx_t lists = nlist > 0 ? nlist : nlist_;
        return Index(
                provider, dim_, lists, M_, nbits_, metric, byResidual, config);
    }

    void SetUp() override {
        FAISS_NPU_SKIP_IF_NO_DEVICE();
        ensureGlobalResources();
        resources_ = std::make_shared<StandardNpuResources>();
        setCurrentDevice(0);
        dim_ = 64;
        nlist_ = 64;
        M_ = 2;
        nbits_ = 8;
        nb_ = 2000;
        nq_ = 2;
        k_ = 5;
    }

    void TearDown() override {
        if (resources_) {
            aclrtStream stream =
                    resources_->getResources().get()->getDefaultStream(0);
            aclrtSynchronizeStream(stream);
        }
    }

    std::unique_ptr<faiss::IndexIVFPQ> trainCpuIndex(
            idx_t n,
            bool trainOnly = false) const {
        auto quantizer = std::make_unique<faiss::IndexFlatL2>(dim_);
        auto cpuIndex = std::make_unique<faiss::IndexIVFPQ>(
                quantizer.get(), dim_, nlist_, M_, nbits_);
        cpuIndex->by_residual = false;
        cpuIndex->cp.niter = 1;
        cpuIndex->pq.cp = cpuIndex->cp;
        std::vector<float> vectors(n * dim_);
        for (idx_t i = 0; i < n * dim_; i++) {
            vectors[i] = static_cast<float>(rand()) / RAND_MAX;
        }
        cpuIndex->train(n, vectors.data());
        if (!trainOnly) {
            cpuIndex->add(n, vectors.data());
        }
        cpuIndex->own_fields = true;
        quantizer.release();
        return cpuIndex;
    }

    /// Lazily-trained CPU index shared across ALL test cases in this suite.
    faiss::IndexIVFPQ* getSharedCpuIndex() {
        static std::unique_ptr<faiss::IndexIVFPQ> sharedCpuIndex;
        if (!sharedCpuIndex) {
            sharedCpuIndex = trainCpuIndex(nb_);
        }
        return sharedCpuIndex.get();
    }

    /// The delegate the impl-layer classes take.
    NpuResources* res() const {
        return resources_->getResources().get();
    }

    std::shared_ptr<StandardNpuResources> resources_;
    int dim_;
    idx_t nlist_;
    int M_;
    int nbits_;
    idx_t nb_;
    idx_t nq_;
    int k_;
};

class TestableNpuIndexIVF : public NpuIndexIVF {
   public:
    using NpuIndexIVF::NpuIndexIVF;

    void updateQuantizer() override {}
    void reset() override {}
};

class InspectableNpuIndexIVFPQ : public NpuIndexIVFPQ {
   public:
    using NpuIndexIVFPQ::NpuIndexIVFPQ;

    void setValidationShape(
            idx_t listCount,
            int subQuantizers,
            int bitsPerCode,
            int dim) {
        nlist = listCount;
        subQuantizers_ = subQuantizers;
        bitsPerCode_ = bitsPerCode;
        d = dim;
    }

    bool hasHostMapping(idx_t id, idx_t listId, int device) const {
        const auto listIt = idToListMap_.find(id);
        const auto deviceIt = idToDeviceMap_.find(id);
        return listIt != idToListMap_.end() && listIt->second == listId &&
                deviceIt != idToDeviceMap_.end() && deviceIt->second == device;
    }
};

TEST_F(TestNpuIVFPQIntegration,
       MergeSearchResultsHandlesEmptyLabelsAndMetrics) {
    InspectableNpuIndexIVFPQ index(
            resources_.get(), dim_, nlist_, M_, nbits_, METRIC_L2);

    const std::vector<std::vector<float>> l2Distances = {
            {1.0f, 3.0f, 5.0f}, {0.5f, 4.0f, 6.0f}};
    const std::vector<std::vector<idx_t>> l2Labels = {{-1, 10, -1}, {7, -1, 8}};
    std::vector<float> distances(3, 0.0f);
    std::vector<idx_t> labels(3, -99);

    // Invalid labels are skipped while the remaining per-device results are
    // merged in ascending L2 distance order.
    index.mergeSearchResults_(
            l2Distances, l2Labels, 1, 3, distances.data(), labels.data());
    EXPECT_EQ(labels, std::vector<idx_t>({7, 10, 8}));
    EXPECT_EQ(distances, std::vector<float>({0.5f, 3.0f, 6.0f}));

    // The same merge helper uses descending order and the lowest float for an
    // empty result under inner-product search.
    index.metric_type = METRIC_INNER_PRODUCT;
    const std::vector<std::vector<float>> ipDistances = {
            {0.2f, std::numeric_limits<float>::lowest()},
            {0.8f, std::numeric_limits<float>::lowest()}};
    const std::vector<std::vector<idx_t>> ipLabels = {{4, -1}, {9, -1}};
    distances.assign(2, 0.0f);
    labels.assign(2, -99);
    index.mergeSearchResults_(
            ipDistances, ipLabels, 1, 2, distances.data(), labels.data());
    EXPECT_EQ(labels, std::vector<idx_t>({9, 4}));
    EXPECT_FLOAT_EQ(distances[0], 0.8f);
    EXPECT_FLOAT_EQ(distances[1], 0.2f);

    EXPECT_FAISS_THROW(index.mergeSearchResults_(
            {}, ipLabels, 1, 2, distances.data(), labels.data()));
    EXPECT_FAISS_THROW(index.mergeSearchResults_(
            ipDistances, {}, 1, 2, distances.data(), labels.data()));
}

TEST_F(TestNpuIVFPQIntegration, MergeSearchResultsFillsExhaustedTail) {
    InspectableNpuIndexIVFPQ index(
            resources_.get(), dim_, nlist_, M_, nbits_, METRIC_L2);

    // Once every shard has exhausted its valid labels, the remaining global
    // top-k slots must retain the metric-specific neutral distance and label
    // -1.
    const std::vector<std::vector<float>> shardDistances = {
            {1.0f, 2.0f, 3.0f, 4.0f}, {5.0f, 6.0f, 7.0f, 8.0f}};
    const std::vector<std::vector<idx_t>> shardLabels = {
            {17, -1, -1, -1}, {-1, -1, -1, -1}};
    std::vector<float> distances(4, 0.0f);
    std::vector<idx_t> labels(4, -99);

    index.mergeSearchResults_(
            shardDistances, shardLabels, 1, 4, distances.data(), labels.data());

    EXPECT_EQ(labels, std::vector<idx_t>({17, -1, -1, -1}));
    EXPECT_FLOAT_EQ(distances[0], 1.0f);
    for (size_t i = 1; i < distances.size(); ++i) {
        EXPECT_EQ(distances[i], std::numeric_limits<float>::max());
    }
}

TEST_F(TestNpuIVFPQIntegration, DistributedAddCoreReusesShardRoute) {
    FAISS_NPU_SKIP_IF_FEWER_DEVICES(2);

    auto* cpuIndex = getSharedCpuIndex();
    auto config = twoDeviceConfig();
    config.copyFromBuildHostIdMap = true;
    config.maintainHostIdMap = true;
    config.useFloat16LookupTables = true;
    InspectableNpuIndexIVFPQ index(resources_.get(), cpuIndex, config);

    std::vector<float> vector(static_cast<size_t>(dim_), 0.25f);
    const std::vector<idx_t> ids = {9100, 9101};
    std::unordered_map<idx_t, size_t> listDeviceMap;
    const std::vector<idx_t> invalidAssignment = {0, 1};

    // A preassigned vector is only valid for residual IVFPQ.  The contract is
    // checked before any device work is started for a non-residual index.
    EXPECT_FAISS_THROW(index.addImplCore_(
            1, vector.data(), ids.data(), listDeviceMap, &invalidAssignment));

    // Two core batches share one route map, matching the accumulation that a
    // paged add uses.  The second call must reuse the first list's device route
    // while appending to the same host staging slot.
    ASSERT_NO_THROW(
            index.addImplCore_(1, vector.data(), ids.data(), listDeviceMap));
    ASSERT_NO_THROW(index.addImplCore_(
            1, vector.data(), ids.data() + 1, listDeviceMap));
    ASSERT_EQ(listDeviceMap.size(), 1U);

    index.copyVectorToDevice_(2);
    index.assignCounts_.clear();
    EXPECT_EQ(index.ntotal, cpuIndex->ntotal + 2);

    idx_t listId = -1;
    index.quantizer->assign(1, vector.data(), &listId);
    EXPECT_TRUE(index.hostIdMapValid_);
    EXPECT_EQ(
            index.idToListMap_.size(),
            static_cast<size_t>(cpuIndex->ntotal + 2));
    for (idx_t id : ids) {
        EXPECT_TRUE(
                index.hasHostMapping(id, listId, 0) ||
                index.hasHostMapping(id, listId, 1));
    }
}

TEST_F(TestNpuIVFPQIntegration,
       DistributedTrainingSubsamplesCoarseAndPQInputs) {
    FAISS_NPU_SKIP_IF_FEWER_DEVICES(2);

    auto config = twoDeviceConfig();
    config.useNpuTrain = true;
    config.cp.niter = 1;
    config.cp.seed = 2026;
    config.cp.max_points_per_centroid = 4;

    auto index = makeIndex(config);
    // Force a PQ sample smaller than the input while keeping one vector per
    // PQ centroid.  The coarse sample (256) is a prefix of this same input.
    index.pq.cp.niter = 1;
    index.pq.cp.max_points_per_centroid = 1;

    constexpr idx_t trainCount = 512;
    std::vector<float> training(static_cast<size_t>(trainCount) * dim_);
    fillRatio(training, 37, 257);

    ASSERT_NO_THROW(index.train(trainCount, training.data()));
    EXPECT_TRUE(index.is_trained);
    EXPECT_EQ(index.getDeviceList(), std::vector<int>({0, 1}));
    EXPECT_EQ(
            index.pq.centroids.size(),
            static_cast<size_t>(M_) * (1U << nbits_) * (dim_ / M_));
}

TEST_F(TestNpuIVFPQIntegration, NpuTrainingSupportsUnseededSamplingFallback) {
    NpuIndexIVFPQConfig config;
    config.useNpuTrain = true;
    config.cp.niter = 1;
    config.cp.max_points_per_centroid = 2;
    config.cp.seed = -1;

    auto index = makeIndex(config);
    index.pq.cp.niter = 1;
    index.pq.cp.max_points_per_centroid = 1;

    constexpr idx_t trainCount = 512;
    std::vector<float> training(static_cast<size_t>(trainCount) * dim_);
    fillRatio(training, 41, 251);

    ASSERT_NO_THROW(index.train(trainCount, training.data()));
    ASSERT_TRUE(index.is_trained);
    EXPECT_EQ(
            index.pq.centroids.size(),
            static_cast<size_t>(M_) * (1U << nbits_) * (dim_ / M_));
}

TEST_F(TestNpuIVFPQIntegration,
       DistributedPreassignedInnerProductFillsEmptyShardResults) {
    FAISS_NPU_SKIP_IF_FEWER_DEVICES(2);

    auto quantizer = std::make_unique<faiss::IndexFlatIP>(dim_);
    faiss::IndexIVFPQ cpuIndex(
            quantizer.get(), dim_, nlist_, M_, nbits_, METRIC_INNER_PRODUCT);
    cpuIndex.by_residual = false;
    cpuIndex.cp.niter = 1;
    cpuIndex.cp.seed = 2026;
    cpuIndex.cp.spherical = true;
    cpuIndex.pq.cp = cpuIndex.cp;

    constexpr idx_t count = 512;
    std::vector<float> vectors(static_cast<size_t>(count) * dim_);
    fillRatio(vectors, 29, 257);
    cpuIndex.train(count, vectors.data());
    cpuIndex.add(count, vectors.data());

    idx_t populatedList = -1;
    for (idx_t listId = 0; listId < nlist_; ++listId) {
        if (cpuIndex.invlists->list_size(listId) != 0) {
            populatedList = listId;
            break;
        }
    }
    ASSERT_GE(populatedList, 0);
    auto config = twoDeviceConfig();
    config.useFloat16LookupTables = true;
    NpuIndexIVFPQ index(resources_.get(), &cpuIndex, config);

    const std::vector<float> query(static_cast<size_t>(dim_), 0.0f);
    const std::vector<idx_t> assignment = {populatedList};
    const std::vector<float> centroidDistance = {0.0f};
    constexpr int searchK = 1;
    std::vector<float> distances(searchK, 0.0f);
    std::vector<idx_t> labels(searchK, -99);
    faiss::SearchParametersIVF params;
    params.nprobe = 1;

    ASSERT_NO_THROW(index.search_preassigned(
            1,
            query.data(),
            searchK,
            assignment.data(),
            centroidDistance.data(),
            distances.data(),
            labels.data(),
            false,
            &params));
    EXPECT_TRUE(std::isfinite(distances[0]));
    EXPECT_GE(labels[0], 0);
}

TEST_F(TestNpuIVFPQIntegration, SetIndexRejectsEveryInconsistentArgument) {
    InspectableNpuIndexIVFPQ index(
            resources_.get(), dim_, nlist_, M_, nbits_, METRIC_L2);

    struct Arguments {
        NpuResources* resources;
        int dim;
        idx_t nlist;
        faiss::MetricType metric;
        float metricArg;
        int subQuantizers;
        int bitsPerCode;
        bool useFloat16;
        IndicesOptions indicesOptions;
        MemorySpace space;
    };
    const Arguments matching{
            res(),
            dim_,
            nlist_,
            METRIC_L2,
            0.0f,
            M_,
            nbits_,
            false,
            INDICES_64_BIT,
            MemorySpace::Device};
    auto invoke = [&](const Arguments& args) {
        index.setIndex_(
                args.resources,
                args.dim,
                args.nlist,
                args.metric,
                args.metricArg,
                args.subQuantizers,
                args.bitsPerCode,
                args.useFloat16,
                false,
                false,
                nullptr,
                args.indicesOptions,
                args.space);
    };

    // Change one field at a time so every short-circuit guard is exercised.
    const struct {
        const char* name;
        void (*change)(Arguments&);
    } invalidCases[] = {
            {"resources", [](Arguments& a) { a.resources = nullptr; }},
            {"dim", [](Arguments& a) { ++a.dim; }},
            {"nlist", [](Arguments& a) { ++a.nlist; }},
            {"metric", [](Arguments& a) { a.metric = METRIC_INNER_PRODUCT; }},
            {"metricArg", [](Arguments& a) { a.metricArg = 1.0f; }},
            {"subQuantizers", [](Arguments& a) { a.subQuantizers *= 2; }},
            {"bitsPerCode", [](Arguments& a) { --a.bitsPerCode; }},
            {"useFloat16", [](Arguments& a) { a.useFloat16 = true; }},
            {"indicesOptions",
             [](Arguments& a) { a.indicesOptions = INDICES_32_BIT; }},
            {"space", [](Arguments& a) { a.space = MemorySpace::Unified; }},
    };
    for (const auto& invalid : invalidCases) {
        SCOPED_TRACE(invalid.name);
        auto args = matching;
        invalid.change(args);
        EXPECT_FAISS_THROW(invoke(args));
    }

    EXPECT_NO_THROW(invoke(matching));
    EXPECT_NE(index.getNpuData(), nullptr);
}

TEST_F(TestNpuIVFPQIntegration, ValidatesQuantizerAndPQTrainingPreconditions) {
    InspectableNpuIndexIVFPQ index(
            resources_.get(), dim_, nlist_, M_, nbits_, METRIC_L2);
    faiss::Index* originalQuantizer = index.quantizer;

    index.quantizer = nullptr;
    EXPECT_FAISS_THROW(index.updateQuantizer());

    faiss::IndexFlatL2 untrained(dim_);
    untrained.is_trained = false;
    index.quantizer = &untrained;
    EXPECT_FAISS_THROW(index.updateQuantizer());

    faiss::IndexFlatL2 wrongCount(dim_);
    std::vector<float> oneCentroid(dim_, 0.0f);
    wrongCount.add(1, oneCentroid.data());
    index.quantizer = &wrongCount;
    EXPECT_FAISS_THROW(index.updateQuantizer());
    index.quantizer = originalQuantizer;

    std::vector<float> training(static_cast<size_t>(1 << nbits_) * dim_, 0.0f);
    EXPECT_FAISS_THROW(
            index.trainPQCodeBook_((1 << nbits_) - 1, training.data(), {}, {}));

    originalQuantizer->is_trained = false;
    EXPECT_FAISS_THROW(
            index.trainPQCodeBook_(1 << nbits_, training.data(), {}, {}));
    originalQuantizer->is_trained = true;

    NpuIndexIVFPQConfig config;
    config.useNpuTrain = true;
    auto npuTrainIndex = makeIndex<InspectableNpuIndexIVFPQ>(config);
    EXPECT_FAISS_THROW(npuTrainIndex.trainPQCodeBook_(
            1 << nbits_, training.data(), {}, {}));
    EXPECT_FAISS_THROW(npuTrainIndex.trainPQCodeBook_(
            1 << nbits_, training.data(), {0}, {}));
}

TEST_F(TestNpuIVFPQIntegration, ValidatesIndexTrainingAndPagingHelpers) {
    InspectableNpuIndexIVFPQ index(
            resources_.get(), dim_, nlist_, M_, nbits_, METRIC_L2);

    EXPECT_EQ(
            index.getAddElementSize_(),
            static_cast<size_t>(M_) + sizeof(idx_t));
    EXPECT_EQ(index.getAddPagedSize_(0), 0U);
    EXPECT_EQ(index.getAddPagedSize_(1), 1U);
    EXPECT_GT(
            index.getAddPagedSize_(std::numeric_limits<idx_t>::max()),
            static_cast<size_t>(1));

    std::vector<float> oneVector(static_cast<size_t>(dim_), 0.0f);
    std::vector<float> centroids;
    auto trainIndex =
            [&](idx_t n, const float* x, NpuResources* resources, int niter) {
                index.indexTrainImpl_(
                        n,
                        x,
                        dim_,
                        nlist_,
                        0,
                        resources,
                        niter,
                        1,
                        0,
                        false,
                        METRIC_L2,
                        centroids);
            };
    EXPECT_FAISS_THROW(trainIndex(0, nullptr, res(), 1));
    EXPECT_FAISS_THROW(trainIndex(1, nullptr, res(), 1));
    EXPECT_FAISS_THROW(trainIndex(1, oneVector.data(), nullptr, 1));
    EXPECT_FAISS_THROW(trainIndex(1, oneVector.data(), res(), 0));
}

TEST_F(TestNpuIVFPQIntegration, ValidatesDocumentedPQShapesDirectly) {
    InspectableNpuIndexIVFPQ index(
            resources_.get(), dim_, nlist_, M_, nbits_, METRIC_L2);

    // Exercise each documented sub-quantizer count so the OR-chain does not
    // only prove the default M=8 case.
    for (int subQuantizers : {2, 4, 8, 16, 32}) {
        index.setValidationShape(nlist_, subQuantizers, 8, dim_);
        EXPECT_NO_THROW(index.verifyPQSettings_());
    }

    index.setValidationShape(0, 8, 8, dim_);
    EXPECT_FAISS_THROW(index.verifyPQSettings_());
    index.setValidationShape(nlist_, 3, 8, dim_);
    EXPECT_FAISS_THROW(index.verifyPQSettings_());
    index.setValidationShape(nlist_, 8, 4, dim_);
    EXPECT_FAISS_THROW(index.verifyPQSettings_());
    index.setValidationShape(nlist_, 8, 8, dim_ + 2);
    EXPECT_FAISS_THROW(index.verifyPQSettings_());

    // Dimensions above 1024 are supported with a warning rather than an
    // exception. No device allocation occurs in this validation hook.
    index.setValidationShape(nlist_, 8, 8, 2048);
    EXPECT_NO_THROW(index.verifyPQSettings_());
}

TEST_F(TestNpuIVFPQIntegration, TestNpuIndexIVFBaseContracts) {
    TestableNpuIndexIVF index(resources_.get(), dim_, METRIC_L2, 0.0f, nlist_);
    EXPECT_EQ(index.getNumLists(), nlist_);

    // SearchParametersIVF overrides nprobe; unrelated parameters and nullptr
    // fall back to the value configured on the index.
    index.nprobe = 7;
    faiss::SearchParameters genericParams;
    faiss::SearchParametersIVF ivfParams;
    ivfParams.nprobe = 3;
    EXPECT_EQ(index.getCurrentNProbe_(nullptr), 7);
    EXPECT_EQ(index.getCurrentNProbe_(&genericParams), 7);
    EXPECT_EQ(index.getCurrentNProbe_(&ivfParams), 3);

    faiss::IndexIVFStats stats;
    EXPECT_FAISS_THROW(index.search_preassigned(
            0,
            nullptr,
            1,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            false,
            nullptr,
            &stats));
    EXPECT_FAISS_THROW(index.search_preassigned(
            0, nullptr, 1, nullptr, nullptr, nullptr, nullptr, true));
    EXPECT_FAISS_THROW(index.search_preassigned(
            0, nullptr, 1, nullptr, nullptr, nullptr, nullptr, false));

    index.is_trained = true;
    EXPECT_NO_THROW(index.search_preassigned(
            0, nullptr, 1, nullptr, nullptr, nullptr, nullptr, false));
    EXPECT_FAISS_THROW(index.search_preassigned(
            1, nullptr, 0, nullptr, nullptr, nullptr, nullptr, false));
    EXPECT_FAISS_THROW(index.search_preassigned(
            1, nullptr, 1, nullptr, nullptr, nullptr, nullptr, false));

    EXPECT_FAISS_THROW(index.range_search_preassigned(
            0, nullptr, 0.0f, nullptr, nullptr, nullptr));
    EXPECT_FAISS_THROW(index.addImpl_(1, nullptr, nullptr));
    EXPECT_FAISS_THROW(
            index.searchImpl_(1, nullptr, 1, nullptr, nullptr, nullptr));

    // A concrete implementation supplies baseIndex_; verify that the public
    // base-class list accessors delegate to it without changing the result.
    auto baseIndex = std::make_shared<IVFPQ>(
            res(),
            dim_,
            nlist_,
            METRIC_L2,
            0.0f,
            M_,
            nbits_,
            true,
            false,
            INDICES_64_BIT,
            MemorySpace::Device);
    index.baseIndex_ = std::shared_ptr<IVFBase>(baseIndex);
    EXPECT_EQ(index.getListLength(0), 0);
    EXPECT_TRUE(index.getListVectorData(0).empty());
    EXPECT_TRUE(index.getListIndices(0).empty());
}

TEST_F(TestNpuIVFPQIntegration, TestNpuIndexIVFUsesReadyQuantizer) {
    TestableNpuIndexIVF index(resources_.get(), dim_, METRIC_L2, 0.0f, nlist_);
    index.verbose = true;

    // A trained quantizer with exactly nlist centroids must take the fast path
    // without running clustering. The outer train call still marks the IVF
    // index trained and exercises its verbose completion path.
    std::vector<float> centroids(static_cast<size_t>(nlist_) * dim_, 0.0f);
    index.quantizer->add(nlist_, centroids.data());
    ASSERT_TRUE(index.quantizer->is_trained);
    ASSERT_EQ(index.quantizer->ntotal, nlist_);

    std::vector<float> training(static_cast<size_t>(dim_), 0.0f);
    EXPECT_NO_THROW(index.train(1, training.data()));
    EXPECT_TRUE(index.is_trained);
}

TEST_F(TestNpuIVFPQIntegration,
       CopyFromRewritesUnsupportedCoarseQuantizerError) {
    faiss::IndexLSH unsupportedQuantizer(dim_, dim_);
    faiss::IndexIVFPQ source(
            &unsupportedQuantizer, dim_, nlist_, M_, nbits_, METRIC_L2);
    source.by_residual = false;

    NpuIndexIVFPQ target(resources_.get(), dim_, nlist_, M_, nbits_, METRIC_L2);
    try {
        target.copyFrom(&source);
        FAIL() << "copyFrom should reject an unsupported CPU quantizer";
    } catch (const faiss::FaissException& error) {
        EXPECT_NE(
                std::string(error.what()).find("allowCpuCoarseQuantizer"),
                std::string::npos);
    }
}

TEST_F(TestNpuIVFPQIntegration, CopyFromRejectsAnExistingNpuCoarseQuantizer) {
    NpuIndexFlatL2 npuQuantizer(resources_.get(), dim_);
    faiss::IndexIVFPQ source(
            &npuQuantizer, dim_, nlist_, M_, nbits_, METRIC_L2);
    source.by_residual = false;

    NpuIndexIVFPQ target(resources_.get(), dim_, nlist_, M_, nbits_, METRIC_L2);
    EXPECT_FAISS_THROW(target.copyFrom(&source));
}

TEST_F(TestNpuIVFPQIntegration, TestConstructorDefault) {
    NpuIndexIVFPQ index(
            resources_.get(), dim_, nlist_, M_, nbits_, faiss::METRIC_L2);
    EXPECT_EQ(index.d, dim_);
    EXPECT_EQ(index.nlist, nlist_);
    EXPECT_FALSE(index.is_trained);
    EXPECT_FAISS_THROW(index.search(1, nullptr, 1, nullptr, nullptr));
    EXPECT_EQ(index.getNumSubQuantizers(), M_);
    EXPECT_EQ(index.getBitsPerCode(), nbits_);
    EXPECT_EQ(index.getCentroidsPerSubQuantizer(), 1 << nbits_);
    EXPECT_EQ(index.getCodeSize(), M_);
    EXPECT_EQ(index.getNumLists(), nlist_);
    EXPECT_EQ(index.getDeviceList(), std::vector<int>({0}));
    EXPECT_EQ(index.getNpuData(), nullptr);
    EXPECT_EQ(static_cast<const NpuIndexIVFPQ&>(index).getNpuData(), nullptr);
    EXPECT_TRUE(index.getListVectorData(0).empty());
    EXPECT_TRUE(index.getListIndices(0).empty());

    // Before training creates device shards, reservation and reclamation are
    // well-defined no-ops and reset keeps the empty index valid.
    EXPECT_NO_THROW(index.reserveMemory(128));
    EXPECT_EQ(index.reclaimMemory(), (size_t)0);
    EXPECT_NO_THROW(index.reset());
    EXPECT_FAISS_THROW(index.range_search_preassigned(
            0, nullptr, 0.0f, nullptr, nullptr, nullptr));
}

TEST_F(TestNpuIVFPQIntegration, TestConstructorWithCoarseQuantizer) {
    auto quantizer = std::make_unique<faiss::IndexFlatL2>(dim_);
    NpuIndexIVFPQ index(
            resources_.get(),
            quantizer.get(),
            dim_,
            nlist_,
            M_,
            nbits_,
            faiss::METRIC_L2);
    EXPECT_EQ(index.d, dim_);
    EXPECT_FALSE(index.is_trained);
}

TEST_F(TestNpuIVFPQIntegration, TestCopyFromUntrainedCpuIndexKeepsEmptyNpu) {
    auto quantizer = std::make_unique<faiss::IndexFlatL2>(dim_);
    faiss::IndexIVFPQ cpuIndex(
            quantizer.get(), dim_, nlist_, M_, nbits_, METRIC_L2);
    // This test targets the untrained copy contract; avoid the separate
    // residual-mode metric restriction before copyFrom reaches that path.
    cpuIndex.by_residual = false;
    ASSERT_FALSE(cpuIndex.is_trained);

    NpuIndexIVFPQ npuIndex(resources_.get(), &cpuIndex);
    EXPECT_FALSE(npuIndex.is_trained);
    EXPECT_EQ(npuIndex.ntotal, 0);
    EXPECT_EQ(npuIndex.getNpuData(), nullptr);
}

TEST_F(TestNpuIVFPQIntegration,
       TestCopyFromTrainedEmptyCpuIndexKeepsEmptyLists) {
    auto cpuIndex = trainCpuIndex(nb_, true);
    ASSERT_TRUE(cpuIndex->is_trained);
    ASSERT_EQ(cpuIndex->ntotal, 0);

    NpuIndexIVFPQConfig config;
    config.useFloat16LookupTables = true;
    NpuIndexIVFPQ npuIndex(resources_.get(), cpuIndex.get(), config);
    EXPECT_TRUE(npuIndex.is_trained);
    EXPECT_EQ(npuIndex.ntotal, 0);
    for (idx_t listId = 0; listId < nlist_; ++listId) {
        EXPECT_EQ(npuIndex.getListLength(listId), 0);
        EXPECT_TRUE(npuIndex.getListIndices(listId).empty());
        EXPECT_TRUE(npuIndex.getListVectorData(listId, false).empty());
    }

    faiss::IndexIVFPQ cpuCopy(
            new faiss::IndexFlatL2(dim_), dim_, nlist_, M_, nbits_);
    cpuCopy.own_fields = true;
    EXPECT_NO_THROW(npuIndex.copyTo(&cpuCopy));
    EXPECT_TRUE(cpuCopy.is_trained);
    EXPECT_EQ(cpuCopy.ntotal, 0);
}

TEST_F(TestNpuIVFPQIntegration,
       DistributedEmptyCopyExercisesReplicaAndShardSetup) {
    FAISS_NPU_SKIP_IF_FEWER_DEVICES(2);

    auto cpuIndex = trainCpuIndex(nb_, true);
    ASSERT_TRUE(cpuIndex->is_trained);
    ASSERT_EQ(cpuIndex->ntotal, 0);

    for (bool replicate : {false, true}) {
        auto config = twoDeviceConfig();
        config.replicateData = replicate;
        config.copyFromBuildHostIdMap = true;
        config.usePrecomputedTables = true;
        config.useFloat16LookupTables = true;

        InspectableNpuIndexIVFPQ index(
                resources_.get(), cpuIndex.get(), config);
        index.verbose = true;
        ASSERT_NO_THROW(index.copyFrom(cpuIndex.get()));
        ASSERT_TRUE(index.is_trained);
        ASSERT_EQ(index.ntotal, 0);
        ASSERT_EQ(index.getDeviceList(), std::vector<int>({0, 1}));
        EXPECT_TRUE(index.hostIdMapValid_);
        EXPECT_EQ(index.idToListMap_.size(), 0U);
        EXPECT_EQ(index.getListLength(0), 0);
        EXPECT_TRUE(index.getListIndices(0).empty());
        EXPECT_TRUE(index.getListVectorData(0, false).empty());

        faiss::IndexIVFPQ cpuCopy(
                new faiss::IndexFlatL2(dim_), dim_, nlist_, M_, nbits_);
        cpuCopy.own_fields = true;
        ASSERT_NO_THROW(index.copyTo(&cpuCopy));
        EXPECT_TRUE(cpuCopy.is_trained);
        EXPECT_EQ(cpuCopy.ntotal, 0);
        index.reset();
        EXPECT_EQ(index.ntotal, 0);
    }
}

TEST_F(TestNpuIVFPQIntegration,
       UpdatePQCodeBookHandlesEmptyAndHostFallbackSources) {
    InspectableNpuIndexIVFPQ empty(
            resources_.get(), dim_, nlist_, M_, nbits_, METRIC_L2);
    // Upstream updatePQCodeBook_ expects the 3-D codebook to be initialized.
    empty.initProductQuantizer_();
    EXPECT_NO_THROW(empty.updatePQCodeBook_());

    auto* cpuIndex = getSharedCpuIndex();
    InspectableNpuIndexIVFPQ trained(
            resources_.get(), cpuIndex, NpuIndexIVFPQConfig());
    ASSERT_TRUE(trained.is_trained);
    ASSERT_FALSE(trained.pq.centroids.empty());
    // Keep the host-side 3-D codebook but clear the flat ProductQuantizer
    // buffer so updatePQCodeBook_ must take its fallback source.
    trained.pq.centroids.clear();
    EXPECT_NO_THROW(trained.updatePQCodeBook_());
}

TEST_F(TestNpuIVFPQIntegration, CopyContractsRejectUnsupportedCpuState) {
    auto polysemousIndex = trainCpuIndex(nb_, true);
    polysemousIndex->polysemous_ht = 1;
    EXPECT_FAISS_THROW(NpuIndexIVFPQ(
            resources_.get(), polysemousIndex.get(), NpuIndexIVFPQConfig()));

    auto missingListsIndex = trainCpuIndex(nb_, true);
    missingListsIndex->replace_invlists(nullptr, false);
    EXPECT_FAISS_THROW(NpuIndexIVFPQ(
            resources_.get(), missingListsIndex.get(), NpuIndexIVFPQConfig()));

    auto* populated = getSharedCpuIndex();
    NpuIndexIVFPQ npuIndex(resources_.get(), populated);
    EXPECT_FAISS_THROW(npuIndex.getListLength(-1));
    EXPECT_FAISS_THROW(npuIndex.getListLength(nlist_));

    NpuIndexIVFPQConfig noCpuIndices;
    noCpuIndices.indicesOptions = INDICES_IVF;
    NpuIndexIVFPQ noCpuIndexCopy(resources_.get(), populated, noCpuIndices);
    faiss::IndexIVFPQ cpuCopy(
            new faiss::IndexFlatL2(dim_), dim_, nlist_, M_, nbits_);
    cpuCopy.own_fields = true;
    EXPECT_FAISS_THROW(noCpuIndexCopy.copyTo(&cpuCopy));
}

TEST_F(TestNpuIVFPQIntegration, TestConstructorRejectsInvalidConfiguration) {
    auto quantizer = std::make_unique<faiss::IndexFlatL2>(dim_ / 2);
    faiss::Index* const wrongDim = quantizer.get();
    faiss::Index* const missing = nullptr;
    EXPECT_FAISS_THROW(NpuIndexIVFPQ(
            resources_.get(), wrongDim, dim_, nlist_, M_, nbits_, METRIC_L2));
    EXPECT_FAISS_THROW(NpuIndexIVFPQ(
            resources_.get(), missing, dim_, nlist_, M_, nbits_, METRIC_L2));

    NpuIndexIVFPQConfig config;
    config.deviceList = {0, 0};
    EXPECT_FAISS_THROW(makeIndex(config));
    config.device = -1;
    config.deviceList = {-1};
    EXPECT_FAISS_THROW(makeIndex(config));

    config = NpuIndexIVFPQConfig();
    config.device = 1;
    config.deviceList = {0};
    auto normalized = makeIndex(config);
    EXPECT_EQ(normalized.getDeviceList(), std::vector<int>({0}));

    config = NpuIndexIVFPQConfig();
    config.useNpuTrain = true;
    config.cp.max_points_per_centroid = 0;
    EXPECT_FAISS_THROW(makeIndex(config));
    config.cp.max_points_per_centroid = 1;
    config.cp.niter = 0;
    EXPECT_FAISS_THROW(makeIndex(config));
}

TEST_F(TestNpuIVFPQIntegration, TestConstructorRejectsInvalidParameters) {
    auto construct = [this](int dims,
                            idx_t nlist,
                            idx_t subQuantizers,
                            idx_t bitsPerCode,
                            faiss::MetricType metric,
                            bool byResidual) {
        NpuIndexIVFPQ index(
                resources_.get(),
                dims,
                nlist,
                subQuantizers,
                bitsPerCode,
                metric,
                byResidual);
        (void)index;
    };

    // nlist not a multiple of 64
    EXPECT_THROW(
            construct(dim_, 65, M_, nbits_, faiss::METRIC_L2, false),
            faiss::FaissException);
    // nlist negative — rejected by nlist >= 64 check
    EXPECT_THROW(
            construct(dim_, -64, M_, nbits_, faiss::METRIC_L2, false),
            faiss::FaissException);
    // nlist below minimum
    EXPECT_THROW(
            construct(dim_, 0, M_, nbits_, faiss::METRIC_L2, false),
            faiss::FaissException);
    // sub-quantizers = 0 (not in {2,4,8,16,32})
    EXPECT_THROW(
            construct(dim_, nlist_, 0, nbits_, faiss::METRIC_L2, false),
            faiss::FaissException);
    // sub-quantizers is valid (8) but does not divide dims (10 % 8 != 0)
    EXPECT_THROW(
            construct(10, nlist_, 8, nbits_, faiss::METRIC_L2, false),
            faiss::FaissException);
    // dims = 0
    EXPECT_THROW(
            construct(0, nlist_, M_, nbits_, faiss::METRIC_L2, false),
            faiss::FaissException);
    // bits per code = 4 (only 8 supported)
    EXPECT_THROW(
            construct(dim_, nlist_, M_, 4, faiss::METRIC_L2, false),
            faiss::FaissException);
    // unsupported metric
    EXPECT_THROW(
            construct(dim_, nlist_, M_, nbits_, faiss::METRIC_L1, false),
            faiss::FaissException);
    // Residual encoding is supported for L2 and inner product.
    EXPECT_NO_THROW(
            construct(dim_, nlist_, M_, nbits_, faiss::METRIC_L2, true));
}

TEST_F(TestNpuIVFPQIntegration, TestCopyFromAndCopyToRoundTrip) {
    auto* cpuIndex = getSharedCpuIndex();
    NpuIndexIVFPQConfig config;
    config.useFloat16LookupTables = true;
    config.copyFromBuildHostIdMap = true;
    NpuIndexIVFPQ npuIndex(resources_.get(), cpuIndex, config);
    EXPECT_EQ(npuIndex.ntotal, nb_);
    EXPECT_TRUE(npuIndex.hostIdMapValid_);
    EXPECT_EQ(npuIndex.idToListMap_.size(), static_cast<size_t>(nb_));

    ASSERT_EQ(npuIndex.getDeviceList(), std::vector<int>({0}));
    ASSERT_NE(npuIndex.getNpuData(), nullptr);
    EXPECT_EQ(
            static_cast<const NpuIndexIVFPQ&>(npuIndex).getNpuData(),
            npuIndex.getNpuData());
    EXPECT_EQ(npuIndex.getNumLists(), nlist_);

    // Grow list-id capacity, then shrink it back. The subsequent CPU copy and
    // list comparisons prove that reclaiming unused capacity preserves data.
    npuIndex.reserveMemory((size_t)nb_ * 4);
    EXPECT_GT(npuIndex.reclaimMemory(), (size_t)0);

    faiss::IndexIVFPQ cpuCopy(
            new faiss::IndexFlatL2(dim_), dim_, nlist_, M_, nbits_);
    // copyTo must release a quantizer owned by the destination before
    // installing the CPU clone of the NPU coarse quantizer.
    cpuCopy.own_fields = true;
    npuIndex.copyTo(&cpuCopy);
    EXPECT_TRUE(cpuCopy.is_trained);
    EXPECT_EQ(cpuCopy.ntotal, nb_);
    EXPECT_EQ(cpuCopy.code_size, M_);
    EXPECT_EQ(cpuCopy.pq.M, M_);
    EXPECT_EQ(cpuCopy.pq.nbits, nbits_);

    for (idx_t i = 0; i < nlist_; i++) {
        EXPECT_EQ(npuIndex.getListLength(i), cpuIndex->get_list_size(i));
        EXPECT_EQ(cpuCopy.get_list_size(i), cpuIndex->get_list_size(i));
        for (idx_t id : npuIndex.getListIndices(i)) {
            const auto listIt = npuIndex.idToListMap_.find(id);
            const auto deviceIt = npuIndex.idToDeviceMap_.find(id);
            EXPECT_TRUE(
                    listIt != npuIndex.idToListMap_.end() &&
                    listIt->second == i &&
                    deviceIt != npuIndex.idToDeviceMap_.end() &&
                    deviceIt->second == 0);
        }
    }
}

TEST_F(TestNpuIVFPQIntegration, TestResidualInnerProductCopyRoundTrip) {
    auto quantizer = std::make_unique<faiss::IndexFlatL2>(dim_);
    faiss::IndexIVFPQ cpuIndex(
            quantizer.get(),
            dim_,
            nlist_,
            M_,
            nbits_,
            faiss::METRIC_INNER_PRODUCT);
    cpuIndex.by_residual = true;
    cpuIndex.cp.niter = 1;
    cpuIndex.pq.cp = cpuIndex.cp;
    std::vector<float> vectors(static_cast<size_t>(nb_) * dim_);
    for (float& value : vectors) {
        value = static_cast<float>(rand()) / RAND_MAX;
    }
    cpuIndex.train(nb_, vectors.data());
    cpuIndex.add(nb_, vectors.data());

    NpuIndexIVFPQ npuIndex(resources_.get(), &cpuIndex);
    faiss::IndexIVFPQ cpuCopy(
            new faiss::IndexFlatIP(dim_),
            dim_,
            nlist_,
            M_,
            nbits_,
            faiss::METRIC_INNER_PRODUCT);
    npuIndex.copyTo(&cpuCopy);

    EXPECT_TRUE(cpuCopy.by_residual);
    EXPECT_EQ(cpuCopy.ntotal, cpuIndex.ntotal);
    for (idx_t listId = 0; listId < nlist_; ++listId) {
        EXPECT_EQ(
                cpuCopy.get_list_size(listId), cpuIndex.get_list_size(listId));
    }

    cpuIndex.nprobe = nlist_;
    npuIndex.nprobe = nlist_;
    std::vector<float> cpuDistances(static_cast<size_t>(nq_) * k_);
    std::vector<idx_t> cpuLabels(static_cast<size_t>(nq_) * k_);
    std::vector<float> npuDistances(static_cast<size_t>(nq_) * k_);
    std::vector<idx_t> npuLabels(static_cast<size_t>(nq_) * k_);
    std::vector<Half> queriesHalf(static_cast<size_t>(nq_) * dim_);
    std::vector<float> queries(static_cast<size_t>(nq_) * dim_);
    floatToHalfArray(queriesHalf.data(), vectors.data(), queriesHalf.size());
    halfToFloatArray(queries.data(), queriesHalf.data(), queries.size());
    cpuIndex.search(
            nq_, queries.data(), k_, cpuDistances.data(), cpuLabels.data());
    npuIndex.search(
            nq_, queries.data(), k_, npuDistances.data(), npuLabels.data());

    // Compare within each query row. Scanning the whole NPU result array would
    // let a neighbour returned for a different query count as a match, so a
    // defect that mixed up per-query result rows would go undetected.
    int matched = 0;
    float totalDistanceError = 0.0f;
    for (int q = 0; q < nq_; ++q) {
        const size_t base = static_cast<size_t>(q) * static_cast<size_t>(k_);
        for (int i = 0; i < k_; ++i) {
            for (int j = 0; j < k_; ++j) {
                if (cpuLabels[base + i] == npuLabels[base + j]) {
                    ++matched;
                    totalDistanceError += std::abs(
                            cpuDistances[base + i] - npuDistances[base + j]);
                    break;
                }
            }
        }
    }
    EXPECT_GE(matched, static_cast<int>(cpuLabels.size() / 2));
    ASSERT_GT(matched, 0);
    EXPECT_LT(totalDistanceError / matched, 0.05f);
}

TEST_F(TestNpuIVFPQIntegration,
       DistributedResidualInnerProductUsesL2CoarseQuantizer) {
    FAISS_NPU_SKIP_IF_FEWER_DEVICES(2);

    auto quantizer = std::make_unique<faiss::IndexFlatL2>(dim_);
    faiss::IndexIVFPQ cpuIndex(
            quantizer.get(), dim_, nlist_, M_, nbits_, METRIC_INNER_PRODUCT);
    cpuIndex.by_residual = true;
    cpuIndex.cp.niter = 1;
    cpuIndex.cp.seed = 2026;
    cpuIndex.pq.cp = cpuIndex.cp;

    std::vector<float> x(static_cast<size_t>(nb_) * dim_);
    fillRatio(x, 31, 257);
    ASSERT_NO_THROW(cpuIndex.train(nb_, x.data()));
    ASSERT_NO_THROW(cpuIndex.add(nb_, x.data()));

    auto config = twoDeviceConfig();
    config.replicateData = true;
    config.useFloat16LookupTables = true;
    config.usePrecomputedTables = true;
    NpuIndexIVFPQ npuIndex(resources_.get(), &cpuIndex, config);
    npuIndex.nprobe = nlist_;

    constexpr idx_t queryCount = 3;
    std::vector<float> distances(static_cast<size_t>(queryCount) * k_);
    std::vector<idx_t> labels(
            static_cast<size_t>(queryCount) * k_, static_cast<idx_t>(-1));
    ASSERT_NO_THROW(npuIndex.search(
            queryCount, x.data(), k_, distances.data(), labels.data()));
    expectLabelsInRange(labels, distances, nb_);

    // The public preassigned wrapper must convert L2 coarse distances when the
    // IVFPQ metric is Inner Product but the CPU coarse quantizer is
    // IndexFlatL2.
    std::vector<idx_t> assign(static_cast<size_t>(queryCount) * nlist_);
    std::vector<float> coarseDists(static_cast<size_t>(queryCount) * nlist_);
    quantizer->search(
            queryCount, x.data(), nlist_, coarseDists.data(), assign.data());
    std::vector<float> preassignedDistances(
            static_cast<size_t>(queryCount) * k_);
    std::vector<idx_t> preassignedLabels(
            static_cast<size_t>(queryCount) * k_, -1);
    ASSERT_NO_THROW(npuIndex.search_preassigned(
            queryCount,
            x.data(),
            k_,
            assign.data(),
            coarseDists.data(),
            preassignedDistances.data(),
            preassignedLabels.data(),
            false));
    expectLabelsInRange(preassignedLabels, preassignedDistances, nb_);
}

TEST_F(TestNpuIVFPQIntegration, TestResidualL2CopyAndSearch) {
    auto quantizer = std::make_unique<faiss::IndexFlatL2>(dim_);
    faiss::IndexIVFPQ cpuIndex(
            quantizer.get(), dim_, nlist_, M_, nbits_, faiss::METRIC_L2);
    cpuIndex.by_residual = true;
    cpuIndex.cp.niter = 1;
    cpuIndex.pq.cp = cpuIndex.cp;
    std::vector<float> vectors(static_cast<size_t>(nb_) * dim_);
    for (float& value : vectors) {
        value = static_cast<float>(rand()) / RAND_MAX;
    }
    cpuIndex.train(nb_, vectors.data());
    cpuIndex.add(nb_, vectors.data());

    NpuIndexIVFPQ npuIndex(resources_.get(), &cpuIndex);

    const int nprobe = 4;
    cpuIndex.nprobe = nprobe;
    npuIndex.nprobe = nprobe;
    std::vector<Half> queriesHalf(static_cast<size_t>(nq_) * dim_);
    std::vector<float> queries(static_cast<size_t>(nq_) * dim_);
    floatToHalfArray(queriesHalf.data(), vectors.data(), queriesHalf.size());
    halfToFloatArray(queries.data(), queriesHalf.data(), queries.size());

    std::vector<float> cpuDistances(static_cast<size_t>(nq_) * k_);
    std::vector<idx_t> cpuLabels(static_cast<size_t>(nq_) * k_);
    std::vector<float> npuDistances(static_cast<size_t>(nq_) * k_);
    std::vector<idx_t> npuLabels(static_cast<size_t>(nq_) * k_);
    cpuIndex.search(
            nq_, queries.data(), k_, cpuDistances.data(), cpuLabels.data());
    npuIndex.search(
            nq_, queries.data(), k_, npuDistances.data(), npuLabels.data());

    int matched = 0;
    float totalDistanceError = 0.0f;
    for (idx_t query = 0; query < nq_; ++query) {
        const size_t queryOffset = static_cast<size_t>(query) * k_;
        for (int rank = 0; rank < k_; ++rank) {
            const size_t cpuPos = queryOffset + rank;
            EXPECT_NE(npuLabels[cpuPos], -1);
            if (rank > 0) {
                EXPECT_LE(npuDistances[cpuPos - 1], npuDistances[cpuPos]);
            }
            for (int npuRank = 0; npuRank < k_; ++npuRank) {
                const size_t npuPos = queryOffset + npuRank;
                if (cpuLabels[cpuPos] == npuLabels[npuPos]) {
                    ++matched;
                    totalDistanceError += std::abs(
                            cpuDistances[cpuPos] - npuDistances[npuPos]);
                    break;
                }
            }
        }
    }
    EXPECT_GE(matched, static_cast<int>(cpuLabels.size() / 2));
    ASSERT_GT(matched, 0);
    EXPECT_LT(totalDistanceError / matched, 0.05f);

    std::vector<idx_t> assign(static_cast<size_t>(nq_) * nprobe);
    std::vector<float> centroidDistances(static_cast<size_t>(nq_) * nprobe);
    cpuIndex.quantizer->search(
            nq_,
            queries.data(),
            nprobe,
            centroidDistances.data(),
            assign.data());
    cpuIndex.search_preassigned(
            nq_,
            queries.data(),
            k_,
            assign.data(),
            centroidDistances.data(),
            cpuDistances.data(),
            cpuLabels.data(),
            false);
    npuIndex.search_preassigned(
            nq_,
            queries.data(),
            k_,
            assign.data(),
            centroidDistances.data(),
            npuDistances.data(),
            npuLabels.data(),
            false);
    matched = 0;
    totalDistanceError = 0.0f;
    for (idx_t query = 0; query < nq_; ++query) {
        for (int rank = 0; rank < k_; ++rank) {
            const size_t pos = static_cast<size_t>(query) * k_ + rank;
            EXPECT_NE(npuLabels[pos], -1);
            if (rank > 0) {
                EXPECT_LE(npuDistances[pos - 1], npuDistances[pos]);
            }
            for (int npuRank = 0; npuRank < k_; ++npuRank) {
                const size_t npuPos = static_cast<size_t>(query) * k_ + npuRank;
                if (cpuLabels[pos] == npuLabels[npuPos]) {
                    ++matched;
                    totalDistanceError +=
                            std::abs(cpuDistances[pos] - npuDistances[npuPos]);
                    break;
                }
            }
        }
    }
    EXPECT_GE(matched, static_cast<int>(cpuLabels.size() / 2));
    ASSERT_GT(matched, 0);
    EXPECT_LT(totalDistanceError / matched, 0.05f);
}

TEST_F(TestNpuIVFPQIntegration, TestDirectResidualL2TrainAndAdd) {
    NpuIndexIVFPQConfig config;
    config.useNpuTrain = true;
    config.cp.niter = 1;
    config.cp.max_points_per_centroid = nb_;
    NpuIndexIVFPQ npuIndex(
            resources_.get(),
            dim_,
            nlist_,
            M_,
            nbits_,
            faiss::METRIC_L2,
            true,
            config);

    std::vector<float> vectors(static_cast<size_t>(nb_) * dim_);
    for (float& value : vectors) {
        value = static_cast<float>(rand()) / RAND_MAX;
    }
    npuIndex.train(nb_, vectors.data());
    npuIndex.add(nb_, vectors.data());
    ASSERT_EQ(npuIndex.ntotal, nb_);

    faiss::IndexIVFPQ cpuCopy(
            new faiss::IndexFlatL2(dim_), dim_, nlist_, M_, nbits_);
    npuIndex.copyTo(&cpuCopy);
    EXPECT_TRUE(cpuCopy.by_residual);
    EXPECT_EQ(cpuCopy.ntotal, nb_);

    npuIndex.nprobe = 4;
    cpuCopy.nprobe = 4;
    std::vector<float> cpuDistances(static_cast<size_t>(nq_) * k_);
    std::vector<idx_t> cpuLabels(static_cast<size_t>(nq_) * k_);
    std::vector<float> npuDistances(static_cast<size_t>(nq_) * k_);
    std::vector<idx_t> npuLabels(static_cast<size_t>(nq_) * k_);
    std::vector<Half> queriesHalf(static_cast<size_t>(nq_) * dim_);
    std::vector<float> queries(static_cast<size_t>(nq_) * dim_);
    floatToHalfArray(queriesHalf.data(), vectors.data(), queriesHalf.size());
    halfToFloatArray(queries.data(), queriesHalf.data(), queries.size());
    cpuCopy.search(
            nq_, queries.data(), k_, cpuDistances.data(), cpuLabels.data());
    npuIndex.search(
            nq_, queries.data(), k_, npuDistances.data(), npuLabels.data());

    int matched = 0;
    for (size_t i = 0; i < cpuLabels.size(); ++i) {
        matched += cpuLabels[i] == npuLabels[i];
        EXPECT_NE(npuLabels[i], -1);
        if (i % k_ != 0) {
            EXPECT_LE(npuDistances[i - 1], npuDistances[i]);
        }
    }
    EXPECT_GE(matched, static_cast<int>(cpuLabels.size() / 2));
}

TEST_F(TestNpuIVFPQIntegration, TestDirectResidualInnerProductTrainAndAdd) {
    NpuIndexIVFPQConfig config;
    config.useNpuTrain = true;
    config.cp.niter = 1;
    config.cp.max_points_per_centroid = nb_;
    NpuIndexIVFPQ npuIndex(
            resources_.get(),
            dim_,
            nlist_,
            M_,
            nbits_,
            faiss::METRIC_INNER_PRODUCT,
            true,
            config);

    std::vector<float> vectors(static_cast<size_t>(nb_) * dim_);
    for (float& value : vectors) {
        value = static_cast<float>(rand()) / RAND_MAX;
    }
    npuIndex.train(nb_, vectors.data());
    npuIndex.add(nb_, vectors.data());
    ASSERT_EQ(npuIndex.ntotal, nb_);

    std::vector<idx_t> expectedAssign(nb_);
    npuIndex.quantizer->assign(nb_, vectors.data(), expectedAssign.data());
    std::vector<idx_t> actualAssign(nb_, -1);
    std::vector<uint8_t> actualCodes(
            static_cast<size_t>(nb_) * npuIndex.pq.code_size);
    size_t storedCount = 0;
    for (idx_t listId = 0; listId < nlist_; ++listId) {
        const auto ids = npuIndex.getListIndices(listId);
        const auto codes = npuIndex.getListVectorData(listId, false);
        ASSERT_EQ(codes.size(), ids.size() * npuIndex.pq.code_size);
        for (size_t i = 0; i < ids.size(); ++i) {
            ASSERT_GE(ids[i], 0);
            ASSERT_LT(ids[i], nb_);
            ASSERT_EQ(actualAssign[ids[i]], -1);
            actualAssign[ids[i]] = listId;
            memcpy(actualCodes.data() +
                           static_cast<size_t>(ids[i]) * npuIndex.pq.code_size,
                   codes.data() + i * npuIndex.pq.code_size,
                   npuIndex.pq.code_size);

            EXPECT_EQ(expectedAssign[ids[i]], listId);
            ++storedCount;
        }
    }
    ASSERT_EQ(storedCount, static_cast<size_t>(nb_));

    // Validate every stored residual code against its actual NPU assignment
    // in one PQ call to avoid per-vector OpenMP startup overhead.
    std::vector<float> residuals(static_cast<size_t>(nb_) * dim_);
    npuIndex.quantizer->compute_residual_n(
            nb_, vectors.data(), residuals.data(), actualAssign.data());
    std::vector<uint8_t> expectedCodes(
            static_cast<size_t>(nb_) * npuIndex.pq.code_size);
    npuIndex.pq.compute_codes(residuals.data(), expectedCodes.data(), nb_);
    EXPECT_EQ(expectedCodes, actualCodes);

    faiss::IndexIVFPQ cpuCopy(
            new faiss::IndexFlatIP(dim_),
            dim_,
            nlist_,
            M_,
            nbits_,
            faiss::METRIC_INNER_PRODUCT);
    npuIndex.copyTo(&cpuCopy);
    EXPECT_TRUE(cpuCopy.by_residual);

    npuIndex.nprobe = nlist_;
    cpuCopy.nprobe = nlist_;
    std::vector<float> cpuDistances(static_cast<size_t>(nq_) * k_);
    std::vector<idx_t> cpuLabels(static_cast<size_t>(nq_) * k_);
    std::vector<float> npuDistances(static_cast<size_t>(nq_) * k_);
    std::vector<idx_t> npuLabels(static_cast<size_t>(nq_) * k_);
    cpuCopy.search(
            nq_, vectors.data(), k_, cpuDistances.data(), cpuLabels.data());
    npuIndex.search(
            nq_, vectors.data(), k_, npuDistances.data(), npuLabels.data());

    int matched = 0;
    for (size_t i = 0; i < cpuLabels.size(); ++i) {
        matched += cpuLabels[i] == npuLabels[i];
    }
    EXPECT_GE(matched, static_cast<int>(cpuLabels.size() / 2));
}

TEST_F(TestNpuIVFPQIntegration, TestDirectResidualCpuFallbackTrainAndAdd) {
    // byResidual with CPU coarse/training (useNpuTrain=false): exercises the
    // train() residual train path and the addL2_ chunked residual encoding
    // through the CPU quantizer->assign fallback.
    NpuIndexIVFPQConfig config;
    config.useNpuTrain = false;
    config.cp.niter = 1;
    config.cp.max_points_per_centroid = nb_;
    NpuIndexIVFPQ npuIndex(
            resources_.get(),
            dim_,
            nlist_,
            M_,
            nbits_,
            faiss::METRIC_INNER_PRODUCT,
            true,
            config);

    std::vector<float> vectors(static_cast<size_t>(nb_) * dim_);
    for (float& value : vectors) {
        value = static_cast<float>(rand()) / RAND_MAX;
    }
    npuIndex.train(nb_, vectors.data());
    npuIndex.add(nb_, vectors.data());
    ASSERT_EQ(npuIndex.ntotal, nb_);

    // Each stored code must equal pq.encode(x - centroid(listId)).
    std::vector<float> residual(dim_);
    std::vector<uint8_t> expectedCode(npuIndex.pq.code_size);
    for (idx_t listId = 0; listId < nlist_; ++listId) {
        const auto ids = npuIndex.getListIndices(listId);
        const auto codes = npuIndex.getListVectorData(listId, false);
        ASSERT_EQ(codes.size(), ids.size() * npuIndex.pq.code_size);
        for (size_t i = 0; i < ids.size(); ++i) {
            ASSERT_GE(ids[i], 0);
            ASSERT_LT(ids[i], nb_);
            npuIndex.quantizer->compute_residual(
                    vectors.data() + static_cast<size_t>(ids[i]) * dim_,
                    residual.data(),
                    listId);
            npuIndex.pq.compute_codes(residual.data(), expectedCode.data(), 1);
            EXPECT_EQ(
                    0,
                    memcmp(codes.data() + i * npuIndex.pq.code_size,
                           expectedCode.data(),
                           npuIndex.pq.code_size));
        }
    }

    // Round-trip: the copied CPU index must retain residual mode and agree
    // with NPU recall.
    faiss::IndexIVFPQ cpuCopy(
            new faiss::IndexFlatIP(dim_),
            dim_,
            nlist_,
            M_,
            nbits_,
            faiss::METRIC_INNER_PRODUCT);
    npuIndex.copyTo(&cpuCopy);
    EXPECT_TRUE(cpuCopy.by_residual);
    EXPECT_EQ(cpuCopy.ntotal, nb_);

    npuIndex.nprobe = nlist_;
    cpuCopy.nprobe = nlist_;
    std::vector<float> cpuDistances(static_cast<size_t>(nq_) * k_);
    std::vector<idx_t> cpuLabels(static_cast<size_t>(nq_) * k_);
    std::vector<float> npuDistances(static_cast<size_t>(nq_) * k_);
    std::vector<idx_t> npuLabels(static_cast<size_t>(nq_) * k_);
    cpuCopy.search(
            nq_, vectors.data(), k_, cpuDistances.data(), cpuLabels.data());
    npuIndex.search(
            nq_, vectors.data(), k_, npuDistances.data(), npuLabels.data());

    int matched = 0;
    for (size_t i = 0; i < cpuLabels.size(); ++i) {
        matched += cpuLabels[i] == npuLabels[i];
    }
    EXPECT_GE(matched, static_cast<int>(cpuLabels.size() / 2));
}

TEST_F(TestNpuIVFPQIntegration, TestDistributedCopyFromAndCopyToRoundTrip) {
    if (getNumDevices() < 2) {
        GTEST_SKIP() << "Need at least 2 NPU devices for this test";
    }

    auto* cpuIndex = getSharedCpuIndex();
    NpuIndexIVFPQConfig config;
    config.deviceList = {0, 1};
    config.useFloat16LookupTables = true;
    NpuIndexIVFPQ npuIndex(resources_.get(), cpuIndex, config);

    ASSERT_EQ(npuIndex.getDeviceList().size(), 2);
    EXPECT_EQ(npuIndex.getDeviceList()[0], 0);
    EXPECT_EQ(npuIndex.getDeviceList()[1], 1);
    EXPECT_EQ(npuIndex.ntotal, nb_);

    faiss::IndexIVFPQ cpuCopy(
            new faiss::IndexFlatL2(dim_), dim_, nlist_, M_, nbits_);
    cpuCopy.own_fields = true;
    npuIndex.copyTo(&cpuCopy);
    EXPECT_TRUE(cpuCopy.is_trained);
    EXPECT_EQ(cpuCopy.ntotal, nb_);

    for (idx_t listId = 0; listId < nlist_; ++listId) {
        EXPECT_EQ(
                npuIndex.getListLength(listId),
                cpuIndex->get_list_size(listId));
        EXPECT_EQ(
                cpuCopy.get_list_size(listId), cpuIndex->get_list_size(listId));

        const size_t listSize = cpuIndex->get_list_size(listId);
        if (listSize == 0) {
            continue;
        }
        const idx_t* expectedIds = cpuIndex->invlists->get_ids(listId);
        const idx_t* actualIds = cpuCopy.invlists->get_ids(listId);
        EXPECT_TRUE(std::equal(expectedIds, expectedIds + listSize, actualIds));
        cpuIndex->invlists->release_ids(listId, expectedIds);
        cpuCopy.invlists->release_ids(listId, actualIds);
    }
}

TEST_F(TestNpuIVFPQIntegration, TestDistributedAddAndSearch) {
    if (getNumDevices() < 2) {
        GTEST_SKIP() << "Need at least 2 NPU devices for this test";
    }

    auto trainedCpuIndex = trainCpuIndex(nb_, true);
    std::vector<float> vectors(static_cast<size_t>(nb_) * dim_);
    for (size_t i = 0; i < vectors.size(); ++i) {
        vectors[i] = static_cast<float>(i % 997) / 997.0f;
    }
    std::vector<idx_t> ids(static_cast<size_t>(nb_));
    std::iota(ids.begin(), ids.end(), 2000);

    NpuIndexIVFPQConfig config;
    config.deviceList = {0, 1};
    config.useFloat16LookupTables = true;
    NpuIndexIVFPQ npuIndex(resources_.get(), trainedCpuIndex.get(), config);
    npuIndex.add_with_ids(nb_, vectors.data(), ids.data());
    ASSERT_EQ(npuIndex.ntotal, nb_);

    faiss::IndexIVFPQ cpuCopy(
            new faiss::IndexFlatL2(dim_), dim_, nlist_, M_, nbits_);
    cpuCopy.own_fields = true;
    npuIndex.copyTo(&cpuCopy);
    ASSERT_EQ(cpuCopy.ntotal, nb_);

    std::vector<idx_t> copiedIds;
    copiedIds.reserve(static_cast<size_t>(nb_));
    for (idx_t listId = 0; listId < nlist_; ++listId) {
        const size_t listSize = cpuCopy.invlists->list_size(listId);
        if (listSize == 0) {
            continue;
        }
        const idx_t* listIds = cpuCopy.invlists->get_ids(listId);
        copiedIds.insert(copiedIds.end(), listIds, listIds + listSize);
        cpuCopy.invlists->release_ids(listId, listIds);
    }
    std::sort(copiedIds.begin(), copiedIds.end());
    EXPECT_EQ(copiedIds, ids);

    std::vector<float> distances(static_cast<size_t>(nq_) * k_);
    std::vector<idx_t> labels(static_cast<size_t>(nq_) * k_);
    npuIndex.nprobe = std::min<idx_t>(4, nlist_);
    npuIndex.search(nq_, vectors.data(), k_, distances.data(), labels.data());
    for (size_t i = 0; i < labels.size(); ++i) {
        EXPECT_TRUE(std::isfinite(distances[i]));
        EXPECT_NE(labels[i], -1);
        EXPECT_TRUE(std::binary_search(ids.begin(), ids.end(), labels[i]));
    }
}

TEST_F(TestNpuIVFPQIntegration, RebuildsHostMapsAcrossReplicatedAndSharded) {
    FAISS_NPU_SKIP_IF_FEWER_DEVICES(2);

    auto* cpuIndex = getSharedCpuIndex();
    auto replicatedConfig = twoDeviceConfig();
    replicatedConfig.replicateData = true;
    replicatedConfig.useFloat16LookupTables = true;
    replicatedConfig.usePrecomputedTables = true;
    replicatedConfig.allowCpuCoarseQuantizer = true;

    // Start from an empty object so copyFrom's verbose replicated path is
    // exercised before the host map is rebuilt from device-resident labels.
    auto replicated = makeIndex<InspectableNpuIndexIVFPQ>(replicatedConfig);
    replicated.verbose = true;
    ASSERT_NO_THROW(replicated.copyFrom(cpuIndex));
    ASSERT_FALSE(replicated.hostIdMapValid_);
    ASSERT_EQ(replicated.idToListMap_.size(), 0U);

    replicated.ensureHostIdMap_();
    ASSERT_TRUE(replicated.hostIdMapValid_);
    ASSERT_EQ(replicated.idToListMap_.size(), static_cast<size_t>(nb_));
    EXPECT_NO_THROW(replicated.ensureHostIdMap_());
    EXPECT_EQ(replicated.idToListMap_.size(), static_cast<size_t>(nb_));
    for (idx_t listId = 0; listId < nlist_; ++listId) {
        for (idx_t id : replicated.getListIndices(listId)) {
            EXPECT_TRUE(replicated.hasHostMapping(id, listId, 0));
        }
    }

    // copyTo must read one complete replica and preserve the precomputed CPU
    // representation while replacing the destination's owned quantizer.
    faiss::IndexIVFPQ cpuCopy(
            new faiss::IndexFlatL2(dim_), dim_, nlist_, M_, nbits_);
    cpuCopy.own_fields = true;
    ASSERT_NO_THROW(replicated.copyTo(&cpuCopy));
    EXPECT_TRUE(cpuCopy.is_trained);
    EXPECT_EQ(cpuCopy.ntotal, nb_);
    idx_t copiedTotal = 0;
    idx_t replicatedTotal = 0;
    for (idx_t listId = 0; listId < nlist_; ++listId) {
        copiedTotal += cpuCopy.get_list_size(listId);
        replicatedTotal += replicated.getListLength(listId);
    }
    EXPECT_EQ(copiedTotal, replicatedTotal);

    // The sharded path rebuilds the same map from only the devices that own
    // each non-empty list and skips zero-count device/list pairs.
    NpuIndexIVFPQConfig shardedConfig = replicatedConfig;
    shardedConfig.replicateData = false;
    shardedConfig.usePrecomputedTables = false;
    InspectableNpuIndexIVFPQ sharded(resources_.get(), cpuIndex, shardedConfig);
    ASSERT_FALSE(sharded.hostIdMapValid_);
    EXPECT_NO_THROW(sharded.reserveMemory(static_cast<size_t>(nb_) + 3));
    // The reclaimed byte count is unsigned; the per-list checks below prove
    // that reclaiming the reservation preserved every shard's contents.
    EXPECT_NO_THROW(sharded.reclaimMemory());
    EXPECT_EQ(sharded.ntotal, nb_);
    sharded.ensureHostIdMap_();
    ASSERT_TRUE(sharded.hostIdMapValid_);
    ASSERT_EQ(sharded.idToListMap_.size(), static_cast<size_t>(nb_));
    for (idx_t listId = 0; listId < nlist_; ++listId) {
        const auto ids = sharded.getListIndices(listId);
        const size_t codeBytes = ids.size() * sharded.getCodeSize();
        EXPECT_EQ(sharded.getListVectorData(listId, false).size(), codeBytes);
        EXPECT_GE(sharded.getListVectorData(listId, true).size(), codeBytes);
        for (idx_t id : ids) {
            bool mapped = false;
            for (int device : sharded.getDeviceList()) {
                mapped = mapped || sharded.hasHostMapping(id, listId, device);
            }
            EXPECT_TRUE(mapped);
        }
    }
}

TEST_F(TestNpuIVFPQIntegration,
       DistributedPreassignedSearchFiltersShardProbes) {
    FAISS_NPU_SKIP_IF_FEWER_DEVICES(2);

    auto* cpuIndex = getSharedCpuIndex();
    std::vector<idx_t> expectedIds;
    const idx_t populatedList =
            copyFirstListIds(cpuIndex->invlists, expectedIds);
    ASSERT_GE(populatedList, 0);

    const std::vector<float> query(static_cast<size_t>(dim_), 0.0f);
    const std::vector<idx_t> assign = {-1, nlist_ + 1, populatedList};
    const std::vector<float> centroidDistances(assign.size(), 0.0f);
    faiss::SearchParametersIVF params;
    params.nprobe = static_cast<int>(assign.size());

    auto shardedConfig = twoDeviceConfig();
    shardedConfig.useFloat16LookupTables = true;
    NpuIndexIVFPQ sharded(resources_.get(), cpuIndex, shardedConfig);
    std::vector<float> shardedDistances(k_);
    std::vector<idx_t> shardedLabels(k_, -99);

    // Invalid and empty probes are filtered per shard; at least one shard still
    // returns an id from the selected non-empty list.
    sharded.search_preassigned(
            1,
            query.data(),
            k_,
            assign.data(),
            centroidDistances.data(),
            shardedDistances.data(),
            shardedLabels.data(),
            false,
            &params);
    bool sawExpectedId = false;
    for (size_t i = 0; i < shardedLabels.size(); ++i) {
        if (std::find(
                    expectedIds.begin(), expectedIds.end(), shardedLabels[i]) !=
            expectedIds.end()) {
            sawExpectedId = true;
            EXPECT_TRUE(std::isfinite(shardedDistances[i]));
        } else {
            EXPECT_EQ(shardedLabels[i], -1);
        }
    }
    EXPECT_TRUE(sawExpectedId);

    NpuIndexIVFPQConfig replicatedConfig = shardedConfig;
    replicatedConfig.replicateData = true;
    NpuIndexIVFPQ replicated(resources_.get(), cpuIndex, replicatedConfig);
    const std::vector<idx_t> validAssign = {populatedList};
    const std::vector<float> validDistances = {0.0f};
    std::vector<float> replicatedDistances(k_);
    std::vector<idx_t> replicatedLabels(k_, -99);

    // With one query, the second replica receives count == 0 and is skipped;
    // the first replica still performs the complete preassigned search.
    replicated.search_preassigned(
            1,
            query.data(),
            k_,
            validAssign.data(),
            validDistances.data(),
            replicatedDistances.data(),
            replicatedLabels.data(),
            false,
            nullptr);
    const auto found = std::find(
            expectedIds.begin(), expectedIds.end(), replicatedLabels[0]);
    EXPECT_NE(found, expectedIds.end());
    EXPECT_TRUE(std::isfinite(replicatedDistances[0]));
}

TEST_F(TestNpuIVFPQIntegration, DistributedNpuTrainingAndAddUsesBothDevices) {
    FAISS_NPU_SKIP_IF_FEWER_DEVICES(2);

    auto config = twoDeviceConfig();
    config.useNpuTrain = true;
    config.maintainHostIdMap = true;
    config.cp.niter = 1;
    config.cp.max_points_per_centroid = nb_;
    auto index = makeIndex(config);

    std::vector<float> training(static_cast<size_t>(nb_) * dim_);
    fillRatio(training, 1, 257);
    index.train(nb_, training.data());
    ASSERT_EQ(index.getDeviceList(), std::vector<int>({0, 1}));

    const idx_t addCount = 8;
    std::vector<idx_t> ids(static_cast<size_t>(addCount));
    std::iota(ids.begin(), ids.end(), 7000);
    index.add_with_ids(addCount, training.data(), ids.data());
    EXPECT_EQ(index.ntotal, addCount);
    expectListTotal(index, addCount);

    const std::vector<idx_t> oddIds = {8000, 8001, 8002};
    index.add_with_ids(3, training.data(), oddIds.data());
    EXPECT_EQ(index.ntotal, addCount + 3);
    expectListTotal(index, addCount + 3);

    // A single-vector add leaves the peer shard with an empty assignment;
    // that empty worker must be skipped while the primary still commits the
    // vector normally.
    const std::vector<idx_t> singleId = {9000};
    ASSERT_NO_THROW(index.add_with_ids(1, training.data(), singleId.data()));
    EXPECT_EQ(index.ntotal, addCount + 4);
    expectListTotal(index, addCount + 4);
}

TEST_F(TestNpuIVFPQIntegration, ReplicatedInnerProductSearchUsesBothDevices) {
    FAISS_NPU_SKIP_IF_FEWER_DEVICES(2);

    constexpr idx_t count = 512;
    faiss::IndexFlatIP quantizer(dim_);
    faiss::IndexIVFPQ cpuIndex(
            &quantizer, dim_, nlist_, M_, nbits_, METRIC_INNER_PRODUCT);
    cpuIndex.by_residual = false;
    cpuIndex.cp.niter = 1;
    cpuIndex.cp.spherical = true;
    cpuIndex.pq.cp = cpuIndex.cp;

    std::vector<float> vectors(static_cast<size_t>(count) * dim_);
    fillRatio(vectors, 13, 257);
    cpuIndex.train(count, vectors.data());
    cpuIndex.add(count, vectors.data());

    auto config = twoDeviceConfig();
    config.replicateData = true;
    config.useFloat16LookupTables = true;
    config.usePrecomputedTables = true;
    NpuIndexIVFPQ index(resources_.get(), &cpuIndex, config);
    ASSERT_EQ(index.getDeviceList(), std::vector<int>({0, 1}));
    ASSERT_EQ(index.ntotal, count);

    std::vector<float> queries(
            vectors.begin(), vectors.begin() + static_cast<size_t>(2) * dim_);
    std::vector<float> distances(2);
    std::vector<idx_t> labels(2);
    index.nprobe = nlist_;
    EXPECT_NO_THROW(index.search(
            2, queries.data(), 1, distances.data(), labels.data()));
    expectLabelsInRange(labels, distances, count);

    // An odd query count exercises the remainder query partition: device 0
    // handles two queries while device 1 handles one.
    std::vector<float> oddDistances(3);
    std::vector<idx_t> oddLabels(3);
    EXPECT_NO_THROW(index.search(
            3, vectors.data(), 1, oddDistances.data(), oddLabels.data()));
    expectLabelsInRange(oddLabels, oddDistances, count);

    std::vector<idx_t> assign(2);
    std::vector<float> centroidDistances(2);
    index.nprobe = 1;
    quantizer.search(
            2, queries.data(), 1, centroidDistances.data(), assign.data());
    std::vector<float> preassignedDistances(2);
    std::vector<idx_t> preassignedLabels(2);
    EXPECT_NO_THROW(index.search_preassigned(
            2,
            queries.data(),
            1,
            assign.data(),
            centroidDistances.data(),
            preassignedDistances.data(),
            preassignedLabels.data(),
            false));
    expectLabelsInRange(preassignedLabels, preassignedDistances, count);
}

TEST_F(TestNpuIVFPQIntegration, SearchesInnerProductAcrossShards) {
    FAISS_NPU_SKIP_IF_FEWER_DEVICES(2);

    constexpr idx_t count = 512;
    faiss::IndexFlatIP quantizer(dim_);
    faiss::IndexIVFPQ cpuIndex(
            &quantizer, dim_, nlist_, M_, nbits_, METRIC_INNER_PRODUCT);
    cpuIndex.by_residual = false;
    cpuIndex.cp.niter = 1;
    cpuIndex.cp.spherical = true;
    cpuIndex.cp.seed = 4321;
    cpuIndex.pq.cp = cpuIndex.cp;

    std::vector<float> vectors(static_cast<size_t>(count) * dim_);
    fillRatio(vectors, 23, 257);
    cpuIndex.train(count, vectors.data());
    cpuIndex.add(count, vectors.data());

    auto config = twoDeviceConfig();
    config.allowCpuCoarseQuantizer = true;
    config.useFloat16LookupTables = true;
    NpuIndexIVFPQ index(resources_.get(), &cpuIndex, config);
    ASSERT_EQ(index.getDeviceList(), std::vector<int>({0, 1}));
    ASSERT_EQ(index.ntotal, count);

    constexpr idx_t queryCount = 3;
    constexpr int searchK = 3;
    index.nprobe = nlist_;
    std::vector<float> dists(static_cast<size_t>(queryCount) * searchK);
    std::vector<idx_t> labels(static_cast<size_t>(queryCount) * searchK, -1);
    ASSERT_NO_THROW(index.search(
            queryCount, vectors.data(), searchK, dists.data(), labels.data()));
    expectLabelsInRange(labels, dists, count);
}

// Two-device sharded NpuIndexIVFPQ::search above the 100-query threshold that
// selects the parallel result merge: zero queries probing every list with
// k = 2, then random queries with the default probe count and k = k_.
TEST_F(TestNpuIVFPQIntegration, ShardedSearchUsesParallelMergeForLargeBatch) {
    FAISS_NPU_SKIP_IF_FEWER_DEVICES(2);

    auto* cpuIndex = getSharedCpuIndex();
    auto config = twoDeviceConfig();
    config.useFloat16LookupTables = true;
    NpuIndexIVFPQ index(resources_.get(), cpuIndex, config);
    const auto defaultNprobe = index.nprobe;
    index.nprobe = nlist_;

    constexpr idx_t queryCount = 101;
    const std::vector<float> queries(
            static_cast<size_t>(queryCount) * dim_, 0.0f);

    std::vector<float> distances(static_cast<size_t>(queryCount) * 2);
    std::vector<idx_t> labels(static_cast<size_t>(queryCount) * 2, -1);
    ASSERT_NO_THROW(index.search(
            queryCount, queries.data(), 2, distances.data(), labels.data()));
    expectLabelsInRange(labels, distances, cpuIndex->ntotal);

    // A larger batch of random queries at the default probe count keeps the
    // parallel merge running on a different result shape. Short lists may
    // leave empty slots here, so only the distances are checked.
    index.nprobe = defaultNprobe;
    constexpr idx_t randomQueryCount = 105;
    std::vector<float> randomQueries(
            static_cast<size_t>(randomQueryCount) * dim_);
    fillRand(randomQueries);
    std::vector<float> randomDistances(
            static_cast<size_t>(randomQueryCount) * k_);
    std::vector<idx_t> randomLabels(static_cast<size_t>(randomQueryCount) * k_);
    ASSERT_NO_THROW(index.search(
            randomQueryCount,
            randomQueries.data(),
            k_,
            randomDistances.data(),
            randomLabels.data()));
    expectAllFinite(randomDistances);
}

TEST_F(TestNpuIVFPQIntegration, TestTrain) {
    std::vector<float> trainVectors(nb_ * dim_);
    for (idx_t i = 0; i < nb_ * dim_; i++) {
        trainVectors[i] = static_cast<float>(rand()) / RAND_MAX;
    }
    NpuIndexIVFPQ index(
            resources_.get(), dim_, nlist_, M_, nbits_, faiss::METRIC_L2);
    EXPECT_FALSE(index.is_trained);
    // A reservation made before training must be applied after the device
    // implementation is created, without changing the training contract.
    index.reserveMemory(nb_);
    index.train(nb_, trainVectors.data());
    EXPECT_TRUE(index.is_trained);
}

TEST_F(TestNpuIVFPQIntegration, TrainsInnerProductOnCpuAndAddsIds) {
    NpuIndexIVFPQConfig config;
    config.allowCpuCoarseQuantizer = true;
    config.maintainHostIdMap = true;
    config.usePrecomputedTables = true;
    config.cp.niter = 1;

    auto index =
            makeIndex<InspectableNpuIndexIVFPQ>(config, METRIC_INNER_PRODUCT);

    constexpr idx_t trainCount = 512;
    std::vector<float> training(static_cast<size_t>(trainCount) * dim_);
    fillRatio(training, 17, 257);
    ASSERT_NO_THROW(index.train(trainCount, training.data()));
    ASSERT_TRUE(index.getPrecomputedCodes());

    constexpr idx_t addCount = 4;
    const std::vector<idx_t> ids = {5000, 5001, 5002, 5003};
    ASSERT_NO_THROW(index.add_with_ids(addCount, training.data(), ids.data()));
    EXPECT_EQ(index.ntotal, addCount);
    EXPECT_TRUE(index.hostIdMapValid_);
    EXPECT_EQ(index.idToListMap_.size(), static_cast<size_t>(addCount));

    expectListTotal(index, addCount);
}

TEST_F(TestNpuIVFPQIntegration, SearchesL2WithMultipleCoarseBlocks) {
    constexpr int testDim = 64;
    constexpr idx_t testNlist = 192;
    constexpr int testM = 2;
    constexpr int testBits = 8;
    constexpr idx_t count = 512;

    auto quantizer = std::make_unique<faiss::IndexFlatL2>(testDim);
    faiss::IndexIVFPQ cpuIndex(
            quantizer.get(), testDim, testNlist, testM, testBits, METRIC_L2);
    cpuIndex.by_residual = false;
    cpuIndex.cp.niter = 1;
    cpuIndex.pq.cp = cpuIndex.cp;

    std::vector<float> vectors(static_cast<size_t>(count) * testDim);
    fillRatio(vectors, 19, 257);
    cpuIndex.train(count, vectors.data());
    cpuIndex.add(count, vectors.data());
    quantizer.release();

    NpuIndexIVFPQConfig config;
    config.allowCpuCoarseQuantizer = true;
    config.useFloat16LookupTables = true;
    NpuIndexIVFPQ index(resources_.get(), &cpuIndex, config);
    index.nprobe = 64;

    constexpr idx_t queryCount = 2;
    constexpr int searchK = 4;
    std::vector<float> dists(static_cast<size_t>(queryCount) * searchK);
    std::vector<idx_t> labels(static_cast<size_t>(queryCount) * searchK, -1);
    index.search(
            queryCount, vectors.data(), searchK, dists.data(), labels.data());
    expectLabelsInRange(labels, dists, count);
}

TEST_F(TestNpuIVFPQIntegration, TestAdd) {
    auto* cpuIndex = getSharedCpuIndex();
    NpuIndexIVFPQConfig config;
    config.useFloat16LookupTables = true;
    NpuIndexIVFPQ index(resources_.get(), cpuIndex, config);
    EXPECT_TRUE(index.is_trained);
    EXPECT_EQ(index.ntotal, nb_);

    idx_t totalFromLists = 0;
    for (idx_t i = 0; i < nlist_; i++) {
        totalFromLists += index.getListLength(i);
        EXPECT_EQ(
                index.getListVectorData(i).size(), index.getListLength(i) * M_);
        EXPECT_EQ(index.getListIndices(i).size(), index.getListLength(i));
    }
    EXPECT_EQ(totalFromLists, nb_);
}

TEST_F(TestNpuIVFPQIntegration, TestRebuildsHostIdMapLazily) {
    auto* cpuIndex = getSharedCpuIndex();
    NpuIndexIVFPQConfig config;
    config.useFloat16LookupTables = true;
    // The default copy path intentionally omits host maps; the delete/update
    // path can rebuild them from device-resident labels when first needed.
    InspectableNpuIndexIVFPQ index(resources_.get(), cpuIndex, config);
    EXPECT_FALSE(index.hostIdMapValid_);
    EXPECT_EQ(index.idToListMap_.size(), 0U);

    index.ensureHostIdMap_();
    EXPECT_TRUE(index.hostIdMapValid_);
    EXPECT_EQ(index.idToListMap_.size(), static_cast<size_t>(nb_));
    for (idx_t listId = 0; listId < nlist_; ++listId) {
        for (idx_t id : index.getListIndices(listId)) {
            EXPECT_TRUE(index.hasHostMapping(id, listId, 0));
        }
    }

    // A valid map is stable and should take the fast early-return path.
    EXPECT_NO_THROW(index.ensureHostIdMap_());
    EXPECT_EQ(index.idToListMap_.size(), static_cast<size_t>(nb_));
}

TEST_F(TestNpuIVFPQIntegration, TestAddGeneratesIdsAndMaintainsHostMap) {
    auto* cpuIndex = getSharedCpuIndex();
    NpuIndexIVFPQConfig config;
    config.copyFromBuildHostIdMap = true;
    config.maintainHostIdMap = true;
    config.useFloat16LookupTables = true;
    // Coarse assignment is not the subject of this test. Keep it on the CPU
    // so the ID-generation and host-map assertions do not require the
    // optional faiss_topk_flat_cpu operator in the runtime image.
    config.allowCpuCoarseQuantizer = true;
    InspectableNpuIndexIVFPQ index(resources_.get(), cpuIndex, config);
    ASSERT_TRUE(index.hostIdMapValid_);
    ASSERT_EQ(index.idToListMap_.size(), static_cast<size_t>(nb_));

    std::vector<float> vectors(static_cast<size_t>(2) * dim_, 0.0f);
    index.add(2, vectors.data());

    EXPECT_EQ(index.ntotal, nb_ + 2);
    EXPECT_TRUE(index.hostIdMapValid_);
    EXPECT_EQ(index.idToListMap_.size(), static_cast<size_t>(nb_ + 2));
    bool foundFirst = false;
    bool foundSecond = false;
    for (idx_t listId = 0; listId < nlist_; ++listId) {
        foundFirst = foundFirst || index.hasHostMapping(nb_, listId, 0);
        foundSecond = foundSecond || index.hasHostMapping(nb_ + 1, listId, 0);
    }
    EXPECT_TRUE(foundFirst);
    EXPECT_TRUE(foundSecond);

    // Training an already-trained index is a documented no-op.
    EXPECT_NO_THROW(index.train(0, nullptr));
}

TEST_F(TestNpuIVFPQIntegration, TestSearchVariants) {
    auto* cpuIndex = getSharedCpuIndex();
    NpuIndexIVFPQConfig config;
    config.useFloat16LookupTables = true;
    NpuIndexIVFPQ index(resources_.get(), cpuIndex, config);

    std::vector<float> queries(nq_ * dim_);
    for (idx_t i = 0; i < nq_ * dim_; i++) {
        queries[i] = static_cast<float>(rand()) / RAND_MAX;
    }
    std::vector<float> distances(nq_ * k_);
    std::vector<idx_t> labels(nq_ * k_);
    auto checkFinite = [&]() {
        for (idx_t i = 0; i < nq_; i++) {
            for (int j = 0; j < k_; j++) {
                EXPECT_TRUE(std::isfinite(distances[i * k_ + j]));
                EXPECT_NE(labels[i * k_ + j], -1);
                if (j > 0) {
                    EXPECT_LE(distances[i * k_ + j - 1], distances[i * k_ + j]);
                }
            }
        }
    };

    // 1) default search (CPU fallback path)
    index.search(nq_, queries.data(), k_, distances.data(), labels.data());
    checkFinite();

    // 2) search with explicit nprobe parameters
    faiss::SearchParametersIVF params;
    params.nprobe = 4;
    index.search(
            nq_, queries.data(), k_, distances.data(), labels.data(), &params);
    checkFinite();

    // Unrelated search parameters leave the index-level nprobe unchanged.
    faiss::SearchParameters generic;
    index.search(
            nq_, queries.data(), k_, distances.data(), labels.data(), &generic);
    checkFinite();

    // Exercise the smallest and largest valid probe counts. These follow
    // different list-selection paths than the default nprobe value.
    params.nprobe = 1;
    index.search(
            nq_, queries.data(), k_, distances.data(), labels.data(), &params);
    checkFinite();
    params.nprobe = static_cast<int>(nlist_);
    index.search(
            1, queries.data(), k_, distances.data(), labels.data(), &params);
    for (int j = 0; j < k_; ++j) {
        EXPECT_TRUE(std::isfinite(distances[j]));
    }

    // Empty query batches are no-ops; k must be positive.
    EXPECT_NO_THROW(index.search(0, nullptr, k_, nullptr, nullptr));
    EXPECT_FAISS_THROW(index.search(0, nullptr, 0, nullptr, nullptr));
    EXPECT_FAISS_THROW(index.search(1, queries.data(), 0, nullptr, nullptr));
    EXPECT_FAISS_THROW(index.search_preassigned(
            0, nullptr, 0, nullptr, nullptr, nullptr, nullptr, false));
    EXPECT_FAISS_THROW(index.search_preassigned(
            1, nullptr, 0, nullptr, nullptr, nullptr, nullptr, false));

    // 3) search_preassigned
    int nprobe = 4;
    std::vector<idx_t> assign(nq_ * nprobe);
    std::vector<float> centroidDis(nq_ * nprobe);
    cpuIndex->quantizer->search(
            nq_, queries.data(), nprobe, centroidDis.data(), assign.data());
    params.nprobe = nprobe;
    index.search_preassigned(
            nq_,
            queries.data(),
            k_,
            assign.data(),
            centroidDis.data(),
            distances.data(),
            labels.data(),
            false,
            &params);
    checkFinite();

    std::vector<idx_t> emptyAssignment = assign;
    emptyAssignment[0] = -1;
    ASSERT_NO_THROW(index.search_preassigned(
            1,
            queries.data(),
            k_,
            emptyAssignment.data(),
            centroidDis.data(),
            distances.data(),
            labels.data(),
            false));
    EXPECT_EQ(labels[0], -1);
    EXPECT_EQ(distances[0], std::numeric_limits<float>::max());

    params.nprobe = 0;
    EXPECT_FAISS_THROW(index.search(
            1, queries.data(), k_, distances.data(), labels.data(), &params));
    params.nprobe = static_cast<int>(nlist_) + 1;
    EXPECT_FAISS_THROW(index.search(
            1, queries.data(), k_, distances.data(), labels.data(), &params));
}

TEST_F(TestNpuIVFPQIntegration, TestSetPrecomputedCodes) {
    auto* cpuIndex = getSharedCpuIndex();
    NpuIndexIVFPQConfig config;
    config.usePrecomputedTables = true;
    config.useFloat16LookupTables = true;
    NpuIndexIVFPQ index(resources_.get(), cpuIndex, config);
    EXPECT_TRUE(index.getPrecomputedCodes());
    index.setPrecomputedCodes(false);
    EXPECT_FALSE(index.getPrecomputedCodes());
    index.setPrecomputedCodes(true);
    EXPECT_TRUE(index.getPrecomputedCodes());
}

TEST_F(TestNpuIVFPQIntegration, CopyFromConfigurationMatrixPreservesLifecycle) {
    auto* cpuIndex = getSharedCpuIndex();
    const std::vector<float> value(static_cast<size_t>(dim_), 0.25f);
    const idx_t id = 15001;

    struct Case {
        bool float16;
        bool precomputed;
        bool buildMap;
        bool maintainMap;
    };
    const std::vector<Case> cases = {
            {false, false, false, false},
            {true, false, false, true},
            {false, true, true, false},
            {true, true, true, true}};

    for (const Case& testCase : cases) {
        NpuIndexIVFPQConfig config;
        config.allowCpuCoarseQuantizer = true;
        config.useFloat16LookupTables = testCase.float16;
        config.usePrecomputedTables = testCase.precomputed;
        config.copyFromBuildHostIdMap = testCase.buildMap;
        config.maintainHostIdMap = testCase.maintainMap;

        InspectableNpuIndexIVFPQ index(resources_.get(), cpuIndex, config);
        ASSERT_TRUE(index.is_trained);
        EXPECT_EQ(index.getPrecomputedCodes(), testCase.precomputed);
        EXPECT_EQ(index.ntotal, nb_);
        if (testCase.buildMap) {
            EXPECT_TRUE(index.hostIdMapValid_);
            EXPECT_EQ(index.idToListMap_.size(), static_cast<size_t>(nb_));
        }

        ASSERT_NO_THROW(index.add_with_ids(1, value.data(), &id));
        EXPECT_EQ(index.ntotal, nb_ + 1);
        expectListTotal(index, nb_ + 1);

        ASSERT_NO_THROW(index.reset());
        EXPECT_EQ(index.ntotal, 0);
        for (idx_t listId = 0; listId < nlist_; ++listId) {
            EXPECT_EQ(index.getListLength(listId), 0);
        }
    }
}

TEST_F(TestNpuIVFPQIntegration, TestCopyToWithPrecomputedCodes) {
    auto* cpuIndex = getSharedCpuIndex();
    NpuIndexIVFPQConfig config;
    config.usePrecomputedTables = true;
    config.useFloat16LookupTables = true;
    NpuIndexIVFPQ npuIndex(resources_.get(), cpuIndex, config);

    faiss::IndexIVFPQ cpuCopy(
            new faiss::IndexFlatL2(dim_), dim_, nlist_, M_, nbits_);
    EXPECT_NO_THROW(npuIndex.copyTo(&cpuCopy));
    EXPECT_TRUE(cpuCopy.is_trained);
    EXPECT_EQ(cpuCopy.ntotal, nb_);
    // The copied index uses non-residual encoding, so the CPU helper keeps the
    // table disabled even though the NPU copy exercised the enable path.
    EXPECT_EQ(cpuCopy.precomputed_table.size(), 0U);
}

TEST_F(TestNpuIVFPQIntegration, TestReset) {
    auto* cpuIndex = getSharedCpuIndex();
    NpuIndexIVFPQConfig config;
    config.useFloat16LookupTables = true;
    NpuIndexIVFPQ index(resources_.get(), cpuIndex, config);
    EXPECT_EQ(index.ntotal, nb_);
    index.reset();
    EXPECT_EQ(index.ntotal, 0);
    for (idx_t i = 0; i < nlist_; i++) {
        EXPECT_EQ(index.getListLength(i), 0);
    }
}

TEST_F(TestNpuIVFPQIntegration,
       TestSearchOnEmptiedIndexReturnsNeutralDistances) {
    auto* cpuIndex = getSharedCpuIndex();
    NpuIndexIVFPQConfig config;
    config.useFloat16LookupTables = true;
    NpuIndexIVFPQ index(resources_.get(), cpuIndex, config);
    index.reset();
    ASSERT_EQ(index.ntotal, 0);
    ASSERT_TRUE(index.is_trained);

    std::vector<float> queries((size_t)nq_ * dim_, 0.0f);
    std::vector<float> distances((size_t)nq_ * k_, 0.0f);
    std::vector<idx_t> labels((size_t)nq_ * k_, 0);
    ASSERT_NO_THROW(index.search(
            nq_, queries.data(), k_, distances.data(), labels.data()));
    for (size_t i = 0; i < labels.size(); ++i) {
        EXPECT_EQ(labels[i], -1);
        EXPECT_EQ(distances[i], std::numeric_limits<float>::max());
    }
}

TEST_F(TestNpuIVFPQIntegration, TestUpdateQuantizer) {
    auto* cpuIndex = getSharedCpuIndex();
    NpuIndexIVFPQConfig config;
    config.useFloat16LookupTables = true;
    NpuIndexIVFPQ index(resources_.get(), cpuIndex, config);
    EXPECT_NO_THROW(index.updateQuantizer());
}

TEST_F(TestNpuIVFPQIntegration, TestCloneRoundTrip) {
    auto* cpuIndex = getSharedCpuIndex();

    // CPU -> NPU
    NpuClonerOptions options;
    options.useFloat16 = true;
    std::unique_ptr<faiss::Index> npuClone(
            index_cpu_to_npu(resources_.get(), 0, cpuIndex, &options));
    EXPECT_TRUE(isNpuIndex(npuClone.get()));
    auto* npuIdx = dynamic_cast<NpuIndexIVFPQ*>(npuClone.get());
    ASSERT_NE(npuIdx, nullptr);
    EXPECT_EQ(npuIdx->ntotal, nb_);

    // NPU -> CPU
    std::unique_ptr<faiss::Index> cpuClone(index_npu_to_cpu(npuIdx));
    auto* cpuCloneIdx = dynamic_cast<faiss::IndexIVFPQ*>(cpuClone.get());
    ASSERT_NE(cpuCloneIdx, nullptr);
    EXPECT_EQ(cpuCloneIdx->ntotal, nb_);
    EXPECT_EQ(cpuCloneIdx->pq.M, M_);
    EXPECT_EQ(cpuCloneIdx->pq.nbits, nbits_);
}

// ============================================================
// Extended integration tests
// ============================================================

class TestNpuIVFPQExtended : public ::testing::Test {
   protected:
    void SetUp() override {
        FAISS_NPU_SKIP_IF_NO_DEVICE();
        ensureGlobalResources();
        resources_ = std::make_shared<StandardNpuResources>();
        setCurrentDevice(0);
        dim_ = 128;
        nlist_ = 1024;
        M_ = 2;
        nbits_ = 8;
        nb_ = 5000;
        nq_ = 4;
        k_ = 10;
        nprobe_ = 32;
    }

    void TearDown() override {
        if (resources_) {
            aclrtStream stream =
                    resources_->getResources().get()->getDefaultStream(0);
            aclrtSynchronizeStream(stream);
        }
    }

    /// The delegate the impl-layer classes take.
    NpuResources* res() const {
        return resources_->getResources().get();
    }

    std::shared_ptr<StandardNpuResources> resources_;
    int dim_;
    idx_t nlist_;
    int M_;
    int nbits_;
    idx_t nb_;
    idx_t nq_;
    int k_;
    int nprobe_;
};

/// Verify CPU→NPU copy pipeline: train CPU, copy to NPU, search on both,
/// and ensure result consistency.
TEST_F(TestNpuIVFPQExtended, TestCpuToNpuPipeline) {
    setTestSeed(12345);
    std::vector<float> trainVectors = randVecs((size_t)nb_, (size_t)dim_);
    std::vector<float> queries = randVecs((size_t)nq_, (size_t)dim_);

    // CPU train + add
    auto quantizer = std::make_unique<faiss::IndexFlatIP>(dim_);
    auto cpuIndex = std::make_unique<faiss::IndexIVFPQ>(
            quantizer.get(),
            dim_,
            nlist_,
            M_,
            nbits_,
            faiss::METRIC_INNER_PRODUCT);
    cpuIndex->cp.niter = 1;
    cpuIndex->pq.cp.niter = 1;
    cpuIndex->by_residual = false;
    cpuIndex->train(nb_, trainVectors.data());
    cpuIndex->add(nb_, trainVectors.data());
    cpuIndex->own_fields = true;
    quantizer.release();

    // CPU search
    cpuIndex->nprobe = nprobe_;
    std::vector<float> cpuDists((size_t)nq_ * (size_t)k_);
    std::vector<idx_t> cpuLabels((size_t)nq_ * (size_t)k_);
    cpuIndex->search(
            nq_, queries.data(), k_, cpuDists.data(), cpuLabels.data());

    // Copy to NPU and search
    NpuIndexIVFPQConfig config;
    config.useFloat16LookupTables = true;
    NpuIndexIVFPQ npuIndex(resources_.get(), cpuIndex.get(), config);
    ASSERT_EQ(npuIndex.ntotal, nb_);

    npuIndex.nprobe = nprobe_;
    std::vector<float> npuDists((size_t)nq_ * (size_t)k_);
    std::vector<idx_t> npuLabels((size_t)nq_ * (size_t)k_);
    faiss::SearchParametersIVF params;
    params.nprobe = nprobe_;
    npuIndex.search(
            nq_,
            queries.data(),
            k_,
            npuDists.data(),
            npuLabels.data(),
            &params);

    // Compare results
    int matchTotal = 0;
    for (idx_t i = 0; i < nq_; i++) {
        for (int j = 0; j < k_; j++) {
            if (cpuLabels[i * k_ + j] == npuLabels[i * k_ + j]) {
                matchTotal++;
            }
        }
    }
    EXPECT_GE(matchTotal, nq_ * k_ * 0.5);
}

/// End-to-end precision: train NPU with useNpuTrain=true, add, search,
/// and compare list sizes/codes/ids, L1 assignment, and search results
/// against the CPU reference. Subsumes the former TestNpuTrainVsCpu and
/// TestAddConsistency tests.
TEST_F(TestNpuIVFPQExtended, TestEndToEndPrecision) {
    setTestSeed(12345);
    std::vector<float> trainVectors = randVecs((size_t)nb_, (size_t)dim_);
    std::vector<float> queries = randVecs((size_t)nq_, (size_t)dim_);
    faiss::fvec_renorm_L2(dim_, nb_, trainVectors.data());
    faiss::fvec_renorm_L2(dim_, nq_, queries.data());
    std::vector<idx_t> ids(nb_);
    std::iota(ids.begin(), ids.end(), 0);

    // CPU reference
    auto cpuQuantizer = std::make_unique<faiss::IndexFlatL2>(dim_);
    auto cpuIndex = std::make_unique<faiss::IndexIVFPQ>(
            cpuQuantizer.get(),
            dim_,
            nlist_,
            M_,
            nbits_,
            faiss::METRIC_INNER_PRODUCT);
    cpuIndex->cp.spherical = true;
    cpuIndex->cp.niter = 1;
    cpuIndex->cp.seed = 1234;
    cpuIndex->cp.nredo = 1;
    cpuIndex->pq.cp = cpuIndex->cp;
    cpuIndex->pq.cp.spherical = false;
    cpuIndex->by_residual = false;
    cpuIndex->train(nb_, trainVectors.data());
    cpuIndex->add_with_ids(nb_, trainVectors.data(), ids.data());
    cpuIndex->nprobe = nprobe_;
    std::vector<float> cpuDists((size_t)nq_ * (size_t)k_);
    std::vector<idx_t> cpuLabels((size_t)nq_ * (size_t)k_);
    cpuIndex->search(
            nq_, queries.data(), k_, cpuDists.data(), cpuLabels.data());

    // NPU
    setTestSeed(12345);
    NpuIndexIVFPQConfig config;
    config.useFloat16LookupTables = true;
    config.useNpuTrain = true;
    config.maintainHostIdMap = true;
    config.cp = cpuIndex->cp;
    config.cp.max_points_per_centroid = nb_;
    NpuIndexIVFPQ npuIndex(
            resources_.get(),
            dim_,
            nlist_,
            M_,
            nbits_,
            faiss::METRIC_INNER_PRODUCT,
            false,
            config);
    npuIndex.pq.cp = cpuIndex->pq.cp;
    npuIndex.train(nb_, trainVectors.data());
    ASSERT_TRUE(npuIndex.is_trained);

    npuIndex.add_with_ids(nb_, trainVectors.data(), ids.data());
    ASSERT_EQ(npuIndex.ntotal, nb_);
    ASSERT_TRUE(npuIndex.hostIdMapValid_);
    ASSERT_EQ(npuIndex.idToListMap_.size(), static_cast<size_t>(nb_));
    npuIndex.nprobe = nprobe_;
    std::vector<float> npuDists((size_t)nq_ * (size_t)k_);
    std::vector<idx_t> npuLabels((size_t)nq_ * (size_t)k_);
    faiss::SearchParametersIVF params;
    params.nprobe = nprobe_;
    npuIndex.search(
            nq_,
            queries.data(),
            k_,
            npuDists.data(),
            npuLabels.data(),
            &params);

    // Compare list contents (sizes, PQ codes, and ids)
    size_t codeSize = cpuIndex->pq.code_size;
    int listSizeMatch = 0;
    int listCodesMatch = 0;
    int listIdsMatch = 0;
    int nonEmptyLists = 0;
    for (idx_t l = 0; l < nlist_; l++) {
        size_t cpuSize = cpuIndex->invlists->list_size(l);
        auto npuCodesL = npuIndex.getListVectorData(l, false);
        auto npuIdsL = npuIndex.getListIndices(l);
        size_t npuSize = npuIdsL.size();
        for (idx_t id : npuIdsL) {
            const auto listIt = npuIndex.idToListMap_.find(id);
            const auto deviceIt = npuIndex.idToDeviceMap_.find(id);
            EXPECT_TRUE(
                    listIt != npuIndex.idToListMap_.end() &&
                    listIt->second == l &&
                    deviceIt != npuIndex.idToDeviceMap_.end() &&
                    deviceIt->second == 0);
        }
        if (cpuSize == npuSize) {
            listSizeMatch++;
        }
        if (cpuSize > 0) {
            nonEmptyLists++;
            if (cpuSize == npuSize) {
                const uint8_t* cpuCodesL = cpuIndex->invlists->get_codes(l);
                const idx_t* cpuIdsL = cpuIndex->invlists->get_ids(l);
                if (memcmp(cpuCodesL, npuCodesL.data(), cpuSize * codeSize) ==
                    0) {
                    listCodesMatch++;
                }
                if (memcmp(cpuIdsL, npuIdsL.data(), cpuSize * sizeof(idx_t)) ==
                    0) {
                    listIdsMatch++;
                }
            }
        }
    }

    // L1 assignment match rate
    std::vector<idx_t> npuAssign(nb_, -1);
    for (idx_t l = 0; l < nlist_; l++) {
        auto npuIdsL = npuIndex.getListIndices(l);
        for (idx_t id : npuIdsL) {
            if (id >= 0 && id < nb_) {
                npuAssign[id] = l;
            }
        }
    }
    std::vector<idx_t> cpuAssign(nb_);
    cpuIndex->quantizer->assign(nb_, trainVectors.data(), cpuAssign.data());
    int l1Match = 0;
    for (idx_t i = 0; i < nb_; i++) {
        if (cpuAssign[i] == npuAssign[i]) {
            l1Match++;
        }
    }

    // Search top-k label set overlap
    int overlapTotal = 0;
    for (idx_t i = 0; i < nq_; i++) {
        for (int j = 0; j < k_; j++) {
            const idx_t cpuLabel = cpuLabels[i * k_ + j];
            if (cpuLabel < 0) {
                continue;
            }
            for (int p = 0; p < k_; p++) {
                if (cpuLabel == npuLabels[i * k_ + p]) {
                    overlapTotal++;
                    break;
                }
            }
        }
    }
    double overlap = 100.0 * overlapTotal / (nq_ * k_);

    // Assertions with loose thresholds
    EXPECT_EQ(npuIndex.ntotal, (idx_t)nb_);
    EXPECT_EQ(npuIndex.ntotal, cpuIndex->ntotal);
    EXPECT_GE((double)listSizeMatch / nlist_, 0.8);
    EXPECT_GE((double)listCodesMatch / nonEmptyLists, 0.8);
    EXPECT_GE((double)listIdsMatch / nonEmptyLists, 0.8);
    EXPECT_GE((double)l1Match / nb_, 0.7);
    EXPECT_GE(overlap, 50.0);
}

TEST_F(TestNpuIVFPQ, IVFPQConstructorAndMemoryLifecycleBoundaries) {
    auto resources = res();

    // Valid instance: test memory lifecycle and internal buffers
    auto ivfpq = makeIvfpqForTest(resources, dim_, nlist_, M_, nbits_);

    // vecsPerList < 1: returns early
    EXPECT_NO_THROW(ivfpq.reserveMemory(1));

    // vecsPerList >= 1: exercises reserving loop across lists
    EXPECT_NO_THROW(ivfpq.reserveMemory(nlist_ * 4));
    EXPECT_GT(ivfpq.reclaimMemory(), 0U);

    EXPECT_NO_THROW(ivfpq.reset());
    EXPECT_EQ(ivfpq.reclaimMemory(), 0U);
}

TEST_F(TestNpuIVFPQ, BulkCopyFollowedByIncrementalAddSlabCoalescing) {
    constexpr int codeSize = 2;
    auto ivfpq = makeIvfpqForTest(res(), dim_, nlist_, codeSize, nbits_);

    faiss::ArrayInvertedLists source(nlist_, codeSize);
    std::vector<float> pqCentroids(
            static_cast<size_t>(codeSize) * (1 << nbits_) * (dim_ / codeSize));
    ivfpq.setPQCentroids(pqCentroids.data());

    // 1. Initial bulk copy into list 0
    const std::vector<idx_t> initialIds = {42};
    const std::vector<uint8_t> initialCodes = {11, 22};
    source.add_entries(
            0, initialIds.size(), initialIds.data(), initialCodes.data());
    ASSERT_NO_THROW(ivfpq.addPQCodesBulk({0}, &source));
    EXPECT_EQ(ivfpq.getListLength(0), 1);
    EXPECT_EQ(ivfpq.getListIndices(0), initialIds);

    // 2. Incremental add to list 0.
    // oldIds is in labelSlab from addPQCodesBulk, so oldIdsInSlab is true and
    // oldListSize > 0. This triggers the device-to-device copy of previous IDs
    // into the newly grown list vector.
    const std::vector<idx_t> extraIds = {101, 102};
    const std::vector<uint8_t> extraCodes = {33, 44, 55, 66};
    ASSERT_NO_THROW(ivfpq.addPQCodes(
            0, extraIds.size(), extraCodes.data(), extraIds.data()));
    ivfpq.finalizeAdd({0});

    EXPECT_EQ(ivfpq.getListLength(0), 3);
    const std::vector<idx_t> expectedIds = {42, 101, 102};
    EXPECT_EQ(ivfpq.getListIndices(0), expectedIds);

    const std::vector<uint8_t> expectedCodes = {11, 22, 33, 44, 55, 66};
    EXPECT_EQ(ivfpq.getListVectorData(0, false), expectedCodes);

    // 3. Reclaim memory on populated index
    EXPECT_NO_THROW(ivfpq.reclaimMemory());
}

// NpuIndexIVFPQ::search with SearchParametersIVF: check query-batch
// decomposition and different probe counts using a fresh index for each case.
TEST_F(TestNpuIVFPQIntegration, MultiBatchQueryAndProbeCounts) {
    // Preserve the 64 + 8 + 2 + 1 query decomposition.
    checkQueryBatches(75, {8});
    checkQueryBatches(4, {32, 48});
}

TEST_F(TestNpuIVFPQIntegration, PreassignedSearchWithResidualL2ToIPConversion) {
    // Train an IndexIVFPQ with METRIC_INNER_PRODUCT and by_residual = true
    faiss::IndexFlatL2 quantizer(dim_);
    faiss::IndexIVFPQ cpuIndex(
            &quantizer, dim_, nlist_, M_, nbits_, METRIC_INNER_PRODUCT);
    cpuIndex.by_residual = true;
    cpuIndex.cp.niter = 1;
    cpuIndex.pq.cp = cpuIndex.cp;

    std::vector<float> trainVecs(nb_ * dim_);
    fillRand(trainVecs);
    cpuIndex.train(nb_, trainVecs.data());
    cpuIndex.add(nb_, trainVecs.data());

    NpuIndexIVFPQConfig config;
    config.useFloat16LookupTables = true;
    NpuIndexIVFPQ index(resources_.get(), &cpuIndex, config);

    const idx_t n = 4;
    const int nprobe = 8;
    std::vector<float> queries(n * dim_);
    fillRand(queries);

    std::vector<idx_t> assign(n * nprobe);
    std::vector<float> centroid_dis(n * nprobe);
    quantizer.search(
            n, queries.data(), nprobe, centroid_dis.data(), assign.data());

    std::vector<float> distances(n * k_);
    std::vector<idx_t> labels(n * k_);

    // The false argument is store_pairs, not a coarse-metric flag. The L2 to
    // inner-product conversion of the supplied coarse distances is chosen by
    // the index itself, because the metric is inner product while the CPU
    // coarse quantizer is IndexFlatL2.
    index.nprobe = nprobe;
    index.search_preassigned(
            n,
            queries.data(),
            k_,
            assign.data(),
            centroid_dis.data(),
            distances.data(),
            labels.data(),
            false,
            nullptr);

    expectAllFinite(distances);
}

// NpuIndexIVFPQ::train entry points: clock-seeded sampling of a >1000-point
// training set, and a reservation requested before training that must be
// applied to the device implementation train() creates.
TEST_F(TestNpuIVFPQIntegration, TrainSamplingWithNegativeSeedAndReservation) {
    NpuIndexIVFPQConfig config;
    config.useFloat16LookupTables = true;

    auto sampled = makeIndex(config);
    constexpr idx_t sampleCount = 2000;
    std::vector<float> trainData(static_cast<size_t>(sampleCount) * dim_);
    fillRand(trainData);
    sampled.cp.niter = 1;
    // A negative seed triggers high_resolution_clock in sampleTrainData, and
    // 64 * 20 = 1280 points (> 1000) triggers its omp parallel branch.
    sampled.cp.seed = -1;
    sampled.cp.max_points_per_centroid = 20;
    sampled.train(sampleCount, trainData.data());
    EXPECT_TRUE(sampled.is_trained);

    auto reserved = makeIndex(config);
    reserved.reserveMemory(10000);
    constexpr idx_t addCount = 512;
    reserved.cp.niter = 1;
    reserved.train(addCount, trainData.data());
    reserved.add(addCount, trainData.data());
    EXPECT_EQ(reserved.ntotal, addCount);
}

TEST_F(TestNpuIVFPQIntegration,
       NpuTrainWithResidualAndInnerProductSingleDevice) {
    checkResidualNpuTraining(false);
}

TEST_F(TestNpuIVFPQIntegration, NpuTrainWithResidualMultiDeviceDistributed) {
    FAISS_NPU_SKIP_IF_FEWER_DEVICES(2);
    checkResidualNpuTraining(true);
}

TEST_F(TestNpuIVFPQ, ListUploadAllocationFailuresAllowResetAndReuse) {
    test::AllocationFailureResources resources(resources_->getResources());
    faiss::ArrayInvertedLists lists(nlist_, M_);
    const std::vector<idx_t> touched = {0, 1, nlist_ - 1};
    std::vector<uint8_t> codes(521 * M_);
    for (size_t i = 0; i < codes.size(); ++i) {
        codes[i] = static_cast<uint8_t>(i % 251);
    }
    std::vector<idx_t> ids(521);
    std::iota(ids.begin(), ids.end(), 10000);
    lists.add_entries(0, 35, ids.data(), codes.data());
    lists.add_entries(nlist_ - 1, ids.size(), ids.data(), codes.data());

    for (bool bulk : {false, true}) {
        SCOPED_TRACE(bulk);
        auto attempt = [&](size_t failAt, bool& failed) {
            auto index = makeIvfpqForTest(&resources, dim_, nlist_, M_, nbits_);
            index.blockSize_ = 256;
            auto upload = [&]() {
                if (bulk) {
                    index.addPQCodesBulk(touched, &lists);
                } else {
                    for (idx_t list : touched) {
                        const size_t listSize = lists.list_size(list);
                        index.addPQCodes(
                                list, listSize, codes.data(), ids.data());
                    }
                }
                index.finalizeAdd(touched);
            };
            resources.runWithFailure(failAt, failed, upload);
            // A failed multi-list upload may be partial. Reset must release
            // both owned blocks and views into a partially built slab.
            if (failed) {
                index.reset();
                ASSERT_EQ(index.getSize(), 0);
                ASSERT_NO_THROW(upload());
            }
            EXPECT_EQ(index.getSize(), 556);
            for (idx_t list : touched) {
                const size_t count = lists.list_size(list);
                EXPECT_EQ(index.getListLength(list), count);
                EXPECT_EQ(
                        index.getListIndices(list),
                        std::vector<idx_t>(ids.begin(), ids.begin() + count));
                EXPECT_EQ(
                        index.getListVectorData(list, false),
                        std::vector<uint8_t>(
                                codes.begin(), codes.begin() + count * M_));
            }
        };
        test::sweepAllocationFailures(resources, 64, attempt);
    }
}

TEST_F(TestNpuIVFPQ, CentroidUploadAllocationFailuresAllowRetry) {
    test::AllocationFailureResources resources(resources_->getResources());
    const std::vector<float> coarse(nlist_ * dim_, 0.5f);
    const std::vector<float> pq(256 * dim_, 0.25f);
    const auto stream = resources.getDefaultStreamCurrentDevice();
    for (bool halfLookup : {false, true}) {
        SCOPED_TRACE(halfLookup);
        auto attempt = [&](size_t failAt, bool& failed) {
            auto index = makeIvfpqForTest(
                    &resources, dim_, nlist_, M_, nbits_, halfLookup);
            auto upload = [&]() {
                index.setIVFCentroids(coarse.data(), nlist_);
                index.setPQCentroids(pq.data());
            };
            resources.runWithFailure(failAt, failed, upload);
            ASSERT_NO_THROW(upload());
            auto devicePQ = index.getPQCentroids();
            std::vector<float> actual(pq.size());
            copyDeviceToHost(actual, devicePQ.data());
            ACL_VERIFY(aclrtSynchronizeStream(stream));
            EXPECT_EQ(actual, pq);
            EXPECT_EQ(index.getSize(), 0);
        };
        test::sweepAllocationFailures(resources, 32, attempt);
    }
}

TEST_F(TestNpuIVFPQ, FusedAddAllocationFailuresAllowRetry) {
    test::AllocationFailureResources resources(resources_->getResources());
    std::vector<float> coarse(nlist_ * dim_);
    for (idx_t list = 0; list < nlist_; ++list) {
        std::fill_n(
                coarse.data() + list * dim_, dim_, static_cast<float>(list));
    }
    std::vector<float> pq(256 * dim_);
    for (int m = 0; m < M_; ++m) {
        for (int code = 0; code < 256; ++code) {
            std::fill_n(
                    pq.data() + (m * 256 + code) * (dim_ / M_),
                    dim_ / M_,
                    static_cast<float>(code) / 4.0f);
        }
    }
    constexpr idx_t count = 3;
    const std::vector<float> x(count * dim_, 0.25f);
    const std::vector<idx_t> assign(count, 0);
    for (bool residual : {false, true}) {
        SCOPED_TRACE(residual);
        auto attempt = [&](size_t failAt, bool& failed) {
            auto index = makeIvfpqForTest(
                    &resources,
                    dim_,
                    nlist_,
                    M_,
                    nbits_,
                    true,
                    residual ? METRIC_INNER_PRODUCT : METRIC_L2,
                    residual);
            index.setIVFCentroids(coarse.data(), nlist_);
            index.setPQCentroids(pq.data());
            std::vector<int64_t> assigned;
            std::vector<uint8_t> encoded(count * M_, 255);
            auto encode = [&]() {
                if (residual) {
                    ASSERT_TRUE(index.encodeResidualsOnDevice(
                            count, x.data(), assign.data(), encoded.data()));
                } else {
                    index.assignCentroidOnDevice(count, x.data(), assigned);
                }
            };
            resources.runWithFailure(failAt, failed, encode);
            ASSERT_NO_THROW(encode());
            if (residual) {
                EXPECT_EQ(encoded, std::vector<uint8_t>(count * M_, 1));
            } else {
                EXPECT_EQ(assigned, std::vector<int64_t>(count, 0));
            }
            index.releaseAddWorkspace();
            ASSERT_NO_THROW(encode());
            if (residual) {
                EXPECT_EQ(encoded, std::vector<uint8_t>(count * M_, 1));
            } else {
                EXPECT_EQ(assigned, std::vector<int64_t>(count, 0));
            }
        };
        test::sweepAllocationFailures(resources, 32, attempt);
    }
}

TEST_F(TestNpuIVFPQIntegration, AddUploadFailurePropagatesAndResetRecovers) {
    auto resources = std::make_shared<test::AllocationFailureResources>(
            resources_->getResources());
    NpuResourcesProviderFromInstance provider(resources);
    auto* cpu = getSharedCpuIndex();
    constexpr idx_t count = 3;
    std::vector<float> vectors(count * dim_);
    cpu->quantizer->reconstruct_n(0, count, vectors.data());
    const std::vector<idx_t> ids = {10001, 10002, 10003};
    std::vector<idx_t> assignments(count);
    cpu->quantizer->assign(count, vectors.data(), assignments.data());
    std::vector<uint8_t> codes(count * M_);
    cpu->pq.compute_codes(vectors.data(), codes.data(), count);

    for (bool maintainMap : {false, true}) {
        SCOPED_TRACE(maintainMap);
        NpuIndexIVFPQConfig config;
        config.allowCpuCoarseQuantizer = true;
        config.maintainHostIdMap = maintainMap;
        auto attempt = [&](size_t failAt, bool& failed) {
            InspectableNpuIndexIVFPQ index(&provider, cpu, config);
            index.reset();
            resources->runWithFailure(failAt, failed, [&]() {
                index.add_with_ids(count, vectors.data(), ids.data());
            });
            if (failed) {
                // Upload runs in a future even for a single device. Its
                // failure must reach the caller before committing ntotal.
                EXPECT_EQ(index.ntotal, 0);
                index.reset();
                EXPECT_EQ(index.idToListMap_.size(), 0);
                ASSERT_NO_THROW(
                        index.add_with_ids(count, vectors.data(), ids.data()));
            }
            ASSERT_EQ(index.ntotal, count);
            EXPECT_EQ(index.hostIdMapValid_, maintainMap);
            index.ensureHostIdMap_();
            EXPECT_TRUE(index.hostIdMapValid_);
            EXPECT_EQ(index.idToListMap_.size(), count);
            for (idx_t list = 0; list < nlist_; ++list) {
                std::vector<idx_t> expectedIds;
                std::vector<uint8_t> expectedCodes;
                for (idx_t i = 0; i < count; ++i) {
                    if (assignments[i] == list) {
                        expectedIds.push_back(ids[i]);
                        expectedCodes.insert(
                                expectedCodes.end(),
                                codes.begin() + i * M_,
                                codes.begin() + (i + 1) * M_);
                        EXPECT_TRUE(index.hasHostMapping(ids[i], list, 0));
                    }
                }
                EXPECT_EQ(index.getListIndices(list), expectedIds);
                EXPECT_EQ(index.getListVectorData(list), expectedCodes);
            }
        };
        test::sweepAllocationFailures(*resources, 64, attempt);
    }
}

TEST_F(TestNpuIVFPQ, KMeansAllocationFailuresReleaseTemporaryBuffers) {
    test::AllocationFailureResources resources(resources_->getResources());
    constexpr int n = 64;
    constexpr int dim = 8;
    std::vector<float> x(n * dim);
    for (int i = 0; i < n; ++i) {
        std::fill_n(x.data() + i * dim, dim, (i + 1) / 128.0f);
    }
    bool completed = false;
    for (size_t failAt = 0; failAt < 32; ++failAt) {
        SCOPED_TRACE(failAt);
        bool failed = false;
        std::vector<float> out;
        resources.runWithFailure(failAt, failed, [&]() {
            trainKMeans(
                    &resources, n, x.data(), dim, n, out, 1, 1, 1234, false);
        });
        EXPECT_EQ(resources.outstandingAllocations(), 0);
        if (!failed) {
            ASSERT_EQ(out.size(), x.size());
            std::vector<float> firstCoordinates;
            for (int i = 0; i < n; ++i) {
                const float value = out[i * dim];
                firstCoordinates.push_back(value);
                for (int j = 1; j < dim; ++j) {
                    EXPECT_FLOAT_EQ(out[i * dim + j], value);
                }
            }
            std::sort(firstCoordinates.begin(), firstCoordinates.end());
            for (int i = 0; i < n; ++i) {
                EXPECT_NEAR(firstCoordinates[i], (i + 1) / 128.0f, 1e-5f);
            }
            EXPECT_GT(failAt, 0);
            completed = true;
            break;
        }
    }
    ASSERT_TRUE(completed) << "allocation sweep did not reach success";
}

// Two-device NpuIndexIVFPQ train/add_with_ids/copyTo lifecycle in the
// replicated and the sharded layout. Only a replicated index holds every
// vector on one device, so the search and the copy-back are replica-only.

TEST_F(TestNpuIVFPQ, TrainsWithRepeatedNpuVectors) {
    NpuIndexIVFPQConfig config;
    config.useNpuTrain = true;

    auto index = makeIndex(config);

    // Every training vector is identical, so the degenerate NPU k-means still
    // has to publish a full PQ codebook, nlist coarse centroids, and at least
    // one coarse centroid holding the repeated value.
    std::vector<float> data(static_cast<size_t>(500) * dim_, 1.0f);
    index.train(500, data.data());
    ASSERT_TRUE(index.is_trained);
    EXPECT_EQ(
            index.pq.centroids.size(),
            static_cast<size_t>(M_) * (1U << nbits_) * (dim_ / M_));
    ASSERT_EQ(index.quantizer->ntotal, nlist_);
    std::vector<float> centroids(static_cast<size_t>(nlist_) * dim_);
    index.quantizer->reconstruct_n(0, nlist_, centroids.data());
    expectAllFinite(centroids);
    bool sawRepeatedCentroid = false;
    for (idx_t list = 0; list < nlist_ && !sawRepeatedCentroid; ++list) {
        const float* centroid =
                centroids.data() + static_cast<size_t>(list) * dim_;
        sawRepeatedCentroid =
                std::all_of(centroid, centroid + dim_, [](float value) {
                    return std::abs(value - 1.0f) < 1e-3f;
                });
    }
    EXPECT_TRUE(sawRepeatedCentroid);
}

static void checkNpuTrainAddSearch(
        NpuIndexIVFPQ& index,
        idx_t numVecs,
        const std::vector<float>& trainVecs,
        const std::vector<float>& query,
        const idx_t* ids = nullptr);

// NpuIndexIVFPQ::train/add/search with useNpuTrain: the multi-block coarse
// layout and the residual inner-product layout share the same entry points,
// so each keeps its own list count, vector count and input pattern.
TEST_F(TestNpuIVFPQ, NpuTrainCoarseSearchAcrossBlocksAndResidualInnerProduct) {
    constexpr idx_t nq = 5;
    NpuIndexIVFPQConfig config;
    config.useNpuTrain = true;

    // nlist = 192 = 3 * 64 forces blockNum = 3 > 1.
    auto multiBlock = makeIndex(config, METRIC_L2, false, 192);
    std::vector<float> trainVecs(static_cast<size_t>(1000) * dim_);
    fillRatio(trainVecs, 7, 101);
    std::vector<float> query(static_cast<size_t>(nq) * dim_);
    fillRatio(query, 11, 101, 3);
    checkNpuTrainAddSearch(multiBlock, 1000, trainVecs, query);

    auto residual = makeIndex(config, METRIC_INNER_PRODUCT, true);
    trainVecs.resize(static_cast<size_t>(500) * dim_);
    fillRatio(trainVecs, 13, 89);
    fillRatio(query, 17, 89, 5);
    checkNpuTrainAddSearch(residual, 500, trainVecs, query);
}

TEST_F(TestNpuIVFPQ, MultiDeviceDistributedNpuTrain) {
    FAISS_NPU_SKIP_IF_FEWER_DEVICES(2);
    int numVecs = 500;

    auto config = twoDeviceConfig();
    config.useNpuTrain = true;

    auto index = makeIndex(config);
    std::vector<float> trainVecs(static_cast<size_t>(numVecs) * dim_);
    fillRatio(trainVecs, 1, 100);

    std::vector<idx_t> ids(numVecs);
    std::iota(ids.begin(), ids.end(), 0);

    int nq = 5;
    std::vector<float> query(static_cast<size_t>(nq) * dim_);
    fillRatio(query, 1, 100, 5);
    checkNpuTrainAddSearch(index, numVecs, trainVecs, query, ids.data());
}

TEST_F(TestNpuIVFPQIntegration, InspectableMultiDeviceHostIdMapRebuild) {
    FAISS_NPU_SKIP_IF_FEWER_DEVICES(2);

    auto* cpuIndex = getSharedCpuIndex();

    for (bool replicateData : {false, true}) {
        SCOPED_TRACE(replicateData);
        auto config = twoDeviceConfig();
        config.replicateData = replicateData;
        config.useFloat16LookupTables = true;
        InspectableNpuIndexIVFPQ index(resources_.get(), cpuIndex, config);
        index.ensureHostIdMap_();
        EXPECT_TRUE(index.hostIdMapValid_);
        EXPECT_EQ(
                index.idToListMap_.size(),
                static_cast<size_t>(cpuIndex->ntotal));
    }
}

// ============================================================
// High-yield operational pipeline tests for branch coverage
// ============================================================

void TestNpuIVFPQIntegration::checkQueryBatches(
        idx_t n,
        std::initializer_list<int> probes) {
    auto* cpuIndex = getSharedCpuIndex();
    NpuIndexIVFPQConfig config;
    config.useFloat16LookupTables = true;
    NpuIndexIVFPQ index(resources_.get(), cpuIndex, config);

    std::vector<float> queries(n * dim_);
    fillRand(queries);
    std::vector<float> dists(n * k_);
    std::vector<idx_t> labels(n * k_);

    for (int nprobe : probes) {
        SCOPED_TRACE(nprobe);
        faiss::SearchParametersIVF params;
        params.nprobe = nprobe;
        std::fill(
                dists.begin(),
                dists.end(),
                std::numeric_limits<float>::quiet_NaN());
        std::fill(labels.begin(), labels.end(), idx_t{-1});
        index.search(
                n, queries.data(), k_, dists.data(), labels.data(), &params);
        expectLabelsInRange(labels, dists, cpuIndex->ntotal);
    }
}

void TestNpuIVFPQIntegration::checkResidualNpuTraining(bool distributed) {
    auto config = distributed ? twoDeviceConfig() : NpuIndexIVFPQConfig();
    config.useNpuTrain = true;
    config.cp.niter = 2;
    config.cp.seed = 42;
    config.cp.spherical = true;
    if (!distributed) {
        config.useFloat16LookupTables = true;
        config.useMMCodeDistance = true;
    }

    auto index = makeIndex(config, METRIC_INNER_PRODUCT, true);

    const idx_t n = 300;
    std::vector<float> trainData = faiss::npu::randVecs(n, dim_);

    // Train with NPU kmeans, byResidual=true
    index.train(n, trainData.data());

    // Add vectors (exercises byResidual addL1_ and addL2_ on device)
    const idx_t nb = 60;
    std::vector<float> xb = faiss::npu::randVecs(nb, dim_);
    index.add(nb, xb.data());
    EXPECT_EQ(index.ntotal, nb);

    // Search
    const idx_t nq = distributed ? 4 : 5;
    const int k = 4;
    std::vector<float> xq = faiss::npu::randVecs(nq, dim_);
    std::vector<float> dist(nq * k);
    std::vector<idx_t> labels(nq * k);
    index.search(nq, xq.data(), k, dist.data(), labels.data());

    if (!distributed) {
        // Precomputed codes toggle
        index.setPrecomputedCodes(true);
        EXPECT_TRUE(index.getPrecomputedCodes());
        index.setPrecomputedCodes(false);
        EXPECT_FALSE(index.getPrecomputedCodes());
    }

    // Memory reclamation
    index.reclaimMemory();

    if (!distributed) {
        // List accessors agree with each other and cannot report more than
        // every added vector.
        const idx_t listLength = index.getListLength(0);
        EXPECT_LE(listLength, nb);
        EXPECT_EQ(
                static_cast<idx_t>(index.getListIndices(0).size()), listLength);
        EXPECT_EQ(
                index.getListVectorData(0, false).size(),
                static_cast<size_t>(listLength) * index.getCodeSize());
        EXPECT_NO_THROW(index.getListVectorData(0, true));

        // Direct IVFPQ methods on getNpuData()
        auto* ivfpq = index.getNpuData();
        std::vector<int64_t> assignments;
        ivfpq->assignCentroidOnDevice(10, xb.data(), assignments);
        EXPECT_EQ(assignments.size(), 10);

        std::vector<uint8_t> codes(10 * ivfpq->getPQCentroids().getSize(0));
        std::vector<idx_t> assignIdx(assignments.begin(), assignments.end());
        // dim_ / M_ is a multiple of 8, so the device encoder must accept this
        // shape; false means the custom op failed to load.
        EXPECT_TRUE(ivfpq->encodeResidualsOnDevice(
                10, xb.data(), assignIdx.data(), codes.data()));

        ivfpq->releaseAddWorkspace();
        ivfpq->releaseAddInputBuffers();
        ivfpq->reserveMemory(200);
        EXPECT_EQ(ivfpq->getSize(), nb);
    }
}

static void checkNpuTrainAddSearch(
        NpuIndexIVFPQ& index,
        idx_t numVecs,
        const std::vector<float>& trainVecs,
        const std::vector<float>& query,
        const idx_t* ids) {
    index.train(numVecs, trainVecs.data());
    if (ids) {
        index.add_with_ids(numVecs, trainVecs.data(), ids);
    } else {
        index.add(numVecs, trainVecs.data());
    }
    EXPECT_EQ(index.ntotal, numVecs);
    constexpr int k = 10;
    const idx_t nq = static_cast<idx_t>(query.size() / index.d);
    std::vector<float> distances(nq * k);
    std::vector<idx_t> labels(nq * k);
    index.nprobe = 8;
    index.search(nq, query.data(), k, distances.data(), labels.data());
    for (idx_t i = 0; i < nq; ++i) {
        EXPECT_GE(labels[i * k], 0);
    }
}

#ifdef FAISS_NPU_TEST_ACL_FAULTS
namespace {
struct IvfpqFaultInputs {
    static constexpr size_t slotBytes = 64 * 1024;
    NpuResources* resources;
    aclrtStream stream;
    IVFPQ index;
    DeviceVector<uint8_t> storage;

    explicit IvfpqFaultInputs(NpuResources* res)
            : resources(res),
              stream(res->getDefaultStreamCurrentDevice()),
              index(makeIvfpqForTest(res, 64, 64, 8, 8)),
              storage(res, makeDevAlloc(AllocType::Other, stream)) {
        // Each descriptor has a disjoint, aligned view. The largest view is
        // the 8 x 256 x 8 FP32 codebook, exactly one slot.
        storage.resize(32 * slotBytes, stream);
        ACL_VERIFY(
                aclrtMemset(storage.data(), storage.size(), 0, storage.size()));
        index.ensureAicpuStream_();
    }

    template <class T>
    T* at(size_t slot) {
        return reinterpret_cast<T*>(storage.data() + slot * slotBytes);
    }

    /// A fresh workspace per attempt, kept alive by the returned operation.
    std::function<void()> stageOp(int stage) {
        auto workspace = std::make_shared<DeviceVector<uint8_t>>(
                resources, makeDevAlloc(AllocType::Other, stream));
        return [this, stage, workspace]() { run(stage, *workspace); };
    }

    void run(int stage, DeviceVector<uint8_t>& workspace) {
        switch (stage) {
            case 0:
                index.runL1DistOp_(
                        1,
                        at<float>(0),
                        at<float>(1),
                        at<float>(2),
                        1,
                        at<float>(3),
                        at<float>(4),
                        at<uint16_t>(5));
                break;
            case 1:
                index.runL1TopkOp_(
                        1,
                        at<float>(3),
                        at<float>(4),
                        at<uint32_t>(6),
                        at<uint16_t>(5),
                        at<int64_t>(7),
                        1,
                        at<float>(8),
                        at<idx_t>(9));
                break;
            case 2:
                index.runL2DistOp_(
                        1, at<float>(0), at<float>(10), at<float>(11));
                break;
            case 3:
                index.runL3DistOp_(
                        1,
                        1,
                        512,
                        64,
                        at<float>(11),
                        at<uint8_t>(12),
                        at<int64_t>(13),
                        at<int64_t>(14),
                        at<float>(15),
                        16,
                        at<int32_t>(16),
                        at<uint64_t>(17),
                        at<int64_t>(18),
                        at<int32_t>(19),
                        at<float>(20),
                        at<uint64_t>(21),
                        at<float>(22),
                        at<uint16_t>(23),
                        workspace);
                break;
            case 4:
                index.runL3TopkOp_(
                        at<uint64_t>(21),
                        at<float>(22),
                        at<uint16_t>(23),
                        at<int64_t>(24),
                        1,
                        1,
                        at<float>(25),
                        at<uint64_t>(26),
                        workspace);
                break;
        }
    }
};
} // namespace

TEST_F(TestNpuIVFPQ, AclOperatorErrorsReleaseDescriptors) {
    auto delegate = initializeTestResources(*resources_);
    test::HostFaultResources resources(delegate);
    IvfpqFaultInputs inputs(&resources);
    for (int stage = 0; stage < 5; ++stage) {
        SCOPED_TRACE(stage);
        auto factory = [&]() { return inputs.stageOp(stage); };
        test::sweepAclFailures(test::operatorErrorKinds(), factory, true);
        for (size_t workspaceBytes : {size_t(0), size_t(256)}) {
            auto operation = factory();
            test::AclFaultScope fault(test::AclFault::None, 0, workspaceBytes);
            operation();
            auto result = fault.finish();
            EXPECT_FALSE(result.injected);
            EXPECT_EQ(result.tensorsLeft, 0);
            EXPECT_GT(result.executions, 0);
        }
    }
}

TEST_F(TestNpuIVFPQ, OperatorHostAllocationFailuresPropagate) {
    auto delegate = initializeTestResources(*resources_);
    test::HostFaultResources resources(delegate);
    IvfpqFaultInputs inputs(&resources);
    for (int stage = 0; stage < 5; ++stage) {
        SCOPED_TRACE(stage);
        auto factory = [&]() { return inputs.stageOp(stage); };
        // L1/L2 own descriptors with guards. L3's explicit cleanup covers
        // status returns; its raw descriptors are reclaimed by the fixture
        // after a C++ allocation exception and are not claimed leak-free.
        test::sweepAclFailures(
                {test::AclFault::HostAllocate}, factory, true, stage < 3);
    }
}
#endif

// ============================================================
// Main
// ============================================================

TEST_F(TestNpuIVFPQIntegration, NpuTrainEndToEndAcrossMetricsAndUnalignedDsub) {
    // End-to-end NpuIndexIVFPQ with useNpuTrain=true (L2)
    NpuIndexIVFPQConfig nCfg;
    nCfg.useNpuTrain = true;
    nCfg.deviceList = {0};
    NpuIndexIVFPQ npuIndexL2(
            resources_.get(), 64, 64, 8, 8, METRIC_L2, false, nCfg);
    std::vector<float> tData(1024 * 64);
    fillScaled(tData, 59, 0.01f);
    npuIndexL2.train(1024, tData.data());
    npuIndexL2.add(512, tData.data());
    EXPECT_EQ(npuIndexL2.ntotal, 512);

    // add() generates sequential ids. The query is an indexed vector, so the
    // best match must be a real id; a shorter probed list may leave trailing
    // slots empty, and every filled slot needs a finite distance.
    const auto expectSearchResults = [](const std::vector<idx_t>& labels,
                                        const std::vector<float>& distances,
                                        idx_t count,
                                        faiss::MetricType metric) {
        ASSERT_EQ(labels.size(), distances.size());
        ASSERT_FALSE(labels.empty());
        EXPECT_GE(labels.front(), 0);
        for (size_t i = 0; i < labels.size(); ++i) {
            EXPECT_GE(labels[i], -1);
            EXPECT_LT(labels[i], count);
            if (labels[i] == -1) {
                EXPECT_GE(
                        metric == METRIC_L2 ? distances[i] : -distances[i],
                        std::numeric_limits<float>::max());
            } else {
                EXPECT_TRUE(std::isfinite(distances[i]));
            }
            if (i > 0 && metric == METRIC_INNER_PRODUCT) {
                EXPECT_GE(distances[i - 1], distances[i]);
            }
        }
    };

    std::vector<float> sDist(5, std::numeric_limits<float>::quiet_NaN());
    std::vector<idx_t> sLabels(5, -2);
    npuIndexL2.search(1, tData.data(), 5, sDist.data(), sLabels.data());
    expectSearchResults(sLabels, sDist, 512, METRIC_L2);

    // End-to-end NpuIndexIVFPQ with useNpuTrain=true (IP)
    NpuIndexIVFPQ npuIndexIp(
            resources_.get(), 64, 64, 8, 8, METRIC_INNER_PRODUCT, false, nCfg);
    npuIndexIp.train(1024, tData.data());
    npuIndexIp.add(256, tData.data());
    EXPECT_EQ(npuIndexIp.ntotal, 256);
    std::fill(
            sDist.begin(),
            sDist.end(),
            std::numeric_limits<float>::quiet_NaN());
    std::fill(sLabels.begin(), sLabels.end(), idx_t{-2});
    npuIndexIp.search(1, tData.data(), 5, sDist.data(), sLabels.data());
    expectSearchResults(sLabels, sDist, 256, METRIC_INNER_PRODUCT);

    // Fallback path when dimPerSubQuantizer % 8 != 0 (d=32, M=8 -> d/M = 4)
    NpuIndexIVFPQ npuIndexFb(
            resources_.get(), 32, 64, 8, 8, METRIC_L2, false, nCfg);
    std::vector<float> tData32(1024 * 32);
    fillScaled(tData32, 41, 0.01f);
    npuIndexFb.train(1024, tData32.data());
    npuIndexFb.add(128, tData32.data());
    EXPECT_EQ(npuIndexFb.ntotal, 128);
    std::fill(
            sDist.begin(),
            sDist.end(),
            std::numeric_limits<float>::quiet_NaN());
    std::fill(sLabels.begin(), sLabels.end(), idx_t{-2});
    npuIndexFb.search(1, tData32.data(), 5, sDist.data(), sLabels.data());
    expectSearchResults(sLabels, sDist, 128, METRIC_L2);
}

TEST_F(TestNpuIVFPQIntegration, AdvancedIVFPQInternalAndBoundaryCoverage) {
    auto holder = initializeTestResources(*resources_);

    struct TestIVFPQWrapper : public NpuIndexIVFPQ {
        using NpuIndexIVF::verifyIVFSettings_;
        using NpuIndexIVFPQ::NpuIndexIVFPQ;
    };

    // Multi-block layout (nlist = 192) trained through NpuIndexIVFPQ::train
    {
        NpuIndexIVFPQConfig cfg;
        cfg.cp.niter = 1;
        auto multiBlockIndex = makeIndex(cfg, METRIC_L2, false, 192);
        std::vector<float> trainData(500 * dim_, 0.1f);
        multiBlockIndex.train(500, trainData.data());

        std::vector<float> addData(100 * dim_, 0.2f);
        multiBlockIndex.add(100, addData.data());

        std::vector<float> queries(2 * dim_, 0.2f);
        std::vector<float> dists(2 * 5);
        std::vector<idx_t> labels(2 * 5);
        EXPECT_NO_THROW(multiBlockIndex.search(
                2, queries.data(), 5, dists.data(), labels.data()));
    }

    // NpuIndexIVF and coarse quantizer boundary validations
    {
        auto* cpuIndex = getSharedCpuIndex();
        TestIVFPQWrapper trainedIvf(resources_.get(), cpuIndex);

        std::vector<float> dummyX(dim_, 1.0f);
        EXPECT_NO_THROW(trainedIvf.train(1, dummyX.data()));

        faiss::Index* origQuantizer = trainedIvf.quantizer;
        trainedIvf.quantizer = nullptr;
        EXPECT_FAISS_THROW(trainedIvf.verifyIVFSettings_());
        trainedIvf.quantizer = origQuantizer;
    }

    // Residual inner-product IVFPQ assigns on device from host centroids
    {
        auto ipIvfpq = makeIvfpqForTest(
                holder.get(),
                dim_,
                nlist_,
                M_,
                nbits_,
                true,
                METRIC_INNER_PRODUCT,
                true);
        std::vector<float> fakeCentroids(nlist_ * dim_, 0.5f);
        ipIvfpq.setIVFCentroids(fakeCentroids.data(), nlist_);

        std::vector<float> sampleVec(dim_, 1.0f);
        std::vector<int64_t> sampleAssign;
        EXPECT_NO_THROW(ipIvfpq.assignCentroidOnDevice(
                1, sampleVec.data(), sampleAssign));
    }
}

TEST_F(TestNpuIVFPQIntegration,
       DeviceAssignResidualEncodeAndPreassignedSearch) {
    auto* cpuIndex = getSharedCpuIndex();

    NpuIndexIVFPQConfig config;
    InspectableNpuIndexIVFPQ inspectable(resources_.get(), cpuIndex, config);
    auto impl = inspectable.index_;
    ASSERT_NE(impl, nullptr);

    // 2. assignCentroidOnDevice
    const int nq = 16;
    std::vector<float> queries(nq * dim_, 0.3f);
    std::vector<int64_t> assignments;
    EXPECT_NO_THROW(
            impl->assignCentroidOnDevice(nq, queries.data(), assignments));
    EXPECT_EQ(assignments.size(), nq);
    for (int i = 0; i < nq; ++i) {
        EXPECT_GE(assignments[i], 0);
        EXPECT_LT(assignments[i], nlist_);
    }

    // 3. encodeResidualsOnDevice (valid and invalid centroid)
    std::vector<uint8_t> encodedCodes(nq * M_);
    bool encodeOk = impl->encodeResidualsOnDevice(
            nq, queries.data(), assignments.data(), encodedCodes.data());
    if (dim_ / M_ % 8 == 0) {
        EXPECT_TRUE(encodeOk);
    }

    // Invalid centroid bounds throws
    std::vector<int64_t> badAssignments = assignments;
    badAssignments[0] = nlist_ + 10;
    EXPECT_FAISS_THROW(impl->encodeResidualsOnDevice(
            nq, queries.data(), badAssignments.data(), encodedCodes.data()));

    // 4. addPQCodesBulk with ArrayInvertedLists
    faiss::ArrayInvertedLists invlists(nlist_, M_);
    std::vector<uint8_t> bulkCodes(20 * M_, 3);
    std::vector<idx_t> bulkIds(20);
    std::iota(bulkIds.begin(), bulkIds.end(), 5000);
    invlists.add_entries(0, 20, bulkIds.data(), bulkCodes.data());
    std::vector<idx_t> listIds = {0, 1};
    EXPECT_NO_THROW(impl->addPQCodesBulk(listIds, &invlists));

    // 5. searchPreassigned
    aclrtStream stream = res()->getDefaultStream(0);
    const auto alloc = makeDevAlloc(AllocType::TemporaryMemoryBuffer, stream);
    DeviceVector<Half> queriesDev(res(), alloc);
    queriesDev.resize(nq * dim_, stream);
    std::vector<Half> queriesHalf(nq * dim_);
    floatToHalfArray(queriesHalf.data(), queries.data(), nq * dim_);
    copyHostToDevice(queriesDev.data(), queriesHalf);

    const int nprobe = 4;
    DeviceVector<float> coarseDistsDev(res(), alloc);
    coarseDistsDev.resize(nq * nprobe, stream);
    std::vector<float> coarseDistsHost(nq * nprobe, 1.0f);
    copyHostToDevice(coarseDistsDev.data(), coarseDistsHost);

    DeviceVector<idx_t> coarseAssignDev(res(), alloc);
    // A fresh resize fills every assignment with list 0.
    coarseAssignDev.resize(nq * nprobe, stream);

    std::vector<float> outDist(nq * k_);
    std::vector<idx_t> outIdx(nq * k_);

    // Both coarseDistancesAreL2 settings take the same buffers.
    auto preassigned = [&](bool coarseDistancesAreL2) {
        return impl->searchPreassigned(
                nq,
                queriesDev.data(),
                coarseDistsDev.data(),
                coarseAssignDev.data(),
                nprobe,
                k_,
                coarseDistancesAreL2,
                outDist.data(),
                outIdx.data());
    };
    EXPECT_NO_THROW(preassigned(false));
    EXPECT_NO_THROW(preassigned(true));
}

TEST_F(TestNpuIVFPQ, AdvancedIVFPQTrainSampleSearchAndOpResetBranches) {
    StandardNpuResources res;
    auto holder = initializeTestResources(res);

    // IVFPQ implementation methods & operator resets
    {
        auto ivfpqImpl =
                makeIvfpqForTest(holder.get(), dim_, nlist_, M_, nbits_);

        EXPECT_NO_THROW(getCoarseAssignOp(/*retryMissing=*/true));

        std::vector<float> x(dim_, 0.5f);
        std::vector<idx_t> ivfAssign = {0};
        std::vector<idx_t> ids = {100};

        std::vector<float> dummyPqCentroids(
                M_ * (1 << nbits_) * (dim_ / M_), 0.1f);
        ivfpqImpl.setPQCentroids(dummyPqCentroids.data());

        // addVectors with useResidual_ = true throws
        ivfpqImpl.useResidual_ = true;
        EXPECT_FAISS_THROW(ivfpqImpl.addVectors(
                1, x.data(), ivfAssign.data(), ids.data()));

        // addVectors with useResidual_ = false runs encodeVectors_ &
        // finalizeAdd
        ivfpqImpl.useResidual_ = false;
        EXPECT_NO_THROW(ivfpqImpl.addVectors(
                1, x.data(), ivfAssign.data(), ids.data()));
        ivfpqImpl.useResidual_ = true;
    }

    // Single-device non-residual inner product search
    {
        NpuIndexIVFPQ ipIndex(
                &res, dim_, nlist_, M_, nbits_, METRIC_INNER_PRODUCT);
        std::vector<float> trainData(256 * dim_, 0.1f);
        ipIndex.train(256, trainData.data());

        std::vector<float> addData(100 * dim_, 0.2f);
        ipIndex.add(100, addData.data());

        std::vector<float> queries(2 * dim_, 0.2f);
        std::vector<float> dists(2 * 5);
        std::vector<idx_t> labels(2 * 5);

        EXPECT_NO_THROW(ipIndex.search(
                2, queries.data(), 5, dists.data(), labels.data()));
    }
}

TEST_F(TestNpuIVFPQ, AdvancedIVFPQDistributedAndTrainGuards) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();
    StandardNpuResources res;
    auto holder = initializeTestResources(res);

    const int dim = 64;
    const int nlist = 64;
    const int M = 8;
    const int nbits = 8;

    // Sampling below declares a population of 100 vectors.
    std::vector<float> trainData(std::max(nlist, 100) * dim, 1.0f);
    std::vector<float> centroidsOut;

    EXPECT_FAISS_THROW(kmeans::trainDistributed(
            {holder.get(), nullptr},
            {0, 1},
            nlist,
            trainData.data(),
            dim,
            nlist,
            centroidsOut,
            1,
            1,
            100,
            false,
            METRIC_L2,
            false));

    float outDist = 0.0f;
    idx_t outLab = -1;

    NpuIndexIVFPQ idx(&res, dim, nlist, M, nbits, METRIC_L2);
    EXPECT_FAISS_THROW(idx.train(nlist - 1, trainData.data())); // n < nlist
    // Null training data is outside the upstream train entry's checked
    // contract.

    idx.is_trained = false;
    EXPECT_FAISS_THROW(idx.add(1, trainData.data())); // not trained
    idx.is_trained = true;
    EXPECT_FAISS_THROW(idx.add(-1, trainData.data())); // n < 0
    EXPECT_NO_THROW(idx.add(0, trainData.data()));     // n == 0 early return
    EXPECT_FAISS_THROW(idx.add(1, nullptr));           // x is null

    std::unordered_map<idx_t, size_t> devMap;
    std::vector<idx_t> preassignList = {0};
    // !byResidual_
    EXPECT_FAISS_THROW(idx.addImplCore_(
            1, trainData.data(), nullptr, devMap, &preassignList));
    idx.byResidual_ = true;
    std::vector<idx_t> badSizeAssign = {0, 1};
    // size mismatch
    EXPECT_FAISS_THROW(idx.addImplCore_(
            1, trainData.data(), nullptr, devMap, &badSizeAssign));
    idx.byResidual_ = false;

    // Upstream copy entries require non-null peers; valid copies are checked
    // below rather than relying on the reverted null-pointer guards.

    EXPECT_FAISS_THROW(idx.savePQCodeBook_(0, {}));
    EXPECT_FAISS_THROW(idx.trainSubQuantizer_(
            0, 0, trainData.data())); // insufficient data

    std::vector<idx_t> assign0 = {0};
    std::vector<uint8_t> smallCodes;
    EXPECT_FAISS_THROW(idx.addL2_(1, trainData.data(), assign0, smallCodes));

    faiss::IndexFlatL2 cpuQuant(dim);
    faiss::IndexIVFPQ cpuIvfIdx(&cpuQuant, dim, nlist, M, nbits);
    cpuIvfIdx.by_residual = false;
    std::vector<float> train256(256 * (size_t)dim);
    fillRatio(train256, 7, 100, 13);
    cpuIvfIdx.train(256, train256.data());
    NpuIndexIVFPQConfig cloneCfg;
    cloneCfg.allowCpuCoarseQuantizer = true;
    NpuIndexIVFPQ cloneIdx(
            &res, dim, nlist, M, nbits, METRIC_L2, false, cloneCfg);
    ASSERT_NO_THROW(cloneIdx.copyFrom(&cpuIvfIdx));
    faiss::IndexIVFPQ dstCpuIvfIdx(&cpuQuant, dim, nlist, M, nbits);
    EXPECT_NO_THROW(cloneIdx.copyTo(&dstCpuIvfIdx));
    EXPECT_EQ(dstCpuIvfIdx.nlist, nlist);
    ASSERT_TRUE(cloneIdx.is_trained);
    ASSERT_TRUE(cloneIdx.index_);

    // Each guard below varies one argument of a single preassigned query.
    auto preassigned = [&](idx_t n,
                           bool storePairs,
                           const faiss::SearchParametersIVF* params,
                           faiss::IndexIVFStats* stats) {
        cloneIdx.search_preassigned(
                n,
                trainData.data(),
                1,
                assign0.data(),
                nullptr,
                &outDist,
                &outLab,
                storePairs,
                params,
                stats);
    };
    faiss::IndexIVFStats stats;
    EXPECT_FAISS_THROW(preassigned(1, false, nullptr, &stats));
    EXPECT_FAISS_THROW(preassigned(1, true, nullptr, nullptr));
    EXPECT_NO_THROW(preassigned(0, false, nullptr, nullptr));
    faiss::SearchParametersIVF badNprobe;
    badNprobe.nprobe = 0;
    EXPECT_FAISS_THROW(preassigned(1, false, &badNprobe, nullptr));
    badNprobe.nprobe = nlist + 1;
    EXPECT_FAISS_THROW(preassigned(1, false, &badNprobe, nullptr));

    EXPECT_FAISS_THROW(idx.range_search(1, trainData.data(), 1.0f, nullptr));
    ASSERT_TRUE(idx.is_trained);
    EXPECT_FAISS_THROW(
            idx.NpuIndexIVF::train(nlist, trainData.data())); // already trained

    // verifyIVFSettings_ guards
    idx.quantizer->is_trained = false;
    EXPECT_FAISS_THROW(idx.verifyIVFSettings_());
    idx.quantizer->is_trained = true;
    idx.quantizer->ntotal = nlist + 1;
    EXPECT_FAISS_THROW(idx.verifyIVFSettings_());
    idx.quantizer->ntotal = nlist;
    idx.is_trained = false;
    idx.ntotal = 10;
    EXPECT_FAISS_THROW(idx.verifyIVFSettings_());

    faiss::IndexFlatL2 badNtotalQ(dim);
    badNtotalQ.is_trained = true;
    badNtotalQ.ntotal = nlist - 1;
    NpuIndexIVFPQ untrainedQIdx(
            &res, &badNtotalQ, dim, nlist, M, nbits, METRIC_L2);
    EXPECT_FALSE(untrainedQIdx.is_trained);

    faiss::IndexFlatL2 goodTrainedQ(dim);
    goodTrainedQ.is_trained = true;
    goodTrainedQ.ntotal = nlist;
    NpuIndexIVFPQ trainedQIdx(
            &res, &goodTrainedQ, dim, nlist, M, nbits, METRIC_L2);
    EXPECT_TRUE(trainedQIdx.quantizer->is_trained);
    EXPECT_EQ(trainedQIdx.quantizer->ntotal, nlist);

    NpuIndexIVFPQ ipIdx(&res, dim, nlist, M, nbits, METRIC_INNER_PRODUCT);
    EXPECT_TRUE(ipIdx.cp.spherical);
    EXPECT_EQ(ipIdx.getNumLists(), nlist);
    EXPECT_TRUE(ipIdx.addImplRequiresIDs_());

    idx.quantizer->is_trained = false;
    idx.trainQuantizer_(0, nullptr);
    EXPECT_FALSE(idx.quantizer->is_trained);
    idx.quantizer->is_trained = true;
    idx.trainQuantizer_(nlist, trainData.data());

    EXPECT_FAISS_THROW(
            cloneIdx.NpuIndexIVF::addImpl_(1, train256.data(), nullptr));
    EXPECT_FAISS_THROW(cloneIdx.NpuIndexIVF::searchImpl_(
            1, nullptr, 1, nullptr, nullptr, nullptr));

    cloneIdx.is_trained = false;
    cloneIdx.quantizer->reset();
    cloneIdx.verbose = true;
    cloneIdx.NpuIndexIVF::train(256, train256.data());
    EXPECT_TRUE(cloneIdx.is_trained);

    cloneIdx.is_trained = false;
    cloneIdx.NpuIndexIVF::train(256, train256.data());
    EXPECT_TRUE(cloneIdx.is_trained);

    EXPECT_EQ(
            allocTypeToString(AllocType::QuantizerPrecomputedCodes),
            "QuantizerPrecomputedCodes");

    EXPECT_FAISS_THROW(computeTrainSize(10, 100, 0));
    EXPECT_FAISS_THROW(computeTrainSize(100, 50, 1));
    EXPECT_EQ(computeTrainSize(10, 100, 2), 20);

    EXPECT_FAISS_THROW(sampleTrainData(nullptr, 100, dim, 10, 1234));
    EXPECT_FAISS_THROW(sampleTrainData(trainData.data(), 0, dim, 10, 1234));
    EXPECT_FAISS_THROW(sampleTrainData(trainData.data(), 100, dim, 0, 1234));
    EXPECT_FAISS_THROW(sampleTrainData(trainData.data(), 100, dim, 101, 1234));
    EXPECT_FAISS_THROW(sampleTrainData(trainData.data(), 100, 0, 10, 1234));
    EXPECT_NO_THROW(sampleTrainData(trainData.data(), 10, dim, 10, 1234));
    EXPECT_NO_THROW(sampleTrainData(trainData.data(), 100, dim, 10, 1234));
    EXPECT_NO_THROW(sampleTrainData(trainData.data(), 100, dim, 10, -1));

    // Zero dimension fails before other PQ shape checks.
    idx.d = 0;
    EXPECT_FAISS_THROW(idx.verifyPQSettings_());
    idx.d = dim;

    // loadPQCodeBookFromProductQuantizer_ rejects incomplete centroids.
    idx.pq.centroids.resize(1);
    EXPECT_FAISS_THROW(idx.loadPQCodeBookFromProductQuantizer_());

    const auto train = [&](idx_t count, int iterations) {
        trainKMeans(
                holder.get(),
                count,
                trainData.data(),
                dim,
                nlist,
                centroidsOut,
                iterations,
                1,
                100,
                false);
    };
    EXPECT_FAISS_THROW(train(nlist, -1));
    EXPECT_FAISS_THROW(train((idx_t)std::numeric_limits<int>::max() + 10, 1));

    // Untrained CPU residual L2 indexes can be copied without training them.
    faiss::IndexFlatL2 quantizerL2(dim);
    faiss::IndexIVFPQ cpuIvfRes(&quantizerL2, dim, nlist, M, nbits);
    NpuIndexIVFPQ residualCopy(&res, dim, nlist, M, nbits, METRIC_L2);
    EXPECT_NO_THROW(residualCopy.copyFrom(&cpuIvfRes));
    EXPECT_TRUE(residualCopy.byResidual_);
    EXPECT_FALSE(residualCopy.is_trained);

    const idx_t overflowCount = (idx_t)std::numeric_limits<int>::max() + 10;
    EXPECT_FAISS_THROW(
            sampleTrainData(trainData.data(), overflowCount, dim, 10, 1234));

    std::vector<idx_t> qAssign(1, 0);
    std::vector<float> qCentroids(dim, 0.0f);
    std::vector<float> outDists(1);
    std::vector<idx_t> outLabs(1);

    ASSERT_TRUE(cloneIdx.is_trained);
    ASSERT_TRUE(cloneIdx.index_);
    faiss::SearchParametersIVF invalidProbe;
    invalidProbe.nprobe = 0;
    auto queryPreassigned = [&]() {
        cloneIdx.search_preassigned(
                1,
                trainData.data(),
                1,
                qAssign.data(),
                qCentroids.data(),
                outDists.data(),
                outLabs.data(),
                false,
                &invalidProbe);
    };
    // Test invalid nprobe on a genuinely trained index with device storage;
    // setting is_trained on the empty idx would not satisfy the upstream
    // assert.
    EXPECT_FAISS_THROW(queryPreassigned());
}

TEST(TestNpuIVFPQHost, AclReferenceCountAcquireAndRelease) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();
    ASSERT_NO_THROW(ensureAclInitialized());
    EXPECT_NO_THROW(releaseAclReference());
}

TEST(TestNpuIVFPQHost, CentroidUpdateCrossesBucketThresholdAndReusesWorkspace) {
    constexpr int dim = 3;
    kmeans::CentroidUpdateWorkspace workspace;
    for (int nlist : {65536, 65537, 65535, 65536}) {
        SCOPED_TRACE(nlist);
        const int count = 2 * nlist;
        std::vector<int32_t> assignments(count);
        std::vector<float> data(static_cast<size_t>(count) * dim);
        std::vector<float> expected(static_cast<size_t>(nlist) * dim, 0.0f);
        for (int i = 0; i < count; ++i) {
            const int cluster = i < nlist ? nlist - 1 - i : (i + 13) % nlist;
            assignments[i] = cluster;
            for (int j = 0; j < dim; ++j) {
                const float value = static_cast<float>(
                        (cluster % 17 - 8 + (i >= nlist ? 2 : 0)) * (j + 1));
                data[static_cast<size_t>(i) * dim + j] = value;
                expected[static_cast<size_t>(cluster) * dim + j] += value / 2;
            }
        }
        std::vector<float> centroids(expected.size(), -99.0f);
        kmeans::updateCentroids(
                nlist, dim, count, assignments, data, centroids, workspace);
        EXPECT_EQ(centroids, expected);
        if (nlist >= 65536) {
            ASSERT_EQ(workspace.clusterCounts.size(), nlist);
            ASSERT_EQ(workspace.clusterOffsets.size(), nlist + 1);
            EXPECT_EQ(workspace.clusterOffsets.back(), count);
            EXPECT_TRUE(std::all_of(
                    workspace.clusterCounts.begin(),
                    workspace.clusterCounts.end(),
                    [](int members) { return members == 2; }));
        }
    }
}

TEST(TestNpuIVFPQHost, BucketedCentroidUpdateClearsEmptyClustersAndOldCounts) {
    constexpr int nlist = 65536;
    constexpr int dim = 2;
    kmeans::CentroidUpdateWorkspace workspace;
    const std::vector<int32_t> assignments = {0, nlist - 1, 0, 17, 17};
    const std::vector<float> data = {2, -4, 6, 8, 4, -2, -3, 5, -1, 7};
    std::vector<float> expected(nlist * dim, 0.0f);
    expected[0] = 3;
    expected[1] = -3;
    expected[17 * dim] = -2;
    expected[17 * dim + 1] = 6;
    expected[(nlist - 1) * dim] = 6;
    expected[(nlist - 1) * dim + 1] = 8;
    std::vector<float> centroids(expected.size(), 123.0f);
    auto update = [&](idx_t n,
                      const std::vector<int32_t>& assign,
                      const std::vector<float>& x) {
        kmeans::updateCentroids(nlist, dim, n, assign, x, centroids, workspace);
    };
    update(assignments.size(), assignments, data);
    EXPECT_EQ(centroids, expected);
    EXPECT_EQ(workspace.clusterCounts[0], 2);
    EXPECT_EQ(workspace.clusterCounts[17], 2);
    EXPECT_EQ(workspace.clusterCounts.back(), 1);

    const std::vector<int32_t> replacementAssignments = {2};
    const std::vector<float> replacement = {-7, 9};
    update(1, replacementAssignments, replacement);
    std::fill(expected.begin(), expected.end(), 0.0f);
    expected[2 * dim] = -7;
    expected[2 * dim + 1] = 9;
    EXPECT_EQ(centroids, expected);
    EXPECT_EQ(workspace.clusterCounts[0], 0);
    EXPECT_EQ(workspace.clusterCounts[2], 1);
    EXPECT_EQ(workspace.clusterCounts[17], 0);
    EXPECT_EQ(workspace.clusterOffsets.back(), 1);
}

TEST_F(TestNpuIVFPQ, PqCapacityUsesPerListBudgetAndLargeListAlignment) {
    auto resources = resources_->getResources();
    constexpr size_t blockSize = 32768;
    constexpr int subquantizers = 32;
    struct CapacityCase {
        size_t vectors;
        size_t current;
        size_t expected;
    };
    for (idx_t nlist : {idx_t{64}, idx_t{65536}, idx_t{262144}}) {
        SCOPED_TRACE(nlist);
        auto index =
                makeIvfpqForTest(resources.get(), 64, nlist, subquantizers, 8);
        index.blockSize_ = blockSize;
        const size_t minimum =
                nlist == 64 ? 524288 : (nlist == 65536 ? 8192 : 4096);
        const size_t maximum = blockSize * subquantizers;
        const std::vector<CapacityCase> cases = {
                {1, 0, minimum},
                {minimum / subquantizers,
                 0,
                 nlist == 262144 ? 16384U : maximum},
                {minimum / subquantizers, minimum + 512, minimum + 512},
                {blockSize, 0, maximum}};
        for (const auto& entry : cases) {
            SCOPED_TRACE(entry.vectors);
            SCOPED_TRACE(entry.current);
            EXPECT_EQ(
                    index.getPQVecCapacity_(
                            entry.vectors, entry.current, subquantizers),
                    entry.expected);
        }
    }
}

TEST_F(TestNpuIVFPQ,
       PqBlockGrowthPreservesCodesAndIdsAcrossCapacityThresholds) {
    auto resources = resources_->getResources();
    constexpr int subquantizers = 32;
    constexpr size_t blockSize = 32768;
    const size_t total = blockSize + 3;
    std::vector<uint8_t> codes(total * subquantizers);
    for (size_t i = 0; i < codes.size(); ++i) {
        codes[i] = static_cast<uint8_t>((i * 17 + i / subquantizers) % 251);
    }
    std::vector<idx_t> ids(total);
    std::iota(ids.begin(), ids.end(), (idx_t{1} << 33));
    for (bool growTailFirst : {false, true}) {
        SCOPED_TRACE(growTailFirst);
        auto index =
                makeIvfpqForTest(resources.get(), 64, 64, subquantizers, 8);
        index.blockSize_ = blockSize;
        const std::vector<size_t> endpoints = growTailFirst
                ? std::vector<size_t>{16360, 16384, 16385, total}
                : std::vector<size_t>{16360, total};
        size_t previous = 0;
        for (size_t end : endpoints) {
            SCOPED_TRACE(end);
            const uint8_t* codeTail = codes.data() + previous * subquantizers;
            ASSERT_NO_THROW(index.addPQCodes(
                    5, end - previous, codeTail, ids.data() + previous));
            index.finalizeAdd({5});
            EXPECT_EQ(index.getSize(), end);
            EXPECT_EQ(
                    index.getListIndices(5),
                    std::vector<idx_t>(ids.begin(), ids.begin() + end));
            EXPECT_EQ(
                    index.getListVectorData(5, false),
                    std::vector<uint8_t>(
                            codes.begin(),
                            codes.begin() + end * subquantizers));
            if (end == 16360) {
                ASSERT_EQ(index.basePQCoder_[5].size(), 1);
                EXPECT_EQ(index.basePQCoder_[5][0]->size(), 512 * 1024);
            }
            previous = end;
        }
        ASSERT_EQ(index.basePQCoder_[5].size(), 2);
        EXPECT_EQ(index.basePQCoder_[5][0]->size(), blockSize * subquantizers);
        index.reset();
        EXPECT_EQ(index.getSize(), 0);
        EXPECT_TRUE(index.getListIndices(5).empty());
        ASSERT_NO_THROW(index.addPQCodes(5, 3, codes.data(), ids.data()));
        EXPECT_EQ(
                index.getListIndices(5),
                std::vector<idx_t>(ids.begin(), ids.begin() + 3));
    }
}

TEST_F(TestNpuIVFPQ, PqBlockGrowthAllocationFailuresPreserveCommittedPrefix) {
    test::AllocationFailureResources resources(resources_->getResources());
    constexpr size_t prefix = 16360;
    constexpr size_t total = 32771;
    constexpr int subquantizers = 32;
    std::vector<uint8_t> codes(total * subquantizers);
    for (size_t i = 0; i < codes.size(); ++i) {
        codes[i] = static_cast<uint8_t>(i % 251);
    }
    std::vector<idx_t> ids(total);
    std::iota(ids.begin(), ids.end(), idx_t{9000});
    auto attempt = [&](size_t failAt, bool& failed) {
        auto index = makeIvfpqForTest(&resources, 64, 64, subquantizers, 8);
        index.blockSize_ = 32768;
        index.addPQCodes(5, prefix, codes.data(), ids.data());
        const uint8_t* codeTail = codes.data() + prefix * subquantizers;
        resources.runWithFailure(failAt, failed, [&]() {
            index.addPQCodes(5, total - prefix, codeTail, ids.data() + prefix);
        });
        const size_t committed = failed ? prefix : total;
        EXPECT_EQ(index.getSize(), committed);
        EXPECT_EQ(
                index.getListIndices(5),
                std::vector<idx_t>(ids.begin(), ids.begin() + committed));
        EXPECT_EQ(
                index.getListVectorData(5, false),
                std::vector<uint8_t>(
                        codes.begin(),
                        codes.begin() + committed * subquantizers));
        if (failed) {
            index.reset();
            ASSERT_NO_THROW(
                    index.addPQCodes(5, total, codes.data(), ids.data()));
            EXPECT_EQ(index.getListIndices(5), ids);
            EXPECT_EQ(index.getListVectorData(5, false), codes);
        }
    };
    test::sweepAllocationFailures(resources, 16, attempt);
}

TEST_F(TestNpuIVFPQ, FillL3MetadataHandlesPartialChunksAndInvalidProbes) {
    auto resources = resources_->getResources();
    const auto stream = resources->getDefaultStreamCurrentDevice();
    auto index = makeIvfpqForTest(resources.get(), 64, 64, 8, 8);
    index.blockSize_ = 64;
    std::vector<uint8_t> codes(70 * 8, 7);
    std::vector<idx_t> ids(70);
    std::iota(ids.begin(), ids.end(), 1000);
    index.addPQCodes(2, 70, codes.data(), ids.data());
    index.addPQCodes(4, 2, codes.data(), ids.data());
    index.finalizeAdd({2, 4});

    const std::vector<idx_t> probes = {2, 4, -1, 64, 3, 3, 2, 4, 2, -2};
    const std::vector<int> tiles = {0, 0, 0, 0, 1, 1};
    const std::vector<int> segments = {0, 0, 1, 2, 0, 1};
    const std::vector<int> chunks = {0, 1, 0, 0, 0, 0};
    const std::vector<int64_t> expectedSizes = {
            32, 2, 0, 0, 0, 32, 2, 32, 32, 0, 0, 0, 0, 32, 0, 32,
            6,  0, 0, 0, 0, 6,  0, 6,  0,  0, 0, 0, 0, 0,  0, 0,
            0,  0, 0, 0, 0, 0,  0, 0,  0,  0, 0, 0, 0, 0,  0, 0};
    const AllocInfo alloc(AllocType::Other, 0, MemorySpace::Device, stream);
    DeviceVector<int64_t> offsets(resources.get(), alloc);
    DeviceVector<int64_t> sizes(resources.get(), alloc);
    DeviceVector<int64_t> labels(resources.get(), alloc);
    DeviceVector<int64_t> attrs(resources.get(), alloc);
    offsets.resize(expectedSizes.size(), stream);
    sizes.resize(expectedSizes.size(), stream);
    labels.resize(expectedSizes.size(), stream);
    for (bool recoverLabelBase : {false, true}) {
        SCOPED_TRACE(recoverLabelBase);
        idx_t* labelBase = index.pBaseLabels_;
        if (recoverLabelBase) {
            index.totalLabelSpan_ = 0;
            index.pBaseLabels_ = reinterpret_cast<idx_t*>(
                    std::numeric_limits<uintptr_t>::max());
            labelBase = index.getDeviceListIndicesData_(2);
        }
        index.fillL3InputData_(
                2,
                probes.data(),
                5,
                offsets,
                sizes,
                labels,
                attrs,
                tiles,
                segments,
                chunks,
                4,
                32);
        std::vector<int64_t> gotSizes(expectedSizes.size());
        std::vector<int64_t> gotOffsets(expectedSizes.size());
        std::vector<int64_t> gotLabels(expectedSizes.size());
        fromDevice(sizes.data(), gotSizes.data(), gotSizes.size(), stream);
        fromDevice(
                offsets.data(), gotOffsets.data(), gotOffsets.size(), stream);
        fromDevice(labels.data(), gotLabels.data(), gotLabels.size(), stream);
        EXPECT_EQ(gotSizes, expectedSizes);
        for (size_t i = 0; i < expectedSizes.size(); ++i) {
            SCOPED_TRACE(i);
            if (expectedSizes[i] == 0) {
                EXPECT_EQ(gotOffsets[i], 0);
                EXPECT_EQ(gotLabels[i], 0);
                continue;
            }
            const size_t launch = i / 8;
            const size_t query = (i % 8) / 4;
            const idx_t list = probes[query * 5 + i % 4];
            const size_t first = segments[launch] * 64 + chunks[launch] * 32;
            EXPECT_EQ(
                    reinterpret_cast<uintptr_t>(index.pBasePQCoder_) +
                            gotOffsets[i],
                    reinterpret_cast<uintptr_t>(
                            index.basePQCoder_[list][segments[launch]]
                                    ->data()) +
                            chunks[launch] * 32 * 8);
            EXPECT_EQ(
                    reinterpret_cast<uintptr_t>(labelBase) +
                            gotLabels[i] * sizeof(idx_t),
                    reinterpret_cast<uintptr_t>(
                            index.getDeviceListIndicesData_(list) + first));
        }
    }
}

TEST_F(TestNpuIVFPQ, FillL3MetadataSkipsUnavailableCodeAndLabelStorage) {
    auto resources = resources_->getResources();
    const auto stream = resources->getDefaultStreamCurrentDevice();
    const AllocInfo alloc(AllocType::Other, 0, MemorySpace::Device, stream);
    for (int fault = 0; fault < 4; ++fault) {
        SCOPED_TRACE(fault);
        auto index = makeIvfpqForTest(resources.get(), 64, 64, 8, 8);
        const std::vector<uint8_t> codes(4 * 8, 1);
        const std::vector<idx_t> ids = {10, 11, 12, 13};
        index.addPQCodes(2, ids.size(), codes.data(), ids.data());
        index.addPQCodes(4, ids.size(), codes.data(), ids.data());
        index.finalizeAdd({2, 4});
        if (fault == 0) {
            index.basePQCoder_[2].clear();
        } else if (fault == 1) {
            index.basePQCoder_[2][0].reset();
        } else if (fault == 2) {
            index.basePQCoder_[2][0]->resize(codes.size() - 1, stream);
        } else {
            index.deviceListIndexPointersHost_[2] = nullptr;
            index.deviceListIndices_[2].reset();
        }
        DeviceVector<int64_t> offsets(resources.get(), alloc);
        DeviceVector<int64_t> sizes(resources.get(), alloc);
        DeviceVector<int64_t> labels(resources.get(), alloc);
        DeviceVector<int64_t> attrs(resources.get(), alloc);
        offsets.resize(2, stream);
        sizes.resize(2, stream);
        labels.resize(2, stream);
        const idx_t probes[] = {2, 4};
        index.fillL3InputData_(
                1,
                probes,
                2,
                offsets,
                sizes,
                labels,
                attrs,
                {0},
                {0},
                {0},
                2,
                32);
        std::vector<int64_t> got(2);
        fromDevice(sizes.data(), got.data(), got.size(), stream);
        EXPECT_EQ(got, (std::vector<int64_t>{0, 4}));
        fromDevice(offsets.data(), got.data(), got.size(), stream);
        EXPECT_EQ(got[0], 0);
        fromDevice(labels.data(), got.data(), got.size(), stream);
        EXPECT_EQ(got[0], 0);
    }
}

TEST_F(TestNpuIVFPQ, FillL3MetadataWithoutListsLeavesBuffersUntouched) {
    auto resources = resources_->getResources();
    const auto stream = resources->getDefaultStreamCurrentDevice();
    auto index = makeIvfpqForTest(resources.get(), 64, 64, 8, 8);
    const AllocInfo alloc(AllocType::Other, 0, MemorySpace::Device, stream);
    DeviceVector<int64_t> offsets(resources.get(), alloc);
    DeviceVector<int64_t> sizes(resources.get(), alloc);
    DeviceVector<int64_t> labels(resources.get(), alloc);
    DeviceVector<int64_t> attrs(resources.get(), alloc);
    const std::vector<int64_t> sentinel(2, 91);
    for (auto* buffer : {&offsets, &sizes, &labels}) {
        buffer->resize(sentinel.size(), stream);
        toDevice(sentinel.data(), buffer->data(), sentinel.size(), stream);
    }
    const idx_t probes[] = {0, 63};
    index.fillL3InputData_(
            1, probes, 2, offsets, sizes, labels, attrs, {0}, {0}, {0}, 2, 32);
    for (auto* buffer : {&offsets, &sizes, &labels}) {
        std::vector<int64_t> got(sentinel.size());
        fromDevice(buffer->data(), got.data(), got.size(), stream);
        EXPECT_EQ(got, sentinel);
    }
}

TEST_F(TestNpuIVFPQ, CoarseScoreConversionRejectsMissingStateBeforeScanning) {
    auto resources = resources_->getResources();
    const auto stream = resources->getDefaultStreamCurrentDevice();
    auto index = makeIvfpqForTest(
            resources.get(), 64, 64, 8, 8, true, METRIC_INNER_PRODUCT);
    index.useResidual_ = true;
    const AllocInfo alloc(AllocType::Other, 0, MemorySpace::Device, stream);
    DeviceVector<Half> queries(resources.get(), alloc);
    DeviceVector<float> scores(resources.get(), alloc);
    DeviceVector<idx_t> assignments(resources.get(), alloc);
    queries.resize(64, stream);
    scores.resize(1, stream);
    assignments.resize(1, stream);
    const std::vector<Half> zeroQuery(64, Half(0.0f));
    toDevice(zeroQuery.data(), queries.data(), zeroQuery.size(), stream);
    const float score = 0;
    toDevice(&score, scores.data(), 1, stream);
    const char* messages[] = {
            "corresponding queries",
            "centroid norms are not initialized",
            "listId >= 0",
            "listId >= 0"};
    for (int fault = 0; fault < 4; ++fault) {
        SCOPED_TRACE(fault);
        const idx_t assignment = fault == 2 ? -1 : (fault == 3 ? 64 : 0);
        toDevice(&assignment, assignments.data(), 1, stream);
        index.centroidsSqrSumHost_.assign(fault == 1 ? 0 : 64, 0.0f);
        float distance = -37;
        idx_t label = -37;
        try {
            index.searchStageL3_(
                    1,
                    fault == 0 ? nullptr : queries.data(),
                    true,
                    scores.data(),
                    assignments.data(),
                    nullptr,
                    1,
                    1,
                    &distance,
                    &label);
            FAIL() << "Expected coarse conversion validation to fail";
        } catch (const faiss::FaissException& error) {
            EXPECT_NE(
                    std::string(error.what()).find(messages[fault]),
                    std::string::npos);
        }
        EXPECT_EQ(distance, -37);
        EXPECT_EQ(label, -37);
    }
}

TEST_F(TestNpuIVFPQ, SearchBatchCapacityRespectsMetricAndL3MemoryBudget) {
    auto index = makeIvfpqForTest(res(), 64, 64, 8, 8);
    index.searchBatchSizes_ = {128, 64, 16, 4};
    index.metric_ = METRIC_INNER_PRODUCT;
    EXPECT_EQ(index.getSearchBatchCap_(), 128);
    index.searchBatchSizes_.clear();
    EXPECT_EQ(index.getSearchBatchCap_(), 1);

    index.metric_ = METRIC_L2;
    index.searchBatchSizes_ = {128, 64, 16, 4};
    // Each block needs 1 MiB per query under the 1536 MiB L3 budget.
    const std::vector<std::pair<int, size_t>> cases = {
            {24, 64}, {96, 16}, {512, 1}, {2048, 1}};
    for (const auto& entry : cases) {
        SCOPED_TRACE(entry.first);
        index.blockNum_ = entry.first;
        EXPECT_EQ(index.getSearchBatchCap_(), entry.second);
    }
    index.searchBatchSizes_ = {1};
    EXPECT_EQ(index.getSearchBatchCap_(), 1);
    index.searchBatchSizes_.clear();
    EXPECT_EQ(index.getSearchBatchCap_(), 1);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
