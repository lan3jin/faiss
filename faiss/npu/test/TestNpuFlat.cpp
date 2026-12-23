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
 * Tests for NPU Flat index.
 *
 * This file covers both layers:
 * - Internal implementation: `faiss::npu::FlatIndex`
 * - Public wrapper: `faiss::npu::NpuIndexFlat`
 *
 * Note: These tests require a working NPU runtime and will be skipped if
 * no NPU device is available.
 * Search/query coverage uses the deployed custom operators and compares
 * results against simple invariants or CPU references.
 */

#include <faiss/IndexFlat.h>
#include <faiss/impl/FaissException.h>
#include <faiss/npu/NpuIndex.h>
#define private public
#include <faiss/npu/NpuIndexFlat.h>
#include <faiss/npu/impl/FlatIndex.h>
#include <faiss/npu/impl/Int8FlatIndex.h>
#undef private
#include <faiss/npu/NpuResources.h>
#include <faiss/npu/StandardNpuResources.h>
#include <faiss/npu/test/TestAclFault.h>
#include <faiss/npu/test/TestAllocationFailure.h>
#include <faiss/npu/test/TestUtils.h>
#include <faiss/npu/utils/CopyUtils.h>
#include <faiss/npu/utils/DataCast.h>
#include <faiss/npu/utils/DeviceTensor.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/DeviceVector.h>
#include <faiss/npu/utils/DistanceFlatIP.h>
#include <faiss/npu/utils/FlatOpApi.h>
#include <faiss/npu/utils/Float16.h>
#include <faiss/npu/utils/L2Norm.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace faiss::npu;
using faiss::idx_t;
using faiss::METRIC_INNER_PRODUCT;
using faiss::METRIC_L2;
using faiss::NumericType;

static std::unique_ptr<StandardNpuResources> g_testResources;

static void ensureGlobalResources() {
    if (getNumDevices() > 0) {
        if (!g_testResources) {
            g_testResources = std::make_unique<StandardNpuResources>();
        }
        setCurrentDevice(0);
    }
}

static FlatIndex makeFlatForTest(
        NpuResources* resources,
        int dim,
        bool useFloat16,
        faiss::MetricType metric = METRIC_L2) {
    return FlatIndex(resources, dim, useFloat16, MemorySpace::Device, metric);
}

static std::vector<float> quantizeDbToFp16RoundTrip(
        const std::vector<float>& xb) {
    std::vector<float> xbQ(xb.size());
    for (size_t i = 0; i < xbQ.size(); ++i) {
        xbQ[i] = aclFloat16ToFloat(aclFloatToFloat16(xb[i]));
    }
    return xbQ;
}

static std::vector<int8_t> makeInt8Vecs(faiss::idx_t n, int d) {
    std::vector<int8_t> out((size_t)n * (size_t)d);
    for (faiss::idx_t i = 0; i < n; ++i) {
        for (int j = 0; j < d; ++j) {
            const int value = (int)((i * 17 + j * 11) % 127) - 63;
            out[(size_t)i * (size_t)d + (size_t)j] = static_cast<int8_t>(value);
        }
    }
    return out;
}

static void expectInt8CodesAsFloat(
        const std::vector<int8_t>& xb,
        faiss::idx_t start,
        faiss::idx_t n,
        int d,
        const std::vector<float>& got) {
    ASSERT_EQ(got.size(), (size_t)n * (size_t)d);
    for (faiss::idx_t i = 0; i < n; ++i) {
        for (int j = 0; j < d; ++j) {
            const size_t src = (size_t)(start + i) * (size_t)d + (size_t)j;
            const size_t dst = (size_t)i * (size_t)d + (size_t)j;
            EXPECT_FLOAT_EQ(got[dst], (float)xb[src])
                    << "i=" << i << " j=" << j;
        }
    }
}

static void expectInt8KeysAsFloat(
        const std::vector<int8_t>& xb,
        const std::vector<faiss::idx_t>& keys,
        int d,
        const std::vector<float>& got) {
    ASSERT_EQ(got.size(), keys.size() * (size_t)d);
    for (size_t i = 0; i < keys.size(); ++i) {
        for (int j = 0; j < d; ++j) {
            const size_t src = (size_t)keys[i] * (size_t)d + (size_t)j;
            const size_t dst = i * (size_t)d + (size_t)j;
            EXPECT_FLOAT_EQ(got[dst], (float)xb[src])
                    << "i=" << i << " key=" << keys[i] << " j=" << j;
        }
    }
}

class CapturingNpuIndex : public NpuIndex {
   public:
    using NpuIndex::addPage_;
    using NpuIndex::addPaged_;

    explicit CapturingNpuIndex(std::shared_ptr<NpuResources> resources)
            : NpuIndex(
                      std::move(resources),
                      4,
                      METRIC_L2,
                      0.0f,
                      NpuIndexConfig()) {}

    void reset() override {
        ntotal = 0;
        lastIds.clear();
        addBatchSizes.clear();
        searchBatchSizes.clear();
    }

    std::vector<idx_t> lastIds;
    std::vector<idx_t> addBatchSizes;
    mutable std::vector<idx_t> searchBatchSizes;

   protected:
    bool addImplRequiresIDs_() const override {
        return true;
    }

    void addImpl_(idx_t n, const float*, const idx_t* ids) override {
        addBatchSizes.push_back(n);
        lastIds.assign(ids, ids + n);
        ntotal += n;
    }

    void searchImpl_(
            idx_t n,
            const Half*,
            int k,
            float* distances,
            idx_t* labels,
            const faiss::SearchParameters*) const override {
        searchBatchSizes.push_back(n);
        for (idx_t i = 0; i < n; ++i) {
            for (int j = 0; j < k; ++j) {
                const size_t out = static_cast<size_t>(i) * k + j;
                distances[out] = static_cast<float>(i + j);
                labels[out] = i;
            }
        }
    }

    void reconstruct(idx_t key, float* out) const override {
        for (int j = 0; j < this->d; ++j) {
            out[j] = static_cast<float>(key);
        }
    }

    void reconstruct_batch(idx_t n, const idx_t* keys, float* recons)
            const override {
        for (idx_t i = 0; i < n; ++i) {
            recons[static_cast<size_t>(i) * 4] = static_cast<float>(keys[i]);
        }
    }
};

// The NpuIndex base contract for add and search, observed through a concrete
// index that records every delegated batch: sequential ID generation for
// add/addPaged_/add_with_ids, both search dispatch modes, the add page split
// at kAddVecSize, and the too-small pinned staging pool rejection.
TEST(TestNpuFlat, NpuIndexBaseGeneratesIdsAndPagesAddsAndSearches) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    res.setPinnedMemory(0);
    auto resources = initializeTestResources(res);

    CapturingNpuIndex index(resources);
    index.is_trained = true;
    std::vector<float> vectors(3 * 4, 1.0f);

    // Public add() and the protected paging hook must both generate stable,
    // sequential IDs when a concrete NPU index requires IDs.
    index.add(3, vectors.data());
    EXPECT_EQ(index.lastIds, std::vector<idx_t>({0, 1, 2}));
    index.addPaged_(2, vectors.data(), nullptr);
    EXPECT_EQ(index.lastIds, std::vector<idx_t>({3, 4}));

    const std::vector<idx_t> explicitIds = {10, 11};
    index.add_with_ids(2, vectors.data(), explicitIds.data());
    EXPECT_EQ(index.lastIds, explicitIds);
    EXPECT_NO_THROW(index.add(0, nullptr));
    EXPECT_FAISS_THROW(
            index.add_with_ids((idx_t)-1, vectors.data(), explicitIds.data()));
    EXPECT_FAISS_THROW(index.add(1, nullptr));

    std::vector<float> distances(2);
    std::vector<idx_t> labels(2);
    std::vector<float> queries(2 * 4, 0.5f);

    // Exercise both base search dispatch modes with the same small query.
    // The concrete hook records each delegated batch and does no NPU kernel
    // work; host-to-device staging remains real.
    index.setMinPagingSize(std::numeric_limits<size_t>::max());
    index.search(2, queries.data(), 1, distances.data(), labels.data());
    EXPECT_EQ(index.searchBatchSizes, std::vector<idx_t>({2}));
    EXPECT_EQ(labels, std::vector<idx_t>({0, 1}));
    EXPECT_EQ(distances, std::vector<float>({0.0f, 1.0f}));

    index.searchBatchSizes.clear();
    index.setMinPagingSize(0);
    index.search(2, queries.data(), 1, distances.data(), labels.data());
    EXPECT_EQ(index.searchBatchSizes, std::vector<idx_t>({2}));
    EXPECT_EQ(labels, std::vector<idx_t>({0, 1}));
    EXPECT_EQ(distances, std::vector<float>({0.0f, 1.0f}));
    EXPECT_EQ(index.getMinPagingSize(), 0U);

    // A large add is split into whole pages of kAddVecSize plus a remainder,
    // and the generated IDs continue past the page boundary.
    CapturingNpuIndex large(resources);
    large.is_trained = true;
    constexpr idx_t count = 512 * 1024 + 1;
    std::vector<float> bulk(static_cast<size_t>(count) * 4, 0.25f);
    ASSERT_NO_THROW(large.add(count, bulk.data()));
    EXPECT_EQ(large.ntotal, count);
    ASSERT_EQ(large.addBatchSizes.size(), 2U);
    EXPECT_EQ(large.addBatchSizes.front(), 512 * 1024);
    EXPECT_EQ(large.addBatchSizes.back(), 1);
    EXPECT_EQ(large.lastIds, std::vector<idx_t>({count - 1}));

    // A pinned staging pool too small for even one vector fails the add
    // outright instead of silently falling back.
    StandardNpuResources tinyRes;
    tinyRes.setPinnedMemory(1);
    CapturingNpuIndex tiny(initializeTestResources(tinyRes));
    tiny.is_trained = true;
    EXPECT_FAISS_THROW(tiny.add(1, vectors.data()));
    EXPECT_EQ(tiny.ntotal, 0);
}

TEST(TestNpuFlat, NpuIndexBaseValidatesEmptyCallsAndDelegatesHelpers) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    res.setPinnedMemory(0);
    auto resources = initializeTestResources(res);

    CapturingNpuIndex index(resources);
    std::vector<float> vectors(2 * 4, 1.0f);
    std::vector<float> dists(2);
    std::vector<idx_t> labels(2);
    std::vector<float> recons(2 * 4, -1.0f);

    // Base operations reject work on an untrained index, but zero-sized calls
    // are harmless once the index is ready and do not dereference pointers.
    index.is_trained = false;
    EXPECT_FAISS_THROW(index.add(1, vectors.data()));
    EXPECT_FAISS_THROW(
            index.search(1, vectors.data(), 1, dists.data(), labels.data()));
    index.is_trained = true;
    EXPECT_NO_THROW(index.add(0, nullptr));
    EXPECT_NO_THROW(index.search(0, nullptr, 1, nullptr, nullptr));
    // k is validated before the empty-batch short-circuit.
    EXPECT_FAISS_THROW(index.search(0, nullptr, 0, nullptr, nullptr));
    EXPECT_FAISS_THROW(index.search(1, vectors.data(), 0, nullptr, nullptr));
    EXPECT_NO_THROW(index.assign(0, nullptr, nullptr, 1));
    EXPECT_NO_THROW(index.assign(1, vectors.data(), labels.data(), 1));

    // search_and_reconstruct combines the base search dispatch with the
    // concrete reconstruction hook, keeping the result contract observable.
    EXPECT_NO_THROW(index.search_and_reconstruct(
            2, vectors.data(), 1, dists.data(), labels.data(), recons.data()));
    EXPECT_EQ(recons[0], static_cast<float>(labels[0]));
    EXPECT_EQ(recons[4], static_cast<float>(labels[1]));

    // addPage_ is the protected single-page hook used by derived indices.
    const std::vector<idx_t> ids = {10, 11};
    EXPECT_NO_THROW(index.addPage_(2, vectors.data(), ids.data()));
    EXPECT_EQ(index.lastIds, ids);

    EXPECT_NO_THROW(index.compute_residual(vectors.data(), recons.data(), 0));
    EXPECT_NO_THROW(index.compute_residual_n(
            1, vectors.data(), recons.data(), labels.data()));
}

TEST(TestNpuFlat, SearchAndReconstructFillsMissingResultsWithNaN) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();

    NpuIndexFlatConfig cfg;
    cfg.device = 0;
    NpuIndexFlatL2 index(resources, 8, cfg);

    std::vector<float> query(8, 1.0f);
    std::vector<float> recons(8, 42.0f);
    std::vector<float> distances(1, 0.0f);
    std::vector<faiss::idx_t> labels(1, 0);

    EXPECT_NO_THROW(index.search_and_reconstruct(
            1,
            query.data(),
            1,
            distances.data(),
            labels.data(),
            recons.data()));

    // No vectors were added: the result slot is empty and must not be passed
    // to reconstruct().
    EXPECT_EQ(labels[0], -1);
    for (float value : recons) {
        EXPECT_TRUE(std::isnan(value));
    }
}

TEST(TestNpuFlat, NpuIndexBasePagedSearchUsesMultiplePagesAndPinnedStaging) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources fallbackRes;
    fallbackRes.setPinnedMemory(0);
    auto fallbackResources = initializeTestResources(fallbackRes);
    CapturingNpuIndex fallback(fallbackResources);
    fallback.is_trained = true;
    fallback.setMinPagingSize(1);

    constexpr idx_t fallbackQueryCount = 2049;
    std::vector<float> fallbackQueries(
            static_cast<size_t>(fallbackQueryCount) * 4, 0.5f);
    std::vector<float> fallbackDistances(fallbackQueryCount);
    std::vector<idx_t> fallbackLabels(fallbackQueryCount);
    const auto searchFallback = [&](CapturingNpuIndex& index) {
        index.search(
                fallbackQueryCount,
                fallbackQueries.data(),
                1,
                fallbackDistances.data(),
                fallbackLabels.data());
    };
    ASSERT_NO_THROW(searchFallback(fallback));
    EXPECT_EQ(fallback.searchBatchSizes, std::vector<idx_t>({2048, 1}));
    EXPECT_EQ(fallbackLabels.front(), 0);
    EXPECT_EQ(fallbackLabels.back(), 0);

    StandardNpuResources pinnedRes;
    pinnedRes.setPinnedMemory(4096);
    auto pinnedResources = initializeTestResources(pinnedRes);
    CapturingNpuIndex pinned(pinnedResources);
    pinned.is_trained = true;
    pinned.setMinPagingSize(1);
    constexpr idx_t pinnedQueryCount = 65;
    std::vector<float> pinnedQueries(
            static_cast<size_t>(pinnedQueryCount) * 4, 0.5f);
    std::vector<float> pinnedDistances(pinnedQueryCount, 0.0f);
    std::vector<idx_t> pinnedLabels(pinnedQueryCount, -1);
    ASSERT_NO_THROW(pinned.search(
            pinnedQueryCount,
            pinnedQueries.data(),
            1,
            pinnedDistances.data(),
            pinnedLabels.data()));
    EXPECT_EQ(pinned.searchBatchSizes, std::vector<idx_t>({65}));
    EXPECT_EQ(pinnedLabels.front(), 0);
    EXPECT_EQ(pinnedLabels.back(), pinnedQueryCount - 1);

    StandardNpuResources tinyRes;
    tinyRes.setPinnedMemory(1);
    auto tinyResources = initializeTestResources(tinyRes);
    CapturingNpuIndex tiny(tinyResources);
    tiny.is_trained = true;
    tiny.setMinPagingSize(1);
    EXPECT_FAISS_THROW(searchFallback(tiny));

    StandardNpuResources noTempRes;
    noTempRes.setTempMemory(0);
    noTempRes.setPinnedMemory(0);
    auto noTempResources = initializeTestResources(noTempRes);
    CapturingNpuIndex noTemp(noTempResources);
    noTemp.is_trained = true;
    noTemp.setMinPagingSize(1);
    ASSERT_NO_THROW(searchFallback(noTemp));
    ASSERT_EQ(noTemp.searchBatchSizes.size(), 65U);
    EXPECT_EQ(noTemp.searchBatchSizes.front(), 32);
    EXPECT_EQ(noTemp.searchBatchSizes.back(), 1);
}

static void compareKnnResultsStabilityAgnostic(
        int nq,
        int k,
        const float* aD,
        const faiss::idx_t* aI,
        const float* bD,
        const faiss::idx_t* bI) {
    constexpr float kDistTol = 0.05f;
    constexpr float kRelTol = 0.001f;

    for (int qi = 0; qi < nq; ++qi) {
        std::vector<std::pair<float, faiss::idx_t>> a;
        std::vector<std::pair<float, faiss::idx_t>> b;
        a.reserve(k);
        b.reserve(k);

        for (int j = 0; j < k; ++j) {
            a.emplace_back(
                    aD[(size_t)qi * (size_t)k + (size_t)j],
                    aI[(size_t)qi * (size_t)k + (size_t)j]);
            b.emplace_back(
                    bD[(size_t)qi * (size_t)k + (size_t)j],
                    bI[(size_t)qi * (size_t)k + (size_t)j]);
        }

        auto byDistThenId = [](const auto& x, const auto& y) {
            if (x.first == y.first) {
                return x.second < y.second;
            }
            return x.first < y.first;
        };
        std::sort(a.begin(), a.end(), byDistThenId);
        std::sort(b.begin(), b.end(), byDistThenId);

        // (1) Distances match within fp16 tolerance
        for (int j = 0; j < k; ++j) {
            float maxVal =
                    std::max(std::fabs(a[j].first), std::fabs(b[j].first));
            float eps = std::max(kDistTol, maxVal * kRelTol);
            EXPECT_NEAR(a[j].first, b[j].first, eps)
                    << "qi=" << qi << " j=" << j;
        }

        // (2) Recall check: NPU top-k should overlap significantly with CPU
        // top-k. Due to fp16 precision differences, vectors with near-identical
        // distances may be ranked differently by NPU vs CPU, so exact ID match
        // is not expected. Instead, verify that a large fraction of CPU top-k
        // IDs appear in the NPU top-k results.
        std::unordered_set<faiss::idx_t> aSet, bSet;
        for (int j = 0; j < k; ++j) {
            aSet.insert(a[j].second);
            bSet.insert(b[j].second);
        }

        int overlap = 0;
        for (auto id : aSet) {
            if (bSet.count(id)) {
                ++overlap;
            }
        }

        float recall = (k > 0) ? (float)overlap / (float)k : 1.0f;
        EXPECT_GE(recall, 0.7f) << "qi=" << qi << " overlap=" << overlap << "/"
                                << k << " aIds=" << testing::PrintToString(aSet)
                                << " bIds=" << testing::PrintToString(bSet);
    }
}

static void cpuKnnIpReferenceFromFp16Db(
        int d,
        int nb,
        const float* xbFp16RoundTrip,
        int nq,
        const float* xq,
        int k,
        float* outD,
        faiss::idx_t* outI) {
    for (int qi = 0; qi < nq; ++qi) {
        const float* q = xq + (size_t)qi * (size_t)d;

        std::vector<std::pair<float, faiss::idx_t>> all;
        all.reserve((size_t)nb);

        for (int bi = 0; bi < nb; ++bi) {
            const float* x = xbFp16RoundTrip + (size_t)bi * (size_t)d;
            float ip = 0.0f;
            for (int j = 0; j < d; ++j) {
                ip += q[j] * x[j];
            }
            all.emplace_back(ip, (faiss::idx_t)bi);
        }

        std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) {
            if (a.first == b.first) {
                return a.second < b.second;
            }
            return a.first > b.first;
        });

        for (int j = 0; j < k; ++j) {
            outD[(size_t)qi * (size_t)k + (size_t)j] = all[(size_t)j].first;
            outI[(size_t)qi * (size_t)k + (size_t)j] = all[(size_t)j].second;
        }
    }
}

static void cpuKnnL2ReferenceFromFp16Db(
        int d,
        int nb,
        const float* xbFp16RoundTrip,
        int nq,
        const float* xq,
        int k,
        float* outD,
        faiss::idx_t* outI) {
    for (int qi = 0; qi < nq; ++qi) {
        const float* q = xq + (size_t)qi * (size_t)d;

        std::vector<std::pair<float, faiss::idx_t>> all;
        all.reserve((size_t)nb);

        for (int bi = 0; bi < nb; ++bi) {
            const float* x = xbFp16RoundTrip + (size_t)bi * (size_t)d;
            float dist = 0.0f;
            for (int j = 0; j < d; ++j) {
                float diff = q[j] - x[j];
                dist += diff * diff;
            }
            all.emplace_back(dist, (faiss::idx_t)bi);
        }

        std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) {
            if (a.first == b.first) {
                return a.second < b.second;
            }
            return a.first < b.first;
        });

        for (int j = 0; j < k; ++j) {
            outD[(size_t)qi * (size_t)k + (size_t)j] = all[(size_t)j].first;
            outI[(size_t)qi * (size_t)k + (size_t)j] = all[(size_t)j].second;
        }
    }
}

// ---------------------------------------------------------------------------
// Internal impl tests: faiss::npu::FlatIndex
// ---------------------------------------------------------------------------

TEST(TestNpuFlat, ImplFlatIndex_ValidatesInputs) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    resources->initializeForDevice(0);
    auto stream = resources->getDefaultStream(0);

    // Upstream construction requires non-null resources.
    faiss::npu::FlatIndex npu(
            resources.get(),
            8,
            true,
            faiss::npu::MemorySpace::Device,
            faiss::METRIC_L2);

    EXPECT_THROW(npu.reserve((faiss::idx_t)-1, stream), faiss::FaissException);
    EXPECT_THROW(npu.add(nullptr, 1, stream), faiss::FaissException);
    EXPECT_THROW(
            npu.add((const float*)0x1, (faiss::idx_t)-1, stream),
            faiss::FaissException);
}

TEST(TestNpuFlat, ImplFlatIndex_RejectsInvalidReconstructionArguments) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = initializeTestResources(res);
    auto stream = resources->getDefaultStream(0);

    constexpr int d = 8;
    constexpr idx_t nb = 2;
    const std::vector<float> xb((size_t)nb * d, 1.0f);
    std::vector<float> out((size_t)nb * d);

    for (bool useFloat16 : {false, true}) {
        auto npu = makeFlatForTest(resources.get(), d, useFloat16);
        npu.add(xb.data(), nb, stream);

        EXPECT_NO_THROW(npu.reconstruct(0, 0, nullptr, stream));
        EXPECT_FAISS_THROW(npu.reconstruct(-1, 1, out.data(), stream));
        EXPECT_FAISS_THROW(npu.reconstruct(nb, 1, out.data(), stream));
        EXPECT_FAISS_THROW(npu.reconstruct(0, 1, nullptr, stream));

        idx_t key = 0;
        EXPECT_NO_THROW(npu.reconstruct_batch(0, nullptr, nullptr, stream));
        EXPECT_FAISS_THROW(npu.reconstruct_batch(-1, &key, out.data(), stream));
        EXPECT_FAISS_THROW(
                npu.reconstruct_batch(1, nullptr, out.data(), stream));
        EXPECT_FAISS_THROW(npu.reconstruct_batch(1, &key, nullptr, stream));
        key = -1;
        EXPECT_FAISS_THROW(npu.reconstruct_batch(1, &key, out.data(), stream));
        key = nb;
        EXPECT_FAISS_THROW(npu.reconstruct_batch(1, &key, out.data(), stream));

        EXPECT_FAISS_THROW(npu.getNormBlockSize(2));
    }
}

TEST(TestNpuFlat, ImplFlatIndex_GetterMethods) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    resources->initializeForDevice(0);

    const int d = 64;
    const int nb = 100;

    // Test getDim() and getUseFloat16()
    {
        faiss::npu::FlatIndex npu(
                resources.get(),
                d,
                true,
                faiss::npu::MemorySpace::Device,
                faiss::METRIC_L2);
        EXPECT_EQ(npu.getDim(), d);
        EXPECT_TRUE(npu.getUseFloat16());
        EXPECT_EQ(npu.getSize(), 0);
    }

    // Test getSize() after adding vectors
    {
        faiss::npu::FlatIndex npu(
                resources.get(),
                d,
                true,
                faiss::npu::MemorySpace::Device,
                faiss::METRIC_L2);
        auto stream = resources->getDefaultStream(0);

        std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
        npu.add(xb.data(), nb, stream);
        EXPECT_EQ(npu.getSize(), nb);
        EXPECT_EQ(npu.getDim(), d);
        EXPECT_TRUE(npu.getUseFloat16());
    }
}

TEST(TestNpuFlat, ImplFlatIndex_ResetAndReconstruct) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 4;
    const int nb = 10;

    std::vector<float> xb((size_t)nb * (size_t)d);
    for (int i = 0; i < nb; ++i) {
        for (int j = 0; j < d; ++j) {
            xb[(size_t)i * d + j] = (float)(i + j * 0.25);
        }
    }
    std::vector<float> xbQ = quantizeDbToFp16RoundTrip(xb);

    StandardNpuResources res;
    res.setPinnedMemory(0);
    auto resources = res.getResources();
    resources->initializeForDevice(0);
    auto stream = resources->getDefaultStream(0);

    faiss::npu::FlatIndex npu(
            resources.get(),
            d,
            true,
            faiss::npu::MemorySpace::Device,
            faiss::METRIC_L2);
    EXPECT_EQ(npu.getSize(), 0);
    npu.add(xb.data(), nb, stream);
    EXPECT_EQ(npu.getSize(), nb);

    std::vector<float> rec((size_t)nb * (size_t)d);
    npu.reconstruct(0, nb, rec.data(), stream);
    for (size_t i = 0; i < rec.size(); ++i) {
        EXPECT_NEAR(rec[i], xbQ[i], 1e-6f);
    }

    // With pinned memory disabled, both reconstruction APIs use their owned
    // staging fallback while preserving fp16 round-trip values.
    const std::vector<idx_t> keys = {0, nb - 1, 4};
    std::vector<float> recBatch(keys.size() * (size_t)d);
    npu.reconstruct_batch(
            (idx_t)keys.size(), keys.data(), recBatch.data(), stream);
    for (size_t i = 0; i < keys.size(); ++i) {
        for (int j = 0; j < d; ++j) {
            EXPECT_NEAR(
                    recBatch[i * (size_t)d + (size_t)j],
                    xbQ[(size_t)keys[i] * (size_t)d + (size_t)j],
                    1e-6f);
        }
    }

    npu.reset();
    EXPECT_EQ(npu.getSize(), 0);
}

TEST(TestNpuFlat, ImplFlatIndex_AddFloat32Storage) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    res.setPinnedMemory(0);
    auto resources = res.getResources();
    resources->initializeForDevice(0);
    auto stream = resources->getDefaultStream(0);

    const int d = 8;
    const int nb = 20;
    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);

    faiss::npu::FlatIndex npu(
            resources.get(),
            d,
            false,
            faiss::npu::MemorySpace::Device,
            faiss::METRIC_L2);
    EXPECT_FALSE(npu.getUseFloat16());
    npu.add(xb.data(), nb, stream);
    EXPECT_EQ(npu.getSize(), nb);

    std::vector<float> rec((size_t)nb * (size_t)d);
    npu.reconstruct(0, nb, rec.data(), stream);
    for (size_t i = 0; i < rec.size(); ++i) {
        EXPECT_NEAR(rec[i], xb[i], 1e-5f);
    }

    const std::vector<idx_t> keys = {1, nb - 1, 7};
    std::vector<float> recBatch(keys.size() * (size_t)d);
    npu.reconstruct_batch(
            (idx_t)keys.size(), keys.data(), recBatch.data(), stream);
    for (size_t i = 0; i < keys.size(); ++i) {
        for (int j = 0; j < d; ++j) {
            EXPECT_NEAR(
                    recBatch[i * (size_t)d + (size_t)j],
                    xb[(size_t)keys[i] * (size_t)d + (size_t)j],
                    1e-5f);
        }
    }
}

TEST(TestNpuFlat, ImplFlatIndex_ReserveAndAddSeparateL2AndIPState) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    resources->initializeForDevice(0);
    auto stream = resources->getDefaultStream(0);

    const int d = 16;
    std::vector<float> seed = faiss::npu::randVecs(8, (size_t)d);

    auto checkL2State = [&](bool useFloat16) {
        faiss::npu::FlatIndex npu(
                resources.get(),
                d,
                useFloat16,
                faiss::npu::MemorySpace::Device,
                faiss::METRIC_L2);
        const faiss::idx_t blockSize = npu.getBlockSize();
        const faiss::idx_t nb = blockSize + 7;

        std::vector<float> xb((size_t)nb * (size_t)d);
        for (size_t i = 0; i < xb.size(); ++i) {
            xb[i] = seed[i % seed.size()] + (float)(i % d) * 0.001f;
        }

        npu.reserve(nb, stream);
        ASSERT_EQ(npu.getNumBlocks(), (size_t)2);
        ASSERT_EQ(npu.getNormBlockCount(), (size_t)2);
        ASSERT_TRUE(npu.hasNormBlock(0));
        ASSERT_TRUE(npu.hasNormBlock(1));
        EXPECT_EQ(npu.getNormBlockSize(0), (size_t)blockSize);
        EXPECT_EQ(npu.getNormBlockSize(1), (size_t)7);

        npu.add(xb.data(), nb, stream);
        EXPECT_EQ(npu.getSize(), nb);
        ASSERT_EQ(npu.getNormBlockCount(), (size_t)2);
        EXPECT_EQ(npu.getNormBlockSize(0), (size_t)blockSize);
        EXPECT_EQ(npu.getNormBlockSize(1), (size_t)7);
    };

    auto checkIpState = [&](bool useFloat16) {
        faiss::npu::FlatIndex npu(
                resources.get(),
                d,
                useFloat16,
                faiss::npu::MemorySpace::Device,
                faiss::METRIC_INNER_PRODUCT);
        const faiss::idx_t blockSize = npu.getBlockSize();
        const faiss::idx_t nb = blockSize + 7;

        std::vector<float> xb((size_t)nb * (size_t)d);
        for (size_t i = 0; i < xb.size(); ++i) {
            xb[i] = seed[i % seed.size()] - (float)(i % d) * 0.002f;
        }

        npu.reserve(nb, stream);
        ASSERT_EQ(npu.getNumBlocks(), (size_t)2);
        EXPECT_EQ(npu.getNormBlockCount(), (size_t)0);

        npu.add(xb.data(), nb, stream);
        EXPECT_EQ(npu.getSize(), nb);
        EXPECT_EQ(npu.getNormBlockCount(), (size_t)0);
    };

    checkL2State(true);
    checkIpState(true);
    checkL2State(false);
    checkIpState(false);
}

TEST(TestNpuFlat, ImplInt8FlatIndex_ReconstructReturnsStoredCodes) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    resources->initializeForDevice(0);
    auto stream = resources->getDefaultStream(0);

    const int d = 64;
    faiss::npu::Int8FlatIndex npu(
            resources.get(), d, faiss::npu::MemorySpace::Device);
    EXPECT_EQ(npu.getDim(), d);
    const faiss::idx_t blockSize = npu.getBlockSize();
    const faiss::idx_t nb = blockSize + 5;
    std::vector<int8_t> xb = makeInt8Vecs(nb, d);

    npu.add(xb.data(), nb, stream);
    ASSERT_EQ(npu.getSize(), nb);

    EXPECT_NO_THROW(npu.reconstruct(0, 0, nullptr, stream));
    EXPECT_NO_THROW(npu.reconstruct_batch(0, nullptr, nullptr, stream));

    const faiss::idx_t start = blockSize - 2;
    const faiss::idx_t nrec = 6;
    std::vector<float> out((size_t)nrec * (size_t)d);
    npu.reconstruct(start, nrec, out.data(), stream);
    expectInt8CodesAsFloat(xb, start, nrec, d, out);

    std::vector<faiss::idx_t> keys = {0, blockSize - 1, blockSize, nb - 1};
    std::vector<float> outBatch(keys.size() * (size_t)d);
    npu.reconstruct_batch(
            (faiss::idx_t)keys.size(), keys.data(), outBatch.data(), stream);
    expectInt8KeysAsFloat(xb, keys, d, outBatch);
}

// Argument validation for the internal INT8 impl: constructor guards on
// resources and dimension, zero-sized no-ops, reserve-before-add ordering,
// and the full reconstruct/reconstruct_batch argument matrix. Every rejected
// call must fail before an ACL tensor is built or a kernel is launched, and
// must leave the stored codes and logical size untouched.
TEST(TestNpuFlat, ImplInt8FlatIndex_ValidatesArgumentsBeforeKernels) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = initializeTestResources(res);
    auto stream = resources->getDefaultStream(0);

    // INT8 kernels require dimensions of at least 64 and a multiple of 32.
    // Upstream construction requires non-null resources.
    EXPECT_FAISS_THROW(Int8FlatIndex(resources.get(), 32, MemorySpace::Device));
    EXPECT_FAISS_THROW(Int8FlatIndex(resources.get(), 63, MemorySpace::Device));
    EXPECT_FAISS_THROW(Int8FlatIndex(resources.get(), 65, MemorySpace::Device));

    constexpr int d = 64;
    constexpr idx_t nb = 10;
    Int8FlatIndex npu(resources.get(), d, MemorySpace::Device);
    EXPECT_EQ(npu.getDim(), d);
    EXPECT_EQ(npu.getSize(), 0);

    // Empty work is a no-op even when all data/output pointers are null.
    EXPECT_NO_THROW(npu.reserve(0, stream));
    EXPECT_NO_THROW(npu.add(nullptr, 0, stream));
    auto query = [&](idx_t n, int k) {
        npu.query(
                nullptr, nullptr, n, k, METRIC_L2, 0, nullptr, nullptr, stream);
    };
    EXPECT_NO_THROW(query(0, 0));

    // A non-empty search must reject an empty index before constructing ACL
    // tensors or invoking a distance kernel.
    EXPECT_FAISS_THROW(query(1, 1));

    // A null add buffer is rejected after capacity reservation but before any
    // host-to-device copy; the logical size must remain unchanged.
    EXPECT_FAISS_THROW(npu.add(nullptr, 1, stream));
    EXPECT_EQ(npu.getSize(), 0);

    // Reserving spare capacity up front must not change the logical size.
    const std::vector<int8_t> codes = makeInt8Vecs(nb, d);
    npu.reserve(2 * nb, stream);
    EXPECT_EQ(npu.getSize(), 0);
    npu.add(codes.data(), nb, stream);
    ASSERT_EQ(npu.getSize(), nb);
    EXPECT_EQ(npu.getSize(), nb);

    std::vector<float> rec(static_cast<size_t>(nb) * d);
    EXPECT_NO_THROW(npu.reconstruct(0, 0, rec.data(), stream));
    EXPECT_NO_THROW(npu.reconstruct(0, 5, rec.data(), stream));
    EXPECT_NO_THROW(npu.reconstruct(5, 5, rec.data(), stream));
    // Upstream reconstruction requires a valid logical range and output.
    // Missing allocated blocks are explicitly checked below.

    const std::vector<idx_t> keys = {1, 3, 5, 7, 9};
    EXPECT_NO_THROW(npu.reconstruct_batch(0, keys.data(), rec.data(), stream));
    EXPECT_NO_THROW(npu.reconstruct_batch(5, keys.data(), rec.data(), stream));

    // The first key past the allocated block storage is rejected by both
    // reconstruction entry points.
    const idx_t firstUnallocated =
            npu.getBlockSize() * (idx_t)npu.getNumBlocks();
    EXPECT_FAISS_THROW(
            npu.reconstruct(firstUnallocated, 1, rec.data(), stream));
    EXPECT_FAISS_THROW(
            npu.reconstruct_batch(1, &firstUnallocated, rec.data(), stream));

    npu.reset();
    EXPECT_EQ(npu.getSize(), 0);
    EXPECT_EQ(npu.getNumBlocks(), 0U);
}

// ---------------------------------------------------------------------------
// Public wrapper tests: faiss::npu::NpuIndexFlat
// ---------------------------------------------------------------------------

// Host-only wrapper contracts that must hold before any device is touched:
// the index-kind helpers accept CPU and null pointers, and the NpuIndexFlat
// constructor rejects null resources rather than dereferencing a device id.
TEST(TestNpuFlat, NpuIndexUtilitiesRecognizeSupportedCpuIndexWithoutDevice) {
    faiss::IndexFlatL2 cpu(8);

    // IndexFlat has an NPU implementation, but a CPU index is not itself an
    // NPU index. These helpers must remain usable before any device setup.
    EXPECT_TRUE(isNpuIndexImplemented(&cpu));
    EXPECT_FALSE(isNpuIndex(&cpu));
    EXPECT_EQ(tryCastNpuIndex(&cpu), nullptr);

    EXPECT_FALSE(isNpuIndexImplemented(nullptr));
    EXPECT_FALSE(isNpuIndex(nullptr));
    EXPECT_EQ(tryCastNpuIndex(nullptr), nullptr);

    NpuIndexFlatConfig cfg;
    cfg.device = 0;
    EXPECT_FAISS_THROW(NpuIndexFlatL2(std::shared_ptr<NpuResources>(), 8, cfg));
}

TEST(TestNpuFlat, WrapperNpuIndexFlat_Int8SearchFindsExactVectors) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 64;
    const idx_t nb = 32;
    const idx_t nq = 3;
    const idx_t k = 4;

    std::vector<int8_t> xb = makeInt8Vecs(nb, d);
    StandardNpuResources res;
    NpuIndexFlatConfig cfg;
    cfg.device = 0;
    cfg.storageType = NpuFlatStorageInt8;

    for (bool l2 : {true, false}) {
        SCOPED_TRACE(l2);
        const std::vector<idx_t> queryIds = l2
                ? std::vector<idx_t>{0, 7, nb - 1}
                : std::vector<idx_t>{1, 11, nb - 2};
        std::vector<int8_t> xq((size_t)nq * (size_t)d);
        for (idx_t i = 0; i < nq; ++i) {
            std::copy_n(
                    xb.data() + (size_t)queryIds[(size_t)i] * (size_t)d,
                    d,
                    xq.data() + (size_t)i * (size_t)d);
        }

        std::unique_ptr<NpuIndexFlat> npu;
        if (l2) {
            npu.reset(new NpuIndexFlatL2(res.getResources(), d, cfg));
        } else {
            npu.reset(new NpuIndexFlatIP(res.getResources(), d, cfg));
        }
        npu->add_ex(nb, xb.data(), NumericType::Int8);

        std::vector<float> distances((size_t)nq * (size_t)k);
        std::vector<idx_t> labels((size_t)nq * (size_t)k);
        npu->search_ex(
                nq,
                xq.data(),
                NumericType::Int8,
                k,
                distances.data(),
                labels.data());

        // The INT8 cosine kernel returns cosine similarity scaled by 0.01 to
        // keep the intermediate dot product representable in float16, and
        // ranks by decreasing score instead of increasing distance.
        const float order = l2 ? 1.0f : -1.0f;
        for (idx_t i = 0; i < nq; ++i) {
            const size_t row = (size_t)i * (size_t)k;
            EXPECT_EQ(labels[row], queryIds[(size_t)i]);
            EXPECT_NEAR(distances[row], l2 ? 0.0f : 0.01f, l2 ? 1e-3f : 5e-4f);
            for (idx_t j = 1; j < k; ++j) {
                EXPECT_GE(
                        order * distances[row + (size_t)j],
                        order * distances[row + (size_t)j - 1]);
                EXPECT_GE(labels[row + (size_t)j], 0);
                EXPECT_LT(labels[row + (size_t)j], nb);
            }
        }
    }
}

// INT8 search_ex over a query batch large enough to be paged, plus the
// zero-norm branch of norm preparation on both sides: a zero query vector and
// a zero database vector. Both metrics are swept because only the cosine
// kernel needs the inverse norms.
TEST(TestNpuFlat, WrapperNpuIndexFlat_Int8SearchPagesQueriesAndZeroNorms) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    constexpr int d = 64;
    constexpr idx_t nb = 32;
    constexpr idx_t nq = 49;
    constexpr idx_t k = 1;

    // Database vector 0 is all-zero, so both its squared norm and its inverse
    // cosine norm take the zero-norm path.
    std::vector<int8_t> xb = makeInt8Vecs(nb, d);
    std::fill(xb.begin(), xb.begin() + d, 0);
    std::vector<int8_t> xq(static_cast<size_t>(nq) * d);
    for (idx_t i = 0; i < nq - 1; ++i) {
        std::copy_n(xb.data() + d, d, xq.data() + static_cast<size_t>(i) * d);
    }
    // The last query is zero, exercising the same branch on the query side.
    std::fill(xq.end() - d, xq.end(), 0);

    StandardNpuResources res;
    NpuIndexFlatConfig cfg;
    cfg.device = 0;
    cfg.storageType = NpuFlatStorageInt8;
    for (faiss::MetricType metric : {METRIC_L2, METRIC_INNER_PRODUCT}) {
        SCOPED_TRACE(static_cast<int>(metric));
        NpuIndexFlat npu(res.getResources(), d, metric, cfg);
        npu.add_ex(nb, xb.data(), NumericType::Int8);

        std::vector<float> distances(static_cast<size_t>(nq) * k);
        std::vector<idx_t> labels(static_cast<size_t>(nq) * k, -1);
        ASSERT_NO_THROW(npu.search_ex(
                nq,
                xq.data(),
                NumericType::Int8,
                k,
                distances.data(),
                labels.data()));
        expectLabelsInRange(labels, distances, nb);

        // Zero queries need valid, finite results; inner-product scores may
        // tie.
        NpuIndexFlat pair(res.getResources(), d, metric, cfg);
        pair.add_ex(2, xb.data(), NumericType::Int8);
        float distance = 0.0f;
        idx_t label = -1;
        EXPECT_NO_THROW(pair.search_ex(
                1,
                xq.data() + static_cast<size_t>(nq - 1) * d,
                NumericType::Int8,
                1,
                &distance,
                &label));
        if (metric == METRIC_L2) {
            EXPECT_EQ(label, 0);
        } else {
            EXPECT_GE(label, 0);
            EXPECT_LT(label, 2);
        }
        EXPECT_TRUE(std::isfinite(distance));
    }
}

TEST(TestNpuFlat, WrapperNpuIndexFlat_Int8SearchValidatesArguments) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 64;
    const auto int8 = NumericType::Int8;
    std::vector<int8_t> xb = makeInt8Vecs(1, d);
    std::vector<float> distances(1);
    std::vector<idx_t> labels(1);
    float* dist = distances.data();
    idx_t* lab = labels.data();

    StandardNpuResources res;
    NpuIndexFlatConfig cfg;
    cfg.device = 0;
    cfg.storageType = NpuFlatStorageInt8;
    NpuIndexFlatL2 npu(res.getResources(), d, cfg);

    EXPECT_NO_THROW(npu.search_ex(0, nullptr, int8, 1, nullptr, nullptr));
    EXPECT_FAISS_THROW(npu.search_ex(-1, nullptr, int8, 1, nullptr, nullptr));
    EXPECT_FAISS_THROW(npu.search_ex(1, nullptr, int8, 0, nullptr, nullptr));
    // Querying an index that has no vectors returns sentinel results instead
    // of throwing: labels are -1 and distances take the extremum of the
    // metric, matching the CPU IndexFlat heap_heapify initial values.
    EXPECT_NO_THROW(npu.search_ex(1, xb.data(), int8, 1, dist, lab));
    EXPECT_EQ(labels[0], -1);
    EXPECT_FLOAT_EQ(distances[0], std::numeric_limits<float>::max());

    npu.is_trained = false;
    EXPECT_FAISS_THROW(npu.add_ex(1, xb.data(), int8));
    npu.is_trained = true;
    EXPECT_NO_THROW(npu.add_ex(0, xb.data(), int8));
    EXPECT_FAISS_THROW(npu.add_ex(-1, xb.data(), int8));
    EXPECT_FAISS_THROW(npu.add_ex(1, nullptr, int8));
    npu.add_ex(1, xb.data(), int8);
    EXPECT_FAISS_THROW(npu.add_ex(1, xb.data(), NumericType::Float16));
    EXPECT_FAISS_THROW(
            npu.search_ex(1, xb.data(), NumericType::Float16, 1, dist, lab));
    EXPECT_FAISS_THROW(npu.search_ex(1, nullptr, int8, 1, dist, lab));
    EXPECT_FAISS_THROW(npu.search_ex(1, xb.data(), int8, -1, dist, lab));
    EXPECT_FAISS_THROW(npu.search_ex(1, xb.data(), int8, 1, nullptr, lab));
    EXPECT_FAISS_THROW(npu.search_ex(1, xb.data(), int8, 1, dist, nullptr));

    faiss::SearchParameters params;
    EXPECT_FAISS_THROW(
            npu.search_ex(1, xb.data(), int8, 1, dist, lab, &params));
}

// Searching an index with no vectors must not throw and must fill every one of
// the n * k output slots (not just the first row): labels are set to -1 and
// distances to the extremum of the metric, i.e. FLT_MAX for METRIC_L2 and
// -FLT_MAX for METRIC_INNER_PRODUCT.
TEST(TestNpuFlat, WrapperNpuIndexFlat_EmptySearchReturnsSentinelResults) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 64;
    constexpr idx_t n = 2;
    constexpr idx_t k = 5;
    const size_t total = static_cast<size_t>(n) * static_cast<size_t>(k);
    std::vector<float> xq(
            static_cast<size_t>(n) * static_cast<size_t>(d), 0.25f);

    StandardNpuResources res;
    for (auto metric : {METRIC_L2, METRIC_INNER_PRODUCT}) {
        const char* metricName =
                metric == METRIC_L2 ? "METRIC_L2" : "METRIC_INNER_PRODUCT";
        SCOPED_TRACE(metricName);

        NpuIndexFlatConfig cfg;
        cfg.device = 0;
        cfg.storageType = NpuFlatStorageFloat16;
        NpuIndexFlat npu(res.getResources(), d, metric, cfg);
        ASSERT_EQ(npu.ntotal, 0);

        std::vector<float> distances(total, 123.0f);
        std::vector<idx_t> labels(total, 123);
        EXPECT_NO_THROW(
                npu.search(n, xq.data(), k, distances.data(), labels.data()));

        const float neutral = metric == METRIC_INNER_PRODUCT
                ? std::numeric_limits<float>::lowest()
                : std::numeric_limits<float>::max();
        for (size_t i = 0; i < total; ++i) {
            EXPECT_EQ(labels[i], -1);
            EXPECT_FLOAT_EQ(distances[i], neutral);
        }
    }
}

// The INT8 entry point used to throw "cannot search empty INT8 Flat index"
// before reaching the distance kernel; it must now return the same sentinel
// values as the float16 path above.
TEST(TestNpuFlat, WrapperNpuIndexFlat_EmptyInt8SearchReturnsSentinelResults) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 64;
    constexpr idx_t n = 2;
    constexpr idx_t k = 5;
    const auto int8 = NumericType::Int8;
    const size_t total = static_cast<size_t>(n) * static_cast<size_t>(k);
    std::vector<int8_t> xb = makeInt8Vecs(n, d);

    StandardNpuResources res;
    for (auto metric : {METRIC_L2, METRIC_INNER_PRODUCT}) {
        const char* metricName =
                metric == METRIC_L2 ? "METRIC_L2" : "METRIC_INNER_PRODUCT";
        SCOPED_TRACE(metricName);

        NpuIndexFlatConfig cfg;
        cfg.device = 0;
        cfg.storageType = NpuFlatStorageInt8;
        NpuIndexFlat npu(res.getResources(), d, metric, cfg);
        ASSERT_EQ(npu.ntotal, 0);

        std::vector<float> distances(total, 123.0f);
        std::vector<idx_t> labels(total, 123);
        EXPECT_NO_THROW(npu.search_ex(
                n, xb.data(), int8, k, distances.data(), labels.data()));

        const float neutral = metric == METRIC_INNER_PRODUCT
                ? std::numeric_limits<float>::lowest()
                : std::numeric_limits<float>::max();
        for (size_t i = 0; i < total; ++i) {
            EXPECT_EQ(labels[i], -1);
            EXPECT_FLOAT_EQ(distances[i], neutral);
        }
    }
}

// k > ntotal must leave the extra slots at label -1 with the metric neutral
// distance, like CPU IndexFlat. The device top-k uses UINT32_MAX for empty
// slots, so the wrapper has to normalize it.
TEST(TestNpuFlat,
     WrapperNpuIndexFlat_SearchKGreaterThanNtotalUsesSentinelSlots) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 8;
    constexpr idx_t nb = 3;
    constexpr idx_t k = 6;

    StandardNpuResources res;
    for (auto metric : {METRIC_L2, METRIC_INNER_PRODUCT}) {
        SCOPED_TRACE(
                metric == METRIC_L2 ? "METRIC_L2" : "METRIC_INNER_PRODUCT");
        NpuIndexFlatConfig cfg;
        cfg.device = 0;
        NpuIndexFlat npu(res.getResources(), d, metric, cfg);

        std::vector<float> xb(static_cast<size_t>(nb) * d);
        for (size_t i = 0; i < xb.size(); ++i) {
            xb[i] = 0.1f * static_cast<float>(i + 1);
        }
        npu.add(nb, xb.data());

        std::vector<float> xq(d, 0.05f);
        std::vector<float> distances(k, 123.0f);
        std::vector<idx_t> labels(k, 123);
        EXPECT_NO_THROW(
                npu.search(1, xq.data(), k, distances.data(), labels.data()));

        const float neutral = metric == METRIC_INNER_PRODUCT
                ? std::numeric_limits<float>::lowest()
                : std::numeric_limits<float>::max();
        for (idx_t i = 0; i < nb; ++i) {
            EXPECT_GE(labels[i], 0);
            EXPECT_LT(labels[i], nb);
        }
        for (idx_t i = nb; i < k; ++i) {
            EXPECT_EQ(labels[i], -1);
            EXPECT_EQ(distances[i], neutral);
        }
    }
}

TEST(TestNpuFlat,
     WrapperNpuIndexFlat_Int8SearchKGreaterThanNtotalUsesSentinelSlots) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 64;
    constexpr idx_t nb = 3;
    constexpr idx_t k = 6;

    StandardNpuResources res;
    for (auto metric : {METRIC_L2, METRIC_INNER_PRODUCT}) {
        SCOPED_TRACE(
                metric == METRIC_L2 ? "METRIC_L2" : "METRIC_INNER_PRODUCT");
        NpuIndexFlatConfig cfg;
        cfg.device = 0;
        cfg.storageType = NpuFlatStorageInt8;
        NpuIndexFlat npu(res.getResources(), d, metric, cfg);

        std::vector<int8_t> xb = makeInt8Vecs(nb, d);
        npu.add_ex(nb, xb.data(), NumericType::Int8);

        std::vector<int8_t> xq = makeInt8Vecs(1, d);
        std::vector<float> distances(k, 123.0f);
        std::vector<idx_t> labels(k, 123);
        EXPECT_NO_THROW(npu.search_ex(
                1,
                xq.data(),
                NumericType::Int8,
                k,
                distances.data(),
                labels.data()));

        const float neutral = metric == METRIC_INNER_PRODUCT
                ? std::numeric_limits<float>::lowest()
                : std::numeric_limits<float>::max();
        for (idx_t i = 0; i < nb; ++i) {
            EXPECT_GE(labels[i], 0);
            EXPECT_LT(labels[i], nb);
        }
        for (idx_t i = nb; i < k; ++i) {
            EXPECT_EQ(labels[i], -1);
            EXPECT_EQ(distances[i], neutral);
        }
    }
}

// ---------------------------------------------------------------------------
// Public wrapper tests: faiss::npu::NpuIndexFlat
// ---------------------------------------------------------------------------

TEST(TestNpuFlat, WrapperNpuIndexFlat_RejectsFloat32Storage) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();

    // Float32 storage is not implemented on the search path (it would be
    // fetched as fp16 and crash), so the whole storage type is rejected.
    NpuIndexFlatConfig cfg;
    cfg.device = 0;
    cfg.storageType = static_cast<NpuFlatStorageType>(2);

    EXPECT_FAISS_THROW(NpuIndexFlatL2(resources, 8, cfg));
}

// copyFrom/copyTo contracts on the public wrapper: mismatched-dimension peers
// are rejected, an empty CPU index round-trips, a populated
// one transfers its values, and an INT8-storage index refuses float ingest.
TEST(TestNpuFlat,
     WrapperNpuIndexFlat_CopyContractsValidateMetricsAndDimensions) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    NpuIndexFlatConfig cfg;
    NpuIndexFlatL2 npu(res.getResources(), 8, cfg);
    // Non-null peers are a precondition of the unmodified upstream entries.
    faiss::IndexFlatL2 wrongDimension(4);
    EXPECT_FAISS_THROW(npu.copyFrom(&wrongDimension));

    faiss::IndexFlatL2 empty(8);
    ASSERT_NO_THROW(npu.copyFrom(&empty));
    EXPECT_EQ(npu.ntotal, 0);
    faiss::IndexFlatL2 copy(8);
    ASSERT_NO_THROW(npu.copyTo(&copy));
    EXPECT_EQ(copy.ntotal, 0);
    EXPECT_FAISS_THROW(npu.copyTo(&wrongDimension));

    const std::vector<float> value(8, 1.0f);
    npu.add(1, value.data());
    ASSERT_NO_THROW(npu.copyTo(&copy));
    EXPECT_EQ(copy.ntotal, 1);
    EXPECT_EQ(copy.get_xb()[0], 1.0f);

    // An INT8-storage index cannot ingest a float CPU index, and the failed
    // copy must leave it empty.
    NpuIndexFlatConfig int8Config;
    int8Config.storageType = NpuFlatStorageInt8;
    NpuIndexFlatL2 int8Index(res.getResources(), 64, int8Config);
    faiss::IndexFlatL2 cpuIndex(64);
    const std::vector<float> wide(64, 1.0f);
    cpuIndex.add(1, wide.data());
    EXPECT_FAISS_THROW(int8Index.copyFrom(&cpuIndex));
    EXPECT_EQ(int8Index.ntotal, 0);
}

// Host-only argument validation for DataCast: an explicit host source or
// destination and an unsupported source type must all be rejected without
// touching a device, so this test must never be skipped.
TEST(TestNpuFlat, DataCastRejectsInvalidHostContracts) {
    faiss::npu::DataCastParams params{};
    params.srcPtr = nullptr;
    params.srcType = ACL_FLOAT;
    params.dstPtr = nullptr;
    params.dstType = ACL_FLOAT16;
    params.length = 0;

    params.isSrcHost = true;
    params.isDstHost = true;
    EXPECT_EQ(DataCast::cast(nullptr, params), ACL_ERROR_INVALID_PARAM);

    params.isDstHost = true;
    params.isSrcHost = false;
    EXPECT_EQ(DataCast::cast(nullptr, params), ACL_ERROR_INVALID_PARAM);

    params.isDstHost = false;
    params.isSrcHost = true;
    params.srcType = ACL_INT32;
    EXPECT_EQ(DataCast::cast(nullptr, params), ACL_ERROR_INVALID_PARAM);
}

// Device-backed DataCast contracts: mismatched tensor extents throw, matching
// device-to-device casts succeed, and host-to-device casts work from both
// Float32 and Float16 sources.
TEST(TestNpuFlat, DataCastValidatesExplicitHostAndTensorContracts) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();
    StandardNpuResources res;
    auto resources = initializeTestResources(res);
    auto stream = resources->getDefaultStream(0);
    const auto alloc = makeDevAlloc(AllocType::Other, stream);
    DeviceTensor<float, 1, true> source(resources.get(), alloc, {4});
    DeviceTensor<Half, 1, true> destination(resources.get(), alloc, {3});
    EXPECT_FAISS_THROW(DataCast::cast(stream, source, destination));

    // Test valid device-to-device cast with matching sizes
    DeviceTensor<Half, 1, true> dstMatch(resources.get(), alloc, {4});
    EXPECT_EQ(DataCast::cast(stream, source, dstMatch), ACL_SUCCESS);

    // Test host-to-device with Float32 source
    std::vector<float> hostFloat = {1.0f, 2.0f, 3.0f, 4.0f};
    DataCastParams hostFloatParams{};
    hostFloatParams.srcPtr = hostFloat.data();
    hostFloatParams.srcType = ACL_FLOAT;
    hostFloatParams.isSrcHost = true;
    hostFloatParams.dstPtr = dstMatch.data();
    hostFloatParams.dstType = ACL_FLOAT16;
    hostFloatParams.isDstHost = false;
    hostFloatParams.length = 4;
    EXPECT_EQ(DataCast::cast(stream, hostFloatParams), ACL_SUCCESS);

    // Test host-to-device with Float16 source
    std::vector<uint16_t> hostHalf = {0x3c00, 0x4000, 0x4200, 0x4400};
    DataCastParams hostHalfParams{};
    hostHalfParams.srcPtr = hostHalf.data();
    hostHalfParams.srcType = ACL_FLOAT16;
    hostHalfParams.isSrcHost = true;
    hostHalfParams.dstPtr = source.data();
    hostHalfParams.dstType = ACL_FLOAT;
    hostHalfParams.isDstHost = false;
    hostHalfParams.length = 4;
    EXPECT_EQ(DataCast::cast(stream, hostHalfParams), ACL_SUCCESS);
}

TEST(TestNpuFlat, WrapperNpuIndexFlat_ValidatesInputs) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();

    NpuIndexFlatConfig cfg;
    cfg.device = 0;

    NpuIndexFlatL2 npu(resources, 8, cfg);

    EXPECT_THROW(
            npu.add(1, static_cast<const float*>(nullptr)),
            faiss::FaissException);
    EXPECT_THROW(
            npu.add((faiss::idx_t)-1, (const float*)0x1),
            faiss::FaissException);
}

// End-to-end exercise of the NpuIndex base operations through the public
// wrapper (train, add, assign, search_and_reconstruct, residuals) together
// with the argument validation those same entry points must enforce.
TEST(TestNpuFlat, WrapperNpuIndexFlat_ExercisesNpuIndexBaseOperations) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    constexpr int d = 16;
    constexpr idx_t nb = 8;
    constexpr idx_t nq = 2;
    const std::vector<idx_t> queryIds = {6, 2};

    std::vector<float> xb((size_t)nb * (size_t)d, 0.0f);
    for (idx_t i = 0; i < nb; ++i) {
        xb[(size_t)i * (size_t)d + (size_t)i] = 1.0f;
    }
    std::vector<float> xq((size_t)nq * (size_t)d);
    for (idx_t i = 0; i < nq; ++i) {
        std::copy_n(
                xb.data() + (size_t)queryIds[(size_t)i] * (size_t)d,
                d,
                xq.data() + (size_t)i * (size_t)d);
    }

    StandardNpuResources res;
    NpuIndexFlatConfig cfg;
    NpuIndexFlatL2 npu(res.getResources(), d, cfg);
    EXPECT_NO_THROW(npu.train(0, nullptr));
    EXPECT_EQ(npu.getNumVecs(), (size_t)0);

    // Exercise the public add path; generic NpuIndex dispatch is covered by
    // the capturing-index contract test above.
    npu.add(nb, xb.data());
    EXPECT_EQ(npu.getNumVecs(), static_cast<size_t>(nb));

    EXPECT_EQ(tryCastNpuIndex(&npu), static_cast<NpuIndex*>(&npu));
    EXPECT_TRUE(isNpuIndex(&npu));
    EXPECT_FALSE(isNpuIndexImplemented(&npu));

    // Force the CPU-query paging path without increasing the data size.
    npu.setMinPagingSize(1);
    EXPECT_EQ(npu.getMinPagingSize(), (size_t)1);
    std::vector<idx_t> assigned((size_t)nq);
    npu.assign(nq, xq.data(), assigned.data(), 1);
    EXPECT_EQ(assigned, queryIds);

    // Restore the non-paged path and verify that search-and-reconstruct
    // returns both the expected labels and their stored vectors.
    npu.setMinPagingSize(std::numeric_limits<size_t>::max());
    std::vector<float> distances((size_t)nq);
    std::vector<idx_t> labels((size_t)nq);
    std::vector<float> recons((size_t)nq * (size_t)d);
    npu.search_and_reconstruct(
            nq, xq.data(), 1, distances.data(), labels.data(), recons.data());
    EXPECT_EQ(labels, queryIds);
    EXPECT_EQ(recons, xq);

    std::vector<float> residual((size_t)d);
    idx_t key = 0;
    EXPECT_NO_THROW(npu.compute_residual(xq.data(), residual.data(), key));
    EXPECT_NO_THROW(
            npu.compute_residual_n(1, xq.data(), residual.data(), &key));
    // compute_residual returns x - reconstruct(key).
    EXPECT_FLOAT_EQ(residual[0], xq[0] - xb[0]);
    EXPECT_FLOAT_EQ(residual[6], xq[6] - xb[6]);

    // A zero-k assignment is rejected.
    EXPECT_FAISS_THROW(npu.assign(1, nullptr, nullptr, 0));
    EXPECT_FAISS_THROW(
            npu.search(1, nullptr, 1, distances.data(), labels.data()));
    EXPECT_FAISS_THROW(npu.search(1, xq.data(), 1, nullptr, labels.data()));
    EXPECT_FAISS_THROW(npu.search(1, xq.data(), 1, distances.data(), nullptr));
    EXPECT_FAISS_THROW(npu.assign(1, nullptr, labels.data(), 1));
    EXPECT_FAISS_THROW(npu.assign(1, xq.data(), nullptr, 1));

    // An untrained index rejects even zero-sized search and assign calls.
    npu.is_trained = false;
    EXPECT_FAISS_THROW(npu.search(0, nullptr, 1, nullptr, nullptr));
    EXPECT_FAISS_THROW(npu.assign(0, nullptr, nullptr, 1));
}

TEST(TestNpuFlat, WrapperNpuIndexFlat_AddZeroIsNoopEvenWithNull) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();

    NpuIndexFlatConfig cfg;
    cfg.device = 0;

    NpuIndexFlatL2 npu(resources, 8, cfg);
    ASSERT_EQ(npu.ntotal, 0);
    EXPECT_NO_THROW(npu.add(0, static_cast<const float*>(nullptr)));
    EXPECT_EQ(npu.ntotal, 0);
}

TEST(TestNpuFlat, WrapperNpuIndexFlat_AddRequiresTrained) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();

    NpuIndexFlatConfig cfg;
    cfg.device = 0;

    NpuIndexFlatL2 npu(resources, 8, cfg);
    npu.is_trained = false;

    std::vector<float> xb(8);
    EXPECT_THROW(npu.add(1, xb.data()), faiss::FaissException);
}

TEST(TestNpuFlat, WrapperNpuIndexFlat_AddWithIdsNotSupported) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();

    NpuIndexFlatConfig cfg;
    cfg.device = 0;

    NpuIndexFlatL2 npu(resources, 8, cfg);

    std::vector<float> xb(8);
    faiss::idx_t id = 123;
    EXPECT_THROW(npu.add_with_ids(1, xb.data(), &id), faiss::FaissException);
}

TEST(TestNpuFlat, WrapperNpuIndexFlat_AddLargePagesButIsCorrect) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    // Large enough to trigger paging by vector-count threshold
    // (kAddVecSize=512k in NpuIndex.cpp), but still small memory footprint.
    const int d = 1;
    const faiss::idx_t nb = (faiss::idx_t)512 * 1024 + 123;

    std::vector<float> xb((size_t)nb * (size_t)d);
    for (faiss::idx_t i = 0; i < nb; ++i) {
        xb[(size_t)i] = (float)i * 0.01f;
    }
    std::vector<float> xbQ = quantizeDbToFp16RoundTrip(xb);

    StandardNpuResources res;
    auto resources = res.getResources();

    NpuIndexFlatConfig cfg;
    cfg.device = 0;

    NpuIndexFlatL2 npu(resources, d, cfg);
    npu.add(nb, xb.data());
    ASSERT_EQ(npu.ntotal, nb);

    // Spot-check reconstruction (first, a middle element, last).
    std::vector<float> rec((size_t)3 * (size_t)d);
    npu.reconstruct_n(0, 1, rec.data() + 0 * (size_t)d);
    npu.reconstruct_n(nb / 2, 1, rec.data() + 1 * (size_t)d);
    npu.reconstruct_n(nb - 1, 1, rec.data() + 2 * (size_t)d);
    for (int j = 0; j < d; ++j) {
        EXPECT_NEAR(
                rec[0 * (size_t)d + (size_t)j],
                xbQ[0 * (size_t)d + (size_t)j],
                1e-6f);
    }
    for (int j = 0; j < d; ++j) {
        EXPECT_NEAR(
                rec[1 * (size_t)d + (size_t)j],
                xbQ[(size_t)(nb / 2) * (size_t)d + (size_t)j],
                1e-6f);
    }
    for (int j = 0; j < d; ++j) {
        EXPECT_NEAR(
                rec[2 * (size_t)d + (size_t)j],
                xbQ[(size_t)(nb - 1) * (size_t)d + (size_t)j],
                1e-6f);
    }
}

TEST(TestNpuFlat, WrapperNpuIndexFlat_AddMultipleTimesResetReconstructCopyTo) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 16;
    const int nb = 40;

    std::vector<float> xb((size_t)nb * (size_t)d);
    for (int i = 0; i < nb; ++i) {
        for (int j = 0; j < d; ++j) {
            xb[(size_t)i * d + j] = (float)(i * 0.1 + j * 0.01);
        }
    }

    StandardNpuResources res;
    auto resources = res.getResources();

    NpuIndexFlatConfig cfg;
    cfg.device = 0;

    NpuIndexFlatL2 npu(resources, d, cfg);
    ASSERT_TRUE(npu.getResources() != nullptr);
    EXPECT_EQ(npu.getDevice(), 0);

    // Multi-add
    npu.add(10, xb.data());
    npu.add(nb - 10, xb.data() + (size_t)10 * (size_t)d);
    ASSERT_EQ(npu.ntotal, nb);

    // Reconstruct single
    std::vector<float> xbQ = quantizeDbToFp16RoundTrip(xb);
    std::vector<float> rec((size_t)d);
    npu.reconstruct(0, rec.data());
    for (int j = 0; j < d; ++j) {
        EXPECT_NEAR(rec[(size_t)j], xbQ[(size_t)j], 1e-6f);
    }

    // Reconstruct range
    std::vector<float> recAll((size_t)nb * (size_t)d);
    npu.reconstruct_n(0, nb, recAll.data());
    for (size_t i = 0; i < recAll.size(); ++i) {
        EXPECT_NEAR(recAll[i], xbQ[i], 1e-6f);
    }

    // copyTo CPU index
    faiss::IndexFlatL2 cpuOut(d);
    npu.copyTo(&cpuOut);
    ASSERT_EQ(cpuOut.ntotal, nb);
}

TEST(TestNpuFlat, WrapperNpuIndexFlat_CopyFromCpuIndex) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 8;
    const int nb = 25;

    std::vector<float> xb((size_t)nb * (size_t)d);
    for (int i = 0; i < nb; ++i) {
        for (int j = 0; j < d; ++j) {
            xb[(size_t)i * d + j] = (float)(i + j * 0.001);
        }
    }
    std::vector<float> xbQ = quantizeDbToFp16RoundTrip(xb);

    faiss::IndexFlatL2 cpu(d);
    cpu.add(nb, xbQ.data());

    StandardNpuResources res;
    auto resources = res.getResources();

    NpuIndexFlatConfig cfg;
    cfg.device = 0;

    NpuIndexFlatL2 npu(resources, d, cfg);
    npu.copyFrom(&cpu);
    ASSERT_EQ(npu.ntotal, nb);

    std::vector<float> rec((size_t)nb * (size_t)d);
    npu.reconstruct_n(0, nb, rec.data());
    constexpr float kEps = 1e-6f;
    for (size_t i = 0; i < rec.size(); ++i) {
        EXPECT_NEAR(rec[i], xbQ[i], kEps);
    }
}

TEST(TestNpuFlat, WrapperNpuIndexFlat_ReconstructBatchMatchesAdded) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 16;
    const int nb = 50;

    std::vector<float> xb((size_t)nb * (size_t)d);
    for (int i = 0; i < nb; ++i) {
        for (int j = 0; j < d; ++j) {
            xb[(size_t)i * (size_t)d + (size_t)j] =
                    (float)(i * 0.01 + j * 0.001);
        }
    }

    // Reference is fp16 round-trip of database values (matches storage).
    std::vector<float> xbQ = quantizeDbToFp16RoundTrip(xb);

    StandardNpuResources res;
    auto resources = res.getResources();

    NpuIndexFlatConfig cfg;
    cfg.device = 0;

    NpuIndexFlatL2 npu(resources, d, cfg);
    npu.add(nb, xb.data());

    // Keys in a non-trivial order
    std::vector<faiss::idx_t> keys(nb);
    for (int i = 0; i < nb; ++i) {
        keys[(size_t)i] = i;
    }
    std::reverse(keys.begin(), keys.end());

    std::vector<float> out((size_t)nb * (size_t)d);
    npu.reconstruct_batch(nb, keys.data(), out.data());

    constexpr float kEps = 1e-6f;
    for (int i = 0; i < nb; ++i) {
        int key = (int)keys[(size_t)i];
        const float* ref = xbQ.data() + (size_t)key * (size_t)d;
        const float* got = out.data() + (size_t)i * (size_t)d;
        for (int j = 0; j < d; ++j) {
            EXPECT_NEAR(got[(size_t)j], ref[(size_t)j], kEps)
                    << "i=" << i << " key=" << key << " j=" << j;
        }
    }
}

TEST(TestNpuFlat, WrapperNpuIndexFlat_Int8ReconstructUsesAddExCodes) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 64;
    const int nb = 12;

    StandardNpuResources res;
    auto resources = res.getResources();

    NpuIndexFlatConfig cfg;
    cfg.device = 0;

    NpuIndexFlatL2 npu(resources, d, cfg);
    std::vector<int8_t> xb = makeInt8Vecs(nb, d);
    npu.add_ex(nb, xb.data(), faiss::NumericType::Int8);
    ASSERT_EQ(npu.ntotal, nb);

    std::vector<float> one((size_t)d);
    npu.reconstruct(3, one.data());
    expectInt8CodesAsFloat(xb, 3, 1, d, one);

    std::vector<float> range(4 * (size_t)d);
    npu.reconstruct_n(2, 4, range.data());
    expectInt8CodesAsFloat(xb, 2, 4, d, range);

    std::vector<faiss::idx_t> keys = {5, 1, 9};
    std::vector<float> batch(keys.size() * (size_t)d);
    npu.reconstruct_batch((faiss::idx_t)keys.size(), keys.data(), batch.data());
    expectInt8KeysAsFloat(xb, keys, d, batch);
}

TEST(TestNpuFlat, WrapperNpuIndexFlat_Int8StorageRequiresAddEx) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 64;
    const int nb = 4;

    StandardNpuResources res;
    auto resources = res.getResources();

    NpuIndexFlatConfig cfg;
    cfg.device = 0;
    cfg.storageType = NpuFlatStorageInt8;

    NpuIndexFlatL2 npu(resources, d, cfg);
    std::vector<float> xf((size_t)nb * (size_t)d, 1.0f);
    EXPECT_THROW(npu.add(nb, xf.data()), faiss::FaissException);

    std::vector<int8_t> xb = makeInt8Vecs(nb, d);
    EXPECT_NO_THROW(npu.add_ex(nb, xb.data(), faiss::NumericType::Int8));
    ASSERT_EQ(npu.ntotal, nb);

    std::vector<float> rec((size_t)d);
    npu.reconstruct(0, rec.data());
    expectInt8CodesAsFloat(xb, 0, 1, d, rec);
}

TEST(TestNpuFlat, WrapperNpuIndexFlat_Int8RejectsFloatApisAfterAddEx) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 64;

    StandardNpuResources res;
    auto resources = res.getResources();

    NpuIndexFlatConfig cfg;
    cfg.device = 0;

    NpuIndexFlatL2 npu(resources, d, cfg);
    std::vector<int8_t> xb = makeInt8Vecs(1, d);
    npu.add_ex(1, xb.data(), faiss::NumericType::Int8);

    std::vector<float> xf((size_t)d, 1.0f);
    EXPECT_THROW(npu.add(1, xf.data()), faiss::FaissException);

    std::vector<float> distances(1);
    std::vector<faiss::idx_t> labels(1);
    EXPECT_THROW(
            npu.search(1, xf.data(), 1, distances.data(), labels.data()),
            faiss::FaissException);
}

TEST(TestNpuFlat, WrapperNpuIndexFlat_ResetAllowsSwitchingNumericType) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 64;

    StandardNpuResources res;
    auto resources = res.getResources();

    NpuIndexFlatConfig cfg;
    cfg.device = 0;

    NpuIndexFlatL2 npu(resources, d, cfg);
    std::vector<int8_t> xb = makeInt8Vecs(1, d);
    npu.add_ex(1, xb.data(), faiss::NumericType::Int8);
    ASSERT_EQ(npu.ntotal, 1);

    npu.reset();
    ASSERT_EQ(npu.ntotal, 0);

    std::vector<float> xf((size_t)d, 1.0f);
    EXPECT_NO_THROW(npu.add(1, xf.data()));
    ASSERT_EQ(npu.ntotal, 1);
    EXPECT_THROW(
            npu.add_ex(1, xb.data(), faiss::NumericType::Int8),
            faiss::FaissException);
}

TEST(TestNpuFlat, WrapperNpuIndexFlat_Int8RequiresSupportedDim) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 16;

    StandardNpuResources res;
    auto resources = res.getResources();

    NpuIndexFlatConfig cfg;
    cfg.device = 0;

    NpuIndexFlatL2 npu(resources, d, cfg);
    std::vector<int8_t> xb = makeInt8Vecs(1, d);
    EXPECT_THROW(
            npu.add_ex(1, xb.data(), faiss::NumericType::Int8),
            faiss::FaissException);

    std::vector<float> xf((size_t)d, 1.0f);
    EXPECT_NO_THROW(npu.add(1, xf.data()));
    EXPECT_EQ(npu.ntotal, 1);
}

TEST(TestNpuFlat, WrapperNpuIndexFlat_AddAndReconstructAcrossBlocks) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 8;

    StandardNpuResources res;
    auto resources = res.getResources();

    NpuIndexFlatConfig cfg;
    cfg.device = 0;

    NpuIndexFlatL2 npu(resources, d, cfg);
    ASSERT_EQ(npu.ntotal, 0);

    // Determine block size at runtime (implementation may tune this).
    ASSERT_NE(npu.getNpuData(), nullptr);
    const faiss::idx_t blockSize = npu.getNpuData()->getBlockSize();
    ASSERT_GT(blockSize, (faiss::idx_t)2);

    // Exercise block-sizing branches (in a blockSize-agnostic way):
    // - first add creates 1 block (n0 <= blockSize)
    // - second add stays within the first block (n0 + n1 <= blockSize)
    // - third add jumps across multiple blocks (always >= 2 blocks total; may
    // reach 3+ blocks when blockSize is small)
    const faiss::idx_t n0 = std::min<faiss::idx_t>(
            100, std::max<faiss::idx_t>(1, blockSize / 2));
    const faiss::idx_t n1 = std::min<faiss::idx_t>(
            10, std::max<faiss::idx_t>(1, blockSize - n0 - 1));
    const faiss::idx_t extraBlocks = (blockSize <= 8192) ? 2 : 1;
    const faiss::idx_t n2 = extraBlocks * blockSize + 5;
    const faiss::idx_t nb = n0 + n1 + n2;

    std::vector<float> xb((size_t)nb * (size_t)d);
    for (faiss::idx_t i = 0; i < nb; ++i) {
        for (int j = 0; j < d; ++j) {
            xb[(size_t)i * (size_t)d + (size_t)j] =
                    (float)(i * 0.01 + j * 0.001);
        }
    }

    // Reference is fp16 round-trip of database values (matches storage).
    std::vector<float> xbQ = quantizeDbToFp16RoundTrip(xb);

    npu.add(n0, xb.data());
    ASSERT_EQ(npu.ntotal, n0);

    // Still within the first block.
    npu.add(n1, xb.data() + (size_t)n0 * (size_t)d);
    ASSERT_EQ(npu.ntotal, n0 + n1);

    // Jump across blocks.
    npu.add(n2, xb.data() + (size_t)(n0 + n1) * (size_t)d);
    ASSERT_EQ(npu.ntotal, nb);

    // Validate internal block allocation count.
    const size_t expectedBlocks = (size_t)((nb + blockSize - 1) / blockSize);
    ASSERT_NE(npu.getNpuData(), nullptr);
    EXPECT_EQ(npu.getNpuData()->getNumBlocks(), expectedBlocks);

    // Reconstruct a range crossing a block boundary (last two vecs in a block
    // plus a few from the next block).
    const faiss::idx_t start = blockSize - 2;
    const faiss::idx_t nrec = 6;
    std::vector<float> out((size_t)nrec * (size_t)d);
    npu.reconstruct_n(start, nrec, out.data());

    constexpr float kEps = 1e-6f;
    for (faiss::idx_t i = 0; i < nrec; ++i) {
        const float* ref = xbQ.data() + (size_t)(start + i) * (size_t)d;
        const float* got = out.data() + (size_t)i * (size_t)d;
        for (int j = 0; j < d; ++j) {
            EXPECT_NEAR(got[(size_t)j], ref[(size_t)j], kEps)
                    << "i=" << (start + i) << " j=" << j;
        }
    }

    // reconstruct_batch across blocks (first, boundary, last)
    std::vector<faiss::idx_t> keys = {0, blockSize - 1, blockSize, nb - 1};
    std::vector<float> outB(keys.size() * (size_t)d);
    npu.reconstruct_batch((faiss::idx_t)keys.size(), keys.data(), outB.data());
    for (size_t i = 0; i < keys.size(); ++i) {
        const float* ref = xbQ.data() + (size_t)keys[i] * (size_t)d;
        const float* got = outB.data() + i * (size_t)d;
        for (int j = 0; j < d; ++j) {
            EXPECT_NEAR(got[(size_t)j], ref[(size_t)j], kEps)
                    << "batch_i=" << i << " key=" << keys[i] << " j=" << j;
        }
    }
}

TEST(TestNpuFlat, WrapperNpuIndexFlat_SetDeviceOnlyWhenEmpty) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();

    NpuIndexFlatConfig cfg;
    cfg.device = 0;

    NpuIndexFlatL2 npu(resources, 8, cfg);
    // Device is set at construction time and cannot be changed later,
    // consistent with GPU implementation.
    EXPECT_EQ(npu.getDevice(), 0);
}

TEST(TestNpuFlat, NpuIndexFlatL2_ConstructFromIndexFlatL2) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 16;
    const int nb = 50;

    StandardNpuResources res;
    auto resources = res.getResources();
    NpuResourcesProviderFromInstance provider(resources);

    NpuIndexFlatConfig cfg;
    cfg.device = 0;

    // Create CPU index with data
    faiss::IndexFlatL2 cpuIndex(d);
    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
    cpuIndex.add(nb, xb.data());

    // Test construction from IndexFlatL2 using provider
    {
        NpuIndexFlatL2 npuIndex(&provider, &cpuIndex, cfg);
        EXPECT_EQ(npuIndex.ntotal, nb);
        EXPECT_EQ(npuIndex.d, d);
        EXPECT_EQ(npuIndex.metric_type, faiss::METRIC_L2);
    }

    // Test construction from IndexFlatL2 using resources
    {
        NpuIndexFlatL2 npuIndex(resources, &cpuIndex, cfg);
        EXPECT_EQ(npuIndex.ntotal, nb);
        EXPECT_EQ(npuIndex.d, d);
        EXPECT_EQ(npuIndex.metric_type, faiss::METRIC_L2);
    }
}

TEST(TestNpuFlat, NpuIndexFlatL2_ConstructFromDims) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 16;

    StandardNpuResources res;
    auto resources = res.getResources();
    NpuResourcesProviderFromInstance provider(resources);

    NpuIndexFlatConfig cfg;
    cfg.device = 0;

    // Test construction from dims using provider
    {
        NpuIndexFlatL2 npuIndex(&provider, d, cfg);
        EXPECT_EQ(npuIndex.ntotal, 0);
        EXPECT_EQ(npuIndex.d, d);
        EXPECT_EQ(npuIndex.metric_type, faiss::METRIC_L2);
    }

    // Test construction from dims using resources
    {
        NpuIndexFlatL2 npuIndex(resources, d, cfg);
        EXPECT_EQ(npuIndex.ntotal, 0);
        EXPECT_EQ(npuIndex.d, d);
        EXPECT_EQ(npuIndex.metric_type, faiss::METRIC_L2);
    }
}

TEST(TestNpuFlat, NpuIndexFlatL2_CopyFromTypeCheck) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 16;
    const int nb = 50;

    StandardNpuResources res;
    auto resources = res.getResources();

    NpuIndexFlatConfig cfg;
    cfg.device = 0;

    NpuIndexFlatL2 npuIndex(resources, d, cfg);

    // Should succeed with L2 index
    {
        faiss::IndexFlatL2 cpuIndexL2(d);
        std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
        cpuIndexL2.add(nb, xb.data());
        EXPECT_NO_THROW(npuIndex.copyFrom(&cpuIndexL2));
    }

    // Should fail with IP index
    {
        faiss::IndexFlatIP cpuIndexIP(d);
        std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
        cpuIndexIP.add(nb, xb.data());
        EXPECT_THROW(npuIndex.copyFrom(&cpuIndexIP), faiss::FaissException);
    }
}

TEST(TestNpuFlat, NpuIndexFlatL2_CopyToTypeCheck) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 16;
    const int nb = 50;

    StandardNpuResources res;
    auto resources = res.getResources();

    NpuIndexFlatConfig cfg;
    cfg.device = 0;

    NpuIndexFlatL2 npuIndex(resources, d, cfg);
    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
    npuIndex.add(nb, xb.data());

    // Should succeed with L2 index
    {
        faiss::IndexFlatL2 cpuIndexL2(d);
        EXPECT_NO_THROW(npuIndex.copyTo(&cpuIndexL2));
        EXPECT_EQ(cpuIndexL2.ntotal, nb);
    }

    // Should fail with IP index
    {
        faiss::IndexFlatIP cpuIndexIP(d);
        EXPECT_THROW(npuIndex.copyTo(&cpuIndexIP), faiss::FaissException);
    }
}

TEST(TestNpuFlat, NpuIndexFlatIP_ConstructFromIndexFlatIP) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 16;
    const int nb = 50;

    StandardNpuResources res;
    auto resources = res.getResources();
    NpuResourcesProviderFromInstance provider(resources);

    NpuIndexFlatConfig cfg;
    cfg.device = 0;

    // Create CPU index with data
    faiss::IndexFlatIP cpuIndex(d);
    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
    cpuIndex.add(nb, xb.data());

    // Test construction from IndexFlatIP using provider
    {
        NpuIndexFlatIP npuIndex(&provider, &cpuIndex, cfg);
        EXPECT_EQ(npuIndex.ntotal, nb);
        EXPECT_EQ(npuIndex.d, d);
        EXPECT_EQ(npuIndex.metric_type, faiss::METRIC_INNER_PRODUCT);
    }

    // Test construction from IndexFlatIP using resources
    {
        NpuIndexFlatIP npuIndex(resources, &cpuIndex, cfg);
        EXPECT_EQ(npuIndex.ntotal, nb);
        EXPECT_EQ(npuIndex.d, d);
        EXPECT_EQ(npuIndex.metric_type, faiss::METRIC_INNER_PRODUCT);
    }
}

TEST(TestNpuFlat, NpuIndexFlatIP_ConstructFromDims) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 16;

    StandardNpuResources res;
    auto resources = res.getResources();
    NpuResourcesProviderFromInstance provider(resources);

    NpuIndexFlatConfig cfg;
    cfg.device = 0;

    // Test construction from dims using provider
    {
        NpuIndexFlatIP npuIndex(&provider, d, cfg);
        EXPECT_EQ(npuIndex.ntotal, 0);
        EXPECT_EQ(npuIndex.d, d);
        EXPECT_EQ(npuIndex.metric_type, faiss::METRIC_INNER_PRODUCT);
    }

    // Test construction from dims using resources
    {
        NpuIndexFlatIP npuIndex(resources, d, cfg);
        EXPECT_EQ(npuIndex.ntotal, 0);
        EXPECT_EQ(npuIndex.d, d);
        EXPECT_EQ(npuIndex.metric_type, faiss::METRIC_INNER_PRODUCT);
    }
}

TEST(TestNpuFlat, NpuIndexFlatIP_CopyFromTypeCheck) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 16;
    const int nb = 50;

    StandardNpuResources res;
    auto resources = res.getResources();

    NpuIndexFlatConfig cfg;
    cfg.device = 0;

    NpuIndexFlatIP npuIndex(resources, d, cfg);

    // Should succeed with IP index
    {
        faiss::IndexFlatIP cpuIndexIP(d);
        std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
        cpuIndexIP.add(nb, xb.data());
        EXPECT_NO_THROW(npuIndex.copyFrom(&cpuIndexIP));
    }

    // Should fail with L2 index
    {
        faiss::IndexFlatL2 cpuIndexL2(d);
        std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
        cpuIndexL2.add(nb, xb.data());
        EXPECT_THROW(npuIndex.copyFrom(&cpuIndexL2), faiss::FaissException);
    }
}

TEST(TestNpuFlat, NpuIndexFlatIP_CopyToTypeCheck) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 16;
    const int nb = 50;

    StandardNpuResources res;
    auto resources = res.getResources();

    NpuIndexFlatConfig cfg;
    cfg.device = 0;

    NpuIndexFlatIP npuIndex(resources, d, cfg);
    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
    npuIndex.add(nb, xb.data());

    // Should succeed with IP index
    {
        faiss::IndexFlatIP cpuIndexIP(d);
        EXPECT_NO_THROW(npuIndex.copyTo(&cpuIndexIP));
        EXPECT_EQ(cpuIndexIP.ntotal, nb);
    }

    // Should fail with L2 index
    {
        faiss::IndexFlatL2 cpuIndexL2(d);
        EXPECT_THROW(npuIndex.copyTo(&cpuIndexL2), faiss::FaissException);
    }
}

TEST(TestNpuFlat, ImplFlatIndex_QueryIP) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 128;
    const int nb = 500;
    const int nq = 8;
    const int k = 10;

    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
    std::vector<float> xq = faiss::npu::randVecs((size_t)nq, (size_t)d);

    std::vector<float> xbQ = quantizeDbToFp16RoundTrip(xb);
    std::vector<float> xqQ = quantizeDbToFp16RoundTrip(xq);

    StandardNpuResources res;
    auto resources = res.getResources();
    resources->initializeForDevice(0);
    auto stream = resources->getDefaultStream(0);

    faiss::npu::FlatIndex npu(
            resources.get(),
            d,
            true,
            faiss::npu::MemorySpace::Device,
            faiss::METRIC_INNER_PRODUCT);
    npu.add(xb.data(), nb, stream);

    std::vector<Half> queriesFp16((size_t)nq * (size_t)d);
    floatToHalfArray(queriesFp16.data(), xq.data(), (size_t)nq * (size_t)d);

    auto qHalf = toDeviceTemporary<Half, 2>(
            resources.get(),
            0,
            queriesFp16.data(),
            stream,
            {nq, (faiss::idx_t)d});

    std::vector<float> npuDists((size_t)nq * (size_t)k);
    std::vector<faiss::idx_t> npuLabels((size_t)nq * (size_t)k);

    npu.query(qHalf.data(), nq, k, npuDists.data(), npuLabels.data(), stream);

    std::vector<float> refDists((size_t)nq * (size_t)k);
    std::vector<faiss::idx_t> refLabels((size_t)nq * (size_t)k);
    cpuKnnIpReferenceFromFp16Db(
            d,
            nb,
            xbQ.data(),
            nq,
            xqQ.data(),
            k,
            refDists.data(),
            refLabels.data());

    compareKnnResultsStabilityAgnostic(
            nq,
            k,
            npuDists.data(),
            npuLabels.data(),
            refDists.data(),
            refLabels.data());
}

TEST(TestNpuFlat, ImplFlatIndex_QueryIP_ThroughNpuIndexFlatIP) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 128;
    const int nb = 500;
    const int nq = 8;
    const int k = 10;

    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
    std::vector<float> xq = faiss::npu::randVecs((size_t)nq, (size_t)d);

    std::vector<float> xbQ = quantizeDbToFp16RoundTrip(xb);
    std::vector<float> xqQ = quantizeDbToFp16RoundTrip(xq);

    StandardNpuResources res;
    auto resources = res.getResources();

    NpuIndexFlatConfig cfg;
    cfg.device = 0;

    NpuIndexFlatIP npu(resources, d, cfg);
    npu.add(nb, xb.data());

    std::vector<float> npuDists((size_t)nq * (size_t)k);
    std::vector<faiss::idx_t> npuLabels((size_t)nq * (size_t)k);

    npu.search(nq, xq.data(), k, npuDists.data(), npuLabels.data());

    std::vector<float> refDists((size_t)nq * (size_t)k);
    std::vector<faiss::idx_t> refLabels((size_t)nq * (size_t)k);
    cpuKnnIpReferenceFromFp16Db(
            d,
            nb,
            xbQ.data(),
            nq,
            xqQ.data(),
            k,
            refDists.data(),
            refLabels.data());

    compareKnnResultsStabilityAgnostic(
            nq,
            k,
            npuDists.data(),
            npuLabels.data(),
            refDists.data(),
            refLabels.data());
}

TEST(TestNpuFlat, ImplFlatIndex_QueryL2AcrossBlocks) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    constexpr int d = 64;
    constexpr int nq = 1;
    constexpr int k = 1;
    StandardNpuResources res;
    auto resources = initializeTestResources(res);
    auto stream = resources->getDefaultStream(0);

    auto probe = makeFlatForTest(resources.get(), d, true);
    const idx_t nb = probe.getBlockSize() + 1;

    // One vector past a full block, so the last vector is alone in the second
    // block. Every database vector holds a distinct constant: the decoys sit
    // at 4..8 while the single true nearest neighbour is the last vector and
    // matches the query exactly. All values are exact in fp16, so a result
    // from the wrong block would be visible in the label.
    std::vector<float> xb(static_cast<size_t>(nb) * d);
    for (idx_t i = 0; i < nb; ++i) {
        const float value =
                (i == nb - 1) ? 1.0f : 4.0f + static_cast<float>(i % 5);
        std::fill_n(xb.begin() + static_cast<size_t>(i) * d, d, value);
    }
    probe.add(xb.data(), nb, stream);

    std::vector<Half> queryHost(
            static_cast<size_t>(nq) * d, aclFloatToFloat16(1.0f));
    auto queryDev = toDeviceTemporary<Half, 2>(
            resources.get(), 0, queryHost.data(), stream, {nq, d});
    std::vector<float> distances(k);
    std::vector<idx_t> labels(k, -1);
    ASSERT_NO_THROW(probe.query(
            queryDev.data(), nq, k, distances.data(), labels.data(), stream));
    expectLabelsInRange(labels, distances, nb);
    EXPECT_EQ(labels[0], nb - 1);
    // The exact match scores near zero. The tolerance allows for the fp16
    // accumulation across 64 dimensions; the closest decoy is at 576, so the
    // bound stays far away from any wrong answer.
    EXPECT_NEAR(distances[0], 0.0f, 1.0f);
}

TEST(TestNpuFlat, ImplFlatIndex_QueryL2) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 128;
    const int nb = 500;
    const int nq = 8;
    const int k = 10;

    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
    std::vector<float> xq = faiss::npu::randVecs((size_t)nq, (size_t)d);

    std::vector<float> xbQ = quantizeDbToFp16RoundTrip(xb);
    std::vector<float> xqQ = quantizeDbToFp16RoundTrip(xq);

    StandardNpuResources res;
    auto resources = res.getResources();
    resources->initializeForDevice(0);
    auto stream = resources->getDefaultStream(0);

    faiss::npu::FlatIndex npu(
            resources.get(),
            d,
            true,
            faiss::npu::MemorySpace::Device,
            faiss::METRIC_L2);
    npu.add(xb.data(), nb, stream);

    std::vector<Half> queriesFp16((size_t)nq * (size_t)d);
    floatToHalfArray(queriesFp16.data(), xq.data(), (size_t)nq * (size_t)d);

    auto qHalf = toDeviceTemporary<Half, 2>(
            resources.get(),
            0,
            queriesFp16.data(),
            stream,
            {nq, (faiss::idx_t)d});

    std::vector<float> npuDists((size_t)nq * (size_t)k);
    std::vector<faiss::idx_t> npuLabels((size_t)nq * (size_t)k);

    npu.query(qHalf.data(), nq, k, npuDists.data(), npuLabels.data(), stream);

    std::vector<float> refDists((size_t)nq * (size_t)k);
    std::vector<faiss::idx_t> refLabels((size_t)nq * (size_t)k);
    cpuKnnL2ReferenceFromFp16Db(
            d,
            nb,
            xbQ.data(),
            nq,
            xqQ.data(),
            k,
            refDists.data(),
            refLabels.data());

    compareKnnResultsStabilityAgnostic(
            nq,
            k,
            npuDists.data(),
            npuLabels.data(),
            refDists.data(),
            refLabels.data());
}

TEST(TestNpuFlat, ImplFlatIndex_QueryL2_ThroughNpuIndexFlatL2) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    const int d = 128;
    const int nb = 500;
    const int nq = 8;
    const int k = 10;

    std::vector<float> xb = faiss::npu::randVecs((size_t)nb, (size_t)d);
    std::vector<float> xq = faiss::npu::randVecs((size_t)nq, (size_t)d);

    std::vector<float> xbQ = quantizeDbToFp16RoundTrip(xb);
    std::vector<float> xqQ = quantizeDbToFp16RoundTrip(xq);

    StandardNpuResources res;
    auto resources = res.getResources();

    NpuIndexFlatConfig cfg;
    cfg.device = 0;

    NpuIndexFlatL2 npu(resources, d, cfg);
    npu.add(nb, xb.data());

    std::vector<float> npuDists((size_t)nq * (size_t)k);
    std::vector<faiss::idx_t> npuLabels((size_t)nq * (size_t)k);

    npu.search(nq, xq.data(), k, npuDists.data(), npuLabels.data());

    std::vector<float> refDists((size_t)nq * (size_t)k);
    std::vector<faiss::idx_t> refLabels((size_t)nq * (size_t)k);
    cpuKnnL2ReferenceFromFp16Db(
            d,
            nb,
            xbQ.data(),
            nq,
            xqQ.data(),
            k,
            refDists.data(),
            refLabels.data());

    compareKnnResultsStabilityAgnostic(
            nq,
            k,
            npuDists.data(),
            npuLabels.data(),
            refDists.data(),
            refLabels.data());
}

// Float32 storage on the internal FlatIndex: getters, zero-sized reserve/add
// no-ops, lossless reconstruct and reconstruct_batch, bad-key rejection and
// reset. A zero pinned pool forces the owned staging fallback while a large
// pool takes the pinned path; sweeping the metric builds the L2 norm blocks
// and exercises the inner-product no-norm path.
TEST(TestNpuFlat, ImplFlatIndex_Float32StorageAddReconstructAndReserve) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    constexpr int d = 64;
    constexpr idx_t nb = 32;
    std::vector<float> vectors(static_cast<size_t>(nb) * d);
    for (size_t i = 0; i < vectors.size(); ++i) {
        vectors[i] = static_cast<float>(i) * 0.25f;
    }

    for (size_t pinnedBytes : {size_t{0}, size_t{1} << 20}) {
        for (auto metric : {METRIC_L2, METRIC_INNER_PRODUCT}) {
            SCOPED_TRACE(pinnedBytes);
            SCOPED_TRACE(metric);
            StandardNpuResources res;
            res.setPinnedMemory(pinnedBytes);
            auto resources = initializeTestResources(res);
            aclrtStream stream = resources->getDefaultStream(0);

            auto index = makeFlatForTest(resources.get(), d, false, metric);
            EXPECT_FALSE(index.getUseFloat16());
            EXPECT_EQ(index.getDim(), d);
            EXPECT_EQ(index.getSize(), 0);

            // Zero-sized reserve and add are no-ops with a null buffer.
            EXPECT_NO_THROW(index.reserve(0, stream));
            EXPECT_NO_THROW(index.add(nullptr, 0, stream));

            ASSERT_NO_THROW(index.add(vectors.data(), nb, stream));
            EXPECT_EQ(index.getSize(), nb);

            // Norm blocks are built for L2 only, and an out-of-range block
            // index is reported as missing rather than dereferenced.
            EXPECT_EQ(index.getNormBlockCount() > 0, metric == METRIC_L2);
            EXPECT_FALSE(index.hasNormBlock(9999));

            // fp32 storage is lossless, so reconstruction is bit-exact.
            std::vector<float> rec(vectors.size(), 0.0f);
            ASSERT_NO_THROW(index.reconstruct(0, nb, rec.data(), stream));
            EXPECT_EQ(rec, vectors);

            const idx_t badKeyNegative = -1;
            const idx_t badKeyTooLarge = nb;
            std::vector<float> batch(3 * static_cast<size_t>(d), 0.0f);
            EXPECT_FAISS_THROW(index.reconstruct_batch(
                    1, &badKeyNegative, batch.data(), stream));
            EXPECT_FAISS_THROW(index.reconstruct_batch(
                    1, &badKeyTooLarge, batch.data(), stream));

            // Keys out of order, including the first and last vector.
            const std::vector<idx_t> keys = {nb - 1, 0, nb / 2};
            ASSERT_NO_THROW(index.reconstruct_batch(
                    static_cast<idx_t>(keys.size()),
                    keys.data(),
                    batch.data(),
                    stream));
            for (size_t i = 0; i < keys.size(); ++i) {
                EXPECT_TRUE(std::equal(
                        batch.begin() + i * d,
                        batch.begin() + (i + 1) * d,
                        vectors.begin() + static_cast<size_t>(keys[i]) * d))
                        << "i=" << i << " key=" << keys[i];
            }

            index.reset();
            EXPECT_EQ(index.getSize(), 0);
        }
    }
}

TEST(TestNpuFlat, WrapperNpuIndexFlat_ValidatesConfigAndExtendedApiBoundaries) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();
    const int d = 64;
    StandardNpuResources res;
    auto resources = res.getResources();

    // Invalid storage type in config
    NpuIndexFlatConfig badConfig;
    badConfig.storageType = static_cast<NpuFlatStorageType>(999);
    EXPECT_FAISS_THROW(NpuIndexFlat(resources, d, METRIC_L2, badConfig));

    NpuIndexFlatConfig cfg;
    NpuIndexFlat index(resources, d, METRIC_L2, cfg);

    std::vector<float> dummyFloat(d, 1.0f);

    // add_ex Float32 delegates to add
    EXPECT_NO_THROW(index.add_ex(1, dummyFloat.data(), NumericType::Float32));
    EXPECT_EQ(index.ntotal, 1);

    // Once Float32 is active, adding Int8 is rejected
    std::vector<int8_t> dummyInt8(d, 1);
    EXPECT_FAISS_THROW(index.add_ex(1, dummyInt8.data(), NumericType::Int8));

    std::vector<float> dist(1);
    std::vector<idx_t> label(1);

    auto search = [&](const void* x, faiss::NumericType type) {
        index.search_ex(1, x, type, 1, dist.data(), label.data());
    };

    // search_ex Float32 delegates to search
    EXPECT_NO_THROW(search(dummyFloat.data(), NumericType::Float32));

    // search_ex Int8 on float index is rejected
    EXPECT_FAISS_THROW(search(dummyInt8.data(), NumericType::Int8));

    // Reset allows switching numeric type
    index.reset();
    EXPECT_EQ(index.ntotal, 0);

    // Now add Int8 to an empty index
    EXPECT_NO_THROW(index.add_ex(1, dummyInt8.data(), NumericType::Int8));
    EXPECT_EQ(index.ntotal, 1);

    // An explicitly configured Float16 storage type also accepts the Float32
    // extended API. Two distinct unit vectors, one along each of the first two
    // axes, give exact L2 distances of 0 and 2 to the first of them.
    NpuIndexFlatConfig fp16Config;
    fp16Config.storageType = NpuFlatStorageFloat16;
    NpuIndexFlatL2 fp16Index(resources, d, fp16Config);
    std::vector<float> axes(2 * d, 0.0f);
    axes[0] = 1.0f;
    axes[d + 1] = 1.0f;
    EXPECT_NO_THROW(fp16Index.add_ex(2, axes.data(), NumericType::Float32));
    ASSERT_EQ(fp16Index.ntotal, 2);
    std::vector<float> axisDists(2);
    std::vector<idx_t> axisLabels(2);
    EXPECT_NO_THROW(fp16Index.search_ex(
            1,
            axes.data(),
            NumericType::Float32,
            2,
            axisDists.data(),
            axisLabels.data()));
    EXPECT_EQ(axisLabels[0], 0);
    EXPECT_NEAR(axisDists[0], 0.0f, 1e-5f);
    EXPECT_EQ(axisLabels[1], 1);
    EXPECT_NEAR(axisDists[1], 2.0f, 1e-3f);
}

TEST(TestNpuFlat, WrapperNpuIndexFlat_SearchFromCpuPaged) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    constexpr int d = 64;
    constexpr idx_t nb = 128;
    constexpr idx_t nq = 50;
    constexpr idx_t k = 5;
    constexpr idx_t queriesPerPage = 8;

    StandardNpuResources res;
    res.setPinnedMemory(queriesPerPage * d * sizeof(Half));
    NpuIndexFlatConfig cfg;
    NpuIndexFlatL2 index(res.getResources(), d, cfg);

    std::vector<float> xb(static_cast<size_t>(nb) * d);
    fillRatio(xb, 13, 97);
    index.add(nb, xb.data());
    EXPECT_EQ(index.ntotal, nb);

    std::vector<float> xq(static_cast<size_t>(nq) * d);
    fillRatio(xq, 17, 89);
    std::vector<float> distances(static_cast<size_t>(nq) * k);
    std::vector<idx_t> labels(static_cast<size_t>(nq) * k, -1);

    std::vector<float> referenceDistances(distances.size());
    std::vector<idx_t> referenceLabels(labels.size(), -1);
    index.setMinPagingSize(std::numeric_limits<size_t>::max());
    ASSERT_NO_THROW(index.search(
            nq,
            xq.data(),
            k,
            referenceDistances.data(),
            referenceLabels.data()));

    // Paging is selected by query bytes, not the number of indexed vectors.
    index.setMinPagingSize(d * sizeof(float));
    ASSERT_LT(index.getMinPagingSize(), xq.size() * sizeof(float));
    ASSERT_NO_THROW(
            index.search(nq, xq.data(), k, distances.data(), labels.data()));
    expectLabelsInRange(labels, distances, nb);
    EXPECT_EQ(labels, referenceLabels);
    for (size_t i = 0; i < distances.size(); ++i) {
        EXPECT_NEAR(distances[i], referenceDistances[i], 1e-5f)
                << "result=" << i;
    }
}

// The three public reconstruction entry points (reconstruct, reconstruct_n,
// reconstruct_batch) on NpuIndexFlat, swept over the fp16 and INT8 storage
// types. Values must come back exactly, zero-count calls are no-ops, and
// every out-of-range or null argument throws for both storage types.
TEST(TestNpuFlat, WrapperNpuIndexFlat_ReconstructMethodsPerStorageType) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    constexpr int d = 64;
    constexpr idx_t nb = 64;
    StandardNpuResources res;

    // Multiples of 0.125 and small integers are exact in fp16 and in int8, so
    // reconstruction is bit-exact for both storage types (no 1e-2 slack).
    std::vector<float> xf(static_cast<size_t>(nb) * d);
    for (size_t i = 0; i < xf.size(); ++i) {
        xf[i] = static_cast<float>(i % 31) * 0.125f;
    }
    std::vector<int8_t> x8(static_cast<size_t>(nb) * d);
    for (size_t i = 0; i < x8.size(); ++i) {
        x8[i] = static_cast<int8_t>((i % 25) - 12);
    }

    for (auto storage : {NpuFlatStorageFloat16, NpuFlatStorageInt8}) {
        SCOPED_TRACE(storage);
        NpuIndexFlatConfig cfg;
        cfg.storageType = storage;
        NpuIndexFlatL2 index(res.getResources(), d, cfg);

        std::vector<float> expected(xf.size());
        if (storage == NpuFlatStorageInt8) {
            index.add_ex(nb, x8.data(), NumericType::Int8);
            std::copy(x8.begin(), x8.end(), expected.begin());
        } else {
            index.add(nb, xf.data());
            expected = xf;
        }
        EXPECT_EQ(index.getNumVecs(), static_cast<size_t>(nb));

        std::vector<float> one(d, 0.0f);
        ASSERT_NO_THROW(index.reconstruct(3, one.data()));
        EXPECT_TRUE(
                std::equal(one.begin(), one.end(), expected.begin() + 3 * d));
        EXPECT_FAISS_THROW(index.reconstruct(-1, one.data()));
        EXPECT_FAISS_THROW(index.reconstruct(nb, one.data()));
        EXPECT_FAISS_THROW(index.reconstruct(0, nullptr));

        std::vector<float> range(10 * static_cast<size_t>(d), 0.0f);
        ASSERT_NO_THROW(index.reconstruct_n(5, 10, range.data()));
        EXPECT_TRUE(std::equal(
                range.begin(), range.end(), expected.begin() + 5 * d));
        EXPECT_NO_THROW(index.reconstruct_n(0, 0, range.data()));
        EXPECT_FAISS_THROW(index.reconstruct_n(-1, 2, range.data()));
        EXPECT_FAISS_THROW(index.reconstruct_n(0, nb + 1, range.data()));
        EXPECT_FAISS_THROW(index.reconstruct_n(0, -1, nullptr));
        EXPECT_FAISS_THROW(index.reconstruct_n(0, 2, nullptr));

        const std::vector<idx_t> keys = {0, 3, 7, 15, 31, 63};
        std::vector<float> batch(keys.size() * d, 0.0f);
        ASSERT_NO_THROW(index.reconstruct_batch(
                static_cast<idx_t>(keys.size()), keys.data(), batch.data()));
        for (size_t i = 0; i < keys.size(); ++i) {
            EXPECT_TRUE(std::equal(
                    batch.begin() + i * d,
                    batch.begin() + (i + 1) * d,
                    expected.begin() + keys[i] * d))
                    << "i=" << i << " key=" << keys[i];
        }
        EXPECT_NO_THROW(index.reconstruct_batch(0, keys.data(), batch.data()));

        idx_t key = 0;
        EXPECT_FAISS_THROW(index.reconstruct_batch(-1, &key, batch.data()));
        EXPECT_FAISS_THROW(index.reconstruct_batch(1, nullptr, batch.data()));
        EXPECT_FAISS_THROW(index.reconstruct_batch(1, &key, nullptr));
        key = -1;
        EXPECT_FAISS_THROW(index.reconstruct_batch(1, &key, batch.data()));
        key = nb;
        EXPECT_FAISS_THROW(index.reconstruct_batch(1, &key, batch.data()));
    }
}

TEST(TestNpuFlat, ReserveAllocationFailuresPreserveStoredVectors) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();
    StandardNpuResources provider;
    test::AllocationFailureResources resources(provider.getResources());
    resources.initializeForDevice(0);
    const auto stream = resources.getDefaultStream(0);
    constexpr int dim = 8;
    const std::vector<float> original(3 * dim, 1.25f);

    for (bool halfStorage : {false, true}) {
        for (auto metric : {METRIC_L2, METRIC_INNER_PRODUCT}) {
            SCOPED_TRACE(halfStorage);
            SCOPED_TRACE(metric);
            auto attempt = [&](size_t failAt, bool& failed) {
                auto index =
                        makeFlatForTest(&resources, dim, halfStorage, metric);
                index.add(original.data(), 3, stream);
                const idx_t capacity = 2 * index.getBlockSize() + 1;
                resources.runWithFailure(failAt, failed, [&]() {
                    index.reserve(capacity, stream);
                });
                EXPECT_EQ(index.getSize(), 3);
                std::vector<float> reconstructed(original.size());
                index.reconstruct(0, 3, reconstructed.data(), stream);
                EXPECT_EQ(reconstructed, original);

                ASSERT_NO_THROW(index.reserve(capacity, stream));
                EXPECT_EQ(index.getNumBlocks(), 3);
                const std::vector<float> appended(dim, -0.5f);
                index.add(appended.data(), 1, stream);
                ASSERT_EQ(index.getSize(), 4);
                reconstructed.resize(dim);
                index.reconstruct(3, 1, reconstructed.data(), stream);
                EXPECT_EQ(reconstructed, appended);
            };
            test::sweepAllocationFailures(resources, 32, attempt);
        }
    }
}

TEST(TestNpuFlat, AddAllocationFailuresPreserveSizeAndAllowRetry) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();
    StandardNpuResources provider;
    test::AllocationFailureResources resources(provider.getResources());
    resources.initializeForDevice(0);
    const auto stream = resources.getDefaultStream(0);
    constexpr int dim = 64;
    constexpr idx_t count = 4097;
    const std::vector<float> original(dim, 0.25f);
    const std::vector<float> appended(static_cast<size_t>(count) * dim, 0.5f);

    for (bool halfStorage : {false, true}) {
        for (auto metric : {METRIC_L2, METRIC_INNER_PRODUCT}) {
            SCOPED_TRACE(halfStorage);
            SCOPED_TRACE(metric);
            auto attempt = [&](size_t failAt, bool& failed) {
                auto index =
                        makeFlatForTest(&resources, dim, halfStorage, metric);
                index.add(original.data(), 1, stream);
                resources.runWithFailure(failAt, failed, [&]() {
                    index.add(appended.data(), count, stream);
                });
                EXPECT_EQ(index.getSize(), failed ? 1 : count + 1);
                std::vector<float> reconstructed(dim);
                index.reconstruct(0, 1, reconstructed.data(), stream);
                EXPECT_EQ(reconstructed, original);
                if (failed) {
                    ASSERT_NO_THROW(index.add(appended.data(), count, stream));
                }
                ASSERT_EQ(index.getSize(), count + 1);
                reconstructed.resize(appended.size());
                index.reconstruct(1, count, reconstructed.data(), stream);
                EXPECT_EQ(reconstructed, appended);
            };
            test::sweepAllocationFailures(resources, 32, attempt);
        }
    }
}

TEST(TestNpuFlat, Int8ReserveAllocationFailuresPreserveCodesAndAllowRetry) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();
    StandardNpuResources provider;
    test::AllocationFailureResources resources(provider.getResources());
    resources.initializeForDevice(0);
    const auto stream = resources.getDefaultStream(0);
    constexpr int dim = 64;
    const auto original = makeInt8Vecs(3, dim);
    auto attempt = [&](size_t failAt, bool& failed) {
        Int8FlatIndex index(&resources, dim, MemorySpace::Device);
        index.add(original.data(), 3, stream);
        const idx_t capacity = index.getBlockSize() + 1;
        resources.runWithFailure(
                failAt, failed, [&]() { index.reserve(capacity, stream); });
        EXPECT_EQ(index.getSize(), 3);
        std::vector<float> reconstructed(original.size());
        index.reconstruct(0, 3, reconstructed.data(), stream);
        expectInt8CodesAsFloat(original, 0, 3, dim, reconstructed);
        ASSERT_NO_THROW(index.reserve(capacity, stream));
        EXPECT_EQ(index.getNumBlocks(), 2);
        index.add(original.data(), 3, stream);
        ASSERT_EQ(index.getSize(), 6);
        index.reconstruct(3, 3, reconstructed.data(), stream);
        expectInt8CodesAsFloat(original, 0, 3, dim, reconstructed);
    };
    test::sweepAllocationFailures(resources, 16, attempt);
}

TEST(TestNpuFlat, FlatIndexDirectFp16Query) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();
    StandardNpuResources provider;
    auto resources = initializeTestResources(provider);
    const auto stream = resources->getDefaultStream(0);

    constexpr int dim = 64;
    constexpr int nb = 64;
    constexpr int nq = 5;
    constexpr int k = 10;

    auto index =
            makeFlatForTest(resources.get(), dim, true, METRIC_INNER_PRODUCT);

    std::vector<float> xb(nb * dim);
    fillScaled(xb, 31, 1.0f / 32.0f);
    index.add(xb.data(), nb, stream);
    EXPECT_EQ(index.getSize(), nb);

    std::vector<Half> xqHalf(nq * dim);
    for (size_t i = 0; i < xqHalf.size(); ++i) {
        xqHalf[i] = aclFloatToFloat16(static_cast<float>((i % 17) + 1) / 18.0f);
    }
    DeviceVector<Half> queriesDev(
            resources.get(),
            makeDevAlloc(AllocType::TemporaryMemoryBuffer, stream));
    queriesDev.resize(nq * dim, stream);
    ACL_VERIFY(aclrtMemcpy(
            queriesDev.data(),
            nq * dim * sizeof(Half),
            xqHalf.data(),
            nq * dim * sizeof(Half),
            ACL_MEMCPY_HOST_TO_DEVICE));

    std::vector<float> dist(nq * k);
    std::vector<idx_t> labels(nq * k, -1);
    index.query(queriesDev.data(), nq, k, dist.data(), labels.data(), stream);
    expectLabelsInRange(labels, dist, static_cast<idx_t>(nb));

    // A zero-query search is a no-op rather than an error, and a null query
    // buffer or a zero k is rejected.
    EXPECT_NO_THROW(index.query(
            queriesDev.data(), 0, k, dist.data(), labels.data(), stream));
    EXPECT_FAISS_THROW(
            index.query(nullptr, nq, k, dist.data(), labels.data(), stream));
    EXPECT_FAISS_THROW(index.query(
            queriesDev.data(), nq, 0, dist.data(), labels.data(), stream));
}

TEST(TestNpuFlat, BlockCapacityHonorsMinimumAlignmentAndMaximum) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();
    setCurrentDevice(0);
    StandardNpuResources provider;
    auto resources = initializeTestResources(provider);
    constexpr size_t dim = 128;
    constexpr size_t blockSize = 16384;
    constexpr size_t minimumBytes = 512 * 1024;
    constexpr size_t alignmentBytes = 2 * 1024 * 1024;
    constexpr size_t slackVectors = 2048;
    struct CapacityCase {
        size_t vectors;
        size_t current;
        size_t expected;
    };
    for (bool halfStorage : {false, true}) {
        SCOPED_TRACE(halfStorage);
        auto index = makeFlatForTest(
                resources.get(), dim, halfStorage, METRIC_INNER_PRODUCT);
        index.blockSize_ = blockSize;
        const size_t elementSize = halfStorage ? sizeof(Half) : sizeof(float);
        const size_t minimum = minimumBytes / elementSize;
        const size_t maximum = blockSize * dim;
        const size_t alignment = alignmentBytes / elementSize;
        const size_t slack = std::min(slackVectors, blockSize) * dim;
        const size_t growthTarget = minimum + dim + slack;
        const size_t alignedCapacity =
                (growthTarget + alignment - 1) / alignment * alignment - slack;
        const std::vector<CapacityCase> cases = {
                {0, 0, minimum},
                {1, 0, minimum},
                {minimum / dim, minimum, minimum},
                {minimum / dim + 1, 0, alignedCapacity},
                {blockSize, 0, maximum},
                {blockSize + 1, 0, maximum},
                {1, maximum, maximum},
                {minimum / dim + 1, maximum, maximum}};
        for (const auto& entry : cases) {
            SCOPED_TRACE(entry.vectors);
            SCOPED_TRACE(entry.current);
            EXPECT_EQ(
                    index.getDbBlockCapacityElems_(
                            entry.vectors, entry.current),
                    entry.expected);
        }
    }
}

TEST(TestNpuFlat, StorageResetKeepsAicpuStreamAndClearsBlocks) {
    // An explicit device id lets the null-resource guard run before ACL setup.
    EXPECT_FAISS_THROW(DistanceFlatIPCalculator(nullptr, 0));
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();
    setCurrentDevice(0);
    StandardNpuResources provider;
    auto resources = initializeTestResources(provider);

    // DistanceFlatIPCalculator resolves the upper-case "aclnnDistanceFlatIP"
    // operator, which the shipped operator package does not export; the live
    // Flat inner-product path uses "aclnnFaissDistFlatIp" through FlatOpApi and
    // FlatIndex::getDistanceCalculator() has no production caller. Assert the
    // documented load failure instead of exercising an unreachable calculator
    // through a simulated operator.
    if (getOpApiFuncAddr("aclnnDistanceFlatIP") == nullptr) {
        EXPECT_FAISS_THROW(DistanceFlatIPCalculator(resources.get(), 0));
        EXPECT_FAISS_THROW(DistanceFlatIPCalculator(resources.get()));
    }

    const auto stream = resources->getDefaultStream(0);
    for (bool halfStorage : {false, true}) {
        SCOPED_TRACE(halfStorage);
        auto index = makeFlatForTest(
                resources.get(), 64, halfStorage, METRIC_INNER_PRODUCT);
        // initStreamAicpu() must be idempotent: the second call reuses the
        // stream created by the first instead of leaking a new one.
        const auto aicpuStream = index.streamAicpu_;
        EXPECT_TRUE(index.initStreamAicpu());
        EXPECT_EQ(index.streamAicpu_, aicpuStream);
        index.reserve(3, stream);
        index.reset();
        EXPECT_EQ(index.getSize(), 0);
        EXPECT_EQ(index.getNumBlocks(), 0);
    }
}

TEST(TestNpuFlat, ReconstructionRejectsMissingAndTruncatedBlocks) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();
    setCurrentDevice(0);
    StandardNpuResources provider;
    auto resources = initializeTestResources(provider);
    const auto stream = resources->getDefaultStream(0);
    constexpr int dim = 8;
    const std::vector<float> original = {
            0, 1, 2, 3, 4, 5, 6, 7, -1, -2, -3, -4, -5, -6, -7, -8};
    for (bool halfStorage : {false, true}) {
        for (int fault = 0; fault < 5; ++fault) {
            SCOPED_TRACE(halfStorage);
            SCOPED_TRACE(fault);
            auto index = makeFlatForTest(
                    resources.get(), dim, halfStorage, METRIC_INNER_PRODUCT);
            index.blockSize_ = 4;
            index.add(original.data(), 2, stream);
            auto damage = [&](auto& blocks) {
                if (fault == 0) {
                    blocks.clear();
                } else if (fault == 1) {
                    blocks[0].reset();
                } else {
                    const size_t sizes[] = {0, dim - 1, dim + 1};
                    blocks[0]->resize(sizes[fault - 2], stream);
                }
            };
            if (halfStorage) {
                damage(index.rawData16Blocks_);
            } else {
                damage(index.rawData32Blocks_);
            }
            const idx_t key = fault == 4 ? 1 : 0;
            const char* messages[] = {
                    "out of bounds",
                    "pointer is null",
                    "block offset",
                    "runVecs",
                    "runVecs"};
            for (bool batch : {false, true}) {
                SCOPED_TRACE(batch);
                std::vector<float> output(dim, 37.0f);
                const std::string expected =
                        batch && fault >= 3 ? "read range" : messages[fault];
                try {
                    if (batch) {
                        index.reconstruct_batch(1, &key, output.data(), stream);
                    } else {
                        index.reconstruct(key, 1, output.data(), stream);
                    }
                    FAIL() << "Expected damaged block validation to fail";
                } catch (const faiss::FaissException& error) {
                    EXPECT_NE(
                            std::string(error.what()).find(expected),
                            std::string::npos);
                }
                EXPECT_EQ(output, std::vector<float>(dim, 37.0f));
            }
            index.reset();
            index.add(original.data(), 2, stream);
            std::vector<float> recovered(original.size());
            index.reconstruct(0, 2, recovered.data(), stream);
            EXPECT_EQ(recovered, original);
        }
    }
}

TEST(TestNpuFlat, ReconstructionUsesWholeRowsWithSmallPinnedBuffers) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();
    setCurrentDevice(0);
    constexpr int dim = 64;
    constexpr idx_t count = 11;
    std::vector<float> original(count * dim);
    for (size_t i = 0; i < original.size(); ++i) {
        original[i] = static_cast<float>(static_cast<int>(i % 31) - 15) / 4;
    }
    for (bool halfStorage : {false, true}) {
        const size_t rowBytes =
                dim * (halfStorage ? sizeof(Half) : sizeof(float));
        for (size_t pinnedBytes :
             {size_t{0}, rowBytes - 1, rowBytes, 2 * rowBytes + 1}) {
            SCOPED_TRACE(halfStorage);
            SCOPED_TRACE(pinnedBytes);
            StandardNpuResources provider;
            provider.setPinnedMemory(pinnedBytes);
            auto resources = initializeTestResources(provider);
            const auto stream = resources->getDefaultStream(0);
            auto index = makeFlatForTest(
                    resources.get(), dim, halfStorage, METRIC_INNER_PRODUCT);
            index.blockSize_ = 3;
            index.add(original.data(), 2, stream);
            index.add(original.data() + 2 * dim, count - 2, stream);
            std::vector<float> range(9 * dim);
            index.reconstruct(1, 9, range.data(), stream);
            const std::vector<float> expectedRange(
                    original.begin() + dim, original.begin() + 10 * dim);
            EXPECT_EQ(range, expectedRange);
            const std::vector<idx_t> keys = {10, 0, 3, 3, 6, 2};
            std::vector<float> selected(keys.size() * dim);
            index.reconstruct_batch(
                    keys.size(), keys.data(), selected.data(), stream);
            for (size_t i = 0; i < keys.size(); ++i) {
                EXPECT_TRUE(std::equal(
                        selected.begin() + i * dim,
                        selected.begin() + (i + 1) * dim,
                        original.begin() + keys[i] * dim));
            }
        }
    }
}

TEST(TestNpuFlat, QueryRejectsUnavailableStreamsBeforeLaunchingOperators) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();
    setCurrentDevice(0);
    StandardNpuResources provider;
    auto resources = initializeTestResources(provider);
    const auto stream = resources->getDefaultStream(0);
    const AllocInfo alloc(AllocType::Other, 0, MemorySpace::Device, stream);
    DeviceVector<Half> query(resources.get(), alloc);
    query.resize(64, stream);
    auto flat =
            makeFlatForTest(resources.get(), 64, true, METRIC_INNER_PRODUCT);
    Int8FlatIndex int8(resources.get(), 64, MemorySpace::Device);
    for (bool initialized : {false, true}) {
        SCOPED_TRACE(initialized);
        auto check = [&](auto& index, auto call) {
            const auto savedStream = index.streamAicpu_;
            index.streamAicpuInitialized_ = initialized;
            if (initialized) {
                index.streamAicpu_ = nullptr;
            }
            std::string message;
            try {
                call();
            } catch (const faiss::FaissException& error) {
                message = error.what();
            }
            index.streamAicpu_ = savedStream;
            index.streamAicpuInitialized_ = true;
            EXPECT_NE(
                    message.find(
                            initialized ? "streamAicpu is null"
                                        : "streamAicpu not initialized"),
                    std::string::npos);
        };
        float distance = -13;
        idx_t label = -13;
        check(flat, [&]() {
            flat.query(query.data(), 1, 1, &distance, &label, stream);
        });
        check(int8, [&]() {
            int8.query(
                    nullptr,
                    nullptr,
                    1,
                    1,
                    METRIC_L2,
                    0,
                    &distance,
                    &label,
                    stream);
        });
        EXPECT_EQ(distance, -13);
        EXPECT_EQ(label, -13);
    }
    const auto int8Stream = int8.streamAicpu_;
    EXPECT_TRUE(int8.initStreamAicpu());
    EXPECT_EQ(int8.streamAicpu_, int8Stream);
}

TEST(TestNpuFlat, Int8IncrementalAddPreservesExtremeValuesAndBothNorms) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();
    setCurrentDevice(0);
    StandardNpuResources provider;
    auto resources = initializeTestResources(provider);
    const auto stream = resources->getDefaultStream(0);
    constexpr idx_t count = 67;
    for (int dim : {64, 96, 160}) {
        SCOPED_TRACE(dim);
        Int8FlatIndex index(resources.get(), dim, MemorySpace::Device);
        index.blockSize_ = 32;
        std::vector<int8_t> original(count * dim);
        const int values[] = {-128, 127, -1, 0, 1};
        // Deliberately start at 1: vector 0 stays all-zero so the squared
        // norm is 0 and the inverse-norm computation takes its zero-norm
        // branch. This is not an off-by-one.
        for (idx_t i = 1; i < count; ++i) {
            for (int j = 0; j < dim; ++j) {
                original[i * dim + j] =
                        static_cast<int8_t>(values[(i + j) % 5]);
            }
        }
        index.add(original.data(), 31, stream);
        index.add(original.data() + 31 * dim, 2, stream);
        index.add(original.data() + 33 * dim, count - 33, stream);
        ASSERT_EQ(index.getSize(), count);
        ASSERT_EQ(index.getNumBlocks(), 3);
        for (idx_t block = 0; block < 3; ++block) {
            const size_t rows = std::min<idx_t>(32, count - block * 32);
            std::vector<int32_t> norms(rows);
            std::vector<Half> inverseNorms(rows);
            std::vector<float> inverseNormsFloat(rows);
            fromDevice(
                    index.normsBlocks_[block]->data(),
                    norms.data(),
                    rows,
                    stream);
            fromDevice(
                    index.cosNormBlocks_[block]->data(),
                    inverseNorms.data(),
                    rows,
                    stream);
            halfToFloatArray(
                    inverseNormsFloat.data(), inverseNorms.data(), rows);
            for (size_t row = 0; row < rows; ++row) {
                int32_t expected = 0;
                for (int j = 0; j < dim; ++j) {
                    const int value = original[(block * 32 + row) * dim + j];
                    expected += value * value;
                }
                EXPECT_EQ(norms[row], expected);
                const float inverse =
                        expected == 0 ? 0.0f : 1.0f / std::sqrt(expected);
                EXPECT_NEAR(
                        inverseNormsFloat[row],
                        inverse,
                        std::max(1e-7f, inverse * 0.001f));
            }
        }
        index.reserve(97, stream);
        EXPECT_EQ(index.getSize(), count);
        EXPECT_EQ(index.getNumBlocks(), 4);
        std::vector<float> reconstructed(original.size());
        index.reconstruct(0, count, reconstructed.data(), stream);
        EXPECT_EQ(
                reconstructed,
                std::vector<float>(original.begin(), original.end()));
        const std::vector<idx_t> keys = {66, 32, 31, 0, 32};
        std::vector<float> selected(keys.size() * dim);
        index.reconstruct_batch(
                keys.size(), keys.data(), selected.data(), stream);
        for (size_t i = 0; i < keys.size(); ++i) {
            EXPECT_TRUE(std::equal(
                    selected.begin() + i * dim,
                    selected.begin() + (i + 1) * dim,
                    reconstructed.begin() + keys[i] * dim));
        }
        index.reset();
        EXPECT_EQ(index.getSize(), 0);
        EXPECT_TRUE(index.rawData8Blocks_.empty());
        EXPECT_TRUE(index.normsBlocks_.empty());
        EXPECT_TRUE(index.cosNormBlocks_.empty());
    }
}

TEST(TestNpuFlat, Int8ReconstructionRejectsMissingStorageAndAllowsReset) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();
    setCurrentDevice(0);
    StandardNpuResources provider;
    auto resources = initializeTestResources(provider);
    const auto stream = resources->getDefaultStream(0);
    const std::vector<int8_t> original(64, -128);
    for (bool missingBlock : {false, true}) {
        SCOPED_TRACE(missingBlock);
        Int8FlatIndex index(resources.get(), 64, MemorySpace::Device);
        index.blockSize_ = 32;
        index.add(original.data(), 1, stream);
        if (missingBlock) {
            index.rawData8Blocks_.clear();
        } else {
            index.rawData8Blocks_[0].reset();
        }
        std::vector<float> output(64, 91.0f);
        EXPECT_FAISS_THROW(index.reconstruct(0, 1, output.data(), stream));
        EXPECT_EQ(output, std::vector<float>(64, 91.0f));
        index.reset();
        index.add(original.data(), 1, stream);
        index.reconstruct(0, 1, output.data(), stream);
        EXPECT_EQ(output, std::vector<float>(64, -128.0f));
    }
}

#ifdef FAISS_NPU_TEST_ACL_FAULTS
namespace {
void checkFlatQueryFailures(bool useInt8, bool hostAllocations) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();
    ensureGlobalResources();
    {
        test::HostAllocationPause pause;
        faiss::npu::getFlatTopkCpuOps();
        if (useInt8) {
            faiss::npu::getFlatDistanceInt8CosOps();
            faiss::npu::getFlatDistanceInt8L2Ops();
        } else {
            faiss::npu::getFlatDistanceIPOps();
            faiss::npu::getFlatDistanceL2Ops();
        }
    }
    StandardNpuResources provider;
    provider.setTempMemory(0);
    auto delegate = initializeTestResources(provider);
    test::HostFaultResources resources(delegate);
    const auto stream = resources.getDefaultStream(0);
    constexpr int dim = 64;
    constexpr idx_t count = 65;
    constexpr idx_t nq = 2;

    for (auto metric : {METRIC_L2, METRIC_INNER_PRODUCT}) {
        SCOPED_TRACE(static_cast<int>(metric));
        std::unique_ptr<FlatIndex> flat;
        std::unique_ptr<Int8FlatIndex> int8;
        if (useInt8) {
            int8 = std::make_unique<Int8FlatIndex>(
                    &resources, dim, MemorySpace::Device);
            int8->blockSize_ = 64;
            int8->pageSize_ = 128;
            auto codes = makeInt8Vecs(count, dim);
            int8->add(codes.data(), count, stream);
        } else {
            flat = std::make_unique<FlatIndex>(
                    &resources, dim, true, MemorySpace::Device, metric);
            flat->blockSize_ = 64;
            flat->pageSize_ = 128;
            std::vector<float> vectors(count * dim, 0.25f);
            flat->add(vectors.data(), count, stream);
        }
        const AllocInfo alloc(AllocType::Other, 0, MemorySpace::Device, stream);
        DeviceVector<uint8_t> query(&resources, alloc);
        query.resize(nq * dim * sizeof(Half), stream);
        query.setAll(0, stream);
        DeviceVector<Half> norms(&resources, alloc);
        norms.resize(16, stream);
        norms.setAll(aclFloatToFloat16(1.0f), stream);
        ACL_VERIFY(aclrtSynchronizeStream(stream));

        std::vector<float> distances(nq, -37.0f);
        std::vector<idx_t> labels(nq, -37);
        auto factory = [&]() {
            std::fill(distances.begin(), distances.end(), -37.0f);
            std::fill(labels.begin(), labels.end(), -37);
            return [&]() {
                if (useInt8) {
                    int8->query(
                            reinterpret_cast<int8_t*>(query.data()),
                            norms.data(),
                            nq,
                            1,
                            metric,
                            0.0f,
                            distances.data(),
                            labels.data(),
                            stream);
                } else {
                    flat->query(
                            reinterpret_cast<Half*>(query.data()),
                            nq,
                            1,
                            distances.data(),
                            labels.data(),
                            stream);
                }
            };
        };
        const auto faults = hostAllocations
                ? std::vector<test::AclFault>{test::AclFault::HostAllocate}
                : (useInt8 ? test::operatorErrorKinds()
                           : std::vector<test::AclFault>{
                                     test::AclFault::Tensor,
                                     test::AclFault::Workspace});
        test::sweepAclFailures(
                faults,
                factory,
                hostAllocations,
                useInt8,
                [&](const test::AclFaultResult& result, bool) {
                    EXPECT_EQ(
                            useInt8 ? int8->getSize() : flat->getSize(), count);
                    if (result.injected) {
                        EXPECT_EQ(distances, std::vector<float>(nq, -37.0f));
                        EXPECT_EQ(labels, std::vector<idx_t>(nq, -37));
                    } else {
                        // The test callbacks produce zero-valued outputs.
                        // Numeric operator correctness is tested separately.
                        EXPECT_EQ(distances, std::vector<float>(nq, 0.0f));
                        EXPECT_EQ(labels, std::vector<idx_t>(nq, 0));
                    }
                });
    }
}
} // namespace

TEST(TestNpuFlat, AclFlatQueryErrorsPreserveHostOutputs) {
    checkFlatQueryFailures(false, false);
}

TEST(TestNpuFlat, AclInt8QueryErrorsPreserveHostOutputs) {
    checkFlatQueryFailures(true, false);
}

TEST(TestNpuFlat, FlatQueryHostAllocationFailuresPropagate) {
    checkFlatQueryFailures(false, true);
}

TEST(TestNpuFlat, Int8QueryHostAllocationFailuresPropagate) {
    checkFlatQueryFailures(true, true);
}
#endif

TEST(TestNpuFlat, NpuIndexBaseRejectsInvalidDeviceWithoutAborting) {
    ensureGlobalResources();
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources res;
    auto resources = res.getResources();
    const int deviceCount = getNumDevices();

    // Out-of-range device: rejected at construction with the valid range.
    {
        NpuIndexFlatConfig cfg;
        cfg.device = deviceCount;
        EXPECT_THROW(
                NpuIndexFlatL2 index(resources, 8, cfg), faiss::FaissException);
        try {
            NpuIndexFlatL2 index(resources, 8, cfg);
            FAIL() << "expected FaissException for device=" << deviceCount;
        } catch (const faiss::FaissException& e) {
            const std::string message = e.what();
            EXPECT_NE(message.find("NpuIndex: device="), std::string::npos)
                    << message;
            EXPECT_NE(
                    message.find(
                            "[0, " + std::to_string(deviceCount - 1) + "]"),
                    std::string::npos)
                    << message;
        }
    }

    // Negative device: rejected with the nonnegative hint.
    {
        NpuIndexFlatConfig cfg;
        cfg.device = -1;
        EXPECT_THROW(
                NpuIndexFlatL2 index(resources, 8, cfg), faiss::FaissException);
        try {
            NpuIndexFlatL2 index(resources, 8, cfg);
            FAIL() << "expected FaissException for device=-1";
        } catch (const faiss::FaissException& e) {
            const std::string message = e.what();
            EXPECT_NE(message.find("device=-1"), std::string::npos) << message;
            EXPECT_NE(message.find("nonnegative"), std::string::npos)
                    << message;
        }
    }

    // A valid device still constructs normally.
    {
        NpuIndexFlatConfig cfg;
        cfg.device = 0;
        NpuIndexFlatL2 index(resources, 8, cfg);
        EXPECT_EQ(index.d, 8);
        EXPECT_TRUE(index.is_trained);
    }
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    faiss::npu::setTestSeed(102);
    return RUN_ALL_TESTS();
}
