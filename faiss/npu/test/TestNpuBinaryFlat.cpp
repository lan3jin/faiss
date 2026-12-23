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

#include <faiss/Index.h>
#include <faiss/IndexBinaryFlat.h>
#include <faiss/impl/FaissException.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/npu/NpuCloner.h>
#include <faiss/npu/NpuIndexBinaryFlat.h>
#include <faiss/npu/NpuResources.h>
#include <faiss/npu/StandardNpuResources.h>
#include <faiss/npu/impl/IndexUtils.h>
#include <faiss/npu/test/TestUtils.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

using namespace faiss::npu;
using faiss::idx_t;

namespace {

/// Dimension supported by the BinaryFlat operators (dim % 256 == 0 and
/// dim / 8 % 32 == 0).
constexpr int kDim = 256;

/// Number of packed bytes per vector.
constexpr int kCodeSize = kDim / 8;

int popcount8(uint8_t value) {
    int count = 0;
    while (value != 0) {
        count += value & 1;
        value >>= 1;
    }
    return count;
}

/// Exact Hamming distance over packed bytes.
int referenceHamming(const uint8_t* a, const uint8_t* b, int codeSize) {
    int dist = 0;
    for (int i = 0; i < codeSize; ++i) {
        dist += popcount8(static_cast<uint8_t>(a[i] ^ b[i]));
    }
    return dist;
}

/// Deterministic packed binary vectors (LCG, one byte at a time).
std::vector<uint8_t> makeBinaryVecs(idx_t n, uint32_t seed) {
    std::vector<uint8_t> out((size_t)n * (size_t)kCodeSize);
    uint32_t state = seed;
    for (auto& byte : out) {
        state = state * 1664525u + 1013904223u;
        byte = static_cast<uint8_t>(state >> 24);
    }
    return out;
}

/// Reference similarity for float queries: bit i of packed byte j maps to
/// dimension j * 8 + i (LSB-first), bit=1 -> +1, bit=0 -> -1.
float referenceBinaryFloatSim(const uint8_t* db, const float* query) {
    float sim = 0.0f;
    for (int byte = 0; byte < kCodeSize; ++byte) {
        const uint8_t packed = db[byte];
        for (int bit = 0; bit < 8; ++bit) {
            const int dim = byte * 8 + bit;
            sim += ((packed >> bit) & 1) ? query[dim] : -query[dim];
        }
    }
    return sim;
}

/// Sorted (descending) reference similarities, one per database vector.
std::vector<float> referenceBinaryFloatTopK(
        const std::vector<uint8_t>& xb,
        idx_t nb,
        const float* query,
        idx_t k) {
    std::vector<float> sims((size_t)nb);
    for (idx_t i = 0; i < nb; ++i) {
        sims[(size_t)i] = referenceBinaryFloatSim(
                xb.data() + (size_t)i * (size_t)kCodeSize, query);
    }
    std::sort(sims.begin(), sims.end(), std::greater<float>());
    if (k < nb) {
        sims.resize((size_t)k);
    }
    return sims;
}

/// Builds a float query whose sign pattern matches the given packed vector,
/// so its similarity against that vector is exactly `kDim`.
std::vector<float> makeMatchedFloatQuery(const uint8_t* packed) {
    std::vector<float> query((size_t)kDim);
    for (int byte = 0; byte < kCodeSize; ++byte) {
        for (int bit = 0; bit < 8; ++bit) {
            const int dim = byte * 8 + bit;
            query[(size_t)dim] = ((packed[byte] >> bit) & 1) ? 1.0f : -1.0f;
        }
    }
    return query;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. 构造与参数校验
// ---------------------------------------------------------------------------

/// 构造函数 + 各接口的参数校验: dim / k / 空索引搜索 / SearchParameters。
TEST(TestNpuBinaryFlat, ValidatesArguments) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    NpuIndexBinaryFlatConfig cfg;
    cfg.device = 0;

    StandardNpuResources res;

    // 只接受 {256, 512, 1024} (算子 tiling 约束)。
    // 768/1280 虽为 256 的倍数但不被支持, 也必须在外层拦截。
    EXPECT_FAISS_THROW(NpuIndexBinaryFlat(&res, 128, cfg));
    EXPECT_FAISS_THROW(NpuIndexBinaryFlat(&res, 384, cfg));
    EXPECT_FAISS_THROW(NpuIndexBinaryFlat(&res, 768, cfg));
    EXPECT_FAISS_THROW(NpuIndexBinaryFlat(&res, 1280, cfg));

    NpuIndexBinaryFlat npu256(&res, 256, cfg);
    NpuIndexBinaryFlat npu512(&res, 512, cfg);
    NpuIndexBinaryFlat npu1024(&res, 1024, cfg);
    EXPECT_EQ(npu256.d, 256);
    EXPECT_EQ(npu512.d, 512);
    EXPECT_EQ(npu1024.d, 1024);

    NpuIndexBinaryFlat npu(&res, kDim, cfg);
    EXPECT_EQ(npu.d, kDim);
    EXPECT_EQ(npu.ntotal, 0);
    EXPECT_EQ(npu.getDevice(), 0);
    EXPECT_NE(npu.getResources(), nullptr);

    std::vector<uint8_t> xq = makeBinaryVecs(1, 3);
    std::vector<int32_t> distances(1);
    std::vector<idx_t> labels(1);

    // k must be in (0, 100000].
    EXPECT_FAISS_THROW(
            npu.search(1, xq.data(), 0, distances.data(), labels.data()));
    EXPECT_FAISS_THROW(
            npu.search(1, xq.data(), 100001, distances.data(), labels.data()));
    // The CPU IndexBinaryFlat validates k before its (possibly empty) query
    // loop, so an invalid k must throw even for n == 0.
    EXPECT_FAISS_THROW(
            npu.search(0, nullptr, 0, distances.data(), labels.data()));
    EXPECT_FAISS_THROW(
            npu.search(0, nullptr, 100001, distances.data(), labels.data()));
    // A k that overflows int must not slip through as a small value.
    EXPECT_FAISS_THROW(npu.search(
            1,
            xq.data(),
            (idx_t(1) << 32) + 1,
            distances.data(),
            labels.data()));

    // An empty index returns -1 labels with worst-case distances (matching
    // the CPU IndexBinaryFlat behavior); n == 0 is a no-op.
    EXPECT_NO_THROW(
            npu.search(1, xq.data(), 1, distances.data(), labels.data()));
    EXPECT_EQ(labels[0], -1);
    EXPECT_EQ(distances[0], std::numeric_limits<int32_t>::max());
    EXPECT_NO_THROW(npu.search(0, nullptr, 1, distances.data(), labels.data()));
    // Negative query counts are a no-op, like the CPU loop.
    EXPECT_NO_THROW(
            npu.search(-1, nullptr, 1, distances.data(), labels.data()));

    std::vector<float> floatQuery((size_t)kDim, 1.0f);
    std::vector<float> floatDistances(1);
    // searchFloat follows the same validation order as search().
    EXPECT_FAISS_THROW(npu.searchFloat(
            1, floatQuery.data(), 0, floatDistances.data(), labels.data()));
    EXPECT_FAISS_THROW(npu.searchFloat(
            0, nullptr, 100001, floatDistances.data(), labels.data()));
    EXPECT_FAISS_THROW(npu.searchFloat(
            1,
            floatQuery.data(),
            (idx_t(1) << 32) + 1,
            floatDistances.data(),
            labels.data()));
    EXPECT_NO_THROW(npu.searchFloat(
            1, floatQuery.data(), 1, floatDistances.data(), labels.data()));
    EXPECT_EQ(labels[0], -1);
    EXPECT_EQ(floatDistances[0], -std::numeric_limits<float>::max());

    // A plain SearchParameters (no selector) is accepted, matching the CPU
    // index; only IDSelector filtering is unsupported.
    faiss::SearchParameters params;
    EXPECT_NO_THROW(npu.search(
            1, xq.data(), 1, distances.data(), labels.data(), &params));
    EXPECT_EQ(labels[0], -1);
    EXPECT_EQ(distances[0], std::numeric_limits<int32_t>::max());
    EXPECT_NO_THROW(npu.search(
            0, nullptr, 1, distances.data(), labels.data(), &params));

    faiss::IDSelectorRange selector(0, 1);
    params.sel = &selector;
    EXPECT_FAISS_THROW(npu.search(
            1, xq.data(), 1, distances.data(), labels.data(), &params));

    // Empty index: reconstruction is out of bounds.
    std::vector<uint8_t> rec((size_t)kCodeSize);
    EXPECT_FAISS_THROW(npu.reconstruct(0, rec.data()));
}

TEST(TestNpuBinaryFlat, BinaryClonerPreservesLogConfiguration) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    StandardNpuResources resources;
    faiss::IndexBinaryFlat cpu(kDim);
    NpuClonerOptions options;
    options.log.mask = 0;

    std::unique_ptr<faiss::IndexBinary> cloned(
            index_binary_cpu_to_npu(&resources, 0, &cpu, &options));
    auto* npu = dynamic_cast<NpuIndexBinaryFlat*>(cloned.get());
    ASSERT_NE(npu, nullptr);
    EXPECT_EQ(npu->getLogCfg().mask.load(std::memory_order_relaxed), 0);
}

TEST(TestNpuBinaryFlat, QueryDiagnosticsFollowLogConfigAndKeepErrors) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();
    if ((NpuLogCfg::compiledMask() & FAISS_NPU_LVL_VERBOSE) == 0) {
        GTEST_SKIP() << "VERBOSE logging is not compiled in";
    }

    StandardNpuResources resources;
    NpuIndexBinaryFlatConfig config;
    config.device = 0;
    config.log.setMask(0);
    NpuIndexBinaryFlat index(&resources, kDim, config);
    const std::vector<uint8_t> database = makeBinaryVecs(2, 19);
    const std::vector<uint8_t> query = makeBinaryVecs(1, 23);
    index.add(2, database.data());

    int32_t distance = 0;
    idx_t label = -1;
    testing::internal::CaptureStdout();
    index.search(1, query.data(), 1, &distance, &label);
    const std::string disabledOutput = testing::internal::GetCapturedStdout();
    EXPECT_EQ(
            disabledOutput.find("NpuIndexBinaryFlat::search"),
            std::string::npos);

    NpuLogCfg log = index.getLogCfg();
    ASSERT_TRUE(log.setVerbose(true));
    index.setLogCfg(log);

    testing::internal::CaptureStdout();
    index.search(1, query.data(), 1, &distance, &label);
    const std::string output = testing::internal::GetCapturedStdout();
    EXPECT_NE(output.find("NpuIndexBinaryFlat::search"), std::string::npos);
    EXPECT_GE(label, 0);
    EXPECT_LT(label, 2);

    distance = 41;
    label = 43;
    testing::internal::CaptureStdout();
    EXPECT_FAISS_THROW(index.search(1, query.data(), 0, &distance, &label));
    const std::string invalidKOutput = testing::internal::GetCapturedStdout();
    EXPECT_EQ(
            invalidKOutput.find("NpuIndexBinaryFlat::search"),
            std::string::npos);
    EXPECT_EQ(distance, 41);
    EXPECT_EQ(label, 43);
    EXPECT_EQ(index.ntotal, 2);

    faiss::SearchParameters params;
    faiss::IDSelectorRange selector(0, 1);
    params.sel = &selector;
    testing::internal::CaptureStdout();
    EXPECT_FAISS_THROW(
            index.search(1, query.data(), 1, &distance, &label, &params));
    const std::string selectorOutput = testing::internal::GetCapturedStdout();
    EXPECT_EQ(
            selectorOutput.find("NpuIndexBinaryFlat::search"),
            std::string::npos);
    EXPECT_EQ(distance, 41);
    EXPECT_EQ(label, 43);
    EXPECT_EQ(index.ntotal, 2);
}

/// 从 CPU IndexBinaryFlat 构造 + copyFrom 覆盖已有数据。
TEST(TestNpuBinaryFlat, ConstructFromCpuIndex) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    constexpr idx_t nb = 24;

    std::vector<uint8_t> xb = makeBinaryVecs(nb, 5);

    faiss::IndexBinaryFlat cpu(kDim);
    cpu.add(nb, xb.data());

    NpuIndexBinaryFlatConfig cfg;
    cfg.device = 0;
    StandardNpuResources res;

    // Construct-from-CPU-index overload copies the codes to the device.
    NpuIndexBinaryFlat npu(&res, &cpu, cfg);
    ASSERT_EQ(npu.d, kDim);
    ASSERT_EQ(npu.ntotal, nb);

    std::vector<uint8_t> rec((size_t)kCodeSize);
    for (idx_t i = 0; i < nb; ++i) {
        npu.reconstruct(i, rec.data());
        EXPECT_EQ(
                0,
                std::memcmp(
                        rec.data(),
                        xb.data() + (size_t)i * (size_t)kCodeSize,
                        (size_t)kCodeSize))
                << "i=" << i;
    }

    // copyFrom replaces all existing data.
    std::vector<uint8_t> xb2 = makeBinaryVecs(11, 6);
    faiss::IndexBinaryFlat cpu2(kDim);
    cpu2.add(11, xb2.data());

    npu.copyFrom(&cpu2);
    ASSERT_EQ(npu.ntotal, 11);
    for (idx_t i = 0; i < 11; ++i) {
        npu.reconstruct(i, rec.data());
        EXPECT_EQ(
                0,
                std::memcmp(
                        rec.data(),
                        xb2.data() + (size_t)i * (size_t)kCodeSize,
                        (size_t)kCodeSize))
                << "i=" << i;
    }

    // copyFrom 也必须拦截不支持的 dim (768 虽为 256 的倍数但不在集合内)。
    faiss::IndexBinaryFlat cpuBad(768);
    EXPECT_FAISS_THROW(npu.copyFrom(&cpuBad));
}

// ---------------------------------------------------------------------------
// 2. 数据管理
// ---------------------------------------------------------------------------

/// add (分批) / reconstruct / copyTo / reset 后重新 add。
TEST(TestNpuBinaryFlat, AddReconstructResetCopyTo) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    constexpr idx_t nb = 40;

    std::vector<uint8_t> xb = makeBinaryVecs(nb, 1);

    NpuIndexBinaryFlatConfig cfg;
    cfg.device = 0;
    StandardNpuResources res;

    NpuIndexBinaryFlat npu(&res, kDim, cfg);

    // Multi-add: the second add appends to the same block.
    npu.add(10, xb.data());
    npu.add(nb - 10, xb.data() + (size_t)10 * (size_t)kCodeSize);
    ASSERT_EQ(npu.ntotal, nb);

    std::vector<uint8_t> rec((size_t)kCodeSize);
    for (idx_t i = 0; i < nb; ++i) {
        npu.reconstruct(i, rec.data());
        EXPECT_EQ(
                0,
                std::memcmp(
                        rec.data(),
                        xb.data() + (size_t)i * (size_t)kCodeSize,
                        (size_t)kCodeSize))
                << "i=" << i;
    }

    EXPECT_FAISS_THROW(npu.reconstruct(nb, rec.data()));

    // copyTo must reproduce the stored codes byte-exactly.
    faiss::IndexBinaryFlat cpuOut(kDim);
    npu.copyTo(&cpuOut);
    ASSERT_EQ(cpuOut.d, kDim);
    ASSERT_EQ(cpuOut.ntotal, nb);
    ASSERT_EQ(cpuOut.xb.size(), xb.size());
    EXPECT_EQ(0, std::memcmp(cpuOut.xb.data(), xb.data(), xb.size()));

    // reset frees storage but keeps the index usable.
    npu.reset();
    EXPECT_EQ(npu.ntotal, 0);
    npu.add(nb, xb.data());
    ASSERT_EQ(npu.ntotal, nb);
    npu.reconstruct(0, rec.data());
    EXPECT_EQ(0, std::memcmp(rec.data(), xb.data(), (size_t)kCodeSize));
}

/// 空索引 / 零长度调用 / reset 后再次搜索的行为。
TEST(TestNpuBinaryFlat, ZeroSizeCallsAndReset) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    NpuIndexBinaryFlatConfig cfg;
    cfg.device = 0;
    StandardNpuResources res;

    NpuIndexBinaryFlat npu(&res, kDim, cfg);

    std::vector<int32_t> distances(1);
    std::vector<float> floatDistances(1);
    std::vector<idx_t> labels(1);

    // n <= 0 is a no-op on every entry point.
    EXPECT_NO_THROW(npu.add(0, nullptr));
    EXPECT_NO_THROW(npu.add(-1, nullptr));
    EXPECT_EQ(npu.ntotal, 0);
    EXPECT_NO_THROW(npu.search(0, nullptr, 1, distances.data(), labels.data()));
    EXPECT_NO_THROW(npu.searchFloat(
            0, nullptr, 1, floatDistances.data(), labels.data()));
    npu.reset();
    EXPECT_EQ(npu.ntotal, 0);

    // copyTo on an empty index produces an empty CPU index.
    faiss::IndexBinaryFlat cpuOut(kDim);
    npu.copyTo(&cpuOut);
    EXPECT_EQ(cpuOut.d, kDim);
    EXPECT_EQ(cpuOut.ntotal, 0);
    EXPECT_EQ(cpuOut.xb.size(), 0);

    // After reset the index stays usable, and searching it fails cleanly.
    constexpr idx_t nb = 5;
    std::vector<uint8_t> xb = makeBinaryVecs(nb, 3);
    npu.add(nb, xb.data());
    ASSERT_EQ(npu.ntotal, nb);
    npu.reset();
    ASSERT_EQ(npu.ntotal, 0);

    std::vector<uint8_t> rec((size_t)kCodeSize);
    // After reset the search returns the empty-index sentinels (-1 labels
    // with worst-case distances), matching the CPU behavior.
    EXPECT_NO_THROW(
            npu.search(1, xb.data(), 1, distances.data(), labels.data()));
    EXPECT_EQ(labels[0], -1);
    EXPECT_EQ(distances[0], std::numeric_limits<int32_t>::max());
    std::vector<float> xq((size_t)kDim, 1.0f);
    EXPECT_NO_THROW(npu.searchFloat(
            1, xq.data(), 1, floatDistances.data(), labels.data()));
    EXPECT_EQ(labels[0], -1);
    EXPECT_EQ(floatDistances[0], -std::numeric_limits<float>::max());
    EXPECT_FAISS_THROW(npu.reconstruct(0, rec.data()));
}

// ---------------------------------------------------------------------------
// 3. Hamming search (常规 uint8 查询)
// ---------------------------------------------------------------------------

/// 最朴素的常规 search 接口测试:
///   add -> search -> 距离升序自洽 + 自查询 top-1 = 自身且距离 = 0
/// 不依赖 CPU IndexBinaryFlat, 仅靠 referenceHamming 校验返回的 label。
TEST(TestNpuBinaryFlat, HammingSearchBasic) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    constexpr idx_t nb = 128;
    constexpr idx_t nq = 12;
    constexpr idx_t k = 10;

    std::vector<uint8_t> xb = makeBinaryVecs(nb, 100);

    // 查询序列: 一部分是库向量本身 (自查询), 一部分是独立随机向量。
    std::vector<idx_t> selfQueryIds = {0, 1, 7, 42, 99, 127, 33, 55};
    std::vector<uint8_t> xq = makeBinaryVecs(nq, 200);
    for (size_t i = 0; i < selfQueryIds.size() && (idx_t)i < nq; ++i) {
        const idx_t srcId = selfQueryIds[i];
        std::copy_n(
                xb.data() + (size_t)srcId * (size_t)kCodeSize,
                kCodeSize,
                xq.data() + (size_t)i * (size_t)kCodeSize);
    }

    NpuIndexBinaryFlatConfig cfg;
    cfg.device = 0;
    StandardNpuResources res;

    NpuIndexBinaryFlat npu(&res, kDim, cfg);
    npu.add(nb, xb.data());

    std::vector<int32_t> distances((size_t)nq * (size_t)k);
    std::vector<idx_t> labels((size_t)nq * (size_t)k);
    npu.search(nq, xq.data(), k, distances.data(), labels.data());

    for (idx_t i = 0; i < nq; ++i) {
        const size_t row = (size_t)i * (size_t)k;

        if ((idx_t)i < (idx_t)selfQueryIds.size()) {
            EXPECT_EQ(labels[row], selfQueryIds[(size_t)i]) << "i=" << i;
            EXPECT_EQ(distances[row], 0) << "i=" << i;
        }

        for (idx_t j = 0; j < k; ++j) {
            const size_t idx = row + (size_t)j;
            ASSERT_GE(labels[idx], 0) << "i=" << i << " j=" << j;
            ASSERT_LT(labels[idx], nb) << "i=" << i << " j=" << j;

            EXPECT_EQ(
                    distances[idx],
                    referenceHamming(
                            xq.data() + (size_t)i * (size_t)kCodeSize,
                            xb.data() + (size_t)labels[idx] * (size_t)kCodeSize,
                            kCodeSize))
                    << "i=" << i << " j=" << j;

            if (j > 0) {
                EXPECT_GE(distances[idx], distances[idx - 1])
                        << "i=" << i << " j=" << j;
            }
        }
    }
}

/// 在算子 tiling 支持的三个典型维度上跑同一次常规 search:
/// 256 / 512 / 1024. 三者都必须功能正确且距离自洽。
TEST(TestNpuBinaryFlat, HammingSearchAcrossDims) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    constexpr idx_t nb = 64;
    constexpr idx_t nq = 8;
    constexpr idx_t k = 5;

    // 算子要求 dim 为 256 的倍数且打包后 byte 数能被 32 整除 -> dim >= 256。
    const std::vector<int> dims = {256, 512, 1024};

    NpuIndexBinaryFlatConfig cfg;
    cfg.device = 0;
    StandardNpuResources res;

    for (int dim : dims) {
        SCOPED_TRACE("dim=" + std::to_string(dim));
        const int codeSize = dim / 8;

        std::vector<uint8_t> xb((size_t)nb * (size_t)codeSize);
        std::vector<uint8_t> xq((size_t)nq * (size_t)codeSize);
        uint32_t seed = 11u + (uint32_t)dim;
        for (auto& byte : xb) {
            seed = seed * 1664525u + 1013904223u;
            byte = static_cast<uint8_t>(seed >> 24);
        }
        seed = 211u + (uint32_t)dim;
        for (auto& byte : xq) {
            seed = seed * 1664525u + 1013904223u;
            byte = static_cast<uint8_t>(seed >> 24);
        }
        // 把前 4 个 query 换成数据库向量, 验证自匹配。
        for (idx_t i = 0; i < std::min<idx_t>(4, nq); ++i) {
            std::copy_n(
                    xb.data() + (size_t)i * (size_t)codeSize,
                    codeSize,
                    xq.data() + (size_t)i * (size_t)codeSize);
        }

        NpuIndexBinaryFlat npu(&res, dim, cfg);
        ASSERT_EQ(npu.d, dim);
        npu.add(nb, xb.data());
        ASSERT_EQ(npu.ntotal, nb);

        std::vector<int32_t> distances((size_t)nq * (size_t)k);
        std::vector<idx_t> labels((size_t)nq * (size_t)k);
        npu.search(nq, xq.data(), k, distances.data(), labels.data());

        for (idx_t i = 0; i < nq; ++i) {
            const size_t row = (size_t)i * (size_t)k;
            if (i < 4) {
                EXPECT_EQ(labels[row], i) << "self-match, i=" << i;
                EXPECT_EQ(distances[row], 0) << "self-match, i=" << i;
            }
            for (idx_t j = 0; j < k; ++j) {
                const size_t idx = row + (size_t)j;
                ASSERT_GE(labels[idx], 0) << "i=" << i << " j=" << j;
                ASSERT_LT(labels[idx], nb) << "i=" << i << " j=" << j;
                EXPECT_EQ(
                        distances[idx],
                        referenceHamming(
                                xq.data() + (size_t)i * (size_t)codeSize,
                                xb.data() +
                                        (size_t)labels[idx] * (size_t)codeSize,
                                codeSize))
                        << "i=" << i << " j=" << j;
                if (j > 0) {
                    EXPECT_GE(distances[idx], distances[idx - 1])
                            << "i=" << i << " j=" << j;
                }
            }
        }
    }
}

/// k > ntotal 时, 多余槽位 label 必须填 -1, 有效槽位距离自洽。
TEST(TestNpuBinaryFlat, HammingSearchPadsUnfilledSlots) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    constexpr idx_t nb = 3;
    constexpr idx_t nq = 2;
    constexpr idx_t k = 8;

    std::vector<uint8_t> xb = makeBinaryVecs(nb, 9);
    std::vector<uint8_t> xq = makeBinaryVecs(nq, 10);

    NpuIndexBinaryFlatConfig cfg;
    cfg.device = 0;
    StandardNpuResources res;

    NpuIndexBinaryFlat npu(&res, kDim, cfg);
    npu.add(nb, xb.data());

    std::vector<int32_t> distances((size_t)nq * (size_t)k);
    std::vector<idx_t> labels((size_t)nq * (size_t)k);
    npu.search(nq, xq.data(), k, distances.data(), labels.data());

    for (idx_t i = 0; i < nq; ++i) {
        const size_t row = (size_t)i * (size_t)k;
        for (idx_t j = 0; j < nb; ++j) {
            const size_t idx = row + (size_t)j;
            ASSERT_GE(labels[idx], 0);
            ASSERT_LT(labels[idx], nb);
            EXPECT_EQ(
                    distances[idx],
                    referenceHamming(
                            xq.data() + (size_t)i * (size_t)kCodeSize,
                            xb.data() + (size_t)labels[idx] * (size_t)kCodeSize,
                            kCodeSize))
                    << "i=" << i << " j=" << j;
        }
        // Slots beyond ntotal are reported as -1.
        for (idx_t j = nb; j < k; ++j) {
            EXPECT_EQ(labels[row + (size_t)j], -1) << "i=" << i << " j=" << j;
        }
    }
}

/// Hamming search 严格对比 CPU IndexBinaryFlat 权威参考, 距离逐名次相等。
TEST(TestNpuBinaryFlat, HammingSearchMatchesCpu) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    constexpr idx_t nb = 200;
    constexpr idx_t nq = 16;
    constexpr idx_t k = 5;
    constexpr idx_t nSelf = 8;

    // The first `nSelf` queries are database vectors, so their top-1 must be
    // themselves at distance 0; the rest are independent queries.
    const std::vector<idx_t> selfIds = {0, 17, 42, 99, 150, 199, 7, 3};

    std::vector<uint8_t> xb = makeBinaryVecs(nb, 7);
    std::vector<uint8_t> xq = makeBinaryVecs(nq, 8);
    for (idx_t i = 0; i < nSelf; ++i) {
        std::copy_n(
                xb.data() + (size_t)selfIds[(size_t)i] * (size_t)kCodeSize,
                kCodeSize,
                xq.data() + (size_t)i * (size_t)kCodeSize);
    }

    faiss::IndexBinaryFlat cpu(kDim);
    cpu.add(nb, xb.data());

    std::vector<int32_t> cpuDistances((size_t)nq * (size_t)k);
    std::vector<idx_t> cpuLabels((size_t)nq * (size_t)k);
    cpu.search(nq, xq.data(), k, cpuDistances.data(), cpuLabels.data());

    NpuIndexBinaryFlatConfig cfg;
    cfg.device = 0;
    StandardNpuResources res;

    NpuIndexBinaryFlat npu(&res, kDim, cfg);
    npu.add(nb, xb.data());

    std::vector<int32_t> distances((size_t)nq * (size_t)k);
    std::vector<idx_t> labels((size_t)nq * (size_t)k);
    npu.search(nq, xq.data(), k, distances.data(), labels.data());

    for (idx_t i = 0; i < nq; ++i) {
        const size_t row = (size_t)i * (size_t)k;
        if (i < nSelf) {
            EXPECT_EQ(labels[row], selfIds[(size_t)i]) << "i=" << i;
            EXPECT_EQ(distances[row], 0) << "i=" << i;
        }
        for (idx_t j = 0; j < k; ++j) {
            const size_t idx = row + (size_t)j;
            // Hamming distances are integers: the top-k distance profile must
            // match the CPU reference exactly, ties included.
            EXPECT_EQ(distances[idx], cpuDistances[idx])
                    << "i=" << i << " j=" << j;
            ASSERT_GE(labels[idx], 0);
            ASSERT_LT(labels[idx], nb);
            // The returned label must reproduce the returned distance.
            EXPECT_EQ(
                    distances[idx],
                    referenceHamming(
                            xq.data() + (size_t)i * (size_t)kCodeSize,
                            xb.data() + (size_t)labels[idx] * (size_t)kCodeSize,
                            kCodeSize))
                    << "i=" << i << " j=" << j;
        }
    }
}

/// nq > 256 时 query() 会按 256 条切片处理; 切片边界两侧都必须正确。
TEST(TestNpuBinaryFlat, HammingSearchSplitsLargeQueryBatches) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    constexpr idx_t nb = 200;
    constexpr idx_t nq = 300; // 256 + 44
    constexpr idx_t k = 5;

    std::vector<uint8_t> xb = makeBinaryVecs(nb, 41);
    std::vector<uint8_t> xq = makeBinaryVecs(nq, 42);

    // Put self-queries on both sides of the 256-query slice boundary.
    const std::vector<idx_t> selfQueryIds = {0, 255, 256, 299};
    const std::vector<idx_t> selfDbIds = {0, 100, 199, 50};
    for (size_t i = 0; i < selfQueryIds.size(); ++i) {
        std::copy_n(
                xb.data() + (size_t)selfDbIds[i] * (size_t)kCodeSize,
                kCodeSize,
                xq.data() + (size_t)selfQueryIds[i] * (size_t)kCodeSize);
    }

    faiss::IndexBinaryFlat cpu(kDim);
    cpu.add(nb, xb.data());

    std::vector<int32_t> cpuDistances((size_t)nq * (size_t)k);
    std::vector<idx_t> cpuLabels((size_t)nq * (size_t)k);
    cpu.search(nq, xq.data(), k, cpuDistances.data(), cpuLabels.data());

    NpuIndexBinaryFlatConfig cfg;
    cfg.device = 0;
    StandardNpuResources res;

    NpuIndexBinaryFlat npu(&res, kDim, cfg);
    npu.add(nb, xb.data());

    std::vector<int32_t> distances((size_t)nq * (size_t)k);
    std::vector<idx_t> labels((size_t)nq * (size_t)k);
    npu.search(nq, xq.data(), k, distances.data(), labels.data());

    for (size_t q = 0; q < selfQueryIds.size(); ++q) {
        const size_t row = (size_t)selfQueryIds[q] * (size_t)k;
        EXPECT_EQ(labels[row], selfDbIds[q]) << "q=" << selfQueryIds[q];
        EXPECT_EQ(distances[row], 0) << "q=" << selfQueryIds[q];
    }

    for (idx_t i = 0; i < nq; ++i) {
        const size_t row = (size_t)i * (size_t)k;
        for (idx_t j = 0; j < k; ++j) {
            const size_t idx = row + (size_t)j;
            EXPECT_EQ(distances[idx], cpuDistances[idx])
                    << "i=" << i << " j=" << j;
            ASSERT_GE(labels[idx], 0);
            ASSERT_LT(labels[idx], nb);
        }
    }
}

/// k 的边界与设备 TopK 上限: k=1 / k=256 (设备路径) / k=300 (回退
/// AICPU) / k=ntotal 都必须与 CPU 参考一致。
TEST(TestNpuBinaryFlat, HammingSearchKSelectionBoundaries) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    constexpr idx_t nb = 300;
    constexpr idx_t nq = 4;

    std::vector<uint8_t> xb = makeBinaryVecs(nb, 51);
    std::vector<uint8_t> xq = makeBinaryVecs(nq, 52);

    faiss::IndexBinaryFlat cpu(kDim);
    cpu.add(nb, xb.data());

    NpuIndexBinaryFlatConfig cfg;
    cfg.device = 0;
    StandardNpuResources res;

    NpuIndexBinaryFlat npu(&res, kDim, cfg);
    npu.add(nb, xb.data());

    for (const idx_t k : {idx_t(1), idx_t(256), idx_t(300)}) {
        SCOPED_TRACE("k=" + std::to_string(k));

        std::vector<int32_t> cpuDistances((size_t)nq * (size_t)k);
        std::vector<idx_t> cpuLabels((size_t)nq * (size_t)k);
        cpu.search(nq, xq.data(), k, cpuDistances.data(), cpuLabels.data());

        std::vector<int32_t> distances((size_t)nq * (size_t)k);
        std::vector<idx_t> labels((size_t)nq * (size_t)k);
        npu.search(nq, xq.data(), k, distances.data(), labels.data());

        for (size_t i = 0; i < (size_t)nq * (size_t)k; ++i) {
            EXPECT_EQ(distances[i], cpuDistances[i]) << "i=" << i;
            ASSERT_GE(labels[i], 0);
            ASSERT_LT(labels[i], nb);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Float-query search (searchFloat)
// ---------------------------------------------------------------------------

/// 常规 searchFloat 接口: 自查询 top-1 + 相似度降序 + label 反算自洽。
TEST(TestNpuBinaryFlat, FloatSearchBasic) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    constexpr idx_t nb = 48;
    constexpr idx_t k = 6;
    const std::vector<idx_t> selfQueryIds = {0, 13, 31, 47, 7};
    const idx_t nq = (idx_t)selfQueryIds.size();

    std::vector<uint8_t> xb = makeBinaryVecs(nb, 300);

    NpuIndexBinaryFlatConfig cfg;
    cfg.device = 0;
    StandardNpuResources res;

    NpuIndexBinaryFlat npu(&res, kDim, cfg);
    npu.add(nb, xb.data());

    std::vector<float> xq((size_t)nq * (size_t)kDim);
    for (idx_t i = 0; i < nq; ++i) {
        auto q = makeMatchedFloatQuery(
                xb.data() +
                (size_t)selfQueryIds[(size_t)i] * (size_t)kCodeSize);
        std::copy(q.begin(), q.end(), xq.begin() + (size_t)i * (size_t)kDim);
    }

    std::vector<float> distances((size_t)nq * (size_t)k);
    std::vector<idx_t> labels((size_t)nq * (size_t)k);
    npu.searchFloat(nq, xq.data(), k, distances.data(), labels.data());

    for (idx_t i = 0; i < nq; ++i) {
        const size_t row = (size_t)i * (size_t)k;
        const float* query = xq.data() + (size_t)i * (size_t)kDim;

        EXPECT_EQ(labels[row], selfQueryIds[(size_t)i]) << "i=" << i;
        EXPECT_NEAR(distances[row], (float)kDim, 1e-3f) << "i=" << i;

        for (idx_t j = 0; j < k; ++j) {
            const size_t idx = row + (size_t)j;
            if (labels[idx] == -1) {
                continue;
            }
            ASSERT_GE(labels[idx], 0);
            ASSERT_LT(labels[idx], nb);
            if (j > 0) {
                EXPECT_LE(distances[idx], distances[idx - 1])
                        << "desc order, i=" << i << " j=" << j;
            }
            EXPECT_NEAR(
                    distances[idx],
                    referenceBinaryFloatSim(
                            xb.data() + (size_t)labels[idx] * (size_t)kCodeSize,
                            query),
                    1e-3f)
                    << "i=" << i << " j=" << j;
        }
    }
}

/// searchFloat 严格参考 +kDim 自匹配 + 全 +1 query 的 top-k 分数序列,
/// 并验证同一索引上 Hamming / searchFloat 两种模式可以混用。
TEST(TestNpuBinaryFlat, FloatSearchMatchesReference) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    constexpr idx_t nb = 40;
    constexpr idx_t k = 6;
    const std::vector<idx_t> queryIds = {0, 9, 21, 33, 39};

    std::vector<uint8_t> xb = makeBinaryVecs(nb, 11);

    NpuIndexBinaryFlatConfig cfg;
    cfg.device = 0;
    StandardNpuResources res;

    NpuIndexBinaryFlat npu(&res, kDim, cfg);
    npu.add(nb, xb.data());

    const idx_t nq = (idx_t)queryIds.size();
    std::vector<float> xq((size_t)nq * (size_t)kDim);
    for (idx_t i = 0; i < nq; ++i) {
        std::vector<float> query = makeMatchedFloatQuery(
                xb.data() + (size_t)queryIds[(size_t)i] * (size_t)kCodeSize);
        std::copy(
                query.begin(),
                query.end(),
                xq.begin() + (size_t)i * (size_t)kDim);
    }

    std::vector<float> distances((size_t)nq * (size_t)k);
    std::vector<idx_t> labels((size_t)nq * (size_t)k);
    npu.searchFloat(nq, xq.data(), k, distances.data(), labels.data());

    for (idx_t i = 0; i < nq; ++i) {
        const size_t row = (size_t)i * (size_t)k;
        const float* query = xq.data() + (size_t)i * (size_t)kDim;

        // A perfectly matched query scores +kDim and ranks first.
        EXPECT_EQ(labels[row], queryIds[(size_t)i]) << "i=" << i;
        EXPECT_NEAR(distances[row], (float)kDim, 1e-3f) << "i=" << i;

        for (idx_t j = 0; j < k; ++j) {
            const size_t idx = row + (size_t)j;
            if (labels[idx] == -1) {
                continue;
            }
            ASSERT_GE(labels[idx], 0);
            ASSERT_LT(labels[idx], nb);
            // Similarity scores are non-increasing (larger = more similar).
            if (j > 0) {
                EXPECT_LE(distances[idx], distances[idx - 1])
                        << "i=" << i << " j=" << j;
            }
            // Every label must reproduce its similarity score.
            EXPECT_NEAR(
                    distances[idx],
                    referenceBinaryFloatSim(
                            xb.data() + (size_t)labels[idx] * (size_t)kCodeSize,
                            query),
                    1e-3f)
                    << "i=" << i << " j=" << j;
        }
    }

    // A query whose coordinates are all +1 ranks by `kDim - 2 * hamming`.
    std::vector<float> ones((size_t)kDim, 1.0f);
    std::vector<float> refTop =
            referenceBinaryFloatTopK(xb, nb, ones.data(), k);
    std::vector<float> oneDistances((size_t)k);
    std::vector<idx_t> oneLabels((size_t)k);
    npu.searchFloat(1, ones.data(), k, oneDistances.data(), oneLabels.data());

    ASSERT_EQ(refTop.size(), (size_t)k);
    for (idx_t j = 0; j < k; ++j) {
        EXPECT_NEAR(oneDistances[(size_t)j], refTop[(size_t)j], 1e-3f)
                << "j=" << j;
        ASSERT_GE(oneLabels[(size_t)j], 0);
        ASSERT_LT(oneLabels[(size_t)j], nb);
        EXPECT_NEAR(
                oneDistances[(size_t)j],
                referenceBinaryFloatSim(
                        xb.data() +
                                (size_t)oneLabels[(size_t)j] *
                                        (size_t)kCodeSize,
                        ones.data()),
                1e-3f)
                << "j=" << j;
    }

    // Both search modes can be mixed on the same index.
    std::vector<uint8_t> selfQuery = makeBinaryVecs(1, 11);
    std::vector<int32_t> hammingDistances((size_t)k);
    std::vector<idx_t> hammingLabels((size_t)k);
    npu.search(
            1,
            selfQuery.data(),
            k,
            hammingDistances.data(),
            hammingLabels.data());
    EXPECT_EQ(hammingLabels[0], 0);
    EXPECT_EQ(hammingDistances[0], 0);
}

/// nq > 256 时 searchFloat 同样按 256 条切片; 切片边界两侧的
/// 自查询与相似度都必须正确。
TEST(TestNpuBinaryFlat, FloatSearchSplitsLargeQueryBatches) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    constexpr idx_t nb = 120;
    constexpr idx_t nq = 300; // 256 + 44
    constexpr idx_t k = 5;

    std::vector<uint8_t> xb = makeBinaryVecs(nb, 61);

    // Query values in {-1, 0, 1} are exact in fp16, so the reference scores
    // are exact as well.
    std::vector<float> xq((size_t)nq * (size_t)kDim);
    uint32_t state = 62;
    for (auto& value : xq) {
        state = state * 1664525u + 1013904223u;
        value = static_cast<float>(static_cast<int>((state >> 16) % 3) - 1);
    }
    const std::vector<idx_t> selfQueryIds = {0, 255, 256, 299};
    const std::vector<idx_t> selfDbIds = {0, 60, 119, 30};
    for (size_t i = 0; i < selfQueryIds.size(); ++i) {
        std::vector<float> query = makeMatchedFloatQuery(
                xb.data() + (size_t)selfDbIds[i] * (size_t)kCodeSize);
        std::copy(
                query.begin(),
                query.end(),
                xq.begin() + (size_t)selfQueryIds[i] * (size_t)kDim);
    }

    NpuIndexBinaryFlatConfig cfg;
    cfg.device = 0;
    StandardNpuResources res;

    NpuIndexBinaryFlat npu(&res, kDim, cfg);
    npu.add(nb, xb.data());

    std::vector<float> distances((size_t)nq * (size_t)k);
    std::vector<idx_t> labels((size_t)nq * (size_t)k);
    npu.searchFloat(nq, xq.data(), k, distances.data(), labels.data());

    for (size_t q = 0; q < selfQueryIds.size(); ++q) {
        const size_t row = (size_t)selfQueryIds[q] * (size_t)k;
        EXPECT_EQ(labels[row], selfDbIds[q]) << "q=" << selfQueryIds[q];
        EXPECT_NEAR(distances[row], (float)kDim, 1e-3f)
                << "q=" << selfQueryIds[q];
    }

    for (idx_t i = 0; i < nq; ++i) {
        const size_t row = (size_t)i * (size_t)k;
        const float* query = xq.data() + (size_t)i * (size_t)kDim;
        const std::vector<float> ref =
                referenceBinaryFloatTopK(xb, nb, query, k);

        for (idx_t j = 0; j < k; ++j) {
            const size_t idx = row + (size_t)j;
            EXPECT_NEAR(distances[idx], ref[(size_t)j], 1e-3f)
                    << "i=" << i << " j=" << j;
            if (labels[idx] == -1) {
                continue;
            }
            ASSERT_GE(labels[idx], 0);
            ASSERT_LT(labels[idx], nb);
            EXPECT_NEAR(
                    distances[idx],
                    referenceBinaryFloatSim(
                            xb.data() + (size_t)labels[idx] * (size_t)kCodeSize,
                            query),
                    1e-3f)
                    << "i=" << i << " j=" << j;
            if (j > 0) {
                EXPECT_LE(distances[idx], distances[idx - 1])
                        << "i=" << i << " j=" << j;
            }
        }
    }
}

/// 分量绝对值超过 32752/d 时分数不再有界, 必须回退到 AICPU TopK 且
/// 结果仍与参考一致。
TEST(TestNpuBinaryFlat, FloatSearchFallsBackForUnboundedScores) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    constexpr idx_t nb = 64;
    constexpr idx_t nq = 2;
    constexpr idx_t k = 4;

    std::vector<uint8_t> xb = makeBinaryVecs(nb, 71);

    // 32752 / 256 = 127.9375, so 128 disables the device TopK path.
    std::vector<float> xq((size_t)nq * (size_t)kDim, 128.0f);

    NpuIndexBinaryFlatConfig cfg;
    cfg.device = 0;
    StandardNpuResources res;

    NpuIndexBinaryFlat npu(&res, kDim, cfg);
    npu.add(nb, xb.data());

    std::vector<float> distances((size_t)nq * (size_t)k);
    std::vector<idx_t> labels((size_t)nq * (size_t)k);
    npu.searchFloat(nq, xq.data(), k, distances.data(), labels.data());

    for (idx_t i = 0; i < nq; ++i) {
        const size_t row = (size_t)i * (size_t)k;
        const float* query = xq.data() + (size_t)i * (size_t)kDim;
        const std::vector<float> ref =
                referenceBinaryFloatTopK(xb, nb, query, k);

        for (idx_t j = 0; j < k; ++j) {
            const size_t idx = row + (size_t)j;
            EXPECT_NEAR(distances[idx], ref[(size_t)j], 1e-3f)
                    << "i=" << i << " j=" << j;
            ASSERT_GE(labels[idx], 0);
            ASSERT_LT(labels[idx], nb);
            EXPECT_NEAR(
                    distances[idx],
                    referenceBinaryFloatSim(
                            xb.data() + (size_t)labels[idx] * (size_t)kCodeSize,
                            query),
                    1e-3f)
                    << "i=" << i << " j=" << j;
        }
    }
}

/// k > ntotal 时 searchFloat 的有效槽位正确, 多余槽位 label 填 -1。
TEST(TestNpuBinaryFlat, FloatSearchPadsUnfilledSlots) {
    FAISS_NPU_SKIP_IF_NO_DEVICE();

    constexpr idx_t nb = 3;
    constexpr idx_t nq = 2;
    constexpr idx_t k = 8;

    std::vector<uint8_t> xb = makeBinaryVecs(nb, 81);
    const std::vector<idx_t> selfDbIds = {0, 2};

    std::vector<float> xq((size_t)nq * (size_t)kDim);
    for (idx_t i = 0; i < nq; ++i) {
        std::vector<float> query = makeMatchedFloatQuery(
                xb.data() + (size_t)selfDbIds[(size_t)i] * (size_t)kCodeSize);
        std::copy(
                query.begin(),
                query.end(),
                xq.begin() + (size_t)i * (size_t)kDim);
    }

    NpuIndexBinaryFlatConfig cfg;
    cfg.device = 0;
    StandardNpuResources res;

    NpuIndexBinaryFlat npu(&res, kDim, cfg);
    npu.add(nb, xb.data());

    std::vector<float> distances((size_t)nq * (size_t)k);
    std::vector<idx_t> labels((size_t)nq * (size_t)k);
    npu.searchFloat(nq, xq.data(), k, distances.data(), labels.data());

    for (idx_t i = 0; i < nq; ++i) {
        const size_t row = (size_t)i * (size_t)k;
        const float* query = xq.data() + (size_t)i * (size_t)kDim;

        EXPECT_EQ(labels[row], selfDbIds[(size_t)i]) << "i=" << i;
        EXPECT_NEAR(distances[row], (float)kDim, 1e-3f) << "i=" << i;

        for (idx_t j = 0; j < nb; ++j) {
            const size_t idx = row + (size_t)j;
            ASSERT_GE(labels[idx], 0);
            ASSERT_LT(labels[idx], nb);
            EXPECT_NEAR(
                    distances[idx],
                    referenceBinaryFloatSim(
                            xb.data() + (size_t)labels[idx] * (size_t)kCodeSize,
                            query),
                    1e-3f)
                    << "i=" << i << " j=" << j;
        }
        for (idx_t j = nb; j < k; ++j) {
            EXPECT_EQ(labels[row + (size_t)j], -1) << "i=" << i << " j=" << j;
        }
    }
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    faiss::npu::setTestSeed(102);
    return RUN_ALL_TESTS();
}
