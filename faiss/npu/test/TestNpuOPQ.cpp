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
#include <faiss/VectorTransform.h>
#include <faiss/impl/FaissException.h>
#include <faiss/npu/NpuIndexIVFPQ.h>
#define private public
#include <faiss/npu/impl/OPQ.h>
#undef private
#include <faiss/npu/NpuOPQ.h>
#include <faiss/npu/NpuResources.h>
#include <faiss/npu/StandardNpuResources.h>
#include <faiss/npu/test/TestAclFault.h>
#include <faiss/npu/test/TestUtils.h>
#include <faiss/npu/utils/CopyUtils.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/DeviceVector.h>
#include <faiss/utils/distances.h>

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_set>
#include <vector>

using namespace faiss::npu;
using faiss::idx_t;

// 逐元素对比两个数组, 累计最大绝对/相对误差
static void compareArrays(
        const std::vector<float>& ref,
        const std::vector<float>& got,
        const char* name,
        float* maxAbs,
        float* maxRel) {
    ASSERT_EQ(ref.size(), got.size()) << name << ": size mismatch";
    float ma = 0.0f, mr = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        float d = std::fabs(ref[i] - got[i]);
        float rel = d / (1.0f + std::fabs(ref[i]));
        ma = std::max(ma, d);
        mr = std::max(mr, rel);
    }
    printf("[COMPARE] %s: size=%zu maxAbsDiff=%.6g maxRelDiff=%.6g\n",
           name,
           ref.size(),
           ma,
           mr);
    *maxAbs = std::max(*maxAbs, ma);
    *maxRel = std::max(*maxRel, mr);
}

class TestNpuOpq : public ::testing::Test {
   protected:
    void SetUp() override {
        FAISS_NPU_SKIP_IF_NO_DEVICE();
        resources_ = std::make_shared<StandardNpuResources>();
        setCurrentDevice(0);
        d_ = 128;
        M_ = 8;
        nb_ = 10000;
        nq_ = 4;
    }

    void TearDown() override {
        if (resources_) {
            aclrtStream stream =
                    resources_->getResources()->getDefaultStream(0);
            aclrtSynchronizeStream(stream);
        }
    }

    std::shared_ptr<StandardNpuResources> resources_;
    int d_;
    int M_;
    idx_t nb_;
    idx_t nq_;
};

TEST_F(TestNpuOpq, TestConstructionAndSubQuantizerContracts) {
    auto resources = resources_->getResources();

    EXPECT_FAISS_THROW(NpuOPQMatrix(nullptr, 8, 2));
    EXPECT_FAISS_THROW(OPQ(std::shared_ptr<NpuResources>(), 8, 2, 8));
    EXPECT_FAISS_THROW(OPQ(resources, 0, 2, 8));
    EXPECT_FAISS_THROW(OPQ(resources, 8, 0, 8));
    EXPECT_FAISS_THROW(OPQ(resources, 8, 2, 0));
    EXPECT_FAISS_THROW(OPQ(resources, 8, 3, 8));

    OPQ opq(resources, 8, 2, 8);
    EXPECT_FAISS_THROW(opq.setNumSubQuantizers(0));
    EXPECT_FAISS_THROW(opq.setNumSubQuantizers(3));
    EXPECT_NO_THROW(opq.setNumSubQuantizers(4));
}

TEST_F(TestNpuOpq, TestExplicitOutputDimensions) {
    auto resources = resources_->getResources();
    OPQ reduced(resources, 8, 2, 4);
    OPQ padded(resources, 8, 2, 16);
    const std::vector<float> input = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<float> reducedOutput(4, 0.0f);
    std::vector<float> paddedOutput(16, 0.0f);

    std::vector<float> reducedRotation(4 * 8, 0.0f);
    std::vector<float> paddedRotation(16 * 8, 0.0f);
    for (int row = 0; row < 4; ++row) {
        reducedRotation[static_cast<size_t>(row) * 8 + row] = 1.0f;
    }
    for (int row = 0; row < 16; ++row) {
        paddedRotation[static_cast<size_t>(row) * 8 + (row % 8)] = 1.0f;
    }
    ASSERT_NO_THROW(reduced.apply(
            1, input.data(), reducedRotation.data(), reducedOutput.data()));
    for (size_t i = 0; i < reducedOutput.size(); ++i) {
        EXPECT_NEAR(reducedOutput[i], input[i], 1e-5f);
    }
    ASSERT_NO_THROW(padded.apply(
            1, input.data(), paddedRotation.data(), paddedOutput.data()));
    for (size_t i = 0; i < paddedOutput.size(); ++i) {
        EXPECT_NEAR(paddedOutput[i], input[i % input.size()], 1e-5f);
    }
}

TEST_F(TestNpuOpq, TestTrainAndApplyRejectInvalidHostArguments) {
    NpuOPQMatrix wrapper(resources_.get(), 8, 2);
    std::vector<float> data(8, 1.0f);
    std::vector<float> out(8);

    EXPECT_FAISS_THROW(wrapper.apply_noalloc(1, data.data(), out.data()));
    wrapper.is_trained = true;
    wrapper.A.clear();
    EXPECT_FAISS_THROW(wrapper.apply_noalloc(1, data.data(), out.data()));

    OPQ opq(resources_->getResources(), 8, 2, 8);
    std::vector<float> rotation;
    EXPECT_FAISS_THROW(opq.train(0, data.data(), 1, 1, 1, 1, false, rotation));
    EXPECT_FAISS_THROW(opq.train(1, nullptr, 1, 1, 1, 1, false, rotation));
    EXPECT_FAISS_THROW(opq.train(1, data.data(), 0, 1, 1, 1, false, rotation));

    EXPECT_FAISS_THROW(opq.apply(0, data.data(), data.data(), out.data()));
    EXPECT_FAISS_THROW(opq.apply(1, nullptr, data.data(), out.data()));
    EXPECT_FAISS_THROW(opq.apply(1, data.data(), nullptr, out.data()));
    EXPECT_FAISS_THROW(opq.apply(1, data.data(), data.data(), nullptr));
}

TEST_F(TestNpuOpq, TestTrainRejectsMismatchedInitialRotation) {
    OPQ opq(resources_->getResources(), 8, 2, 8);
    const std::vector<float> data(256 * 8, 1.0f);
    std::vector<float> rotation(8, 0.0f);

    EXPECT_FAISS_THROW(
            opq.train(256, data.data(), 1, 1, 1, 256, false, rotation));
    EXPECT_EQ(rotation.size(), static_cast<size_t>(8));
}

TEST_F(TestNpuOpq, TestDirectApplyInitializesAndInvalidatesRotationCache) {
    auto resources = resources_->getResources();
    constexpr int dim = 8;
    constexpr int outputDim = 4;
    OPQ opq(resources, dim, 2, outputDim);

    std::vector<float> input = {
            1.0f, 2.0f, 3.0f, 4.0f, -1.0f, -2.0f, -3.0f, -4.0f};
    input.insert(input.end(), {0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 3.5f, 2.5f, 1.5f});
    std::vector<float> rotation(static_cast<size_t>(outputDim) * dim, 0.0f);
    for (int row = 0; row < outputDim; ++row) {
        rotation[static_cast<size_t>(row) * dim + row] = 1.0f;
    }
    std::vector<float> output(input.size() / dim * outputDim);

    ASSERT_NO_THROW(opq.apply(2, input.data(), rotation.data(), output.data()));
    const std::vector<float> expected = {
            1.0f, 2.0f, 3.0f, 4.0f, 0.5f, 1.5f, 2.5f, 3.5f};
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(output[i], expected[i], 1e-5f);
    }

    // The unchanged matrix must reuse the cached device transpose and still
    // produce the same observable transform.
    std::fill(output.begin(), output.end(), 0.0f);
    ASSERT_NO_THROW(opq.apply(2, input.data(), rotation.data(), output.data()));
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(output[i], expected[i], 1e-5f);
    }

    rotation[0] = 2.0f;
    std::fill(output.begin(), output.end(), 0.0f);
    ASSERT_NO_THROW(opq.apply(2, input.data(), rotation.data(), output.data()));
    EXPECT_FLOAT_EQ(output[0], 2.0f);
    EXPECT_FLOAT_EQ(output[4], 1.0f);
}

TEST_F(TestNpuOpq, TestIterativeTrainingSubsamplesAndReusesRotation) {
    constexpr int dim = 32;
    constexpr int subQuantizers = 2;
    constexpr idx_t trainCount = 512;
    constexpr size_t maxTrainPoints = 256;

    NpuOPQMatrix opq(resources_.get(), dim, subQuantizers, dim);
    opq.niter = 2;
    opq.niter_pq_0 = 1;
    opq.niter_pq = 1;
    opq.max_train_points = maxTrainPoints;
    opq.verbose = true;
    opq.A.assign(static_cast<size_t>(dim) * dim, 0.0f);
    for (int i = 0; i < dim; ++i) {
        opq.A[static_cast<size_t>(i) * dim + i] = 1.0f;
    }

    std::vector<float> training(static_cast<size_t>(trainCount) * dim);
    fillRatio(training, 17, 251);

    // A supplied rotation covers the warm-start branch; maxTrainPoints forces
    // deterministic subsampling before two outer iterations reuse PQ state.
    ASSERT_NO_THROW(opq.train(trainCount, training.data()));
    ASSERT_TRUE(opq.is_trained);
    ASSERT_EQ(opq.A.size(), static_cast<size_t>(dim) * dim);

    std::vector<float> transformed(static_cast<size_t>(trainCount) * dim);
    ASSERT_NO_THROW(
            opq.apply_noalloc(trainCount, training.data(), transformed.data()));
    expectAllFinite(transformed);

    // Changing A must invalidate the cached device transpose before applying
    // the second rotation.
    std::vector<float> probe(dim, 0.0f);
    probe[0] = 1.0f;
    std::vector<float> probeOutput(dim, 0.0f);
    for (float coefficient : {1.0f, 2.0f}) {
        opq.A[0] = coefficient;
        ASSERT_NO_THROW(opq.apply_noalloc(1, probe.data(), probeOutput.data()));
        EXPECT_FLOAT_EQ(probeOutput[0], coefficient);
    }
    ASSERT_NO_THROW(
            opq.apply_noalloc(trainCount, training.data(), transformed.data()));
    expectAllFinite(transformed);
}

// ============================================================
// 用例: 对比 CPU 与 NPU 训练得到的 OPQ 旋转矩阵 A
// 使用相同训练数据 / 相同参数 (niter 等), 期望两者一致。
// 覆盖 d2 < d (降维), d2 == d, d2 > d (输入补零到 d2) 三种情形。
// ============================================================
TEST_F(TestNpuOpq, TestCpuNpuTrainProduceSameMatrix) {
    setTestSeed(12345);
    std::vector<float> xb = randVecs((size_t)nb_, (size_t)d_);

    const std::vector<int> d2List = {64, 128, 192}; // d2 < d, d2 == d, d2 > d
    for (int d2 : d2List) {
        printf("\n===== d2 = %d =====\n", d2);

        // ---- CPU 训练 ----
        faiss::OPQMatrix opq(d_, M_, d2);
        opq.niter_pq_0 = 1;
        opq.niter = 1;
        opq.train(nb_, xb.data());
        ASSERT_TRUE(opq.is_trained);

        // ---- NPU 训练 (同一份数据, 同一组参数) ----
        faiss::npu::NpuOPQMatrix nopq(resources_.get(), d_, M_, d2);
        nopq.niter_pq_0 = 1;
        nopq.niter = 1;
        nopq.train(nb_, xb.data());
        ASSERT_TRUE(nopq.is_trained);

        // ---- 对比旋转矩阵 A (d2 x d, 行主序) ----
        ASSERT_EQ(opq.A.size(), nopq.A.size());
        float maxAbsDiff = 0.0f, maxRelDiff = 0.0f;
        compareArrays(opq.A, nopq.A, "OPQ-A", &maxAbsDiff, &maxRelDiff);
        printf("[COMPARE] trained OPQ A (d2=%d): maxAbsDiff=%.6g "
               "maxRelDiff=%.6g\n",
               d2,
               maxAbsDiff,
               maxRelDiff);
        EXPECT_LT(maxRelDiff, 1e-2f);
    }
}

// ============================================================
// 用例: 端到端 OPQ + IVFPQ 检索, 对比 CPU 与 NPU
// CPU/NPU 各自训练 OPQ 旋转矩阵 (同一份数据, 同一组参数), 验证 A 与
// 变换后数据一致; 两端 IVFPQ 使用同一份 (NPU 变换的) 数据训练/入库/检索
// (与 TestNpuIVFPQ::TestEndToEndPrecision 的 "相同输入对比" 前提一致),
// 对比 L1 粗量化分配与检索 top-k 结果。
// ============================================================
TEST_F(TestNpuOpq, TestEndToEndOpqIvfpqVsCpu) {
    // IVFPQ 参数与 TestNpuIVFPQ::TestEndToEndPrecision 对齐:
    // nlist=1024, M=2, nbits=8, nprobe=32, IP 度量, spherical,
    // by_residual=false
    constexpr idx_t nlist = 1024;
    constexpr int M_ivf = 2;
    constexpr int nbits = 8;
    constexpr int k = 10;
    constexpr idx_t nprobe = 32;

    setTestSeed(12345);
    std::vector<float> xb = randVecs((size_t)nb_, (size_t)d_);
    std::vector<float> xq = randVecs((size_t)nq_, (size_t)d_);
    faiss::fvec_renorm_L2(d_, nb_, xb.data());
    faiss::fvec_renorm_L2(d_, nq_, xq.data());
    std::vector<idx_t> ids(nb_);
    std::iota(ids.begin(), ids.end(), 0);

    // ---- CPU: OPQ 训练 + 变换 ----
    faiss::OPQMatrix opq(d_, M_);
    opq.niter = 1;
    opq.niter_pq_0 = 1;
    opq.niter_pq = 1;
    opq.train(nb_, xb.data());
    ASSERT_TRUE(opq.is_trained);

    std::vector<float> xbT((size_t)nb_ * d_);
    std::vector<float> xqT((size_t)nq_ * d_);
    opq.apply_noalloc(nb_, xb.data(), xbT.data());
    opq.apply_noalloc(nq_, xq.data(), xqT.data());

    // ---- NPU: OPQ 训练 + 变换 (同一份数据, 同一组参数) ----
    faiss::npu::NpuOPQMatrix nopq(resources_.get(), d_, M_);
    nopq.niter = 1;
    nopq.niter_pq_0 = 1;
    nopq.niter_pq = 1;
    nopq.train(nb_, xb.data());
    ASSERT_TRUE(nopq.is_trained);

    std::vector<float> xbTN((size_t)nb_ * d_);
    std::vector<float> xqTN((size_t)nq_ * d_);
    nopq.apply_noalloc(nb_, xb.data(), xbTN.data());
    nopq.apply_noalloc(nq_, xq.data(), xqTN.data());

    // ---- OPQ 一致性: 旋转矩阵 A 与变换后数据 ----
    float maxAbs = 0.0f, maxRel = 0.0f;
    compareArrays(opq.A, nopq.A, "OPQ-A", &maxAbs, &maxRel);
    EXPECT_LT(maxRel, 1e-2f);
    maxAbs = 0.0f;
    maxRel = 0.0f;
    compareArrays(xbT, xbTN, "OPQ-xbT", &maxAbs, &maxRel);
    compareArrays(xqT, xqTN, "OPQ-xqT", &maxAbs, &maxRel);
    EXPECT_LT(maxRel, 1e-1f);

    // 两端 IVFPQ 使用同一份 (NPU 变换的) 数据训练/检索, 与
    // TestEndToEndPrecision 的 "相同输入对比" 前提一致; OPQ 训练
    // 一致性由上面的 A/变换数据对比 + TestCpuNpuTrainProduceSameMatrix 覆盖。
    const float* xbUsed = xbTN.data();
    const float* xqUsed = xqTN.data();

    // ---- CPU 参考: IndexIVFPQ 训练/入库/检索 ----
    auto quantizer = std::make_unique<faiss::IndexFlatL2>(d_);
    auto cpuIndex = std::make_unique<faiss::IndexIVFPQ>(
            quantizer.get(),
            d_,
            nlist,
            M_ivf,
            nbits,
            faiss::METRIC_INNER_PRODUCT);
    cpuIndex->cp.spherical = true;
    cpuIndex->cp.niter = 1;
    cpuIndex->cp.seed = 1234;
    cpuIndex->cp.nredo = 1;
    cpuIndex->pq.cp = cpuIndex->cp;
    cpuIndex->pq.cp.spherical = false;
    cpuIndex->by_residual = false;
    cpuIndex->train(nb_, xbUsed);
    ASSERT_TRUE(cpuIndex->is_trained);
    cpuIndex->add_with_ids(nb_, xbUsed, ids.data());
    cpuIndex->nprobe = nprobe;
    std::vector<float> cpuDists((size_t)nq_ * k);
    std::vector<idx_t> cpuLabels((size_t)nq_ * k);
    cpuIndex->search(nq_, xqUsed, k, cpuDists.data(), cpuLabels.data());

    // ---- NPU: NpuIndexIVFPQ 训练/入库/检索 ----
    NpuIndexIVFPQConfig config;
    config.useFloat16LookupTables = true;
    config.useNpuTrain = true;
    config.cp = cpuIndex->cp;
    config.cp.max_points_per_centroid = (int)nb_;
    NpuIndexIVFPQ npuIndex(
            resources_.get(),
            d_,
            nlist,
            M_ivf,
            nbits,
            faiss::METRIC_INNER_PRODUCT,
            false,
            config);
    npuIndex.pq.cp = cpuIndex->pq.cp;
    npuIndex.train(nb_, xbUsed);
    ASSERT_TRUE(npuIndex.is_trained);
    npuIndex.add_with_ids(nb_, xbUsed, ids.data());
    ASSERT_EQ(npuIndex.ntotal, nb_);
    npuIndex.nprobe = nprobe;
    std::vector<float> npuDists((size_t)nq_ * k);
    std::vector<idx_t> npuLabels((size_t)nq_ * k);
    faiss::SearchParametersIVF params;
    params.nprobe = nprobe;
    npuIndex.search(nq_, xqUsed, k, npuDists.data(), npuLabels.data(), &params);

    // ---- 对比: L1 粗量化分配一致率 ----
    std::vector<idx_t> npuAssign(nb_, -1);
    for (idx_t l = 0; l < nlist; l++) {
        auto npuIdsL = npuIndex.getListIndices(l);
        for (idx_t id : npuIdsL) {
            if (id >= 0 && id < nb_) {
                npuAssign[id] = l;
            }
        }
    }
    std::vector<idx_t> cpuAssign(nb_);
    cpuIndex->quantizer->assign(nb_, xbUsed, cpuAssign.data());
    int l1Match = 0;
    for (idx_t i = 0; i < nb_; i++) {
        if (cpuAssign[i] == npuAssign[i]) {
            l1Match++;
        }
    }
    double l1Rate = 100.0 * l1Match / nb_;
    printf("[COMPARE] OPQ+IVFPQ end-to-end: L1 assignment match = %.1f%% "
           "(%d/%d)\n",
           l1Rate,
           l1Match,
           (int)nb_);
    EXPECT_GE((double)l1Match / nb_, 0.7);

    // ---- 对比: 检索 top-k 标签集合重合率 ----
    int overlapTotal = 0;
    for (idx_t i = 0; i < nq_; i++) {
        for (int j = 0; j < k; j++) {
            const idx_t cpuLabel = cpuLabels[i * k + j];
            if (cpuLabel < 0) {
                continue;
            }
            for (int p = 0; p < k; p++) {
                if (cpuLabel == npuLabels[i * k + p]) {
                    overlapTotal++;
                    break;
                }
            }
        }
    }
    double overlap = 100.0 * overlapTotal / (nq_ * k);
    printf("[COMPARE] OPQ+IVFPQ end-to-end: overlap@%d = %.1f%% (%d/%d)\n",
           k,
           overlap,
           overlapTotal,
           (int)(nq_ * k));
    EXPECT_GE(overlap, 70.0);
}

struct OpqTrainingCase {
    int inputDim;
    int outputDim;
    idx_t trainCount;
    size_t maxTrainPoints;
    int iterations;
    bool verbose;
    int multiplier;
    int modulus;
    float offset;
};

static void checkOpqTrainingAndApply(
        const std::shared_ptr<NpuResources>& resources,
        const OpqTrainingCase& config) {
    SCOPED_TRACE(config.outputDim);
    OPQ opq(resources, config.inputDim, 2, config.outputDim);
    std::vector<float> trainingData(
            static_cast<size_t>(config.trainCount) * config.inputDim);
    for (size_t i = 0; i < trainingData.size(); ++i) {
        trainingData[i] =
                static_cast<float>((i * config.multiplier) % config.modulus) /
                        static_cast<float>(config.modulus) +
                config.offset;
    }

    std::vector<float> rotation;
    ASSERT_NO_THROW(opq.train(
            config.trainCount,
            trainingData.data(),
            config.iterations,
            config.iterations,
            config.iterations,
            config.maxTrainPoints,
            config.verbose,
            rotation));
    EXPECT_EQ(
            rotation.size(),
            static_cast<size_t>(config.outputDim) * config.inputDim);
    expectAllFinite(rotation);

    std::vector<float> output(
            static_cast<size_t>(config.trainCount) * config.outputDim);
    ASSERT_NO_THROW(opq.apply(
            config.trainCount,
            trainingData.data(),
            rotation.data(),
            output.data()));
    expectAllFinite(output);
}

// OPQ::train + OPQ::apply across the output-dimension and iteration modes:
// padded output (outputDim > inputDim), reduced output (outputDim < inputDim),
// equal dimensions with multi-iteration hot start, deterministic subsampling
// (maxTrainPoints < trainCount) and the verbose logging path. Every case must
// produce a finite outputDim x inputDim rotation that applies cleanly.
TEST_F(TestNpuOpq, TrainOutputDimensionAndIterationModes) {
    auto resources = resources_->getResources();
    const OpqTrainingCase cases[] = {
            // inDim outDim n     maxPts iter verbose mul mod offset
            {32, 64, 256, 256, 1, false, 7, 101, 0.0f},
            {64, 32, 256, 256, 1, false, 11, 103, 0.0f},
            // Two iterations reuse centroids; 512 of 1024 inputs are sampled.
            {32, 32, 1024, 512, 2, false, 19, 107, -0.5f},
            {64, 32, 300, 256, 2, true, 11, 97, 0.0f},
            {32, 64, 300, 300, 1, false, 17, 89, 0.0f},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        SCOPED_TRACE(::testing::Message() << "case " << i);
        checkOpqTrainingAndApply(resources, cases[i]);
    }
}

TEST_F(TestNpuOpq, TrainWithFewSamplesAndEmptyClusterSplits) {
    auto resources = resources_->getResources();
    constexpr int dim = 32;
    constexpr int subQuantizers = 2;
    // ksub is 256; trainCount = 256 exercises n <= nlist and duplicate points
    constexpr idx_t trainCount = 256;

    OPQ opq(resources, dim, subQuantizers, dim);

    // Highly repetitive data so many centroids have 0 members, triggering
    // empty-cluster splits
    std::vector<float> trainingData(
            static_cast<size_t>(trainCount) * dim, 0.0f);
    for (idx_t i = 0; i < trainCount; ++i) {
        const float val = (i < 128) ? 1.0f : -1.0f;
        for (int j = 0; j < dim; ++j) {
            trainingData[static_cast<size_t>(i) * dim + j] =
                    val * static_cast<float>(j + 1);
        }
    }

    std::vector<float> rotation;
    ASSERT_NO_THROW(opq.train(
            trainCount,
            trainingData.data(),
            /*niter=*/1,
            /*niterPq0=*/1,
            /*niterPq=*/1,
            /*maxTrainPoints=*/trainCount,
            /*verbose=*/false,
            rotation));
    EXPECT_EQ(rotation.size(), static_cast<size_t>(dim) * dim);
    expectAllFinite(rotation);
}

TEST_F(TestNpuOpq, OpqTrainDimensionExpansionAndWarmStart) {
    auto resources = resources_->getResources();
    int d_in = 32;
    int d_out = 64;
    int M = 4; // dsub = 64 / 4 = 16
    int n = 600;

    OPQ opq(resources, d_in, M, d_out);

    std::vector<float> data(static_cast<size_t>(n) * d_in);
    fillRatio(data, 13, 97);

    std::vector<float> A;
    ASSERT_NO_THROW(opq.train(
            n,
            data.data(),
            /*niter=*/2,
            /*niterPq0=*/1,
            /*niterPq=*/1,
            /*maxTrainPoints=*/300,
            /*verbose=*/true,
            A));

    EXPECT_EQ(A.size(), static_cast<size_t>(d_out) * d_in);

    std::vector<float> out1(static_cast<size_t>(n) * d_out);
    std::vector<float> out2(static_cast<size_t>(n) * d_out);
    ASSERT_NO_THROW(opq.apply(n, data.data(), A.data(), out1.data()));
    ASSERT_NO_THROW(opq.apply(n, data.data(), A.data(), out2.data()));
    for (size_t i = 0; i < out1.size(); ++i) {
        EXPECT_FLOAT_EQ(out1[i], out2[i]);
    }

    std::vector<float> modifiedA = A;
    modifiedA[0] += 0.1f;
    ASSERT_NO_THROW(opq.apply(n, data.data(), modifiedA.data(), out2.data()));
}

TEST_F(TestNpuOpq, OpqParameterAndDimensionBoundaries) {
    auto resources = resources_->getResources();
    OPQ opq(resources, 64, 8, 64);

    // 1. matmul_ validations
    std::vector<float> mA = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> mB = {1.0f, 0.0f, 0.0f, 1.0f};
    std::vector<float> mC(4, 0.0f);
    EXPECT_FAISS_THROW(opq.matmul_(0, 2, 2, mA.data(), mB.data(), mC.data()));
    EXPECT_FAISS_THROW(opq.matmul_(2, 0, 2, mA.data(), mB.data(), mC.data()));
    EXPECT_FAISS_THROW(opq.matmul_(2, 2, 0, mA.data(), mB.data(), mC.data()));
    EXPECT_FAISS_THROW(opq.matmul_(2, 2, 2, nullptr, mB.data(), mC.data()));
    EXPECT_FAISS_THROW(opq.matmul_(2, 2, 2, mA.data(), nullptr, mC.data()));
    EXPECT_FAISS_THROW(opq.matmul_(2, 2, 2, mA.data(), mB.data(), nullptr));
    EXPECT_NO_THROW(
            opq.matmul_(2, 2, 2, mA.data(), mB.data(), mC.data(), false));

    // 2. matmulTransposeA_ validations
    EXPECT_FAISS_THROW(
            opq.matmulTransposeA_(0, 2, 2, mA.data(), mB.data(), mC.data()));
    EXPECT_FAISS_THROW(
            opq.matmulTransposeA_(2, 0, 2, mA.data(), mB.data(), mC.data()));
    EXPECT_FAISS_THROW(
            opq.matmulTransposeA_(2, 2, 0, mA.data(), mB.data(), mC.data()));
    EXPECT_FAISS_THROW(
            opq.matmulTransposeA_(2, 2, 2, nullptr, mB.data(), mC.data()));
    EXPECT_FAISS_THROW(
            opq.matmulTransposeA_(2, 2, 2, mA.data(), nullptr, mC.data()));
    EXPECT_FAISS_THROW(
            opq.matmulTransposeA_(2, 2, 2, mA.data(), mB.data(), nullptr));
    EXPECT_NO_THROW(
            opq.matmulTransposeA_(2, 2, 2, mA.data(), mB.data(), mC.data()));

    // 3. svd_ validations
    std::vector<float> vt(4), u(4), s(2);
    EXPECT_FAISS_THROW(opq.svd_(0, 2, mA.data(), vt, u, s));
    EXPECT_FAISS_THROW(opq.svd_(2, 0, mA.data(), vt, u, s));
    EXPECT_FAISS_THROW(opq.svd_(2, 2, nullptr, vt, u, s));
    EXPECT_NO_THROW(opq.svd_(2, 2, mA.data(), vt, u, s));

    // 4. distAssign_ validations
    std::vector<float> xData(64 * 16, 1.0f);
    std::vector<float> cData(64 * 16, 0.5f);
    std::vector<int64_t> assign(64);
    EXPECT_FAISS_THROW(
            opq.distAssign_(0, 16, 64, xData.data(), cData.data(), assign));
    EXPECT_FAISS_THROW(
            opq.distAssign_(64, 0, 64, xData.data(), cData.data(), assign));
    EXPECT_FAISS_THROW(
            opq.distAssign_(64, 16, 0, xData.data(), cData.data(), assign));
    EXPECT_FAISS_THROW(
            opq.distAssign_(64, 16, 64, nullptr, cData.data(), assign));
    EXPECT_FAISS_THROW(
            opq.distAssign_(64, 16, 64, xData.data(), nullptr, assign));
    EXPECT_FAISS_THROW(
            opq.distAssign_(64, 16, 32, xData.data(), cData.data(), assign));
    EXPECT_NO_THROW(
            opq.distAssign_(64, 16, 64, xData.data(), cData.data(), assign));

    // 5. train with subsampling and verbose
    constexpr int nTrain = 512;
    std::vector<float> xTrain(nTrain * 64);
    fillScaled(xTrain, 37, 0.02f);
    std::vector<float> A_sub;
    EXPECT_NO_THROW(
            opq.train(nTrain, xTrain.data(), 1, 1, 1, 256, true, A_sub));
    EXPECT_EQ(A_sub.size(), 64 * 64);
}

// Scratch-buffer growth policy of OPQ::ensureBuffer_, the svd_ output-size
// guards, and the subquantizer guard reached through NpuOPQMatrix::train. The
// numerical matmul_/matmulTransposeA_/svd_ behaviour is covered by the
// Rectangular* tests.
TEST_F(TestNpuOpq, AdvancedOPQAndNpuOPQBoost) {
    auto resources = resources_->getResources();
    OPQ opq(resources, 16, 2, 16);

    // 1. ensureBuffer_ keeps an oversized buffer and reallocates to grow.
    void* ptr = nullptr;
    size_t bytes = 0;
    EXPECT_EQ(opq.ensureBuffer_(ptr, bytes, 0), nullptr);
    EXPECT_NE(opq.ensureBuffer_(ptr, bytes, 1024), nullptr);
    EXPECT_EQ(bytes, 1024);
    void* before = ptr;
    opq.ensureBuffer_(ptr, bytes, 512);
    EXPECT_EQ(ptr, before);
    EXPECT_EQ(bytes, 1024);
    // Growing past the current capacity must raise the recorded size. The
    // address is deliberately not asserted: ensureBuffer_ frees before it
    // reallocates, so the allocator may legitimately hand back the same block.
    opq.ensureBuffer_(ptr, bytes, 2048);
    EXPECT_NE(ptr, nullptr);
    EXPECT_EQ(bytes, 2048);
    EXPECT_EQ(opq.ensureBuffer_(ptr, bytes, 0), nullptr);
    EXPECT_EQ(ptr, nullptr);
    EXPECT_EQ(bytes, 0);

    // 2. svd_ rejects undersized output containers.
    std::vector<float> xxr = {1.0f, 0.0f, 0.0f, 1.0f}; // 2x2 identity
    std::vector<float> vt(4), u(4), sing_val(2);
    std::vector<float> bad_vt(3);
    std::vector<float> bad_u(3);
    std::vector<float> bad_sing_val(1);
    EXPECT_FAISS_THROW(opq.svd_(2, 2, xxr.data(), bad_vt, u, sing_val));
    EXPECT_FAISS_THROW(opq.svd_(2, 2, xxr.data(), vt, bad_u, sing_val));
    EXPECT_FAISS_THROW(opq.svd_(2, 2, xxr.data(), vt, u, bad_sing_val));

    // 3. A subquantizer count that does not divide d must be rejected.
    NpuOPQMatrix mat(resources_.get(), 16, 2, 16);
    mat.M = 3;
    EXPECT_FAISS_THROW(mat.train(10, nullptr));
}

TEST_F(TestNpuOpq, KmeansInitializesEmptyCentroidsAndReusesThemForLargerInput) {
    constexpr int dim = 16;
    constexpr int clusters = 1024;
    OPQ opq(resources_->getResources(), dim, 1, dim);
    std::vector<float> data(clusters * dim, 0.25f);
    for (int i = 0; i < clusters; ++i) {
        for (int j = 0; j < 10; ++j) {
            data[i * dim + j] = ((i >> j) & 1) ? 1.0f : -1.0f;
        }
    }
    std::vector<float> centroids;
    std::vector<int64_t> assignments;
    // Parameter validation tests covering throwing branches
    EXPECT_FAISS_THROW(opq.kmeansNpu_(
            0, dim, clusters, data.data(), centroids, 1, assignments));
    EXPECT_FAISS_THROW(opq.kmeansNpu_(
            clusters, 0, clusters, data.data(), centroids, 1, assignments));
    EXPECT_FAISS_THROW(opq.kmeansNpu_(
            clusters, dim, 0, data.data(), centroids, 1, assignments));
    EXPECT_FAISS_THROW(opq.kmeansNpu_(
            clusters, dim, clusters, data.data(), centroids, 0, assignments));
    EXPECT_FAISS_THROW(opq.kmeansNpu_(
            clusters, dim, clusters, nullptr, centroids, 1, assignments));
    centroids.assign(10, 0.0f);
    EXPECT_FAISS_THROW(opq.kmeansNpu_(
            clusters, dim, clusters, data.data(), centroids, 1, assignments));
    centroids.clear();
    ASSERT_NO_THROW(opq.kmeansNpu_(
            clusters, dim, clusters, data.data(), centroids, 1, assignments));
    ASSERT_EQ(centroids.size(), data.size());
    ASSERT_EQ(assignments.size(), clusters);
    EXPECT_EQ(
            std::unordered_set<int64_t>(assignments.begin(), assignments.end())
                    .size(),
            clusters);
    for (int i = 0; i < clusters; ++i) {
        ASSERT_GE(assignments[i], 0);
        ASSERT_LT(assignments[i], clusters);
        for (int j = 0; j < dim; ++j) {
            EXPECT_FLOAT_EQ(
                    centroids[assignments[i] * dim + j], data[i * dim + j]);
        }
    }

    std::vector<float> expanded = data;
    for (float value : data) {
        expanded.push_back(value + 0.0625f);
    }
    const float* trainData = expanded.data();
    ASSERT_NO_THROW(opq.kmeansNpu_(
            2 * clusters, dim, clusters, trainData, centroids, 2, assignments));
    ASSERT_EQ(assignments.size(), 2 * clusters);
    for (int i = 0; i < 2 * clusters; ++i) {
        ASSERT_GE(assignments[i], 0);
        ASSERT_LT(assignments[i], clusters);
    }
}

TEST_F(TestNpuOpq,
       RectangularMatmulMatchesHostReferenceWithDeviceRightOperand) {
    auto resources = resources_->getResources();
    const auto stream = resources->getDefaultStreamCurrentDevice();
    OPQ opq(resources, 16, 2, 16);
    // The last shape repeats the first on purpose: it re-enters with the
    // device-side B buffer already cached, so the cache-reuse assertions
    // below observe a hit rather than a fresh allocation.
    const int shapes[][3] = {{1, 8, 16}, {17, 16, 32}, {3, 8, 8}, {1, 8, 16}};
    for (const auto& shape : shapes) {
        const int n = shape[0], k = shape[1], m = shape[2];
        SCOPED_TRACE(::testing::Message() << n << "x" << k << "x" << m);
        std::vector<float> a(n * k), b(k * m), expected(n * m, 0.0f);
        for (size_t i = 0; i < a.size(); ++i) {
            a[i] = (static_cast<int>(i % 11) - 5) / 4.0f;
        }
        for (size_t i = 0; i < b.size(); ++i) {
            b[i] = (static_cast<int>(i % 7) - 3) / 8.0f;
        }
        for (int row = 0; row < n; ++row) {
            for (int col = 0; col < m; ++col) {
                for (int inner = 0; inner < k; ++inner) {
                    expected[row * m + col] +=
                            a[row * k + inner] * b[inner * m + col];
                }
            }
        }
        DeviceVector<float> deviceB(
                resources.get(),
                AllocInfo(AllocType::Other, 0, MemorySpace::Device, stream));
        deviceB.resize(b.size(), stream);
        toDevice(b.data(), deviceB.data(), b.size(), stream);
        for (bool onDevice : {false, true}) {
            SCOPED_TRACE(onDevice);
            const auto cachedB = opq.cache_.mmB;
            const auto cachedBytes = opq.cache_.mmBBytes;
            std::vector<float> actual(expected.size(), 99.0f);
            const float* bData = onDevice ? deviceB.data() : b.data();
            ASSERT_NO_THROW(opq.matmul_(
                    n, k, m, a.data(), bData, actual.data(), onDevice));
            for (size_t i = 0; i < expected.size(); ++i) {
                EXPECT_NEAR(actual[i], expected[i], 1e-4f);
            }
            if (onDevice) {
                EXPECT_EQ(opq.cache_.mmB, cachedB);
                EXPECT_EQ(opq.cache_.mmBBytes, cachedBytes);
            }
        }
    }
}

TEST_F(TestNpuOpq, TransposedMatmulUsesNoncontiguousInputStrides) {
    OPQ opq(resources_->getResources(), 16, 2, 16);
    const int shapes[][3] = {{3, 8, 5}, {17, 16, 9}, {2, 4, 3}};
    for (const auto& shape : shapes) {
        const int n = shape[0], k = shape[1], m = shape[2];
        SCOPED_TRACE(::testing::Message() << n << "x" << k << "x" << m);
        std::vector<float> a(k * n), b(k * m), actual(n * m, -99.0f);
        for (size_t i = 0; i < a.size(); ++i) {
            a[i] = (static_cast<int>(i % 13) - 6) / 4.0f;
        }
        for (size_t i = 0; i < b.size(); ++i) {
            b[i] = (static_cast<int>(i % 9) - 4) / 8.0f;
        }
        ASSERT_NO_THROW(opq.matmulTransposeA_(
                n, k, m, a.data(), b.data(), actual.data()));
        for (int row = 0; row < n; ++row) {
            for (int col = 0; col < m; ++col) {
                double expected = 0;
                for (int inner = 0; inner < k; ++inner) {
                    expected += static_cast<double>(a[inner * n + row]) *
                            b[inner * m + col];
                }
                EXPECT_NEAR(actual[row * m + col], expected, 1e-4);
            }
        }
    }
}

TEST_F(TestNpuOpq,
       RectangularSvdReconstructsInputAndPreservesExtraOutputCapacity) {
    OPQ opq(resources_->getResources(), 16, 2, 16);
    const int shapes[][2] = {{2, 4}, {4, 2}, {3, 3}};
    for (const auto& shape : shapes) {
        const int rows = shape[0], cols = shape[1];
        const int rank = std::min(rows, cols);
        SCOPED_TRACE(::testing::Message() << rows << "x" << cols);
        std::vector<float> input(rows * cols, 0.0f);
        for (int i = 0; i < rank; ++i) {
            input[i * cols + i] = static_cast<float>(i + 2);
        }
        input[cols - 1] += 0.5f;
        std::vector<float> left(rows * rows), right(cols * cols);
        std::vector<float> singular(rank + 1, 47.0f);
        ASSERT_NO_THROW(
                opq.svd_(rows, cols, input.data(), left, right, singular));
        EXPECT_EQ(singular.back(), 47.0f);
        double energy = 0;
        for (int i = 0; i < rank; ++i) {
            EXPECT_GE(singular[i], 0);
            energy += static_cast<double>(singular[i]) * singular[i];
        }
        EXPECT_NEAR(
                energy,
                std::inner_product(
                        input.begin(), input.end(), input.begin(), 0.0),
                1e-3);
        for (int row = 0; row < rows; ++row) {
            for (int col = 0; col < cols; ++col) {
                double reconstructed = 0;
                for (int inner = 0; inner < rank; ++inner) {
                    reconstructed +=
                            static_cast<double>(left[row + inner * rows]) *
                            singular[inner] * right[inner + col * cols];
                }
                EXPECT_NEAR(reconstructed, input[row * cols + col], 1e-3);
            }
        }
    }
}

TEST_F(TestNpuOpq, InvalidPqIterationCountsAllowTrainingRetry) {
    constexpr int dim = 16;
    constexpr idx_t count = 256;
    std::vector<float> input(count * dim);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = (static_cast<int>((i * 37 + i / dim) % 127) - 63) / 64.0f;
    }
    const int iterations[][3] = {{1, 0, 1}, {1, -1, 1}, {2, 1, 0}, {2, 1, -1}};
    for (const auto& iteration : iterations) {
        SCOPED_TRACE(
                ::testing::Message()
                << iteration[0] << "/" << iteration[1] << "/" << iteration[2]);
        OPQ opq(resources_->getResources(), dim, 2, dim);
        std::vector<float> rotation;
        try {
            opq.train(
                    count,
                    input.data(),
                    iteration[0],
                    iteration[1],
                    iteration[2],
                    count,
                    false,
                    rotation);
            FAIL() << "Expected PQ iteration validation to fail";
        } catch (const faiss::FaissException& error) {
            EXPECT_NE(
                    std::string(error.what()).find("niter > 0"),
                    std::string::npos);
        }
        ASSERT_NO_THROW(opq.train(
                count, input.data(), 1, 1, 1, count, false, rotation));
        ASSERT_EQ(rotation.size(), dim * dim);
        expectAllFinite(rotation);
        std::vector<float> output(3 * dim);
        ASSERT_NO_THROW(
                opq.apply(3, input.data(), rotation.data(), output.data()));
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < dim; ++col) {
                double expected = 0;
                for (int inner = 0; inner < dim; ++inner) {
                    expected += static_cast<double>(input[row * dim + inner]) *
                            rotation[col * dim + inner];
                }
                EXPECT_NEAR(output[row * dim + col], expected, 1e-2);
            }
        }
    }
}

#ifdef FAISS_NPU_TEST_ACL_FAULTS
namespace {
struct OpqFaultInputs {
    OPQ opq;
    std::vector<float> input;
    std::vector<float> right;
    std::vector<float> output;
    std::vector<float> leftVectors;
    std::vector<float> rightVectors;
    std::vector<float> singularValues;
    std::vector<float> centroids;
    std::vector<int64_t> assignments;
    std::vector<float> rotation;

    explicit OpqFaultInputs(std::shared_ptr<NpuResources> resources)
            : opq(std::move(resources), 8, 1, 8),
              input(257 * 8, 0.25f),
              right(8 * 8, 0.5f),
              output(8 * 8, -37.0f),
              leftVectors(8 * 8, -37.0f),
              rightVectors(8 * 8, -37.0f),
              singularValues(8, -37.0f),
              centroids(64 * 8, 0.5f) {}

    void run(int operation) {
        switch (operation) {
            case 0:
                opq.matmul_(8, 8, 8, input.data(), right.data(), output.data());
                break;
            case 1:
                opq.matmulTransposeA_(
                        8, 8, 8, input.data(), right.data(), output.data());
                break;
            case 2:
                opq.svd_(
                        8,
                        8,
                        input.data(),
                        leftVectors,
                        rightVectors,
                        singularValues);
                break;
            case 3:
                opq.apply(8, input.data(), right.data(), output.data());
                break;
            case 4:
                opq.distAssign_(
                        65, 8, 64, input.data(), centroids.data(), assignments);
                break;
            case 5:
                opq.kmeansNpu_(
                        65, 8, 64, input.data(), centroids, 1, assignments);
                break;
            case 6:
                opq.train(257, input.data(), 2, 1, 1, 256, false, rotation);
                break;
        }
    }
};
auto makeOpqFaultFactory(
        std::shared_ptr<NpuResources> resources,
        int operation) {
    return [resources, operation]() {
        auto inputs = std::make_shared<OpqFaultInputs>(resources);
        return [inputs, operation]() { inputs->run(operation); };
    };
}
} // namespace

TEST_F(TestNpuOpq, AclMatrixFailuresPropagateAndReleaseDescriptors) {
    auto resources = initializeTestResources(*resources_);
    for (int operation = 0; operation < 4; ++operation) {
        SCOPED_TRACE(operation);
        test::sweepAclFailures(
                {test::AclFault::Allocate,
                 test::AclFault::Copy,
                 test::AclFault::Tensor,
                 test::AclFault::Workspace,
                 test::AclFault::Execute,
                 test::AclFault::Synchronize},
                makeOpqFaultFactory(resources, operation),
                true);
        for (size_t bytes : {size_t(0), size_t(256)}) {
            auto inputs = std::make_shared<OpqFaultInputs>(resources);
            test::AclFaultScope fault(test::AclFault::None, 0, bytes);
            inputs->run(operation);
            auto result = fault.finish();
            EXPECT_EQ(result.tensorsLeft, 0);
            EXPECT_GT(result.executions, 0);
            if (operation == 2) {
                EXPECT_EQ(inputs->singularValues, std::vector<float>(8, 0));
            } else {
                EXPECT_EQ(inputs->output, std::vector<float>(64, 0));
            }
        }
    }
}

TEST_F(TestNpuOpq, AclClusteringCopyAndAllocationFailuresPropagate) {
    auto resources = initializeTestResources(*resources_);
    for (int operation : {4, 5}) {
        SCOPED_TRACE(operation);
        // Tensor and operator status checks here use ACL_VERIFY. Only the
        // explicitly throwing buffer/copy/synchronization checks are swept.
        test::sweepAclFailures(
                {test::AclFault::Allocate,
                 test::AclFault::Copy,
                 test::AclFault::Memset,
                 test::AclFault::Synchronize},
                makeOpqFaultFactory(resources, operation),
                true);
    }
}

TEST_F(TestNpuOpq, HostAllocationFailuresUnwindMatrixAndTrainingCalls) {
    auto resources = initializeTestResources(*resources_);
    for (int operation = 0; operation < 7; ++operation) {
        SCOPED_TRACE(operation);
        test::sweepAclFailures(
                {test::AclFault::HostAllocate},
                makeOpqFaultFactory(resources, operation),
                true);
    }
}

TEST_F(TestNpuOpq, FailedRotationUploadKeepsCacheRetryable) {
    auto resources = initializeTestResources(*resources_);
    OPQ opq(resources, 8, 1, 8);
    std::vector<float> input(8, 1.0f), output(8, -37.0f);
    std::vector<float> rotation(64, 0.0f);
    for (int i = 0; i < 8; ++i) {
        rotation[i * 8 + i] = 1.0f;
    }
    test::AclFaultScope fault(test::AclFault::Copy, 0);
    EXPECT_FAISS_THROW(
            opq.apply(1, input.data(), rotation.data(), output.data()));
    const auto result = fault.finish();
    ASSERT_TRUE(result.injected);
    EXPECT_EQ(result.failedApi, "aclrtMemcpy");
    EXPECT_TRUE(opq.aHostCache_.empty());
    EXPECT_EQ(output, std::vector<float>(8, -37.0f));
    // Retry uses the actual operators and checks the result, including the
    // cached device-right-operand route used by subsequent apply calls.
    opq.apply(1, input.data(), rotation.data(), output.data());
    EXPECT_EQ(opq.aHostCache_, rotation);
    for (float value : output) {
        EXPECT_NEAR(value, 1.0f, 1e-3f);
    }
}
#endif

// ============================================================
// Main
// ============================================================
int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
