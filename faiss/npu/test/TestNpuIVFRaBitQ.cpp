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
#include <faiss/IndexIVFRaBitQ.h>
#include <faiss/impl/FaissException.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/npu/NpuCloner.h>
#include <faiss/npu/NpuIndexIVFRaBitQ.h>
#include <faiss/npu/StandardNpuResources.h>
#include <faiss/npu/test/TestUtils.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/utils/distances.h>

#include <roaring/roaring.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace faiss::npu;
using faiss::idx_t;

static std::vector<uint8_t> serializeRoaringFrozen(
        const std::vector<idx_t>& ids) {
    roaring_bitmap_t* rb = roaring_bitmap_create_with_capacity(
            static_cast<uint32_t>(ids.size()));
    for (idx_t id : ids) {
        roaring_bitmap_add(rb, static_cast<uint32_t>(id));
    }
    const size_t nbytes = roaring_bitmap_frozen_size_in_bytes(rb);
    std::vector<uint8_t> buf(nbytes);
    roaring_bitmap_frozen_serialize(rb, reinterpret_cast<char*>(buf.data()));
    roaring_bitmap_free(rb);
    return buf;
}

static float idMatchRatio(
        const std::vector<idx_t>& ref,
        const std::vector<idx_t>& test,
        idx_t nq,
        int k) {
    int match = 0;
    int valid = 0;
    for (idx_t i = 0; i < nq; ++i) {
        std::unordered_set<idx_t> refSet;
        for (int j = 0; j < k; ++j) {
            idx_t id = ref[i * k + j];
            if (id >= 0) {
                refSet.insert(id);
            }
        }
        for (int j = 0; j < k; ++j) {
            idx_t id = test[i * k + j];
            if (id < 0) {
                continue;
            }
            ++valid;
            if (refSet.count(id)) {
                ++match;
            }
        }
    }
    if (valid == 0) {
        return 0.0f;
    }
    return static_cast<float>(match) / static_cast<float>(valid);
}

static void expectLegalLabels(const std::vector<idx_t>& labels, idx_t ntotal) {
    for (idx_t id : labels) {
        if (id >= 0) {
            EXPECT_LT(id, ntotal);
        }
    }
}

static std::unique_ptr<StandardNpuResources> g_testResources;

static void ensureGlobalResources() {
    if (getNumDevices() > 0 && !g_testResources) {
        g_testResources = std::make_unique<StandardNpuResources>();
        setCurrentDevice(0);
    }
}

class TestNpuIVFRaBitQ : public ::testing::Test {
   protected:
    void SetUp() override {
        FAISS_NPU_SKIP_IF_NO_DEVICE();
        ensureGlobalResources();
        dim_ = 128;
        nlist_ = 8;
        nb_ = 256;
        nq_ = 4;
        nprobe_ = 4;
        k_ = 10;
        xb_ = randVecs(nb_, dim_);
        xq_ = randVecs(nq_, dim_);
    }

    std::unique_ptr<faiss::IndexIVFRaBitQ> makeCpuIndex() {
        auto* quantizer = new faiss::IndexFlatL2(dim_);
        auto cpu = std::make_unique<faiss::IndexIVFRaBitQ>(
                quantizer, dim_, nlist_, faiss::METRIC_L2);
        cpu->own_fields = true;
        cpu->nprobe = nprobe_;
        cpu->train(nb_, xb_.data());
        cpu->add(nb_, xb_.data());
        return cpu;
    }

    int dim_;
    idx_t nlist_;
    idx_t nb_;
    idx_t nq_;
    int nprobe_;
    int k_;
    std::vector<float> xb_;
    std::vector<float> xq_;
};

TEST_F(TestNpuIVFRaBitQ, ConstructTrainAddSearch) {
    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = false;
    cfg.needRefine = false;
    NpuIndexIVFRaBitQ index(
            g_testResources.get(), dim_, nlist_, faiss::METRIC_L2, cfg);
    index.nprobe = nprobe_;
    index.train(nb_, xb_.data());
    index.add(nb_, xb_.data());
    EXPECT_EQ(index.ntotal, nb_);

    std::vector<float> distances(nq_ * k_);
    std::vector<idx_t> labels(nq_ * k_);
    index.search(nq_, xq_.data(), k_, distances.data(), labels.data());
    for (idx_t i = 0; i < nq_; ++i) {
        EXPECT_GE(labels[i * k_], 0);
    }
}

TEST_F(TestNpuIVFRaBitQ, CopyFromCopyToRoundtrip) {
    auto cpu = makeCpuIndex();
    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = false;
    NpuIndexIVFRaBitQ npu(g_testResources.get(), cpu.get(), cfg);
    EXPECT_EQ(npu.ntotal, cpu->ntotal);

    for (idx_t listId = 0; listId < nlist_; ++listId) {
        EXPECT_EQ(npu.getListLength(listId), cpu->get_list_size(listId));
        EXPECT_EQ(npu.getListIndices(listId), [&]() {
            size_t n = cpu->invlists->list_size(listId);
            const idx_t* ids = cpu->invlists->get_ids(listId);
            std::vector<idx_t> out(ids, ids + n);
            cpu->invlists->release_ids(listId, ids);
            return out;
        }());
    }

    faiss::IndexIVFRaBitQ back;
    npu.copyTo(&back);
    EXPECT_EQ(back.ntotal, cpu->ntotal);
    EXPECT_EQ(back.code_size, cpu->code_size);

    std::vector<float> dCpu(nq_ * k_), dNpu(nq_ * k_), dBack(nq_ * k_);
    std::vector<idx_t> lCpu(nq_ * k_), lNpu(nq_ * k_), lBack(nq_ * k_);
    cpu->search(nq_, xq_.data(), k_, dCpu.data(), lCpu.data());
    npu.search(nq_, xq_.data(), k_, dNpu.data(), lNpu.data());
    back.search(nq_, xq_.data(), k_, dBack.data(), lBack.data());

    int match = 0;
    for (idx_t i = 0; i < nq_; ++i) {
        std::unordered_set<idx_t> cpuSet(
                lCpu.begin() + i * k_, lCpu.begin() + (i + 1) * k_);
        for (int j = 0; j < k_; ++j) {
            if (cpuSet.count(lNpu[i * k_ + j])) {
                ++match;
            }
        }
    }
    EXPECT_GE(match, static_cast<int>(nq_ * k_ * 0.8));
    EXPECT_GE(idMatchRatio(lNpu, lBack, nq_, k_), 0.95f);
}

TEST_F(TestNpuIVFRaBitQ, RemoveIdsAndUpdate) {
    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = false;
    cfg.maintainHostVectors = true;
    NpuIndexIVFRaBitQ index(
            g_testResources.get(), dim_, nlist_, faiss::METRIC_L2, cfg);
    index.nprobe = nprobe_;
    index.train(nb_, xb_.data());
    std::vector<idx_t> ids(nb_);
    std::iota(ids.begin(), ids.end(), 0);
    index.add_with_ids(nb_, xb_.data(), ids.data());

    std::vector<idx_t> keep{0, 1, 2, 3, 4};
    faiss::IDSelectorRoaring roarSel(keep.size(), keep.data());
    faiss::SearchParametersIVF params;
    params.sel = &roarSel;
    params.nprobe = nprobe_;
    std::vector<float> distances(nq_ * k_, 0);
    std::vector<idx_t> labels(nq_ * k_, -1);
    index.search(nq_, xq_.data(), k_, distances.data(), labels.data(), &params);
    for (idx_t i = 0; i < nq_ * k_; ++i) {
        if (labels[i] >= 0) {
            EXPECT_LT(labels[i], 5);
        }
    }

    faiss::IDSelectorRange drop(0, 10);
    size_t removed = index.remove_ids(drop);
    EXPECT_GT(removed, 0u);
    EXPECT_EQ(index.ntotal, nb_ - static_cast<idx_t>(removed));

    params.sel = nullptr;
    index.search(nq_, xq_.data(), k_, distances.data(), labels.data(), &params);
    for (idx_t id : labels) {
        if (id >= 0) {
            EXPECT_GE(id, 10);
        }
    }

    std::vector<float> replacement(static_cast<size_t>(dim_), 100.f);
    std::vector<idx_t> updIds{20};
    std::vector<idx_t> missing =
            index.update(1, replacement.data(), updIds.data());
    EXPECT_TRUE(missing.empty());
    index.nprobe = static_cast<int>(nlist_);
    std::vector<float> updDist(1);
    std::vector<idx_t> updLab(1, -1);
    index.search(1, replacement.data(), 1, updDist.data(), updLab.data());
    EXPECT_EQ(updLab[0], 20);
}

TEST_F(TestNpuIVFRaBitQ, RefineAndCloner) {
    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = false;
    cfg.needRefine = true;
    cfg.refineAlpha = 2.0f;
    cfg.maintainHostVectors = true;
    NpuIndexIVFRaBitQ index(
            g_testResources.get(), dim_, nlist_, faiss::METRIC_L2, cfg);
    index.nprobe = nprobe_;
    index.train(nb_, xb_.data());
    index.add(nb_, xb_.data());
    std::vector<float> distances(nq_ * k_);
    std::vector<idx_t> labels(nq_ * k_);
    index.search(nq_, xq_.data(), k_, distances.data(), labels.data());
    expectLegalLabels(labels, nb_);
    EXPECT_GE(labels[0], 0);
    for (idx_t qi = 0; qi < nq_; ++qi) {
        for (int j = 1; j < k_; ++j) {
            EXPECT_LE(
                    distances[qi * k_ + j - 1], distances[qi * k_ + j] + 1e-3f);
        }
        for (int j = 0; j < k_; ++j) {
            idx_t id = labels[qi * k_ + j];
            if (id < 0) {
                continue;
            }
            float exact = faiss::fvec_L2sqr(
                    xq_.data() + qi * dim_, xb_.data() + id * dim_, dim_);
            EXPECT_NEAR(distances[qi * k_ + j], exact, 1e-3f);
        }
    }

    cfg.needRefine = false;
    NpuIndexIVFRaBitQ coarse(
            g_testResources.get(), dim_, nlist_, faiss::METRIC_L2, cfg);
    coarse.nprobe = nprobe_;
    coarse.train(nb_, xb_.data());
    coarse.add(nb_, xb_.data());
    std::vector<idx_t> coarseLabels(nq_ * k_);
    coarse.search(nq_, xq_.data(), k_, distances.data(), coarseLabels.data());
    expectLegalLabels(coarseLabels, nb_);

    auto cpu = makeCpuIndex();
    std::unique_ptr<faiss::Index> cloned(
            index_cpu_to_npu(g_testResources.get(), 0, cpu.get()));
    auto* npuClone = dynamic_cast<NpuIndexIVFRaBitQ*>(cloned.get());
    ASSERT_NE(npuClone, nullptr);
    EXPECT_EQ(npuClone->ntotal, cpu->ntotal);
}

static float maxRelativeDistanceError(
        const std::vector<idx_t>& refI,
        const std::vector<float>& refD,
        const std::vector<idx_t>& testI,
        const std::vector<float>& testD,
        idx_t nq,
        int k) {
    float maxRel = 0.0f;
    for (idx_t i = 0; i < nq; ++i) {
        std::unordered_map<idx_t, float> refMap;
        for (int j = 0; j < k; ++j) {
            idx_t id = refI[i * k + j];
            if (id >= 0 && refMap.find(id) == refMap.end()) {
                refMap[id] = refD[i * k + j];
            }
        }
        for (int j = 0; j < k; ++j) {
            idx_t id = testI[i * k + j];
            auto it = refMap.find(id);
            if (it == refMap.end()) {
                continue;
            }
            float a = it->second;
            float b = testD[i * k + j];
            float denom = 0.5f * (std::fabs(a) + std::fabs(b));
            float rel = denom < 1e-12f ? 0.0f : std::fabs(a - b) / denom;
            maxRel = std::max(maxRel, rel);
        }
    }
    return maxRel;
}

TEST_F(TestNpuIVFRaBitQ, CopyFromDistanceRelativeError) {
    auto cpu = makeCpuIndex();
    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = false;
    NpuIndexIVFRaBitQ npu(g_testResources.get(), cpu.get(), cfg);
    npu.nprobe = nprobe_;

    std::vector<float> dCpu(nq_ * k_), dNpu(nq_ * k_);
    std::vector<idx_t> lCpu(nq_ * k_), lNpu(nq_ * k_);
    cpu->search(nq_, xq_.data(), k_, dCpu.data(), lCpu.data());
    npu.search(nq_, xq_.data(), k_, dNpu.data(), lNpu.data());
    EXPECT_GE(idMatchRatio(lCpu, lNpu, nq_, k_), 0.95f);
    EXPECT_LT(maxRelativeDistanceError(lCpu, dCpu, lNpu, dNpu, nq_, k_), 0.01f);
}

TEST_F(TestNpuIVFRaBitQ, SelectorParityVsCpu) {
    auto cpu = makeCpuIndex();
    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = false;
    NpuIndexIVFRaBitQ npu(g_testResources.get(), cpu.get(), cfg);
    npu.nprobe = nprobe_;

    std::vector<idx_t> keep{0, 1, 2, 3, 4, 5, 6, 7};
    faiss::IDSelectorRoaring roaring(keep.size(), keep.data());
    std::vector<uint8_t> frozenBytes = serializeRoaringFrozen(keep);
    faiss::IDSelectorRoaring roaringFrozen(
            frozenBytes.size(), frozenBytes.data());
    EXPECT_TRUE(roaringFrozen.is_member(0));
    EXPECT_TRUE(roaringFrozen.is_member(7));
    EXPECT_FALSE(roaringFrozen.is_member(8));
    faiss::IDSelectorRange rangeSel(0, 8);
    std::vector<uint8_t> bitmap((nb_ + 7) / 8, 0);
    for (idx_t id : keep) {
        bitmap[id / 8] |= static_cast<uint8_t>(1u << (id % 8));
    }
    faiss::IDSelectorBitmap bitmapSel(bitmap.size(), bitmap.data());

    auto checkSel = [&](faiss::IDSelector& sel) {
        faiss::SearchParametersIVF params;
        params.sel = &sel;
        params.nprobe = nprobe_;
        std::vector<float> dCpu(nq_ * k_), dNpu(nq_ * k_);
        std::vector<idx_t> lCpu(nq_ * k_, -1), lNpu(nq_ * k_, -1);
        cpu->search(nq_, xq_.data(), k_, dCpu.data(), lCpu.data(), &params);
        npu.search(nq_, xq_.data(), k_, dNpu.data(), lNpu.data(), &params);
        for (idx_t lab : lNpu) {
            if (lab >= 0) {
                EXPECT_LT(lab, 8);
            }
        }
        EXPECT_GE(idMatchRatio(lCpu, lNpu, nq_, k_), 0.8f);
    };
    checkSel(roaring);
    checkSel(roaringFrozen);
    checkSel(rangeSel);
    checkSel(bitmapSel);
}

TEST_F(TestNpuIVFRaBitQ, SearchPreassigned) {
    auto cpu = makeCpuIndex();
    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = false;
    NpuIndexIVFRaBitQ npu(g_testResources.get(), cpu.get(), cfg);
    npu.nprobe = nprobe_;

    std::vector<float> coarseDis(nq_ * nprobe_);
    std::vector<idx_t> coarseIdx(nq_ * nprobe_);
    cpu->quantizer->search(
            nq_, xq_.data(), nprobe_, coarseDis.data(), coarseIdx.data());

    std::vector<float> dCpu(nq_ * k_), dPre(nq_ * k_);
    std::vector<idx_t> lCpu(nq_ * k_), lPre(nq_ * k_);
    cpu->search_preassigned(
            nq_,
            xq_.data(),
            k_,
            coarseIdx.data(),
            coarseDis.data(),
            dCpu.data(),
            lCpu.data(),
            false);
    npu.search_preassigned(
            nq_,
            xq_.data(),
            k_,
            coarseIdx.data(),
            coarseDis.data(),
            dPre.data(),
            lPre.data(),
            false);
    EXPECT_GE(idMatchRatio(lCpu, lPre, nq_, k_), 0.8f);
}

TEST_F(TestNpuIVFRaBitQ, AcceptIpAndLargeK) {
    auto* quantizer = new faiss::IndexFlatIP(dim_);
    auto cpuIp = std::make_unique<faiss::IndexIVFRaBitQ>(
            quantizer, dim_, nlist_, faiss::METRIC_INNER_PRODUCT);
    cpuIp->own_fields = true;
    cpuIp->nprobe = nprobe_;
    cpuIp->train(nb_, xb_.data());
    cpuIp->add(nb_, xb_.data());

    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = false;
    NpuIndexIVFRaBitQ ip(g_testResources.get(), cpuIp.get(), cfg);
    EXPECT_EQ(ip.metric_type, faiss::METRIC_INNER_PRODUCT);
    ip.nprobe = nprobe_;
    std::vector<float> ipDistCpu(nq_ * k_);
    std::vector<float> ipDist(nq_ * k_);
    std::vector<idx_t> ipLabCpu(nq_ * k_);
    std::vector<idx_t> ipLab(nq_ * k_);
    cpuIp->search(nq_, xq_.data(), k_, ipDistCpu.data(), ipLabCpu.data());
    ip.search(nq_, xq_.data(), k_, ipDist.data(), ipLab.data());
    expectLegalLabels(ipLab, nb_);
    EXPECT_GE(idMatchRatio(ipLabCpu, ipLab, nq_, k_), 0.8f);
    for (idx_t qi = 0; qi < nq_; ++qi) {
        for (int j = 1; j < k_; ++j) {
            if (ipLab[qi * k_ + j - 1] < 0 || ipLab[qi * k_ + j] < 0) {
                continue;
            }
            EXPECT_GE(ipDist[qi * k_ + j - 1] + 1e-3f, ipDist[qi * k_ + j]);
        }
    }

    NpuIndexIVFRaBitQ index(
            g_testResources.get(), dim_, nlist_, faiss::METRIC_L2, cfg);
    index.nprobe = nprobe_;
    index.train(nb_, xb_.data());
    index.add(nb_, xb_.data());
    std::vector<float> distances(nq_ * 321);
    std::vector<idx_t> labels(nq_ * 321);
    index.search(nq_, xq_.data(), 321, distances.data(), labels.data());
    expectLegalLabels(labels, nb_);
    EXPECT_GE(labels[0], 0);
    for (idx_t qi = 0; qi < nq_; ++qi) {
        for (int j = 1; j < 321; ++j) {
            EXPECT_LE(
                    distances[qi * 321 + j - 1],
                    distances[qi * 321 + j] + 1e-3f);
        }
    }
    std::vector<float> d320(nq_ * 320);
    std::vector<idx_t> l320(nq_ * 320);
    index.search(nq_, xq_.data(), 320, d320.data(), l320.data());
    expectLegalLabels(l320, nb_);
    for (idx_t qi = 0; qi < nq_; ++qi) {
        std::unordered_set<idx_t> top(
                l320.begin() + qi * 320, l320.begin() + (qi + 1) * 320);
        EXPECT_TRUE(top.count(labels[qi * 321]));
    }
}

TEST_F(TestNpuIVFRaBitQ, RejectNon128Dim) {
    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = false;
    EXPECT_THROW(
            NpuIndexIVFRaBitQ(
                    g_testResources.get(), 32, nlist_, faiss::METRIC_L2, cfg),
            faiss::FaissException);
}

TEST_F(TestNpuIVFRaBitQ, MultiDeviceIfAvailable) {
    if (getNumDevices() < 2) {
        GTEST_SKIP() << "need >= 2 devices";
    }
    auto cpu = makeCpuIndex();
    NpuIndexIVFRaBitQConfig cfg;
    cfg.deviceList = {0, 1};
    cfg.replicateData = false;
    cfg.useRandomOrthogonalMatrix = false;
    NpuIndexIVFRaBitQ sharded(g_testResources.get(), cpu.get(), cfg);
    sharded.nprobe = nprobe_;
    EXPECT_EQ(sharded.ntotal, nb_);

    cfg.replicateData = true;
    NpuIndexIVFRaBitQ replicated(g_testResources.get(), cpu.get(), cfg);
    replicated.nprobe = nprobe_;
    EXPECT_EQ(replicated.ntotal, nb_);
    EXPECT_EQ(replicated.getListLength(0), cpu->get_list_size(0));

    std::vector<float> dCpu(nq_ * k_), dShard(nq_ * k_), dRep(nq_ * k_);
    std::vector<idx_t> lCpu(nq_ * k_), lShard(nq_ * k_), lRep(nq_ * k_);
    cpu->search(nq_, xq_.data(), k_, dCpu.data(), lCpu.data());
    sharded.search(nq_, xq_.data(), k_, dShard.data(), lShard.data());
    replicated.search(nq_, xq_.data(), k_, dRep.data(), lRep.data());
    EXPECT_GE(idMatchRatio(lCpu, lShard, nq_, k_), 0.8f);
    EXPECT_GE(idMatchRatio(lCpu, lRep, nq_, k_), 0.8f);
}

TEST_F(TestNpuIVFRaBitQ, DeviceEncodeIndependentTrain) {
    const int dim = 128;
    const idx_t nlist = 1;
    const idx_t nb = 3000;
    const idx_t nq = 8;
    const int nprobe = 1;
    const int k = 10;
    auto xb = randVecs(nb, dim);
    auto xq = randVecs(nq, dim);

    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = false;
    cfg.maintainHostVectors = false;
    auto* quantizer = new faiss::IndexFlatL2(dim);
    auto cpu = std::make_unique<faiss::IndexIVFRaBitQ>(
            quantizer, dim, nlist, faiss::METRIC_L2);
    cpu->own_fields = true;
    cpu->nprobe = nprobe;
    cpu->train(nb, xb.data());
    cpu->add(nb, xb.data());

    NpuIndexIVFRaBitQ npu(
            g_testResources.get(), dim, nlist, faiss::METRIC_L2, cfg);
    npu.nprobe = nprobe;
    npu.train(nb, xb.data());
    npu.add(nb, xb.data());
    EXPECT_EQ(npu.ntotal, nb);
    EXPECT_TRUE(npu.is_trained);
    std::vector<float> dCpu(nq * k);
    std::vector<float> dNpu(nq * k);
    std::vector<idx_t> lCpu(nq * k);
    std::vector<idx_t> lNpu(nq * k);
    cpu->search(nq, xq.data(), k, dCpu.data(), lCpu.data());
    npu.search(nq, xq.data(), k, dNpu.data(), lNpu.data());
    expectLegalLabels(lNpu, nb);
    EXPECT_GE(lNpu[0], 0);
    EXPECT_GE(idMatchRatio(lCpu, lNpu, nq, k), 0.8f);
}

TEST_F(TestNpuIVFRaBitQ, NpuKmeansTrain) {
    const int dim = 128;
    const idx_t nlist = 64;
    const idx_t nb = 4096;
    const idx_t nq = 8;
    const int nprobe = 8;
    const int k = 10;
    auto xb = randVecs(nb, dim);
    auto xq = randVecs(nq, dim);

    auto* quantizer = new faiss::IndexFlatL2(dim);
    auto cpu = std::make_unique<faiss::IndexIVFRaBitQ>(
            quantizer, dim, nlist, faiss::METRIC_L2);
    cpu->own_fields = true;
    cpu->nprobe = nprobe;
    cpu->train(nb, xb.data());
    cpu->add(nb, xb.data());

    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = false;
    cfg.maintainHostVectors = false;
    cfg.useNpuTrain = true;
    NpuIndexIVFRaBitQ npu(
            g_testResources.get(), dim, nlist, faiss::METRIC_L2, cfg);
    npu.nprobe = nprobe;
    npu.train(nb, xb.data());
    npu.add(nb, xb.data());
    EXPECT_EQ(npu.ntotal, nb);
    EXPECT_TRUE(npu.is_trained);
    std::vector<float> dCpu(nq * k);
    std::vector<float> dNpu(nq * k);
    std::vector<idx_t> lCpu(nq * k);
    std::vector<idx_t> lNpu(nq * k);
    cpu->search(nq, xq.data(), k, dCpu.data(), lCpu.data());
    npu.search(nq, xq.data(), k, dNpu.data(), lNpu.data());
    expectLegalLabels(lNpu, nb);
    EXPECT_GE(lNpu[0], 0);
    EXPECT_GE(idMatchRatio(lCpu, lNpu, nq, k), 0.8f);
}

TEST_F(TestNpuIVFRaBitQ, CpuKmeansTrainStillWorks) {
    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = false;
    cfg.useNpuTrain = false;
    NpuIndexIVFRaBitQ npu(
            g_testResources.get(), dim_, nlist_, faiss::METRIC_L2, cfg);
    npu.nprobe = nprobe_;
    npu.train(nb_, xb_.data());
    npu.add(nb_, xb_.data());
    EXPECT_EQ(npu.ntotal, nb_);
    std::vector<float> distances(nq_ * k_);
    std::vector<idx_t> labels(nq_ * k_);
    npu.search(nq_, xq_.data(), k_, distances.data(), labels.data());
    expectLegalLabels(labels, nb_);
    EXPECT_GE(labels[0], 0);
}

TEST_F(TestNpuIVFRaBitQ, RandomOrthogonalSmoke) {
    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = true;
    cfg.matrixSeed = 12345;
    NpuIndexIVFRaBitQ index(
            g_testResources.get(), dim_, nlist_, faiss::METRIC_L2, cfg);
    index.nprobe = nprobe_;
    index.train(nb_, xb_.data());
    index.add(nb_, xb_.data());
    std::vector<float> distances(nq_ * k_);
    std::vector<idx_t> labels(nq_ * k_);
    index.search(nq_, xq_.data(), k_, distances.data(), labels.data());
    expectLegalLabels(labels, nb_);
    EXPECT_GE(labels[0], 0);
    for (idx_t qi = 0; qi < nq_; ++qi) {
        for (int j = 0; j < k_; ++j) {
            EXPECT_TRUE(std::isfinite(distances[qi * k_ + j]));
        }
        for (int j = 1; j < k_; ++j) {
            if (labels[qi * k_ + j - 1] < 0 || labels[qi * k_ + j] < 0) {
                continue;
            }
            EXPECT_LE(
                    distances[qi * k_ + j - 1], distances[qi * k_ + j] + 1e-3f);
        }
    }
}

TEST_F(TestNpuIVFRaBitQ, ListLayoutPackedBytes) {
    auto cpu = makeCpuIndex();
    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = false;
    NpuIndexIVFRaBitQ npu(g_testResources.get(), cpu.get(), cfg);
    const size_t packed = npu.packedCodeSize();
    EXPECT_EQ(packed, (static_cast<size_t>(dim_) + 7) / 8 + 2 * sizeof(float));
    for (idx_t listId = 0; listId < nlist_; ++listId) {
        size_t n = cpu->invlists->list_size(listId);
        const idx_t* ids = cpu->invlists->get_ids(listId);
        std::vector<idx_t> cpuIds(ids, ids + n);
        cpu->invlists->release_ids(listId, ids);
        std::vector<idx_t> npuIds = npu.getListIndices(listId);
        std::sort(cpuIds.begin(), cpuIds.end());
        std::sort(npuIds.begin(), npuIds.end());
        EXPECT_EQ(cpuIds, npuIds);
        EXPECT_EQ(npu.getListLength(listId), static_cast<idx_t>(n));
        EXPECT_EQ(npu.getListVectorData(listId, false).size(), n * packed);
        EXPECT_EQ(npu.getListVectorData(listId, true).size(), n * packed);
    }
}

TEST_F(TestNpuIVFRaBitQ, IndependentIpTrain) {
    const int dim = 128;
    const idx_t nlist = 16;
    const idx_t nb = 512;
    const idx_t nq = 8;
    const int nprobe = 4;
    const int k = 10;
    auto xb = randVecs(nb, dim);
    auto xq = randVecs(nq, dim);

    auto* quantizer = new faiss::IndexFlatIP(dim);
    auto cpu = std::make_unique<faiss::IndexIVFRaBitQ>(
            quantizer, dim, nlist, faiss::METRIC_INNER_PRODUCT);
    cpu->own_fields = true;
    cpu->nprobe = nprobe;
    cpu->train(nb, xb.data());
    cpu->add(nb, xb.data());

    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = false;
    NpuIndexIVFRaBitQ npu(
            g_testResources.get(),
            dim,
            nlist,
            faiss::METRIC_INNER_PRODUCT,
            cfg);
    npu.nprobe = nprobe;
    npu.train(nb, xb.data());
    npu.add(nb, xb.data());
    EXPECT_EQ(npu.ntotal, nb);
    EXPECT_EQ(npu.metric_type, faiss::METRIC_INNER_PRODUCT);

    std::vector<float> dCpu(nq * k);
    std::vector<float> dNpu(nq * k);
    std::vector<idx_t> lCpu(nq * k);
    std::vector<idx_t> lNpu(nq * k);
    cpu->search(nq, xq.data(), k, dCpu.data(), lCpu.data());
    npu.search(nq, xq.data(), k, dNpu.data(), lNpu.data());
    expectLegalLabels(lNpu, nb);
    EXPECT_GE(idMatchRatio(lCpu, lNpu, nq, k), 0.8f);
}

TEST_F(TestNpuIVFRaBitQ, CopyFromK100) {
    const int k = 100;
    auto cpu = makeCpuIndex();
    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = false;
    NpuIndexIVFRaBitQ npu(g_testResources.get(), cpu.get(), cfg);
    npu.nprobe = nprobe_;

    std::vector<float> dCpu(nq_ * k), dNpu(nq_ * k);
    std::vector<idx_t> lCpu(nq_ * k), lNpu(nq_ * k);
    cpu->search(nq_, xq_.data(), k, dCpu.data(), lCpu.data());
    npu.search(nq_, xq_.data(), k, dNpu.data(), lNpu.data());
    EXPECT_GE(idMatchRatio(lCpu, lNpu, nq_, k), 0.95f);
    EXPECT_LT(maxRelativeDistanceError(lCpu, dCpu, lNpu, dNpu, nq_, k), 0.01f);
}

TEST_F(TestNpuIVFRaBitQ, MultiDeviceCloner) {
    if (getNumDevices() < 2) {
        GTEST_SKIP() << "need >= 2 devices";
    }
    auto cpu = makeCpuIndex();
    std::vector<NpuResourcesProvider*> providers{
            g_testResources.get(), g_testResources.get()};
    std::vector<int> devices{0, 1};
    NpuMultipleClonerOptions options;
    options.shard = true;
    std::unique_ptr<faiss::Index> cloned(
            index_cpu_to_npu_multiple(providers, devices, cpu.get(), &options));
    auto* npu = dynamic_cast<NpuIndexIVFRaBitQ*>(cloned.get());
    ASSERT_NE(npu, nullptr);
    npu->nprobe = nprobe_;
    EXPECT_EQ(npu->ntotal, cpu->ntotal);

    std::vector<float> dCpu(nq_ * k_), dNpu(nq_ * k_);
    std::vector<idx_t> lCpu(nq_ * k_), lNpu(nq_ * k_);
    cpu->search(nq_, xq_.data(), k_, dCpu.data(), lCpu.data());
    npu->search(nq_, xq_.data(), k_, dNpu.data(), lNpu.data());
    EXPECT_GE(idMatchRatio(lCpu, lNpu, nq_, k_), 0.8f);
}

TEST_F(TestNpuIVFRaBitQ, HostSearchFallbacks) {
    auto cpu = makeCpuIndex();
    std::vector<float> dCpu(nq_ * k_);
    std::vector<idx_t> lCpu(nq_ * k_);
    cpu->search(nq_, xq_.data(), k_, dCpu.data(), lCpu.data());

    auto check = [&](bool coarse, bool lut, bool topk) {
        NpuIndexIVFRaBitQConfig cfg;
        cfg.useRandomOrthogonalMatrix = false;
        cfg.useDeviceCoarse = coarse;
        cfg.useDeviceLut = lut;
        cfg.useDeviceTopk = topk;
        NpuIndexIVFRaBitQ npu(g_testResources.get(), cpu.get(), cfg);
        npu.nprobe = nprobe_;
        std::vector<float> dNpu(nq_ * k_);
        std::vector<idx_t> lNpu(nq_ * k_);
        npu.search(nq_, xq_.data(), k_, dNpu.data(), lNpu.data());
        EXPECT_GE(idMatchRatio(lCpu, lNpu, nq_, k_), 0.95f);
        EXPECT_LT(
                maxRelativeDistanceError(lCpu, dCpu, lNpu, dNpu, nq_, k_),
                0.01f);
    };
    check(false, true, true);
    check(true, false, true);
    check(true, true, false);
}

TEST_F(TestNpuIVFRaBitQ, HostEncodeFallback) {
    const int dim = 128;
    const idx_t nlist = 1;
    const idx_t nb = 3000;
    const idx_t nq = 8;
    const int nprobe = 1;
    const int k = 10;
    auto xb = randVecs(nb, dim);
    auto xq = randVecs(nq, dim);

    auto* quantizer = new faiss::IndexFlatL2(dim);
    auto cpu = std::make_unique<faiss::IndexIVFRaBitQ>(
            quantizer, dim, nlist, faiss::METRIC_L2);
    cpu->own_fields = true;
    cpu->nprobe = nprobe;
    cpu->train(nb, xb.data());
    cpu->add(nb, xb.data());

    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = false;
    cfg.useDeviceEncode = false;
    cfg.maintainHostVectors = false;
    NpuIndexIVFRaBitQ npu(
            g_testResources.get(), dim, nlist, faiss::METRIC_L2, cfg);
    npu.nprobe = nprobe;
    npu.train(nb, xb.data());
    npu.add(nb, xb.data());
    EXPECT_EQ(npu.ntotal, nb);

    std::vector<float> dCpu(nq * k), dNpu(nq * k);
    std::vector<idx_t> lCpu(nq * k), lNpu(nq * k);
    cpu->search(nq, xq.data(), k, dCpu.data(), lCpu.data());
    npu.search(nq, xq.data(), k, dNpu.data(), lNpu.data());
    expectLegalLabels(lNpu, nb);
    EXPECT_GE(idMatchRatio(lCpu, lNpu, nq, k), 0.8f);
}

TEST_F(TestNpuIVFRaBitQ, ExtraSelectors) {
    auto cpu = makeCpuIndex();
    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = false;
    NpuIndexIVFRaBitQ npu(g_testResources.get(), cpu.get(), cfg);
    npu.nprobe = nprobe_;

    std::vector<idx_t> keep{0, 1, 2, 3, 4, 5, 6, 7};
    faiss::IDSelectorRange range(0, 8);
    faiss::IDSelectorNot notRange(&range);
    faiss::IDSelectorArray arraySel(keep.size(), keep.data());
    faiss::IDSelectorBatch batchSel(keep.size(), keep.data());
    faiss::IDSelectorAll allSel;

    auto checkBounded = [&](faiss::IDSelector& sel, bool complement) {
        faiss::SearchParametersIVF params;
        params.sel = &sel;
        params.nprobe = nprobe_;
        std::vector<float> dCpu(nq_ * k_), dNpu(nq_ * k_);
        std::vector<idx_t> lCpu(nq_ * k_, -1), lNpu(nq_ * k_, -1);
        cpu->search(nq_, xq_.data(), k_, dCpu.data(), lCpu.data(), &params);
        npu.search(nq_, xq_.data(), k_, dNpu.data(), lNpu.data(), &params);
        for (idx_t lab : lNpu) {
            if (lab < 0) {
                continue;
            }
            if (complement) {
                EXPECT_GE(lab, 8);
            } else {
                EXPECT_LT(lab, 8);
            }
        }
        EXPECT_GE(idMatchRatio(lCpu, lNpu, nq_, k_), 0.8f);
    };
    checkBounded(notRange, true);
    checkBounded(arraySel, false);
    checkBounded(batchSel, false);

    std::vector<float> dOpen(nq_ * k_), dAll(nq_ * k_);
    std::vector<idx_t> lOpen(nq_ * k_), lAll(nq_ * k_);
    npu.search(nq_, xq_.data(), k_, dOpen.data(), lOpen.data());
    faiss::SearchParametersIVF allParams;
    allParams.sel = &allSel;
    allParams.nprobe = nprobe_;
    npu.search(nq_, xq_.data(), k_, dAll.data(), lAll.data(), &allParams);
    EXPECT_GE(idMatchRatio(lOpen, lAll, nq_, k_), 0.95f);

    faiss::IDSelectorRange left(0, 4);
    faiss::IDSelectorRange right(2, 6);
    faiss::IDSelectorAnd both(&left, &right);
    faiss::SearchParametersIVF andParams;
    andParams.sel = &both;
    andParams.nprobe = nprobe_;
    std::vector<float> dThrow(nq_ * k_);
    std::vector<idx_t> lThrow(nq_ * k_);
    EXPECT_THROW(
            npu.search(
                    nq_,
                    xq_.data(),
                    k_,
                    dThrow.data(),
                    lThrow.data(),
                    &andParams),
            faiss::FaissException);
}

TEST_F(TestNpuIVFRaBitQ, SearchPreassignedRejectsStorePairs) {
    auto cpu = makeCpuIndex();
    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = false;
    NpuIndexIVFRaBitQ npu(g_testResources.get(), cpu.get(), cfg);

    std::vector<float> coarseDis(nq_ * nprobe_);
    std::vector<idx_t> coarseIdx(nq_ * nprobe_);
    cpu->quantizer->search(
            nq_, xq_.data(), nprobe_, coarseDis.data(), coarseIdx.data());
    std::vector<float> distances(nq_ * k_);
    std::vector<idx_t> labels(nq_ * k_);
    EXPECT_THROW(
            npu.search_preassigned(
                    nq_,
                    xq_.data(),
                    k_,
                    coarseIdx.data(),
                    coarseDis.data(),
                    distances.data(),
                    labels.data(),
                    true),
            faiss::FaissException);
    faiss::IndexIVFStats stats;
    EXPECT_THROW(
            npu.search_preassigned(
                    nq_,
                    xq_.data(),
                    k_,
                    coarseIdx.data(),
                    coarseDis.data(),
                    distances.data(),
                    labels.data(),
                    false,
                    nullptr,
                    &stats),
            faiss::FaissException);
}

TEST_F(TestNpuIVFRaBitQ, SearchRejectsNonPositiveK) {
    auto cpu = makeCpuIndex();
    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = false;
    NpuIndexIVFRaBitQ npu(g_testResources.get(), cpu.get(), cfg);

    std::vector<float> distances(nq_ * k_);
    std::vector<idx_t> labels(nq_ * k_);
    // k is validated before the empty-batch short-circuit.
    EXPECT_THROW(
            npu.search(nq_, xq_.data(), 0, distances.data(), labels.data()),
            faiss::FaissException);
    EXPECT_THROW(
            npu.search(0, nullptr, 0, distances.data(), labels.data()),
            faiss::FaissException);
    EXPECT_NO_THROW(
            npu.search(0, nullptr, k_, distances.data(), labels.data()));

    std::vector<float> coarseDis(nq_ * nprobe_);
    std::vector<idx_t> coarseIdx(nq_ * nprobe_);
    cpu->quantizer->search(
            nq_, xq_.data(), nprobe_, coarseDis.data(), coarseIdx.data());
    EXPECT_THROW(
            npu.search_preassigned(
                    nq_,
                    xq_.data(),
                    0,
                    coarseIdx.data(),
                    coarseDis.data(),
                    distances.data(),
                    labels.data(),
                    false),
            faiss::FaissException);
    EXPECT_THROW(
            npu.search_preassigned(
                    0,
                    nullptr,
                    0,
                    coarseIdx.data(),
                    coarseDis.data(),
                    distances.data(),
                    labels.data(),
                    false),
            faiss::FaissException);
}

TEST_F(TestNpuIVFRaBitQ, ResetClearsAndReadd) {
    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = false;
    NpuIndexIVFRaBitQ index(
            g_testResources.get(), dim_, nlist_, faiss::METRIC_L2, cfg);
    index.nprobe = nprobe_;
    index.train(nb_, xb_.data());
    index.add(nb_, xb_.data());
    index.reset();
    EXPECT_EQ(index.ntotal, 0);
    EXPECT_TRUE(index.is_trained);
    for (idx_t listId = 0; listId < nlist_; ++listId) {
        EXPECT_EQ(index.getListLength(listId), 0);
    }

    std::vector<float> distances(nq_ * k_);
    std::vector<idx_t> labels(nq_ * k_, 0);
    index.search(nq_, xq_.data(), k_, distances.data(), labels.data());
    for (idx_t id : labels) {
        EXPECT_LT(id, 0);
    }
    // Empty-index L2 results use the neutral maximum distance.
    for (float distance : distances) {
        EXPECT_EQ(distance, std::numeric_limits<float>::max());
    }

    index.add(nb_, xb_.data());
    EXPECT_EQ(index.ntotal, nb_);
    index.search(nq_, xq_.data(), k_, distances.data(), labels.data());
    expectLegalLabels(labels, nb_);
    EXPECT_GE(labels[0], 0);
}

TEST_F(TestNpuIVFRaBitQ, EmptyIndexInnerProductSearchReturnsLowestDistance) {
    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = false;
    NpuIndexIVFRaBitQ index(
            g_testResources.get(),
            dim_,
            nlist_,
            faiss::METRIC_INNER_PRODUCT,
            cfg);
    index.nprobe = nprobe_;
    index.train(nb_, xb_.data());
    index.add(nb_, xb_.data());
    index.reset();
    EXPECT_EQ(index.ntotal, 0);

    std::vector<float> distances(nq_ * k_);
    std::vector<idx_t> labels(nq_ * k_, 0);
    index.search(nq_, xq_.data(), k_, distances.data(), labels.data());
    // 空索引（ntotal == 0）：与 NpuIndexFlat 口径一致，返回哨兵值
    // （label = -1，IP -> -FLT_MAX）而不是抛异常。
    for (idx_t id : labels) {
        EXPECT_EQ(id, -1);
    }
    for (float distance : distances) {
        EXPECT_EQ(distance, std::numeric_limits<float>::lowest());
    }
}

TEST_F(TestNpuIVFRaBitQ, UpdateQuantizerKeepsResults) {
    auto cpu = makeCpuIndex();
    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = false;
    NpuIndexIVFRaBitQ npu(g_testResources.get(), cpu.get(), cfg);
    npu.nprobe = nprobe_;

    std::vector<float> d0(nq_ * k_), d1(nq_ * k_);
    std::vector<idx_t> l0(nq_ * k_), l1(nq_ * k_);
    npu.search(nq_, xq_.data(), k_, d0.data(), l0.data());
    npu.updateQuantizer();
    npu.search(nq_, xq_.data(), k_, d1.data(), l1.data());
    EXPECT_GE(idMatchRatio(l0, l1, nq_, k_), 0.95f);
}

TEST_F(TestNpuIVFRaBitQ, NprobeFromSearchParams) {
    auto cpu = makeCpuIndex();
    cpu->nprobe = static_cast<int>(nlist_);
    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = false;
    NpuIndexIVFRaBitQ npu(g_testResources.get(), cpu.get(), cfg);
    npu.nprobe = static_cast<int>(nlist_);

    faiss::SearchParametersIVF params;
    params.nprobe = 1;
    std::vector<float> dCpu(nq_ * k_), dNpu(nq_ * k_);
    std::vector<idx_t> lCpu(nq_ * k_), lNpu(nq_ * k_);
    cpu->search(nq_, xq_.data(), k_, dCpu.data(), lCpu.data(), &params);
    npu.search(nq_, xq_.data(), k_, dNpu.data(), lNpu.data(), &params);
    EXPECT_GE(idMatchRatio(lCpu, lNpu, nq_, k_), 0.8f);
}

TEST_F(TestNpuIVFRaBitQ, RefineAlphaAndMissingHostVectors) {
    NpuIndexIVFRaBitQConfig cfg;
    cfg.useRandomOrthogonalMatrix = false;
    cfg.needRefine = true;
    cfg.refineAlpha = 1.5f;
    cfg.maintainHostVectors = true;
    NpuIndexIVFRaBitQ index(
            g_testResources.get(), dim_, nlist_, faiss::METRIC_L2, cfg);
    index.nprobe = nprobe_;
    index.train(nb_, xb_.data());
    index.add(nb_, xb_.data());
    std::vector<float> distances(nq_ * k_);
    std::vector<idx_t> labels(nq_ * k_);
    index.search(nq_, xq_.data(), k_, distances.data(), labels.data());
    expectLegalLabels(labels, nb_);
    for (idx_t qi = 0; qi < nq_; ++qi) {
        for (int j = 0; j < k_; ++j) {
            idx_t id = labels[qi * k_ + j];
            if (id < 0) {
                continue;
            }
            float exact = faiss::fvec_L2sqr(
                    xq_.data() + qi * dim_, xb_.data() + id * dim_, dim_);
            EXPECT_NEAR(distances[qi * k_ + j], exact, 1e-3f);
        }
    }

    cfg.maintainHostVectors = false;
    NpuIndexIVFRaBitQ missing(
            g_testResources.get(), dim_, nlist_, faiss::METRIC_L2, cfg);
    missing.nprobe = nprobe_;
    missing.train(nb_, xb_.data());
    missing.add(nb_, xb_.data());
    EXPECT_THROW(
            missing.search(
                    nq_, xq_.data(), k_, distances.data(), labels.data()),
            faiss::FaissException);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    faiss::npu::setTestSeed(102);
    const int result = RUN_ALL_TESTS();
    g_testResources.reset();
    return result;
}
