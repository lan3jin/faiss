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

#include <faiss/Clustering.h>
#include <faiss/IndexIVFRaBitQ.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/npu/NpuIndexIVF.h>
#include <faiss/npu/impl/IVFRaBitQ.h>

#include <memory>
#include <unordered_map>
#include <vector>

namespace faiss {
namespace npu {

struct NpuIndexIVFRaBitQConfig : public NpuIndexIVFConfig {
    std::vector<int32_t> deviceList;
    bool replicateData = false;
    bool useRandomOrthogonalMatrix = true;
    int matrixSeed = 12345;
    bool needRefine = false;
    float refineAlpha = 2.0f;
    bool maintainHostVectors = true;
    /// Train coarse IVF centroids with NPU K-means when constraints allow
    /// (nlist >= 64). Falls back to CPU Clustering otherwise.
    bool useNpuTrain = true;
    /// Device coarse assign / search (mm + aclnnTopk). Failure falls back to
    /// CPU Flat.
    bool useDeviceCoarse = true;
    /// Device RaBitQ encode when list is large enough (d is always 128).
    bool useDeviceEncode = true;
    /// Device query LUT via aclnnMm. Host sgemm is used if the device path
    /// fails.
    bool useDeviceLut = true;
    /// AIV in-kernel list heap when unfiltered, k<=1024, and maxList<=2048.
    /// Otherwise AICPU TopK; failure falls back to host heap.
    bool useDeviceTopk = true;
};

class NpuIndexIVFRaBitQ : public NpuIndexIVF {
   public:
    NpuIndexIVFRaBitQ(
            NpuResourcesProvider* provider,
            const faiss::IndexIVFRaBitQ* index,
            NpuIndexIVFRaBitQConfig config = NpuIndexIVFRaBitQConfig());

    NpuIndexIVFRaBitQ(
            NpuResourcesProvider* provider,
            int dims,
            idx_t nlist,
            faiss::MetricType metric = faiss::METRIC_L2,
            NpuIndexIVFRaBitQConfig config = NpuIndexIVFRaBitQConfig());

    ~NpuIndexIVFRaBitQ() override;

    void copyFrom(const faiss::IndexIVFRaBitQ* index);
    void copyTo(faiss::IndexIVFRaBitQ* index) const;

    void updateQuantizer() override;
    void train(idx_t n, const float* x) override;
    void addImpl_(idx_t n, const float* x, const idx_t* ids) override;
    void searchImpl_(
            idx_t n,
            const Half* x,
            int k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params) const override;
    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    void search_preassigned(
            idx_t n,
            const float* x,
            idx_t k,
            const idx_t* assign,
            const float* centroid_dis,
            float* distances,
            idx_t* labels,
            bool store_pairs,
            const SearchParametersIVF* params = nullptr,
            IndexIVFStats* stats = nullptr) const override;

    size_t packedCodeSize() const {
        return ((static_cast<size_t>(d) + 7) / 8) + 2 * sizeof(float);
    }

    size_t remove_ids(const IDSelector& sel) override;
    std::vector<idx_t> update(idx_t n, const float* x, const idx_t* ids);

    idx_t getListLength(idx_t listId) const override;
    std::vector<uint8_t> getListVectorData(idx_t listId, bool npuFormat = false)
            const override;
    std::vector<idx_t> getListIndices(idx_t listId) const override;
    void reset() override;

    const std::vector<int>& getDeviceList() const {
        return devices_;
    }

    IVFRaBitQ* getNpuData() {
        return index_.get();
    }
    const IVFRaBitQ* getNpuData() const {
        return index_.get();
    }

   protected:
    struct DeviceShard {
        int device = 0;
        std::shared_ptr<NpuResources> resources;
        std::shared_ptr<IVFRaBitQ> index;
    };

    void initConfig_(NpuIndexIVFRaBitQConfig config);
    void initializeShards_();
    void buildOrthogonalMatrix_();
    bool canTrainOnNpu_(idx_t n) const;
    bool trainCoarseNpu_(idx_t n, const float* x);
    void applyRotation_(idx_t n, const float* x, std::vector<float>& out) const;
    bool isIdentityOrthogonal_() const;
    bool assignOnDevice_(idx_t n, const float* xRotated, idx_t* assign) const;
    bool encodeListOnDevice_(
            idx_t listId,
            size_t n,
            const float* xList,
            std::vector<uint8_t>& codes,
            std::vector<float>& l2,
            std::vector<float>& l1);
    void encodeListOnHost_(
            idx_t listId,
            size_t n,
            const float* xList,
            std::vector<uint8_t>& codes,
            std::vector<float>& l2,
            std::vector<float>& l1);
    void addSplitToShards_(
            idx_t listId,
            size_t n,
            const uint8_t* codes,
            const float* l2,
            const float* l1,
            const idx_t* ids);
    void encodeAndAdd_(
            IVFRaBitQ& dest,
            idx_t n,
            const float* xRotated,
            const idx_t* listNos,
            const idx_t* ids);
    void searchHost_(
            idx_t n,
            const float* x,
            int k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params,
            const idx_t* preassigned = nullptr,
            int preassignedNprobe = -1) const;
    void ensureSearchOnNpu_(const SearchParameters* params) const;
    bool searchNpu_(
            idx_t n,
            const float* x,
            int k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params,
            const idx_t* preassigned,
            int preassignedNprobe) const;
    void mergeSearchResults_(
            const std::vector<std::vector<float>>& shardDistances,
            const std::vector<std::vector<idx_t>>& shardLabels,
            idx_t n,
            int k,
            float* distances,
            idx_t* labels) const;
    IVFRaBitQ* shardForList_(idx_t listId);
    const IVFRaBitQ* shardForList_(idx_t listId) const;
    size_t routeDevice_(idx_t listId) const;
    /// Destroy per-worker streams on the thread that created them, reset that
    /// thread's device context, then drop search scratch.
    void shutdownSearchWorkers_();

    NpuIndexIVFRaBitQConfig rabitqConfig_;
    std::vector<int> devices_;
    std::vector<DeviceShard> deviceShards_;
    std::shared_ptr<IVFRaBitQ> index_;
    std::vector<float> orthogonalMatrix_;
    bool identityOrthogonal_ = true;
    std::vector<float> hostVectors_;
    std::unordered_map<idx_t, idx_t> idToOffset_;

    struct SearchScratch;
    struct DeviceWorkerMap;
    /// Per-device search workspace so multi-shard search does not thrash
    /// allocations when switching DeviceScope.
    mutable std::unordered_map<int, std::unique_ptr<SearchScratch>>
            searchScratchByDevice_;
    /// Persistent threads pinned to each shard device (multi-shard search).
    mutable std::unique_ptr<DeviceWorkerMap> deviceWorkers_;
    mutable bool aicpuTopkFailed_ = false;
};

} // namespace npu
} // namespace faiss
