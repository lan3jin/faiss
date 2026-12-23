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
#include <faiss/IndexIVFPQ.h>
#include <faiss/impl/ProductQuantizer.h>
#include <faiss/npu/NpuIndexIVF.h>
#include <faiss/npu/impl/IVFPQ.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace faiss {
namespace npu {

/// Configuration options for the NPU IVFPQ index.
/// Matches the semantics used in the faiss GPU implementation.
struct NpuIndexIVFPQConfig : public NpuIndexIVFConfig {
    /// Devices that jointly hold this IVFPQ index. The first device is the
    /// primary device exposed through NpuIndex::getDevice(). Coarse centroids
    /// and the PQ codebook are replicated on every device. Inverted-list
    /// entries are sharded across them when `replicateData` is false (default);
    /// when `replicateData` is true, every device holds a full replica of all
    /// inverted lists. An empty list means `{device}`.
    std::vector<int32_t> deviceList;

    /// Whether float16 residual distance tables are used in the
    /// list scanning operators. When subQuantizers * 2^bitsPerCode
    /// is large, this reduces memory and bandwidth.
    bool useFloat16LookupTables = false;

    /// Whether to enable precomputed table mode for search.
    /// Currently a stub; precomputed tables are not yet used.
    bool usePrecomputedTables = false;

    /// Use alternative interleaved layout for IVF lists.
    /// Currently a stub; only flat layout is supported.
    bool interleavedLayout = false;

    /// Use GEMM-backed code distance computation (debugging).
    /// Currently a stub; CPU fallback is used.
    bool useMMCodeDistance = false;

    /// Whether to train coarse quantizer and PQ on NPU (vs CPU).
    /// Default false (CPU training).
    bool useNpuTrain = false;

    /// Clustering parameters for coarse quantizer training.
    ClusteringParameters cp;

    /// Build the host-side id lookup tables while copying a CPU index.
    /// Disable this for search-only large-cache loading; delete/update paths
    /// can rebuild the tables lazily from the device-resident labels.
    bool copyFromBuildHostIdMap = false;

    /// Maintain host-side id lookup tables while adding vectors. Disable
    /// this for search-only workloads to avoid per-vector hash-table updates;
    /// delete/update paths rebuild the tables lazily before use.
    bool maintainHostIdMap = false;

    /// When true, every device holds a full replica of all inverted lists.
    /// Queries are partitioned across devices for parallel full-index search,
    /// improving QPS at the cost of N× NPU memory and write amplification.
    /// When false (default), inverted lists are sharded and search follows
    /// the existing per-shard merge path.
    bool replicateData = false;
};

/// IVFPQ index for the NPU.
/// Wraps an impl::IVFPQ instance that holds the inverted lists
/// and performs search/add through NPU operators (or CPU fallback).
class NpuIndexIVFPQ : public NpuIndexIVF {
   public:
    /// Construct from a pre-existing faiss::IndexIVFPQ instance, copying
    /// data over to the NPU, if the input index is trained.
    NpuIndexIVFPQ(
            NpuResourcesProvider* provider,
            const faiss::IndexIVFPQ* index,
            NpuIndexIVFPQConfig config = NpuIndexIVFPQConfig());

    /// Constructs a new instance with an empty flat quantizer; the user
    /// provides the number of IVF lists, sub-quantizers and bits per code.
    ///
    /// `byResidual` mirrors faiss::IndexIVFPQ::by_residual.
    /// when constructing from an existing faiss::IndexIVFPQ the value is
    /// taken from the index instead.
    NpuIndexIVFPQ(
            NpuResourcesProvider* provider,
            int dims,
            idx_t nlist,
            idx_t subQuantizers,
            idx_t bitsPerCode,
            faiss::MetricType metric = faiss::METRIC_L2,
            bool byResidual = false,
            NpuIndexIVFPQConfig config = NpuIndexIVFPQConfig());

    /// Constructs a new instance with a provided coarse quantizer.
    NpuIndexIVFPQ(
            NpuResourcesProvider* provider,
            Index* coarseQuantizer,
            int dims,
            idx_t nlist,
            idx_t subQuantizers,
            idx_t bitsPerCode,
            faiss::MetricType metric = faiss::METRIC_L2,
            bool byResidual = false,
            NpuIndexIVFPQConfig config = NpuIndexIVFPQConfig());

    ~NpuIndexIVFPQ() override = default;

    /// Initialize ourselves from the given CPU index; will overwrite
    /// all data in ourselves.
    void copyFrom(const faiss::IndexIVFPQ* index);

    /// Copy ourselves to the given CPU index; will overwrite all data.
    void copyTo(faiss::IndexIVFPQ* index) const;

    /// Reserve NPU memory in our inverted lists for this number of vectors.
    void reserveMemory(size_t numVecs);

    /// Enable or disable pre-computed codes.
    void setPrecomputedCodes(bool enable);

    /// Are pre-computed codes enabled?
    bool getPrecomputedCodes() const;

    /// Return the number of sub-quantizers we are using.
    int getNumSubQuantizers() const;

    /// Return the number of bits per PQ code.
    int getBitsPerCode() const;

    /// Return the number of centroids per PQ code (2^bits per code).
    int getCentroidsPerSubQuantizer() const;

    /// Return the number of bytes per encoded vector (sub-quantizer count).
    size_t getCodeSize() const;

    /// Return a pointer to the underlying IVFPQ impl data.
    const IVFPQ* getNpuData() const;

    /// Return a mutable pointer to the underlying IVFPQ impl data.
    IVFPQ* getNpuData();

    /// Return the devices that jointly hold this index.
    const std::vector<int>& getDeviceList() const;

    /// Return the aggregate number of vectors in one list across all devices.
    idx_t getListLength(idx_t listId) const override;

    /// Return the aggregate code data for one list across all devices.
    std::vector<uint8_t> getListVectorData(idx_t listId, bool npuFormat = false)
            const override;

    /// Return the aggregate ids for one list across all devices.
    std::vector<idx_t> getListIndices(idx_t listId) const override;

    /// After adding vectors, call this to reclaim device memory
    /// to exactly the amount needed. Returns space reclaimed in bytes.
    size_t reclaimMemory();

    /// Clears all inverted lists but retains coarse and PQ centroids.
    void reset() override;

    /// Should be called if the user changes the IVF coarse quantizer
    /// manually (e.g., replaces the quantizer or changes its centroids).
    void updateQuantizer() override;

    /// Trains the coarse quantizer and PQ codebook from the given data.
    void train(idx_t n, const float* x) override;

    /// Add vectors using the IVFPQ large-nlist paging policy.
    void add(idx_t n, const float* x) override;

    /// Add vectors with explicit ids using the IVFPQ large-nlist paging
    /// policy.
    void add_with_ids(idx_t n, const float* x, const idx_t* ids) override;

    /// Add vectors: coarse quantize, encode raw vectors or residuals into PQ
    /// codes,
    /// store PQ codes + indices into inverted lists.
    /// Large add requests are paged by ADD_PAGE_SIZE, then driven through the
    /// addImpl_ → addL1_ → addL2_ → copyVectorToDevice_ pipeline.
    void addImpl_(idx_t n, const float* x, const idx_t* ids) override;

    /// Search: compute coarse distances (L1), subspace distances (L2),
    /// then PQ code scanning and top-k selection (L3).
    void searchImpl_(
            idx_t n,
            const Half* x,
            int k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params) const override;

    /// Search with pre-assigned coarse quantization results.
    /// Skips L1 (coarse quantizer) and proceeds with L2+L3 directly.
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

   public:
    /// Like the CPU version, expose a publicly-visible ProductQuantizer.
    ProductQuantizer pq;

   protected:
    /// Initialize the underlying IVFPQ impl with the given parameters.
    void setIndex_(
            NpuResources* resources,
            int dim,
            idx_t nlist,
            faiss::MetricType metric,
            float metricArg,
            int numSubQuantizers,
            int bitsPerSubQuantizer,
            bool useFloat16LookupTables,
            bool useMMCodeDistance,
            bool interleavedLayout,
            float* pqCentroidData,
            IndicesOptions indicesOptions,
            MemorySpace space);

    /// Throws errors if configuration settings are improper.
    void verifyPQSettings_() const;

    // ============================================================
    // Train pipeline:
    //   train → indexTrainImpl_ → kmeans::train
    //        → trainPQCodeBook_ → trainSubQuantizer_ →
    //             (indexTrainImpl_ | faiss::Clustering) + savePQCodeBook_
    //        → updatePQCodeBook_
    // `initProductQuantizer_` initializes the pq field.
    // ============================================================

    /// Train a single codebook on the selected device and return host
    /// centroids.
    void indexTrainImpl_(
            idx_t n,
            const float* x,
            int dim,
            idx_t nlist,
            int device,
            NpuResources* resources,
            int niter,
            int nredo,
            int64_t seed,
            bool spherical,
            int64_t assignmentMetric,
            std::vector<float>& centroidsOut);

    /// Train each sub-quantizer independently on the configured encoding
    /// vectors (raw vectors or residuals).
    void trainPQCodeBook_(
            idx_t n,
            const float* x,
            const std::vector<int>& devices,
            const std::vector<std::shared_ptr<NpuResources>>&
                    trainingResources);

    /// Extract the m-th subspace and train one sub-quantizer. NPU path wraps
    /// the call in try/catch so a single sub-quantizer failure does not abort
    /// the whole PQ training.
    void trainSubQuantizer_(int m, idx_t n, const float* x);

    /// Save trained centroids into the 3-D codeBook structure `pqCodeBook_`
    /// at sub-quantizer m.
    void savePQCodeBook_(int m, const std::vector<float>& centroids);

    /// Upload the trained PQ codebook to the device via IVFPQ::setPQCentroids.
    void updatePQCodeBook_();

    /// Initialize the `pq` ProductQuantizer fields
    /// (nlist/dim/nbits/M/ksub/dsub) and the 3-D codeBook `pqCodeBook_`.
    void initProductQuantizer_();

    std::vector<std::shared_ptr<NpuResources>> createTrainingResources_(
            const std::vector<int>& devices) const;

    /// Initialize one IVFPQ impl per configured device. The first impl remains
    /// available through index_ / baseIndex_ for compatibility with the
    /// single-device NpuIndex hierarchy.
    void initializeDeviceIndexes_(const float* pqCentroidData);

    /// Resolve and validate the persistent device list.
    std::vector<int> getConfiguredDevices_() const;

    /// Rebuild the host-side 3-D PQ codebook from pq.centroids.
    void loadPQCodeBookFromProductQuantizer_();

    /// Merge one sorted top-k result per device into a global top-k result.
    void mergeSearchResults_(
            const std::vector<std::vector<float>>& shardDistances,
            const std::vector<std::vector<idx_t>>& shardLabels,
            idx_t n,
            int k,
            float* distances,
            idx_t* labels) const;

    // ============================================================
    // Add pipeline:
    //   addImpl_ (addPaged) → addImpl_ (core) → addL1_ + addL2_ +
    //                assignCounts_ staging → copyVectorToDevice_ →
    //                IVFPQ::addPQCodes_ (device upload)
    // ============================================================

    /// Pages a large add request by ADD_PAGE_SIZE, calling addImplCore_ for
    /// each tile. Paged requests upload and clear each completed tile, while
    /// smaller requests use one batched upload. This is the body of addImpl_.
    void addPaged_(idx_t n, const float* x, const idx_t* ids);

    /// Core per-tile pipeline. `preassigned` is the L1 result prefetched by
    /// addPaged_ for a residual page. The route map is owned by addPaged_ and
    /// persists across all pages of one add.
    ///   addL1_ (coarse assign) → addL2_ (PQ encode) → distribute into
    ///   assignCounts_ (host staging) by listId, with idToListMap_ /
    ///   listInfos_ bookkeeping for delete support.
    void addImplCore_(
            idx_t n,
            const float* x,
            const idx_t* ids,
            std::unordered_map<idx_t, size_t>& listDeviceMap,
            const std::vector<idx_t>* preassigned = nullptr);

    /// Assign each of the n vectors to its nearest IVF centroid (writes n
    /// list ids into `assign`). NPU path: IVFPQ::assignCentroidOnDevice
    /// (useNpuTrain && trained). CPU path: quantizer->assign.
    void addL1_(idx_t n, const float* x, std::vector<idx_t>& assign);

    /// Encode each of the n vectors to pq.M PQ code bytes.
    void addL2_(
            idx_t n,
            const float* x,
            const std::vector<idx_t>& assign,
            std::vector<uint8_t>& pqCodes);

    /// Drain the per-device host staging buffers and upload each
    /// (device, listId, num) batch via IVFPQ::addPQCodes_.
    void copyVectorToDevice_(idx_t n);

    /// Record (id → listId) for every added vector, used by the future
    /// delete/update path.
    void updateIdMapping_(
            const std::vector<idx_t>& ids,
            const std::vector<idx_t>& listIds);

    /// Rebuild host-side id lookup tables from device-resident list labels.
    /// This is intentionally deferred when either host-id-map option leaves
    /// the map unavailable.
    void ensureHostIdMap_();

    /// Number of vectors per add page (tiling unit), bounded by
    /// ADD_PAGE_SIZE / element size.
    size_t getAddPagedSize_(idx_t n) const;

    /// Bytes per add element (one PQ code byte + one idx_t label).
    size_t getAddElementSize_() const;

   protected:
    /// Our configuration options.
    NpuIndexIVFPQConfig ivfpqConfig_;

    /// Whether precomputed tables are enabled.
    bool usePrecomputedTables_;

    /// Whether the stored PQ codes encode vectors relative to their IVF
    /// centroids.
    bool byResidual_ = false;

    /// Number of sub-quantizers per encoded vector.
    int subQuantizers_;

    /// Bits per sub-quantizer code.
    int bitsPerCode_;

    /// Desired inverted list memory reservation (set by reserveMemory).
    size_t reserveMemoryVecs_;

    /// The IVFPQ impl instance; owns inverted lists and PQ data.
    std::shared_ptr<IVFPQ> index_;

    struct DeviceShard_ {
        int device = 0;
        std::shared_ptr<NpuResources> resources;
        std::shared_ptr<IVFPQ> index;
    };

    /// One resident IVFPQ impl per configured device.
    std::vector<DeviceShard_> deviceShards_;

    /// Normalized persistent device ids; deviceIds_[0] == config_.device.
    std::vector<int> deviceIds_;

    // ---- Train-time stash buffers ----

    /// Trained coarse centroids on host, populated by indexTrainImpl_.
    std::vector<float> centroidsData_;

    /// Host-side stash of the final coarse centroids.
    std::vector<float> centroidsOnHost_;

    /// 3-D PQ codebook [M][ksub][dsub] populated by savePQCodeBook_ and
    /// uploaded to device by updatePQCodeBook_.
    std::vector<std::vector<std::vector<float>>> pqCodeBook_;

    // ---- Add-time host staging ----

    /// Per-list/per-device host staging buffer for PQ codes + ids accumulated
    /// across one addPaged_ call. The outer map is sparse so large nlist
    /// indexes do not allocate millions of empty vectors.
    struct AddStaging_ {
        std::vector<uint8_t> codes; // pq.M bytes per staged vector
        std::vector<idx_t> ids;     // one idx_t per staged vector
    };
    std::unordered_map<idx_t, std::vector<AddStaging_>> assignCounts_;

    /// Persisted vector count for every (list, device) pair, laid out as a
    /// flat nlist × deviceCount table to avoid one allocation per list.
    std::vector<size_t> deviceAddNumMap_;

    /// id → listId map for the delete / update path (maintained by
    /// updateIdMapping_).
    std::unordered_map<idx_t, idx_t> idToListMap_;

    /// id → device id map for distributed delete/update support.
    std::unordered_map<idx_t, int> idToDeviceMap_;

    /// Per-list id set for delete.
    struct ListInfo_ {
        std::unordered_set<idx_t> idSet;
    };
    std::vector<ListInfo_> listInfos_;

    /// Whether all device-resident labels are represented in the host maps.
    bool hostIdMapValid_ = true;

    /// Guards idToListMap_ / listInfos_ / assignCounts_ against concurrent
    /// add/delete.
    std::mutex addMutex_;

    /// Bytes threshold that splits a single add into paged tiles.
    static constexpr size_t ADD_PAGE_SIZE_ =
            4UL * 1024 * 1024 * 1024 - 2048; // IndexSDK large-nlist policy

    /// Vector-count threshold above which paging kicks in regardless of byte
    /// size.
    static constexpr idx_t ADD_VEC_SIZE_ = 10240UL * 1024;

    /// Threshold (nlist) above which per-add assignment workspaces are
    /// released early to reduce peak memory.
    static constexpr idx_t LARGE_NLIST_THRESHOLD_ = 256 * 1024; // 262144
};

} // namespace npu
} // namespace faiss
