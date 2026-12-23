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
#include <faiss/impl/FaissAssert.h>
#include <faiss/invlists/InvertedLists.h>
#include <faiss/npu/NpuIndexIVFPQ.h>
#include <faiss/npu/NpuResources.h>
#include <faiss/npu/StandardNpuResources.h>
#include <faiss/npu/impl/IndexUtils.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/Float16.h>
#include <faiss/npu/utils/NpuKmeans.h>
#include <faiss/utils/random.h>
#include <faiss/utils/utils.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <future>
#include <iterator>
#include <limits>
#include <mutex>
#include <numeric>
#include <unordered_set>
#include <vector>

namespace faiss {
namespace npu {

namespace {

// Validate NPU IVFPQ construction parameters and return dims on success.
// Called in constructor initializer lists so that invalid parameters are
// rejected before the base class NpuIndexIVF runs init_().
int validateNpuIVFPQSettings(
        int dims,
        idx_t nlist,
        idx_t subQuantizers,
        idx_t bitsPerCode,
        faiss::MetricType metric) {
    FAISS_THROW_IF_NOT_MSG(dims > 0, "dimension must be positive");
    FAISS_THROW_IF_NOT_FMT(
            nlist >= 64 && nlist <= std::numeric_limits<int>::max() &&
                    nlist % 64 == 0,
            "NPU IVFPQ requires nlist to be a multiple of 64 in [64, %d] "
            "(passed %lld)",
            std::numeric_limits<int>::max(),
            static_cast<long long>(nlist));
    FAISS_THROW_IF_NOT_FMT(
            subQuantizers == 2 || subQuantizers == 4 || subQuantizers == 8 ||
                    subQuantizers == 16 || subQuantizers == 32,
            "Number of sub-quantizers must be one of 2, 4, 8, 16, 32 "
            "(passed %lld)",
            static_cast<long long>(subQuantizers));
    FAISS_THROW_IF_NOT_FMT(
            bitsPerCode == 8,
            "Bits per code must be 8 (passed %lld)",
            static_cast<long long>(bitsPerCode));
    FAISS_THROW_IF_NOT_FMT(
            dims % subQuantizers == 0,
            "Number of sub-quantizers (%lld) must be an even divisor of the "
            "number of dimensions (%d)",
            static_cast<long long>(subQuantizers),
            dims);
    FAISS_THROW_IF_NOT_FMT(
            metric == faiss::METRIC_L2 || metric == faiss::METRIC_INNER_PRODUCT,
            "NPU IVFPQ supports only METRIC_L2 and METRIC_INNER_PRODUCT "
            "(passed %d)",
            static_cast<int>(metric));
    return dims;
}

NpuIndexIVFPQConfig normalizeIVFPQConfig(NpuIndexIVFPQConfig config) {
    if (config.deviceList.empty()) {
        config.deviceList.push_back(config.device);
    } else {
        config.device = config.deviceList.front();
    }
    return config;
}

void filterShardProbes(
        const IVFPQ* shardIndex,
        const idx_t* coarseLabels,
        const float* coarseDistances,
        int nprobe,
        std::vector<idx_t>& filteredLabels,
        std::vector<float>& filteredDistances) {
    filteredLabels.clear();
    filteredDistances.clear();
    filteredLabels.reserve(nprobe);
    filteredDistances.reserve(nprobe);
    for (int p = 0; p < nprobe; ++p) {
        const idx_t listId = coarseLabels[p];
        if (listId < 0 || listId >= shardIndex->getNumLists()) {
            continue;
        }
        if (shardIndex->getListLength(listId) == 0) {
            continue;
        }
        filteredLabels.push_back(listId);
        filteredDistances.push_back(coarseDistances[p]);
    }
}

void fillEmptyShardResult(
        faiss::MetricType metric,
        int k,
        float* distances,
        idx_t* labels) {
    const float emptyDistance = metric == faiss::METRIC_INNER_PRODUCT
            ? std::numeric_limits<float>::lowest()
            : std::numeric_limits<float>::max();
    for (int i = 0; i < k; ++i) {
        distances[i] = emptyDistance;
        labels[i] = -1;
    }
}

} // namespace

// Constructor: wrap a pre-existing CPU IndexIVFPQ, copying its data to the NPU.
NpuIndexIVFPQ::NpuIndexIVFPQ(
        NpuResourcesProvider* provider,
        const faiss::IndexIVFPQ* index,
        NpuIndexIVFPQConfig config)
        : NpuIndexIVF(
                  provider,
                  validateNpuIVFPQSettings(
                          index->d,
                          index->nlist,
                          index->pq.M,
                          index->pq.nbits,
                          index->metric_type),
                  index->metric_type,
                  index->metric_arg,
                  index->nlist,
                  normalizeIVFPQConfig(config)),
          pq(index->pq),
          ivfpqConfig_(normalizeIVFPQConfig(config)),
          usePrecomputedTables_(config.usePrecomputedTables),
          byResidual_(index->by_residual),
          subQuantizers_(index->pq.M),
          bitsPerCode_(index->pq.nbits),
          reserveMemoryVecs_(0) {
    deviceIds_ = getConfiguredDevices_();
    copyFrom(index);
}

// Constructor: create an empty index with the given parameters; no coarse
// quantizer.
NpuIndexIVFPQ::NpuIndexIVFPQ(
        NpuResourcesProvider* provider,
        int dims,
        idx_t nlist,
        idx_t subQuantizers,
        idx_t bitsPerCode,
        faiss::MetricType metric,
        bool byResidual,
        NpuIndexIVFPQConfig config)
        : NpuIndexIVF(
                  provider,
                  validateNpuIVFPQSettings(
                          dims,
                          nlist,
                          subQuantizers,
                          bitsPerCode,
                          metric),
                  metric,
                  0,
                  nlist,
                  normalizeIVFPQConfig(config)),
          pq(dims, subQuantizers, bitsPerCode),
          ivfpqConfig_(normalizeIVFPQConfig(config)),
          usePrecomputedTables_(config.usePrecomputedTables),
          subQuantizers_(subQuantizers),
          bitsPerCode_(bitsPerCode),
          byResidual_(byResidual),
          reserveMemoryVecs_(0) {
    verifyPQSettings_();
    deviceIds_ = getConfiguredDevices_();
}

// Constructor: create an empty index with a user-provided coarse quantizer.
NpuIndexIVFPQ::NpuIndexIVFPQ(
        NpuResourcesProvider* provider,
        Index* coarseQuantizer,
        int dims,
        idx_t nlist,
        idx_t subQuantizers,
        idx_t bitsPerCode,
        faiss::MetricType metric,
        bool byResidual,
        NpuIndexIVFPQConfig config)
        : NpuIndexIVF(
                  provider,
                  coarseQuantizer,
                  validateNpuIVFPQSettings(
                          dims,
                          nlist,
                          subQuantizers,
                          bitsPerCode,
                          metric),
                  metric,
                  0,
                  nlist,
                  normalizeIVFPQConfig(config)),
          pq(dims, subQuantizers, bitsPerCode),
          ivfpqConfig_(normalizeIVFPQConfig(config)),
          usePrecomputedTables_(config.usePrecomputedTables),
          subQuantizers_(subQuantizers),
          bitsPerCode_(bitsPerCode),
          byResidual_(byResidual),
          reserveMemoryVecs_(0) {
    this->is_trained = false;
    verifyPQSettings_();
    deviceIds_ = getConfiguredDevices_();
}

// Copy all data (PQ config, centroids, inverted lists) from a CPU IndexIVFPQ.
void NpuIndexIVFPQ::copyFrom(const faiss::IndexIVFPQ* index) {
    DeviceScope scope(config_.device);
    NpuIndexIVF::copyFrom(index);

    deviceShards_.clear();
    index_.reset();
    baseIndex_.reset();
    assignCounts_.clear();
    deviceAddNumMap_.clear();
    idToListMap_.clear();
    idToDeviceMap_.clear();
    listInfos_.clear();
    hostIdMapValid_ = true;
    centroidsOnHost_.clear();
    pqCodeBook_.clear();

    pq = index->pq;
    subQuantizers_ = index->pq.M;
    bitsPerCode_ = index->pq.nbits;
    byResidual_ = index->by_residual;
    FAISS_THROW_IF_NOT_MSG(
            index->polysemous_ht == 0, "NPU: polysemous codes not supported");

    verifyPQSettings_();

    if (!index->is_trained) {
        FAISS_ASSERT(!is_trained);
        return;
    }

    FAISS_ASSERT(index->pq.centroids.size() > 0);
    loadPQCodeBookFromProductQuantizer_();

    initializeDeviceIndexes_(index->pq.centroids.data());
    baseIndex_ = std::static_pointer_cast<IVFBase, IVFPQ>(index_);

    FAISS_ASSERT(quantizer);
    updateQuantizer();

    for (auto& shard : deviceShards_) {
        DeviceScope shardScope(shard.device);
        shard.index->setPrecomputedCodes(quantizer, usePrecomputedTables_);
    }

    const InvertedLists* invlists = index->invlists;
    FAISS_THROW_IF_NOT_MSG(
            invlists != nullptr, "Source index has no inverted lists");

    const size_t deviceCount = deviceShards_.size();
    assignCounts_.clear();
    deviceAddNumMap_.assign(static_cast<size_t>(nlist) * deviceCount, 0);
    if (ivfpqConfig_.copyFromBuildHostIdMap) {
        listInfos_.assign(static_cast<size_t>(nlist), ListInfo_());
    }
    idToListMap_.clear();
    idToDeviceMap_.clear();
    hostIdMapValid_ = ivfpqConfig_.copyFromBuildHostIdMap;

    // Collect all non-empty lists.
    std::vector<idx_t> allLists;
    allLists.reserve(static_cast<size_t>(nlist));
    for (idx_t listId = 0; listId < nlist; ++listId) {
        if (invlists->list_size(listId) > 0) {
            allLists.push_back(listId);
        }
    }

    if (ivfpqConfig_.replicateData && deviceCount > 1) {
        // ====== Replicated: every list is uploaded to every device ======
        for (size_t deviceIdx = 0; deviceIdx < deviceCount; ++deviceIdx) {
            {
                auto& shard = deviceShards_[deviceIdx];
                DeviceScope shardScope(shard.device);
                shard.index->addPQCodesBulk(allLists, invlists);
                shard.index->finalizeAdd(allLists);
            }
            for (idx_t listId : allLists) {
                const size_t listSize = invlists->list_size(listId);
                deviceAddNumMap_
                        [static_cast<size_t>(listId) * deviceCount +
                         deviceIdx] = listSize;
            }
        }

        if (ivfpqConfig_.copyFromBuildHostIdMap) {
            for (idx_t listId : allLists) {
                InvertedLists::ScopedIds ids(invlists, listId);
                const size_t listSize = invlists->list_size(listId);
                for (size_t i = 0; i < listSize; ++i) {
                    idToListMap_[ids[i]] = listId;
                    idToDeviceMap_[ids[i]] = deviceIds_.front();
                    listInfos_[static_cast<size_t>(listId)].idSet.insert(
                            ids[i]);
                }
            }
        }

        const size_t totalVecs = std::accumulate(
                allLists.begin(),
                allLists.end(),
                static_cast<size_t>(0),
                [&](size_t acc, idx_t listId) {
                    return acc + invlists->list_size(listId);
                });
        FAISS_THROW_IF_NOT_FMT(
                totalVecs == static_cast<size_t>(index->ntotal),
                "Copied vector count mismatch: expected %ld, actual %zu",
                static_cast<long>(index->ntotal),
                totalVecs);
        if (verbose) {
            for (size_t i = 0; i < deviceCount; ++i) {
                printf("NpuIndexIVFPQ::copyFrom (replicated): device %d "
                       "received %zu vectors\n",
                       deviceIds_[i],
                       totalVecs);
            }
        }
    } else {
        // ====== Sharded: greedy whole-list sharding ======
        // Sort largest lists first, then place each list on the device with
        // the smallest total load.
        std::vector<idx_t> listOrder(static_cast<size_t>(nlist));
        std::iota(listOrder.begin(), listOrder.end(), 0);
        std::sort(
                listOrder.begin(), listOrder.end(), [&](idx_t lhs, idx_t rhs) {
                    return invlists->list_size(lhs) > invlists->list_size(rhs);
                });

        std::vector<size_t> deviceTotals(deviceCount, 0);
        std::vector<std::vector<idx_t>> deviceAssignments(deviceCount);
        for (idx_t listId : listOrder) {
            const size_t listSize = invlists->list_size(listId);
            if (listSize == 0) {
                continue;
            }
            const size_t deviceIdx = static_cast<size_t>(std::distance(
                    deviceTotals.begin(),
                    std::min_element(
                            deviceTotals.begin(), deviceTotals.end())));
            deviceAssignments[deviceIdx].push_back(listId);
            deviceTotals[deviceIdx] += listSize;
            deviceAddNumMap_
                    [static_cast<size_t>(listId) * deviceCount + deviceIdx] =
                            listSize;

            if (ivfpqConfig_.copyFromBuildHostIdMap) {
                InvertedLists::ScopedIds ids(invlists, listId);
                for (size_t i = 0; i < listSize; ++i) {
                    idToListMap_[ids[i]] = listId;
                    idToDeviceMap_[ids[i]] = deviceIds_[deviceIdx];
                    listInfos_[static_cast<size_t>(listId)].idSet.insert(
                            ids[i]);
                }
            }
        }

        std::vector<std::future<void>> uploads;
        uploads.reserve(deviceCount);
        for (size_t deviceIdx = 0; deviceIdx < deviceCount; ++deviceIdx) {
            uploads.emplace_back(
                    std::async(std::launch::async, [&, deviceIdx]() {
                        auto& shard = deviceShards_[deviceIdx];
                        DeviceScope shardScope(shard.device);
                        shard.index->addPQCodesBulk(
                                deviceAssignments[deviceIdx], invlists);
                        shard.index->finalizeAdd(deviceAssignments[deviceIdx]);
                    }));
        }
        for (auto& upload : uploads) {
            upload.get();
        }

        const size_t copied = std::accumulate(
                deviceTotals.begin(),
                deviceTotals.end(),
                static_cast<size_t>(0));
        FAISS_THROW_IF_NOT_FMT(
                copied == static_cast<size_t>(index->ntotal),
                "Copied vector count mismatch: expected %ld, actual %zu",
                static_cast<long>(index->ntotal),
                copied);
        if (verbose) {
            for (size_t i = 0; i < deviceCount; ++i) {
                printf("NpuIndexIVFPQ::copyFrom: device %d received %zu vectors\n",
                       deviceIds_[i],
                       deviceTotals[i]);
            }
        }
    }
}

// Copy all data from this NPU index to a CPU IndexIVFPQ.
void NpuIndexIVFPQ::copyTo(faiss::IndexIVFPQ* index) const {
    FAISS_THROW_IF_NOT_MSG(
            ivfpqConfig_.indicesOptions != INDICES_IVF,
            "Cannot copy to CPU as NPU index doesn't retain "
            "indices (INDICES_IVF)");

    DeviceScope scope(config_.device);
    NpuIndexIVF::copyTo(index);

    index->by_residual = byResidual_;
    index->use_precomputed_table = 0;
    index->code_size = utils::divUp(subQuantizers_ * bitsPerCode_, 8);
    index->pq = faiss::ProductQuantizer(this->d, subQuantizers_, bitsPerCode_);

    index->do_polysemous_training = false;
    index->polysemous_training = nullptr;

    index->scan_table_threshold = 0;
    index->max_codes = 0;
    index->polysemous_ht = 0;
    index->precomputed_table.clear();

    auto ivf = new ArrayInvertedLists(nlist, index->code_size);
    index->replace_invlists(ivf, true);

    if (index_) {
        for (idx_t listId = 0; listId < nlist; ++listId) {
            std::vector<idx_t> ids = getListIndices(listId);
            std::vector<uint8_t> codes = getListVectorData(listId, false);
            FAISS_THROW_IF_NOT_FMT(
                    codes.size() == ids.size() * index->code_size,
                    "List %ld code/id size mismatch",
                    static_cast<long>(listId));
            if (!ids.empty()) {
                ivf->add_entries(listId, ids.size(), ids.data(), codes.data());
            }
        }

        DeviceScope primaryScope(deviceShards_.front().device);
        auto devPQCentroids = index_->getPQCentroids();
        index->pq.centroids.resize(devPQCentroids.numElements());

        ACL_VERIFY(aclrtMemcpy(
                index->pq.centroids.data(),
                index->pq.centroids.size() * sizeof(float),
                devPQCentroids.data(),
                devPQCentroids.numElements() * sizeof(float),
                ACL_MEMCPY_DEVICE_TO_HOST));

        index->ntotal = this->ntotal;
        if (usePrecomputedTables_) {
            index->precompute_table();
        }
    }
}

// Reserve memory for the inverted lists; expected number of vectors across all
// lists.
void NpuIndexIVFPQ::reserveMemory(size_t numVecs) {
    reserveMemoryVecs_ = numVecs;
    if (deviceShards_.empty()) {
        return;
    }
    if (ivfpqConfig_.replicateData && deviceShards_.size() > 1) {
        // Replicated: each device holds ALL vectors.
        for (auto& shard : deviceShards_) {
            DeviceScope scope(shard.device);
            shard.index->reserveMemory(numVecs);
        }
    } else {
        const size_t perDevice =
                (numVecs + deviceShards_.size() - 1) / deviceShards_.size();
        for (auto& shard : deviceShards_) {
            DeviceScope scope(shard.device);
            shard.index->reserveMemory(perDevice);
        }
    }
}

// Enable or disable precomputed distance tables.
void NpuIndexIVFPQ::setPrecomputedCodes(bool enable) {
    usePrecomputedTables_ = enable;
    FAISS_ASSERT(quantizer);
    for (auto& shard : deviceShards_) {
        DeviceScope scope(shard.device);
        shard.index->setPrecomputedCodes(quantizer, enable);
    }
    verifyPQSettings_();
}

bool NpuIndexIVFPQ::getPrecomputedCodes() const {
    return usePrecomputedTables_;
}

int NpuIndexIVFPQ::getNumSubQuantizers() const {
    return subQuantizers_;
}

int NpuIndexIVFPQ::getBitsPerCode() const {
    return bitsPerCode_;
}

int NpuIndexIVFPQ::getCentroidsPerSubQuantizer() const {
    return 1 << bitsPerCode_;
}

size_t NpuIndexIVFPQ::getCodeSize() const {
    return subQuantizers_;
}

const IVFPQ* NpuIndexIVFPQ::getNpuData() const {
    return index_.get();
}

IVFPQ* NpuIndexIVFPQ::getNpuData() {
    return index_.get();
}

const std::vector<int>& NpuIndexIVFPQ::getDeviceList() const {
    return deviceIds_;
}

idx_t NpuIndexIVFPQ::getListLength(idx_t listId) const {
    FAISS_THROW_IF_NOT_FMT(
            listId >= 0 && listId < nlist,
            "IVF list %ld is out of bounds (%ld lists total)",
            static_cast<long>(listId),
            static_cast<long>(nlist));
    if (ivfpqConfig_.replicateData && deviceShards_.size() > 1) {
        // Replicated: all devices have identical data; read device 0.
        DeviceScope scope(deviceShards_.front().device);
        return deviceShards_.front().index->getListLength(listId);
    }
    idx_t total = 0;
    for (const auto& shard : deviceShards_) {
        DeviceScope scope(shard.device);
        total += shard.index->getListLength(listId);
    }
    return total;
}

std::vector<uint8_t> NpuIndexIVFPQ::getListVectorData(
        idx_t listId,
        bool npuFormat) const {
    if (ivfpqConfig_.replicateData && deviceShards_.size() > 1) {
        // Replicated: all devices have identical data; read device 0.
        DeviceScope scope(deviceShards_.front().device);
        return deviceShards_.front().index->getListVectorData(
                listId, npuFormat);
    }
    std::vector<uint8_t> result;
    const size_t codeSize = getCodeSize();
    result.reserve(static_cast<size_t>(getListLength(listId)) * codeSize);
    for (const auto& shard : deviceShards_) {
        DeviceScope scope(shard.device);
        std::vector<uint8_t> shardData =
                shard.index->getListVectorData(listId, npuFormat);
        result.insert(result.end(), shardData.begin(), shardData.end());
    }
    return result;
}

std::vector<idx_t> NpuIndexIVFPQ::getListIndices(idx_t listId) const {
    if (ivfpqConfig_.replicateData && deviceShards_.size() > 1) {
        // Replicated: all devices have identical data; read device 0.
        DeviceScope scope(deviceShards_.front().device);
        return deviceShards_.front().index->getListIndices(listId);
    }
    std::vector<idx_t> result;
    result.reserve(static_cast<size_t>(getListLength(listId)));
    for (const auto& shard : deviceShards_) {
        DeviceScope scope(shard.device);
        std::vector<idx_t> shardIds = shard.index->getListIndices(listId);
        result.insert(result.end(), shardIds.begin(), shardIds.end());
    }
    return result;
}

// Reclaim unused device memory from inverted lists.
size_t NpuIndexIVFPQ::reclaimMemory() {
    size_t reclaimed = 0;
    for (auto& shard : deviceShards_) {
        DeviceScope scope(shard.device);
        reclaimed += shard.index->reclaimMemory();
    }
    return reclaimed;
}

// Clear all vectors from the index; retain coarse centroids and PQ codebook.
void NpuIndexIVFPQ::reset() {
    if (!index_) {
        FAISS_ASSERT(this->ntotal == 0);
        return;
    }
    for (auto& shard : deviceShards_) {
        DeviceScope scope(shard.device);
        shard.index->reset();
    }
    updatePQCodeBook_();
    for (auto& shard : deviceShards_) {
        DeviceScope scope(shard.device);
        shard.index->setPrecomputedCodes(quantizer, usePrecomputedTables_);
    }
    this->ntotal = 0;
    assignCounts_.clear();
    deviceAddNumMap_.assign(
            static_cast<size_t>(nlist) * deviceShards_.size(), 0);
    idToListMap_.clear();
    idToDeviceMap_.clear();
    listInfos_.assign(static_cast<size_t>(nlist), ListInfo_());
    hostIdMapValid_ = true;
}

// Synchronize the coarse quantizer centroids to the device.
void NpuIndexIVFPQ::updateQuantizer() {
    FAISS_THROW_IF_NOT_MSG(
            quantizer, "Calling updateQuantizer without a quantizer instance");

    FAISS_THROW_IF_NOT_MSG(
            quantizer->is_trained && quantizer->ntotal == nlist,
            "coarse quantizer is not trained for this nlist");
    centroidsOnHost_.resize(static_cast<size_t>(nlist) * d);
    quantizer->reconstruct_n(0, nlist, centroidsOnHost_.data());
    for (auto& shard : deviceShards_) {
        DeviceScope scope(shard.device);
        shard.index->setIVFCentroids(centroidsOnHost_.data(), nlist);
    }
}

void NpuIndexIVFPQ::trainPQCodeBook_(
        idx_t n,
        const float* x,
        const std::vector<int>& devices,
        const std::vector<std::shared_ptr<NpuResources>>& trainingResources) {
    FAISS_THROW_IF_NOT_MSG(
            n >= static_cast<idx_t>(pq.ksub), "Insufficient training data");
    // IndexSDK asserts the coarse quantizer is trained before PQ training.
    FAISS_THROW_IF_NOT_MSG(
            quantizer && quantizer->is_trained, "Coarse quantizer not trained");

    if (!ivfpqConfig_.useNpuTrain) {
        for (int m = 0; m < (int)pq.M; m++) {
            trainSubQuantizer_(m, n, x);
        }
        return;
    }

    FAISS_THROW_IF_NOT_MSG(
            !devices.empty() && devices.size() == trainingResources.size(),
            "training device/resource configuration is inconsistent");

    const idx_t trainCount = computeTrainSize(
            static_cast<idx_t>(pq.ksub), n, pq.cp.max_points_per_centroid);
    std::vector<float> sampled;
    const float* trainData = x;
    if (trainCount < n) {
        sampled = sampleTrainData(x, n, this->d, trainCount, pq.cp.seed);
        trainData = sampled.data();
    }

    std::vector<std::vector<float>> subspaceData(pq.M);
    for (size_t m = 0; m < pq.M; ++m) {
        subspaceData[m].resize(static_cast<size_t>(trainCount) * pq.dsub);
    }
#pragma omp parallel for if (trainCount > 100)
    for (idx_t i = 0; i < trainCount; ++i) {
        const float* row = trainData + i * static_cast<idx_t>(pq.d);
        for (size_t m = 0; m < pq.M; ++m) {
            const float* src = row + static_cast<idx_t>(m) * pq.dsub;
            float* dst = subspaceData[m].data() + i * pq.dsub;
            std::copy(src, src + pq.dsub, dst);
        }
    }

    std::vector<std::vector<float>> trainedCentroids(pq.M);
    const int pqNiter = pq.cp.niter;
    const size_t workerCount =
            std::min(devices.size(), static_cast<size_t>(pq.M));
    std::vector<std::future<void>> workers;
    workers.reserve(workerCount);
    for (size_t worker = 0; worker < workerCount; ++worker) {
        workers.emplace_back(std::async(std::launch::async, [&, worker]() {
            const int prevOmpThreads = omp_get_max_threads();
            omp_set_num_threads(1);
            try {
                for (size_t m = worker; m < pq.M; m += workerCount) {
                    try {
                        if (verbose) {
                            printf("    NpuIndexIVFPQ::train: [pq %zu/%zu] "
                                   "begin device=%d n=%ld\n",
                                   m + 1,
                                   static_cast<size_t>(pq.M),
                                   devices[worker],
                                   (long)trainCount);
                        }
                        indexTrainImpl_(
                                trainCount,
                                subspaceData[m].data(),
                                static_cast<int>(pq.dsub),
                                static_cast<idx_t>(pq.ksub),
                                devices[worker],
                                trainingResources[worker].get(),
                                pqNiter,
                                pq.cp.nredo,
                                pq.cp.seed,
                                pq.cp.spherical,
                                // PQ codebook K-means uses L2, matching
                                // ProductQuantizer::train's default
                                // IndexFlatL2.
                                faiss::METRIC_L2,
                                trainedCentroids[m]);
                        if (verbose) {
                            printf("    NpuIndexIVFPQ::train: [pq %zu/%zu] "
                                   "done\n",
                                   m + 1,
                                   static_cast<size_t>(pq.M));
                        }
                    } catch (std::exception& e) {
                        FAISS_THROW_FMT(
                                "NPU training failed for sub-quantizer %zu: %s",
                                m,
                                e.what());
                    }
                }
            } catch (...) {
                omp_set_num_threads(prevOmpThreads);
                throw;
            }
            omp_set_num_threads(prevOmpThreads);
        }));
    }
    for (auto& worker : workers) {
        worker.get();
    }
    for (size_t m = 0; m < pq.M; ++m) {
        savePQCodeBook_(static_cast<int>(m), trainedCentroids[m]);
    }
}

void NpuIndexIVFPQ::trainSubQuantizer_(int m, idx_t n, const float* x) {
    // Extract subspace data for sub-quantizer m
    std::vector<float> subspace_data(n * static_cast<idx_t>(pq.dsub));
    for (idx_t i = 0; i < n; i++) {
        const float* sub_vec =
                x + i * static_cast<idx_t>(pq.d) + (idx_t)m * pq.dsub;
        std::copy(
                sub_vec, sub_vec + pq.dsub, subspace_data.data() + i * pq.dsub);
    }

    idx_t n_data = n;
    FAISS_THROW_IF_NOT_MSG(
            n_data >= static_cast<idx_t>(pq.ksub),
            "Insufficient data for sub-quantizer clustering");

    // CPU path: faiss::Clustering with configurable parameters
    faiss::ClusteringParameters pqCp = pq.cp;
    faiss::Clustering clus((int)pq.dsub, (int)pq.ksub, pqCp);
    faiss::IndexFlatL2 index((int)pq.dsub);
    clus.train(n_data, subspace_data.data(), index);
    savePQCodeBook_(m, clus.centroids);
}

void NpuIndexIVFPQ::savePQCodeBook_(
        int m,
        const std::vector<float>& centroids) {
    FAISS_THROW_IF_NOT_FMT(
            centroids.size() == pq.ksub * pq.dsub,
            "centroids size error: expect %zu, actual %zu\n",
            pq.ksub * pq.dsub,
            centroids.size());
    if (pqCodeBook_.size() <= (size_t)m) {
        pqCodeBook_.resize((size_t)(m + 1));
    }
    pqCodeBook_[(size_t)m].resize(pq.ksub);
    for (size_t k = 0; k < pq.ksub; k++) {
        pqCodeBook_[(size_t)m][k].resize(pq.dsub);
        const float* src = centroids.data() + k * pq.dsub;
        std::copy(src, src + pq.dsub, pqCodeBook_[(size_t)m][k].begin());
    }
    if (pq.centroids.size() < pq.M * pq.ksub * pq.dsub) {
        pq.centroids.resize(pq.M * pq.ksub * pq.dsub);
    }
    std::copy(
            centroids.begin(),
            centroids.end(),
            pq.centroids.data() + (size_t)m * pq.ksub * pq.dsub);
}

void NpuIndexIVFPQ::indexTrainImpl_(
        idx_t n,
        const float* x,
        int dim,
        idx_t nlistTrain,
        int device,
        NpuResources* resources,
        int niter,
        int nredo,
        int64_t seed,
        bool spherical,
        int64_t assignmentMetric,
        std::vector<float>& centroidsOut) {
    if (n <= 0 || x == nullptr) {
        FAISS_THROW_MSG("train data invalid");
    }
    FAISS_THROW_IF_NOT_MSG(resources != nullptr, "training resources are null");
    FAISS_THROW_IF_NOT_MSG(
            niter > 0, "training iteration count must be positive");
    if (verbose) {
        printf("    NpuIVFPQ::train: KMeans n=%ld dim=%d nlist=%ld\n",
               (long)n,
               dim,
               (long)nlistTrain);
    }
    DeviceScope scope(device);
    resources->initializeForDevice(device);
    kmeans::train(
            resources,
            n,
            x,
            dim,
            nlistTrain,
            centroidsOut,
            niter,
            nredo,
            seed,
            spherical,
            assignmentMetric,
            verbose);
}

std::vector<std::shared_ptr<NpuResources>> NpuIndexIVFPQ::
        createTrainingResources_(const std::vector<int>& devices) const {
    std::vector<std::shared_ptr<NpuResources>> result;
    result.reserve(devices.size());
    for (int device : devices) {
        auto resource = std::make_shared<StandardNpuResourcesImpl>();
        {
            DeviceScope scope(device);
            resource->initializeForDevice(device);
        }
        result.push_back(std::move(resource));
    }
    return result;
}

std::vector<int> NpuIndexIVFPQ::getConfiguredDevices_() const {
    std::vector<int> devices(
            ivfpqConfig_.deviceList.begin(), ivfpqConfig_.deviceList.end());
    if (devices.empty()) {
        devices.push_back(config_.device);
    }
    FAISS_THROW_IF_NOT_MSG(
            devices.front() == config_.device,
            "deviceList[0] must match the primary device");
    std::unordered_set<int> unique;
    for (int device : devices) {
        FAISS_THROW_IF_NOT_MSG(device >= 0, "device ids must be non-negative");
        FAISS_THROW_IF_NOT_FMT(
                unique.insert(device).second,
                "device %d is listed more than once",
                device);
    }
    return devices;
}

void NpuIndexIVFPQ::initializeDeviceIndexes_(const float* pqCentroidData) {
    deviceShards_.clear();
    deviceIds_ = getConfiguredDevices_();
    deviceShards_.reserve(deviceIds_.size());

    for (size_t i = 0; i < deviceIds_.size(); ++i) {
        const int device = deviceIds_[i];
        std::shared_ptr<NpuResources> shardResources;
        if (i == 0) {
            shardResources = resources_;
        } else {
            auto resource = std::make_shared<StandardNpuResourcesImpl>();
            {
                DeviceScope scope(device);
                resource->initializeForDevice(device);
            }
            shardResources = std::move(resource);
        }

        DeviceScope scope(device);
        shardResources->initializeForDevice(device);
        auto shardIndex = std::make_shared<IVFPQ>(
                shardResources.get(),
                this->d,
                this->nlist,
                metric_type,
                metric_arg,
                subQuantizers_,
                bitsPerCode_,
                ivfpqConfig_.useFloat16LookupTables,
                byResidual_,
                ivfpqConfig_.indicesOptions,
                ivfpqConfig_.memorySpace);
        if (pqCentroidData != nullptr) {
            shardIndex->setPQCentroids(pqCentroidData);
        }
        deviceShards_.push_back(
                DeviceShard_{device, std::move(shardResources), shardIndex});
    }

    FAISS_THROW_IF_NOT_MSG(
            !deviceShards_.empty(), "device list must not be empty");
    FAISS_THROW_IF_NOT_MSG(
            static_cast<size_t>(nlist) <=
                    std::numeric_limits<size_t>::max() / deviceShards_.size(),
            "nlist × device count overflows host size_t");
    index_ = deviceShards_.front().index;
    assignCounts_.clear();
    deviceAddNumMap_.assign(
            static_cast<size_t>(nlist) * deviceShards_.size(), 0);
    listInfos_.assign(static_cast<size_t>(nlist), ListInfo_());
    hostIdMapValid_ = true;
}

void NpuIndexIVFPQ::loadPQCodeBookFromProductQuantizer_() {
    pqCodeBook_.assign(
            pq.M,
            std::vector<std::vector<float>>(
                    pq.ksub, std::vector<float>(pq.dsub)));
    const size_t expected = pq.M * pq.ksub * pq.dsub;
    FAISS_THROW_IF_NOT_FMT(
            pq.centroids.size() == expected,
            "PQ centroid size mismatch: expected %zu, actual %zu",
            expected,
            pq.centroids.size());
    for (size_t m = 0; m < pq.M; ++m) {
        for (size_t k = 0; k < pq.ksub; ++k) {
            const float* src =
                    pq.centroids.data() + (m * pq.ksub + k) * pq.dsub;
            std::copy(src, src + pq.dsub, pqCodeBook_[m][k].begin());
        }
    }
}

void NpuIndexIVFPQ::updatePQCodeBook_() {
    // Flatten pqCodeBook_ [M][ksub][dsub] → contiguous M*ksub*dsub.
    std::vector<float> flat;
    flat.reserve(pq.M * pq.ksub * pq.dsub);
    for (size_t m = 0; m < pq.M; m++) {
        for (size_t k = 0; k < pq.ksub; k++) {
            const auto& center = pqCodeBook_[m][k];
            flat.insert(flat.end(), center.begin(), center.end());
        }
    }
    // pq.centroids should already be in sync via savePQCodeBook_; prefer it
    // as the canonical source to avoid drift.
    const float* centroids = !pq.centroids.empty()
            ? pq.centroids.data()
            : (flat.empty() ? nullptr : flat.data());
    if (centroids == nullptr) {
        return;
    }
    for (auto& shard : deviceShards_) {
        DeviceScope scope(shard.device);
        shard.index->setPQCentroids(centroids);
    }
}

// ProductQuantizer fields and the 3-D codeBook structure.
void NpuIndexIVFPQ::initProductQuantizer_() {
    pq.d = this->d;
    pq.nbits = static_cast<uint32_t>(bitsPerCode_);
    pq.M = static_cast<uint32_t>(subQuantizers_);
    pq.ksub = static_cast<uint32_t>(1) << bitsPerCode_;
    pq.dsub = static_cast<uint32_t>(this->d / subQuantizers_);
    pqCodeBook_.assign(
            pq.M,
            std::vector<std::vector<float>>(
                    pq.ksub, std::vector<float>(pq.dsub, 0.0f)));
}

// Train the coarse quantizer and PQ codebook:
//   1. (already trained) → return
//   2. metric == INNER_PRODUCT → cp.spherical = true
//   3. coarse quantizer: indexTrainImpl_ (useNpuTrain) or Clustering (CPU)
//   4. trainPQCodeBook_ (on raw vectors or residuals)
//   5. updatePQCodeBook_  (upload PQ codebook to device)
//   6. is_trained = true
void NpuIndexIVFPQ::train(idx_t n, const float* x) {
    verifyPQSettings_();
    verifyIVFSettings_();
    // Ensure pq fields are set before any training
    initProductQuantizer_();

    if (this->is_trained) {
        FAISS_ASSERT(index_);
        return;
    }

    if (metric_type == faiss::METRIC_INNER_PRODUCT) {
        ivfpqConfig_.cp.spherical = true;
    }

    const bool npuTrain = ivfpqConfig_.useNpuTrain;
    const double trainStart = verbose ? getmillisecs() : 0.0;
    if (verbose) {
        printf("NpuIndexIVFPQ::train: n=%ld d=%d nlist=%ld M=%d nbits=%d "
               "metric=%s mode=%s niter=%d nredo=%d devices=%zu\n",
               (long)n,
               this->d,
               (long)this->nlist,
               subQuantizers_,
               bitsPerCode_,
               metric_type == faiss::METRIC_INNER_PRODUCT ? "IP" : "L2",
               npuTrain ? "NPU" : "CPU",
               ivfpqConfig_.cp.niter,
               ivfpqConfig_.cp.nredo,
               deviceIds_.size());
    }
    std::vector<std::shared_ptr<NpuResources>> trainingResources;
    if (npuTrain) {
        trainingResources = createTrainingResources_(deviceIds_);
    }

    // With a fixed seed, PQ's sample is the prefix of the coarse-training
    // sample because both use the same rand_perm sequence.
    std::vector<float> pqSamplePrefix;
    idx_t pqSamplePrefixCount = 0;

    // ---- Train coarse quantizer (IVF centroids) ----
    if (verbose) {
        printf("  NpuIndexIVFPQ::train: [coarse] begin niter=%d nredo=%d\n",
               ivfpqConfig_.cp.niter,
               ivfpqConfig_.cp.nredo);
    }
    if (npuTrain) {
        const idx_t trainCount = computeTrainSize(
                this->nlist, n, ivfpqConfig_.cp.max_points_per_centroid);
        std::vector<float> sampled = sampleTrainData(
                x, n, this->d, trainCount, ivfpqConfig_.cp.seed);

        const idx_t pqSampleCount = computeTrainSize(
                static_cast<idx_t>(pq.ksub), n, pq.cp.max_points_per_centroid);
        if (ivfpqConfig_.cp.seed >= 0 && trainCount < n &&
            pqSampleCount <= trainCount &&
            pqSampleCount >= static_cast<idx_t>(pq.ksub)) {
            pqSamplePrefix.assign(
                    sampled.begin(),
                    sampled.begin() +
                            static_cast<size_t>(pqSampleCount) * this->d);
            pqSamplePrefixCount = pqSampleCount;
        }

        if (deviceIds_.size() > 1) {
            std::vector<NpuResources*> resourcePtrs;
            resourcePtrs.reserve(trainingResources.size());
            for (const auto& resource : trainingResources) {
                resourcePtrs.push_back(resource.get());
            }
            kmeans::trainDistributed(
                    resourcePtrs,
                    deviceIds_,
                    trainCount,
                    sampled.data(),
                    this->d,
                    static_cast<int>(this->nlist),
                    centroidsData_,
                    ivfpqConfig_.cp.niter,
                    ivfpqConfig_.cp.nredo,
                    ivfpqConfig_.cp.seed,
                    ivfpqConfig_.cp.spherical,
                    metric_type,
                    verbose);
        } else {
            indexTrainImpl_(
                    trainCount,
                    sampled.data(),
                    this->d,
                    this->nlist,
                    deviceIds_.front(),
                    trainingResources.front().get(),
                    ivfpqConfig_.cp.niter,
                    ivfpqConfig_.cp.nredo,
                    ivfpqConfig_.cp.seed,
                    ivfpqConfig_.cp.spherical,
                    metric_type,
                    centroidsData_);
        }
        centroidsOnHost_.assign(centroidsData_.begin(), centroidsData_.end());
        setCoarseCentroids_(centroidsData_);
    } else {
        // !useKmeansPP branch → CPU Clustering.
        this->cp = ivfpqConfig_.cp;
        trainQuantizer_(n, x);
    }
    if (verbose) {
        printf("  NpuIndexIVFPQ::train: [coarse] done elapsed=%.3f s\n",
               (getmillisecs() - trainStart) / 1000.0);
    }

    // Residual PQ training needs coarse assignments.
    if (byResidual_ && npuTrain) {
        DeviceScope scope(config_.device);
        setIndex_(
                resources_.get(),
                this->d,
                this->nlist,
                metric_type,
                metric_arg,
                subQuantizers_,
                bitsPerCode_,
                ivfpqConfig_.useFloat16LookupTables,
                ivfpqConfig_.useMMCodeDistance,
                ivfpqConfig_.interleavedLayout,
                nullptr,
                ivfpqConfig_.indicesOptions,
                ivfConfig_.memorySpace);
        baseIndex_ = std::static_pointer_cast<IVFBase, IVFPQ>(index_);
        updateQuantizer();
    }

    // ---- Train PQ codebook on raw vectors or IVF residuals ----
    std::vector<float> residuals;
    const float* pqTrainData = x;
    idx_t pqTrainCount = n;
    std::vector<float> sampledResidualSource;
    if (pqSamplePrefixCount != 0) {
        pqTrainData = pqSamplePrefix.data();
        pqTrainCount = pqSamplePrefixCount;
    }
    if (byResidual_) {
        if (npuTrain && pqSamplePrefixCount == 0) {
            const idx_t sampleCount = computeTrainSize(
                    static_cast<idx_t>(pq.ksub),
                    n,
                    pq.cp.max_points_per_centroid);
            if (sampleCount >= static_cast<idx_t>(pq.ksub)) {
                sampledResidualSource = sampleTrainData(
                        x, n, this->d, sampleCount, ivfpqConfig_.cp.seed);
                pqTrainData = sampledResidualSource.data();
                pqTrainCount = sampleCount;
            }
        }
        std::vector<idx_t> assign(static_cast<size_t>(pqTrainCount));
        addL1_(pqTrainCount, pqTrainData, assign);
        residuals.resize(static_cast<size_t>(pqTrainCount) * this->d);
        quantizer->compute_residual_n(
                pqTrainCount, pqTrainData, residuals.data(), assign.data());
        pqTrainData = residuals.data();
    }
    if (verbose) {
        printf("  NpuIndexIVFPQ::train: [pq] begin n=%ld M=%d dsub=%d "
               "niter=%d nredo=%d source=%s\n",
               (long)pqTrainCount,
               subQuantizers_,
               static_cast<int>(pq.dsub),
               pq.cp.niter,
               pq.cp.nredo,
               byResidual_ ? "residual" : "raw");
    }
    trainPQCodeBook_(pqTrainCount, pqTrainData, deviceIds_, trainingResources);
    if (verbose) {
        printf("  NpuIndexIVFPQ::train: [pq] done elapsed=%.3f s\n",
               (getmillisecs() - trainStart) / 1000.0);
    }

    // ---- Initialize the impl-layer index with trained PQ centroids ----
    {
        DeviceScope scope(config_.device);
        if (!index_) {
            setIndex_(
                    resources_.get(),
                    this->d,
                    this->nlist,
                    metric_type,
                    metric_arg,
                    subQuantizers_,
                    bitsPerCode_,
                    ivfpqConfig_.useFloat16LookupTables,
                    ivfpqConfig_.useMMCodeDistance,
                    ivfpqConfig_.interleavedLayout,
                    pq.centroids.data(),
                    ivfpqConfig_.indicesOptions,
                    ivfConfig_.memorySpace);
            baseIndex_ = std::static_pointer_cast<IVFBase, IVFPQ>(index_);
        }

        updatePQCodeBook_();

        updateQuantizer();
        for (auto& shard : deviceShards_) {
            DeviceScope shardScope(shard.device);
            shard.index->setPrecomputedCodes(quantizer, usePrecomputedTables_);
        }

        if (reserveMemoryVecs_ && !deviceShards_.empty()) {
            const size_t perDevice =
                    (reserveMemoryVecs_ + deviceShards_.size() - 1) /
                    deviceShards_.size();
            for (auto& shard : deviceShards_) {
                DeviceScope shardScope(shard.device);
                shard.index->reserveMemory(perDevice);
            }
        }
    }

    FAISS_ASSERT(index_);
    this->is_trained = true;
    if (verbose) {
        printf("NpuIndexIVFPQ::train done: %.3f s\n",
               (getmillisecs() - trainStart) / 1000.0);
    }
}

// Initialize the underlying IVFPQ impl index with the given parameters.
void NpuIndexIVFPQ::setIndex_(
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
        MemorySpace space) {
    FAISS_THROW_IF_NOT_MSG(
            resources == resources_.get(),
            "primary NPU resources do not match this index");
    FAISS_THROW_IF_NOT_MSG(
            dim == this->d && nlist == this->nlist &&
                    metric == this->metric_type &&
                    metricArg == this->metric_arg &&
                    numSubQuantizers == subQuantizers_ &&
                    bitsPerSubQuantizer == bitsPerCode_ &&
                    useFloat16LookupTables ==
                            ivfpqConfig_.useFloat16LookupTables &&
                    indicesOptions == ivfpqConfig_.indicesOptions &&
                    space == ivfpqConfig_.memorySpace,
            "setIndex_ arguments are inconsistent with IVFPQ configuration");
    (void)useMMCodeDistance;
    (void)interleavedLayout;
    initializeDeviceIndexes_(pqCentroidData);
}

// Validate that the NPU IVFPQ configuration is within supported limits.
void NpuIndexIVFPQ::verifyPQSettings_() const {
    (void)validateNpuIVFPQSettings(
            this->d, nlist, subQuantizers_, bitsPerCode_, metric_type);
    (void)getConfiguredDevices_();

    // Large dimensions multiply PQ codebook/table memory and distance-kernel
    // workload. Warn (non-fatal) when the dimension exceeds 1024.
    if (this->d > 1024) {
        std::fprintf(
                stderr,
                "WARNING: NPU IVFPQ dimension %d exceeds 1024; "
                "device memory usage and search latency will increase "
                "significantly\n",
                this->d);
    }

    if (ivfpqConfig_.useNpuTrain) {
        FAISS_THROW_IF_NOT_MSG(
                ivfpqConfig_.cp.max_points_per_centroid > 0,
                "max_points_per_centroid must be positive");
        FAISS_THROW_IF_NOT_MSG(
                ivfpqConfig_.cp.niter > 0,
                "coarse iteration count must be positive");
        std::unordered_set<int> uniqueDevices;
        std::vector<int> trainDevices = getConfiguredDevices_();
        for (int device : trainDevices) {
            FAISS_THROW_IF_NOT_MSG(
                    device >= 0, "training device ids must be non-negative");
            FAISS_THROW_IF_NOT_FMT(
                    uniqueDevices.insert(device).second,
                    "training device %d is listed more than once",
                    device);
        }
    }
}

void NpuIndexIVFPQ::add(idx_t n, const float* x) {
    add_with_ids(n, x, nullptr);
}

void NpuIndexIVFPQ::add_with_ids(idx_t n, const float* x, const idx_t* ids) {
    DeviceScope scope(config_.device);
    FAISS_THROW_IF_NOT_MSG(this->is_trained, "Index not trained");
    FAISS_THROW_IF_NOT_MSG(n >= 0, "n must be >= 0");
    if (n == 0) {
        return;
    }
    FAISS_THROW_IF_NOT_MSG(x != nullptr, "x is null");

    std::vector<idx_t> generatedIds;
    const idx_t* idsToUse = ids;
    if (idsToUse == nullptr) {
        generatedIds.resize(static_cast<size_t>(n));
        for (idx_t i = 0; i < n; ++i) {
            generatedIds[static_cast<size_t>(i)] = this->ntotal + i;
        }
        idsToUse = generatedIds.data();
    }
    addImpl_(n, x, idsToUse);
}

// Add n vectors: coarse quantize, encode raw vectors or residuals into PQ
// codes, and store the codes/ids in distributed inverted lists.
void NpuIndexIVFPQ::addImpl_(idx_t n, const float* x, const idx_t* ids) {
    FAISS_ASSERT(index_);
    FAISS_ASSERT(n > 0);
    FAISS_ASSERT(x != nullptr);
    FAISS_ASSERT(ids != nullptr);

    // Staging is sparse and must be empty at the start of a public add call.
    FAISS_THROW_IF_NOT_MSG(
            assignCounts_.empty(), "stale IVFPQ add staging data");
    const size_t expectedCountEntries =
            static_cast<size_t>(this->nlist) * deviceShards_.size();
    if (deviceAddNumMap_.size() != expectedCountEntries) {
        deviceAddNumMap_.assign(expectedCountEntries, 0);
    }
    if (ivfpqConfig_.maintainHostIdMap &&
        listInfos_.size() != static_cast<size_t>(this->nlist)) {
        listInfos_.resize(static_cast<size_t>(this->nlist));
    }

    addPaged_(n, x, ids);
}

// Pages a large add request by ADD_PAGE_SIZE_ / element-size tiles. Paged
// requests commit and release each page; smaller requests use one upload.
void NpuIndexIVFPQ::addPaged_(idx_t n, const float* x, const idx_t* ids) {
    const size_t totalSize = static_cast<size_t>(n) * getAddElementSize_();
    const bool paged = totalSize > ADD_PAGE_SIZE_ ||
            static_cast<size_t>(n) > ADD_VEC_SIZE_ * 10;
    std::unordered_map<idx_t, size_t> listDeviceMap;
    listDeviceMap.reserve(
            std::min(getAddPagedSize_(n), static_cast<size_t>(this->nlist)));
    auto clearStaging = [&]() {
        for (auto& entry : assignCounts_) {
            for (auto& staging : entry.second) {
                std::vector<uint8_t>().swap(staging.codes);
                std::vector<idx_t>().swap(staging.ids);
            }
        }
        assignCounts_.clear();
    };

    if (paged) {
        size_t tileSize = getAddPagedSize_(n);
        const bool pipelineResidualL1 = byResidual_;
        if (pipelineResidualL1) {
            const bool l1UsesNpu =
                    ivfpqConfig_.useNpuTrain && !centroidsOnHost_.empty();
            auto runL1 = [this, l1UsesNpu](
                                 idx_t num,
                                 const float* xp,
                                 std::vector<idx_t>& out) {
                if (l1UsesNpu) {
                    addL1_(num, xp, out);
                    return;
                }
                const int prevOmp = omp_get_max_threads();
                omp_set_num_threads(1);
                try {
                    addL1_(num, xp, out);
                } catch (...) {
                    omp_set_num_threads(prevOmp);
                    throw;
                }
                omp_set_num_threads(prevOmp);
            };
            size_t i = 0;
            size_t curNum = std::min(tileSize, static_cast<size_t>(n));
            auto assign = std::make_shared<std::vector<idx_t>>(curNum);
            auto l1Future = std::async(
                    std::launch::async, [runL1, curNum, x, assign]() {
                        runL1(static_cast<idx_t>(curNum), x, *assign);
                    });
            l1Future.get();

            while (true) {
                const size_t next = i + curNum;
                const bool hasNext = next < static_cast<size_t>(n);
                std::shared_ptr<std::vector<idx_t>> nextAssign;
                std::future<void> nextL1Future;
                if (hasNext) {
                    const size_t nextNum =
                            std::min(tileSize, static_cast<size_t>(n) - next);
                    nextAssign = std::make_shared<std::vector<idx_t>>(nextNum);
                    nextL1Future = std::async(
                            std::launch::async,
                            [this, runL1, nextNum, x, next, nextAssign]() {
                                runL1(static_cast<idx_t>(nextNum),
                                      x + next * static_cast<size_t>(this->d),
                                      *nextAssign);
                            });
                }

                if (this->verbose) {
                    printf("NpuIndexIVFPQ::add: adding %zu:%zu / %ld\n",
                           i,
                           i + curNum,
                           n);
                }
                try {
                    addImplCore_(
                            static_cast<idx_t>(curNum),
                            x + i * static_cast<size_t>(this->d),
                            ids ? (ids + i) : nullptr,
                            listDeviceMap,
                            assign.get());
                    if (nextL1Future.valid()) {
                        nextL1Future.get();
                    }
                    copyVectorToDevice_(static_cast<idx_t>(curNum));
                    clearStaging();
                } catch (...) {
                    if (nextL1Future.valid()) {
                        nextL1Future.wait();
                    }
                    throw;
                }

                if (!hasNext) {
                    break;
                }
                i = next;
                curNum = nextAssign->size();
                assign = std::move(nextAssign);
            }
        } else {
            for (size_t i = 0; i < static_cast<size_t>(n); i += tileSize) {
                size_t curNum = std::min(tileSize, static_cast<size_t>(n) - i);
                if (this->verbose) {
                    printf("NpuIndexIVFPQ::add: adding %zu:%zu / %ld\n",
                           i,
                           i + curNum,
                           n);
                }
                addImplCore_(
                        static_cast<idx_t>(curNum),
                        x + i * static_cast<size_t>(this->d),
                        ids ? (ids + i) : nullptr,
                        listDeviceMap);
                copyVectorToDevice_(static_cast<idx_t>(curNum));
                clearStaging();
            }
        }
    } else {
        if (this->verbose) {
            printf("NpuIndexIVFPQ::add: adding 0:%ld / %ld\n", n, n);
        }
        addImplCore_(n, x, ids, listDeviceMap);
    }

    // For very large nlist, release the completed input/label buffers before
    // allocating per-list code and label storage. Keep the small fused-op
    // workspace so consecutive adds do not reallocate it.
    if (nlist >= static_cast<idx_t>(LARGE_NLIST_THRESHOLD_)) {
        for (auto& shard : deviceShards_) {
            DeviceScope scope(shard.device);
            shard.index->releaseAddInputBuffers();
        }
    }

    if (!paged) {
        copyVectorToDevice_(n);
        clearStaging();
    }
}

size_t NpuIndexIVFPQ::getAddPagedSize_(idx_t n) const {
    size_t maxNumVecsForPageSize = ADD_PAGE_SIZE_ / getAddElementSize_();
    maxNumVecsForPageSize =
            std::max(maxNumVecsForPageSize, static_cast<size_t>(1));
    const size_t maxNumVecs = static_cast<size_t>(ADD_VEC_SIZE_) * 10;
    return std::min(
            {static_cast<size_t>(n), maxNumVecsForPageSize, maxNumVecs});
}

size_t NpuIndexIVFPQ::getAddElementSize_() const {
    return static_cast<size_t>(pq.M) + sizeof(idx_t);
}

// Core per-tile pipeline. Non-residual L1 and L2 run concurrently; residual
// encoding needs the L1 assignment before L2 can subtract the centroid.
//   addL1_ (coarse assign) [|| addL2_ (PQ encode)] -> distribute into
//   assignCounts_ (host staging) by listId, with optional id-map bookkeeping
//   for delete support. listDeviceMap persists the list route
//   across pages within the current public add call.
void NpuIndexIVFPQ::addImplCore_(
        idx_t n,
        const float* x,
        const idx_t* ids,
        std::unordered_map<idx_t, size_t>& listDeviceMap,
        const std::vector<idx_t>* preassigned) {
    std::vector<idx_t> localAssign;
    const std::vector<idx_t>* assign = preassigned;
    if (assign != nullptr) {
        FAISS_THROW_IF_NOT_MSG(
                byResidual_ && assign->size() == static_cast<size_t>(n),
                "invalid residual IVF assignment");
    } else {
        localAssign.resize(static_cast<size_t>(n));
        assign = &localAssign;
    }
    size_t code_size = pq.M;
    std::vector<uint8_t> pqCodes(static_cast<size_t>(n) * code_size);

    if (byResidual_) {
        if (preassigned == nullptr) {
            addL1_(n, x, localAssign);
        }
        addL2_(n, x, *assign, pqCodes);
    } else {
        // L1 uses the NPU(s), while L2 is CPU/OpenMP. Run them concurrently
        // and wait before staging, which consumes both outputs.
        std::future<void> l1Future;
        const bool l1UsesNpu =
                ivfpqConfig_.useNpuTrain && !centroidsOnHost_.empty();
        if (l1UsesNpu) {
            l1Future = std::async(
                    std::launch::async, [this, n, x, &localAssign]() {
                        addL1_(n, x, localAssign);
                    });
        } else {
            // The fallback L1 path is CPU-based as well; keep it serial to
            // avoid oversubscribing OpenMP workers used by PQ encoding.
            addL1_(n, x, localAssign);
        }
        if (l1Future.valid()) {
            try {
                addL2_(n, x, *assign, pqCodes);
            } catch (...) {
                l1Future.wait();
                throw;
            }
            l1Future.get();
        } else {
            addL2_(n, x, *assign, pqCodes);
        }
    }
    // ---- Distribute codes/ids into per-list host staging ----
    const size_t totalSize = static_cast<size_t>(n);
    const size_t deviceCount = deviceShards_.size();
    const bool replicateData = ivfpqConfig_.replicateData && deviceCount > 1;
    const bool maintainHostIdMap = ivfpqConfig_.maintainHostIdMap;
    std::vector<idx_t> idList;
    std::vector<idx_t> listIdList;
    if (maintainHostIdMap) {
        idList.resize(totalSize);
        listIdList.resize(totalSize);
    }
    std::vector<size_t> deviceForVector(totalSize);
    std::vector<uint32_t> vectorOffsets(totalSize);

    struct BucketState {
        size_t count = 0;
        size_t base = 0;
        AddStaging_* slot = nullptr;
    };
    const size_t expectedBucketCount =
            static_cast<size_t>(this->nlist) * deviceCount;
    std::vector<BucketState> buckets(expectedBucketCount);
    std::vector<size_t> routeByList(
            static_cast<size_t>(this->nlist), deviceCount);
    std::vector<idx_t> touchedLists;
    touchedLists.reserve(std::min(totalSize, static_cast<size_t>(this->nlist)));

    std::lock_guard<std::mutex> lock(addMutex_);
    // Pass 1: resolve each list route once and count its output bucket. The
    // dense route/count arrays remove per-vector hash lookups and growth.
    for (size_t i = 0; i < totalSize; ++i) {
        const idx_t listId = (*assign)[i];
        FAISS_THROW_IF_NOT(listId >= 0 && listId < this->nlist);
        if (maintainHostIdMap) {
            idList[i] = ids[i];
            listIdList[i] = listId;
        }

        const size_t listIdx = static_cast<size_t>(listId);
        size_t deviceIdx = routeByList[listIdx];
        if (deviceIdx == deviceCount) {
            auto routeIt = listDeviceMap.find(listId);
            bool listAlreadyAssigned = routeIt != listDeviceMap.end();
            if (listAlreadyAssigned) {
                deviceIdx = routeIt->second;
            } else {
                listAlreadyAssigned = false;
                if (!replicateData) {
                    auto stagingIt = assignCounts_.find(listId);
                    if (stagingIt != assignCounts_.end()) {
                        const std::vector<AddStaging_>& perDevice =
                                stagingIt->second;
                        for (size_t j = 0; j < deviceCount; ++j) {
                            if (!perDevice[j].ids.empty()) {
                                deviceIdx = j;
                                listAlreadyAssigned = true;
                                break;
                            }
                        }
                    }
                }
                if (!listAlreadyAssigned && !replicateData) {
                    const size_t countOffset = listIdx * deviceCount;
                    // Prefer a deterministic spread when all devices have the
                    // same per-list load, which is common on an empty index.
                    deviceIdx = listIdx % deviceCount;
                    size_t minLoad = deviceAddNumMap_[countOffset + deviceIdx];
                    for (size_t j = 0; j < deviceCount; ++j) {
                        const size_t load = deviceAddNumMap_[countOffset + j];
                        if (load < minLoad) {
                            minLoad = load;
                            deviceIdx = j;
                        }
                    }
                }
                routeIt = listDeviceMap.emplace(listId, deviceIdx).first;
            }
            routeByList[listIdx] = deviceIdx;
            touchedLists.push_back(listId);
        }

        const size_t bucketKey =
                listIdx * deviceCount + (replicateData ? 0 : deviceIdx);
        vectorOffsets[i] = static_cast<uint32_t>(buckets[bucketKey].count++);
        deviceForVector[i] = deviceIdx;
    }
    // Allocate each touched (list, device) bucket exactly once. In replicated
    // mode all device buckets for a list have the same vector count.
    for (idx_t listId : touchedLists) {
        const size_t listIdx = static_cast<size_t>(listId);
        auto stagingIt = assignCounts_.try_emplace(listId, deviceCount).first;
        std::vector<AddStaging_>& perDevice = stagingIt->second;
        const size_t routeDevice = replicateData ? 0 : routeByList[listIdx];
        const size_t listCount =
                buckets[listIdx * deviceCount + routeDevice].count;
        for (size_t deviceIdx = 0; deviceIdx < deviceCount; ++deviceIdx) {
            const size_t bucketKey = listIdx * deviceCount + deviceIdx;
            const size_t count = replicateData
                    ? listCount
                    : (deviceIdx == routeByList[listIdx]
                               ? buckets[bucketKey].count
                               : 0);
            if (count == 0) {
                continue;
            }
            AddStaging_& slot = perDevice[deviceIdx];
            buckets[bucketKey].count = count;
            buckets[bucketKey].base = slot.ids.size();
            slot.ids.resize(slot.ids.size() + count);
            slot.codes.resize(
                    slot.codes.size() + count * static_cast<size_t>(code_size));
        }
    }
    // assignCounts_ may rehash while the exact buckets are created above, so
    // resolve stable slot pointers only after all map insertions are done.
    for (idx_t listId : touchedLists) {
        const size_t listIdx = static_cast<size_t>(listId);
        auto stagingIt = assignCounts_.find(listId);
        std::vector<AddStaging_>& perDevice = stagingIt->second;
        for (size_t deviceIdx = 0; deviceIdx < deviceCount; ++deviceIdx) {
            const size_t bucketKey = listIdx * deviceCount + deviceIdx;
            if (buckets[bucketKey].count != 0) {
                buckets[bucketKey].slot = &perDevice[deviceIdx];
            }
        }
    }
    // Pass 2: write codes and ids directly into their final locations.
    const size_t workerLimit =
            static_cast<size_t>(std::max(1, omp_get_max_threads()));
    const size_t workerCount =
            std::min<size_t>({workerLimit, totalSize, static_cast<size_t>(16)});
    std::vector<std::future<void>> fillWorkers;
    fillWorkers.reserve(workerCount);

    for (size_t worker = 0; worker < workerCount; ++worker) {
        const size_t begin = totalSize * worker / workerCount;
        const size_t end = totalSize * (worker + 1) / workerCount;
        fillWorkers.emplace_back(
                std::async(std::launch::async, [&, worker, begin, end]() {
                    (void)worker;
                    for (size_t i = begin; i < end; ++i) {
                        const size_t listIdx =
                                static_cast<size_t>((*assign)[i]);
                        auto writeBucket = [&](size_t deviceIdx) {
                            const size_t bucketKey =
                                    listIdx * deviceCount + deviceIdx;
                            BucketState& bucket = buckets[bucketKey];
                            AddStaging_& slot = *bucket.slot;
                            const size_t dstIndex =
                                    bucket.base + vectorOffsets[i];
                            std::memcpy(
                                    slot.codes.data() + dstIndex * code_size,
                                    pqCodes.data() + i * code_size,
                                    code_size);
                            slot.ids[dstIndex] = ids[i];
                        };

                        if (replicateData) {
                            for (size_t dev = 0; dev < deviceCount; ++dev) {
                                writeBucket(dev);
                            }
                        } else {
                            writeBucket(deviceForVector[i]);
                        }
                    }
                }));
    }
    std::exception_ptr firstException;
    for (auto& worker : fillWorkers) {
        try {
            worker.get();
        } catch (...) {
            if (!firstException) {
                firstException = std::current_exception();
            }
        }
    }
    if (firstException) {
        std::rethrow_exception(firstException);
    }

    if (maintainHostIdMap) {
        for (size_t i = 0; i < totalSize; ++i) {
            idToDeviceMap_[idList[i]] =
                    deviceIds_[replicateData ? 0 : deviceForVector[i]];
        }
    }

    if (maintainHostIdMap) {
        updateIdMapping_(idList, listIdList);
    } else {
        hostIdMapValid_ = false;
    }
}

// Assign each of the n vectors to its best IVF centroid.
// NPU path (useNpuTrain && centroidsOnHost_ trained): reuses the K-means
// centroids with the fused exact coarse-assignment operator. CPU path uses
// quantizer->assign.
void NpuIndexIVFPQ::addL1_(
        idx_t n,
        const float* x,
        std::vector<idx_t>& assign) {
    if (ivfpqConfig_.useNpuTrain && !centroidsOnHost_.empty()) {
        const size_t deviceCount = deviceShards_.size();
        std::vector<std::future<void>> workers;
        workers.reserve(deviceCount);
        for (size_t deviceIdx = 0; deviceIdx < deviceCount; ++deviceIdx) {
            const idx_t base = n / static_cast<idx_t>(deviceCount);
            const idx_t remainder = n % static_cast<idx_t>(deviceCount);
            const idx_t count =
                    base + (deviceIdx < static_cast<size_t>(remainder) ? 1 : 0);
            const idx_t offset = static_cast<idx_t>(deviceIdx) * base +
                    std::min<idx_t>(static_cast<idx_t>(deviceIdx), remainder);
            if (count == 0) {
                continue;
            }
            workers.emplace_back(std::async(
                    std::launch::async, [&, deviceIdx, count, offset]() {
                        const auto& shard = deviceShards_[deviceIdx];
                        DeviceScope scope(shard.device);
                        std::vector<int64_t> shardAssign(
                                static_cast<size_t>(count));
                        shard.index->assignCentroidOnDevice(
                                count,
                                x + static_cast<size_t>(offset) * d,
                                shardAssign);
                        for (idx_t i = 0; i < count; ++i) {
                            assign[static_cast<size_t>(offset + i)] =
                                    static_cast<idx_t>(
                                            shardAssign[static_cast<size_t>(
                                                    i)]);
                        }
                    }));
        }
        for (auto& worker : workers) {
            worker.get();
        }
    } else {
        quantizer->assign(n, x, assign.data());
    }
}

// Encode each of the n vectors to pq.M PQ code bytes.
void NpuIndexIVFPQ::addL2_(
        idx_t n,
        const float* x,
        const std::vector<idx_t>& assign,
        std::vector<uint8_t>& pqCodes) {
    FAISS_THROW_IF_NOT_MSG(
            pqCodes.size() >= static_cast<size_t>(n) * pq.code_size,
            "PQ code output buffer is too small");
    if (!byResidual_) {
        pq.compute_codes(x, pqCodes.data(), static_cast<size_t>(n));
        return;
    }

    if (!deviceShards_.empty()) {
        auto& shard = deviceShards_.front();
        DeviceScope scope(shard.device);
        if (shard.index->encodeResidualsOnDevice(
                    n, x, assign.data(), pqCodes.data())) {
            return;
        }
    }

    constexpr size_t kResidualChunkVectors = static_cast<size_t>(1) << 20;
    std::vector<float> residuals(
            std::min(static_cast<size_t>(n), kResidualChunkVectors) * this->d);
    size_t done = 0;
    while (done < static_cast<size_t>(n)) {
        const size_t chunk =
                std::min(static_cast<size_t>(n) - done, kResidualChunkVectors);
        quantizer->compute_residual_n(
                static_cast<idx_t>(chunk),
                x + done * static_cast<size_t>(this->d),
                residuals.data(),
                assign.data() + done);
        pq.compute_codes(
                residuals.data(), pqCodes.data() + done * pq.code_size, chunk);
        done += chunk;
    }
}

// Drain the sparse host staging buffer and upload each (device, listId, num)
// batch via IVFPQ::addPQCodes.
void NpuIndexIVFPQ::copyVectorToDevice_(idx_t n) {
    const size_t deviceCount = deviceShards_.size();
    using UploadEntry = std::pair<idx_t, AddStaging_*>;
    std::vector<std::vector<UploadEntry>> stagedByDevice(deviceCount);
    const size_t stagedReserve = assignCounts_.size();
    for (auto& entries : stagedByDevice) {
        entries.reserve(stagedReserve);
    }
    // Build the per-device worklists once. The previous implementation
    // scanned the full sparse assignCounts_ map once per device.
    for (auto& entry : assignCounts_) {
        for (size_t deviceIdx = 0; deviceIdx < deviceCount; ++deviceIdx) {
            AddStaging_& slot = entry.second[deviceIdx];
            if (!slot.ids.empty()) {
                stagedByDevice[deviceIdx].emplace_back(entry.first, &slot);
            }
        }
    }

    auto uploadDevice = [&](size_t deviceIdx) {
        auto& shard = deviceShards_[deviceIdx];
        DeviceScope scope(shard.device);
        std::vector<idx_t> touchedLists;
        touchedLists.reserve(std::min(
                stagedByDevice[deviceIdx].size(),
                static_cast<size_t>(this->nlist)));
        for (const UploadEntry& staged : stagedByDevice[deviceIdx]) {
            const idx_t listId = staged.first;
            AddStaging_& slot = *staged.second;
            const size_t num = slot.ids.size();
            shard.index->addPQCodes(
                    listId, num, slot.codes.data(), slot.ids.data());
            // Replicated and sharded alike: each device task only updates
            // its own slot.  In replicated mode all devices hold identical
            // data, so every slot naturally receives the same count.
            deviceAddNumMap_
                    [static_cast<size_t>(listId) * deviceCount + deviceIdx] +=
                    num;
            touchedLists.push_back(listId);
        }
        shard.index->finalizeAdd(touchedLists);
    };

    if (ivfpqConfig_.replicateData && deviceCount > 1) {
        // Replicated: every device receives the full data set. Serial
        // per-device upload to avoid concurrent device-memory allocation
        // across multiple NPU cards, matching copyFrom's serial policy.
        for (size_t deviceIdx = 0; deviceIdx < deviceCount; ++deviceIdx) {
            uploadDevice(deviceIdx);
        }
    } else {
        // Sharded (or single-device): each device touches disjoint data,
        // so parallel upload is safe.
        std::vector<std::future<void>> uploads;
        uploads.reserve(deviceCount);
        for (size_t deviceIdx = 0; deviceIdx < deviceCount; ++deviceIdx) {
            uploads.emplace_back(std::async(
                    std::launch::async,
                    [&, deviceIdx]() { uploadDevice(deviceIdx); }));
        }
        for (auto& upload : uploads) {
            upload.get();
        }
    }

    this->ntotal += n;
}

// Record (id → listId) for every added vector and maintain the per-list id set
// used by the delete / update path.
void NpuIndexIVFPQ::updateIdMapping_(
        const std::vector<idx_t>& ids,
        const std::vector<idx_t>& listIds) {
    FAISS_ASSERT(ids.size() == listIds.size());
    for (size_t i = 0; i < ids.size(); i++) {
        idToListMap_[ids[i]] = listIds[i];
        listInfos_[listIds[i]].idSet.insert(ids[i]);
    }
}

void NpuIndexIVFPQ::ensureHostIdMap_() {
    std::lock_guard<std::mutex> lock(addMutex_);
    if (hostIdMapValid_) {
        return;
    }

    idToListMap_.clear();
    idToDeviceMap_.clear();
    listInfos_.assign(static_cast<size_t>(nlist), ListInfo_());

    const size_t deviceCount = deviceShards_.size();
    FAISS_THROW_IF_NOT(
            deviceAddNumMap_.size() ==
            static_cast<size_t>(nlist) * deviceCount);
    for (idx_t listId = 0; listId < nlist; ++listId) {
        if (ivfpqConfig_.replicateData && deviceShards_.size() > 1) {
            // Replicated: all devices have identical data; read device 0.
            auto& shard = deviceShards_.front();
            DeviceScope shardScope(shard.device);
            std::vector<idx_t> ids = shard.index->getListIndices(listId);
            FAISS_THROW_IF_NOT_FMT(
                    ids.size() ==
                            deviceAddNumMap_
                                    [static_cast<size_t>(listId) * deviceCount],
                    "host id map rebuild list %ld on device %d: "
                    "expected %zu labels, actual %zu",
                    static_cast<long>(listId),
                    shard.device,
                    deviceAddNumMap_[static_cast<size_t>(listId) * deviceCount],
                    ids.size());
            auto& idSet = listInfos_[static_cast<size_t>(listId)].idSet;
            for (idx_t id : ids) {
                idToListMap_[id] = listId;
                idToDeviceMap_[id] = deviceIds_.front();
                idSet.insert(id);
            }
            continue;
        }

        for (size_t deviceIdx = 0; deviceIdx < deviceCount; ++deviceIdx) {
            const size_t expected = deviceAddNumMap_
                    [static_cast<size_t>(listId) * deviceCount + deviceIdx];
            if (expected == 0) {
                continue;
            }

            auto& shard = deviceShards_[deviceIdx];
            DeviceScope shardScope(shard.device);
            std::vector<idx_t> ids = shard.index->getListIndices(listId);
            FAISS_THROW_IF_NOT_FMT(
                    ids.size() == expected,
                    "host id map rebuild list %ld on device %d: "
                    "expected %zu labels, actual %zu",
                    static_cast<long>(listId),
                    shard.device,
                    expected,
                    ids.size());
            auto& idSet = listInfos_[static_cast<size_t>(listId)].idSet;
            for (idx_t id : ids) {
                idToListMap_[id] = listId;
                idToDeviceMap_[id] = shard.device;
                idSet.insert(id);
            }
        }
    }
    hostIdMapValid_ = true;
}

// Search: extract nprobe, delegate to IVFPQ::search.
void NpuIndexIVFPQ::searchImpl_(
        idx_t n,
        const Half* x,
        int k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params) const {
    FAISS_ASSERT(index_);
    FAISS_ASSERT(is_trained);
    FAISS_ASSERT(n > 0);

    int nprobe = getCurrentNProbe_(params);
    FAISS_THROW_IF_NOT_FMT(
            nprobe > 0 && nprobe <= nlist,
            "NPU IVFPQ requires nprobe in [1, nlist] (nlist=%ld, requested %d)",
            static_cast<long>(nlist),
            nprobe);
    validateNProbe(static_cast<size_t>(nprobe));

    // 空索引（ntotal == 0）：与 CPU IndexIVFPQ / NpuIndexFlat 语义对齐，
    // 返回哨兵值而不是把空倒排表送进设备算子。
    if (this->ntotal == 0) {
        for (idx_t query = 0; query < n; ++query) {
            const size_t offset = static_cast<size_t>(query) * k;
            fillEmptyShardResult(
                    metric_type, k, distances + offset, labels + offset);
        }
        return;
    }

    if (metric_type == faiss::METRIC_INNER_PRODUCT) {
        const size_t queryCount = static_cast<size_t>(n) * d;
        std::vector<Half> queriesHost(queryCount);
        {
            DeviceScope scope(deviceShards_.front().device);
            ACL_VERIFY(aclrtMemcpy(
                    queriesHost.data(),
                    queryCount * sizeof(Half),
                    x,
                    queryCount * sizeof(Half),
                    ACL_MEMCPY_DEVICE_TO_HOST));
        }
        std::vector<float> queriesFp32Host(queryCount);
        halfToFloatArray(
                queriesFp32Host.data(), queriesHost.data(), queryCount);
        std::vector<float> coarseScores(static_cast<size_t>(n) * nprobe);
        std::vector<idx_t> coarseLabels(static_cast<size_t>(n) * nprobe);
        quantizer->search(
                n,
                queriesFp32Host.data(),
                nprobe,
                coarseScores.data(),
                coarseLabels.data());

        SearchParametersIVF preassignedParams;
        preassignedParams.nprobe = nprobe;
        search_preassigned(
                n,
                queriesFp32Host.data(),
                k,
                coarseLabels.data(),
                coarseScores.data(),
                distances,
                labels,
                false,
                &preassignedParams);
        return;
    }

    if (deviceShards_.size() == 1) {
        index_->search(n, x, nprobe, k, distances, labels);
        return;
    }

    if (ivfpqConfig_.replicateData) {
        // A single query cannot be parallelized across replicas.
        if (n == 1) {
            index_->search(n, x, nprobe, k, distances, labels);
            return;
        }

        // ====== Replicated: query parallelism ======
        // Each device holds a full copy of all inverted lists.
        // Partition queries across devices; each runs independent full search.
        const size_t queryCount = static_cast<size_t>(n) * d;
        const size_t queryBytes = queryCount * sizeof(Half);

        // Copy all queries from primary device to host.
        std::vector<Half> queriesHost(queryCount);
        {
            DeviceScope scope(deviceShards_.front().device);
            ACL_VERIFY(aclrtMemcpy(
                    queriesHost.data(),
                    queryBytes,
                    x,
                    queryBytes,
                    ACL_MEMCPY_DEVICE_TO_HOST));
        }

        const size_t devCount = deviceShards_.size();
        const idx_t base = n / static_cast<idx_t>(devCount);
        const idx_t rem = n % static_cast<idx_t>(devCount);

        std::vector<std::future<void>> workers;
        workers.reserve(devCount);
        for (size_t devIdx = 0; devIdx < devCount; ++devIdx) {
            const idx_t offset = base * static_cast<idx_t>(devIdx) +
                    std::min(static_cast<idx_t>(devIdx), rem);
            const idx_t count =
                    base + (static_cast<idx_t>(devIdx) < rem ? 1 : 0);
            if (count <= 0) {
                continue;
            }
            workers.emplace_back(std::async(
                    std::launch::async, [&, devIdx, offset, count]() {
                        const auto& shard = deviceShards_[devIdx];
                        DeviceScope scope(shard.device);
                        aclrtStream stream =
                                shard.resources
                                        ->getDefaultStreamCurrentDevice();

                        // Upload this device's query subset from host to
                        // device.
                        DeviceVector<Half> queryDev(
                                shard.resources.get(),
                                AllocInfo(
                                        AllocType::TemporaryMemoryBuffer,
                                        shard.device,
                                        MemorySpace::Device,
                                        stream));
                        queryDev.resize(static_cast<size_t>(count) * d, stream);
                        ACL_VERIFY(aclrtMemcpy(
                                queryDev.data(),
                                static_cast<size_t>(count) * d * sizeof(Half),
                                queriesHost.data() +
                                        static_cast<size_t>(offset) * d,
                                static_cast<size_t>(count) * d * sizeof(Half),
                                ACL_MEMCPY_HOST_TO_DEVICE));

                        // Full IVFPQ search on device (L1+L2+L3) using the
                        // complete inverted lists.
                        shard.index->search(
                                count,
                                queryDev.data(),
                                nprobe,
                                k,
                                distances + static_cast<size_t>(offset) * k,
                                labels + static_cast<size_t>(offset) * k);
                    }));
        }
        for (auto& w : workers) {
            w.get();
        }
        return;
    }

    const size_t queryCount = static_cast<size_t>(n) * d;
    const size_t queryBytes = queryCount * sizeof(Half);
    std::vector<Half> queriesHost(queryCount);
    {
        DeviceScope scope(deviceShards_.front().device);
        ACL_VERIFY(aclrtMemcpy(
                queriesHost.data(),
                queryBytes,
                x,
                queryBytes,
                ACL_MEMCPY_DEVICE_TO_HOST));
    }
    std::vector<float> queriesFp32Host(queryCount);
    halfToFloatArray(queriesFp32Host.data(), queriesHost.data(), queryCount);

    std::vector<float> coarseDistancesHost(static_cast<size_t>(n) * nprobe);
    std::vector<idx_t> coarseLabelsHost(static_cast<size_t>(n) * nprobe);
    quantizer->search(
            n,
            queriesFp32Host.data(),
            nprobe,
            coarseDistancesHost.data(),
            coarseLabelsHost.data());

    const size_t resultCount = static_cast<size_t>(n) * k;
    std::vector<std::vector<float>> shardDistances(
            deviceShards_.size(), std::vector<float>(resultCount));
    std::vector<std::vector<idx_t>> shardLabels(
            deviceShards_.size(), std::vector<idx_t>(resultCount, -1));
    std::vector<std::future<void>> workers;
    workers.reserve(deviceShards_.size());
    for (size_t deviceIdx = 0; deviceIdx < deviceShards_.size(); ++deviceIdx) {
        workers.emplace_back(std::async(std::launch::async, [&, deviceIdx]() {
            const auto& shard = deviceShards_[deviceIdx];
            DeviceScope scope(shard.device);
            const Half* queries = x;
            std::unique_ptr<DeviceVector<Half>> queryBuffer;
            if (deviceIdx != 0) {
                aclrtStream stream =
                        shard.resources->getDefaultStreamCurrentDevice();
                queryBuffer = std::make_unique<DeviceVector<Half>>(
                        shard.resources.get(),
                        AllocInfo(
                                AllocType::TemporaryMemoryBuffer,
                                shard.device,
                                MemorySpace::Device,
                                stream));
                queryBuffer->resize(queryCount, stream);
                ACL_VERIFY(aclrtMemcpy(
                        queryBuffer->data(),
                        queryBytes,
                        queriesHost.data(),
                        queryBytes,
                        ACL_MEMCPY_HOST_TO_DEVICE));
                queries = queryBuffer->data();
            }

            std::vector<idx_t> filteredLabels;
            std::vector<float> filteredDistances;
            for (idx_t query = 0; query < n; ++query) {
                const size_t coarseOffset = static_cast<size_t>(query) * nprobe;
                const size_t resultOffset = static_cast<size_t>(query) * k;
                filterShardProbes(
                        shard.index.get(),
                        coarseLabelsHost.data() + coarseOffset,
                        coarseDistancesHost.data() + coarseOffset,
                        nprobe,
                        filteredLabels,
                        filteredDistances);
                if (filteredLabels.empty()) {
                    fillEmptyShardResult(
                            metric_type,
                            k,
                            shardDistances[deviceIdx].data() + resultOffset,
                            shardLabels[deviceIdx].data() + resultOffset);
                    continue;
                }
                aclrtStream stream =
                        shard.resources->getDefaultStreamCurrentDevice();
                DeviceVector<float> coarseDistDev(
                        shard.resources.get(),
                        AllocInfo(
                                AllocType::TemporaryMemoryBuffer,
                                shard.device,
                                MemorySpace::Device,
                                stream));
                DeviceVector<idx_t> coarseIdxDev(
                        shard.resources.get(),
                        AllocInfo(
                                AllocType::TemporaryMemoryBuffer,
                                shard.device,
                                MemorySpace::Device,
                                stream));
                const int shardNprobe = static_cast<int>(filteredLabels.size());
                coarseDistDev.resize(shardNprobe, stream);
                coarseIdxDev.resize(shardNprobe, stream);
                ACL_VERIFY(aclrtMemcpy(
                        coarseDistDev.data(),
                        filteredDistances.size() * sizeof(float),
                        filteredDistances.data(),
                        filteredDistances.size() * sizeof(float),
                        ACL_MEMCPY_HOST_TO_DEVICE));
                ACL_VERIFY(aclrtMemcpy(
                        coarseIdxDev.data(),
                        filteredLabels.size() * sizeof(idx_t),
                        filteredLabels.data(),
                        filteredLabels.size() * sizeof(idx_t),
                        ACL_MEMCPY_HOST_TO_DEVICE));
                shard.index->searchPreassigned(
                        1,
                        queries + static_cast<size_t>(query) * d,
                        coarseDistDev.data(),
                        coarseIdxDev.data(),
                        shardNprobe,
                        k,
                        false,
                        shardDistances[deviceIdx].data() + resultOffset,
                        shardLabels[deviceIdx].data() + resultOffset);
            }
        }));
    }
    for (auto& worker : workers) {
        worker.get();
    }
    mergeSearchResults_(shardDistances, shardLabels, n, k, distances, labels);
}

void NpuIndexIVFPQ::mergeSearchResults_(
        const std::vector<std::vector<float>>& shardDistances,
        const std::vector<std::vector<idx_t>>& shardLabels,
        idx_t n,
        int k,
        float* distances,
        idx_t* labels) const {
    FAISS_THROW_IF_NOT_MSG(
            shardDistances.size() == shardLabels.size() &&
                    !shardDistances.empty(),
            "invalid distributed search results");
    const bool maximize = metric_type == faiss::METRIC_INNER_PRODUCT;
    const float emptyDistance = maximize ? std::numeric_limits<float>::lowest()
                                         : std::numeric_limits<float>::max();

#pragma omp parallel for if (n > 100)
    for (idx_t query = 0; query < n; ++query) {
        std::vector<int> positions(shardDistances.size(), 0);
        const size_t offset = static_cast<size_t>(query) * k;
        for (int rank = 0; rank < k; ++rank) {
            size_t bestShard = shardDistances.size();
            float bestDistance = emptyDistance;
            idx_t bestLabel = -1;
            for (size_t shard = 0; shard < shardDistances.size(); ++shard) {
                while (positions[shard] < k) {
                    const size_t pos =
                            offset + static_cast<size_t>(positions[shard]);
                    if (shardLabels[shard][pos] != -1) {
                        break;
                    }
                    ++positions[shard];
                }
                if (positions[shard] >= k) {
                    continue;
                }
                const size_t pos =
                        offset + static_cast<size_t>(positions[shard]);
                const float candidate = shardDistances[shard][pos];
                if (bestShard == shardDistances.size() ||
                    (maximize ? candidate > bestDistance
                              : candidate < bestDistance)) {
                    bestShard = shard;
                    bestDistance = candidate;
                    bestLabel = shardLabels[shard][pos];
                }
            }
            distances[offset + static_cast<size_t>(rank)] = bestDistance;
            labels[offset + static_cast<size_t>(rank)] = bestLabel;
            if (bestShard != shardDistances.size()) {
                ++positions[bestShard];
            }
        }
    }
}

// Search with pre-assigned coarse quantization results (skip L1).
// Converts query data to float16 on device, then invokes
// IVFPQ::searchPreassigned.
void NpuIndexIVFPQ::search_preassigned(
        idx_t n,
        const float* x,
        idx_t k,
        const idx_t* assign,
        const float* centroid_dis,
        float* distances,
        idx_t* labels,
        bool store_pairs,
        const SearchParametersIVF* params,
        IndexIVFStats* stats) const {
    FAISS_THROW_IF_NOT_MSG(stats == nullptr, "IVF stats not supported");
    FAISS_THROW_IF_NOT_MSG(
            !store_pairs,
            "search_preassigned does not currently support store_pairs");
    FAISS_ASSERT(index_);
    FAISS_ASSERT(is_trained);
    FAISS_THROW_IF_NOT_MSG(k > 0, "k must be > 0");

    if (n == 0) {
        return;
    }

    const int nprobe = getCurrentNProbe_(params);
    FAISS_THROW_IF_NOT_FMT(
            nprobe > 0 && nprobe <= nlist,
            "NPU IVFPQ requires nprobe in [1, nlist] (nlist=%ld, requested %d)",
            static_cast<long>(nlist),
            nprobe);
    validateNProbe(static_cast<size_t>(nprobe));

    // 空索引（ntotal == 0）：与 CPU IndexIVFPQ / NpuIndexFlat 语义对齐，
    // 返回哨兵值而不是把空倒排表送进设备算子。
    if (this->ntotal == 0) {
        const int kInt = static_cast<int>(k);
        for (idx_t query = 0; query < n; ++query) {
            const size_t offset = static_cast<size_t>(query) * k;
            fillEmptyShardResult(
                    metric_type, kInt, distances + offset, labels + offset);
        }
        return;
    }

    const bool coarseDistancesAreL2 =
            metric_type == faiss::METRIC_INNER_PRODUCT &&
            quantizer->metric_type == faiss::METRIC_L2;
    if (deviceShards_.size() > 1 && ivfpqConfig_.replicateData) {
        // ====== Replicated: query parallelism ======
        // Each device holds a full copy of all inverted lists.
        // Partition queries across devices; each runs searchPreassigned
        // with all nprobe lists (no filtering needed) in one batch.
        const size_t queryCount = static_cast<size_t>(n) * this->d;
        std::vector<Half> queriesHost(queryCount);
        floatToHalfArray(queriesHost.data(), x, queryCount);

        const size_t devCount = deviceShards_.size();
        const idx_t base = n / static_cast<idx_t>(devCount);
        const idx_t rem = n % static_cast<idx_t>(devCount);

        // Upload coarse data (assign + centroid_dis) once per device.
        std::vector<std::future<void>> workers;
        workers.reserve(devCount);
        for (size_t devIdx = 0; devIdx < devCount; ++devIdx) {
            const idx_t offset = base * static_cast<idx_t>(devIdx) +
                    std::min(static_cast<idx_t>(devIdx), rem);
            const idx_t count =
                    base + (static_cast<idx_t>(devIdx) < rem ? 1 : 0);
            if (count <= 0) {
                continue;
            }
            workers.emplace_back(std::async(
                    std::launch::async, [&, devIdx, offset, count, nprobe]() {
                        const auto& shard = deviceShards_[devIdx];
                        DeviceScope scope(shard.device);
                        aclrtStream stream =
                                shard.resources
                                        ->getDefaultStreamCurrentDevice();

                        // Upload query subset to device.
                        DeviceVector<Half> queriesDev(
                                shard.resources.get(),
                                AllocInfo(
                                        AllocType::TemporaryMemoryBuffer,
                                        shard.device,
                                        MemorySpace::Device,
                                        stream));
                        queriesDev.resize(
                                static_cast<size_t>(count) * this->d, stream);
                        ACL_VERIFY(aclrtMemcpy(
                                queriesDev.data(),
                                static_cast<size_t>(count) * this->d *
                                        sizeof(Half),
                                queriesHost.data() +
                                        static_cast<size_t>(offset) *
                                                static_cast<size_t>(this->d),
                                static_cast<size_t>(count) * this->d *
                                        sizeof(Half),
                                ACL_MEMCPY_HOST_TO_DEVICE));

                        // Upload coarse distances and indices for this query
                        // subset.
                        DeviceVector<float> coarseDistDev(
                                shard.resources.get(),
                                AllocInfo(
                                        AllocType::TemporaryMemoryBuffer,
                                        shard.device,
                                        MemorySpace::Device,
                                        stream));
                        DeviceVector<idx_t> coarseIdxDev(
                                shard.resources.get(),
                                AllocInfo(
                                        AllocType::TemporaryMemoryBuffer,
                                        shard.device,
                                        MemorySpace::Device,
                                        stream));
                        const size_t coarseOffset =
                                static_cast<size_t>(offset) *
                                static_cast<size_t>(nprobe);
                        coarseDistDev.resize(
                                static_cast<size_t>(count) *
                                        static_cast<size_t>(nprobe),
                                stream);
                        coarseIdxDev.resize(
                                static_cast<size_t>(count) *
                                        static_cast<size_t>(nprobe),
                                stream);
                        ACL_VERIFY(aclrtMemcpy(
                                coarseDistDev.data(),
                                static_cast<size_t>(count) *
                                        static_cast<size_t>(nprobe) *
                                        sizeof(float),
                                centroid_dis + coarseOffset,
                                static_cast<size_t>(count) *
                                        static_cast<size_t>(nprobe) *
                                        sizeof(float),
                                ACL_MEMCPY_HOST_TO_DEVICE));
                        ACL_VERIFY(aclrtMemcpy(
                                coarseIdxDev.data(),
                                static_cast<size_t>(count) *
                                        static_cast<size_t>(nprobe) *
                                        sizeof(idx_t),
                                assign + coarseOffset,
                                static_cast<size_t>(count) *
                                        static_cast<size_t>(nprobe) *
                                        sizeof(idx_t),
                                ACL_MEMCPY_HOST_TO_DEVICE));

                        // Batch searchPreassigned on this device (all lists are
                        // present).
                        shard.index->searchPreassigned(
                                count,
                                queriesDev.data(),
                                coarseDistDev.data(),
                                coarseIdxDev.data(),
                                nprobe,
                                static_cast<int>(k),
                                coarseDistancesAreL2,
                                distances +
                                        static_cast<size_t>(offset) *
                                                static_cast<size_t>(k),
                                labels +
                                        static_cast<size_t>(offset) *
                                                static_cast<size_t>(k));
                    }));
        }
        for (auto& w : workers) {
            w.get();
        }
        return;
    }
    if (deviceShards_.size() > 1) {
        const size_t queryCount = static_cast<size_t>(n) * this->d;
        const size_t queryBytes = queryCount * sizeof(Half);
        const size_t resultCount = static_cast<size_t>(n) * k;
        std::vector<Half> queriesHost(queryCount);
        floatToHalfArray(queriesHost.data(), x, queryCount);

        std::vector<std::vector<float>> shardDistances(
                deviceShards_.size(), std::vector<float>(resultCount));
        std::vector<std::vector<idx_t>> shardLabels(
                deviceShards_.size(), std::vector<idx_t>(resultCount, -1));
        std::vector<std::future<void>> workers;
        workers.reserve(deviceShards_.size());
        for (size_t deviceIdx = 0; deviceIdx < deviceShards_.size();
             ++deviceIdx) {
            workers.emplace_back(
                    std::async(std::launch::async, [&, deviceIdx]() {
                        const auto& shard = deviceShards_[deviceIdx];
                        DeviceScope scope(shard.device);
                        aclrtStream stream =
                                shard.resources
                                        ->getDefaultStreamCurrentDevice();
                        DeviceVector<Half> queriesDev(
                                shard.resources.get(),
                                AllocInfo(
                                        AllocType::TemporaryMemoryBuffer,
                                        shard.device,
                                        MemorySpace::Device,
                                        stream));
                        queriesDev.resize(queryCount, stream);
                        ACL_VERIFY(aclrtMemcpy(
                                queriesDev.data(),
                                queryBytes,
                                queriesHost.data(),
                                queryBytes,
                                ACL_MEMCPY_HOST_TO_DEVICE));
                        std::vector<idx_t> filteredLabels;
                        std::vector<float> filteredDistances;
                        for (idx_t query = 0; query < n; ++query) {
                            const size_t coarseOffset =
                                    static_cast<size_t>(query) * nprobe;
                            const size_t resultOffset =
                                    static_cast<size_t>(query) *
                                    static_cast<size_t>(k);
                            filterShardProbes(
                                    shard.index.get(),
                                    assign + coarseOffset,
                                    centroid_dis + coarseOffset,
                                    nprobe,
                                    filteredLabels,
                                    filteredDistances);
                            if (filteredLabels.empty()) {
                                fillEmptyShardResult(
                                        metric_type,
                                        static_cast<int>(k),
                                        shardDistances[deviceIdx].data() +
                                                resultOffset,
                                        shardLabels[deviceIdx].data() +
                                                resultOffset);
                                continue;
                            }
                            DeviceVector<float> coarseDistDev(
                                    shard.resources.get(),
                                    AllocInfo(
                                            AllocType::TemporaryMemoryBuffer,
                                            shard.device,
                                            MemorySpace::Device,
                                            stream));
                            DeviceVector<idx_t> coarseIdxDev(
                                    shard.resources.get(),
                                    AllocInfo(
                                            AllocType::TemporaryMemoryBuffer,
                                            shard.device,
                                            MemorySpace::Device,
                                            stream));
                            const int shardNprobe =
                                    static_cast<int>(filteredLabels.size());
                            coarseDistDev.resize(shardNprobe, stream);
                            coarseIdxDev.resize(shardNprobe, stream);
                            ACL_VERIFY(aclrtMemcpy(
                                    coarseDistDev.data(),
                                    filteredDistances.size() * sizeof(float),
                                    filteredDistances.data(),
                                    filteredDistances.size() * sizeof(float),
                                    ACL_MEMCPY_HOST_TO_DEVICE));
                            ACL_VERIFY(aclrtMemcpy(
                                    coarseIdxDev.data(),
                                    filteredLabels.size() * sizeof(idx_t),
                                    filteredLabels.data(),
                                    filteredLabels.size() * sizeof(idx_t),
                                    ACL_MEMCPY_HOST_TO_DEVICE));
                            shard.index->searchPreassigned(
                                    1,
                                    queriesDev.data() +
                                            static_cast<size_t>(query) *
                                                    this->d,
                                    coarseDistDev.data(),
                                    coarseIdxDev.data(),
                                    shardNprobe,
                                    static_cast<int>(k),
                                    coarseDistancesAreL2,
                                    shardDistances[deviceIdx].data() +
                                            resultOffset,
                                    shardLabels[deviceIdx].data() +
                                            resultOffset);
                        }
                    }));
        }
        for (auto& worker : workers) {
            worker.get();
        }
        mergeSearchResults_(
                shardDistances,
                shardLabels,
                n,
                static_cast<int>(k),
                distances,
                labels);
        return;
    }

    DeviceScope scope(config_.device);

    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();

    size_t queryCount = static_cast<size_t>(n) * this->d;
    size_t queryBytes = queryCount * sizeof(Half);
    DeviceVector<Half> queriesDev(
            resources_.get(),
            AllocInfo(
                    AllocType::TemporaryMemoryBuffer,
                    getDevice(),
                    MemorySpace::Device,
                    stream));
    queriesDev.resize(queryCount, stream);
    std::vector<Half> queriesHost(queryCount);
    floatToHalfArray(queriesHost.data(), x, queryCount);
    ACL_VERIFY(aclrtMemcpy(
            queriesDev.data(),
            queryBytes,
            queriesHost.data(),
            queryBytes,
            ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_VERIFY(aclrtSynchronizeStream(stream));

    // Copy pre-assigned coarse distances and indices to device.
    size_t coarseDistBytes = static_cast<size_t>(n) * nprobe * sizeof(float);
    size_t coarseIdxBytes = static_cast<size_t>(n) * nprobe * sizeof(idx_t);
    DeviceVector<float> coarseDistDev(
            resources_.get(),
            AllocInfo(
                    AllocType::TemporaryMemoryBuffer,
                    getDevice(),
                    MemorySpace::Device,
                    stream));
    coarseDistDev.resize(coarseDistBytes / sizeof(float), stream);
    DeviceVector<idx_t> coarseIdxDev(
            resources_.get(),
            AllocInfo(
                    AllocType::TemporaryMemoryBuffer,
                    getDevice(),
                    MemorySpace::Device,
                    stream));
    coarseIdxDev.resize(coarseIdxBytes / sizeof(idx_t), stream);

    ACL_VERIFY(aclrtMemcpy(
            coarseDistDev.data(),
            coarseDistBytes,
            centroid_dis,
            coarseDistBytes,
            ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_VERIFY(aclrtMemcpy(
            coarseIdxDev.data(),
            coarseIdxBytes,
            assign,
            coarseIdxBytes,
            ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_VERIFY(aclrtSynchronizeStream(stream));

    // Run L2+L3 search with the pre-assigned coarse results.
    index_->searchPreassigned(
            n,
            queriesDev.data(),
            coarseDistDev.data(),
            coarseIdxDev.data(),
            nprobe,
            k,
            coarseDistancesAreL2,
            distances,
            labels);
}

} // namespace npu
} // namespace faiss
