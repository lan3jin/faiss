/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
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

#include <faiss/IndexBinaryFlat.h>
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVF.h>
#include <faiss/IndexIVFPQ.h>
#include <faiss/IndexIVFRaBitQ.h>
#include <faiss/IndexPreTransform.h>
#include <faiss/IndexReplicas.h>
#include <faiss/IndexShards.h>
#include <faiss/MetaIndexes.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/npu/NpuCloner.h>
#include <faiss/npu/NpuIndexBinaryFlat.h>
#include <faiss/npu/NpuIndexCagra.h>
#include <faiss/npu/NpuIndexFlat.h>
#include <faiss/npu/NpuIndexIVFPQ.h>
#include <faiss/npu/NpuIndexIVFRaBitQ.h>
#include <faiss/npu/NpuResources.h>
#include <faiss/npu/utils/NpuLog.h>
#include <faiss/npu/utils/NpuLogCfg.h>
#include <memory>
#include <string>

namespace faiss {
namespace npu {

/**********************************************************
 * Cloning to CPU
 **********************************************************/

void ToCPUCloner::merge_index(Index* dst, Index* src, bool successive_ids) {
    if (auto ifl = dynamic_cast<IndexFlat*>(dst)) {
        auto ifl2 = dynamic_cast<const IndexFlat*>(src);
        FAISS_ASSERT(ifl2);
        FAISS_ASSERT(successive_ids);
        ifl->add(ifl2->ntotal, ifl2->get_xb());
    } else if (auto ifl = dynamic_cast<IndexIVFPQ*>(dst)) {
        auto ifl2 = dynamic_cast<IndexIVFPQ*>(src);
        FAISS_ASSERT(ifl2);
        ifl->merge_from(*ifl2, successive_ids ? ifl->ntotal : 0);
    } else {
        FAISS_ASSERT(!"merging not implemented for this type of class");
    }
}

Index* ToCPUCloner::clone_Index(const Index* index) {
    if (auto ifl = dynamic_cast<const NpuIndexFlat*>(index)) {
        IndexFlat* res = nullptr;
        if (ifl->metric_type == faiss::METRIC_L2) {
            res = new IndexFlatL2(ifl->d);
        } else if (ifl->metric_type == faiss::METRIC_INNER_PRODUCT) {
            res = new IndexFlatIP(ifl->d);
        } else {
            // Fallback to base IndexFlat for other metric types
            res = new IndexFlat(ifl->d, ifl->metric_type);
        }
        ifl->copyTo(res);
        return res;
    } else if (auto cagra = dynamic_cast<const NpuIndexCagra*>(index)) {
        auto res = std::make_unique<IndexHNSWCagra>();
        cagra->copyTo(res.get());
        return res.release();
    } else if (auto ipq = dynamic_cast<const NpuIndexIVFPQ*>(index)) {
        IndexIVFPQ* res = new IndexIVFPQ();
        ipq->copyTo(res);
        return res;
    } else if (auto irb = dynamic_cast<const NpuIndexIVFRaBitQ*>(index)) {
        IndexIVFRaBitQ* res = new IndexIVFRaBitQ();
        irb->copyTo(res);
        return res;
    } else if (auto ish = dynamic_cast<const IndexShards*>(index)) {
        int nshard = ish->count();
        FAISS_ASSERT(nshard > 0);
        Index* res = clone_Index(ish->at(0));
        for (int i = 1; i < ish->count(); i++) {
            Index* res_i = clone_Index(ish->at(i));
            merge_index(res, res_i, ish->successive_ids);
            delete res_i;
        }
        return res;
    } else if (auto ipr = dynamic_cast<const IndexReplicas*>(index)) {
        // just clone one of the replicas
        FAISS_ASSERT(ipr->count() > 0);
        return clone_Index(ipr->at(0));
    } else {
        return Cloner::clone_Index(index);
    }
}

faiss::Index* index_npu_to_cpu(const faiss::Index* npu_index) {
    ToCPUCloner cl;
    return cl.clone_Index(npu_index);
}

/**********************************************************
 * Cloning to 1 NPU
 **********************************************************/

ToNpuCloner::ToNpuCloner(
        NpuResourcesProvider* prov,
        int device,
        const NpuClonerOptions& options)
        : NpuClonerOptions(options), provider(prov), device(device) {}

Index* ToNpuCloner::clone_Index(const Index* index) {
    if (auto ifl = dynamic_cast<const IndexFlat*>(index)) {
        NpuIndexFlatConfig config;
        config.device = device;
        config.log = log;
        config.storageType = static_cast<NpuFlatStorageType>(storageType);
        FAISS_THROW_IF_NOT_MSG(
                config.storageType != NpuFlatStorageInt8,
                "NPU cloner cannot build an INT8 Flat index from a float "
                "IndexFlat; create NpuIndexFlat with NpuFlatStorageInt8 and "
                "call add_ex/search_ex with externally quantized int8 data");
        return new NpuIndexFlat(provider->getResources(), ifl, config);
    } else if (auto cagra = dynamic_cast<const IndexHNSWCagra*>(index)) {
        if (verbose) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_VERBOSE,
                    log.mask,
                    "IndexHNSWCagra size %lld dim=%d -> NpuIndexCagra "
                    "device=%d",
                    static_cast<long long>(cagra->ntotal),
                    cagra->d,
                    device);
        }
        NpuIndexCagraConfig config;
        config.device = device;
        config.log = log;
        config.verbose = verbose;
        return new NpuIndexCagra(provider->getResources(), cagra, config);
    } else if (auto ipq = dynamic_cast<const faiss::IndexIVFPQ*>(index)) {
        if (verbose) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_VERBOSE,
                    log.mask,
                    "IndexIVFPQ size %ld -> NpuIndexIVFPQ "
                    "indicesOptions=%d useFloat16=%d reserveVecs=%ld",
                    ipq->ntotal,
                    indicesOptions,
                    useFloat16,
                    reserveVecs);
        }
        NpuIndexIVFPQConfig config;
        config.device = device;
        config.log = log;
        config.useFloat16LookupTables = useFloat16;

        NpuIndexIVFPQ* res = new NpuIndexIVFPQ(provider, ipq, config);

        if (reserveVecs > 0 && ipq->ntotal == 0) {
            res->reserveMemory(reserveVecs);
        }

        return res;
    } else if (auto irb = dynamic_cast<const faiss::IndexIVFRaBitQ*>(index)) {
        if (verbose) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_VERBOSE,
                    log.mask,
                    "IndexIVFRaBitQ size %ld -> NpuIndexIVFRaBitQ",
                    irb->ntotal);
        }
        NpuIndexIVFRaBitQConfig config;
        config.device = device;
        config.log = log;
        // CPU codes are already in the final space. Do not rotate again.
        config.useRandomOrthogonalMatrix = false;
        return new NpuIndexIVFRaBitQ(provider, irb, config);
    } else {
        auto index_idmap = dynamic_cast<const IndexIDMap*>(index);
        auto index_pt = dynamic_cast<const IndexPreTransform*>(index);
        if (index_idmap || index_pt) {
            return Cloner::clone_Index(index);
        }
        FAISS_THROW_MSG("This index type is not implemented on NPU.");
    }
}

faiss::Index* index_cpu_to_npu(
        NpuResourcesProvider* provider,
        int device,
        const faiss::Index* index,
        const NpuClonerOptions* options) {
    NpuClonerOptions defaults;
    ToNpuCloner cl(provider, device, options ? *options : defaults);
    return cl.clone_Index(index);
}

/**********************************************************
 * Cloning to multiple NPUs
 **********************************************************/

ToNpuClonerMultiple::ToNpuClonerMultiple(
        const std::vector<NpuResourcesProvider*>& providers,
        const std::vector<int>& devices,
        const NpuMultipleClonerOptions& options)
        : NpuMultipleClonerOptions(options) {
    FAISS_THROW_IF_NOT(providers.size() == devices.size());
    for (size_t i = 0; i < providers.size(); i++) {
        sub_cloners.emplace_back(providers[i], devices[i], options);
    }
}

ToNpuClonerMultiple::ToNpuClonerMultiple(
        const std::vector<ToNpuCloner>& sub_cloners,
        const NpuMultipleClonerOptions& options)
        : NpuMultipleClonerOptions(options), sub_cloners(sub_cloners) {
    for (auto& sub_cloner : this->sub_cloners) {
        sub_cloner.log = log;
    }
}

void ToNpuClonerMultiple::copy_ivf_shard(
        const IndexIVF* index_ivf,
        IndexIVF* idx2,
        idx_t n,
        idx_t i) {
    if (shard_type == 2) {
        idx_t i0 = i * index_ivf->ntotal / n;
        idx_t i1 = (i + 1) * index_ivf->ntotal / n;
        index_ivf->copy_subset_to(
                *idx2, InvertedLists::SUBSET_TYPE_ID_RANGE, i0, i1);
        FAISS_ASSERT(idx2->ntotal == i1 - i0);
    } else if (shard_type == 1) {
        index_ivf->copy_subset_to(
                *idx2, InvertedLists::SUBSET_TYPE_ID_MOD, n, i);
    } else if (shard_type == 4) {
        idx_t i0 = i * index_ivf->nlist / n;
        idx_t i1 = (i + 1) * index_ivf->nlist / n;
        index_ivf->copy_subset_to(
                *idx2, InvertedLists::SUBSET_TYPE_INVLIST, i0, i1);
    } else {
        FAISS_THROW_FMT("shard_type %d not implemented", shard_type);
    }
}

Index* ToNpuClonerMultiple::clone_Index_to_shards(const Index* index) {
    idx_t n = sub_cloners.size();

    auto index_ivfpq = dynamic_cast<const faiss::IndexIVFPQ*>(index);
    auto index_flat = dynamic_cast<const faiss::IndexFlat*>(index);
    FAISS_THROW_IF_NOT_MSG(
            index_ivfpq || index_flat,
            "IndexShards implemented only for IndexFlat and IndexIVFPQ");

    const Index* quantizer = nullptr;
    std::unique_ptr<Index> new_quantizer;
    auto index_ivf = dynamic_cast<const IndexIVF*>(index);
    if (index_ivf) {
        quantizer = index_ivf->quantizer;
    }

    std::vector<faiss::Index*> shards(n);

    for (idx_t i = 0; i < n; i++) {
        if (reserveVecs) {
            sub_cloners[i].reserveVecs = (reserveVecs + n - 1) / n;
        }
        if (index_ivfpq) {
            faiss::IndexIVFPQ idx2(
                    const_cast<Index*>(quantizer),
                    index_ivfpq->d,
                    index_ivfpq->nlist,
                    index_ivfpq->pq.M,
                    index_ivfpq->pq.nbits);
            idx2.metric_type = index_ivfpq->metric_type;
            idx2.pq = index_ivfpq->pq;
            idx2.nprobe = index_ivfpq->nprobe;
            idx2.use_precomputed_table = 0;
            idx2.is_trained = index->is_trained;
            copy_ivf_shard(index_ivfpq, &idx2, n, i);
            shards[i] = sub_cloners[i].clone_Index(&idx2);
        } else if (index_flat) {
            faiss::IndexFlat idx2(index->d, index->metric_type);
            shards[i] = sub_cloners[i].clone_Index(&idx2);
            if (index->ntotal > 0) {
                idx_t i0 = index->ntotal * i / n;
                idx_t i1 = index->ntotal * (i + 1) / n;
                shards[i]->add(i1 - i0, index_flat->get_xb() + i0 * index->d);
            }
        }
    }

    bool successive_ids = index_flat != nullptr;
    faiss::IndexShards* res =
            new faiss::IndexShards(index->d, true, successive_ids);
    res->own_indices = true;

    for (int i = 0; i < n; i++) {
        res->add_shard(shards[i]);
    }
    FAISS_ASSERT(index->ntotal == res->ntotal);
    return res;
}

Index* ToNpuClonerMultiple::clone_Index(const Index* index) {
    idx_t n = sub_cloners.size();
    if (n == 1) {
        return sub_cloners[0].clone_Index(index);
    }

    // For IndexIVFPQ:
    //   shard=true  → replicateData=false,
    //                 inverted lists sharded across devices.
    //   shard=false → replicateData=true,
    //                 full copy on every device.
    if (auto ipq = dynamic_cast<const faiss::IndexIVFPQ*>(index)) {
        NpuIndexIVFPQConfig config;
        config.device = sub_cloners.front().device;
        for (const auto& sub : sub_cloners) {
            config.deviceList.push_back(sub.device);
        }
        config.log = log;
        config.replicateData = !shard;
        config.useFloat16LookupTables = useFloat16;

        auto* res = new NpuIndexIVFPQ(sub_cloners[0].provider, ipq, config);

        if (reserveVecs > 0 && ipq->ntotal == 0) {
            res->reserveMemory(reserveVecs);
        }

        if (verbose) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_VERBOSE,
                    log.mask,
                    "IndexIVFPQ -> NpuIndexIVFPQ multi-device [%s], "
                    "ntotal=%ld",
                    [&config]() {
                        std::string devices;
                        for (size_t i = 0; i < config.deviceList.size(); ++i) {
                            if (i > 0) {
                                devices += ", ";
                            }
                            devices += std::to_string(config.deviceList[i]);
                        }
                        return devices;
                    }()
                            .c_str(),
                    res->ntotal);
        }

        return res;
    }

    if (auto irb = dynamic_cast<const faiss::IndexIVFRaBitQ*>(index)) {
        NpuIndexIVFRaBitQConfig config;
        config.device = sub_cloners.front().device;
        for (const auto& sub : sub_cloners) {
            config.deviceList.push_back(sub.device);
        }
        config.log = log;
        config.replicateData = !shard;
        // CPU codes are already in the final space. Do not rotate again.
        config.useRandomOrthogonalMatrix = false;
        auto* res = new NpuIndexIVFRaBitQ(sub_cloners[0].provider, irb, config);
        if (verbose) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_VERBOSE,
                    log.mask,
                    "IndexIVFRaBitQ -> NpuIndexIVFRaBitQ multi-device, "
                    "ntotal=%ld",
                    res->ntotal);
        }
        return res;
    }

    if (dynamic_cast<const IndexFlat*>(index)) {
        if (!shard) {
            IndexReplicas* res = new IndexReplicas();
            for (auto& sub_cloner : sub_cloners) {
                res->addIndex(sub_cloner.clone_Index(index));
            }
            res->own_indices = true;
            return res;
        } else {
            return clone_Index_to_shards(index);
        }
    } else {
        return Cloner::clone_Index(index);
    }
}

faiss::Index* index_cpu_to_npu_multiple(
        std::vector<NpuResourcesProvider*>& providers,
        std::vector<int>& devices,
        const faiss::Index* index,
        const NpuMultipleClonerOptions* options) {
    NpuMultipleClonerOptions defaults;
    ToNpuClonerMultiple cl(providers, devices, options ? *options : defaults);
    return cl.clone_Index(index);
}

/**********************************************************
 * Cloning binary indexes
 **********************************************************/

faiss::IndexBinary* index_binary_npu_to_cpu(
        const faiss::IndexBinary* npu_index) {
    if (auto ibf = dynamic_cast<const NpuIndexBinaryFlat*>(npu_index)) {
        // Construct with d so that IndexBinary::code_size (= d / 8) is set;
        // copyTo() only fills d, ntotal and xb.
        IndexBinaryFlat* res = new IndexBinaryFlat(ibf->d);
        ibf->copyTo(res);
        return res;
    }
    FAISS_THROW_MSG("cannot clone this type of index");
}

faiss::IndexBinary* index_binary_cpu_to_npu(
        NpuResourcesProvider* provider,
        int device,
        const faiss::IndexBinary* index,
        const NpuClonerOptions* options) {
    if (auto ibf = dynamic_cast<const IndexBinaryFlat*>(index)) {
        NpuIndexBinaryFlatConfig config;
        config.device = device;
        config.log = options ? options->log : cfg;
        return new NpuIndexBinaryFlat(provider, ibf, config);
    }
    FAISS_THROW_MSG("cannot clone this type of index");
}

} // namespace npu
} // namespace faiss
