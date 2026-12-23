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

#include <faiss/npu/NpuCloner.h>
#include <faiss/npu/NpuIndexFlat.h>
#include <faiss/npu/NpuIndexIVF.h>
#include <faiss/npu/NpuResources.h>

#include <faiss/IndexFlat.h>
#include <faiss/IndexIVF.h>
#include <faiss/clone_index.h>
#include <faiss/impl/FaissAssert.h>

namespace faiss {
namespace npu {

// Construct an empty IVF index (no coarse quantizer provided).
NpuIndexIVF::NpuIndexIVF(
        NpuResourcesProvider* provider,
        int dims,
        faiss::MetricType metric,
        float metricArg,
        idx_t nlist,
        NpuIndexIVFConfig config)
        : NpuIndex(provider->getResources(), dims, metric, metricArg, config),
          IndexIVFInterface(nullptr, nlist),
          ivfConfig_(config) {
    init_();
}

// Construct an IVF index with a user-provided coarse quantizer.
NpuIndexIVF::NpuIndexIVF(
        NpuResourcesProvider* provider,
        Index* coarseQuantizer,
        int dims,
        faiss::MetricType metric,
        float metricArg,
        idx_t nlist,
        NpuIndexIVFConfig config)
        : NpuIndex(provider->getResources(), dims, metric, metricArg, config),
          IndexIVFInterface(coarseQuantizer, nlist),
          ivfConfig_(config) {
    FAISS_THROW_IF_NOT_MSG(
            quantizer, "expecting a coarse quantizer object; none provided");

    own_fields = false;

    init_();
}

NpuIndexIVF::~NpuIndexIVF() {}

// Shared initialization: validate nlist, create a CPU quantizer if needed.
void NpuIndexIVF::init_() {
    FAISS_THROW_IF_NOT_MSG(nlist > 0, "nlist must be > 0");

    if (metric_type == faiss::METRIC_INNER_PRODUCT) {
        cp.spherical = true;
    }

    cp.niter = 10;
    cp.verbose = verbose;

    if (quantizer) {
        is_trained = quantizer->is_trained && quantizer->ntotal == nlist;
    } else {
        is_trained = false;

        // Use CPU coarse quantizer for training (IndexSDK pattern).
        // NPU-based quantizer (NpuIndexFlatL2) requires the
        // aclnnFaissTopkFlatCpu operator, which is not yet deployed. The CPU
        // quantizer avoids this dependency and runs clustering entirely on
        // host.
        if (metric_type == faiss::METRIC_L2) {
            quantizer = new faiss::IndexFlatL2(d);
        } else if (metric_type == faiss::METRIC_INNER_PRODUCT) {
            quantizer = new faiss::IndexFlatIP(d);
        } else {
            FAISS_THROW_FMT("unsupported metric type %d", (int)metric_type);
        }

        own_fields = true;
    }

    verifyIVFSettings_();
}

// Validate IVF configuration settings.
void NpuIndexIVF::verifyIVFSettings_() const {
    FAISS_THROW_IF_NOT(quantizer);
    FAISS_THROW_IF_NOT(d == quantizer->d);

    if (is_trained) {
        FAISS_THROW_IF_NOT(quantizer->is_trained);
        FAISS_THROW_IF_NOT_FMT(
                quantizer->ntotal == nlist,
                "IVF nlist count (%zu) does not match trained coarse quantizer size (%zu)",
                nlist,
                quantizer->ntotal);
    } else {
        FAISS_THROW_IF_NOT(ntotal == 0);
    }
}

// Copy data from a CPU IndexIVF: clone the coarse quantizer and metadata.
void NpuIndexIVF::copyFrom(const faiss::IndexIVF* index) {
    NpuIndex::copyFrom(index);

    FAISS_ASSERT(index->nlist > 0);
    nlist = index->nlist;

    nprobe = index->nprobe;

    if (own_fields) {
        delete quantizer;
    }
    quantizer = nullptr;

    FAISS_THROW_IF_NOT(index->quantizer);

    if (!isNpuIndex(index->quantizer)) {
        NpuResourcesProviderFromInstance pfi(getResources());

        if (ivfConfig_.allowCpuCoarseQuantizer) {
            Cloner cpuCloner;
            quantizer = cpuCloner.clone_Index(index->quantizer);
        } else {
            try {
                NpuClonerOptions options;
                auto cloner = ToNpuCloner(&pfi, ivfConfig_.device, options);
                quantizer = cloner.clone_Index(index->quantizer);
            } catch (const std::exception& e) {
                if (strstr(e.what(), "not implemented on NPU")) {
                    FAISS_THROW_MSG(
                            "This index type is not implemented on "
                            "NPU and allowCpuCoarseQuantizer is set to false. "
                            "Please set the flag to true to allow the CPU "
                            "fallback in cloning.");
                } else {
                    throw;
                }
            }
        }
        own_fields = true;
    } else {
        FAISS_THROW_MSG(
                "NpuIndexIVF::copyFrom: copying a CPU IVF index to NPU "
                "that already contains a NPU coarse (level 1) quantizer "
                "is not currently supported");
    }

    FAISS_ASSERT(is_trained == index->is_trained);
    FAISS_ASSERT(ntotal == index->ntotal);
    FAISS_ASSERT(nlist == index->nlist);
    FAISS_ASSERT(quantizer->is_trained == index->quantizer->is_trained);
    FAISS_ASSERT(quantizer->ntotal == index->quantizer->ntotal);

    verifyIVFSettings_();
}

// Copy data to a CPU IndexIVF: clone the coarse quantizer back to CPU.
void NpuIndexIVF::copyTo(faiss::IndexIVF* index) const {
    NpuIndex::copyTo(index);

    index->nlist = nlist;
    index->nprobe = nprobe;

    FAISS_ASSERT(quantizer);
    if (index->own_fields) {
        delete index->quantizer;
        index->quantizer = nullptr;
    }

    index->quantizer = index_npu_to_cpu(quantizer);
    FAISS_THROW_IF_NOT(index->quantizer);

    FAISS_ASSERT(
            index->quantizer->is_trained == quantizer->is_trained &&
            index->quantizer->is_trained == is_trained);
    FAISS_ASSERT(index->quantizer->ntotal == quantizer->ntotal);

    index->own_fields = true;
    index->quantizer_trains_alone = 0;
    index->cp = this->cp;
    index->make_direct_map(false);
}

idx_t NpuIndexIVF::getNumLists() const {
    return nlist;
}

// Return the number of vectors in a given list (delegated to baseIndex_).
idx_t NpuIndexIVF::getListLength(idx_t listId) const {
    FAISS_ASSERT(baseIndex_);
    return baseIndex_->getListLength(listId);
}

// Return raw vector data for a given list (delegated to baseIndex_).
std::vector<uint8_t> NpuIndexIVF::getListVectorData(
        idx_t listId,
        bool npuFormat) const {
    FAISS_ASSERT(baseIndex_);
    return baseIndex_->getListVectorData(listId, npuFormat);
}

// Return indices for a given list (delegated to baseIndex_).
std::vector<idx_t> NpuIndexIVF::getListIndices(idx_t listId) const {
    FAISS_ASSERT(baseIndex_);
    return baseIndex_->getListIndices(listId);
}

// Base add implementation: must be overridden by subclasses.
void NpuIndexIVF::addImpl_(idx_t n, const float* x, const idx_t* ids) {
    FAISS_THROW_IF_NOT_MSG(
            false,
            "addImpl_ should be overridden in the concrete NPU index class");
}

// Base search implementation: must be overridden by subclasses.
void NpuIndexIVF::searchImpl_(
        idx_t n,
        const Half* x,
        int k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params) const {
    FAISS_THROW_IF_NOT_MSG(
            false,
            "searchImpl_ should be overridden in the concrete NPU index class");
}

// Extract nprobe from the search parameters, falling back to the index default.
int NpuIndexIVF::getCurrentNProbe_(const SearchParameters* params) const {
    size_t use_nprobe = nprobe;
    if (params) {
        auto ivfParams = dynamic_cast<const SearchParametersIVF*>(params);
        if (ivfParams) {
            use_nprobe = ivfParams->nprobe;
        }
    }

    return int(use_nprobe);
}

// Base search_preassigned: delegates to subclass override.
void NpuIndexIVF::search_preassigned(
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
            "NpuIndexIVF::search_preassigned does not currently support store_pairs");
    FAISS_THROW_IF_NOT_MSG(this->is_trained, "NpuIndexIVF not trained");
    FAISS_THROW_IF_NOT_MSG(k > 0, "k must be > 0");

    if (n == 0) {
        return;
    }
    FAISS_THROW_IF_NOT_MSG(
            false,
            "search_preassigned should be overridden in the concrete NPU index class");
}

// Range search is not yet implemented for the NPU IVF index.
void NpuIndexIVF::range_search_preassigned(
        idx_t nx,
        const float* x,
        float radius,
        const idx_t* keys,
        const float* coarse_dis,
        RangeSearchResult* result,
        bool store_pairs,
        const IVFSearchParameters* params,
        IndexIVFStats* stats) const {
    FAISS_THROW_MSG("range search not implemented");
}

bool NpuIndexIVF::addImplRequiresIDs_() const {
    return true;
}

// Train the IVF coarse quantizer using CPU clustering.
void NpuIndexIVF::train(idx_t n, const float* x) {
    FAISS_ASSERT(n > 0);
    FAISS_ASSERT(x != nullptr);

    if (is_trained) {
        FAISS_THROW_MSG("Index is already trained");
    }

    trainQuantizer_(n, x);

    updateQuantizer();

    is_trained = true;

    if (verbose) {
        printf("IVF index trained on %ld vectors\n", n);
    }
}

// Train the coarse quantizer (IVF centroids) using faiss::Clustering on CPU.
void NpuIndexIVF::trainQuantizer_(idx_t n, const float* x) {
    if (n == 0) {
        return;
    }

    if (quantizer->is_trained && (quantizer->ntotal == nlist)) {
        if (this->verbose) {
            printf("IVF quantizer does not need training.\n");
        }
        return;
    }

    if (this->verbose) {
        printf("Training IVF quantizer on %ld vectors in %dD\n", n, d);
    }

    quantizer->reset();

    Clustering clus(this->d, nlist, this->cp);
    clus.verbose = verbose;
    clus.train(n, x, *quantizer);

    quantizer->is_trained = true;
    FAISS_ASSERT(quantizer->ntotal == nlist);
}

void NpuIndexIVF::setCoarseCentroids_(const std::vector<float>& centroids) {
    FAISS_THROW_IF_NOT(quantizer && quantizer->d == d);
    FAISS_THROW_IF_NOT_FMT(
            d > 0 && nlist > 0 && centroids.size() / d == nlist &&
                    centroids.size() % d == 0,
            "expected %zu coarse centroids of dimension %d, got %zu values",
            nlist,
            d,
            centroids.size());
    quantizer->reset();
    quantizer->add(nlist, centroids.data());
    quantizer->is_trained = true;
}

} // namespace npu
} // namespace faiss
