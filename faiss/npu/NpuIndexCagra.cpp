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

#include <faiss/npu/NpuIndexCagra.h>

#include <faiss/IndexFlat.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/npu/utils/DeviceUtils.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace faiss {
namespace npu {
namespace {

std::shared_ptr<NpuResources> cagraResources(NpuResourcesProvider* provider) {
    FAISS_THROW_IF_NOT_MSG(
            provider != nullptr, "CAGRA resource provider must not be null");
    return provider->getResources();
}

CagraBuildConfig toBuildConfig(const NpuIndexCagraConfig& config) {
    FAISS_THROW_IF_NOT_FMT(
            config.intermediate_graph_degree <=
                            std::numeric_limits<uint32_t>::max() &&
                    config.graph_degree <=
                            std::numeric_limits<uint32_t>::max() &&
                    config.nn_descent_niter <=
                            std::numeric_limits<uint32_t>::max(),
            "CAGRA intermediate_graph_degree=%zu, graph_degree=%zu, nn_descent_niter=%zu; "
            "each must be <= %u",
            config.intermediate_graph_degree,
            config.graph_degree,
            config.nn_descent_niter,
            std::numeric_limits<uint32_t>::max());
    CagraBuildConfig result;
    result.intermediateDegree =
            static_cast<uint32_t>(config.intermediate_graph_degree);
    result.graphDegree = static_cast<uint32_t>(config.graph_degree);
    result.maxIterations = static_cast<uint32_t>(config.nn_descent_niter);
    result.terminationThreshold = config.termination_threshold;
    result.guaranteeConnectivity = config.guarantee_connectivity;
    result.verbose = config.verbose;
    return result;
}

} // namespace

NpuIndexCagra::NpuIndexCagra(
        NpuResourcesProvider* provider,
        int dims,
        MetricType metric,
        NpuIndexCagraConfig config)
        : NpuIndexCagra(cagraResources(provider), dims, metric, config) {}

NpuIndexCagra::NpuIndexCagra(
        std::shared_ptr<NpuResources> resources,
        int dims,
        MetricType metric,
        NpuIndexCagraConfig config)
        : NpuIndex(resources, dims, metric, 0.0F, config),
          cagraConfig_(config),
          index_(new Cagra(
                  std::move(resources),
                  config.device,
                  dims,
                  toBuildConfig(config))) {
    FAISS_THROW_IF_NOT_FMT(
            metric == METRIC_L2,
            "CAGRA metric=%d; expected METRIC_L2 (%d)",
            static_cast<int>(metric),
            static_cast<int>(METRIC_L2));
    this->is_trained = false;
}

NpuIndexCagra::NpuIndexCagra(
        NpuResourcesProvider* provider,
        const IndexHNSWCagra* index,
        NpuIndexCagraConfig config)
        : NpuIndexCagra(cagraResources(provider), index, config) {}

NpuIndexCagra::NpuIndexCagra(
        std::shared_ptr<NpuResources> resources,
        const IndexHNSWCagra* index,
        NpuIndexCagraConfig config)
        : NpuIndexCagra(
                  std::move(resources),
                  index != nullptr ? index->d : 0,
                  index != nullptr ? index->metric_type : METRIC_L2,
                  config) {
    copyFrom(index);
}

NpuIndexCagra::~NpuIndexCagra() = default;

void NpuIndexCagra::train(idx_t n, const float* x) {
    DeviceScope scope(cagraConfig_.device);
    FAISS_THROW_IF_NOT_MSG(
            x != nullptr, "CAGRA training data x must not be null");
    index_->build(n, x);
    this->ntotal = n;
    this->is_trained = true;
}

void NpuIndexCagra::add(idx_t n, const float* x) {
    train(n, x);
}

void NpuIndexCagra::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params) const {
    DeviceScope scope(cagraConfig_.device);
    FAISS_THROW_IF_NOT_MSG(
            params == nullptr, "CAGRA search parameters are not supported yet");
    FAISS_THROW_IF_NOT_FMT(
            n >= 0 && k > 0,
            "CAGRA search n=%lld, k=%lld; expected n >= 0 and k > 0",
            static_cast<long long>(n),
            static_cast<long long>(k));
    if (n == 0) {
        return;
    }
    FAISS_THROW_IF_NOT_FMT(
            k <= std::numeric_limits<int>::max(),
            "CAGRA search k=%lld; expected k <= %d for integer conversion",
            static_cast<long long>(k),
            std::numeric_limits<int>::max());

    // queries/distances/labels 非空校验：非空索引由 impl Cagra.cpp 校验，
    // 但空索引会直接返回哨兵值、不进入 impl，因此必须在 ntotal == 0 分支
    // 之前补齐，保证空/非空索引对非法参数的行为一致（报错文案与 impl 对齐）。
    FAISS_THROW_IF_NOT_MSG(
            x != nullptr, "CAGRA search queries must not be null");
    FAISS_THROW_IF_NOT_MSG(
            distances != nullptr, "CAGRA search distances must not be null");
    FAISS_THROW_IF_NOT_MSG(
            labels != nullptr, "CAGRA search labels must not be null");

    // 空索引（ntotal == 0）：与 CPU / NpuIndexFlat 语义对齐，返回哨兵值
    // （label = -1，CAGRA 只支持 METRIC_L2，距离取 FLT_MAX），而不是抛
    // "CAGRA index is empty"。
    // 注意：reset() 会同时把 is_trained 置为 false，因此空索引必然是未训练
    // 态，本兜底必须放在 is_trained 校验之前，否则永远不可达。
    if (this->ntotal == 0) {
        const size_t count = static_cast<size_t>(n) * static_cast<size_t>(k);
        std::fill(labels, labels + count, static_cast<idx_t>(-1));
        std::fill(
                distances,
                distances + count,
                std::numeric_limits<float>::max());
        return;
    }

    FAISS_THROW_IF_NOT_MSG(
            this->is_trained,
            "CAGRA index is not trained; call train/add or copyFrom before search");
    index_->search(n, x, static_cast<int>(k), distances, labels);
}

void NpuIndexCagra::reset() {
    DeviceScope scope(cagraConfig_.device);
    index_->reset();
    this->ntotal = 0;
    this->is_trained = false;
}

void NpuIndexCagra::copyFrom(const IndexHNSWCagra* index) {
    FAISS_THROW_IF_NOT_MSG(index != nullptr, "CPU CAGRA index is null");
    FAISS_THROW_IF_NOT_FMT(
            index->is_trained && index->ntotal > 1 &&
                    index->ntotal <= std::numeric_limits<int32_t>::max(),
            "CPU CAGRA is_trained=%d, ntotal=%lld; expected a trained index with ntotal in [2, %d]",
            static_cast<int>(index->is_trained),
            static_cast<long long>(index->ntotal),
            std::numeric_limits<int32_t>::max());
    FAISS_THROW_IF_NOT_FMT(
            index->metric_type == METRIC_L2,
            "CPU CAGRA metric=%d; expected METRIC_L2 (%d)",
            static_cast<int>(index->metric_type),
            static_cast<int>(METRIC_L2));
    FAISS_THROW_IF_NOT_FMT(
            index->d == this->d,
            "CPU CAGRA dim=%d; expected NPU index dim=%d",
            index->d,
            this->d);
    const auto* storage = dynamic_cast<const IndexFlat*>(index->storage);
    FAISS_THROW_IF_NOT_MSG(
            storage != nullptr && storage->ntotal == index->ntotal &&
                    storage->d == this->d,
            "NpuIndexCagra copyFrom requires matching float32 IndexFlat storage");
    uint32_t degree = static_cast<uint32_t>(index->hnsw.nb_neighbors(0));
    FAISS_THROW_IF_NOT_FMT(
            (degree == 64 || degree == 128 || degree == 256 || degree == 512) &&
                    degree < static_cast<uint64_t>(index->ntotal),
            "CPU CAGRA graph_degree=%u, ntotal=%lld; "
            "expected graph_degree in {64, 128, 256, 512} and graph_degree < ntotal",
            degree,
            static_cast<long long>(index->ntotal));
    std::vector<uint32_t> graph(static_cast<size_t>(index->ntotal) * degree);
    for (idx_t row = 0; row < index->ntotal; ++row) {
        size_t begin = 0;
        size_t end = 0;
        index->hnsw.neighbor_range(row, 0, &begin, &end);
        FAISS_THROW_IF_NOT_FMT(
                end - begin >= degree,
                "CPU CAGRA graph row=%lld has %zu slots; expected at least graph_degree=%u",
                static_cast<long long>(row),
                end - begin,
                degree);
        for (uint32_t rank = 0; rank < degree; ++rank) {
            idx_t node = index->hnsw.neighbors[begin + rank];
            FAISS_THROW_IF_NOT_FMT(
                    node >= 0 && node < index->ntotal,
                    "CPU CAGRA graph row=%lld, rank=%u, node=%lld; expected node in [0, %lld]",
                    static_cast<long long>(row),
                    rank,
                    static_cast<long long>(node),
                    static_cast<long long>(index->ntotal - 1));
            graph[static_cast<size_t>(row) * degree + rank] =
                    static_cast<uint32_t>(node);
        }
    }
    auto config = cagraConfig_;
    config.graph_degree = degree;
    config.intermediate_graph_degree =
            std::max(config.intermediate_graph_degree, size_t{degree});
    DeviceScope scope(config.device);
    auto loaded = std::make_unique<Cagra>(
            getResources(), config.device, this->d, toBuildConfig(config));
    loaded->load(index->ntotal, storage->get_xb(), graph.data(), degree);
    index_.swap(loaded);
    cagraConfig_ = config;
    NpuIndex::copyFrom(index);
    this->is_trained = true;
}

void NpuIndexCagra::copyTo(IndexHNSWCagra* index) const {
    FAISS_THROW_IF_NOT_MSG(
            index != nullptr, "CAGRA copyTo destination must not be null");
    FAISS_THROW_IF_NOT_MSG(
            this->is_trained,
            "CAGRA index is not trained; call train/add or copyFrom before copyTo");
    NpuIndex::copyTo(index);
    index->ntotal = 0;
    index->set_numeric_type(NumericType::Float32);
    uint32_t degree = index_->graphDegree();
    FAISS_THROW_IF_NOT_MSG(degree % 2 == 0, "CAGRA graph degree must be even");
    int M = static_cast<int>(degree / 2);
    if (index->storage != nullptr && index->own_fields) {
        delete index->storage;
    }
    index->storage = new IndexFlatL2(index->d);
    index->own_fields = true;
    index->base_level_only = true;
    index->keep_max_size_level0 = true;
    index->hnsw.reset();
    index->hnsw.assign_probas.clear();
    index->hnsw.cum_nneighbor_per_level.clear();
    index->hnsw.set_default_probas(M, 1.0 / std::log(M));
    index->hnsw.prepare_level_tab(this->ntotal, false);
    index->storage->add(this->ntotal, index_->dataset().data());
    index->ntotal = this->ntotal;
    const auto& graph = index_->graph();
    for (idx_t row = 0; row < this->ntotal; ++row) {
        size_t begin = 0;
        size_t end = 0;
        index->hnsw.neighbor_range(row, 0, &begin, &end);
        FAISS_THROW_IF_NOT_MSG(end - begin >= degree, "HNSW row is too small");
        for (uint32_t rank = 0; rank < degree; ++rank) {
            index->hnsw.neighbors[begin + rank] =
                    graph[static_cast<size_t>(row) * degree + rank];
        }
    }
}

std::vector<idx_t> NpuIndexCagra::get_knngraph() const {
    FAISS_THROW_IF_NOT_MSG(
            this->is_trained,
            "CAGRA index is not trained; call train/add or copyFrom before get_knngraph");
    const auto& source = index_->graph();
    return std::vector<idx_t>(source.begin(), source.end());
}

bool NpuIndexCagra::addImplRequiresIDs_() const {
    return false;
}

void NpuIndexCagra::addImpl_(idx_t, const float*, const idx_t*) {
    FAISS_THROW_MSG("incremental add is not supported by NpuIndexCagra");
}

void NpuIndexCagra::searchImpl_(
        idx_t,
        const Half*,
        int,
        float*,
        idx_t*,
        const SearchParameters*) const {
    FAISS_THROW_MSG("NpuIndexCagra uses its float32 search override");
}

} // namespace npu
} // namespace faiss
