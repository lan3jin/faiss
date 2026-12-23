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

#include <faiss/IndexHNSW.h>
#include <faiss/npu/NpuIndex.h>
#include <faiss/npu/impl/Cagra.h>

#include <memory>
#include <vector>

namespace faiss {
namespace npu {

struct NpuIndexCagraConfig : public NpuIndexConfig {
    size_t intermediate_graph_degree = 128;
    size_t graph_degree = 64;
    size_t nn_descent_niter = 20;
    float termination_threshold = 0.0001F;
    bool guarantee_connectivity = true;
    bool verbose = false;
};

struct NpuIndexCagra : public NpuIndex {
    NpuIndexCagra(
            NpuResourcesProvider* provider,
            int dims,
            MetricType metric = METRIC_L2,
            NpuIndexCagraConfig config = NpuIndexCagraConfig());

    NpuIndexCagra(
            std::shared_ptr<NpuResources> resources,
            int dims,
            MetricType metric = METRIC_L2,
            NpuIndexCagraConfig config = NpuIndexCagraConfig());

    NpuIndexCagra(
            NpuResourcesProvider* provider,
            const IndexHNSWCagra* index,
            NpuIndexCagraConfig config = NpuIndexCagraConfig());

    NpuIndexCagra(
            std::shared_ptr<NpuResources> resources,
            const IndexHNSWCagra* index,
            NpuIndexCagraConfig config = NpuIndexCagraConfig());

    ~NpuIndexCagra() override;

    void train(idx_t n, const float* x) override;
    void add(idx_t n, const float* x) override;
    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;
    void reset() override;

    void copyFrom(const IndexHNSWCagra* index);
    void copyTo(IndexHNSWCagra* index) const;
    std::vector<idx_t> get_knngraph() const;

   protected:
    bool addImplRequiresIDs_() const override;
    void addImpl_(idx_t n, const float* x, const idx_t* ids) override;
    void searchImpl_(
            idx_t n,
            const Half* x,
            int k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params) const override;

   private:
    NpuIndexCagraConfig cagraConfig_;
    std::unique_ptr<Cagra> index_;
};

} // namespace npu
} // namespace faiss
