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

#include <faiss/Index.h>
#include <faiss/npu/NpuResources.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace faiss {
namespace npu {

struct CagraBuildConfig {
    uint32_t intermediateDegree = 128;
    // Self-built graphs use degree 64 or 128, not exceeding intermediateDegree.
    uint32_t graphDegree = 64;
    uint32_t maxIterations = 20;
    float terminationThreshold = 0.0001F;
    bool guaranteeConnectivity = true;
    bool verbose = false;
};

class Cagra {
   public:
    Cagra(std::shared_ptr<NpuResources> resources,
          int device,
          int dim,
          CagraBuildConfig config);
    ~Cagra();

    Cagra(const Cagra&) = delete;
    Cagra& operator=(const Cagra&) = delete;

    void build(idx_t n, const float* data);
    // External graphs also support degree 256/512; failed loads preserve state.
    void load(
            idx_t n,
            const float* data,
            const uint32_t* graph,
            uint32_t graphDegree);
    void search(
            idx_t n,
            const float* queries,
            int k,
            float* distances,
            idx_t* labels) const;
    void reset();

    idx_t size() const;
    const std::vector<float>& dataset() const;
    const std::vector<uint32_t>& graph() const;
    uint32_t graphDegree() const;

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace npu
} // namespace faiss
