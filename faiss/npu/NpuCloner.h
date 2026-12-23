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

#include <memory>
#include <vector>

#include <faiss/Index.h>
#include <faiss/clone_index.h>
#include <faiss/npu/NpuClonerOptions.h>
#include <faiss/npu/NpuIndex.h>
#include <faiss/npu/NpuResources.h>

namespace faiss {
namespace npu {

class NpuResourcesProvider;

/// Cloner specialized for NPU -> CPU
struct ToCPUCloner : faiss::Cloner {
    void merge_index(Index* dst, Index* src, bool successive_ids);
    Index* clone_Index(const Index* index) override;
};

/// Cloner specialized for CPU -> 1 NPU
struct ToNpuCloner : faiss::Cloner, NpuClonerOptions {
    NpuResourcesProvider* provider;
    int device;

    ToNpuCloner(
            NpuResourcesProvider* prov,
            int device,
            const NpuClonerOptions& options);

    Index* clone_Index(const Index* index) override;
};

/// Cloner specialized for CPU -> multiple NPUs
struct ToNpuClonerMultiple : faiss::Cloner, NpuMultipleClonerOptions {
    std::vector<ToNpuCloner> sub_cloners;

    ToNpuClonerMultiple(
            const std::vector<NpuResourcesProvider*>& providers,
            const std::vector<int>& devices,
            const NpuMultipleClonerOptions& options);

    ToNpuClonerMultiple(
            const std::vector<ToNpuCloner>& sub_cloners,
            const NpuMultipleClonerOptions& options);

    void copy_ivf_shard(
            const IndexIVF* index_ivf,
            IndexIVF* idx2,
            idx_t n,
            idx_t i);

    Index* clone_Index_to_shards(const Index* index);

    Index* clone_Index(const Index* index) override;
};

/// Converts any NPU index to a CPU index
faiss::Index* index_npu_to_cpu(const faiss::Index* npu_index);

/// Converts any CPU index that can be converted to NPU
faiss::Index* index_cpu_to_npu(
        NpuResourcesProvider* provider,
        int device,
        const faiss::Index* index,
        const NpuClonerOptions* options = nullptr);

faiss::Index* index_cpu_to_npu_multiple(
        std::vector<NpuResourcesProvider*>& providers,
        std::vector<int>& devices,
        const faiss::Index* index,
        const NpuMultipleClonerOptions* options = nullptr);

/*********************************************
 * Cloning binary indexes
 *********************************************/

/// Converts an NPU binary index to a CPU binary index
faiss::IndexBinary* index_binary_npu_to_cpu(
        const faiss::IndexBinary* npu_index);

/// Converts a CPU binary index to an NPU binary index
faiss::IndexBinary* index_binary_cpu_to_npu(
        NpuResourcesProvider* provider,
        int device,
        const faiss::IndexBinary* index,
        const NpuClonerOptions* options = nullptr);

} // namespace npu
} // namespace faiss
