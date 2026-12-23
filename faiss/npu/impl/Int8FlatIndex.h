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

#include <faiss/npu/impl/FlatIndex.h>

namespace faiss {
namespace npu {

/// Internal INT8 Flat index backend for AscendC distance kernels.
class Int8FlatIndex {
   public:
    Int8FlatIndex(
            NpuResources* resources,
            int dim,
            MemorySpace space,
            const NpuLogCfg* logCfg = nullptr);
    virtual ~Int8FlatIndex();

    idx_t getSize() const;
    int getDim() const;

    void reserve(idx_t numVecs, aclrtStream stream);
    void add(const int8_t* x, idx_t n, aclrtStream stream);
    void reset();

    /// Query with NPU-resident INT8 query vectors. `queryNormsDev` is required
    /// for METRIC_INNER_PRODUCT, which maps to the INT8 cosine kernel.
    virtual void query(
            const int8_t* queriesDev,
            const Half* queryNormsDev,
            idx_t nq,
            int k,
            MetricType metric,
            float metricArg,
            float* outDistances,
            idx_t* outLabels,
            aclrtStream stream) const;

    void reconstruct(idx_t start, idx_t n, float* out, aclrtStream stream)
            const;

    void reconstruct_batch(
            idx_t n,
            const idx_t* keys,
            float* out,
            aclrtStream stream) const;

    idx_t getBlockSize() const {
        return blockSize_;
    }

    size_t getNumBlocks() const {
        return rawData8Blocks_.size();
    }

   private:
    int logMask() const;

    NpuResources* resources_;
    const NpuLogCfg* logCfg_;
    const int dim_;
    MemorySpace space_;
    idx_t num_ = 0;
    AllocInfo allocInfo_;

    std::vector<std::unique_ptr<DeviceVector<int8_t>>> rawData8Blocks_;
    std::vector<std::unique_ptr<DeviceVector<int32_t>>> normsBlocks_;
    std::vector<std::unique_ptr<DeviceVector<Half>>> cosNormBlocks_;

    idx_t blockSize_ = DEFAULT_BLOCK_SIZE;
    idx_t pageSize_ = DEFAULT_BLOCK_SIZE * 16;
    aclrtStream streamAicpu_ = nullptr;
    bool streamAicpuInitialized_ = false;
    bool initStreamAicpu();
};

} // namespace npu
} // namespace faiss
