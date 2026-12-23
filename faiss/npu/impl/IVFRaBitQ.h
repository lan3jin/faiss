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
#include <faiss/MetricType.h>
#include <faiss/npu/impl/IVFBase.h>
#include <faiss/npu/utils/DeviceVector.h>

#include <cmath>
#include <memory>
#include <vector>

namespace faiss {
struct InvertedLists;
}

namespace faiss {
namespace npu {

/// Device-resident IVF-RaBitQ inverted lists (1-bit codes + L1/L2 factors).
class IVFRaBitQ : public IVFBase {
   public:
    struct ListStorage {
        std::vector<uint8_t> codes;
        std::vector<float> l2;
        std::vector<float> l1;
        std::vector<idx_t> ids;
    };

    IVFRaBitQ(
            NpuResources* resources,
            int dim,
            idx_t nlist,
            faiss::MetricType metric,
            float metricArg,
            IndicesOptions indicesOptions,
            MemorySpace space);

    ~IVFRaBitQ() override = default;

    void reset() override;

    /// Codes live in hostLists_, not the IVFBase blocks this would fill.
    void copyInvertedListsFrom(const InvertedLists* ivf) override;

    size_t codePartBytes() const {
        return (static_cast<size_t>(dim_) + 7) / 8;
    }

    /// Distance kernel gather path expects dimLength % 64 == 0. When dim_ is
    /// only a multiple of 8, device codes/LUTs are zero-padded to this width.
    int kernelDim() const {
        return ((dim_ + 63) / 64) * 64;
    }

    size_t deviceCodePartBytes() const {
        return static_cast<size_t>(kernelDim()) / 8;
    }

    /// L1 rescale so padded kernelDim keeps NotQ distance semantics.
    float deviceL1Scale() const {
        if (kernelDim() == dim_) {
            return 1.0f;
        }
        return std::sqrt(
                static_cast<float>(kernelDim()) / static_cast<float>(dim_));
    }

    size_t packedCodeSize() const {
        return codePartBytes() + 2 * sizeof(float);
    }

    float* deviceCentroids() const {
        return const_cast<float*>(ivfCentroids_.data());
    }

    /// Device ||c||^2 per list (uploaded in setIVFCentroids).
    float* deviceCentroidSqrSums() const {
        return const_cast<float*>(centroidsSqrSum_.data());
    }

    const float* hostCentroidSqrSums() const {
        return centroidsSqrSumHost_.empty() ? nullptr
                                            : centroidsSqrSumHost_.data();
    }

    void setOrthogonalMatrix(const float* matrix, int dim);
    void getOrthogonalMatrix(std::vector<float>& out) const;

    void addEncodedVectors(
            idx_t listId,
            size_t numVecs,
            const uint8_t* packedCodes,
            const idx_t* indices);

    /// packedCodes layout: [all codes][all L2][all L1]
    void addSplitEncodedVectors(
            idx_t listId,
            size_t numVecs,
            const uint8_t* codes,
            const float* l2,
            const float* l1,
            const idx_t* indices);

    size_t removeIds(idx_t listId, const std::vector<idx_t>& ids);

    const ListStorage& hostList(idx_t listId) const;
    ListStorage& hostList(idx_t listId);

    std::vector<uint8_t> getListVectorData(idx_t listId, bool npuFormat)
            const override;
    std::vector<idx_t> getListIndices(idx_t listId) const override;

    size_t ntotal() const;

    void setIVFCentroids(const float* centroids, idx_t nlist) override;

    /// Upload host inverted lists (and LUT tables) to device memory.
    void syncDeviceSearchState();

    bool deviceSearchReady() const {
        return deviceListsReady_ && centroidLutReady_ && lutBReady_;
    }

    int dim() const {
        return dim_;
    }

    NpuResources* resources() const {
        return resources_;
    }

    MemorySpace memorySpace() const {
        return space_;
    }

    uint8_t* deviceCodes() const {
        return codesDev_ ? codesDev_->data() : nullptr;
    }
    float* deviceIndexL2() const {
        return l2Dev_ ? l2Dev_->data() : nullptr;
    }
    float* deviceIndexL1() const {
        return l1Dev_ ? l1Dev_->data() : nullptr;
    }
    float* deviceLutB() const {
        return lutBDev_ ? lutBDev_->data() : nullptr;
    }
    const std::vector<float>& hostLutB() const {
        return hostLutB_;
    }
    float* deviceCentroidLut() const {
        return centroidLutDev_ ? centroidLutDev_->data() : nullptr;
    }
    idx_t* dummyIds() const {
        return dummyIdsDev_ ? dummyIdsDev_->data() : nullptr;
    }

    uint64_t listCodeByteOffset(idx_t listId) const {
        return listCodeOffsets_[static_cast<size_t>(listId)];
    }
    uint64_t listL2ByteOffset(idx_t listId) const {
        return listFactorOffsets_[static_cast<size_t>(listId)];
    }
    int64_t listIdsDevicePtr(idx_t listId) const {
        return listIdsPtrs_[static_cast<size_t>(listId)];
    }

    idx_t maxListLength() const {
        return maxListLength_;
    }

   protected:
    size_t getCodeSize_() const override;
    AllocInfo listAlloc_() const;
    void markDeviceListsDirty_();
    void rebuildDeviceLists_();
    void rebuildLutTables_();

    std::vector<ListStorage> hostLists_;
    std::vector<float> orthogonalMatrix_;

    bool deviceListsDirty_ = true;
    bool deviceListsReady_ = false;
    bool centroidLutDirty_ = true;
    bool centroidLutReady_ = false;
    bool lutBReady_ = false;

    std::unique_ptr<DeviceVector<uint8_t>> codesDev_;
    std::unique_ptr<DeviceVector<float>> l2Dev_;
    std::unique_ptr<DeviceVector<float>> l1Dev_;
    std::unique_ptr<DeviceVector<idx_t>> dummyIdsDev_;
    std::vector<std::unique_ptr<DeviceVector<idx_t>>> idsDev_;
    std::unique_ptr<DeviceVector<float>> lutBDev_;
    std::unique_ptr<DeviceVector<float>> centroidLutDev_;
    std::vector<float> hostLutB_;

    std::vector<uint64_t> listCodeOffsets_;
    std::vector<uint64_t> listFactorOffsets_;
    std::vector<int64_t> listIdsPtrs_;
};

} // namespace npu
} // namespace faiss
