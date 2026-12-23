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

#include <faiss/npu/impl/Int8FlatIndex.h>
#include <faiss/npu/utils/AclTensorUtils.h>
#include <faiss/npu/utils/CopyUtils.h>
#include <faiss/npu/utils/DeviceTensor.h>
#include <faiss/npu/utils/FlatOpApi.h>
#include <faiss/npu/utils/Float16.h>
#include <faiss/npu/utils/MathUtils.h>
#include <faiss/npu/utils/NpuLog.h>
#include <faiss/npu/utils/NpuLogCfg.h>
#include <faiss/npu/utils/NpuSocInfo.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace faiss {
namespace npu {
namespace {

inline size_t baseOffset(idx_t vec, int dim, int col) {
    // The INT8 AscendC kernels receive a 4D tensor shape for tiling, but their
    // matmul path consumes the GM buffer as a flat row-major [code, dim]
    // matrix. Keep storage row-major and use the 4D shape only as op metadata.
    return (size_t)vec * (size_t)dim + (size_t)col;
}

inline void copyInt8ToBlocks(
        std::vector<std::unique_ptr<DeviceVector<int8_t>>>& rawData8Blocks,
        idx_t blockSize,
        int dim,
        idx_t startId,
        const int8_t* src,
        size_t srcElems,
        aclrtStream /*stream*/) {
    FAISS_THROW_IF_NOT_MSG(blockSize > 0, "blockSize must be > 0");
    FAISS_THROW_IF_NOT_MSG(dim > 0, "dim must be > 0");
    if (srcElems == 0) {
        return;
    }
    FAISS_THROW_IF_NOT_MSG(src, "src is null");

    const size_t dimSz = (size_t)dim;
    FAISS_THROW_IF_NOT_MSG(
            srcElems % dimSz == 0, "srcElems must be a multiple of dim");

    size_t copiedElems = 0;
    while (copiedElems < srcElems) {
        const idx_t curId = startId + (idx_t)(copiedElems / dimSz);
        const idx_t block = curId / blockSize;
        const idx_t off = curId % blockSize;

        const idx_t vecsLeftInBlock = blockSize - off;
        const idx_t vecsLeftTotal = (idx_t)((srcElems - copiedElems) / dimSz);
        const idx_t runVecs = std::min(vecsLeftInBlock, vecsLeftTotal);

        FAISS_THROW_IF_NOT_MSG(block >= 0, "negative block index");
        FAISS_THROW_IF_NOT_MSG(
                (size_t)block < rawData8Blocks.size(),
                "block index out of range");
        FAISS_THROW_IF_NOT_MSG(
                rawData8Blocks[(size_t)block], "block pointer is null");

        int8_t* dstDev =
                rawData8Blocks[(size_t)block]->data() + (size_t)off * dimSz;
        const size_t runElems = (size_t)runVecs * dimSz;
        const size_t runBytes = runElems * sizeof(int8_t);
        ACL_VERIFY(aclrtMemcpy(
                dstDev,
                runBytes,
                src + copiedElems,
                runBytes,
                ACL_MEMCPY_HOST_TO_DEVICE));

        copiedElems += runElems;
    }
}

inline void computeInt8NormsForBlockRange(
        std::vector<std::unique_ptr<DeviceVector<int32_t>>>& normsBlocks,
        std::vector<std::unique_ptr<DeviceVector<Half>>>& cosNormBlocks,
        idx_t blockSize,
        int dim,
        idx_t startId,
        const int8_t* src,
        idx_t n,
        aclrtStream /*stream*/) {
    FAISS_THROW_IF_NOT_MSG(blockSize > 0, "blockSize must be > 0");
    FAISS_THROW_IF_NOT_MSG(dim > 0, "dim must be > 0");
    FAISS_THROW_IF_NOT_MSG(n >= 0, "n must be >= 0");
    if (n == 0) {
        return;
    }
    FAISS_THROW_IF_NOT_MSG(src, "src is null");

    idx_t done = 0;
    while (done < n) {
        const idx_t curId = startId + done;
        const idx_t block = curId / blockSize;
        const idx_t off = curId % blockSize;
        const idx_t runVecs = std::min(blockSize - off, n - done);

        FAISS_THROW_IF_NOT_MSG(block >= 0, "negative block index");
        FAISS_THROW_IF_NOT_MSG(
                (size_t)block < normsBlocks.size(),
                "norm block index out of range");
        FAISS_THROW_IF_NOT_MSG(
                (size_t)block < cosNormBlocks.size(),
                "cos norm block index out of range");
        FAISS_THROW_IF_NOT_MSG(
                normsBlocks[(size_t)block], "norm block pointer is null");
        FAISS_THROW_IF_NOT_MSG(
                cosNormBlocks[(size_t)block], "cos norm block pointer is null");

        std::vector<int32_t> norms((size_t)runVecs);
        std::vector<float> cosNormFloat((size_t)runVecs);
        for (idx_t i = 0; i < runVecs; ++i) {
            const int8_t* vec = src + (size_t)(done + i) * (size_t)dim;
            int32_t norm = 0;
            for (int d = 0; d < dim; ++d) {
                const int8_t v = vec[d];
                norm += (int32_t)v * (int32_t)v;
            }
            norms[(size_t)i] = norm;
            cosNormFloat[(size_t)i] =
                    norm > 0 ? (1.0f / std::sqrt((float)norm)) : 0.0f;
        }

        std::vector<Half> cosNormHalf((size_t)runVecs);
        floatToHalfArray(
                cosNormHalf.data(), cosNormFloat.data(), cosNormFloat.size());

        ACL_VERIFY(aclrtMemcpy(
                normsBlocks[(size_t)block]->data() + off,
                (size_t)runVecs * sizeof(int32_t),
                norms.data(),
                (size_t)runVecs * sizeof(int32_t),
                ACL_MEMCPY_HOST_TO_DEVICE));
        ACL_VERIFY(aclrtMemcpy(
                cosNormBlocks[(size_t)block]->data() + off,
                (size_t)runVecs * sizeof(Half),
                cosNormHalf.data(),
                (size_t)runVecs * sizeof(Half),
                ACL_MEMCPY_HOST_TO_DEVICE));

        done += runVecs;
    }
}
} // namespace

Int8FlatIndex::Int8FlatIndex(
        NpuResources* resources,
        int dim,
        MemorySpace space,
        const NpuLogCfg* logCfg)
        : resources_(resources),
          logCfg_(logCfg),
          dim_(dim),
          space_(space),
          allocInfo_(
                  AllocType::FlatData,
                  getCurrentDevice(),
                  space,
                  resources->getDefaultStreamCurrentDevice()) {
    FAISS_THROW_IF_NOT_MSG(
            resources_, "Int8FlatIndex requires non-null resources");
    FAISS_THROW_IF_NOT_MSG(dim_ >= 64, "INT8 Flat requires dim >= 64");
    FAISS_THROW_IF_NOT_MSG(dim_ % 32 == 0, "INT8 Flat requires dim %% 32 == 0");
    if (!initStreamAicpu()) {
        FAISS_THROW_MSG("Failed to initialize AICPU stream");
    }
}

int Int8FlatIndex::logMask() const {
    return logCfg_ ? logCfg_->mask : cfg.mask;
}

Int8FlatIndex::~Int8FlatIndex() {
    if (streamAicpuInitialized_ && streamAicpu_ != nullptr) {
        aclrtDestroyStream(streamAicpu_);
        streamAicpu_ = nullptr;
        streamAicpuInitialized_ = false;
    }
}

bool Int8FlatIndex::initStreamAicpu() {
    if (streamAicpuInitialized_) {
        return true;
    }
    auto ret = aclrtCreateStream(&streamAicpu_);
    if (ret != ACL_SUCCESS) {
        FAISS_NPU_LOG(
                FAISS_NPU_LVL_ERROR,
                logMask(),
                "aclrtCreateStream failed. ret=%d",
                ret);
        return false;
    }
    streamAicpuInitialized_ = true;
    return true;
}

idx_t Int8FlatIndex::getSize() const {
    return num_;
}

int Int8FlatIndex::getDim() const {
    return dim_;
}

void Int8FlatIndex::reserve(idx_t numVecs, aclrtStream stream) {
    DeviceScope scope(getCurrentDevice());
    allocInfo_.stream = stream;

    if (numVecs == 0) {
        return;
    }

    // Required number of blocks to hold `numVecs` vectors.
    const idx_t needBlocks = utils::divUp(numVecs, blockSize_);
    const size_t dataElems = (size_t)blockSize_ * (size_t)dim_;
    const size_t normElems = (size_t)blockSize_;

    while (rawData8Blocks_.size() < (size_t)needBlocks) {
        rawData8Blocks_.push_back(
                std::make_unique<DeviceVector<int8_t>>(resources_, allocInfo_));
        normsBlocks_.push_back(std::make_unique<DeviceVector<int32_t>>(
                resources_, allocInfo_));
        cosNormBlocks_.push_back(
                std::make_unique<DeviceVector<Half>>(resources_, allocInfo_));
    }

    for (idx_t b = 0; b < needBlocks; ++b) {
        if (rawData8Blocks_[(size_t)b]->size() < dataElems) {
            rawData8Blocks_[(size_t)b]->resize(dataElems, stream);
        }
        if (normsBlocks_[(size_t)b]->size() < normElems) {
            normsBlocks_[(size_t)b]->resize(normElems, stream);
        }
        if (cosNormBlocks_[(size_t)b]->size() < normElems) {
            cosNormBlocks_[(size_t)b]->resize(normElems, stream);
        }
    }
}

void Int8FlatIndex::add(const int8_t* x, idx_t n, aclrtStream stream) {
    if (n == 0) {
        return;
    }

    DeviceScope scope(getCurrentDevice());
    allocInfo_.stream = stream;

    // Ensure blocks are sized for (num_ + n).
    reserve(num_ + n, stream);

    const size_t addElems = (size_t)n * (size_t)dim_;
    const idx_t startId = num_;

    copyInt8ToBlocks(
            rawData8Blocks_, blockSize_, dim_, startId, x, addElems, stream);

    computeInt8NormsForBlockRange(
            normsBlocks_,
            cosNormBlocks_,
            blockSize_,
            dim_,
            startId,
            x,
            n,
            stream);

    num_ += n;
}

void Int8FlatIndex::reset() {
    num_ = 0;
    rawData8Blocks_.clear();
    normsBlocks_.clear();
    cosNormBlocks_.clear();
}

void Int8FlatIndex::query(
        const int8_t* queriesDev,
        const Half* queryNormsDev,
        idx_t nq,
        int k,
        MetricType metric,
        float,
        float* outDistances,
        idx_t* outLabels,
        aclrtStream stream) const {
    if (nq == 0) {
        return;
    }
    FAISS_THROW_IF_NOT_MSG(
            streamAicpuInitialized_, "streamAicpu not initialized");
    FAISS_THROW_IF_NOT_MSG(streamAicpu_ != nullptr, "streamAicpu is null");
    FAISS_THROW_IF_NOT_MSG(num_ > 0, "cannot search empty INT8 Flat index");
    FAISS_NPU_LOG(
            FAISS_NPU_LVL_VERBOSE,
            logMask(),
            "INT8 FlatIndex query: nq=%lld k=%d ntotal=%lld metric=%d",
            static_cast<long long>(nq),
            k,
            static_cast<long long>(num_),
            static_cast<int>(metric));
    const auto& topkOps = getFlatTopkCpuOps();

    const bool useCosine = metric == METRIC_INNER_PRODUCT;
    const bool skipMemset = skipMDistMemset();
    const FlatDistanceInt8CosOps* distanceCosOps = nullptr;
    const FlatDistanceInt8L2Ops* distanceL2Ops = nullptr;
    if (useCosine) {
        distanceCosOps = &getFlatDistanceInt8CosOps();
    } else {
        distanceL2Ops = &getFlatDistanceInt8L2Ops();
    }

    AclTensorGuard queries;
    auto ret = CreateAclTensorFromDevice(
            const_cast<int8_t*>(queriesDev),
            {nq, dim_},
            ACL_INT8,
            queries.put());
    if (ret != ACL_SUCCESS) {
        FAISS_NPU_LOG(
                FAISS_NPU_LVL_ERROR,
                logMask(),
                "create INT8 query tensor failed! (ret=%d)",
                ret);
        return;
    }

    aclrtStream streamAicpu = streamAicpu_;
    // Keep both outputs in one allocation for a single D2H transfer.
    const size_t resultCount = (size_t)nq * (size_t)k;
    const size_t resultDistBytes = resultCount * sizeof(uint16_t);
    const size_t resultLabelsOffset = (resultDistBytes + 511) / 512 * 512;
    const size_t resultBytes =
            resultLabelsOffset + resultCount * sizeof(uint32_t);
    DeviceTensor<uint8_t, 1, true> topkResultBuf(
            resources_,
            makeTempAlloc(AllocType::TemporaryMemoryBuffer, streamAicpu),
            {(idx_t)resultBytes});
    AclTensorGuard topkDistTensor;
    AclTensorGuard topkLabelsTensor;
    ret = CreateAclTensorFromDevice(
            topkResultBuf.data(), {nq, k}, ACL_FLOAT16, topkDistTensor.put());
    if (ret != ACL_SUCCESS) {
        FAISS_NPU_LOG(
                FAISS_NPU_LVL_ERROR,
                logMask(),
                "create topkDistTensor failed! (ret=%d)",
                ret);
        return;
    }
    ret = CreateAclTensorFromDevice(
            topkResultBuf.data() + resultLabelsOffset,
            {nq, k},
            ACL_UINT32,
            topkLabelsTensor.put());
    if (ret != ACL_SUCCESS) {
        FAISS_NPU_LOG(
                FAISS_NPU_LVL_ERROR,
                logMask(),
                "create topkLabelsTensor failed! (ret=%d)",
                ret);
        return;
    }

    AclTensorGuard queryNorm;
    if (useCosine) {
        ret = CreateAclTensorFromDevice(
                const_cast<Half*>(queryNormsDev),
                {((nq + 15) / 16) * 16},
                ACL_FLOAT16,
                queryNorm.put());
        if (ret != ACL_SUCCESS) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_ERROR,
                    logMask(),
                    "create queryNorm failed! (ret=%d)",
                    ret);
            return;
        }
    }

    const int32_t coreNum = faiss::npu::NpuSocInfo::getInstance().getCoreNum();
    constexpr int32_t burstLen = 64;
    constexpr int32_t sizeAlign = 8;
    constexpr int32_t flagSize = 16;
    constexpr int32_t topkAttr = 9;
    constexpr int IDX_ACTUAL_NUM = 0;
    constexpr int IDX_COMP_OFFSET = 1;
    constexpr int IDX_MASK_LEN = 2;
    constexpr int IDX_USE_MASK = 3;
    const idx_t pageNum = utils::divUp(num_, pageSize_);
    const int32_t burstSize = (int32_t)utils::divUp(blockSize_, burstLen) * 2;

    for (idx_t pageId = 0; pageId < pageNum; ++pageId) {
        const idx_t pageOffset = pageId * pageSize_;
        const idx_t pageComputeNum = std::min(num_ - pageOffset, pageSize_);
        const idx_t blockOffset = pageOffset / blockSize_;
        const idx_t blockNum = utils::divUp(pageComputeNum, blockSize_);
        const idx_t blockMaskSize = utils::divUp(blockSize_, 8);
        const idx_t asc = useCosine ? 0 : 1;
        const idx_t quickTopk = 1;

        DeviceTensor<uint16_t, 3, true> blockDistBuf(
                resources_,
                makeTempAlloc(AllocType::TemporaryMemoryBuffer, streamAicpu),
                {blockNum, nq, blockSize_});
        DeviceTensor<uint16_t, 3, true> blockMDistBuf(
                resources_,
                makeTempAlloc(AllocType::TemporaryMemoryBuffer, streamAicpu),
                {blockNum, nq, burstSize});
        // Keep this padding adjacent to mDist allocations. The distance kernels
        // use aligned DataCopy writes for mDist and may overrun the logical
        // tail of the last copy; padding prevents corrupting later buffers such
        // as opFlag, which is consumed by the persistent TopK AICPU kernel.
        DeviceTensor<uint8_t, 1, true> mDistPadding(
                resources_,
                makeTempAlloc(AllocType::TemporaryMemoryBuffer, streamAicpu),
                {(idx_t)512});
        DeviceTensor<uint8_t, 2, true> maskBuf(
                resources_,
                makeTempAlloc(AllocType::TemporaryMemoryBuffer, streamAicpu),
                {nq, blockMaskSize});

        const uint32_t opFlagSize =
                (uint32_t)(blockNum * coreNum * flagSize) * sizeof(uint16_t);
        const uint32_t opSizeLen =
                (uint32_t)(blockNum * coreNum * sizeAlign) * sizeof(uint32_t);
        const uint32_t attrsSize = topkAttr * sizeof(int64_t);
        const uint32_t continuousMemSize = opFlagSize + opSizeLen + attrsSize;
        DeviceTensor<uint8_t, 1, true> continuousMem(
                resources_,
                makeTempAlloc(AllocType::TemporaryMemoryBuffer, streamAicpu),
                {(idx_t)continuousMemSize});
        std::vector<uint8_t> continuousValue(continuousMemSize, 0);

        uint32_t* opSizeData = reinterpret_cast<uint32_t*>(
                continuousValue.data() + opFlagSize);
        for (idx_t i = 0; i < blockNum; ++i) {
            const idx_t localCount =
                    std::min(blockSize_, pageComputeNum - i * blockSize_);
            const int opSizeHostIdx = (int)i * coreNum * sizeAlign;
            opSizeData[opSizeHostIdx + IDX_ACTUAL_NUM] = (uint32_t)localCount;
            opSizeData[opSizeHostIdx + IDX_COMP_OFFSET] =
                    (uint32_t)(pageOffset + i * blockSize_);
            opSizeData[opSizeHostIdx + IDX_MASK_LEN] = 0;
            opSizeData[opSizeHostIdx + IDX_USE_MASK] = 0;
        }

        int64_t* attrs = reinterpret_cast<int64_t*>(
                continuousValue.data() + opFlagSize + opSizeLen);
        attrs[0] = asc;
        attrs[1] = k;
        attrs[2] = burstLen;
        attrs[3] = blockNum;
        attrs[4] = pageId;
        attrs[5] = pageNum;
        attrs[6] = pageSize_;
        attrs[7] = quickTopk | topkFastFlags();
        attrs[8] = blockSize_;

        toDevice(
                continuousValue.data(),
                continuousMem.data(),
                continuousMemSize,
                streamAicpu);

        uint16_t* opFlagMem = reinterpret_cast<uint16_t*>(continuousMem.data());
        uint32_t* opSizeMem =
                reinterpret_cast<uint32_t*>(continuousMem.data() + opFlagSize);
        int64_t* attrMem = reinterpret_cast<int64_t*>(
                continuousMem.data() + opFlagSize + opSizeLen);

        AclTensorGuard blockDistTensor;
        AclTensorGuard blockMDistTensor;
        AclTensorGuard opFlag;
        AclTensorGuard opSize;
        AclTensorGuard attr;
        AclTensorGuard mask;
        ret = CreateAclTensorFromDevice(
                blockDistBuf.data(),
                {blockNum, nq, blockSize_},
                ACL_FLOAT16,
                blockDistTensor.put());
        if (ret != ACL_SUCCESS) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_ERROR,
                    logMask(),
                    "create blockDistTensor failed! (ret=%d)",
                    ret);
            return;
        }
        ret = CreateAclTensorFromDevice(
                blockMDistBuf.data(),
                {blockNum, nq, burstSize},
                ACL_FLOAT16,
                blockMDistTensor.put());
        if (ret != ACL_SUCCESS) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_ERROR,
                    logMask(),
                    "create blockMDistTensor failed! (ret=%d)",
                    ret);
            return;
        }
        ret = CreateAclTensorFromDevice(
                opFlagMem,
                {blockNum, coreNum, flagSize},
                ACL_UINT16,
                opFlag.put());
        if (ret != ACL_SUCCESS) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_ERROR,
                    logMask(),
                    "create opFlag failed! (ret=%d)",
                    ret);
            return;
        }
        ret = CreateAclTensorFromDevice(
                opSizeMem,
                {blockNum, coreNum, sizeAlign},
                ACL_UINT32,
                opSize.put());
        if (ret != ACL_SUCCESS) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_ERROR,
                    logMask(),
                    "create opSize failed! (ret=%d)",
                    ret);
            return;
        }
        ret = CreateAclTensorFromDevice(
                attrMem, {topkAttr}, ACL_INT64, attr.put());
        if (ret != ACL_SUCCESS) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_ERROR,
                    logMask(),
                    "create attr failed! (ret=%d)",
                    ret);
            return;
        }
        ret = CreateAclTensorFromDevice(
                maskBuf.data(), {nq, blockMaskSize}, ACL_UINT8, mask.put());
        if (ret != ACL_SUCCESS) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_ERROR,
                    logMask(),
                    "create mask failed! (ret=%d)",
                    ret);
            return;
        }

        uint64_t topkWorkspaceSize = 0;
        void* topkWorkspaceAddr = nullptr;
        aclOpExecutor* topkExecutor = nullptr;
        DeviceTensor<uint8_t, 1, true> topkWorkspace(
                resources_, {(idx_t)0}, true, streamAicpu);
        ret = topkOps.topkFlatCpuGetWorkspaceSize(
                blockDistTensor.get(),
                blockMDistTensor.get(),
                opSize.get(),
                opFlag.get(),
                attr.get(),
                k,
                topkDistTensor.get(),
                topkLabelsTensor.get(),
                &topkWorkspaceSize,
                &topkExecutor);
        if (ret != ACL_SUCCESS) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_ERROR,
                    logMask(),
                    "aclnnTopkFlatCpuGetWorkspaceSize failed! (ret=%d)",
                    ret);
            return;
        }
        if (topkWorkspaceSize > 0) {
            topkWorkspace = DeviceTensor<uint8_t, 1, true>(
                    resources_, {(idx_t)topkWorkspaceSize}, true, streamAicpu);
            topkWorkspaceAddr = topkWorkspace.data();
        }
        // Call topk operator, wait for distance operator results and compute
        // topk.
        ret = topkOps.topkFlatCpu(
                topkWorkspaceAddr,
                topkWorkspaceSize,
                topkExecutor,
                streamAicpu);
        if (ret != ACL_SUCCESS) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_ERROR,
                    logMask(),
                    "aclnnTopkFlatCpu failed! (ret=%d)",
                    ret);
            return;
        }
        struct BlockTensorResource {
            AclTensorGuard base;
            AclTensorGuard norm;
            AclTensorGuard actualSize;
            AclTensorGuard distView;
            AclTensorGuard mDistView;
            AclTensorGuard flagView;
        };
        std::vector<BlockTensorResource> blockResources;
        blockResources.reserve((size_t)blockNum);

        for (idx_t b = 0; b < blockNum; ++b) {
            blockResources.emplace_back();
            BlockTensorResource& blockResource = blockResources.back();
            const idx_t globalBlock = blockOffset + b;

            ret = CreateAclTensorFromDevice(
                    rawData8Blocks_[(size_t)globalBlock]->data(),
                    {blockSize_ / 16, dim_ / 32, 16, 32},
                    ACL_INT8,
                    blockResource.base.put());
            if (ret != ACL_SUCCESS) {
                FAISS_NPU_LOG(
                        FAISS_NPU_LVL_ERROR,
                        logMask(),
                        "create INT8 base failed! (ret=%d)",
                        ret);
                return;
            }

            const size_t distOffset = (size_t)b * (size_t)nq *
                    (size_t)blockSize_ * sizeof(uint16_t);
            const size_t mDistOffset = (size_t)b * (size_t)nq *
                    (size_t)burstSize * sizeof(uint16_t);
            const size_t sizeOffset =
                    (size_t)b * coreNum * sizeAlign * sizeof(uint32_t);
            const size_t flagOffset =
                    (size_t)b * coreNum * flagSize * sizeof(uint16_t);

            ret = CreateAclTensorFromDevice(
                    reinterpret_cast<void*>(
                            reinterpret_cast<uintptr_t>(blockDistBuf.data()) +
                            distOffset),
                    {nq, blockSize_},
                    ACL_FLOAT16,
                    blockResource.distView.put());
            if (ret != ACL_SUCCESS) {
                FAISS_NPU_LOG(
                        FAISS_NPU_LVL_ERROR,
                        logMask(),
                        "create distView failed! (ret=%d)",
                        ret);
                return;
            }
            ret = CreateAclTensorFromDevice(
                    reinterpret_cast<void*>(
                            reinterpret_cast<uintptr_t>(blockMDistBuf.data()) +
                            mDistOffset),
                    {nq, burstSize},
                    ACL_FLOAT16,
                    blockResource.mDistView.put());
            if (ret != ACL_SUCCESS) {
                FAISS_NPU_LOG(
                        FAISS_NPU_LVL_ERROR,
                        logMask(),
                        "create mDistView failed! (ret=%d)",
                        ret);
                return;
            }
            ret = CreateAclTensorFromDevice(
                    reinterpret_cast<void*>(
                            reinterpret_cast<uintptr_t>(opSizeMem) +
                            sizeOffset),
                    {coreNum, sizeAlign},
                    ACL_UINT32,
                    blockResource.actualSize.put());
            if (ret != ACL_SUCCESS) {
                FAISS_NPU_LOG(
                        FAISS_NPU_LVL_ERROR,
                        logMask(),
                        "create actualSize failed! (ret=%d)",
                        ret);
                return;
            }
            ret = CreateAclTensorFromDevice(
                    reinterpret_cast<void*>(
                            reinterpret_cast<uintptr_t>(opFlagMem) +
                            flagOffset),
                    {coreNum, flagSize},
                    ACL_UINT16,
                    blockResource.flagView.put());
            if (ret != ACL_SUCCESS) {
                FAISS_NPU_LOG(
                        FAISS_NPU_LVL_ERROR,
                        logMask(),
                        "create flagView failed! (ret=%d)",
                        ret);
                return;
            }

            uint64_t workspaceSize = 0;
            void* workspaceAddr = nullptr;
            aclOpExecutor* executor = nullptr;
            DeviceTensor<uint8_t, 1, true> workspace(
                    resources_, {(idx_t)0}, true, stream);

            if (useCosine) {
                ret = CreateAclTensorFromDevice(
                        cosNormBlocks_[(size_t)globalBlock]->data(),
                        {blockSize_},
                        ACL_FLOAT16,
                        blockResource.norm.put());
                if (ret != ACL_SUCCESS) {
                    FAISS_NPU_LOG(
                            FAISS_NPU_LVL_ERROR,
                            logMask(),
                            "create cos norm failed! (ret=%d)",
                            ret);
                    return;
                }
                ret = distanceCosOps->distanceInt8FlatCosGetWorkspaceSize(
                        queries.get(),
                        mask.get(),
                        blockResource.base.get(),
                        queryNorm.get(),
                        blockResource.norm.get(),
                        blockResource.actualSize.get(),
                        blockResource.distView.get(),
                        blockResource.mDistView.get(),
                        blockResource.flagView.get(),
                        &workspaceSize,
                        &executor);
            } else {
                ret = CreateAclTensorFromDevice(
                        normsBlocks_[(size_t)globalBlock]->data(),
                        {blockSize_},
                        ACL_INT32,
                        blockResource.norm.put());
                if (ret != ACL_SUCCESS) {
                    FAISS_NPU_LOG(
                            FAISS_NPU_LVL_ERROR,
                            logMask(),
                            "create l2 norm failed! (ret=%d)",
                            ret);
                    return;
                }
                ret = distanceL2Ops->distanceInt8FlatL2GetWorkspaceSize(
                        queries.get(),
                        mask.get(),
                        blockResource.base.get(),
                        blockResource.norm.get(),
                        blockResource.actualSize.get(),
                        blockResource.distView.get(),
                        blockResource.mDistView.get(),
                        blockResource.flagView.get(),
                        &workspaceSize,
                        &executor);
            }
            if (ret != ACL_SUCCESS) {
                FAISS_NPU_LOG(
                        FAISS_NPU_LVL_ERROR,
                        logMask(),
                        "INT8 distance GetWorkspaceSize failed! (ret=%d)",
                        ret);
                return;
            }
            if (workspaceSize > 0) {
                workspace = DeviceTensor<uint8_t, 1, true>(
                        resources_, {(idx_t)workspaceSize}, true, stream);
                workspaceAddr = workspace.data();
            }
            if (!skipMemset) {
                const size_t mDistBytes =
                        (size_t)nq * (size_t)burstSize * sizeof(uint16_t);
                ACL_VERIFY(aclrtMemset(
                        reinterpret_cast<void*>(
                                reinterpret_cast<uintptr_t>(
                                        blockMDistBuf.data()) +
                                mDistOffset),
                        mDistBytes,
                        0,
                        mDistBytes));
            }
            ret = useCosine
                    ? distanceCosOps->distanceInt8FlatCos(
                              workspaceAddr, workspaceSize, executor, stream)
                    : distanceL2Ops->distanceInt8FlatL2(
                              workspaceAddr, workspaceSize, executor, stream);
            if (ret != ACL_SUCCESS) {
                FAISS_NPU_LOG(
                        FAISS_NPU_LVL_ERROR,
                        logMask(),
                        "INT8 distance op failed! (ret=%d)",
                        ret);
                return;
            }
        }

        ret = aclrtSynchronizeStream(stream);
        if (ret != ACL_SUCCESS) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_ERROR,
                    logMask(),
                    "aclrtSynchronizeStream failed! (ret=%d)",
                    ret);
            return;
        }
        ret = aclrtSynchronizeStream(streamAicpu);
        if (ret != ACL_SUCCESS) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_ERROR,
                    logMask(),
                    "aclrtSynchronizeStream(AICPU) failed! (ret=%d)",
                    ret);
            return;
        }
    }

    std::vector<uint8_t> results(resultBytes);
    fromDevice(topkResultBuf.data(), results.data(), results.size(), stream);

    const uint16_t* resultDists =
            reinterpret_cast<const uint16_t*>(results.data());
    const uint32_t* resultLabels = reinterpret_cast<const uint32_t*>(
            results.data() + resultLabelsOffset);
    for (idx_t i = 0; i < nq * (idx_t)k; ++i) {
        outDistances[i] = aclFloat16ToFloat(resultDists[(size_t)i]);
        outLabels[i] = (idx_t)resultLabels[(size_t)i];
    }
}

void Int8FlatIndex::reconstruct(
        idx_t start,
        idx_t n,
        float* out,
        aclrtStream stream) const {
    if (n == 0) {
        return;
    }

    idx_t done = 0;
    while (done < n) {
        const idx_t global = start + done;
        const idx_t block = global / blockSize_;
        const idx_t local = global % blockSize_;
        const idx_t cur = std::min<idx_t>(n - done, blockSize_ - local);
        const size_t curElems = (size_t)cur * (size_t)dim_;

        FAISS_THROW_IF_NOT_FMT(
                (size_t)block < rawData8Blocks_.size(),
                "reconstruct: block %zd out of bounds (size %zu)",
                block,
                rawData8Blocks_.size());
        FAISS_THROW_IF_NOT_MSG(
                rawData8Blocks_[(size_t)block],
                "reconstruct: block pointer is null");

        std::vector<int8_t> packed(curElems);
        fromDevice(
                rawData8Blocks_[(size_t)block]->data() +
                        baseOffset(local, dim_, 0),
                packed.data(),
                packed.size(),
                stream);
        for (idx_t i = 0; i < cur; ++i) {
            float* dst = out + (size_t)(done + i) * (size_t)dim_;
            for (int d = 0; d < dim_; ++d) {
                dst[d] = (float)packed[(size_t)i * (size_t)dim_ + (size_t)d];
            }
        }
        done += cur;
    }
}

void Int8FlatIndex::reconstruct_batch(
        idx_t n,
        const idx_t* keys,
        float* out,
        aclrtStream stream) const {
    if (n == 0) {
        return;
    }
    for (idx_t i = 0; i < n; ++i) {
        reconstruct(keys[i], 1, out + (size_t)i * (size_t)dim_, stream);
    }
}

} // namespace npu
} // namespace faiss
