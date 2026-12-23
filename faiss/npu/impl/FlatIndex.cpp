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

#include <faiss/npu/impl/FlatIndex.h>
#include <faiss/npu/utils/CopyUtils.h>
#include <faiss/npu/utils/DataCast.h>
#include <faiss/npu/utils/DistanceFlatIP.h>
#include <faiss/npu/utils/FlatOpApi.h>
#include <faiss/npu/utils/L2Norm.h>
#include <faiss/npu/utils/NpuLog.h>
#include <faiss/npu/utils/NpuLogCfg.h>
#include <faiss/npu/utils/NpuSocInfo.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <queue>
#include <vector>

namespace faiss {
namespace npu {

FlatIndex::FlatIndex(
        NpuResources* resources,
        int dim,
        bool useFloat16,
        MemorySpace space,
        MetricType metric,
        const NpuLogCfg* logCfg)
        : resources_(resources),
          logCfg_(logCfg),
          dim_(dim),
          useFloat16_(useFloat16),
          space_(space),
          metric_(metric),
          num_(0),
          allocInfo_(
                  AllocType::FlatData,
                  getCurrentDevice(),
                  space,
                  resources->getDefaultStreamCurrentDevice()) {
    FAISS_THROW_IF_NOT_MSG(resources_, "FlatIndex requires non-null resources");
    FAISS_THROW_IF_NOT_MSG(dim_ > 0, "FlatIndex requires dim > 0");

    if (!initStreamAicpu()) {
        FAISS_THROW_MSG("Failed to initialize AICPU stream");
    }
}

int FlatIndex::logMask() const {
    return logCfg_ ? logCfg_->mask : cfg.mask;
}

bool FlatIndex::initStreamAicpu() {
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

bool FlatIndex::getUseFloat16() const {
    return useFloat16_;
}

idx_t FlatIndex::getSize() const {
    return num_;
}

int FlatIndex::getDim() const {
    return dim_;
}

size_t FlatIndex::getDbBlockCapacityElems_(
        size_t vecNumInBlock,
        size_t curSizeElems) const {
    // For our row-major storage, required elements are vecNumInBlock * dim.
    // Capacity-growth behavior:
    // - a minimum capacity to avoid tiny allocations
    // - no growth if the current capacity already fits
    // - round up to a large alignment boundary to reduce realloc frequency
    // - cap to the maximum per-block storage (blockSize_ vectors)
    const size_t maxElems = (size_t)blockSize_ * (size_t)dim_;
    const size_t needElems = std::min(vecNumInBlock * (size_t)dim_, maxElems);

    // Determine element size based on storage type
    const size_t elementSize = useFloat16_ ? sizeof(Half) : sizeof(float);

    // Min capacity: 512 KiB (in elements), capped to maxElems.
    constexpr size_t kMinCapacityBytes = 512ull * 1024ull;
    size_t minCapacityElems = kMinCapacityBytes / elementSize;
    minCapacityElems = std::min(minCapacityElems, maxElems);

    if (needElems < minCapacityElems) {
        // Do not shrink if current size is already larger.
        return std::max(minCapacityElems, curSizeElems);
    }

    if (needElems <= curSizeElems) {
        return curSizeElems;
    }

    // Align allocations to 2 MiB (in elements) and include a slack region,
    // then subtract the slack back out (helps avoid frequent reallocations).
    constexpr size_t kAlignBytes = 2ull * 1024ull * 1024ull;
    const size_t alignElems = std::max<size_t>(1, kAlignBytes / elementSize);

    const size_t slackVecs = std::min<size_t>(2048, (size_t)blockSize_);
    const size_t slackElems = slackVecs * (size_t)dim_;

    const size_t retElems =
            (size_t)utils::roundUp(needElems + slackElems, alignElems);
    const size_t capElems = retElems - slackElems;
    return std::min(std::max(capElems, needElems), maxElems);
}

void FlatIndex::reserve(idx_t numVecs, aclrtStream stream) {
    FAISS_THROW_IF_NOT_MSG(numVecs >= 0, "numVecs must be >= 0");
    DeviceScope scope(getCurrentDevice());
    allocInfo_.stream = stream;

    if (numVecs == 0) {
        return;
    }

    // Required number of blocks to hold `numVecs` vectors.
    const idx_t needBlocks = utils::divUp(numVecs, blockSize_);
    FAISS_THROW_IF_NOT_MSG(needBlocks >= 1, "needBlocks must be >= 1");
    const size_t fullElems = (size_t)blockSize_ * (size_t)dim_;

    if (useFloat16_) {
        // Ensure we have at least `needBlocks` block objects. Do not shrink if
        // we already reserved more blocks (e.g., outer pre-reserve + per-page
        // reserve).
        while (rawData16Blocks_.size() < (size_t)needBlocks) {
            rawData16Blocks_.push_back(std::make_unique<DeviceVector<Half>>(
                    resources_, allocInfo_));
            if (metric_ == METRIC_L2) {
                normsBlocks_.push_back(std::make_unique<DeviceVector<Half>>(
                        resources_, allocInfo_));
            }
        }

        // All non-last blocks must be fully allocated, since they may become
        // "middle blocks" as we grow further.
        for (idx_t b = 0; b < needBlocks - 1; ++b) {
            if (rawData16Blocks_[(size_t)b]->size() < fullElems) {
                rawData16Blocks_[(size_t)b]->resize(fullElems, stream);
            }
            if (metric_ == METRIC_L2 &&
                normsBlocks_[(size_t)b]->size() < (size_t)blockSize_) {
                normsBlocks_[(size_t)b]->resize((size_t)blockSize_, stream);
            }
        }

        // Last block: allocate only what we need (with growth policy).
        const idx_t lastBlock = needBlocks - 1;
        const idx_t vecNumInLastBlock = numVecs - lastBlock * blockSize_;
        FAISS_THROW_IF_NOT_MSG(
                vecNumInLastBlock > 0 && vecNumInLastBlock <= blockSize_,
                "bad vecNumInLastBlock");

        const size_t curSizeElems = rawData16Blocks_[(size_t)lastBlock]->size();
        const size_t wantSizeElems = getDbBlockCapacityElems_(
                (size_t)vecNumInLastBlock, curSizeElems);
        if (wantSizeElems > curSizeElems) {
            rawData16Blocks_[(size_t)lastBlock]->resize(wantSizeElems, stream);
        }
        if (metric_ == METRIC_L2 &&
            normsBlocks_[(size_t)lastBlock]->size() <
                    (size_t)vecNumInLastBlock) {
            normsBlocks_[(size_t)lastBlock]->resize(
                    (size_t)vecNumInLastBlock, stream);
        }
    } else {
        // Ensure we have at least `needBlocks` block objects. Do not shrink if
        // we already reserved more blocks (e.g., outer pre-reserve + per-page
        // reserve).
        while (rawData32Blocks_.size() < (size_t)needBlocks) {
            rawData32Blocks_.push_back(std::make_unique<DeviceVector<float>>(
                    resources_, allocInfo_));
            if (metric_ == METRIC_L2) {
                normsBlocks_.push_back(std::make_unique<DeviceVector<Half>>(
                        resources_, allocInfo_));
            }
        }

        // All non-last blocks must be fully allocated, since they may become
        // "middle blocks" as we grow further.
        for (idx_t b = 0; b < needBlocks - 1; ++b) {
            if (rawData32Blocks_[(size_t)b]->size() < fullElems) {
                rawData32Blocks_[(size_t)b]->resize(fullElems, stream);
            }
            if (metric_ == METRIC_L2 &&
                normsBlocks_[(size_t)b]->size() < (size_t)blockSize_) {
                normsBlocks_[(size_t)b]->resize((size_t)blockSize_, stream);
            }
        }

        // Last block: allocate only what we need (with growth policy).
        const idx_t lastBlock = needBlocks - 1;
        const idx_t vecNumInLastBlock = numVecs - lastBlock * blockSize_;
        FAISS_THROW_IF_NOT_MSG(
                vecNumInLastBlock > 0 && vecNumInLastBlock <= blockSize_,
                "bad vecNumInLastBlock");

        const size_t curSizeElems = rawData32Blocks_[(size_t)lastBlock]->size();
        const size_t wantSizeElems = getDbBlockCapacityElems_(
                (size_t)vecNumInLastBlock, curSizeElems);
        if (wantSizeElems > curSizeElems) {
            rawData32Blocks_[(size_t)lastBlock]->resize(wantSizeElems, stream);
        }
        if (metric_ == METRIC_L2 &&
            normsBlocks_[(size_t)lastBlock]->size() <
                    (size_t)vecNumInLastBlock) {
            normsBlocks_[(size_t)lastBlock]->resize(
                    (size_t)vecNumInLastBlock, stream);
        }
    }
}

void FlatIndex::add(const float* x, idx_t n, aclrtStream stream) {
    FAISS_THROW_IF_NOT_MSG(n >= 0, "n must be >= 0");
    if (n == 0) {
        return;
    }
    FAISS_THROW_IF_NOT_MSG(x, "x is null");

    DeviceScope scope(getCurrentDevice());
    allocInfo_.stream = stream;

    // Ensure blocks are sized for (num_ + n).
    reserve(num_ + n, stream);

    const size_t addElems = (size_t)n * (size_t)dim_;
    const idx_t startId = num_;

    if (useFloat16_) {
        // Host float -> device float (temp) -> NPU cast -> device half ->
        // blocks
        DeviceTensor<float, 1, true> devFloatBuf(
                resources_, allocInfo_, {(idx_t)addElems});
        toDevice(x, devFloatBuf, stream);
        DeviceTensor<Half, 1, true> devHalfBuf(
                resources_, allocInfo_, {(idx_t)addElems});
        ACL_VERIFY(DataCast::cast(stream, devFloatBuf, devHalfBuf));

        copyFp16ToBlocks(
                rawData16Blocks_,
                blockSize_,
                dim_,
                startId,
                devHalfBuf.data(),
                addElems,
                ACL_MEMCPY_DEVICE_TO_DEVICE,
                stream);
    } else {
        copyFp32ToBlocks(
                rawData32Blocks_,
                blockSize_,
                dim_,
                startId,
                x,
                addElems,
                ACL_MEMCPY_HOST_TO_DEVICE,
                stream);
    }
    if (metric_ == METRIC_L2) {
        if (useFloat16_) {
            computeL2NormsForBlockRange<Half, Half>(
                    rawData16Blocks_,
                    normsBlocks_,
                    blockSize_,
                    dim_,
                    startId,
                    n,
                    resources_,
                    stream);
        } else {
            computeL2NormsForBlockRange<float, Half>(
                    rawData32Blocks_,
                    normsBlocks_,
                    blockSize_,
                    dim_,
                    startId,
                    n,
                    resources_,
                    stream);
        }
    }

    num_ += n;
}

void FlatIndex::reset() {
    num_ = 0;
    rawData16Blocks_.clear();
    rawData32Blocks_.clear();
    normsBlocks_.clear();
}

void FlatIndex::query(
        const Half* queriesDev,
        idx_t nq,
        int k,
        float* outDistances,
        idx_t* outLabels,
        aclrtStream stream) const {
    if (nq == 0) {
        return;
    }
    FAISS_THROW_IF_NOT_MSG(queriesDev, "queriesDev is null");
    FAISS_THROW_IF_NOT_MSG(k > 0, "k must be > 0");
    FAISS_THROW_IF_NOT_MSG(
            streamAicpuInitialized_, "streamAicpu not initialized");
    FAISS_THROW_IF_NOT_MSG(streamAicpu_ != nullptr, "streamAicpu is null");
    FAISS_NPU_LOG(
            FAISS_NPU_LVL_VERBOSE,
            logMask(),
            "FlatIndex query: nq=%lld k=%d ntotal=%lld metric=%d",
            static_cast<long long>(nq),
            k,
            static_cast<long long>(num_),
            static_cast<int>(metric_));
    const auto& topkOps = getFlatTopkCpuOps();
    // 是否跳过 mDist 清零：按芯片判定（A5 跳过，A2/A3 保留）
    const bool skipMemset = skipMDistMemset();
    const FlatDistanceIPOps* distanceIpOps = nullptr;
    const FlatDistanceL2Ops* distanceL2Ops = nullptr;
    if (metric_ == METRIC_INNER_PRODUCT) {
        distanceIpOps = &getFlatDistanceIPOps();
    } else {
        distanceL2Ops = &getFlatDistanceL2Ops();
    }
    FAISS_THROW_IF_NOT_MSG(
            topkOps.topkFlatCpuGetWorkspaceSize,
            "Failed to get aclnnFaissTopkFlatCpuGetWorkspaceSize");
    FAISS_THROW_IF_NOT_MSG(
            topkOps.topkFlatCpu, "Failed to get aclnnFaissTopkFlatCpu");

    // Ops parameter constants
    const int32_t coreNum = faiss::npu::NpuSocInfo::getInstance().getCoreNum();
    constexpr int32_t burstLen = 64;
    // codes 需按 (blockSize/cubeAlign, dim/cubeAlign, cubeAlign, cubeAlign)
    // 重排， 算子侧 op_kernel_common.h 的 CUBE_ALIGN 固定为 16： L2 算子用
    // tiling.codeSize = shape[0] * CUBE_ALIGN 作为输出行距基准， 必须等于
    // blockSize_（本例 262144），因此 cubeAlign 必须与 CUBE_ALIGN 一致。
    constexpr int32_t cubeAlign = 16;
    constexpr int32_t sizeAlign = 16;
    constexpr int32_t flagSize = 16;
    constexpr int32_t topkAttr = 9;
    // OpSize offset
    constexpr int IDX_ACTUAL_NUM = 0;
    constexpr int IDX_COMP_OFFSET = 1;
    constexpr int IDX_MASK_LEN = 2;
    constexpr int IDX_USE_MASK = 3;
    // Others
    idx_t pageNum = utils::divUp(num_, pageSize_);
    const int32_t burstSize = utils::divUp(blockSize_, burstLen) * 2;
    aclrtStream streamAicpu = streamAicpu_;

    // Queries tensor
    aclTensor* queries = nullptr;
    auto ret = CreateAclTensorFromDevice(
            const_cast<Half*>(queriesDev), {nq, dim_}, ACL_FLOAT16, &queries);
    if (ret != ACL_SUCCESS) {
        FAISS_NPU_LOG(
                FAISS_NPU_LVL_ERROR,
                logMask(),
                "queriesDeviceAddr failed! (ret=%d)",
                ret);
        return;
    }

    // Keep both outputs in one allocation for a single D2H transfer.
    const size_t resultCount = static_cast<size_t>(nq) * k;
    const size_t resultDistBytes = resultCount * sizeof(uint16_t);
    const size_t resultLabelsOffset = (resultDistBytes + 511) / 512 * 512;
    const size_t resultBytes =
            resultLabelsOffset + resultCount * sizeof(uint32_t);
    DeviceTensor<uint8_t, 1, true> topkResultBuf(
            resources_,
            makeTempAlloc(AllocType::TemporaryMemoryBuffer, streamAicpu),
            {static_cast<idx_t>(resultBytes)});

    // Topk output - distances
    aclTensor* topkDistTensor = nullptr;
    ret = CreateAclTensorFromDevice(
            topkResultBuf.data(), {nq, k}, ACL_FLOAT16, &topkDistTensor);
    if (ret != ACL_SUCCESS) {
        FAISS_NPU_LOG(
                FAISS_NPU_LVL_ERROR,
                logMask(),
                "create topkDistTensor failed! (ret=%d)",
                ret);
        return;
    }

    // Topk output - labels
    aclTensor* topkLabelsTensor = nullptr;
    ret = CreateAclTensorFromDevice(
            topkResultBuf.data() + resultLabelsOffset,
            {nq, k},
            ACL_UINT32,
            &topkLabelsTensor);
    if (ret != ACL_SUCCESS) {
        FAISS_NPU_LOG(
                FAISS_NPU_LVL_ERROR,
                logMask(),
                "create topkLabelsTensor failed! (ret=%d)",
                ret);
        return;
    }

    // Block resource management structure
    struct BlockResource {
        aclTensor* codes;
        aclTensor* distView;
        aclTensor* mDistView;
        aclTensor* actualSizeView;
        aclTensor* flagView;
        aclTensor* l2PreNorm;
    };

    for (idx_t pageId = 0; pageId < pageNum; ++pageId) {
        // Topk workspace
        DeviceTensor<uint8_t, 1, true> workspaceAicpuBuf(
                resources_, {(idx_t)0}, true, streamAicpu);
        uint64_t workspaceAicpuSize = 0;
        void* workspaceAicpuAddr = nullptr;

        // Calculate current page range
        const idx_t pageOffset = pageId * pageSize_;
        const idx_t pageComputeNum = std::min(num_ - pageOffset, pageSize_);
        const idx_t blockOffset = pageOffset / blockSize_;
        const idx_t blockNum = utils::divUp(pageComputeNum, blockSize_);
        const idx_t blockMaskSize = utils::divUp(blockSize_, 8);
        const idx_t asc = (metric_ == METRIC_INNER_PRODUCT) ? 0 : 1;
        const idx_t quickTopk = 1;

        // Page-level Tensor creation
        aclTensor* blockDistTensor = nullptr;
        aclTensor* blockMDistTensor = nullptr;
        aclTensor* opFlag = nullptr;
        aclTensor* opSize = nullptr;
        aclTensor* attr = nullptr;
        aclTensor* mask = nullptr;

        DeviceTensor<uint16_t, 3, true> blockDistBuf(
                resources_,
                makeTempAlloc(AllocType::TemporaryMemoryBuffer, streamAicpu),
                {blockNum, nq, blockSize_});
        DeviceTensor<uint16_t, 3, true> blockMDistBuf(
                resources_,
                makeTempAlloc(AllocType::TemporaryMemoryBuffer, streamAicpu),
                {blockNum, nq, burstSize});
        // Padding between mDist and opFlag to prevent DataCopy overflow
        // from corrupting opFlag. The faiss_dist_flat_l2 operator uses 16-byte
        // DataCopy for mDist, which can overflow by up to 16 bytes on the
        // last copy; without padding this overwrites opFlag and corrupts
        // topk results.
        DeviceTensor<uint8_t, 1, true> mDistPadding(
                resources_,
                makeTempAlloc(AllocType::TemporaryMemoryBuffer, streamAicpu),
                {(idx_t)512});
        DeviceTensor<uint8_t, 2, true> maskBuf(
                resources_,
                makeTempAlloc(AllocType::TemporaryMemoryBuffer, streamAicpu),
                {nq, blockMaskSize});
        uint32_t opFlagSize =
                static_cast<uint32_t>(blockNum * coreNum * flagSize) *
                sizeof(uint16_t);
        uint32_t opSizeLen =
                static_cast<uint32_t>(blockNum * coreNum * sizeAlign) *
                sizeof(uint32_t);
        uint32_t attrsSize = topkAttr * sizeof(int64_t);
        uint32_t continuousMemSize = opFlagSize + attrsSize + opSizeLen;
        DeviceTensor<uint8_t, 1, true> continuousMem(
                resources_,
                makeTempAlloc(AllocType::TemporaryMemoryBuffer, streamAicpu),
                {(idx_t)continuousMemSize});

        // Use continuous memory on device
        std::vector<uint8_t> continuousValue(continuousMemSize, 0);
        uint8_t* data = continuousValue.data();
        uint32_t* opSizeData = reinterpret_cast<uint32_t*>(data + opFlagSize);
        for (int i = 0; i < blockNum; ++i) {
            int offset = i * blockSize_;
            int opSizeHostIdx = i * coreNum * sizeAlign;
            opSizeData[opSizeHostIdx + IDX_ACTUAL_NUM] = std::min(
                    static_cast<uint32_t>(pageComputeNum - offset),
                    static_cast<uint32_t>(blockSize_));
            opSizeData[opSizeHostIdx + IDX_COMP_OFFSET] =
                    static_cast<uint32_t>(pageOffset) +
                    static_cast<uint32_t>(offset);
            opSizeData[opSizeHostIdx + IDX_MASK_LEN] = 0;
            opSizeData[opSizeHostIdx + IDX_USE_MASK] = 0;
        }
        int64_t* attrs =
                reinterpret_cast<int64_t*>(data + opFlagSize + opSizeLen);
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

        ret = CreateAclTensorFromDevice(
                blockDistBuf.data(),
                {blockNum, nq, blockSize_},
                ACL_FLOAT16,
                &blockDistTensor);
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
                &blockMDistTensor);
        if (ret != ACL_SUCCESS) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_ERROR,
                    logMask(),
                    "create blockMDistTensor failed! (ret=%d)",
                    ret);
            return;
        }
        ret = CreateAclTensorFromDevice(
                opFlagMem, {blockNum, coreNum, flagSize}, ACL_UINT16, &opFlag);
        if (ret != ACL_SUCCESS) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_ERROR,
                    logMask(),
                    "flagHost failed! (ret=%d)",
                    ret);
            return;
        }
        ret = CreateAclTensorFromDevice(
                opSizeMem, {blockNum, coreNum, sizeAlign}, ACL_UINT32, &opSize);
        if (ret != ACL_SUCCESS) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_ERROR,
                    logMask(),
                    "sizeHost failed! (ret=%d)",
                    ret);
            return;
        }
        ret = CreateAclTensorFromDevice(attrMem, {topkAttr}, ACL_INT64, &attr);
        if (ret != ACL_SUCCESS) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_ERROR,
                    logMask(),
                    "attrHost failed! (ret=%d)",
                    ret);
            return;
        }
        ret = CreateAclTensorFromDevice(
                maskBuf.data(), {nq, blockMaskSize}, ACL_UINT8, &mask);
        if (ret != ACL_SUCCESS) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_ERROR,
                    logMask(),
                    "maskHost failed! (ret=%d)",
                    ret);
            return;
        }

        // Call topk operator, wait for distance operator results and compute
        // topk
        aclOpExecutor* executorAicpu = nullptr;
        ret = topkOps.topkFlatCpuGetWorkspaceSize(
                blockDistTensor,
                blockMDistTensor,
                opSize,
                opFlag,
                attr,
                k,
                topkDistTensor,
                topkLabelsTensor,
                &workspaceAicpuSize,
                &executorAicpu);
        if (workspaceAicpuSize > 0) {
            workspaceAicpuBuf = DeviceTensor<uint8_t, 1, true>(
                    resources_, {(idx_t)workspaceAicpuSize}, true, streamAicpu);
            workspaceAicpuAddr = workspaceAicpuBuf.data();
        }
        ret = topkOps.topkFlatCpu(
                workspaceAicpuAddr,
                workspaceAicpuSize,
                executorAicpu,
                streamAicpu);
        if (ret != ACL_SUCCESS) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_ERROR,
                    logMask(),
                    "aclnnTopkFlat failed. ret=%d",
                    ret);
            return;
        }

        std::vector<BlockResource> blockResources;
        const int dim1 = utils::divUp(blockSize_, cubeAlign);
        const int dim2 = utils::divUp(dim_, cubeAlign);

        for (size_t blockIdx = 0; blockIdx < blockNum; ++blockIdx) {
            // DistanceFlat workspace
            DeviceTensor<uint8_t, 1, true> workspaceBuf(
                    resources_, {(idx_t)0}, true, stream);
            uint64_t workspaceSize = 0;
            void* workspaceAddr = nullptr;

            // Block-level Tensor creation
            aclTensor* codes = nullptr;
            aclTensor* actualSizeView = nullptr;
            aclTensor* distView = nullptr;
            aclTensor* mDistView = nullptr;
            aclTensor* flagView = nullptr;

            void* codesDeviceAddr =
                    rawData16Blocks_[blockOffset + blockIdx]->data();
            std::vector<int64_t> codesShape = {
                    dim1, dim2, cubeAlign, cubeAlign};
            ret = CreateAclTensorFromDevice(
                    codesDeviceAddr, codesShape, ACL_FLOAT16, &codes);
            if (ret != ACL_SUCCESS) {
                FAISS_NPU_LOG(
                        FAISS_NPU_LVL_ERROR,
                        logMask(),
                        "codesDeviceAddr failed! (ret=%d)",
                        ret);
                return;
            }

            if (metric_ == METRIC_INNER_PRODUCT) {
                // METRIC_INNER_PRODUCT
                // Create dist view
                const size_t distOffset =
                        blockIdx * nq * blockSize_ * sizeof(uint16_t);
                ret = CreateAclTensorFromDevice(
                        reinterpret_cast<void*>(
                                reinterpret_cast<uintptr_t>(
                                        blockDistBuf.data()) +
                                distOffset),
                        {nq, blockSize_},
                        ACL_FLOAT16,
                        &distView);
                if (ret != ACL_SUCCESS) {
                    FAISS_NPU_LOG(
                            FAISS_NPU_LVL_ERROR,
                            logMask(),
                            "create distView failed! (ret=%d)",
                            ret);
                    return;
                }

                // Create mDist view
                const size_t mDistOffset =
                        blockIdx * nq * burstSize * sizeof(uint16_t);
                ret = CreateAclTensorFromDevice(
                        reinterpret_cast<void*>(
                                reinterpret_cast<uintptr_t>(
                                        blockMDistBuf.data()) +
                                mDistOffset),
                        {nq, burstSize},
                        ACL_FLOAT16,
                        &mDistView);
                if (ret != ACL_SUCCESS) {
                    FAISS_NPU_LOG(
                            FAISS_NPU_LVL_ERROR,
                            logMask(),
                            "create mDistView failed! (ret=%d)",
                            ret);
                    return;
                }

                // Create actualSize view
                const size_t actualSizeOffset =
                        blockIdx * coreNum * sizeAlign * sizeof(uint32_t);
                ret = CreateAclTensorFromDevice(
                        reinterpret_cast<void*>(
                                reinterpret_cast<uintptr_t>(opSizeMem) +
                                actualSizeOffset),
                        {coreNum, sizeAlign},
                        ACL_UINT32,
                        &actualSizeView);
                if (ret != ACL_SUCCESS) {
                    FAISS_NPU_LOG(
                            FAISS_NPU_LVL_ERROR,
                            logMask(),
                            "create actualSizeView failed! (ret=%d)",
                            ret);
                    return;
                }

                // Create flag view
                const size_t flagOffset =
                        blockIdx * coreNum * flagSize * sizeof(uint16_t);
                ret = CreateAclTensorFromDevice(
                        reinterpret_cast<void*>(
                                reinterpret_cast<uintptr_t>(opFlagMem) +
                                flagOffset),
                        {coreNum, flagSize},
                        ACL_UINT16,
                        &flagView);
                if (ret != ACL_SUCCESS) {
                    FAISS_NPU_LOG(
                            FAISS_NPU_LVL_ERROR,
                            logMask(),
                            "create flagView failed! (ret=%d)",
                            ret);
                    return;
                }

                // Call faiss_dist_flat_ip operator
                aclOpExecutor* executor = nullptr;
                ret = distanceIpOps->distanceFlatIpGetWorkspaceSize(
                        queries,
                        mask,
                        codes,
                        actualSizeView,
                        distView,
                        mDistView,
                        flagView,
                        &workspaceSize,
                        &executor);
                if (ret != ACL_SUCCESS) {
                    FAISS_NPU_LOG(
                            FAISS_NPU_LVL_ERROR,
                            logMask(),
                            "aclnnDistanceFlatIpGetWorkspaceSize failed. ret=%d",
                            ret);
                    return;
                }
                if (workspaceSize > 0) {
                    workspaceBuf = DeviceTensor<uint8_t, 1, true>(
                            resources_, {(idx_t)workspaceSize}, true, stream);
                    workspaceAddr = workspaceBuf.data();
                }
                ret = distanceIpOps->distanceFlatIp(
                        workspaceAddr, workspaceSize, executor, stream);
                if (ret != ACL_SUCCESS) {
                    FAISS_NPU_LOG(
                            FAISS_NPU_LVL_ERROR,
                            logMask(),
                            "aclnnDistanceFlatIp failed. ret=%d",
                            ret);
                    return;
                }

                //  Save resources to be released into array
                blockResources.push_back(
                        {codes,
                         distView,
                         mDistView,
                         actualSizeView,
                         flagView,
                         nullptr});

            } else {
                // METRIC_L2
                // Create dist view
                const size_t distOffset =
                        blockIdx * nq * blockSize_ * sizeof(uint16_t);
                ret = CreateAclTensorFromDevice(
                        reinterpret_cast<void*>(
                                reinterpret_cast<uintptr_t>(
                                        blockDistBuf.data()) +
                                distOffset),
                        {nq, blockSize_},
                        ACL_FLOAT16,
                        &distView);
                if (ret != ACL_SUCCESS) {
                    FAISS_NPU_LOG(
                            FAISS_NPU_LVL_ERROR,
                            logMask(),
                            "create distView failed! (ret=%d)",
                            ret);
                    return;
                }

                // Create mDist view
                const size_t mDistOffset =
                        blockIdx * nq * burstSize * sizeof(uint16_t);
                ret = CreateAclTensorFromDevice(
                        reinterpret_cast<void*>(
                                reinterpret_cast<uintptr_t>(
                                        blockMDistBuf.data()) +
                                mDistOffset),
                        {nq, burstSize},
                        ACL_FLOAT16,
                        &mDistView);
                if (ret != ACL_SUCCESS) {
                    FAISS_NPU_LOG(
                            FAISS_NPU_LVL_ERROR,
                            logMask(),
                            "create mDistView failed! (ret=%d)",
                            ret);
                    return;
                }

                // Create actualSize view
                const size_t actualSizeOffset =
                        blockIdx * coreNum * sizeAlign * sizeof(uint32_t);
                ret = CreateAclTensorFromDevice(
                        reinterpret_cast<void*>(
                                reinterpret_cast<uintptr_t>(opSizeMem) +
                                actualSizeOffset),
                        {coreNum, sizeAlign},
                        ACL_UINT32,
                        &actualSizeView);
                if (ret != ACL_SUCCESS) {
                    FAISS_NPU_LOG(
                            FAISS_NPU_LVL_ERROR,
                            logMask(),
                            "create actualSizeView failed! (ret=%d)",
                            ret);
                    return;
                }

                // Create flag view
                const size_t flagOffset =
                        blockIdx * coreNum * flagSize * sizeof(uint16_t);
                ret = CreateAclTensorFromDevice(
                        reinterpret_cast<void*>(
                                reinterpret_cast<uintptr_t>(opFlagMem) +
                                flagOffset),
                        {coreNum, flagSize},
                        ACL_UINT16,
                        &flagView);
                if (ret != ACL_SUCCESS) {
                    FAISS_NPU_LOG(
                            FAISS_NPU_LVL_ERROR,
                            logMask(),
                            "create flagView failed! (ret=%d)",
                            ret);
                    return;
                }

                // Create l2PreNorm
                aclTensor* l2PreNorm = nullptr;
                void* l2PreNormDeviceAddr =
                        normsBlocks_[blockOffset + blockIdx]->data();
                std::vector<int64_t> l2PreNormShape = {blockSize_};
                ret = CreateAclTensorFromDevice(
                        l2PreNormDeviceAddr,
                        l2PreNormShape,
                        ACL_FLOAT16,
                        &l2PreNorm);
                if (ret != ACL_SUCCESS) {
                    FAISS_NPU_LOG(
                            FAISS_NPU_LVL_ERROR,
                            logMask(),
                            "l2PreNormDeviceAddr failed! (ret=%d)",
                            ret);
                    return;
                }

                // Clear mDist before calling the L2 distance operator.
                // The faiss_dist_flat_l2 operator writes mDist using 16-byte
                // DataCopy which may not overwrite all prior data; stale
                // values from a previous block can corrupt topk results.
                if (!skipMemset) {
                    size_t mDistBytes =
                            (size_t)nq * burstSize * sizeof(uint16_t);
                    ACL_VERIFY(aclrtMemset(
                            reinterpret_cast<void*>(
                                    reinterpret_cast<uintptr_t>(
                                            blockMDistBuf.data()) +
                                    blockIdx * nq * burstSize *
                                            sizeof(uint16_t)),
                            mDistBytes,
                            0,
                            mDistBytes));
                }

                // Call faiss_dist_flat_l2 operator
                aclOpExecutor* executor = nullptr;
                ret = distanceL2Ops->distanceFlatL2GetWorkspaceSize(
                        queries,
                        mask,
                        codes,
                        l2PreNorm,
                        actualSizeView,
                        distView,
                        mDistView,
                        flagView,
                        &workspaceSize,
                        &executor);
                if (ret != ACL_SUCCESS) {
                    FAISS_NPU_LOG(
                            FAISS_NPU_LVL_ERROR,
                            logMask(),
                            "aclnnDistanceFlatL2GetWorkspaceSize failed. ret=%d",
                            ret);
                    return;
                }
                if (workspaceSize > 0) {
                    workspaceBuf = DeviceTensor<uint8_t, 1, true>(
                            resources_, {(idx_t)workspaceSize}, true, stream);
                    workspaceAddr = workspaceBuf.data();
                }
                ret = distanceL2Ops->distanceFlatL2(
                        workspaceAddr, workspaceSize, executor, stream);
                if (ret != ACL_SUCCESS) {
                    FAISS_NPU_LOG(
                            FAISS_NPU_LVL_ERROR,
                            logMask(),
                            "aclnnDistanceFlatL2 failed. ret=%d",
                            ret);
                    return;
                }

                blockResources.push_back(
                        {codes,
                         distView,
                         mDistView,
                         actualSizeView,
                         flagView,
                         l2PreNorm});
            }
        }

        ret = aclrtSynchronizeStream(stream);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
                  return);
        ret = aclrtSynchronizeStream(streamAicpu);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
                  return);

        // Release block-level resources
        for (auto& res : blockResources) {
            aclDestroyTensor(res.codes);
            aclDestroyTensor(res.distView);
            aclDestroyTensor(res.mDistView);
            aclDestroyTensor(res.actualSizeView);
            aclDestroyTensor(res.flagView);
            if (res.l2PreNorm) {
                aclDestroyTensor(res.l2PreNorm);
            }
        }
        // Release page-level resources
        aclDestroyTensor(blockDistTensor);
        aclDestroyTensor(blockMDistTensor);
        aclDestroyTensor(opFlag);
        aclDestroyTensor(opSize);
        aclDestroyTensor(attr);
        aclDestroyTensor(mask);
    }

    // Copy results from device memory to host memory
    std::vector<uint8_t> results(resultBytes);
    fromDevice(topkResultBuf.data(), results.data(), results.size(), stream);

    //  Assign results to output
    for (size_t i = 0; i < resultCount; ++i) {
        uint16_t distance;
        uint32_t label;
        std::memcpy(
                &distance,
                results.data() + i * sizeof(distance),
                sizeof(distance));
        std::memcpy(
                &label,
                results.data() + resultLabelsOffset + i * sizeof(label),
                sizeof(label));
        outDistances[i] = aclFloat16ToFloat(distance);
        outLabels[i] = static_cast<idx_t>(label);
    }

    // Release global resources
    aclDestroyTensor(queries);
    aclDestroyTensor(topkDistTensor);
    aclDestroyTensor(topkLabelsTensor);
}

void FlatIndex::reconstruct(
        idx_t start,
        idx_t n,
        float* out,
        aclrtStream stream) const {
    if (n == 0) {
        return;
    }
    FAISS_THROW_IF_NOT_MSG(
            start >= 0 && start + n <= num_, "reconstruct out of bounds");
    FAISS_THROW_IF_NOT_MSG(out, "out is null");

    // Paged reconstruct: copy only the requested range in chunks.
    DeviceScope scope(getCurrentDevice());

    if (useFloat16_) {
        // Staging buffer for fp16
        auto pinned = resources_->getPinnedMemory();
        size_t stagingBytes = pinned.second;
        Half* stagingPtr = (Half*)pinned.first;
        constexpr size_t kFallbackBytes = 2 * 1024 * 1024;
        std::vector<Half> stagingOwned;
        if (!stagingPtr || stagingBytes < sizeof(Half) * (size_t)dim_) {
            stagingBytes = kFallbackBytes;
            stagingOwned.resize(stagingBytes / sizeof(Half));
            stagingPtr = stagingOwned.data();
        }
        size_t stagingElems = (stagingBytes / sizeof(Half));
        stagingElems = (stagingElems / (size_t)dim_) * (size_t)dim_;
        FAISS_THROW_IF_NOT_MSG(
                stagingElems >= (size_t)dim_,
                "Pinned/staging buffer too small");
        const idx_t blockVecs = (idx_t)(stagingElems / (size_t)dim_);

        for (idx_t cur0 = 0; cur0 < n; cur0 += blockVecs) {
            idx_t curVecs = std::min<idx_t>(blockVecs, n - cur0);
            size_t curElems = (size_t)curVecs * (size_t)dim_;
            size_t curBytes = curElems * sizeof(Half);

            // Copy [start + cur0, start + cur0 + curVecs) into staging.
            const idx_t base0 = start + cur0;
            size_t copiedElems = 0;
            while (copiedElems < curElems) {
                const idx_t curId = base0 + (idx_t)(copiedElems / (size_t)dim_);
                FAISS_THROW_IF_NOT_FMT(
                        curId < num_,
                        "reconstruct: curId %zd out of bounds (num_ %zd)",
                        curId,
                        num_);
                const idx_t block = curId / blockSize_;
                const idx_t off = curId % blockSize_;

                FAISS_THROW_IF_NOT_FMT(
                        (size_t)block < rawData16Blocks_.size(),
                        "reconstruct: block %zd out of bounds (size %zu)",
                        block,
                        rawData16Blocks_.size());
                FAISS_THROW_IF_NOT_MSG(
                        rawData16Blocks_[(size_t)block],
                        "reconstruct: block pointer is null");

                // Get actual block size (in elements)
                const size_t blockSizeElems =
                        rawData16Blocks_[(size_t)block]->size();
                const size_t blockOffsetElems = (size_t)off * (size_t)dim_;

                FAISS_THROW_IF_NOT_FMT(
                        blockOffsetElems < blockSizeElems,
                        "reconstruct: block offset %zu exceeds block size %zu "
                        "(block %zd, off %zd)",
                        blockOffsetElems,
                        blockSizeElems,
                        block,
                        off);

                const idx_t vecsLeftInBlock = blockSize_ - off;
                const idx_t vecsInBlockActual =
                        (idx_t)(blockSizeElems / (size_t)dim_);
                const idx_t vecsLeftInBlockActual = vecsInBlockActual - off;
                const idx_t vecsLeftTotal =
                        curVecs - (idx_t)(copiedElems / (size_t)dim_);
                const idx_t runVecs = std::min(
                        vecsLeftInBlock,
                        std::min(vecsLeftInBlockActual, vecsLeftTotal));

                FAISS_THROW_IF_NOT_FMT(
                        runVecs > 0,
                        "reconstruct: runVecs %zd is invalid (block %zd, off %zd)",
                        runVecs,
                        block,
                        off);

                const size_t runElems = (size_t)runVecs * (size_t)dim_;
                const size_t runBytes = runElems * sizeof(Half);

                FAISS_THROW_IF_NOT_FMT(
                        blockOffsetElems + runElems <= blockSizeElems,
                        "reconstruct: read range [%zu, %zu) exceeds block size %zu",
                        blockOffsetElems,
                        blockOffsetElems + runElems,
                        blockSizeElems);

                FAISS_THROW_IF_NOT_FMT(
                        copiedElems + runElems <= stagingElems,
                        "reconstruct: write range [%zu, %zu) exceeds staging size "
                        "%zu",
                        copiedElems,
                        copiedElems + runElems,
                        stagingElems);

                const Half* srcDev = rawData16Blocks_[(size_t)block]->data() +
                        blockOffsetElems;
                ACL_VERIFY(aclrtMemcpy(
                        stagingPtr + copiedElems,
                        runBytes,
                        srcDev,
                        runBytes,
                        ACL_MEMCPY_DEVICE_TO_HOST));

                copiedElems += runElems;
            }

            // Convert fp16 -> fp32 on host (bulk conversion, may use OpenMP).
            float* dst = out + (size_t)cur0 * (size_t)dim_;
            halfToFloatArray(dst, stagingPtr, curElems);
        }
    } else {
        // Staging buffer for fp32
        auto pinned = resources_->getPinnedMemory();
        size_t stagingBytes = pinned.second;
        float* stagingPtr = (float*)pinned.first;
        constexpr size_t kFallbackBytes = 2 * 1024 * 1024;
        std::vector<float> stagingOwned;
        if (!stagingPtr || stagingBytes < sizeof(float) * (size_t)dim_) {
            stagingBytes = kFallbackBytes;
            stagingOwned.resize(stagingBytes / sizeof(float));
            stagingPtr = stagingOwned.data();
        }
        size_t stagingElems = (stagingBytes / sizeof(float));
        stagingElems = (stagingElems / (size_t)dim_) * (size_t)dim_;
        FAISS_THROW_IF_NOT_MSG(
                stagingElems >= (size_t)dim_,
                "Pinned/staging buffer too small");
        const idx_t blockVecs = (idx_t)(stagingElems / (size_t)dim_);

        for (idx_t cur0 = 0; cur0 < n; cur0 += blockVecs) {
            idx_t curVecs = std::min<idx_t>(blockVecs, n - cur0);
            size_t curElems = (size_t)curVecs * (size_t)dim_;
            size_t curBytes = curElems * sizeof(float);

            // Copy [start + cur0, start + cur0 + curVecs) into staging.
            const idx_t base0 = start + cur0;
            size_t copiedElems = 0;
            while (copiedElems < curElems) {
                const idx_t curId = base0 + (idx_t)(copiedElems / (size_t)dim_);
                FAISS_THROW_IF_NOT_FMT(
                        curId < num_,
                        "reconstruct: curId %zd out of bounds (num_ %zd)",
                        curId,
                        num_);
                const idx_t block = curId / blockSize_;
                const idx_t off = curId % blockSize_;

                FAISS_THROW_IF_NOT_FMT(
                        (size_t)block < rawData32Blocks_.size(),
                        "reconstruct: block %zd out of bounds (size %zu)",
                        block,
                        rawData32Blocks_.size());
                FAISS_THROW_IF_NOT_MSG(
                        rawData32Blocks_[(size_t)block],
                        "reconstruct: block pointer is null");

                // Get actual block size (in elements)
                const size_t blockSizeElems =
                        rawData32Blocks_[(size_t)block]->size();
                const size_t blockOffsetElems = (size_t)off * (size_t)dim_;

                FAISS_THROW_IF_NOT_FMT(
                        blockOffsetElems < blockSizeElems,
                        "reconstruct: block offset %zu exceeds block size %zu "
                        "(block %zd, off %zd)",
                        blockOffsetElems,
                        blockSizeElems,
                        block,
                        off);

                const idx_t vecsLeftInBlock = blockSize_ - off;
                const idx_t vecsInBlockActual =
                        (idx_t)(blockSizeElems / (size_t)dim_);
                const idx_t vecsLeftInBlockActual = vecsInBlockActual - off;
                const idx_t vecsLeftTotal =
                        curVecs - (idx_t)(copiedElems / (size_t)dim_);
                const idx_t runVecs = std::min(
                        vecsLeftInBlock,
                        std::min(vecsLeftInBlockActual, vecsLeftTotal));

                FAISS_THROW_IF_NOT_FMT(
                        runVecs > 0,
                        "reconstruct: runVecs %zd is invalid (block %zd, off %zd)",
                        runVecs,
                        block,
                        off);

                const size_t runElems = (size_t)runVecs * (size_t)dim_;
                const size_t runBytes = runElems * sizeof(float);

                FAISS_THROW_IF_NOT_FMT(
                        blockOffsetElems + runElems <= blockSizeElems,
                        "reconstruct: read range [%zu, %zu) exceeds block size %zu",
                        blockOffsetElems,
                        blockOffsetElems + runElems,
                        blockSizeElems);

                FAISS_THROW_IF_NOT_FMT(
                        copiedElems + runElems <= stagingElems,
                        "reconstruct: write range [%zu, %zu) exceeds staging size "
                        "%zu",
                        copiedElems,
                        copiedElems + runElems,
                        stagingElems);

                const float* srcDev = rawData32Blocks_[(size_t)block]->data() +
                        blockOffsetElems;
                ACL_VERIFY(aclrtMemcpy(
                        stagingPtr + copiedElems,
                        runBytes,
                        srcDev,
                        runBytes,
                        ACL_MEMCPY_DEVICE_TO_HOST));

                copiedElems += runElems;
            }

            // Direct copy fp32 -> fp32 (no conversion needed).
            float* dst = out + (size_t)cur0 * (size_t)dim_;
            std::memcpy(dst, stagingPtr, curBytes);
        }
    }
}

void FlatIndex::reconstruct_batch(
        idx_t n,
        const idx_t* keys,
        float* out,
        aclrtStream stream) const {
    FAISS_THROW_IF_NOT_MSG(n >= 0, "n must be >= 0");
    if (n == 0) {
        return;
    }
    FAISS_THROW_IF_NOT_MSG(keys, "keys is null");
    FAISS_THROW_IF_NOT_MSG(out, "out is null");

    DeviceScope scope(getCurrentDevice());

    if (useFloat16_) {
        // Staging buffer for one vector (fp16)
        auto pinned = resources_->getPinnedMemory();
        size_t stagingBytes = pinned.second;
        Half* stagingPtr = (Half*)pinned.first;

        std::vector<Half> stagingOwned;
        if (!stagingPtr || stagingBytes < sizeof(Half) * (size_t)dim_) {
            stagingOwned.resize((size_t)dim_);
            stagingPtr = stagingOwned.data();
            stagingBytes = sizeof(Half) * (size_t)dim_;
        }

        for (idx_t i = 0; i < n; ++i) {
            idx_t key = keys[i];
            FAISS_THROW_IF_NOT_MSG(
                    key >= 0 && key < num_,
                    "reconstruct_batch key out of bounds");

            const idx_t block = key / blockSize_;
            const idx_t off = key % blockSize_;

            FAISS_THROW_IF_NOT_FMT(
                    (size_t)block < rawData16Blocks_.size(),
                    "reconstruct_batch: block %zd out of bounds (size %zu)",
                    block,
                    rawData16Blocks_.size());
            FAISS_THROW_IF_NOT_MSG(
                    rawData16Blocks_[(size_t)block],
                    "reconstruct_batch: block pointer is null");

            // Get actual block size (in elements)
            const size_t blockSizeElems =
                    rawData16Blocks_[(size_t)block]->size();
            const size_t blockOffsetElems = (size_t)off * (size_t)dim_;

            FAISS_THROW_IF_NOT_FMT(
                    blockOffsetElems < blockSizeElems,
                    "reconstruct_batch: block offset %zu exceeds block size %zu "
                    "(block %zd, off %zd, key %zd)",
                    blockOffsetElems,
                    blockSizeElems,
                    block,
                    off,
                    key);

            FAISS_THROW_IF_NOT_FMT(
                    blockOffsetElems + (size_t)dim_ <= blockSizeElems,
                    "reconstruct_batch: read range [%zu, %zu) exceeds block size "
                    "%zu (block %zd, off %zd, key %zd)",
                    blockOffsetElems,
                    blockOffsetElems + (size_t)dim_,
                    blockSizeElems,
                    block,
                    off,
                    key);

            const Half* srcDev =
                    rawData16Blocks_[(size_t)block]->data() + blockOffsetElems;
            ACL_VERIFY(aclrtMemcpy(
                    stagingPtr,
                    sizeof(Half) * (size_t)dim_,
                    srcDev,
                    sizeof(Half) * (size_t)dim_,
                    ACL_MEMCPY_DEVICE_TO_HOST));

            float* dst = out + (size_t)i * (size_t)dim_;
            halfToFloatArray(dst, stagingPtr, (size_t)dim_);
        }
    } else {
        // Staging buffer for one vector (fp32)
        auto pinned = resources_->getPinnedMemory();
        size_t stagingBytes = pinned.second;
        float* stagingPtr = (float*)pinned.first;

        std::vector<float> stagingOwned;
        if (!stagingPtr || stagingBytes < sizeof(float) * (size_t)dim_) {
            stagingOwned.resize((size_t)dim_);
            stagingPtr = stagingOwned.data();
            stagingBytes = sizeof(float) * (size_t)dim_;
        }

        for (idx_t i = 0; i < n; ++i) {
            idx_t key = keys[i];
            FAISS_THROW_IF_NOT_MSG(
                    key >= 0 && key < num_,
                    "reconstruct_batch key out of bounds");

            const idx_t block = key / blockSize_;
            const idx_t off = key % blockSize_;

            FAISS_THROW_IF_NOT_FMT(
                    (size_t)block < rawData32Blocks_.size(),
                    "reconstruct_batch: block %zd out of bounds (size %zu)",
                    block,
                    rawData32Blocks_.size());
            FAISS_THROW_IF_NOT_MSG(
                    rawData32Blocks_[(size_t)block],
                    "reconstruct_batch: block pointer is null");

            // Get actual block size (in elements)
            const size_t blockSizeElems =
                    rawData32Blocks_[(size_t)block]->size();
            const size_t blockOffsetElems = (size_t)off * (size_t)dim_;

            FAISS_THROW_IF_NOT_FMT(
                    blockOffsetElems < blockSizeElems,
                    "reconstruct_batch: block offset %zu exceeds block size %zu "
                    "(block %zd, off %zd, key %zd)",
                    blockOffsetElems,
                    blockSizeElems,
                    block,
                    off,
                    key);

            FAISS_THROW_IF_NOT_FMT(
                    blockOffsetElems + (size_t)dim_ <= blockSizeElems,
                    "reconstruct_batch: read range [%zu, %zu) exceeds block size "
                    "%zu (block %zd, off %zd, key %zd)",
                    blockOffsetElems,
                    blockOffsetElems + (size_t)dim_,
                    blockSizeElems,
                    block,
                    off,
                    key);

            const float* srcDev =
                    rawData32Blocks_[(size_t)block]->data() + blockOffsetElems;
            ACL_VERIFY(aclrtMemcpy(
                    stagingPtr,
                    sizeof(float) * (size_t)dim_,
                    srcDev,
                    sizeof(float) * (size_t)dim_,
                    ACL_MEMCPY_DEVICE_TO_HOST));

            float* dst = out + (size_t)i * (size_t)dim_;
            std::memcpy(dst, stagingPtr, sizeof(float) * (size_t)dim_);
        }
    }
}

DistanceFlatIPCalculator* FlatIndex::getDistanceCalculator() const {
    if (!distanceCalculator_) {
        // Ensure creation in the correct device context (consistent with GPU
        // pattern) getCurrentDevice() should return the correct device at this
        // point
        int deviceId = getCurrentDevice();
        // Shape parameters (blockSize, burstLen, burstBlockRatio) are now
        // obtained from input tensors
        distanceCalculator_ = std::make_unique<DistanceFlatIPCalculator>(
                resources_, deviceId);
    }
    return distanceCalculator_.get();
}

FlatIndex::~FlatIndex() {
    if (streamAicpuInitialized_ && streamAicpu_ != nullptr) {
        aclrtDestroyStream(streamAicpu_);
        streamAicpu_ = nullptr;
        streamAicpuInitialized_ = false;
    }

    // distanceCalculator_ will be automatically destroyed here
    // Since DistanceFlatIPCalculator is now fully defined in FlatIndex.cpp
    // (via #include <faiss/npu/utils/DistanceFlatIP.h>), the destructor can be
    // called
}

} // namespace npu
} // namespace faiss
