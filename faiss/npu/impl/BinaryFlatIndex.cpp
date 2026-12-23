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

#include <faiss/npu/impl/BinaryFlatIndex.h>
#include <faiss/npu/impl/BinaryFlatTopK.h>
#include <faiss/npu/impl/IndexUtils.h>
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
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace faiss {
namespace npu {

namespace {

// AICPU topk layout constants; kBurstLen must match the distance kernels'
// BURST_LEN.
constexpr int32_t kBurstLen = 128;
constexpr int32_t kSizeAlign = 8;
constexpr int32_t kFlagSize = 16;
constexpr int32_t kTopkAttr = 9;
constexpr int kIdxActualNum = 0;
constexpr int kIdxCompOffset = 1; // informational only; topk reads size[0]
constexpr int kIdxMaskLen = 2;
constexpr int kIdxUseMask = 3;

// Max queries per distance-operator call; larger batches are split.
constexpr idx_t kMaxQuerySlice = 256;

// Device TopK shape limits; both happen to be 256 but are independent:
// one caps the query count (batch), the other caps k.
constexpr idx_t kMaxDeviceTopKQueries = 256;
constexpr int kMaxDeviceTopK = 256;

// The Hamming matmul result is integer-valued fp16; decode it with integer
// arithmetic (exact, and cheaper than a float conversion per score).
inline int32_t decodeIntegerFp16(uint16_t bits) {
    uint32_t exponent = (bits >> 10U) & 0x1fU;
    if (exponent == 0) {
        return 0;
    }
    if (exponent == 0x1fU) {
        return (bits & 0x8000U) == 0 ? std::numeric_limits<int32_t>::max()
                                     : std::numeric_limits<int32_t>::min();
    }
    uint32_t mantissa = 0x400U | (bits & 0x3ffU);
    uint32_t magnitude = exponent >= 25U ? mantissa << (exponent - 25U)
                                         : mantissa >> (25U - exponent);
    return (bits & 0x8000U) == 0 ? static_cast<int32_t>(magnitude)
                                 : -static_cast<int32_t>(magnitude);
}

// Storage layout (z-region) the distance kernels read; the 4D shape passed
// to the operator is the layout itself:
//   [blockSize / 32][codeSize / 32][32][32]
// Logical row i, chunk c, byte b lives at
//   ((i / 32 * chunkCount + c) * 32 + i % 32) * 32 + b
// add/reconstruct repack to/from row-major [n, codeSize] here.
constexpr size_t kShapedGroupRows = 32;
constexpr size_t kShapedChunkBytes = 32;

inline size_t shapedOffset(idx_t codeIndex, size_t chunk, size_t chunkCount) {
    const size_t group = (size_t)codeIndex / kShapedGroupRows;
    const size_t lane = (size_t)codeIndex % kShapedGroupRows;
    return ((group * chunkCount + chunk) * kShapedGroupRows + lane) *
            kShapedChunkBytes;
}

inline void repackToShaped(
        const uint8_t* src,
        idx_t n,
        size_t codeSize,
        uint8_t* dst) {
    const size_t chunkCount = codeSize / kShapedChunkBytes;
    for (idx_t i = 0; i < n; ++i) {
        for (size_t c = 0; c < chunkCount; ++c) {
            std::memcpy(
                    dst + shapedOffset(i, c, chunkCount),
                    src + (size_t)i * codeSize + c * kShapedChunkBytes,
                    kShapedChunkBytes);
        }
    }
}

// `src` starts at a 32-row group boundary of the z-region; rows are written
// back in row-major order into `dst`.
inline void unrepackFromShaped(
        const uint8_t* src,
        idx_t n,
        size_t codeSize,
        uint8_t* dst) {
    const size_t chunkCount = codeSize / kShapedChunkBytes;
    for (idx_t i = 0; i < n; ++i) {
        for (size_t c = 0; c < chunkCount; ++c) {
            std::memcpy(
                    dst + (size_t)i * codeSize + c * kShapedChunkBytes,
                    src + shapedOffset(i, c, chunkCount),
                    kShapedChunkBytes);
        }
    }
}

inline void copyToDeviceBlocks(
        std::vector<std::unique_ptr<DeviceVector<uint8_t>>>& rawDataBlocks,
        idx_t blockSize,
        int codeSize,
        idx_t startId,
        const uint8_t* src,
        size_t srcElems,
        aclrtStream /*stream*/) {
    FAISS_THROW_IF_NOT_MSG(blockSize > 0, "blockSize must be > 0");
    FAISS_THROW_IF_NOT_MSG(codeSize > 0, "codeSize must be > 0");
    if (srcElems == 0) {
        return;
    }
    FAISS_THROW_IF_NOT_MSG(src, "src is null");

    const size_t codeSz = (size_t)codeSize;
    FAISS_THROW_IF_NOT_MSG(
            srcElems % codeSz == 0, "srcElems must be a multiple of codeSize");
    FAISS_THROW_IF_NOT_MSG(
            codeSz % kShapedChunkBytes == 0,
            "codeSize must be a multiple of 32 for the z-region layout");

    size_t copiedElems = 0;
    while (copiedElems < srcElems) {
        const idx_t curId = startId + (idx_t)(copiedElems / codeSz);
        const idx_t block = curId / blockSize;
        const idx_t off = curId % blockSize;

        const idx_t vecsLeftInBlock = blockSize - off;
        const idx_t vecsLeftTotal = (idx_t)((srcElems - copiedElems) / codeSz);
        const idx_t runVecs = std::min(vecsLeftInBlock, vecsLeftTotal);

        FAISS_THROW_IF_NOT_MSG(block >= 0, "negative block index");
        FAISS_THROW_IF_NOT_MSG(
                (size_t)block < rawDataBlocks.size(),
                "block index out of range");
        FAISS_THROW_IF_NOT_MSG(
                rawDataBlocks[(size_t)block], "block pointer is null");

        uint8_t* dstBlock = rawDataBlocks[(size_t)block]->data();
        const idx_t endCount = off + runVecs;

        // Read back the group-aligned prefix so rows [0, off) stay in place.
        const idx_t readRows = off > 0
                ? utils::divUp(off, (idx_t)kShapedGroupRows) *
                        (idx_t)kShapedGroupRows
                : 0;
        const idx_t stagedRows = std::max(readRows, endCount);
        std::vector<uint8_t> rowMajor((size_t)stagedRows * codeSz);
        if (off > 0) {
            const size_t prefixBytes = (size_t)readRows * codeSz;
            std::vector<uint8_t> shapedPrefix(prefixBytes);
            ACL_VERIFY(aclrtMemcpy(
                    shapedPrefix.data(),
                    prefixBytes,
                    dstBlock,
                    prefixBytes,
                    ACL_MEMCPY_DEVICE_TO_HOST));
            unrepackFromShaped(
                    shapedPrefix.data(), off, codeSz, rowMajor.data());
        }
        std::memcpy(
                rowMajor.data() + (size_t)off * codeSz,
                src + copiedElems,
                (size_t)runVecs * codeSz);

        // Full groups form a contiguous prefix (one copy); the trailing
        // partial group is written per chunk.
        const idx_t fullRows = endCount - endCount % (idx_t)kShapedGroupRows;
        const size_t prefixBytes = (size_t)fullRows * codeSz;
        if (prefixBytes > 0) {
            std::vector<uint8_t> shapedPrefix(prefixBytes);
            repackToShaped(
                    rowMajor.data(), fullRows, codeSz, shapedPrefix.data());
            ACL_VERIFY(aclrtMemcpy(
                    dstBlock,
                    prefixBytes,
                    shapedPrefix.data(),
                    prefixBytes,
                    ACL_MEMCPY_HOST_TO_DEVICE));
        }
        const size_t chunkCount = codeSz / kShapedChunkBytes;
        for (idx_t row = fullRows; row < endCount; ++row) {
            for (size_t c = 0; c < chunkCount; ++c) {
                ACL_VERIFY(aclrtMemcpy(
                        dstBlock + shapedOffset(row, c, chunkCount),
                        kShapedChunkBytes,
                        rowMajor.data() + (size_t)row * codeSz +
                                c * kShapedChunkBytes,
                        kShapedChunkBytes,
                        ACL_MEMCPY_HOST_TO_DEVICE));
            }
        }

        copiedElems += (size_t)runVecs * codeSz;
    }
}

} // namespace

BinaryFlatIndex::BinaryFlatIndex(
        NpuResources* resources,
        int dim,
        MemorySpace space,
        const NpuLogCfg* logCfg)
        : resources_(resources),
          logCfg_(logCfg),
          dim_(dim),
          code_size_(dim / 8),
          space_(space),
          allocInfo_(
                  AllocType::FlatData,
                  getCurrentDevice(),
                  space,
                  resources ? resources->getDefaultStreamCurrentDevice()
                            : nullptr) {
    FAISS_THROW_IF_NOT_MSG(
            resources_, "BinaryFlatIndex requires non-null resources");
    FAISS_THROW_IF_NOT_MSG(
            dim_ == 256 || dim_ == 512 || dim_ == 1024,
            "BinaryFlat requires dim in {256, 512, 1024} (tiling constraint)");
    if (!initStreamAicpu()) {
        FAISS_THROW_MSG("Failed to initialize AICPU stream");
    }
}

int BinaryFlatIndex::logMask() const {
    return logCfg_ ? logCfg_->mask : cfg.mask;
}

BinaryFlatIndex::~BinaryFlatIndex() {
    // scratch dealloc records events on streamAicpu_; free it first.
    scratchCache_.clear();
    if (streamAicpuInitialized_ && streamAicpu_ != nullptr) {
        aclrtDestroyStream(streamAicpu_);
        streamAicpu_ = nullptr;
        streamAicpuInitialized_ = false;
    }
}

bool BinaryFlatIndex::initStreamAicpu() {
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

idx_t BinaryFlatIndex::getSize() const {
    return num_;
}

int BinaryFlatIndex::getDim() const {
    return dim_;
}

void BinaryFlatIndex::reserve(idx_t numVecs, aclrtStream stream) {
    DeviceScope scope(getCurrentDevice());
    allocInfo_.stream = stream;

    // resize may reallocate blocks; cached descriptors would dangle.
    scratchCache_.clear();

    if (numVecs == 0) {
        return;
    }

    const idx_t needBlocks = utils::divUp(numVecs, blockSize_);
    const size_t dataElems = (size_t)blockSize_ * (size_t)code_size_;

    while (rawDataBlocks_.size() < (size_t)needBlocks) {
        rawDataBlocks_.push_back(std::make_unique<DeviceVector<uint8_t>>(
                resources_, allocInfo_));
    }

    for (idx_t b = 0; b < needBlocks; ++b) {
        if (rawDataBlocks_[(size_t)b]->size() < dataElems) {
            rawDataBlocks_[(size_t)b]->resize(dataElems, stream);
        }
    }
}

void BinaryFlatIndex::add(const uint8_t* x, idx_t n, aclrtStream stream) {
    if (n == 0) {
        return;
    }

    DeviceScope scope(getCurrentDevice());
    allocInfo_.stream = stream;

    reserve(num_ + n, stream);

    const size_t addElems = (size_t)n * (size_t)code_size_;
    const idx_t startId = num_;

    copyToDeviceBlocks(
            rawDataBlocks_,
            blockSize_,
            code_size_,
            startId,
            x,
            addElems,
            stream);

    num_ += n;
}

void BinaryFlatIndex::reset() {
    num_ = 0;
    rawDataBlocks_.clear();
    scratchCache_.clear();
}

BinaryFlatIndex::QueryScratch* BinaryFlatIndex::getQueryScratch(
        idx_t nq,
        int k,
        idx_t topkScratchBytes) const {
    const auto key = std::make_pair(nq, k);
    auto it = scratchCache_.find(key);
    if (it != scratchCache_.end()) {
        if (it->second->topkScratchBytes >= topkScratchBytes) {
            return it->second.get();
        }
        // Rebuild with a larger topk scratch.
        scratchCache_.erase(it);
    } else if (scratchCache_.size() >= 4) {
        // Bound the cache; the query split needs at most two keys.
        scratchCache_.erase(scratchCache_.begin());
    }

    const int32_t coreNum = NpuSocInfo::getInstance().getCoreNum();
    const idx_t burstSize = utils::divUp(blockSize_, kBurstLen) * 2;
    const idx_t maxPageFeatures = std::min<idx_t>(pageSize_, num_);
    const idx_t maxPageBlocks = utils::divUp(maxPageFeatures, blockSize_);

    auto s = std::make_unique<QueryScratch>();
    const uint32_t opFlagSize =
            (uint32_t)(maxPageBlocks * coreNum * kFlagSize) * sizeof(uint16_t);
    const uint32_t opSizeLen =
            (uint32_t)(maxPageBlocks * coreNum * kSizeAlign) * sizeof(uint32_t);
    const uint32_t attrsSize = kTopkAttr * sizeof(int64_t);
    const uint32_t continuousMemSize = opFlagSize + opSizeLen + attrsSize;
    try {
        // Device-space allocations (the shared LIFO temp stack cannot hold
        // cross-query buffers).
        const AllocInfo devAlloc = makeSpaceAlloc(
                AllocType::Other, MemorySpace::Device, streamAicpu_);
        s->blockDistBuf = DeviceTensor<uint16_t, 3, true>(
                resources_, devAlloc, {maxPageBlocks, nq, blockSize_});
        // Aligned mDist writes may overrun the last copy by up to 512 bytes.
        constexpr idx_t kMDistTailPadding = 512 / sizeof(uint16_t);
        s->blockMDistBuf = DeviceTensor<uint16_t, 1, true>(
                resources_,
                devAlloc,
                {maxPageBlocks * nq * burstSize + kMDistTailPadding});
        s->continuousMem = DeviceTensor<uint8_t, 1, true>(
                resources_, devAlloc, {(idx_t)continuousMemSize});
        s->topkScratch = DeviceTensor<uint8_t, 1, true>(
                resources_, devAlloc, {topkScratchBytes});
        s->deviceTopkLabels = DeviceTensor<int64_t, 2, true>(
                resources_, devAlloc, {nq, (idx_t)k});
        s->topkDistBuf = DeviceTensor<uint16_t, 2, true>(
                resources_, devAlloc, {nq, (idx_t)k});
        s->topkLabelsBuf = DeviceTensor<uint32_t, 2, true>(
                resources_, devAlloc, {nq, (idx_t)k});
    } catch (std::exception& e) {
        FAISS_NPU_LOG(
                FAISS_NPU_LVL_ERROR,
                logMask(),
                "QueryScratch allocation failed: %s",
                e.what());
        return nullptr;
    }

    uint16_t* opFlagMem = reinterpret_cast<uint16_t*>(s->continuousMem.data());
    uint32_t* opSizeMem =
            reinterpret_cast<uint32_t*>(s->continuousMem.data() + opFlagSize);

    // AICPU topk output descriptors (valid as long as the buffers live).
    int ret = CreateAclTensorFromDevice(
            s->topkDistBuf.data(),
            {nq, k},
            ACL_FLOAT16,
            s->topkDistTensor.put());
    if (ret != ACL_SUCCESS) {
        FAISS_NPU_LOG(
                FAISS_NPU_LVL_ERROR,
                logMask(),
                "create cached topkDistTensor failed! (ret=%d)",
                ret);
        return nullptr;
    }
    ret = CreateAclTensorFromDevice(
            s->topkLabelsBuf.data(),
            {nq, k},
            ACL_UINT32,
            s->topkLabelsTensor.put());
    if (ret != ACL_SUCCESS) {
        FAISS_NPU_LOG(
                FAISS_NPU_LVL_ERROR,
                logMask(),
                "create cached topkLabelsTensor failed! (ret=%d)",
                ret);
        return nullptr;
    }

    // Per-global-block base descriptors (z-region storage layout).
    const idx_t totalBlocks = (idx_t)rawDataBlocks_.size();
    s->baseTensors.resize((size_t)totalBlocks);
    for (idx_t b = 0; b < totalBlocks; ++b) {
        ret = CreateAclTensorFromDevice(
                rawDataBlocks_[(size_t)b]->data(),
                {blockSize_ / (idx_t)kShapedGroupRows,
                 code_size_ / (idx_t)kShapedChunkBytes,
                 (idx_t)kShapedGroupRows,
                 (idx_t)kShapedChunkBytes},
                ACL_UINT8,
                s->baseTensors[(size_t)b].put());
        if (ret != ACL_SUCCESS) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_ERROR,
                    logMask(),
                    "create cached base tensor failed (block %zd)! (ret=%d)",
                    (ssize_t)b,
                    ret);
            return nullptr;
        }
    }

    // Per-in-page-block view descriptors (offsets keyed by nq).
    s->distViews.resize((size_t)maxPageBlocks);
    s->mDistViews.resize((size_t)maxPageBlocks);
    s->actualSizeViews.resize((size_t)maxPageBlocks);
    s->flagViews.resize((size_t)maxPageBlocks);
    for (idx_t b = 0; b < maxPageBlocks; ++b) {
        const size_t distOffset =
                (size_t)b * (size_t)nq * (size_t)blockSize_ * sizeof(uint16_t);
        const size_t mDistOffset =
                (size_t)b * (size_t)nq * (size_t)burstSize * sizeof(uint16_t);
        const size_t sizeOffset =
                (size_t)b * coreNum * kSizeAlign * sizeof(uint32_t);
        const size_t flagOffset =
                (size_t)b * coreNum * kFlagSize * sizeof(uint16_t);

        ret = CreateAclTensorFromDevice(
                reinterpret_cast<void*>(
                        reinterpret_cast<uintptr_t>(s->blockDistBuf.data()) +
                        distOffset),
                {nq, blockSize_},
                ACL_FLOAT16,
                s->distViews[(size_t)b].put());
        if (ret != ACL_SUCCESS) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_ERROR,
                    logMask(),
                    "create cached distView failed! (ret=%d)",
                    ret);
            return nullptr;
        }
        ret = CreateAclTensorFromDevice(
                reinterpret_cast<void*>(
                        reinterpret_cast<uintptr_t>(s->blockMDistBuf.data()) +
                        mDistOffset),
                {nq, burstSize},
                ACL_FLOAT16,
                s->mDistViews[(size_t)b].put());
        if (ret != ACL_SUCCESS) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_ERROR,
                    logMask(),
                    "create cached mDistView failed! (ret=%d)",
                    ret);
            return nullptr;
        }
        ret = CreateAclTensorFromDevice(
                reinterpret_cast<void*>(
                        reinterpret_cast<uintptr_t>(opSizeMem) + sizeOffset),
                {coreNum, kSizeAlign},
                ACL_UINT32,
                s->actualSizeViews[(size_t)b].put());
        if (ret != ACL_SUCCESS) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_ERROR,
                    logMask(),
                    "create cached actualSize failed! (ret=%d)",
                    ret);
            return nullptr;
        }
        ret = CreateAclTensorFromDevice(
                reinterpret_cast<void*>(
                        reinterpret_cast<uintptr_t>(opFlagMem) + flagOffset),
                {coreNum, kFlagSize},
                ACL_UINT16,
                s->flagViews[(size_t)b].put());
        if (ret != ACL_SUCCESS) {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_ERROR,
                    logMask(),
                    "create cached flagView failed! (ret=%d)",
                    ret);
            return nullptr;
        }
    }

    s->topkScratchBytes = topkScratchBytes;
    s->opFlagSize = opFlagSize;
    s->opSizeLen = opSizeLen;
    s->continuousMemSize = continuousMemSize;
    auto [stored, inserted] = scratchCache_.emplace(key, std::move(s));
    return stored->second.get();
}

void BinaryFlatIndex::query(
        const uint8_t* queriesDev,
        idx_t nq,
        int k,
        int32_t* outDistances,
        idx_t* outLabels,
        aclrtStream stream) const {
    if (nq == 0) {
        return;
    }
    // Split into kMaxQuerySlice-sized slices plus a tail.
    idx_t offset = 0;
    while (nq > kMaxQuerySlice) {
        queryImpl(
                queriesDev + offset * code_size_,
                kMaxQuerySlice,
                k,
                outDistances + offset * k,
                outLabels + offset * k,
                stream);
        offset += kMaxQuerySlice;
        nq -= kMaxQuerySlice;
    }
    queryImpl(
            queriesDev + offset * code_size_,
            nq,
            k,
            outDistances + offset * k,
            outLabels + offset * k,
            stream);
}

void BinaryFlatIndex::queryImpl(
        const uint8_t* queriesDev,
        idx_t nq,
        int k,
        int32_t* outDistances,
        idx_t* outLabels,
        aclrtStream stream) const {
    if (nq == 0) {
        return;
    }
    FAISS_THROW_IF_NOT_MSG(
            streamAicpuInitialized_, "streamAicpu not initialized");
    FAISS_THROW_IF_NOT_MSG(streamAicpu_ != nullptr, "streamAicpu is null");
    FAISS_THROW_IF_NOT_MSG(num_ > 0, "cannot search empty BinaryFlat index");

    const int32_t coreNum = NpuSocInfo::getInstance().getCoreNum();
    const int32_t burstSize = (int32_t)utils::divUp(blockSize_, kBurstLen) * 2;

    const auto& topkOps = getFlatTopkCpuOps();
    const auto& hammingOps = getFlatDistanceHammingOps();

    // Device TopK fast path: 910 family and supported shapes only;
    // everything else uses the AICPU TopK operator.
    const std::string& socName = NpuSocInfo::getInstance().getSocName();
    const bool deviceTopKShapeOk = BinaryFlatTopK::IsAvailable() &&
            socName.compare(0, 9, "Ascend910") == 0 &&
            nq <= kMaxDeviceTopKQueries && k > 0 && k <= kMaxDeviceTopK &&
            pageSize_ <= (idx_t)BinaryFlatTopK::MAX_PAGE;
    const bool deviceTopKSupported = deviceTopKShapeOk && (idx_t)k <= num_;
    bool deviceTopKUsed = false;

    // Size the topk scratch on shape alone so the fast path and the AICPU
    // fallback share one scratch.
    const bool topkScratchSized = deviceTopKShapeOk;
    const idx_t maxPageFeatures = std::min<idx_t>(pageSize_, num_);
    const idx_t topkScratchBytes = topkScratchSized
            ? (idx_t)BinaryFlatTopK::ScratchSize(
                      (uint32_t)nq, (uint32_t)maxPageFeatures, (uint32_t)k)
            : (idx_t)0;
    QueryScratch* scratch = getQueryScratch(nq, k, topkScratchBytes);
    if (scratch == nullptr) {
        FAISS_NPU_LOG(
                FAISS_NPU_LVL_ERROR, logMask(), "getQueryScratch failed!");
        return;
    }
    const uint32_t opFlagSize = scratch->opFlagSize;
    const uint32_t opSizeLen = scratch->opSizeLen;
    const uint32_t continuousMemSize = scratch->continuousMemSize;

    AclTensorGuard queries;
    auto ret = CreateAclTensorFromDevice(
            const_cast<uint8_t*>(queriesDev),
            {nq, code_size_},
            ACL_UINT8,
            queries.put());
    if (ret != ACL_SUCCESS) {
        FAISS_NPU_LOG(
                FAISS_NPU_LVL_ERROR,
                logMask(),
                "create query tensor failed! (ret=%d)",
                ret);
        return;
    }

    aclrtStream streamAicpu = streamAicpu_;
    DeviceTensor<uint8_t, 1, true>& topkScratch = scratch->topkScratch;
    DeviceTensor<int64_t, 2, true>& deviceTopkLabels =
            scratch->deviceTopkLabels;
    DeviceTensor<uint16_t, 2, true>& topkDistBuf = scratch->topkDistBuf;
    DeviceTensor<uint32_t, 2, true>& topkLabelsBuf = scratch->topkLabelsBuf;
    // Cached AICPU topk output descriptors (fallback path only).
    AclTensorGuard& topkDistTensor = scratch->topkDistTensor;
    AclTensorGuard& topkLabelsTensor = scratch->topkLabelsTensor;
    // Page buffers are sized for the largest page; smaller pages use a
    // leading slice.
    DeviceTensor<uint16_t, 3, true>& blockDistBuf = scratch->blockDistBuf;
    DeviceTensor<uint16_t, 1, true>& blockMDistBuf = scratch->blockMDistBuf;
    DeviceTensor<uint8_t, 1, true>& continuousMem = scratch->continuousMem;

    const idx_t pageNum = utils::divUp(num_, pageSize_);
    if (scratch->pageUploaded.size() != (size_t)pageNum) {
        scratch->pageUploaded.assign((size_t)pageNum, false);
    }

    for (idx_t pageId = 0; pageId < pageNum; ++pageId) {
        const idx_t pageOffset = pageId * pageSize_;
        const idx_t pageComputeNum = std::min(num_ - pageOffset, pageSize_);
        const idx_t blockOffset = pageOffset / blockSize_;
        const idx_t blockNum = utils::divUp(pageComputeNum, blockSize_);

        // Zero mDist for the AICPU topk; device TopK only reads written
        // summaries.
        if (!deviceTopKSupported) {
            const size_t allMDistBytes = (size_t)blockNum * (size_t)nq *
                    (size_t)burstSize * sizeof(uint16_t);
            ACL_VERIFY(aclrtMemsetAsync(
                    blockMDistBuf.data(),
                    allMDistBytes,
                    0,
                    allMDistBytes,
                    stream));
        }
        // Fast path: upload once per page (kernels only read opSize/attrs).
        // Fallback: distance kernels write flag words, so re-upload each call.
        if (!deviceTopKSupported || !scratch->pageUploaded[pageId]) {
            std::vector<uint8_t>& continuousValue = scratch->continuousValue;
            continuousValue.assign(continuousMemSize, 0);

            uint32_t* opSizeData = reinterpret_cast<uint32_t*>(
                    continuousValue.data() + opFlagSize);
            for (idx_t i = 0; i < blockNum; ++i) {
                const idx_t localCount =
                        std::min(blockSize_, pageComputeNum - i * blockSize_);
                const int opSizeHostIdx = (int)i * coreNum * kSizeAlign;
                opSizeData[opSizeHostIdx + kIdxActualNum] =
                        (uint32_t)localCount;
                opSizeData[opSizeHostIdx + kIdxCompOffset] =
                        (uint32_t)(pageOffset + i * blockSize_);
                opSizeData[opSizeHostIdx + kIdxMaskLen] = 0;
                opSizeData[opSizeHostIdx + kIdxUseMask] = 0;
            }

            int64_t* attrs = reinterpret_cast<int64_t*>(
                    continuousValue.data() + opFlagSize + opSizeLen);
            attrs[0] = 0; // asc=0: descending, larger similarity first
            attrs[1] = k;
            attrs[2] = kBurstLen;
            attrs[3] = blockNum;
            attrs[4] = pageId;
            attrs[5] = pageNum;
            attrs[6] = pageSize_;
            attrs[7] = 1; // quickTopk=1: enable quick top-k mode
            attrs[8] = blockSize_;

            toDevice(
                    continuousValue.data(),
                    continuousMem.data(),
                    continuousMemSize,
                    streamAicpu);
            if (deviceTopKSupported) {
                scratch->pageUploaded[pageId] = true;
            }
        }

        // Aggregate tensors for the AICPU topk only.
        AclTensorGuard blockDistTensor;
        AclTensorGuard blockMDistTensor;
        AclTensorGuard opFlag;
        AclTensorGuard opSize;
        AclTensorGuard attr;
        if (!deviceTopKSupported) {
            uint16_t* opFlagMem =
                    reinterpret_cast<uint16_t*>(continuousMem.data());
            uint32_t* opSizeMem = reinterpret_cast<uint32_t*>(
                    continuousMem.data() + opFlagSize);
            int64_t* attrMem = reinterpret_cast<int64_t*>(
                    continuousMem.data() + opFlagSize + opSizeLen);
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
                    {blockNum, coreNum, kFlagSize},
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
                    {blockNum, coreNum, kSizeAlign},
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
                    attrMem, {kTopkAttr}, ACL_INT64, attr.put());
            if (ret != ACL_SUCCESS) {
                FAISS_NPU_LOG(
                        FAISS_NPU_LVL_ERROR,
                        logMask(),
                        "create attr failed! (ret=%d)",
                        ret);
                return;
            }

            uint64_t topkWorkspaceSize = 0;
            void* topkWorkspaceAddr = nullptr;
            aclOpExecutor* topkExecutor = nullptr;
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
            // A zero-sized temporary tensor still costs a pool round trip.
            std::unique_ptr<DeviceTensor<uint8_t, 1, true>> topkWorkspace;
            if (topkWorkspaceSize > 0) {
                topkWorkspace.reset(new DeviceTensor<uint8_t, 1, true>(
                        resources_,
                        {(idx_t)topkWorkspaceSize},
                        true,
                        streamAicpu));
                topkWorkspaceAddr = topkWorkspace->data();
            }

            // The topk operator waits on flag bits written by the distance
            // operators, so it must be launched first.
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
        }

        for (idx_t b = 0; b < blockNum; ++b) {
            const idx_t globalBlock = blockOffset + b;
            auto* baseTensor = scratch->baseTensors[(size_t)globalBlock].get();
            auto* actualSizeTensor = scratch->actualSizeViews[(size_t)b].get();
            auto* distViewTensor = scratch->distViews[(size_t)b].get();
            auto* mDistViewTensor = scratch->mDistViews[(size_t)b].get();
            auto* flagViewTensor = scratch->flagViews[(size_t)b].get();

            uint64_t workspaceSize = 0;
            void* workspaceAddr = nullptr;
            aclOpExecutor* executor = nullptr;

            ret = hammingOps.distanceFlatHammingGetWorkspaceSize(
                    queries.get(),
                    baseTensor,
                    actualSizeTensor,
                    distViewTensor,
                    mDistViewTensor,
                    flagViewTensor,
                    &workspaceSize,
                    &executor);
            if (ret != ACL_SUCCESS) {
                FAISS_NPU_LOG(
                        FAISS_NPU_LVL_ERROR,
                        logMask(),
                        "Hamming GetWorkspaceSize failed! (ret=%d)",
                        ret);
                return;
            }
            // A zero-sized temporary tensor still costs a pool round trip.
            std::unique_ptr<DeviceTensor<uint8_t, 1, true>> workspace;
            if (workspaceSize > 0) {
                workspace.reset(new DeviceTensor<uint8_t, 1, true>(
                        resources_, {(idx_t)workspaceSize}, true, stream));
                workspaceAddr = workspace->data();
            }
            ret = hammingOps.distanceFlatHamming(
                    workspaceAddr, workspaceSize, executor, stream);
            if (ret != ACL_SUCCESS) {
                FAISS_NPU_LOG(
                        FAISS_NPU_LVL_ERROR,
                        logMask(),
                        "Hamming distance op failed! (ret=%d)",
                        ret);
                return;
            }
        }

        if (deviceTopKSupported) {
            // Select runs on the distance stream (ordering guaranteed) and
            // synchronizes it internally.
            BinaryFlatTopK::Select(
                    blockDistBuf.data(),
                    blockMDistBuf.data(),
                    topkDistBuf.data(),
                    deviceTopkLabels.data(),
                    topkScratch.data(),
                    (uint32_t)nq,
                    (uint32_t)pageComputeNum,
                    (uint32_t)k,
                    (uint64_t)pageOffset,
                    stream,
                    (uint32_t)coreNum);
            deviceTopKUsed = true;
        } else {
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
    }

    std::vector<uint16_t>& resultDists = scratch->resultDistsHost;
    resultDists.resize((size_t)nq * (size_t)k);
    fromDevice(
            topkDistBuf.data(), resultDists.data(), resultDists.size(), stream);
    std::vector<uint32_t> resultLabels;
    if (deviceTopKUsed) {
        // Device TopK already emits final int64 ids, including -1 padding.
        fromDevice(
                deviceTopkLabels.data(),
                outLabels,
                (size_t)nq * (size_t)k,
                stream);
    } else {
        resultLabels.resize((size_t)nq * (size_t)k);
        fromDevice(
                topkLabelsBuf.data(),
                resultLabels.data(),
                resultLabels.size(),
                stream);
    }

    // hamming = (dim_ - matmul_result) / 2; the matmul result is
    // integer-valued fp16, so integer decoding is exact.
    for (idx_t i = 0; i < nq * (idx_t)k; ++i) {
        int32_t decodedDistance = decodeIntegerFp16(resultDists[(size_t)i]);
        outDistances[i] = (dim_ - decodedDistance) / 2;
        if (!deviceTopKUsed) {
            uint32_t rawLabel = resultLabels[(size_t)i];
            outLabels[i] =
                    rawLabel == (uint32_t)-1 ? (idx_t)-1 : (idx_t)rawLabel;
        }
    }
}

void BinaryFlatIndex::queryFloat(
        const Half* queriesDev,
        idx_t nq,
        int k,
        float* outDistances,
        idx_t* outLabels,
        bool boundedScores,
        aclrtStream stream) const {
    if (nq == 0) {
        return;
    }
    // Split into kMaxQuerySlice-sized slices plus a tail.
    idx_t offset = 0;
    while (nq > kMaxQuerySlice) {
        queryFloatImpl(
                queriesDev + offset * dim_,
                kMaxQuerySlice,
                k,
                outDistances + offset * k,
                outLabels + offset * k,
                boundedScores,
                stream);
        offset += kMaxQuerySlice;
        nq -= kMaxQuerySlice;
    }
    queryFloatImpl(
            queriesDev + offset * dim_,
            nq,
            k,
            outDistances + offset * k,
            outLabels + offset * k,
            boundedScores,
            stream);
}

void BinaryFlatIndex::queryFloatImpl(
        const Half* queriesDev,
        idx_t nq,
        int k,
        float* outDistances,
        idx_t* outLabels,
        bool boundedScores,
        aclrtStream stream) const {
    if (nq == 0) {
        return;
    }
    FAISS_THROW_IF_NOT_MSG(
            streamAicpuInitialized_, "streamAicpu not initialized");
    FAISS_THROW_IF_NOT_MSG(streamAicpu_ != nullptr, "streamAicpu is null");
    FAISS_THROW_IF_NOT_MSG(num_ > 0, "cannot search empty BinaryFlat index");

    const int32_t coreNum = NpuSocInfo::getInstance().getCoreNum();
    const int32_t burstSize = (int32_t)utils::divUp(blockSize_, kBurstLen) * 2;

    const auto& topkOps = getFlatTopkCpuOps();
    const auto& floatOps = getFlatDistanceBinaryFloatOps();

    // Device TopK also needs bounded scores so its -65504 padding cannot
    // beat a real result; otherwise use the AICPU TopK operator.
    const std::string& socName = NpuSocInfo::getInstance().getSocName();
    const bool deviceTopKShapeOk = BinaryFlatTopK::IsAvailable() &&
            socName.compare(0, 9, "Ascend910") == 0 &&
            nq <= kMaxDeviceTopKQueries && k > 0 && k <= kMaxDeviceTopK &&
            pageSize_ <= (idx_t)BinaryFlatTopK::MAX_PAGE;
    const bool deviceTopKSupported =
            boundedScores && deviceTopKShapeOk && (idx_t)k <= num_;
    bool deviceTopKUsed = false;

    // Size the topk scratch on shape alone so the fast path and the AICPU
    // fallback share one scratch.
    const bool topkScratchSized = deviceTopKShapeOk;
    const idx_t maxPageFeatures = std::min<idx_t>(pageSize_, num_);
    const idx_t topkScratchBytes = topkScratchSized
            ? (idx_t)BinaryFlatTopK::ScratchSize(
                      (uint32_t)nq, (uint32_t)maxPageFeatures, (uint32_t)k)
            : (idx_t)0;
    QueryScratch* scratch = getQueryScratch(nq, k, topkScratchBytes);
    if (scratch == nullptr) {
        FAISS_NPU_LOG(
                FAISS_NPU_LVL_ERROR, logMask(), "getQueryScratch failed!");
        return;
    }
    const uint32_t opFlagSize = scratch->opFlagSize;
    const uint32_t opSizeLen = scratch->opSizeLen;
    const uint32_t continuousMemSize = scratch->continuousMemSize;

    AclTensorGuard queries;
    auto ret = CreateAclTensorFromDevice(
            const_cast<Half*>(queriesDev),
            {nq, dim_},
            ACL_FLOAT16,
            queries.put());
    if (ret != ACL_SUCCESS) {
        FAISS_NPU_LOG(
                FAISS_NPU_LVL_ERROR,
                logMask(),
                "create query tensor failed! (ret=%d)",
                ret);
        return;
    }

    aclrtStream streamAicpu = streamAicpu_;
    DeviceTensor<uint8_t, 1, true>& topkScratch = scratch->topkScratch;
    DeviceTensor<int64_t, 2, true>& deviceTopkLabels =
            scratch->deviceTopkLabels;
    DeviceTensor<uint16_t, 2, true>& topkDistBuf = scratch->topkDistBuf;
    DeviceTensor<uint32_t, 2, true>& topkLabelsBuf = scratch->topkLabelsBuf;
    // Cached AICPU topk output descriptors (fallback path only).
    AclTensorGuard& topkDistTensor = scratch->topkDistTensor;
    AclTensorGuard& topkLabelsTensor = scratch->topkLabelsTensor;
    // Page buffers are sized for the largest page; smaller pages use a
    // leading slice.
    DeviceTensor<uint16_t, 3, true>& blockDistBuf = scratch->blockDistBuf;
    DeviceTensor<uint16_t, 1, true>& blockMDistBuf = scratch->blockMDistBuf;
    DeviceTensor<uint8_t, 1, true>& continuousMem = scratch->continuousMem;

    const idx_t pageNum = utils::divUp(num_, pageSize_);
    if (scratch->pageUploaded.size() != (size_t)pageNum) {
        scratch->pageUploaded.assign((size_t)pageNum, false);
    }

    for (idx_t pageId = 0; pageId < pageNum; ++pageId) {
        const idx_t pageOffset = pageId * pageSize_;
        const idx_t pageComputeNum = std::min(num_ - pageOffset, pageSize_);
        const idx_t blockOffset = pageOffset / blockSize_;
        const idx_t blockNum = utils::divUp(pageComputeNum, blockSize_);

        // Zero mDist for the AICPU topk; device TopK only reads written
        // summaries.
        if (!deviceTopKSupported) {
            const size_t allMDistBytes = (size_t)blockNum * (size_t)nq *
                    (size_t)burstSize * sizeof(uint16_t);
            ACL_VERIFY(aclrtMemsetAsync(
                    blockMDistBuf.data(),
                    allMDistBytes,
                    0,
                    allMDistBytes,
                    stream));
        }
        // Fast path: upload once per page (kernels only read opSize/attrs).
        // Fallback: distance kernels write flag words, so re-upload each call.
        if (!deviceTopKSupported || !scratch->pageUploaded[pageId]) {
            std::vector<uint8_t>& continuousValue = scratch->continuousValue;
            continuousValue.assign(continuousMemSize, 0);

            uint32_t* opSizeData = reinterpret_cast<uint32_t*>(
                    continuousValue.data() + opFlagSize);
            for (idx_t i = 0; i < blockNum; ++i) {
                const idx_t localCount =
                        std::min(blockSize_, pageComputeNum - i * blockSize_);
                const int opSizeHostIdx = (int)i * coreNum * kSizeAlign;
                opSizeData[opSizeHostIdx + kIdxActualNum] =
                        (uint32_t)localCount;
                opSizeData[opSizeHostIdx + kIdxCompOffset] =
                        (uint32_t)(pageOffset + i * blockSize_);
                opSizeData[opSizeHostIdx + kIdxMaskLen] = 0;
                opSizeData[opSizeHostIdx + kIdxUseMask] = 0;
            }

            int64_t* attrs = reinterpret_cast<int64_t*>(
                    continuousValue.data() + opFlagSize + opSizeLen);
            attrs[0] = 0; // asc=0: descending, larger similarity first
            attrs[1] = k;
            attrs[2] = kBurstLen;
            attrs[3] = blockNum;
            attrs[4] = pageId;
            attrs[5] = pageNum;
            attrs[6] = pageSize_;
            attrs[7] = 1; // quickTopk=1: enable quick top-k mode
            attrs[8] = blockSize_;

            toDevice(
                    continuousValue.data(),
                    continuousMem.data(),
                    continuousMemSize,
                    streamAicpu);
            if (deviceTopKSupported) {
                scratch->pageUploaded[pageId] = true;
            }
        }

        // Aggregate tensors for the AICPU topk only.
        AclTensorGuard blockDistTensor;
        AclTensorGuard blockMDistTensor;
        AclTensorGuard opFlag;
        AclTensorGuard opSize;
        AclTensorGuard attr;
        if (!deviceTopKSupported) {
            uint16_t* opFlagMem =
                    reinterpret_cast<uint16_t*>(continuousMem.data());
            uint32_t* opSizeMem = reinterpret_cast<uint32_t*>(
                    continuousMem.data() + opFlagSize);
            int64_t* attrMem = reinterpret_cast<int64_t*>(
                    continuousMem.data() + opFlagSize + opSizeLen);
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
                    {blockNum, coreNum, kFlagSize},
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
                    {blockNum, coreNum, kSizeAlign},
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
                    attrMem, {kTopkAttr}, ACL_INT64, attr.put());
            if (ret != ACL_SUCCESS) {
                FAISS_NPU_LOG(
                        FAISS_NPU_LVL_ERROR,
                        logMask(),
                        "create attr failed! (ret=%d)",
                        ret);
                return;
            }

            uint64_t topkWorkspaceSize = 0;
            void* topkWorkspaceAddr = nullptr;
            aclOpExecutor* topkExecutor = nullptr;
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
            // A zero-sized temporary tensor still costs a pool round trip.
            std::unique_ptr<DeviceTensor<uint8_t, 1, true>> topkWorkspace;
            if (topkWorkspaceSize > 0) {
                topkWorkspace.reset(new DeviceTensor<uint8_t, 1, true>(
                        resources_,
                        {(idx_t)topkWorkspaceSize},
                        true,
                        streamAicpu));
                topkWorkspaceAddr = topkWorkspace->data();
            }

            // The topk operator waits on flag bits written by the distance
            // operators, so it must be launched first.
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
        }

        for (idx_t b = 0; b < blockNum; ++b) {
            const idx_t globalBlock = blockOffset + b;
            auto* baseTensor = scratch->baseTensors[(size_t)globalBlock].get();
            auto* actualSizeTensor = scratch->actualSizeViews[(size_t)b].get();
            auto* distViewTensor = scratch->distViews[(size_t)b].get();
            auto* mDistViewTensor = scratch->mDistViews[(size_t)b].get();
            auto* flagViewTensor = scratch->flagViews[(size_t)b].get();

            uint64_t workspaceSize = 0;
            void* workspaceAddr = nullptr;
            aclOpExecutor* executor = nullptr;

            ret = floatOps.distanceBinaryFloatGetWorkspaceSize(
                    queries.get(),
                    baseTensor,
                    actualSizeTensor,
                    distViewTensor,
                    mDistViewTensor,
                    flagViewTensor,
                    &workspaceSize,
                    &executor);
            if (ret != ACL_SUCCESS) {
                FAISS_NPU_LOG(
                        FAISS_NPU_LVL_ERROR,
                        logMask(),
                        "BinaryFloat GetWorkspaceSize failed! (ret=%d)",
                        ret);
                return;
            }
            // A zero-sized temporary tensor still costs a pool round trip.
            std::unique_ptr<DeviceTensor<uint8_t, 1, true>> workspace;
            if (workspaceSize > 0) {
                workspace.reset(new DeviceTensor<uint8_t, 1, true>(
                        resources_, {(idx_t)workspaceSize}, true, stream));
                workspaceAddr = workspace->data();
            }
            ret = floatOps.distanceBinaryFloat(
                    workspaceAddr, workspaceSize, executor, stream);
            if (ret != ACL_SUCCESS) {
                FAISS_NPU_LOG(
                        FAISS_NPU_LVL_ERROR,
                        logMask(),
                        "BinaryFloat distance op failed! (ret=%d)",
                        ret);
                return;
            }
        }

        if (deviceTopKSupported) {
            // Select runs on the distance stream (ordering guaranteed) and
            // synchronizes it internally.
            BinaryFlatTopK::Select(
                    blockDistBuf.data(),
                    blockMDistBuf.data(),
                    topkDistBuf.data(),
                    deviceTopkLabels.data(),
                    topkScratch.data(),
                    (uint32_t)nq,
                    (uint32_t)pageComputeNum,
                    (uint32_t)k,
                    (uint64_t)pageOffset,
                    stream,
                    (uint32_t)coreNum);
            deviceTopKUsed = true;
        } else {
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
    }

    std::vector<uint16_t>& resultDists = scratch->resultDistsHost;
    resultDists.resize((size_t)nq * (size_t)k);
    fromDevice(
            topkDistBuf.data(), resultDists.data(), resultDists.size(), stream);
    std::vector<uint32_t> resultLabels;
    if (deviceTopKUsed) {
        // Device TopK already emits final int64 ids, including -1 padding.
        fromDevice(
                deviceTopkLabels.data(),
                outLabels,
                (size_t)nq * (size_t)k,
                stream);
    } else {
        resultLabels.resize((size_t)nq * (size_t)k);
        fromDevice(
                topkLabelsBuf.data(),
                resultLabels.data(),
                resultLabels.size(),
                stream);
    }

    // Raw similarity scores (larger is more similar).
    for (idx_t i = 0; i < nq * (idx_t)k; ++i) {
        outDistances[i] = aclFloat16ToFloat(resultDists[(size_t)i]);
        if (!deviceTopKUsed) {
            uint32_t rawLabel = resultLabels[(size_t)i];
            outLabels[i] =
                    rawLabel == (uint32_t)-1 ? (idx_t)-1 : (idx_t)rawLabel;
        }
    }
}

void BinaryFlatIndex::reconstruct(
        idx_t start,
        idx_t n,
        uint8_t* out,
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
        const size_t codeSz = (size_t)code_size_;

        FAISS_THROW_IF_NOT_FMT(
                (size_t)block < rawDataBlocks_.size(),
                "reconstruct: block %zd out of bounds (size %zu)",
                block,
                rawDataBlocks_.size());
        FAISS_THROW_IF_NOT_MSG(
                rawDataBlocks_[(size_t)block],
                "reconstruct: block pointer is null");

        const idx_t firstRow =
                local / (idx_t)kShapedGroupRows * (idx_t)kShapedGroupRows;
        const idx_t lastRow =
                utils::divUp(local + cur, (idx_t)kShapedGroupRows) *
                (idx_t)kShapedGroupRows;
        const size_t spanElems = (size_t)(lastRow - firstRow) * codeSz;
        std::vector<uint8_t> shaped(spanElems);
        std::vector<uint8_t> rowMajor(spanElems);
        fromDevice(
                rawDataBlocks_[(size_t)block]->data() +
                        (size_t)firstRow * codeSz,
                shaped.data(),
                spanElems,
                stream);
        unrepackFromShaped(
                shaped.data(), lastRow - firstRow, codeSz, rowMajor.data());
        std::memcpy(
                out + (size_t)done * codeSz,
                rowMajor.data() + (size_t)(local - firstRow) * codeSz,
                (size_t)cur * codeSz);
        done += cur;
    }
}

void BinaryFlatIndex::reconstruct_batch(
        idx_t n,
        const idx_t* keys,
        uint8_t* out,
        aclrtStream stream) const {
    if (n == 0) {
        return;
    }
    for (idx_t i = 0; i < n; ++i) {
        reconstruct(keys[i], 1, out + (size_t)i * (size_t)code_size_, stream);
    }
}

} // namespace npu
} // namespace faiss
