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

#include <faiss/npu/StandardNpuResources.h>

#include <acl/acl.h>
#include <faiss/impl/FaissException.h>
#include <faiss/npu/NpuResources.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/NpuLog.h>
#include <faiss/npu/utils/NpuLogCfg.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>

namespace {
// Memory alignment for NPU allocations (typically 256 or 512 bytes)
// Ascend devices often benefit from 256-byte alignment
constexpr size_t kMemoryAlignment = 256;

// Helper function to align memory size
inline size_t alignSize(size_t size) {
    return (size + kMemoryAlignment - 1) & ~(kMemoryAlignment - 1);
}
} // namespace

namespace faiss {
namespace npu {

namespace {
// Default resource sizing (pinned + temporary) is chosen conservatively.
constexpr size_t kDefaultPinnedMemoryAllocation = (size_t)256 * 1024 * 1024;
constexpr size_t k4GiBTempMem = (size_t)512 * 1024 * 1024;
constexpr size_t k8GiBTempMem = (size_t)1024 * 1024 * 1024;
constexpr size_t kMaxTempMem = (size_t)1536 * 1024 * 1024;

inline size_t getDefaultTempMemForNPU(size_t totalMem, size_t requested) {
    if (requested == 0) {
        return 0;
    }

    if (totalMem <= (size_t)4 * 1024 * 1024 * 1024) {
        return std::min(requested, k4GiBTempMem);
    } else if (totalMem <= (size_t)8 * 1024 * 1024 * 1024) {
        return std::min(requested, k8GiBTempMem);
    } else {
        return std::min(requested, kMaxTempMem);
    }
}
} // namespace

namespace {
constexpr size_t kIvfListArenaChunkSize = 64UL * 1024 * 1024;
constexpr size_t kIvfListArenaMaxAllocation = 1UL * 1024 * 1024;
constexpr size_t kIvfListArenaMinChunkSize = 2UL * 1024 * 1024;
} // namespace

class IvfListMemoryPool {
   public:
    explicit IvfListMemoryPool(int device) : device_(device) {}

    ~IvfListMemoryPool() {
        DeviceScope scope(device_);
        for (const auto& chunk : chunks_) {
            if (chunk.base) {
                aclrtFree(chunk.base);
            }
        }
    }

    void* alloc(size_t size) {
        for (auto& chunk : chunks_) {
            if (void* p = allocFromChunk_(chunk, size)) {
                return p;
            }
        }

        const size_t minChunkSize = std::max(kIvfListArenaMinChunkSize, size);
        size_t chunkSize = std::max(kIvfListArenaChunkSize, size);
        void* base = nullptr;
        while (chunkSize >= minChunkSize) {
            if (aclrtMalloc(&base, chunkSize, ACL_MEM_MALLOC_HUGE_FIRST) ==
                ACL_SUCCESS) {
                break;
            }
            if (chunkSize == minChunkSize) {
                return nullptr;
            }
            chunkSize = std::max(minChunkSize, chunkSize / 2);
        }

        chunks_.push_back({static_cast<uint8_t*>(base), chunkSize, 0, {}});
        return allocFromChunk_(chunks_.back(), size);
    }

    bool dealloc(void* p, size_t size) {
        const auto address = reinterpret_cast<uintptr_t>(p);
        for (auto& chunk : chunks_) {
            const auto chunkBegin = reinterpret_cast<uintptr_t>(chunk.base);
            const auto chunkEnd = chunkBegin + chunk.size;
            if (address < chunkBegin || address >= chunkEnd) {
                continue;
            }

            const size_t offset = static_cast<size_t>(address - chunkBegin);
            auto next = chunk.freeBlocks.lower_bound(offset);
            size_t blockSize = size;
            if (next != chunk.freeBlocks.end() &&
                offset + blockSize == next->first) {
                blockSize += next->second;
                next = chunk.freeBlocks.erase(next);
            }
            if (next != chunk.freeBlocks.begin()) {
                auto prev = std::prev(next);
                if (prev->first + prev->second == offset) {
                    const size_t mergedOffset = prev->first;
                    blockSize += prev->second;
                    chunk.freeBlocks.erase(prev);
                    chunk.freeBlocks.emplace(mergedOffset, blockSize);
                    return true;
                }
            }
            chunk.freeBlocks.emplace(offset, blockSize);
            return true;
        }
        return false;
    }

    bool ownsPointer(const void* p) const {
        const auto address = reinterpret_cast<uintptr_t>(p);
        for (const auto& chunk : chunks_) {
            const auto chunkBegin = reinterpret_cast<uintptr_t>(chunk.base);
            if (address >= chunkBegin && address < chunkBegin + chunk.size) {
                return true;
            }
        }
        return false;
    }

   private:
    struct Chunk {
        uint8_t* base;
        size_t size;
        size_t nextOffset;
        std::map<size_t, size_t> freeBlocks;
    };

    void* allocFromChunk_(Chunk& chunk, size_t size) {
        for (auto it = chunk.freeBlocks.begin(); it != chunk.freeBlocks.end();
             ++it) {
            if (it->second < size) {
                continue;
            }
            const size_t offset = it->first;
            const size_t remaining = it->second - size;
            chunk.freeBlocks.erase(it);
            if (remaining > 0) {
                chunk.freeBlocks.emplace(offset + size, remaining);
            }
            return chunk.base + offset;
        }

        if (chunk.nextOffset + size <= chunk.size) {
            uint8_t* p = chunk.base + chunk.nextOffset;
            chunk.nextOffset += size;
            return p;
        }
        return nullptr;
    }

    int device_;
    std::vector<Chunk> chunks_;
};

StandardNpuResourcesImpl::StandardNpuResourcesImpl()
        : pinnedMemAlloc_(nullptr),
          pinnedMemAllocSize_(0),
          // Use a "huge" request and apply a clamp per device in
          // getTempMemoryAvailable(). This does not preallocate a pool; it is a
          // cap.
          tempMemSize_(std::numeric_limits<size_t>::max()),
          // Default pinned host buffer size (allocated lazily on demand).
          pinnedMemSize_(kDefaultPinnedMemoryAllocation),
          allocLogging_(false) {
    // ACL initialization is now handled automatically by NpuResources base
    // class constructor, so we don't need to call ensureAclInitialized() here.
    // The base class constructor is called before this constructor.
}

StandardNpuResourcesImpl::~StandardNpuResourcesImpl() {
    // destroy streams and free allocations
    for (auto& kv : defaultStreams_) {
        if (kv.second) {
            aclrtDestroyStream(kv.second);
        }
    }
    for (auto& kv : alternateStreams_) {
        for (auto s : kv.second) {
            if (s) {
                aclrtDestroyStream(s);
            }
        }
    }
    for (auto& kv : asyncCopyStreams_) {
        if (kv.second) {
            aclrtDestroyStream(kv.second);
        }
    }

    for (auto& devAllocs : allocs_) {
        const int device = devAllocs.first;
        auto* tempMem =
                tempMemory_.count(device) ? tempMemory_[device].get() : nullptr;
        auto* ivfMem = ivfListMemory_.count(device)
                ? ivfListMemory_[device].get()
                : nullptr;
        for (auto& p : devAllocs.second) {
            const bool isTempPoolAllocation =
                    tempMem && tempMem->ownsPointer(p.first);
            const bool isIvfListPoolAllocation =
                    ivfMem && ivfMem->ownsPointer(p.first);
            if (!isTempPoolAllocation && !isIvfListPoolAllocation) {
                aclrtFree(p.first);
            }
        }
    }
    allocs_.clear();

    // Free temporary memory pools
    tempMemory_.clear();
    tempOutstandingAllocs_.clear();
    ivfListMemory_.clear();

    // Free pinned memory
    if (pinnedMemAlloc_) {
        aclrtFreeHost(pinnedMemAlloc_);
        pinnedMemAlloc_ = nullptr;
        pinnedMemAllocSize_ = 0;
    }

    // ACL finalization is now handled automatically by NpuResources base
    // class destructor via releaseAclReference(), and aclFinalize() will be
    // called at program exit via the atexit handler. We don't need to call
    // releaseAclIfNeeded() here.
}

bool StandardNpuResourcesImpl::isInitialized_(int device) const {
    return defaultStreams_.count(device) > 0;
}

void StandardNpuResourcesImpl::initTempMemoryForDevice_(int device) {
    // Lazily create a temp pool for this device if enabled.
    if (tempMemSize_ == 0) {
        tempMemory_.erase(device);
        tempOutstandingAllocs_.erase(device);
        return;
    }
    if (tempMemory_.count(device) > 0) {
        return;
    }

    DeviceScope scope(device);

    size_t freeMem = 0;
    size_t totalMem = 0;
    aclError ret = aclrtGetMemInfo(ACL_HBM_MEM, &freeMem, &totalMem);
    if (ret != ACL_SUCCESS) {
        // Can't size a pool; leave disabled.
        return;
    }

    // Reserve 10% for system overhead (same as getTempMemoryAvailable()).
    const size_t reserved = totalMem / 10;
    const size_t avail = (freeMem > reserved) ? (freeMem - reserved) : 0;
    size_t want = getDefaultTempMemForNPU(totalMem, tempMemSize_);
    want = std::min(want, avail);

    // Try to allocate; if it fails, progressively reduce.
    for (int tries = 0; tries < 8 && want > 0; ++tries) {
        auto pool = std::make_unique<StackDeviceMemory>(device, want);
        if (pool->getBase()) {
            tempMemory_[device] = std::move(pool);
            // initialize counter
            if (tempOutstandingAllocs_.count(device) == 0) {
                tempOutstandingAllocs_[device] = 0;
            }
            return;
        }
        want /= 2;
    }
}

void StandardNpuResourcesImpl::createStreamsForDevice_(int device) {
    if (isInitialized_(device)) {
        return;
    }

    DeviceScope scope(device);

    aclrtStream defaultStream = nullptr;
    ACL_VERIFY(aclrtCreateStream(&defaultStream));
    defaultStreams_[device] = defaultStream;

    std::vector<aclrtStream> alts;
    for (int i = 0; i < 2; ++i) {
        aclrtStream s = nullptr;
        ACL_VERIFY(aclrtCreateStream(&s));
        alts.push_back(s);
    }
    alternateStreams_[device] = std::move(alts);

    aclrtStream copyStream = nullptr;
    ACL_VERIFY(aclrtCreateStream(&copyStream));
    asyncCopyStreams_[device] = copyStream;

    allocs_[device] = std::unordered_map<void*, AllocRequest>();

    // Initialize temp memory pool for this device (if enabled).
    initTempMemoryForDevice_(device);
}

void StandardNpuResourcesImpl::initializeForDevice(int device) {
    createStreamsForDevice_(device);
}

aclrtStream StandardNpuResourcesImpl::getDefaultStream(int device) {
    initializeForDevice(device);
    auto it = userDefaultStreams_.find(device);
    if (it != userDefaultStreams_.end()) {
        return it->second;
    }
    return defaultStreams_[device];
}

void StandardNpuResourcesImpl::setDefaultStream(
        int device,
        aclrtStream stream) {
    initializeForDevice(device);
    userDefaultStreams_[device] = stream;
}

std::vector<aclrtStream> StandardNpuResourcesImpl::getAlternateStreams(
        int device) {
    initializeForDevice(device);
    return alternateStreams_[device];
}

void* StandardNpuResourcesImpl::allocMemory(const AllocRequest& req) {
    DeviceScope scope(req.device);

    if (req.size == 0) {
        return nullptr;
    }

    void* p = nullptr;

    // Align size for better performance (similar to AscendMemory
    // implementation)
    size_t alignedSize = alignSize(req.size);

    // If requested temporary memory and we have a pool, sub-allocate from it.
    if (req.space == MemorySpace::Temporary) {
        initializeForDevice(req.device);
        auto it = tempMemory_.find(req.device);
        if (it != tempMemory_.end() && it->second) {
            p = it->second->alloc(
                    alignedSize,
                    req.stream ? req.stream : getDefaultStream(req.device));
        }
        if (!p) {
            // Overflow path: fall back to raw device alloc.
            AllocRequest overflowReq = req;
            overflowReq.type = AllocType::TemporaryMemoryOverflow;
            // allocate below with overflowReq for bookkeeping
            aclError ret =
                    aclrtMalloc(&p, alignedSize, ACL_MEM_MALLOC_HUGE_FIRST);
            FAISS_THROW_IF_NOT_FMT(
                    ret == ACL_SUCCESS,
                    "aclrtMalloc failed to allocate %zu bytes (aligned to "
                    "%zu) on device %d. ret=%d",
                    req.size,
                    alignedSize,
                    req.device,
                    (int)ret);

            AllocRequest storedReq = overflowReq;
            storedReq.size = alignedSize;
            allocs_[req.device][p] = storedReq;
            return p;
        }

        // Store pooled allocation (size for debug).
        AllocRequest storedReq = req;
        storedReq.size = alignedSize;
        allocs_[req.device][p] = storedReq;
        tempOutstandingAllocs_[req.device] += 1;
        return p;
    }

    // Non-temporary: allocate directly.
    if (req.type == AllocType::IVFLists && req.space == MemorySpace::Device &&
        alignedSize <= kIvfListArenaMaxAllocation) {
        auto& pool = ivfListMemory_[req.device];
        if (!pool) {
            pool = std::make_unique<IvfListMemoryPool>(req.device);
        }
        p = pool->alloc(alignedSize);
        if (p) {
            AllocRequest storedReq = req;
            storedReq.size = alignedSize;
            allocs_[req.device][p] = storedReq;
            if (allocLogging_) {
                FAISS_NPU_LOG(
                        FAISS_NPU_LVL_VERBOSE,
                        cfg.mask,
                        "Allocated %zu bytes (aligned to %zu) from IVF-list "
                        "pool on device %d",
                        req.size,
                        alignedSize,
                        req.device);
            }
            return p;
        }
    }

    aclError ret = aclrtMalloc(&p, alignedSize, ACL_MEM_MALLOC_HUGE_FIRST);

    if (ret != ACL_SUCCESS) {
        FAISS_ASSERT_FMT(
                ret == ACL_SUCCESS,
                "aclrtMalloc failed to allocate %zu bytes (aligned to %zu) "
                "on device %d. ret=%d",
                req.size,
                alignedSize,
                req.device,
                static_cast<int>(ret));
    }

    // Store the original request (with original size) for bookkeeping
    AllocRequest storedReq = req;
    storedReq.size = alignedSize; // Store aligned size for deallocation
    allocs_[req.device][p] = storedReq;

    if (allocLogging_) {
        FAISS_NPU_LOG(
                FAISS_NPU_LVL_VERBOSE,
                cfg.mask,
                "Allocated %zu bytes (aligned to %zu) on device %d, type: %s",
                req.size,
                alignedSize,
                req.device,
                allocTypeToString(req.type).c_str());
    }

    return p;
}

void StandardNpuResourcesImpl::deallocMemory(int device, void* in) {
    if (!in) {
        return;
    }
    DeviceScope scope(device);

    AllocRequest req;
    bool found = false;
    auto itDev = allocs_.find(device);
    if (itDev != allocs_.end()) {
        auto it = itDev->second.find(in);
        if (it != itDev->second.end()) {
            req = it->second;
            found = true;
            if (allocLogging_) {
                FAISS_NPU_LOG(
                        FAISS_NPU_LVL_VERBOSE,
                        cfg.mask,
                        "Deallocating %zu bytes on device %d, type: %s",
                        req.size,
                        device,
                        allocTypeToString(req.type).c_str());
            }
        } else {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_WARNING,
                    cfg.mask,
                    "Attempting to deallocate unknown pointer %p on device "
                    "%d",
                    in,
                    device);
        }
    }

    // If not found in bookkeeping but pointer belongs to the temp pool, do not
    // attempt to free it with aclrtFree (would corrupt the pool).
    if (!found) {
        auto itPool = tempMemory_.find(device);
        if (itPool != tempMemory_.end() && itPool->second &&
            itPool->second->ownsPointer(in)) {
            FAISS_THROW_IF_NOT_MSG(
                    false,
                    "Attempting to free a pooled pointer not tracked by resources");
        }
        auto itIvfPool = ivfListMemory_.find(device);
        if (itIvfPool != ivfListMemory_.end() && itIvfPool->second &&
            itIvfPool->second->ownsPointer(in)) {
            FAISS_THROW_IF_NOT_MSG(
                    false,
                    "Attempting to free an IVF-list pooled pointer not tracked by resources");
        }
    }

    if (found && req.space == MemorySpace::Temporary &&
        req.type != AllocType::TemporaryMemoryOverflow) {
        initializeForDevice(device);
        auto itPool = tempMemory_.find(device);
        if (itPool != tempMemory_.end() && itPool->second &&
            itPool->second->ownsPointer(in)) {
            const aclrtStream st =
                    req.stream ? req.stream : getDefaultStream(device);
            const bool ok = itPool->second->dealloc(in, st);
            if (ok) {
                itDev->second.erase(in);
                FAISS_THROW_IF_NOT_MSG(
                        tempOutstandingAllocs_[device] > 0,
                        "tempOutstandingAllocs underflow");
                tempOutstandingAllocs_[device] -= 1;
                return;
            }
            // Pool allocations must be freed in strict LIFO order (stack
            // semantics). We cannot safely reclaim or free pooled pointers
            // out-of-order.
            FAISS_THROW_IF_NOT_MSG(
                    false, "Temporary memory must be freed in LIFO order");
        }
    }

    if (found && req.type == AllocType::IVFLists &&
        req.space == MemorySpace::Device) {
        auto itPool = ivfListMemory_.find(device);
        if (itPool != ivfListMemory_.end() && itPool->second &&
            itPool->second->ownsPointer(in)) {
            FAISS_THROW_IF_NOT_MSG(
                    itPool->second->dealloc(in, req.size),
                    "Failed to return IVF-list allocation to its memory pool");
            itDev->second.erase(in);
            return;
        }
    }

    // Remove bookkeeping entry (if any) before freeing.
    if (found && itDev != allocs_.end()) {
        itDev->second.erase(in);
    }

    // Default: free via ACL.
    aclError ret = aclrtFree(in);
    if (ret != ACL_SUCCESS) {
        FAISS_ASSERT_FMT(
                ret == ACL_SUCCESS,
                "aclrtFree failed for memory %p on device %d. ret=%d",
                in,
                device,
                static_cast<int>(ret));
    }
}

size_t StandardNpuResourcesImpl::getTempMemoryAvailable(int device) const {
    // Check device memory info to determine available temporary memory
    // This is similar to AscendMemory's approach
    // Note: We need to set device context, but this is a const method
    // So we use aclrtSetDevice directly without DeviceScope
    int currentDevice = -1;
    aclrtGetDevice(&currentDevice);

    if (currentDevice != device) {
        aclrtSetDevice(device);
    }

    size_t freeMem = 0;
    size_t totalMem = 0;

    aclError ret = aclrtGetMemInfo(ACL_HBM_MEM, &freeMem, &totalMem);

    // Restore original device if we changed it
    if (currentDevice != device && currentDevice >= 0) {
        aclrtSetDevice(currentDevice);
    }

    if (ret == ACL_SUCCESS) {
        // Return available memory, but reserve some for system use
        // Reserve 10% for system overhead (similar to AscendMemory)
        size_t reserved = totalMem / 10;
        const size_t avail = (freeMem > reserved) ? (freeMem - reserved) : 0;

        // Apply a default cap; `tempMemSize_` is the user-requested cap.
        const size_t cap = getDefaultTempMemForNPU(totalMem, tempMemSize_);
        return std::min(avail, cap);
    }

    // If we can't get memory info, return 0 (no preallocated temp pool)
    return 0;
}

std::pair<void*, size_t> StandardNpuResourcesImpl::getPinnedMemory() {
    // If pinned memory is not allocated and size is requested, allocate it
    // This follows AscendMemory's approach of lazy allocation
    if (!pinnedMemAlloc_ && pinnedMemSize_ > 0) {
        aclError ret = aclrtMallocHost(&pinnedMemAlloc_, pinnedMemSize_);
        if (ret == ACL_SUCCESS) {
            pinnedMemAllocSize_ = pinnedMemSize_;
            if (allocLogging_) {
                FAISS_NPU_LOG(
                        FAISS_NPU_LVL_VERBOSE,
                        cfg.mask,
                        "Allocated pinned memory: %zu bytes",
                        pinnedMemAllocSize_);
            }
        } else {
            FAISS_NPU_LOG(
                    FAISS_NPU_LVL_WARNING,
                    cfg.mask,
                    "aclrtMallocHost failed for %zu bytes. ret=%d",
                    pinnedMemSize_,
                    (int)ret);
            // Don't fail, just return nullptr
            pinnedMemAlloc_ = nullptr;
            pinnedMemAllocSize_ = 0;
        }
    }

    return std::make_pair(pinnedMemAlloc_, pinnedMemAllocSize_);
}

aclrtStream StandardNpuResourcesImpl::getAsyncCopyStream(int device) {
    initializeForDevice(device);
    return asyncCopyStreams_[device];
}

bool StandardNpuResourcesImpl::isIVFListPoolPointer(int device, const void* p)
        const {
    auto it = ivfListMemory_.find(device);
    return it != ivfListMemory_.end() && it->second &&
            it->second->ownsPointer(p);
}

void StandardNpuResourcesImpl::setLogMemoryAllocations(bool enable) {
    allocLogging_ = enable;
}

void StandardNpuResourcesImpl::setPinnedMemory(size_t bytes) {
    // For safety, require configuration before first allocation.
    if (pinnedMemAlloc_) {
        FAISS_THROW_IF_NOT_MSG(
                pinnedMemAllocSize_ == bytes,
                "setPinnedMemory must be called before pinned memory is allocated (or set the same size)");
        return;
    }
    pinnedMemSize_ = bytes;
}

void StandardNpuResourcesImpl::setTempMemory(size_t bytes) {
    // Disallow resizing while pooled allocations are outstanding.
    for (auto& kv : tempOutstandingAllocs_) {
        if (kv.second != 0) {
            FAISS_THROW_IF_NOT_MSG(
                    false,
                    "Cannot resize temp memory pool while pooled allocations are outstanding");
        }
    }

    tempMemSize_ = bytes;

    // Reinitialize pools for already-initialized devices.
    for (auto& kv : defaultStreams_) {
        const int device = kv.first;
        DeviceScope scope(device);
        (void)aclrtSynchronizeStream(getDefaultStream(device));
        for (auto s : alternateStreams_[device]) {
            (void)aclrtSynchronizeStream(s);
        }
        (void)aclrtSynchronizeStream(asyncCopyStreams_[device]);

        tempMemory_.erase(device);
        initTempMemoryForDevice_(device);
    }
}

bool StandardNpuResourcesImpl::isTempPoolPointer(int device, const void* p)
        const {
    auto it = tempMemory_.find(device);
    if (it == tempMemory_.end() || !it->second) {
        return false;
    }
    return it->second->ownsPointer(p);
}

size_t StandardNpuResourcesImpl::getTempPoolSize(int device) const {
    auto it = tempMemory_.find(device);
    if (it == tempMemory_.end() || !it->second) {
        return 0;
    }
    return it->second->getSize();
}

size_t StandardNpuResourcesImpl::getTempPoolOutstandingAllocs(
        int device) const {
    auto it = tempOutstandingAllocs_.find(device);
    return (it == tempOutstandingAllocs_.end()) ? 0 : it->second;
}

// Wrapper
StandardNpuResources::StandardNpuResources()
        : res_(std::make_shared<StandardNpuResourcesImpl>()) {}

StandardNpuResources::~StandardNpuResources() = default;

std::shared_ptr<NpuResources> StandardNpuResources::getResources() {
    return res_;
}

void StandardNpuResources::setLogMemoryAllocations(bool enable) {
    res_->setLogMemoryAllocations(enable);
}

void StandardNpuResources::setPinnedMemory(size_t bytes) {
    res_->setPinnedMemory(bytes);
}

void StandardNpuResources::setTempMemory(size_t bytes) {
    res_->setTempMemory(bytes);
}

} // namespace npu
} // namespace faiss
