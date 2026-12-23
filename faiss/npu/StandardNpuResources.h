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

#include <faiss/npu/NpuResources.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/StackDeviceMemory.h>

#include <map>
#include <memory>
#include <unordered_map>
#include <vector>

namespace faiss {
namespace npu {

class IvfListMemoryPool;

/// Standard implementation of NpuResources
class StandardNpuResourcesImpl : public NpuResources {
   public:
    StandardNpuResourcesImpl();
    ~StandardNpuResourcesImpl() override;

    // NpuResources interface
    void initializeForDevice(int device) override;
    aclrtStream getDefaultStream(int device) override;
    void setDefaultStream(int device, aclrtStream stream) override;
    std::vector<aclrtStream> getAlternateStreams(int device) override;
    void* allocMemory(const AllocRequest& req) override;
    void deallocMemory(int device, void* in) override;
    size_t getTempMemoryAvailable(int device) const override;
    std::pair<void*, size_t> getPinnedMemory() override;
    aclrtStream getAsyncCopyStream(int device) override;

    /// Enables VERBOSE-level logging for memory allocations and deallocations.
    /// The log is visible when FAISS is built with FAISS_NPU_LOG_MASK
    /// containing VERBOSE (0x8), which is included by the default mask 11.
    void setLogMemoryAllocations(bool enable);

    /// Configure the size of the shared pinned host buffer returned by
    /// `getPinnedMemory()`. This buffer is used for staging/paging (H2D/D2H).
    /// Must be called before the first successful `getPinnedMemory()`
    /// allocation.
    void setPinnedMemory(size_t bytes);

    /// Configure a cap (in bytes) on the amount of temporary device memory that
    /// this resources object reports as available for workspace.
    /// This does not preallocate a pool; it bounds `getTempMemoryAvailable()`.
    /// Default is clamped based on device total memory (up to 1.5GiB).
    void setTempMemory(size_t bytes);

    /// Debug/test helpers (host-side):
    /// Returns true if `p` lies within the temporary pool of `device`.
    bool isTempPoolPointer(int device, const void* p) const;

    /// Returns the current temporary pool size in bytes for `device` (0 if
    /// disabled).
    size_t getTempPoolSize(int device) const;

    /// Returns number of outstanding pooled allocations for `device`.
    size_t getTempPoolOutstandingAllocs(int device) const;

    /// Returns true if `p` is backed by the persistent IVF-list arena.
    /// Exposed for diagnostics and resource tests.
    bool isIVFListPoolPointer(int device, const void* p) const;

   private:
    bool isInitialized_(int device) const;
    void createStreamsForDevice_(int device);
    void initTempMemoryForDevice_(int device);

   private:
    // outstanding allocations per device
    std::unordered_map<int, std::unordered_map<void*, AllocRequest>> allocs_;

    // default streams per device
    std::unordered_map<int, aclrtStream> defaultStreams_;
    // user override streams per device
    std::unordered_map<int, aclrtStream> userDefaultStreams_;
    // alternate streams per device
    std::unordered_map<int, std::vector<aclrtStream>> alternateStreams_;
    // async copy stream per device
    std::unordered_map<int, aclrtStream> asyncCopyStreams_;

    // temporary memory pool per device
    std::unordered_map<int, std::unique_ptr<StackDeviceMemory>> tempMemory_;
    std::unordered_map<int, size_t> tempOutstandingAllocs_;

    // Persistent small-block arena for IVF list codes and labels. This avoids
    // one raw aclrtMalloc per non-empty inverted list.
    std::unordered_map<int, std::unique_ptr<IvfListMemoryPool>> ivfListMemory_;

    // pinned memory buffer
    void* pinnedMemAlloc_ = nullptr;
    size_t pinnedMemAllocSize_ = 0;

    // config
    size_t tempMemSize_ = 0;   // not pooled; informational
    size_t pinnedMemSize_ = 0; // not allocated by default
    bool allocLogging_ = false;
};

/// User-facing wrapper
class StandardNpuResources : public NpuResourcesProvider {
   public:
    StandardNpuResources();
    ~StandardNpuResources() override;

    std::shared_ptr<NpuResources> getResources() override;

    /// Enables VERBOSE-level memory allocation/deallocation diagnostics.
    /// Requires VERBOSE (0x8) to be included in FAISS_NPU_LOG_MASK.
    void setLogMemoryAllocations(bool enable);

    /// Sets the size of the shared pinned host buffer for staging/paging.
    void setPinnedMemory(size_t bytes);

    /// Sets a cap on reported temporary device workspace size.
    void setTempMemory(size_t bytes);

   private:
    std::shared_ptr<StandardNpuResourcesImpl> res_;
};

} // namespace npu
} // namespace faiss
