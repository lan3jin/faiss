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

/**
 * Simple stack-based temporary device memory allocator for NPU.
 *
 * Stack-based temporary device memory allocator:
 * - pre-allocates a contiguous device buffer
 * - supports fast sub-allocations
 * - deallocation is LIFO; otherwise callers should fall back to overflow allocs
 *
 * Safety note:
 * - Device work is asynchronous. To safely reuse memory, this allocator records
 *   an event on free and only reclaims the top-of-stack when the event has
 * completed.
 */

#pragma once

#include <acl/acl_rt.h>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace faiss {
namespace npu {

class StackDeviceMemory {
   public:
    StackDeviceMemory(int device, size_t bytes, size_t alignBytes = 256);
    ~StackDeviceMemory();

    StackDeviceMemory(const StackDeviceMemory&) = delete;
    StackDeviceMemory& operator=(const StackDeviceMemory&) = delete;

    /// (Re-)allocate the underlying pool to `bytes` (frees old pool).
    void reset(size_t bytes);

    size_t getSize() const {
        return sizeBytes_;
    }

    /// Returns the base device pointer for the pool (may be null if disabled).
    void* getBase() const {
        return base_;
    }

    /// Returns true if `p` lies within the pool range.
    bool ownsPointer(const void* p) const;

    /// Allocate `bytes` from the pool, aligned to `alignBytes_`.
    /// Returns nullptr if the pool is disabled or does not have space.
    void* alloc(size_t bytes, aclrtStream stream);

    /// Free a pointer previously returned by alloc().
    /// Only supports LIFO reclamation; non-LIFO frees return false.
    bool dealloc(void* p, aclrtStream stream);

   private:
    struct Block {
        size_t prevOffset = 0;
        size_t size = 0;
        aclrtEvent event = nullptr;
        bool freed = false;
    };

    void destroyPool_();
    void reclaimCompleted_();
    size_t alignUp_(size_t v) const;

   private:
    int device_;
    size_t alignBytes_;
    void* base_ = nullptr;
    size_t sizeBytes_ = 0;
    size_t offset_ = 0;
    std::vector<Block> stack_;
};

} // namespace npu
} // namespace faiss
