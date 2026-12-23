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
 * Stack-based temporary device memory allocator for NPU.
 */

#include <faiss/impl/FaissException.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/StackDeviceMemory.h>

#include <algorithm>

namespace faiss {
namespace npu {

namespace {
constexpr size_t kMinAlign = 256;
}

StackDeviceMemory::StackDeviceMemory(
        int device,
        size_t bytes,
        size_t alignBytes)
        : device_(device), alignBytes_(std::max(alignBytes, kMinAlign)) {
    reset(bytes);
}

StackDeviceMemory::~StackDeviceMemory() {
    destroyPool_();
}

void StackDeviceMemory::destroyPool_() {
    DeviceScope scope(device_);

    // Best-effort: destroy any outstanding events.
    for (auto& b : stack_) {
        if (b.event) {
            (void)aclrtDestroyEvent(b.event);
            b.event = nullptr;
        }
    }
    stack_.clear();

    if (base_) {
        (void)aclrtFree(base_);
        base_ = nullptr;
    }
    sizeBytes_ = 0;
    offset_ = 0;
}

size_t StackDeviceMemory::alignUp_(size_t v) const {
    const size_t a = alignBytes_;
    return (v + a - 1) & ~(a - 1);
}

void StackDeviceMemory::reset(size_t bytes) {
    destroyPool_();

    if (bytes == 0) {
        return;
    }

    DeviceScope scope(device_);
    size_t aligned = alignUp_(bytes);
    void* p = nullptr;
    aclError ret = aclrtMalloc(&p, aligned, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        // Disable pool if we cannot allocate requested size.
        return;
    }

    base_ = p;
    sizeBytes_ = aligned;
    offset_ = 0;
}

bool StackDeviceMemory::ownsPointer(const void* p) const {
    if (!base_ || !p) {
        return false;
    }
    const uintptr_t b = (uintptr_t)base_;
    const uintptr_t x = (uintptr_t)p;
    return x >= b && x < (b + sizeBytes_);
}

void StackDeviceMemory::reclaimCompleted_() {
    // Reclaim from the top only, in order, if frees have occurred and events
    // are complete.
    while (!stack_.empty()) {
        Block& top = stack_.back();
        if (!top.freed || !top.event) {
            break;
        }
        aclrtEventRecordedStatus status = ACL_EVENT_RECORDED_STATUS_NOT_READY;
        aclError q = aclrtQueryEventStatus(top.event, &status);
        if (q == ACL_SUCCESS && status == ACL_EVENT_RECORDED_STATUS_COMPLETE) {
            (void)aclrtDestroyEvent(top.event);
            top.event = nullptr;
            offset_ = top.prevOffset;
            stack_.pop_back();
        } else {
            break;
        }
    }
}

void* StackDeviceMemory::alloc(size_t bytes, aclrtStream stream) {
    if (!base_ || bytes == 0) {
        return nullptr;
    }

    DeviceScope scope(device_);
    reclaimCompleted_();

    const size_t need = alignUp_(bytes);
    if (offset_ + need > sizeBytes_) {
        return nullptr;
    }

    Block b;
    b.prevOffset = offset_;
    b.size = need;
    b.event = nullptr;
    b.freed = false;
    stack_.push_back(b);

    void* out = (void*)((uintptr_t)base_ + offset_);
    offset_ += need;

    (void)stream; // used on free for ordering
    return out;
}

bool StackDeviceMemory::dealloc(void* p, aclrtStream stream) {
    if (!p) {
        return true;
    }
    if (!ownsPointer(p)) {
        return false;
    }

    DeviceScope scope(device_);
    reclaimCompleted_();

    if (stack_.empty()) {
        return false;
    }

    // Find the block corresponding to `p`.
    const uintptr_t want = (uintptr_t)p;
    int foundIdx = -1;
    for (int i = (int)stack_.size() - 1; i >= 0; --i) {
        const uintptr_t cur = (uintptr_t)base_ + stack_[(size_t)i].prevOffset;
        if (cur == want) {
            foundIdx = i;
            break;
        }
    }

    if (foundIdx < 0) {
        return false;
    }

    // Enforce LIFO *logical frees*: you may only free the top-most unfreed
    // block. We allow freeing below blocks only if all blocks above have
    // already been freed (even if their events haven't completed yet). This
    // avoids false LIFO failures due to async event completion.
    for (size_t j = (size_t)foundIdx + 1; j < stack_.size(); ++j) {
        if (!stack_[j].freed) {
            return false;
        }
    }

    Block& b = stack_[(size_t)foundIdx];
    if (!b.freed) {
        // Record an event on the stream that used this memory; only reclaim
        // after completion.
        if (!b.event) {
            ACL_VERIFY(aclrtCreateEvent(&b.event));
            ACL_VERIFY(aclrtRecordEvent(b.event, stream));
        }
        b.freed = true;
    }

    reclaimCompleted_();
    return true;
}

} // namespace npu
} // namespace faiss
