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
#include <gtest/gtest.h>

#include <memory>
#include <new>
#include <unordered_set>
#include <utility>

namespace faiss {
namespace npu {
namespace test {

class InjectedAllocationFailure : public std::bad_alloc {};

// Failure injection for MemorySpace::Device allocations, used by one thread at
// a time. Temporary-space requests used by paired operators are excluded.
// Successful requests still allocate real memory through the delegate.
class AllocationFailureResources : public NpuResources {
   public:
    explicit AllocationFailureResources(std::shared_ptr<NpuResources> delegate)
            : delegate_(std::move(delegate)) {}

    void failAfter(size_t successfulAllocations) {
        remaining_ = successfulAllocations;
        armed_ = true;
    }

    void disableFailure() {
        armed_ = false;
    }

    // Scope-bound disarm. Without it, an operation that exits by anything other
    // than InjectedAllocationFailure would leave the resource armed with a
    // stale remaining_ count, and the next test in the same binary would see a
    // spurious injected failure.
    class ScopedDisarm {
       public:
        explicit ScopedDisarm(AllocationFailureResources& owner)
                : owner_(owner) {}
        ~ScopedDisarm() {
            owner_.disableFailure();
        }
        ScopedDisarm(const ScopedDisarm&) = delete;
        ScopedDisarm& operator=(const ScopedDisarm&) = delete;

       private:
        AllocationFailureResources& owner_;
    };

    // Run one attempt, catching only the explicitly injected failure.
    template <class Operation>
    void runWithFailure(
            size_t successfulAllocations,
            bool& failed,
            Operation&& operation) {
        ScopedDisarm disarm(*this);
        failAfter(successfulAllocations);
        try {
            operation();
        } catch (const InjectedAllocationFailure&) {
            failed = true;
        }
    }

    size_t outstandingAllocations() const {
        return allocations_.size();
    }

    // Drop the tracked set so one leaking round does not make every later round
    // and every later test sharing this object fail as well.
    void forgetOutstandingAllocations() {
        allocations_.clear();
    }

    // allocations_ is an unsynchronised unordered_set, and both this override
    // and deallocMemory below mutate it. Sound only because the fault tests
    // drive one NpuIndexFlat/NpuIndexIVFPQ from the test thread; a threaded
    // IndexShards/IndexReplicas over this resource would race here.
    void* allocMemory(const AllocRequest& request) override {
        if (armed_ && request.space == MemorySpace::Device &&
            request.size != 0) {
            if (remaining_ == 0) {
                armed_ = false;
                throw InjectedAllocationFailure();
            }
            --remaining_;
        }
        void* ptr = delegate_->allocMemory(request);
        if (ptr != nullptr) {
            allocations_.insert(ptr);
        }
        return ptr;
    }

    // Unsynchronised mutation of allocations_; see allocMemory above.
    void deallocMemory(int device, void* ptr) override {
        delegate_->deallocMemory(device, ptr);
        allocations_.erase(ptr);
    }

    void initializeForDevice(int device) override {
        delegate_->initializeForDevice(device);
    }

    aclrtStream getDefaultStream(int device) override {
        return delegate_->getDefaultStream(device);
    }

    void setDefaultStream(int device, aclrtStream stream) override {
        delegate_->setDefaultStream(device, stream);
    }

    std::vector<aclrtStream> getAlternateStreams(int device) override {
        return delegate_->getAlternateStreams(device);
    }

    size_t getTempMemoryAvailable(int device) const override {
        return delegate_->getTempMemoryAvailable(device);
    }

    std::pair<void*, size_t> getPinnedMemory() override {
        return delegate_->getPinnedMemory();
    }

    aclrtStream getAsyncCopyStream(int device) override {
        return delegate_->getAsyncCopyStream(device);
    }

   private:
    std::shared_ptr<NpuResources> delegate_;
    std::unordered_set<void*> allocations_;
    size_t remaining_ = 0;
    bool armed_ = false;
};

// Fails one device allocation per round, walking the ordinal forward until a
// round completes without an injected failure. The body reports whether it
// caught the injection and must release everything it allocated before it
// returns, so each round also checks for leaks.
template <class Body>
void sweepAllocationFailures(
        AllocationFailureResources& resources,
        size_t limit,
        Body body) {
    bool completed = false;
    for (size_t failAt = 0; failAt < limit; ++failAt) {
        SCOPED_TRACE(failAt);
        bool failed = false;
        {
            // The body may call runWithFailure itself, but it may also throw
            // past it, so guard the round too: leaving the resource armed would
            // leak an injected failure into the next round and the next test.
            AllocationFailureResources::ScopedDisarm disarm(resources);
            body(failAt, failed);
        }
        if (resources.outstandingAllocations() != 0) {
            // allocations_ is cumulative, so report the first leaking round and
            // stop instead of repeating the same failure for every later round.
            ADD_FAILURE() << "round leaked "
                          << resources.outstandingAllocations()
                          << " device allocations";
            resources.forgetOutstandingAllocations();
            return;
        }
        if (!failed) {
            EXPECT_GT(failAt, 0);
            completed = true;
            break;
        }
    }
    EXPECT_TRUE(completed) << "allocation sweep did not reach success";
}

} // namespace test
} // namespace npu
} // namespace faiss
