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

#ifdef FAISS_NPU_TEST_ACL_FAULTS

#include <faiss/impl/FaissException.h>
#include <faiss/npu/test/TestAllocationFailure.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <functional>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace faiss {
namespace npu {
namespace test {

enum class AclFault {
    None,
    Allocate,
    HostAllocate,
    Copy,
    Memset,
    Tensor,
    Workspace,
    Execute,
    Synchronize,
};

struct AclFaultResult {
    bool injected = false;
    size_t tensorsLeft = 0;
    size_t executions = 0;
    std::string failedApi;
};

// Keep allocation failures out of fixture bookkeeping and the resource
// delegate. The latter has its own device-allocation failure tests.
class HostAllocationPause {
   public:
    HostAllocationPause();
    ~HostAllocationPause();
    HostAllocationPause(const HostAllocationPause&) = delete;
    HostAllocationPause& operator=(const HostAllocationPause&) = delete;
};

class HostFaultResources : public AllocationFailureResources {
   public:
    using AllocationFailureResources::AllocationFailureResources;

    void* allocMemory(const AllocRequest& request) override {
        HostAllocationPause pause;
        return AllocationFailureResources::allocMemory(request);
    }

    void deallocMemory(int device, void* ptr) override {
        HostAllocationPause pause;
        AllocationFailureResources::deallocMemory(device, ptr);
    }
};

// Linux static-test binaries wrap ACL references at link time. Outside this
// scope, wrappers forward to the real SDK. Inside it, one selected call fails
// and operator callbacks are inert: an AICPU consumer cannot wait for a
// producer that the test deliberately prevents from running.
class AclFaultScope {
   public:
    AclFaultScope(AclFault fault, size_t ordinal, size_t workspaceBytes = 256);
    ~AclFaultScope();
    AclFaultScope(const AclFaultScope&) = delete;
    AclFaultScope& operator=(const AclFaultScope&) = delete;

    // Reports descriptors still owned by the caller before fixture cleanup.
    // Cleanup also makes legacy early-return cases safe to sweep repeatedly.
    AclFaultResult finish();

   private:
    struct State;
    std::unique_ptr<State> state_;
};

// Only use at call sites with throwing checks or explicit error returns.
// ACL_VERIFY and FAISS_ASSERT abort and must not receive SDK failures here.
inline std::vector<AclFault> operatorErrorKinds() {
    return {AclFault::Tensor, AclFault::Workspace, AclFault::Execute};
}

// Each factory creates fresh inputs/state with fault injection disabled. The
// first ordinal beyond the successful path ends that API's sweep, so all prior
// call sites are visited without relying on a brittle hard-coded call count.
template <class Factory>
void sweepAclFailures(
        const std::vector<AclFault>& faults,
        Factory factory,
        bool requireException,
        bool requireTensorCleanup = true,
        const std::function<void(const AclFaultResult&, bool)>& verify = {}) {
    ASSERT_FALSE(faults.empty());
    for (AclFault kind : faults) {
        SCOPED_TRACE(static_cast<int>(kind));
        bool reachedEnd = false;
        size_t kindFailures = 0;
        const size_t limit = kind == AclFault::HostAllocate ? 2048 : 128;
        for (size_t ordinal = 0; ordinal < limit; ++ordinal) {
            SCOPED_TRACE(ordinal);
            // operation is deliberately declared before scope: it must be
            // built with injection off, and finish() must see the descriptors
            // it still owns so tensorsLeft catches a missing release. It is
            // therefore destroyed after the sweep, and the injector suppresses
            // the resulting second destroy of an already-swept handle.
            auto operation = factory();
            bool threw = false;
            AclFaultScope scope(kind, ordinal);
            try {
                operation();
            } catch (const faiss::FaissException&) {
                threw = true;
            } catch (const std::bad_alloc&) {
                threw = true;
            }
            const AclFaultResult result = scope.finish();
            SCOPED_TRACE(result.failedApi);
            if (requireTensorCleanup) {
                EXPECT_EQ(result.tensorsLeft, 0);
            }
            if (verify) {
                verify(result, threw);
            }
            if (!result.injected) {
                EXPECT_FALSE(threw) << "failure without an injected SDK error";
                reachedEnd = true;
                break;
            }
            ++kindFailures;
            EXPECT_FALSE(result.failedApi.empty());
            if (requireException || kind == AclFault::HostAllocate) {
                EXPECT_TRUE(threw) << "SDK failure was silently ignored";
            }
        }
        EXPECT_TRUE(reachedEnd) << "fault sweep did not reach its final call";
        EXPECT_GT(kindFailures, 0) << "selected fault kind was never injected";
    }
}

} // namespace test
} // namespace npu
} // namespace faiss

#endif
