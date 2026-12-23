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

#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include <aclnnop/aclnn_cast.h>
#include <aclnnop/aclnn_mm.h>
#include <aclnnop/aclnn_mul.h>
#include <aclnnop/aclnn_reduce_sum.h>
#include <aclnnop/aclnn_svd.h>
#include <faiss/npu/test/TestAclFault.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/DistanceFlatIP.h>
#include <faiss/npu/utils/FlatOpApi.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {
using faiss::npu::test::AclFault;
using faiss::npu::test::AclFaultResult;
constexpr auto injectedError = ACL_ERROR_INVALID_PARAM;

template <class>
struct Signature;
template <class R, class... Args>
struct Signature<R (*)(Args...)> {
    using Result = R;
    template <size_t I>
    using Arg = std::tuple_element_t<I, std::tuple<Args...>>;
};

struct TensorMemory {
    void* data;
    size_t bytes;
};
struct FakeExecutor {
    std::vector<TensorMemory> outputs;
};
struct FaultContext {
    AclFault kind;
    size_t ordinal;
    size_t workspaceBytes;
    // Ordinal counter, internal to the injector: no consumer reads it, so it is
    // not exposed on AclFaultResult.
    size_t calls = 0;
    AclFaultResult result;
    std::vector<aclTensor*> tensors;
    std::vector<aclIntArray*> arrays;
    std::unordered_map<const aclTensor*, TensorMemory> memory;
    std::vector<std::unique_ptr<FakeExecutor>> executors;
    std::vector<aclrtStream> streams;
};
thread_local FaultContext* activeFault = nullptr;
thread_local unsigned hostAllocationPauses = 0;

bool failCall(AclFault kind, const char* name) {
    if (kind == AclFault::HostAllocate && hostAllocationPauses != 0) {
        return false;
    }
    if (!activeFault || activeFault->kind != kind) {
        return false;
    }
    const size_t call = activeFault->calls++;
    if (activeFault->result.injected || call != activeFault->ordinal) {
        return false;
    }
    activeFault->result.injected = true;
    activeFault->result.failedApi = name;
    return true;
}

// finish() destroys every descriptor the scope still tracks. A handle the
// caller still owns is destroyed later, after the scope was popped, so the
// bookkeeping no longer knows it and would forward it to the SDK twice. Record
// what the sweep destroyed, and swallow one matching destroy per handle.
thread_local std::unordered_set<const void*> sweptHandles;

void rememberSweptHandle(const void* handle) {
    faiss::npu::test::HostAllocationPause pause;
    sweptHandles.insert(handle);
}

bool consumeSweptHandle(const void* handle) {
    return sweptHandles.erase(handle) != 0;
}

void rememberStream(aclrtStream stream) {
    faiss::npu::test::HostAllocationPause pause;
    if (activeFault && stream &&
        std::find(
                activeFault->streams.begin(),
                activeFault->streams.end(),
                stream) == activeFault->streams.end()) {
        activeFault->streams.push_back(stream);
    }
}

bool outputArgument(const char* name, size_t index) {
    struct Outputs {
        const char* name;
        size_t first;
        size_t last;
    };
    static constexpr Outputs outputs[] = {
            {"aclnnFaissDistFlatExtremaFp32GetWorkspaceSize", 4, 6},
            {"aclnnFaissAssignIvfpqCoarseGetWorkspaceSize", 4, 4},
            {"aclnnFaissEncodeIvfpqResidualGetWorkspaceSize", 4, 4},
            {"aclnnFaissTopkFlatFp32CpuGetWorkspaceSize", 6, 7},
            {"aclnnFaissDistIvfpqSubspaceGetWorkspaceSize", 3, 3},
            {"aclnnFaissDistIvfpqIpGetWorkspaceSize", 8, 12},
            {"aclnnFaissDistIvfpqL2GetWorkspaceSize", 7, 11},
            {"aclnnFaissTopkIvfpqL3CpuGetWorkspaceSize", 4, 5},
            {"aclnnFaissDistFlatIpGetWorkspaceSize", 4, 6},
            {"aclnnFaissDistFlatL2GetWorkspaceSize", 5, 7},
            {"aclnnFaissTopkFlatCpuGetWorkspaceSize", 6, 7},
            {"aclnnFaissDistFlatInt8L2GetWorkspaceSize", 5, 7},
            {"aclnnFaissDistFlatInt8CosGetWorkspaceSize", 6, 8},
            {"aclnnDistanceFlatIPGetWorkspaceSize", 3, 5},
            {"aclnnMmGetWorkspaceSize", 2, 2},
            {"aclnnSvdGetWorkspaceSize", 3, 5},
            {"aclnnCastGetWorkspaceSize", 2, 2},
            {"aclnnMulGetWorkspaceSize", 2, 2},
            {"aclnnReduceSumGetWorkspaceSize", 4, 4},
    };
    for (const auto& entry : outputs) {
        if (std::strcmp(name, entry.name) == 0) {
            return index >= entry.first && index <= entry.last;
        }
    }
    return false;
}

template <class T>
void captureOutput(
        FakeExecutor& executor,
        const char* name,
        size_t index,
        T value) {
    if constexpr (
            std::is_same_v<T, aclTensor*> ||
            std::is_same_v<T, const aclTensor*>) {
        // Reached only from fakeWorkspace, which requires an active scope.
        if (outputArgument(name, index)) {
            const auto found = activeFault->memory.find(value);
            if (found != activeFault->memory.end()) {
                executor.outputs.push_back(found->second);
            }
        }
    }
}

// Reached only through WRAP_ACLNN and OperatorThunk::call, which test the
// thread_local activeFault first, so both may assume an active scope.
template <class... Args>
int fakeWorkspace(const char* name, Args... args) {
    auto values = std::forward_as_tuple(args...);
    *std::get<sizeof...(Args) - 2>(values) = activeFault->workspaceBytes;
    *std::get<sizeof...(Args) - 1>(values) = nullptr;
    if (failCall(AclFault::Workspace, name)) {
        *std::get<sizeof...(Args) - 2>(values) = 0;
        return injectedError;
    }
    faiss::npu::test::HostAllocationPause pause;
    auto executor = std::make_unique<FakeExecutor>();
    size_t index = 0;
    (captureOutput(*executor, name, index++, args), ...);
    *std::get<sizeof...(Args) - 1>(values) =
            reinterpret_cast<aclOpExecutor*>(executor.get());
    activeFault->executors.push_back(std::move(executor));
    return ACL_SUCCESS;
}
// Defined after the real ACL declarations below.
int initializeOutputs(aclOpExecutor* executor);
template <class... Args>
int fakeExecute(const char* name, Args... args) {
    ++activeFault->result.executions;
    auto values = std::forward_as_tuple(args...);
    rememberStream(std::get<sizeof...(Args) - 1>(values));
    if (failCall(AclFault::Execute, name)) {
        return injectedError;
    }
    return initializeOutputs(std::get<sizeof...(Args) - 2>(values));
}
} // namespace

// Most ACL entry points below share one of two wrapper shapes, so
// generate them from the symbol name and its argument count.
#define ACL_ARGS_1(S) S::Arg<0> a0
#define ACL_ARGS_2(S) ACL_ARGS_1(S), S::Arg<1> a1
#define ACL_ARGS_3(S) ACL_ARGS_2(S), S::Arg<2> a2
#define ACL_ARGS_4(S) ACL_ARGS_3(S), S::Arg<3> a3
#define ACL_ARGS_5(S) ACL_ARGS_4(S), S::Arg<4> a4
#define ACL_ARGS_6(S) ACL_ARGS_5(S), S::Arg<5> a5
#define ACL_ARGS_7(S) ACL_ARGS_6(S), S::Arg<6> a6
#define ACL_ARGS_8(S) ACL_ARGS_7(S), S::Arg<7> a7
#define ACL_ARGS_9(S) ACL_ARGS_8(S), S::Arg<8> a8
#define ACL_VALS_1 a0
#define ACL_VALS_2 ACL_VALS_1, a1
#define ACL_VALS_3 ACL_VALS_2, a2
#define ACL_VALS_4 ACL_VALS_3, a3
#define ACL_VALS_5 ACL_VALS_4, a4
#define ACL_VALS_6 ACL_VALS_5, a5
#define ACL_VALS_7 ACL_VALS_6, a6
#define ACL_VALS_8 ACL_VALS_7, a7
// Injects one selected failure, otherwise forwards to the real SDK call.
#define WRAP_FAILING(arity, symbol, kind)                                  \
    using Signature_##symbol = Signature<decltype(&symbol)>;               \
    extern "C" Signature_##symbol::Result __wrap_##symbol(                 \
            ACL_ARGS_##arity(Signature_##symbol)) {                        \
        if (failCall(kind, #symbol)) {                                     \
            return static_cast<Signature_##symbol::Result>(injectedError); \
        }                                                                  \
        return __real_##symbol(ACL_VALS_##arity);                          \
    }
// Inside a fault scope the inert fake runs so the sweep can fail any call.
#define WRAP_ACLNN(arity, symbol, fake)                      \
    extern "C" decltype(symbol) __real_##symbol;             \
    using Signature_##symbol = Signature<decltype(&symbol)>; \
    extern "C" Signature_##symbol::Result __wrap_##symbol(   \
            ACL_ARGS_##arity(Signature_##symbol)) {          \
        if (activeFault) {                                   \
            return static_cast<Signature_##symbol::Result>(  \
                    fake(#symbol, ACL_VALS_##arity));        \
        }                                                    \
        return __real_##symbol(ACL_VALS_##arity);            \
    }

extern "C" decltype(aclrtMalloc) __real_aclrtMalloc;
extern "C" decltype(aclrtMemcpy) __real_aclrtMemcpy;
extern "C" decltype(aclrtMemcpyAsync) __real_aclrtMemcpyAsync;
extern "C" decltype(aclrtMemset) __real_aclrtMemset;
extern "C" decltype(aclrtMemsetAsync) __real_aclrtMemsetAsync;
extern "C" decltype(aclrtSynchronizeStream) __real_aclrtSynchronizeStream;
extern "C" decltype(aclCreateTensor) __real_aclCreateTensor;
extern "C" decltype(aclDestroyTensor) __real_aclDestroyTensor;

// Only undefined references from these static test binaries are redirected.
// Allocations inside the shared SDK and other processes are unaffected.
extern "C" void* __real__Znwm(std::size_t);
extern "C" void* __real__Znam(std::size_t);
extern "C" void* __wrap__Znwm(std::size_t bytes) {
    if (failCall(AclFault::HostAllocate, "operator new")) {
        throw std::bad_alloc();
    }
    return __real__Znwm(bytes);
}
extern "C" void* __wrap__Znam(std::size_t bytes) {
    if (failCall(AclFault::HostAllocate, "operator new[]")) {
        throw std::bad_alloc();
    }
    return __real__Znam(bytes);
}

using Signature_aclrtMalloc = Signature<decltype(&aclrtMalloc)>;
extern "C" Signature_aclrtMalloc::Result __wrap_aclrtMalloc(
        ACL_ARGS_3(Signature_aclrtMalloc)) {
    if (failCall(AclFault::Allocate, "aclrtMalloc")) {
        *a0 = nullptr;
        return static_cast<Signature_aclrtMalloc::Result>(injectedError);
    }
    auto result = __real_aclrtMalloc(a0, a1, a2);
    // Inert operators do not initialize outputs. Zero fresh allocations so
    // host-side range checks see valid labels/codes while exercising errors.
    if (activeFault && result == ACL_SUCCESS && *a0 && a1 != 0) {
        const auto status = __real_aclrtMemset(*a0, a1, 0, a1);
        if (status != ACL_SUCCESS) {
            aclrtFree(*a0);
            *a0 = nullptr;
            return status;
        }
    }
    return result;
}

WRAP_FAILING(5, aclrtMemcpy, AclFault::Copy);

WRAP_FAILING(4, aclrtMemset, AclFault::Memset);

// Fault tests may unwind the host staging arrays these calls read immediately
// after issuing them, so inside a fault scope complete the transfer before
// returning. Never injects: the sweep drives the synchronous variants.
#define WRAP_SYNCING(arity, symbol, stream)                  \
    using Signature_##symbol = Signature<decltype(&symbol)>; \
    extern "C" Signature_##symbol::Result __wrap_##symbol(   \
            ACL_ARGS_##arity(Signature_##symbol)) {          \
        rememberStream(stream);                              \
        auto result = __real_##symbol(ACL_VALS_##arity);     \
        if (activeFault && result == ACL_SUCCESS) {          \
            return __real_aclrtSynchronizeStream(stream);    \
        }                                                    \
        return result;                                       \
    }

WRAP_SYNCING(6, aclrtMemcpyAsync, a5);
WRAP_SYNCING(5, aclrtMemsetAsync, a4);
#undef WRAP_SYNCING

using Signature_aclrtSynchronizeStream =
        Signature<decltype(&aclrtSynchronizeStream)>;
extern "C" Signature_aclrtSynchronizeStream::Result
__wrap_aclrtSynchronizeStream(Signature_aclrtSynchronizeStream::Arg<0> a0) {
    rememberStream(a0);
    const auto status = __real_aclrtSynchronizeStream(a0);
    if (status == ACL_SUCCESS &&
        failCall(AclFault::Synchronize, "aclrtSynchronizeStream")) {
        return injectedError;
    }
    return status;
}

using Signature_aclCreateTensor = Signature<decltype(&aclCreateTensor)>;
extern "C" Signature_aclCreateTensor::Result __wrap_aclCreateTensor(
        ACL_ARGS_9(Signature_aclCreateTensor)) {
    if (failCall(AclFault::Tensor, "aclCreateTensor")) {
        return nullptr;
    }
    faiss::npu::test::HostAllocationPause pause;
    auto result = __real_aclCreateTensor(a0, a1, a2, a3, a4, a5, a6, a7, a8);
    if (activeFault && result) {
        try {
            activeFault->tensors.push_back(result);
            size_t bytes = 0;
            switch (a2) {
                case ACL_FLOAT:
                case ACL_INT32:
                case ACL_UINT32:
                    bytes = 4;
                    break;
                case ACL_FLOAT16:
                case ACL_INT16:
                case ACL_UINT16:
                    bytes = 2;
                    break;
                case ACL_DOUBLE:
                case ACL_INT64:
                case ACL_UINT64:
                    bytes = 8;
                    break;
                case ACL_INT8:
                case ACL_UINT8:
                case ACL_BOOL:
                    bytes = 1;
                    break;
                default:
                    break;
            }
            for (int64_t i = 0; i < a7; ++i) {
                if (a6[i] <= 0 ||
                    bytes > SIZE_MAX / static_cast<size_t>(a6[i])) {
                    bytes = 0;
                    break;
                }
                bytes *= static_cast<size_t>(a6[i]);
            }
            activeFault->memory[result] = {a8, bytes};
        } catch (...) {
            auto& tensors = activeFault->tensors;
            tensors.erase(
                    std::remove(tensors.begin(), tensors.end(), result),
                    tensors.end());
            activeFault->memory.erase(result);
            __real_aclDestroyTensor(result);
            throw;
        }
    }
    return result;
}

using Signature_aclDestroyTensor = Signature<decltype(&aclDestroyTensor)>;
extern "C" Signature_aclDestroyTensor::Result __wrap_aclDestroyTensor(
        Signature_aclDestroyTensor::Arg<0> a0) {
    if (consumeSweptHandle(a0)) {
        return ACL_SUCCESS;
    }
    if (activeFault) {
        activeFault->memory.erase(a0);
        auto& tensors = activeFault->tensors;
        tensors.erase(
                std::remove(tensors.begin(), tensors.end(), a0), tensors.end());
    }
    return __real_aclDestroyTensor(a0);
}

WRAP_ACLNN(6, aclnnMmGetWorkspaceSize, fakeWorkspace);
WRAP_ACLNN(4, aclnnMm, fakeExecute);
WRAP_ACLNN(8, aclnnSvdGetWorkspaceSize, fakeWorkspace);
WRAP_ACLNN(4, aclnnSvd, fakeExecute);
WRAP_ACLNN(5, aclnnCastGetWorkspaceSize, fakeWorkspace);
WRAP_ACLNN(4, aclnnCast, fakeExecute);

namespace {
int initializeOutputs(aclOpExecutor* opaque) {
    auto* executor = reinterpret_cast<FakeExecutor*>(opaque);
    if (!executor) {
        return injectedError;
    }
    for (const auto& output : executor->outputs) {
        if (output.data && output.bytes) {
            const auto status = __real_aclrtMemset(
                    output.data, output.bytes, 0, output.bytes);
            if (status != ACL_SUCCESS) {
                return status;
            }
        }
    }
    return ACL_SUCCESS;
}
} // namespace

WRAP_ACLNN(5, aclnnMulGetWorkspaceSize, fakeWorkspace);
WRAP_ACLNN(4, aclnnMul, fakeExecute);
WRAP_ACLNN(7, aclnnReduceSumGetWorkspaceSize, fakeWorkspace);
WRAP_ACLNN(4, aclnnReduceSum, fakeExecute);

extern "C" decltype(aclCreateIntArray) __real_aclCreateIntArray;
extern "C" decltype(aclDestroyIntArray) __real_aclDestroyIntArray;
using IntArraySignature = Signature<decltype(&aclCreateIntArray)>;
extern "C" IntArraySignature::Result __wrap_aclCreateIntArray(
        IntArraySignature::Arg<0> values,
        IntArraySignature::Arg<1> count) {
    if (failCall(AclFault::Tensor, "aclCreateIntArray")) {
        return nullptr;
    }
    faiss::npu::test::HostAllocationPause pause;
    auto* result = __real_aclCreateIntArray(values, count);
    if (activeFault && result) {
        try {
            activeFault->arrays.push_back(result);
        } catch (...) {
            __real_aclDestroyIntArray(result);
            throw;
        }
    }
    return result;
}
using DestroyArraySignature = Signature<decltype(&aclDestroyIntArray)>;
extern "C" DestroyArraySignature::Result __wrap_aclDestroyIntArray(
        DestroyArraySignature::Arg<0> value) {
    if (consumeSweptHandle(value)) {
        return ACL_SUCCESS;
    }
    if (activeFault) {
        auto& arrays = activeFault->arrays;
        arrays.erase(
                std::remove(arrays.begin(), arrays.end(), value), arrays.end());
    }
    return __real_aclDestroyIntArray(value);
}

namespace faiss {
namespace npu {
namespace test {
HostAllocationPause::HostAllocationPause() {
    ++hostAllocationPauses;
}

HostAllocationPause::~HostAllocationPause() {
    --hostAllocationPauses;
}

struct AclFaultScope::State : FaultContext {
    FaultContext* previous = nullptr;
    bool finished = false;
};

AclFaultScope::AclFaultScope(
        AclFault kind,
        size_t ordinal,
        size_t workspaceBytes)
        : state_(std::make_unique<State>()) {
    state_->kind = kind;
    state_->ordinal = ordinal;
    state_->workspaceBytes = workspaceBytes;
    state_->previous = activeFault;
    // Bound sweptHandles: a top-level scope starts a fresh round, so leftover
    // records are stale and must not suppress a destroy of a reissued handle.
    if (state_->previous == nullptr) {
        sweptHandles.clear();
    }
    activeFault = state_.get();
}

AclFaultScope::~AclFaultScope() {
    finish();
}

AclFaultResult AclFaultScope::finish() {
    if (!state_->finished) {
        activeFault = state_->previous;
        state_->result.tensorsLeft =
                state_->tensors.size() + state_->arrays.size();
        for (auto stream : state_->streams) {
            __real_aclrtSynchronizeStream(stream);
        }
        for (auto* tensor : state_->tensors) {
            __real_aclDestroyTensor(tensor);
            rememberSweptHandle(tensor);
        }
        for (auto* array : state_->arrays) {
            __real_aclDestroyIntArray(array);
            rememberSweptHandle(array);
        }
        state_->tensors.clear();
        state_->arrays.clear();
        state_->finished = true;
    }
    return state_->result;
}

namespace {
using aclnnFaissDistFlatExtremaFp32GetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* query,
        const aclTensor* codes,
        const aclTensor* codesDouble,
        const int64_t metricType,
        aclTensor* distResult,
        aclTensor* minResult,
        aclTensor* flag,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);
using OperatorExecuteFunc = aclnnStatus (*)(
        void* workspace,
        uint64_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream);

// Add-only L1 coarse assignment. Unlike the generic L1 distance + TopK
// pipeline, this operator keeps the argmin in AIC/AIV and emits one label per
// query, so it never materializes the batch x nlist distance matrix.
using aclnnFaissAssignIvfpqCoarseGetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* query,
        const aclTensor* centroids,
        const aclTensor* centroidsSqr,
        const int64_t metricType,
        aclTensor* labels,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);

using aclnnFaissEncodeIvfpqResidualGetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* query,
        const aclTensor* centroids,
        const aclTensor* assignments,
        const aclTensor* codebook,
        aclTensor* codes,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);

// L1 topk: aclnnFaissTopkFlatFp32Cpu
using aclnnFaissTopkFlatFp32CpuGetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* indists,
        const aclTensor* vmdists,
        const aclTensor* size,
        const aclTensor* opflag,
        const aclTensor* attr,
        const int64_t topk,
        aclTensor* outdists,
        aclTensor* outlabels,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);

// L2 subspace distance: aclnnFaissDistIvfpqSubspace
using aclnnFaissDistIvfpqSubspaceGetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* query,
        const aclTensor* codeBook,
        const int64_t metricType,
        aclTensor* distance,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);

// L3 PQ search distance: aclnnFaissDistIvfpqIp
using aclnnFaissDistIvfpqIpGetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* queryPQ,
        const aclTensor* codeBase,
        const aclTensor* codeOffset,
        const aclTensor* codeSize,
        const aclTensor* coarseBias,
        const aclTensor* topk,
        const aclTensor* labelBase,
        const aclTensor* labelOffset,
        aclTensor* topkIndex,
        aclTensor* topkValue,
        aclTensor* topkLabelFinal,
        aclTensor* topkValueFinal,
        aclTensor* flag,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);

// L3 PQ search distance (L2 metric): aclnnFaissDistIvfpqL2.
// Same outputs as the IP variant, shifted down one slot because the L2
// operator takes no coarseBias tensor.
using aclnnFaissDistIvfpqL2GetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* queryPQ,
        const aclTensor* codeBase,
        const aclTensor* codeOffset,
        const aclTensor* codeSize,
        const aclTensor* topk,
        const aclTensor* labelBase,
        const aclTensor* labelOffset,
        aclTensor* topkIndex,
        aclTensor* topkValue,
        aclTensor* topkLabelFinal,
        aclTensor* topkValueFinal,
        aclTensor* flag,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);

// L3 topk merge: aclnnFaissTopkIvfpqL3Cpu
using aclnnFaissTopkIvfpqL3CpuGetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* topkLabels,
        const aclTensor* topkDists,
        const aclTensor* opflag,
        const aclTensor* attr,
        aclTensor* outdists,
        aclTensor* outlabels,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);

template <class Tag, class Function>
struct OperatorThunk;
template <class Tag, class R, class... Args>
struct OperatorThunk<Tag, R (*)(Args...)> {
    using Function = R (*)(Args...);
    inline static Function original = nullptr;
    static R call(Args... args) {
        if (activeFault) {
            if constexpr (Tag::workspace) {
                return static_cast<R>(fakeWorkspace(Tag::name, args...));
            } else {
                return static_cast<R>(fakeExecute(Tag::name, args...));
            }
        }
        return original(args...);
    }
    static void* bind(void* address) {
        if (address == nullptr) {
            // The operator package does not export this symbol. Report it as
            // unresolved so the production loader raises its "op symbol is not
            // available" error. Returning a thunk here would satisfy every
            // null check and silently substitute zero-filled outputs, letting
            // tests assert on fabricated results.
            return nullptr;
        }
        original = reinterpret_cast<Function>(address);
        return reinterpret_cast<void*>(&call);
    }
};
// Each operator exposes a workspace query followed by its execution entry.
#define OP_PAIR(X, symbol, executeSignature)                             \
    X(symbol##GetWorkspaceSize, symbol##GetWorkspaceSizeFuncType, true); \
    X(symbol, executeSignature, false)
#define OP_TABLE(X)                                                           \
    OP_PAIR(X, aclnnFaissDistFlatExtremaFp32, OperatorExecuteFunc);           \
    OP_PAIR(X, aclnnFaissAssignIvfpqCoarse, OperatorExecuteFunc);             \
    OP_PAIR(X, aclnnFaissEncodeIvfpqResidual, OperatorExecuteFunc);           \
    OP_PAIR(X, aclnnFaissTopkFlatFp32Cpu, OperatorExecuteFunc);               \
    OP_PAIR(X, aclnnFaissDistIvfpqSubspace, OperatorExecuteFunc);             \
    OP_PAIR(X, aclnnFaissDistIvfpqIp, OperatorExecuteFunc);                   \
    OP_PAIR(X, aclnnFaissDistIvfpqL2, OperatorExecuteFunc);                   \
    OP_PAIR(X, aclnnFaissTopkIvfpqL3Cpu, OperatorExecuteFunc);                \
    OP_PAIR(X, aclnnFaissDistFlatIp, aclnnFaissDistFlatIpFuncType);           \
    OP_PAIR(X, aclnnFaissDistFlatL2, aclnnFaissDistFlatL2FuncType);           \
    OP_PAIR(X, aclnnFaissTopkFlatCpu, aclnnFaissTopkFlatCpuFuncType);         \
    OP_PAIR(X, aclnnFaissDistFlatInt8L2, aclnnFaissDistFlatInt8L2FuncType);   \
    OP_PAIR(X, aclnnFaissDistFlatInt8Cos, aclnnFaissDistFlatInt8CosFuncType); \
    OP_PAIR(X, aclnnDistanceFlatIP, aclnnDistanceFlatIPFuncType)
#define DEFINE_TAG(symbol, signature, isWorkspace)     \
    struct Tag_##symbol {                              \
        static constexpr const char* name = #symbol;   \
        static constexpr bool workspace = isWorkspace; \
    }
OP_TABLE(DEFINE_TAG);
#undef DEFINE_TAG
} // namespace
} // namespace test
} // namespace npu
} // namespace faiss
// The lookup uses the same Itanium ABI as the allocation symbols above. The
// build enables this file only for 64-bit Linux GNU-compatible static links.
extern "C" void* realOpLookup(const char*) asm(
        "__real__ZN5faiss3npu16getOpApiFuncAddrEPKc");
extern "C" void* wrappedOpLookup(const char*) asm(
        "__wrap__ZN5faiss3npu16getOpApiFuncAddrEPKc");
extern "C" void* wrappedOpLookup(const char* name) {
    using namespace faiss::npu;
    using namespace faiss::npu::test;
    void* original = realOpLookup(name);
#define WRAP_OP(symbol, signature, isWorkspace)                        \
    if (std::strcmp(name, #symbol) == 0) {                             \
        return OperatorThunk<Tag_##symbol, signature>::bind(original); \
    }
    OP_TABLE(WRAP_OP);
#undef WRAP_OP
#undef OP_TABLE
#undef OP_PAIR
    return original;
}
