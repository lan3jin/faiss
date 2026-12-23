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

#include <faiss/npu/NpuResources.h>

#include <acl/acl.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/npu/utils/NpuLog.h>
#include <faiss/npu/utils/NpuLogCfg.h>
#include <cstdio>
#include <exception>
#include <mutex>
#include <unordered_map>

namespace faiss {
namespace npu {

std::string allocTypeToString(AllocType t) {
    switch (t) {
        case AllocType::Other:
            return "Other";
        case AllocType::FlatData:
            return "FlatData";
        case AllocType::IVFLists:
            return "IVFLists";
        case AllocType::Quantizer:
            return "Quantizer";
        case AllocType::QuantizerPrecomputedCodes:
            return "QuantizerPrecomputedCodes";
        case AllocType::TemporaryMemoryBuffer:
            return "TemporaryMemoryBuffer";
        case AllocType::TemporaryMemoryOverflow:
            return "TemporaryMemoryOverflow";
        default:
            return "Unknown";
    }
}

std::string memorySpaceToString(MemorySpace s) {
    switch (s) {
        case MemorySpace::Temporary:
            return "Temporary";
        case MemorySpace::Device:
            return "Device";
        case MemorySpace::Unified:
            return "Unified";
        default:
            return "Unknown";
    }
}

AllocInfo makeDevAlloc(AllocType at, aclrtStream st) {
    return AllocInfo(at, getCurrentDevice(), MemorySpace::Device, st);
}

AllocInfo makeTempAlloc(AllocType at, aclrtStream st) {
    return AllocInfo(at, getCurrentDevice(), MemorySpace::Temporary, st);
}

AllocInfo makeSpaceAlloc(AllocType at, MemorySpace sp, aclrtStream st) {
    return AllocInfo(at, getCurrentDevice(), sp, st);
}

// NpuMemoryReservation
NpuMemoryReservation::NpuMemoryReservation() = default;

NpuMemoryReservation::NpuMemoryReservation(
        NpuResources* r,
        int dev,
        aclrtStream str,
        void* p,
        size_t sz)
        : res(r), device(dev), stream(str), data(p), size(sz) {}

NpuMemoryReservation::NpuMemoryReservation(NpuMemoryReservation&& m) noexcept
        : res(m.res),
          device(m.device),
          stream(m.stream),
          data(m.data),
          size(m.size) {
    m.res = nullptr;
    m.data = nullptr;
    m.size = 0;
}

NpuMemoryReservation::~NpuMemoryReservation() {
    // Destructors must not throw. If a release error occurs (e.g., incorrect
    // temp memory free order), terminate loudly rather than propagating.
    try {
        release();
    } catch (const std::exception& e) {
        std::fprintf(
                stderr,
                "[ERROR] FATAL: "
                "NpuMemoryReservation destructor failed to release memory: "
                "%s",
                e.what());
        std::fflush(stderr);
        std::terminate();
    } catch (...) {
        std::fprintf(
                stderr,
                "[ERROR] FATAL: "
                "NpuMemoryReservation destructor failed to release memory "
                "(unknown exception)");
        std::fflush(stderr);
        std::terminate();
    }
}

NpuMemoryReservation& NpuMemoryReservation::operator=(
        NpuMemoryReservation&& m) {
    if (this != &m) {
        release();
        res = m.res;
        device = m.device;
        stream = m.stream;
        data = m.data;
        size = m.size;

        m.res = nullptr;
        m.data = nullptr;
        m.size = 0;
    }
    return *this;
}

void NpuMemoryReservation::release() {
    if (res && data) {
        res->deallocMemory(device, data);
    }
    res = nullptr;
    data = nullptr;
    size = 0;
}

// ACL initialization management
namespace {
// Reference counting for ACL initialization
std::mutex aclInitMutex;
int aclInitRefCount = 0;
bool aclInitialized = false;
bool aclInitOwned = false; // true if this process called aclInit successfully
} // namespace

void ensureAclInitialized() {
    std::lock_guard<std::mutex> lock(aclInitMutex);
    if (!aclInitialized) {
        aclError ret = aclInit(nullptr);
        if (ret == ACL_SUCCESS) {
            aclInitOwned = true;
        } else if (ret == ACL_ERROR_REPEAT_INITIALIZE) {
            aclInitOwned = false;
        } else {
            FAISS_ASSERT_FMT(
                    ret == ACL_SUCCESS,
                    "Failed to initialize ACL: error %d",
                    (int)ret);
        }
        aclInitialized = true;
    }
    ++aclInitRefCount;
}

void releaseAclReference() {
    std::lock_guard<std::mutex> lock(aclInitMutex);
    FAISS_ASSERT_MSG(
            aclInitRefCount > 0,
            "releaseAclReference called more times than ensureAclInitialized");
    --aclInitRefCount;
    if (aclInitRefCount == 0 && aclInitialized && aclInitOwned) {
        aclError ret = aclFinalize();
        FAISS_ASSERT_FMT(
                ret == ACL_SUCCESS,
                "Failed to finalize ACL: error %d",
                (int)ret);
        aclInitialized = false;
        aclInitOwned = false;
    }
}

// NpuResources base class implementation
NpuResources::NpuResources() {
    // Automatically ensure ACL is initialized when any NpuResources instance
    // is created. This ensures that custom implementations don't need to
    // manually call aclInit().
    ensureAclInitialized();
}

// NpuResources default helpers
NpuResources::~NpuResources() {
    // Release ACL reference count when NpuResources instance is destroyed
    releaseAclReference();
}

aclrtStream NpuResources::getDefaultStreamCurrentDevice() {
    return getDefaultStream(getCurrentDevice());
}

size_t NpuResources::getTempMemoryAvailableCurrentDevice() const {
    return getTempMemoryAvailable(getCurrentDevice());
}

NpuMemoryReservation NpuResources::allocMemoryHandle(const AllocRequest& req) {
    int dev = req.device;
    void* p = allocMemory(req);
    return NpuMemoryReservation(this, dev, req.stream, p, req.size);
}

void NpuResources::syncDefaultStream(int device) {
    aclrtStream s = getDefaultStream(device);
    ACL_VERIFY(aclrtSynchronizeStream(s));
}

void NpuResources::syncDefaultStreamCurrentDevice() {
    syncDefaultStream(getCurrentDevice());
}

std::vector<aclrtStream> NpuResources::getAlternateStreamsCurrentDevice() {
    return getAlternateStreams(getCurrentDevice());
}

aclrtStream NpuResources::getAsyncCopyStreamCurrentDevice() {
    return getAsyncCopyStream(getCurrentDevice());
}

// Provider wrappers
NpuResourcesProvider::~NpuResourcesProvider() = default;

NpuResourcesProviderFromInstance::NpuResourcesProviderFromInstance(
        std::shared_ptr<NpuResources> p)
        : res_(std::move(p)) {}

NpuResourcesProviderFromInstance::~NpuResourcesProviderFromInstance() = default;

std::shared_ptr<NpuResources> NpuResourcesProviderFromInstance::getResources() {
    return res_;
}

} // namespace npu
} // namespace faiss
