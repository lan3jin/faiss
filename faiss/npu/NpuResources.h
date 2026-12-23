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

#include <acl/acl_rt.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/npu/utils/DeviceUtils.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace faiss {
namespace npu {

class NpuResources;

enum AllocType {
    Other = 0,
    FlatData = 1,
    IVFLists = 2,
    Quantizer = 3,
    QuantizerPrecomputedCodes = 4,

    TemporaryMemoryBuffer = 10,
    TemporaryMemoryOverflow = 11,
};

/// Memory regions accessible to the NPU
enum MemorySpace {
    Temporary = 0, // for transient allocations
    Device = 1,    // device memory (aclrtMalloc)
    Unified = 2,   // unified (if supported)
};

/// Convert an AllocType to string
std::string allocTypeToString(AllocType t);

/// Convert a MemorySpace to string
std::string memorySpaceToString(MemorySpace s);

/// Information on what/where an allocation is
struct AllocInfo {
    AllocInfo() {}
    AllocInfo(AllocType at, int dev, MemorySpace sp, aclrtStream st)
            : type(at), device(dev), space(sp), stream(st) {}

    /// The internal category of the allocation
    AllocType type = AllocType::Other;
    /// The device on which the allocation is happening
    int device = 0;
    /// The memory space of the allocation
    MemorySpace space = MemorySpace::Device;
    /// The stream on which new work on the memory will be ordered
    aclrtStream stream = nullptr;
};

/// Create an AllocInfo for the current device with MemorySpace::Device
AllocInfo makeDevAlloc(AllocType at, aclrtStream st);
/// Create an AllocInfo for the current device with MemorySpace::Temporary
AllocInfo makeTempAlloc(AllocType at, aclrtStream st);
/// Create an AllocInfo for the current device
AllocInfo makeSpaceAlloc(AllocType at, MemorySpace sp, aclrtStream st);

/// Information on allocation + size
struct AllocRequest : public AllocInfo {
    AllocRequest() {}
    AllocRequest(const AllocInfo& info, size_t sz)
            : AllocInfo(info), size(sz) {}
    AllocRequest(
            AllocType at,
            int dev,
            MemorySpace sp,
            aclrtStream st,
            size_t sz)
            : AllocInfo(at, dev, sp, st), size(sz) {}

    /// size in bytes
    size_t size = 0;
};

/// RAII for temporary memory
struct NpuMemoryReservation {
    NpuMemoryReservation();
    NpuMemoryReservation(
            NpuResources* r,
            int dev,
            aclrtStream str,
            void* p,
            size_t sz);
    NpuMemoryReservation(NpuMemoryReservation&& m) noexcept;
    ~NpuMemoryReservation();

    NpuMemoryReservation& operator=(NpuMemoryReservation&& m);

    inline void* get() {
        return data;
    }

    inline void* get() const {
        return data;
    }

    void release();

    NpuResources* res = nullptr;
    int device = -1;
    aclrtStream stream = nullptr;
    void* data = nullptr;
    size_t size = 0;
};

/// Base class of NPU-side resource provider
class NpuResources {
   public:
    /// Constructor automatically ensures ACL is initialized.
    /// Custom implementations don't need to manually call aclInit().
    NpuResources();

    virtual ~NpuResources();

    /// Pre-allocate resources for a device (lazy if not called)
    virtual void initializeForDevice(int device) = 0;

    /// Returns the stream that we order all computation on for the given device
    virtual aclrtStream getDefaultStream(int device) = 0;

    /// Override the default stream for ordering; does not own the stream
    virtual void setDefaultStream(int device, aclrtStream stream) = 0;

    /// Returns alternate streams for the given device
    virtual std::vector<aclrtStream> getAlternateStreams(int device) = 0;

    /// Memory management
    virtual void* allocMemory(const AllocRequest& req) = 0;
    virtual void deallocMemory(int device, void* in) = 0;
    virtual size_t getTempMemoryAvailable(int device) const = 0;

    /// Returns the available CPU pinned memory buffer
    virtual std::pair<void*, size_t> getPinnedMemory() = 0;

    /// Stream for async CPU <-> NPU copies
    virtual aclrtStream getAsyncCopyStream(int device) = 0;

    /// Convenience wrappers for current device
    aclrtStream getDefaultStreamCurrentDevice();
    size_t getTempMemoryAvailableCurrentDevice() const;
    NpuMemoryReservation allocMemoryHandle(const AllocRequest& req);
    void syncDefaultStream(int device);
    void syncDefaultStreamCurrentDevice();
    std::vector<aclrtStream> getAlternateStreamsCurrentDevice();
    aclrtStream getAsyncCopyStreamCurrentDevice();
};

/// Interface to provide shared resources (to avoid exposing shared_ptr to
/// Python)
class NpuResourcesProvider {
   public:
    virtual ~NpuResourcesProvider();
    virtual std::shared_ptr<NpuResources> getResources() = 0;
};

/// Simple wrapper to provide a NpuResources instance
class NpuResourcesProviderFromInstance : public NpuResourcesProvider {
   public:
    explicit NpuResourcesProviderFromInstance(std::shared_ptr<NpuResources> p);
    ~NpuResourcesProviderFromInstance() override;
    std::shared_ptr<NpuResources> getResources() override;

   private:
    std::shared_ptr<NpuResources> res_;
};

void ensureAclInitialized();

/// Releases ACL reference count. This is called automatically by the
/// NpuResources base class destructor. Custom implementations typically
/// don't need to call this directly.
void releaseAclReference();

} // namespace npu
} // namespace faiss
