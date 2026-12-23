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

#include <algorithm>
#include <cstdint>
#include <string>

namespace faiss {
namespace npu {

/// Basic device properties queried via ACL.
struct NpuDeviceProperties {
    int deviceId = -1;
    size_t totalMemory = 0;
    size_t freeMemory = 0;
    std::string name;
};

/// Returns the most recent ACL error message, or a fallback when unavailable.
const char* aclErrorDetails();

/// Validates that `device` is a nonnegative id within the range of visible
/// NPU devices. Throws a FAISS exception with actionable details instead of
/// letting an invalid id reach aclrtSetDevice and abort the process.
void validateNpuDevice(int device, const char* context);

/// Returns the current device id for the calling thread.
int getCurrentDevice();

/// Sets the current device id for the calling thread.
void setCurrentDevice(int device);

/// Returns the number of available NPU devices.
int getNumDevices();

/// Synchronizes all devices (equivalent to calling aclrtSynchronizeDevice per
/// device).
void synchronizeAllDevices();

/// Return the vector core count reported by the selected device.
int getVectorCoreCount(int device);

/// Returns properties for a device (cached).
const NpuDeviceProperties& getDeviceProperties(int device);

/// Returns properties for the current device.
const NpuDeviceProperties& getCurrentDeviceProperties();

/// Returns free device memory for a given device.
size_t getFreeMemory(int device);

/// Returns free device memory for the current device.
size_t getFreeMemoryCurrentDevice();

/// Get operator API function address by name. Searches for the function in
/// the deployed libfaiss_npu_opapi.so: candidate directories come from
/// ASCEND_CUSTOM_OPP_PATH and ASCEND_OPP_PATH (including load_priority in
/// vendors/config.ini); if none matches, the plain library name is tried
/// (loader search path). Returns nullptr when the library or the symbol is
/// not found.
void* getOpApiFuncAddr(const char* apiName);

/// Describes where the custom opapi library (libfaiss_npu_opapi.so) was
/// searched for and whether it could be loaded. Intended for error messages
/// when required operators are missing.
std::string describeCustOpApiLoad();

/// Typed wrapper around `getOpApiFuncAddr` to keep call sites consistent.
template <typename FuncT>
FuncT getOpApiFunc(const char* apiName) {
    return reinterpret_cast<FuncT>(getOpApiFuncAddr(apiName));
}

/// Returns the dlopen handler of the custom opapi library
/// (libfaiss_npu_opapi.so), which also exports the BinaryFlat TopK
/// aclrtlaunch_* stubs linked into it. Returns nullptr when the library is
/// not deployed. The handler is cached on success.
void* getTopkBinaryFlatKernelsLibHandler();

constexpr size_t kAclMemcpyChunkBytes = 0x80000000ULL - 1;
constexpr aclError kAclChunkedInvalidArg = static_cast<aclError>(500001);

inline aclError aclrtMemcpyChunked(
        void* dst,
        size_t dstCapacity,
        const void* src,
        size_t count,
        aclrtMemcpyKind kind) {
    if (count == 0) {
        return ACL_SUCCESS;
    }
    if (count > dstCapacity) {
        return kAclChunkedInvalidArg;
    }

    auto* dstBytes = static_cast<uint8_t*>(dst);
    const auto* srcBytes = static_cast<const uint8_t*>(src);
    size_t offset = 0;
    while (offset < count) {
        const size_t chunk = std::min(count - offset, kAclMemcpyChunkBytes);
        aclError ret = aclrtMemcpy(
                dstBytes + offset,
                dstCapacity - offset,
                srcBytes + offset,
                chunk,
                kind);
        if (ret != ACL_SUCCESS) {
            return ret;
        }
        offset += chunk;
    }

    return ACL_SUCCESS;
}

inline aclError aclrtMemsetChunked(
        void* dst,
        size_t dstCapacity,
        uint8_t value,
        size_t count) {
    if (count == 0) {
        return ACL_SUCCESS;
    }
    if (count > dstCapacity) {
        return kAclChunkedInvalidArg;
    }

    auto* dstBytes = static_cast<uint8_t*>(dst);
    size_t offset = 0;
    while (offset < count) {
        const size_t chunk = std::min(count - offset, kAclMemcpyChunkBytes);
        aclError ret = aclrtMemset(
                dstBytes + offset, dstCapacity - offset, value, chunk);
        if (ret != ACL_SUCCESS) {
            return ret;
        }
        offset += chunk;
    }

    return ACL_SUCCESS;
}

/// RAII device guard: switches to `device` and restores the previous device on
/// destruction.
class DeviceScope {
   public:
    explicit DeviceScope(int device);
    ~DeviceScope();

   private:
    int prevDevice_;
};

/// RAII wrapper for an ACL event.
class AclEvent {
   public:
    /// Creates an event and records it on `stream`.
    explicit AclEvent(aclrtStream stream, bool timer = false);
    AclEvent(const AclEvent&) = delete;
    AclEvent& operator=(const AclEvent&) = delete;
    AclEvent(AclEvent&& other) noexcept;
    AclEvent& operator=(AclEvent&& other) noexcept;
    ~AclEvent();

    aclrtEvent get() {
        return event_;
    }

    /// Makes `stream` wait on this event.
    void streamWaitOnEvent(aclrtStream stream);

    /// Blocks the CPU until the event completes.
    void cpuWaitOnEvent();

   private:
    aclrtEvent event_;
};

/// ACL return-code check macro.
#define ACL_VERIFY(X)                    \
    do {                                 \
        aclError _acl_err = (X);         \
        FAISS_ASSERT_FMT(                \
                _acl_err == ACL_SUCCESS, \
                "ACL error %d at %s:%d", \
                (int)_acl_err,           \
                __FILE__,                \
                __LINE__);               \
    } while (0)

} // namespace npu
} // namespace faiss
