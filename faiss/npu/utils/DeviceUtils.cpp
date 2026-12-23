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

#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/NpuSocInfo.h>

#include <acl/acl.h>
#include <acl/acl_rt.h>

#include <dlfcn.h>
#include <unistd.h>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace faiss {
namespace npu {

const char* aclErrorDetails() {
    const char* detail = aclGetRecentErrMsg();
    return detail != nullptr ? detail : "unavailable";
}

void validateNpuDevice(int device, const char* context) {
    FAISS_THROW_IF_NOT_FMT(
            device >= 0,
            "%s: device=%d; expected a nonnegative visible NPU device ID",
            context,
            device);
    uint32_t count = 0;
    const aclError status = aclrtGetDeviceCount(&count);
    FAISS_THROW_IF_NOT_FMT(
            status == ACL_SUCCESS,
            "%s: device=%d: aclrtGetDeviceCount failed with ACL error %d; details: %s",
            context,
            device,
            static_cast<int>(status),
            aclErrorDetails());
    FAISS_THROW_IF_NOT_FMT(
            count > 0,
            "%s: device=%d: no NPU devices are visible; check driver and container device access",
            context,
            device);
    FAISS_THROW_IF_NOT_FMT(
            static_cast<uint32_t>(device) < count,
            "%s: device=%d; expected device in [0, %u] (visible device count=%u)",
            context,
            device,
            count - 1,
            count);
}

// Query the selected device instead of caching one process-wide core count;
// different devices in the same process may expose different AIV counts.
int getVectorCoreCount(int device) {
    int64_t vectorCoreNum = 0;
    ACL_VERIFY(aclrtGetDeviceInfo(
            device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vectorCoreNum));
    FAISS_THROW_IF_NOT_FMT(
            vectorCoreNum > 0 &&
                    vectorCoreNum <= std::numeric_limits<int>::max(),
            "device %d reported invalid vector core count %ld",
            device,
            static_cast<long>(vectorCoreNum));
    return static_cast<int>(vectorCoreNum);
}

int getCurrentDevice() {
    int dev = -1;
    ACL_VERIFY(aclrtGetDevice(&dev));
    FAISS_ASSERT(dev >= 0);
    return dev;
}

void setCurrentDevice(int device) {
    ACL_VERIFY(aclrtSetDevice(device));
}

int getNumDevices() {
    return NpuSocInfo::getInstance().getDeviceCount();
}

void synchronizeAllDevices() {
    int n = getNumDevices();
    for (int i = 0; i < n; ++i) {
        DeviceScope scope(i);
        ACL_VERIFY(aclrtSynchronizeDevice());
    }
}

const NpuDeviceProperties& getDeviceProperties(int device) {
    static std::mutex mutex;
    static std::unordered_map<int, NpuDeviceProperties> properties;

    std::lock_guard<std::mutex> guard(mutex);

    auto it = properties.find(device);
    if (it == properties.end()) {
        DeviceScope scope(device);

        size_t freeMem = 0;
        size_t totalMem = 0;
        // Query device memory info.
        aclError err = aclrtGetMemInfo(ACL_DDR_MEM, &freeMem, &totalMem);
        if (err != ACL_SUCCESS) {
            // If the query fails, keep default values (0) but still return a
            // struct.
            freeMem = 0;
            totalMem = 0;
        }

        NpuDeviceProperties prop;
        prop.deviceId = device;
        prop.totalMemory = totalMem;
        prop.freeMemory = freeMem;
        prop.name = "Ascend device " + std::to_string(device);

        properties.emplace(device, prop);
        it = properties.find(device);
    }

    return it->second;
}

const NpuDeviceProperties& getCurrentDeviceProperties() {
    return getDeviceProperties(getCurrentDevice());
}

size_t getFreeMemory(int device) {
    DeviceScope scope(device);
    size_t freeMem = 0;
    size_t totalMem = 0;
    aclError err = aclrtGetMemInfo(ACL_DDR_MEM, &freeMem, &totalMem);
    if (err != ACL_SUCCESS) {
        return 0;
    }
    return freeMem;
}

size_t getFreeMemoryCurrentDevice() {
    return getFreeMemory(getCurrentDevice());
}

DeviceScope::DeviceScope(int device) {
    prevDevice_ = -1;
    if (device < 0) {
        return;
    }
    // Avoid aclrtSetDevice when already on `device`. On Ascend, SetDevice is
    // expensive (~100ms+) even as a same-device no-op in some runtime builds,
    // which destroyed multi-shard search latency.
    int curDevice = -1;
    const aclError err = aclrtGetDevice(&curDevice);
    if (err == ACL_SUCCESS && curDevice == device) {
        return;
    }
    if (err == ACL_SUCCESS && curDevice >= 0) {
        prevDevice_ = curDevice;
    }
    setCurrentDevice(device);
}

DeviceScope::~DeviceScope() {
    if (prevDevice_ != -1) {
        // Ignore restore errors, best effort
        aclrtSetDevice(prevDevice_);
    }
}

AclEvent::AclEvent(aclrtStream stream, bool /*timer*/) : event_(nullptr) {
    ACL_VERIFY(aclrtCreateEvent(&event_));
    ACL_VERIFY(aclrtRecordEvent(event_, stream));
}

AclEvent::AclEvent(AclEvent&& other) noexcept : event_(other.event_) {
    other.event_ = nullptr;
}

AclEvent& AclEvent::operator=(AclEvent&& other) noexcept {
    if (this != &other) {
        if (event_) {
            aclrtDestroyEvent(event_);
        }
        event_ = other.event_;
        other.event_ = nullptr;
    }
    return *this;
}

AclEvent::~AclEvent() {
    if (event_) {
        aclrtDestroyEvent(event_);
        event_ = nullptr;
    }
}

void AclEvent::streamWaitOnEvent(aclrtStream stream) {
    ACL_VERIFY(aclrtStreamWaitEvent(stream, event_));
}

void AclEvent::cpuWaitOnEvent() {
    ACL_VERIFY(aclrtSynchronizeEvent(event_));
}

namespace {
// Helper function to get custom operator library paths from
// ASCEND_CUSTOM_OPP_PATH and ASCEND_OPP_PATH
std::vector<std::string> getCustLibPath() {
    std::vector<std::string> paths;
    auto addFromEnv = [&](const char* envName) {
        const char* raw = std::getenv(envName);
        if (!raw) {
            return;
        }
        const bool isOppPath = std::strcmp(envName, "ASCEND_OPP_PATH") == 0;
        std::string value(raw);
        size_t start = 0;
        while (start < value.size()) {
            size_t sep = value.find(':', start);
            if (sep == std::string::npos) {
                sep = value.size();
            }
            std::string root = value.substr(start, sep - start);
            start = sep + 1;
            if (root.empty()) {
                continue;
            }
            // ASCEND_CUSTOM_OPP_PATH points at a vendor root (…/custom_math).
            paths.push_back(root + "/op_api/lib");
            if (isOppPath) {
                std::string vendorPath = root + "/vendors";
                std::string vendorConfigFile = vendorPath + "/config.ini";
                if (access(vendorConfigFile.c_str(), F_OK) != 0) {
                    continue;
                }
                std::ifstream ifs(vendorConfigFile);
                std::string line;
                while (std::getline(ifs, line)) {
                    if (line.find("load_priority") == 0) {
                        break;
                    }
                }
                std::string head = "load_priority=";
                if (line.find(head) == 0) {
                    line.erase(0, head.length());
                    size_t pos = 0;
                    while ((pos = line.find(',')) != std::string::npos) {
                        paths.push_back(
                                vendorPath + "/" + line.substr(0, pos) +
                                "/op_api/lib");
                        line.erase(0, pos + 1);
                    }
                    paths.push_back(vendorPath + "/" + line + "/op_api/lib");
                }
            }
        }
    };
    addFromEnv("ASCEND_CUSTOM_OPP_PATH");
    addFromEnv("ASCEND_OPP_PATH");
    return paths;
}

const char* getCustOpApiLibName() {
    return "libfaiss_npu_opapi.so";
}

// Open the custom opapi library: try every candidate deployment path, then
// fall back to the plain library name (system search). dlopen is refcounted
// by the loader, so repeated calls are cheap and also retry after a failure
// (LD_LIBRARY_PATH / CUSTOM_OPP may be set after the first failed lookup).
void* openCustOpApiLib() {
    for (const auto& path : getCustLibPath()) {
        void* handler =
                dlopen((path + "/" + getCustOpApiLibName()).c_str(), RTLD_LAZY);
        if (handler != nullptr) {
            return handler;
        }
    }
    return dlopen(getCustOpApiLibName(), RTLD_LAZY);
}
} // namespace

// Get the handler of the BinaryFlat TopK kernels library. The kernels are
// linked into the custom opapi library (single shipped .so), so the opapi
// handle also exports the aclrtlaunch_* stubs. The handler is cached; a
// failed lookup is retried on the next call because the custom OPP path may
// only be configured after start-up.
void* getTopkBinaryFlatKernelsLibHandler() {
    static std::mutex mutex;
    static void* handler = nullptr;
    std::lock_guard<std::mutex> guard(mutex);
    if (handler == nullptr) {
        handler = openCustOpApiLib();
    }
    return handler;
}

// Get operator API function address
void* getOpApiFuncAddr(const char* apiName) {
    void* handler = openCustOpApiLib();
    if (handler == nullptr) {
        return nullptr;
    }
    return dlsym(handler, apiName);
}

std::string describeCustOpApiLoad() {
    const char* libName = getCustOpApiLibName();
    const bool loaded = openCustOpApiLib() != nullptr;

    std::string msg = std::string("custom op library ") + libName +
            (loaded ? " is loaded" : " could not be loaded");
    msg += "; searched:";
    const auto paths = getCustLibPath();
    if (paths.empty()) {
        msg += " <ASCEND_CUSTOM_OPP_PATH and ASCEND_OPP_PATH are not set>";
    } else {
        for (const auto& path : paths) {
            msg += " " + path + "/" + libName;
        }
    }
    msg += " (and the loader search path)";
    return msg;
}

} // namespace npu
} // namespace faiss
