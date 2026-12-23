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
 * NPU SoC info helper (device count, SoC name, core num, code format, run
 * mode).
 */

#include <faiss/npu/utils/NpuSocInfo.h>

#include <acl/acl.h>
#include <faiss/impl/FaissAssert.h>

#include <limits>

namespace faiss {
namespace npu {

NpuSocInfo& NpuSocInfo::getInstance() {
    static NpuSocInfo inst;
    return inst;
}

NpuSocInfo::NpuSocInfo() {
    init();
}

void NpuSocInfo::init() {
    // Device count
    uint32_t count = 0;
    aclError retCount = aclrtGetDeviceCount(&count);
    if (retCount == ACL_SUCCESS) {
        deviceCount_ = (int)count;
        hasDevice_ = (deviceCount_ > 0);
    } else {
        deviceCount_ = 0;
        hasDevice_ = false;
    }

    // SoC name
    const char* name = aclrtGetSocName();
    if (name) {
        socName_ = name;
    } else {
        socName_.clear();
    }

    // Name heuristics seed a fallback only. Live AIV counts come from
    // getCoreNum(device) / getCoreNum() via ACL, because Ascend950/DT SKUs
    // vary and different devices in one process can report different counts.
    coreNumFallback_ = 0;
    codeFormat_ = CodeFormat::Invalid;
    if (!socName_.empty()) {
        if (socName_.find("Ascend310P") == 0) {
            coreNumFallback_ = 8;
            codeFormat_ = CodeFormat::ZZ;
        } else if (
                socName_.find("Ascend910B4") == 0 ||
                socName_.find("Ascend910B3") == 0) {
            coreNumFallback_ = 40;
            codeFormat_ = CodeFormat::ND;
        } else if (
                socName_.find("Ascend910B2") == 0 ||
                socName_.find("Ascend910B1") == 0) {
            coreNumFallback_ = 48;
            codeFormat_ = CodeFormat::ND;
        } else if (
                socName_.find("Ascend910_9392") == 0 ||
                socName_.find("Ascend910_9382") == 0) {
            coreNumFallback_ = 48;
            codeFormat_ = CodeFormat::ND;
        } else if (
                socName_.find("Ascend910_9372") == 0 ||
                socName_.find("Ascend910_9362") == 0) {
            coreNumFallback_ = 40;
            codeFormat_ = CodeFormat::ND;
        } else if (socName_.find("Ascend950") == 0) {
            coreNumFallback_ = 56;
            codeFormat_ = CodeFormat::ND;
        }
    }

    // Run mode
    aclError retMode = aclrtGetRunMode(&runMode_);
    if (retMode != ACL_SUCCESS) {
        runMode_ = ACL_HOST;
    }
}

int NpuSocInfo::getCoreNum(int device) const {
    if (device >= 0) {
        int64_t vectorCoreNum = 0;
        if (aclrtGetDeviceInfo(
                    static_cast<uint32_t>(device),
                    ACL_DEV_ATTR_VECTOR_CORE_NUM,
                    &vectorCoreNum) == ACL_SUCCESS &&
            vectorCoreNum > 0 &&
            vectorCoreNum <=
                    static_cast<int64_t>(std::numeric_limits<int>::max())) {
            return static_cast<int>(vectorCoreNum);
        }
    }
    return coreNumFallback_;
}

int NpuSocInfo::getCoreNum() const {
    int device = 0;
    if (aclrtGetDevice(&device) != ACL_SUCCESS) {
        return coreNumFallback_;
    }
    return getCoreNum(device);
}

} // namespace npu
} // namespace faiss
