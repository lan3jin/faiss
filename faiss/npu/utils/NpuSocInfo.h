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

#pragma once

#include <acl/acl_rt.h>

#include <string>

namespace faiss {
namespace npu {

class NpuSocInfo {
   public:
    static NpuSocInfo& getInstance();

    /// Returns device count (0 if unavailable).
    int getDeviceCount() const {
        return deviceCount_;
    }

    /// Returns SoC name (empty if unavailable).
    const std::string& getSocName() const {
        return socName_;
    }

    enum class CodeFormat {
        Invalid = 0,
        ZZ,
        ND,
    };

    /// Vector-core count for the current ACL device (aclrtGetDevice).
    /// Falls back to a SoC-name heuristic when the ACL query fails.
    /// Ascend950/DT SKUs have no fixed heuristic and require ACL.
    int getCoreNum() const;

    /// Vector-core count for an explicit device id.
    int getCoreNum(int device) const;

    /// Returns code format (ZZ/ND/Invalid).
    CodeFormat getCodeFormat() const {
        return codeFormat_;
    }

    bool isZZCodeFormat() const {
        return codeFormat_ == CodeFormat::ZZ;
    }

    bool isNDCodeFormat() const {
        return codeFormat_ == CodeFormat::ND;
    }

    /// Returns true if current run mode is host.
    bool isHostMode() const {
        return runMode_ == ACL_HOST;
    }

    /// Returns true if at least one device is present.
    bool hasDevice() const {
        return hasDevice_;
    }

   private:
    NpuSocInfo();
    ~NpuSocInfo() = default;

    void init();

   private:
    int deviceCount_{0};
    std::string socName_;
    /// Name-table fallback only. Never treat this as a specific device's count.
    int coreNumFallback_{0};
    CodeFormat codeFormat_{CodeFormat::Invalid};
    aclrtRunMode runMode_{ACL_HOST};
    bool hasDevice_{false};
};

} // namespace npu
} // namespace faiss
