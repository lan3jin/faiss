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

#include <faiss/npu/utils/DeviceTensor.h>
#include <faiss/npu/utils/Operator.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace faiss {
namespace npu {

/**
 * Key used to select a specific operator variant (e.g., by dimension/block
 * size).
 */
class OpsMngKey {
   public:
    explicit OpsMngKey(std::vector<int> keys) : keys_(std::move(keys)) {}

    bool operator<(const OpsMngKey& other) const {
        const size_t n = std::min(keys_.size(), other.keys_.size());
        for (size_t i = 0; i < n; ++i) {
            if (keys_[i] < other.keys_[i]) {
                return true;
            } else if (keys_[i] > other.keys_[i]) {
                return false;
            }
        }
        // If all common prefix equal, treat as not less.
        return false;
    }

   private:
    std::vector<int> keys_;
};

/**
 * Unified operator registry + execution.
 *
 * - `resetOp()` registers (and optionally initializes) an `Operator`
 * - `runOp()` creates `aclDataBuffer` from `DeviceTensorBase` and dispatches to
 * the operator
 */
class OpsManager {
   public:
    OpsManager() = default;
    ~OpsManager() = default;

    OpsManager(const OpsManager&) = delete;
    OpsManager& operator=(const OpsManager&) = delete;

    /// Lazily allocate storage for operator groups [0, numGroups).
    void initialize(size_t numGroups);

    void uninitialize();

    /// Access the map for a group.
    std::map<OpsMngKey, std::unique_ptr<Operator>>& getOps(int group);

    void resetOp(
            const std::string& opTypeName,
            int group,
            const OpsMngKey& opsKey,
            const std::vector<std::pair<aclDataType, std::vector<int64_t>>>&
                    input,
            const std::vector<std::pair<aclDataType, std::vector<int64_t>>>&
                    output,
            bool initNow = true);

    void runOp(
            int group,
            const OpsMngKey& opsKey,
            const std::vector<const DeviceTensorBase*>& input,
            const std::vector<const DeviceTensorBase*>& output,
            aclrtStream stream);

   private:
    std::mutex mtx_;
    std::vector<std::map<OpsMngKey, std::unique_ptr<Operator>>> ops_;
};

} // namespace npu
} // namespace faiss
