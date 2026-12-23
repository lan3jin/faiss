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

#include <faiss/impl/FaissAssert.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/DistanceFlatIP.h>

namespace faiss {
namespace npu {

DistanceFlatIPCalculator::DistanceFlatIPCalculator(
        NpuResources* resources,
        int deviceId)
        : resources_(resources),
          deviceId_(
                  deviceId >= 0 ? deviceId
                                : getCurrentDevice()), // If -1 is passed, get
                                                       // current device
          getWorkspaceSize_(nullptr),
          run_(nullptr) {
    FAISS_THROW_IF_NOT_MSG(resources_, "resources cannot be null");
    FAISS_THROW_IF_NOT_MSG(deviceId_ >= 0, "deviceId must be valid");
    getWorkspaceSize_ =
            getOpApiFunc<aclnnDistanceFlatIPGetWorkspaceSizeFuncType>(
                    "aclnnDistanceFlatIPGetWorkspaceSize");
    run_ = getOpApiFunc<aclnnDistanceFlatIPFuncType>("aclnnDistanceFlatIP");
    FAISS_THROW_IF_NOT_MSG(
            getWorkspaceSize_ && run_,
            "DistanceFlatIP op symbols are not available");
}

DistanceFlatIPCalculator::~DistanceFlatIPCalculator() {
    // No cleanup needed as we don't use executor cache anymore
}
} // namespace npu
} // namespace faiss
