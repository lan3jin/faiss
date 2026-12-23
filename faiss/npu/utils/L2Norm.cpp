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
#include <faiss/npu/utils/L2Norm.h>

namespace faiss {
namespace npu {

L2NormCalculator::L2NormCalculator(NpuResources* resources, int deviceId)
        : resources_(resources),
          deviceId_(deviceId >= 0 ? deviceId : getCurrentDevice()) {
    FAISS_THROW_IF_NOT_MSG(
            resources_, "L2NormCalculator: resources cannot be null");
    FAISS_THROW_IF_NOT_MSG(
            deviceId_ >= 0, "L2NormCalculator: deviceId must be valid");
}

L2NormCalculator::~L2NormCalculator() = default;

} // namespace npu
} // namespace faiss
