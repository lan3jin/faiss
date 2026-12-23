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

#include <faiss/npu/utils/CoarseAssignOp.h>

#include <faiss/npu/utils/DeviceUtils.h>
#include <mutex>

namespace faiss {
namespace npu {
namespace {

CoarseAssignOp loadMissing(CoarseAssignOp op) {
    if (!op.getWorkspaceSize) {
        op.getWorkspaceSize = getOpApiFunc<CoarseAssignOp::Workspace>(
                "aclnnFaissAssignIvfpqCoarseGetWorkspaceSize");
    }
    if (!op.execute) {
        op.execute = getOpApiFunc<CoarseAssignOp::Execute>(
                "aclnnFaissAssignIvfpqCoarse");
    }
    return op;
}

const CoarseAssignOp startupOp = loadMissing({});

} // namespace

CoarseAssignOp getCoarseAssignOp(bool retryMissing) {
    if (startupOp.getWorkspaceSize && startupOp.execute) {
        return startupOp;
    }

    // A training retry can publish the missing entries to concurrent add calls.
    static std::mutex mutex;
    static CoarseAssignOp op = startupOp;
    std::lock_guard<std::mutex> guard(mutex);
    if (retryMissing) {
        op = loadMissing(op);
    }
    FAISS_THROW_IF_NOT_MSG(
            op.getWorkspaceSize,
            "aclnnFaissAssignIvfpqCoarseGetWorkspaceSize not loaded; "
            "rebuild and install the custom NPU operators");
    FAISS_THROW_IF_NOT_MSG(
            op.execute,
            "aclnnFaissAssignIvfpqCoarse not loaded; rebuild and install "
            "the custom NPU operators");
    return op;
}

} // namespace npu
} // namespace faiss
