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
#include <aclnn/aclnn_base.h>
#include <cstdint>

namespace faiss {
namespace npu {

/// Fused top-1 centroid assignment used by K-means and IVFPQ add.
struct CoarseAssignOp {
    using Workspace = aclnnStatus (*)(
            const aclTensor*,
            const aclTensor*,
            const aclTensor*,
            int64_t,
            aclTensor*,
            uint64_t*,
            aclOpExecutor**);
    using Execute =
            aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);

    Workspace getWorkspaceSize;
    Execute execute;
};

/// Training retries symbols missing at startup. Add uses the loaded entries.
CoarseAssignOp getCoarseAssignOp(bool retryMissing = false);

} // namespace npu
} // namespace faiss
