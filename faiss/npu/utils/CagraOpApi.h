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

#include <acl/acl.h>
#include <aclnn/aclnn_base.h>

#include <cstdint>

namespace faiss {
namespace npu {

using CagraOpExec =
        aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);

using FaissCagraNndInitWorkspace = aclnnStatus (*)(
        const aclTensor*,
        int64_t,
        aclTensor*,
        aclTensor*,
        uint64_t*,
        aclOpExecutor**);
using FaissCagraNndSampleReverseWorkspace = aclnnStatus (*)(
        const aclTensor*,
        aclTensor*,
        aclTensor*,
        aclTensor*,
        aclTensor*,
        aclTensor*,
        uint64_t*,
        aclOpExecutor**);
using FaissCagraNndLocalJoinWorkspace = aclnnStatus (*)(
        const aclTensor*,
        const aclTensor*,
        const aclTensor*,
        const aclTensor*,
        const aclTensor*,
        const aclTensor*,
        int64_t,
        aclTensor*,
        aclTensor*,
        aclTensor*,
        uint64_t*,
        aclOpExecutor**);
using FaissCagraNndUpdateWorkspace = aclnnStatus (*)(
        const aclTensor*,
        const aclTensor*,
        const aclTensor*,
        const aclTensor*,
        const aclTensor*,
        const aclTensor*,
        const aclTensor*,
        aclTensor*,
        aclTensor*,
        aclTensor*,
        uint64_t*,
        aclOpExecutor**);
using FaissCagraPruneReverseWorkspace = aclnnStatus (*)(
        const aclTensor*,
        int64_t,
        aclTensor*,
        aclTensor*,
        aclTensor*,
        uint64_t*,
        aclOpExecutor**);
using FaissCagraMergeWorkspace = aclnnStatus (*)(
        const aclTensor*,
        const aclTensor*,
        const aclTensor*,
        aclTensor*,
        uint64_t*,
        aclOpExecutor**);
using FaissTopkCagraRabitqWorkspace = aclnnStatus (*)(
        const aclTensor*,
        const aclTensor*,
        const aclTensor*,
        const aclTensor*,
        const aclTensor*,
        const aclTensor*,
        const aclTensor*,
        int64_t,
        aclTensor*,
        aclTensor*,
        uint64_t*,
        aclOpExecutor**);

struct CagraOpApi {
    FaissCagraNndInitWorkspace nndInitWorkspace;
    CagraOpExec nndInit;
    FaissCagraNndSampleReverseWorkspace nndSampleReverseWorkspace;
    CagraOpExec nndSampleReverse;
    FaissCagraNndLocalJoinWorkspace nndLocalJoinWorkspace;
    CagraOpExec nndLocalJoin;
    FaissCagraNndUpdateWorkspace nndUpdateWorkspace;
    CagraOpExec nndUpdate;
    FaissCagraPruneReverseWorkspace pruneReverseWorkspace;
    CagraOpExec pruneReverse;
    FaissCagraMergeWorkspace mergeWorkspace;
    CagraOpExec merge;
    FaissTopkCagraRabitqWorkspace rabitqWorkspace;
    CagraOpExec rabitq;
};

const CagraOpApi& getCagraOpApi();

} // namespace npu
} // namespace faiss
