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
#include <faiss/npu/utils/CagraOpApi.h>
#include <faiss/npu/utils/DeviceUtils.h>

namespace faiss {
namespace npu {
namespace {

template <typename T>
T load(const char* name) {
    T fn = getOpApiFunc<T>(name);
    FAISS_THROW_IF_NOT_FMT(fn != nullptr, "Failed to load op symbol %s", name);
    return fn;
}

} // namespace

const CagraOpApi& getCagraOpApi() {
    static const CagraOpApi api = {
            load<FaissCagraNndInitWorkspace>(
                    "aclnnFaissCagraNndInitGetWorkspaceSize"),
            load<CagraOpExec>("aclnnFaissCagraNndInit"),
            load<FaissCagraNndSampleReverseWorkspace>(
                    "aclnnFaissCagraNndSampleReverseGetWorkspaceSize"),
            load<CagraOpExec>("aclnnFaissCagraNndSampleReverse"),
            load<FaissCagraNndLocalJoinWorkspace>(
                    "aclnnFaissCagraNndLocalJoinGetWorkspaceSize"),
            load<CagraOpExec>("aclnnFaissCagraNndLocalJoin"),
            load<FaissCagraNndUpdateWorkspace>(
                    "aclnnFaissCagraNndUpdateGetWorkspaceSize"),
            load<CagraOpExec>("aclnnFaissCagraNndUpdate"),
            load<FaissCagraPruneReverseWorkspace>(
                    "aclnnFaissCagraPruneReverseGetWorkspaceSize"),
            load<CagraOpExec>("aclnnFaissCagraPruneReverse"),
            load<FaissCagraMergeWorkspace>(
                    "aclnnFaissCagraMergeGetWorkspaceSize"),
            load<CagraOpExec>("aclnnFaissCagraMerge"),
            load<FaissTopkCagraRabitqWorkspace>(
                    "aclnnFaissTopkCagraRabitqGetWorkspaceSize"),
            load<CagraOpExec>("aclnnFaissTopkCagraRabitq")};
    return api;
}

} // namespace npu
} // namespace faiss
