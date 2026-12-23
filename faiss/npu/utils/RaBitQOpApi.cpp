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
#include <faiss/npu/utils/RaBitQOpApi.h>

namespace faiss {
namespace npu {

const RaBitQNpuOps& getRaBitQNpuOps() {
    static const RaBitQNpuOps ops = []() {
        RaBitQNpuOps loaded;
        loaded.rotateGetWorkspaceSize =
                getOpApiFunc<aclnnFaissRotateFp32L2GetWorkspaceSizeFuncType>(
                        "aclnnFaissRotateFp32L2GetWorkspaceSize");
        loaded.rotate = getOpApiFunc<aclnnFaissRotateFp32L2FuncType>(
                "aclnnFaissRotateFp32L2");
        loaded.matmulGetWorkspaceSize =
                getOpApiFunc<aclnnFaissMatmulFp32GetWorkspaceSizeFuncType>(
                        "aclnnFaissMatmulFp32GetWorkspaceSize");
        loaded.matmul = getOpApiFunc<aclnnFaissMatmulFp32FuncType>(
                "aclnnFaissMatmulFp32");
        loaded.distanceGetWorkspaceSize = getOpApiFunc<
                aclnnFaissDistIvfRabitqFp32L2GetWorkspaceSizeFuncType>(
                "aclnnFaissDistIvfRabitqFp32L2GetWorkspaceSize");
        loaded.distance = getOpApiFunc<aclnnFaissDistIvfRabitqFp32L2FuncType>(
                "aclnnFaissDistIvfRabitqFp32L2");
        loaded.topkGetWorkspaceSize = getOpApiFunc<
                aclnnFaissTopkIvfRabitqFp32GetWorkspaceSizeFuncType>(
                "aclnnFaissTopkIvfRabitqFp32GetWorkspaceSize");
        loaded.topk = getOpApiFunc<aclnnFaissTopkIvfRabitqFp32FuncType>(
                "aclnnFaissTopkIvfRabitqFp32");
        loaded.encodeGetWorkspaceSize = getOpApiFunc<
                aclnnFaissEncodeRabitqPrecomputeGetWorkspaceSizeFuncType>(
                "aclnnFaissEncodeRabitqPrecomputeGetWorkspaceSize");
        loaded.encode = getOpApiFunc<aclnnFaissEncodeRabitqPrecomputeFuncType>(
                "aclnnFaissEncodeRabitqPrecompute");
        return loaded;
    }();
    return ops;
}

} // namespace npu
} // namespace faiss
