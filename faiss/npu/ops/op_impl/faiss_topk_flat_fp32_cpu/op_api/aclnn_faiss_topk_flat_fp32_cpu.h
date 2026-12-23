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

#ifndef _ACLNN_FAISS_TOPK_FLAT_FP32_CPU_H_
#define _ACLNN_FAISS_TOPK_FLAT_FP32_CPU_H_

#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnFaissTopkFlatFp32CpuGetWorkspaceSize(
        const aclTensor* indists,
        const aclTensor* vmdists,
        const aclTensor* size,
        const aclTensor* opflag,
        const aclTensor* attr,
        const int64_t topk,
        aclTensor* outdists,
        aclTensor* outlabels,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnFaissTopkFlatFp32Cpu(
        void* workspace,
        uint64_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // _ACLNN_FAISS_TOPK_FLAT_FP32_CPU_H_
