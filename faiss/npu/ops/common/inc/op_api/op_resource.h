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

/*!
 * \file op_resource.h
 * \brief
 */
#ifndef COMMON_NN_OP_RESOURCE_H
#define COMMON_NN_OP_RESOURCE_H

#define EXTERN_OP_RESOURCE(kernelName)                            \
    namespace l0op {                                              \
    extern void* kernelName##TilingRegisterResource();            \
    extern void* kernelName##InferShapeRegisterResource();        \
    extern void* kernelName##TuningRegisterResource();            \
    extern const OP_BINARY_RES& kernelName##KernelResource();     \
    extern const OP_RUNTIME_KB_RES& kernelName##TuningResource(); \
    [[maybe_unused]] uint32_t                                     \
            kernelName##_kernelName_Be_Defined_Multi_Times___;    \
    }

#define AUTO_GEN_OP_RESOURCE(kernelName)                         \
    {                                                            \
        {                                                        \
            #kernelName, {                                       \
                {l0op::kernelName##TilingRegisterResource(),     \
                 l0op::kernelName##InferShapeRegisterResource(), \
                 l0op::kernelName##TuningRegisterResource()},    \
                        l0op::kernelName##KernelResource(),      \
                        l0op::kernelName##TuningResource()       \
            }                                                    \
        }                                                        \
    }

#endif // COMMON_NN_OP_RESOURCE_H
