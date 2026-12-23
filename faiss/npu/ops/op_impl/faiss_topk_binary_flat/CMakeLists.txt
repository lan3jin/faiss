# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# All rights reserved.
#
# Licensed under the MIT License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/license/mit
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

cmake_minimum_required(VERSION 3.16)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(SOC_VERSION Ascend910B1 CACHE STRING "Target SoC for BinaryFlat TopK kernels")

# The kernels are merged into libfaiss_npu_opapi.so (see cmake/package.cmake,
# whole-archive link). This subdirectory stays EXCLUDE_FROM_ALL and is built
# exactly once per clean build by ops_build.sh, before the opapi target links.
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
        set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_TOOLKIT_HOME})
    else()
        message(FATAL_ERROR "ASCEND_CANN_PACKAGE_PATH is not set")
    endif()
endif()

include(${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake)

ascendc_library(faiss_topk_binary_flat_kernels STATIC
    op_kernel/faiss_topk_binary_flat_prepare.cpp
    op_kernel/faiss_topk_binary_flat_gather.cpp
    op_kernel/faiss_topk_binary_flat_labels.cpp
    op_kernel/faiss_topk_binary_flat_merge.cpp
)
