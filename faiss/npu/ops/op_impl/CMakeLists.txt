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

file(GLOB SUBDIRECTORIES LIST_DIRECTORIES true RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
# 遍历子目录
foreach(SUBDIR ${SUBDIRECTORIES})
  # 检查子目录中是否存在 CMakeLists.txt
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${SUBDIR}/CMakeLists.txt)
    # faiss_topk_binary_flat is built standalone and only needed when packaging
    # the run package. Excluding it from "all" keeps the ascendc ExternalProject
    # (BUILD_ALWAYS) from rebuilding during CPack's second "all" pass.
    if(SUBDIR STREQUAL "faiss_topk_binary_flat")
      add_subdirectory(${SUBDIR} EXCLUDE_FROM_ALL)
    else()
      add_subdirectory(${SUBDIR})
    endif()
  endif()
endforeach()
