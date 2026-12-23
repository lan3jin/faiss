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

set(FAISS_NPU_LOG_MASK "11" CACHE STRING
    "FAISS NPU log mask (1=ERROR,2=WARNING,4=DEBUG,8=VERBOSE)")

if(NOT FAISS_NPU_LOG_MASK MATCHES "^([0-9]|1[0-5])$")
  message(FATAL_ERROR
    "FAISS_NPU_LOG_MASK must be an integer from 0 to 15")
endif()

set(FAISS_NPU_SRC
NpuResources.cpp
NpuIndex.cpp
NpuIndexFlat.cpp
NpuIndexBinaryFlat.cpp
NpuIndexCagra.cpp
NpuIndexIVF.cpp
NpuIndexIVFPQ.cpp
NpuIndexIVFRaBitQ.cpp
NpuOPQ.cpp
NpuCloner.cpp
StandardNpuResources.cpp
utils/DeviceUtils.cpp
utils/CagraOpApi.cpp
utils/CoarseAssignOp.cpp
utils/FlatOpApi.cpp
utils/StackDeviceMemory.cpp
utils/Operator.cpp
utils/OpManager.cpp
utils/Float16.cpp
utils/NpuKmeans.cpp
utils/NpuSocInfo.cpp
utils/DataCast.cpp
utils/DistanceFlatIP.cpp
utils/L2Norm.cpp
utils/RaBitQOpApi.cpp
impl/FlatIndex.cpp
impl/Cagra.cpp
impl/CagraConnectivity.cpp
impl/Int8FlatIndex.cpp
impl/BinaryFlatIndex.cpp
impl/BinaryFlatTopK.cpp
impl/IndexUtils.cpp
impl/IVFBase.cpp
impl/IVFPQ.cpp
impl/IVFRaBitQ.cpp
impl/OPQ.cpp
)

set(FAISS_NPU_HEADERS
NpuResources.h
NpuIndex.h
NpuIndexFlat.h
NpuIndexBinaryFlat.h
NpuIndexCagra.h
NpuIndexIVF.h
NpuIndexIVFPQ.h
NpuIndexIVFRaBitQ.h
NpuOPQ.h
NpuCloner.h
NpuClonerOptions.h
StandardNpuResources.h
utils/DeviceUtils.h
utils/NpuLog.h
utils/NpuLogCfg.h
utils/CagraOpApi.h
utils/CoarseAssignOp.h
utils/FlatOpApi.h
utils/StackDeviceMemory.h
utils/Operator.h
utils/OpManager.h
utils/Tensor.h
utils/Tensor-inl.h
utils/DeviceTensor.h
utils/DeviceTensor-inl.h
utils/DeviceVector.h
utils/CopyUtils.h
utils/Float16.h
utils/NpuKmeans.h
utils/NpuSocInfo.h
utils/DataCast.h
utils/DistanceFlatIP.h
utils/L2Norm.h
utils/RaBitQOpApi.h
impl/Distance.h
impl/SelectK.h
impl/FlatIndex.h
impl/Cagra.h
impl/CagraConnectivity.h
impl/Int8FlatIndex.h
impl/BinaryFlatIndex.h
impl/BinaryFlatTopK.h
impl/IndexUtils.h
impl/IVFBase.h
impl/IVFPQ.h
impl/IVFRaBitQ.h
impl/OPQ.h
)

# Locate ACL include/lib; allow manual override
# Determine ASCEND toolkit root directory
if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(_ascend_root "$ENV{ASCEND_TOOLKIT_HOME}")
elseif(DEFINED ASCEND_TOOLKIT_HOME)
    set(_ascend_root "${ASCEND_TOOLKIT_HOME}")
endif()

# Set default include directory if not provided
if(NOT DEFINED ACL_INCLUDE_DIR AND _ascend_root)
    set(ACL_INCLUDE_DIR "${_ascend_root}/include")
endif()

# Common library search paths for ACL libraries
if(_ascend_root)
  set(ACL_LIBRARY_PATHS
    "${_ascend_root}/lib64"
    "${_ascend_root}/acllib/lib64"
    "${_ascend_root}/lib"
    "${_ascend_root}/acllib/lib"
  )
else()
  set(ACL_LIBRARY_PATHS
    "$ENV{ASCEND_TOOLKIT_HOME}/lib64"
    "$ENV{ASCEND_TOOLKIT_HOME}/acllib/lib64"
    "$ENV{ASCEND_TOOLKIT_HOME}/lib"
    "$ENV{ASCEND_TOOLKIT_HOME}/acllib/lib"
  )
endif()

# Find ACL include directory
find_path(ACL_INCLUDE_DIR_FOUND
  NAMES acl/acl.h acl/acl_rt.h
  PATHS ${ACL_INCLUDE_DIR}
        "${_ascend_root}/include"
        "${_ascend_root}/acllib/include"
        "$ENV{ASCEND_TOOLKIT_HOME}/include"
        "$ENV{ASCEND_TOOLKIT_HOME}/acllib/include"
)

# Find all required ACL libraries
set(ACL_LIBS ascendcl nnopbase opapi)

foreach(lib_name ${ACL_LIBS})
  string(TOUPPER ${lib_name} lib_upper)
  if(lib_name STREQUAL "ascendcl")
    # ascendcl can use ACL_LIBRARY if provided
    find_library(${lib_upper}_LIBRARY_FOUND
      NAMES ${lib_name}
      PATHS ${ACL_LIBRARY} ${ACL_LIBRARY_PATHS}
    )
  else()
    find_library(${lib_upper}_LIBRARY_FOUND
      NAMES ${lib_name}
      PATHS ${ACL_LIBRARY_PATHS}
    )
  endif()
  if(NOT ${lib_upper}_LIBRARY_FOUND)
    message(FATAL_ERROR "${lib_name} library not found. Please source set_env.sh or set ASCEND_TOOLKIT_HOME, or provide ACL_INCLUDE_DIR and ACL_LIBRARY.")
  endif()
endforeach()

if(NOT ACL_INCLUDE_DIR_FOUND)
  message(FATAL_ERROR "ACL include directory not found. Please source set_env.sh or set ASCEND_TOOLKIT_HOME, or provide ACL_INCLUDE_DIR.")
endif()

add_library(faiss_npu_objs OBJECT ${FAISS_NPU_SRC})
set_target_properties(faiss_npu_objs PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  WINDOWS_EXPORT_ALL_SYMBOLS ON
)

target_include_directories(faiss_npu_objs PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}>
  ${ACL_INCLUDE_DIR_FOUND}
)

# Collect all ACL libraries to link
set(ACL_LIBRARIES)
foreach(lib_name ${ACL_LIBS})
  string(TOUPPER ${lib_name} lib_upper)
  list(APPEND ACL_LIBRARIES ${${lib_upper}_LIBRARY_FOUND})
endforeach()

target_link_libraries(faiss_npu_objs PRIVATE ${ACL_LIBRARIES})

target_compile_definitions(faiss_npu_objs PUBLIC
  FAISS_ENABLE_NPU=1
  FAISS_NPU_LOG_MASK=${FAISS_NPU_LOG_MASK}
)
target_compile_features(faiss_npu_objs PUBLIC cxx_std_17)

# Export headers to parent
set(FAISS_NPU_HEADERS ${FAISS_NPU_HEADERS} PARENT_SCOPE)

# Link into faiss variants (expose includes to dependents)
# `faiss_npu_objs` is an OBJECT library, so its link dependencies do not
# necessarily propagate to final link steps. Ensure any consumer of `faiss`
# (including tests) links against ACL and nnopbase as well.
if(TARGET faiss)
  target_link_libraries(faiss PUBLIC faiss_npu_objs ${ACL_LIBRARIES})
endif()

install(TARGETS faiss_npu_objs EXPORT faiss-targets)

foreach(header ${FAISS_NPU_HEADERS})
  get_filename_component(dir ${header} DIRECTORY)
  if(dir)
    install(FILES ${header} DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/faiss/npu/${dir})
  else()
    install(FILES ${header} DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/faiss/npu)
  endif()
endforeach()
