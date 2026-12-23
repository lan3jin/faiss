# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

if(platform_FOUND)
  message(STATUS "platform has been found")
  return()
endif()

include(FindPackageHandleStandardArgs)

set(PLATFORM_HEAD_SEARCH_PATHS
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/include
  ${TOP_DIR}/metadef/inc/external            # compile with ci
  ${TOP_DIR}/ace/npuruntime/runtime/platform/inc            # compile with ci
  ${TOP_DIR}/runtime/pkg_inc
)

set(PLATFORM_LIB_SEARCH_PATHS ${ASCEND_DIR}/${SYSTEM_PREFIX})

find_path(PLATFORM_INC_DIR
  NAMES platform/platform_info.h
  PATHS ${PLATFORM_HEAD_SEARCH_PATHS}
  NO_CMAKE_SYSTEM_PATH
  NO_CMAKE_FIND_ROOT_PATH
)

find_library(PLATFORM_LIB_DIR
  NAME platform
  PATHS ${PLATFORM_LIB_SEARCH_PATHS}
  PATH_SUFFIXES lib64
  NO_CMAKE_SYSTEM_PATH
  NO_CMAKE_FIND_ROOT_PATH
)

find_package_handle_standard_args(platform
  REQUIRED_VARS PLATFORM_INC_DIR)

get_filename_component(PLATFORM_INC_DIR ${PLATFORM_INC_DIR} REALPATH)
if(PLATFORM_LIB_DIR)
  get_filename_component(PLATFORM_LIB_DIR ${PLATFORM_LIB_DIR} REALPATH)
  add_library(platform SHARED IMPORTED)
  set_target_properties(platform PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES ${PLATFORM_INC_DIR}
    IMPORTED_LOCATION ${PLATFORM_LIB_DIR}
  )
else()
  if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
    message(STATUS "Cannot find library platform")
  endif()
endif()

if(platform_FOUND)
  if(NOT platform_FIND_QUIETLY)
    message(STATUS "Found platform include:${PLATFORM_INC_DIR}")
  endif()
  set(PLATFORM_INC_DIRS
    ${PLATFORM_INC_DIR}
    ${PLATFORM_INC_DIR}/tiling
  )
endif()
