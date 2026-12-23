# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

if(aicpu_FOUND)
  message(STATUS "aicpu has been found")
  return()
endif()

include(FindPackageHandleStandardArgs)

set(AICPU_INC_DIRS
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/include/experiment
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/include/experiment/msprof
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/pkg_inc/aicpu_common/context
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/pkg_inc/aicpu_common/context/common
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/pkg_inc/aicpu_common/context/cpu_proto
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/pkg_inc/aicpu_common/context/utils
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/include/aicpu_common/context
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/include/aicpu_common/context/common
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/include/aicpu_common/context/cpu_proto
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/include/aicpu_common/context/utils
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/include/experiment/datagw/aicpu/common
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/pkg_inc
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/pkg_inc/aicpu
  ${ASCEND_DIR}/pkg_inc/aicpu_common/context
  ${ASCEND_DIR}/pkg_inc/aicpu_common/context/cpu_proto
  ${ASCEND_DIR}/pkg_inc/aicpu_common/context/common
  ${ASCEND_DIR}/pkg_inc/aicpu_common/context/utils
  ${ASCEND_DIR}/include/aicpu
)


message(STATUS "Using AICPU include dirs: ${AICPU_INC_DIRS}")
