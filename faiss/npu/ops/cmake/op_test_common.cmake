# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

add_compile_options(-std=c++11)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY  "./bin")
set(CMAKE_CXX_FLAGS_DEBUG "-fPIC -O0 -g -Wall -fstack-protector-strong -D_FORTIFY_SOURCE=2")
set(CMAKE_CXX_FLAGS_RELEASE "-fPIC -O3 -Wall -fstack-protector-strong -D_FORTIFY_SOURCE=2")

# Ascend 环境配置
if(NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
    set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
else()
    set(ASCEND_PATH "/usr/local/Ascend/cann")
endif()

set(VENDORS_DIR "${ASCEND_PATH}/opp/vendors")

set(CUSTOM_OPP_NAME "faiss_npu_math" CACHE STRING "自定义算子包名称")
set(TARGET_SUBDIR "${VENDORS_DIR}/${CUSTOM_OPP_NAME}")

if(NOT IS_DIRECTORY "${TARGET_SUBDIR}")
    message(FATAL_ERROR "未找到自定义算子包: ${TARGET_SUBDIR}")
endif()

set(INCLUDE_BASE_DIR "${ASCEND_PATH}/include")
include_directories(
    ${INCLUDE_BASE_DIR}
    ${TARGET_SUBDIR}/op_api/include
)

set(COMMON_LIBS
    ${ASCEND_PATH}/lib64/libascendcl.so
    ${ASCEND_PATH}/lib64/libnnopbase.so
    ${TARGET_SUBDIR}/op_api/lib/libfaiss_npu_opapi.so
)

set(CMAKE_SKIP_RPATH TRUE)
set(CMAKE_SKIP_BUILD_RPATH TRUE)
set(CMAKE_SKIP_INSTALL_RPATH TRUE)
set(CMAKE_BUILD_RPATH "")
set(CMAKE_INSTALL_RPATH "")
set(COMMON_LINK_OPTIONS "-Wl,-z,relro,-z,now -s")

macro(add_ascend_test target_name source_file)
    add_executable(${target_name} ${source_file})
    target_link_libraries(${target_name} PRIVATE ${COMMON_LIBS})
    target_link_options(${target_name} PRIVATE ${COMMON_LINK_OPTIONS})
    install(TARGETS ${target_name} DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
endmacro()
