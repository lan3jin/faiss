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

# By default, build googletest from source via FetchContent to avoid ABI issues
# (e.g., accidentally linking to a conda-provided libgtest built with a newer
# libstdc++ and failing with GLIBCXX symbol version errors).
#
# If you *know* you have a compatible system/prebuilt GTest, you can enable:
#   -DFAISS_NPU_TEST_USE_SYSTEM_GTEST=ON
option(FAISS_NPU_TEST_USE_SYSTEM_GTEST "Use system/prebuilt GTest (must be ABI compatible)" OFF)

if(FAISS_NPU_TEST_USE_SYSTEM_GTEST)
    find_package(GTest CONFIG REQUIRED)
else()
    include(FetchContent)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG 58d77fa8070e8cec2dc1ed015d66b454c8d78850 # release-1.12.1
        OVERRIDE_FIND_PACKAGE)
    set(BUILD_GMOCK CACHE BOOL OFF)
    set(INSTALL_GTEST CACHE BOOL OFF)
    # Don't build googletest's own tests/samples.
    set(gtest_build_tests CACHE BOOL OFF)
    set(gmock_build_tests CACHE BOOL OFF)
    FetchContent_MakeAvailable(googletest)
endif()

include(GoogleTest)
find_package(Threads REQUIRED)
add_library(faiss_npu_test_helper TestUtils.cpp)

# Link BLAS/LAPACK if not using MKL (faiss uses PRIVATE linkage, so we need to link explicitly)
if(FAISS_ENABLE_MKL)
    if(MKL_FOUND)
        target_link_libraries(faiss_npu_test_helper PUBLIC ${MKL_LIBRARIES})
    endif()
else()
    find_package(BLAS REQUIRED)
    find_package(LAPACK REQUIRED)
    target_link_libraries(faiss_npu_test_helper PUBLIC ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES})
endif()

target_link_libraries(faiss_npu_test_helper PUBLIC faiss GTest::gtest)

macro(faiss_npu_test file)
    get_filename_component(test_name ${file} NAME_WE)
    add_executable(${test_name} ${file})
    target_link_libraries(${test_name} PRIVATE faiss_npu_test_helper)
    if(${test_name} STREQUAL "TestNpuIVFRaBitQ")
        target_link_libraries(${test_name} PRIVATE roaring)
    endif()
    # gtest_discover_tests spawns one process per test case, each re-initializing
    # the NPU runtime — too slow. Run the whole binary as a single test instead.
    add_test(NAME ${test_name} COMMAND ${test_name})
endmacro()

faiss_npu_test(TestNpuResources.cpp)
faiss_npu_test(TestNpuDeviceUtils.cpp)
faiss_npu_test(TestNpuStandardResources.cpp)
faiss_npu_test(TestNpuDeviceTensor.cpp)
faiss_npu_test(TestNpuDeviceVector.cpp)
faiss_npu_test(TestNpuCopyUtils.cpp)
faiss_npu_test(TestNpuFloat16.cpp)
faiss_npu_test(TestNpuIndexUtils.cpp)
faiss_npu_test(TestNpuTensor.cpp)
faiss_npu_test(TestNpuOperator.cpp)
faiss_npu_test(TestNpuOpManager.cpp)
faiss_npu_test(TestNpuTempMemory.cpp)
faiss_npu_test(TestNpuCloner.cpp)
faiss_npu_test(TestNpuL2Norm.cpp)
faiss_npu_test(TestNpuAclTensorUtils.cpp)
faiss_npu_test(TestNpuFlatOpApi.cpp)
faiss_npu_test(TestNpuFlat.cpp)
faiss_npu_test(TestNpuBinaryFlat.cpp)
faiss_npu_test(TestNpuCagra.cpp)
faiss_npu_test(TestNpuCagraConnectivity.cpp)
faiss_npu_test(TestNpuIVFPQ.cpp)
faiss_npu_test(TestNpuIVFRaBitQ.cpp)
faiss_npu_test(TestNpuOPQ.cpp)

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    add_test(
        NAME ValidateNpuLogBuild
        COMMAND
            "${Python3_EXECUTABLE}"
            "${PROJECT_SOURCE_DIR}/faiss/npu/test/scripts/validate_log_build.py"
            "${PROJECT_BINARY_DIR}"
            --library "$<TARGET_FILE:faiss>")
else()
    message(STATUS "Python3 not found, skipping ValidateNpuLogBuild")
endif()

# GNU --wrap redirects references in static faiss objects, without changing the
# production library. The coverage build in ci/build.sh uses this configuration.
# Shared-library consumers keep the ordinary SDK-backed tests.
get_target_property(_faiss_test_library_type faiss TYPE)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux"
   AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"
   AND CMAKE_SIZEOF_VOID_P EQUAL 8
   AND _faiss_test_library_type STREQUAL "STATIC_LIBRARY")
    set(_faiss_acl_fault_default ON)
else()
    set(_faiss_acl_fault_default OFF)
endif()
option(FAISS_NPU_TEST_ACL_FAULTS "Enable test-only ACL error injection" ${_faiss_acl_fault_default})

if(FAISS_NPU_TEST_ACL_FAULTS)
    if(NOT _faiss_acl_fault_default)
        message(FATAL_ERROR "ACL fault tests require 64-bit Linux, a GNU-compatible linker, and BUILD_SHARED_LIBS=OFF")
    endif()
    set(_faiss_wrapped_acl_symbols
        aclrtMalloc aclrtMemcpy aclrtMemcpyAsync aclrtMemset aclrtMemsetAsync
        aclrtSynchronizeStream aclCreateTensor aclDestroyTensor
        aclnnMmGetWorkspaceSize aclnnMm
        aclnnSvdGetWorkspaceSize aclnnSvd
        aclnnCastGetWorkspaceSize aclnnCast
        aclnnMulGetWorkspaceSize aclnnMul
        aclnnReduceSumGetWorkspaceSize aclnnReduceSum
        aclCreateIntArray aclDestroyIntArray
        _Znwm _Znam
        _ZN5faiss3npu16getOpApiFuncAddrEPKc)
    foreach(_faiss_fault_target TestNpuIVFPQ TestNpuFlat TestNpuOPQ)
        target_sources(${_faiss_fault_target} PRIVATE TestAclFault.cpp)
        target_compile_definitions(${_faiss_fault_target} PRIVATE FAISS_NPU_TEST_ACL_FAULTS=1)
        foreach(_faiss_acl_symbol IN LISTS _faiss_wrapped_acl_symbols)
            target_link_options(${_faiss_fault_target} PRIVATE "LINKER:--wrap=${_faiss_acl_symbol}")
        endforeach()
    endforeach()
endif()
