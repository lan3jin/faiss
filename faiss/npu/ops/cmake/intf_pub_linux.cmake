# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# 设置公共包含目录
if(NOT TARGET intf_pub_cxx17)
  add_library(intf_pub_cxx17 INTERFACE)
  target_compile_options(intf_pub_cxx17 INTERFACE
      -Wall
      -fPIC
      $<IF:$<VERSION_GREATER:${CMAKE_C_COMPILER_VERSION},4.8.5>,-fstack-protector-strong,-fstack-protector-all>
      $<$<BOOL:${ENABLE_COVERAGE}>:-fprofile-arcs -ftest-coverage>
      $<$<COMPILE_LANGUAGE:CXX>:-std=c++17>
  )
  target_compile_definitions(intf_pub_cxx17 INTERFACE
      _GLIBCXX_USE_CXX11_ABI=0
      $<$<CONFIG:Release>:CFG_BUILD_NDEBUG>
      $<$<CONFIG:Debug>:CFG_BUILD_DEBUG>
  )
  target_link_options(intf_pub_cxx17 INTERFACE
      -Wl,-z,relro
      -Wl,-z,now
      -Wl,-z,noexecstack
      $<$<CONFIG:Release>:-Wl,--build-id=none>
      $<$<CONFIG:Release>:-s>)
  target_link_directories(intf_pub_cxx17 INTERFACE)
  target_link_libraries(intf_pub_cxx17 INTERFACE
    -lpthread
    $<$<BOOL:${ENABLE_COVERAGE}>:gcov>
  )
endif()
