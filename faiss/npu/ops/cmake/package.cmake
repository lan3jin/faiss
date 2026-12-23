# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# The ascendc_library targets (e.g. faiss_topk_binary_flat_kernels) register an
# "asc-devkit" install component, which makes CPack stage files under
# per-component subdirectories (Unspecified/, asc-devkit/). The makeself
# packaging expects a flat staging root (./help.info, ./install.sh, ./packages),
# so force a monolithic install to keep the original archive layout.
set(CPACK_MONOLITHIC_INSTALL TRUE)

function(pack_custom)
  message(STATUS "System processor: ${CMAKE_SYSTEM_PROCESSOR}")
  if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
      message(STATUS "Detected architecture: x86_64")
      set(ARCH x86_64)
  elseif (CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|arm")
      message(STATUS "Detected architecture: ARM64")
      set(ARCH aarch64)
  else ()
      message(WARNING "Unknown architecture: ${CMAKE_SYSTEM_PROCESSOR}")
  endif ()
  set(PACK_CUSTOM_NAME "ops_${VENDOR_NAME}_${ARCH}")
  set(PATH_NAME "${VENDOR_NAME}_math")
  npu_op_package(${PACK_CUSTOM_NAME}
    TYPE RUN
    CONFIG
      ENABLE_SOURCE_PACKAGE True
      ENABLE_BINARY_PACKAGE True
      INSTALL_PATH ${CMAKE_INSTALL_PREFIX}/
      VENDOR_NAME ${PATH_NAME}
      ENABLE_DEFAULT_PACKAGE_NAME_RULE False
  )

  npu_op_package_add(${PACK_CUSTOM_NAME}
    LIBRARY
      cust_opapi
  )
  if (TARGET cust_opmaster)
    npu_op_package_add(${PACK_CUSTOM_NAME}
        LIBRARY
        cust_opmaster
    )
  endif()
  # Override default output name: libcust_opapi.so -> libfaiss_npu_opapi.so
  set_target_properties(${PACK_CUSTOM_NAME}_ascendc_cust_opapi PROPERTIES OUTPUT_NAME faiss_npu_opapi)

  # Merge the BinaryFlat TopK kernels into the opapi library so a single .so
  # is shipped. The kernel archive is linked by file path instead of target
  # name on purpose: the opapi target must not depend on the ascendc
  # ExternalProject target, whose BUILD_ALWAYS step would re-run during
  # CPack's preinstall pass and fail on re-linked objects. Build order is
  # enforced by ops_build.sh (kernels first, then the opapi link).
  target_link_libraries(${PACK_CUSTOM_NAME}_ascendc_cust_opapi PRIVATE
      "-Wl,--whole-archive"
      ${CMAKE_BINARY_DIR}/lib/libfaiss_topk_binary_flat_kernels.a
      "-Wl,--no-whole-archive")
endfunction()
