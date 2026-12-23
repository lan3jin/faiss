#!/usr/bin/env bash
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

# Source-only native preparation and dependency audit helpers.
# This file intentionally does not parse CLI arguments or start a run.

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    printf '[review] review-native.sh is source-only and must not be executed directly\n' >&2
    exit 1
fi
if ! declare -F phase_event >/dev/null 2>&1 ||
    ! declare -F run_command_phase >/dev/null 2>&1 ||
    ! declare -F finish_not_run >/dev/null 2>&1 ||
    [[ -z "${EX_NOT_RUN-}" ]]; then
    printf '[review] source callers must define phase_event, run_command_phase, finish_not_run, and non-empty EX_NOT_RUN\n' >&2
    return 1
fi

resolve_tool_path() {
    local requested="$1"
    local resolved
    local command_status
    local tool_dir
    local tool_name

    if [[ "${requested}" == */* ]]; then
        if [[ ! -x "${requested}" ]]; then
            return 1
        fi
        tool_dir=$(CDPATH= cd -- "$(dirname -- "${requested}")" && pwd -P) || return 1
        tool_name=$(basename -- "${requested}") || return 1
        printf '%s/%s\n' "${tool_dir}" "${tool_name}"
        return 0
    fi
    resolved=$(command -v "${requested}" 2>/dev/null)
    command_status=$?
    if (( command_status != 0 )) || [[ -z "${resolved}" || ! -x "${resolved}" ]]; then
        return 1
    fi
    printf '%s\n' "${resolved}"
}

resolve_configured_tool() {
    local variable_name="$1"
    local default_name="$2"
    local requested="${!variable_name-}"

    if [[ -z "${requested}" ]]; then
        requested="${default_name}"
    fi
    resolve_tool_path "${requested}"
}

cache_value() {
    local key="$1"
    local cache_file="$2"

    awk -F= -v wanted="${key}" '
        $0 !~ /^#/ && $0 !~ /^\/\// {
            lhs = $1
            sub(/:.*/, "", lhs)
            if (lhs == wanted) {
                value = $0
                sub(/^[^=]*=/, "", value)
                print value
                exit
            }
        }
    ' "${cache_file}"
}

normalise_path() {
    local value="$1"
    local base_dir="$2"

    if [[ -z "${value}" || "${value}" == *-NOTFOUND ]]; then
        return 1
    fi
    if [[ "${value}" != /* ]]; then
        value="${base_dir}/${value}"
    fi
    if [[ -d "${value}" ]]; then
        (CDPATH= cd -- "${value}" && pwd -P)
    else
        printf '%s\n' "${value}"
    fi
}

paths_equal() {
    local left="$1"
    local right="$2"
    local left_normal
    local right_normal

    left_normal=$(normalise_path "${left}" "${CMAKE_BUILD_DIR}") || return 1
    right_normal=$(normalise_path "${right}" "${CMAKE_BUILD_DIR}") || return 1
    [[ "${left_normal}" == "${right_normal}" ]]
}

resolve_native_path_setting() {
    local variable_name="$1"
    local label="$2"
    local value="${!variable_name-}"
    local cached=
    local key
    local cached_status

    shift 2
    for key in "$@"; do
        cached=$(cache_value "${key}" "${CMAKE_CACHE}")
        cached_status=$?
        if (( cached_status == 0 )) && [[ -n "${cached}" && "${cached}" != *-NOTFOUND ]]; then
            break
        fi
        cached=
    done

    if [[ -n "${value}" && -n "${cached}" ]] && ! paths_equal "${value}" "${cached}"; then
        printf '[review] %s does not match the configured CMakeCache value\n' "${label}" >&2
        phase_event "PREPARE_NOT_RUN ${label}_MISMATCH"
        return "${EX_NOT_RUN}"
    fi
    if [[ -z "${value}" ]]; then
        value="${cached}"
    fi
    if [[ -z "${value}" ]]; then
        printf '[review] %s is not supplied and is absent from CMakeCache\n' "${label}" >&2
        phase_event "PREPARE_NOT_RUN ${label}_MISSING"
        return "${EX_NOT_RUN}"
    fi
    if [[ ! -d "${value}" ]]; then
        printf '[review] %s is not an existing directory: %s\n' "${label}" "${value}" >&2
        phase_event "PREPARE_NOT_RUN ${label}_DIRECTORY_MISSING"
        return "${EX_NOT_RUN}"
    fi
    printf -v "${variable_name}" '%s' "${value}"
    export "${variable_name}"
}

resolve_custom_opp_path_setting() {
    # CMake records the install/package root while the runtime consumes its
    # vendors/faiss_npu_math subtree.  Compare those installation roots, then
    # export only the concrete runtime vendor directory.
    local value="${ASCEND_CUSTOM_OPP_PATH-}"
    local cached=
    local cached_status
    local value_root=
    local cached_root=
    local value_vendor=
    local cached_vendor=
    local runtime_vendor=

    if [[ -z "${value}" && -n "${FAISS_NPU_CUSTOM_OPP_PATH-}" ]]; then
        value="${FAISS_NPU_CUSTOM_OPP_PATH}"
    fi
    cached=$(cache_value FAISS_NPU_CUSTOM_OPP_PATH "${CMAKE_CACHE}")
    cached_status=$?
    if (( cached_status != 0 )) || [[ "${cached}" == *-NOTFOUND ]]; then
        cached=
    fi

    if [[ -n "${value}" ]]; then
        normalise_custom_opp_path "${value}" ASCEND_CUSTOM_OPP_PATH_INVALID \
            value_root value_vendor || return "$?"
    fi
    if [[ -n "${cached}" ]]; then
        normalise_custom_opp_path "${cached}" FAISS_NPU_CUSTOM_OPP_PATH_INVALID \
            cached_root cached_vendor || return "$?"
    fi

    if [[ -n "${value}" && ! -d "${value_vendor}" ]]; then
        printf '[review] ASCEND_CUSTOM_OPP_PATH is not an existing runtime vendor directory: %s\n' \
            "${value_vendor}" >&2
        phase_event 'PREPARE_NOT_RUN ASCEND_CUSTOM_OPP_PATH_DIRECTORY_MISSING'
        return "${EX_NOT_RUN}"
    fi
    if [[ -n "${cached}" && ! -d "${cached_vendor}" ]]; then
        printf '[review] FAISS_NPU_CUSTOM_OPP_PATH is not an existing package/vendor directory: %s\n' \
            "${cached_vendor}" >&2
        phase_event 'PREPARE_NOT_RUN FAISS_NPU_CUSTOM_OPP_PATH_DIRECTORY_MISSING'
        return "${EX_NOT_RUN}"
    fi
    if [[ -n "${value}" && -n "${cached}" && "${value_root}" != "${cached_root}" ]]; then
        printf '[review] ASCEND_CUSTOM_OPP_PATH does not match the configured CMakeCache installation tree\n' >&2
        phase_event 'PREPARE_NOT_RUN ASCEND_CUSTOM_OPP_PATH_MISMATCH'
        return "${EX_NOT_RUN}"
    fi
    if [[ -z "${value}" && -z "${cached}" ]]; then
        printf '[review] ASCEND_CUSTOM_OPP_PATH is not supplied and is absent from CMakeCache\n' >&2
        phase_event 'PREPARE_NOT_RUN ASCEND_CUSTOM_OPP_PATH_MISSING'
        return "${EX_NOT_RUN}"
    fi

    if [[ -n "${value}" ]]; then
        runtime_vendor="${value_vendor}"
    else
        runtime_vendor="${cached_vendor}"
    fi
    runtime_vendor=$(normalise_path "${runtime_vendor}" "${CMAKE_BUILD_DIR}") || return "${EX_NOT_RUN}"
    printf -v ASCEND_CUSTOM_OPP_PATH '%s' "${runtime_vendor}"
    export ASCEND_CUSTOM_OPP_PATH
}

normalise_custom_opp_path() {
    local value="$1"
    local invalid_event="$2"
    local root_name="$3"
    local vendor_name="$4"
    local normalised=
    local install_root=
    local runtime_vendor=

    normalised=$(normalise_path "${value}" "${CMAKE_BUILD_DIR}") || {
        phase_event "PREPARE_NOT_RUN ${invalid_event}"
        return "${EX_NOT_RUN}"
    }
    while [[ "${normalised}" == */ && "${normalised}" != "/" ]]; do
        normalised="${normalised%/}"
    done
    case "${normalised}" in
        */vendors/faiss_npu_math)
            install_root="${normalised%/vendors/faiss_npu_math}"
            runtime_vendor="${normalised}"
            ;;
        *)
            install_root="${normalised}"
            runtime_vendor="${normalised}/vendors/faiss_npu_math"
            ;;
    esac
    printf -v "${root_name}" '%s' "${install_root}"
    printf -v "${vendor_name}" '%s' "${runtime_vendor}"
}

resolve_native_configuration() {
    local npu_value
    local cached_status
    local cached_home
    local expected_home
    local value
    local candidate

    CMAKE_BUILD_DIR="${MILVUS_SOURCE_DIR}/cmake_build"
    CMAKE_CACHE="${CMAKE_BUILD_DIR}/CMakeCache.txt"
    if [[ ! -f "${CMAKE_CACHE}" ]]; then
        printf '[review] configured CMakeCache is missing: %s\n' "${CMAKE_CACHE}" >&2
        phase_event 'PREPARE_NOT_RUN CMAKE_CACHE_MISSING'
        return "${EX_NOT_RUN}"
    fi

    npu_value=$(cache_value MILVUS_WITH_FAISS_NPU "${CMAKE_CACHE}")
    cached_status=$?
    if (( cached_status != 0 )); then
        printf '[review] cannot read MILVUS_WITH_FAISS_NPU from CMakeCache\n' >&2
        phase_event 'PREPARE_NOT_RUN CMAKE_CACHE_UNREADABLE'
        return "${EX_NOT_RUN}"
    fi
    case "${npu_value^^}" in
        ON|TRUE|1) ;;
        *)
            printf '[review] CMakeCache does not have MILVUS_WITH_FAISS_NPU=ON\n' >&2
            phase_event "PREPARE_NOT_RUN NPU=${npu_value:-missing}"
            return "${EX_NOT_RUN}"
            ;;
    esac

    expected_home="${MILVUS_SOURCE_DIR}/internal/core"
    cached_home=$(cache_value CMAKE_HOME_DIRECTORY "${CMAKE_CACHE}")
    if [[ -z "${cached_home}" ]]; then
        printf '[review] CMakeCache is missing CMAKE_HOME_DIRECTORY\n' >&2
        phase_event 'PREPARE_NOT_RUN CMAKE_HOME_DIRECTORY_MISSING'
        return "${EX_NOT_RUN}"
    fi
    if ! paths_equal "${expected_home}" "${cached_home}"; then
        printf '[review] CMakeCache home does not match MILVUS_SOURCE_DIR/internal/core\n' >&2
        phase_event 'PREPARE_NOT_RUN CMAKE_HOME_DIRECTORY_MISMATCH'
        return "${EX_NOT_RUN}"
    fi

    if [[ -z "${CANN_ROOT-}" ]]; then
        for candidate in FAISS_NPU_CANN_ROOT ASCEND_TOOLKIT_HOME ASCEND_HOME_PATH; do
            if [[ -n "${!candidate-}" ]]; then
                CANN_ROOT="${!candidate}"
                break
            fi
        done
    fi
    resolve_native_path_setting CANN_ROOT CANN_ROOT \
        FAISS_NPU_CANN_ROOT CANN_ROOT ASCEND_TOOLKIT_HOME ASCEND_HOME_PATH
    cached_status=$?
    if (( cached_status != 0 )); then
        return "${cached_status}"
    fi
    resolve_native_path_setting KNOWHERE_SOURCE_DIR KNOWHERE_SOURCE_DIR \
        KNOWHERE_SOURCE_DIR
    cached_status=$?
    if (( cached_status != 0 )); then
        return "${cached_status}"
    fi
    resolve_native_path_setting FAISS_NPU_SOURCE_DIR FAISS_NPU_SOURCE_DIR \
        FAISS_NPU_SOURCE_DIR
    cached_status=$?
    if (( cached_status != 0 )); then
        return "${cached_status}"
    fi
    resolve_custom_opp_path_setting
    cached_status=$?
    if (( cached_status != 0 )); then
        return "${cached_status}"
    fi

    # Keep the names understood by the existing CMake and Faiss-NPU source
    # visible to the Go/build/audit children.  These are caller-selected paths;
    # no CANN set_env script or shared configuration is modified here.
    export CANN_ROOT
    export FAISS_NPU_CANN_ROOT="${CANN_ROOT}"
    export MILVUS_WITH_FAISS_NPU='ON'
    export KNOWHERE_SOURCE_DIR FAISS_NPU_SOURCE_DIR ASCEND_CUSTOM_OPP_PATH
    value=$(normalise_path "${CANN_ROOT}" "${CMAKE_BUILD_DIR}") || return 1
    phase_event "PREPARE_CONFIG_OK npu=ON CANN_ROOT=${value}"
    phase_event "PREPARE_CONFIG_SOURCE knowhere=${KNOWHERE_SOURCE_DIR} faiss_npu=${FAISS_NPU_SOURCE_DIR}"
}


find_core_library() {
    local output_root="$1"
    local candidate

    # Prefer lib deterministically when both layouts contain the artifact.
    for candidate in "${output_root}/lib" "${output_root}/lib64"; do
        if [[ -f "${candidate}/libmilvus_core.so" && -s "${candidate}/libmilvus_core.so" ]]; then
            printf '%s\n' "${candidate}/libmilvus_core.so"
            return 0
        fi
    done
    return 1
}

find_install_artifacts() {
    local output_root="${MILVUS_SOURCE_DIR}/internal/core/output"
    local library_artifact=
    local candidate
    local -a pkg_candidates

    INSTALL_LIB_DIR=
    PKG_CONFIG_DIR=
    if library_artifact=$(find_core_library "${output_root}"); then
        INSTALL_LIB_DIR="${library_artifact%/*}"
    fi
    if [[ -n "${INSTALL_LIB_DIR}" ]]; then
        pkg_candidates=("${INSTALL_LIB_DIR}/pkgconfig" \
            "${output_root}/lib/pkgconfig" \
            "${output_root}/lib64/pkgconfig")
    else
        pkg_candidates=("${output_root}/lib/pkgconfig" "${output_root}/lib64/pkgconfig")
    fi
    for candidate in "${pkg_candidates[@]}"; do
        if [[ -n "${candidate}" && -s "${candidate}/milvus_core.pc" &&
            -s "${candidate}/rocksdb.pc" && -s "${candidate}/rdkafka.pc" ]]; then
            PKG_CONFIG_DIR="${candidate}"
            break
        fi
    done
    [[ -n "${INSTALL_LIB_DIR}" && -n "${PKG_CONFIG_DIR}" ]]
}

verify_core_artifact() {
    if CORE_BUILD_LIB=$(find_core_library "${CMAKE_BUILD_DIR}"); then
        return 0
    fi
    CORE_BUILD_LIB=
    printf '[review] core build returned zero but artifact is missing under lib/lib64: %s\n' \
        "${CMAKE_BUILD_DIR}" >&2
    phase_event 'PHASE_FAIL core-build artifact_missing' || :
    return 1
}

verify_milvus_binary() {
    local path="${MILVUS_SOURCE_DIR}/bin/milvus"

    if [[ ! -s "${path}" || ! -x "${path}" ]]; then
        printf '[review] Milvus binary is missing or not executable: %s\n' "${path}" >&2
        return 1
    fi
    return 0
}

configure_prepared_core_environment() {
    local jobs_number
    local cargo_jobs

    jobs_number=$((10#${BUILD_JOBS}))
    cargo_jobs="${jobs_number}"
    if (( jobs_number > 16 )); then
        cargo_jobs=16
    fi
    export CARGO_BUILD_JOBS="${cargo_jobs}"
    # The prepared Core path must reuse the caller's offline Cargo cache.  No
    # Cargo config, vendor directory, or shared cache is changed here.
    export CARGO_NET_OFFLINE='true'
    phase_event "PREPARE_CORE_ENV CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS} CARGO_NET_OFFLINE=true" || return 1
}

prepend_install_library_path() {
    local caller_path="${LD_LIBRARY_PATH-}"

    # Remove empty caller entries (which otherwise mean the current working
    # directory) while retaining every non-empty caller path in order.
    while [[ "${caller_path}" == :* ]]; do
        caller_path="${caller_path#:}"
    done
    while [[ "${caller_path}" == *: ]]; do
        caller_path="${caller_path%:}"
    done
    while [[ "${caller_path}" == *::* ]]; do
        caller_path="${caller_path//::/:}"
    done
    if [[ -n "${caller_path}" ]]; then
        export LD_LIBRARY_PATH="${INSTALL_LIB_DIR}:${caller_path}"
    else
        export LD_LIBRARY_PATH="${INSTALL_LIB_DIR}"
    fi
    phase_event "PREPARE_LD_LIBRARY_PATH install=${INSTALL_LIB_DIR} caller_preserved=$([[ -n "${caller_path}" ]] && printf 1 || printf 0)" || return 1
}

check_existing_native_tree() {
    local package_root
    local path

    phase_event 'MATRIX_PREPARE_CHECK_START existing-artifacts-only' || return 1
    if [[ ! -x "${GO_BIN}" ]]; then
        printf '[review] GO_BIN is not executable: %s\n' "${GO_BIN}" >&2
        return "${EX_NOT_RUN}"
    fi
    if [[ ! -d "${MILVUS_SOURCE_DIR}" ]]; then
        printf '[review] MILVUS_SOURCE_DIR is missing: %s\n' "${MILVUS_SOURCE_DIR}" >&2
        return "${EX_NOT_RUN}"
    fi
    package_root="${MILVUS_SOURCE_DIR}/tests/go_client"
    for path in \
        "${package_root}/ascend/interface_test" \
        "${package_root}/ascend/perf_test"; do
        if [[ ! -d "${path}" ]]; then
            printf '[review] required Go test package is missing: %s\n' "${path}" >&2
            return "${EX_NOT_RUN}"
        fi
    done
    if ! verify_milvus_binary; then
        return "${EX_NOT_RUN}"
    fi
    phase_event 'MATRIX_PREPARE_CHECK_OK existing-binary-and-test-packages' || return 1
    return 0
}

check_prepared_tree() {
    local package_root
    local path
    local preparation_status
    local command_status
    local core_built=0
    local go_build_goflags

    phase_event 'PREPARE_CHECK_START' || return 1
    if [[ ! -x "${GO_BIN}" ]]; then
        printf '[review] GO_BIN is not executable: %s\n' "${GO_BIN}" >&2
        return "${EX_NOT_RUN}"
    fi
    if [[ ! -d "${MILVUS_SOURCE_DIR}" ]]; then
        printf '[review] MILVUS_SOURCE_DIR is missing: %s\n' "${MILVUS_SOURCE_DIR}" >&2
        return "${EX_NOT_RUN}"
    fi

    preparation_status=0
    resolve_native_configuration
    preparation_status=$?
    if (( preparation_status != 0 )); then
        return "${preparation_status}"
    fi

    if CORE_BUILD_LIB=$(find_core_library "${CMAKE_BUILD_DIR}"); then
        phase_event "PREPARE_CORE_REUSED path=${CORE_BUILD_LIB}" || return 1
    else
        configure_prepared_core_environment || return 1
        CMAKE_BIN=$(resolve_configured_tool CMAKE_BIN cmake)
        command_status=$?
        if (( command_status != 0 )) || [[ -z "${CMAKE_BIN}" ]]; then
            printf '[review] cmake is required when the core artifact is missing\n' >&2
            return "${EX_NOT_RUN}"
        fi
        cd "${MILVUS_SOURCE_DIR}" || return "${EX_NOT_RUN}"
        run_command_phase core-build "${RUN_DIR}/core-build.log" \
            "${CMAKE_BIN}" --build cmake_build --target milvus_core -j "${BUILD_JOBS}"
        command_status=$?
        if (( command_status != 0 )); then
            return "${command_status}"
        fi
        verify_core_artifact || return 1
        core_built=1
        phase_event "PREPARE_CORE_BUILT path=${CORE_BUILD_LIB}" || return 1
    fi

    find_install_artifacts
    preparation_status=$?
    if (( preparation_status == 0 && core_built == 0 )); then
        phase_event "PREPARE_INSTALL_REUSED lib=${INSTALL_LIB_DIR} pkgconfig=${PKG_CONFIG_DIR}" || return 1
    else
        CMAKE_BIN=$(resolve_configured_tool CMAKE_BIN cmake)
        command_status=$?
        if (( command_status != 0 )) || [[ -z "${CMAKE_BIN}" ]]; then
            printf '[review] cmake is required when installed artifacts are missing\n' >&2
            return "${EX_NOT_RUN}"
        fi
        cd "${MILVUS_SOURCE_DIR}" || return "${EX_NOT_RUN}"
        run_command_phase install "${RUN_DIR}/install.log" \
            "${CMAKE_BIN}" --install cmake_build
        command_status=$?
        if (( command_status != 0 )); then
            return "${command_status}"
        fi
        find_install_artifacts
        preparation_status=$?
        if (( preparation_status != 0 )); then
            printf '[review] install returned zero but lib/lib64 or pkg-config artifacts are incomplete\n' >&2
            phase_event 'PHASE_FAIL install artifact_missing' || :
            return 1
        fi
        phase_event "PREPARE_INSTALL_BUILT lib=${INSTALL_LIB_DIR} pkgconfig=${PKG_CONFIG_DIR}" || return 1
    fi
    prepend_install_library_path || return 1

    PKG_CONFIG_BIN=$(resolve_configured_tool PKG_CONFIG_BIN pkg-config)
    command_status=$?
    if (( command_status != 0 )) || [[ -z "${PKG_CONFIG_BIN}" ]]; then
        printf '[review] pkg-config is required for the prepared native tree\n' >&2
        return "${EX_NOT_RUN}"
    fi
    export PKG_CONFIG_PATH="${PKG_CONFIG_DIR}${PKG_CONFIG_PATH:+:${PKG_CONFIG_PATH}}"
    run_command_phase pkg-config "${RUN_DIR}/pkg-config.log" \
        bash -c '"$1" --exists milvus_core rocksdb rdkafka && "$1" --modversion milvus_core rocksdb rdkafka' \
        bash "${PKG_CONFIG_BIN}"
    command_status=$?
    if (( command_status != 0 )); then
        return "${command_status}"
    fi

    package_root="${MILVUS_SOURCE_DIR}/tests/go_client"
    for path in \
        "${package_root}/ascend/interface_test" \
        "${package_root}/ascend/perf_test"; do
        if [[ ! -d "${path}" ]]; then
            printf '[review] required Go test package is missing: %s\n' "${path}" >&2
            return "${EX_NOT_RUN}"
        fi
    done

    if [[ -s "${MILVUS_SOURCE_DIR}/bin/milvus" && -x "${MILVUS_SOURCE_DIR}/bin/milvus" ]]; then
        phase_event "PREPARE_GO_BINARY_REUSED path=${MILVUS_SOURCE_DIR}/bin/milvus" || return 1
    else
        if [[ ! -f "${MILVUS_SOURCE_DIR}/Makefile" ]]; then
            printf '[review] Makefile is missing; cannot run the configured build-go target\n' >&2
            return "${EX_NOT_RUN}"
        fi
        MAKE_BIN=$(resolve_configured_tool MAKE_BIN make)
        command_status=$?
        if (( command_status != 0 )) || [[ -z "${MAKE_BIN}" ]]; then
            printf '[review] make is required when bin/milvus is missing\n' >&2
            return "${EX_NOT_RUN}"
        fi
        cd "${MILVUS_SOURCE_DIR}" || return "${EX_NOT_RUN}"
        go_build_goflags="${GOFLAGS-}"
        if [[ -n "${go_build_goflags}" ]]; then
            go_build_goflags="${go_build_goflags} -p=${BUILD_JOBS}"
        else
            go_build_goflags="-p=${BUILD_JOBS}"
        fi
        run_command_phase go-build "${RUN_DIR}/go-build.log" \
            env "GOMAXPROCS=${BUILD_JOBS}" "GOFLAGS=${go_build_goflags}" \
            "${MAKE_BIN}" build-go
        command_status=$?
        if (( command_status != 0 )); then
            return "${command_status}"
        fi
        verify_milvus_binary || {
            phase_event 'PHASE_FAIL go-build artifact_missing' || :
            return 1
        }
        phase_event "PREPARE_GO_BINARY_BUILT path=${MILVUS_SOURCE_DIR}/bin/milvus" || return 1
    fi

    phase_event 'PREPARE_BUILD_ARTIFACTS_OK' || return 1
    return 0
}

check_health() {
    local health_code_file="${RUN_DIR}/health.code"
    local health_error_file="${RUN_DIR}/health.stderr"
    local curl_status
    local health_code
    local trim_status

    phase_event "HEALTH_CHECK_START url=${HEALTH_URL}" || return 1
    "${CURL_BIN}" --fail --silent --show-error --output /dev/null --write-out '%{http_code}' --max-time 10 "${HEALTH_URL}" > "${health_code_file}" 2> "${health_error_file}"
    curl_status=$?
    health_code=$(tr -d '[:space:]' < "${health_code_file}")
    trim_status=$?
    if (( curl_status != 0 || trim_status != 0 )); then
        finish_not_run "health check curl failed (exit=${curl_status})"
    fi
    if [[ "${health_code}" != '200' ]]; then
        finish_not_run "health check did not return HTTP 200 (got ${health_code:-empty})"
    fi
    phase_event "HEALTH_CHECK_OK http=200" || return 1
}

forbidden_ldd_dependencies() {
    local ldd_file="$1"
    local first_token
    local library_name

    while read -r first_token _; do
        [[ -n "${first_token}" ]] || continue
        library_name="${first_token##*/}"
        if printf '%s\n' "${library_name}" |
            grep -Eiq 'libascendfaiss|mxIndex|IndexSDK|^libfaiss\.so(\.[^[:space:]]+)?$'; then
            printf '%s\n' "${library_name}"
        fi
    done < "${ldd_file}"
}

check_static_audit_files() {
    local audit_file
    for audit_file in "$@"; do
        if [[ ! -f "${audit_file}" || ! -r "${audit_file}" ]]; then
            printf '[review] static audit input missing: %s\n' "${audit_file}" >&2
            return 1
        fi
    done
}

run_dependency_audit() {
    local ldd_file="${RUN_DIR}/ldd-r.txt"
    local audit_log="${RUN_DIR}/audit.log"
    local ldd_status
    local forbidden_deps
    local faiss_count
    local om_status
    local mx_vars
    local fallback_hits
    local cpu_compute_hits
    local fallback_status
    local command_status
    local cpu_index_hits
    local -a static_audit_files
    local -a cpu_compute_files

    static_audit_files=(
        "${KNOWHERE_SOURCE_DIR}/src/index/ascend/ascend_flat.cc"
        "${KNOWHERE_SOURCE_DIR}/src/index/ascend/ascend_flat_backend.h"
        "${KNOWHERE_SOURCE_DIR}/src/index/ascend/ascend_flat_backend.cc"
    )
    cpu_compute_files=("${static_audit_files[@]}")

    phase_event 'AUDIT_START' || return 1
    GREP_BIN=$(resolve_configured_tool GREP_BIN grep)
    command_status=$?
    if (( command_status != 0 )) || [[ -z "${GREP_BIN}" ]]; then
        printf '[review] grep is required for the native static dependency audit\n' >&2
        return "${EX_NOT_RUN}"
    fi
    LDD_BIN=$(resolve_configured_tool LDD_BIN ldd)
    command_status=$?
    if (( command_status != 0 )) || [[ -z "${LDD_BIN}" ]]; then
        printf '[review] ldd is required for the native dependency audit\n' >&2
        return "${EX_NOT_RUN}"
    fi
    : > "${audit_log}"
    command_status=$?
    if (( command_status != 0 )); then
        phase_event 'PHASE_FAIL dependency-audit cannot create audit log' || :
        return 1
    fi
    run_command_phase dependency-ldd "${ldd_file}" \
        "${LDD_BIN}" -r "${MILVUS_SOURCE_DIR}/bin/milvus"
    ldd_status=$?
    if (( ldd_status != 0 )); then
        return "${ldd_status}"
    fi
    if grep -Eiq 'not found|undefined symbol' "${ldd_file}"; then
        printf 'unresolved dynamic dependency in ldd -r output\n' | tee -a "${audit_log}" >&2
        phase_event 'PHASE_FAIL dependency-audit unresolved_dynamic_dependency' || :
        return 1
    fi
    forbidden_deps=$(forbidden_ldd_dependencies "${ldd_file}")
    if [[ -n "${forbidden_deps}" ]]; then
        printf 'forbidden dynamic dependency in ldd -r output\n%s\n' "${forbidden_deps}" |
            tee -a "${audit_log}" >&2
        phase_event 'PHASE_FAIL dependency-audit forbidden_dynamic_dependency' || :
        return 1
    fi
    printf 'LDD_DYNAMIC_DEPENDENCY_AUDIT=PASS\n' >> "${audit_log}"

    find "${CMAKE_BUILD_DIR}" -type f -name 'libfaiss.a' -print > "${RUN_DIR}/libfaiss.paths"
    command_status=$?
    if (( command_status != 0 )); then
        printf 'libfaiss archive scan failed\n' | tee -a "${audit_log}" >&2
        phase_event 'PHASE_FAIL dependency-audit libfaiss_scan' || :
        return 1
    fi
    faiss_count=$(awk 'NF { count++ } END { print count + 0 }' "${RUN_DIR}/libfaiss.paths")
    command_status=$?
    if (( command_status != 0 )); then
        printf 'libfaiss archive count could not be read\n' | tee -a "${audit_log}" >&2
        phase_event 'PHASE_FAIL dependency-audit libfaiss_count' || :
        return 1
    fi
    printf 'LIBFAISS_ARCHIVE_COUNT=%s\n' "${faiss_count}" | tee -a "${audit_log}"
    if [[ "${faiss_count}" != '1' ]]; then
        printf 'expected exactly one libfaiss.a in the configured build tree\n' |
            tee -a "${audit_log}" >&2
        phase_event 'PHASE_FAIL dependency-audit libfaiss_count' || :
        return 1
    fi

    : > "${RUN_DIR}/om.paths"
    find "${MILVUS_SOURCE_DIR}" -path "${CMAKE_BUILD_DIR}" -prune -o \
        -type f -name '*.om' -print >> "${RUN_DIR}/om.paths"
    om_status=$?
    if (( om_status == 0 )); then
        find "${KNOWHERE_SOURCE_DIR}" -type f -name '*.om' -print >> "${RUN_DIR}/om.paths"
        om_status=$?
    fi
    if (( om_status == 0 )); then
        find "${FAISS_NPU_SOURCE_DIR}" -type f -name '*.om' -print >> "${RUN_DIR}/om.paths"
        om_status=$?
    fi
    if (( om_status != 0 )); then
        printf 'source/runtime .om scan failed\n' | tee -a "${audit_log}" >&2
        phase_event 'PHASE_FAIL dependency-audit om_scan' || :
        return 1
    fi
    if [[ -s "${RUN_DIR}/om.paths" ]]; then
        printf 'OM files found in source/runtime trees:\n' | tee -a "${audit_log}" >&2
        cat "${RUN_DIR}/om.paths" | tee -a "${audit_log}" >&2
        phase_event 'PHASE_FAIL dependency-audit om_present' || :
        return 1
    fi
    printf 'SOURCE_RUNTIME_OM_COUNT=0\n' | tee -a "${audit_log}"

    mx_vars=$(env | sed -n 's/^\(MX_INDEX_[^=]*\)=.*/\1/p')
    command_status=$?
    if (( command_status != 0 )); then
        printf 'environment audit could not enumerate MX_INDEX_* variables\n' |
            tee -a "${audit_log}" >&2
        phase_event 'PHASE_FAIL dependency-audit environment_scan' || :
        return 1
    fi
    if [[ -n "${mx_vars}" ]]; then
        printf 'MX_INDEX_* variables remain set: %s\n' "${mx_vars}" |
            tee -a "${audit_log}" >&2
        phase_event 'PHASE_FAIL dependency-audit mx_index_environment' || :
        return 1
    fi
    printf 'MX_INDEX_ENV_UNSET=1\n' | tee -a "${audit_log}"

    check_static_audit_files "${static_audit_files[@]}"
    fallback_status=$?
    if (( fallback_status != 0 )); then
        phase_event 'PHASE_FAIL dependency-audit static_input_missing' || :
        return "${fallback_status}"
    fi
    "${GREP_BIN}" -HnF 'AscendFlatBackend' \
        "${KNOWHERE_SOURCE_DIR}/src/index/ascend/ascend_flat.cc" \
        > "${RUN_DIR}/backend-adapter.hits"
    fallback_status=$?
    if (( fallback_status != 0 )); then
        printf 'ASCEND_FLAT adapter does not reference AscendFlatBackend (grep exit=%s)\n' "${fallback_status}" |
            tee -a "${audit_log}" >&2
        phase_event 'PHASE_FAIL dependency-audit backend_adapter_missing' || :
        return 1
    fi
    local required_operator
    : > "${RUN_DIR}/backend-operators.hits" || return 1
    for required_operator in aclnnFaissDistFlatExtremaFp32 aclnnIndexSelect aclnnTopk; do
        "${GREP_BIN}" -HnF "${required_operator}" \
            "${KNOWHERE_SOURCE_DIR}/src/index/ascend/ascend_flat_backend.cc" \
            >> "${RUN_DIR}/backend-operators.hits"
        fallback_status=$?
        if (( fallback_status != 0 )); then
            printf 'ASCEND_FLAT adapter operator %s not found (grep exit=%s)\n' \
                "${required_operator}" "${fallback_status}" | tee -a "${audit_log}" >&2
            phase_event 'PHASE_FAIL dependency-audit backend_operator_missing' || :
            return 1
        fi
    done
    "${GREP_BIN}" -HnF 'NpuIndexFlat' \
        "${static_audit_files[@]}" > "${RUN_DIR}/legacy-npu-index-flat.hits"
    fallback_status=$?
    case "${fallback_status}" in
        0)
            printf 'legacy NpuIndexFlat wrapper remains in ASCEND_FLAT runtime path:\n' |
                tee -a "${audit_log}" >&2
            cat "${RUN_DIR}/legacy-npu-index-flat.hits" | tee -a "${audit_log}" >&2
            phase_event 'PHASE_FAIL dependency-audit legacy_npu_index_flat_path' || :
            return 1
            ;;
        1)
            ;;
        *)
            printf 'legacy backend grep failed while reading audit input (exit=%s)\n' "${fallback_status}" |
                tee -a "${audit_log}" >&2
            phase_event 'PHASE_FAIL dependency-audit legacy_backend_grep_read' || :
            return 1
            ;;
    esac
    printf 'ASCEND_FLAT_BACKEND_CHAIN=PASS\n' | tee -a "${audit_log}"
    "${GREP_BIN}" -HnEi \
        'cpu[[:space:]_-]*fallback|fallback[[:space:]_-]*cpu|fallback_to_cpu|fallbackToCpu' \
        "${static_audit_files[@]}" > "${RUN_DIR}/fallback.hits"
    fallback_status=$?
    case "${fallback_status}" in
        0)
            fallback_hits=$(<"${RUN_DIR}/fallback.hits")
            fallback_status=$?
            if (( fallback_status != 0 )); then
                printf 'static fallback match output could not be read\n' |
                    tee -a "${audit_log}" >&2
                phase_event 'PHASE_FAIL dependency-audit static_grep_output' || :
                return 1
            fi
            ;;
        1)
            fallback_hits=
            ;;
        *)
            printf 'static fallback grep failed while reading audit inputs (exit=%s)\n' "${fallback_status}" |
                tee -a "${audit_log}" >&2
            phase_event 'PHASE_FAIL dependency-audit static_grep_read' || :
            return 1
            ;;
    esac
    if [[ -n "${fallback_hits}" ]]; then
        printf 'explicit CPU fallback marker in ASCEND_FLAT backend path:\n%s\n' "${fallback_hits}" |
            tee -a "${audit_log}" >&2
        phase_event 'PHASE_FAIL dependency-audit cpu_fallback_marker' || :
        return 1
    fi

    # IndexFlat is retained in ascend_flat.cc only for the persisted Faiss
    # binary format. Its declaration and read/write/copy calls are allowed;
    # CPU search/add calls from CPU-named objects are computation fallbacks.
    "${GREP_BIN}" -HnEi \
        '([[:alnum:]_]*(cpu|fallback)[[:alnum:]_]*)[[:space:]]*(->|\.)[[:space:]]*(search|add)[[:space:]]*\(|IndexFlat[[:space:]]*::[[:space:]]*(search|add)[[:space:]]*\(' \
        "${cpu_compute_files[@]}" > "${RUN_DIR}/cpu-compute.hits"
    fallback_status=$?
    case "${fallback_status}" in
        0)
            cpu_compute_hits=$(<"${RUN_DIR}/cpu-compute.hits")
            fallback_status=$?
            if (( fallback_status != 0 )); then
                printf 'CPU compute match output could not be read\n' |
                    tee -a "${audit_log}" >&2
                phase_event 'PHASE_FAIL dependency-audit cpu_compute_output' || :
                return 1
            fi
            printf 'CPU IndexFlat search/add call found in ASCEND_FLAT runtime path:\n%s\n' "${cpu_compute_hits}" |
                tee -a "${audit_log}" >&2
            phase_event 'PHASE_FAIL dependency-audit cpu_index_compute_path' || :
            return 1
            ;;
        1)
            ;;
        *)
            printf 'CPU compute grep failed while reading audit input (exit=%s)\n' "${fallback_status}" |
                tee -a "${audit_log}" >&2
            phase_event 'PHASE_FAIL dependency-audit cpu_compute_read' || :
            return 1
            ;;
    esac
    printf 'FLAT_NPU_CPU_FALLBACK_STATIC_AUDIT=PASS\n' | tee -a "${audit_log}"
    phase_event 'AUDIT_PASS' || return 1
    return 0
}
