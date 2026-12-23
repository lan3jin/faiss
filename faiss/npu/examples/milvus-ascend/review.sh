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

# Candidate native review entry for a configured Milvus source tree and an
# already-running native service.
#
# quick/default-full only fill missing Core/install/Go artifacts incrementally;
# they never run Conan/Proto/configure or start/restart/stop a service.
# Container NPU E2E is outside the required native acceptance scope and is
# never reported as PASS.

set -u
set -o pipefail

readonly EX_USAGE=64
readonly EX_NOT_RUN=78

ENV_FILE=
MODE=
PHASE=
RUN_DIR=
ACTIVE_CHILD_PID=
INTERRUPT_STATUS=
FINISHED=0
CURL_BIN=
CMAKE_BIN=
MAKE_BIN=
PKG_CONFIG_BIN=
LDD_BIN=
GREP_BIN=
CMAKE_BUILD_DIR=
CMAKE_CACHE=
CORE_BUILD_LIB=
INSTALL_LIB_DIR=
PKG_CONFIG_DIR=

NATIVE_MATRIX_EXPECTED_ROWS=
NATIVE_MATRIX_ROW_FACTORS=
FINAL_MARKER=

usage() {
    cat <<'EOF'
Usage:
  review.sh quick --env PATH
  review.sh full --env PATH
  review.sh full --env PATH --phase native-matrix
  review.sh full --env PATH --phase docker-e2e

Compatibility:
  review.sh --env PATH quick
  review.sh --env PATH full
  review.sh --env PATH full --phase native-matrix
  review.sh --env PATH full --phase docker-e2e

quick reuses the configured native tree, fills only missing build/install/Go
artifacts, audits the resulting dependencies, and runs the existing native
lifecycle test. full without a phase runs that quick path followed by the
complete C3 correctness matrix and C4 performance matrix. An explicit
--phase native-matrix runs only C3 then C4 (with the same fixed parameters as
the established matrix path). Neither native path requires Docker. Local
Docker basic checks are recorded separately; container NPU E2E is NOT_RUN and
is not required for this acceptance. An explicit --phase docker-e2e request
returns NOT_RUN (exit 78).
EOF
}

usage_error() {
    printf '[review] invalid arguments or configuration: %s\n' "$1" >&2
    usage >&2
    exit "$EX_USAGE"
}

phase_event() {
    if [[ -n "${RUN_DIR}" ]]; then
        printf '%s %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*" >> "${RUN_DIR}/phase.log"
    fi
}

write_finish() {
    local status="$1"
    local finished_at
    local write_status

    if (( FINISHED != 0 )); then
        return 0
    fi
    finished_at=$(date -u '+%Y-%m-%dT%H:%M:%SZ')
    printf '%s\n' "$finished_at" > "${RUN_DIR}/exit.txt"
    write_status=$?
    if (( write_status != 0 )); then
        return "$write_status"
    fi
    printf '%s\n' "$status" > "${RUN_DIR}/exit.status"
    write_status=$?
    if (( write_status != 0 )); then
        return "$write_status"
    fi
    FINISHED=1
    return 0
}

write_status() {
    local status_text="$1"
    local write_status

    printf '%s\n' "$status_text" > "${RUN_DIR}/status.txt"
    write_status=$?
    return "$write_status"
}

finish_not_run() {
    local reason="$1"
    local record_status
    local status_write_status
    local finish_write_status

    if [[ -n "${INTERRUPT_STATUS}" ]]; then
        finish_failure "$INTERRUPT_STATUS" "signal received before NOT_RUN result (${reason})"
    fi
    phase_event "NOT_RUN ${reason}"
    record_status=$?
    write_status "NOT_RUN"
    status_write_status=$?
    write_finish "$EX_NOT_RUN"
    finish_write_status=$?
    if (( record_status != 0 || status_write_status != 0 || finish_write_status != 0 )); then
        printf '[review] NOT_RUN: %s; result recording failed\n' "$reason" >&2
        exit 1
    fi
    printf '[review] NOT_RUN: %s\n' "$reason"
    exit "$EX_NOT_RUN"
}

finish_failure() {
    local status="$1"
    local reason="$2"
    local active_pid
    local record_status
    local status_write_status
    local finish_write_status

    if (( status == 0 )); then
        status=1
    fi
    if [[ -n "${ACTIVE_CHILD_PID}" ]]; then
        active_pid="${ACTIVE_CHILD_PID}"
        # A phase that could not reap its direct child must still leave no
        # direct child behind when the wrapper exits.  This is deliberately
        # scoped to the child handle only; descendants of a build tool are not
        # claimed to be terminated here.
        kill -KILL "${active_pid}" 2>/dev/null || :
        wait "${active_pid}" >/dev/null 2>&1 || :
        phase_event "CHILD_CLEANUP_FAILURE pid=${active_pid} direct_only=1" || :
        ACTIVE_CHILD_PID=
    fi
    phase_event "RUN_FAIL exit=${status} ${reason}"
    record_status=$?
    write_status "FAIL"
    status_write_status=$?
    write_finish "$status"
    finish_write_status=$?
    if (( record_status != 0 || status_write_status != 0 || finish_write_status != 0 )); then
        if [[ -n "${FINAL_MARKER}" ]]; then
            rm -f -- "${FINAL_MARKER}"
        fi
        printf '[review] FAIL: %s; result recording failed (exit=%s)\n' "$reason" "$status" >&2
        exit 1
    fi
    if [[ -n "${FINAL_MARKER}" ]]; then
        rm -f -- "${FINAL_MARKER}"
    fi
    printf '[review] FAIL: %s (exit=%s)\n' "$reason" "$status" >&2
    exit "$status"
}

finish_success() {
    local marker="$1"
    local record_status

    FINAL_MARKER="${RUN_DIR}/${marker}"

    if [[ -n "${ACTIVE_CHILD_PID}" ]]; then
        finish_failure 1 'final marker requested while a test child is still active'
    fi

    # No child is running at this point.  Ignore signals only for this final
    # record-writing critical section so a late signal cannot leave a false
    # pass.  Signals received before this trap keep their mapped status.
    trap '' TERM INT HUP
    if [[ -n "${INTERRUPT_STATUS}" ]]; then
        finish_failure "$INTERRUPT_STATUS" 'signal received before final marker'
    fi
    phase_event "${marker}"
    record_status=$?
    if (( record_status != 0 )); then
        finish_failure 1 'cannot write final phase log'
    fi
    write_status "$marker"
    record_status=$?
    if (( record_status != 0 )); then
        finish_failure 1 'cannot write final status record'
    fi
    printf '%s\n' \
        "native_result=${marker}" \
        'local_docker_basic=NOT_RUN_IN_THIS_COMMAND; recorded separately' \
        'container_npu_e2e=NOT_RUN; environment limitation; not required for this acceptance' \
        'delivery_readiness=NOT_EVALUATED; requires separate artifact review' \
        > "${RUN_DIR}/summary.txt"
    record_status=$?
    if (( record_status != 0 )); then
        finish_failure 1 'cannot write acceptance scope summary'
    fi
    printf '%s\n' "$marker" > "${FINAL_MARKER}"
    record_status=$?
    if (( record_status != 0 )); then
        finish_failure 1 'cannot write final marker file'
    fi
    write_finish 0
    record_status=$?
    if (( record_status != 0 )); then
        finish_failure 1 'cannot write final exit record'
    fi
    printf '[review] PASS: %s\n' "$marker"
    exit 0
}

handle_signal() {
    local status="$1"
    local signal_name="$2"

    if [[ -z "${INTERRUPT_STATUS}" ]]; then
        INTERRUPT_STATUS="$status"
        phase_event "SIGNAL ${signal_name} exit=${status}"
        if [[ -n "${ACTIVE_CHILD_PID}" ]]; then
            kill "-${signal_name}" "${ACTIVE_CHILD_PID}"
            # A child may have exited between wait and this handler.  Its
            # status is still resolved by the direct wait below.
            kill_status=$?
            : "$kill_status"
            if [[ "${signal_name}" != 'TERM' ]]; then
                # Non-interactive children can inherit an ignored INT/HUP
                # disposition.  TERM is a bounded fallback for this same
                # test child only; the wrapper still reports the original
                # signal-specific status.
                kill -TERM "${ACTIVE_CHILD_PID}"
                kill_status=$?
                : "$kill_status"
            fi
        fi
    fi
}

wait_for_child_after_signal() {
    local pid="$1"
    local initial_status="$2"
    local phase_name="$3"
    local child_state
    local attempt=0

    if [[ -z "${INTERRUPT_STATUS}" ]]; then
        return "${initial_status}"
    fi

    # Bash wait may return as soon as the wrapper trap runs.  Keep the direct
    # child handle live until that child is reaped; this does not claim to
    # terminate descendants created by a build tool.
    while (( attempt < 150 )); do
        child_state=$(ps -o stat= -p "${pid}" 2>/dev/null | tr -d '[:space:]')
        if [[ -z "${child_state}" ]]; then
            wait "${pid}" >/dev/null 2>&1 || :
            phase_event "CHILD_EXITED ${phase_name} pid=${pid} direct_only=1" || :
            return "${INTERRUPT_STATUS}"
        fi
        if [[ "${child_state}" == Z* ]]; then
            wait "${pid}" >/dev/null 2>&1
            phase_event "CHILD_REAPED ${phase_name} pid=${pid} direct_only=1" || :
            return "${INTERRUPT_STATUS}"
        fi
        sleep 0.1
        attempt=$((attempt + 1))
    done

    phase_event "CHILD_REMAINS ${phase_name} pid=${pid} direct_only=1" || :
    return 1
}

parse_args() {
    local mode_first=0
    local env_seen=0
    local phase_seen=0

    ENV_FILE=
    MODE=
    PHASE=

    if (( $# == 0 )); then
        usage_error "expected a mode and --env PATH"
    fi

    # The documented mode-first form is canonical.  Keep the established
    # --env PATH MODE form as an explicit compatibility layout; do not accept
    # arbitrary positional permutations that could hide a mistyped option.
    case "${1-}" in
        quick|full)
            mode_first=1
            MODE="$1"
            shift
            ;;
        --env)
            ;;
        *)
            usage_error "first argument must be quick, full, or --env"
            ;;
    esac

    if [[ "${1-}" != "--env" ]]; then
        if (( mode_first != 0 )); then
            usage_error "mode-first form requires --env PATH"
        fi
        usage_error "legacy form must begin with --env PATH"
    fi
    if (( env_seen != 0 )); then
        usage_error "duplicate --env"
    fi
    env_seen=1
    shift
    if (( $# == 0 )); then
        usage_error "--env requires PATH"
    fi
    case "${1-}" in
        --*|quick|full)
            usage_error "--env requires PATH"
            ;;
    esac
    ENV_FILE="$1"
    shift

    if (( mode_first == 0 )); then
        if (( $# == 0 )); then
            usage_error "legacy form requires a mode after --env PATH"
        fi
        case "${1-}" in
            quick|full)
                MODE="$1"
                shift
                ;;
            --env)
                usage_error "duplicate --env"
                ;;
            --phase)
                usage_error "legacy form requires a mode after --env PATH"
                ;;
            *)
                usage_error "unknown mode: ${1-}"
                ;;
        esac
    fi

    while (( $# > 0 )); do
        case "$1" in
            --env)
                usage_error "duplicate --env"
                ;;
            --phase)
                if (( phase_seen != 0 )); then
                    usage_error "duplicate --phase"
                fi
                phase_seen=1
                shift
                if (( $# == 0 )); then
                    usage_error "--phase requires a value"
                fi
                case "${1-}" in
                    --*|quick|full)
                        usage_error "--phase requires a value"
                        ;;
                esac
                PHASE="$1"
                shift
                ;;
            quick|full)
                usage_error "mode specified more than once"
                ;;
            *)
                usage_error "unknown option or argument: $1"
                ;;
        esac
    done

    if [[ "${MODE}" == "quick" ]]; then
        if (( phase_seen != 0 )); then
            usage_error "quick does not accept --phase"
        fi
        PHASE="quick"
    else
        if (( phase_seen == 0 )); then
            PHASE="all"
        else
            case "${PHASE}" in
                native-matrix|docker-e2e) ;;
                *) usage_error "unknown full phase: ${PHASE}" ;;
            esac
        fi
    fi

    if [[ -z "${ENV_FILE}" || ! -f "${ENV_FILE}" ]]; then
        usage_error "environment file does not exist: ${ENV_FILE}"
    fi
}

load_config() {
    local source_status
    local config_error=0
    local selected_mode="${MODE}"
    local selected_phase="${PHASE}"
    local name
    local value
    local resolved
    local command_status
    local mkdir_status
    local jobs_number
    local go_dir

    # The env file is an explicitly user-selected trusted shell file.  Keep
    # this source boundary visible; do not source any unselected helper.
    . "${ENV_FILE}"
    source_status=$?
    if (( source_status != 0 )); then
        usage_error "could not source environment file"
    fi
    MODE="${selected_mode}"
    PHASE="${selected_phase}"

    for name in MILVUS_SOURCE_DIR GO_BIN MILVUS_ADDR HEALTH_URL RESULTS_DIR DEPENDENCY_MODE; do
        value="${!name-}"
        if [[ -z "${value}" ]]; then
            printf '[review] missing required setting: %s\n' "$name" >&2
            config_error=1
        fi
    done

    BUILD_JOBS="${BUILD_JOBS:-16}"
    if [[ ! "${BUILD_JOBS}" =~ ^[0-9]+$ ]]; then
        printf '[review] BUILD_JOBS must be an integer from 8 to 32: %s\n' "${BUILD_JOBS}" >&2
        config_error=1
    else
        jobs_number=$((10#${BUILD_JOBS}))
        if (( jobs_number < 8 || jobs_number > 32 )); then
            printf '[review] BUILD_JOBS must be an integer from 8 to 32: %s\n' "${BUILD_JOBS}" >&2
            config_error=1
        fi
    fi

    case "${DEPENDENCY_MODE-}" in
        download)
            if [[ -z "${GOPROXY-}" ]]; then
                GOPROXY='https://goproxy.cn,direct'
            fi
            export GOPROXY
            ;;
        preloaded)
            GOPROXY='off'
            export GOPROXY
            ;;
        *)
            printf '[review] DEPENDENCY_MODE must be download or preloaded: %s\n' "${DEPENDENCY_MODE-}" >&2
            config_error=1
            ;;
    esac

    if [[ "${GO_BIN-}" == */* ]]; then
        if [[ ! -x "${GO_BIN}" ]]; then
            printf '[review] GO_BIN is not executable: %s\n' "${GO_BIN}" >&2
            config_error=1
        else
            GO_BIN=$(resolve_tool_path "${GO_BIN}")
            command_status=$?
            if (( command_status != 0 )) || [[ -z "${GO_BIN}" ]]; then
                printf '[review] GO_BIN could not be resolved\n' >&2
                config_error=1
            fi
        fi
    else
        resolved=$(command -v "${GO_BIN-}" 2>/dev/null)
        command_status=$?
        if (( command_status != 0 )); then
            printf '[review] GO_BIN is not executable: %s\n' "${GO_BIN-}" >&2
            config_error=1
        elif [[ -z "${resolved}" ]]; then
            printf '[review] GO_BIN is not executable: %s\n' "${GO_BIN-}" >&2
            config_error=1
        else
            GO_BIN="${resolved}"
        fi
    fi

    CURL_BIN=$(command -v curl 2>/dev/null)
    command_status=$?
    if (( command_status != 0 )); then
        printf '[review] curl is required for the health check\n' >&2
        config_error=1
    elif [[ -z "${CURL_BIN}" ]]; then
        printf '[review] curl is required for the health check\n' >&2
        config_error=1
    fi

    if (( config_error != 0 )); then
        usage_error "required settings are invalid"
    fi

    if [[ -e "${RESULTS_DIR}" && ! -d "${RESULTS_DIR}" ]]; then
        usage_error "RESULTS_DIR is not a directory: ${RESULTS_DIR}"
    fi
    mkdir -p -- "${RESULTS_DIR}"
    mkdir_status=$?
    if (( mkdir_status != 0 )); then
        usage_error "cannot create RESULTS_DIR: ${RESULTS_DIR}"
    fi

    export MILVUS_SOURCE_DIR GO_BIN MILVUS_ADDR HEALTH_URL RESULTS_DIR DEPENDENCY_MODE BUILD_JOBS
    export GOTOOLCHAIN='local'
    export GO111MODULE='on'
    export MILVUS_ASCEND_ST='1'
    # Let GO_BIN select its own matching toolchain; an inherited GOROOT from a
    # different Go installation can otherwise contaminate the selected binary.
    unset GOROOT
    go_dir=$(CDPATH= cd -- "$(dirname -- "${GO_BIN}")" && pwd -P)
    command_status=$?
    if (( command_status != 0 )) || [[ -z "${go_dir}" ]]; then
        usage_error "cannot resolve the GO_BIN directory: ${GO_BIN}"
    fi
    # Put the selected toolchain first even when the caller's PATH already
    # contains another Go installation later in the list.
    PATH="${go_dir}:${PATH-}"
    export PATH
    if [[ -n "${GOPATH-}" ]]; then
        export GOPATH
    fi
    if [[ -n "${GOCACHE-}" ]]; then
        export GOCACHE
    fi
    for name in GOENV CARGO_HOME RUSTUP_HOME CARGO_TARGET_DIR LD_LIBRARY_PATH PKG_CONFIG_PATH; do
        if [[ -n "${!name-}" ]]; then
            export "${name}"
        fi
    done
}

start_run() {
    local mktemp_status
    local started_at

    RUN_DIR=$(mktemp -d "${RESULTS_DIR}/review.XXXXXX")
    mktemp_status=$?
    if (( mktemp_status != 0 )); then
        printf '[review] cannot create a run directory below RESULTS_DIR\n' >&2
        exit 1
    elif [[ -z "${RUN_DIR}" ]]; then
        printf '[review] cannot create a run directory below RESULTS_DIR\n' >&2
        exit 1
    fi

    started_at=$(date -u '+%Y-%m-%dT%H:%M:%SZ')
    printf '[review] RUN_DIR=%s\n' "${RUN_DIR}"
    printf '%s\n' "${started_at}" > "${RUN_DIR}/start.txt"
    if (( $? != 0 )); then
        printf '[review] cannot write run start record\n' >&2
        exit 1
    fi
    : > "${RUN_DIR}/go.stdout"
    if (( $? != 0 )); then
        printf '[review] cannot create aggregate Go output record\n' >&2
        exit 1
    fi
    : > "${RUN_DIR}/commands.stdout"
    if (( $? != 0 )); then
        printf '[review] cannot create aggregate command output record\n' >&2
        exit 1
    fi
    printf '%s\n' "mode=${MODE} phase=${PHASE}" > "${RUN_DIR}/phase.log"
    if (( $? != 0 )); then
        printf '[review] cannot write phase log\n' >&2
        exit 1
    fi
    phase_event "RUN_START"
    if (( $? != 0 )); then
        printf '[review] cannot write run start phase\n' >&2
        exit 1
    fi

    trap 'handle_signal 143 TERM' TERM
    trap 'handle_signal 130 INT' INT
    trap 'handle_signal 129 HUP' HUP
}

run_command_phase() {
    local phase_name="$1"
    local output_file="$2"
    local child_pid
    local command_status
    local append_status

    shift 2
    phase_event "PHASE_START ${phase_name} command=$*" || return 1
    : > "${output_file}"
    command_status=$?
    if (( command_status != 0 )); then
        phase_event "PHASE_FAIL ${phase_name} cannot create output" || :
        return 1
    fi
    if [[ -n "${INTERRUPT_STATUS}" ]]; then
        phase_event "PHASE_ABORT ${phase_name} signal_exit=${INTERRUPT_STATUS} before launch" || :
        return "${INTERRUPT_STATUS}"
    fi
    "$@" > "${output_file}" 2>&1 &
    child_pid=$!
    ACTIVE_CHILD_PID="${child_pid}"
    wait "${child_pid}"
    command_status=$?
    if [[ -n "${INTERRUPT_STATUS}" ]]; then
        wait_for_child_after_signal "${child_pid}" "${command_status}" "${phase_name}"
        command_status=$?
        if (( command_status != INTERRUPT_STATUS )); then
            phase_event "PHASE_FAIL ${phase_name} direct child was not reaped" || :
            return "${command_status:-1}"
        fi
    fi
    ACTIVE_CHILD_PID=

    cat "${output_file}" >> "${RUN_DIR}/commands.stdout"
    append_status=$?
    if (( append_status != 0 )); then
        phase_event "PHASE_FAIL ${phase_name} cannot preserve command output" || :
        return 1
    fi
    if [[ -n "${INTERRUPT_STATUS}" ]]; then
        phase_event "PHASE_ABORT ${phase_name} signal_exit=${INTERRUPT_STATUS}" || :
        return "${INTERRUPT_STATUS}"
    fi
    if (( command_status != 0 )); then
        phase_event "PHASE_FAIL ${phase_name} command_exit=${command_status}" || :
        return "${command_status}"
    fi
    phase_event "PHASE_PASS ${phase_name}" || return 1
    return 0
}

validate_go_output() {
    local output_file="$1"
    local phase_name="$2"
    local go_pass_status
    local go_skip_status
    local no_tests_status
    local lifecycle_status

    # A package PASS line is required.  A zero exit alone is insufficient:
    # this rejects a selected test that only skipped behind a flag.
    grep -Eq '(^|[[:space:]])PASS([[:space:]]|$)' "${output_file}"
    go_pass_status=$?
    if (( go_pass_status != 0 )); then
        return 1
    fi

    grep -Eiq 'no tests to run' "${output_file}"
    no_tests_status=$?
    if (( no_tests_status == 0 || no_tests_status > 1 )); then
        return 1
    fi

    grep -Eiq '(^|[^[:alpha:]])skip([^[:alpha:]]|$)' "${output_file}"
    go_skip_status=$?
    if (( go_skip_status == 0 )); then
        return 1
    fi
    if [[ "${phase_name}" == 'quick' ]]; then
        grep -Fq -- '--- PASS: TestAscendFlatLifecycle' "${output_file}"
        lifecycle_status=$?
        if (( lifecycle_status != 0 )); then
            return 1
        fi
    fi
    return 0
}

count_rows() {
    local output_file="$1"
    local marker="$2"
    awk -v token="${marker}" 'index($0, token " ") > 0 { count++ } END { print count + 0 }' "${output_file}"
}

run_go_phase() {
    local phase_name="$1"
    local timeout_value="$2"
    local test_pattern="$3"
    local package_name="$4"
    local row_marker="$5"
    local expected_rows="${6-}"
    local row_factors="${7-}"
    local output_file="${RUN_DIR}/${phase_name}.go.stdout"
    local child_pid
    local go_status
    local append_status
    local validation_status
    local rows

    phase_event "PHASE_START ${phase_name} timeout=${timeout_value} package=${package_name}" || return 1
    printf '%s\n' "${phase_name} timeout=${timeout_value} pattern=${test_pattern} package=${package_name} jobs=${BUILD_JOBS}" >> "${RUN_DIR}/phase.log"
    if (( $? != 0 )); then
        return 1
    fi
    : > "${output_file}"
    if (( $? != 0 )); then
        phase_event "PHASE_FAIL ${phase_name} cannot create output" || :
        return 1
    fi

    if [[ -n "${INTERRUPT_STATUS}" ]]; then
        phase_event "PHASE_ABORT ${phase_name} signal_exit=${INTERRUPT_STATUS} before launch" || :
        return "${INTERRUPT_STATUS}"
    fi

    # Keep the external command and wait separate.  This makes the child
    # status explicit and lets signal traps map TERM/INT/HUP without touching
    # the already-running Milvus service.
    "${GO_BIN}" test -v -count=1 -timeout="${timeout_value}" -run "${test_pattern}" -p "${BUILD_JOBS}" -mod=readonly "${package_name}" > "${output_file}" 2>&1 &
    child_pid=$!
    ACTIVE_CHILD_PID="${child_pid}"
    wait "${child_pid}"
    go_status=$?
    if [[ -n "${INTERRUPT_STATUS}" ]]; then
        wait_for_child_after_signal "${child_pid}" "${go_status}" "${phase_name}"
        go_status=$?
        if (( go_status != INTERRUPT_STATUS )); then
            phase_event "PHASE_FAIL ${phase_name} direct child was not reaped" || :
            return "${go_status:-1}"
        fi
    fi
    ACTIVE_CHILD_PID=

    cat "${output_file}" >> "${RUN_DIR}/go.stdout"
    append_status=$?
    if (( append_status != 0 )); then
        phase_event "PHASE_FAIL ${phase_name} cannot preserve raw Go output" || :
        return 1
    fi

    if [[ -n "${INTERRUPT_STATUS}" ]]; then
        phase_event "PHASE_ABORT ${phase_name} signal_exit=${INTERRUPT_STATUS}" || :
        return "${INTERRUPT_STATUS}"
    fi

    if (( go_status != 0 )); then
        phase_event "PHASE_FAIL ${phase_name} go_exit=${go_status}" || :
        return "${go_status}"
    fi

    validate_go_output "${output_file}" "${phase_name}"
    validation_status=$?
    if (( validation_status != 0 )); then
        phase_event "PHASE_FAIL ${phase_name} missing selected Go PASS, selected test skipped, or no tests ran" || :
        return 1
    fi

    if [[ -n "${row_marker}" ]]; then
        rows=$(count_rows "${output_file}" "${row_marker}")
        if [[ "${rows}" != "${expected_rows}" ]]; then
            phase_event "PHASE_FAIL ${phase_name} ${row_marker}_ROWS=${rows} expected=${expected_rows} ${row_factors}" || :
            return 1
        fi
        phase_event "PHASE_ROWS_OK ${phase_name} marker=${row_marker} rows=${rows}" || return 1
    fi

    phase_event "PHASE_PASS ${phase_name}" || return 1
    return 0
}

configure_native_matrix() {
    local dims=(64 128 256 512 768 1024)
    local batch_first=1
    local batch_last=128
    # Both Go matrix tests emit one row for each dimension, batch, and L2/IP combination.
    local metrics=(L2 IP)
    local dims_csv
    local metrics_csv
    local batches="${batch_first}-${batch_last}"
    local dim_count="${#dims[@]}"
    local batch_count=$((batch_last - batch_first + 1))
    local metric_count="${#metrics[@]}"

    dims_csv=$(IFS=,; printf '%s' "${dims[*]}")
    metrics_csv=$(IFS=,; printf '%s' "${metrics[*]}")
    NATIVE_MATRIX_EXPECTED_ROWS=$((dim_count * batch_count * metric_count))
    NATIVE_MATRIX_ROW_FACTORS="dim_count=${dim_count} batch_count=${batch_count} metric_count=${metric_count} metrics=${metrics_csv}"

    export MILVUS_ASCEND_ST_NB='5000'
    export MILVUS_ASCEND_ST_DIMS="${dims_csv}"
    export MILVUS_ASCEND_ST_BATCHES="${batches}"
    export MILVUS_ASCEND_PERF_NB='100000'
    export MILVUS_ASCEND_PERF_DIMS="${dims_csv}"
    export MILVUS_ASCEND_PERF_BATCHES="${batches}"
    export MILVUS_ASCEND_PERF_WARMUPS='2'
    export MILVUS_ASCEND_PERF_REPEATS='4'
    export MILVUS_ASCEND_PERF_MIN_SPEEDUP='1'
    phase_event "NATIVE_MATRIX_CONFIG dims=${dims_csv} batches=${batches}" \
        "c3_nb=${MILVUS_ASCEND_ST_NB} c4_nb=${MILVUS_ASCEND_PERF_NB}" \
        "warmups=${MILVUS_ASCEND_PERF_WARMUPS} repeats=${MILVUS_ASCEND_PERF_REPEATS} min_speedup=${MILVUS_ASCEND_PERF_MIN_SPEEDUP}" \
        "expected_rows=${NATIVE_MATRIX_EXPECTED_ROWS} ${NATIVE_MATRIX_ROW_FACTORS}"
}

run_quick() {
    local quick_status

    phase_event 'QUICK_SCOPE existing-native-service-only incremental-preparation=ENABLED service-lifecycle=REUSED' || return 1
    cd "${MILVUS_SOURCE_DIR}/tests/go_client"
    quick_status=$?
    if (( quick_status != 0 )); then
        return "${EX_NOT_RUN}"
    fi

    run_go_phase quick 30m '^TestAscendFlatLifecycle$' './ascend/interface_test' ''
    quick_status=$?
    if (( quick_status != 0 )); then
        return "${quick_status}"
    fi
    phase_event 'QUICK_PASS lifecycle' || return 1
    return 0
}

run_native_matrix() {
    local c3_status
    local c4_status

    configure_native_matrix || return 1
    cd "${MILVUS_SOURCE_DIR}/tests/go_client"
    c3_status=$?
    if (( c3_status != 0 )); then
        return "${EX_NOT_RUN}"
    fi

    run_go_phase c3 4h '^TestAscendFlatSelfRecall$' './ascend/interface_test' 'ASCEND_FLAT_ST' \
        "${NATIVE_MATRIX_EXPECTED_ROWS}" "${NATIVE_MATRIX_ROW_FACTORS}"
    c3_status=$?
    if (( c3_status != 0 )); then
        phase_event 'MATRIX_ABORT C3 failed; C4 was not started' || :
        return "${c3_status}"
    fi

    run_go_phase c4 24h '^TestAscendFlatServiceCPUOverNPUPerf$' './ascend/perf_test' 'ASCEND_FLAT_SERVICE_PERF' \
        "${NATIVE_MATRIX_EXPECTED_ROWS}" "${NATIVE_MATRIX_ROW_FACTORS}"
    c4_status=$?
    if (( c4_status != 0 )); then
        return "${c4_status}"
    fi

    phase_event 'MATRIX_PASS c3+c4' || return 1
    return 0
}

main() {
    local preparation_status
    local audit_status
    local health_status
    local quick_status
    local matrix_status

    parse_args "$@"
    load_config
    start_run

    if [[ "${MODE}" == 'full' && "${PHASE}" == 'docker-e2e' ]]; then
        finish_not_run 'Docker E2E is not connected and is not required for this acceptance; an explicit request cannot be reported as PASS'
    fi

    if [[ "${MODE}" == 'full' && "${PHASE}" == 'native-matrix' ]]; then
        # Keep the established matrix-only entry compatible with the minimal
        # review.env used by the already completed native matrix.  Incremental
        # preparation and the dependency audit belong to quick/default-full.
        check_existing_native_tree
        preparation_status=$?
        if (( preparation_status == EX_NOT_RUN )); then
            finish_not_run 'existing native matrix artifacts are missing'
        elif (( preparation_status != 0 )); then
            finish_failure "${preparation_status}" 'native matrix prerequisite check failed'
        fi
    else
        check_prepared_tree
        preparation_status=$?
        if (( preparation_status == EX_NOT_RUN )); then
            finish_not_run 'prepared native tree prerequisites are missing or do not match CMakeCache'
        elif (( preparation_status != 0 )); then
            finish_failure "${preparation_status}" 'incremental native preparation failed'
        fi

        run_dependency_audit
        audit_status=$?
        if (( audit_status == EX_NOT_RUN )); then
            finish_not_run 'native dependency audit prerequisites are missing'
        elif (( audit_status != 0 )); then
            finish_failure "${audit_status}" 'native dependency audit failed'
        fi
    fi

    check_health
    health_status=$?
    if (( health_status != 0 )); then
        finish_failure "${health_status}" 'health check result could not be recorded'
    fi

    if [[ -n "${INTERRUPT_STATUS}" ]]; then
        finish_failure "$INTERRUPT_STATUS" 'signal received before test phase'
    fi

    if [[ "${MODE}" == 'quick' ]]; then
        run_quick
        quick_status=$?
        if (( quick_status == EX_NOT_RUN )); then
            finish_not_run 'native lifecycle prerequisites are missing'
        elif (( quick_status != 0 )); then
            finish_failure "${quick_status}" 'native lifecycle quick phase failed'
        fi
        finish_success 'NATIVE_LIFECYCLE_PASS'
    elif [[ "${PHASE}" == 'native-matrix' ]]; then
        run_native_matrix
        matrix_status=$?
        if (( matrix_status == EX_NOT_RUN )); then
            finish_not_run 'native matrix prerequisites are missing'
        elif (( matrix_status != 0 )); then
            finish_failure "${matrix_status}" 'native C3/C4 matrix failed'
        fi
        finish_success 'NATIVE_MATRIX_PASS'
    else
        # The default full path is the only path that composes quick lifecycle
        # coverage with the established C3 then C4 matrix.  The explicit
        # native-matrix phase above intentionally does not run quick again.
        run_quick
        quick_status=$?
        if (( quick_status == EX_NOT_RUN )); then
            finish_not_run 'native lifecycle prerequisites are missing'
        elif (( quick_status != 0 )); then
            finish_failure "${quick_status}" 'native lifecycle quick phase failed; C3/C4 were not started'
        fi
        run_native_matrix
        matrix_status=$?
        if (( matrix_status == EX_NOT_RUN )); then
            finish_not_run 'native matrix prerequisites are missing'
        elif (( matrix_status != 0 )); then
            finish_failure "${matrix_status}" 'native C3/C4 matrix failed'
        fi
        finish_success 'NATIVE_FULL_PASS'
    fi
}

REVIEW_SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
script_dir_status=$?
if (( script_dir_status != 0 )) || [[ -z "${REVIEW_SCRIPT_DIR}" || ! -r "${REVIEW_SCRIPT_DIR}/review-native.sh" ]]; then
    printf "[review] required native helper is missing or unreadable\n" >&2
    exit 1
fi
if ! . "${REVIEW_SCRIPT_DIR}/review-native.sh"; then
    printf '[review] failed to load native helper\n' >&2
    exit 1
fi

main "$@"
