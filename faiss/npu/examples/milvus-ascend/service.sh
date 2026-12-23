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

set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "$SCRIPT_DIR/common.sh"

usage() { echo "用法：$0 start|status|stop [review.env]" >&2; exit 2; }
require_linux() { [[ "$(uname -s)" == Linux && -d /proc/1 ]] || fail '服务操作需要 Linux /proc 以核验进程。'; }
require_arm64() { require_linux; [[ "$(uname -m)" == aarch64 || "$(uname -m)" == arm64 ]] || fail '只有 Linux aarch64 可启动此示例服务。'; }
load_for_action() { load_config "$2"; [[ "$1" != start ]] || load_cann; }
configure_paths() {
    [[ "$SERVICE_RUN_ROOT" == /* && "$SERVICE_RUN_ROOT" != / && "$SERVICE_RUN_ROOT" != *[[:space:]]* ]] || fail 'SERVICE_RUN_ROOT 必须是无空白的绝对非根目录。'
    [[ "$SERVICE_RUN_ROOT" != *"/../"* && "$SERVICE_RUN_ROOT" != */.. && ! -L "$SERVICE_RUN_ROOT" ]] || fail 'SERVICE_RUN_ROOT 含父目录跳转或为符号链接。'
    PID_FILE="$SERVICE_RUN_ROOT/milvus.pid"; ETCD_DATA_DIR="$SERVICE_RUN_ROOT/data/etcd"; MILVUS_BIN="$MILVUS_SOURCE_DIR/bin/milvus"
}
expected_etcd_config() {
    printf 'listen-client-urls: http://127.0.0.1:%s\nadvertise-client-urls: http://127.0.0.1:%s\nlisten-peer-urls: http://127.0.0.1:%s\ninitial-advertise-peer-urls: http://127.0.0.1:%s\ninitial-cluster: default=http://127.0.0.1:%s\nquota-backend-bytes: 4294967296\nauto-compaction-mode: revision\nauto-compaction-retention: %s\n' "$ETCD_CLIENT_PORT" "$ETCD_CLIENT_PORT" "$ETCD_PEER_PORT" "$ETCD_PEER_PORT" "$ETCD_PEER_PORT" "'1000'"
}
assert_known_root() {
    local mode="${1:-strict}" owner="$SERVICE_RUN_ROOT/.faiss-milvus-ascend-example" path
    [[ "$mode" == strict || "$mode" == identity ]] || fail "未知 run root 检查模式：$mode"
    [[ -e "$SERVICE_RUN_ROOT" || -L "$SERVICE_RUN_ROOT" ]] || return 0
    [[ -d "$SERVICE_RUN_ROOT" && ! -L "$SERVICE_RUN_ROOT" ]] || fail 'run root 不是普通目录；拒绝使用。'
    [[ -f "$owner" && ! -L "$owner" && "$(<"$owner")" == faiss-milvus-ascend-example-v1 ]] || fail '已有 run root 无有效本示例标记；数据未改动。'
    [[ "$mode" == identity ]] && return 0
    for path in "$SERVICE_RUN_ROOT/data" "$SERVICE_RUN_ROOT/data/etcd" "$SERVICE_RUN_ROOT/data/local" "$SERVICE_RUN_ROOT/data/rocksmq"; do [[ -d "$path" && ! -L "$path" ]] || fail "run root 目录缺失或为符号链接：$path"; done
    path="$SERVICE_RUN_ROOT/embed-etcd.yaml"
    [[ -f "$path" && ! -L "$path" ]] || fail '缺少普通 embed-etcd.yaml；拒绝重建或覆盖。'
    cmp -s <(expected_etcd_config) "$path" || fail 'embed-etcd.yaml 有改动或端口不符；未覆盖，请人工核对。'
}
init_root_once() {
    assert_known_root strict
    if [[ ! -e "$SERVICE_RUN_ROOT" ]]; then
        umask 077; mkdir -p -- "$(dirname -- "$SERVICE_RUN_ROOT")"; mkdir -m 700 -- "$SERVICE_RUN_ROOT"
        mkdir -m 700 -- "$SERVICE_RUN_ROOT/data" "$SERVICE_RUN_ROOT/data/etcd" "$SERVICE_RUN_ROOT/data/local" "$SERVICE_RUN_ROOT/data/rocksmq"
        expected_etcd_config > "$SERVICE_RUN_ROOT/embed-etcd.yaml"
        printf '%s\n' faiss-milvus-ascend-example-v1 > "$SERVICE_RUN_ROOT/.faiss-milvus-ascend-example"
        echo "已初始化独立运行目录：$SERVICE_RUN_ROOT"
    fi
    assert_known_root strict
}
valid_ports() {
    python3 - "$MILVUS_PORT" "$METRICS_PORT" "$ETCD_CLIENT_PORT" "$ETCD_PEER_PORT" <<'PY'
import socket, sys
try:
    ports = [int(p) for p in sys.argv[1:]]
except ValueError:
    raise SystemExit("端口必须是整数")
if any(p < 1024 or p > 65535 for p in ports) or len(set(ports)) != len(ports):
    raise SystemExit("端口须为互不重复的 1024–65535")
for port in ports:
    with socket.socket() as sock:
        try:
            sock.bind(("0.0.0.0", port))
        except OSError as exc:
            raise SystemExit(f"端口 {port} 不可用：{exc}")
PY
}
find_run_pids() {
    local proc pid
    for proc in /proc/[0-9]*; do
        [[ -r "$proc/environ" ]] || continue
        pid="${proc##*/}"
        # Only Milvus with this executable and data directory is a managed service.
        if pid_is_ours "$pid"; then printf '%s\n' "$pid"; fi
    done
    return 0
}
pid_is_ours() {
    local pid="$1" proc_root="${2:-/proc}" expected actual
    [[ -d "$proc_root/$pid" && -r "$proc_root/$pid/environ" && -e "$proc_root/$pid/exe" ]] || return 1
    expected="$(readlink -f -- "$MILVUS_BIN")" || return 1
    actual="$(readlink -f -- "$proc_root/$pid/exe" 2>/dev/null)" || return 1
    [[ "$actual" == "$expected" ]] || return 1
    # Without -q, grep drains the proc pipe so pipefail does not mistake SIGPIPE for mismatch.
    tr '\0' '\n' < "$proc_root/$pid/environ" 2>/dev/null | grep -Fx -- "ETCD_DATA_DIR=$ETCD_DATA_DIR" >/dev/null
}
read_pid_file() {
    [[ -f "$PID_FILE" && ! -L "$PID_FILE" ]] || fail 'milvus.pid 不是普通文件；拒绝操作。'
    PID="$(<"$PID_FILE")"; [[ "$PID" =~ ^[1-9][0-9]*$ ]] || fail 'milvus.pid 内容无效；文件和数据均保留。'
}
refuse_active_without_pid() {
    local pids; pids="$(find_run_pids | tr '\n' ' ')"
    [[ -z "$pids" ]] || fail "检测到使用本任务 ETCD_DATA_DIR 的进程 PID ${pids}，但无 PID 文件；拒绝操作。"
}
health_ok() { curl --fail --silent --show-error --max-time 5 "$HEALTH_URL" >/dev/null; }
start_service() {
    require_arm64; load_for_action start "$ENV_FILE"; configure_paths
    [[ -x "$MILVUS_BIN" && -d "$MILVUS_SOURCE_DIR/configs" ]] || fail "找不到可执行 Milvus 或 configs：$MILVUS_SOURCE_DIR"
    command -v curl >/dev/null || fail "start 需要 curl 执行 healthz 检查。"
    export PROXY_PORT="$MILVUS_PORT" PROXY_IP=127.0.0.1 ROOTCOORD_IP=127.0.0.1 QUERYCOORD_IP=127.0.0.1 QUERYNODE_IP=127.0.0.1
    export INDEXNODE_IP=127.0.0.1 DATACOORD_IP=127.0.0.1 DATANODE_IP=127.0.0.1 STREAMINGNODE_IP=127.0.0.1
    export MILVUS_ADDR="127.0.0.1:$MILVUS_PORT" HEALTH_URL="http://127.0.0.1:$METRICS_PORT/healthz"
    export ETCD_CONFIG_PATH="$SERVICE_RUN_ROOT/embed-etcd.yaml" ETCD_DATA_DIR ETCD_USE_EMBED=true MILVUSCONF="$MILVUS_SOURCE_DIR/configs" ETCD_ENDPOINTS="127.0.0.1:$ETCD_CLIENT_PORT"
    export COMMON_STORAGETYPE=local LOCALSTORAGE_PATH="$SERVICE_RUN_ROOT/data/local" MQ_TYPE=rocksmq ROCKSMQ_PATH="$SERVICE_RUN_ROOT/data/rocksmq" LOG_LEVEL=info
    if [[ -e "$SERVICE_RUN_ROOT" || -L "$SERVICE_RUN_ROOT" ]]; then assert_known_root strict; fi
    if [[ -e "$PID_FILE" || -L "$PID_FILE" ]]; then
        read_pid_file; [[ -d "/proc/$PID" ]] || fail "stale PID ${PID}；文件和数据保留，请先人工核对。"
        pid_is_ours "$PID" || fail "PID $PID 的可执行文件或 ETCD_DATA_DIR 不匹配；拒绝启动。"
        fail "本任务服务已运行，PID=${PID}；不会重复启动。"
    fi
    refuse_active_without_pid; valid_ports || fail '端口检查失败；服务未启动。'; init_root_once
    local log_file="$SERVICE_RUN_ROOT/milvus.log"
    [[ ! -L "$log_file" && ( ! -e "$log_file" || -f "$log_file" ) ]] || fail 'milvus.log 不是普通文件；拒绝追加。'
    cd -- "$MILVUS_SOURCE_DIR"; nohup "$MILVUS_BIN" run standalone >> "$log_file" 2>&1 & PID=$!
    ( set -o noclobber; printf '%s\n' "$PID" > "$PID_FILE" ) || fail "已启动 PID=$PID 但无法创建 PID 文件；检查日志后人工处理。"
    for ((attempt=0; attempt<120; attempt++)); do
        [[ -d "/proc/$PID" ]] || fail "服务进程退出；检查 ${log_file}，数据保留。"
        pid_is_ours "$PID" && health_ok && break; sleep 1
    done
    pid_is_ours "$PID" && health_ok || fail "healthz 未就绪或 PID 身份不匹配；PID=${PID}，日志：$log_file"
    echo "服务已启动：PID=${PID}，gRPC=127.0.0.1:${MILVUS_PORT}，healthz=$HEALTH_URL"
    echo "提示：当前 Milvus metrics 端口 $METRICS_PORT 监听所有接口，需按既有网络策略限制访问。"
}
status_service() {
    require_linux; load_for_action status "$ENV_FILE"; configure_paths; export ETCD_DATA_DIR HEALTH_URL="http://127.0.0.1:$METRICS_PORT/healthz"
    if [[ -e "$SERVICE_RUN_ROOT" || -L "$SERVICE_RUN_ROOT" ]]; then assert_known_root identity; fi
    if [[ ! -e "$PID_FILE" && ! -L "$PID_FILE" ]]; then refuse_active_without_pid; echo '服务未运行（无 PID 文件）。'; return; fi
    read_pid_file
    [[ -d "/proc/$PID" ]] || { echo "stale PID=${PID}；未删除 PID 文件或数据。"; return; }
    pid_is_ours "$PID" || fail "PID $PID 的可执行文件或 ETCD_DATA_DIR 不匹配；未操作进程。"
    health_ok && echo "服务运行且 healthz 正常：PID=$PID" || fail "PID=$PID 仍在运行但 healthz 未就绪。"
}
stop_service() {
    require_linux; load_for_action stop "$ENV_FILE"; configure_paths; export ETCD_DATA_DIR
    if [[ -e "$SERVICE_RUN_ROOT" || -L "$SERVICE_RUN_ROOT" ]]; then assert_known_root identity; fi
    if [[ ! -e "$PID_FILE" && ! -L "$PID_FILE" ]]; then refuse_active_without_pid; echo '服务未运行（无 PID 文件）。'; return; fi
    read_pid_file
    [[ -d "/proc/$PID" ]] || { echo "stale PID=${PID}；未删除 PID 文件或数据。"; return; }
    pid_is_ours "$PID" || fail "PID $PID 的可执行文件或 ETCD_DATA_DIR 不匹配；未发送信号。"
    kill -TERM "$PID"
    for ((attempt=0; attempt<60; attempt++)); do [[ ! -d "/proc/$PID" ]] && break; sleep 1; done
    [[ ! -d "/proc/$PID" ]] || fail "PID=$PID 未在 60 秒内退出；没有发送 SIGKILL，数据保留。"
    [[ "$(<"$PID_FILE")" == "$PID" ]] || fail '服务已退出但 PID 文件发生变化；保留文件。'
    rm -- "$PID_FILE"; echo "服务已停止：PID=${PID}；数据目录和日志保留。"
}
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then (( $# >= 1 && $# <= 2 )) || usage; ACTION="$1"; ENV_FILE="${2:-}"; case "$ACTION" in start) start_service ;; status) status_service ;; stop) stop_service ;; *) usage ;; esac; fi
