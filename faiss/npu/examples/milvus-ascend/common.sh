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

# Shared environment loading only. Sourcing this file starts no services.
EXAMPLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)" || return 1

fail() { printf '错误：%s\n' "$*" >&2; exit 1; }

load_config() {
    CONFIG_FILE="${1:-$EXAMPLE_DIR/review.env}"
    [[ -f "$CONFIG_FILE" ]] || fail "先复制 review.env.example 为 review.env，再填写工作目录和 CANN 路径。"
    local config_parent config_name="${CONFIG_FILE##*/}"
    config_parent="$(CDPATH= cd -- "$(dirname -- "$CONFIG_FILE")" && pwd -P)" || exit 1
    CONFIG_FILE="$config_parent/$config_name"
    # This is the user's trusted shell configuration, not a data parser.
    source "$CONFIG_FILE"
    local faiss_root
    faiss_root="$(CDPATH= cd -- "$EXAMPLE_DIR/../../../.." && pwd -P)" || exit 1
    : "${FAISS_NPU_SOURCE_DIR:=$faiss_root}"
    [[ "$FAISS_NPU_SOURCE_DIR" = /* && "$FAISS_NPU_SOURCE_DIR" -ef "$faiss_root" ]] || fail 'FAISS_NPU_SOURCE_DIR 必须指向本示例所在的 Faiss 源码目录，且使用绝对路径。'
    export FAISS_NPU_SOURCE_DIR="$faiss_root"
    : "${WORK_ROOT:?}" "${MILVUS_SOURCE_DIR:?}" "${KNOWHERE_SOURCE_DIR:?}"
    [[ -n "${CANN_ROOT:-}" ]] || fail 'CANN_ROOT 不能为空。'
    [[ -n "${CANN_ENV_SCRIPT:-}" ]] || fail 'CANN_ENV_SCRIPT 不能为空。'
    [[ -n "${RESULTS_DIR:-}" ]] || fail 'RESULTS_DIR 不能为空。'
    [[ -n "${CUSTOM_OPP_ROOT:-}" ]] || fail 'CUSTOM_OPP_ROOT 不能为空。'
    [[ -n "${SERVICE_RUN_ROOT:-}" ]] || fail 'SERVICE_RUN_ROOT 不能为空。'
    [[ "$WORK_ROOT" != / ]] || fail 'WORK_ROOT 必须是专用目录的绝对路径。'
    local path_name path_value
    for path_name in WORK_ROOT MILVUS_SOURCE_DIR KNOWHERE_SOURCE_DIR FAISS_NPU_SOURCE_DIR CANN_ROOT CANN_ENV_SCRIPT RESULTS_DIR CUSTOM_OPP_ROOT SERVICE_RUN_ROOT; do
        path_value="${!path_name}"
        [[ "$path_value" = /* ]] || fail "${path_name} 必须是绝对路径。"
        [[ "$path_value" != *[[:space:]]* ]] || fail "${path_name} 不能包含空白字符。"
    done
    # Resolve aliases before any caller writes a log, install or data file.
    python3 - "$WORK_ROOT" "$CANN_ROOT" "$RESULTS_DIR" "$CUSTOM_OPP_ROOT" "$SERVICE_RUN_ROOT" <<'PY'
from pathlib import Path
import sys
work, cann, *outputs = (Path(p).resolve() for p in sys.argv[1:])
if work == Path('/') or work == cann or cann in work.parents:
    raise SystemExit('WORK_ROOT 必须与共享 CANN 安装分离。')
for target in outputs:
    if work not in target.parents or target == cann or cann in target.parents or target in cann.parents:
        raise SystemExit(f'日志、安装和服务数据必须在 WORK_ROOT 内且不与 CANN 重叠：{target}')
PY
}

load_cann() {
    [[ -f "$CANN_ENV_SCRIPT" ]] || fail "找不到 CANN 环境脚本：$CANN_ENV_SCRIPT"
    # Vendor environment scripts may read unset variables or change shell flags.
    set +e +u
    set +o pipefail
    source "$CANN_ENV_SCRIPT"
    local rc=$?
    set -euo pipefail
    (( rc == 0 )) || fail "CANN 环境加载失败，退出码 ${rc}。"
    load_config "$CONFIG_FILE"
}
