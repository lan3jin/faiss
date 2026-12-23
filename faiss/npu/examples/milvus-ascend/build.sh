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

# The two expensive build steps are explicit and never run during daily use.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)" || exit 1
source "$HERE/common.sh"
action="${1:-}"
[[ "$action" = ops || "$action" = milvus ]] || fail '用法：./build.sh ops|milvus [review.env]'
load_config "${2:-$HERE/review.env}"
source "$HERE/versions.env"
[[ "$(uname -s)" = Linux && "$(uname -m)" = aarch64 ]] || fail '构建需要 Linux aarch64 与 CANN；请在 NPU 服务器执行。'
load_cann
[[ -z "${ASCEND_DEPEND_FAISS_DIR:-}" ]] || fail '请先取消 ASCEND_DEPEND_FAISS_DIR，不能链接第二套完整 Faiss。'
while IFS='=' read -r name _; do
    [[ "$name" != MX_INDEX_* ]] || fail "请先取消旧环境变量 ${name}。"
done < <(env)
mkdir -p "$RESULTS_DIR"
if [[ "$action" = ops ]]; then
    [[ ! -e "$CUSTOM_OPP_ROOT" && ! -L "$CUSTOM_OPP_ROOT" ]] || fail '算子安装目标已存在。请更换 CUSTOM_OPP_ROOT；本脚本不会覆盖已有安装。'
    python3 - "$WORK_ROOT" "$CUSTOM_OPP_ROOT" "$CANN_ROOT" <<'PY'
from pathlib import Path
import sys
work, target, cann = (Path(p).resolve() for p in sys.argv[1:])
if work == Path('/') or target == work or work not in target.parents:
    raise SystemExit('算子必须安装到 WORK_ROOT 下的独立子目录。')
if target == cann or cann in target.parents or target in cann.parents:
    raise SystemExit('算子安装目标不能与共享 CANN 安装重叠。')
PY
    cd "$FAISS_NPU_SOURCE_DIR/faiss/npu/ops"
    bash ops_build.sh --compute-unit="$COMPUTE_UNIT" 2>&1 | tee "$RESULTS_DIR/build-ops.log"
    run="$PWD/build_out/ops_faiss_npu_aarch64.run"
    [[ -s "$run" && -x "$run" ]] || fail '未生成 ops_faiss_npu_aarch64.run。'
    mkdir -p "$CUSTOM_OPP_ROOT"
    "$run" --install-path="$CUSTOM_OPP_ROOT" 2>&1 | tee "$RESULTS_DIR/install-ops.log"
    [[ -s "$ASCEND_CUSTOM_OPP_PATH/op_api/lib/libfaiss_npu_opapi.so" ]] || fail '安装后的算子库不存在。'
    [[ -z "$(find "$CUSTOM_OPP_ROOT" -type f -name '*.om' -print -quit)" ]] || fail '算子安装树不应包含 OM。'
    printf '算子安装完成：%s\n' "$ASCEND_CUSTOM_OPP_PATH"
else
    [[ "$("$GO_BIN" env GOVERSION)" = "go$GO_VERSION" ]] || fail "本例构建要求 Go ${GO_VERSION}，请修改 GO_BIN。"
    [[ -s "$ASCEND_CUSTOM_OPP_PATH/op_api/lib/libfaiss_npu_opapi.so" ]] || fail '请先构建安装算子。'
    [[ -f "$KNOWHERE_SOURCE_DIR/cmake/libs/libfaiss_npu.cmake" ]] || fail '请先执行 prepare.sh。'
    cd "$MILVUS_SOURCE_DIR"
    "$GO_BIN" mod download
    (cd tests/go_client && "$GO_BIN" mod download)
    # Milvus Makefile defines LIBRARY_PATH itself. Preserve explicit dependency
    # prefixes through its command-line variable, followed by its own lib path.
    GOFLAGS="${GOFLAGS:+$GOFLAGS }-p=$BUILD_JOBS" make milvus \
        LIBRARY_PATH="${LIBRARY_PATH:+$LIBRARY_PATH:}$PWD/lib" 2>&1 | tee "$RESULTS_DIR/build-milvus.log"
    [[ -x bin/milvus && -s cmake_build/lib/libmilvus_core.so ]] || fail 'Milvus 构建产物不完整。'
    grep -Eq '^MILVUS_WITH_FAISS_NPU:[^=]+=ON$' cmake_build/CMakeCache.txt || fail '产物没有启用 Faiss NPU。'
    printf 'Milvus 构建完成。下一步执行 service.sh start。\n'
fi
