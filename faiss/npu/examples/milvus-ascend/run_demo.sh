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

set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)" || exit 1
source "$HERE/common.sh"
env_file="$HERE/review.env"
if [[ "${1:-}" = --env ]]; then
    [[ $# -ge 2 ]] || fail '--env 后需要配置文件。'
    env_file=$2
    shift 2
fi
load_config "$env_file"
[[ -f "$MILVUS_SOURCE_DIR/tests/go_client/go.mod" ]] || fail '请先准备已打补丁的 Milvus 源码。'
[[ -x "$GO_BIN" ]] || fail 'GO_BIN 必须指向可执行的 Go。'
cd "$MILVUS_SOURCE_DIR/tests/go_client"
export GO111MODULE=on
exec "$GO_BIN" run -mod=readonly "$HERE/demo/main.go" -addr "$MILVUS_ADDR" "$@"
