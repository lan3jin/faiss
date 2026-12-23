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

# 容器入口：启动 Milvus standalone 服务，执行 flat 检索 demo，然后保持容器运行。
# docker stop 时转发 SIGTERM，等待 Milvus 优雅退出。
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)" || exit 1
cd "$SCRIPT_DIR"
ENV_FILE="${ENV_FILE:-$SCRIPT_DIR/review.env}"

./service.sh start "$ENV_FILE"

if [[ "${RUN_DEMO:-1}" = 1 ]]; then
    echo "[entrypoint] 开始执行 flat 检索 demo；设置 RUN_DEMO=0 可跳过。"
    if ! ./run_demo.sh --env "$ENV_FILE"; then
        echo "[entrypoint] 警告：demo 执行失败，Milvus 服务保持运行；可在容器内重新执行 ./run_demo.sh --env review.env。" >&2
    fi
else
    echo "[entrypoint] RUN_DEMO=0，跳过 flat 检索 demo。"
fi

# shellcheck disable=SC1090
source "$ENV_FILE"
echo "[entrypoint] Milvus 已就绪：gRPC=${MILVUS_ADDR}，healthz=${HEALTH_URL}（容器内回环地址）。"
echo "[entrypoint] 服务日志：${SERVICE_RUN_ROOT}/milvus.log；停止容器请使用 docker stop -t 90 <容器名>。"

trap './service.sh stop "$ENV_FILE" || true; exit 0' TERM INT
while true; do sleep 3600 & wait $! || true; done
