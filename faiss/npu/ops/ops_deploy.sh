#!/bin/bash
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

set -e

export PROJECT_PATH="$(cd "$(dirname "$0")" && pwd)"
if [ -z "$ASCEND_HOME_PATH" ]; then
 	ASCEND_HOME_PATH="/usr/local/Ascend/cann"
fi

cd ${PROJECT_PATH}
rm -rf "${PROJECT_PATH}/build" "${PROJECT_PATH}/build_out"
bash ops_build.sh "$@"
if [ $? -ne 0 ] || [ ! -d "${PROJECT_PATH}/build_out" ]; then
    echo "[ERROR] ops_build.sh 未能生成构建产物，部署中止"
    exit 1
fi

echo ""
ARCH=$(uname -m)
RUN_FILE="ops_faiss_npu_${ARCH}.run"
echo "installing ${RUN_FILE}..."
if [ -f "${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math/scripts/uninstall.sh" ] &&
    [ -f "${ASCEND_HOME_PATH}/opp/vendors/config.ini" ]; then
    bash "${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math/scripts/uninstall.sh"
elif [ -d "${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math" ]; then
    rm -rf "${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math"
    echo "removed faiss_npu_math"
fi

cd "${PROJECT_PATH}/build_out" && ./"${RUN_FILE}" --install-path="${ASCEND_HOME_PATH}/opp"
export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math/op_api/lib/:${LD_LIBRARY_PATH}"
export ASCEND_CUSTOM_OPP_PATH="${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math:${ASCEND_CUSTOM_OPP_PATH}"

echo "finished installing ${RUN_FILE}"
