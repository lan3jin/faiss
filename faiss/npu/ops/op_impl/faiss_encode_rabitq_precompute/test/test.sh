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

set -eo pipefail
TEST_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${TEST_DIR}/build"

if [ -n "$ASCEND_INSTALL_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_INSTALL_PATH
elif [ -n "$ASCEND_HOME_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_HOME_PATH
else
    _ASCEND_INSTALL_PATH="/usr/local/Ascend/cann"
fi

source "${_ASCEND_INSTALL_PATH}/bin/setenv.bash"
export ASCEND_CUSTOM_OPP_PATH="${_ASCEND_INSTALL_PATH}/opp/vendors/faiss_npu_math:${ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="${_ASCEND_INSTALL_PATH}/opp/vendors/faiss_npu_math/op_api/lib:${LD_LIBRARY_PATH}"

rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
cmake "${TEST_DIR}" -DCMAKE_CXX_COMPILER=g++ -DCMAKE_SKIP_RPATH=TRUE
make

echo "step1: generate data:"
cd "${TEST_DIR}" && python3 faiss_encode_rabitq_precompute_generate.py

echo "step2: run test:"
cd "${BUILD_DIR}/bin" && ./testFaissEncodeRabitqPrecompute

echo "step3: verify result:"
cd "${TEST_DIR}" && python3 faiss_encode_rabitq_precompute_compare.py

echo "Done!"
