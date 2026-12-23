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
    _ASCEND_INSTALL_PATH="${ASCEND_INSTALL_PATH}"
elif [ -n "$ASCEND_HOME_PATH" ]; then
    _ASCEND_INSTALL_PATH="${ASCEND_HOME_PATH}"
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

CASES=(
    "l2_m4_dsub32 --seed 2026 --metric l2 --batch 2 --m 4 --dsub 32"
    "ip_m2_dsub8 --seed 2027 --metric ip --batch 1 --m 2 --dsub 8"
    "l2_m16_dsub16 --seed 2028 --metric l2 --batch 16 --m 16 --dsub 16"
    "ip_m1_dsub64 --seed 2029 --metric ip --batch 2 --m 1 --dsub 64"
    "ip_m32_dsub4 --seed 2030 --metric ip --batch 2 --m 32 --dsub 4"
)

case_id=1
for case_spec in "${CASES[@]}"; do
    case_name="${case_spec%% --*}"
    case_args="${case_spec#* }"
    echo "case${case_id}: ${case_name}"
    echo "step1: generate IVFPQ subspace data"
    cd "${TEST_DIR}" && python3 "${TEST_DIR}/ivfpq_generate.py" subspace ${case_args}

    echo "step2: run FaissDistIvfpqSubspace"
    cd "${BUILD_DIR}/bin" && ./testFaissDistIvfpqSubspace

    echo "step3: verify result"
    cd "${TEST_DIR}" && python3 "${TEST_DIR}/ivfpq_compare.py" subspace
    case_id=$((case_id + 1))
done
echo "Done!"
