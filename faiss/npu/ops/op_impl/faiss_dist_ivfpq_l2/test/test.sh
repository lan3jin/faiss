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

CASES=(
    "m4_nprobe12_topk320 --seed 2026 --m 4 --code-block-num 12 --code-size 1024 --topk 320"
    "m2_nprobe16_topk256 --seed 2027 --m 2 --code-block-num 16 --code-size 2048 --topk 256"
    "m8_nprobe8_topk320 --seed 2028 --m 8 --code-block-num 8 --code-size 4096 --topk 320"
    "m16_nprobe8_two_inner_tiles_topk320 --seed 2029 --m 16 --code-block-num 8 --code-size 20000 --topk 320"
    "m32_nprobe4_two_inner_tiles_topk320 --seed 2030 --m 32 --code-block-num 4 --code-size 10000 --topk 320"
    "m4_per_block_lut_topk320 --seed 2031 --m 4 --code-block-num 12 --code-size 1024 --topk 320 --query-pq-per-block"
)

case_id=1
failed_cases=()
for case_spec in "${CASES[@]}"; do
    case_name="${case_spec%% --*}"
    case_args="${case_spec#* }"

    echo "case${case_id}: ${case_name}"
    echo "  step1: generate IVFPQ L2 search data"
    cd "${TEST_DIR}" && python3 "${TEST_DIR}/ivfpq_generate.py" search --metric l2 ${case_args}

    echo "  step2: run FaissDistIvfpqL2"
    cd "${BUILD_DIR}/bin" && ./testFaissDistIvfpqL2

    echo "  step3: verify result"
    if cd "${TEST_DIR}" && python3 "${TEST_DIR}/ivfpq_compare.py" search; then
        echo "case${case_id} (${case_name}): PASS"
    else
        echo "case${case_id} (${case_name}): FAIL"
        failed_cases+=("${case_name}")
    fi

    case_id=$((case_id + 1))
done

echo ""
echo "========== Summary =========="
total=${#CASES[@]}
passed=$((total - ${#failed_cases[@]}))
echo "total: ${total}, passed: ${passed}, failed: ${#failed_cases[@]}"
if [ ${#failed_cases[@]} -ne 0 ]; then
    echo "failed cases: ${failed_cases[*]}"
    exit 1
fi
echo "Done!"
