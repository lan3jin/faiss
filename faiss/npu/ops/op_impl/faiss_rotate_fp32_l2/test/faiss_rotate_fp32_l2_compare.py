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

# pylint: disable=duplicate-code

"""
FaissRotateFp32L2 算子结果对比脚本。

对比 faiss_rotate_fp32_l2_generate.py 生成的 Python 基准与 C++ 用例落盘的
NPU 结果：验证旋转结果 x @ matrix 与 L2 平方范数。
"""

import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CASE_ROOT = os.path.join(SCRIPT_DIR, "cases")

ATOL = 2e-3
RTOL = 2e-3


def load_meta(case_dir):
    meta = {}
    with open(os.path.join(case_dir, "meta.txt"), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if "=" in line:
                key, value = line.split("=")
                meta[key] = int(value)
    return meta


def load_bin(case_dir, name, dtype):
    return np.fromfile(os.path.join(case_dir, name + ".bin"), dtype=dtype)


def compare_case(name):
    case_dir = os.path.join(CASE_ROOT, name)
    meta = load_meta(case_dir)
    n = meta["n"]
    d = meta["d"]

    expected_rotate = load_bin(case_dir, "expected_rotate", np.float32).reshape(n, d)
    expected_l2 = load_bin(case_dir, "expected_l2", np.float32)
    got_rotate = load_bin(case_dir, "npu_rotate", np.float32).reshape(n, d)
    got_l2 = load_bin(case_dir, "npu_l2", np.float32)

    failures = []

    diff = np.abs(expected_rotate.astype(np.float64) - got_rotate.astype(np.float64))
    tol = ATOL + RTOL * np.abs(expected_rotate.astype(np.float64))
    bad = np.nonzero(diff > tol)
    max_diff = float(np.max(diff)) if diff.size else 0.0
    if bad[0].size:
        failures.append(f"rotate_result mismatch at {bad[0].size}/{n * d} positions, max diff={max_diff:.6e}")

    diff_l2 = np.abs(expected_l2.astype(np.float64) - got_l2.astype(np.float64))
    tol_l2 = ATOL + RTOL * np.abs(expected_l2.astype(np.float64))
    max_diff_l2 = float(np.max(diff_l2)) if diff_l2.size else 0.0
    if np.any(diff_l2 > tol_l2):
        failures.append(f"l2_result mismatch, max diff={max_diff_l2:.6e}")

    status = "PASS" if not failures else "FAIL"
    print(f"  [{status}] {name}  (rotate max diff={max_diff:.3e}, l2 max diff={max_diff_l2:.3e})")
    for msg in failures:
        print(f"    - {msg}")
    return not failures


def main():
    cases_file = os.path.join(CASE_ROOT, "cases.txt")
    if not os.path.isfile(cases_file):
        print(f"cases.txt not found under {CASE_ROOT}, run generate first")
        return 1

    with open(cases_file, "r", encoding="utf-8") as f:
        names = [line.strip() for line in f if line.strip()]

    print("\n" + "=" * 60)
    print("           FaissRotateFp32L2 结果对比")
    print("=" * 60)

    ok = True
    for name in names:
        ok = compare_case(name) and ok

    print("=" * 60)
    if ok:
        print("  ✓ 验证通过 - NPU 结果与 Python 基准一致")
        return 0
    print("  ✗ 验证失败 - 请检查算子实现或测试输入")
    return 1


if __name__ == "__main__":
    sys.exit(main())
