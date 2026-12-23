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
FaissDistIvfRabitqFp32L2 算子结果对比脚本。

对比 faiss_dist_ivf_rabitq_fp32_l2_generate.py 生成的 Python 基准与
C++ 用例落盘的 NPU 结果。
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
    topk = meta["topk"]
    n_job = meta["n_job"]
    list_len = meta["list_len"]
    out_k = topk if topk > 0 else meta["code_block"]
    min_w = meta["min_w"]

    expected = load_bin(case_dir, "expected_result", np.float32).reshape(n_job, meta["code_block"])
    actual = load_bin(case_dir, "npu_result", np.float32).reshape(n_job, out_k)
    expected_min = load_bin(case_dir, "expected_min", np.float32).reshape(n_job, min_w)
    actual_min = load_bin(case_dir, "npu_min", np.float32).reshape(n_job, min_w)
    flag = load_bin(case_dir, "npu_flag", np.uint16).reshape(n_job, 32)

    failures = []

    if topk > 0:
        # heap 输出不保证有序，按 id 集合 + 逐 id 距离校验
        expected_ids = load_bin(case_dir, "expected_topk_ids", np.int64).reshape(n_job, topk)
        actual_ids = load_bin(case_dir, "npu_topk_ids", np.int64).reshape(n_job, topk)
        max_diff = 0.0
        for job in range(n_job):
            if set(expected_ids[job].tolist()) != set(actual_ids[job].tolist()):
                failures.append(
                    f"job {job}: topk id set mismatch\n"
                    f"    expected={sorted(expected_ids[job].tolist())}\n"
                    f"    actual  ={sorted(actual_ids[job].tolist())}"
                )
                continue
            ref = expected[job][actual_ids[job]]
            diff = np.abs(ref - actual[job])
            tol = ATOL + RTOL * np.abs(ref)
            max_diff = max(max_diff, float(np.max(diff)))
            bad = np.nonzero(diff > tol)[0]
            if bad.size:
                failures.append(
                    f"job {job}: topk dist mismatch at {bad.size}/{topk} lanes, max diff={float(np.max(diff)):.6e}"
                )
        detail = "ids+dist (heap order insensitive)"
    else:
        ref = expected[:, :list_len]
        got = actual[:, :list_len]
        diff = np.abs(ref - got)
        tol = ATOL + RTOL * np.abs(ref)
        max_diff = float(np.max(diff))
        bad = np.nonzero(diff > tol)
        if bad[0].size:
            failures.append(f"result mismatch at {bad[0].size} positions, max diff={max_diff:.6e}")
        detail = f"result[{n_job}x{list_len}]"

        # min_result 只有偶数下标有效（每个 burst 一个极值）
        valid = ~np.isnan(expected_min)
        min_diff = np.abs(expected_min[valid] - actual_min[valid])
        min_tol = ATOL + RTOL * np.abs(expected_min[valid])
        if np.any(min_diff > min_tol):
            failures.append(f"min_result mismatch, max diff={float(np.max(min_diff)):.6e}")
        if min_diff.size:
            max_diff = max(max_diff, float(np.max(min_diff)))

        if not np.all(flag == 1):
            failures.append("flag output is not all ones")

    status = "PASS" if not failures else "FAIL"
    print(f"  [{status}] {name}  ({detail}, max abs diff={max_diff:.3e})")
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
    print("       FaissDistIvfRabitqFp32L2 结果对比")
    print("=" * 60)
    print(f"  容差：atol={ATOL}, rtol={RTOL}")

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
