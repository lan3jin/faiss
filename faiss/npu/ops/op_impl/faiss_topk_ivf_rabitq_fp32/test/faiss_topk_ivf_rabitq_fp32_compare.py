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
FaissTopkIvfRabitqFp32 算子结果对比脚本。

对比 faiss_topk_ivf_rabitq_fp32_generate.py 生成的 Python 基准与 C++ 用例落盘的
NPU 结果：验证 topk 集合、距离取值以及“最优在前”的排序。
"""

import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CASE_ROOT = os.path.join(SCRIPT_DIR, "cases")

ATOL = 1e-5
RTOL = 1e-6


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
    nq = meta["nq"]
    topk = meta["topk"]
    asc = meta["asc"]

    expected_labels = load_bin(case_dir, "expected_labels", np.int64).reshape(nq, topk)
    cand_labels = load_bin(case_dir, "cand_labels", np.int64).reshape(nq, -1)
    cand_dists = load_bin(case_dir, "cand_dists", np.float32).reshape(nq, -1)
    got_labels = load_bin(case_dir, "npu_out_labels", np.int64).reshape(nq, topk)
    got_dists = load_bin(case_dir, "npu_out_dists", np.float32).reshape(nq, topk)

    failures = []

    for q in range(nq):
        if set(expected_labels[q].tolist()) != set(got_labels[q].tolist()):
            failures.append(
                f"query {q}: topk id set mismatch\n"
                f"    expected={sorted(expected_labels[q].tolist())}\n"
                f"    actual  ={sorted(got_labels[q].tolist())}"
            )
            continue

        # 排序：asc=1 升序（smaller better），asc=0 降序
        if asc:
            ordered = np.all(np.diff(got_dists[q]) >= -ATOL)
        else:
            ordered = np.all(np.diff(got_dists[q]) <= ATOL)
        if not ordered:
            failures.append(f"query {q}: output not best-first ordered: {got_dists[q].tolist()}")

        # 逐个校验返回 label 的距离是否与输入候选一致
        for pos in range(topk):
            label = got_labels[q, pos]
            hit = np.nonzero(cand_labels[q] == label)[0]
            if hit.size == 0:
                failures.append(f"query {q}: label {label} not in candidates")
                continue
            ref = float(cand_dists[q, hit[0]])
            if abs(ref - float(got_dists[q, pos])) > ATOL + RTOL * abs(ref):
                failures.append(
                    f"query {q} pos {pos}: dist mismatch label={label} "
                    f"expected={ref:.6f} actual={float(got_dists[q, pos]):.6f}"
                )

    status = "PASS" if not failures else "FAIL"
    n_cand = int(np.sum(cand_labels[0] >= 0))
    print(f"  [{status}] {name}  (q0 candidates={n_cand}, k={topk}, asc={asc})")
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
    print("            FaissTopkIvfRabitqFp32 结果对比")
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
