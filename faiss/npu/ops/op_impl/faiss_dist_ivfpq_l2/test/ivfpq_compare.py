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
import argparse
import sys

import numpy as np


def load_meta(path):
    meta = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if "=" in line:
                key, value = line.split("=", 1)
                meta[key] = int(value)
    return meta


# subspace 分支复用自 IP 测试（faiss_dist_ivfpq_ip/test/ivfpq_compare.py），
# L2 测试链路（test.sh）仅使用 search case，subspace 数据无生产者，仅供后续 subspace
# 算子测试接入时复用。
def compare_subspace():
    meta = load_meta("ivfpq_subspace_meta.txt")
    shape = (meta["batch"], meta["m"], meta["ksub"])
    expected = np.fromfile("ivfpq_subspace_expected.bin", dtype=np.float32).reshape(shape)
    actual = np.fromfile("ivfpq_subspace_distance_cpp.bin", dtype=np.float32).reshape(shape)
    diff = np.abs(expected - actual)
    max_diff = float(diff.max())
    mean_diff = float(diff.mean())
    ok = np.allclose(expected, actual, rtol=5e-4, atol=1e-4)
    print(f"subspace max_diff={max_diff:.6e}, mean_diff={mean_diff:.6e}")
    return ok


def compare_search():
    meta = load_meta("ivfpq_search_meta.txt")
    shape = (meta["batch"], meta["topk"])
    preview = min(meta["topk"], 16)
    expected_values = np.fromfile("ivfpq_search_expected_value.bin", dtype=np.float32).reshape(shape)
    expected_labels = np.fromfile("ivfpq_search_expected_label.bin", dtype=np.uint64).reshape(shape)
    actual_values = np.fromfile("ivfpq_search_topk_value_final_cpp.bin", dtype=np.float32).reshape(shape)
    actual_labels = np.fromfile("ivfpq_search_topk_label_final_cpp.bin", dtype=np.uint64).reshape(shape)
    flag = np.fromfile("ivfpq_search_flag_cpp.bin", dtype=np.uint16)

    value_ok = np.allclose(expected_values, actual_values, rtol=5e-4, atol=1e-4)

    # kernel 侧 TopK 对相等距离值的输出次序未约定（baseline 用 stable argsort），
    # label 严格逐位比较会在平局时误报。将 label 按其对应 value 分组、组内排序后比较。
    def labels_tie_tolerant(exp_vals, exp_labels, act_vals, act_labels):
        for row in range(exp_vals.shape[0]):
            exp_order = np.lexsort((exp_labels[row], exp_vals[row]))
            act_order = np.lexsort((act_labels[row], act_vals[row]))
            if not np.array_equal(exp_labels[row][exp_order], act_labels[row][act_order]):
                return False
        return True

    label_ok = labels_tie_tolerant(expected_values, expected_labels, actual_values, actual_labels)
    # flag 完成标记：kernel 侧约定 16 个 uint16 全部为 1 才视为执行完成
    flag_ok = bool(flag.size == 16 and np.all(flag == 1))
    max_diff = float(np.max(np.abs(expected_values - actual_values)))
    print(f"search topk max_diff={max_diff:.6e}")
    print(f"expected labels[:{preview}]: {expected_labels.reshape(-1)[:preview].tolist()}")
    print(f"actual labels[:{preview}]:   {actual_labels.reshape(-1)[:preview].tolist()}")
    print(f"expected values[:{preview}]: {expected_values.reshape(-1)[:preview].tolist()}")
    print(f"actual values[:{preview}]:   {actual_values.reshape(-1)[:preview].tolist()}")
    print(f"flag ok: {flag_ok}")
    if not flag_ok:
        print("FLAG NOT SET: kernel may not have completed (or GM write failed)")
    if not value_ok or not label_ok:
        block_shape = (meta["batch"], meta["code_block_num"], meta["topk"])
        block_indices = np.fromfile("ivfpq_search_topk_index_cpp.bin", dtype=np.int32).reshape(block_shape)
        block_values = np.fromfile("ivfpq_search_topk_value_cpp.bin", dtype=np.float32).reshape(block_shape)
        print(f"block0 indices[:{preview}]: {block_indices.reshape(-1)[:preview].tolist()}")
        print(f"block0 values[:{preview}]:  {block_values.reshape(-1)[:preview].tolist()}")
    return value_ok and label_ok and flag_ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=["subspace", "search"])
    args = parser.parse_args()

    ok = compare_subspace() if args.case == "subspace" else compare_search()
    if ok:
        print("PASS")
        return 0
    print("FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
