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

    value_ok = np.allclose(expected_values, actual_values, rtol=5e-4, atol=1e-4)
    label_ok = np.array_equal(expected_labels, actual_labels)
    max_diff = float(np.max(np.abs(expected_values - actual_values)))
    print(f"search topk max_diff={max_diff:.6e}")
    print(f"expected labels[:{preview}]: {expected_labels.reshape(-1)[:preview].tolist()}")
    print(f"actual labels[:{preview}]:   {actual_labels.reshape(-1)[:preview].tolist()}")
    print(f"expected values[:{preview}]: {expected_values.reshape(-1)[:preview].tolist()}")
    print(f"actual values[:{preview}]:   {actual_values.reshape(-1)[:preview].tolist()}")
    if not value_ok or not label_ok:
        block_shape = (meta["batch"], meta["code_block_num"], meta["topk"])
        block_indices = np.fromfile("ivfpq_search_topk_index_cpp.bin", dtype=np.int32).reshape(block_shape)
        block_values = np.fromfile("ivfpq_search_topk_value_cpp.bin", dtype=np.float32).reshape(block_shape)
        flag = np.fromfile("ivfpq_search_flag_cpp.bin", dtype=np.uint16)
        print(f"block0 indices[:{preview}]: {block_indices.reshape(-1)[:preview].tolist()}")
        print(f"block0 values[:{preview}]:  {block_values.reshape(-1)[:preview].tolist()}")
        print(f"flag: {flag.tolist()}")
    return value_ok and label_ok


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
