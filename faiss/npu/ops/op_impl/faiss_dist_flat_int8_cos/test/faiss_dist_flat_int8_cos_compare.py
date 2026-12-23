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

# pylint: disable=R0801

import sys

import numpy as np


def load_meta(filename):
    parsed = {}
    with open(filename, "r", encoding="utf-8") as meta_file:
        for line in meta_file:
            if "=" in line:
                key, value = line.strip().split("=", 1)
                parsed[key] = int(value)
    return parsed


def load_distances(meta_file, expected_file, actual_file):
    meta = load_meta(meta_file)
    shape = (meta["query_num"], meta["CODE_NUM"])
    expected = np.fromfile(expected_file, dtype=np.float16).reshape(shape)
    actual = np.fromfile(actual_file, dtype=np.float16).reshape(shape)
    return expected, actual


def print_comparison(title, expected, actual, tolerance, tolerance_label):
    expected_f32 = expected.astype(np.float32)
    actual_f32 = actual.astype(np.float32)
    diff = np.abs(expected_f32 - actual_f32)
    passed_mask = diff <= tolerance
    pass_count = int(passed_mask.sum())
    total = int(expected.size)
    if total == 0:
        print("\n" + "=" * 60)
        print(title)
        print("=" * 60)
        print("ERROR: no elements to compare (expected.size == 0)")
        print(f"tolerance: {tolerance_label}")
        return 0, 0, 0.0
    pass_rate = pass_count / total

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    print(f"max_abs_diff: {float(diff.max()):.6f}")
    print(f"mean_abs_diff: {float(diff.mean()):.6f}")
    print(f"pass_rate: {pass_rate * 100:.4f}% ({pass_count}/{total})")
    print(f"tolerance: {tolerance_label}")
    for idx in range(min(20, total)):
        print(
            f"{idx:6d} expected={float(expected_f32.flat[idx]):12.6f} "
            f"actual={float(actual_f32.flat[idx]):12.6f} diff={float(diff.flat[idx]):10.6f}"
        )
    return pass_count, total, pass_rate


def main():
    expected, actual = load_distances("int8_cos_meta.txt", "int8_cos_expected_dist.bin", "int8_cos_dist_cpp.bin")
    _, _, pass_rate = print_comparison("INT8 COS result comparison", expected, actual, 1e-3, "abs 0.001")
    if pass_rate >= 0.999:
        print("\nPASS: INT8 COS op output matches Python reference")
        return 0
    print("\nFAIL: INT8 COS op output mismatches Python reference")
    return 1


if __name__ == "__main__":
    sys.exit(main())
