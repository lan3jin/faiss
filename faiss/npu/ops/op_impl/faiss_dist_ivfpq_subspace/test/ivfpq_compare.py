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
import json
import sys

import numpy as np

RTOL = 5e-4
ATOL = 1e-4
TOP_DIFF_COUNT = 10


def load_meta(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def print_array_stats(name, array):
    print(
        f"{name}: min={float(array.min()):.6e}, "
        f"max={float(array.max()):.6e}, "
        f"mean={float(array.mean()):.6e}, "
        f"std={float(array.std()):.6e}"
    )


def print_diff_stats(diff):
    percentiles = np.percentile(diff.reshape(-1), [50, 90, 99])
    nonzero_count = int(np.count_nonzero(diff))
    print(
        "diff stats: "
        f"max={float(diff.max()):.6e}, "
        f"mean={float(diff.mean()):.6e}, "
        f"p50={float(percentiles[0]):.6e}, "
        f"p90={float(percentiles[1]):.6e}, "
        f"p99={float(percentiles[2]):.6e}, "
        f"nonzero={nonzero_count}/{diff.size}"
    )


def compare_subspace():
    meta = load_meta("ivfpq_subspace_meta.json")
    shape = (meta["batch"], meta["m"], meta["ksub"])
    expected = np.fromfile("ivfpq_subspace_expected.bin", dtype=np.float32).reshape(shape)
    actual = np.fromfile("ivfpq_subspace_distance_cpp.bin", dtype=np.float32).reshape(shape)
    diff = np.abs(expected - actual)
    ok = np.allclose(expected, actual, rtol=RTOL, atol=ATOL)
    print(f"subspace compare: shape={shape}, metric_type={meta['metric_type']}, dim={meta['dim']}, dsub={meta['dsub']}")
    print_array_stats("expected", expected)
    print_array_stats("actual", actual)
    print_diff_stats(diff)
    print(f"max diff per batch/subspace:\n{diff.max(axis=2)}")
    print(f"mean diff per batch/subspace:\n{diff.mean(axis=2)}")
    return ok


def compare_search():
    meta = load_meta("ivfpq_search_meta.json")
    shape = (meta["batch"], meta["topk"])
    preview = min(meta["topk"], 16)
    expected_values = np.fromfile("ivfpq_search_expected_value.bin", dtype=np.float32).reshape(shape)
    expected_labels = np.fromfile("ivfpq_search_expected_label.bin", dtype=np.uint64).reshape(shape)
    actual_values = np.fromfile("ivfpq_search_topk_value_final_cpp.bin", dtype=np.float32).reshape(shape)
    actual_labels = np.fromfile("ivfpq_search_topk_label_final_cpp.bin", dtype=np.uint64).reshape(shape)

    value_diff = np.abs(expected_values - actual_values)
    value_ok = np.allclose(expected_values, actual_values, rtol=RTOL, atol=ATOL)
    label_ok = np.array_equal(expected_labels, actual_labels)
    label_mismatch = np.argwhere(expected_labels != actual_labels)
    print(f"search compare: shape={shape}, preview={preview}")
    print_array_stats("expected values", expected_values)
    print_array_stats("actual values", actual_values)
    print_diff_stats(value_diff)
    print(f"label mismatches={len(label_mismatch)}/{expected_labels.size}")
    for rank, index in enumerate(label_mismatch[:TOP_DIFF_COUNT], start=1):
        index_tuple = tuple(index.tolist())
        print(
            f"  label fail #{rank}: batch={index_tuple[0]}, rank={index_tuple[1]}, "
            f"expected={int(expected_labels[index_tuple])}, "
            f"actual={int(actual_labels[index_tuple])}"
        )
    print(f"expected labels[:{preview}]: {expected_labels.reshape(-1)[:preview].tolist()}")
    print(f"actual labels[:{preview}]:   {actual_labels.reshape(-1)[:preview].tolist()}")
    print(f"expected values[:{preview}]: {expected_values.reshape(-1)[:preview].tolist()}")
    print(f"actual values[:{preview}]:   {actual_values.reshape(-1)[:preview].tolist()}")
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
