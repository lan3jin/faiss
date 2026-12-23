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
from pathlib import Path

import numpy as np

CODE_BLOCK_SIZE = 16384 * 16


def write_meta(path, values):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(values, handle, indent=2, sort_keys=True)
        handle.write("\n")


def save(path, array):
    array.tofile(path)
    print(f"saved {path}: shape={array.shape}, dtype={array.dtype}")


def generate_subspace(args):
    rng = np.random.default_rng(args.seed)
    batch = args.batch
    m = args.m
    dsub = args.dsub
    dim = m * dsub
    ksub = args.ksub
    metric_type = 0 if args.metric == "ip" else 1

    query = rng.uniform(-1.0, 1.0, size=(batch, dim)).astype(np.float32)
    codebook = rng.uniform(-1.0, 1.0, size=(m, ksub, dsub)).astype(np.float32)
    expected = np.empty((batch, m, ksub), dtype=np.float32)

    for b in range(batch):
        for sub in range(m):
            q = query[b, sub * dsub : (sub + 1) * dsub]
            if metric_type == 0:
                expected[b, sub] = codebook[sub] @ q
            else:
                diff = codebook[sub] - q.reshape(1, dsub)
                expected[b, sub] = np.sum(diff * diff, axis=1)

    write_meta(
        "ivfpq_subspace_meta.json",
        {
            "batch": batch,
            "dim": dim,
            "m": m,
            "ksub": ksub,
            "dsub": dsub,
            "metric_type": metric_type,
        },
    )
    save("ivfpq_subspace_query.bin", query)
    save("ivfpq_subspace_codebook.bin", codebook)
    save("ivfpq_subspace_expected.bin", expected)


def generate_search(args):
    rng = np.random.default_rng(args.seed)
    batch = args.batch
    m = args.m
    ksub = args.ksub
    code_block_num = args.code_block_num
    code_size = args.code_size
    topk = args.topk
    metric_type = 0 if args.metric == "ip" else 1

    if batch != 1:
        raise ValueError("Current IVFPQ search test data uses batch=1.")
    if code_block_num != 1:
        raise ValueError("Current IVFPQ search test data uses one code block.")
    if code_size > CODE_BLOCK_SIZE:
        raise ValueError("code_size must not exceed IVFPQ_CODE_BLOCK_SIZE.")

    query_pq = rng.uniform(-4.0, 4.0, size=(batch, m, ksub)).astype(np.float32)
    code_base = np.zeros((code_block_num, CODE_BLOCK_SIZE, m), dtype=np.uint8)
    code_base[:, :code_size, :] = rng.integers(0, ksub, size=(code_block_num, code_size, m), dtype=np.uint8)

    labels = (100000 + np.arange(code_block_num * CODE_BLOCK_SIZE)).astype(np.uint64)
    code_offset = np.zeros((batch, code_block_num), dtype=np.int64)
    code_size_arr = np.full((batch, code_block_num), code_size, dtype=np.int64)
    label_offset = np.zeros((batch, code_block_num), dtype=np.int64)
    topk_input = np.arange(topk, dtype=np.int32)

    scores = np.zeros((batch, code_size), dtype=np.float32)
    codes = code_base.reshape(code_block_num * CODE_BLOCK_SIZE, m)[:code_size]
    for i in range(code_size):
        scores[0, i] = np.sum(query_pq[0, np.arange(m), codes[i]])

    if metric_type == 0:
        order = np.argsort(-scores[0], kind="stable")[:topk]
    else:
        order = np.argsort(scores[0], kind="stable")[:topk]

    expected_values = scores[:, order].astype(np.float32)
    expected_labels = labels[order].reshape(batch, topk).astype(np.uint64)
    expected_indices = order.reshape(batch, topk).astype(np.int32)

    write_meta(
        "ivfpq_search_meta.json",
        {
            "batch": batch,
            "m": m,
            "ksub": ksub,
            "code_block_num": code_block_num,
            "code_block_size": CODE_BLOCK_SIZE,
            "code_size": code_size,
            "topk": topk,
            "metric_type": metric_type,
        },
    )
    save("ivfpq_search_query_pq.bin", query_pq)
    save("ivfpq_search_code_base.bin", code_base.reshape(-1))
    save("ivfpq_search_code_offset.bin", code_offset)
    save("ivfpq_search_code_size.bin", code_size_arr)
    save("ivfpq_search_topk_input.bin", topk_input)
    save("ivfpq_search_label_base.bin", labels)
    save("ivfpq_search_label_offset.bin", label_offset)
    save("ivfpq_search_expected_value.bin", expected_values)
    save("ivfpq_search_expected_label.bin", expected_labels)
    save("ivfpq_search_expected_index.bin", expected_indices)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=["subspace", "search"])
    parser.add_argument("--metric", choices=["l2", "ip"], default="l2")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--m", type=int, default=4)
    parser.add_argument("--ksub", type=int, default=256)
    parser.add_argument("--dsub", type=int, default=32)
    parser.add_argument("--code-block-num", type=int, default=1)
    parser.add_argument("--code-size", type=int, default=1024)
    parser.add_argument("--topk", type=int, default=8)
    args = parser.parse_args()

    Path(".").mkdir(parents=True, exist_ok=True)
    if args.case == "subspace":
        generate_subspace(args)
    else:
        generate_search(args)


if __name__ == "__main__":
    main()
