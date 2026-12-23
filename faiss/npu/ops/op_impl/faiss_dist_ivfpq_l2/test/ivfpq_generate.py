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
from pathlib import Path

import numpy as np

CODE_BLOCK_SIZE = 16384 * 16


def write_meta(path, values):
    with open(path, "w", encoding="utf-8") as handle:
        handle.writelines(f"{key}={value}\n" for key, value in values.items())


def save(path, array):
    array.tofile(path)
    print(f"saved {path}: shape={array.shape}, dtype={array.dtype}")


# subspace 分支复用自 IP 测试（faiss_dist_ivfpq_ip/test/ivfpq_generate.py），
# L2 测试链路（test.sh）仅调用 generate_search，当前无 subspace 用例接入。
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
        "ivfpq_subspace_meta.txt",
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
    if code_size > CODE_BLOCK_SIZE:
        raise ValueError("code_size must not exceed IVFPQ_CODE_BLOCK_SIZE.")
    if topk > code_size * code_block_num:
        raise ValueError("topk must not exceed total valid code size.")

    query_pq_block_num = code_block_num if args.query_pq_per_block else 1
    query_pq_shape = (batch, query_pq_block_num, m, ksub)
    query_pq = rng.uniform(-4.0, 4.0, size=query_pq_shape).astype(np.float32)
    code_base = np.zeros((code_block_num, CODE_BLOCK_SIZE, m), dtype=np.uint8)
    code_base[:, :code_size, :] = rng.integers(0, ksub, size=(code_block_num, code_size, m), dtype=np.uint8)

    LABEL_BASE = 100000  # 偏移避开 0，与 zero-init 的 topkLabelFinal 输出区分
    labels = (LABEL_BASE + np.arange(code_block_num * CODE_BLOCK_SIZE)).astype(np.uint64)
    code_offset = np.arange(code_block_num, dtype=np.int64).reshape(1, code_block_num) * CODE_BLOCK_SIZE * m
    code_size_arr = np.full((batch, code_block_num), code_size, dtype=np.int64)
    label_offset = np.arange(code_block_num, dtype=np.int64).reshape(1, code_block_num) * CODE_BLOCK_SIZE
    topk_input = np.arange(topk, dtype=np.int32)

    total_code_size = code_block_num * code_size
    scores = np.zeros((batch, total_code_size), dtype=np.float32)
    global_indices = np.zeros((total_code_size,), dtype=np.int32)
    cursor = 0
    for block in range(code_block_num):
        codes = code_base[block, :code_size, :]
        query_table = query_pq[0, block] if args.query_pq_per_block else query_pq[0, 0]
        block_scores = np.sum(query_table[np.arange(m), codes], axis=1)
        scores[0, cursor : cursor + code_size] = block_scores
        global_indices[cursor : cursor + code_size] = block * CODE_BLOCK_SIZE + np.arange(code_size, dtype=np.int32)
        cursor += code_size

    if metric_type == 0:
        order = np.argsort(-scores[0], kind="stable")[:topk]
    else:
        order = np.argsort(scores[0], kind="stable")[:topk]

    expected_values = scores[:, order].astype(np.float32)
    expected_indices = global_indices[order].reshape(batch, topk).astype(np.int32)
    expected_labels = labels[expected_indices.reshape(-1)].reshape(batch, topk).astype(np.uint64)

    write_meta(
        "ivfpq_search_meta.txt",
        {
            "batch": batch,
            "m": m,
            "ksub": ksub,
            "code_block_num": code_block_num,
            "query_pq_block_num": query_pq_block_num,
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
    parser.add_argument("--code-block-num", type=int, default=12)
    parser.add_argument("--code-size", type=int, default=1024)
    parser.add_argument("--topk", type=int, default=320)
    parser.add_argument("--query-pq-per-block", action="store_true")
    args = parser.parse_args()

    Path(".").mkdir(parents=True, exist_ok=True)
    if args.case == "subspace":
        generate_subspace(args)
    else:
        generate_search(args)


if __name__ == "__main__":
    main()
