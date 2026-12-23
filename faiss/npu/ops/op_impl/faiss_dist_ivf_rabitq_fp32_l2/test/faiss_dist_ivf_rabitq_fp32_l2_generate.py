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
FaissDistIvfRabitqFp32L2 算子测试数据生成。

算子契约（见 README.md / op_host tiling）：

  lut      = querylut[q] - centroidslut[c]                  # (dim/8, 256)
  sumQuery = -sum(lut[:, 255]) / sqrt(dim)
  ip_raw   = sum_k lut[k][code[k]]                          # k = 0 .. dim/8-1
  ip       = ip_raw * 2 / sqrt(dim) + sumQuery
  dist     = indexl2 - ip * indexl1 + centroidsl2[job]
  METRIC_INNER_PRODUCT 时再叠加：
  dist     = (dist - queryl2[q]) * -0.5

本脚本按上述公式生成输入与期望输出，供 C++ 用例执行后由
faiss_dist_ivf_rabitq_fp32_l2_compare.py 对比。
"""

import os
import shutil

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CASE_ROOT = os.path.join(SCRIPT_DIR, "cases")

# mask / burst 长度，与 kernel 中的 this->mask 一致
BURST_LEN = 64

# 每个 case 描述一组算子输入配置
CASES = [
    # METRIC_L2 + topk=0：覆盖 LUT gather、indexL1/L2 融合、min_result 输出
    dict(
        name="l2_topk0_dim128",
        metric=0,
        topk=0,
        dim=128,
        n_queries=3,
        nlist=2,
        n_job=3,
        list_len=96,
        n_lists=1,
        seed=2026,
    ),
    # METRIC_L2 + topk>0：覆盖 AIV heap 分支与 topk_ids 输出
    dict(
        name="l2_topk6_dim128",
        metric=0,
        topk=6,
        dim=128,
        n_queries=2,
        nlist=2,
        n_job=2,
        list_len=96,
        n_lists=1,
        seed=2027,
    ),
    # METRIC_INNER_PRODUCT + topk=0：覆盖 metric 分支
    dict(
        name="ip_topk0_dim128",
        metric=1,
        topk=0,
        dim=128,
        n_queries=2,
        nlist=2,
        n_job=2,
        list_len=96,
        n_lists=2,
        seed=2028,
    ),
    # dim/8 > 64：覆盖 ReduceSum 分支（LUT 仍可常驻）
    dict(
        name="l2_topk0_dim640",
        metric=0,
        topk=0,
        dim=640,
        n_queries=2,
        nlist=2,
        n_job=2,
        list_len=96,
        n_lists=2,
        seed=2029,
    ),
]


def save_bin(path, array):
    array.tofile(path)


def build_case(cfg):
    dim = cfg["dim"]
    groups = dim // 8
    n_queries = cfg["n_queries"]
    nlist = cfg["nlist"]
    n_job = cfg["n_job"]
    list_len = cfg["list_len"]
    n_lists = cfg["n_lists"]
    topk = cfg["topk"]
    metric = cfg["metric"]

    rng = np.random.default_rng(cfg["seed"])

    # ---- 随机输入 ----
    querylut = rng.uniform(-0.5, 0.5, (n_queries, groups, 256)).astype(np.float32)
    centroidslut = rng.uniform(-0.5, 0.5, (nlist, groups, 256)).astype(np.float32)
    codes = rng.integers(0, 256, (n_lists * list_len, groups), dtype=np.uint8)
    index_l1 = rng.uniform(0.5, 1.5, (n_lists * list_len,)).astype(np.float32)
    index_l2 = rng.uniform(0.5, 2.0, (n_lists * list_len,)).astype(np.float32)
    query_l2 = rng.uniform(0.5, 2.0, (n_queries,)).astype(np.float32)
    centroid_l2 = rng.uniform(0.5, 2.0, (n_job,)).astype(np.float32)

    queryid = rng.integers(0, n_queries, (n_job,)).astype(np.uint32)
    centroidsid = rng.integers(0, nlist, (n_job,)).astype(np.uint32)
    list_of_job = np.arange(n_job, dtype=np.int64) % n_lists

    # job -> base 的字节偏移，以及 indexL1/indexL2 的字节偏移
    offset = (list_of_job * list_len * groups).astype(np.uint64)
    index_l1_offset = (list_of_job * list_len * 4).astype(np.uint64)
    index_l2_offset = index_l1_offset.copy()
    actual_size = np.full(n_job, list_len, dtype=np.uint32)

    # ---- Python 基准 ----
    sqrt_dim = np.sqrt(np.float32(dim))
    multiplier = np.float32(2.0) / sqrt_dim
    code_block = n_lists * list_len
    min_w = (code_block + BURST_LEN - 1) // BURST_LEN * 2

    expected_result = np.zeros((n_job, code_block), dtype=np.float32)
    expected_min = np.full((n_job, min_w), np.nan, dtype=np.float32)
    expected_topk_ids = np.full((n_job, topk), -1, dtype=np.int64)
    expected_topk_dist = np.full((n_job, topk), np.nan, dtype=np.float32)

    for job in range(n_job):
        lst = list_of_job[job]
        start = lst * list_len
        codes_j = codes[start : start + list_len].astype(np.int64)
        lut = (querylut[queryid[job]] - centroidslut[centroidsid[job]]).astype(np.float32)
        sum_query = -np.sum(lut[:, 255], dtype=np.float32) / sqrt_dim
        # gathered[v, k] = lut[k][code[v][k]]
        gathered = lut[np.arange(groups)[None, :], codes_j]
        ip_raw = np.sum(gathered, axis=1, dtype=np.float32)
        ip = ip_raw * multiplier + sum_query
        f1 = index_l1[start : start + list_len]
        f2 = index_l2[start : start + list_len]
        dist = f2 - ip * f1 + centroid_l2[job]
        if metric == 1:
            dist = (dist + np.float32(-1.0) * query_l2[queryid[job]]) * np.float32(-0.5)
        expected_result[job, :list_len] = dist

        # min_result：每个 64 长度 burst 一个极值（偶数下标有效）
        reduce = np.max if metric == 1 else np.min
        for burst in range(list_len // BURST_LEN):
            seg = dist[burst * BURST_LEN : (burst + 1) * BURST_LEN]
            expected_min[job, burst * 2] = reduce(seg)

        if topk > 0:
            # heap 输出不保证有序，对比时按 id 集合 + 逐 id 距离校验
            order = np.argsort(dist, kind="stable")
            if metric == 1:
                order = order[::-1]
            order = order[:topk]
            expected_topk_ids[job] = order.astype(np.int64)
            expected_topk_dist[job] = dist[order]

    return dict(
        queryl2=query_l2,
        querylut=querylut.reshape(n_queries * groups, 256),
        centroidslut=centroidslut.reshape(nlist * groups, 256),
        queryid=queryid,
        centroidsid=centroidsid,
        centroidsl2=centroid_l2,
        base=codes,
        offset=offset,
        actual_size=actual_size,
        indexl2=index_l2,
        indexl1=index_l1,
        indexl2offset=index_l2_offset,
        indexl1offset=index_l1_offset,
        ids=np.zeros(n_job, dtype=np.int64),
        filter_attrs=np.zeros(5, dtype=np.int64),
        expected_result=expected_result,
        expected_min=expected_min,
        expected_topk_ids=expected_topk_ids,
        expected_topk_dist=expected_topk_dist,
    )


def dump_case(cfg, data):
    case_dir = os.path.join(CASE_ROOT, cfg["name"])
    if os.path.isdir(case_dir):
        shutil.rmtree(case_dir)
    os.makedirs(case_dir)

    for key, value in data.items():
        save_bin(os.path.join(case_dir, key + ".bin"), value)

    groups = cfg["dim"] // 8
    code_block = cfg["n_lists"] * cfg["list_len"]
    min_w = (code_block + BURST_LEN - 1) // BURST_LEN * 2
    meta = {
        "metric": cfg["metric"],
        "topk": cfg["topk"],
        "dim": cfg["dim"],
        "groups": groups,
        "n_queries": cfg["n_queries"],
        "nlist": cfg["nlist"],
        "n_job": cfg["n_job"],
        "list_len": cfg["list_len"],
        "n_lists": cfg["n_lists"],
        "code_block": code_block,
        "min_w": min_w,
    }
    with open(os.path.join(case_dir, "meta.txt"), "w", encoding="utf-8") as f:
        for key, value in meta.items():
            f.write(f"{key}={value}\n")


def main():
    if os.path.isdir(CASE_ROOT):
        shutil.rmtree(CASE_ROOT)
    os.makedirs(CASE_ROOT)

    names = []
    for cfg in CASES:
        data = build_case(cfg)
        dump_case(cfg, data)
        names.append(cfg["name"])
        print(
            f"[generate] {cfg['name']}: dim={cfg['dim']} metric={cfg['metric']} topk={cfg['topk']} jobs={cfg['n_job']}"
        )

    with open(os.path.join(CASE_ROOT, "cases.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(names) + "\n")
    print(f"[generate] {len(names)} cases written to {CASE_ROOT}")


if __name__ == "__main__":
    main()
