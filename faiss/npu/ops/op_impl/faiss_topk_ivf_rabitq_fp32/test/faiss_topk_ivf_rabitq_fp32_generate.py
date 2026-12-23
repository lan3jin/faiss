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
FaissTopkIvfRabitqFp32 算子测试数据生成。

算子语义（见 README.md / op_kernel_aicpu）：

  * 输入按 block 组织，每个 block 一维 `indists` 保存候选距离，
    `size` 给出该 block 的有效长度，`vmdists[i*2]` 是第 i 个 burst 的极值
    （asc=1 取最小值，asc=0 取最大值）。
  * `ids` 不是 id 本身，而是每个 block 指向 id 数组的设备地址。
  * 按 query 汇总其所有 block 的候选，按 attr 的过滤模式筛选后取 topk，
    输出按“最优在前”排序：asc=1 升序，asc=0 降序。
"""

import os
import shutil

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CASE_ROOT = os.path.join(SCRIPT_DIR, "cases")

BURST_LEN = 64
N_QUERY = 3
BLOCKS_PER_QUERY = 2
NTOTAL = 100
PAD_LEN = 128
TOPK = 7
ID_STRIDE = 1000

# sel: 0=none, 1=range, 3=bitmap（与 RabitqIdFilterMode 一致）
CASES = [
    dict(name="topk_none_asc", asc=1, sel=0, aux0=0, aux1=0, negate=0, seed=3026),
    dict(name="topk_range_asc", asc=1, sel=1, aux0=50, aux1=5050, negate=0, seed=3027),
    dict(name="topk_bitmap_asc", asc=1, sel=3, aux0=0, aux1=0, negate=0, seed=3028),
    dict(name="topk_none_desc", asc=0, sel=0, aux0=0, aux1=0, negate=0, seed=3029),
]


def build_common():
    """所有 case 共享的候选数据，保证不同过滤模式可比。"""
    rng = np.random.default_rng(3026)
    n_block = N_QUERY * BLOCKS_PER_QUERY
    indists = rng.uniform(0.0, 10.0, (n_block, PAD_LEN)).astype(np.float32)
    ids = np.zeros(n_block * NTOTAL, dtype=np.int64)
    for blk in range(n_block):
        ids[blk * NTOTAL : (blk + 1) * NTOTAL] = blk * ID_STRIDE + np.arange(NTOTAL, dtype=np.int64)
    size = np.full((n_block, 1), NTOTAL, dtype=np.uint32)
    blocknums = np.full((N_QUERY, 1), BLOCKS_PER_QUERY, dtype=np.int64)
    return indists, ids, size, blocknums


def build_bitmap(n_bits):
    """按 id 与 7 的余数选择，保证选中集合确定且稀疏。"""
    n_bytes = (n_bits + 7) // 8
    bitmap = np.zeros(n_bytes, dtype=np.uint8)
    for bit in range(n_bits):
        if bit % 7 in (0, 3):
            bitmap[bit >> 3] |= np.uint8(1 << (bit & 7))
    return bitmap


def selected_mask(labels, sel, aux0, aux1, bitmap, negate):
    if sel == 1:
        hit = (labels >= aux0) & (labels < aux1)
    elif sel == 3:
        in_range = (labels >= 0) & (labels < aux0)
        safe = np.where(in_range, labels, 0).astype(np.int64)
        hit = ((bitmap[safe >> 3] >> (safe & 7)) & 1).astype(bool)
        hit &= in_range
    else:
        hit = np.ones(labels.shape, dtype=bool)
    return ~hit if negate else hit


def build_case(cfg):
    indists, ids, size, blocknums = build_common()
    asc = cfg["asc"]
    sel = cfg["sel"]
    negate = cfg["negate"]
    aux0 = cfg["aux0"]
    aux1 = cfg["aux1"]

    if sel == 3:
        aux0 = int(ids.max()) + 1
        bitmap = build_bitmap(aux0)
    else:
        bitmap = np.zeros(max((aux0 + 7) // 8, 1), dtype=np.uint8)

    n_block = N_QUERY * BLOCKS_PER_QUERY
    # 每个 burst 的极值：asc=1 取最小，asc=0 取最大
    n_burst = NTOTAL // BURST_LEN
    vm_w = max(n_burst * 2, 2)
    vmdists = np.zeros((n_block, vm_w), dtype=np.float32)
    for blk in range(n_block):
        for burst in range(n_burst):
            seg = indists[blk, burst * BURST_LEN : (burst + 1) * BURST_LEN]
            vmdists[blk, burst * 2] = np.min(seg) if asc else np.max(seg)

    # 每个 query 的候选集合（过滤后），按“最优在前”排序
    cand_labels = np.full((N_QUERY, n_block * NTOTAL), -1, dtype=np.int64)
    cand_dists = np.full((N_QUERY, n_block * NTOTAL), np.nan, dtype=np.float32)
    expected_labels = np.full((N_QUERY, TOPK), -1, dtype=np.int64)
    expected_dists = np.full((N_QUERY, TOPK), np.nan, dtype=np.float32)

    for q in range(N_QUERY):
        first = q * BLOCKS_PER_QUERY
        labels = []
        dists = []
        for b in range(BLOCKS_PER_QUERY):
            blk = first + b
            labels.append(ids[blk * NTOTAL : (blk + 1) * NTOTAL])
            dists.append(indists[blk, :NTOTAL])
        labels = np.concatenate(labels)
        dists = np.concatenate(dists)
        keep = selected_mask(labels, sel, aux0, aux1, bitmap, negate)
        labels = labels[keep]
        dists = dists[keep]
        order = np.argsort(dists, kind="stable")
        if not asc:
            order = order[::-1]
        cand_labels[q, : labels.size] = labels[order]
        cand_dists[q, : dists.size] = dists[order]
        take = min(TOPK, labels.size)
        expected_labels[q, :take] = labels[order[:take]]
        expected_dists[q, :take] = dists[order[:take]]

    attr = np.array(
        [
            asc,
            TOPK,
            BURST_LEN,
            n_block,
            N_QUERY,
            1,  # coreNum，仅用于输出 shape 对齐
            sel,
            0,  # selPtr，bitmap 场景由 C++ 填入设备地址
            aux0,
            aux1,
            negate,
        ],
        dtype=np.int64,
    )

    return dict(
        indists=indists,
        vmdists=vmdists,
        ids_values=ids,
        size=size,
        blocknums=blocknums,
        opflag=np.ones((n_block, 32), dtype=np.uint16),
        attr=attr,
        bitmap=bitmap if sel == 3 else np.zeros(1, dtype=np.uint8),
        cand_labels=cand_labels,
        cand_dists=cand_dists,
        expected_labels=expected_labels,
        expected_dists=expected_dists,
    )


def dump_case(cfg, data):
    case_dir = os.path.join(CASE_ROOT, cfg["name"])
    if os.path.isdir(case_dir):
        shutil.rmtree(case_dir)
    os.makedirs(case_dir)

    for key, value in data.items():
        value.tofile(os.path.join(case_dir, key + ".bin"))

    meta = {
        "nq": N_QUERY,
        "n_block": N_QUERY * BLOCKS_PER_QUERY,
        "blocks_per_query": BLOCKS_PER_QUERY,
        "ntotal": NTOTAL,
        "pad_len": PAD_LEN,
        "topk": TOPK,
        "burst_len": BURST_LEN,
        "vm_w": max((NTOTAL // BURST_LEN) * 2, 2),
        "asc": cfg["asc"],
        "sel": cfg["sel"],
        "n_attr": 11,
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
        print(f"[generate] {cfg['name']}: asc={cfg['asc']} sel={cfg['sel']} negate={cfg['negate']} k={TOPK}")

    with open(os.path.join(CASE_ROOT, "cases.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(names) + "\n")
    print(f"[generate] {len(names)} cases written to {CASE_ROOT}")


if __name__ == "__main__":
    main()
