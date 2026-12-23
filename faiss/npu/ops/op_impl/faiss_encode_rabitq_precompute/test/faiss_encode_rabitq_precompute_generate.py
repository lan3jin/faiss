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
FaissEncodeRabitqPrecompute 算子测试数据生成。

算子契约（见 op_kernel / op_host 注释与实现）：

  diff = indexes - centroid                        # (n, d)
  codes: diff >= 0 取符号位，每维 1 bit，按 LSB-first 打包为 n * d/8 字节
  ip   = <indexes, centroid>
  d2   = ||indexes||^2 - 2*ip + ||centroid||^2    # 即 ||diff||^2
  l2   = d2                  （metric=0 / L2）
         d2 - ||indexes||^2 （metric=1 / IP）
  l1   = d2 / max(||diff||_1, 1e-12) * 2*sqrt(d)

其中 ||indexes||^2 由输入 indexesl2 提供、||centroid||^2 由输入 centroidl2
提供。本脚本按上述公式生成输入与期望输出，供 C++ 用例执行后由
faiss_encode_rabitq_precompute_compare.py 对比。
"""

import os
import shutil

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CASE_ROOT = os.path.join(SCRIPT_DIR, "cases")

# 每个 case 描述一组算子输入配置
CASES = [
    # L2 + d=128：常规路径
    dict(name="encode_l2_dim128_n37", d=128, n=37, metric=0, seed=6026),
    # IP + d=128：metric=1 的换算分支
    dict(name="encode_ip_dim128_n37", d=128, n=37, metric=1, seed=6027),
    # L2 + d=64 + 较大 n：多核余数分支（n 不整除核数）
    dict(name="encode_l2_dim64_n400", d=64, n=400, metric=0, seed=6028),
    # 极小 n：vec_num < blockNum，每核至多 1 个向量
    dict(name="encode_l2_dim128_n5", d=128, n=5, metric=0, seed=6029),
]


def save_bin(path, array):
    array.tofile(path)


def pack_codes(diff):
    """(x - c) >= 0 取符号位，LSB-first 打包成 d/8 字节每向量。"""
    n, d = diff.shape
    bits = (diff >= 0).astype(np.uint8)
    bits = bits.reshape(n, d // 8, 8)
    powers = 1 << np.arange(8, dtype=np.uint64)
    return (bits * powers).sum(axis=2).astype(np.uint8)


def build_case(cfg):
    d = cfg["d"]
    n = cfg["n"]
    metric = cfg["metric"]
    rng = np.random.default_rng(cfg["seed"])

    indexes = rng.uniform(-1.0, 1.0, (n, d)).astype(np.float32)
    centroid = rng.uniform(-0.5, 0.5, (d,)).astype(np.float32)

    indexesl2 = np.sum(indexes.astype(np.float64) ** 2, axis=1).astype(np.float32)
    centroidl2 = np.array([np.sum(centroid.astype(np.float64) ** 2)], dtype=np.float32)

    diff = indexes.astype(np.float64) - centroid.astype(np.float64).reshape(1, d)
    ip = np.sum(indexes.astype(np.float64) * centroid.astype(np.float64).reshape(1, d), axis=1)
    d2 = indexesl2.astype(np.float64) - 2.0 * ip + float(centroidl2[0])

    expected_codes = pack_codes(diff)

    l1_norm = np.sum(np.abs(diff), axis=1)
    divisor = np.maximum(l1_norm, 1e-12)
    expected_l1 = (d2 / divisor * 2.0 * np.sqrt(d)).astype(np.float32)

    if metric == 1:
        expected_l2 = (d2 - indexesl2.astype(np.float64)).astype(np.float32)
    else:
        expected_l2 = d2.astype(np.float32)

    return dict(
        vector_num=np.array([n], dtype=np.int32),
        indexes=indexes,
        indexesl2=indexesl2,
        centroid=centroid.reshape(1, d),
        centroidl2=centroidl2,
        expected_codes=expected_codes,
        expected_l2=expected_l2,
        expected_l1=expected_l1,
    )


def dump_case(cfg, data):
    case_dir = os.path.join(CASE_ROOT, cfg["name"])
    if os.path.isdir(case_dir):
        shutil.rmtree(case_dir)
    os.makedirs(case_dir)

    for key, value in data.items():
        save_bin(os.path.join(case_dir, key + ".bin"), value)

    meta = {
        "n": cfg["n"],
        "d": cfg["d"],
        "metric": cfg["metric"],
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
        print(f"[generate] {cfg['name']}: n={cfg['n']} d={cfg['d']} metric={cfg['metric']}")

    with open(os.path.join(CASE_ROOT, "cases.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(names) + "\n")
    print(f"[generate] {len(names)} cases written to {CASE_ROOT}")


if __name__ == "__main__":
    main()
