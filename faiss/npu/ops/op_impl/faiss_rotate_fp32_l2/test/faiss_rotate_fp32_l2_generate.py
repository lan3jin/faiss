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
FaissRotateFp32L2 算子测试数据生成。

算子语义（见 op_host / op_kernel）：

  * rotate_result = vectors @ matrix（n×d 乘 d×d，matrix 为正交矩阵）
  * l2_result[i] = ||vectors[i]||^2
  * vectors 第 2 维必须是 64 的正整数倍；vectorSize 给出有效向量数
  * kernel 为 AIC gemm + AIV 归约的 MIX_AIC_1_2 混合核

本脚本按上述公式生成输入与期望输出，供 C++ 用例执行后由
faiss_rotate_fp32_l2_compare.py 对比。
"""

import os
import shutil

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CASE_ROOT = os.path.join(SCRIPT_DIR, "cases")

# 每个 case 描述一组算子输入配置
CASES = [
    # n < blockNum：每个非尾核仅处理 1 个向量
    dict(name="rot_l2_dim64_n5", d=64, n=5, seed=4026),
    # n 与核数不整除：走 former/tail 核余数分支
    dict(name="rot_l2_dim128_n33", d=128, n=33, seed=4027),
    # 较大规模：多核均分 + 余数分支
    dict(name="rot_l2_dim128_n300", d=128, n=300, seed=4028),
]


def save_bin(path, array):
    array.tofile(path)


def build_case(cfg):
    d = cfg["d"]
    n = cfg["n"]
    rng = np.random.default_rng(cfg["seed"])

    # 正交矩阵：QR 分解的 Q
    q, _ = np.linalg.qr(rng.uniform(-1.0, 1.0, (d, d)))
    matrix = q.astype(np.float32)

    vectors = rng.uniform(-1.0, 1.0, (n, d)).astype(np.float32)
    vector_size = np.array([n], dtype=np.int32)

    # Python 基准：rotate = x @ matrix；l2 = ||x||^2
    expected_rotate = (vectors.astype(np.float64) @ matrix.astype(np.float64)).astype(np.float32)
    expected_l2 = np.sum(vectors.astype(np.float64) ** 2, axis=1).astype(np.float32)

    return dict(
        vectors=vectors,
        vector_size=vector_size,
        matrix=matrix,
        expected_rotate=expected_rotate,
        expected_l2=expected_l2,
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
        print(f"[generate] {cfg['name']}: n={cfg['n']} d={cfg['d']}")

    with open(os.path.join(CASE_ROOT, "cases.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(names) + "\n")
    print(f"[generate] {len(names)} cases written to {CASE_ROOT}")


if __name__ == "__main__":
    main()
