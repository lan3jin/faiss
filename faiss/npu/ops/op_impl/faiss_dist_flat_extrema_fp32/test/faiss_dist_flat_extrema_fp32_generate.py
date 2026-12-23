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

import numpy as np
import os

# pylint: disable=duplicate-code

# ==================== 配置参数 ====================
CODE_NUM = 5120  # 码本数量，需为 64 的倍数
dim = 256  # 向量维度，需为 16 的倍数
query_num = 2  # 查询数量
seed = 42  # 随机种子

# ==================== 生成测试数据 ====================
np.random.seed(seed)

# ===== 生成 queries [query_num, dim] float32 =====
queries = np.random.uniform(-1, 1, (query_num, dim)).astype(np.float32)

# ===== 生成 codes [CODE_NUM, dim] float32 =====
codes = np.random.uniform(-1, 1, (CODE_NUM, dim)).astype(np.float32)

# ===== 生成 codes_double [CODE_NUM] float32 =====
#   codes_double[i] = ||codes[i]||^2 = sum(codes[i]^2)
codes_double = np.sum(codes.astype(np.float32) ** 2, axis=1).astype(np.float32)


# ==================== 保存数据到 bin 文件 ====================
def save_bin_file(filename, data, dtype=None):
    """保存数据到 bin 文件"""
    if dtype is not None:
        data = data.astype(dtype)
    data.tofile(filename)
    print(f"Saved {data.shape} to {filename}, size: {os.path.getsize(filename)} bytes")


save_bin_file('mins_queries.bin', queries, dtype=np.float32)
save_bin_file('mins_codes.bin', codes, dtype=np.float32)
save_bin_file('mins_codes_double.bin', codes_double, dtype=np.float32)

# ==================== 保存元数据 ====================
config = {
    'CODE_NUM': CODE_NUM,
    'dim': dim,
    'query_num': query_num,
}
with open('mins_meta.txt', 'w', encoding='utf-8') as f:
    for k, v in config.items():
        f.write(f"{k}={v}\n")

print(f"\nGenerated: CODE_NUM={CODE_NUM}, dim={dim}, query_num={query_num}")

# ==================== 计算期望输出（Python 基准）====================
# 算子公式：dist[q][i] = ||queries[q]||^2 + codes_double[i] - 2 * <queries[q], codes[i]>
query_norm_sq = np.sum(queries.astype(np.float32) ** 2, axis=1)  # [query_num]

expected_dist = np.zeros((query_num, CODE_NUM), dtype=np.float32)
for q in range(query_num):
    dot = np.dot(codes, queries[q])  # [CODE_NUM]
    expected_dist[q] = query_norm_sq[q] + codes_double - 2.0 * dot
    expected_dist[q] = np.maximum(expected_dist[q], 0.0)

# 保存期望结果用于对比
save_bin_file('mins_expected_dist.bin', expected_dist, dtype=np.float32)

# ==================== IP 模式期望输出（metric_type=0）====================
# IP 模式直接输出内积 <query, codes>（不组装 L2，codes_double 用零占位）
expected_ip = np.zeros((query_num, CODE_NUM), dtype=np.float32)
for q in range(query_num):
    expected_ip[q] = np.dot(codes, queries[q])
save_bin_file('mins_expected_ip.bin', expected_ip, dtype=np.float32)

print("\n" + "=" * 60)
print("数据生成完成，请运行 C++ 测试代码进行 Distance Flat L2 Mins At Fp32 计算")
print("=" * 60)
