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
Distance Flat L2 算子结果对比脚本
对比 Python 基准结果与 C++ 实现结果
"""

import numpy as np
import sys


# ==================== 加载元数据 ====================
def load_meta(filename):
    """加载元数据配置文件"""
    meta_cfg = {}
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if '=' in line:
                key, value = line.split('=')
                meta_cfg[key] = int(value)
    return meta_cfg


try:
    meta = load_meta('l2_meta.txt')
    CODE_NUM = meta['CODE_NUM']
    dim = meta['dim']
    query_num = meta['query_num']
    zregion_height = meta['zregion_height']
    core_num = meta['core_num']
    total_iter = meta['total_iter']
    print(f"加载配置：CODE_NUM={CODE_NUM}, dim={dim}, query_num={query_num}, core_num={core_num}")
except Exception as e:
    print(f"错误：无法加载 l2_meta.txt - {e}")
    sys.exit(1)

# ==================== 加载数据 ====================
try:
    queries = np.fromfile("l2_queries.bin", dtype=np.uint16).view(np.float16).reshape(query_num, dim)
    shaped = (
        np.fromfile("l2_shaped.bin", dtype=np.uint16)
        .view(np.float16)
        .reshape(CODE_NUM // zregion_height, dim // 16, zregion_height, 16)
    )
    l2PreNorm = np.fromfile("l2_prenorm.bin", dtype=np.uint16).view(np.float16)
    print("✓ 原始输入数据加载成功")
except Exception as e:
    print(f"✗ 原始数据加载失败：{e}")
    sys.exit(1)

try:
    cpp_dist = np.fromfile("l2_dist_cpp.bin", dtype=np.uint16).view(np.float16)
    print("✓ C++ 测试结果加载成功")
except Exception as e:
    print(f"✗ C++ 结果加载失败：{e}")
    sys.exit(1)

# ==================== 计算 Python 基准结果 ====================
# 重构原始码本
flat_codes = shaped.reshape(CODE_NUM, dim).astype(np.float32)
queries_f32 = queries.astype(np.float32)
l2PreNorm_f32 = l2PreNorm.astype(np.float32)

# 距离公式：||q - c||^2 = ||q||^2 + ||c||^2 - 2 * <q, c>
query_norm_sq = np.sum(queries_f32**2, axis=1)  # [query_num]

expected_dist = np.zeros((query_num, CODE_NUM), dtype=np.float16)
for q in range(query_num):
    dot = np.dot(flat_codes, queries_f32[q])  # [CODE_NUM]
    expected_dist[q] = query_norm_sq[q] + l2PreNorm_f32 - 2.0 * dot
    expected_dist[q] = np.maximum(expected_dist[q], 0.0)

expected_dist_flat = expected_dist.flatten()


# ==================== 对比结果 ====================
def compare_results(exp_dists, cpp_dists):
    """对比 Python 基准和 C++ 结果"""
    total_count = len(exp_dists)

    print("\n" + "=" * 60)
    print("                    结果对比报告")
    print("=" * 60)

    # 距离对比
    exp_f32 = exp_dists.astype(np.float32)
    cpp_f32 = cpp_dists.astype(np.float32)
    dist_diff = np.abs(exp_f32 - cpp_f32)
    max_dist_diff = float(np.max(dist_diff))
    mean_dist_diff = float(np.mean(dist_diff))

    # 容差：相对 0.5% + 绝对 0.5
    rel_eps = 0.005 * np.abs(exp_f32) + 0.5
    n_pass = int(np.sum(dist_diff <= rel_eps))
    pass_rate = n_pass / total_count

    print("\n【距离对比】")
    print(f"  最大差异：{max_dist_diff:.6e}")
    print(f"  平均差异：{mean_dist_diff:.6e}")
    print(f"  通过比例：{pass_rate * 100:.4f}%  ({n_pass}/{total_count})")
    print("  允许容差：相对 0.5% + 绝对 0.5")

    # 全部通过才算 PASS
    dists_ok = n_pass == total_count
    print(f"  验证结果：{'✓ PASS' if dists_ok else '✗ FAIL'}")

    # 输出部分结果
    print(f"\n  {'Idx':<6} {'cpuDist':<14} {'npuDist':<14} {'diff':<12}")
    print(f"  {'-' * 6} {'-' * 14} {'-' * 14} {'-' * 12}")
    n_show = min(20, total_count)
    for i in range(n_show):
        diff = abs(float(exp_dists[i]) - float(cpp_dists[i]))
        print(f"  {i:<6} {float(exp_dists[i]):<14.4f} {float(cpp_dists[i]):<14.4f} {diff:<12.6f}")

    return dists_ok


# 执行对比
passed = compare_results(expected_dist_flat, cpp_dist)

# ==================== 输出最终结论 ====================
print("\n" + "=" * 60)
if passed:
    print("  ✓ 验证通过 - C++ 结果与 Python 基准一致")
    print("=" * 60)
    sys.exit(0)
else:
    print("  ✗ 验证失败 - 请检查 C++ 算子实现")
    print("=" * 60)
    sys.exit(1)
