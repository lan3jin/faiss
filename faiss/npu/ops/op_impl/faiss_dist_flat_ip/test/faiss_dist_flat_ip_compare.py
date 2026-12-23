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
Distance Flat IP 算子结果对比脚本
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
    meta = load_meta('ip_meta.txt')
    CODE_NUM = meta['CODE_NUM']
    dim = meta['dim']
    query_num = meta['query_num']
    zregion_height = meta['zregion_height']
    print(f"加载配置：CODE_NUM={CODE_NUM}, dim={dim}, query_num={query_num}")
except Exception as e:
    print(f"错误：无法加载 ip_meta.txt - {e}")
    sys.exit(1)

# ==================== 加载数据 ====================
# 加载原始输入数据
try:
    queries = np.fromfile("ip_queries.bin", dtype=np.uint16).view(np.float16).reshape(query_num, dim)
    shaped = (
        np.fromfile("ip_shaped.bin", dtype=np.uint16)
        .view(np.float16)
        .reshape(CODE_NUM // zregion_height, dim // 16, zregion_height, 16)
    )
    print("✓ 原始输入数据加载成功")
except Exception as e:
    print(f"✗ 原始数据加载失败：{e}")
    sys.exit(1)

# 加载 C++ 测试结果
try:
    cpp_dist = np.fromfile("ip_dist_cpp.bin", dtype=np.uint16).view(np.float16)
    print("✓ C++ 测试结果加载成功")
except Exception as e:
    print(f"✗ C++ 结果加载失败：{e}")
    sys.exit(1)

# ==================== 计算 Python 基准结果 ====================
# 从 shaped 重构原始码本
flat_codes = shaped.reshape(CODE_NUM, dim)

# 计算内积距离
expected_dist = np.zeros((query_num, CODE_NUM), dtype=np.float16)
for q in range(query_num):
    expected_dist[q] = np.dot(flat_codes, queries[q])

expected_dist_flat = expected_dist.flatten()


# ==================== 对比结果 ====================
def compare_results(exp_dists, cpp_dists, dist_eps=1e-2):
    """对比 Python 基准和 C++ 结果"""
    total_count = len(exp_dists)

    print("\n" + "=" * 60)
    print("                    结果对比报告")
    print("=" * 60)

    # 距离对比
    dist_diff = np.abs(exp_dists.astype(np.float32) - cpp_dists.astype(np.float32))
    max_dist_diff = float(np.max(dist_diff))
    mean_dist_diff = float(np.mean(dist_diff))

    print("\n【距离对比】")
    print(f"  最大差异：{max_dist_diff:.6e}")
    print(f"  平均差异：{mean_dist_diff:.6e}")
    print(f"  允许阈值：{dist_eps:.6e}")
    dists_ok = max_dist_diff < dist_eps
    print(f"  验证结果：{'✓ PASS' if dists_ok else '✗ FAIL'}")

    # 输出部分结果
    print(f"\n  {'Idx':<6} {'cpuDist':<12} {'npuDist':<12} {'diff':<12}")
    print(f"  {'-' * 6} {'-' * 12} {'-' * 12} {'-' * 12}")
    for i in range(min(20, total_count)):
        diff = abs(float(exp_dists[i]) - float(cpp_dists[i]))
        print(f"  {i:<6} {float(exp_dists[i]):<12.4f} {float(cpp_dists[i]):<12.4f} {diff:<12.6f}")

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
