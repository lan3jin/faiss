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

"""
Distance Flat L2 Mins At Fp32 算子结果对比脚本
对比 Python 基准结果与 C++ 实现结果
"""

import numpy as np
import sys

# pylint: disable=duplicate-code


# ==================== 加载元数据 ====================
def load_meta(filename):
    """加载元数据配置文件"""
    meta_dict = {}
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if '=' in line:
                key, value = line.split('=')
                meta_dict[key] = int(value)
    return meta_dict


try:
    cfg = load_meta('mins_meta.txt')
    CODE_NUM = cfg['CODE_NUM']
    dim = cfg['dim']
    query_num = cfg['query_num']
    print(f"加载配置：CODE_NUM={CODE_NUM}, dim={dim}, query_num={query_num}")
except Exception as e:
    print(f"错误：无法加载 mins_meta.txt - {e}")
    sys.exit(1)

# ==================== 加载数据 ====================
try:
    queries = np.fromfile("mins_queries.bin", dtype=np.float32).reshape(query_num, dim)
    codes = np.fromfile("mins_codes.bin", dtype=np.float32).reshape(CODE_NUM, dim)
    codes_double = np.fromfile("mins_codes_double.bin", dtype=np.float32)
    print("原始输入数据加载成功")
except Exception as e:
    print(f"原始数据加载失败：{e}")
    sys.exit(1)

try:
    cpp_dist = np.fromfile("mins_dist_cpp.bin", dtype=np.float32)
    print("C++ 测试结果加载成功")
except Exception as e:
    print(f"C++ 结果加载失败：{e}")
    sys.exit(1)

# ==================== 计算 Python 基准结果 ====================
# 距离公式：||q - c||^2 = ||q||^2 + ||c||^2 - 2 * <q, c>
query_norm_sq = np.sum(queries.astype(np.float32) ** 2, axis=1)  # [query_num]

expected_dist = np.zeros((query_num, CODE_NUM), dtype=np.float32)
for q in range(query_num):
    dot = np.dot(codes, queries[q])  # [CODE_NUM]
    expected_dist[q] = query_norm_sq[q] + codes_double - 2.0 * dot
    expected_dist[q] = np.maximum(expected_dist[q], 0.0)

expected_dist_flat = expected_dist.flatten()


# ==================== 对比结果 ====================
def compare_results(exp_flat, cpp_flat, dist_eps=1e-3):
    """对比 Python 基准和 C++ 结果"""
    total_count = len(exp_flat)

    print("\n" + "=" * 60)
    print("                    结果对比报告")
    print("=" * 60)

    # 距离对比
    exp_f32 = exp_flat.astype(np.float32)
    cpp_f32 = cpp_flat.astype(np.float32)
    dist_diff = np.abs(exp_f32 - cpp_f32)
    max_dist_diff = float(np.max(dist_diff))
    mean_dist_diff = float(np.mean(dist_diff))

    # 容差：相对 0.1% + 绝对 1e-3
    rel_eps = 0.001 * np.abs(exp_f32) + dist_eps
    n_pass = int(np.sum(dist_diff <= rel_eps))
    pass_rate = n_pass / total_count

    print("\n【距离对比】")
    print(f"  最大差异：{max_dist_diff:.6e}")
    print(f"  平均差异：{mean_dist_diff:.6e}")
    print(f"  通过比例：{pass_rate * 100:.4f}%  ({n_pass}/{total_count})")
    print(f"  允许容差：相对 0.1% + 绝对 {dist_eps}")

    # 全部通过才算 PASS
    dists_ok = n_pass == total_count
    print(f"  验证结果：{'PASS' if dists_ok else 'FAIL'}")

    # 输出部分结果
    print(f"\n  {'Idx':<6} {'cpuDist':<14} {'npuDist':<14} {'diff':<14}")
    print(f"  {'-' * 6} {'-' * 14} {'-' * 14} {'-' * 14}")
    n_show = min(20, total_count)
    for i in range(n_show):
        diff = abs(float(exp_flat[i]) - float(cpp_flat[i]))
        print(f"  {i:<6} {float(exp_flat[i]):<14.6f} {float(cpp_flat[i]):<14.6f} {diff:<14.6e}")

    return dists_ok


# 执行对比
passed = compare_results(expected_dist_flat, cpp_dist)

# ==================== IP 模式对比（metric_type=0）====================
print("\n" + "=" * 60)
print("          IP 模式（内积输出）对比")
print("=" * 60)
ip_ok = True
try:
    expected_ip = np.fromfile("mins_expected_ip.bin", dtype=np.float32).reshape(query_num, CODE_NUM)
    cpp_ip = np.fromfile("mins_dist_ip_cpp.bin", dtype=np.float32)
    ip_ok = compare_results(expected_ip.flatten(), cpp_ip)
except Exception as e:
    print(f"IP 模式对比失败：{e}")
    ip_ok = False

# ==================== 输出最终结论 ====================
print("\n" + "=" * 60)
if passed and ip_ok:
    print("  验证通过 - C++ 结果与 Python 基准一致（L2 与 IP 均通过）")
    print("=" * 60)
    sys.exit(0)
else:
    print("  验证失败 - 请检查 C++ 算子实现")
    print("=" * 60)
    sys.exit(1)
