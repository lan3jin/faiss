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
TopK Flat CPU 算子结果对比脚本
对比 Python 基准结果与 C++ 实现结果
"""

import sys
import numpy as np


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
    meta = load_meta('topk_meta.txt')
    block_num = meta['block_num']
    nq = meta['nq']
    ni = meta['ni']
    burst_len = meta['burst_len']
    k = meta['k']
    asc = meta['asc']
    print(f"加载配置：block_num={block_num}, nq={nq}, ni={ni}, burst_len={burst_len}, k={k}, asc={asc}")
except Exception as e:
    print(f"错误：无法加载 topk_meta.txt - {e}")
    sys.exit(1)


# ==================== 加载数据 ====================
def load_bin_file(filename, shape, dtype):
    """从 bin 文件加载数据并 reshape"""
    data = np.fromfile(filename, dtype=dtype)
    expected_size = np.prod(shape)
    if data.size != expected_size:
        raise ValueError(f"{filename}: size mismatch {data.size} != {expected_size}")
    return data.reshape(shape)


# 加载原始输入数据
try:
    indists = np.fromfile("indists.bin", dtype=np.uint16).view(np.float16).reshape(block_num, nq, ni)
    dists_per_query = indists[0]  # shape [nq, ni]
    print("✓ 原始输入数据加载成功")
except Exception as e:
    print(f"✗ 原始数据加载失败：{e}")
    sys.exit(1)

# 加载 C++ 测试结果
try:
    cpp_dists = np.fromfile("outdists_cpp.bin", dtype=np.uint16).view(np.float16)
    cpp_labels = np.fromfile("outlabels_cpp.bin", dtype=np.uint32)
    print("✓ C++ 测试结果加载成功")
except Exception as e:
    print(f"✗ C++ 结果加载失败：{e}")
    sys.exit(1)

# ==================== 计算 Python 基准结果 ====================
expected_dists = []
expected_labels = []

for q in range(nq):
    d = dists_per_query[q]
    if asc == 1:
        # 升序：最小值优先
        idx = np.argsort(d)[:k]
    else:
        # 降序：最大值优先
        idx = np.argsort(d)[::-1][:k]
    expected_dists.append(d[idx])
    expected_labels.append(idx.astype(np.uint32))

expected_dists = np.concatenate(expected_dists).astype(np.float16)
expected_labels = np.concatenate(expected_labels).astype(np.uint32)


# ==================== 对比结果 ====================
def compare_results(exp_dists, exp_labels, cpp_dist_arr, cpp_label_arr, dist_eps=1e-3):
    """对比 Python 基准和 C++ 结果"""
    total_count = len(exp_dists)

    print("\n" + "=" * 60)
    print("                    结果对比报告")
    print("=" * 60)

    # 距离对比
    dist_diff = np.abs(exp_dists.astype(np.float32) - cpp_dist_arr.astype(np.float32))
    max_dist_diff = float(np.max(dist_diff))
    mean_dist_diff = float(np.mean(dist_diff))

    print("\n【距离对比】")
    print(f"  最大差异：{max_dist_diff:.6e}")
    print(f"  平均差异：{mean_dist_diff:.6e}")
    print(f"  允许阈值：{dist_eps:.6e}")
    dists_ok = max_dist_diff < dist_eps
    print(f"  验证结果：{'✓ PASS' if dists_ok else '✗ FAIL'}")

    # 标签对比
    labels_ok = np.array_equal(exp_labels, cpp_label_arr)
    match_count = int(np.sum(exp_labels == cpp_label_arr))
    match_rate = match_count / total_count * 100

    print("\n【标签对比】")
    print(f"  匹配数量：{match_count} / {total_count}")
    print(f"  匹配率：{match_rate:.2f}%")
    print(f"  验证结果：{'✓ PASS' if labels_ok else '✗ FAIL'}")

    # 输出结果
    print(f"  {'Idx':<6} {'cpuDist':<12} {'npuDist':<12} {'diff':<12} {'cpuLabel':<10} {'npuLabel':<10}")
    print(f"  {'-' * 6} {'-' * 12} {'-' * 12} {'-' * 12} {'-' * 10} {'-' * 10}")
    for i in range(total_count):
        diff = abs(float(exp_dists[i]) - float(cpp_dist_arr[i]))
        print(
            f"  {i:<6} {float(exp_dists[i]):<12.4f} {float(cpp_dist_arr[i]):<12.4f} {diff:<12.6f} {exp_labels[i]:<10} {cpp_label_arr[i]:<10}"
        )

    return dists_ok and labels_ok


# 执行对比
passed = compare_results(expected_dists, expected_labels, cpp_dists, cpp_labels)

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
