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

# pylint: disable=R0801
"""
Distance Binary Float 算子结果对比脚本
对比 Python 基准结果与 C++ 实现结果
"""

import numpy as np
import sys


# ==================== 加载元数据 ====================
def load_meta(filename):
    result = {}
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if '=' in line:
                key, value = line.split('=', 1)
                result[key] = int(value)
    return result


try:
    meta = load_meta('binfloat_meta.txt')
    CODE_NUM = meta['CODE_NUM']
    dim = meta['dim']
    query_num = meta['query_num']
    zregion_height = meta['zregion_height']
    print(f"加载配置：CODE_NUM={CODE_NUM}, dim={dim}, query_num={query_num}")
except Exception as e:
    print(f"错误：无法加载 binfloat_meta.txt - {e}")
    sys.exit(1)

code_size = dim // 8


def sgn_bytes(b):
    # 0xFF -> +1, 0x00 -> -1
    return ((b.astype(np.int16) & 1) * 2 - 1).astype(np.float32)


# ==================== 加载数据 ====================
try:
    queries = np.fromfile("binfloat_queries.bin", dtype=np.uint16).view(np.float16).reshape(query_num, dim)
    base = np.fromfile("binfloat_base.bin", dtype=np.uint8)
    # 文件按 4D [G][C][R][32] 的 z-region 顺序存放，先还原成逻辑行主序 [CODE_NUM, code_size]
    base = base.reshape(CODE_NUM // zregion_height, code_size // 32, zregion_height, 32)
    base = base.transpose(0, 2, 1, 3).reshape(CODE_NUM, code_size)
    print("[OK] 原始输入数据加载成功")
except Exception as e:
    print(f"[FAIL] 原始数据加载失败：{e}")
    sys.exit(1)

try:
    cpp_dist = np.fromfile("binfloat_dist_cpp.bin", dtype=np.uint16).view(np.float16)
    print("[OK] C++ 测试结果加载成功")
except Exception as e:
    print(f"[FAIL] C++ 结果加载失败：{e}")
    sys.exit(1)

# ==================== 计算 Python 基准结果 ====================
qgroup = queries.reshape(query_num, code_size, 8).astype(np.float32).sum(axis=2)
x_sgn = sgn_bytes(base)
expected_sim = qgroup @ x_sgn.T
expected_dist = expected_sim.astype(np.float16)
expected_dist_flat = expected_dist.flatten()


# ==================== 对比结果 ====================
def compare_results(ref_dist, npu_dist, dist_eps=1.0):
    total_count = len(ref_dist)

    print("\n" + "=" * 60)
    print("                    结果对比报告")
    print("=" * 60)

    dist_diff = np.abs(ref_dist.astype(np.float32) - npu_dist.astype(np.float32))
    max_dist_diff = float(np.max(dist_diff))
    mean_dist_diff = float(np.mean(dist_diff))

    print("\n【相似度对比】")
    print(f"  最大差异：{max_dist_diff:.6e}")
    print(f"  平均差异：{mean_dist_diff:.6e}")
    print(f"  允许阈值：{dist_eps:.6e}")
    dists_ok = max_dist_diff < dist_eps
    print(f"  验证结果：{'[OK] PASS' if dists_ok else '[FAIL] FAIL'}")

    print("\n  Idx      cpuSim      npuSim      diff")
    print("  ------   --------    --------    --------")
    for i in range(min(20, total_count)):
        diff = abs(float(ref_dist[i]) - float(npu_dist[i]))
        print(f"  {i:<6} {float(ref_dist[i]):<12.4f} {float(npu_dist[i]):<12.4f} {diff:<12.6f}")

    return dists_ok


passed = compare_results(expected_dist_flat, cpp_dist)

print("\n" + "=" * 60)
if passed:
    print("  [OK] 验证通过 - C++ 结果与 Python 基准一致")
    print("=" * 60)
    sys.exit(0)
else:
    print("  [FAIL] 验证失败 - 请检查 C++ 算子实现")
    print("=" * 60)
    sys.exit(1)
