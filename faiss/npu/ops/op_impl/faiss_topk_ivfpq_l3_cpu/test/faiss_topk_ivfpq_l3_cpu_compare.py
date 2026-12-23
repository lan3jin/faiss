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
import numpy as np
import sys


def load_meta(filename):
    meta = {}
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if '=' in line:
                key, value = line.split('=')
                meta[key] = int(value)
    return meta


try:
    loaded_meta = load_meta('topk_ivfpq_meta.txt')
    tileNum = loaded_meta['tileNum']
    nq = loaded_meta['nq']
    k = loaded_meta['k']
    asc = loaded_meta.get('asc', 0)
    print(f"加载配置：tileNum={tileNum}, nq={nq}, k={k}, asc={asc}")
except Exception as e:
    print(f"错误：无法加载 topk_ivfpq_meta.txt - {e}")
    sys.exit(1)

try:
    cpp_dists = np.fromfile("outdists_ivfpq_cpp.bin", dtype=np.float32).reshape(nq, k)
    cpp_labels = np.fromfile("outlabels_ivfpq_cpp.bin", dtype=np.int64).reshape(nq, k)
    print("✓ C++ 测试结果加载成功")
except Exception as e:
    print(f"✗ C++ 结果加载失败：{e}")
    sys.exit(1)

try:
    expected_dists = np.fromfile("expected_outdists.bin", dtype=np.float32).reshape(nq, k)
    expected_labels = np.fromfile("expected_outlabels.bin", dtype=np.int64).reshape(nq, k)
    print("✓ 期望结果加载成功")
except Exception as e:
    print(f"✗ 期望结果加载失败：{e}")
    sys.exit(1)

try:
    topkLabels = np.fromfile("topkLabels.bin", dtype=np.int64).reshape(tileNum, nq, k)
    topkDists = np.fromfile("topkDists.bin", dtype=np.float32).reshape(tileNum, nq, k)
    print("✓ 输入数据加载成功")
except Exception as e:
    print(f"✗ 输入数据加载失败：{e}")
    sys.exit(1)

label_match = (cpp_labels == expected_labels).all()
dist_diff = np.abs(cpp_dists - expected_dists)
max_dist_diff = float(np.max(dist_diff))
mean_dist_diff = float(np.mean(dist_diff))

print("\n" + "=" * 70)
print(f"                    TopK IVFPQ L3 结果对比 (tileNum={tileNum}, nq={nq}, k={k})")
print("=" * 70)

for q in range(nq):
    print(f"\n--- Query {q} ---")
    print(
        f"{'Rank':>5} {'python Label':>15} {'faiss Label':>12} {'Match':>6} {'python Dist':>14} {'faiss Dist':>12} {'Diff':>10}"
    )
    print(
        f"-----{'--------------':>15} {'-----------':>12} {'-----':>6} {'-------------':>14} {'-----------':>12} {'--------':>10}"
    )

    for r in range(k):
        exp_label = expected_labels[q, r]
        cpp_label = cpp_labels[q, r]
        exp_dist = expected_dists[q, r]
        cpp_dist = cpp_dists[q, r]
        match = "✓" if exp_label == cpp_label else "✗"
        diff = abs(exp_dist - cpp_dist)

        print(f"{r:>5} {exp_label:>15} {cpp_label:>12} {match:>6} {exp_dist:>14.6f} {cpp_dist:>12.6f} {diff:>10.6f}")

print("\n" + "-" * 70)
print(f"Label 完全匹配：{'✓ PASS' if label_match else '✗ FAIL'}")
print(f"Dist 最大差异：{max_dist_diff:.6e}")
print(f"Dist 平均差异：{mean_dist_diff:.6e}")
print("-" * 70)

if label_match and max_dist_diff < 1e-5:
    print("\n  ✓ 验证通过 - C++ 结果与 Python 基准一致")
    print("=" * 70)
    sys.exit(0)
else:
    print("\n  ✗ 验证失败 - 请检查 C++ 算子实现")
    print("=" * 70)
    sys.exit(1)
