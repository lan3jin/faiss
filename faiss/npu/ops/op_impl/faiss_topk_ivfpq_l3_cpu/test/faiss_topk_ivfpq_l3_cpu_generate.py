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

tileNum = 2
nq = 2
k = 10
asc = 0
coreNum = 1
flagSize = 1
seed = 42

np.random.seed(seed)

# 1. 生成随机输入数据
topkLabels = np.random.randint(0, 100000, (tileNum, nq, k), dtype=np.int64)
topkDists = np.random.uniform(0, 100, (tileNum, nq, k)).astype(np.float32)

# 2. 对每个 tile 内部的数据进行排序，根据 asc 参数决定排序方向
for t in range(tileNum):
    for q in range(nq):
        # 获取当前 tile 和 query 的索引
        indices = np.arange(k)
        if asc == 0:
            # 降序 (desc): 从大到小
            sorted_indices = indices[np.argsort(topkDists[t, q])[::-1]]
        else:
            # 升序 (asc): 从小到大
            sorted_indices = indices[np.argsort(topkDists[t, q])]

        # 根据排序后的索引，重排距离和标签
        topkDists[t, q] = topkDists[t, q][sorted_indices]
        topkLabels[t, q] = topkLabels[t, q][sorted_indices]


def save_bin_file(filename, data, dtype=None):
    if dtype is not None:
        data = data.astype(dtype)
    data.tofile(filename)
    print(f"Saved {data.shape} to {filename}, size: {os.path.getsize(filename)} bytes")


# 保存输入数据
save_bin_file('topkLabels.bin', topkLabels, dtype=np.int64)
save_bin_file('topkDists.bin', topkDists, dtype=np.float32)

# 保存元数据
meta = {'tileNum': tileNum, 'nq': nq, 'k': k, 'asc': asc, 'coreNum': coreNum, 'flagSize': flagSize}
with open('topk_ivfpq_meta.txt', 'w', encoding='utf-8') as f:
    for key, v in meta.items():
        f.write(f"{key}={v}\n")

print(f"\nGenerated: tileNum={tileNum}, nq={nq}, k={k}, asc={asc}")

# 3. 计算期望结果 (全局合并排序逻辑)
expected_dists = np.zeros((nq, k), dtype=np.float32)
expected_labels = np.zeros((nq, k), dtype=np.int64)

for q in range(nq):
    all_dists = []
    all_labels = []
    for t in range(tileNum):
        all_dists.extend(topkDists[t, q].tolist())
        all_labels.extend(topkLabels[t, q].tolist())

    all_dists = np.array(all_dists)
    all_labels = np.array(all_labels)

    if asc == 0:
        indices = np.argsort(all_dists)[::-1][:k]
    else:
        indices = np.argsort(all_dists)[:k]

    expected_dists[q] = all_dists[indices]
    expected_labels[q] = all_labels[indices]

# 保存期望结果
save_bin_file('expected_outdists.bin', expected_dists, dtype=np.float32)
save_bin_file('expected_outlabels.bin', expected_labels, dtype=np.int64)

print("\n" + "=" * 60)
print("数据生成完成 (已对每个 tile 内部数据排序)")
print("请运行 C++ 测试代码进行 TopK IVFPQ L3 计算")
print("=" * 60)
