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

# faiss_topk_flat_fp32_cpu_generate.py
# pylint: disable=duplicate-code
import numpy as np
import os

# ==================== 配置参数 ====================
block_num = 1
nq = 2
ni = 10000
burst_len = 64
k = 10
asc = 1
seed = 42

# ==================== 生成测试数据 ====================
np.random.seed(seed)

total = block_num * nq * ni

indists_flat = np.random.uniform(100, 1000.0, total).astype(np.float32)

indists = indists_flat.reshape(block_num, nq, ni)

# ==================== 计算 vmdists ====================
# vmdists 的结构：[dist0, label0, dist1, label1, ...]
# dist 是 float32，label 是以 float32 字节存储的 uint32
nv = (ni + burst_len - 1) // burst_len
vmdists = np.zeros((block_num, nq, nv * 2), dtype=np.float32)

for b in range(block_num):
    for q in range(nq):
        dists = indists[b, q]
        for seg in range(nv):
            start = seg * burst_len
            end = min(start + burst_len, ni)
            seg_vals = dists[start:end]

            if asc == 0:
                extreme_val = np.max(seg_vals)
                offset = np.argmax(seg_vals)
            else:
                extreme_val = np.min(seg_vals)
                offset = np.argmin(seg_vals)

            vmdists[b, q, seg * 2 + 0] = extreme_val
            offset_uint32 = np.uint32(offset)
            vmdists[b, q, seg * 2 + 1] = np.frombuffer(np.array([offset_uint32], dtype=np.uint32), dtype=np.float32)[0]


# ==================== 保存原始数据 ====================
def save_bin_file(filename, data, dtype=None):
    if dtype is not None:
        data = data.astype(dtype)
    data.tofile(filename)
    print(f"Saved {data.shape} to {filename}, size: {os.path.getsize(filename)} bytes")


save_bin_file('indists.bin', indists, dtype=np.float32)
save_bin_file('vmdists.bin', vmdists, dtype=np.float32)

# ==================== 保存元数据 ====================
meta = {'block_num': block_num, 'nq': nq, 'ni': ni, 'burst_len': burst_len, 'k': k, 'asc': asc}
with open('topk_meta.txt', 'w', encoding='utf-8') as f:
    for key, v in meta.items():
        f.write(f"{key}={v}\n")

print(f"\nGenerated: block_num={block_num}, nq={nq}, ni={ni}, burst_len={burst_len}, k={k}, asc={asc}")

# ==================== 打印部分结果用于调试 ====================
print("\n" + "=" * 60)
print("生成结果预览 (前 2 个查询):")
print("=" * 60)

print("\nindists 前 10 个值:")
for q in range(min(2, nq)):
    values = indists[0, q]
    first_10 = values[:10]
    print(f"\n  Query {q}: {first_10}")

print("\nvmdists 摘要 (每段极值):")
for q in range(min(2, nq)):
    print(f"\n  Query {q}:")
    for i in range(min(5, nv)):
        val = vmdists[0, q, i * 2]
        off = int(vmdists[0, q, i * 2 + 1])
        print(f"    seg{i}: extreme={val:.3f} (offset={off})")

print("\n" + "=" * 60)
print("数据生成完成，请运行 C++ 测试代码进行 TopK 计算")
print("=" * 60)
