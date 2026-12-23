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

# faiss_topk_flat_cpu_generate.py
# pylint: disable=duplicate-code
import numpy as np
import os

# ==================== 配置参数 ====================
block_num = 1  # 块数量
nq = 2  # 查询数量
ni = 10000  # 底库数量
burst_len = 64  # 突发长度
k = 10  # TopK
asc = 0  # 排序方向：0=降序，1=升序
seed = 42  # 随机种子

# ==================== 生成测试数据 ====================
np.random.seed(seed)

# 计算总数据量
total = block_num * nq * ni

# ===== 生成 [0, 1000) 内所有唯一的 float16 正值 =====
# 枚举所有有限正 float16（bit pattern 0x0001 ~ 0x7BFF）
bits = np.arange(1, 0x7C00, dtype=np.uint16)  # 跳过 0x0000 (+0)
all_f16 = bits.view(np.float16)

# 筛选 < 1000 的
valid_f16 = all_f16[all_f16 < np.float16(1000.0)]
print(f"[0, 1000) 内 float16 唯一正值数量：{len(valid_f16)}")

if total > len(valid_f16):
    raise ValueError(f"需要 {total} 个值，但 [0,1000) 内只有 {len(valid_f16)} 个唯一 float16 值")

# 随机打乱并取前 total 个
np.random.shuffle(valid_f16)
indists_flat = valid_f16[:total]

# reshape 到 (block_num, nq, ni)
indists = indists_flat.reshape(block_num, nq, ni)

# ==================== 计算 vmdists ====================
# Compute vmdists: [block, nq, nv*2], uint16
nv = (ni + burst_len - 1) // burst_len
vmdists = np.zeros((block_num, nq, nv * 2), dtype=np.uint16)

for b in range(block_num):
    for q in range(nq):
        dists = indists[b, q]
        for seg in range(nv):
            start = seg * burst_len
            end = min(start + burst_len, ni)
            seg_vals = dists[start:end]

            if asc == 0:
                # 降序：取最大值
                extreme_val = np.max(seg_vals)
                offset = np.argmax(seg_vals)
            else:
                # 升序：取最小值
                extreme_val = np.min(seg_vals)
                offset = np.argmin(seg_vals)

            vmdists[b, q, seg * 2 + 0] = extreme_val.view(np.uint16)
            vmdists[b, q, seg * 2 + 1] = np.uint16(offset)


# ==================== 保存原始数据 ====================
def save_bin_file(filename, data, dtype=None):
    """保存数据到 bin 文件"""
    if dtype is not None:
        data = data.astype(dtype)
    data.tofile(filename)
    print(f"Saved {data.shape} to {filename}, size: {os.path.getsize(filename)} bytes")


save_bin_file('indists.bin', indists, dtype=np.float16)
save_bin_file('vmdists.bin', vmdists, dtype=np.uint16)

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

# 打印每个 query 的前 10 个 indists 值
print("\nindists 前 10 个值:")
for q in range(min(2, nq)):
    values = indists[0, q]
    first_10 = values[:10]
    print(f"\n  Query {q}: {first_10}")

# 打印 vmdists 摘要
print("\nvmdists 摘要 (每段极值):")
for q in range(min(2, nq)):
    print(f"\n  Query {q}:")
    for i in range(min(5, nv)):
        val = vmdists[0, q, i * 2].view(np.float16)
        off = vmdists[0, q, i * 2 + 1]
        print(f"    seg{i}: extreme={val:.3f} (offset={off})")

print("\n" + "=" * 60)
print("数据生成完成，请运行 C++ 测试代码进行 TopK 计算")
print("=" * 60)
