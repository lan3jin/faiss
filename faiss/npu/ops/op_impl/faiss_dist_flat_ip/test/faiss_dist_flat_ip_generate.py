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

# ==================== 配置参数 ====================
CODE_NUM = 5120  # 码本数量
dim = 256  # 向量维度
query_num = 2  # 查询数量
zregion_height = 16  # Z 区域高度
seed = 42  # 随机种子

# ==================== 生成测试数据 ====================
np.random.seed(seed)

# ===== 生成 queries [query_num, dim] float16 =====
queries = np.random.uniform(-1, 1, (query_num, dim)).astype(np.float16)

# ===== 生成 shaped [CODE_NUM / zregion_height, dim / 16, zregion_height, 16] float16 =====
shaped = np.random.uniform(-1, 1, (CODE_NUM // zregion_height, dim // 16, zregion_height, 16)).astype(np.float16)


# ==================== 保存数据到 bin 文件 ====================
def save_bin_file(filename, data, dtype=None):
    """保存数据到 bin 文件"""
    if dtype is not None:
        data = data.astype(dtype)
    data.tofile(filename)
    print(f"Saved {data.shape} to {filename}, size: {os.path.getsize(filename)} bytes")


save_bin_file('ip_queries.bin', queries, dtype=np.float16)
save_bin_file('ip_shaped.bin', shaped, dtype=np.float16)

# ==================== 保存元数据 ====================
meta = {'CODE_NUM': CODE_NUM, 'dim': dim, 'query_num': query_num, 'zregion_height': zregion_height}
with open('ip_meta.txt', 'w', encoding='utf-8') as f:
    for k, v in meta.items():
        f.write(f"{k}={v}\n")

print(f"\nGenerated: CODE_NUM={CODE_NUM}, dim={dim}, query_num={query_num}")

# ==================== 计算期望输出（Python 基准）====================
# 重构原始码本并计算内积距离
flat_codes = shaped.reshape(CODE_NUM, dim)
expected_dist = np.zeros((query_num, CODE_NUM), dtype=np.float16)

for q in range(query_num):
    expected_dist[q] = np.dot(flat_codes, queries[q])

# 保存期望结果用于对比
save_bin_file('ip_expected_dist.bin', expected_dist, dtype=np.float16)

print("\n" + "=" * 60)
print("数据生成完成，请运行 C++ 测试代码进行 Distance Flat IP 计算")
print("=" * 60)
