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
import numpy as np
import os

# ==================== 配置参数 ====================
CODE_NUM = 5120  # 底库向量数量
dim = 512  # 向量维度（位）
query_num = 2  # 查询数量
zregion_height = 16  # 底库 4D shape 的 Z 区域高度
core_num = 40  # AICORE 数量
seed = 42  # 随机种子

code_size = dim // 8  # packed 字节数

# ==================== 生成测试数据 ====================
np.random.seed(seed)


# 每个字节只取 0x00 或 0xFF（字节内 8 位一致），
# 使参考结果不依赖硬件 bit 展开顺序，保证确定性。
def sgn_bytes(b):
    # 0xFF -> +1, 0x00 -> -1
    return ((b.astype(np.int16) & 1) * 2 - 1).astype(np.float32)


# queries [query_num, code_size] packed uint8
queries = np.random.randint(0, 2, (query_num, code_size), dtype=np.uint8) * 0xFF

# base 逻辑上是 [CODE_NUM, code_size] 的 packed uint8。
# kernel 按 4D [CODE_NUM/zregion_height, code_size/32, zregion_height, 32] 的
# z-region 顺序读取，所以落盘前要把 [G][R][C][32] 转成 [G][C][R][32]。
base = np.random.randint(0, 2, (CODE_NUM, code_size), dtype=np.uint8) * 0xFF
chunk_num = code_size // 32
base_shaped = base.reshape(CODE_NUM // zregion_height, zregion_height, chunk_num, 32)
base_shaped = base_shaped.transpose(0, 2, 1, 3).copy()


# ==================== 保存数据到 bin 文件 ====================
def save_bin_file(filename, data):
    data.tofile(filename)
    print(f"Saved {data.shape} to {filename}, size: {os.path.getsize(filename)} bytes")


save_bin_file('hamming_queries.bin', queries)
save_bin_file('hamming_base.bin', base_shaped)

# ==================== 保存元数据 ====================
meta = {
    'CODE_NUM': CODE_NUM,
    'dim': dim,
    'query_num': query_num,
    'zregion_height': zregion_height,
    'core_num': core_num,
}
with open('hamming_meta.txt', 'w', encoding='utf-8') as f:
    for k, v in meta.items():
        f.write(f"{k}={v}\n")

print(f"\nGenerated: CODE_NUM={CODE_NUM}, dim={dim}, code_size={code_size}, query_num={query_num}")

# ==================== 计算期望输出（Python 基准）====================
# dot = sum_i sgn(q_i) * sgn(x_i)；每个字节 8 位一致，故 dot = 8 * sum_j sgn(q_j) * sgn(x_j)
q_sgn = sgn_bytes(queries)  # (query_num, code_size)
x_sgn = sgn_bytes(base)  # (CODE_NUM, code_size)
expected_dot = 8.0 * (q_sgn @ x_sgn.T)  # (query_num, CODE_NUM)
expected_dist = expected_dot.astype(np.float16)

# 保存期望结果用于对比
save_bin_file('hamming_expected_dist.bin', expected_dist)

print("\n" + "=" * 60)
print("数据生成完成，请运行 C++ 测试代码进行 Distance Flat Hamming 计算")
print("=" * 60)
