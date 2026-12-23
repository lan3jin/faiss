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
Faiss NPU BinaryFlat 性能测试

覆盖以下 BinaryFlat 变体 (NpuIndexBinaryFlat):
  - binary_hamming  : uint8 查询 → int32 Hamming 距离
  - binary_binfloat : fp32 查询 → fp16 相似度

用法:
  python test_binary_flat_performance.py

环境要求:
  export ASCEND_CUSTOM_OPP_PATH=/usr/local/Ascend/cann/opp/vendors/faiss_npu_math
"""

import argparse
import sys
import time

import numpy as np
import faiss


# ============================================================
#  工具函数
# ============================================================
def print_section(title):
    """打印分隔标题"""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)


def print_timing(label, elapsed, unit="ms"):
    """打印耗时信息"""
    print(f"  [{label}] 耗时: {elapsed:.3f} {unit}")


# ============================================================
#  数据准备
# ============================================================
def prepare_binary_data(d=256, nb=1000000, nq=128, seed=42):
    """准备 uint8 packed binary 数据库与查询"""
    rng = np.random.default_rng(seed)
    packed = rng.integers(0, 256, size=(nb + nq, d // 8), dtype=np.uint8)
    xb, xq = packed[:nb].copy(), packed[nb : nb + nq].copy()
    print(f"  Hamming 数据: dim={d}, 数据库={nb}, 查询={nq}, seed={seed}, dtype={xb.dtype}")
    return xb, xq


def prepare_binfloat_queries(d=256, nq=128, seed=42):
    """准备 BinaryFloat 的 fp32 查询"""
    rng = np.random.default_rng(seed)
    xq = rng.standard_normal((nq, d)).astype(np.float32)
    print(f"  BinaryFloat 查询: dim={d}, 查询={nq}, seed={seed}, dtype={xq.dtype}")
    return xq


# ============================================================
#  NPU 性能测试 (hamming / binfloat)
# ============================================================
def test_npu_binary(xb, xq, nq_list, k=10, warmup=1, repeat=3, mode="hamming", device=0):
    """NPU BinaryFlat 性能测试"""
    label = "Hamming (uint8 查询)" if mode == "hamming" else "BinaryFloat (fp32 查询)"
    print_section(f"NPU BinaryFlat 性能测试 ({label})")

    num_npus = faiss.get_num_npus()
    if num_npus == 0:
        print("  [错误] 未检测到 NPU 设备")
        return False
    print(f"  检测到 {num_npus} 个 NPU 设备")
    if device < 0 or device >= num_npus:
        print(f"  [错误] 设备号 {device} 无效，可用范围 0~{num_npus - 1}")
        return False

    try:
        res = faiss.StandardNpuResources()
        print("  获取 NPU 资源: OK\n")
    except Exception as e:  # pylint: disable=broad-except
        print(f"  [错误] 获取 NPU 资源失败: {e}")
        return False

    d = xb.shape[1] * 8

    # ---- Add ----
    print("Add 测试中...")
    config = faiss.NpuIndexBinaryFlatConfig()
    config.device = device
    npu_index = faiss.NpuIndexBinaryFlat(res, d, config)
    print(f"  创建 NPU 索引: device={device}")
    try:
        t0 = time.time()
        npu_index.add(xb)
        add_time = (time.time() - t0) * 1000
        print_timing("Add", add_time)
        print(f"  向量数量: {npu_index.ntotal}\n")
    except Exception as e:  # pylint: disable=broad-except
        print(f"  [错误] NPU add 失败: {e}")
        return False

    # ---- Search ----
    print(f"{'nq':<10} {'time(ms)':<15} {'QPS':<15}")
    print("-" * 40)

    ok = True
    for nq in nq_list:
        try:
            for _ in range(warmup):
                npu_index.search(xq[:nq], k)

            times = []
            for _ in range(repeat):
                t0 = time.time()
                npu_index.search(xq[:nq], k)
                times.append((time.time() - t0) * 1000)

            avg_time = float(np.mean(times))
            qps = 1000.0 * nq / avg_time
            print(f"{nq:<10} {avg_time:<15.3f} {qps:<15.2f}")

        except Exception as e:  # pylint: disable=broad-except
            print(f"  [错误] nq={nq} 搜索失败: {e}")
            ok = False

    print("-" * 40)
    return ok


# ============================================================
#  Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Faiss NPU BinaryFlat 性能测试")
    parser.add_argument('--nb', type=int, default=1000000, help='数据库向量数')
    parser.add_argument('--device', type=int, default=0, help='NPU 设备号')
    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("  Faiss NPU BinaryFlat 性能测试")
    print("  " + time.strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 80)

    d = 256
    nb = args.nb
    k = 10
    warmup = 1
    repeat = 3
    seed = 42
    nq_list = [1, 2, 4, 8, 16, 32, 64, 128]
    device = args.device

    print("\n[配置]")
    print(f"  NPU 设备号        = {device}")
    print(f"  维度 (dim)        = {d}")
    print(f"  数据库大小 (nb)   = {nb}")
    print(f"  返回近邻数 (k)    = {k}")
    print(f"  预热次数 (warmup) = {warmup}")
    print(f"  重复次数 (repeat) = {repeat}")
    print(f"  nq 列表           = {nq_list}")

    results = []

    print("\n生成 Hamming 随机数据中...")
    xb, xq_bin = prepare_binary_data(d=d, nb=nb, nq=max(nq_list), seed=seed)
    print("Hamming 数据生成完成\n")

    ok = test_npu_binary(xb, xq_bin, nq_list, k, warmup, repeat, mode="hamming", device=device)
    if ok:
        results.append(("binary_hamming", 'PASS'))
    else:
        num_npus = faiss.get_num_npus()
        results.append(("binary_hamming", 'SKIP (无NPU)' if num_npus == 0 else 'FAIL'))

    print("\n生成 BinaryFloat 查询中...")
    xq_float = prepare_binfloat_queries(d=d, nq=max(nq_list), seed=seed + 1)
    print("BinaryFloat 查询生成完成\n")

    ok = test_npu_binary(xb, xq_float, nq_list, k, warmup, repeat, mode="binfloat", device=device)
    if ok:
        results.append(("binary_binfloat", 'PASS'))
    else:
        num_npus = faiss.get_num_npus()
        results.append(("binary_binfloat", 'SKIP (无NPU)' if num_npus == 0 else 'FAIL'))

    # ── 汇总 ──
    print("\n" + "=" * 80)
    print("  测试汇总")
    print("=" * 80)
    n_pass = sum(1 for _, s in results if s == 'PASS')
    n_fail = sum(1 for _, s in results if s == 'FAIL')
    n_skip = sum(1 for _, s in results if s.startswith('SKIP'))
    print(f"\n  {'变体':<20} {'结果':<15}")
    print(f"  {'-' * 20} {'-' * 15}")
    for variant, status in results:
        print(f"  {variant:<20} {status:<15}")
    print(f"\n  总计: {n_pass} 通过, {n_fail} 失败, {n_skip} 跳过 / {len(results)}")

    print("\n" + "=" * 80)
    if n_fail > 0:
        print("  [FAIL] 存在未通过的测试，请检查上述错误日志")
        print("=" * 80 + "\n")
        sys.exit(1)
    else:
        print("  [PASS] 全部测试通过")
        print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
