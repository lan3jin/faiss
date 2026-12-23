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
Faiss NPU 性能测试

覆盖以下 Flat 变体:
  - NPU_FlatIP_FP16  : NPU FP16 内积
  - NPU_FlatL2_FP16  : NPU FP16 L2 距离
  - INT8_FlatIP      : NPU INT8 内积
  - INT8_FlatL2      : NPU INT8 L2 距离

用法:
  python test_flat_performance.py

环境要求:
  export ASCEND_CUSTOM_OPP_PATH=/usr/local/Ascend/cann/opp/vendors/faiss_npu_math
"""

# pylint: disable=R0801

import argparse
import sys
import numpy as np
import faiss
import time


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
def prepare_data(d=512, nb=1000000, nq=128, seed=5678):
    """准备 FP16 测试数据 (模拟 NPU FlatIndex 内部 fp16 存储)"""
    np.random.seed(seed)
    xb = np.random.random((nb, d)).astype('float32')
    xq = np.random.random((nq, d)).astype('float32')
    # 过 fp16 量化，模拟 add 时的 Half 存储
    xb = xb.astype('float16').astype('float32')
    xq = xq.astype('float16').astype('float32')
    norms = np.linalg.norm(xb, axis=1, keepdims=True)
    norms[norms == 0] = 1
    xb = xb / norms
    norms = np.linalg.norm(xq, axis=1, keepdims=True)
    norms[norms == 0] = 1
    xq = xq / norms
    print(f"  FP16 数据: dim={d}, 数据库={nb}, 查询={nq}, seed={seed}, dtype={xb.dtype}")
    return xb, xq


def prepare_int8_data(d=512, nb=1000000, nq=128, seed=6789):
    """准备 INT8 测试数据"""
    rng = np.random.default_rng(seed)
    xb = rng.integers(-32, 33, size=(nb, d), dtype=np.int8)
    xq = rng.integers(-32, 33, size=(nq, d), dtype=np.int8)
    print(f"  INT8 数据: dim={d}, 数据库={nb}, 查询={nq}, seed={seed}")
    return xb, xq


def make_int8_npu_config(device=0):
    """创建 NPU INT8 Flat 索引配置"""
    config = faiss.NpuIndexFlatConfig()
    for name, value in (
        ('device', device),
        ('storageType', faiss.NpuFlatStorageInt8),
    ):
        setattr(config, name, value)
    return config


# ============================================================
#  NPU FP16 性能测试 (flatl2 / flatip)
# ============================================================
def test_npu_fp16(xb, xq, nq_list, k=10, warmup=1, repeat=3, metric='IP', device=0):
    """NPU FP16 索引性能测试"""
    metric_label = f"Flat{metric} FP16"
    print_section(f"NPU FP16 性能测试 ({metric_label})")

    num_npus = faiss.get_num_npus()
    if num_npus == 0:
        print("  [错误] 未检测到 NPU 设备")
        return False
    print(f"  检测到 {num_npus} 个 NPU 设备")
    if device < 0 or device >= num_npus:
        print(f"  [错误] 设备号 {device} 无效，可用范围 0~{num_npus - 1}")
        return False

    try:
        res = faiss.StandardNpuResources().getResources()
        print("  获取 NPU 资源: OK\n")
    except Exception as e:
        print(f"  [错误] 获取 NPU 资源失败: {e}")
        return False

    d = xb.shape[1]

    # ---- Add ----
    print("Add 测试中...")
    config = faiss.NpuIndexFlatConfig()
    config.device = device
    if metric == 'L2':
        npu_index = faiss.NpuIndexFlatL2(res, d, config)
    else:
        npu_index = faiss.NpuIndexFlatIP(res, d, config)
    try:
        t0 = time.time()
        npu_index.add(xb)
        add_time = (time.time() - t0) * 1000
        print_timing("Add", add_time)
        print(f"  向量数量: {npu_index.ntotal}\n")
    except Exception as e:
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

            avg_time = np.mean(times)
            qps = 1000.0 * nq / avg_time
            print(f"{nq:<10} {avg_time:<15.3f} {qps:<15.2f}")

        except Exception as e:
            print(f"  [错误] nq={nq} 搜索失败: {e}")
            ok = False

    print("-" * 40)
    return ok


# ============================================================
#  NPU INT8 性能测试 (flatint8l2 / flatint8cos)
# ============================================================
def test_npu_int8(xb, xq, nq_list, k=10, warmup=1, repeat=3, metric='IP', device=0):
    """NPU INT8 索引性能测试"""
    metric_label = f"INT8_{'IP' if metric == 'IP' else 'L2'}"
    print_section(f"NPU INT8 性能测试 ({metric_label})")

    num_npus = faiss.get_num_npus()
    if num_npus == 0:
        print("  [错误] 未检测到 NPU 设备")
        return 'skip'
    print(f"  检测到 {num_npus} 个 NPU 设备")
    if device < 0 or device >= num_npus:
        print(f"  [错误] 设备号 {device} 无效，可用范围 0~{num_npus - 1}")
        return 'fail'

    try:
        res = faiss.StandardNpuResources().getResources()
        print("  获取 NPU 资源: OK\n")
    except Exception as e:
        print(f"  [错误] 获取 NPU 资源失败: {e}")
        return 'fail'

    d = xb.shape[1]

    # ---- Add ----
    print("Add 测试中...")
    config = make_int8_npu_config(device=device)
    if metric == 'L2':
        npu_index = faiss.NpuIndexFlatL2(res, d, config)
    else:
        npu_index = faiss.NpuIndexFlatIP(res, d, config)
    try:
        t0 = time.time()
        npu_index.add(xb)
        add_time = (time.time() - t0) * 1000
        print_timing("Add", add_time)
        print(f"  向量数量: {npu_index.ntotal}\n")
    except Exception as e:
        print(f"  [错误] NPU add 失败: {e}")
        return 'fail'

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

            avg_time = np.mean(times)
            qps = 1000.0 * nq / avg_time
            print(f"{nq:<10} {avg_time:<15.3f} {qps:<15.2f}")

        except Exception as e:
            print(f"  [错误] nq={nq} 搜索失败: {e}")
            ok = False

    print("-" * 40)
    return 'pass' if ok else 'fail'


# ============================================================
#  Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Faiss NPU Flat 性能测试")
    parser.add_argument('--nb', type=int, default=1000000, help='数据库向量数')
    parser.add_argument('--d', type=int, default=512, help='向量维度')
    parser.add_argument('--device', type=int, default=0, help='NPU 设备号')
    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("  Faiss NPU 性能测试")
    print("  " + time.strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 80)

    d = args.d
    nb = args.nb
    k = 10
    warmup = 1
    repeat = 3
    nq_list = [1, 2, 4, 8, 16, 32, 64, 128]
    device = args.device

    print("\n[配置]")
    print(f"  维度 (dim)        = {d}")
    print(f"  数据库大小 (nb)   = {nb}")
    print(f"  返回近邻数 (k)    = {k}")
    print(f"  预热次数 (warmup) = {warmup}")
    print(f"  重复次数 (repeat) = {repeat}")
    print(f"  nq 列表           = {nq_list}")
    print(f"  NPU 设备号        = {device}")

    results = []

    # ---- NPU FP16 (IP + L2) ----
    print("\n生成 FP16 随机数据中...")
    xb, xq = prepare_data(d=d, nb=nb, nq=max(nq_list))
    print("FP16 数据生成完成\n")

    for metric, variant in [('IP', 'NPU_FlatIP_FP16'), ('L2', 'NPU_FlatL2_FP16')]:
        ok = test_npu_fp16(xb, xq, nq_list, k, warmup, repeat, metric=metric, device=device)
        if ok:
            results.append((variant, 'PASS'))
        else:
            num_npus = faiss.get_num_npus()
            results.append((variant, 'SKIP (无NPU)' if num_npus == 0 else 'FAIL'))

    # ---- NPU INT8 (IP + L2) ----
    print("\n生成 INT8 随机数据中...")
    xb_int8, xq_int8 = prepare_int8_data(d=d, nb=nb, nq=max(nq_list))
    print("INT8 数据生成完成\n")

    for metric, variant in [('IP', 'INT8_FlatIP'), ('L2', 'INT8_FlatL2')]:
        st = test_npu_int8(xb_int8, xq_int8, nq_list, k, warmup, repeat, metric=metric, device=device)
        if st == 'pass':
            results.append((variant, 'PASS'))
        elif st == 'skip':
            results.append((variant, 'SKIP (无NPU)'))
        else:
            results.append((variant, 'FAIL'))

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
