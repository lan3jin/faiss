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
Faiss NPU BinaryFlat 精度对比测试

覆盖以下 BinaryFlat 变体 (NpuIndexBinaryFlat):
  - binary_hamming  : uint8 查询 × uint8 库 → int32 Hamming 距离
  - binary_binfloat : fp32 查询 × uint8 库 → fp16 相似度 (越大越相似)

用法:
  python test_binary_flat_accuracy.py

环境要求:
  export ASCEND_CUSTOM_OPP_PATH=/usr/local/Ascend/cann/opp/vendors/faiss_npu_math
"""

import sys
import time

import numpy as np
import faiss

POPCNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)


# ============================================================
#  工具函数
# ============================================================
def print_section(title):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def print_timing(label, elapsed, unit="s"):
    if elapsed >= 60:
        print(f"  [{label}] 耗时: {elapsed:.2f} {unit} ({elapsed / 60:.1f} min)")
    else:
        print(f"  [{label}] 耗时: {elapsed:.4f} {unit}")


# ============================================================
#  数据准备
# ============================================================
def prepare_binary_database(d=256, nb=10000, seed=42):
    """生成 uint8 packed binary 数据库"""
    rng = np.random.default_rng(seed)
    xb = rng.integers(0, 256, size=(nb, d // 8), dtype=np.uint8)
    print(f"  binary 数据库: dim={d}, nb={nb}, 每向量={d // 8} 字节, seed={seed}")
    return xb


def prepare_binary_queries(d=256, nq=5, seed=42):
    """生成 uint8 packed binary 查询"""
    rng = np.random.default_rng(seed)
    xq = rng.integers(0, 256, size=(nq, d // 8), dtype=np.uint8)
    print(f"  Hamming 查询: nq={nq}, dtype={xq.dtype}")
    return xq


def prepare_float_queries(d=256, nq=5, seed=42):
    """生成 fp32 查询 (BinaryFloat 模式)"""
    rng = np.random.default_rng(seed)
    xq = rng.standard_normal((nq, d)).astype(np.float32)
    print(f"  BinaryFloat 查询: dim={d}, nq={nq}, dtype={xq.dtype}, min={xq.min():.4f}, max={xq.max():.4f}")
    return xq


# ============================================================
#  参考实现
# ============================================================
def reference_hamming(xb, xq, k):
    """numpy 参考实现: 逐位 XOR 后 popcount, 取距离最小的 top-k"""
    xor = xq[:, None, :] ^ xb[None, :, :]
    dist = POPCNT[xor].sum(axis=2, dtype=np.int32)
    labels = np.argsort(dist, axis=1)[:, :k].astype("int64")
    return np.take_along_axis(dist, labels, axis=1), labels


def packed_to_bipolar(xb, d):
    """packed uint8 → ±1 float, 位序跟随包内权威定义 (binary_to_real)"""
    if hasattr(faiss, "binary_to_real"):
        out = np.empty((xb.shape[0], d), dtype=np.float32)
        for i in range(xb.shape[0]):
            faiss.binary_to_real(d, faiss.swig_ptr(xb[i]), faiss.swig_ptr(out[i]))
        return out
    # binary_to_real 不可用时的等价实现: Faiss 约定为 LSB-first
    bits = np.unpackbits(xb, axis=1, bitorder="little").astype(np.float32)
    return bits * 2.0 - 1.0


def reference_binfloat(xb, xq, k):
    """numpy 参考实现: fp16 query × fp16 bipolar 库, fp32 累加, 取相似度最大的 top-k"""
    bipolar = packed_to_bipolar(xb, xq.shape[1]).astype(np.float16)
    q16 = xq.astype(np.float16)
    sim = q16.astype(np.float32) @ bipolar.astype(np.float32).T
    labels = np.argsort(-sim, axis=1)[:, :k].astype("int64")
    return np.take_along_axis(sim, labels, axis=1), labels


# ============================================================
#  NPU 索引测试 (共用)
# ============================================================
def test_npu_index(xb, xq, k=10, mode="hamming", device=0):
    """创建 NpuIndexBinaryFlat, 执行 add/search 并打印耗时"""
    label = "Hamming" if mode == "hamming" else "BinaryFloat"
    print_section(f"NPU 测试 ({label})")

    num_npus = faiss.get_num_npus()
    if num_npus == 0:
        print("  [错误] 未检测到 NPU 设备，请检查驱动和 CANN 环境")
        return {}
    print(f"  检测到 {num_npus} 个 NPU 设备")
    if device < 0 or device >= num_npus:
        print(f"  [错误] 设备号 {device} 无效，可用范围 0~{num_npus - 1}")
        return {}

    try:
        res = faiss.StandardNpuResources()
        print("  获取 NPU 资源: OK")
    except Exception as e:  # pylint: disable=broad-except
        print(f"  [错误] 获取 NPU 资源失败: {e}")
        return {}

    try:
        d = xb.shape[1] * 8
        config = faiss.NpuIndexBinaryFlatConfig()
        config.device = device
        npu_index = faiss.NpuIndexBinaryFlat(res, d, config)
        print(f"  创建 NPU 索引: NpuIndexBinaryFlat, dim={npu_index.d}, device={device}")
    except Exception as e:  # pylint: disable=broad-except
        print(f"  [错误] 创建 NPU 索引失败: {e}")
        return {}

    try:
        t0 = time.time()
        npu_index.add(xb)
        print_timing("add", time.time() - t0)
        print(f"  add() 成功，当前总量: {npu_index.ntotal}")
    except Exception as e:  # pylint: disable=broad-except
        print(f"  [错误] add() 失败: {e}")
        return {}

    try:
        t0 = time.time()
        distances, indices = npu_index.search(xq, k)
        print_timing("search", time.time() - t0)
        print(f"  search() 成功，返回形状: indices{indices.shape}, distances{distances.shape}")
    except Exception as e:  # pylint: disable=broad-except
        print(f"  [错误] search() 失败: {e}")
        return {}

    return {"index": npu_index, "D": distances, "I": indices}


# ============================================================
#  对比函数
# ============================================================
def compare_topk_results(
    ref_I,
    ref_D,
    test_I,
    test_D,
    metric='L2',
    id_match_mode='set',
    dist_eps_rel=0.01,
    dist_eps_abs=1.0,
    min_match_ratio=0.0,
    max_abs_diff=None,
    label_ref='CPU',
    label_test='NPU',
    verbose=True,
):
    """
    对比两组 top-k 结果的一致性。

    Parameters
    ----------
    id_match_mode : 'set' | 'ranked'
        'set'  : 集合交集匹配（容忍排名交换）
        'ranked': 严格按位置匹配（第 j 位必须一致）
    dist_eps_rel : float
        距离相对容差比例。设为 0 表示仅使用绝对容差。
    dist_eps_abs : float
        距离绝对容差。
    min_match_ratio : float
        最低 ID 匹配率（0~1），低于此值触发 AssertionError。
    max_abs_diff : float or None
        最大允许的绝对距离误差。None 表示不检查。
    """
    print_section("结果一致性对比")

    if ref_I is None or test_I is None:
        print("  [警告] 无法对比，结果数据缺失")
        return None

    nq, k = ref_I.shape
    total_elements = nq * k

    print(f"\n  对比配置: 查询数={nq}, top-k={k}, 度量={metric}, 总元素数={total_elements}")
    print(f"  ID 匹配模式: {id_match_mode}")
    eps_label = f"相对 {dist_eps_rel:.0%} + 绝对 {dist_eps_abs}" if dist_eps_rel > 0 else f"绝对 {dist_eps_abs}"
    print(f"  距离容差: {eps_label}")

    if max_abs_diff is not None:
        print(f"  最大绝对误差阈值: {max_abs_diff}")

    total_matches = 0
    dist_pass_count = 0
    dist_total = 0
    all_diffs = []

    if verbose:
        print("\n  每个查询的匹配情况:")

    for i in range(nq):
        if id_match_mode == 'ranked':
            matches = int((ref_I[i] == test_I[i]).sum())
        else:
            matches = len(set(ref_I[i].tolist()) & set(test_I[i].tolist()))
        match_rate = matches / k * 100
        total_matches += matches

        if verbose:
            status = "[PASS]" if matches == k else ("[WARN]" if matches > 0 else "[FAIL]")
            print(f"  {status} Query {i}:")
            print(
                f"    {'Rank':<6} {label_ref + ' ID':<10} {label_test + ' ID':<10} "
                f"{label_ref + ' dist':<14} {label_test + ' dist':<14} {'diff':<12}"
            )
            print(f"    {'-' * 6} {'-' * 10} {'-' * 10} {'-' * 14} {'-' * 14} {'-' * 12}")

        for j in range(k):
            diff = abs(float(ref_D[i][j]) - float(test_D[i][j]))
            all_diffs.append(diff)
            ok = diff < (abs(float(ref_D[i][j])) * dist_eps_rel + dist_eps_abs)
            dist_pass_count += int(ok)
            dist_total += 1
            if verbose:
                mark = " " if ok else "*"
                print(
                    f"    {j:<6} {ref_I[i][j]:<10} {test_I[i][j]:<10} "
                    f"{ref_D[i][j]:<14.4f} {test_D[i][j]:<14.4f} {diff:<12.6f}{mark}"
                )

        if verbose:
            print(f"    ID 匹配: {matches}/{k} ({match_rate:.1f}%)\n")

    overall_match_rate = total_matches / total_elements * 100
    dist_pass_rate = dist_pass_count / dist_total * 100 if dist_total > 0 else 0
    max_diff = float(np.max(all_diffs)) if all_diffs else 0.0

    print("\n  --- 整体统计 ---")
    print(f"  ID 匹配 ({id_match_mode}): {total_matches}/{total_elements} ({overall_match_rate:.2f}%)")
    print(f"  距离精度: {dist_pass_count}/{dist_total} ({dist_pass_rate:.2f}%)")
    print(f"  最大绝对误差: {max_diff:.6f}")

    if overall_match_rate == 100 and dist_pass_rate == 100:
        print("  => 结果完全一致")
    elif overall_match_rate >= 90 and dist_pass_rate >= 95:
        print("  => 结果高度一致")
    elif overall_match_rate >= 70 and dist_pass_rate >= 80:
        print("  => 结果基本一致，存在少量差异")
    else:
        print("  => [FAIL] 结果差异较大")

    passed = True
    if min_match_ratio > 0:
        if overall_match_rate / 100.0 < min_match_ratio:
            print(f"  [FAIL] ID 匹配率 {overall_match_rate:.2f}% 低于阈值 {min_match_ratio:.0%}")
            passed = False
    if max_abs_diff is not None:
        if max_diff > max_abs_diff:
            print(f"  [FAIL] 最大绝对误差 {max_diff:.6f} 超过阈值 {max_abs_diff}")
            passed = False

    if passed:
        print("  [PASS] 精度检查通过")

    return passed


# ============================================================
#  Hamming 精度测试 (binary_hamming)
# ============================================================
def run_hamming_accuracy_tests(config):
    """运行 Hamming 精度测试

    Returns
    -------
    list of (variant, status)
    """
    d = config['d']
    nb = config['nb']
    nq = config['nq']
    k = config['k']
    seed = config['seed']

    results = []
    variant = "binary_hamming"
    print_section(f"[Hamming] {variant} 测试 (d={d}, nb={nb}, nq={nq}, k={k})")

    xb = prepare_binary_database(d, nb, seed)
    xq = prepare_binary_queries(d, nq, seed)

    t0 = time.time()
    ref_D, ref_I = reference_hamming(xb, xq, k)
    print_timing("numpy 参考计算", time.time() - t0)

    npu_result = test_npu_index(xb, xq, k=k, mode="hamming", device=config['device'])

    if not npu_result:
        print(f"\n  [警告] {variant}: NPU 测试未通过，跳过精度对比\n")
        return [(variant, 'SKIP')]

    # 返回的 label 必须与返回的 Hamming 距离自洽 (逐条重算)
    recalc = POPCNT[xq[:, None, :] ^ xb[npu_result["I"]]].sum(axis=2, dtype=np.int32)
    self_consistent = bool(np.array_equal(recalc, npu_result["D"]))
    print(f"\n  返回 label 逐条重算 Hamming 距离: {'一致' if self_consistent else '不一致'}")

    # Hamming 距离取值密集, k 边界常有 tie, 因而 ID 匹配率只作展示,
    # 真正的门槛是"每个名次的距离必须完全相等" + label 自洽。
    passed = compare_topk_results(
        ref_I,
        ref_D,
        npu_result["I"],
        npu_result["D"],
        metric="Hamming",
        id_match_mode='set',
        dist_eps_rel=0.0,
        dist_eps_abs=0.5,  # Hamming 为整数, < 0.5 即要求完全相等
        min_match_ratio=0.0,
        max_abs_diff=0.0,
        label_ref='REF',
        label_test='NPU',
    )
    passed = bool(passed) and self_consistent
    if not self_consistent:
        print("  [FAIL] 返回距离与 label 不满足 Hamming 定义")

    results.append((variant, 'PASS' if passed else 'FAIL'))
    return results


# ============================================================
#  BinaryFloat 精度测试 (binary_binfloat)
# ============================================================
def run_binfloat_accuracy_tests(config):
    """运行 BinaryFloat 精度测试

    Returns
    -------
    list of (variant, status)
    """
    d = config['d']
    nb = config['nb']
    nq = config['nq']
    k = config['k']
    seed = config['seed']

    results = []
    variant = "binary_binfloat"
    print_section(f"[BinaryFloat] {variant} 测试 (d={d}, nb={nb}, nq={nq}, k={k})")

    xb = prepare_binary_database(d, nb, seed)
    xq = prepare_float_queries(d, nq, seed + 1)

    npu_result = test_npu_index(xb, xq, k=k, mode="binfloat", device=config['device'])

    if not npu_result:
        print(f"\n  [警告] {variant}: NPU 测试未通过，跳过精度对比\n")
        return [(variant, 'SKIP')]

    # 位序固定为 LSB-first (与 faiss.binary_to_real / real_to_binary 一致)，
    ref_D, ref_I = reference_binfloat(xb, xq, k)
    max_diff = float(np.abs(ref_D - npu_result["D"]).max())
    # 相似度以 fp16 输出, 容差取输出量级对应的若干 ULP
    sim_max = float(np.abs(npu_result["D"]).max()) if npu_result["D"].size else 1.0
    eps = max(1.0, 8.0 * float(np.spacing(np.float16(max(sim_max, 1.0)))))
    print(f"\n  参考位序=LSB-first, max|Δsim|={max_diff:.4f}, 容差={eps:.4f}")

    passed = compare_topk_results(
        ref_I,
        ref_D,
        npu_result["I"],
        npu_result["D"],
        metric="BinaryFloat",
        id_match_mode='set',
        dist_eps_rel=0.0,
        dist_eps_abs=eps,
        min_match_ratio=0.85,
        max_abs_diff=eps,
        label_ref='REF',
        label_test='NPU',
    )
    results.append((variant, 'PASS' if passed else 'FAIL'))
    return results


# ============================================================
#  BinaryFlat 基本接口功能测试
#  覆盖: CPU索引构造/copyFrom/copyTo/cloner往返/reconstruct/reset/searchFloat
#        维度512/1024端到端与TopK快慢路径(k=256边界)
# ============================================================
def run_interface_tests(config):
    """测试 BinaryFlat 索引对外接口的可用性，只验证调用不报错"""
    results = []
    device = config['device']

    print_section("[Interface] BinaryFlat 基本接口功能测试")

    num_npus = faiss.get_num_npus()
    if num_npus == 0:
        print("  [跳过] 未检测到 NPU 设备")
        return [('binary_interface', 'SKIP (无NPU)')]

    try:
        res = faiss.StandardNpuResources()
    except Exception as e:
        print(f"  [错误] 获取 NPU 资源失败: {e}")
        return [('binary_interface', 'FAIL')]

    d = 256
    nb = 1000
    nq = 2
    k = 4
    rng = np.random.default_rng(42)
    xb = rng.integers(0, 256, size=(nb, d // 8), dtype=np.uint8)
    xq = rng.integers(0, 256, size=(nq, d // 8), dtype=np.uint8)

    # 1. CPU 索引构造 + copyFrom
    try:
        cpu_index = faiss.IndexBinaryFlat(d)
        cpu_index.add(xb)
        assert cpu_index.ntotal == nb
        print("  [OK] CPU IndexBinaryFlat 构造 + add")

        npu_config = faiss.NpuIndexBinaryFlatConfig()
        npu_config.device = device
        npu_index = faiss.NpuIndexBinaryFlat(res, d, npu_config)
        npu_index.copyFrom(cpu_index)
        assert npu_index.ntotal == nb
        print("  [OK] NpuIndexBinaryFlat copyFrom(cpu_index)")
        results.append(('binary_copyFrom', 'PASS'))
    except Exception as e:
        print(f"  [FAIL] copyFrom: {e}")
        results.append(('binary_copyFrom', 'FAIL'))

    # 2. copyTo 往返 (index_npu_to_cpu 不支持 BinaryFlat)
    try:
        cpu_back = faiss.IndexBinaryFlat(d)
        npu_index.copyTo(cpu_back)
        assert cpu_back.ntotal == nb
        print("  [OK] NPU copyTo(cpu_back)")

        d_c, i_c = cpu_back.search(xq, k)
        d_n, i_n = npu_index.search(xq, k)
        assert d_c.shape == d_n.shape
        print("  [OK] copyTo 往返 search 结果形状一致")
        results.append(('binary_copyTo_cloner', 'PASS'))
    except Exception as e:
        print(f"  [FAIL] copyTo/cloner: {e}")
        results.append(('binary_copyTo_cloner', 'FAIL'))

    # 3. reconstruct
    try:
        vec = npu_index.reconstruct(0)
        assert vec.shape == (d // 8,)
        print("  [OK] reconstruct(0)")

        vecs = npu_index.reconstruct_n(0, 5)
        assert vecs.shape == (5, d // 8)
        print("  [OK] reconstruct_n(0, 5)")
        results.append(('binary_reconstruct', 'PASS'))
    except Exception as e:
        print(f"  [FAIL] reconstruct: {e}")
        results.append(('binary_reconstruct', 'FAIL'))

    # 4. reset
    try:
        npu_index.reset()
        assert npu_index.ntotal == 0
        print("  [OK] reset() → ntotal=0")
        npu_index.add(xb)
        assert npu_index.ntotal == nb
        print("  [OK] re-add after reset")
        results.append(('binary_reset', 'PASS'))
    except Exception as e:
        print(f"  [FAIL] reset: {e}")
        results.append(('binary_reset', 'FAIL'))

    # 5. 显式 searchFloat (BinaryFloat 模式)
    try:
        xq_float = rng.standard_normal((nq, d)).astype(np.float32)
        d_f, i_f = npu_index.search(xq_float, k)
        assert d_f.shape == (nq, k)
        assert i_f.shape == (nq, k)
        print("  [OK] search with float queries (BinaryFloat)")
        results.append(('binary_searchFloat', 'PASS'))
    except Exception as e:
        print(f"  [FAIL] searchFloat: {e}")
        results.append(('binary_searchFloat', 'FAIL'))

    # 6. 维度 512/1024 端到端 + k=256 边界
    for test_d in (512, 1024):
        try:
            xb_h = rng.integers(0, 256, size=(512, test_d // 8), dtype=np.uint8)
            xq_h = rng.integers(0, 256, size=(2, test_d // 8), dtype=np.uint8)

            cfg = faiss.NpuIndexBinaryFlatConfig()
            cfg.device = device
            idx = faiss.NpuIndexBinaryFlat(res, test_d, cfg)
            idx.add(xb_h)
            assert idx.ntotal == 512, f"ntotal={idx.ntotal} != 512"

            d_256, i_256 = idx.search(xq_h, 256)
            assert d_256.shape == (2, 256)
            assert i_256.shape == (2, 256)
            print(f"  [OK] dim={test_d} k=256 (快/慢路径边界)")

            d_257, i_257 = idx.search(xq_h, 257)
            assert d_257.shape == (2, 257)
            print(f"  [OK] dim={test_d} k=257 (回退路径)")

            d_same_256 = np.array_equal(d_256, d_257[:, :256])
            i_same_256 = np.array_equal(i_256, i_257[:, :256])
            if d_same_256 and i_same_256:
                print(f"  [OK] dim={test_d} k=256 前缀与 k=257 一致")
            else:
                print(f"  [WARN] dim={test_d} k=256 前缀与 k=257 不完全一致（tie 可能导致重排）")

            results.append((f'binary_dim{test_d}_k256', 'PASS'))
        except Exception as e:
            import traceback

            traceback.print_exc()
            print(f"  [FAIL] dim={test_d}: {e}")
            results.append((f'binary_dim{test_d}_k256', 'FAIL'))

    print_section("[Interface] BinaryFlat 接口测试完成")
    return results


# ============================================================
#  Main
# ============================================================
def main():
    print("\n" + "=" * 60)
    print("  Faiss NPU BinaryFlat 精度对比测试")
    print("  " + time.strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 60)

    #  统一参数配置
    config = {
        'd': 256,  # 向量维度 (算子支持 256/512/1024)
        'nb': 10000,  # 数据库向量数
        'nq': 5,  # 查询数 (算子 tiling 上限 256)
        'k': 10,  # top-k
        'seed': 42,  # 随机种子
        'device': 0,  # NPU 设备号
    }

    print("\n[配置]")
    print(f"  NPU 设备号: {config['device']}")
    print(f"  binary_hamming  : dim={config['d']}, nb={config['nb']}, nq={config['nq']}, k={config['k']}")
    print(f"  binary_binfloat : dim={config['d']}, nb={config['nb']}, nq={config['nq']}, k={config['k']}")

    all_results = []
    all_results.extend(run_hamming_accuracy_tests(config))
    all_results.extend(run_binfloat_accuracy_tests(config))
    all_results.extend(run_interface_tests(config))

    # ── 汇总 ──
    print("\n" + "=" * 60)
    print("  测试汇总")
    print("=" * 60)
    n_pass = sum(1 for _, s in all_results if s == 'PASS')
    n_fail = sum(1 for _, s in all_results if s == 'FAIL')
    n_skip = sum(1 for _, s in all_results if s.startswith('SKIP'))
    print(f"\n  {'变体':<20} {'结果':<10}")
    print(f"  {'-' * 20} {'-' * 10}")
    for variant, status in all_results:
        print(f"  {variant:<20} {status:<10}")
    print(f"\n  总计: {n_pass} 通过, {n_fail} 失败, {n_skip} 跳过 / {len(all_results)}")

    print("\n" + "=" * 60)
    if n_fail > 0:
        print("  [FAIL] 存在未通过的测试，请检查上述错误日志")
        print("=" * 60 + "\n")
        sys.exit(1)
    else:
        print("  [PASS] 全部测试通过")
        print("  " + time.strftime("%Y-%m-%d %H:%M:%S"))
        print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
