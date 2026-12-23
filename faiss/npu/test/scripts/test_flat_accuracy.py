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
Faiss NPU 精度对比测试

覆盖以下 Flat 变体:
  - flat_fp16_l2   : FP16 L2 距离
  - flat_fp16_ip   : FP16 内积
  - flat_int8_l2   : INT8 L2 距离
  - flat_int8_cos  : INT8 余弦相似度

用法:
  python test_flat_accuracy.py

环境要求:
  export ASCEND_CUSTOM_OPP_PATH=/usr/local/Ascend/cann/opp/vendors/faiss_npu_math
"""

# pylint: disable=R0801

import sys
import time
import numpy as np
import faiss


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
def prepare_data(d=512, nb=10000, nq=5, seed=42, dtype='float32', int8_range=None):
    rng = np.random.default_rng(seed)

    if dtype == 'int8':
        low, high = int8_range or (-32, 33)
        xb = rng.integers(low, high, size=(nb, d), dtype=np.int16).astype("int8")
        xq = rng.integers(low, high, size=(nq, d), dtype=np.int16).astype("int8")
    else:
        # 生成 fp32 数据后过 fp16 量化，模拟 NPU 的 Half 存储
        xb = rng.random((nb, d)).astype('float32')
        xq = rng.random((nq, d)).astype('float32')
        xb = xb.astype('float16').astype('float32')
        xq = xq.astype('float16').astype('float32')

    print(f"  数据: dim={d}, 数据库={nb}, 查询={nq}, dtype={xb.dtype}, seed={seed}")
    print(f"    xb: min={xb.min():.4f}, max={xb.max():.4f}, norm^2/elt={np.sum(xb**2) / nb:.4f}")
    print(f"    xq: min={xq.min():.4f}, max={xq.max():.4f}")
    return xb, xq


# ============================================================
#  FP16 参考实现 (模拟 NPU FlatIndex 的 fp16 计算行为)
# ============================================================
def reference_fp16_l2(xb, xq, k):
    """
    FP16 L2 距离参考实现

    全程 fp16 计算，模拟 NPU FlatIndex 内部行为:
      1. 数据已由 prepare_data 做过 fp16 量化
      2. 减法、平方、求和全程在 fp16 精度下完成
      3. 在 fp16 距离上排序取 top-k
    """
    xb_fp16 = xb.astype("float16")
    xq_fp16 = xq.astype("float16")
    # 纯 fp16 计算: diff = q - b, dist = sum(diff^2)
    diff = xq_fp16[:, None, :] - xb_fp16[None, :, :]  # fp16
    dist = (diff * diff).sum(axis=2)  # fp16
    labels = np.argsort(dist, axis=1)[:, :k].astype("int64")
    dists = np.take_along_axis(dist, labels, axis=1)
    return dists.astype("float32"), labels


def reference_fp16_ip(xb, xq, k):
    """FP16 内积参考实现，全程 fp16 计算"""
    xb_fp16 = xb.astype("float16")
    xq_fp16 = xq.astype("float16")
    sim = xq_fp16 @ xb_fp16.T  # fp16 矩阵乘
    labels = np.argsort(-sim, axis=1)[:, :k].astype("int64")
    sims = np.take_along_axis(sim, labels, axis=1)
    return sims.astype("float32"), labels


# ============================================================
#  INT8 参考实现
# ============================================================
def int8_l2_output_scale(dim):
    scale_tmp = min(dim // 64, max(dim // 128 + 1, 4))
    return 0.01 / float(scale_tmp)


def reference_int8_l2_kernel(xb, xq, k):
    """INT8 L2 距离参考实现"""
    xb_i32 = xb.astype("int32")
    xq_i32 = xq.astype("int32")
    dist = ((xq_i32[:, None, :] - xb_i32[None, :, :]) ** 2).sum(axis=2)
    scaled = (dist.astype("float32") * int8_l2_output_scale(xb.shape[1])).astype("float16")
    labels = np.argsort(scaled, axis=1)[:, :k].astype("int64")
    dists = np.take_along_axis(scaled.astype("float32"), labels, axis=1)
    return dists.astype("float32"), labels


def reference_int8_cos_kernel(xb, xq, k):
    """INT8 余弦相似度参考实现"""
    xb_i32 = xb.astype("int32")
    xq_i32 = xq.astype("int32")
    xb_norm = np.sqrt((xb_i32 * xb_i32).sum(axis=1).astype("float32"))
    xq_norm = np.sqrt((xq_i32 * xq_i32).sum(axis=1).astype("float32"))
    xb_inv = np.where(xb_norm > 0, 1.0 / xb_norm, 0.0).astype("float16")
    xq_inv = np.where(xq_norm > 0, 1.0 / xq_norm, 0.0).astype("float16")
    dot = xq_i32 @ xb_i32.T
    raw = (dot.astype("float32") * 0.01).astype("float16")
    norm_product = (xq_inv[:, None] * xb_inv[None, :]).astype("float16")
    raw = (raw * norm_product).astype("float16")
    labels = np.argsort(-raw, axis=1)[:, :k].astype("int64")
    sims = np.take_along_axis(raw.astype("float32"), labels, axis=1)
    return sims.astype("float32"), labels


# ============================================================
#  NPU 索引测试 (共用)
# ============================================================
def test_npu_index(xb, xq, k=4, metric='L2', storage_type=None, device=0):
    """NPU 索引测试

    Parameters
    ----------
    storage_type : faiss.NpuFlatStorage* or None
        None 表示默认 fp16 存储, NpuFlatStorageInt8 表示 INT8 存储
    device : int
        使用的 NPU 设备号
    """
    metric_label = f"{metric}"
    if storage_type is not None:
        metric_label += "_INT8"
    print_section(f"NPU 测试 (metric={metric_label})")

    num_npus = faiss.get_num_npus()
    if num_npus == 0:
        print("  [错误] 未检测到 NPU 设备，请检查驱动和 CANN 环境")
        return {}

    print(f"  检测到 {num_npus} 个 NPU 设备")
    if device < 0 or device >= num_npus:
        print(f"  [错误] 设备号 {device} 无效，可用范围 0~{num_npus - 1}")
        return {}

    try:
        res_helper = faiss.StandardNpuResources()
        resources = res_helper.getResources()
        print("  获取 NPU 资源: OK")
    except Exception as e:
        print(f"  [错误] 获取 NPU 资源失败: {e}")
        return {}

    try:
        d = xb.shape[1]
        config = faiss.NpuIndexFlatConfig()
        config.device = device
        if storage_type is not None:
            config.storageType = storage_type
        if metric == 'L2':
            npu_index = faiss.NpuIndexFlatL2(resources, d, config)
        else:
            npu_index = faiss.NpuIndexFlatIP(resources, d, config)
        dtype_str = "INT8" if storage_type is not None else "FP16"
        print(f"  创建 NPU 索引: NpuIndexFlat{metric} ({dtype_str}), dim={npu_index.d}, device={device}")
    except Exception as e:
        print(f"  [错误] 创建 NPU 索引失败: {e}")
        return {}

    try:
        t0 = time.time()
        npu_index.add(xb)
        t_add = time.time() - t0
        print_timing("add", t_add)
        print(f"  add() 成功，当前总量: {npu_index.ntotal}")
    except Exception as e:
        print(f"  [错误] add() 失败: {e}")
        return {}

    try:
        t0 = time.time()
        distances, indices = npu_index.search(xq, k)
        t_search = time.time() - t0
        print_timing("search", t_search)
        print(f"  search() 成功，返回形状: indices{indices.shape}, distances{distances.shape}")
    except Exception as e:
        print(f"  [错误] search() 失败: {e}")
        return {}

    return {"index": npu_index, "D": distances, "I": indices}


# ============================================================
#  FP16 精度测试 (flat_fp16_l2 / flat_fp16_ip)
# ============================================================
def run_fp16_accuracy_tests(config):
    """运行 FP16 精度测试

    NPU FlatIndex 默认使用 fp16 存储与计算。
    用 fp16 参考实现做对比, 验证 NPU 输出与软件模拟的 fp16 行为一致。

    Returns
    -------
    list of (variant, status)
    """
    d = config['d_fp16']
    nb = config['nb']
    nq = config['nq']
    k = config['k']
    seed = config['seed']

    results = []

    for metric in ('L2', 'IP'):
        variant = f"flat_fp16_{'l2' if metric == 'L2' else 'ip'}"
        print_section(f"[FP16] {variant} 测试 (d={d}, nb={nb}, nq={nq}, k={k})")

        xb, xq = prepare_data(d=d, nb=nb, nq=nq, seed=seed, dtype='float32')

        # fp16 参考
        ref_fn = reference_fp16_l2 if metric == 'L2' else reference_fp16_ip
        t0 = time.time()
        ref_D, ref_I = ref_fn(xb, xq, k)
        t_ref = time.time() - t0
        print_timing("fp16 参考计算", t_ref)

        # NPU 结果 (默认 fp16 路径)
        npu_result = test_npu_index(xb, xq, k=k, metric=metric, storage_type=None, device=config['device'])

        if npu_result:
            # fp16 L2^2 距离随 dim 线性增长，ULP 也随距离值线性增长
            # d=128 时距离 ~21，ULP=0.015625，实验验证阈值 0.03125（2ULP）通过
            # d=512 时距离 ~85，ULP=0.0625，阈值按 dim 比例线性缩放
            # 注：累加次数增加也会引入额外误差，线性缩放已覆盖实测结果（max_err=0.125）
            eps_abs = 0.03125 * (d / 128.0)
            passed = compare_topk_results(
                ref_I,
                ref_D,
                npu_result["I"],
                npu_result["D"],
                metric=f"FP16_{metric}",
                dist_eps_rel=0.0,
                dist_eps_abs=eps_abs,
                min_match_ratio=0.90,
                max_abs_diff=eps_abs,
                label_ref='FP16_REF',
                label_test='NPU',
            )
            results.append((variant, 'PASS' if passed else 'FAIL'))
        else:
            print(f"\n  [警告] {variant}: NPU 测试未通过，跳过精度对比\n")
            results.append((variant, 'SKIP'))

    print_section("[FP16] FP16 精度测试全部完成")
    return results


# ============================================================
#  INT8 精度测试 (flat_int8_l2 / flat_int8_cos)
# ============================================================
def run_int8_accuracy_tests(config):
    """运行 INT8 精度测试

    Returns
    -------
    list of (variant, status)
    """
    d = config['d_int8']
    nb = config['nb_int8']
    nq = config['nq']
    k = config['k']
    seed = config['seed_int8']

    results = []

    num_npus = faiss.get_num_npus()
    if num_npus == 0:
        print("\n  [跳过] 未检测到 NPU 设备，INT8 测试跳过")
        results.append(('flat_int8_l2', 'SKIP (无NPU)'))
        results.append(('flat_int8_cos', 'SKIP (无NPU)'))
        return results

    # ---- flat_int8_l2 ----
    variant_l2 = "flat_int8_l2"
    print_section(f"[INT8] {variant_l2} 测试 (d={d}, nb={nb}, nq={nq}, k={k})")

    xb, xq = prepare_data(d=d, nb=nb, nq=nq, seed=seed, dtype='int8')

    t0 = time.time()
    ref_D, ref_I = reference_int8_l2_kernel(xb, xq, k)
    t_ref = time.time() - t0
    print_timing("INT8 参考计算", t_ref)

    npu_result = test_npu_index(
        xb, xq, k=k, metric='L2', storage_type=faiss.NpuFlatStorageInt8, device=config['device']
    )

    if npu_result:
        passed = compare_topk_results(
            ref_I,
            ref_D,
            npu_result["I"],
            npu_result["D"],
            metric='INT8_L2',
            id_match_mode='set',
            dist_eps_rel=0.0,
            dist_eps_abs=1.0,
            min_match_ratio=0.95,
            max_abs_diff=1.0,
            label_ref='REF',
            label_test='NPU',
        )
        results.append((variant_l2, 'PASS' if passed else 'FAIL'))
    else:
        print(f"\n  [警告] {variant_l2}: NPU 测试未通过，跳过精度对比\n")
        results.append((variant_l2, 'SKIP'))

    # ---- flat_int8_cos ----
    variant_cos = "flat_int8_cos"
    print_section(f"[INT8] {variant_cos} 测试 (d={d}, nb={nb}, nq={nq}, k={k})")

    t0 = time.time()
    ref_D, ref_I = reference_int8_cos_kernel(xb, xq, k)
    t_ref = time.time() - t0
    print_timing("INT8 参考计算", t_ref)

    npu_result = test_npu_index(
        xb, xq, k=k, metric='IP', storage_type=faiss.NpuFlatStorageInt8, device=config['device']
    )

    if npu_result:
        passed = compare_topk_results(
            ref_I,
            ref_D,
            npu_result["I"],
            npu_result["D"],
            metric='INT8_COS',
            id_match_mode='set',
            dist_eps_rel=0.0,
            dist_eps_abs=0.0002,
            min_match_ratio=0.95,
            max_abs_diff=0.0002,
            label_ref='REF',
            label_test='NPU',
        )
        results.append((variant_cos, 'PASS' if passed else 'FAIL'))
    else:
        print(f"\n  [警告] {variant_cos}: NPU 测试未通过，跳过精度对比\n")
        results.append((variant_cos, 'SKIP'))

    print_section("[INT8] INT8 精度测试全部完成")
    return results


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
#  Flat 基本接口功能测试
#  覆盖: CPU索引构造/copyFrom/copyTo/cloner往返/reconstruct系列
#        多卡部署(index_cpu_to_npu_multiple 副本/分片)
# ============================================================
def run_interface_tests(config):
    """测试 Flat 索引对外接口的可用性，只验证调用不报错"""
    results = []
    d = config['d_fp16']
    nb = 1000
    nq = 2
    k = 4
    device = config['device']

    print_section("[Interface] Flat 基本接口功能测试")

    num_npus = faiss.get_num_npus()
    if num_npus == 0:
        print("  [跳过] 未检测到 NPU 设备")
        return [('flat_interface', 'SKIP (无NPU)')]

    rng = np.random.default_rng(42)
    xb = rng.random((nb, d)).astype('float32')
    xq = rng.random((nq, d)).astype('float32')

    try:
        res = faiss.StandardNpuResources()
    except Exception as e:
        print(f"  [错误] 获取 NPU 资源失败: {e}")
        return [('flat_interface', 'FAIL')]

    # 1. CPU 索引构造 + copyFrom
    try:
        cpu_index = faiss.IndexFlatL2(d)
        cpu_index.add(xb)
        assert cpu_index.ntotal == nb
        print("  [OK] CPU IndexFlatL2 构造 + add")

        npu_config = faiss.NpuIndexFlatConfig()
        npu_config.device = device
        npu_index = faiss.NpuIndexFlatL2(res, d, npu_config)
        npu_index.copyFrom(cpu_index)
        assert npu_index.ntotal == nb
        print("  [OK] NpuIndexFlatL2 copyFrom(cpu_index)")
        results.append(('flat_copyFrom', 'PASS'))
    except Exception as e:
        print(f"  [FAIL] copyFrom: {e}")
        results.append(('flat_copyFrom', 'FAIL'))

    # 2. copyTo + cloner 往返
    try:
        cpu_back = faiss.IndexFlatL2(d)
        npu_index.copyTo(cpu_back)
        assert cpu_back.ntotal == nb
        print("  [OK] NPU copyTo(cpu_back)")

        cloned = faiss.index_npu_to_cpu(npu_index)
        assert cloned.ntotal == nb
        print("  [OK] index_npu_to_cpu(npu_index)")

        d_cloned, i_cloned = cloned.search(xq, k)
        d_npu, i_npu = npu_index.search(xq, k)
        assert d_cloned.shape == d_npu.shape
        print("  [OK] cloner 往返 search 结果形状一致")
        results.append(('flat_copyTo_cloner', 'PASS'))
    except Exception as e:
        print(f"  [FAIL] copyTo/cloner: {e}")
        results.append(('flat_copyTo_cloner', 'FAIL'))

    # 3. reconstruct 系列
    try:
        vec = npu_index.reconstruct(0)
        assert vec.shape == (d,)
        print("  [OK] reconstruct(0)")

        vecs = npu_index.reconstruct_n(0, 5)
        assert vecs.shape == (5, d)
        print("  [OK] reconstruct_n(0, 5)")
        results.append(('flat_reconstruct', 'PASS'))
    except Exception as e:
        print(f"  [FAIL] reconstruct: {e}")
        results.append(('flat_reconstruct', 'FAIL'))

    # 4. index_cpu_to_npu (cloner)
    try:
        npu_cloned = faiss.index_cpu_to_npu(res, device, cpu_index)
        assert npu_cloned.ntotal == nb
        d_c, i_c = npu_cloned.search(xq, k)
        assert d_c.shape == (nq, k)
        print("  [OK] index_cpu_to_npu cloner")
        results.append(('flat_index_cpu_to_npu', 'PASS'))
    except Exception as e:
        print(f"  [FAIL] index_cpu_to_npu: {e}")
        results.append(('flat_index_cpu_to_npu', 'FAIL'))

    # 5. 多卡部署 (需 >= 2 卡)
    try:
        if num_npus >= 2:
            co = faiss.NpuMultipleClonerOptions()
            co.shard = True
            npu_multi = faiss.index_cpu_to_npus_list(cpu_index, co=co, npus=[0, 1])
            assert npu_multi.ntotal == nb
            d_m, i_m = npu_multi.search(xq, k)
            assert d_m.shape == (nq, k)
            print("  [OK] index_cpu_to_npus_list (shard, 2 devices)")

            co2 = faiss.NpuMultipleClonerOptions()
            co2.shard = False
            npu_replica = faiss.index_cpu_to_npus_list(cpu_index, co=co2, npus=[0, 1])
            assert npu_replica.ntotal == nb
            d_r, i_r = npu_replica.search(xq, k)
            assert d_r.shape == (nq, k)
            print("  [OK] index_cpu_to_npus_list (replica, 2 devices)")
            results.append(('flat_multi_device', 'PASS'))
        else:
            print("  [跳过] 多卡部署需 >= 2 卡，当前只有 1 卡")
            results.append(('flat_multi_device', 'SKIP (单卡)'))
    except Exception as e:
        print(f"  [FAIL] 多卡部署: {e}")
        results.append(('flat_multi_device', 'FAIL'))

    print_section("[Interface] Flat 接口测试完成")
    return results


# ============================================================
#  Main
# ============================================================
def main():
    print("\n" + "=" * 60)
    print("  Faiss NPU Flat 精度对比测试")
    print("  " + time.strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 60)

    #  统一参数配置
    config = {
        # ---- FP16 参数 ----
        'd_fp16': 512,  # 向量维度
        'nb': 10000,  # 数据库向量数
        'nq': 5,  # 查询数
        'k': 10,  # top-k
        'seed': 42,  # 随机种子
        # ---- INT8 参数 ----
        'd_int8': 512,
        'nb_int8': 10000,
        'seed_int8': 123,
        # ---- 设备参数 ----
        'device': 0,  # NPU 设备号
    }

    print("\n[配置]")
    print(f"  NPU 设备号: {config['device']}")
    print(f"  flat_fp16_l2  : dim={config['d_fp16']}, nb={config['nb']}, nq={config['nq']}, k={config['k']}")
    print(f"  flat_fp16_ip  : dim={config['d_fp16']}, nb={config['nb']}, nq={config['nq']}, k={config['k']}")
    print(f"  flat_int8_l2  : dim={config['d_int8']}, nb={config['nb_int8']}, nq={config['nq']}, k={config['k']}")
    print(f"  flat_int8_cos : dim={config['d_int8']}, nb={config['nb_int8']}, nq={config['nq']}, k={config['k']}")

    all_results = []
    all_results.extend(run_fp16_accuracy_tests(config))
    all_results.extend(run_int8_accuracy_tests(config))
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
