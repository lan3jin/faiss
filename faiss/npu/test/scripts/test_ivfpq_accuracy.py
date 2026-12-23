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
Faiss CPU IndexIVFPQ 与 NPU NpuIndexIVFPQ 精度对比测试

测试流程:
  1. 在 CPU 上训练 IndexIVFPQ + add + search (参考结果)
  2. 在 NPU 上直接 NpuIndexIVFPQ train + add + search
  3. 对比两者的 top-k 结果 (ID 匹配率 + 距离误差)

测试示例：
  # replicated
  python test_ivfpq_accuracy.py --device-list 0 1 --replicate-data
  # sharded
  python test_ivfpq_accuracy.py --device-list 0 1 --skip-cpu-reference
  # load缓存
  python test_ivfpq_accuracy.py --search-only --cache-mode load
  # 开启 OPQ
  python test_ivfpq_accuracy.py --d 1024 --opq --opq-niter 3
  # 开启 IP 残差编码
  python test_ivfpq_accuracy.py --by-residual

环境要求:
  export ASCEND_CUSTOM_OPP_PATH=/usr/local/Ascend/cann/opp/vendors/faiss_npu_math

"""

# pylint: disable=R0801

import argparse
import os
import time

import numpy as np
import faiss

from test_ivfpq_common import (
    add_common_args,
    add_common_cache_args,
    apply_opq,
    bench_opq_accuracy,
    index_cache_path,
    load_or_prepare_data,
    params_signature,
    print_section,
    positive_int,
    train_opq,
    train_ivfpq_cpu,
    train_npu_index,
)


def _validate_cache_dir(path):
    """
    校验缓存目录路径, 防止路径遍历攻击 (../ 序列) 和绝对路径注入。
    """
    if path is None:
        return ''
    p = str(path).strip()
    if p == '':
        return ''
    normalized_separators = p.replace('\\', '/')
    parts = normalized_separators.split('/')
    if any(part == '..' for part in parts):
        raise argparse.ArgumentTypeError(f"非法 --cache-dir: 禁止路径遍历序列 '../' (got {p!r})")
    if '\\' in p or ':' in p or p.startswith('//'):
        raise argparse.ArgumentTypeError(f"非法 --cache-dir: 禁止 Windows 绝对/UNC/反斜杠路径 (got {p!r})")

    norm = os.path.normpath(p)
    if os.path.isabs(norm):
        raise argparse.ArgumentTypeError(f"非法 --cache-dir: 禁止绝对路径 (got {p!r})")
    norm_parts = norm.replace('\\', '/').split('/')
    if any(part == '..' for part in norm_parts):
        raise argparse.ArgumentTypeError(f"非法 --cache-dir: 禁止路径遍历序列 '../' (got {p!r})")
    return norm


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="Faiss CPU IndexIVFPQ 与 NPU NpuIndexIVFPQ 精度对比测试",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 数据参数
    parser.add_argument('--d', type=positive_int, default=128, help='向量维度')
    parser.add_argument('--nb', type=positive_int, default=50000, help='底库向量数')
    parser.add_argument('--nq', type=positive_int, default=4, help='查询向量数')
    parser.add_argument('--seed', type=int, default=12345, help='随机数据生成种子')
    parser.add_argument(
        '--use-float16',
        action='store_true',
        default=True,
        help='生成 float16 数据 (指定 --no-use-float16 则用 float32)',
    )
    parser.add_argument('--no-use-float16', action='store_false', dest='use_float16')

    # 索引参数
    parser.add_argument('--nlist', type=positive_int, default=1024, help='聚类中心数 (nlist)')
    parser.add_argument('--M', type=positive_int, default=4, help='PQ 子量化器数 (M)')
    parser.add_argument('--nbits', type=positive_int, default=8, help='PQ 每子向量比特数 (nbits)')
    parser.add_argument('--nprobe', type=positive_int, default=32, help='探测的聚类数 (nprobe)')

    add_common_args(parser)

    # 对比容差参数
    parser.add_argument('--dist-eps-rel', type=float, default=0.01, help='距离相对容差')
    parser.add_argument('--dist-eps-abs', type=float, default=0.5, help='距离绝对容差')
    parser.add_argument(
        '--id-match-mode',
        type=str,
        choices=['set', 'ranked'],
        default='set',
        help='ID 匹配模式: set=集合匹配, ranked=逐位匹配',
    )
    parser.add_argument('--min-match-ratio', type=float, default=0.0, help='最低 ID 匹配率阈值 (0-1)')
    parser.add_argument('--max-abs-diff', type=float, default=None, help='最大绝对误差阈值')
    parser.add_argument(
        '--check-copy-to',
        action='store_true',
        default=False,
        help='执行 NPU -> CPU copyTo roundtrip 检查 ntotal/search 输出, 覆盖分布式列表聚合路径',
    )
    parser.add_argument(
        '--replicate-data',
        action='store_true',
        default=False,
        help='启用 Data-Replicated 模式: 每设备持有全量倒排列表, query 切分并行搜索 (需 ≥ 2 个设备)',
    )
    # 数据集缓存参数 (xb/xq 以 .npy 缓存, 避免重复生成耗时数据)
    parser.add_argument(
        '--data-cache-dir',
        type=_validate_cache_dir,
        default='ivfpq_cache',
        help='数据集缓存目录; 置空则禁用',
    )
    parser.add_argument(
        '--data-cache-mode',
        type=str,
        choices=['auto', 'save', 'load', 'none'],
        default='auto',
        help='数据集缓存模式: auto=有则读无则写, save=只写, load=只读(缺失则报错), none=禁用',
    )
    parser.add_argument(
        '--skip-cpu-reference',
        action='store_true',
        default=False,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        '--cpu-retrain',
        action='store_true',
        default=False,
        help=argparse.SUPPRESS,
    )

    # 序列化缓存参数
    parser.add_argument(
        '--cache-dir',
        type=_validate_cache_dir,
        default='ivfpq_cache',
        help='索引缓存目录; 置空则禁用缓存;',
    )

    add_common_cache_args(parser)

    args = parser.parse_args()
    if args.cpu_retrain and args.cache_mode == 'load':
        parser.error("--cpu-no-cache/--cpu-retrain cannot be used with --cache-mode=load")
    if args.opq:
        if args.d % args.M:
            parser.error('OPQ requires --M to divide --d')
    return args


def check_copy_to_roundtrip(npu_index, xq, k, expected_ntotal, metric):
    """检查分布式 NPU 索引 copyTo 到 CPU 后仍能搜索。"""
    print_section("NPU -> CPU copyTo roundtrip 检查")
    t0 = time.time()
    cpu_index = faiss.index_npu_to_cpu(npu_index)
    t1 = time.time()
    print(f"copyTo 完成 ({t1 - t0:.2f}s), ntotal={cpu_index.ntotal}")
    if cpu_index.ntotal != expected_ntotal:
        raise AssertionError(f"copyTo ntotal 不一致: expected={expected_ntotal}, actual={cpu_index.ntotal}")

    cpu_index.nprobe = npu_index.nprobe
    D, ivfpq_index = cpu_index.search(xq, k)
    if D.shape != (len(xq), k) or ivfpq_index.shape != (len(xq), k):
        raise AssertionError(f"copyTo 后 search 形状异常: D={D.shape}, I={ivfpq_index.shape}")
    valid = int((ivfpq_index >= 0).sum())
    print(f"copyTo 后 CPU search 完成: valid_labels={valid}/{ivfpq_index.size}, metric={metric}")
    return {"D": D, "ivfpqIndex": ivfpq_index}


# ========== CPU 参考实现 ==========
def train_cpu_reference(
    xb,
    d,
    nlist,
    M,
    nbits,
    nprobe,
    metric='IP',
    niter=3,
    train_seed=1234,
    nredo=1,
    cache_dir=None,
    cache_mode='auto',
    cache_path=None,
    cpu_retrain=False,
    by_residual=True,
):
    """在 CPU 上训练 IndexIVFPQ 并添加数据，作为参考结果。
    若 cache_path 存在且 cache_mode 允许读取, 直接加载索引跳过训练;
    否则训练完成后按 cache_mode 决定是否写出索引。

    cpu_retrain=True 时强制独立训练, 既不读取也不写出 CPU 缓存,
    用于保证 CPU vs NPU 精度对比的有效性。
    by_residual: 是否开启残差配置; 需与 NPU 侧保持一致。
    """
    cache_enabled = bool(cache_dir) and cache_path is not None
    can_load = cache_enabled and cache_mode in ('auto', 'load')

    # ---- cpu_retrain: 强制独立训练, 完全禁用 CPU 缓存读写 ----
    if cpu_retrain:
        if cache_enabled:
            print("  [cache] cpu_retrain=True, CPU 缓存读写已禁用, 强制独立训练")
        can_load = False

    # ---- 尝试读取缓存 ----
    if can_load and os.path.exists(cache_path):
        index = faiss.read_index(cache_path)
        print(f"  [cache] 已加载 CPU 索引: {cache_path} (ntotal={index.ntotal})")
        index.nprobe = nprobe
        return index

    if cache_mode == 'load' and cache_enabled and not os.path.exists(cache_path):
        raise FileNotFoundError(f"cache_mode='load' 但缓存不存在: {cache_path}")

    # ---- 委托公共模块训练+添加+落盘 (force_retrain 控制 CPU 缓存禁用) ----
    index = train_ivfpq_cpu(
        xb=xb,
        d=d,
        nlist=nlist,
        M=M,
        nbits=nbits,
        metric=metric,
        section_title=f"CPU 参考: IndexIVFPQ (nlist={nlist}, M={M}, nbits={nbits}, nprobe={nprobe})",
        force_retrain=cpu_retrain,
        cache_path=cache_path,
        cache_mode=cache_mode,
        cache_dir=cache_dir,
        niter=niter,
        train_seed=train_seed,
        nredo=nredo,
        by_residual=by_residual,
    )
    index.nprobe = nprobe
    return index


def search_cpu(index, xq, k):
    """在 CPU 上执行搜索"""
    t0 = time.time()
    D, ivfpqIndex = index.search(xq, k)
    t1 = time.time()
    print(f"CPU 搜索完成 ({t1 - t0:.4f}s)")
    return {"D": D, "ivfpqIndex": ivfpqIndex}


# ========== NPU 直接实现 (导入自 test_ivfpq_common) ==========
def search_npu(npu_index, xq, k):
    """在 NPU 上执行搜索"""
    if npu_index is None:
        return None
    t0 = time.time()
    D, ivfpqIndex = npu_index.search(xq, k)
    t1 = time.time()
    print(f"NPU 搜索完成 ({t1 - t0:.4f}s)")
    valid = int((ivfpqIndex >= 0).sum())
    if valid == 0:
        raise AssertionError("NPU 搜索没有返回任何有效 label, 请检查上游算子错误日志")
    if not np.isfinite(D).any():
        raise AssertionError("NPU 搜索没有返回任何有限距离, 请检查上游算子错误日志")
    print(f"NPU 搜索有效 label: {valid}/{ivfpqIndex.size}")
    return {"D": D, "ivfpqIndex": ivfpqIndex}


# ========== 结果打印 ==========
def print_results_side_by_side(cpu_D, cpu_I, npu_D, npu_I, label="CPU vs NPU"):
    """逐查询打印 CPU 和 NPU 的 top-k 结果，便于肉眼对比"""
    nq, k = cpu_I.shape
    print(f"\n{'=' * 70}")
    print(f"  逐查询结果对比: {label}")
    print(f"{'=' * 70}")
    for q in range(nq):
        print(f"\n--- Query {q} ---")
        print(f"{'Rank':<6} {'CPU ID':<10} {'CPU Dist':<12} {'NPU ID':<10} {'NPU Dist':<12} {'ID Match':<10}")
        print("-" * 60)
        for j in range(k):
            cpu_id = cpu_I[q][j]
            cpu_d = cpu_D[q][j]
            npu_id = npu_I[q][j]
            npu_d = npu_D[q][j]
            match = "✓" if cpu_id == npu_id else "✗"
            print(f"{j:<6} {cpu_id:<10} {cpu_d:<12.6f} {npu_id:<10} {npu_d:<12.6f} {match:<10}")
    print()


# ========== 结果对比 ==========
def compare_topk_results(
    ref_I,
    ref_D,
    test_I,
    test_D,
    metric='L2',
    id_match_mode='set',
    dist_eps_rel=0.01,
    dist_eps_abs=0.5,
    min_match_ratio=0.0,
    max_abs_diff=None,
    label_ref='CPU',
    label_test='NPU',
    verbose=True,
):
    """对比两组 top-k 结果的一致性"""
    print_section("CPU vs NPU 结果一致性对比")

    if ref_I is None or test_I is None:
        print("警告: 无法对比，结果数据缺失")
        return None

    nq, k = ref_I.shape
    total_elements = nq * k

    print(f"\n配置: 查询数={nq}, top-k={k}, 度量={metric}, 总元素数={total_elements}")
    print(f"ID 匹配模式: {id_match_mode}")
    eps_label = f"相对 {dist_eps_rel:.0%} + 绝对 {dist_eps_abs}" if dist_eps_rel > 0 else f"绝对 {dist_eps_abs}"
    print(f"距离容差: {eps_label}")
    if max_abs_diff is not None:
        print(f"最大绝对误差阈值: {max_abs_diff}")

    total_matches = 0
    dist_pass_count = 0
    dist_total = 0
    all_diffs = []

    if verbose:
        print(f"\n{'Query':<7} {'MatchRate':<12} {'DistPass':<12} {'MaxDiff':<12}")
        print("-" * 50)

    for i in range(nq):
        if id_match_mode == 'ranked':
            matches = int((ref_I[i] == test_I[i]).sum())
            total_matches += matches
            q_diffs = []
            q_dist_pass = 0
            for j in range(k):
                if ref_I[i][j] != test_I[i][j]:
                    continue
                diff = abs(float(ref_D[i][j]) - float(test_D[i][j]))
                q_diffs.append(diff)
                all_diffs.append(diff)
                ok = diff < (abs(float(ref_D[i][j])) * dist_eps_rel + dist_eps_abs)
                q_dist_pass += int(ok)
                dist_pass_count += int(ok)
                dist_total += 1
        else:
            # set 模式: ID 匹配不看 rank 顺序, 对交集内的 ID 按 ID 匹配距离
            ref_set = set(ref_I[i].tolist())
            test_set = set(test_I[i].tolist())
            matches = len(ref_set & test_set)
            total_matches += matches
            # 构建 ref ID → first-occurrence 距离映射
            ref_map = {}
            for j in range(k):
                rid = int(ref_I[i][j])
                if rid not in ref_map:
                    ref_map[rid] = float(ref_D[i][j])
            q_diffs = []
            q_dist_pass = 0
            for j in range(k):
                tid = int(test_I[i][j])
                if tid in ref_map:
                    diff = abs(ref_map[tid] - float(test_D[i][j]))
                    q_diffs.append(diff)
                    all_diffs.append(diff)
                    ok = diff < (abs(float(ref_D[i][j])) * dist_eps_rel + dist_eps_abs)
                    q_dist_pass += int(ok)
                    dist_pass_count += int(ok)
                    dist_total += 1

        match_rate = matches / k * 100
        q_matched = len(q_diffs)
        q_max_diff = max(q_diffs) if q_diffs else 0.0
        q_dist_rate = q_dist_pass / q_matched * 100 if q_matched > 0 else 100.0
        if verbose:
            all_pass = match_rate == 100 and q_dist_pass == q_matched
            status = "[PASS]" if all_pass else "[WARN]"
            print(f"{status} Query {i:<3} {match_rate:<11.1f}% {q_dist_rate:<11.1f}% {q_max_diff:<12.6f}")

    overall_match_rate = total_matches / total_elements * 100
    dist_pass_rate = dist_pass_count / dist_total * 100 if dist_total > 0 else 0
    max_diff = float(np.max(all_diffs)) if all_diffs else 0.0
    avg_diff = float(np.mean(all_diffs)) if all_diffs else 0.0

    print(f"\n{'=' * 50}")
    print("整体统计:")
    print(f"  ID 匹配 ({id_match_mode}): {total_matches}/{total_elements} ({overall_match_rate:.2f}%)")
    print(f"  距离精度: {dist_pass_count}/{dist_total} ({dist_pass_rate:.2f}%)")
    print(f"  最大绝对误差: {max_diff:.10f}")
    print(f"  平均绝对误差: {avg_diff:.10f}")

    if overall_match_rate == 100 and dist_pass_rate == 100:
        print("结果完全一致")
    elif overall_match_rate >= 90 and dist_pass_rate >= 95:
        print("结果高度一致")
    elif overall_match_rate >= 70 and dist_pass_rate >= 80:
        print("结果基本一致，存在少量差异")
    else:
        print("结果差异较大，请检查配置")

    if min_match_ratio > 0 and overall_match_rate / 100.0 < min_match_ratio:
        raise AssertionError(f"ID 匹配率 {overall_match_rate:.2f}% 低于阈值 {min_match_ratio:.0%}")
    if max_abs_diff is not None and max_diff > max_abs_diff:
        raise AssertionError(f"最大绝对误差 {max_diff:.6f} 超过阈值 {max_abs_diff}")

    return {
        "match_rate": overall_match_rate,
        "dist_pass_rate": dist_pass_rate,
        "max_diff": max_diff,
        "avg_diff": avg_diff,
    }


# ========== 主测试流程 ==========
def run_single_test(
    d,
    nb,
    nq,
    nlist,
    M,
    nbits,
    nprobe,
    k,
    metric='L2',
    niter=3,
    train_seed=1234,
    nredo=1,
    id_match_mode='set',
    dist_eps_rel=0.01,
    dist_eps_abs=0.5,
    min_match_ratio=0.0,
    max_abs_diff=None,
    cache_dir=None,
    cache_mode='auto',
    cache_path=None,
    device_list=None,
    training_devices=None,
    train_samples_per_list=40,
    cpu_retrain=False,
    skip_cpu_reference=False,
    check_copy_to=False,
    replicate_data=False,
    seed=12345,
    use_float16=True,
    opq=False,
    opq_niter=50,
    data_cache_dir='ivfpq_cache',
    data_cache_mode='auto',
    by_residual=True,
):
    """
    运行一次完整的 IVFPQ 精度对比测试:
      1. CPU 训练 + 添加 + 搜索 (参考)
      2. NPU 训练 + 添加 + 搜索
      3. 对比 CPU vs NPU 结果

    序列化缓存:
      - cache_dir: 缓存目录, 置空则禁用
      - cache_mode: 'auto' 有则读无则写; 'save' 只写; 'load' 只读
      - cache_path: 显式指定缓存文件路径, 优先级高于 cache_dir+签名

    分布式训练 (仅 NPU 路径生效):
      - device_list: NPU IVFPQ 常驻设备列表; None/空则只用主设备
      - training_devices: 训练用 NPU 设备 id 列表; None/空则复用 device_list
      - train_samples_per_list: 训练采样上限
    """
    print_section(
        f"IVFPQ 精度测试: d={d}, nb={nb}, nq={nq}, "
        f"nlist={nlist}, M={M}, nbits={nbits}, "
        f"nprobe={nprobe}, k={k}, metric={metric}, opq={opq}, by_residual={by_residual}, "
        f"niter={niter}, train_seed={train_seed}, nredo={nredo}"
    )

    if opq and cache_mode != 'none':
        print('[OPQ] OPQ 参与缓存签名, 仅复用含 OPQ 变换的缓存 (未命中则重新训练)')

    # ---- 计算缓存路径 ----
    sig = params_signature(
        d,
        nb,
        seed,
        nlist,
        M,
        nbits,
        metric,
        niter,
        train_seed,
        nredo,
        opq=opq,
        opq_niter=opq_niter,
        by_residual=by_residual,
    )
    if cache_path is None and cache_dir:
        cache_path = index_cache_path(cache_dir, f"{M}_{nlist}_{nb}", sig)
    elif cache_path is not None:
        # 显式指定 cache_path 时, 为兼容旧用法按 kind 派生两个路径
        root, ext = os.path.splitext(cache_path)
        cache_path = f"{root}_{M}_{nlist}_{nb}_{ext}"
    if cache_path or cache_dir:
        print(f"  [cache] 模式={cache_mode}")
        print(f"  [cache] 路径={cache_path}")
    if data_cache_dir:
        print(f"  [data-cache] 目录={data_cache_dir}, 模式={data_cache_mode}")
    xb, xq = load_or_prepare_data(
        d=d,
        nb=nb,
        nq=nq,
        seed=seed,
        use_float16=use_float16,
        data_cache_dir=data_cache_dir,
        data_cache_mode=data_cache_mode,
    )
    if opq:
        print_section(f'OPQ preprocessing: d={d}, M={M}')
        # CPU OPQ 训练 (用于预处理变换, 同时作为 NPU 对比的基准)
        opq_matrix, train_seconds = train_opq(xb, d, M, opq_niter)
        # ---- CPU vs NPU OPQ 精度基准: 复用上面的 CPU 结果, 只再训一次 NPU ----
        bench_opq_accuracy(
            xb,
            xq,
            d,
            M,
            opq_matrix,
            device=(device_list[0] if device_list else 0),
        )
        xb, base_seconds = apply_opq(opq_matrix, xb)
        xq, query_seconds = apply_opq(opq_matrix, xq)
        print(
            f'OPQ train={train_seconds:.2f}s, base transform={base_seconds:.2f}s, query transform={query_seconds:.4f}s'
        )
    print(f"数据: 底库 {xb.shape}, 查询 {xq.shape}")

    # ---- NPU 直接训练 + 搜索 ----
    npu_index = train_npu_index(
        xb,
        d,
        nlist,
        M,
        nbits,
        metric=metric,
        nprobe=nprobe,
        cache_dir=cache_dir,
        cache_mode=cache_mode,
        cache_path=cache_path,
        device_list=device_list,
        niter=niter,
        train_seed=train_seed,
        nredo=nredo,
        training_devices=training_devices,
        train_samples_per_list=train_samples_per_list,
        replicate_data=replicate_data,
        use_float16_lookup=use_float16,
        by_residual=by_residual,
    )
    if npu_index is None:
        print("跳过 NPU 测试")
        return None
    npu_result = search_npu(npu_index, xq, k)

    if metric == 'L2':
        # L2 距离必须全部有限且非负: 负值说明 L3 算子误用 IP 语义
        # (TopK 取 max 而非 min), 非有限值说明距离累加溢出或未初始化。
        if not np.isfinite(npu_result["D"]).all():
            raise AssertionError("L2 模式下 NPU 距离包含非有限值")
        if (npu_result["D"] < 0).any():
            raise AssertionError("L2 模式下 NPU 距离出现负值, 请检查 L3 算子度量分支")

    if check_copy_to:
        check_copy_to_roundtrip(npu_index, xq, k, expected_ntotal=nb, metric=metric)

    if skip_cpu_reference:
        print("已跳过 CPU 参考对比 (--skip-cpu-reference)")
        return {
            "npu_valid_labels": int((npu_result["ivfpqIndex"] >= 0).sum()),
            "npu_total_labels": int(npu_result["ivfpqIndex"].size),
        }

    # ---- CPU 参考 大nlist 训练时间会超长----
    cpu_index = train_cpu_reference(
        xb,
        d,
        nlist,
        M,
        nbits,
        nprobe,
        metric,
        cpu_retrain=cpu_retrain,
        cache_path=cache_path,
        cache_dir=cache_dir,
        cache_mode=cache_mode,
        niter=niter,
        train_seed=train_seed,
        nredo=nredo,
        by_residual=by_residual,
    )
    cpu_result = search_cpu(cpu_index, xq, k)

    # ---- 逐查询打印结果对比 ----
    print_results_side_by_side(
        cpu_result["D"],
        cpu_result["ivfpqIndex"],
        npu_result["D"],
        npu_result["ivfpqIndex"],
        label="CPU vs NPU(直接训练)",
    )

    # ---- 对比 ----
    stats = compare_topk_results(
        cpu_result["ivfpqIndex"],
        cpu_result["D"],
        npu_result["ivfpqIndex"],
        npu_result["D"],
        metric=metric,
        id_match_mode=id_match_mode,
        dist_eps_rel=dist_eps_rel,
        dist_eps_abs=dist_eps_abs,
        min_match_ratio=min_match_ratio,
        max_abs_diff=max_abs_diff,
        label_ref='CPU',
        label_test='NPU',
    )
    return stats


# ========== IVFPQ 接口功能测试 ==========
def run_interface_tests(args):
    """测试 IVFPQ 索引对外接口的可用性，只验证调用不报错

    覆盖:
      - search_preassigned 接口功能
      - add_with_ids 与配置维护方法 (getDeviceList/getCodeSize/getListLength/reset)
    """
    results = []
    print_section("IVFPQ 接口功能测试")

    num_npus = faiss.get_num_npus()
    if num_npus == 0:
        print("  [跳过] 未检测到 NPU 设备")
        return [('ivfpq_interface', 'SKIP (无NPU)')]

    d = 128
    nb = 2000
    nq = 4
    nlist = 64
    M = 4
    nbits = 8
    nprobe = 8
    k = 10

    rng = np.random.default_rng(42)
    xb = rng.standard_normal((nb, d)).astype('float32')
    xq = rng.standard_normal((nq, d)).astype('float32')

    try:
        res = faiss.StandardNpuResources()
    except Exception as e:
        print(f"  [错误] 获取 NPU 资源失败: {e}")
        return [('ivfpq_interface', 'FAIL')]

    # 构造 NPU 索引 (小数据量快速训练)
    try:
        config = faiss.NpuIndexIVFPQConfig()
        config.useFloat16LookupTables = True
        config.useNpuTrain = True
        config.allowCpuCoarseQuantizer = True
        config.cp.spherical = True
        config.cp.niter = 3
        config.cp.seed = 1234
        config.cp.nredo = 1
        config.device = 0
        config.cp.max_points_per_centroid = 40

        npu_index = faiss.NpuIndexIVFPQ(res, d, nlist, M, nbits, faiss.METRIC_INNER_PRODUCT, True, config)
        npu_index.train(xb)
        npu_index.add(xb)
        npu_index.nprobe = nprobe
        assert npu_index.ntotal == nb
        print("  [OK] NpuIndexIVFPQ 构造 + train + add")
    except Exception as e:
        print(f"  [FAIL] 构造索引: {e}")
        return [('ivfpq_interface', 'FAIL')]

    # 1. search_preassigned
    #    用索引自身训练出的粗量化中心 + 匹配的度量类型生成 assign，
    #    并与普通 search 做 ID match 对比，确保接口语义真正生效。
    try:
        cpu_ref = faiss.index_npu_to_cpu(npu_index)
        assert cpu_ref.quantizer is not None and cpu_ref.quantizer.ntotal == nlist, (
            "CPU 粗量化器中心数量与 nlist 不一致"
        )
        centroids = cpu_ref.quantizer.reconstruct_n(0, nlist)
        assert centroids.shape == (nlist, d), f"centroids shape {centroids.shape} != ({nlist}, {d})"

        metric = npu_index.metric_type
        if metric == faiss.METRIC_INNER_PRODUCT:
            quantizer = faiss.IndexFlatIP(d)
        elif metric == faiss.METRIC_L2:
            quantizer = faiss.IndexFlatL2(d)
        else:
            raise RuntimeError(f"unsupported metric_type {metric} for coarse assign")
        quantizer.add(centroids)

        assign_d, assign_i = quantizer.search(xq, nprobe)
        # assign_i 必须全部落在 [0, nlist)，否则 search_preassigned 输入非法
        assert np.all(assign_i >= 0) and np.all(assign_i < nlist), (
            f"assign_i 越界: min={assign_i.min()} max={assign_i.max()} nlist={nlist}"
        )

        d_pa, i_pa = npu_index.search_preassigned(xq, k, assign_i, assign_d)
        assert d_pa.shape == (nq, k), f"dist shape {d_pa.shape} != ({nq}, {k})"
        assert i_pa.shape == (nq, k), f"labels shape {i_pa.shape} != ({nq}, {k})"

        # 与普通 search 对比——两者走同一套粗量化中心时，list 分配应完全一致，
        # ID match 应接近 1.0；若 search_preassigned 内部对度量/残差处理有误，
        # 这里会显著偏离。
        d_regular, i_regular = npu_index.search(xq, k)
        ratio = float((i_pa == i_regular).sum()) / i_pa.size
        assert ratio >= 0.99, f"search_preassigned vs search ID match {ratio:.4f} < 0.99"

        print(f"  [OK] search_preassigned (ID match vs search: {ratio:.4f})")
        results.append(('ivfpq_search_preassigned', 'PASS'))
    except Exception as e:
        import traceback

        traceback.print_exc()
        print(f"  [FAIL] search_preassigned: {e}")
        results.append(('ivfpq_search_preassigned', 'FAIL'))

    # 2. add_with_ids
    try:
        ids = np.arange(nb, nb * 2, dtype='int64')
        npu_index2 = faiss.NpuIndexIVFPQ(res, d, nlist, M, nbits, faiss.METRIC_INNER_PRODUCT, True, config)
        npu_index2.train(xb)
        npu_index2.add_with_ids(xb, ids)
        assert npu_index2.ntotal == nb
        print("  [OK] add_with_ids")
        results.append(('ivfpq_add_with_ids', 'PASS'))
    except Exception as e:
        print(f"  [FAIL] add_with_ids: {e}")
        results.append(('ivfpq_add_with_ids', 'FAIL'))

    # 3. getDeviceList
    try:
        raw = npu_index.getDeviceList()
        if hasattr(raw, 'size') and callable(raw.size):
            n = int(raw.size())
            at = getattr(raw, 'at', None)
            if callable(at):
                devs = [int(at(i)) for i in range(n)]
            else:
                devs = [int(raw[i]) for i in range(n)]
        else:
            devs = [int(v) for v in raw]
        print(f"  [OK] getDeviceList() = {devs}")
        results.append(('ivfpq_getDeviceList', 'PASS'))
    except Exception as e:
        print(f"  [FAIL] getDeviceList: {e}")
        results.append(('ivfpq_getDeviceList', 'FAIL'))

    # 4. getCodeSize (IVFPQ 可能不暴露 code_size，尝试替代方式)
    try:
        if hasattr(npu_index, 'code_size'):
            code_size = npu_index.code_size
        elif hasattr(npu_index, 'getCodeSize'):
            code_size = npu_index.getCodeSize()
        else:
            code_size = "N/A (属性不可用)"
        print(f"  [OK] code_size = {code_size}")
        results.append(('ivfpq_getCodeSize', 'PASS'))
    except Exception as e:
        print(f"  [FAIL] getCodeSize: {e}")
        results.append(('ivfpq_getCodeSize', 'FAIL'))

    # 5. getListLength
    try:
        list_len = npu_index.getListLength(0)
        print(f"  [OK] getListLength(0) = {list_len}")
        results.append(('ivfpq_getListLength', 'PASS'))
    except Exception as e:
        print(f"  [FAIL] getListLength: {e}")
        results.append(('ivfpq_getListLength', 'FAIL'))

    # 6. reset
    try:
        npu_index.reset()
        assert npu_index.ntotal == 0
        print("  [OK] reset() → ntotal=0")
        results.append(('ivfpq_reset', 'PASS'))
    except Exception as e:
        print(f"  [FAIL] reset: {e}")
        results.append(('ivfpq_reset', 'FAIL'))

    print_section("IVFPQ 接口测试完成")
    return results


def main():
    args = parse_args()

    print("\nFaiss CPU IndexIVFPQ vs NPU NpuIndexIVFPQ 精度对比测试\n")
    print(
        f"参数: dim={args.d}, nb={args.nb}, nq={args.nq}, "
        f"nlist={args.nlist}, M={args.M}, nbits={args.nbits}, opq={args.opq}, by_residual={args.by_residual}, "
        f"nprobe={args.nprobe}, k={args.k}, metric={args.metric}, "
        f"niter={args.niter}, train_seed={args.train_seed}, "
        f"nredo={args.nredo}, id_match_mode={args.id_match_mode}, "
        f"dist_eps_rel={args.dist_eps_rel}, dist_eps_abs={args.dist_eps_abs}, "
        f"min_match_ratio={args.min_match_ratio}, "
        f"max_abs_diff={args.max_abs_diff}"
    )
    print(f"缓存: cache_dir={args.cache_dir}, cache_mode={args.cache_mode}")
    print(f"数据集缓存: data_cache_dir={args.data_cache_dir}, data_cache_mode={args.data_cache_mode}")
    print(f"CPU 强制独立训练: cpu_retrain={args.cpu_retrain}")
    print(
        f"分布式策略: device_list={args.device_list}, "
        f"training_devices={args.training_devices}, "
        f"train_samples_per_list={args.train_samples_per_list}, "
        f"skip_cpu_reference={args.skip_cpu_reference}, "
        f"check_copy_to={args.check_copy_to}"
    )
    print(f"数据复制模式: replicate_data={args.replicate_data}")

    run_single_test(
        d=args.d,
        nb=args.nb,
        nq=args.nq,
        nlist=args.nlist,
        M=args.M,
        nbits=args.nbits,
        nprobe=args.nprobe,
        k=args.k,
        metric=args.metric,
        niter=args.niter,
        train_seed=args.train_seed,
        nredo=args.nredo,
        id_match_mode=args.id_match_mode,
        dist_eps_rel=args.dist_eps_rel,
        dist_eps_abs=args.dist_eps_abs,
        min_match_ratio=args.min_match_ratio,
        max_abs_diff=args.max_abs_diff,
        cache_dir=args.cache_dir,
        cache_mode=args.cache_mode,
        device_list=args.device_list,
        training_devices=args.training_devices,
        train_samples_per_list=args.train_samples_per_list,
        cpu_retrain=args.cpu_retrain,
        skip_cpu_reference=args.skip_cpu_reference,
        check_copy_to=args.check_copy_to,
        replicate_data=args.replicate_data,
        seed=args.seed,
        use_float16=args.use_float16,
        opq=args.opq,
        opq_niter=args.opq_niter,
        data_cache_dir=args.data_cache_dir,
        data_cache_mode=args.data_cache_mode,
        by_residual=args.by_residual,
    )

    run_interface_tests(args)

    print("\n测试完成\n")


if __name__ == "__main__":
    main()
