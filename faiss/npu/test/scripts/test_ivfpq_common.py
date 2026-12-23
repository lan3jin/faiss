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
IVFPQ 测试脚本共用辅助函数

抽取自 test_ivfpq_accuracy.py 与 test_ivfpq_performance.py

包含:
  - params_signature / index_cache_path : 缓存签名与路径
  - print_section / prepare_data         : 通用打印与数据准备
  - build_ivfpq_index / train_ivfpq_cpu  : CPU IndexIVFPQ 构造与训练
  - get_npu_resources / cpu_index_to_npu : NPU 资源与索引转换
"""

import argparse
import hashlib
import json
import os
import time
import traceback

import numpy as np
import faiss


# ========== argparse 通用 type 校验 ==========
def positive_int(value):
    """argparse type: 校验为正整数; 非法值在参数解析阶段直接报错"""
    ivalue = int(value)
    if ivalue <= 0:
        raise argparse.ArgumentTypeError(f'expected a positive integer, got {value!r}')
    return ivalue


# ========== argparse 共用参数组 ==========
def add_common_search_args(parser):
    """追加 top-k 跃度参数 (CPU 精度对比与 NPU QPS 测试共用)"""
    parser.add_argument('--k', type=int, default=10, help='top-k 返回结果数')


def add_common_metric_args(parser):
    """追加度量参数 (IP/L2)"""
    parser.add_argument(
        '--metric',
        type=str,
        choices=['IP', 'L2'],
        default='IP',
        help='距离度量: IP=内积, L2=欧氏距离',
    )


def add_common_train_args(parser):
    """追加 K-means 训练参数 (niter/train-seed/nredo)"""
    parser.add_argument('--niter', type=int, default=3, help='K-means 迭代次数 (coarse + PQ)')
    parser.add_argument('--train-seed', type=int, default=1234, help='训练随机种子')
    parser.add_argument('--nredo', type=int, default=1, help='K-means 重做次数')
    parser.add_argument(
        '--by-residual',
        action='store_true',
        default=False,
        help='是否开启残差配置: PQ 编码 coarse 中心残差',
    )


def add_common_opq_args(parser):
    """Add OPQ preprocessing arguments shared by IVFPQ test scripts."""
    parser.add_argument(
        '--opq',
        action='store_true',
        default=False,
        help='是否开启 OPQ 预处理；开启时 OPQ M 取 --M 的值。NPU IVFPQ 阶段一要求 OPQ M 与 --M 相同。'
        ' 同时输出 CPU vs NPU OPQ 基准 (训练/旋转耗时 + 旋转矩阵匹配度)。',
    )
    parser.add_argument(
        '--opq-niter',
        type=positive_int,
        default=50,
        help='OPQ 外层训练迭代次数；仅在开启 --opq 时生效。',
    )


def train_opq(x, d, m, niter):
    """Train an OPQMatrix on float32 data and return it with elapsed seconds."""
    if m <= 0:
        raise ValueError(f'OPQ M must be positive, got {m}')
    if d % m != 0:
        raise ValueError(f'OPQ M={m} must divide d={d}')
    if niter <= 0:
        raise ValueError(f'OPQ niter must be positive, got {niter}')

    opq = faiss.OPQMatrix(d, m)
    opq.niter = niter
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    t0 = time.time()
    opq.train(x32)
    return opq, time.time() - t0


def apply_opq(opq, x):
    """Apply a trained OPQMatrix and return output with the same dtype as input."""
    in_dtype = np.asarray(x).dtype
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    t0 = time.time()
    transformed = opq.apply_py(x32)
    return np.ascontiguousarray(transformed, dtype=in_dtype), time.time() - t0


def _make_cpu_opq(d, M, nit, niter_pq_0, niter_pq, max_train_points):
    """构造一个 CPU OPQMatrix 并设置训练参数。"""
    opq = faiss.OPQMatrix(d, M)
    opq.niter = nit
    opq.niter_pq_0 = niter_pq_0
    opq.niter_pq = niter_pq
    opq.max_train_points = max_train_points
    return opq


def _make_npu_opq(d, M, nit, niter_pq_0, niter_pq, max_train_points, device):
    """构造一个 NPU NpuOPQMatrix 并设置训练参数。"""
    res = faiss.StandardNpuResources()
    nopq = faiss.NpuOPQMatrix(res, d, M)
    nopq.device = device
    nopq.niter = nit
    nopq.niter_pq_0 = niter_pq_0
    nopq.niter_pq = niter_pq
    nopq.max_train_points = max_train_points
    return nopq


def _opq_timeit(fn):
    """对 fn() 计时, 返回单次耗时 (秒)。"""
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def _max_rel_diff(a, b):
    """返回两个数组的 (maxAbsDiff, maxRelDiff)。

    相对误差定义与 C++ 测试 TestNpuOPQ.cpp 的 compareArrays 一致:
    rel = |a - b| / (1 + |a|)。分母带 +1 保护, 避免元素接近 0
    (OPQ 旋转矩阵 A 有大量接近 0 的元素) 时相对误差失真爆表。
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    dabs = np.abs(a - b)
    return float(dabs.max()), float((dabs / (1.0 + np.abs(a))).max())


def bench_opq_perf(
    xb,
    d,
    M,
    cpu_opq,
    cpu_train_s,
    device=0,
):
    """NPU vs CPU OPQ 性能基准: 训练耗时 / 旋转耗时 (性能脚本用)。

    复用 train_opq 已训练好的 CPU OPQMatrix 及其训练耗时 (cpu_train_s),
    只需再训练一次同参数的 NPU OPQ 即可对比, 避免 CPU 重复训练。
    返回 dict, 包含训练/旋转耗时与加速比。
    """
    xb32 = np.ascontiguousarray(xb, dtype=np.float32)
    nb = xb.shape[0]

    # 从已训练的 CPU OPQMatrix 读取训练参数, 保证 NPU 侧同参数对比
    niter = cpu_opq.niter
    niter_pq_0 = cpu_opq.niter_pq_0
    niter_pq = cpu_opq.niter_pq
    max_train_points = cpu_opq.max_train_points

    result = {}

    # warmup: 用全量数据对 NPU 跑一遍 train + apply (排除首次初始化开销)
    print_section('OPQ 性能基准: NPU vs CPU (warmup: 全量数据 NPU train+apply)')
    warm_npu = _make_npu_opq(d, M, 1, niter_pq_0, niter_pq, max_train_points, device)
    warm_npu.train(xb32)
    warm_npu.apply_py(xb32)

    # 1. 训练阶段耗时 (CPU 耗时复用 train_opq 的结果, 只测 NPU)
    print_section(f'OPQ 训练阶段耗时 (niter={niter})')
    t_cpu_train = cpu_train_s
    t_npu_train = _opq_timeit(
        lambda: _make_npu_opq(d, M, niter, niter_pq_0, niter_pq, max_train_points, device).train(xb32)
    )
    print(f'  CPU: {t_cpu_train:.3f}s')
    print(f'  NPU: {t_npu_train:.3f}s')
    print(f'  加速比 (CPU/NPU): {t_cpu_train / t_npu_train:.2f}x')
    result['train_cpu_s'] = t_cpu_train
    result['train_npu_s'] = t_npu_train
    result['train_speedup'] = t_cpu_train / t_npu_train

    # 2. 旋转数据阶段耗时 (CPU 复用 train_opq 的结果, NPU 用同参数训练)
    print_section(f'OPQ 旋转数据阶段耗时 (apply, nb={nb})')
    t_cpu_apply = _opq_timeit(lambda: cpu_opq.apply_py(xb32))
    npu_opq = _make_npu_opq(d, M, niter, niter_pq_0, niter_pq, max_train_points, device)
    npu_opq.train(xb32)
    t_npu_apply = _opq_timeit(lambda: npu_opq.apply_py(xb32))
    print(f'  CPU: {t_cpu_apply:.3f}s')
    print(f'  NPU: {t_npu_apply:.3f}s')
    print(f'  加速比 (CPU/NPU): {t_cpu_apply / t_npu_apply:.2f}x')
    result['apply_cpu_s'] = t_cpu_apply
    result['apply_npu_s'] = t_npu_apply
    result['apply_speedup'] = t_cpu_apply / t_npu_apply

    return result


def bench_opq_accuracy(
    xb,
    xq,
    d,
    M,
    cpu_opq,
    device=0,
):
    """NPU vs CPU OPQ 精度基准: 旋转矩阵匹配度 (精度脚本用)。

    复用 train_opq 已训练好的 CPU OPQMatrix (即实际用于预处理变换的矩阵),
    只需再训练一次同参数的 NPU OPQ 即可对比, 避免 CPU 重复训练。
    返回 dict, 包含旋转矩阵 A 与变换后数据 xT 的匹配度。
    """
    xb32 = np.ascontiguousarray(xb, dtype=np.float32)
    xq32 = np.ascontiguousarray(xq, dtype=np.float32)

    # 从已训练的 CPU OPQMatrix 读取训练参数, 保证 NPU 侧同参数对比
    niter = cpu_opq.niter
    niter_pq_0 = cpu_opq.niter_pq_0
    niter_pq = cpu_opq.niter_pq
    max_train_points = cpu_opq.max_train_points

    # warmup: 用全量数据对 NPU 跑一遍 train + apply (排除首次初始化开销)
    print_section('OPQ 精度基准: NPU vs CPU (warmup: 全量数据 NPU train+apply)')
    warm_npu = _make_npu_opq(d, M, 1, niter_pq_0, niter_pq, max_train_points, device)
    warm_npu.train(xb32)
    warm_npu.apply_py(xb32)

    # 旋转矩阵匹配度 (与 CPU 相同的训练参数)
    print_section(f'OPQ 旋转矩阵匹配度 (niter={niter})')
    copq = cpu_opq  # 复用 train_opq 的训练结果, 不再重复训练 CPU
    nopq = _make_npu_opq(d, M, niter, niter_pq_0, niter_pq, max_train_points, device)
    nopq.train(xb32)
    a_max_abs, a_max_rel = _max_rel_diff(faiss.vector_to_array(copq.A), faiss.vector_to_array(nopq.A))
    xt_cpu = copq.apply_py(xq32)
    xt_npu = nopq.apply_py(xq32)
    xt_max_abs, xt_max_rel = _max_rel_diff(xt_cpu, xt_npu)
    print(f'  旋转矩阵 A   : maxAbsDiff={a_max_abs:.8f}, maxRelDiff={a_max_rel:.8f}')
    print(f'  变换后数据 xT : maxAbsDiff={xt_max_abs:.8f}, maxRelDiff={xt_max_rel:.8f}')

    return {
        'A_max_abs_diff': a_max_abs,
        'A_max_rel_diff': a_max_rel,
        'xt_max_abs_diff': xt_max_abs,
        'xt_max_rel_diff': xt_max_rel,
    }


def add_common_distributed_args(parser):
    """追加 NPU 分布式训练/部署参数 (IVFPQ 精度与性能测试共用)"""
    parser.add_argument(
        '--device-list',
        type=int,
        nargs='+',
        default=None,
        help='NPU IVFPQ 常驻设备 ID 列表; 不指定则只用主设备',
    )
    parser.add_argument(
        '--training-devices',
        type=int,
        nargs='+',
        default=None,
        help='训练用 NPU 设备 ID 列表; 不指定则复用 --device-list',
    )
    parser.add_argument(
        '--train-samples-per-list',
        type=int,
        default=40,
        help='每个 centroid 最多采样的训练向量数',
    )


def add_common_args(parser):
    """追加精度/性能测试共用的通用参数组 (搜索/度量/训练/OPQ/分布式)"""
    add_common_search_args(parser)
    add_common_metric_args(parser)
    add_common_train_args(parser)
    add_common_opq_args(parser)
    add_common_distributed_args(parser)


def add_common_cache_args(parser):
    """追加缓存模式参数 (--cache-mode, 精度与性能测试共用)"""
    parser.add_argument(
        '--cache-mode',
        type=str,
        choices=['auto', 'save', 'load', 'none'],
        default='auto',
        help='缓存模式: auto=有则读无则写, save=只写, load=只读(缺失则报错), none=禁用',
    )


# ========== 序列化缓存支持 ==========
def params_signature(
    d, nb, seed, nlist, M, nbits, metric, niter, train_seed, nredo, opq=False, opq_niter=50, by_residual=True
):
    """
    根据影响训练结果的参数生成稳定签名 (SHA1 前 16 位)。
    注意: nprobe/k/batch/对比容差不参与签名, 因为它们只影响搜索而非训练好的索引。
    opq: 是否开启 OPQ 预处理; 参与签名, 防止 OPQ 运行复用未做 OPQ 变换的旧缓存。
    opq_niter: OPQ 训练迭代次数; 仅当 opq=True 时纳入签名。
    by_residual: 是否开启残差配置; 参与签名, 防止残差/非残差索引混用缓存。
    """
    sig_dict = {
        'd': d,
        'nb': nb,
        'seed': seed,
        'nlist': nlist,
        'M': M,
        'nbits': nbits,
        'metric': metric,
        'niter': niter,
        'train_seed': train_seed,
        'nredo': nredo,
        'opq': bool(opq),
        'by_residual': bool(by_residual),
    }
    if opq:
        sig_dict['opq_niter'] = opq_niter
    blob = json.dumps(sig_dict, sort_keys=True).encode('utf-8')
    return hashlib.sha1(blob).hexdigest()[:16]


def index_cache_path(cache_dir, kind, sig):
    """
    返回缓存文件路径。
      cache_dir: 缓存目录
      kind:      路径种类前缀 (如 'cpu'/'npu'/'qps'/'ivfpq_qps'), 用于区分 CPU/NPU 索引
      sig:       参数签名
    """
    return os.path.join(cache_dir, f"ivfpq_{kind}_{sig}.index")


# ========== 辅助打印 ==========
def print_section(title, width=60):
    """打印分隔标题"""
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def prepare_data(d=128, nb=50000, nq=4, seed=12345, use_float16=True):
    """生成 L2 归一化的训练/查询数据

    Args:
        use_float16: True 返回 float16, False 返回 float32
    """
    np.random.seed(seed)
    xb = np.random.standard_normal((nb, d)).astype('float32')
    xq = np.random.standard_normal((nq, d)).astype('float32')

    out_dtype = np.float16 if use_float16 else np.float32

    def l2_normalize(mat):
        norm = np.linalg.norm(mat, axis=1, keepdims=True)
        norm[norm < 1e-8] = 1.0
        return (mat / norm).astype(out_dtype)

    xb_norm = l2_normalize(xb)
    xq_norm = l2_normalize(xq)
    return xb_norm, xq_norm


def dataset_cache_path(cache_dir, d, nb, nq, seed, use_float16):
    """返回数据集缓存文件路径 (xb/xq 两个 .npy 文件)。

    签名仅由影响数据内容的参数决定: 维度 / 底库数 / 查询数 / 种子 / 精度。
    """
    sig_dict = {
        'd': d,
        'nb': nb,
        'nq': nq,
        'seed': seed,
        'use_float16': bool(use_float16),
    }
    blob = json.dumps(sig_dict, sort_keys=True).encode('utf-8')
    sig = hashlib.sha1(blob).hexdigest()[:16]
    return (
        os.path.join(cache_dir, f"dataset_{sig}_xb.npy"),
        os.path.join(cache_dir, f"dataset_{sig}_xq.npy"),
    )


def load_or_prepare_data(
    d=128,
    nb=50000,
    nq=4,
    seed=12345,
    use_float16=True,
    data_cache_dir=None,
    data_cache_mode='auto',
):
    """生成 L2 归一化数据, 并按 data_cache_mode 读写数据集缓存。

    数据生成 (随机采样 + L2 归一化 + 精度转换) 在 nb 很大时较耗时,
    缓存后下次直接 np.load 加载 .npy 文件即可复用。

    缓存模式 (与 --cache-mode 语义一致):
    auto: 缓存存在则加载, 否则生成并保存
    save: 总是重新生成并保存 (覆盖旧缓存)
    load: 只加载, 缓存缺失则报错
    none: 不读写缓存, 直接生成
    data_cache_dir 为空/None 时禁用数据集缓存。
    """
    cache_enabled = bool(data_cache_dir)
    can_load = cache_enabled and data_cache_mode in ('auto', 'load')

    xb_path = xq_path = None
    if cache_enabled:
        xb_path, xq_path = dataset_cache_path(data_cache_dir, d, nb, nq, seed, use_float16)

    # ---- 尝试加载缓存 ----
    if can_load and os.path.exists(xb_path) and os.path.exists(xq_path):
        try:
            xb = np.load(xb_path)
            xq = np.load(xq_path)
            out_dtype = np.float16 if use_float16 else np.float32
            shape_ok = xb.shape == (nb, d) and xq.shape == (nq, d) and xb.dtype == out_dtype and xq.dtype == out_dtype
            if shape_ok:
                print(f"  [data-cache] 已加载数据集: {xb_path} (+xq)")
                return xb, xq
            print(f"  [data-cache] 缓存形状/精度不匹配 (shape={xb.shape},{xq.shape}, dtype={xb.dtype}), 重新生成")
        except Exception as exc:
            print(f"  [data-cache] 缓存文件损坏 ({exc}), 重新生成")

    if data_cache_mode == 'load' and cache_enabled:
        raise FileNotFoundError(f"data_cache_mode='load' 但数据集缓存不存在: {xb_path}")

    # ---- 生成数据 ----
    xb, xq = prepare_data(d=d, nb=nb, nq=nq, seed=seed, use_float16=use_float16)

    # ---- 按模式保存 ----
    if cache_enabled and data_cache_mode != 'none':
        os.makedirs(data_cache_dir, exist_ok=True)
        np.save(xb_path, xb)
        np.save(xq_path, xq)
        print(f"  [data-cache] 已保存数据集: {xb_path} (+xq)")
    return xb, xq


# ========== CPU IndexIVFPQ 构造与训练 ==========
def build_ivfpq_index(d, nlist, M, nbits, metric):
    """根据度量构造 CPU IndexIVFPQ (quantizer 固定用 IndexFlatL2)"""
    quantizer = faiss.IndexFlatL2(d)
    if metric == 'L2':
        return faiss.IndexIVFPQ(quantizer, d, nlist, M, nbits, faiss.METRIC_L2)
    return faiss.IndexIVFPQ(quantizer, d, nlist, M, nbits, faiss.METRIC_INNER_PRODUCT)


def configure_ivfpq_training(index, nb, niter, train_seed, nredo, by_residual=True, metric='IP'):
    """
    把 IndexIVFPQ 的 coarse + PQ 训练参数对齐到 NPU 全量训练配置。
    返回 index 本身 (便于链式调用)。

    metric: 'IP' 或 'L2'。spherical K-means 仅适用于 IP 度量;
    L2 度量必须关闭 spherical, 否则粗量化器聚类方向错误。
    """
    index.cp.spherical = metric == 'IP'
    index.cp.niter = niter
    index.cp.seed = train_seed
    index.cp.nredo = nredo
    index.cp.max_points_per_centroid = nb

    index.pq.cp.spherical = False
    index.pq.cp.niter = niter
    index.pq.cp.seed = train_seed
    index.pq.cp.nredo = nredo
    index.pq.cp.max_points_per_centroid = nb

    index.by_residual = by_residual
    return index


def cache_flags(cache_dir, cache_mode, cache_path):
    """
    解析缓存读写许可。
      cache_mode='none' 显式禁用缓存; 否则与 cache_dir/cache_path 共同决定。
    返回 (cache_enabled, can_load, can_save)。
    """
    cache_enabled = bool(cache_dir) and cache_mode != 'none' and cache_path is not None
    can_load = cache_enabled and cache_mode in ('auto', 'load')
    can_save = cache_enabled and cache_mode in ('auto', 'save')
    return cache_enabled, can_load, can_save


def load_cpu_index_or_raise(cache_path, cache_enabled, cache_mode, can_load):
    """
    嘗试从 cache_path 加载 CPU 索引。
      - 命中: 返回 (index, True)
      - 未启用/未命中: 返回 (None, False)
      - cache_mode='load' 但缺失: raise FileNotFoundError
    """
    if can_load and os.path.exists(cache_path):
        index = faiss.read_index(cache_path)
        print(f"  [cache] 已加载 CPU 索引: {cache_path} (ntotal={index.ntotal})")
        return index, True
    if cache_mode == 'load' and cache_enabled and not os.path.exists(cache_path):
        raise FileNotFoundError(f"cache_mode='load' 但缓存不存在: {cache_path}")
    return None, False


def save_cpu_index(index, cache_path):
    """把 CPU 索引写入文件"""
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    faiss.write_index(index, cache_path)
    print(f"  [cache] 已保存 CPU 索引: {cache_path}")


def train_ivfpq_cpu(
    xb,
    d,
    nlist,
    M,
    nbits,
    metric='IP',
    niter=3,
    train_seed=1234,
    nredo=1,
    cache_dir=None,
    cache_mode='auto',
    cache_path=None,
    section_title=None,
    force_retrain=False,
    by_residual=True,
):
    """
    在 CPU 上训练 IndexIVFPQ + add。
    若 cache_path 存在且 cache_mode 允许读取, 直接加载索引跳过训练;
    否则训练完成后按 cache_mode 决定是否写出索引。

    section_title: 自定义训练分隔标题; 不指定则用默认。
    force_retrain: True 时强制独立训练, 既不读也不写 CPU 缓存。
    by_residual: 是否开启残差配置; 影响训练出的索引, 需与 NPU 侧保持一致。
    """
    print_section(section_title or f"CPU 训练: IndexIVFPQ (nlist={nlist}, M={M}, nbits={nbits})")

    nb = len(xb)
    cache_enabled, can_load, can_save = cache_flags(cache_dir, cache_mode, cache_path)

    if force_retrain and cache_enabled:
        print("  [cache] force_retrain=True, CPU 缓存读写已禁用, 强制独立训练")
        can_load = False
        can_save = False

    index, hit = load_cpu_index_or_raise(cache_path, cache_enabled, cache_mode, can_load)
    if hit:
        return index

    index = build_ivfpq_index(d, nlist, M, nbits, metric)
    configure_ivfpq_training(index, nb, niter, train_seed, nredo, by_residual=by_residual, metric=metric)

    print(f"  CPU cp.max_points_per_centroid={index.cp.max_points_per_centroid} (强制不子采样, 对齐 NPU 全量训练)")
    print("训练中...")
    t0 = time.time()
    index.train(xb)
    t1 = time.time()
    print(f"训练完成 ({t1 - t0:.2f}s)")

    print(f"添加向量 ({len(xb)} 条)...")
    index.add(xb)
    print(f"添加完成, ntotal={index.ntotal}")

    if can_save:
        save_cpu_index(index, cache_path)

    return index


# ========== NPU 资源与索引转换 ==========
def get_npu_resources():
    """获取 NPU 资源"""
    num_npus = faiss.get_num_npus()
    if num_npus == 0:
        print("错误: 未检测到 NPU 设备")
        return None
    print(f"检测到 {num_npus} 个 NPU 设备")
    try:
        res = faiss.StandardNpuResources()
        print("NPU 资源获取成功")
        return res
    except Exception as e:
        print(f"错误: 获取 NPU 资源失败: {e}")
        return None


def cpu_index_to_npu(res, cpu_index):
    """把训练好的 CPU 索引转换为 NPU 索引"""
    opts = faiss.NpuClonerOptions()
    npu_index = faiss.index_cpu_to_npu(res, 0, cpu_index, opts)
    if npu_index is None:
        raise RuntimeError("index_cpu_to_npu 返回 None")
    return npu_index


# ========== NPU 设备辅助函数 ==========
def push_int_vector(dst, values):
    """向 faiss IntVector 追加整数列表"""
    for v in values:
        dst.push_back(int(v))


def unpack_int_vector(raw):
    """
    把 SWIG 暴露的 std::vector<int32_t> 包装对象 (Int32Vector) 展开为 Python list。
    兼容 SWIG 绑定直接返回原生 list 的情况。
    """
    try:
        return [int(v) for v in raw]
    except TypeError:
        pass
    get_size = getattr(raw, 'size', None)
    if callable(get_size):
        try:
            n = int(get_size())
            at = getattr(raw, 'at', None)
            if callable(at):
                return [int(at(i)) for i in range(n)]
            return [int(raw[i]) for i in range(n)]
        except (TypeError, IndexError, ValueError):
            pass
    try:
        n = len(raw)
        return [int(raw[i]) for i in range(n)]
    except (TypeError, IndexError, ValueError):
        pass
    return None


def available_device_list(requested_devices):
    """过滤出实际可用的 NPU 设备列表; None/空列表返回 None"""
    if not requested_devices:
        return None
    num_devices = faiss.get_num_npus()
    available = [d for d in requested_devices if 0 <= d < num_devices]
    if not available:
        print(f"错误: 请求的设备 {requested_devices} 均不可用 (可用数={num_devices})")
        return None
    if len(available) < len(requested_devices):
        print(f"警告: 部分设备不可用, 实际使用 {available} (请求 {requested_devices})")
    return available


def print_npu_distribution(npu_index, expected_devices=None):
    """打印 NPU 索引的设备分布信息 (best-effort)"""
    try:
        raw = npu_index.getDeviceList()
    except AttributeError:
        print("  [distributed] 当前 Python 绑定未暴露 getDeviceList(), 跳过设备列表校验")
        return
    except Exception as e:
        print(f"  [distributed] getDeviceList() 调用失败 ({e}), 跳过设备列表校验")
        return

    actual_devices = unpack_int_vector(raw)
    if actual_devices is None:
        print(f"  [distributed] 设备列表类型不可解析 (type={type(raw).__name__}), 跳过")
        return

    print(f"  [distributed] deviceList(actual) = {actual_devices}")
    if expected_devices and actual_devices != list(expected_devices):
        raise AssertionError(f"NPU deviceList 不符合预期: expected={expected_devices}, actual={actual_devices}")


# ========== NPU 索引训练/加载 (统一入口) ==========
def train_npu_index(
    xb,
    d,
    nlist,
    M,
    nbits,
    metric='IP',
    niter=3,
    train_seed=1234,
    nredo=1,
    cache_dir=None,
    cache_mode='auto',
    cache_path=None,
    device_list=None,
    training_devices=None,
    train_samples_per_list=40,
    use_float16_lookup=True,
    nprobe=None,
    replicate_data=False,
    by_residual=True,
):
    """
    在 NPU 上训练 (或从缓存加载) NpuIndexIVFPQ, 返回 NPU 索引。

    缓存策略:
      - NPU 索引无法直接序列化, 训练完成后转为 CPU 索引保存
      - 加载时: 读取 CPU 索引 → 转换为 NPU 索引
      - 因此 cache_path 存储的是 CPU 索引快照

    参数:
      nprobe: 如果提供, 在返回前设置到索引上 (精度测试用)

    返回:
      NpuIndexIVFPQ 实例, 或 None (失败时)
    """
    print_section(f"NPU 索引准备: NpuIndexIVFPQ (nlist={nlist}, M={M}, nbits={nbits})")

    resolved_devices = available_device_list(device_list)
    if resolved_devices is None:
        resolved_devices = [0]
    if training_devices is None:
        resolved_training = list(resolved_devices)
    else:
        resolved_training = available_device_list(training_devices)
        if resolved_training is None:
            resolved_training = list(resolved_devices)

    res = get_npu_resources()
    if res is None:
        return None

    metric_type = faiss.METRIC_L2 if metric == 'L2' else faiss.METRIC_INNER_PRODUCT

    config = faiss.NpuIndexIVFPQConfig()
    config.useFloat16LookupTables = use_float16_lookup
    config.useNpuTrain = True
    config.allowCpuCoarseQuantizer = True
    # spherical K-means 仅适用于 IP 度量; L2 必须关闭, 与 NpuIndexIVFPQ::train
    # 内部的 metric 分支保持一致。
    config.cp.spherical = metric != 'L2'
    config.cp.niter = niter
    config.cp.seed = train_seed
    config.cp.nredo = nredo
    config.device = resolved_devices[0]
    push_int_vector(config.deviceList, resolved_devices)

    config.cp.max_points_per_centroid = train_samples_per_list

    print(f"  [distributed] deviceList = {resolved_devices}")
    print(f"  [distributed] cp.max_points_per_centroid={config.cp.max_points_per_centroid}")
    if replicate_data:
        if len(resolved_devices) < 2:
            print("  [distributed] 警告: replicate_data 需 ≥ 2 个设备, 回退 sharded 路径")
        else:
            config.replicateData = True
            print("  [distributed] replicateData = True (全量复制到所有设备)")

    # ---- 缓存逻辑 ----
    cache_enabled = bool(cache_dir) and cache_path is not None
    can_load = cache_enabled and cache_mode in ('auto', 'load')
    can_save = cache_enabled and cache_mode in ('auto', 'save')

    if can_load and os.path.exists(cache_path):
        cpu_index = faiss.read_index(cache_path)
        print(f"  [cache] 已加载 CPU 索引: {cache_path} (ntotal={cpu_index.ntotal})")
        npu_index = faiss.NpuIndexIVFPQ(res, cpu_index, config)
        print_npu_distribution(npu_index, resolved_devices)
        if nprobe is not None:
            npu_index.nprobe = nprobe
        return npu_index

    if cache_mode == 'load' and cache_enabled and not os.path.exists(cache_path):
        raise FileNotFoundError(f"cache_mode='load' 但缓存不存在: {cache_path}")

    try:
        t0 = time.time()
        npu_index = faiss.NpuIndexIVFPQ(res, d, nlist, M, nbits, metric_type, by_residual, config)
        npu_index.pq.cp.max_points_per_centroid = train_samples_per_list
        t1 = time.time()
        print(f"创建索引完成 ({t1 - t0:.2f}s)")
        print_npu_distribution(npu_index, resolved_devices)

        print("NPU 训练中...")
        npu_index.train(xb)
        t2 = time.time()
        print(f"训练完成 ({t2 - t1:.2f}s)")

        print(f"添加向量 ({len(xb)} 条)...")
        npu_index.add(xb)
        t3 = time.time()
        print(f"添加完成, ntotal={npu_index.ntotal} ({t3 - t2:.2f}s)")

        if nprobe is not None:
            npu_index.nprobe = nprobe
            print(f"nprobe 设置为 {npu_index.nprobe}")

        if can_save:
            cpu_index = faiss.index_npu_to_cpu(npu_index)
            print(f"  [cache] NPU 索引无法直接序列化, 转出 CPU 索引再保存: {cache_path}")
            save_cpu_index(cpu_index, cache_path)
        return npu_index

    except Exception as e:
        print(f"错误: NPU train/add 失败: {e}")
        traceback.print_exc()
        return None
