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
NPU NpuIndexIVFPQ 检索性能测试

测试流程:
  1. 在 NPU 上直接训练 NpuIndexIVFPQ (如有缓存则读取, 跳过训练)
  2. 遍历参数网格 (nlist x nprobe x batch), 对每个组合测量搜索 QPS
  3. 打印参数网格下的 QPS 统计表格

参数网格说明:
  --nlist, --nprobe, --batch 均接受多个值 ( nargs='+').
  会先按 nlist 分组训练索引 (相同 nlist 复用同一个索引), 再在该索引下
  遍历 nprobe x batch 的所有组合, 测量对应 QPS。

测试示例：
  # replicated
  python test_ivfpq_performance.py --device-list 0 1 --replicate-data --nlist 262144 --batch 256 512 1024
  # sharded
  python test_ivfpq_performance.py --device-list 0 1 --skip-cpu-reference --nlist 262144
  # 开启 OPQ
  python test_ivfpq_performance.py --d 1024 --opq --opq-niter 3

环境要求:
  export ASCEND_CUSTOM_OPP_PATH=/usr/local/Ascend/cann/opp/vendors/faiss_npu_math
"""

# pylint: disable=R0801

import argparse
import itertools
import json
import os
import time
import traceback

import numpy as np

from test_ivfpq_common import (
    add_common_args,
    add_common_cache_args,
    apply_opq,
    bench_opq_perf,
    index_cache_path,
    params_signature,
    prepare_data,
    print_section,
    positive_int,
    train_opq,
    train_npu_index,
)


# ========== 参数解析 ==========
def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="NPU NpuIndexIVFPQ 检索 QPS 性能测试 (参数网格)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 数据参数
    parser.add_argument('--d', type=positive_int, default=128, help='向量维度')
    parser.add_argument('--nb', type=positive_int, default=50000, help='底库向量数')
    parser.add_argument(
        '--nq',
        type=positive_int,
        default=1024,
        help='查询向量总数 (>= max(batch), 多余部分会被裁剪)',
    )
    parser.add_argument('--seed', type=int, default=12345, help='随机数据生成种子')

    # 索引参数 (nlist 为 list)
    parser.add_argument(
        '--nlist',
        type=positive_int,
        nargs='+',
        default=[1024, 2048, 4096],
        help='聚类中心数列表 (参数网格, 会按 nlist 分组训练/加载索引)',
    )
    parser.add_argument('--M', type=positive_int, default=4, help='PQ 子量化器数 (M)')
    parser.add_argument('--nbits', type=positive_int, default=8, help='PQ 每子向量比特数 (nbits)')

    # 搜索参数网格 (nprobe, batch 均为 list)
    parser.add_argument(
        '--nprobe',
        type=positive_int,
        nargs='+',
        default=[8, 16, 32, 64],
        help='探测的聚类数列表 (参数网格)',
    )
    parser.add_argument(
        '--batch',
        type=positive_int,
        nargs='+',
        default=[1, 4, 16, 64, 256],
        help='查询批量大小列表 (参数网格)',
    )
    add_common_args(parser)

    parser.add_argument(
        '--use-float16-lookup',
        action='store_true',
        default=True,
        help='在列表扫描算子里使用 float16 残差距离表',
    )
    parser.add_argument(
        '--search-only',
        action='store_true',
        default=False,
        help='搜索专用模式: 不构建 host id 映射, 加快缓存加载',
    )
    parser.add_argument(
        '--replicate-data',
        action='store_true',
        default=False,
        help='启用 Data-Replicated 模式: 每设备全量倒排列表, query 切分并行搜索',
    )

    # QPS 测量参数
    parser.add_argument('--warmup', type=positive_int, default=2, help='每个组合预热搜索次数 (不计入 QPS)')
    parser.add_argument('--repeat', type=positive_int, default=5, help='每个组合正式搜索次数 (取平均计算 QPS)')

    # 序列化缓存参数
    parser.add_argument(
        '--cache-dir',
        type=str,
        default='ivfpq_qps_cache',
        help='索引缓存目录; 置空则禁用缓存',
    )
    add_common_cache_args(parser)

    # 输出参数
    parser.add_argument('--out', type=str, default=None, help='QPS 结果 JSON 写出路径 (可选)')

    args = parser.parse_args()
    if args.opq:
        if args.d % args.M:
            parser.error('OPQ requires --M to divide --d')
    return args


# ========== QPS 测量 ==========
def measure_qps(npu_index, xq, batch, k, warmup, repeat, opq=None):
    """
    在 NPU 索引上测量指定 batch 大小下的搜索 QPS。
    返回 {avg_ms, std_ms, min_ms, max_ms, qps}.
    QPS = batch / (avg_ms / 1000.0)
    """
    nq_total = xq.shape[0]
    if batch > nq_total:
        raise ValueError(f"batch={batch} 超过查询向量总数 nq={nq_total}")

    xq_batch = xq[:batch]

    # ---- 预热 ----
    for _ in range(warmup):
        if opq is not None:
            xq_transformed, _ = apply_opq(opq, xq_batch)
            npu_index.search(xq_transformed, k)
        else:
            npu_index.search(xq_batch, k)

    # ---- 正式测量 ----
    times_ms = []
    opq_times_ms = []
    npu_times_ms = []
    for _ in range(repeat):
        t0 = time.time()
        if opq is not None:
            xq_transformed, _ = apply_opq(opq, xq_batch)
            t1 = time.time()
            npu_index.search(xq_transformed, k)
            t2 = time.time()
            opq_times_ms.append((t1 - t0) * 1000.0)
            npu_times_ms.append((t2 - t1) * 1000.0)
            times_ms.append((t2 - t0) * 1000.0)
        else:
            npu_index.search(xq_batch, k)
            t1 = time.time()
            times_ms.append((t1 - t0) * 1000.0)

    avg_ms = float(np.mean(times_ms))
    std_ms = float(np.std(times_ms))
    qps = batch / (avg_ms / 1000.0)

    result = {
        'avg_ms': avg_ms,
        'std_ms': std_ms,
        'min_ms': float(np.min(times_ms)),
        'max_ms': float(np.max(times_ms)),
        'qps': qps,
    }
    if opq_times_ms:
        result['opq_avg_ms'] = float(np.mean(opq_times_ms))
        result['npu_avg_ms'] = float(np.mean(npu_times_ms))
        result['npu_qps'] = batch / (result['npu_avg_ms'] / 1000.0)
    return result


def train_npu_index_qps(*args, **kwargs):
    """QPS 测试专用封装, 委托给 train_npu_index"""
    return train_npu_index(*args, **kwargs)


# ========== 参数网格主流程 ==========
def run_grid_test(args):
    """遍历 nlist x nprobe x batch 参数网格, 测量每个组合的 QPS"""
    print_section(
        f"NPU IVFPQ QPS 参数网格测试: d={args.d}, nb={args.nb}, nq={args.nq}, "
        f"M={args.M}, nbits={args.nbits}, opq={args.opq}, by_residual={args.by_residual}, "
        f"metric={args.metric}, k={args.k}, "
        f"niter={args.niter}, train_seed={args.train_seed}, nredo={args.nredo}"
    )
    print(f"参数网格: nlist={args.nlist}, nprobe={args.nprobe}, batch={args.batch}")
    print(f"测量: warmup={args.warmup}, repeat={args.repeat}")
    print(f"缓存: cache_dir={args.cache_dir}, cache_mode={args.cache_mode}")
    print(f"NPU 设备: device_list={args.device_list}, training_devices={args.training_devices}")
    print(f"数据复制模式: replicate_data={args.replicate_data}")

    # ---- 数据准备 ----
    xb, xq = prepare_data(d=args.d, nb=args.nb, nq=args.nq, seed=args.seed, use_float16=args.use_float16_lookup)
    opq_matrix = None
    if args.opq:
        print_section(f'OPQ preprocessing: d={args.d}, M={args.M}')
        # CPU OPQ 训练 (用于预处理变换, 同时作为 NPU 对比的基准)
        opq_matrix, train_seconds = train_opq(xb, args.d, args.M, args.opq_niter)
        # ---- CPU vs NPU OPQ 性能基准: 复用上面的 CPU 结果与耗时, 只再训一次 NPU ----
        bench_opq_perf(
            xb,
            args.d,
            args.M,
            opq_matrix,
            train_seconds,
            device=(args.device_list[0] if args.device_list else 0),
        )
        xb, base_seconds = apply_opq(opq_matrix, xb)
        print(f'OPQ train={train_seconds:.2f}s, base transform={base_seconds:.2f}s')
    print(f"数据: 底库 {xb.shape}, 查询 {xq.shape}")

    # 校验 batch 不超过查询数
    max_batch = max(args.batch)
    if max_batch > args.nq:
        raise ValueError(f"最大 batch={max_batch} 超过查询向量总数 nq={args.nq}, 请调小 --batch 或调大 --nq")

    # ---- 按 nlist 分组准备索引, 同 nlist 复用 ----
    results = []

    for nlist in args.nlist:
        print_section(f"nlist={nlist} 索引准备")
        sig = params_signature(
            args.d,
            args.nb,
            args.seed,
            nlist,
            args.M,
            args.nbits,
            args.metric,
            args.niter,
            args.train_seed,
            args.nredo,
            opq=args.opq,
            opq_niter=args.opq_niter,
            by_residual=args.by_residual,
        )
        cache_path = index_cache_path(args.cache_dir, 'qps', sig) if args.cache_dir else None
        if cache_path:
            print(f"  [cache] 签名={sig}, 路径={cache_path}")

        try:
            npu_index = train_npu_index_qps(
                xb,
                args.d,
                nlist,
                args.M,
                args.nbits,
                metric=args.metric,
                niter=args.niter,
                train_seed=args.train_seed,
                nredo=args.nredo,
                cache_dir=args.cache_dir,
                cache_mode=args.cache_mode,
                cache_path=cache_path,
                device_list=args.device_list,
                training_devices=args.training_devices,
                train_samples_per_list=args.train_samples_per_list,
                use_float16_lookup=args.use_float16_lookup,
                replicate_data=args.replicate_data,
                by_residual=args.by_residual,
            )
        except Exception as e:
            print(f"错误: nlist={nlist} NPU 索引准备失败: {e}")
            traceback.print_exc()
            continue

        if npu_index is None:
            print(f"跳过 nlist={nlist}")
            continue

        print(f"  NPU 索引就绪, ntotal={npu_index.ntotal}")

        # ---- 在该索引下遍历 nprobe x batch ----
        print_section(f"nlist={nlist} QPS 网格测量")
        if opq_matrix is not None:
            header = (
                f"{'nprobe':<8} {'batch':<8} {'opq(ms)':<12} {'npu(ms)':<12} "
                f"{'e2e(ms)':<12} {'E2E QPS':<12} {'NPU QPS':<12}"
            )
        else:
            header = f"{'nprobe':<8} {'batch':<8} {'avg(ms)':<12} {'std(ms)':<12} {'min(ms)':<12} {'max(ms)':<12} {'QPS':<12}"
        print("-" * 88)
        print(header)
        print("-" * 88)

        for nprobe, batch in itertools.product(args.nprobe, args.batch):
            try:
                npu_index.nprobe = nprobe
                stat = measure_qps(npu_index, xq, batch, args.k, args.warmup, args.repeat, opq_matrix)
                if opq_matrix is not None:
                    print(
                        f"{nprobe:<8} {batch:<8} {stat['opq_avg_ms']:<12.3f} "
                        f"{stat['npu_avg_ms']:<12.3f} {stat['avg_ms']:<12.3f} "
                        f"{stat['qps']:<12.2f} {stat['npu_qps']:<12.2f}"
                    )
                else:
                    print(
                        f"{nprobe:<8} {batch:<8} {stat['avg_ms']:<12.3f} "
                        f"{stat['std_ms']:<12.3f} {stat['min_ms']:<12.3f} "
                        f"{stat['max_ms']:<12.3f} {stat['qps']:<12.2f}"
                    )
                results.append(
                    {
                        'nlist': nlist,
                        'nprobe': nprobe,
                        'batch': batch,
                        'opq': args.opq,
                        **stat,
                    }
                )
            except Exception as e:
                print(f"错误: nlist={nlist}, nprobe={nprobe}, batch={batch} 测试失败: {e}")
                traceback.print_exc()

        print("-" * 88)

    # ---- 汇总统计 ----
    print_summary(results, args)

    # ---- 写出 JSON ----
    if args.out:
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(
                {
                    'config': {
                        'd': args.d,
                        'nb': args.nb,
                        'nq': args.nq,
                        'M': args.M,
                        'nbits': args.nbits,
                        'opq': args.opq,
                        'opq_niter': args.opq_niter,
                        'by_residual': args.by_residual,
                        'metric': args.metric,
                        'k': args.k,
                        'niter': args.niter,
                        'train_seed': args.train_seed,
                        'nredo': args.nredo,
                        'warmup': args.warmup,
                        'repeat': args.repeat,
                        'nlist': args.nlist,
                        'nprobe': args.nprobe,
                        'batch': args.batch,
                        'device_list': args.device_list,
                        'training_devices': args.training_devices,
                        'train_samples_per_list': args.train_samples_per_list,
                        'use_float16_lookup': args.use_float16_lookup,
                    },
                    'results': results,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        print(f"\nQPS 结果已写出: {args.out}")

    return results


def print_summary(results, args):
    """打印汇总统计: 按 nlist 分组, 找出每组及全局最高 QPS 的组合"""
    print_section("QPS 汇总统计")

    if not results:
        print("无有效结果")
        return

    by_nlist = {}
    for r in results:
        by_nlist.setdefault(r['nlist'], []).append(r)

    for nlist, group in sorted(by_nlist.items()):
        best = max(group, key=lambda r: r['qps'])
        print(
            f"  nlist={nlist}: 组合数={len(group)}, "
            f"最高 QPS={best['qps']:.2f} @ "
            f"(nprobe={best['nprobe']}, batch={best['batch']})"
        )

    best_overall = max(results, key=lambda r: r['qps'])
    print(
        f"\n  全局最高 QPS={best_overall['qps']:.2f} @ "
        f"(nlist={best_overall['nlist']}, nprobe={best_overall['nprobe']}, "
        f"batch={best_overall['batch']})"
    )


def main():
    args = parse_args()

    print("\nNPU NpuIndexIVFPQ 搜索 QPS 性能测试 (参数网格)\n")
    print(
        f"参数: dim={args.d}, nb={args.nb}, nq={args.nq}, "
        f"nlist={args.nlist}, M={args.M}, nbits={args.nbits}, opq={args.opq}, by_residual={args.by_residual}, "
        f"nprobe={args.nprobe}, batch={args.batch}, k={args.k}, "
        f"metric={args.metric}, niter={args.niter}, "
        f"train_seed={args.train_seed}, nredo={args.nredo}, "
        f"warmup={args.warmup}, repeat={args.repeat}"
    )
    print(f"缓存: cache_dir={args.cache_dir}, cache_mode={args.cache_mode}")
    print(f"NPU 分布式: device_list={args.device_list}, training_devices={args.training_devices}")

    run_grid_test(args)

    print("\n测试完成\n")


if __name__ == "__main__":
    main()
