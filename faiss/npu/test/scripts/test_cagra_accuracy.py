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

"""Measure CAGRA query recall and full-query QPS on Ascend 950.

Run from the repository root with a matching NPU Faiss wheel and operator package:
  python3 -u faiss/npu/test/scripts/test_cagra_accuracy.py --sift-dir /data/sift --device 0

SIFT1M defaults: N=1000000, D=128, Q=100, M=128, G=64, TopK=32,
20 build iterations, 3 warmups and 20 measured searches. Vectors are not normalized.
The log includes parameters, data/GT preparation, build iterations and search
progress, followed by Recall@TopK and QPS. The exit status checks result validity,
recall strictly above --min-recall and QPS strictly above --min-qps.
The QPS threshold defaults to 35000 for SIFT and 0 for synthetic functional checks.
Query timing includes quantization, transfers, NPU execution and synchronization;
CPU ground truth, index construction and result validation are outside the timer.
Use --synthetic for small functional checks without SIFT files.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

SUPPORTED_DIMS = (64, 128, 256, 512, 1024, 1536, 3072)


def positive_int(value):
    """Parse a positive integer command-line argument."""
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value}")
    return result


def parse_args():
    """Parse the dataset, index and timing configuration."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    dataset = parser.add_mutually_exclusive_group(required=True)
    dataset.add_argument("--sift-dir", type=Path, help="directory with sift_base.fvecs and sift_query.fvecs")
    dataset.add_argument("--synthetic", action="store_true", help="generate clustered FP32 data for functional checks")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--nb", type=positive_int, help="base count; default 1000000 for SIFT1M, 10000 for synthetic data"
    )
    parser.add_argument("--dim", type=int, choices=SUPPORTED_DIMS, default=128)
    parser.add_argument("--nq", type=positive_int, default=100)
    parser.add_argument(
        "--topk",
        type=positive_int,
        default=32,
        help="results in [1, min(1024, nb)]; common test sizes: 32/64/128/256/512/1024",
    )
    parser.add_argument("--intermediate-degree", type=int, choices=(64, 128), default=128)
    parser.add_argument("--graph-degree", type=int, choices=(64, 128), default=64)
    parser.add_argument("--iterations", type=positive_int, default=20)
    parser.add_argument("--termination-threshold", type=float, default=0.0001)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=positive_int, default=20)
    parser.add_argument(
        "--min-recall", type=float, default=0.90, help="Recall@TopK must be strictly greater than this value"
    )
    parser.add_argument(
        "--min-qps",
        type=float,
        help="QPS must be strictly greater than this value; default 35000 for SIFT, 0 for synthetic",
    )
    parser.add_argument("--cpu-threads", type=positive_int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.nb is None:
        args.nb = 1000000 if args.sift_dir is not None else 10000
    if args.min_qps is None:
        args.min_qps = 35000.0 if args.sift_dir is not None else 0.0
    if args.device < 0 or args.seed < 0 or args.warmup < 0:
        parser.error("device, seed and warmup must be nonnegative")
    if not args.graph_degree <= args.intermediate_degree < args.nb <= np.iinfo(np.int32).max:
        parser.error("requires graph-degree <= intermediate-degree < nb <= INT32_MAX")
    if args.topk > min(1024, args.nb):
        parser.error("--topk must not exceed min(1024, --nb)")
    if args.iterations > np.iinfo(np.uint32).max:
        parser.error("--iterations must fit in uint32")
    if not math.isfinite(args.termination_threshold) or not 0 <= args.termination_threshold <= 1:
        parser.error("--termination-threshold must be finite and in [0, 1]")
    if not 0 <= args.min_recall <= 1:
        parser.error("--min-recall must be in [0, 1]")
    if not math.isfinite(args.min_qps) or args.min_qps < 0:
        parser.error("--min-qps must be finite and nonnegative")
    return args


def read_fvecs(path, limit):
    """Read dimension-prefixed FP32 records without changing vector values."""
    raw = np.memmap(path, dtype="<i4", mode="r")
    if raw.size == 0 or raw[0] <= 0:
        raise ValueError(f"empty or invalid vector file: {path}")
    width = int(raw[0]) + 1
    if raw.size % width != 0 or limit > raw.size // width:
        raise ValueError(f"incomplete vector file or too few records: {path}")
    records = raw.reshape(-1, width)[:limit]
    if np.any(records[:, 0] != width - 1):
        raise ValueError(f"inconsistent vector dimensions: {path}")
    return np.ascontiguousarray(records[:, 1:].view("<f4")), raw.size // width


def prepare_data(args):
    """Load the requested SIFT prefix or generate normalized clustered data."""
    if args.sift_dir is not None:
        xb, _ = read_fvecs(args.sift_dir / "sift_base.fvecs", args.nb)
        xq, _ = read_fvecs(args.sift_dir / "sift_query.fvecs", args.nq)
        if xb.shape[1] != args.dim or xq.shape[1] != args.dim:
            raise ValueError(f"vector dimension differs from --dim={args.dim}")
        return xb, xq
    base_rng = np.random.default_rng(args.seed)
    query_rng = np.random.default_rng(args.seed + 1)
    clusters = min(64, args.nb)
    centers = base_rng.standard_normal((clusters, args.dim), dtype=np.float32)
    xb = centers[np.arange(args.nb) % clusters] + 0.15 * base_rng.standard_normal((args.nb, args.dim), dtype=np.float32)
    xq = centers[np.arange(args.nq) % clusters] + 0.15 * query_rng.standard_normal(
        (args.nq, args.dim), dtype=np.float32
    )
    xb /= np.maximum(np.linalg.norm(xb, axis=1, keepdims=True), 1.0e-20)
    xq /= np.maximum(np.linalg.norm(xq, axis=1, keepdims=True), 1.0e-20)
    return np.ascontiguousarray(xb), np.ascontiguousarray(xq)


def recall_at_k(reference, actual, k):
    """Return mean set-intersection recall at K."""
    hits = sum(len(set(ref[:k]).intersection(row[:k])) for ref, row in zip(reference, actual))
    return hits / float(reference.shape[0] * k)


def search_outputs_valid(distances, labels, nb):
    """Check every measured result outside its timed search interval."""
    return bool(
        np.all((labels >= 0) & (labels < nb))
        and not np.any(np.diff(np.sort(labels, axis=1), axis=1) == 0)
        and np.isfinite(distances).all()
        and not np.any(np.diff(distances, axis=1) < 0)
    )


def main():
    """Build the index, check query recall and report full-query throughput."""
    args = parse_args()
    import faiss

    if not hasattr(faiss, "NpuIndexCagra"):
        raise RuntimeError("Install a matching NPU-enabled Faiss Python package")
    if args.cpu_threads is not None:
        faiss.omp_set_num_threads(args.cpu_threads)
    config = faiss.NpuIndexCagraConfig()
    if hasattr(config, "search_candidates"):
        raise RuntimeError("Installed Faiss exposes an old experimental candidate setting; install a matching package")
    if faiss.get_num_npus() <= args.device:
        raise RuntimeError(f"Requested NPU device {args.device} is not available")
    config.device = args.device
    config.intermediate_graph_degree = args.intermediate_degree
    config.graph_degree = args.graph_degree
    config.nn_descent_niter = args.iterations
    config.termination_threshold = args.termination_threshold
    config.guarantee_connectivity = True
    config.verbose = True

    dataset = "SIFT1M" if args.sift_dir is not None else "synthetic"
    print(
        f"CAGRA {dataset} N={args.nb} D={args.dim} Q={args.nq} "
        f"M={args.intermediate_degree} G={args.graph_degree} TopK={args.topk} device={args.device}",
        flush=True,
    )
    print(
        f"Build configuration: max_iterations={args.iterations} "
        f"termination_threshold={args.termination_threshold} guarantee_connectivity=true",
        flush=True,
    )
    print(
        f"Search configuration: internal_candidates={1 << (max(args.topk, 64) - 1).bit_length()} "
        f"distance=RaBitQ warmup={args.warmup} repeat={args.repeat}",
        flush=True,
    )
    print(
        f"Test configuration: min_recall={args.min_recall} min_qps={args.min_qps} "
        f"omp_threads={faiss.omp_get_max_threads()} seed={args.seed}",
        flush=True,
    )
    print("Preparing data...", flush=True)
    xb, xq = prepare_data(args)
    if not np.isfinite(xb).all() or not np.isfinite(xq).all():
        raise ValueError("CAGRA requires finite FP32 input vectors")
    print("Data ready. Computing CPU exact ground truth...", flush=True)
    cpu_index = faiss.IndexFlatL2(args.dim)
    cpu_index.add(xb)
    _, reference_ids = cpu_index.search(xq, args.topk)
    del cpu_index
    print("Ground truth ready.", flush=True)

    resources = faiss.StandardNpuResources()
    index = faiss.NpuIndexCagra(resources, args.dim, faiss.METRIC_L2, config)
    print("Building NPU index...", flush=True)
    build_start = time.perf_counter()
    index.add(xb)
    add_total_ms = (time.perf_counter() - build_start) * 1000.0
    if index.ntotal != args.nb or not index.is_trained:
        raise RuntimeError("Unexpected index state after add")
    print(f"Index ready: add_total_ms={add_total_ms:.4f}", flush=True)
    distances = np.empty((args.nq, args.topk), dtype=np.float32)
    result_ids = np.empty((args.nq, args.topk), dtype=np.int64)
    print(f"Warming up NPU search: runs={args.warmup}", flush=True)
    for _ in range(args.warmup):
        index.search(xq, args.topk, D=distances, I=result_ids)
    print(f"Measuring NPU search: runs={args.repeat}", flush=True)
    elapsed = []
    for iteration in range(args.repeat):
        start = time.perf_counter()
        index.search(xq, args.topk, D=distances, I=result_ids)
        elapsed.append(time.perf_counter() - start)
        if not search_outputs_valid(distances, result_ids, args.nb):
            raise RuntimeError(f"Invalid NPU search output at measured iteration {iteration}")
    average_seconds = float(np.mean(elapsed))
    if not math.isfinite(average_seconds) or average_seconds <= 0:
        raise RuntimeError("Measured search duration must be finite and positive")
    print(f"Search complete: average_batch_ms={average_seconds * 1000.0:.4f}", flush=True)
    recall = recall_at_k(reference_ids, result_ids, args.topk)
    qps = args.nq / average_seconds
    print(f"Recall@{args.topk}: {recall:.6f}", flush=True)
    print(f"QPS: {qps:.2f}", flush=True)
    return 0 if recall > args.min_recall and qps > args.min_qps else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        sys.exit(1)
