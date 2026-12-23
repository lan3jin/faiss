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

# pylint: disable=duplicate-code
"""NPU-only IVFRaBitQ search QPS for a large-index shard setup.

Default scenario: 300k vectors, d=128, batch=512, topk=30, devices 2,5,7.
Does not run CPU NotQ (too slow at this size).

NpuIndexIVFRaBitQ only supports d==128.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import faiss

import bench_ivfrabitq_common as bench


def parse_args():
    p = argparse.ArgumentParser(description="NPU IVFRaBitQ search QPS (no CPU baseline)")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--nb", type=int, default=300_000)
    p.add_argument(
        "--d",
        type=int,
        default=128,
        help="vector dimension; only d == 128 is supported",
    )
    p.add_argument("--nq", type=int, default=512)
    p.add_argument("--k", type=int, default=30)
    p.add_argument("--nlist", type=int, default=512)
    p.add_argument("--nprobe", type=int, default=128)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument(
        "--devices",
        type=str,
        default="2,5,7",
        help="Comma-separated logical NPU ids",
    )
    p.add_argument(
        "--replicate",
        action="store_true",
        help="Full replica per device (default: shard lists)",
    )
    p.add_argument(
        "--add-chunk",
        type=int,
        default=16384,
        help="Rows generated and added per chunk",
    )
    bench.add_profile_argument(p)
    return p.parse_args()


def main():
    args = parse_args()
    bench.enable_profile(args.profile)
    if args.d != 128:
        raise SystemExit(f"d={args.d} but NpuIndexIVFRaBitQ only supports d==128")
    if args.nb <= 0 or args.nq <= 0 or args.k <= 0:
        raise SystemExit("--nb, --nq and --k must be positive")
    if args.add_chunk <= 0:
        raise SystemExit("--add-chunk must be positive")

    devices = bench.parse_devices(args.devices, empty_message="--devices must list at least one id")
    replicas = len(devices) if args.replicate else 1
    bench.print_matrix_bytes(args.nb, args.d, replicas=replicas)
    n_npus = faiss.get_num_npus()
    if n_npus <= 0:
        raise SystemExit("No NPU device; cannot run NPU search QPS")
    for dev in devices:
        if dev < 0 or dev >= n_npus:
            raise SystemExit(f"device {dev} is out of range; get_num_npus()={n_npus}")

    ntrain = min(args.nb, max(64 * args.nlist, 100_000))
    mode = "replicate" if args.replicate else "shard"
    print(
        f"nb={args.nb} d={args.d} nq={args.nq} k={args.k} "
        f"nlist={args.nlist} nprobe={args.nprobe} ntrain={ntrain} "
        f"devices={devices} mode={mode} warmup={args.warmup} "
        f"repeat={args.repeat} add_chunk={args.add_chunk} "
        f"npus={n_npus} profile={os.environ.get('FAISS_NPU_RABITQ_PROFILE', '0')}",
        flush=True,
    )

    rng = np.random.RandomState(args.seed)
    xq = rng.rand(args.nq, args.d).astype("float32")
    xt = rng.rand(ntrain, args.d).astype("float32")

    res = faiss.StandardNpuResources()
    cfg = bench.make_rabitq_cfg(devices, args.replicate, use_npu_train=True)
    index = faiss.NpuIndexIVFRaBitQ(res, args.d, args.nlist, faiss.METRIC_L2, cfg)
    index.nprobe = args.nprobe

    t0 = time.perf_counter()
    index.train(xt)
    train_s = time.perf_counter() - t0
    del xt
    print(f"train: {train_s:.3f} s", flush=True)

    added = 0
    t0 = time.perf_counter()
    while added < args.nb:
        n = min(args.add_chunk, args.nb - added)
        chunk = rng.rand(n, args.d).astype("float32")
        index.add(chunk)
        added += n
        if added == args.nb or added % (args.add_chunk * 4) == 0:
            print(f"add progress: {added}/{args.nb}", flush=True)
    add_s = time.perf_counter() - t0
    print(
        f"add: {add_s:.3f} s  ntotal={index.ntotal}",
        flush=True,
    )
    if int(index.ntotal) != args.nb:
        raise SystemExit(f"ntotal={index.ntotal} != nb={args.nb}")

    # FaissDistIvfRabitqFp32L2 keeps the full query LUT in UB.
    lut_kib = (args.d // 8) * 256 * 4 / 1024.0
    if lut_kib > 180:
        print(
            f"WARNING: query LUT is {lut_kib:.0f} KiB (d={args.d}); "
            "the distance kernel may abort with ACL 507035 if this "
            "exceeds NPU UB.",
            flush=True,
        )

    search_s = bench.timed_search(index, xq, args.k, args.warmup, args.repeat)
    qps = args.nq / search_s if search_s > 0 else float("inf")
    print(
        f"search: {search_s * 1000:.3f} ms  QPS: {qps:.1f}  (nq={args.nq} / {search_s:.6f} s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    bench.run_main(main)
