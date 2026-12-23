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
"""IVFRaBitQ CPU vs NPU latency / QPS for a few representative sizes.

NPU inverted-list add/search use CPU coarse centroids via copyFrom so ID match
compares the same IVF partition. Independent NPU K-means is timed separately
and is not used for the ID-match check.
"""

import argparse
import os
import time

import numpy as np
import faiss


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument(
        "--scale",
        choices=("small", "large", "all"),
        default="small",
        help="small=unit sizes; large=100k–2M vectors at d=128",
    )
    p.add_argument(
        "--devices",
        type=str,
        default="0",
        help="Comma-separated logical NPU ids, e.g. 0 or 2,3",
    )
    p.add_argument(
        "--replicate",
        action="store_true",
        help="Full replica per device (default: shard lists across devices)",
    )
    return p.parse_args()


def parse_devices(spec):
    devices = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        devices.append(int(part))
    if not devices:
        raise SystemExit("--devices must list at least one id")
    return devices


def id_match_ratio(i_ref, i_test):
    nq, k = i_ref.shape
    hits = 0
    for qi in range(nq):
        ref = set(int(x) for x in i_ref[qi] if x >= 0)
        hits += sum(1 for x in i_test[qi] if int(x) in ref)
    return hits / float(nq * k)


def timed_search(index, xq, k, warmup, repeat):
    for _ in range(warmup):
        index.search(xq, k)
    start = time.perf_counter()
    for _ in range(repeat):
        index.search(xq, k)
    return (time.perf_counter() - start) / repeat


def run_case(d, nb, nq, nlist, nprobe, k, seed, warmup, repeat, devices, replicate):
    host_bytes = nb * d * 4 + nb * (d // 8) + nb * 8
    print(
        f"rough host lower bound: {host_bytes / (1024**3):.3f} GiB (nb={nb} d={d}; excludes NPU workspace)",
        flush=True,
    )
    rng = np.random.RandomState(seed)
    xb = rng.rand(nb, d).astype("float32")
    xq = rng.rand(nq, d).astype("float32")
    ntrain = min(nb, max(64 * nlist, 100_000))
    xt = xb[:ntrain]
    avg_list = nb / float(nlist)

    print(
        f"\n--- d={d} nb={nb} nq={nq} nlist={nlist} nprobe={nprobe} k={k} ntrain={ntrain} avg_list={avg_list:.1f} ---",
        flush=True,
    )

    def make_npu_cfg():
        cfg = faiss.NpuIndexIVFRaBitQConfig()
        cfg.useRandomOrthogonalMatrix = False
        cfg.maintainHostVectors = False
        cfg.replicateData = bool(replicate)
        cfg.deviceList = faiss.Int32Vector()
        for dev in devices:
            cfg.deviceList.push_back(int(dev))
        return cfg

    quantizer = faiss.IndexFlatL2(d)
    cpu = faiss.IndexIVFRaBitQ(quantizer, d, nlist, faiss.METRIC_L2)
    cpu.nprobe = nprobe
    t0 = time.perf_counter()
    cpu.train(xt)
    cpu_train = time.perf_counter() - t0

    res = None
    npu = None
    npu_copy = None
    if faiss.get_num_npus() > 0:
        res = faiss.StandardNpuResources()
        t0 = time.perf_counter()
        npu = faiss.NpuIndexIVFRaBitQ(res, cpu, make_npu_cfg())
        npu.nprobe = nprobe
        npu_copy = time.perf_counter() - t0

    t0 = time.perf_counter()
    cpu.add(xb)
    cpu_add = time.perf_counter() - t0
    cpu_build = cpu_train + cpu_add
    cpu_s = timed_search(cpu, xq, k, warmup, repeat)
    cpu_qps = nq / cpu_s if cpu_s > 0 else float("inf")
    print(
        f"CPU train: {cpu_train * 1000:.2f} ms  add: {cpu_add * 1000:.2f} ms  "
        f"build: {cpu_build * 1000:.2f} ms  search: {cpu_s * 1000:.3f} ms  "
        f"QPS: {cpu_qps:.1f}"
    )

    if npu is None:
        print("No NPU device; skip NPU timing")
        return {"cpu_ms": cpu_s * 1000, "npu_ms": None}

    t0 = time.perf_counter()
    npu.add(xb)
    npu_add = time.perf_counter() - t0
    npu_s = timed_search(npu, xq, k, warmup, repeat)
    npu_qps = nq / npu_s if npu_s > 0 else float("inf")
    print(
        f"NPU copyFrom: {npu_copy * 1000:.2f} ms  add: {npu_add * 1000:.2f} ms  "
        f"search: {npu_s * 1000:.3f} ms  QPS: {npu_qps:.1f}"
    )
    _, i_cpu = cpu.search(xq, k)
    _, i_npu = npu.search(xq, k)
    match = id_match_ratio(i_cpu, i_npu)
    speedup = cpu_s / npu_s if npu_s > 0 else float("inf")
    print(f"ID match: {match:.4f}  CPU/NPU search: {speedup:.2f}x")
    return {
        "cpu_ms": cpu_s * 1000,
        "npu_ms": npu_s * 1000,
        "cpu_qps": cpu_qps,
        "npu_qps": npu_qps,
        "id_match": match,
        "speedup": speedup,
    }


def small_cases():
    return [
        (128, 2048, 16, 32, 8, 10),
        (128, 2048, 16, 32, 8, 100),
        (128, 4096, 32, 64, 8, 10),
    ]


def large_cases():
    # NpuIndexIVFRaBitQ only supports d==128.
    return [
        (128, 200_000, 256, 256, 16, 10),
        (128, 1_000_000, 512, 1024, 32, 10),
        (128, 2_000_000, 512, 2048, 32, 10),
    ]


def main():
    args = parse_args()
    devices = parse_devices(args.devices)
    cases = []
    if args.scale in ("small", "all"):
        cases.extend(small_cases())
    if args.scale in ("large", "all"):
        cases.extend(large_cases())
    mode = "replicate" if args.replicate else "shard"
    print(
        f"scale={args.scale} warmup={args.warmup} repeat={args.repeat} "
        f"npus={faiss.get_num_npus()} devices={devices} mode={mode} "
        f"profile={os.environ.get('FAISS_NPU_RABITQ_PROFILE', '0')}",
        flush=True,
    )
    for d, nb, nq, nlist, nprobe, k in cases:
        run_case(
            d,
            nb,
            nq,
            nlist,
            nprobe,
            k,
            args.seed,
            args.warmup,
            args.repeat,
            devices,
            args.replicate,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
