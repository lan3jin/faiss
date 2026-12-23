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

"""SIFT1M IVFRaBitQ benchmark: CPU NotQ vs NPU 1-card / 2-card shard / replicate.

CPU and NPU share the same CPU-trained IVF centroids (NPU is constructed from
the trained CPU index) so partitions match. Search reports QPS, ID match vs
CPU, and R@1 / R@10 vs SIFT ground truth.

  python3 faiss/npu/test/scripts/bench_ivfrabitq_sift1m.py
  python3 faiss/npu/test/scripts/bench_ivfrabitq_sift1m.py --devices-one 0 --devices-two 0,1
"""

from __future__ import annotations

import argparse
import os
import shutil
import tarfile
import time
import urllib.request

# Limit BLAS/OpenMP before numpy/faiss: CPU NotQ + NPU host sgemm otherwise
# spawn more OpenBLAS regions than the prebuilt lib allows (segfault).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import numpy as np
import faiss

import bench_ivfrabitq_common as bench

SIFT_FILES = (
    "sift_learn.fvecs",
    "sift_base.fvecs",
    "sift_query.fvecs",
    "sift_groundtruth.ivecs",
)
SIFT_TARBALL_URL = "ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz"
SIFT_HDF5_URL = "https://ann-benchmarks.com/sift-128-euclidean.hdf5"


def parse_args():
    p = argparse.ArgumentParser(description="SIFT1M IVFRaBitQ CPU/NPU benchmark")
    p.add_argument(
        "--data-dir",
        type=str,
        default="",
        help="Directory with sift_*.fvecs / ivecs (default: sift1M or data/sift1M)",
    )
    p.add_argument("--nlist", type=int, default=1024)
    p.add_argument(
        "--nprobe",
        type=str,
        default="16,32,64",
        help="Comma-separated nprobe values (index built once)",
    )
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--nq", type=int, default=0, help="0 = all SIFT queries (10k)")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--devices-one", type=str, default="0")
    p.add_argument("--devices-two", type=str, default="0,1")
    p.add_argument(
        "--skip-download",
        action="store_true",
        help="Fail if data is missing instead of downloading",
    )
    p.add_argument(
        "--dataset-path",
        type=str,
        default="",
        help="Existing SIFT directory; skip download",
    )
    bench.add_profile_argument(p)
    return p.parse_args()


def parse_nprobes(spec):
    vals = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        vals.append(int(part))
    if not vals:
        raise SystemExit("--nprobe must list at least one value")
    return vals


def ivecs_read(fname):
    a = np.fromfile(fname, dtype="int32")
    d = a[0]
    return a.reshape(-1, d + 1)[:, 1:].copy()


def fvecs_read(fname):
    return ivecs_read(fname).view("float32")


def fvecs_write(fname, x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    n, d = x.shape
    out = np.empty((n, d + 1), dtype=np.int32)
    out[:, 0] = d
    out[:, 1:] = x.view(np.int32)
    out.tofile(fname)


def ivecs_write(fname, x):
    x = np.ascontiguousarray(x, dtype=np.int32)
    n, d = x.shape
    out = np.empty((n, d + 1), dtype=np.int32)
    out[:, 0] = d
    out[:, 1:] = x
    out.tofile(fname)


def sift_complete(path):
    return all(os.path.isfile(os.path.join(path, name)) for name in SIFT_FILES)


def resolve_data_dir(explicit):
    candidates = []
    if explicit:
        candidates.append(explicit)
    else:
        candidates.extend(["sift1M", "data/sift1M", "sift", "data/sift"])
    for path in candidates:
        if sift_complete(path):
            return os.path.abspath(path)
    return os.path.abspath(explicit or "sift1M")


def _reject_unsafe_tar_member(name):
    normalized = name.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        raise RuntimeError(f"refusing absolute path in tarball: {name}")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise RuntimeError(f"refusing path that escapes the dataset dir: {name}")


def _extract_sift_tarball(archive, dest):
    os.makedirs(dest, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            _reject_unsafe_tar_member(member.name)
        tar.extractall(path=dest, members=members)
    # tarball usually unpacks to dest/sift/*.fvecs
    nested = os.path.join(dest, "sift")
    search_roots = [dest, nested]
    found = {}
    for root, _dirs, files in os.walk(dest):
        for name in files:
            if name in SIFT_FILES:
                found[name] = os.path.join(root, name)
        if len(found) == len(SIFT_FILES):
            break
        if root not in search_roots and len(found) == len(SIFT_FILES):
            break
    if len(found) != len(SIFT_FILES):
        raise RuntimeError(f"sift tarball did not contain expected files; found {sorted(found)}")
    for name, src in found.items():
        dst = os.path.join(dest, name)
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copy2(src, dst)


def _download(url, dest, timeout=60):
    print(f"downloading {url} -> {dest}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "faiss-npu-bench"})
    with urllib.request.urlopen(req, timeout=timeout) as src, open(dest, "wb") as dst:
        shutil.copyfileobj(src, dst)


def _hdf5_to_fvecs(hdf5_path, dest):
    try:
        import h5py
    except ImportError as exc:
        raise SystemExit("h5py is required to convert ann-benchmarks SIFT hdf5") from exc
    print(f"converting {hdf5_path} to fvecs under {dest}", flush=True)
    with h5py.File(hdf5_path, "r") as f:
        xb = np.asarray(f["train"], dtype=np.float32)
        xq = np.asarray(f["test"], dtype=np.float32)
        gt = np.asarray(f["neighbors"], dtype=np.int32)
    xt = xb[: min(100_000, xb.shape[0])]
    fvecs_write(os.path.join(dest, "sift_base.fvecs"), xb)
    fvecs_write(os.path.join(dest, "sift_learn.fvecs"), xt)
    fvecs_write(os.path.join(dest, "sift_query.fvecs"), xq)
    ivecs_write(os.path.join(dest, "sift_groundtruth.ivecs"), gt)
    print(
        f"wrote Texmex-layout SIFT from hdf5: base={xb.shape} learn={xt.shape} query={xq.shape} gt={gt.shape}",
        flush=True,
    )


def ensure_sift1m(data_dir, skip_download):
    if sift_complete(data_dir):
        return data_dir
    if skip_download:
        raise SystemExit(f"SIFT1M files missing under {data_dir}; download ANN_SIFT1M or omit --skip-download")
    os.makedirs(data_dir, exist_ok=True)
    errors = []
    archive = os.path.join(data_dir, "sift.tar.gz")
    try:
        _download(SIFT_TARBALL_URL, archive, timeout=20)
        _extract_sift_tarball(archive, data_dir)
    except Exception as exc:
        errors.append(f"{SIFT_TARBALL_URL}: {exc}")
        print(f"Texmex tarball failed ({exc}); trying ann-benchmarks hdf5", flush=True)
        hdf5_path = os.path.join(data_dir, "sift-128-euclidean.hdf5")
        try:
            _download(SIFT_HDF5_URL, hdf5_path, timeout=600)
            _hdf5_to_fvecs(hdf5_path, data_dir)
        except Exception as hdf_exc:
            errors.append(f"{SIFT_HDF5_URL}: {hdf_exc}")
    if not sift_complete(data_dir):
        raise SystemExit(
            "failed to obtain SIFT1M:\n  "
            + "\n  ".join(errors)
            + "\nPlace sift_learn.fvecs / sift_base.fvecs / sift_query.fvecs / "
            "sift_groundtruth.ivecs under --data-dir"
        )
    print(f"SIFT1M ready at {data_dir}", flush=True)
    return data_dir


def load_sift1m(data_dir, nq):
    xt = fvecs_read(os.path.join(data_dir, "sift_learn.fvecs"))
    xb = fvecs_read(os.path.join(data_dir, "sift_base.fvecs"))
    xq = fvecs_read(os.path.join(data_dir, "sift_query.fvecs"))
    gt = ivecs_read(os.path.join(data_dir, "sift_groundtruth.ivecs"))
    if nq > 0:
        xq = xq[:nq]
        gt = gt[:nq]
    return xt, xb, xq, gt


def id_match_ratio(i_ref, i_test):
    nq, k = i_ref.shape
    hits = 0
    for qi in range(nq):
        ref = set(int(x) for x in i_ref[qi] if x >= 0)
        hits += sum(1 for x in i_test[qi] if int(x) in ref)
    return hits / float(nq * k)


def recall_at_1nn(i_pred, gt, r):
    """1-recall@r: fraction of queries whose true NN is in the first r hits."""
    nq = i_pred.shape[0]
    return float((i_pred[:, :r] == gt[:, :1]).sum()) / float(nq)


def recall_at_k(i_pred, gt, k):
    """Recall@k: |pred[:k] ∩ gt[:k]| / k, averaged over queries."""
    nq = i_pred.shape[0]
    k = min(k, i_pred.shape[1], gt.shape[1])
    hits = 0
    for qi in range(nq):
        pred = set(int(x) for x in i_pred[qi, :k] if x >= 0)
        truth = set(int(x) for x in gt[qi, :k] if x >= 0)
        hits += len(pred & truth)
    return hits / float(nq * k)


def check_devices(devices, n_npus):
    for dev in devices:
        if dev < 0 or dev >= n_npus:
            raise SystemExit(f"device {dev} is out of range; get_num_npus()={n_npus}")


def train_cpu(d, nlist, xt):
    quantizer = faiss.IndexFlatL2(d)
    cpu = faiss.IndexIVFRaBitQ(quantizer, d, nlist, faiss.METRIC_L2)
    t0 = time.perf_counter()
    cpu.train(xt)
    return cpu, time.perf_counter() - t0


def build_npu(res, cpu, xb, devices, replicate):
    cfg = bench.make_rabitq_cfg(devices, replicate, use_npu_train=False)
    t0 = time.perf_counter()
    npu = faiss.NpuIndexIVFRaBitQ(res, cpu, cfg)
    copy_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    npu.add(xb)
    add_s = time.perf_counter() - t0
    return npu, copy_s, add_s


def eval_index(name, index, xq, k, gt, warmup, repeat, i_cpu=None):
    search_s = bench.timed_search(index, xq, k, warmup, repeat)
    qps = xq.shape[0] / search_s if search_s > 0 else float("inf")
    _, i_pred = index.search(xq, k)
    r1 = recall_at_1nn(i_pred, gt, 1)
    r10_1nn = recall_at_1nn(i_pred, gt, min(10, k))
    rec10 = recall_at_k(i_pred, gt, min(10, k))
    match = None if i_cpu is None else id_match_ratio(i_cpu, i_pred)
    print(
        f"{name} search: {search_s * 1000:.3f} ms  QPS: {qps:.1f}  "
        f"1-R@1={r1:.4f}  1-R@10={r10_1nn:.4f}  Recall@10={rec10:.4f}"
        + ("" if match is None else f"  id_match={match:.4f}"),
        flush=True,
    )
    return {
        "name": name,
        "ms": search_s * 1000,
        "qps": qps,
        "r1": r1,
        "r10": r10_1nn,
        "recall10": rec10,
        "id_match": match,
        "I": i_pred,
    }


def main():
    args = parse_args()
    bench.enable_profile(args.profile)
    nprobes = parse_nprobes(args.nprobe)
    devices_one = bench.parse_devices(args.devices_one)
    devices_two = bench.parse_devices(args.devices_two)
    if len(devices_two) < 2:
        raise SystemExit("--devices-two must list at least two ids")

    dataset_path = args.dataset_path or args.data_dir
    data_dir = resolve_data_dir(dataset_path)
    data_dir = ensure_sift1m(data_dir, args.skip_download or bool(args.dataset_path))
    xt, xb, xq, gt = load_sift1m(data_dir, args.nq)
    d = xb.shape[1]
    bench.print_matrix_bytes(xb.shape[0], d)
    if d != 128:
        raise SystemExit(f"d={d} but NpuIndexIVFRaBitQ only supports d==128")
    n_npus = faiss.get_num_npus()
    print(
        f"data={data_dir} xt={xt.shape} xb={xb.shape} xq={xq.shape} "
        f"nlist={args.nlist} k={args.k} nprobe={nprobes} "
        f"warmup={args.warmup} repeat={args.repeat} "
        f"npus={n_npus} one={devices_one} two={devices_two} "
        f"profile={os.environ.get('FAISS_NPU_RABITQ_PROFILE', '0')}",
        flush=True,
    )

    cpu, cpu_train = train_cpu(d, args.nlist, xt)
    print(f"CPU train: {cpu_train:.3f} s", flush=True)

    npu_one = npu_shard = npu_repl = None
    if n_npus <= 0:
        print("No NPU device; CPU-only", flush=True)
    else:
        check_devices(devices_one, n_npus)
        check_devices(devices_two, n_npus)
        res = faiss.StandardNpuResources()
        # Construct from trained CPU before add so inverted lists are not copied twice.
        npu_one, c1, a1 = build_npu(res, cpu, xb, devices_one, False)
        print(
            f"NPU 1-card copyFrom: {c1:.3f} s  add: {a1:.3f} s  ntotal={npu_one.ntotal} devices={devices_one}",
            flush=True,
        )
        npu_shard, c2, a2 = build_npu(res, cpu, xb, devices_two, False)
        print(
            f"NPU 2-card shard copyFrom: {c2:.3f} s  add: {a2:.3f} s  ntotal={npu_shard.ntotal} devices={devices_two}",
            flush=True,
        )
        npu_repl, c3, a3 = build_npu(res, cpu, xb, devices_two, True)
        print(
            f"NPU 2-card replicate copyFrom: {c3:.3f} s  add: {a3:.3f} s  "
            f"ntotal={npu_repl.ntotal} devices={devices_two}",
            flush=True,
        )

    t0 = time.perf_counter()
    cpu.add(xb)
    cpu_add = time.perf_counter() - t0
    print(f"CPU add: {cpu_add:.3f} s  ntotal={cpu.ntotal}", flush=True)

    rows = []
    for nprobe in nprobes:
        print(f"\n=== nprobe={nprobe} k={args.k} nq={xq.shape[0]} ===", flush=True)
        cpu.nprobe = nprobe
        cpu_row = eval_index("CPU", cpu, xq, args.k, gt, args.warmup, args.repeat)
        rows.append((nprobe, cpu_row))
        i_cpu = cpu_row["I"]
        if npu_one is not None:
            npu_one.nprobe = nprobe
            rows.append(
                (
                    nprobe,
                    eval_index(
                        "NPU-1",
                        npu_one,
                        xq,
                        args.k,
                        gt,
                        args.warmup,
                        args.repeat,
                        i_cpu,
                    ),
                )
            )
            npu_shard.nprobe = nprobe
            rows.append(
                (
                    nprobe,
                    eval_index(
                        "NPU-2-shard",
                        npu_shard,
                        xq,
                        args.k,
                        gt,
                        args.warmup,
                        args.repeat,
                        i_cpu,
                    ),
                )
            )
            npu_repl.nprobe = nprobe
            rows.append(
                (
                    nprobe,
                    eval_index(
                        "NPU-2-repl",
                        npu_repl,
                        xq,
                        args.k,
                        gt,
                        args.warmup,
                        args.repeat,
                        i_cpu,
                    ),
                )
            )

    print("\n=== summary ===", flush=True)
    print(
        f"{'nprobe':>6}  {'name':<14}  {'ms':>10}  {'QPS':>10}  "
        f"{'1-R@1':>8}  {'1-R@10':>8}  {'R@10':>8}  {'id_match':>8}  {'vsCPU':>7}",
        flush=True,
    )
    cpu_ms_by_nprobe = {}
    for nprobe, row in rows:
        if row["name"] == "CPU":
            cpu_ms_by_nprobe[nprobe] = row["ms"]
        vs = ""
        if row["name"] != "CPU" and nprobe in cpu_ms_by_nprobe and row["ms"] > 0:
            vs = f"{cpu_ms_by_nprobe[nprobe] / row['ms']:.2f}x"
        match = "—" if row["id_match"] is None else f"{row['id_match']:.4f}"
        print(
            f"{nprobe:6d}  {row['name']:<14}  {row['ms']:10.3f}  {row['qps']:10.1f}  "
            f"{row['r1']:8.4f}  {row['r10']:8.4f}  {row['recall10']:8.4f}  "
            f"{match:>8}  {vs:>7}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    bench.run_main(main)
