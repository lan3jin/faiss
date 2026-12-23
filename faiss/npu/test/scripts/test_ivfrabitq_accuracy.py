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
"""IVFRaBitQ NPU migration suite vs CPU IndexIVFRaBitQ.

Covers RFC 26.2.0 acceptance: identity orthogonal matrix accuracy (ID match
and distance relative error), copyFrom/copyTo, cloner, selectors, remove/update,
refine, search_preassigned, constraints, and multi-device shard/replicate.

  python faiss/npu/test/scripts/test_ivfrabitq_accuracy.py
  python faiss/npu/test/scripts/test_ivfrabitq_accuracy.py --quick
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback

import numpy as np
import faiss


def parse_args():
    p = argparse.ArgumentParser(description="IVFRaBitQ NPU migration accuracy suite")
    p.add_argument("--quick", action="store_true", help="only the default train+add ID match case")
    p.add_argument(
        "--d",
        type=int,
        default=128,
        help="vector dimension; only d == 128 is supported",
    )
    p.add_argument("--nb", type=int, default=512)
    p.add_argument("--nq", type=int, default=8)
    p.add_argument("--nlist", type=int, default=16)
    p.add_argument("--nprobe", type=int, default=4)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--min-match-ratio", type=float, default=0.99)
    p.add_argument(
        "--device-list",
        type=int,
        nargs="+",
        default=[0, 1],
        help="NPU logical devices: single-card cases use the first id; "
        "multi-card shard/replicate/cloner use the full list (e.g. 0 1)",
    )
    p.add_argument("--replicate-data", action="store_true")
    p.add_argument("--need-refine", action="store_true")
    p.add_argument("--json-out", type=str, default="")
    return p.parse_args()


def section(title):
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


def make_cfg(device_list, replicate=False, refine=False, random_orth=False, seed=12345):
    cfg = faiss.NpuIndexIVFRaBitQConfig()
    cfg.deviceList = faiss.Int32Vector()
    for dev in device_list:
        cfg.deviceList.push_back(int(dev))
    cfg.replicateData = bool(replicate)
    cfg.useRandomOrthogonalMatrix = bool(random_orth)
    cfg.matrixSeed = int(seed)
    cfg.needRefine = bool(refine)
    cfg.maintainHostVectors = True
    cfg.refineAlpha = 2.0
    return cfg


def make_cpu(d, nlist, nprobe, xb):
    quantizer = faiss.IndexFlatL2(d)
    cpu = faiss.IndexIVFRaBitQ(quantizer, d, nlist, faiss.METRIC_L2)
    cpu.nprobe = nprobe
    cpu.train(xb)
    cpu.add(xb)
    return cpu


def make_npu(res, d, nlist, nprobe, xb, cfg, from_cpu=None):
    if from_cpu is not None:
        npu = faiss.NpuIndexIVFRaBitQ(res, from_cpu, cfg)
        npu.nprobe = nprobe
        return npu
    npu = faiss.NpuIndexIVFRaBitQ(res, d, nlist, faiss.METRIC_L2, cfg)
    npu.nprobe = nprobe
    npu.train(xb)
    npu.add(xb)
    return npu


def id_match_ratio(i_ref, i_test):
    nq, k = i_ref.shape
    matches = 0
    for qi in range(nq):
        ref_ids = [int(x) for x in i_ref[qi]]
        ref_set = {x for x in ref_ids if x >= 0}
        for ref_id, test_id in zip(ref_ids, (int(x) for x in i_test[qi])):
            if ref_id < 0 and test_id < 0:
                matches += 1
            elif test_id >= 0 and test_id in ref_set:
                matches += 1
    return matches / float(nq * k)


def distance_rel_errors(i_ref, d_ref, i_test, d_test):
    """Relative error on IDs that appear in both top-k sets."""
    rels = []
    nq, k = i_ref.shape
    for qi in range(nq):
        ref_map = {}
        for j in range(k):
            rid = int(i_ref[qi, j])
            if rid >= 0 and rid not in ref_map:
                ref_map[rid] = float(d_ref[qi, j])
        for j in range(k):
            tid = int(i_test[qi, j])
            if tid in ref_map:
                a = ref_map[tid]
                b = float(d_test[qi, j])
                denom = 0.5 * (abs(a) + abs(b))
                if denom < 1e-12:
                    rels.append(0.0)
                else:
                    rels.append(abs(a - b) / denom)
    if not rels:
        return None, None
    return float(np.mean(rels)), float(np.max(rels))


def list_ids(index, nlist):
    out = []
    for list_id in range(nlist):
        if hasattr(index, "getListIndices"):
            vec = index.getListIndices(list_id)
            out.append([int(vec[i]) for i in range(vec.size())] if hasattr(vec, "size") else list(vec))
        else:
            n = index.invlists.list_size(list_id)
            ids = faiss.rev_swig_ptr(index.invlists.get_ids(list_id), n).copy()
            index.invlists.release_ids(list_id, index.invlists.get_ids(list_id))
            out.append([int(x) for x in ids])
    return out


def cpu_list_ids(cpu, nlist):
    out = []
    for list_id in range(nlist):
        n = cpu.invlists.list_size(list_id)
        raw = cpu.invlists.get_ids(list_id)
        ids = faiss.rev_swig_ptr(raw, n).copy()
        cpu.invlists.release_ids(list_id, raw)
        out.append([int(x) for x in ids])
    return out


def swig_vector_to_list(vec):
    if vec is None:
        return []
    if hasattr(vec, "size") and callable(vec.size):
        n = int(vec.size())
        at = getattr(vec, "at", None)
        if callable(at):
            return [at(i) for i in range(n)]
        return [vec[i] for i in range(n)]
    return list(vec)


def npu_list_ids(npu, nlist):
    return [swig_vector_to_list(npu.getListIndices(list_id)) for list_id in range(nlist)]


def search_with_sel(index, xq, k, nprobe, sel):
    params = faiss.SearchParametersIVF()
    params.nprobe = nprobe
    params.sel = sel
    return index.search(xq, k, params=params)


def assert_true(cond, msg):
    if not cond:
        raise AssertionError(msg)


class SkipCase(Exception):
    """Raised when a case cannot run in the current environment."""


class Suite:
    def __init__(self):
        self.cases = []

    def run(self, name, fn):
        t0 = time.perf_counter()
        try:
            detail = fn() or ""
            elapsed = time.perf_counter() - t0
            rec = {
                "name": name,
                "ok": True,
                "skipped": False,
                "detail": str(detail),
                "seconds": elapsed,
                "error": "",
            }
            print(f"[PASS] {name}  ({elapsed:.3f}s)  {detail}")
        except SkipCase as exc:
            elapsed = time.perf_counter() - t0
            rec = {
                "name": name,
                "ok": True,
                "skipped": True,
                "detail": str(exc),
                "seconds": elapsed,
                "error": "",
            }
            print(f"[SKIP] {name}  ({elapsed:.3f}s)  {exc}")
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            rec = {
                "name": name,
                "ok": False,
                "skipped": False,
                "detail": "",
                "seconds": elapsed,
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(f"[FAIL] {name}  ({elapsed:.3f}s)")
            print(f"       {rec['error']}")
            traceback.print_exc()
        self.cases.append(rec)
        return rec["ok"]

    def summary(self):
        n_pass = sum(1 for c in self.cases if c["ok"] and not c["skipped"])
        n_skip = sum(1 for c in self.cases if c["skipped"])
        n_fail = sum(1 for c in self.cases if not c["ok"])
        return n_pass, n_skip, n_fail, len(self.cases)


def run_quick(args):
    if faiss.get_num_npus() <= 0:
        print("No NPU device; skip")
        return 0
    rng = np.random.RandomState(args.seed)
    xb = rng.rand(args.nb, args.d).astype("float32")
    xq = rng.rand(args.nq, args.d).astype("float32")
    cpu = make_cpu(args.d, args.nlist, args.nprobe, xb)
    res = faiss.StandardNpuResources()
    cfg = make_cfg(args.device_list, args.replicate_data, args.need_refine)
    npu = make_npu(res, args.d, args.nlist, args.nprobe, xb, cfg)
    d_cpu, i_cpu = cpu.search(xq, args.k)
    d_npu, i_npu = npu.search(xq, args.k)
    ratio = id_match_ratio(i_cpu, i_npu)
    mean_rel, max_rel = distance_rel_errors(i_cpu, d_cpu, i_npu, d_npu)
    print(f"ID match ratio: {ratio:.4f}")
    if mean_rel is not None:
        print(f"Distance relative error: mean={mean_rel:.6f} max={max_rel:.6f}")
    if ratio < args.min_match_ratio:
        print("FAIL: match ratio below threshold")
        return 1
    print("PASS")
    return 0


def run_suite(args):
    suite = Suite()
    if faiss.get_num_npus() <= 0:
        print("No NPU device; skip")
        return 0

    num_npus = faiss.get_num_npus()
    device_list = list(args.device_list)
    if not device_list:
        print("FAIL: --device-list must list at least one id")
        return 1
    single_devs = device_list[:1]
    multi_devs = device_list
    print(f"NPU devices: {num_npus} device_list={device_list} single={single_devs} multi={multi_devs}")
    rng = np.random.RandomState(args.seed)
    d, nb, nq, nlist, nprobe, k = (
        args.d,
        args.nb,
        args.nq,
        args.nlist,
        args.nprobe,
        args.k,
    )
    xb = rng.rand(nb, d).astype("float32")
    xq = rng.rand(nq, d).astype("float32")

    res = faiss.StandardNpuResources()
    cpu = make_cpu(d, nlist, nprobe, xb)
    d_cpu, i_cpu = cpu.search(xq, k)

    def case_independent_train():
        cfg = make_cfg(single_devs)
        npu = make_npu(res, d, nlist, nprobe, xb, cfg)
        d_npu, i_npu = npu.search(xq, k)
        ratio = id_match_ratio(i_cpu, i_npu)
        mean_rel, max_rel = distance_rel_errors(i_cpu, d_cpu, i_npu, d_npu)
        # Independent k-means can diverge; small-index floor is 80%.
        assert_true(ratio >= 0.80, f"independent train ID match {ratio:.4f} < 0.80")
        return f"id_match={ratio:.4f} mean_rel={mean_rel} max_rel={max_rel} ntotal={npu.ntotal}"

    def case_device_encode_train():
        """d==128 and long lists so faiss_encode_rabitq_precompute is used."""
        dim, nlist_i, nprobe_i, nb_i, nq_i, k_i = 128, 1, 1, 3000, 16, 10
        xb_i = rng.rand(nb_i, dim).astype("float32")
        xq_i = rng.rand(nq_i, dim).astype("float32")
        cpu_i = make_cpu(dim, nlist_i, nprobe_i, xb_i)
        cfg = make_cfg(single_devs)
        npu = make_npu(res, dim, nlist_i, nprobe_i, xb_i, cfg)
        d0, i0 = cpu_i.search(xq_i, k_i)
        d1, i1 = npu.search(xq_i, k_i)
        ratio = id_match_ratio(i0, i1)
        mean_rel, max_rel = distance_rel_errors(i0, d0, i1, d1)
        assert_true(ratio >= 0.80, f"device encode ID match {ratio:.4f} < 0.80")
        return f"id_match={ratio:.4f} mean_rel={mean_rel} max_rel={max_rel}"

    def case_npu_kmeans_train():
        """Exercise NPU coarse quantizer training with 64 centroids."""
        dim, nlist_i, nprobe_i, nb_i, nq_i, k_i = 128, 64, 8, 4096, 16, 10
        xb_i = rng.rand(nb_i, dim).astype("float32")
        xq_i = rng.rand(nq_i, dim).astype("float32")
        cpu_i = make_cpu(dim, nlist_i, nprobe_i, xb_i)
        cfg = make_cfg(single_devs)
        npu = make_npu(res, dim, nlist_i, nprobe_i, xb_i, cfg)
        d0, i0 = cpu_i.search(xq_i, k_i)
        d1, i1 = npu.search(xq_i, k_i)
        ratio = id_match_ratio(i0, i1)
        mean_rel, max_rel = distance_rel_errors(i0, d0, i1, d1)
        assert_true(npu.ntotal == nb_i, f"npu ntotal {npu.ntotal}")
        assert_true(ratio >= 0.80, f"npu kmeans ID match {ratio:.4f} < 0.80")
        return f"id_match={ratio:.4f} mean_rel={mean_rel} max_rel={max_rel}"

    def case_independent_train_ip():
        """IP uses device coarse (mm + aclnnTopk largest)."""
        dim, nlist_i, nprobe_i, nb_i, nq_i, k_i = 128, 16, 4, 512, 8, 10
        xb_i = rng.rand(nb_i, dim).astype("float32")
        xq_i = rng.rand(nq_i, dim).astype("float32")
        quantizer = faiss.IndexFlatIP(dim)
        cpu_i = faiss.IndexIVFRaBitQ(quantizer, dim, nlist_i, faiss.METRIC_INNER_PRODUCT)
        cpu_i.nprobe = nprobe_i
        cpu_i.train(xb_i)
        cpu_i.add(xb_i)
        cfg = make_cfg(single_devs)
        npu = faiss.NpuIndexIVFRaBitQ(res, dim, nlist_i, faiss.METRIC_INNER_PRODUCT, cfg)
        npu.nprobe = nprobe_i
        npu.train(xb_i)
        npu.add(xb_i)
        d0, i0 = cpu_i.search(xq_i, k_i)
        d1, i1 = npu.search(xq_i, k_i)
        ratio = id_match_ratio(i0, i1)
        assert_true(npu.ntotal == nb_i, f"IP npu ntotal {npu.ntotal}")
        assert_true(ratio >= 0.80, f"IP ID match {ratio:.4f} < 0.80")
        return f"id_match={ratio:.4f}"

    def case_reject_non128():
        cfg = make_cfg(single_devs)
        try:
            faiss.NpuIndexIVFRaBitQ(res, 32, nlist, faiss.METRIC_L2, cfg)
        except Exception as exc:
            return f"rejected d=32: {type(exc).__name__}"
        raise AssertionError("d=32 constructor should fail")

    def case_copy_from_accuracy(tag, dim, nlist_i, nprobe_i, k_i, xb_i, xq_i, min_ratio):
        cpu_i = make_cpu(dim, nlist_i, nprobe_i, xb_i)
        cfg = make_cfg(single_devs)
        npu = make_npu(res, dim, nlist_i, nprobe_i, xb_i, cfg, from_cpu=cpu_i)
        assert_true(npu.ntotal == cpu_i.ntotal, f"ntotal {npu.ntotal} != {cpu_i.ntotal}")
        code_size = (dim + 7) // 8 + 8
        assert_true(
            int(cpu_i.code_size) == code_size,
            f"cpu code_size {cpu_i.code_size} != {code_size}",
        )
        d0, i0 = cpu_i.search(xq_i, k_i)
        d1, i1 = npu.search(xq_i, k_i)
        ratio = id_match_ratio(i0, i1)
        mean_rel, max_rel = distance_rel_errors(i0, d0, i1, d1)
        assert_true(ratio >= min_ratio, f"{tag} ID match {ratio:.4f} < {min_ratio}")
        assert_true(
            max_rel is not None and max_rel < 0.01,
            f"{tag} max rel err {max_rel} >= 0.01",
        )
        for list_id in range(nlist_i):
            assert_true(
                npu.getListLength(list_id) == cpu_i.get_list_size(list_id),
                f"list {list_id} length mismatch",
            )
        return f"id_match={ratio:.4f} mean_rel={mean_rel:.6g} max_rel={max_rel:.6g}"

    def case_copy_to_roundtrip():
        cfg = make_cfg(single_devs)
        npu = make_npu(res, d, nlist, nprobe, xb, cfg, from_cpu=cpu)
        back = faiss.IndexIVFRaBitQ(faiss.IndexFlatL2(d), d, nlist, faiss.METRIC_L2)
        npu.copyTo(back)
        back.nprobe = nprobe
        assert_true(back.ntotal == cpu.ntotal, f"copyTo ntotal {back.ntotal} != {cpu.ntotal}")
        assert_true(
            back.code_size == cpu.code_size,
            f"code_size {back.code_size} != {cpu.code_size}",
        )
        d_npu, i_npu = npu.search(xq, k)
        d_back, i_back = back.search(xq, k)
        assert_true(np.array_equal(i_npu, i_back), "copyTo search IDs differ from NPU")
        cloned = faiss.index_npu_to_cpu(npu)
        cloned.nprobe = nprobe
        d_cl, i_cl = cloned.search(xq, k)
        assert_true(np.array_equal(i_npu, i_cl), "index_npu_to_cpu search IDs differ")
        return f"ntotal={back.ntotal} code_size={back.code_size}"

    def case_cloner_cpu_to_npu():
        npu = faiss.index_cpu_to_npu(res, single_devs[0], cpu)
        npu.nprobe = nprobe
        assert_true(npu.ntotal == cpu.ntotal, "cloner ntotal mismatch")
        d0, i0 = cpu.search(xq, k)
        d1, i1 = npu.search(xq, k)
        ratio = id_match_ratio(i0, i1)
        mean_rel, max_rel = distance_rel_errors(i0, d0, i1, d1)
        assert_true(ratio >= 0.95, f"cloner ID match {ratio:.4f} < 0.95")
        assert_true(max_rel is not None and max_rel < 0.01, f"cloner max rel {max_rel}")
        return f"id_match={ratio:.4f} max_rel={max_rel:.6g}"

    def case_selector(kind):
        keep = np.arange(0, min(64, nb), dtype="int64")
        if kind == "range":
            sel_cpu = faiss.IDSelectorRange(0, int(keep[-1]) + 1)
            sel_npu = faiss.IDSelectorRange(0, int(keep[-1]) + 1)
        elif kind == "bitmap":
            n_bytes = (nb + 7) // 8
            bitmap = np.zeros(n_bytes, dtype=np.uint8)
            for vid in keep:
                bitmap[int(vid) // 8] |= np.uint8(1 << (int(vid) % 8))
            sel_cpu = faiss.IDSelectorBitmap(bitmap)
            sel_npu = faiss.IDSelectorBitmap(bitmap)
        elif kind == "roaring":
            sel_cpu = faiss.IDSelectorRoaring(keep)
            sel_npu = faiss.IDSelectorRoaring(keep)
        else:
            raise ValueError(kind)
        cfg = make_cfg(single_devs)
        npu = make_npu(res, d, nlist, nprobe, xb, cfg, from_cpu=cpu)
        d0, i0 = search_with_sel(cpu, xq, k, nprobe, sel_cpu)
        d1, i1 = search_with_sel(npu, xq, k, nprobe, sel_npu)
        allow = set(int(x) for x in keep)
        for lab in i1.reshape(-1):
            if int(lab) >= 0:
                assert_true(int(lab) in allow, f"{kind} leaked id {lab}")
        ratio = id_match_ratio(i0, i1)
        assert_true(ratio >= 0.80, f"{kind} ID match {ratio:.4f} < 0.80")
        return f"id_match={ratio:.4f} filtered_to={len(keep)}"

    def case_selector_not():
        """IDSelectorNot 包装 IDSelectorRange，排除 [0,64) 的 ID"""
        keep = np.arange(0, min(64, nb), dtype="int64")
        inner = faiss.IDSelectorRange(0, int(keep[-1]) + 1)
        sel_cpu = faiss.IDSelectorNot(inner)
        sel_npu = faiss.IDSelectorNot(inner)
        cfg = make_cfg(single_devs)
        npu = make_npu(res, d, nlist, nprobe, xb, cfg, from_cpu=cpu)
        d0, i0 = search_with_sel(cpu, xq, k, nprobe, sel_cpu)
        d1, i1 = search_with_sel(npu, xq, k, nprobe, sel_npu)
        allow = set(range(int(keep[-1]) + 1, nb))
        for lab in i1.reshape(-1):
            if int(lab) >= 0:
                assert_true(int(lab) in allow, f"IDSelectorNot leaked id {lab}")
        ratio = id_match_ratio(i0, i1)
        assert_true(ratio >= 0.80, f"IDSelectorNot ID match {ratio:.4f} < 0.80")
        return f"id_match={ratio:.4f} excluded={len(keep)}"

    def case_remove_update():
        cfg = make_cfg(single_devs)
        ids = np.arange(nb, dtype="int64")
        # rebuild with explicit ids to exercise add_with_ids
        npu2 = faiss.NpuIndexIVFRaBitQ(res, d, nlist, faiss.METRIC_L2, cfg)
        npu2.nprobe = nprobe
        npu2.train(xb)
        npu2.add_with_ids(xb, ids)
        assert_true(npu2.ntotal == nb, f"add_with_ids ntotal={npu2.ntotal}")
        drop = faiss.IDSelectorRange(0, 10)
        removed = npu2.remove_ids(drop)
        assert_true(removed > 0, "remove_ids removed 0")
        assert_true(npu2.ntotal == nb - removed, f"ntotal after remove {npu2.ntotal}")
        _, i_after = npu2.search(xq, k)
        for lab in i_after.reshape(-1):
            if int(lab) >= 0:
                assert_true(int(lab) >= 10, f"removed id still returned: {lab}")
        upd = np.array([20], dtype="int64")
        missing = npu2.update(1, faiss.swig_ptr(xb[20:21]), faiss.swig_ptr(upd))
        missing_n = missing.size() if hasattr(missing, "size") else len(missing)
        assert_true(missing_n == 0, f"update missing ids: {missing_n}")
        return f"removed={removed} ntotal={npu2.ntotal}"

    def case_refine():
        cfg = make_cfg(single_devs, refine=True)
        npu = make_npu(res, d, nlist, nprobe, xb, cfg)
        d_npu, i_npu = npu.search(xq, k)
        assert_true((i_npu >= 0).any(), "refine returned no valid labels")
        # Distances after refine are exact L2 on host vectors.
        for qi in range(min(nq, 4)):
            for j in range(min(k, 3)):
                lab = int(i_npu[qi, j])
                if lab < 0:
                    continue
                exact = float(np.sum((xq[qi] - xb[lab]) ** 2))
                rel = abs(exact - float(d_npu[qi, j])) / max(exact, 1e-6)
                assert_true(rel < 0.02, f"refine L2 rel err {rel} id={lab}")
        return f"valid={(i_npu >= 0).sum()}/{i_npu.size}"

    def case_search_preassigned():
        cfg = make_cfg(single_devs)
        npu = make_npu(res, d, nlist, nprobe, xb, cfg, from_cpu=cpu)
        assign_d, assign_i = cpu.quantizer.search(xq, nprobe)
        d0, i0 = npu.search(xq, k)
        d1, i1 = npu.search_preassigned(xq, k, assign_i, assign_d)
        ratio = id_match_ratio(i0, i1)
        assert_true(ratio >= 0.95, f"preassigned vs search ID match {ratio:.4f}")
        return f"id_match={ratio:.4f}"

    def case_k_limit():
        cfg = make_cfg(single_devs)
        npu = make_npu(res, d, nlist, nprobe, xb, cfg, from_cpu=cpu)
        d320, i320 = npu.search(xq[:1], 320)
        assert_true(i320.shape == (1, 320), f"k=320 shape {i320.shape}")
        d321, i321 = npu.search(xq[:1], 321)
        assert_true(i321.shape == (1, 321), f"k=321 shape {i321.shape}")
        assert_true(np.isfinite(d321).all(), "k=321 distances not finite")
        return "k=320 and k=321 ok (AICPU topk width = k)"

    def case_metric_ip_allowed():
        cfg = make_cfg(single_devs)
        npu = faiss.NpuIndexIVFRaBitQ(res, d, nlist, faiss.METRIC_INNER_PRODUCT, cfg)
        assert_true(npu.metric_type == faiss.METRIC_INNER_PRODUCT, "IP metric_type not set")
        return "IP constructor accepted"

    def case_list_layout():
        cfg = make_cfg(single_devs)
        npu = make_npu(res, d, nlist, nprobe, xb, cfg, from_cpu=cpu)
        packed = (d + 7) // 8 + 8
        cpu_ids = cpu_list_ids(cpu, nlist)
        npu_ids = npu_list_ids(npu, nlist)
        for list_id in range(nlist):
            assert_true(
                sorted(cpu_ids[list_id]) == sorted(npu_ids[list_id]),
                f"list {list_id} ids differ",
            )
            codes = swig_vector_to_list(npu.getListVectorData(list_id, False))
            n = npu.getListLength(list_id)
            nbytes = len(codes)
            assert_true(nbytes == n * packed, f"packed bytes {nbytes} != {n}*{packed}")
            npu_fmt = swig_vector_to_list(npu.getListVectorData(list_id, True))
            assert_true(
                len(npu_fmt) == n * packed,
                f"npuFormat bytes {len(npu_fmt)} != {n}*{packed}",
            )
        return f"lists={nlist} packed={packed}"

    def case_random_orthogonal_smoke():
        cfg = make_cfg(single_devs, random_orth=True, seed=12345)
        npu = make_npu(res, d, nlist, nprobe, xb, cfg)
        _, i_npu = npu.search(xq, k)
        assert_true((i_npu >= 0).any(), "random orthogonal search empty")
        return f"valid={(i_npu >= 0).sum()}/{i_npu.size}"

    def multi_device_available():
        if len(device_list) < 2:
            return False
        if max(device_list) >= num_npus:
            return False
        return True

    def case_multi_device(replicate):
        if not multi_device_available():
            raise SkipCase(f"multi-device requires >=2 visible NPUs (device_list={device_list}, npus={num_npus})")
        cfg1 = make_cfg(single_devs)
        cfg2 = make_cfg(multi_devs, replicate=replicate)
        npu1 = make_npu(res, d, nlist, nprobe, xb, cfg1, from_cpu=cpu)
        npu2 = make_npu(res, d, nlist, nprobe, xb, cfg2, from_cpu=cpu)
        assert_true(npu2.ntotal == cpu.ntotal, "multi-device ntotal mismatch")
        d1, i1 = npu1.search(xq, k)
        d2, i2 = npu2.search(xq, k)
        ratio = id_match_ratio(i1, i2)
        assert_true(ratio >= 0.80, f"multi-device ID match {ratio:.4f}")
        mode = "replicate" if replicate else "shard"
        return f"{mode} id_match={ratio:.4f} ntotal={npu2.ntotal}"

    def case_cloner_multi():
        if not multi_device_available():
            raise SkipCase(f"multi-device requires >=2 visible NPUs (device_list={device_list}, npus={num_npus})")
        co = faiss.NpuMultipleClonerOptions()
        co.shard = True
        npu = faiss.index_cpu_to_npus_list(cpu, co=co, npus=multi_devs)
        npu.nprobe = nprobe
        assert_true(npu.ntotal == cpu.ntotal, "multi cloner ntotal mismatch")
        d0, i0 = cpu.search(xq, k)
        d1, i1 = npu.search(xq, k)
        ratio = id_match_ratio(i0, i1)
        assert_true(ratio >= 0.80, f"multi cloner ID match {ratio:.4f}")
        return f"id_match={ratio:.4f}"

    section("IVFRaBitQ NPU migration suite")
    print(f"base: d={d} nb={nb} nq={nq} nlist={nlist} nprobe={nprobe} k={k}")

    suite.run("independent_train_add_search", case_independent_train)
    suite.run("independent_train_device_encode", case_device_encode_train)
    suite.run("independent_train_npu_kmeans", case_npu_kmeans_train)
    suite.run("independent_train_ip", case_independent_train_ip)
    suite.run("reject_non128_dim", case_reject_non128)
    suite.run(
        "copyFrom_d128_k10",
        lambda: case_copy_from_accuracy("d128_k10", d, nlist, nprobe, 10, xb, xq, 0.95),
    )
    suite.run(
        "copyFrom_d128_k100",
        lambda: case_copy_from_accuracy("d128_k100", d, nlist, nprobe, 100, xb, xq, 0.95),
    )
    suite.run("copyTo_and_index_npu_to_cpu", case_copy_to_roundtrip)
    suite.run("index_cpu_to_npu", case_cloner_cpu_to_npu)
    suite.run("selector_roaring", lambda: case_selector("roaring"))
    suite.run("selector_range", lambda: case_selector("range"))
    suite.run("selector_bitmap", lambda: case_selector("bitmap"))
    suite.run("selector_not", case_selector_not)
    suite.run("remove_ids_and_update", case_remove_update)
    suite.run("needRefine_exact_L2", case_refine)
    suite.run("search_preassigned", case_search_preassigned)
    suite.run("k_le_320", case_k_limit)
    suite.run("metric_ip_allowed", case_metric_ip_allowed)
    suite.run("list_layout_cpu_packed_vs_npu", case_list_layout)
    suite.run("random_orthogonal_smoke", case_random_orthogonal_smoke)
    suite.run("multi_device_shard", lambda: case_multi_device(False))
    suite.run("multi_device_replicate", lambda: case_multi_device(True))
    suite.run("index_cpu_to_npu_multiple_shard", case_cloner_multi)

    n_pass, n_skip, n_fail, n_all = suite.summary()
    section(f"Summary: {n_pass} passed, {n_skip} skipped, {n_fail} failed ({n_all} total)")
    if n_skip:
        print(
            "Note: multi-device cases are skipped when fewer than 2 NPUs are visible. "
            "To verify them, expose at least 2 devices, e.g. "
            "ASCEND_RT_VISIBLE_DEVICES=0,1 and --device-list 0 1."
        )
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "passed": n_pass,
                    "skipped": n_skip,
                    "failed": n_fail,
                    "total": n_all,
                    "cases": suite.cases,
                },
                f,
                indent=2,
            )
        print(f"wrote {args.json_out}")
    return 0 if n_fail == 0 else 1


def main():
    args = parse_args()
    if args.d != 128:
        print(f"NpuIndexIVFRaBitQ only supports d==128 (got {args.d})")
        return 1
    if args.quick:
        return run_quick(args)
    return run_suite(args)


if __name__ == "__main__":
    sys.exit(main())
