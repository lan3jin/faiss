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
"""Shared argument, device, and timing helpers for IVFRaBitQ benches."""

from __future__ import annotations

import os
import sys
import time

import faiss


def add_profile_argument(parser):
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Set FAISS_NPU_RABITQ_PROFILE=1",
    )


def enable_profile(enabled):
    if enabled:
        os.environ["FAISS_NPU_RABITQ_PROFILE"] = "1"


def parse_devices(spec, *, empty_message="device list must contain at least one id"):
    devices = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        devices.append(int(part))
    if not devices:
        raise SystemExit(empty_message)
    return devices


def make_rabitq_cfg(devices, replicate, *, use_npu_train):
    cfg = faiss.NpuIndexIVFRaBitQConfig()
    cfg.useRandomOrthogonalMatrix = False
    cfg.maintainHostVectors = False
    cfg.useNpuTrain = bool(use_npu_train)
    cfg.replicateData = bool(replicate)
    cfg.deviceList = faiss.Int32Vector()
    for dev in devices:
        cfg.deviceList.push_back(int(dev))
    return cfg


def timed_search(index, xq, k, warmup, repeat):
    for _ in range(warmup):
        index.search(xq, k)
    start = time.perf_counter()
    for _ in range(repeat):
        index.search(xq, k)
    return (time.perf_counter() - start) / repeat


def print_matrix_bytes(nb, d, *, replicas=1):
    per = int(nb) * int(d) * 4 + int(nb) * (int(d) // 8) + int(nb) * 8
    total = per * int(replicas)
    print(
        f"rough host lower bound: {total / (1024**3):.3f} GiB "
        f"(nb={nb} d={d} replicas={replicas}; excludes NPU workspace)",
        flush=True,
    )


def run_main(main):
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
