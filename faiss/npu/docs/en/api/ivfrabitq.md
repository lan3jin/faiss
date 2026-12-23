# IVFRaBitQ Index API Documentation

## Overview

IVFRaBitQ combines IVF inverted lists with 1-bit RaBitQ quantization for approximate nearest neighbor search. The NPU version `NpuIndexIVFRaBitQ` aligns with IndexSDK tech_v26.2.0. Its interfaces cover training, adding, and searching, `copyFrom` / `copyTo` with the CPU `IndexIVFRaBitQ`, optional CPU Refine, ID filtering, removal/update, and multi-device sharding or replication through `deviceList`. The Python class has the same name as the C++ class and is exported by `swigfaiss.swig`.

This release supports **METRIC_L2 / METRIC_INNER_PRODUCT**, **1-bit** (`code_size = (d+7)/8 + 8`), and **`d == 128` only**. The width of the AICPU TopK output equals the caller's `k` (if the operator fails, a host heap is used and distances can still be computed on the NPU). Device coarse ranking: for L2, `Q@C^T`→L2→`aclnnTopk(min)`; for IP, `Q@C^T`→`aclnnTopk(max)`.

For accuracy comparison, set `useRandomOrthogonalMatrix=false` (identity orthogonal matrix). When the orthogonal matrix is enabled, adding and querying first apply a random rotation, so results are no longer ID-aligned with an unrotated CPU `IndexIVFRaBitQ`.

Filtering: `IDSelectorRange` / `IDSelectorBitmap` / `IDSelectorNot` / `IDSelectorRoaring` (ID list or CRoaring frozen/portable bytes), as well as Array/Batch selectors that can be materialized as a bitmap, use the NPU `filter_attrs` path (materialized on the host; roaring is not parsed inside the kernel). All other `IDSelector` types throw directly in `NpuIndexIVFRaBitQ.search`.

Debug environment variable (process-wide, not a product API):
- `FAISS_NPU_RABITQ_PROFILE=1`: prints hot-path timings (for add: `rotate/assign/encode`; for search: coarse-ranking stages, `kernel`, `topk`)

Technical design RFC: [IVFRaBitQ Algorithm NPU Support Technical Design (in Chinese)](../../rfc/26.3.0/IVFRaBitQ%20算法%20NPU%20支持技术方案设计.md).

---

## 1. Configuration: `NpuIndexIVFRaBitQConfig`

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `device` | `int` | `0` | Primary device ID |
| `deviceList` | `vector<int32_t>` | `{}` | Multi-device list; when empty, falls back to `{device}` |
| `replicateData` | `bool` | `false` | `false` = shard by list; `true` = full replica on each device |
| `useRandomOrthogonalMatrix` | `bool` | `true` | Whether to use a random orthogonal rotation (Givens/RandomRotation) |
| `matrixSeed` | `int` | `12345` | Seed of the orthogonal matrix |
| `needRefine` | `bool` | `false` | After coarse ranking, run CPU L2 refinement on the original host vectors |
| `refineAlpha` | `float` | `2.0` | Coarse TopK expansion factor, `coarseK = max(k, ceil(k * alpha))` |
| `maintainHostVectors` | `bool` | `true` | Whether to keep the original vectors on the host (required by Refine/update) |
| `useNpuTrain` | `bool` | `true` | Use NPU K-means to train coarse centroids when `nlist≥64` and the NPU is available; fall back to the CPU `Clustering` on failure or for a small nlist |
| `useDeviceCoarse` | `bool` | `true` | Device coarse ranking (L2: mm→L2→min TopK; IP: mm→max TopK); fall back to CPU Flat on failure |
| `useDeviceEncode` | `bool` | `true` | Device encoding (list≥2048); otherwise the host `RaBitQuantizer` |
| `useDeviceLut` | `bool` | `true` | Device query LUT (`aclnnMm`); fall back to host sgemm on failure |
| `useDeviceTopk` | `bool` | `true` | Use the AIV heap in the distance kernel when there is no filtering, `k≤1024`, and `maxListLength≤2048`; otherwise AICPU; fall back to the host heap on failure |

If `needRefine=true` and the original vectors were not saved, `search` reports an error.

---

## 2. Constructors

```cpp
NpuIndexIVFRaBitQ(NpuResourcesProvider* provider,
                  const faiss::IndexIVFRaBitQ* index,
                  NpuIndexIVFRaBitQConfig config = {});

NpuIndexIVFRaBitQ(NpuResourcesProvider* provider,
                  int dims,
                  idx_t nlist,
                  faiss::MetricType metric = faiss::METRIC_L2,
                  NpuIndexIVFRaBitQConfig config = {});
```

**Python example:**

```python
import faiss
import numpy as np

d, nlist, nprobe = 128, 16, 4
res = faiss.StandardNpuResources()
cfg = faiss.NpuIndexIVFRaBitQConfig()
cfg.useRandomOrthogonalMatrix = False
cfg.needRefine = False

npu_idx = faiss.NpuIndexIVFRaBitQ(res, d, nlist, faiss.METRIC_L2, cfg)
npu_idx.nprobe = nprobe
npu_idx.train(xb)
npu_idx.add(xb)
D, I = npu_idx.search(xq, 10)
```

Copy from the CPU:

```python
quantizer = faiss.IndexFlatL2(d)
cpu = faiss.IndexIVFRaBitQ(quantizer, d, nlist, faiss.METRIC_L2)
cpu.nprobe = nprobe
cpu.train(xb)
cpu.add(xb)
npu_idx = faiss.NpuIndexIVFRaBitQ(res, cpu, cfg)
```

`index_cpu_to_npu` / `index_npu_to_cpu` support `IndexIVFRaBitQ` ↔ `NpuIndexIVFRaBitQ`. For multiple devices, `index_cpu_to_npu_multiple` uses `shard` to control sharding (`replicateData=false`) or replication.

---

## 3. Main Interfaces

| Method | Description |
| --- | --- |
| `train` / `add` / `add_with_ids` | Coarse quantization + 1-bit encoded add |
| `search` / `search_preassigned` | Coarse assignment + RaBitQ distance + optional Refine |
| `copyFrom` / `copyTo` | Convert to/from the CPU inverted index (CPU packed `[codes\|L2\|L1]` ↔ NPU split tensors) |
| `remove_ids` | Compact inverted lists by `IDSelector` |
| `update` | Remove by ID and add again; returns IDs that do not exist in the database |
| `getListLength` / `getListVectorData` / `getListIndices` | Inverted list access; `npuFormat=true` returns `[codes][L2][L1]` |

Search filtering: set `SearchParametersIVF.sel` to a Range / Bitmap / Not / `IDSelectorRoaring` (ID list or CRoaring bytes) or a materializable Array selector. Other `IDSelector` types throw. Python:

```python
sel = faiss.IDSelectorRoaring(np.arange(64, dtype="int64"))
params = faiss.SearchParametersIVF()
params.nprobe = nprobe
params.sel = sel
D, I = npu_idx.search(xq, 10, params=params)
```

---

## 4. Constraints and Acceptance

- Metric: `METRIC_L2` / `METRIC_INNER_PRODUCT`; 1-bit; **`d == 128` only**
- TopK: the AICPU output width equals `k`; if the operator fails, a host heap is used (no exception is thrown)
- Result count: `k` must be > 0; for `search` / `search_preassigned`, `k <= 0` throws even when `n == 0`
- Chips: `ascend910b` / `ascend910_93` / `ascend950`
- With the identity orthogonal matrix, the target ID match rate against the CPU `IndexIVFRaBitQ` is ≥ 95% (the threshold for small-database integration tests may be relaxed to 80%)
- Operators wired into the search path: `faiss_rotate_fp32_l2`, `faiss_dist_ivf_rabitq_fp32_l2`, and optionally `faiss_topk_ivf_rabitq_fp32`; the shipped ACLNN operators are used for coarse ranking and the optional LUT
- Operators wired into the add path: `faiss_encode_rabitq_precompute` (list≥2048); all other cases use the host `RaBitQuantizer`
- The repository also contains `faiss_matmul_fp32` and `faiss_dist_ivf_rabitq_fp32_l2_simt` (not wired into the current hot search path)

Accuracy script: `faiss/npu/test/scripts/test_ivfrabitq_accuracy.py` (skipped when no device is available). In the output, `[SKIP]` means the case cannot run in the current environment and is not counted as passed. C++ test: `faiss/npu/test/TestNpuIVFRaBitQ.cpp` (requires `BUILD_TESTING=ON`; skipped when no device is available).

Multi-device cases: when only one NPU is visible (for example `ASCEND_RT_VISIBLE_DEVICES=0`), `multi_device_shard`, `multi_device_replicate`, and `index_cpu_to_npu_multiple_shard` are reported as `[SKIP]`, and the summary counts passed / skipped / failed separately (for example `19 passed, 3 skipped, 0 failed (22 total)`). This does not mean multi-device sharding/replication has been verified. To verify multi-device behavior, expose at least two devices and point `--device-list` at the corresponding logical devices:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
python faiss/npu/test/scripts/test_ivfrabitq_accuracy.py --device-list 0 1
```

Python:

```bash
python faiss/npu/test/scripts/test_ivfrabitq_accuracy.py
python faiss/npu/test/scripts/test_ivfrabitq_performance.py
```
