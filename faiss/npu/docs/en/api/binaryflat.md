# BinaryFlat Index API Documentation

## Overview

BinaryFlat (brute-force binary search / `IndexBinaryFlat`) compares packed binary database vectors by Hamming distance and keeps the TopK results. It is suitable for binary hash descriptors, binary quantization retrieval, and similar scenarios. The NPU version of BinaryFlat (`NpuIndexBinaryFlat`) keeps the Faiss `IndexBinary` interface while offloading distance computation and TopK selection to the Ascend NPU: distances are computed by operators such as `faiss_dist_flat_hamming`, and TopK is performed by the `faiss_topk_binary_flat` kernel library (together with host-side `aclnnTopk`) when its conditions are met, falling back to the AICPU TopK otherwise. Both paths return identical distance values; their main difference is performance.

In addition to the standard packed-`uint8` query path (Hamming distance), the NPU version also supports **similarity search from a `float32` query vector against the binary database** (database bits are expanded to ±1 and multiplied with the float query). The mode is dispatched automatically from the input dtype of `search()`, or can be selected explicitly with `searchFloat()`.

BinaryFlat **requires no training** (`is_trained` is always `True`); the current implementation **does not support `add_with_ids()`**.

For the underlying TopK kernel library interface and its standalone test, see: [faiss_topk_binary_flat](../../../ops/op_impl/faiss_topk_binary_flat/README.md).

---

## 1. Configuration: `NpuIndexBinaryFlatConfig`

`NpuIndexBinaryFlatConfig` derives from `NpuIndexConfig`. The BinaryFlat-specific fields are listed below.

### Full parameter list

| Parameter | Type | Default | Description |
|---|---|---|---|
| `device` | `int` | `0` | NPU device ID (logical card index after `ASCEND_RT_VISIBLE_DEVICES` remapping) |
| `memorySpace` | `MemorySpace` | `Device` | Storage space of database vectors; the NPU implementation currently supports `Device` only |

### Python example

```python
import faiss

config = faiss.NpuIndexBinaryFlatConfig()
config.device = 0
```

---

## 2. Constructors

`NpuIndexBinaryFlat` can be constructed in two ways, both requiring `d ∈ {256, 512, 1024}` (bits, i.e. `d/8 ∈ {32, 64, 128}` bytes); otherwise the constructor throws.

### 2.1 Construct from a CPU `IndexBinaryFlat`

Copies a populated CPU binary index to the NPU.

```cpp
NpuIndexBinaryFlat(NpuResourcesProvider* provider,
                   const faiss::IndexBinaryFlat* index,
                   NpuIndexBinaryFlatConfig config = NpuIndexBinaryFlatConfig());
```

**Python example:**

```python
import faiss
import numpy as np

d, nb = 512, 10000
xb = np.random.randint(0, 256, size=(nb, d // 8), dtype=np.uint8)

cpu_idx = faiss.IndexBinaryFlat(d)
cpu_idx.add(xb)

res = faiss.StandardNpuResources()
config = faiss.NpuIndexBinaryFlatConfig()
config.device = 0
npu_idx = faiss.NpuIndexBinaryFlat(res, cpu_idx, config)
print(f"ntotal={npu_idx.ntotal}, d={npu_idx.d}")
```

### 2.2 Empty construction

Creates an empty index; database vectors are added later with `add()`.

```cpp
NpuIndexBinaryFlat(NpuResourcesProvider* provider,
                   int dims,
                   NpuIndexBinaryFlatConfig config = NpuIndexBinaryFlatConfig());
```

**Python example:**

```python
d = 512
res = faiss.StandardNpuResources()
config = faiss.NpuIndexBinaryFlatConfig()
config.device = 0

npu_idx = faiss.NpuIndexBinaryFlat(res, d, config)
```

### 2.3 Clone with `index_binary_cpu_to_npu`

```python
cpu_idx = faiss.IndexBinaryFlat(d)
cpu_idx.add(xb)

res = faiss.StandardNpuResources()
opts = faiss.NpuClonerOptions()
npu_idx = faiss.index_binary_cpu_to_npu(res, 0, cpu_idx, opts)
```

> This clone interface only accepts `IndexBinaryFlat`; other binary index types throw.

---

## 3. Core Methods

### 3.1 Training: `train()`

BinaryFlat requires no training; the call is a no-op.

```python
npu_idx.is_trained   # True
```

### 3.2 Add vectors: `add()`

```cpp
void add(faiss::idx_t n, const uint8_t* x) override;
```

`x` holds packed database vectors in row-major layout with shape `(n, d/8)` and dtype `uint8`.

**Python example:**

```python
# xb: uint8 ndarray, shape (nb, d/8)
npu_idx.add(xb)
print(npu_idx.ntotal)
```

**Custom IDs are not supported:**

```python
# The following call throws — BinaryFlat on NPU has no ID mapping storage
# npu_idx.add_with_ids(xb, ids)
```

### 3.3 Search (packed `uint8` queries, Hamming distance):

```cpp
void search(idx_t n, const uint8_t* x, idx_t k,
            int32_t* distances, faiss::idx_t* labels,
            const faiss::SearchParameters* params = nullptr) const override;
```

- Input: packed `uint8` queries of shape `(n, d/8)`
- Single-query limit: `nq` is unbounded — the distance operator accepts at most 256 queries per call; larger batches are split host-side into 256-query slices and the results are concatenated in query order
- `distances` output: `int32` Hamming distances, **smaller is closer**
- `labels` output: `int64` database IDs; slots not filled when `k > ntotal` have label `-1` and distance `INT32_MAX`
- `params`: accepted when null or when `sel == nullptr` (no effect); `sel` filtering is not implemented, so a non-null `sel` throws
- `k` is validated before the zero-query early return: even with `n == 0`, `k ∉ [1, 100000]` throws

**Python example:**

```python
nq, k = 64, 10
xq = np.random.randint(0, 256, size=(nq, d // 8), dtype=np.uint8)

D, I = npu_idx.search(xq, k)
print(D.dtype, I.dtype)      # int32, int64
print(D.shape, I.shape)      # (nq, k), (nq, k)
```

> [!NOTE]
> **TopK fast/slow paths**: `search()` and `searchFloat()` have two TopK implementations. On **A2/A3 (Ascend910 series) chips with `k ≤ 256`, `k ≤ ntotal`, and the kernel library loaded**, the device TopK **fast path** is used (`faiss_topk_binary_flat` kernel library, two-level burst pruning on AIV); if any condition fails, it automatically falls back to the AICPU TopK **slow path**. Other shape conditions such as `nq ≤ 256` and `pageSize ≤ MAX_PAGE` are guaranteed internally by slicing/paging and need no user attention.
>
> The two paths return identical distance values, but when multiple vectors share the same distance (a tie), the selected IDs and their order may differ; recall correctness is not affected.

### 3.4 Search (float queries, raw similarity): `searchFloat()`

```cpp
void searchFloat(idx_t n, const float* x, idx_t k,
                 float* distances, faiss::idx_t* labels) const;
```

- Input: `float32` query vectors of shape `(n, d)` (`d` is the number of bits, not `d/8`)
- Implementation: database bits are expanded to ±1 and multiplied with the float query; values are returned **without Hamming conversion**; queries are converted to FP16 on the host before upload
- Bit order: bytes are packed **LSB-first** — dimension `p` (0-based) maps to bit `p%8` of byte `p/8` (counting from the least significant bit), with bit=1 expanded to `+1` and bit=0 to `-1`. This matches Faiss `real_to_binary` / `binary_to_real`; keep the same convention when packing a database yourself (e.g. `np.packbits(..., bitorder='little')`). Hamming distance is bit-order independent; only the similarity in this section depends on it
- Single-query limit: `nq` is unbounded — the distance operator accepts at most 256 queries per call; larger batches are split host-side into 256-query slices (same as the Hamming path)
- Device TopK acceleration requires every FP16 query component to have absolute value ≤ `32752/d`; otherwise this query falls back to AICPU TopK
- `distances` output: `float32` raw similarity, **larger is closer**
- `labels` output: `int64` database IDs, `-1` for empty slots; when `k > ntotal`, unfilled slots have distance `-FLT_MAX`

In Python no manual conversion is needed: passing any float dtype array (converted to `float32` internally) to `NpuIndexBinaryFlat.search()` dispatches automatically.

**Python example:**

```python
xq_f = np.random.random((nq, d)).astype('float32')
D, I = npu_idx.search(xq_f, k)   # automatically uses the searchFloat path
print(D.dtype)                   # float32
```

> `searchFloat` has no overloaded name because Faiss's `handle_IndexBinary` wrapper assumes `uint8` inputs and `int32` distances; it must be called explicitly on the C++ side.

To manage output buffers yourself, `searchFloat` can also be called directly from Python:

```python
D = np.empty((nq, k), dtype='float32')
I = np.empty((nq, k), dtype='int64')
npu_idx.searchFloat(nq, faiss.swig_ptr(xq_f), k,
                    faiss.swig_ptr(D), faiss.swig_ptr(I))
```

### 3.5 Vector reconstruction: `reconstruct()`

Reads a single vector back from the NPU index to the host as `d/8` bytes of packed data.

```cpp
void reconstruct(faiss::idx_t key, uint8_t* recons) const override;
```

**Python example:**

```python
vec = npu_idx.reconstruct(0)     # uint8 ndarray of shape (d/8,)
```

### 3.6 Reset: `reset()`

Clears the database and releases device memory while keeping dimensions and configuration.

```python
npu_idx.reset()
assert npu_idx.ntotal == 0
```

---

## 4. Data Copy

### 4.1 Copy from CPU: `copyFrom()`

```cpp
void copyFrom(const faiss::IndexBinaryFlat* index);
```

### 4.2 Copy to CPU: `copyTo()`

```cpp
void copyTo(faiss::IndexBinaryFlat* index) const;
```

**Python example:**

```python
cpu_out = faiss.IndexBinaryFlat(d)
npu_idx.copyTo(cpu_out)
print(cpu_out.ntotal)
```

### 4.3 Using the cloners

```python
# CPU → NPU
res = faiss.StandardNpuResources()
opts = faiss.NpuClonerOptions()
npu_idx = faiss.index_binary_cpu_to_npu(res, 0, cpu_idx, opts)

# NPU → CPU
cpu_idx = faiss.index_binary_npu_to_cpu(npu_idx)
```

---

## 5. Constraints and Limitations

| Item | Constraint | Notes |
|---|---|---|
| Dimension `d` | 256 / 512 / 1024 | Enforced at construction and in `copyFrom` (block-alignment requirement) |
| Packed input | `uint8`, shape `(n, d/8)` | Standard Hamming distance path |
| Float input | `float32`, shape `(n, d)` | Similarity path; converted to FP16 internally |
| Bit order | LSB-first | Dimension `p` maps to bit `p%8` of byte `p/8` (from the least significant bit), consistent with `real_to_binary` / `binary_to_real`; self-packed databases must follow the same convention |
| Single-query `nq` | Unbounded | The distance operator accepts at most 256 queries per call; larger batches are split into 256-query slices host-side and concatenated in query order; `n ≤ 0` is a no-op |
| `k` range | `1 ≤ k ≤ 100000` | Enforced by Faiss `validateKSelectBinaryFlat` before the zero-query early return (an invalid `k` throws even when `n == 0`) |
| Device TopK fast-path conditions | A2/A3 (Ascend910 series) chips; `1 ≤ k ≤ 256` and `k ≤ ntotal`; kernel library loaded | Otherwise falls back to the AICPU TopK slow path |
| Float device TopK condition | Every FP16 query component has absolute value ≤ `32752/d` | Otherwise that query falls back to AICPU TopK slow path with identical results |
| Paging | 4,194,304 vectors per page | More than one page triggers multi-page search; inputs reaching 256 MB are uploaded in batches |
| Zero-length calls | `add(n ≤ 0)` / `search(n ≤ 0)` / `searchFloat(n ≤ 0)` are no-ops | Return immediately; an invalid `k` is still validated first and throws |
| `reconstruct` range | `0 ≤ key < ntotal` | Out-of-range keys throw |
| `memorySpace` | `Device` only | Host storage path is not implemented |
| `SearchParameters` | Partially supported | Accepted when null or when `sel == nullptr`; `sel` filtering is not implemented, so a non-null `sel` throws |
| Search on empty index | Sentinel values | Labels are filled with `-1`, Hamming distances with `INT32_MAX`, and float similarities with `-FLT_MAX` |
| Multi-device | Not supported | No multi-device clone interface for binary indexes |
| ID mapping | Not supported | No `add_with_ids()` |
| Vector removal | Not supported | `remove_ids()` is not overridden; the base class throws `remove_ids not implemented for this type of index` |
| Serialization | Not supported | No `write` / `read`; migrate across processes with the cloners |

---

## 6. Configuration Query Methods

| Method | Returns | Description |
|---|---|---|
| `getDevice()` | `int` | NPU device ID of the index |
| `getResources()` | `std::shared_ptr<NpuResources>` | Resource object (streams, memory, operator handles) |
| `d` | `int` | Dimension (bits); `IndexBinary` attribute |
| `code_size` | `int` | Packed size `d/8` bytes; `IndexBinary` attribute |
| `ntotal` | `idx_t` (int64) | Number of database vectors; `IndexBinary` attribute |
| `is_trained` | `bool` | Always `True` |

**Python example:**

```python
print(npu_idx.getDevice())
print(npu_idx.d, npu_idx.code_size, npu_idx.ntotal)
```

---

## 7. Complete Example

The example below shows a minimal **CPU reference → NPU BinaryFlat construction → Hamming search → result verification** loop. Save it as `demo_binaryflat_smoke.py` and run it directly.

```python
#!/usr/bin/env python3
"""BinaryFlat API smoke example — run on an NPU host with faiss-npu installed."""
import sys
import numpy as np
import faiss

def main():
    if faiss.get_num_npus() == 0:
        print("ERROR: no NPU detected; check that CANN/driver are loaded")
        sys.exit(1)

    d, nb, nq, k = 512, 20000, 32, 10
    device = 0

    np.random.seed(1234)
    xb = np.random.randint(0, 256, size=(nb, d // 8), dtype=np.uint8)
    xq = np.random.randint(0, 256, size=(nq, d // 8), dtype=np.uint8)

    # CPU reference
    cpu_idx = faiss.IndexBinaryFlat(d)
    cpu_idx.add(xb)
    cpu_D, cpu_I = cpu_idx.search(xq, k)

    # NPU BinaryFlat
    res = faiss.StandardNpuResources()
    config = faiss.NpuIndexBinaryFlatConfig()
    config.device = device
    npu_idx = faiss.NpuIndexBinaryFlat(res, d, config)
    npu_idx.add(xb)
    npu_D, npu_I = npu_idx.search(xq, k)

    # Verify Hamming distances and top-k ID sets
    matches = sum(len(set(cpu_I[q]) & set(npu_I[q])) for q in range(nq))
    hamming_ok = bool(np.array_equal(cpu_D, npu_D))
    print(f"NPU ntotal={npu_idx.ntotal}, set-ID matches={matches}/{nq * k}, "
          f"distances equal={hamming_ok}")
    if matches < nq * k * 0.9 or not hamming_ok:
        sys.exit(1)
    print("PREFLIGHT_OK binaryflat smoke passed")

if __name__ == '__main__':
    main()
```

**How to run (example):**

```bash
# Specify a physical card (test environment only; do not publish to public issues/PRs)
export ASCEND_RT_VISIBLE_DEVICES=5
export ASCEND_CUSTOM_OPP_PATH=/usr/local/Ascend/cann/opp/vendors/faiss_npu_math
python demo_binaryflat_smoke.py
```

A more complete Hamming / float query accuracy comparison is available in: `faiss/npu/test/scripts/test_binary_flat_accuracy.py`.

---

## 8. NPU-Specific Features

| Feature | Parameter / Interface | Description |
|---|---|---|
| Binary brute-force search | `NpuIndexBinaryFlat` with packed `uint8` input | Hamming distance `(d - dot) / 2`, computed by the `faiss_dist_flat_hamming` operator |
| Float query mode | `search()` with `float32` input or `searchFloat()` | Database expanded to ±1 and multiplied with the query, returning raw similarity |
| Device TopK acceleration | `faiss_topk_binary_flat` (prepare/gather/labels/merge) | Two-level burst pruning with paging and cross-page result merging for long databases |
| Automatic TopK fallback | Triggered when shape/SoC conditions are not met, `k > ntotal`, or the kernel library is missing | Switches to AICPU TopK; the interface stays unchanged |
| Automatic paging | More than 4,194,304 vectors per page | Runs per-page search and merges the best results across pages |
| CPU↔NPU cloning | `index_binary_cpu_to_npu` / `index_binary_npu_to_cpu` | Converts between a CPU `IndexBinaryFlat` and the NPU index |

---

## 9. Related Classes and Headers

| Class | C++ header | Description |
|---|---|---|
| `NpuIndexBinaryFlat` | `faiss/npu/NpuIndexBinaryFlat.h` | NPU binary flat index |
| `NpuIndexBinaryFlatConfig` | Same as above | Configuration struct |
| `NpuResources` / `NpuResourcesProvider` | `faiss/npu/NpuResources.h` | Device resources and stream management |
| `index_binary_cpu_to_npu` / `index_binary_npu_to_cpu` | `faiss/npu/NpuCloner.h` | Binary index clone interfaces |
| `BinaryFlatIndex` | `faiss/npu/impl/BinaryFlatIndex.h` | Internal block-partitioned storage and query implementation |
| `BinaryFlatTopK` | `faiss/npu/impl/BinaryFlatTopK.h` | Runtime wrapper for the device TopK kernel library (`IsAvailable` / `ScratchSize` / `Select`) |
