# Flat Index API Documentation

## Overview

Flat, also known as brute-force search (`IndexFlat`), computes the distance to every base vector one by one and selects the top-K results. It provides high accuracy and a simple implementation, making it suitable for small- to medium-scale exact search or for use as a coarse quantizer for other indexes. The NPU version of Flat offloads distance computation and top-K selection to the Ascend NPU while preserving the Faiss `Index` interface. It supports two storage/computation paths, **FP16 (default)** and **INT8**, as well as two metrics, **L2** and **inner product (IP)**.

Flat **does not require training** (`train()` is a no-op). The current implementation **does not support `add_with_ids()`** (no ID-mapped storage).

---

## 1. Configuration Parameters: `NpuIndexFlatConfig`

`NpuIndexFlatConfig` inherits from `NpuIndexConfig`. The fields specific to Flat are as follows.

### Complete Parameter List

| Parameter | Type | Default Value | Description |
|---|---|---|---|
| `device` | `int` | `0` | NPU device ID (the logical device number after mapping by `ASCEND_RT_VISIBLE_DEVICES`) |
| `storageType` | `NpuFlatStorageType` | `NpuFlatStorageFloat16` | Storage precision of base vectors on the device side: `Float16`/`Int8` |
| `memorySpace` | `MemorySpace` | `Device` | Vector storage space. The current NPU implementation supports only `Device`. |

### The `NpuFlatStorageType` Enumeration

| Enum Value | Python Constant | Description |
|---|---|---|
| `NpuFlatStorageFloat16` | `faiss.NpuFlatStorageFloat16` | Default. `add`/`search` accept float32 input, and the device side stores and computes in fp16. |
| `NpuFlatStorageInt8` | `faiss.NpuFlatStorageInt8` | INT8 base vectors. You must pass in int8 arrays or call `add_ex`/`search_ex`. |

> **Note:** Flat supports only the two storage types above. Device-side fp32 storage has no search implementation, so no enum value is provided for it; configuring `storageType` to any other value throws when the index is constructed.

### Python Example

```python
import faiss

# FP16 L2 (default)
config = faiss.NpuIndexFlatConfig()
config.device = 0

# INT8 storage (add/search uses int8 arrays)
config = faiss.NpuIndexFlatConfig()
config.device = 0
config.storageType = faiss.NpuFlatStorageInt8
```

---

## 2. Constructors

Flat provides the generic class `NpuIndexFlat` as well as the convenience subclasses `NpuIndexFlatL2` and `NpuIndexFlatIP` (with fixed metric types).

### 2.1 Constructing from a CPU `IndexFlat`

This constructor copies a CPU Flat index that already contains data to the NPU.

```cpp
NpuIndexFlat(NpuResourcesProvider* provider,
             const faiss::IndexFlat* index,
             NpuIndexFlatConfig config = NpuIndexFlatConfig());
```

**Python example:**

```python
import faiss
import numpy as np

d, nb = 128, 10000
xb = np.random.random((nb, d)).astype('float32')

cpu_idx = faiss.IndexFlatL2(d)
cpu_idx.add(xb)

res = faiss.StandardNpuResources()
config = faiss.NpuIndexFlatConfig()
config.device = 0
npu_idx = faiss.NpuIndexFlatL2(res, cpu_idx, config)
print(f"ntotal={npu_idx.ntotal}, dim={npu_idx.d}")
```

### 2.2 Constructing an Empty Index

Creates an empty index, into which you later write base vectors with `add()`.

```cpp
NpuIndexFlat(NpuResourcesProvider* provider,
             int dims,
             MetricType metric,
             NpuIndexFlatConfig config = NpuIndexFlatConfig());
```

**Python example (L2):**

```python
d = 512
res = faiss.StandardNpuResources()
config = faiss.NpuIndexFlatConfig()
config.device = 0

npu_idx = faiss.NpuIndexFlatL2(res, d, config)
# Equivalent: faiss.NpuIndexFlat(res, d, faiss.METRIC_L2, config)
```

**Python example (IP):**

```python
npu_idx = faiss.NpuIndexFlatIP(res, d, config)
```

### 2.3 Cloning with `index_cpu_to_npu`

You can also use the cloner to convert a CPU Flat index into an NPU Flat index.

```python
cpu_idx = faiss.IndexFlatIP(d)
cpu_idx.add(xb)

res = faiss.StandardNpuResources()
opts = faiss.NpuClonerOptions()
opts.storageType = 0   # 0=Float16, 1=Int8 (does not support cloning from a float CPU index)
npu_idx = faiss.index_cpu_to_npu(res, 0, cpu_idx, opts)
```

> **Note:** When `storageType=Int8`, you cannot clone from a float-type CPU `IndexFlat`. Instead, construct an `NpuIndexFlat*` directly and use `add` with int8 data.

---

## 3. Core Methods

### 3.1 Training: `train()`

Flat does not require training, and calling `train()` is a no-op.

```cpp
void train(idx_t n, const float* x) override;
```

```python
npu_idx.train(xb)   # Has no effect and can be omitted
npu_idx.is_trained  # True
```

### 3.2 Adding Vectors: `add()`/`add_ex()`

```cpp
void add(idx_t n, const float* x) override;
void add_ex(idx_t n, const void* x, NumericType numeric_type) override;
```

**Python example (FP16 path):**

```python
npu_idx.add(xb)
print(npu_idx.ntotal)
```

**Python example (INT8 path):**

```python
xb_i8 = xb.astype(np.int8)   # Or quantize it yourself
npu_idx.add(xb_i8)           # Python bindings automatically route int8 ndarrays through add_ex
```

**Custom IDs are not supported:**

```python
# The following line raises an exception. The current Flat NPU has no add_with_ids storage
# npu_idx.add_with_ids(xb, ids)
```

### 3.3 Searching: `search()`/`search_ex()`

```cpp
void search(idx_t n, const float* x, idx_t k,
            float* distances, idx_t* labels,
            const SearchParameters* params = nullptr) const override;
void search_ex(idx_t n, const void* x, NumericType numeric_type, idx_t k,
               float* distances, idx_t* labels,
               const SearchParameters* params = nullptr) const override;
```

**Python example:**

```python
nq, k = 64, 10
xq = np.random.random((nq, d)).astype('float32')

D, I = npu_idx.search(xq, k)
print(D.shape, I.shape)   # (nq, k), (nq, k)
```

**Preprocessing advice for the IP metric:** If you use the inner product metric and need cosine similarity, L2-normalize `xb` and `xq` before calling `add` and `search`.

```python
xb /= np.linalg.norm(xb, axis=1, keepdims=True).clip(min=1)
xq /= np.linalg.norm(xq, axis=1, keepdims=True).clip(min=1)
```

**Search on an empty index:** when the base is empty (`ntotal == 0`), `search()`/`search_ex()` do not throw; they return sentinel values: `labels` are filled with `-1`, and `distances` are filled with the extremum of the metric (`FLT_MAX` for `METRIC_L2`, `-FLT_MAX` for `METRIC_INNER_PRODUCT`).

**Slots when `k > ntotal`:** the first `ntotal` slots hold valid results; the remaining slots have `labels = -1` and `distances` set to the extremum of the metric (`FLT_MAX` for `METRIC_L2`, `-FLT_MAX` for `METRIC_INNER_PRODUCT`).

**`k` validation:** `k` must be > 0. Even when `n == 0` (an empty query batch), `k <= 0` throws.

### 3.4 Reconstructing Vectors: The `reconstruct()` Family

Reads a single vector or a batch of vectors back from the NPU index to the host.

```cpp
void reconstruct(idx_t key, float* out) const override;
void reconstruct_n(idx_t i0, idx_t n, float* out) const override;
void reconstruct_batch(idx_t n, const idx_t* keys, float* out) const override;
```

**Python example:**

```python
vec = npu_idx.reconstruct(0)                    # Returns a float32 ndarray of shape (d,)
batch = npu_idx.reconstruct_batch(np.array([0, 1, 2], dtype='int64'))
block = npu_idx.reconstruct_n(0, 3)           # Contiguous range [0, 3)
```

> The Python bindings allocate and return an ndarray. If you want to reuse the buffer, you can also pass the optional parameter `x`, as in `npu_idx.reconstruct(0, x=vec)`.

### 3.5 Resetting: `reset()`

Clears the base vectors while retaining the dimension and metric configuration. Memory grows with `add()` and is released on `reset()`.

```python
npu_idx.reset()
assert npu_idx.ntotal == 0
```

---

## 4. Copying Data

### 4.1 Copying from the CPU: `copyFrom()`

```cpp
void copyFrom(const faiss::IndexFlat* index);
```

**Python example:**

```python
cpu_idx = faiss.IndexFlatL2(d)
cpu_idx.add(xb)

npu_idx = faiss.NpuIndexFlatL2(res, d, config)
npu_idx.copyFrom(cpu_idx)
```

### 4.2 Copying to the CPU: `copyTo()`

```cpp
void copyTo(faiss::IndexFlat* index) const;
```

**Python example:**

```python
cpu_out = faiss.IndexFlatL2(d)
npu_idx.copyTo(cpu_out)
```

### 4.3 Using the Cloner: `index_cpu_to_npu`/`index_npu_to_cpu`

```python
# CPU → NPU
npu_idx = faiss.index_cpu_to_npu(res, device_id, cpu_idx, opts)

# NPU → CPU
cpu_idx = faiss.index_npu_to_cpu(npu_idx)
```

---

## 5. Multi-Device Deployment

Flat supports cloning a CPU Flat index to multiple NPUs with `index_cpu_to_npu_multiple`. The `NpuMultipleClonerOptions.shard` option controls the parallel strategy (default `False`):

| `shard` | Mode | Return Type | Description |
|---|---|---|---|
| `False` (default) | **Replica mode** | `IndexReplicas` | Each device holds a full copy of the base vectors to improve search throughput. |
| `True` | **Shard mode** | `IndexShards` | Base vectors are split across the devices by vector range to increase the capacity of a single index. |

**Python example (replica mode, default):**

```python
vres = faiss.NpuResourcesVector()
vdev = faiss.Int32Vector()
res = faiss.StandardNpuResources()
for dev in [0, 1]:
    vres.push_back(res)
    vdev.push_back(dev)

co = faiss.NpuMultipleClonerOptions()
co.shard = False         # Replica mode (default)
co.storageType = 0       # Float16

cpu_idx = faiss.IndexFlatL2(d)
cpu_idx.add(xb)

npu_replicas = faiss.index_cpu_to_npu_multiple(vres, vdev, cpu_idx, co)
D, I = npu_replicas.search(xq, k)
```

**Python example (shard mode):**

```python
co = faiss.NpuMultipleClonerOptions()
co.shard = True          # Shard mode
co.storageType = 0

npu_shards = faiss.index_cpu_to_npu_multiple(vres, vdev, cpu_idx, co)
D, I = npu_shards.search(xq, k)
```

> Flat supports two modes across multiple devices. With `co.shard = False` (default), **replica mode** applies, in which each device holds a full copy of the base vectors (`IndexReplicas`) to improve search throughput. With `co.shard = True`, **shard mode** applies, in which the base vectors are split across the devices by vector range to increase the capacity of a single index. Ensure that each device ID is available in the environment.

---

## 6. Configuration Query Methods

| Method | Return Value | Description |
|---|---|---|
| `getDevice()` | `int` | NPU device ID where the index resides |
| `getNumVecs()` | `size_t` | Number of base vectors (same as `ntotal`) |
| `getNpuData()` | `FlatIndex*` | Pointer to the underlying FP implementation (for C++ extensions) |
| `getMinPagingSize()`/`setMinPagingSize()` | `size_t` | Paging threshold for `add`/`search` on large amounts of data |
| `d` | `int` | Vector dimension (an `Index` attribute) |
| `ntotal` | `int` | Number of base vectors (an `Index` attribute) |
| `is_trained` | `bool` | Always `True` for Flat (an `Index` attribute) |
| `metric_type` | `int` | Metric type: `METRIC_L2` or `METRIC_INNER_PRODUCT` (an `Index` attribute) |

**Python example:**

```python
print(npu_idx.getDevice())
print(npu_idx.ntotal)
print(faiss.get_num_npus())
```

---

## 7. Maintenance Methods

| Method | Description |
|---|---|
| `reset()` | Clears all vectors and keeps the index structure (see [§3.5](#35-resetting-reset)) |

---

## 8. Complete Usage Example

The following example shows a minimal closed loop of **CPU reference → NPU Flat construction → search → result validation**. You can save it as a local script and run it directly.

```python
#!/usr/bin/env python3
"""Smoke example that accompanies the Flat API documentation. Run it in an NPU environment with faiss-npu installed."""
import sys
import numpy as np
import faiss

def main():
    if faiss.get_num_npus() == 0:
        print("ERROR: no NPU detected. Check that the CANN/driver is loaded")
        sys.exit(1)

    d, nb, nq, k = 128, 5000, 32, 10
    device = 0   # If ASCEND_RT_VISIBLE_DEVICES=5 is exported, still use 0 here

    np.random.seed(1234)
    xb = np.random.random((nb, d)).astype('float32')
    xq = np.random.random((nq, d)).astype('float32')

    # CPU reference
    cpu_idx = faiss.IndexFlatL2(d)
    cpu_idx.add(xb)
    cpu_D, cpu_I = cpu_idx.search(xq, k)

    # NPU Flat
    res = faiss.StandardNpuResources()
    config = faiss.NpuIndexFlatConfig()
    config.device = device
    npu_idx = faiss.NpuIndexFlatL2(res, d, config)
    npu_idx.add(xb)
    npu_D, npu_I = npu_idx.search(xq, k)

    # Simple validation
    matches = sum(len(set(cpu_I[q]) & set(npu_I[q])) for q in range(nq))
    print(f"NPU ntotal={npu_idx.ntotal}, set-ID matches={matches}/{nq*k}")
    if matches < nq * k * 0.8:
        print("WARN: match rate is low. Check fp16 numerical errors")
        sys.exit(1)
    print("PREFLIGHT_OK flat smoke passed")

if __name__ == '__main__':
    main()
```

**How to run (example):**

```bash
# Specify the physical device. For local or test environments only. Do not include it in public issues/PRs
export ASCEND_RT_VISIBLE_DEVICES=5
export ASCEND_CUSTOM_OPP_PATH=/usr/local/Ascend/cann/opp/vendors/faiss_npu_math
python your_script.py
```

For a more complete FP16/INT8 accuracy comparison, see `faiss/npu/test/scripts/test_flat_accuracy.py`.

---

## 9. NPU-Specific Features at a Glance

| Feature | Corresponding Parameter/API | Description |
|---|---|---|
| FP16 default path | `storageType=Float16` (default) | Stores in Half on the device side, suitable for large-scale base vectors. |
| INT8 quantized search | `storageType=Int8` + int8 data | Supports the INT8 L2/cosine (IP) path. |
| CPU-NPU cloning | `index_cpu_to_npu`/`index_npu_to_cpu` | `NpuClonerOptions.storageType` controls the target precision (0=Float16, 1=Int8). |
| Multi-device replicas | `index_cpu_to_npu_multiple` + `shard=False` (default) | A full copy of the base vectors on each device (`IndexReplicas`) |
| Multi-device shards | `index_cpu_to_npu_multiple` + `shard=True` | Splits base vectors across multiple NPUs by vector range. |
| Underlying operators | `faiss_dist_flat_*`/`faiss_topk_flat_*` | See the operator documentation links in the repository README. |

---

## 10. Related Classes and Header Files

| Class | C++ Header File | Description |
|---|---|---|
| `NpuIndexFlat` | `faiss/npu/NpuIndexFlat.h` | Generic Flat wrapper |
| `NpuIndexFlatL2` | Same as the preceding row | L2 convenience class |
| `NpuIndexFlatIP` | Same as the preceding row | Inner product convenience class |
| `NpuIndexFlatConfig` | Same as the preceding row | Configuration struct |
| `NpuClonerOptions` | `faiss/npu/NpuClonerOptions.h` | CPU-to-NPU cloning options |
