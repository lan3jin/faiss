# IVFPQ Index API Documentation

## Overview

Inverted File with Product Quantization (IVFPQ) is an index structure that combines IVF (inverted file) and PQ (product quantization) and is designed for approximate nearest neighbor search on large-scale high-dimensional vectors. The NPU version of IVFPQ retains the original Faiss API and runs the core computation on Ascend NPUs. It supports two parallel strategies: multi-device sharding and replication.

---

## 1 Configuration Parameters: `NpuIndexIVFPQConfig`

### Complete Parameter List

| Parameter | Type | Default Value | Description |
|---|---|---|---|
| **Device and Multi-Device** ||||
| `device` | `int` | `0` | ID of the primary device |
| `deviceList` | `vector<int32_t>` | `{}` | Multi-device list. An empty list falls back to `{device}`. Supports multi-device sharding and replication. |
| `replicateData` | `bool` | `false` | `false` = sharding mode, where the inverted lists are sharded across devices by list. `true` = full-replica mode, where each device holds the complete inverted lists and queries are split across devices for parallel execution. |
| **IVF General** ||||
| `memorySpace` | `MemorySpace` | `Device` | Data storage space (`Device` or `Unified`) |
| `indicesOptions` | `IndicesOptions` | `INDICES_64_BIT` | Bit width and storage mode of index IDs in the inverted lists |
| `allowCpuCoarseQuantizer` | `bool` | `false` | Whether to allow the coarse quantizer to fall back to the CPU |
| **PQ Computation** ||||
| `useFloat16LookupTables` | `bool` | `false` | Whether the PQ distance lookup tables use float16 to reduce device memory usage and bandwidth |
| `usePrecomputedTables` | `bool` | `false` | Precomputed distance table mode (currently a stub) |
| `interleavedLayout` | `bool` | `false` | Interleaved layout (currently a stub) |
| `useMMCodeDistance` | `bool` | `false` | GEMM-based code distance computation (for debugging) |
| **NPU Training** ||||
| `useNpuTrain` | `bool` | `false` | Whether to train on the NPU (`false` = train on the CPU) |
| `cp` | `ClusteringParameters` | — | Clustering parameters of the coarse quantizer, including `max_points_per_centroid`, which controls the upper limit of the training samples used per centroid |
| `copyFromBuildHostIdMap` | `bool` | `false` | Whether to build the host-side ID map when copying a CPU index |
| `maintainHostIdMap` | `bool` | `false` | Whether to maintain the host-side ID map during `add`; disable it for search-only workloads to reduce overhead |

### Python Example

```python
import faiss

# Single-device configuration
config = faiss.NpuIndexIVFPQConfig()
config.device = 0
config.useFloat16LookupTables = True

# Multi-device sharding configuration (default)
config = faiss.NpuIndexIVFPQConfig()
config.deviceList = [1, 2]
config.replicateData = False          # Sharding mode
config.useFloat16LookupTables = True

# Multi-device replica configuration
config = faiss.NpuIndexIVFPQConfig()
config.deviceList = [1, 2]
config.replicateData = True           # Full-replica mode
config.useFloat16LookupTables = True

# NPU training configuration
config = faiss.NpuIndexIVFPQConfig()
config.useNpuTrain = True
config.useFloat16LookupTables = True
config.cp.niter = 25
config.cp.spherical = True
config.cp.max_points_per_centroid = nb
```

---

## 2 Constructors

### 2.1 Constructing from a CPU IndexIVFPQ

Copies data from a trained CPU `IndexIVFPQ` to the NPU.

```cpp
NpuIndexIVFPQ(NpuResourcesProvider* provider,
              const faiss::IndexIVFPQ* index,
              NpuIndexIVFPQConfig config = NpuIndexIVFPQConfig());
```

**Python example:**

```python
import faiss
import numpy as np

# 1. Prepare the CPU index
d, nb, nq = 128, 50000, 64
nlist, M, nbits = 1024, 4, 8
xb = np.random.random((nb, d)).astype('float32')

quantizer = faiss.IndexFlatL2(d)
cpu_idx = faiss.IndexIVFPQ(quantizer, d, nlist, M, nbits)
cpu_idx.train(xb)
cpu_idx.add(xb)

# 2. Create NPU resources
res = faiss.StandardNpuResources()

# 3. Construct the NPU index (single device)
config = faiss.NpuIndexIVFPQConfig()
config.device = 0
config.useFloat16LookupTables = True
npu_idx = faiss.NpuIndexIVFPQ(res, cpu_idx, config)

# Or use the built-in multi-device constructor (sharding across two devices)
config = faiss.NpuIndexIVFPQConfig()
config.deviceList = [1, 2]
npu_idx = faiss.NpuIndexIVFPQ(res, cpu_idx, config)
```

### 2.2 Constructing with an Empty Flat Coarse Quantizer

Constructs the index with an empty Flat coarse quantizer. Therefore, you must call `train()` afterwards.

```cpp
NpuIndexIVFPQ(NpuResourcesProvider* provider,
              int dims,
              idx_t nlist,
              idx_t subQuantizers,
              idx_t bitsPerCode,
              faiss::MetricType metric = faiss::METRIC_L2,
              bool byResidual = false,
              NpuIndexIVFPQConfig config = NpuIndexIVFPQConfig());
```

**Python example:**

```python
d, nlist, M, nbits = 128, 1024, 4, 8
res = faiss.StandardNpuResources()

config = faiss.NpuIndexIVFPQConfig()
config.device = 0
config.useFloat16LookupTables = True
config.useNpuTrain = True

npu_idx = faiss.NpuIndexIVFPQ(res, d, nlist, M, nbits,
                               faiss.METRIC_L2, False, config)
npu_idx.train(xb)
npu_idx.add(xb)
```

### 2.3 Constructing with a Specified Coarse Quantizer

Constructs the index with the coarse quantizer you provide.

```cpp
NpuIndexIVFPQ(NpuResourcesProvider* provider,
              Index* coarseQuantizer,
              int dims,
              idx_t nlist,
              idx_t subQuantizers,
              idx_t bitsPerCode,
              faiss::MetricType metric = faiss::METRIC_L2,
              bool byResidual = false,
              NpuIndexIVFPQConfig config = NpuIndexIVFPQConfig());
```

**Python example:**

```python
d, nlist, M, nbits = 128, 1024, 4, 8
res = faiss.StandardNpuResources()

# Use your own coarse quantizer
coarse_quantizer = faiss.IndexFlatL2(d)

config = faiss.NpuIndexIVFPQConfig()
config.device = 0

npu_idx = faiss.NpuIndexIVFPQ(res, coarse_quantizer, d, nlist, M, nbits,
                               faiss.METRIC_L2, False, config)
```

---

## 3 Core Methods

### 3.1 Training: `train()`

Trains the coarse quantizer and the PQ codebook.

```cpp
void train(idx_t n, const float* x) override;
```

**Python example:**

```python
# NPU training (config.useNpuTrain = True)
config = faiss.NpuIndexIVFPQConfig()
config.useNpuTrain = True
config.cp.niter = 25
config.cp.spherical = True

npu_idx = faiss.NpuIndexIVFPQ(res, d, nlist, M, nbits, faiss.METRIC_L2, False, config)
npu_idx.train(xb)

# CPU training (config.useNpuTrain = False or unset, which uses the CPU by default)
config = faiss.NpuIndexIVFPQConfig()
npu_idx = faiss.NpuIndexIVFPQ(res, d, nlist, M, nbits, faiss.METRIC_L2, False, config)
npu_idx.train(xb)          # Training runs on the CPU
```

#### Detailed Parameter Configuration of the Coarse Quantizer and PQ Sub-Quantizers

In practice, you can configure the coarse quantizer (`cp`) and the PQ sub-quantizers (`pq.cp`) separately. The following is a complete training parameter configuration:

```python
config = faiss.NpuIndexIVFPQConfig()
config.useNpuTrain = True
config.allowCpuCoarseQuantizer = True

# Coarse quantizer (coarse clustering) parameters
config.cp.spherical = True
config.cp.niter = 25
config.cp.seed = 1234
config.cp.nredo = 1
```

### 3.2 Adding Vectors: `add()`/`add_with_ids()`

Adds vectors to the inverted lists of the index.

```cpp
void add(idx_t n, const float* x) override;
void add_with_ids(idx_t n, const float* x, const idx_t* ids) override;
```

**Python example:**

```python
# Automatic IDs
npu_idx.add(xb)
print(f"ntotal = {npu_idx.ntotal}")

# Specified IDs
ids = np.arange(nb, dtype=np.int64) + 10000
npu_idx.add_with_ids(xb, ids)
```

### 3.3 Searching: `search()`

Performs a nearest neighbor search (inherited from the base class). Internally, it calls `searchImpl_`, which selects the sharding or the replication path according to the multi-device configuration.

```cpp
// Inherited from the Index base class
void search(idx_t n, const float* x, idx_t k,
            float* distances, idx_t* labels) const;
```

`k` must be > 0; even when `n == 0`, `k <= 0` throws.

**Python example:**

```python
nq = 64
xq = np.random.random((nq, d)).astype('float32')
k = 10

npu_idx.nprobe = 32
D, I = npu_idx.search(xq, k)
```

### 3.4 Searching with Preassigned Results: `search_preassigned()`

Skips the coarse quantization stage (L1) and directly runs the L2+L3 search by using precomputed coarse clustering results.

```cpp
void search_preassigned(
    idx_t n, const float* x, idx_t k,
    const idx_t* assign, const float* centroid_dis,
    float* distances, idx_t* labels,
    bool store_pairs,
    const SearchParametersIVF* params = nullptr,
    IndexIVFStats* stats = nullptr) const override;
```

`k` must be > 0; even when `n == 0`, `k <= 0` throws.

**Python example:**

```python
# This API is usually not called directly from Python
# searchImpl_ uses it internally. Use it when you customize the search process:
nprobe = 32

# Precompute the coarse clustering with the coarse quantizer inside the NPU index
# (Ensures that the centroids are consistent with those of the NPU index)
quantizer = cpu_idx.quantizer
coarse_dis, coarse_idx = quantizer.search(xq, nprobe)

# Run the L2+L3 stages directly and return (distances, indices)
D_out, I_out = npu_idx.search_preassigned(
    xq, k, coarse_idx, coarse_dis)
```

---

## 4 Data Copy

When you copy data from a CPU index to the NPU, the residual mode is determined by the `by_residual` setting of the source CPU index. Residual mode supports both `METRIC_L2` and `METRIC_INNER_PRODUCT`.

### 4.1 Copying from the CPU: `copyFrom()`

Copies all the data of a CPU `IndexIVFPQ` to the NPU.

```cpp
void copyFrom(const faiss::IndexIVFPQ* index);
```

**Python example:**

```python
# Method 1: automatic copy during construction
npu_idx = faiss.NpuIndexIVFPQ(res, cpu_idx, config)

# Method 2: construct an empty object first, and then copy the data manually
npu_idx.copyFrom(cpu_idx)
```

### 4.2 Copying to the CPU: `copyTo()`

Copies the NPU index data to a CPU `IndexIVFPQ`.

```cpp
void copyTo(faiss::IndexIVFPQ* index) const;
```

**Python example:**

```python
# Construct the target CPU index (copyTo overwrites all its content)
quantizer = faiss.IndexFlatL2(d)
cpu_clone = faiss.IndexIVFPQ(quantizer, d, nlist, M, nbits)
npu_idx.copyTo(cpu_clone)
```

### 4.3 Using Cloner Utilities: `index_cpu_to_npu()`/`index_npu_to_cpu()`

In addition to constructing the index directly, you can use the cloner utilities to convert an index between the CPU and the NPU. This method uses `NpuClonerOptions` to control the conversion parameters and returns a generic `Index` pointer.

```cpp
// CPU -> single NPU
faiss::Index* index_cpu_to_npu(
    NpuResourcesProvider* provider,
    int device,
    const faiss::Index* index,
    const NpuClonerOptions* options = nullptr);

// NPU -> CPU
faiss::Index* index_npu_to_cpu(const faiss::Index* index);
```

#### `NpuClonerOptions` Parameters

| Parameter | Type | Default Value | Description |
|---|---|---|---|
| `storageType` | `int` | `0` | Flat index storage type: `0` = float16, `1` = int8 |
| `verbose` | `bool` | `false` | Whether to print detailed logs |
| `useFloat16` | `bool` | `true` | Whether the IVFPQ index uses float16 distance tables |
| `indicesOptions` | `int` | `0` | Index storage mode |
| `reserveVecs` | `idx_t` | `0` | Number of reserved vectors |

**Python example:**

```python
res = faiss.StandardNpuResources()
opts = faiss.NpuClonerOptions()
opts.useFloat16 = True

npu_idx = faiss.index_cpu_to_npu(res, 0, cpu_idx, opts)
npu_idx.nprobe = 32
D, I = npu_idx.search(xq, k)
```

---

## 5 Multi-Device Cloner Utility: `index_cpu_to_npu_multiple()`

Creates a multi-device NPU index from a CPU index by using the multi-device cloner. The `shard` parameter controls how the index is distributed across devices.

```cpp
// NPU-specific
faiss::Index* index_cpu_to_npu_multiple(
    std::vector<NpuResourcesProvider*>& providers,
    std::vector<int>& devices,
    const faiss::Index* index,
    const NpuMultipleClonerOptions* options = nullptr);
```

### `NpuMultipleClonerOptions` Parameters

| Parameter | Type | Default Value | Description |
|---|---|---|---|
| `shard` | `bool` | `false` | `false` = replica mode (each device holds a full replica). `true` = sharding mode (inverted lists are sharded across devices by list) |
| `shard_type` | `int` | `1` | Sharding method (reserved field) |
| `useFloat16` | `bool` | `true` | Whether to use float16 distance tables |
| `indicesOptions` | `int` | `0` | Index storage mode |
| `reserveVecs` | `idx_t` | `0` | Number of reserved vectors |
| `verbose` | `bool` | `false` | Whether to print detailed logs |

**Python example:**

```python
import faiss

# CPU training
cpu_idx = train_cpu_index(xb)

# Prepare the resources
vres = faiss.NpuResourcesVector()
vdev = faiss.Int32Vector()
res = faiss.StandardNpuResources()
for d in [1, 2]:
    vres.push_back(res)
    vdev.push_back(d)

# Replica mode (shard = False, and the returned IndexReplicas contains multiple NpuIndexIVFPQ indexes)
co = faiss.NpuMultipleClonerOptions()
co.shard = False
co.useFloat16 = True
co.verbose = True
npu_replica = faiss.index_cpu_to_npu_multiple(vres, vdev, cpu_idx, co)

# The search interface is the same
npu_replica.nprobe = 32
D, I = npu_replica.search(xq, k)
```

---

## 6 Configuration Query Methods

| Method | Return Value | Description |
|---|---|---|
| `getDeviceList()` | `const vector<int>&` | Returns the device list. |
| `getNumSubQuantizers()` | `int` | Returns the number of PQ sub-quantizers (= `M`). |
| `getBitsPerCode()` | `int` | Returns the number of bits per PQ code. |
| `getCentroidsPerSubQuantizer()` | `int` | Returns the number of centroids per sub-quantizer (= 2^nbits). |
| `getCodeSize()` | `size_t` | Returns the number of bytes per encoded vector (= `M`). |
| `getPrecomputedCodes()` | `bool` | Returns whether the precomputed tables are enabled. |
| `getListLength(listId)` | `idx_t` | Returns the number of vectors in the specified list (aggregated across devices). |
| `getNpuData()` | `const IVFPQ*` | Returns a pointer to the underlying implementation. |

**Python example:**

```python
print(f"Device list: {[npu_idx.getDeviceList().at(i) for i in range(npu_idx.getDeviceList().size())]}")
print(f"Number of sub-quantizers: {npu_idx.getNumSubQuantizers()}")
print(f"Bits per code: {npu_idx.getBitsPerCode()}")
print(f"Bytes per vector: {npu_idx.getCodeSize()}")
print(f"Length of list 0: {npu_idx.getListLength(0)}")
```

---

## 7 Maintenance Methods

| Method | Description |
|---|---|
| `reserveMemory(numVecs)` | Reserves memory for the inverted lists. |
| `reclaimMemory()` | Reclaims excess memory to the exact usage and returns the number of reclaimed bytes. |
| `reset()` | Clears all the inverted lists but keeps the centroids. |
| `updateQuantizer()` | After the coarse quantizer is changed, synchronizes the change to the device. |
| `setPrecomputedCodes(enable)` | Enables or disables the precomputed mode. |

**Python example:**

```python
# Reserve memory
npu_idx.reserveMemory(100000)

# Reclaim memory
reclaimed = npu_idx.reclaimMemory()
print(f"Reclaimed {reclaimed} bytes")

# Reset (clears the data and keeps the index structure)
npu_idx.reset()

# Update the coarse quantizer
npu_idx.updateQuantizer()
```

---

## 8 Complete Usage Example

The following example shows the complete process: CPU training, NPU construction, search, and accuracy comparison.

```python
import faiss
import numpy as np

# ---- Parameters ----
d, nb, nq = 128, 50000, 64
nlist, M, nbits, nprobe, k = 1024, 4, 8, 32, 10
metric_type = faiss.METRIC_INNER_PRODUCT

# ---- Data ----
np.random.seed(12345)
xb = np.random.random((nb, d)).astype('float32')
xq = np.random.random((nq, d)).astype('float32')
# L2 normalization (standard preprocessing for the IP metric)
xb /= np.linalg.norm(xb, axis=1, keepdims=True).clip(min=1)
xq /= np.linalg.norm(xq, axis=1, keepdims=True).clip(min=1)

# ---- CPU training and add ----
quantizer = faiss.IndexFlatL2(d)
cpu_idx = faiss.IndexIVFPQ(quantizer, d, nlist, M, nbits, metric_type)
cpu_idx.by_residual = False
cpu_idx.cp.spherical = True
cpu_idx.cp.niter = 3
cpu_idx.cp.seed = 1234
cpu_idx.cp.nredo = 1
cpu_idx.pq.cp = cpu_idx.cp
cpu_idx.train(xb)
cpu_idx.add(xb)
cpu_idx.nprobe = nprobe

# CPU reference results
cpu_D, cpu_I = cpu_idx.search(xq, k)
print(f"CPU search complete. Valid results: {(cpu_I >= 0).sum()} / {cpu_I.size}")

# ---- NPU construction (using index_cpu_to_npu) ----
res = faiss.StandardNpuResources()
opts = faiss.NpuClonerOptions()
npu_idx = faiss.index_cpu_to_npu(res, 0, cpu_idx, opts)
npu_idx.nprobe = nprobe

# NPU search
npu_D, npu_I = npu_idx.search(xq, k)
print(f"NPU search complete. Valid results: {(npu_I >= 0).sum()} / {npu_I.size}")

# ---- Accuracy comparison ----
total = nq * k
id_matches = sum(int(cpu_I[q][j] == npu_I[q][j])
                 for q in range(nq) for j in range(k))
id_set_matches = sum(len(set(cpu_I[q].tolist()) & set(npu_I[q].tolist()))
                     for q in range(nq))
dist_ok = 0
for q in range(nq):
    for j in range(k):
        diff = abs(float(cpu_D[q][j]) - float(npu_D[q][j]))
        if diff < (abs(float(cpu_D[q][j])) * 0.01 + 0.5):
            dist_ok += 1
print(f"Bitwise ID matches: {id_matches}/{total} ({id_matches/total*100:.2f}%)")
print(f"Set ID matches:     {id_set_matches}/{total} ({id_set_matches/total*100:.2f}%)")
print(f"Distance accuracy:  {dist_ok}/{total} ({dist_ok/total*100:.2f}%)")
```

---

## 9 NPU-Specific Features

| Feature | Parameters | Description |
|---|---|---|
| Multi-device sharding | `deviceList` + `replicateData=false` | Inverted lists are greedily sharded across devices by list. Search runs in parallel across devices, and the results are then merged. |
| Multi-device replication | `deviceList` + `replicateData=true` | Each device stores a full copy of the data. Queries are split across devices and run in parallel, and no result merge is required. |
| NPU training | `useNpuTrain=true` | Coarse clustering and the PQ codebook run on the NPU. When multiple devices are available for training, distributed training is enabled automatically. |
| Training sample control | `cp.max_points_per_centroid` | Controls the amount of training data sampled (the same as the CPU `ClusteringParameters`), which suits large-`nlist` scenarios. |
| Deferred ID mapping | `copyFromBuildHostIdMap=false` | Skips the host ID map construction when loading large indexes, which improves the loading speed. |
