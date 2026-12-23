# CAGRA Index API Documentation

## Overview

`faiss::npu::NpuIndexCagra` performs CAGRA graph construction and graph search on a single Ascend 950 (A5) device. Inputs are contiguous, row-major FP32 vectors on the host, and the distance type is `METRIC_L2`. During index building, RaBitQ encodings of the database are prepared; during query, the quantized data for the current query is prepared automatically.

Both `train()` and `add()` rebuild the graph for the complete database passed in that call. After `train()` succeeds, the index can already be queried and `add()` is not required. Repeated calls replace the database rather than appending incrementally.

---

## 1. Configuration: `NpuIndexCagraConfig`

Inherits from `NpuIndexConfig`. The complete fields are listed below. Configuration is passed in at construction.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `device` | `int` | `0` | Target NPU logical device ID; selects one Ascend 950 card |
| `intermediate_graph_degree` | `size_t` | `128` | Intermediate degree M of the self-built graph. 64/128 are supported. It must be combined with G as shown in the table below, and M<N |
| `graph_degree` | `size_t` | `64` | Final degree G of the self-built graph. 64/128 are supported. It must be combined with M as shown in the table below |
| `nn_descent_niter` | `size_t` | `20` | Upper limit of graph construction iterations, 1..UINT32_MAX; it may converge earlier |
| `termination_threshold` | `float` | `0.0001` | Graph construction convergence threshold; a finite value in [0,1] |
| `guarantee_connectivity` | `bool` | `true` | Whether to perform host-side connectivity processing after NPU graph construction |
| `verbose` | `bool` | `false` | Whether to print the number of graph updates and the convergence state |

### Supported Specifications

| Item | Constraint |
| --- | --- |
| Dimension `d` | `{64,128,256,512,1024,1536,3072}` |
| Number of self-built database vectors N | M<N≤INT32_MAX, subject to host and device memory limits in practice |
| Self-built graph degree combination `(M,G)` | `(64,64)`, `(128,64)`, `(128,128)` |
| CPU graph import G | `{64,128,256,512}`, and G<N |
| Number of queries `n` | Non-negative `idx_t`; the host pages up to 64 queries and chunks query quantization by up to 1024 |
| Number of returned results `k` | `1..min(1024,ntotal)` for non-empty queries; 32/64/128/256/512/1024 are common test settings |
| Data type and distance | Finite FP32 input, `METRIC_L2`; NaN/Inf must be cleaned in advance |

`nn_descent_niter` controls graph construction, not the number of search rounds. Currently there are no public `search_candidates`, search-round, or search-width configuration members.

```python
import faiss

config = faiss.NpuIndexCagraConfig()
config.device = 0
config.intermediate_graph_degree = 128
config.graph_degree = 64
config.nn_descent_niter = 20
config.termination_threshold = 0.0001
config.guarantee_connectivity = True
```

---

## 2. Constructors

### 2.1 Creating an Empty Index

```cpp
NpuIndexCagra(NpuResourcesProvider* provider,
              int dims,
              MetricType metric = METRIC_L2,
              NpuIndexCagraConfig config = NpuIndexCagraConfig());

NpuIndexCagra(std::shared_ptr<NpuResources> resources,
              int dims,
              MetricType metric = METRIC_L2,
              NpuIndexCagraConfig config = NpuIndexCagraConfig());
```

- `provider/resources`: a valid NPU resource provider or shared resources; must not be empty. The index internally holds a shared reference to the resources.
- `dims`: vector dimension; the dimension whitelist and graph configuration are validated during graph construction.
- After construction, `ntotal=0` and `is_trained=false`. Non-L2 distances and graph-construction integer settings beyond the uint32 range throw `faiss::FaissException`.

```python
res = faiss.StandardNpuResources()
index = faiss.NpuIndexCagra(res, 128, faiss.METRIC_L2, config)
```

### 2.2 Constructing from a CPU CAGRA Index

```cpp
NpuIndexCagra(NpuResourcesProvider* provider,
              const faiss::IndexHNSWCagra* index,
              NpuIndexCagraConfig config = NpuIndexCagraConfig());

NpuIndexCagra(std::shared_ptr<NpuResources> resources,
              const faiss::IndexHNSWCagra* index,
              NpuIndexCagraConfig config = NpuIndexCagraConfig());
```

Calls `copyFrom()` to import the CPU database and adjacency graph without transferring ownership of the source index. The source index must meet the import requirements in Section 4.

```python
# cpu_index is an existing IndexHNSWCagra that meets the import conditions.
npu_index = faiss.NpuIndexCagra(res, cpu_index, config)
```

---

## 3. Core Methods

### 3.1 Full Index Building: `train()`

```cpp
void train(idx_t n, const float* x) override;
```

| Parameter | Description |
| --- | --- |
| `n` | Number of vectors N in the complete database; requires M<N≤INT32_MAX |
| `x` | Host FP32 pointer, row-major, at least `n*d` elements, must not be empty |

On success, the database and graph from this call are saved, `ntotal=n`, `is_trained=true`, and node IDs are the input row indices `0..n-1`. A subsequent call rebuilds and replaces the database.

```python
index.train(xb)
distances, labels = index.search(xq, 32)
```

### 3.2 Full Index Building: `add()`

```cpp
void add(idx_t n, const float* x) override;
```

Parameters and effects are the same as `train()`; it calls `train()` internally. Every call represents the complete database, and on success `ntotal` equals `n` from that call. `add(0, ...)` reports an error rather than being a no-op.

```python
index.add(xb)
index.add(new_xb)  # Rebuild the index with new_xb
```

### 3.3 Search: `search()`

```cpp
void search(idx_t n, const float* x, idx_t k,
            float* distances, idx_t* labels,
            const SearchParameters* params = nullptr) const override;
```

| Parameter | Input/Output | Description |
| --- | --- | --- |
| `n` | Input | Number of query vectors; must be non-negative |
| `x` | Input | Host contiguous FP32 queries, at least `n*d` elements; must not be empty for a non-empty query |
| `k` | Input | Number of results per query; must be > 0 and must not exceed `min(1024,ntotal)` for a non-empty query |
| `distances` | Output | Host FP32 buffer with at least `n*k` elements |
| `labels` | Output | Host `idx_t` buffer with at least `n*k` elements; returns database row indices |
| `params` | Input | Must currently be `nullptr`; custom search parameters are not accepted yet |

The index must already be built. `n < 0`, `k <= 0`, and a non-null `params` report errors; `k > 0` is required even when `n == 0`. Outputs are row-major `[n,k]`, and distances for each query are returned in ascending order.

The query internally performs query quantization, upload, search, synchronization, and result transfer. The same index may use a different `k` for each query without rebuilding. The returned values are RaBitQ squared-L2 distance estimates, and estimates close to zero may be negative; there is no FP32 reranking.

```python
distances, labels = index.search(xq, 32)
distances_128, labels_128 = index.search(xq, 128)
```

---

## 4. Data Copy

### 4.1 Copying from CPU: `copyFrom()`

```cpp
void copyFrom(const faiss::IndexHNSWCagra* index);
```

The input is a valid CPU `IndexHNSWCagra` pointer and must satisfy the following conditions:

- It is trained, `2≤ntotal≤INT32_MAX`, the distance is L2, and the dimension matches the target NPU index and is one of the seven supported dimensions.
- The database is stored as an FP32 `IndexFlat` with the same dimension and count as the CPU index.
- Level 0 of the graph has degree 64/128/256/512 and is less than N, each row has complete neighbors, and IDs are valid with no self-loops.

For `IndexHNSWCagra(d, M)`, the level-0 degree is G=2M; M=32/64/128/256 corresponds to G=64/128/256/512. CPU graph import supports degrees up to 512, while self-built graphs still support only 64/128.

On success, the target database and graph are replaced, `ntotal` and `is_trained` are set, and the graph construction configuration M is adjusted to `max(original M, G)`. If the import fails, the target keeps its previous state.

```python
index.copyFrom(cpu_index)
```

### 4.2 Copying to CPU: `copyTo()`

```cpp
void copyTo(faiss::IndexHNSWCagra* index) const;
```

Requires the source NPU index to be built and the target pointer to be valid. Overwrites the target's dimension, metric, database, and graph, creates FP32 `IndexFlatL2` storage owned by the target, and sets `base_level_only=true`. The returned CPU index has the same graph and database as the source; CPU search distances and NPU RaBitQ estimated distances are not on the same numerical scale.

```python
cpu_copy = faiss.IndexHNSWCagra(index.d, 32)
index.copyTo(cpu_copy)
```

### 4.3 Using the Clone Utilities

```python
npu_copy = faiss.index_cpu_to_npu(res, config.device, cpu_index)
cpu_copy = faiss.index_npu_to_cpu(npu_copy)
```

Cloning uses the CPU graph import/export paths described above, with the same import constraints; the current implementation uses a single-device configuration.

---

## 5. State and Maintenance Methods

### 5.1 Clearing the Index: `reset()`

```cpp
void reset() override;
```

Releases the database, graph, and quantization data, sets `ntotal=0` and `is_trained=false`, and keeps the dimension, device, and graph construction configuration. You can then call `train()` or `add()` again.

### 5.2 Reading the Adjacency Graph: `get_knngraph()`

```cpp
std::vector<idx_t> get_knngraph() const;
```

The index must be built. Returns a host copy of the graph with length `ntotal*G`; the j-th neighbor of row i is at `graph[i*G+j]`. Modifying the copy does not modify the index; the C++ element type is `idx_t`.

```python
graph = faiss.vector_to_array(index.get_knngraph())
graph = graph.reshape(index.ntotal, -1)
```

### 5.3 State and Resource Queries

| Member/Method | Description |
| --- | --- |
| `d` | Vector dimension |
| `ntotal` | Current database size; 0 after construction or reset |
| `is_trained` | Whether index building or CPU graph import has completed |
| `metric_type` | Currently `METRIC_L2` |
| `getDevice()` | Device ID selected at construction |
| `getResources()` | Gets the shared NPU resources held by the index on the C++ side |

### 5.4 Interface Boundaries

Incremental `add_with_ids()`, `remove_ids()`, vector reconstruction, and multi-device CAGRA are currently not supported. The inherited `train_ex/add_ex/search_ex` accept only `NumericType::Float32`; other types throw exceptions. Python regular interfaces may convert array types automatically, so explicitly prepare contiguous `float32` data before calling.

Invalid parameters, operations on an unbuilt index, and runtime failures are reported through `faiss::FaissException`, which surfaces as an exception in Python. Callers should allocate buffers according to the interface constraints and handle exceptions.

---

## 6. Complete Usage Example

```python
import faiss
import numpy as np

rng = np.random.default_rng(42)
xb = np.ascontiguousarray(rng.random((10000, 128)), dtype=np.float32)
xq = np.ascontiguousarray(rng.random((100, 128)), dtype=np.float32)

res = faiss.StandardNpuResources()
config = faiss.NpuIndexCagraConfig()
config.device = 0
config.intermediate_graph_degree = 128
config.graph_degree = 64

index = faiss.NpuIndexCagra(res, 128, faiss.METRIC_L2, config)
index.add(xb)  # Or call index.train(xb); either one completes index building
assert index.is_trained and index.ntotal == len(xb)

distances, labels = index.search(xq, 32)
graph = faiss.vector_to_array(index.get_knngraph()).reshape(index.ntotal, 64)
cpu = faiss.index_npu_to_cpu(index)
restored = faiss.index_cpu_to_npu(res, config.device, cpu)
restored_distances, restored_labels = restored.search(xq, 32)

index.reset()
assert not index.is_trained and index.ntotal == 0
index.train(xb)
```

Before running, install the Faiss Python package that supports Ascend 950 and the matching `faiss_npu_math` operator package. When multiple custom operator packages coexist, select the appropriate Faiss operator package through `ASCEND_CUSTOM_OPP_PATH`.

For the algorithm design, see the [CAGRA RFC](../../rfc/26.3.0/CAGRA%20算法%20NPU%20支持技术方案设计.md); for interface tests, see [TestNpuCagra.cpp](../../../test/TestNpuCagra.cpp); for accuracy and throughput tests, see [test_cagra_accuracy.py](../../../test/scripts/test_cagra_accuracy.py).
