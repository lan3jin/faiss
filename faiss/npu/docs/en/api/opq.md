# OPQ Preprocessing API

## Overview

Optimized Product Quantization (OPQ) is a vector pre-transformation technique. It trains a rotation matrix and rotates the original vectors before applying product quantization, which reduces the variance correlation between subspaces and improves the search accuracy of PQ/IVFPQ. The NPU version of OPQ (`NpuOPQMatrix`) keeps the original Faiss `OPQMatrix` API intact and offloads the training of the rotation matrix (GEMM/SVD/subspace K-means) and the data transformation (GEMM) to Ascend NPUs. You can use it as the pre-transform of `IndexPreTransform`/`IndexIVFPQ`.

The NPU OPQ training process matches the CPU version. The outer loop runs `niter` iterations, and each iteration includes:

```text
for iter in 0..niter:
    xproj = xtrain @ rotation^T           (GEMM, aclnnMm)
    PQ train = K-means per subspace       (NPU distance/argmin op)
    pq_recons = decode(encode(xproj))     (host, lightweight)
    xxr = pq_recons^T @ xtrain            (GEMM, aclnnMm)
    SVD(xxr) -> U, V                      (aclnnSvd)
    rotation = V @ U^T                    (GEMM, aclnnMm)
```

---

## 1 Constructors

Same as `NpuIndexIVFPQ`, the constructor accepts an `NpuResourcesProvider*` (pass `StandardNpuResources` on the Python side). Internally, it holds the resource ownership with `shared_ptr`, and the resource lifecycle is bound to the transform object. Therefore, you do not need to keep the resources alive on the calling side.

```cpp
NpuOPQMatrix(NpuResourcesProvider* provider,
             int d,
             int M,
             int d2 = -1);
```

| Parameter | Type | Description |
| --- | --- | --- |
| `provider` | `NpuResourcesProvider*` | NPU resource provider (for example, `StandardNpuResources`) |
| `d` | `int` | Input dimension (`d_in`) |
| `M` | `int` | Number of sub-quantizers. `M` must evenly divide `d2`. When `d2=-1`, it must divide `d`. |
| `d2` | `int` | Output dimension (`d_out`). When `d2` is `-1` (the default), it equals `d`. It supports `d2 < d` (dimension reduction) and `d2 > d` (input zero-padded to `d2`). |

**Python example:**

```python
import faiss

d, M = 128, 8

res = faiss.StandardNpuResources()

# d2 defaults to -1 -> d = 128
opq = faiss.NpuOPQMatrix(res, d, M)

# Specify the output dimension (reduce the dimension to 64)
opq = faiss.NpuOPQMatrix(res, d, M, 64)
```

---

## 2 Training Parameters (Public Members)

`NpuOPQMatrix` inherits from the CPU `faiss::OPQMatrix`. You can modify the following public members directly after constructing the object (on the Python side, assign them as attributes):

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `device` | `int` | `0` | NPU device ID. `train`/`apply` automatically sets the device context (`DeviceScope`) internally. |
| `M` | `int` | - | Number of sub-quantizers. Pass it in the constructor. You can also modify it later, and the value is synchronized to the internal implementation before `train` runs. |
| `niter` | `int` | `50` | Number of OPQ outer training iterations |
| `niter_pq_0` | `int` | `40` | Number of PQ K-means iterations in the first outer iteration |
| `niter_pq` | `int` | `4` | Number of PQ K-means iterations in subsequent outer iterations |
| `max_train_points` | `int` | `65536` (256²) | Upper limit for sampling training points. When the training points exceed this limit, uniformly sample `max_train_points` points (the CPU and NPU behavior is the same). |
| `verbose` | `bool` | `false` | Whether to print the training progress log |
| `is_trained` | `bool` | `false` | Whether the matrix has been trained (becomes `true` after `train` succeeds) |
| `A` | `vector<float>` | Empty | Rotation matrix after training (`d2` × `d`, row-major) |

**Python example:**

```python
import faiss

res = faiss.StandardNpuResources()
opq = faiss.NpuOPQMatrix(res, 128, 8)

opq.device = 0
opq.niter = 3
opq.niter_pq_0 = 10
opq.niter_pq = 4
opq.max_train_points = 65536
opq.verbose = True
```

---

## 3 Training and Transformation Methods

### 3.1 Training: `train(n, x)`

Trains the OPQ rotation matrix and stores the result in the public member `A`. `train` automatically sets the device context and synchronizes each NPU operator (GEMM/SVD/distance) with `aclrtSynchronizeStream`. When it returns, the training is complete, and you do not need to synchronize manually.

```cpp
void train(idx_t n, const float* x);   // x: n * d (float32, row-major, host)
```

**Python example:**

```python
import numpy as np
import faiss

d, nb = 128, 50000
xb = np.random.random((nb, d)).astype('float32')

res = faiss.StandardNpuResources()
opq = faiss.NpuOPQMatrix(res, d, 8)
opq.niter = 3
opq.train(xb)
print(f"is_trained = {opq.is_trained}")
```

### 3.2 Transformation: `apply_noalloc(n, x, xt)`/`apply_py(x)`

Applies the rotation to the data: `xt (n × d2) = x (n × d) @ A^T`.

```cpp
void apply_noalloc(idx_t n, const float* x, float* xt) const;
```

**Python example:**

```python
# apply_py: input (n, d) -> output (n, d2)
xt = opq.apply_py(xb)
print(f"Transformed shape: {xt.shape}")       # (nb, 128)
```

---

## 4 Using OPQ with IVFPQ

OPQ is commonly used as the pre-transform of IVFPQ. You first train and transform the base vectors and query vectors with OPQ and then feed them to `NpuIndexIVFPQ`. You are advised to keep the `M` of OPQ the same as the `M` of IVFPQ.

```python
import faiss
import numpy as np

d, nb, nq = 128, 50000, 64
nlist, M, nbits, nprobe, k = 1024, 8, 8, 32, 10

np.random.seed(12345)
xb = np.random.random((nb, d)).astype('float32')
xq = np.random.random((nq, d)).astype('float32')
# L2 normalization (standard preprocessing for the IP metric)
xb /= np.linalg.norm(xb, axis=1, keepdims=True).clip(min=1)
xq /= np.linalg.norm(xq, axis=1, keepdims=True).clip(min=1)

# ---- 1. OPQ training + transformation (NPU) ----
res = faiss.StandardNpuResources()
opq = faiss.NpuOPQMatrix(res, d, M)
opq.niter = 3
opq.train(xb)
xb_t = np.ascontiguousarray(opq.apply_py(xb))
xq_t = np.ascontiguousarray(opq.apply_py(xq))
print(f"OPQ transformation complete: xb_t={xb_t.shape}, xq_t={xq_t.shape}")

# ---- 2. NPU IVFPQ training + adding + search ----
config = faiss.NpuIndexIVFPQConfig()
config.useNpuTrain = True
config.useFloat16LookupTables = True
config.device = 0

npu_idx = faiss.NpuIndexIVFPQ(res, d, nlist, M, nbits, faiss.METRIC_INNER_PRODUCT, False, config)
npu_idx.train(xb_t)
npu_idx.add(xb_t)
npu_idx.nprobe = nprobe

D, I = npu_idx.search(xq_t, k)
print(f"NPU search complete. Valid results: {(I >= 0).sum()} / {I.size}")
```

---

## 5 NPU-Specific Features

| Feature | Description |
| --- | --- |
| Automatic device setup | The `device` configuration item. `train`/`apply` automatically sets the device context with `DeviceScope` internally, and you do not need to call `setCurrentDevice` manually. |
| Resource ownership | The constructor accepts an `NpuResourcesProvider*` and holds it with `shared_ptr` internally. The resource lifecycle is bound to the transform object, and the caller does not need to keep the resources alive (same as `NpuIndexIVFPQ`). |
| Automatic synchronization | Each NPU operator (GEMM/SVD/distance) runs `aclrtSynchronizeStream` internally. `train`/`apply` return only after the operations complete. Therefore, you do not need to synchronize manually when measuring time. |
| NPU operator acceleration | The projection/rotation GEMM (`aclnnMm`), SVD (`aclnnSvd`), and subspace distance (NPU custom operators) all run on the NPU. |
| CPU interface compatibility | It inherits the CPU `faiss::OPQMatrix`. Callers that hold an `OPQMatrix*` (for example, `IndexPreTransform`) can use it directly. |

---

## 6 Performance and Accuracy Benchmarks

The project provides IVFPQ test scripts that compare the CPU and NPU OPQ implementations in terms of training time, rotation time, and rotation matrix consistency:

| Script | Description |
| --- | --- |
| `faiss/npu/test/scripts/test_ivfpq_accuracy.py` | Accuracy script that compares how closely the rotation matrices of the CPU and NPU OPQ match |
| `faiss/npu/test/scripts/test_ivfpq_performance.py` | Performance script that compares the training time and rotation time of the CPU and NPU OPQ |

**Example commands:**

```bash
# Accuracy test
python test_ivfpq_accuracy.py --opq --opq-niter 1
# Performance test
python test_ivfpq_performance.py --opq --opq-niter 50
```

### 6.1 Rotation Matrix Consistency

**Error definition**: `maxRelDiff = max(|a_cpu - a_npu| / (1 + |a_cpu|))`. The extra 1 in the denominator prevents elements close to 0 in rotation matrix A from inflating the relative error. This definition is consistent with the test scripts and `TestNpuOPQ.cpp`.

**Scope of the threshold**: The `maxRelDiff < 1e-2` criterion applies only to the parameter combination used in the example in Section 7 (`d=128, nb=10000, M=8, niter=1, niter_pq_0=1`, which measures about 1.8e-3). The CPU and NPU OPQ do not guarantee element-wise identical rotation matrices: the deviation grows with the input dimension `d`, the number of training samples `nb`, and the iteration counts `niter`/`niter_pq_0` (for example, about 1e-1 at `d=1024, nb=100000, niter=3`). Repeated runs with the same parameters produce bit-identical results — a systematic difference rather than random noise, caused by the different numerical implementations of K-means distance computation, accumulation, and SVD on the two sides. The rotation matrix consistency reflects only numerical differences in the training path, not the retrieval quality; evaluate it together with the actual recall.

---

## 7 Complete Usage Example (CPU Comparison)

Verify that the training results of the NPU OPQ and CPU OPQ are consistent:

```python
import faiss
import numpy as np

d, nb = 128, 10000
M = 8
np.random.seed(12345)
xb = np.random.random((nb, d)).astype('float32')

# ---- CPU training ----
copq = faiss.OPQMatrix(d, M)
copq.niter = 1
copq.niter_pq_0 = 1
copq.train(xb)

# ---- NPU training ----
res = faiss.StandardNpuResources()
nopq = faiss.NpuOPQMatrix(res, d, M)
nopq.niter = 1
nopq.niter_pq_0 = 1
nopq.train(xb)

# ---- Compare rotation matrix A (d2 x d) ----
a_cpu = np.asarray(faiss.vector_to_array(copq.A), dtype=np.float64)
a_npu = np.asarray(faiss.vector_to_array(nopq.A), dtype=np.float64)
dabs = np.abs(a_cpu - a_npu)
max_rel = (dabs / (1.0 + np.abs(a_cpu))).max()
print(f"Rotation matrix A: maxAbsDiff={dabs.max():.8f}, maxRelDiff={max_rel:.8f}")
print(f"Reference threshold: maxRelDiff < 1e-2")
```
