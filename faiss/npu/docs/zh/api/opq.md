# OPQ 预处理 API 文档

## 概述

OPQ（Optimized Product Quantization）是一种向量预变换技术，通过训练一个旋转矩阵，将原始向量旋转后再进行乘积量化，以减小各子空间之间的方差相关性，从而提升 PQ/IVFPQ 的检索精度。NPU 版本的 OPQ（`NpuOPQMatrix`）在保留原版 Faiss `OPQMatrix` API 的基础上，将旋转矩阵的训练（GEMM / SVD / 子空间 K-means）与数据变换（GEMM）装载到昇腾 NPU 上执行，可作为 `IndexPreTransform` / `IndexIVFPQ` 的前置变换使用。

NPU OPQ 的训练流程与 CPU 版本对齐，外层迭代 `niter` 轮，每轮包含：

```text
for iter in 0..niter:
    xproj = xtrain @ rotation^T           (GEMM, aclnnMm)
    PQ 训练 = 每个子空间的 K-means          (NPU 距离/argmin 算子)
    pq_recons = decode(encode(xproj))     (host, 轻量)
    xxr = pq_recons^T @ xtrain            (GEMM, aclnnMm)
    SVD(xxr) -> U, V                      (aclnnSvd)
    rotation = V @ U^T                    (GEMM, aclnnMm)
```

---

## 一、构造方法

与 `NpuIndexIVFPQ` 一致，构造函数接收 `NpuResourcesProvider*`（Python 侧传 `StandardNpuResources`），内部以 `shared_ptr` 持有资源所有权，资源生命周期与变换对象绑定，调用端无需额外保活。

```cpp
NpuOPQMatrix(NpuResourcesProvider* provider,
             int d,
             int M,
             int d2 = -1);
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `provider` | `NpuResourcesProvider*` | NPU 资源提供者（如 `StandardNpuResources`） |
| `d` | `int` | 输入维度（d_in） |
| `M` | `int` | 子量化器个数（须整除 d2；`d2=-1` 时即须整除 d） |
| `d2` | `int` | 输出维度（d_out）；`-1`（默认）等于 `d`。支持 `d2 < d`（降维）与 `d2 > d`（输入补零到 d2） |

**Python 示例：**

```python
import faiss

d, M = 128, 8

res = faiss.StandardNpuResources()

# d2 默认 -1 -> d=128
opq = faiss.NpuOPQMatrix(res, d, M)

# 指定输出维度（降维到 64）
opq = faiss.NpuOPQMatrix(res, d, M, 64)
```

---

## 二、训练参数（公开成员）

`NpuOPQMatrix` 继承自 CPU `faiss::OPQMatrix`，以下公开成员可直接在构造后修改（Python 侧为属性赋值）：

| 参数名 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `device` | `int` | `0` | NPU 设备号。`train`/`apply` 内部会自动设置设备上下文（`DeviceScope`） |
| `M` | `int` | — | 子量化器个数（构造时传入，也可后续修改，`train` 前同步到内部实现） |
| `niter` | `int` | `50` | OPQ 外层训练迭代次数 |
| `niter_pq_0` | `int` | `40` | 首个外层迭代的 PQ K-means 迭代次数 |
| `niter_pq` | `int` | `4` | 后续外层迭代的 PQ K-means 迭代次数 |
| `max_train_points` | `int` | `65536`（256²） | 训练点采样上限，超过时按 `max_train_points` 均匀采样（CPU/NPU 行为一致） |
| `verbose` | `bool` | `false` | 是否打印训练进度日志 |
| `is_trained` | `bool` | `false` | 是否已训练（`train` 成功后为 `true`） |
| `A` | `vector<float>` | 空 | 训练后的旋转矩阵（d2 × d，行主序） |

**Python 示例：**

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

## 三、训练与变换方法

### 3.1 训练：`train(n, x)`

训练 OPQ 旋转矩阵，结果存入公开成员 `A`。`train` 内部自动设置设备上下文，并对每个 NPU 算子（GEMM/SVD/距离）执行 `aclrtSynchronizeStream` 同步，返回时训练已完成，调用端无需手动同步。

```cpp
void train(idx_t n, const float* x);   // x: n * d (float32, 行主序, host)
```

**Python 示例：**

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

### 3.2 变换：`apply_noalloc(n, x, xt)` / `apply_py(x)`

对数据施加旋转：`xt (n × d2) = x (n × d) @ A^T`。

```cpp
void apply_noalloc(idx_t n, const float* x, float* xt) const;
```

**Python 示例：**

```python
# apply_py: 输入 (n, d) -> 输出 (n, d2)
xt = opq.apply_py(xb)
print(f"变换后形状: {xt.shape}")       # (nb, 128)
```

---

## 四、与 IVFPQ 搭配使用

OPQ 通常作为 IVFPQ 的前置变换：先用 OPQ 训练并变换底库/查询，再喂给 `NpuIndexIVFPQ`（OPQ 的 M 建议与 IVFPQ 的 M 保持一致）。

```python
import faiss
import numpy as np

d, nb, nq = 128, 50000, 64
nlist, M, nbits, nprobe, k = 1024, 8, 8, 32, 10

np.random.seed(12345)
xb = np.random.random((nb, d)).astype('float32')
xq = np.random.random((nq, d)).astype('float32')
# L2 归一化（IP 度量标准预处理）
xb /= np.linalg.norm(xb, axis=1, keepdims=True).clip(min=1)
xq /= np.linalg.norm(xq, axis=1, keepdims=True).clip(min=1)

# ---- 1. OPQ 训练 + 变换 (NPU) ----
res = faiss.StandardNpuResources()
opq = faiss.NpuOPQMatrix(res, d, M)
opq.niter = 3
opq.train(xb)
xb_t = np.ascontiguousarray(opq.apply_py(xb))
xq_t = np.ascontiguousarray(opq.apply_py(xq))
print(f"OPQ 变换完成: xb_t={xb_t.shape}, xq_t={xq_t.shape}")

# ---- 2. NPU IVFPQ 训练 + 添加 + 搜索 ----
config = faiss.NpuIndexIVFPQConfig()
config.useNpuTrain = True
config.useFloat16LookupTables = True
config.device = 0

npu_idx = faiss.NpuIndexIVFPQ(res, d, nlist, M, nbits, faiss.METRIC_INNER_PRODUCT, False, config)
npu_idx.train(xb_t)
npu_idx.add(xb_t)
npu_idx.nprobe = nprobe

D, I = npu_idx.search(xq_t, k)
print(f"NPU 搜索完成, 有效结果: {(I >= 0).sum()} / {I.size}")
```

---

## 五、NPU 特有功能一览

| 功能 | 说明 |
| --- | --- |
| 设备自动设置 | `device` 配置项；`train`/`apply` 内部用 `DeviceScope` 自动设置设备上下文，调用端无需手动 `setCurrentDevice` |
| 资源所有权 | 构造接收 `NpuResourcesProvider*`，内部以 `shared_ptr` 持有，资源生命周期与变换对象绑定，调用端无需保活（与 `NpuIndexIVFPQ` 一致） |
| 自动同步 | 每个 NPU 算子（GEMM/SVD/距离）内部 `aclrtSynchronizeStream`，`train`/`apply` 返回即完成，调用端计时无需手动同步 |
| NPU 算子加速 | 投影/旋转 GEMM（`aclnnMm`）、SVD（`aclnnSvd`）、子空间距离（NPU 自定义算子）均在 NPU 上执行 |
| CPU 接口兼容 | 继承 CPU `faiss::OPQMatrix`，持有 `OPQMatrix*` 的调用方（如 `IndexPreTransform`）可直接使用 |

---

## 六、性能与精度基准

项目提供 IVFPQ 测试脚本，对比 CPU 与 NPU OPQ 的训练耗时、旋转耗时与旋转矩阵匹配度：

| 脚本 | 说明 |
| --- | --- |
| `faiss/npu/test/scripts/test_ivfpq_accuracy.py` | 精度脚本：对比 CPU/NPU OPQ 旋转矩阵匹配度 |
| `faiss/npu/test/scripts/test_ivfpq_performance.py` | 性能脚本：对比 CPU/NPU OPQ 训练耗时与旋转耗时 |

**执行示例：**

```bash
# 精度测试
python test_ivfpq_accuracy.py --opq --opq-niter 1
# 性能测试
python test_ivfpq_performance.py --opq --opq-niter 50
```

### 6.1 旋转矩阵一致性说明

**误差定义**：`maxRelDiff = max(|a_cpu - a_npu| / (1 + |a_cpu|))`。分母额外加 1，避免旋转矩阵 A 中接近 0 的元素放大相对误差；该定义与测试脚本及 `TestNpuOPQ.cpp` 保持一致。

**阈值适用条件**：`maxRelDiff < 1e-2` 仅适用于第七章示例的参数组合（`d=128, nb=10000, M=8, niter=1, niter_pq_0=1`，该组合实测约 1.8e-3）。CPU 与 NPU 的 OPQ 不保证旋转矩阵逐元素一致：偏差随输入维度 `d`、训练样本量 `nb`、迭代次数 `niter` / `niter_pq_0` 的增大而放大（如 `d=1024, nb=100000, niter=3` 时实测约 1e-1 量级）。同参数重复运行结果逐位一致，属系统性差异而非随机抖动，源于两侧 K-means 距离计算、累加与 SVD 的数值实现不同。旋转矩阵一致性仅反映训练路径的数值差异，不代表检索效果，请结合实际召回率评估使用。

---

## 七、完整使用示例（CPU 对比）

验证 NPU OPQ 与 CPU OPQ 训练结果一致性：

```python
import faiss
import numpy as np

d, nb = 128, 10000
M = 8
np.random.seed(12345)
xb = np.random.random((nb, d)).astype('float32')

# ---- CPU 训练 ----
copq = faiss.OPQMatrix(d, M)
copq.niter = 1
copq.niter_pq_0 = 1
copq.train(xb)

# ---- NPU 训练 ----
res = faiss.StandardNpuResources()
nopq = faiss.NpuOPQMatrix(res, d, M)
nopq.niter = 1
nopq.niter_pq_0 = 1
nopq.train(xb)

# ---- 对比旋转矩阵 A (d2 x d) ----
a_cpu = np.asarray(faiss.vector_to_array(copq.A), dtype=np.float64)
a_npu = np.asarray(faiss.vector_to_array(nopq.A), dtype=np.float64)
dabs = np.abs(a_cpu - a_npu)
max_rel = (dabs / (1.0 + np.abs(a_cpu))).max()
print(f"旋转矩阵 A: maxAbsDiff={dabs.max():.8f}, maxRelDiff={max_rel:.8f}")
print(f"参考阈值: maxRelDiff < 1e-2")
```
