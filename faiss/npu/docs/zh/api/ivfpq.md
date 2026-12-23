# IVFPQ 索引 API 文档

## 概述

IVFPQ（Inverted File with Product Quantization）是一种结合了 IVF（倒排文件）和 PQ（乘积量化）的索引结构，适用于大规模高维向量的近似最近邻搜索。NPU 版本的 IVFPQ 在保留原版 Faiss API 的基础上，将核心计算装载到昇腾 NPU 上执行，并支持多卡分片/副本两种并行策略。

---

## 一、配置参数：`NpuIndexIVFPQConfig`

### 完整参数列表

| 参数名 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| **设备与多卡** ||||
| `device` | `int` | `0` | 主设备 ID |
| `deviceList` | `vector<int32_t>` | `{}` | 多卡设备列表，空列表回退为 `{device}`。支持多卡分片/副本 |
| `replicateData` | `bool` | `false` | `false`=分片模式（倒排列表按 list 分片到各设备）；`true`=全副本模式（每设备持有完整倒排列表，查询切分并行） |
| **IVF 通用** ||||
| `memorySpace` | `MemorySpace` | `Device` | 数据存储空间（`Device`/`Unified`） |
| `indicesOptions` | `IndicesOptions` | `INDICES_64_BIT` | 倒排列表中索引 ID 的位宽/存储方式 |
| `allowCpuCoarseQuantizer` | `bool` | `false` | 粗量化器是否允许 CPU 回退 |
| **PQ 计算** ||||
| `useFloat16LookupTables` | `bool` | `false` | PQ 距离表使用 float16，减少显存和带宽 |
| `usePrecomputedTables` | `bool` | `false` | 预计算距离表模式（当前为 stub） |
| `interleavedLayout` | `bool` | `false` | 交错布局（当前为 stub） |
| `useMMCodeDistance` | `bool` | `false` | GEMM 距离计算（调试用） |
| **NPU 训练** ||||
| `useNpuTrain` | `bool` | `false` | 是否在 NPU 上训练（false=CPU 训练） |
| `cp` | `ClusteringParameters` | — | 粗量化器聚类参数（含 `max_points_per_centroid`，控制每个质心的训练采样上限） |
| `copyFromBuildHostIdMap` | `bool` | `false` | 拷贝 CPU 索引时是否建立 host 端 ID 映射表 |
| `maintainHostIdMap` | `bool` | `false` | `add` 时是否维护 host 端 ID 映射表；纯检索场景可关闭以降低开销 |

### Python 示例

```python
import faiss

# 单卡配置
config = faiss.NpuIndexIVFPQConfig()
config.device = 0
config.useFloat16LookupTables = True

# 多卡分片配置（默认）
config = faiss.NpuIndexIVFPQConfig()
config.deviceList = [1, 2]
config.replicateData = False          # 分片模式
config.useFloat16LookupTables = True

# 多卡副本配置
config = faiss.NpuIndexIVFPQConfig()
config.deviceList = [1, 2]
config.replicateData = True           # 全副本模式
config.useFloat16LookupTables = True

# NPU 训练配置
config = faiss.NpuIndexIVFPQConfig()
config.useNpuTrain = True
config.useFloat16LookupTables = True
config.cp.niter = 25
config.cp.spherical = True
config.cp.max_points_per_centroid = nb
```

---

## 二、构造方法

### 2.1 从 CPU IndexIVFPQ 构造

从已训练的 CPU `IndexIVFPQ` 拷贝数据到 NPU。

```cpp
NpuIndexIVFPQ(NpuResourcesProvider* provider,
              const faiss::IndexIVFPQ* index,
              NpuIndexIVFPQConfig config = NpuIndexIVFPQConfig());
```

**Python 示例：**

```python
import faiss
import numpy as np

# 1. 准备 CPU 索引
d, nb, nq = 128, 50000, 64
nlist, M, nbits = 1024, 4, 8
xb = np.random.random((nb, d)).astype('float32')

quantizer = faiss.IndexFlatL2(d)
cpu_idx = faiss.IndexIVFPQ(quantizer, d, nlist, M, nbits)
cpu_idx.train(xb)
cpu_idx.add(xb)

# 2. 创建 NPU 资源
res = faiss.StandardNpuResources()

# 3. 构造 NPU 索引（单卡）
config = faiss.NpuIndexIVFPQConfig()
config.device = 0
config.useFloat16LookupTables = True
npu_idx = faiss.NpuIndexIVFPQ(res, cpu_idx, config)

# 或使用内置的多卡构造（双卡分片）
config = faiss.NpuIndexIVFPQConfig()
config.deviceList = [1, 2]
npu_idx = faiss.NpuIndexIVFPQ(res, cpu_idx, config)
```

### 2.2 空构造（Flat 粗量化器）

使用空的 Flat 粗量化器构造，需要后续调用 `train()`。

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

**Python 示例：**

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

### 2.3 指定粗量化器构造

使用用户提供的粗量化器构造。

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

**Python 示例：**

```python
d, nlist, M, nbits = 128, 1024, 4, 8
res = faiss.StandardNpuResources()

# 使用用户自己的粗量化器
coarse_quantizer = faiss.IndexFlatL2(d)

config = faiss.NpuIndexIVFPQConfig()
config.device = 0

npu_idx = faiss.NpuIndexIVFPQ(res, coarse_quantizer, d, nlist, M, nbits,
                               faiss.METRIC_L2, False, config)
```

---

## 三、核心方法

### 3.1 训练：`train()`

训练粗量化器和 PQ 码本。

```cpp
void train(idx_t n, const float* x) override;
```

**Python 示例：**

```python
# NPU 训练（config.useNpuTrain = True）
config = faiss.NpuIndexIVFPQConfig()
config.useNpuTrain = True
config.cp.niter = 25
config.cp.spherical = True

npu_idx = faiss.NpuIndexIVFPQ(res, d, nlist, M, nbits, faiss.METRIC_L2, False, config)
npu_idx.train(xb)

# CPU 训练（config.useNpuTrain = False 或不设置，默认走 CPU）
config = faiss.NpuIndexIVFPQConfig()
npu_idx = faiss.NpuIndexIVFPQ(res, d, nlist, M, nbits, faiss.METRIC_L2, False, config)
npu_idx.train(xb)          # 训练在 CPU 上执行
```

#### 粗量化器与 PQ 子量化器的详细参数配置

实际使用中，粗量化器 (`cp`) 和 PQ 子量化器 (`pq.cp`) 可分别配置。以下是一个完整的训练参数配置：

```python
config = faiss.NpuIndexIVFPQConfig()
config.useNpuTrain = True
config.allowCpuCoarseQuantizer = True

# 粗量化器（粗聚类）参数
config.cp.spherical = True
config.cp.niter = 25
config.cp.seed = 1234
config.cp.nredo = 1
```

### 3.2 添加向量：`add()` / `add_with_ids()`

将向量添加到索引的倒排列表中。

```cpp
void add(idx_t n, const float* x) override;
void add_with_ids(idx_t n, const float* x, const idx_t* ids) override;
```

**Python 示例：**

```python
# 自动 ID
npu_idx.add(xb)
print(f"ntotal = {npu_idx.ntotal}")

# 指定 ID
ids = np.arange(nb, dtype=np.int64) + 10000
npu_idx.add_with_ids(xb, ids)
```

### 3.3 搜索：`search()`

执行最近邻搜索（继承自基类）。内部调用 `searchImpl_`，根据多卡配置走分片/副本路径。

```cpp
// 继承自 Index 基类
void search(idx_t n, const float* x, idx_t k,
            float* distances, idx_t* labels) const;
```

`k` 必须 > 0；即使 `n == 0`，`k <= 0` 也会抛异常。

**Python 示例：**

```python
nq = 64
xq = np.random.random((nq, d)).astype('float32')
k = 10

npu_idx.nprobe = 32
D, I = npu_idx.search(xq, k)
```

### 3.4 预分配搜索：`search_preassigned()`

跳过粗量化阶段（L1），直接使用预先计算好的粗聚类结果执行 L2+L3 搜索。

```cpp
void search_preassigned(
    idx_t n, const float* x, idx_t k,
    const idx_t* assign, const float* centroid_dis,
    float* distances, idx_t* labels,
    bool store_pairs,
    const SearchParametersIVF* params = nullptr,
    IndexIVFStats* stats = nullptr) const override;
```

`k` 必须 > 0；即使 `n == 0`，`k <= 0` 也会抛异常。

**Python 示例：**

```python
# 此接口通常不直接从 Python 调用，
# 由 searchImpl_ 内部使用。自定义搜索流程时使用：
nprobe = 32

# 使用 NPU 索引内部的粗量化器预先计算粗聚类
# （确保质心与 NPU 索引一致）
quantizer = cpu_idx.quantizer
coarse_dis, coarse_idx = quantizer.search(xq, nprobe)

# 直接走 L2+L3，返回 (距离, 索引)
D_out, I_out = npu_idx.search_preassigned(
    xq, k, coarse_idx, coarse_dis)
```

---

## 四、数据拷贝

从 CPU 索引拷贝到 NPU 时，残差模式由源 CPU 索引的 `by_residual` 决定；残差模式支持 `METRIC_L2` 和 `METRIC_INNER_PRODUCT`。

### 4.1 从 CPU 拷贝：`copyFrom()`

将 CPU `IndexIVFPQ` 的全部数据拷贝到 NPU。

```cpp
void copyFrom(const faiss::IndexIVFPQ* index);
```

**Python 示例：**

```python
# 方式一：构造时自动拷贝
npu_idx = faiss.NpuIndexIVFPQ(res, cpu_idx, config)

# 方式二：构造空对象后手动拷贝（需先构造空对象）
npu_idx.copyFrom(cpu_idx)
```

### 4.2 拷贝到 CPU：`copyTo()`

将 NPU 索引数据拷贝到 CPU `IndexIVFPQ`。

```cpp
void copyTo(faiss::IndexIVFPQ* index) const;
```

**Python 示例：**

```python
# 构造目标 CPU 索引（copyTo 会覆盖其全部内容）
quantizer = faiss.IndexFlatL2(d)
cpu_clone = faiss.IndexIVFPQ(quantizer, d, nlist, M, nbits)
npu_idx.copyTo(cpu_clone)
```

### 4.3 使用 cloner 工具：`index_cpu_to_npu()` / `index_npu_to_cpu()`

除了直接构造，还可以通过 cloner 工具进行 CPU ↔ NPU 的索引转换。此方式使用 `NpuClonerOptions` 控制转换参数，返回通用的 `Index` 指针。

```cpp
// CPU -> 单 NPU
faiss::Index* index_cpu_to_npu(
    NpuResourcesProvider* provider,
    int device,
    const faiss::Index* index,
    const NpuClonerOptions* options = nullptr);

// NPU -> CPU
faiss::Index* index_npu_to_cpu(const faiss::Index* index);
```

#### `NpuClonerOptions` 参数

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `storageType` | `int` | `0` | Flat 索引存储类型：`0`=Float16, `1`=Int8 |
| `verbose` | `bool` | `false` | 是否打印详细日志 |
| `useFloat16` | `bool` | `true` | IVFPQ 是否使用 float16 距离表 |
| `indicesOptions` | `int` | `0` | 索引存储方式 |
| `reserveVecs` | `idx_t` | `0` | 预留向量数 |

**Python 示例：**

```python
res = faiss.StandardNpuResources()
opts = faiss.NpuClonerOptions()
opts.useFloat16 = True

npu_idx = faiss.index_cpu_to_npu(res, 0, cpu_idx, opts)
npu_idx.nprobe = 32
D, I = npu_idx.search(xq, k)
```

---

## 五、多卡克隆工具：`index_cpu_to_npu_multiple()`

通过多卡 cloner 从 CPU 索引创建多卡 NPU 索引，受 `shard` 参数控制分卡策略。

```cpp
// NPU 特有
faiss::Index* index_cpu_to_npu_multiple(
    std::vector<NpuResourcesProvider*>& providers,
    std::vector<int>& devices,
    const faiss::Index* index,
    const NpuMultipleClonerOptions* options = nullptr);
```

### `NpuMultipleClonerOptions` 参数

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `shard` | `bool` | `false` | `false`=副本模式（每设备持有完整副本）；`true`=分片模式（倒排列表按 list 分片到各设备） |
| `shard_type` | `int` | `1` | 分片方式（保留字段） |
| `useFloat16` | `bool` | `true` | 是否使用 float16 距离表 |
| `indicesOptions` | `int` | `0` | 索引存储方式 |
| `reserveVecs` | `idx_t` | `0` | 预留向量数 |
| `verbose` | `bool` | `false` | 是否打印详细日志 |

**Python 示例：**

```python
import faiss

# CPU 训练
cpu_idx = train_cpu_index(xb)

# 资源准备
vres = faiss.NpuResourcesVector()
vdev = faiss.Int32Vector()
res = faiss.StandardNpuResources()
for d in [1, 2]:
    vres.push_back(res)
    vdev.push_back(d)

# 副本模式（shard=False，返回 IndexReplicas 内含多个 NpuIndexIVFPQ）
co = faiss.NpuMultipleClonerOptions()
co.shard = False
co.useFloat16 = True
co.verbose = True
npu_replica = faiss.index_cpu_to_npu_multiple(vres, vdev, cpu_idx, co)

# 搜索接口一致
npu_replica.nprobe = 32
D, I = npu_replica.search(xq, k)
```

---

## 六、配置查询方法

| 方法 | 返回值 | 说明 |
|---|---|---|
| `getDeviceList()` | `const vector<int>&` | 返回设备列表 |
| `getNumSubQuantizers()` | `int` | 返回 PQ 子量化器数量（= `M`） |
| `getBitsPerCode()` | `int` | 返回每个 PQ 码的比特数 |
| `getCentroidsPerSubQuantizer()` | `int` | 返回每个子量化器质心数（= 2^nbits） |
| `getCodeSize()` | `size_t` | 返回每个编码向量的字节数（= M） |
| `getPrecomputedCodes()` | `bool` | 返回是否启用预计算表 |
| `getListLength(listId)` | `idx_t` | 返回指定 list 的向量数（跨设备汇总） |
| `getNpuData()` | `const IVFPQ*` | 返回底层 impl 指针 |

**Python 示例：**

```python
print(f"设备列表: {[npu_idx.getDeviceList().at(i) for i in range(npu_idx.getDeviceList().size())]}")
print(f"子量化器数: {npu_idx.getNumSubQuantizers()}")
print(f"每码比特: {npu_idx.getBitsPerCode()}")
print(f"每向量字节: {npu_idx.getCodeSize()}")
print(f"list 0 长度: {npu_idx.getListLength(0)}")
```

---

## 七、维护方法

| 方法 | 说明 |
|---|---|
| `reserveMemory(numVecs)` | 预留倒排列表内存 |
| `reclaimMemory()` | 回收多余内存至精确用量，返回回收字节数 |
| `reset()` | 清空所有倒排列表但保留质心 |
| `updateQuantizer()` | 粗量化器变更后同步到设备 |
| `setPrecomputedCodes(enable)` | 启用/禁用预计算模式 |

**Python 示例：**

```python
# 预留内存
npu_idx.reserveMemory(100000)

# 回收内存
reclaimed = npu_idx.reclaimMemory()
print(f"回收了 {reclaimed} 字节")

# 重置（清空数据，保留索引结构）
npu_idx.reset()

# 更新粗量化器
npu_idx.updateQuantizer()
```

---

## 八、完整使用示例

以下示例展示 CPU 训练 → NPU 构造 → 搜索 → 精度对比的完整流程。

```python
import faiss
import numpy as np

# ---- 参数 ----
d, nb, nq = 128, 50000, 64
nlist, M, nbits, nprobe, k = 1024, 4, 8, 32, 10
metric_type = faiss.METRIC_INNER_PRODUCT

# ---- 数据 ----
np.random.seed(12345)
xb = np.random.random((nb, d)).astype('float32')
xq = np.random.random((nq, d)).astype('float32')
# L2 归一化（IP 度量标准预处理）
xb /= np.linalg.norm(xb, axis=1, keepdims=True).clip(min=1)
xq /= np.linalg.norm(xq, axis=1, keepdims=True).clip(min=1)

# ---- CPU 训练 + 添加 ----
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

# CPU 参考结果
cpu_D, cpu_I = cpu_idx.search(xq, k)
print(f"CPU 搜索完成, 有效结果: {(cpu_I >= 0).sum()} / {cpu_I.size}")

# ---- NPU 构造（使用 index_cpu_to_npu）----
res = faiss.StandardNpuResources()
opts = faiss.NpuClonerOptions()
npu_idx = faiss.index_cpu_to_npu(res, 0, cpu_idx, opts)
npu_idx.nprobe = nprobe

# NPU 搜索
npu_D, npu_I = npu_idx.search(xq, k)
print(f"NPU 搜索完成, 有效结果: {(npu_I >= 0).sum()} / {npu_I.size}")

# ---- 精度对比 ----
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
print(f"逐位 ID 匹配:  {id_matches}/{total} ({id_matches/total*100:.2f}%)")
print(f"Set ID 匹配:   {id_set_matches}/{total} ({id_set_matches/total*100:.2f}%)")
print(f"距离精度:      {dist_ok}/{total} ({dist_ok/total*100:.2f}%)")
```

---

## 九、NPU 特有功能一览

| 功能 | 对应参数 | 说明 |
|---|---|---|
| 多卡分片 | `deviceList` + `replicateData=false` | 倒排列表按 list 贪心分片，跨设备并行搜索后 merge |
| 多卡副本 | `deviceList` + `replicateData=true` | 每设备全量数据，查询切分到各设备并行，无需 merge |
| NPU 训练 | `useNpuTrain=true` | 粗聚类 + PQ 码本在 NPU 上执行，多训练设备自动启用分布式训练 |
| 训练采样控制 | `cp.max_points_per_centroid` | 控制训练数据采样量（与 CPU `ClusteringParameters` 一致），适配大规模 nlist 场景 |
| 延迟 ID 映射 | `copyFromBuildHostIdMap=false` | 大索引加载时跳过 host ID 表构建，提升加载速度 |
