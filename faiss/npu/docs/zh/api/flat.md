# Flat 索引 API 文档

## 概述

Flat（暴力检索 / IndexFlat）对底库向量逐条计算距离并选取 TopK，精度高、实现简单，适合中小规模精确检索或作为其它索引的粗量化器。NPU 版 Flat 在保留 Faiss `Index` 接口的基础上，将距离计算与 TopK 选择卸载到昇腾 NPU，支持 **FP16（默认）** 与 **INT8** 两种存储/计算路径，以及 **L2** 与 **内积（IP）** 两种度量。

Flat **无需训练**（`train()` 为空操作）；当前实现 **不支持 `add_with_ids()`**（无 ID 映射存储）。

---

## 一、配置参数：`NpuIndexFlatConfig`

`NpuIndexFlatConfig` 继承自 `NpuIndexConfig`，Flat 专用字段如下。

### 完整参数列表

| 参数名 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `device` | `int` | `0` | NPU 设备 ID（与 `ASCEND_RT_VISIBLE_DEVICES` 映射后的逻辑卡号一致） |
| `storageType` | `NpuFlatStorageType` | `NpuFlatStorageFloat16` | 底库向量在 Device 侧的存储精度：`Float16` / `Int8` |
| `memorySpace` | `MemorySpace` | `Device` | 向量存储空间；当前 NPU 实现仅支持 `Device` |

### `NpuFlatStorageType` 枚举

| 枚举值 | Python 常量 | 说明 |
|---|---|---|
| `NpuFlatStorageFloat16` | `faiss.NpuFlatStorageFloat16` | 默认；add/search 使用 float32 输入，Device 侧以 fp16 存储与计算 |
| `NpuFlatStorageInt8` | `faiss.NpuFlatStorageInt8` | INT8 底库；需传入 `int8` 数组或调用 `add_ex` / `search_ex` |

### Python 示例

```python
import faiss

# FP16 L2（默认）
config = faiss.NpuIndexFlatConfig()
config.device = 0

# INT8 存储（add/search 使用 int8 数组）
config = faiss.NpuIndexFlatConfig()
config.device = 0
config.storageType = faiss.NpuFlatStorageInt8
```

---

## 二、构造方法

Flat 提供通用类 `NpuIndexFlat` 及便捷子类 `NpuIndexFlatL2` / `NpuIndexFlatIP`（固定度量类型）。

### 2.1 从 CPU `IndexFlat` 构造

将已填充数据的 CPU Flat 索引拷贝到 NPU。

```cpp
NpuIndexFlat(NpuResourcesProvider* provider,
             const faiss::IndexFlat* index,
             NpuIndexFlatConfig config = NpuIndexFlatConfig());
```

**Python 示例：**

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

### 2.2 空构造

创建空索引，随后 `add()` 写入底库。

```cpp
NpuIndexFlat(NpuResourcesProvider* provider,
             int dims,
             MetricType metric,
             NpuIndexFlatConfig config = NpuIndexFlatConfig());
```

**Python 示例（L2）：**

```python
d = 512
res = faiss.StandardNpuResources()
config = faiss.NpuIndexFlatConfig()
config.device = 0

npu_idx = faiss.NpuIndexFlatL2(res, d, config)
# 等价：faiss.NpuIndexFlat(res, d, faiss.METRIC_L2, config)
```

**Python 示例（内积 IP）：**

```python
npu_idx = faiss.NpuIndexFlatIP(res, d, config)
```

### 2.3 使用 `index_cpu_to_npu` 克隆

可通过 cloner 将 CPU Flat 转为 NPU Flat。

```python
cpu_idx = faiss.IndexFlatIP(d)
cpu_idx.add(xb)

res = faiss.StandardNpuResources()
opts = faiss.NpuClonerOptions()
opts.storageType = 0   # 0=Float16, 1=Int8(不支持从 float CPU 克隆)
npu_idx = faiss.index_cpu_to_npu(res, 0, cpu_idx, opts)
```

> **注意**：`storageType=Int8` 时不能从 float 型 CPU `IndexFlat` 克隆；需直接构造 `NpuIndexFlat*` 并 `add` int8 数据。

---

## 三、核心方法

### 3.1 训练：`train()`

Flat 无需训练，调用为空操作。

```cpp
void train(idx_t n, const float* x) override;
```

```python
npu_idx.train(xb)   # 无效果，可省略
npu_idx.is_trained  # True
```

### 3.2 添加向量：`add()` / `add_ex()`

```cpp
void add(idx_t n, const float* x) override;
void add_ex(idx_t n, const void* x, NumericType numeric_type) override;
```

**Python 示例（FP16 路径）：**

```python
npu_idx.add(xb)
print(npu_idx.ntotal)
```

**Python 示例（INT8 路径）：**

```python
xb_i8 = xb.astype(np.int8)   # 或自行量化
npu_idx.add(xb_i8)           # Python 绑定对 int8 ndarray 自动走 add_ex
```

**不支持自定义 ID：**

```python
# 以下会抛异常 — Flat NPU 当前无 add_with_ids 存储
# npu_idx.add_with_ids(xb, ids)
```

### 3.3 搜索：`search()` / `search_ex()`

```cpp
void search(idx_t n, const float* x, idx_t k,
            float* distances, idx_t* labels,
            const SearchParameters* params = nullptr) const override;
void search_ex(idx_t n, const void* x, NumericType numeric_type, idx_t k,
               float* distances, idx_t* labels,
               const SearchParameters* params = nullptr) const override;
```

**Python 示例：**

```python
nq, k = 64, 10
xq = np.random.random((nq, d)).astype('float32')

D, I = npu_idx.search(xq, k)
print(D.shape, I.shape)   # (nq, k), (nq, k)
```

**IP 度量预处理建议：** 若使用内积且需要余弦相似度，请对 `xb` / `xq` 做 L2 归一化后再 `add` / `search`。

```python
xb /= np.linalg.norm(xb, axis=1, keepdims=True).clip(min=1)
xq /= np.linalg.norm(xq, axis=1, keepdims=True).clip(min=1)
```

**空索引检索：** 底库为空（`ntotal == 0`）时 `search()` / `search_ex()` 不抛异常，返回哨兵值：`labels` 填 `-1`，`distances` 按度量填极值（`METRIC_L2` 填 `FLT_MAX`，`METRIC_INNER_PRODUCT` 填 `-FLT_MAX`）。

**`k > ntotal` 时的槽位：** 前 `ntotal` 个槽位为有效结果，其余槽位 `labels` 为 `-1`，`distances` 按度量填极值（`METRIC_L2` 填 `FLT_MAX`，`METRIC_INNER_PRODUCT` 填 `-FLT_MAX`）。

**`k` 校验：** `k` 必须 > 0。即使 `n == 0`（空查询批次），`k <= 0` 也会抛异常。

### 3.4 向量重建：`reconstruct()` 系列

从 NPU 索引读回单条或批量向量到 Host。

```cpp
void reconstruct(idx_t key, float* out) const override;
void reconstruct_n(idx_t i0, idx_t n, float* out) const override;
void reconstruct_batch(idx_t n, const idx_t* keys, float* out) const override;
```

**Python 示例：**

```python
vec = npu_idx.reconstruct(0)                    # 返回 shape (d,) 的 float32 ndarray
batch = npu_idx.reconstruct_batch(np.array([0, 1, 2], dtype='int64'))
block = npu_idx.reconstruct_n(0, 3)           # 连续区间 [0, 3)
```

> Python 绑定会分配并返回 ndarray；若需复用缓冲区，也可传入可选参数 `x`：`npu_idx.reconstruct(0, x=vec)`。

### 3.5 重置：`reset()`

清空底库，保留维度与度量配置。内存随 `add()` 增长，随 `reset()` 释放。

```python
npu_idx.reset()
assert npu_idx.ntotal == 0
```

---

## 四、数据拷贝

### 4.1 从 CPU 拷贝：`copyFrom()`

```cpp
void copyFrom(const faiss::IndexFlat* index);
```

**Python 示例：**

```python
cpu_idx = faiss.IndexFlatL2(d)
cpu_idx.add(xb)

npu_idx = faiss.NpuIndexFlatL2(res, d, config)
npu_idx.copyFrom(cpu_idx)
```

### 4.2 拷贝到 CPU：`copyTo()`

```cpp
void copyTo(faiss::IndexFlat* index) const;
```

**Python 示例：**

```python
cpu_out = faiss.IndexFlatL2(d)
npu_idx.copyTo(cpu_out)
```

### 4.3 使用 cloner：`index_cpu_to_npu` / `index_npu_to_cpu`

```python
# CPU → NPU
npu_idx = faiss.index_cpu_to_npu(res, device_id, cpu_idx, opts)

# NPU → CPU
cpu_idx = faiss.index_npu_to_cpu(npu_idx)
```

---

## 五、多卡部署

Flat 支持通过 `index_cpu_to_npu_multiple` 将 CPU Flat 索引克隆到多张 NPU。`NpuMultipleClonerOptions.shard` 控制并行策略（默认 `False`）：

| `shard` | 模式 | 返回类型 | 说明 |
|---|---|---|---|
| `False`（默认） | **副本模式** | `IndexReplicas` | 每卡持有全量底库，提升检索吞吐 |
| `True` | **分片模式** | `IndexShards` | 底库按向量范围切分到各卡，扩大单索引容量 |

**Python 示例（副本模式，默认）：**

```python
vres = faiss.NpuResourcesVector()
vdev = faiss.Int32Vector()
res = faiss.StandardNpuResources()
for dev in [0, 1]:
    vres.push_back(res)
    vdev.push_back(dev)

co = faiss.NpuMultipleClonerOptions()
co.shard = False         # 副本模式（默认）
co.storageType = 0       # Float16

cpu_idx = faiss.IndexFlatL2(d)
cpu_idx.add(xb)

npu_replicas = faiss.index_cpu_to_npu_multiple(vres, vdev, cpu_idx, co)
D, I = npu_replicas.search(xq, k)
```

**Python 示例（分片模式）：**

```python
co = faiss.NpuMultipleClonerOptions()
co.shard = True          # 分片模式
co.storageType = 0

npu_shards = faiss.index_cpu_to_npu_multiple(vres, vdev, cpu_idx, co)
D, I = npu_shards.search(xq, k)
```

> Flat 多卡支持两种模式：`co.shard = False`（默认）为**副本模式**（`IndexReplicas`，每卡持有全量底库，提升检索吞吐）；`co.shard = True` 为**分片模式**（底库按向量切分到各卡，扩大单索引容量）。请确保各设备 ID 在环境中可用。

---

## 六、配置查询方法

| 方法 | 返回值 | 说明 |
|---|---|---|
| `getDevice()` | `int` | 索引所在 NPU 设备 ID |
| `getNumVecs()` | `size_t` | 底库向量条数（同 `ntotal`） |
| `getNpuData()` | `FlatIndex*` | 底层 FP 实现指针（C++ 扩展用） |
| `getMinPagingSize()` / `setMinPagingSize()` | `size_t` | 大数据量 add/search 时分页阈值 |
| `d` | `int` | 向量维度（Index 属性） |
| `ntotal` | `int` | 底库向量条数（Index 属性） |
| `is_trained` | `bool` | Flat 恒为 `True`（Index 属性） |
| `metric_type` | `int` | 度量类型，`METRIC_L2` 或 `METRIC_INNER_PRODUCT`（Index 属性） |

**Python 示例：**

```python
print(npu_idx.getDevice())
print(npu_idx.ntotal)
print(faiss.get_num_npus())
```

---

## 七、维护方法

| 方法 | 说明 |
|---|---|
| `reset()` | 清空所有向量，保留索引结构（见 [§3.5](#35-重置reset)） |

---

## 八、完整使用示例

以下示例展示 **CPU 参考 → NPU Flat 构造 → 搜索 → 结果校验** 的最小闭环，可直接保存为本地脚本运行。

```python
#!/usr/bin/env python3
"""Flat API 文档配套 smoke 示例 — 需在已安装 faiss-npu 的 NPU 环境运行。"""
import sys
import numpy as np
import faiss

def main():
    if faiss.get_num_npus() == 0:
        print("ERROR: 未检测到 NPU，请确认 CANN/驱动已加载")
        sys.exit(1)

    d, nb, nq, k = 128, 5000, 32, 10
    device = 0   # 若 export ASCEND_RT_VISIBLE_DEVICES=5，此处仍用 0

    np.random.seed(1234)
    xb = np.random.random((nb, d)).astype('float32')
    xq = np.random.random((nq, d)).astype('float32')

    # CPU 参考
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

    # 简单校验
    matches = sum(len(set(cpu_I[q]) & set(npu_I[q])) for q in range(nq))
    print(f"NPU ntotal={npu_idx.ntotal}, set-ID matches={matches}/{nq*k}")
    if matches < nq * k * 0.8:
        print("WARN: 匹配率偏低，请检查 fp16 数值误差")
        sys.exit(1)
    print("PREFLIGHT_OK flat smoke passed")

if __name__ == '__main__':
    main()
```

**运行方式（示例）：**

```bash
# 指定物理卡（仅本机/测试环境使用，勿写入公开 Issue/PR）
export ASCEND_RT_VISIBLE_DEVICES=5
export ASCEND_CUSTOM_OPP_PATH=/usr/local/Ascend/cann/opp/vendors/faiss_npu_math
python your_script.py
```

更完整的 FP16/INT8 精度对比见：`faiss/npu/test/scripts/test_flat_accuracy.py`。

---

## 九、NPU 特有功能一览

| 功能 | 对应参数/接口 | 说明 |
|---|---|---|
| FP16 默认路径 | `storageType=Float16`（默认） | Device 侧 Half 存储，适合大规模底库 |
| INT8 量化检索 | `storageType=Int8` + int8 数据 | 支持 INT8 L2 / 余弦（IP）路径 |
| CPU↔NPU 克隆 | `index_cpu_to_npu` / `index_npu_to_cpu` | `NpuClonerOptions.storageType` 控制目标精度（0=Float16，1=Int8） |
| 多卡副本 | `index_cpu_to_npu_multiple` + `shard=False`（默认） | 每卡全量底库（`IndexReplicas`） |
| 多卡分片 | `index_cpu_to_npu_multiple` + `shard=True` | 底库按向量范围切分到多 NPU |
| 底层算子 | `faiss_dist_flat_*` / `faiss_topk_flat_*` | 见仓库 README 算子文档链接 |

---

## 十、相关类与头文件

| 类 | C++ 头文件 | 说明 |
|---|---|---|
| `NpuIndexFlat` | `faiss/npu/NpuIndexFlat.h` | 通用 Flat 包装 |
| `NpuIndexFlatL2` | 同上 | L2 便捷类 |
| `NpuIndexFlatIP` | 同上 | 内积便捷类 |
| `NpuIndexFlatConfig` | 同上 | 配置结构体 |
| `NpuClonerOptions` | `faiss/npu/NpuClonerOptions.h` | CPU→NPU 克隆选项 |
