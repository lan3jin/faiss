# CAGRA 索引 API 文档

## 概述

`faiss::npu::NpuIndexCagra`在Ascend 950（A5）单卡上完成CAGRA构图和图检索。输入为Host上连续、按行存储的FP32向量，距离类型为`METRIC_L2`。建库时准备底库RaBitQ编码，查询时自动准备当前query的量化数据。

`train()`和`add()`都会对本次完整底库重新构图。`train()`成功后已经可以查询，无需再调用`add()`；重复调用会替换底库，不是增量追加。

---

## 一、配置参数：`NpuIndexCagraConfig`

继承自`NpuIndexConfig`，完整字段如下。配置在构造时传入。

| 参数名 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `device` | `int` | `0` | 目标NPU逻辑设备ID，选择一张Ascend 950卡 |
| `intermediate_graph_degree` | `size_t` | `128` | 自建图中间度数M，支持64/128，需与G按下表组合，且M<N |
| `graph_degree` | `size_t` | `64` | 自建图最终度数G，支持64/128，需与M按下表组合 |
| `nn_descent_niter` | `size_t` | `20` | 构图迭代上限，1..UINT32_MAX，可提前收敛 |
| `termination_threshold` | `float` | `0.0001` | 构图收敛阈值，有限数值，取值[0,1] |
| `guarantee_connectivity` | `bool` | `true` | 是否在NPU构图后进行Host连通性处理 |
| `verbose` | `bool` | `false` | 是否打印构图更新数和收敛状态 |

### 支持规格

| 项目 | 约束 |
| --- | --- |
| 维度`d` | `{64,128,256,512,1024,1536,3072}` |
| 自建底库数量N | M<N≤INT32_MAX，实际受Host及Device内存限制 |
| 自建图度数组合`(M,G)` | `(64,64)`、`(128,64)`、`(128,128)` |
| CPU图导入G | `{64,128,256,512}`，且G<N |
| 查询数量`n` | 非负`idx_t`，Host按最多64条分页，查询量化按最多1024条分块 |
| 返回数量`k` | 查询非空时为`1..min(1024,ntotal)`；32/64/128/256/512/1024为常用测试档位 |
| 数据类型与距离 | 有限FP32输入，`METRIC_L2`；NaN/Inf需预先清洗 |

`nn_descent_niter`控制构图，不是检索轮数。当前没有公开的`search_candidates`、检索轮数或搜索宽度配置成员。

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

## 二、构造方法

### 2.1 创建空索引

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

- `provider/resources`：有效的NPU资源提供者或共享资源，不能为空。索引内部持有资源的共享引用。
- `dims`：向量维度；维度允许列表和图配置在构图时校验。
- 构造后`ntotal=0`、`is_trained=false`。非L2距离及超过uint32范围的构图整数配置会抛出`faiss::FaissException`。

```python
res = faiss.StandardNpuResources()
index = faiss.NpuIndexCagra(res, 128, faiss.METRIC_L2, config)
```

### 2.2 从CPU CAGRA索引构造

```cpp
NpuIndexCagra(NpuResourcesProvider* provider,
              const faiss::IndexHNSWCagra* index,
              NpuIndexCagraConfig config = NpuIndexCagraConfig());

NpuIndexCagra(std::shared_ptr<NpuResources> resources,
              const faiss::IndexHNSWCagra* index,
              NpuIndexCagraConfig config = NpuIndexCagraConfig());
```

调用`copyFrom()`导入CPU底库和邻接图，不转交源索引所有权。源索引须满足第四节的导入要求。

```python
# cpu_index为已有、满足导入条件的IndexHNSWCagra。
npu_index = faiss.NpuIndexCagra(res, cpu_index, config)
```

---

## 三、核心方法

### 3.1 全量建库：`train()`

```cpp
void train(idx_t n, const float* x) override;
```

| 参数 | 说明 |
| --- | --- |
| `n` | 完整底库的向量数N，要求M<N≤INT32_MAX |
| `x` | Host FP32指针，按行存储，至少`n*d`个元素，不能为空 |

成功后保存本次底库及图，`ntotal=n`、`is_trained=true`，节点ID为本次输入行号`0..n-1`。再次调用会重建并替换底库。

```python
index.train(xb)
distances, labels = index.search(xq, 32)
```

### 3.2 全量建库：`add()`

```cpp
void add(idx_t n, const float* x) override;
```

参数、效果与`train()`相同，内部调用`train()`。每次输入表示完整底库，成功后的`ntotal`等于本次`n`。`add(0, ...)`报错，不是空操作。

```python
index.add(xb)
index.add(new_xb)  # 用new_xb重新建库
```

### 3.3 检索：`search()`

```cpp
void search(idx_t n, const float* x, idx_t k,
            float* distances, idx_t* labels,
            const SearchParameters* params = nullptr) const override;
```

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `n` | 输入 | 查询向量数，必须非负 |
| `x` | 输入 | Host连续FP32查询，至少`n*d`个元素，非空查询时不能为空 |
| `k` | 输入 | 每条query的返回数量，必须 > 0；非空查询时不得超过`min(1024,ntotal)` |
| `distances` | 输出 | Host FP32缓冲，至少`n*k`个元素 |
| `labels` | 输出 | Host `idx_t`缓冲，至少`n*k`个元素，返回底库行号 |
| `params` | 输入 | 当前必须为`nullptr`，暂不接收自定义搜索参数 |

索引须已建库。`n < 0`、`k <= 0` 和非空`params`会报错；即使`n == 0`也要求`k > 0`。输出按`[n,k]`行优先排列，每条query的距离按升序返回。

查询内部完成query量化、上传、检索、同步和结果回传。同一索引可改变每次查询的`k`，无需重新建库。返回的是RaBitQ平方L2距离估算值，接近零的估算可能为负数；没有FP32重排。

```python
distances, labels = index.search(xq, 32)
distances_128, labels_128 = index.search(xq, 128)
```

---

## 四、数据拷贝

### 4.1 从CPU拷贝：`copyFrom()`

```cpp
void copyFrom(const faiss::IndexHNSWCagra* index);
```

输入为有效CPU `IndexHNSWCagra`指针，须满足：

- 已训练，`2≤ntotal≤INT32_MAX`，距离为L2，维度与目标NPU索引一致并属于七档支持维度。
- 底库存储为FP32 `IndexFlat`，存储维度和数量与CPU索引一致。
- 图的第0层度数为64/128/256/512且小于N，每行有完整邻居，ID合法且无自环。

`IndexHNSWCagra(d, M)`的第0层度数G=2M；M为32/64/128/256时，分别对应G=64/128/256/512。CPU图导入支持至512，自建图仍仅支持64/128。

成功后替换目标底库和图，设置`ntotal`及`is_trained`，将构图配置M调整为`max(原M,G)`。导入失败保留目标原有状态。

```python
index.copyFrom(cpu_index)
```

### 4.2 拷贝到CPU：`copyTo()`

```cpp
void copyTo(faiss::IndexHNSWCagra* index) const;
```

要求源NPU索引已建库、目标指针有效。覆盖目标的维度、度量、底库和图，创建由目标持有的FP32 `IndexFlatL2`存储，并设置`base_level_only=true`。返回CPU索引的图和底库与源一致；CPU搜索距离与NPU RaBitQ估算距离不是同一数值口径。

```python
cpu_copy = faiss.IndexHNSWCagra(index.d, 32)
index.copyTo(cpu_copy)
```

### 4.3 使用克隆工具

```python
npu_copy = faiss.index_cpu_to_npu(res, config.device, cpu_index)
cpu_copy = faiss.index_npu_to_cpu(npu_copy)
```

克隆使用上述CPU图导入/导出路径，导入约束相同，当前采用单卡配置。

---

## 五、状态与维护方法

### 5.1 清空索引：`reset()`

```cpp
void reset() override;
```

释放底库、图和量化数据，设置`ntotal=0`、`is_trained=false`，保留维度、设备及构图配置。之后可重新调用`train()`或`add()`。

### 5.2 读取邻接图：`get_knngraph()`

```cpp
std::vector<idx_t> get_knngraph() const;
```

索引须已建库。返回Host图副本，长度为`ntotal*G`，第i行第j个邻居位于`graph[i*G+j]`。修改副本不会修改索引；C++元素类型为`idx_t`。

```python
graph = faiss.vector_to_array(index.get_knngraph())
graph = graph.reshape(index.ntotal, -1)
```

### 5.3 状态与资源查询

| 成员/方法 | 说明 |
| --- | --- |
| `d` | 向量维度 |
| `ntotal` | 当前底库数量，构造或reset后为0 |
| `is_trained` | 是否已完成建库或CPU图导入 |
| `metric_type` | 当前为`METRIC_L2` |
| `getDevice()` | 构造时选择的设备ID |
| `getResources()` | C++侧获取索引持有的共享NPU资源 |

### 5.4 接口边界

当前不支持增量`add_with_ids()`、`remove_ids()`、向量重建或多卡CAGRA。继承的`train_ex/add_ex/search_ex`仅接受`NumericType::Float32`；其他类型抛异常。Python普通接口可能自动转换数组类型，调用前建议显式准备连续`float32`数据。

参数不合法、未建库操作及运行时失败通过`faiss::FaissException`报告，Python侧表现为异常。调用方应按接口约束分配缓冲区并处理异常。

---

## 六、完整使用示例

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
index.add(xb)  # 或调用index.train(xb)，二选一即可完成建库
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

运行前需安装支持Ascend 950的Faiss Python包及匹配的`faiss_npu_math`算子包。多个自定义算子包共存时，通过`ASCEND_CUSTOM_OPP_PATH`选择对应Faiss算子包。

算法设计见[CAGRA RFC](../../rfc/26.3.0/CAGRA%20算法%20NPU%20支持技术方案设计.md)；接口测试见[TestNpuCagra.cpp](../../../test/TestNpuCagra.cpp)，精度与吞吐测试见[test_cagra_accuracy.py](../../../test/scripts/test_cagra_accuracy.py)。
