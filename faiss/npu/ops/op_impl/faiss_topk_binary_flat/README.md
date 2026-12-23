# FaissTopkBinaryFlat

## 功能说明

对二值 Flat 检索（`faiss.NpuIndexBinaryFlat` 的 Hamming 路径与 `searchFloat` 路径）产生的 FP16 点积结果做 TopK 选择，输出每个查询的 top-k 分数及对应底库标签。算子运行在 AIV 上，由 4 个 kernel 组成流水线，用于替代通用的 `aclnnTopk`，在长底库（最多 7340032 个向量）上做两级剪枝：

1. **prepare**：对每个查询汇总全部 burst（128 个分数）的最大值，得到 `summaries`
2. **TopK(summaries)**：从 burst 极值中选出 `selected` 个候选 burst
3. **gather**：把候选 burst 的 128 个分数拷贝成扁平候选数组 `candidates`
4. **TopK(candidates)**：在候选中选出精确 top-k 分数及序号 `ranks`
5. **labels**：由 `ranks` 还原出底库全局标签，并加上分页偏移 `pageOffset`
6. **merge**：`pageOffset != 0` 时把本页结果与已有最优结果合并

两级 TopK 保证不遗漏真正的 top-k：被丢弃的 burst 其最大值不超过已选中的 `selected` 个 burst 极值，因此不可能包含 top-k 结果。

算子**不提供 aclnn 接口**，kernel 编译为静态库并以 whole-archive 方式合并进 `libfaiss_npu_opapi.so`，由 Faiss 主机侧直接调用其中的 `aclrtlaunch_*` 启动符号。

## 参数说明

### kernel 通用参数

| 参数名 | 数据类型 | 说明 |
|--------|----------|------|
| numBlocks | uint32_t | 启动的 AIV block 数（`coreCount`），必须 ≥ 1 |
| stream | aclrtStream | 执行流 |
| batch | uint32_t | 查询数 `nq`，1 ≤ batch ≤ 256 |
| total | uint32_t | 本页有效底库向量数，1 ≤ total ≤ 7340032（`MAX_PAGE`） |

### 输入/输出缓冲区

| 缓冲区 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| dist | DT_FLOAT16 | `(blockNum, batch, 262144)` | 点积结果，按 block 交错布局：`blockNum = ceil(total / 262144)`，超出 `total` 的部分填充 -65504 |
| pairs | DT_FLOAT16 | `(blockNum, batch, ceil(262144/128)*2)` | burst 极值，来自距离算子：每 128 个分数一个 `(value, position)` 对，按 `(value, position, value, position, ...)` 交替排列 |
| summaries | DT_FLOAT16 | `(batch, width)` | prepare 输出，每个 burst 一个最大值，`width = ceil(ceil(total/128)/16)*16` |
| groups | DT_INT64 | `(batch, selected)` | 第一级 TopK 选中的 burst 序号 |
| candidates | DT_FLOAT16 | `(batch, candidateWidth)` | gather 输出的候选分数，未使用槽位填充 -65504 |
| ranks | DT_INT64 | `(batch, k)` | 第二级 TopK 在 `candidates` 中的扁平序号 |
| scores | DT_FLOAT16 | `(batch, k)` | 本页 top-k 分数，降序 |
| labels | DT_INT64 | `(batch, k)` | 本页 top-k 标签（底库全局索引），无效位为 -1 |
| pageOffset | uint64_t | 标量 | 分页偏移，label = pageOffset + 页内索引；为 0 时不执行 merge |

### 尺寸推导

| 名称 | 公式 | 说明 |
|------|------|------|
| blockNum | `ceil(total / 262144)` | 距离张量的 block 数，block 大小为 262144 个 FP16 |
| width | `ceil(ceil(total/128)/16)*16` | summaries 每查询宽度 |
| selected | `min(k, ceil(total/128))` | 保留的 burst 数 |
| candidateWidth | `max(selected*128, ceil(k/128)*128)` | 候选数组每查询宽度 |

### 约束

- 分数为 FP16，无效槽位统一使用 -65504（bit 模式 `0xfbff`）
- `k ∈ [1, 256]` 且 `k ≤ total`；`nq ≤ 256`
- `total ≤ 7340032`，即单页最多 28 个 block
- 4 个 kernel 均声明为 `KERNEL_TYPE_AIV_ONLY`
- 支持芯片：Ascend910 系列（Ascend910B / Ascend910_93；由 `BinaryFlatIndex` 的 `IsAvailable()` + SoC 判断控制入口）

## 调用说明

### kernel 启动符号

```cpp
uint32_t aclrtlaunch_faiss_topk_binary_flat_prepare(
    uint32_t numBlocks, aclrtStream stream,
    void* dist, void* pairs, void* summaries,
    uint32_t batch, uint32_t total, uint32_t width);

uint32_t aclrtlaunch_faiss_topk_binary_flat_gather(
    uint32_t numBlocks, aclrtStream stream,
    void* dist, void* groups, void* candidates,
    uint32_t batch, uint32_t total, uint32_t selected, uint32_t candidateWidth);

uint32_t aclrtlaunch_faiss_topk_binary_flat_labels(
    uint32_t numBlocks, aclrtStream stream,
    void* groups, void* ranks, void* scores, void* labels,
    uint32_t batch, uint32_t total, uint32_t selected, uint32_t k,
    uint64_t pageOffset);

uint32_t aclrtlaunch_faiss_topk_binary_flat_merge(
    uint32_t numBlocks, aclrtStream stream,
    void* currentScores, void* currentLabels,
    void* bestScores, void* bestLabels,
    uint32_t batch, uint32_t k);
```

返回值 0 表示启动成功，可用 `aclGetRecentErrMsg()` 获取失败详情。

### Faiss 端到端调用

算子作为 `faiss.NpuIndexBinaryFlat` 的 TopK 环节被调用，主机侧编排见 `faiss/npu/impl/BinaryFlatTopK.cpp` 的 `Select()`：

```python
import faiss

resources = faiss.StandardNpuResources().getResources()

config = faiss.NpuIndexBinaryFlatConfig()
config.device = 0

d = 512
npu_index = faiss.NpuIndexBinaryFlat(resources, d, config)
npu_index.add(xb)                 # xb: packed uint8, shape (nb, d/8)
D, I = npu_index.search(xq, 10)   # 走 Hamming 距离 + FaissTopkBinaryFlat
D, I = npu_index.searchFloat(xq_float, 10)  # 走 float 相似度 + FaissTopkBinaryFlat
```
