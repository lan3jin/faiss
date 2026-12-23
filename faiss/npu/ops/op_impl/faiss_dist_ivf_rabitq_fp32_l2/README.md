# FaissDistIvfRabitqFp32L2

## 功能说明

计算 IVFRaBitQ 检索阶段「查询 - 倒排列表候选」的距离，并可选在 AIV 核内直接完成 TopK。算子按 job 组织，每个 job 对应「一个查询 × 一个质心倒排列表」，job 之间在 AIV 核间轮转执行。

核心计算：

$$\text{lut}[k] = \text{querylut}[q][k] - \text{centroidslut}[c][k]$$

$$\text{sumQuery} = -\frac{1}{\sqrt{dim}}\sum_{k=0}^{dim/8-1}\text{lut}[k][255]$$

$$ip = \frac{2}{\sqrt{dim}}\sum_{k=0}^{dim/8-1}\text{lut}[k][\text{code}[k]] + \text{sumQuery}$$

$$dist = \text{indexl2} - ip \cdot \text{indexl1} + \text{centroidsl2}$$

其中 `code[k]` 是候选向量第 `k` 个子量化器的 8-bit 码字，`lut[k][·]` 是该子量化器的 256 项查找表。`metric_type = 1`（内积）时再叠加：

$$dist = (dist - \text{queryl2}[q]) \times (-0.5)$$

kernel 内部有两条等价路径：

- **LUT 常驻**：`dim/8` 行 LUT 可完整放入 UB 时，一次性搬入并逐 tile 完成 `Sub → Gather → ReduceSum → 距离融合`；`dim/8 ≤ 64` 走 `WholeReduceSum`，`> 64` 走 `ReduceSum`。
- **LUT 流式**：LUT 无法常驻时按 `lutTileLength` 分 tile，逐 tile 累加各候选的部分内积。

`topk > 0` 时通过 AIV 内的固定大小堆（`topk ≤ 1024`）在线筛选，并额外输出 `topk_ids`；`topk = 0` 时输出完整距离向量与每 64 个 burst 的极值。

算子采用两段式接口，需先调用 `aclnnFaissDistIvfRabitqFp32L2GetWorkspaceSize` 获取 workspace 大小及执行器，再调用 `aclnnFaissDistIvfRabitqFp32L2` 执行计算。

## 参数说明

### 输入

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| queryl2 | DT_FLOAT | `(n_queries,)` | 查询向量范数平方预计算值，仅 `metric_type = 1` 时参与换算 |
| querylut | DT_FLOAT | `(n_queries * dim/8, 256)` | 查询侧 LUT，按查询顺序连续排布，每行 256 项 |
| centroidslut | DT_FLOAT | `(nlist * dim/8, 256)` | 质心侧 LUT，按质心 id 连续排布 |
| queryid | DT_UINT32 | `(n_jobs,)` | 每个 job 使用的查询 id |
| centroidsid | DT_UINT32 | `(n_jobs,)` | 每个 job 使用的质心 id |
| centroidsl2 | DT_FLOAT | `(n_jobs,)` | 每个 job 的查询到质心 L2 距离平方 |
| base | DT_UINT8 | `(code_block, dim/8)` | 候选向量 packed codes 的基址；`code_block` 为全部列表向量总数 |
| offset | DT_UINT64 | `(n_jobs,)` | 每个 job 的 codes 在 `base` 中的字节偏移 |
| actual_size | DT_UINT32 | `(n_jobs,)` | 每个 job 的有效向量数（≤ 列表长度） |
| indexl2 | DT_FLOAT | `(total_vec,)` | 库向量到所属质心的 L2 距离平方预计算 |
| indexl1 | DT_FLOAT | `(total_vec,)` | 库向量一阶系数预计算（距离展开中的线性项系数） |
| indexl2offset | DT_UINT64 | `(n_jobs,)` | 每个 job 在 `indexl2` 中的字节偏移 |
| indexl1offset | DT_UINT64 | `(n_jobs,)` | 每个 job 在 `indexl1` 中的字节偏移 |
| ids | DT_INT64 | `(n_jobs,)` | **指针槽**：`ids[job]` 是该 job 候选 id 数组的设备地址，而不是 id 本身 |
| filter_attrs | DT_INT64 | `(5,)` | ID 过滤配置，字段见下表；全 0 表示不过滤 |

**`filter_attrs` 字段说明（对应 `RabitqIdFilterMode`）：**

| 索引 | 字段 | 说明 |
|------|------|------|
| 0 | mode | 过滤模式：0=none，1=range，3=bitmap，4=sorted prefix |
| 1 | bitmapAddr | bitmap 或 sorted-prefix payload 的设备地址；0 表示不启用 |
| 2 | aux0 | range 下界；bitmap 下为 id 上界（bitmap 位数） |
| 3 | aux1 | range 上界 |
| 4 | negate | 非 0 时对过滤结果取反 |

### 输出

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| result | DT_FLOAT | `topk>0` 时 `(n_jobs, topk)`，否则 `(n_jobs, code_block)` | 每个 job 的 topk 距离或完整距离向量；`topk=0` 时仅前 `actual_size[job]` 个元素有效 |
| min_result | DT_FLOAT | `(n_jobs, ceil(code_block / 64) * 2)` | 每 64 长度 burst 一个极值，写在偶数下标（L2 取最小，内积取最大），奇数下标未使用 |
| flag | DT_UINT16 | `(n_jobs, 32)` | 完成标志；`topk = 0` 时由 kernel 写为全 1，`topk > 0` 时不写 |
| topk_ids | DT_INT64 | `topk>0` 时 `(n_jobs, topk)`，否则 `(1,)` | 与 `result` 对应的候选 id |

### 约束

- `dim = base.shape[1] * 8`，无固定上限；`dim/8 > 64` 时 reduce 走 `ReduceSum` 路径，否则走 `WholeReduceSum`
- `metric_type` 仅支持 0（L2）/ 1（内积）
- `topk` 取值范围 `[0, 1024]`；`topk > 0` 时输出宽为 `topk`，否则为 `code_block`
- `n_jobs` 取 `queryid` 长度；`SetBlockDim` 为 `min(GetCoreNumAiv(), 48)`，job 在核间按 `job = blockIdx; job += aivNum` 轮转
- `code_block == 0` 时 InferShape 失败
- `filter_attrs` 只在 `ids` 有效时生效；`sorted prefix` 模式要求 `filter_attrs[1]` 指向按 `RABITQ_SORTED_PREFIX_MAGIC` 布局的 payload
- 支持芯片：Ascend910B、Ascend910_93、Ascend950

## 调用说明

### 单算子 aclnn 调用

> [!NOTE]
> `aclnn_faiss_dist_ivf_rabitq_fp32_l2.h` 由构建系统从 op_def 自动生成，不在源码树中，编译后出现在 OPP 安装目录的 `op_api/include` 下。

```cpp
#include "acl/acl.h"
#include "aclnn_faiss_dist_ivf_rabitq_fp32_l2.h"

// 第一段：获取 workspace 大小和执行器
aclnnStatus aclnnFaissDistIvfRabitqFp32L2GetWorkspaceSize(
  const aclTensor *queryl2,        // [n_queries]                    DT_FLOAT
  const aclTensor *querylut,       // [n_queries*dim/8, 256]         DT_FLOAT
  const aclTensor *centroidslut,   // [nlist*dim/8, 256]             DT_FLOAT
  const aclTensor *queryid,        // [n_jobs]                       DT_UINT32
  const aclTensor *centroidsid,    // [n_jobs]                       DT_UINT32
  const aclTensor *centroidsl2,    // [n_jobs]                       DT_FLOAT
  const aclTensor *base,           // [code_block, dim/8]            DT_UINT8
  const aclTensor *offset,         // [n_jobs]                       DT_UINT64
  const aclTensor *actualSize,     // [n_jobs]                       DT_UINT32
  const aclTensor *indexl2,        // [total_vec]                    DT_FLOAT
  const aclTensor *indexl1,        // [total_vec]                    DT_FLOAT
  const aclTensor *indexl2offset,  // [n_jobs]                       DT_UINT64
  const aclTensor *indexl1offset,  // [n_jobs]                       DT_UINT64
  const aclTensor *ids,            // [n_jobs] 指针槽                 DT_INT64
  const aclTensor *filterAttrs,    // [5]                            DT_INT64
  int64_t          metricType,     // 0=L2, 1=INNER_PRODUCT
  int64_t          topk,           // 0 表示不取 topk
  aclTensor       *result,         // [n_jobs, topk] 或 [n_jobs, code_block]
  aclTensor       *minResult,      // [n_jobs, ceil(code_block/64)*2]
  aclTensor       *flag,           // [n_jobs, 32]                   DT_UINT16
  aclTensor       *topkIds,        // [n_jobs, topk] 或 [1]          DT_INT64
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor);

// 第二段：执行计算
aclnnStatus aclnnFaissDistIvfRabitqFp32L2(
  void              *workspace,
  uint64_t           workspaceSize,
  aclOpExecutor     *executor,
  const aclrtStream  stream);
```

完整调用示例参见 [test_faiss_dist_ivf_rabitq_fp32_l2.cpp](test/test_faiss_dist_ivf_rabitq_fp32_l2.cpp)。

### Faiss 端到端调用

FaissDistIvfRabitqFp32L2 由 `faiss.NpuIndexIVFRaBitQ` 的检索路径调用：`RaBitQOpApi` 动态解析 `aclnnFaissDistIvfRabitqFp32L2*` 符号，`NpuIndexIVFRaBitQ` 在倒排列表扫描阶段按「查询 × 列表」拆分为 job 下发。`topk` 属性决定输出模式：

- **AIV 堆路径**（`useAivHeap`）：当 `rabitqConfig_.useDeviceTopk && coarseK > 0 && coarseK <= 1024 && (!idFilter.supported || idFilter.mode == kRabitqFilterNone) && lists.maxListLength() <= 2048` 时，`topk = coarseK`，由 AIV 核内堆直接产出 top-k 距离与 `topk_ids`，不调用后续 TopK 算子。
- **完整距离路径**（`topk = 0`）：其余场景下 `topk = 0`，输出完整距离向量与 burst 极值。此时下游取决于 TopK 路径选择：
  - AICPU TopK 路径（`!useAivHeap && rabitqConfig_.useDeviceTopk && ops.topk && ops.topkGetWorkspaceSize && coarseK > 0 && idFilter.supported`）：交由 `FaissTopkIvfRabitqFp32` 消费。
  - Host 堆回退：由 host 侧 `addChunkToHeapsOmp` 完成 TopK，不调用 NPU TopK 算子。

```python
import faiss

res = faiss.StandardNpuResources().getResources()
index = faiss.NpuIndexIVFRaBitQ(res, d, nlist)
index.train(xb)
index.add(xb)
D, I = index.search(xq, k=10)
```

## 测试说明

在 `test/` 目录下直接运行 `test.sh` 即可完成单算子测试：

```bash
cd test/
bash test.sh
```

`test.sh` 执行以下三个步骤：

1. **生成测试数据**：`python3 faiss_dist_ivf_rabitq_fp32_l2_generate.py` — 生成随机 LUT / codes / L1 / L2 输入，并按上文公式计算 Python 基准
2. **运行 NPU 计算**：编译并执行 `test_faiss_dist_ivf_rabitq_fp32_l2.cpp`，调用 `aclnnFaissDistIvfRabitqFp32L2`，将 `result` / `min_result` / `flag` / `topk_ids` 落盘
3. **验证结果**：`python3 faiss_dist_ivf_rabitq_fp32_l2_compare.py` — 对比基准与 NPU 结果（`atol = rtol = 2e-3`）；`topk > 0` 时按 id 集合匹配后再比对距离，规避堆输出无序

覆盖的 case：

| case | metric | topk | dim | 覆盖点 |
|------|--------|------|-----|--------|
| `l2_topk0_dim128` | L2 | 0 | 128 | LUT 常驻 + `WholeReduceSum` + `min_result` |
| `l2_topk6_dim128` | L2 | 6 | 128 | AIV 堆分支 + `topk_ids` |
| `ip_topk0_dim128` | IP | 0 | 128 | 内积换算分支 |
| `l2_topk0_dim640` | L2 | 0 | 640 | `dim/8 > 64` 的 `ReduceSum` 分支 + `min_result` 宽输出（`min_w = ceil(192/64)*2 = 6`） |

环境要求：

- 已安装 CANN 工具链，并设置 `ASCEND_INSTALL_PATH` 或 `ASCEND_HOME_PATH` 环境变量
- 已编译安装自定义算子包，并设置 `ASCEND_CUSTOM_OPP_PATH` 环境变量
