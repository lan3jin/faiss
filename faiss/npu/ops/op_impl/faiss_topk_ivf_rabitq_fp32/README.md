# FaissTopkIvfRabitqFp32

## 功能说明

IVFRaBitQ 检索阶段的设备侧 TopK，运行在 **AICPU** 上。按 query 聚合其所有 inverted-list block 的候选距离，维护大小为 `k` 的堆，筛选出 top-k 距离及对应 id，并按「最优在前」输出（`asc = 1` 升序 / L2，`asc = 0` 降序 / 内积）。

核心功能：

- 按 `blocknums[q]` 汇总每个 query 覆盖的 block 区间，逐 block 读取 `indists` / `ids` / `size`
- 利用 `vmdists`（每 `burstLen` 个距离的极值）做 burst 级剪枝，极值不优于堆顶时整段跳过
- 支持 ID 过滤：none / range / sorted / bitmap，并可整体取反
- 输出宽为调用方 `k`（不再固定 320），输出前对堆结果重排，保证严格有序

算子采用两段式接口，需先调用 `aclnnFaissTopkIvfRabitqFp32GetWorkspaceSize` 获取 workspace 大小及执行器，再调用 `aclnnFaissTopkIvfRabitqFp32` 执行计算。

## 参数说明

### 输入

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| indists | DT_FLOAT | `(n_block, pad_len)` | 候选距离。每个 block 一行，`pad_len ≥ size[block]`，尾部填充值不参与计算 |
| vmdists | DT_FLOAT | `(n_block, vm_w)` | burst 极值，`vm_w = 2 * (size / burstLen)`（至少 2）；`vmdists[b][i*2]` 为第 `i` 个完整 burst 的极值（`asc=1` 取最小、`asc=0` 取最大），奇数下标未使用 |
| ids | DT_INT64 | `(n_block,)` | **指针槽**：`ids[block]` 是该 block 候选 id 数组的设备地址，而不是 id 本身 |
| size | DT_UINT32 | `(n_block,)` | 每个 block 的有效候选数 |
| blocknums | DT_INT64 | `(nq,)` | 每个 query 的 block 数；block 按 query 顺序连续排列 |
| opflag | DT_UINT16 | `(n_block, 32)` | 完成标志，由距离计算算子写入，TopK 侧轮询等待；本算子不修改 |
| attr | DT_INT64 | `(11,)` | 配置属性，字段见下表 |

**`attr` 字段说明（对应 `TopkIvfRabitqAttrIdx`）：**

| 索引 | 字段名 | 说明 |
|------|--------|------|
| 0 | asc | 排序方向：1=升序（L2 取最小），0=降序（内积取最大） |
| 1 | k | TopK 的 k 值 |
| 2 | burstLen | burst 长度，本仓库固定为 64 |
| 3 | blockNum | block 总数 |
| 4 | queryNum | query 数 `nq` |
| 5 | coreNum | 距离算子使用的核数 |
| 6 | selMode | 过滤模式，对应 `RabitqIdFilterMode`：0=none，1=range，2=sorted，3=bitmap |
| 7 | selPtr | 过滤数据（bitmap 或 sorted 列表）的设备地址，0 表示不启用 |
| 8 | selAux0 | range 下界；sorted 下为有序 id 数组长度；bitmap 下为 bitmap 有效位数（bit 数） |
| 9 | selAux1 | range 上界（sorted / bitmap 未使用） |
| 10 | selNegate | 非 0 时对过滤结果取反 |

### 输出

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| outdists | DT_FLOAT | `(nq, k)` | TopK 距离，已按 `asc` 排序 |
| outlabels | DT_INT64 | `(nq, k)` | TopK 标签（候选全局 id），与 `outdists` 一一对应 |

### 约束

- `indists`、`opflag`、`outdists`、`outlabels` 必须为 2-D；`blocknums`、`attr`、`ids`、`size` 必须为 1-D
- `attr` 长度固定为 11；`attr[2]`（burstLen）在本仓库固定为 64
- `selMode ∈ {0, 1, 2, 3}`；`selMode = 2/3` 时需要 `selAux0 > 0` 且 `selPtr != 0` 才生效
- 只有完整的 `size / burstLen` 个 burst 会使用 `vmdists` 剪枝，尾部不足一个 burst 的候选逐个比较（不剪枝）
- `ids[block]`、`attr[7]`（selPtr）都是**设备地址**，由调用方先上传数据再以 `int64_t` 形式写入
- `outdists` / `outlabels` 的第 0 维必须等于 `nq`、第 1 维必须等于 `k`，否则报参数错误
- 算子运行在 AICPU 上（非 AICORE），`opflag` 为与距离算子的同步契约
- 支持芯片：Ascend910B、Ascend910_93、Ascend950

## 调用说明

### 单算子 aclnn 调用

```cpp
#include "acl/acl.h"
#include "aclnn_faiss_topk_ivf_rabitq_fp32.h"

// 第一段：获取 workspace 大小和执行器
aclnnStatus aclnnFaissTopkIvfRabitqFp32GetWorkspaceSize(
  const aclTensor *indists,    // [n_block, pad_len]      DT_FLOAT
  const aclTensor *vmdists,    // [n_block, vm_w]         DT_FLOAT
  const aclTensor *ids,        // [n_block] 指针槽         DT_INT64
  const aclTensor *size,       // [n_block]               DT_UINT32
  const aclTensor *blocknums,  // [nq]                    DT_INT64
  const aclTensor *opflag,     // [n_block, 32]           DT_UINT16
  const aclTensor *attr,       // [11]                    DT_INT64
  aclTensor       *outdists,   // [nq, k]                 DT_FLOAT
  aclTensor       *outlabels,  // [nq, k]                 DT_INT64
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor);

// 第二段：执行计算
aclnnStatus aclnnFaissTopkIvfRabitqFp32(
  void              *workspace,
  uint64_t           workspaceSize,
  aclOpExecutor     *executor,
  const aclrtStream  stream);
```

完整调用示例参见 [test_faiss_topk_ivf_rabitq_fp32.cpp](test/test_faiss_topk_ivf_rabitq_fp32.cpp)。

### Faiss 端到端调用

FaissTopkIvfRabitqFp32 由 `faiss.NpuIndexIVFRaBitQ` 的检索路径按以下条件选择调用（见 [NpuIndexIVFRaBitQ.cpp](../../../NpuIndexIVFRaBitQ.cpp)）。`RaBitQOpApi` 动态解析 `aclnnFaissTopkIvfRabitqFp32*` 符号。`NpuIndexIVFRaBitQ` 在检索时按优先级选择三条 TopK 路径：

1. **AIV 堆路径**（`useAivHeap`）：当 `rabitqConfig_.useDeviceTopk && coarseK > 0 && coarseK <= 1024 && (!idFilter.supported || idFilter.mode == kRabitqFilterNone) && lists.maxListLength() <= 2048` 时，由 `FaissDistIvfRabitqFp32L2` 核内堆直接产出 top-k 结果，**不调用** FaissTopkIvfRabitqFp32。
2. **AICPU TopK 路径**（`allowTopk`）：当 `!aicpuTopkFailed_ && !useAivHeap && rabitqConfig_.useDeviceTopk && ops.topk && ops.topkGetWorkspaceSize && coarseK > 0 && idFilter.supported` 时，先由 `FaissDistIvfRabitqFp32L2` 以 `topk = 0` 输出完整距离与 burst 极值并写 `opflag`，再调用 `FaissTopkIvfRabitqFp32` 跨 block 聚合候选并按 `attr` 的过滤模式筛选后产出 top-k。
3. **Host 堆回退**：以上两条均不满足时，`FaissDistIvfRabitqFp32L2` 以 `topk = 0` 输出完整距离，由 host 侧 `addChunkToHeapsOmp` 完成 TopK，不调用任何 NPU TopK 算子。

路径 1 与路径 2 互斥：`useAivHeap` 成立时不进入 AICPU 路径。AICPU 路径失败（`aicpuTopkFailed_`）后回退到 host 堆。

## 测试说明

在 `test/` 目录下直接运行 `test.sh` 即可完成单算子测试：

```bash
cd test/
bash test.sh
```

`test.sh` 执行以下三个步骤：

1. **生成测试数据**：`python3 faiss_topk_ivf_rabitq_fp32_generate.py` — 生成候选距离、id 数组、burst 极值、bitmap 及 attr 元数据，并计算 Python 基准 top-k
2. **运行 NPU 计算**：编译并执行 `test_faiss_topk_ivf_rabitq_fp32.cpp`，把 id 数组设备地址写入 `ids` 指针槽（bitmap 场景还需把 bitmap 设备地址写入 `attr[7]`），调用 `aclnnFaissTopkIvfRabitqFp32` 并落盘结果
3. **验证结果**：`python3 faiss_topk_ivf_rabitq_fp32_compare.py` — 校验 top-k id 集合、逐候选距离准确性（`atol = 1e-5`、`rtol = 1e-6`）以及「最优在前」的排序

覆盖的 case（`nq = 3`、每个 query 2 个 block、`ntotal = 100`、`pad_len = 128`、`k = 7`）：

| case | asc | selMode | 覆盖点 |
|------|-----|---------|--------|
| `topk_none_asc` | 1 | 0 | 全选升序基线 |
| `topk_range_asc` | 1 | 1 | range 过滤（`aux0/aux1`） |
| `topk_bitmap_asc` | 1 | 3 | bitmap 过滤（`attr[7]` 填 bitmap 设备地址） |
| `topk_none_desc` | 0 | 0 | 降序 / 内积方向 |

环境要求：

- 已安装 CANN 工具链，并设置 `ASCEND_INSTALL_PATH` 或 `ASCEND_HOME_PATH` 环境变量
- 已编译安装自定义算子包，并设置 `ASCEND_CUSTOM_OPP_PATH` 环境变量
