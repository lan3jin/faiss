# FaissTopkFlatFp32Cpu

## 功能说明

对距离计算算子（FaissDistFlatIp / FaissDistFlatL2）输出的距离结果进行 TopK 选择，返回每个查询的 top-k 个距离值及对应标签。算子运行在 AICPU 上，采用堆（Heap）数据结构实现高效 TopK 筛选，支持基于 burst 极值的快速剪枝优化（quickTopk 模式）。

核心功能：
- 遍历所有 block 的距离结果，维护大小为 k 的堆，筛选 top-k 个距离及标签
- 支持升序（L2 距离取最小）和降序（内积距离取最大）两种排序方向
- 利用距离极值（vmdists）进行 burst 级别剪枝，跳过不可能包含 top-k 结果的 burst 区间
- 支持分页（page）和分块（block）模式处理大规模底库
- 最后一个 block 完成后对堆结果重排序，输出有序的 top-k 结果

算子采用两段式接口，需先调用 `aclnnFaissTopkFlatFp32CpuGetWorkspaceSize` 获取 workspace 大小及执行器，再调用 `aclnnFaissTopkFlatFp32Cpu` 执行计算。

## 参数说明

### 输入

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| indists | DT_FLOAT | `(blockNum, nq, blockSize)` | 距离结果矩阵，来自 FaissDistFlatIp / FaissDistFlatL2 算子的输出。每个 block 包含 nq 个查询对 blockSize 个底库向量的距离 |
| vmdists | DT_FLOAT | `(blockNum, nq, 2 * burstSize)` | 距离极值结果，来自 FaissDistFlatIp / FaissDistFlatL2 算子的输出。每 `burst_len`（64）个连续距离的极值及位置，交替排列（value, position, value, position, ...） |
| size | DT_UINT32 | `(blockNum, coreNum, sizeAlign)` | 信息向量，`sizeAlign = 16`。各字段含义：索引 0 = 有效底库向量数；索引 1 = 计算偏移；索引 2 = mask 长度；索引 3 = mask 标志 |
| opflag | DT_UINT16 | `(blockNum, coreNum, flagSize)` | 完成标志向量，`flagSize = 16`。由 FaissDistFlatIp / FaissDistFlatL2 算子写入，FaissTopkFlatFp32Cpu 等待对应标志置位后才开始处理该 block |
| attr | DT_INT64 | `(9,)` | 属性向量，9 个字段含义见下表 |
| topk | int64_t | 标量 | TopK 的 k 值 |

**attr 属性向量字段说明：**

| 索引 | 字段名 | 说明 |
|------|--------|------|
| 0 | asc | 排序方向：0=降序（内积取最大），1=升序（L2 取最小） |
| 1 | k | TopK 的 k 值 |
| 2 | burstLen | 突发长度，固定为 64 |
| 3 | blockNum | block 数量 |
| 4 | pageIdx | 当前页索引（从 0 开始） |
| 5 | pageNum | 总页数 |
| 6 | pageSize | 每页底库向量数 |
| 7 | quickTopk | 是否启用快速 TopK 模式：0=普通模式，1=快速模式（先按 burst 极值更新堆，再对候选 burst 精确计算） |
| 8 | blockSize | 每个 block 的底库向量数，固定为 262144 |

### 输出

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| outdists | DT_FLOAT | `(nq, k)` | TopK 距离结果，已按排序方向排列 |
| outlabels | DT_UINT32 / DT_UINT16 / DT_INT64 | `(nq, k)` | TopK 标签结果（底库向量全局索引），数据类型由调用方指定 |

### 约束

- `indists` 数据类型仅支持 DT_FLOAT
- `vmdists` 数据类型仅支持 DT_FLOAT
- `outlabels` 数据类型支持 DT_INT64、DT_UINT32、DT_UINT16
- `size` 数据类型支持 DT_INT32、DT_UINT32
- `opflag` 数据类型固定为 DT_UINT16
- `attr` 数据类型固定为 DT_INT64，长度固定为 9
- `burstLen` 固定为 64
- `blockSize` 固定为 262144
- 算子运行在 AICPU 上（非 AICORE）

## 调用说明

### 单算子 aclnn 调用

```cpp
#include "acl/acl.h"
#include "aclnn_faiss_topk_flat_fp32_cpu.h"

// 第一段：获取 workspace 大小和执行器
aclnnStatus aclnnFaissTopkFlatFp32CpuGetWorkspaceSize(
  const aclTensor *indists,     // 距离结果 [blockNum, nq, blockSize]  DT_FLOAT
  const aclTensor *vmdists,     // 距离极值 [blockNum, nq, 2*burstSize]  DT_FLOAT
  const aclTensor *size,        // 信息向量 [blockNum, coreNum, sizeAlign]  DT_UINT32
  const aclTensor *opflag,      // 完成标志 [blockNum, coreNum, flagSize]  DT_UINT16
  const aclTensor *attr,        // 属性向量 [9]  DT_INT64
  const int64_t   topk,         // TopK 的 k 值
  aclTensor       *outdists,    // 输出距离 [nq, k]  DT_FLOAT
  aclTensor       *outlabels,   // 输出标签 [nq, k]  DT_UINT32/DT_UINT16/DT_INT64
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor);

// 第二段：执行计算
aclnnStatus aclnnFaissTopkFlatFp32Cpu(
  void              *workspace,
  uint64_t           workspaceSize,
  aclOpExecutor     *executor,
  const aclrtStream  stream);
```

完整调用示例参见 [test_faiss_topk_flat_fp32_cpu.cpp](test/test_faiss_topk_flat_fp32_cpu.cpp)。

### 算法内部调用

FaissTopkFlatFp32Cpu 算子不直接对外暴露，而是作为 Faiss Flat 索引搜索流程的一部分被调用。`FlatIndex::query()` 内部依次执行：

1. **FaissDistFlatIp / FaissDistFlatL2**（AICORE）：计算查询向量与底库向量的距离及 burst 级极值
2. **FaissTopkFlatFp32Cpu**（AICPU）：等待距离计算完成（通过 opflag 同步），对所有 block 的距离结果进行 TopK 选择

## 与 FaissTopkFlatCpu 的区别

| 方面 | FaissTopkFlatCpu | FaissTopkFlatFp32Cpu |
|------|-------------|------------------|
| 输入距离类型 | DT_FLOAT16 | DT_FLOAT |
| 输出距离类型 | DT_FLOAT16 | DT_FLOAT |
| 精度 | 半精度 | 单精度 |
| 适用场景 | 普通精度需求 | 高精度需求 |

## 测试说明

在 `test/` 目录下直接运行 `test.sh` 即可完成单算子测试：

```bash
cd test/
bash test.sh
```

`test.sh` 执行以下三个步骤：

1. **生成测试数据**：`python3 faiss_topk_flat_fp32_cpu_generate.py` — 生成随机距离数据、burst 极值及配置元数据
2. **运行 NPU 计算**：编译并执行 `test_faiss_topk_flat_fp32_cpu.cpp`，调用 `aclnnFaissTopkFlatFp32Cpu` 算子，输出 NPU 计算结果
3. **验证结果**：`python3 faiss_topk_flat_fp32_cpu_compare.py` — 对比 Python 基准与 NPU 结果，输出误差报告

环境要求：

- 已安装 CANN 工具链，并设置 `ASCEND_INSTALL_PATH` 或 `ASCEND_HOME_PATH` 环境变量
- 已编译安装自定义算子包，并设置 `ASCEND_CUSTOM_OPP_PATH` 环境变量
