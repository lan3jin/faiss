# FaissTopkIvfpqL3Cpu

## 功能说明

对 IVFPQ 搜索过程中各 tile 的 TopK 结果进行归并，返回全局 TopK 距离值及对应标签。算子运行在 AICPU 上，采用堆（Heap）数据结构实现高效的跨 tile TopK 筛选。

核心功能：
- 遍历所有 tile 的 TopK 结果，维护大小为 k 的堆，筛选全局 top-k 个距离及标签
- 支持升序（L2 距离取最小）和降序（内积距离取最大）两种排序方向
- 通过 opflag 同步等待各 tile 的计算完成
- 多线程并行处理不同查询（query），提升计算效率
- 最后一个 tile 完成后对堆结果重排序，输出有序的 top-k 结果

算子采用两段式接口，需先调用 `aclnnFaissTopkIvfpqL3CpuGetWorkspaceSize` 获取 workspace 大小及执行器，再调用 `aclnnFaissTopkIvfpqL3Cpu` 执行计算。

## 参数说明

### 输入

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| topkLabels | DT_INT64 | `(tileNum, nq, k)` | 各 tile 的 TopK 标签矩阵，每个 tile 包含 nq 个查询的 k 个标签 |
| topkDists | DT_FLOAT | `(tileNum, nq, k)` | 各 tile 的 TopK 距离矩阵，每个 tile 包含 nq 个查询的 k 个距离值 |
| opflag | DT_UINT16 | `(tileNum, coreNum, flagSize)` | 完成标志向量，`flagSize = 16`。FaissTopkIvfpqL3Cpu 等待对应标志置位后才开始处理该 tile |
| attr | DT_INT64 | `(4,)` | 属性向量，4 个字段含义见下表 |

**attr 属性向量字段说明：**

| 索引 | 字段名 | 说明 |
|------|--------|------|
| 0 | asc | 排序方向：0=降序（内积取最大），1=升序（L2 取最小） |
| 1 | k | TopK 的 k 值 |
| 2 | tileNum | tile 数量（tileNum = tileNum * segNum） |
| 3 | nq | 查询数量（batchNum） |

### 输出

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| outdists | DT_FLOAT | `(nq, k)` | 全局 TopK 距离结果，已按排序方向排列 |
| outlabels | DT_INT64 | `(nq, k)` | 全局 TopK 标签结果（底库向量全局索引） |

### 约束

- `topkLabels` 数据类型仅支持 DT_INT64
- `topkDists` 数据类型仅支持 DT_FLOAT
- `opflag` 数据类型固定为 DT_UINT16
- `attr` 数据类型固定为 DT_INT64，长度固定为 4
- `flagSize` 固定为 16
- `flagNum` 固定为 1
- 算子运行在 AICPU 上（非 AICORE）

## 调用说明

### 单算子 aclnn 调用

```cpp
#include "acl/acl.h"
#include "aclnn_faiss_topk_ivfpq_l3_cpu.h"

// 第一段：获取 workspace 大小和执行器
aclnnStatus aclnnFaissTopkIvfpqL3CpuGetWorkspaceSize(
  const aclTensor *topkLabels,   // 各 tile TopK 标签 [tileNum, nq, k]  DT_INT64
  const aclTensor *topkDists,    // 各 tile TopK 距离 [tileNum, nq, k]  DT_FLOAT
  const aclTensor *opflag,       // 完成标志 [tileNum, coreNum, flagSize]  DT_UINT16
  const aclTensor *attr,         // 属性向量 [4]  DT_INT64
  aclTensor       *outdists,     // 输出距离 [nq, k]  DT_FLOAT
  aclTensor       *outlabels,    // 输出标签 [nq, k]  DT_INT64
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor);

// 第二段：执行计算
aclnnStatus aclnnFaissTopkIvfpqL3Cpu(
  void              *workspace,
  uint64_t           workspaceSize,
  aclOpExecutor     *executor,
  const aclrtStream  stream);
```

完整调用示例参见 [test_faiss_topk_ivfpq_l3_cpu.cpp](test/test_faiss_topk_ivfpq_l3_cpu.cpp)。

### 算法内部调用

FaissTopkIvfpqL3Cpu 算子不直接对外暴露，而是作为 Faiss IVFPQ 索引搜索流程的一部分被调用。内部依次执行：

1. **FaissDistIvfpqL2**（AICORE）：计算查询向量与各 IVF 聚类中心的距离，输出各 tile 的 TopK 结果
2. **FaissTopkIvfpqL3Cpu**（AICPU）：等待各 tile 计算完成（通过 opflag 同步），对所有 tile 的 TopK 结果进行归并，输出全局 TopK

## 测试说明

在 `test/` 目录下直接运行 `test.sh` 即可完成单算子测试：

```bash
cd test/
bash test.sh
```

`test.sh` 执行以下三个步骤：

1. **生成测试数据**：`python3 faiss_topk_ivfpq_l3_cpu_generate.py` — 生成随机各 tile 的 TopK 距离和标签数据
2. **运行 NPU 计算**：编译并执行 `test_faiss_topk_ivfpq_l3_cpu.cpp`，调用 `aclnnFaissTopkIvfpqL3Cpu` 算子，输出 NPU 计算结果
3. **验证结果**：`python3 faiss_topk_ivfpq_l3_cpu_compare.py` — 对比 Python 基准与 NPU 结果，输出误差报告

环境要求：

- 已安装 CANN 工具链，并设置 `ASCEND_INSTALL_PATH` 或 `ASCEND_HOME_PATH` 环境变量
- 已编译安装自定义算子包，并设置 `ASCEND_CUSTOM_OPP_PATH` 环境变量
