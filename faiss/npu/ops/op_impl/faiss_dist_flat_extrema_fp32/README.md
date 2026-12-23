# FaissDistFlatExtremaFp32

## 功能说明

计算查询向量（query）与底库向量（codes）之间的距离分数，并计算每个 segment 区间内的距离极值，所有计算在 float32 精度下完成，用于向量检索场景中的高效搜索。通过属性 `metric_type` 选择度量：

- `metric_type = 1`（L2）：输出欧氏距离
- `metric_type = 0`（INNER_PRODUCT）：输出内积 `<query, codes>`

L2 模式核心计算：

$$dist[i][j] = \|\text{query}[i]\|^2 + \|\text{codes}[j]\|^2 - 2 \cdot \text{dot}(\text{query}[i], \text{codes}[j])$$

算子内部通过两级流水实现：Cube 单元计算查询与底库的内积矩阵乘（`query × codes^T`），Vector 单元计算查询向量的 L2 范数平方、底库向量的 L2 范数平方（由 `codes_double` 输入提供），最后组合得到 L2 距离并归约出每 64 个距离的极值；IP 模式直接消费 Cube 内积结果，跳过范数计算。

算子采用两段式接口，需先调用 `aclnnFaissDistFlatExtremaFp32GetWorkspaceSize` 获取 workspace 大小及执行器，再调用 `aclnnFaissDistFlatExtremaFp32` 执行计算。

## 参数说明

### 输入

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| query | DT_FLOAT | `(queryNum, dim)` | 查询向量矩阵 |
| codes | DT_FLOAT | `(codesNum, dim)` | 底库向量矩阵 |
| codes_double | DT_FLOAT | `(codesNum,)` | 底库向量的 L2 范数平方预计算值，即 `\|\|codes[j]\|\|²`，由调用方预先计算；仅 L2 模式使用，IP 模式可传零值占位 |

### 属性

| 属性名 | 数据类型 | 取值 | 说明 |
|--------|----------|------|------|
| metric_type | int64_t | 0 或 1 | 度量类型：`0 = INNER_PRODUCT`（输出内积 `<query, codes>`，数值越大越相似）；`1 = L2`（输出欧氏距离，数值越小越相似，需 `codes_double` 提供 `\|\|codes\|\|²`） |

### 输出

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| dist_result | DT_FLOAT | `(queryNum, codesNum)` | 距离/分数结果矩阵：L2 模式下为欧氏距离，IP 模式下为内积 `<query, codes>` |
| min_result | DT_FLOAT | `(queryNum, ceil(codesNum / 64) * 2)` | 每 segment（64 个分数）归约一个极值，极值后跟随位置索引，交替排列。L2 模式取极小值（最小距离），IP 模式取极大值（最大内积，供 TopK 剪枝用） |
| flag_shape | DT_UINT16 | `(40, 16)` | 完成标志向量，初始化为全 0，每个 AICORE 完成计算后将对应行的首个元素置 1 |

### 约束

- `dim`：需为 16 的倍数（CUBE_ALIGN 对齐）
- `codesNum`：需为 64 的倍数（REDUCE_SIZE 对齐）
- `metric_type`：必填属性，取值仅限 0（INNER_PRODUCT）或 1（L2）
- `codes_double` 需由调用方预先计算，内容为每个底库向量的 L2 范数平方；仅 L2 模式需要
- 支持芯片：Ascend910B、Ascend910_93、Ascend950

## 调用说明

### 单算子 aclnn 调用

```cpp
#include "acl/acl.h"
#include "aclnn_faiss_dist_flat_extrema_fp32.h"

// 第一段：获取 workspace 大小和执行器
aclnnStatus aclnnFaissDistFlatExtremaFp32GetWorkspaceSize(
  const aclTensor *query,         // 查询向量 [queryNum, dim]  DT_FLOAT
  const aclTensor *codes,         // 底库向量 [codesNum, dim]  DT_FLOAT
  const aclTensor *codes_double,  // 库向量 L2 范数平方 [codesNum]  DT_FLOAT（IP 模式传零占位）
  int64_t          metric_type,   // 度量类型: 0 = INNER_PRODUCT, 1 = L2
  aclTensor       *dist_result,   // 输出距离/内积 [queryNum, codesNum]  DT_FLOAT
  aclTensor       *min_result,    // 输出极值 [queryNum, ceil(codesNum/64)*2]  DT_FLOAT
  aclTensor       *flag_shape,    // 完成标志 [40, 16]  DT_UINT16
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor);

// 第二段：执行计算
aclnnStatus aclnnFaissDistFlatExtremaFp32(
  void              *workspace,
  uint64_t           workspaceSize,
  aclOpExecutor     *executor,
  const aclrtStream  stream);
```

## 测试说明

在 `test/` 目录下直接运行 `test.sh` 即可完成单算子测试：

```bash
cd test/
bash test.sh
```

`test.sh` 执行以下三个步骤：

1. **生成测试数据**：`python3 faiss_dist_flat_extrema_fp32_generate.py` — 生成随机查询向量和底库向量，并计算 Python 基准结果
2. **运行 NPU 计算**：编译并执行 `test_faiss_dist_flat_extrema_fp32.cpp`，调用 `aclnnFaissDistFlatExtremaFp32` 算子，输出 NPU 计算结果
3. **验证结果**：`python3 faiss_dist_flat_extrema_fp32_compare.py` — 对比 Python 基准与 NPU 结果，输出误差报告

环境要求：

- 已安装 CANN 工具链，并设置 `ASCEND_INSTALL_PATH` 或 `ASCEND_HOME_PATH` 环境变量
- 已编译安装自定义算子包，并设置 `ASCEND_CUSTOM_OPP_PATH` 环境变量
