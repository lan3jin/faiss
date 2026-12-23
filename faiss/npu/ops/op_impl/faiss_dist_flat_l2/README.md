# FaissDistFlatL2

## 功能说明

计算查询向量（queries）与底库向量（shaped）之间的 L2 欧氏距离，支持基于 mask 的过滤，并计算每个 batch 区间内的距离极小值（最小值及位置），用于向量检索场景中的高效搜索。

核心计算：

$$dist[i][j] = \|queries[i]\|^2 + \|shaped[j]\|^2 - 2 \cdot \text{dot}(queries[i], shaped[j])$$

算子内部通过两次矩阵乘法实现：先计算查询向量的自内积（`query × query^T`）得到 `||query||²`，再计算查询与底库的内积（`query × shaped^T`），最后通过向量运算组合得到 L2 距离。中间计算使用 float32 提升精度，最终输出转回 float16。

算子采用两段式接口，需先调用 `aclnnFaissDistFlatL2GetWorkspaceSize` 获取 workspace 大小及执行器，再调用 `aclnnFaissDistFlatL2` 执行计算。

## 参数说明

### 输入

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| queries | DT_FLOAT16 | `(queryNum, dim)` | 查询向量矩阵 |
| mask | DT_UINT8 | `(queryNum, ntotal_rounded_to_8)` | 过滤掩码，每个 bit 表示一个底库向量的有效性：0=无效，1=有效。长度为 `ntotal` 向上取整到 8 的倍数 |
| shaped | DT_FLOAT16 | `(blockSize / zregion_height, dim / 16, zregion_height, 16)` | 底库向量，Z 区间排布。仅前 `actualNum` 个向量有效（由 `actualSize` 指定） |
| L2PreNorm | DT_FLOAT16 | `(blockSize,)` | 底库向量的 L2 范数平方预计算值，即 `\|\|shaped[j]\|\|²`，由调用方预先计算 |
| actualSize | DT_UINT32 | `(core_num, 8)` | 信息向量，`core_num` 为 AICORE 核数。各字段含义：索引 0 = 有效底库向量数 `actualNum`；索引 1 = mask 块偏移；索引 2 = mask 长度；索引 3 = mask 标志（0=不使用 mask，非 0=使用 mask） |

### 输出

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| L2Distance | DT_FLOAT16 | `(queryNum, blockSize)` | L2 距离结果矩阵，`blockSize = 262144` |
| L2DistanceMin | DT_FLOAT16 | `(queryNum, ceil(blockSize / minBatch) * 2)` | 距离极小值结果。对每个查询，每 `minBatch`（64）个连续距离计算一个最小值及其位置，交替排列（value, position, value, position, ...） |
| flag | DT_UINT16 | `(core_num, 16)` | 完成标志向量，初始化为全 0。每个 AICORE 完成计算后将对应行的首个元素置 1 |

### 约束

- `dim`：需为 16 的倍数（CUBE_ALIGN 对齐）
- `minBatch`：固定为 64
- `blockSize`：固定为 262144
- `codeSizeEachLoop`：256
- `querySizeEachLoop`：最大 48
- `L2PreNorm` 需由调用方预先计算，内容为每个底库向量的 L2 范数平方
- 支持芯片：Ascend910B、Ascend910_93、ascend950

## 调用说明

### 单算子 aclnn 调用

```cpp
#include "acl/acl.h"
#include "aclnn_faiss_dist_flat_l2.h"

// 第一段：获取 workspace 大小和执行器
aclnnStatus aclnnFaissDistFlatL2GetWorkspaceSize(
  const aclTensor *queries,     // 查询向量 [queryNum, dim]  DT_FLOAT16
  const aclTensor *mask,        // 过滤掩码 [queryNum, ntotal_rounded_to_8]  DT_UINT8
  const aclTensor *shaped,      // 底库向量 Z区间排布  DT_FLOAT16
  const aclTensor *l2PreNorm,   // 库向量L2范数平方 [blockSize]  DT_FLOAT16
  const aclTensor *actualSize,  // 信息向量 [core_num, 8]  DT_UINT32
  aclTensor       *l2Distance,      // 输出L2距离 [queryNum, blockSize]  DT_FLOAT16
  aclTensor       *l2DistanceMin,   // 输出极小值 [queryNum, ceil(blockSize/minBatch)*2]  DT_FLOAT16
  aclTensor       *flag,           // 完成标志 [core_num, 16]  DT_UINT16
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor);

// 第二段：执行计算
aclnnStatus aclnnFaissDistFlatL2(
  void              *workspace,
  uint64_t           workspaceSize,
  aclOpExecutor     *executor,
  const aclrtStream  stream);
```

完整调用示例参见 [test_faiss_dist_flat_l2.cpp](test/test_faiss_dist_flat_l2.cpp)。

### Faiss 端到端调用

FaissDistFlatL2 算子本身不直接对外暴露，而是作为 `faiss.NpuIndexFlatL2` 索引的 L2 距离计算环节被调用。`search()` 方法内部会依次执行 FaissDistFlatL2 和 TopK 两个算子，完成完整的向量检索流程：

```python
import faiss

# 创建 NPU 资源和索引
res_helper = faiss.StandardNpuResources()
resources = res_helper.getResources()

config = faiss.NpuIndexFlatConfig()
config.device = 0
config.useFloat16 = True

d = 128
npu_index = faiss.NpuIndexFlatL2(resources, d, config)

# 添加底库向量（输入为 float32，useFloat16=True 时内部自动转为 float16 再存入底库）
npu_index.add(xb)  # xb: numpy float32 array, shape (nb, d)

# 搜索
D, I = npu_index.search(xq, k=10)
```

完整精度对比测试参见 [test_flat_accuracy.py](../../../test/scripts/test_flat_accuracy.py)。

## 测试说明

在 `test/` 目录下直接运行 `test.sh` 即可完成单算子测试：

```bash
cd test/
bash test.sh
```

`test.sh` 执行以下三个步骤：

1. **生成测试数据**：`python3 faiss_dist_flat_l2_generate.py` — 生成随机查询向量和底库向量，并计算 Python 基准结果
2. **运行 NPU 计算**：编译并执行 `test_faiss_dist_flat_l2.cpp`，调用 `aclnnFaissDistFlatL2` 算子，输出 NPU 计算结果
3. **验证结果**：`python3 faiss_dist_flat_l2_compare.py` — 对比 Python 基准与 NPU 结果，输出误差报告

环境要求：

- 已安装 CANN 工具链，并设置 `ASCEND_INSTALL_PATH` 或 `ASCEND_HOME_PATH` 环境变量
- 已编译安装自定义算子包，并设置 `ASCEND_CUSTOM_OPP_PATH` 环境变量
