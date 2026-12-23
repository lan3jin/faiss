# FaissDistFlatHamming

## 功能说明

计算二值查询向量（packed uint8）与二值底库向量之间的 Hamming 距离，用于 FAISS NPU 二值 Flat 检索。

核心计算：算子内部采用 **INT4 matmul**，先将 packed 位展开为 ±1（bit=1 → +1，bit=0 → -1）再做内积，输出原始点积 `dot`（float16）。点积与 Hamming 距离满足：

$$dot(q, x) = \sum_i sgn(q_i) \cdot sgn(x_i) = dim - 2 \cdot hamming(q, x)$$

$$hamming(q, x) = \frac{dim - dot(q, x)}{2}$$

算子只输出点积，Hamming 距离由 FAISS 主机侧按上式还原。输出值越大表示点积越大、Hamming 距离越小。

算子采用两段式接口，需先调用 `aclnnFaissDistFlatHammingGetWorkspaceSize` 获取 workspace 大小及执行器，再调用 `aclnnFaissDistFlatHamming` 执行计算。

## 参数说明

### 输入

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| query | DT_UINT8 | `(queryNum, codeSize)` | packed 查询矩阵，`codeSize = dim / 8` |
| base | DT_UINT8 | `(blockSize / R, codeSize / 32, R, 32)` | 底库向量，按 4D 分组布局存储：每组 R 个向量（`R ≥ 1`，无需固定，配套测试用 16），组内每个向量按 32 字节分段重排。`blockSize = shape[0] * shape[2]`，`shape[3]` 固定为 32 |
| actualSize | DT_UINT32 | `(coreNum, 8)` | 信息向量。索引 0 = 有效底库向量数 `actualNum`，其余字段保留。`coreNum` 为芯片 AIV 核数（Ascend910B 为 40），须与实际 AIV 核数一致，否则 tiling 校验失败 |

### 输出

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| dist | DT_FLOAT16 | `(queryNum, blockSize)` | 原始点积结果矩阵，越大表示越相似 |
| maxDist | DT_FLOAT16 | `(queryNum, ceil(blockSize / 128) * 2)` | 点积极值结果。对每个查询，每 128 个连续点积计算一个最大值及其位置，交替排列（value, position, value, position, ...） |
| flag | DT_UINT16 | `(coreNum, 16)` | 完成标志向量，初始化为全 0。每个 AIV 核完成计算后将对应行 16 个元素整行置 1 |

### 约束

- `dim ∈ {256, 512, 1024}`，且 `codeSize = dim / 8` 为 32 的倍数
- `blockSize`（即 `shape[0] * shape[2]`）为 128（BURST_LEN）的倍数
- `base` 的 `shape[3]` 固定为 32，`shape[2]`（每组行数）仅需 ≥ 1；数据需按 4D 分组布局存储
- `queryNum ≤ 256`
- 支持芯片：Ascend910B、Ascend910_93

## 调用说明

### 单算子 aclnn 调用

```cpp
#include "acl/acl.h"
#include "aclnn_faiss_dist_flat_hamming.h"

// 第一段：获取 workspace 大小和执行器
aclnnStatus aclnnFaissDistFlatHammingGetWorkspaceSize(
    const aclTensor* query,       // 查询向量 [queryNum, codeSize]  DT_UINT8
    const aclTensor* base,        // 底库向量 [blockSize/32, codeSize/32, 32, 32]  DT_UINT8
    const aclTensor* actualSize,  // 信息向量 [coreNum, 8]  DT_UINT32
    const aclTensor* dist,        // 输出点积 [queryNum, blockSize]  DT_FLOAT16
    const aclTensor* maxDist,     // 输出极值 [queryNum, ceil(blockSize/128)*2]  DT_FLOAT16
    const aclTensor* flag,        // 完成标志 [coreNum, 16]  DT_UINT16
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

// 第二段：执行计算
aclnnStatus aclnnFaissDistFlatHamming(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    const aclrtStream stream);
```

完整调用示例参见 [test_faiss_dist_flat_hamming.cpp](test/test_faiss_dist_flat_hamming.cpp)。

### Faiss 端到端调用

FaissDistFlatHamming 算子本身不直接对外暴露，而是作为 `faiss.NpuIndexBinaryFlat` 索引的 Hamming 距离计算环节被调用。`search()` 方法内部会依次执行 FaissDistFlatHamming 和 TopK 两个算子，并在主机侧将点积结果还原为 Hamming 距离：

```python
import faiss

resources = faiss.StandardNpuResources().getResources()

config = faiss.NpuIndexBinaryFlatConfig()
config.device = 0

d = 512
npu_index = faiss.NpuIndexBinaryFlat(resources, d, config)
npu_index.add(xb)                 # xb: packed uint8 array, shape (nb, d/8)
D, I = npu_index.search(xq, 10)   # xq: packed uint8 array, shape (nq, d/8)，走 Hamming 路径
```

完整精度对比测试参见 [test_binary_flat_accuracy.py](../../../test/scripts/test_binary_flat_accuracy.py)，性能测试参见 [test_binary_flat_performance.py](../../../test/scripts/test_binary_flat_performance.py)。

## 测试说明

在 `test/` 目录下直接运行 `test.sh` 即可完成单算子测试：

```bash
cd test/
bash test.sh
```

`test.sh` 执行以下三个步骤：

1. **生成测试数据**：`python3 faiss_dist_flat_hamming_generate.py` — 生成 packed uint8 输入数据和 Python 基准 Hamming 距离
2. **运行 NPU 计算**：编译并执行 `test_faiss_dist_flat_hamming.cpp`，调用 `aclnnFaissDistFlatHamming` 算子，输出 NPU 计算结果
3. **验证结果**：`python3 faiss_dist_flat_hamming_compare.py` — 对比 Python 基准与 NPU 结果，输出误差报告

环境要求：

- 已安装 CANN 工具链，并设置 `ASCEND_INSTALL_PATH` 或 `ASCEND_HOME_PATH` 环境变量
- 已编译安装自定义算子包，并设置 `ASCEND_CUSTOM_OPP_PATH` 环境变量
