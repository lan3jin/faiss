# FaissDistBinaryFloat

## 功能说明

计算 fp16 查询向量与二值底库向量（packed uint8）之间的相似度，用于 FAISS NPU 二值 Flat 检索的 float 搜索模式（底库为二值、查询为 float）。

核心计算：算子内部采用 **FP16 matmul**，将 packed 位映射为 ±1（bit=1 → +1，bit=0 → -1）后与 fp16 查询向量做内积，得到原始相似度，等价于 IP 语义（越大越相似）：

$$sim(q, x) = \sum_k q_k \cdot sgn(x_k)$$

算子采用两段式接口，需先调用 `aclnnFaissDistBinaryFloatGetWorkspaceSize` 获取 workspace 大小及执行器，再调用 `aclnnFaissDistBinaryFloat` 执行计算。

## 参数说明

### 输入

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| query | DT_FLOAT16 | `(queryNum, dim)` | fp16 查询矩阵（全维度 `dim`） |
| base | DT_UINT8 | `(blockSize / 32, codeSize / 32, 32, 32)` | 底库向量，按 4D 分组布局存储：每 32 个向量为一组，组内每个向量按 32 字节分段重排。4D shape 同时决定 tiling 的分组粒度。`codeSize = dim / 8` |
| actualSize | DT_UINT32 | `(coreNum, 8)` | 信息向量。索引 0 = 有效底库向量数 `actualNum`，其余字段保留 |

### 输出

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| dist | DT_FLOAT16 | `(queryNum, blockSize)` | 原始相似度结果矩阵，越大表示越相似 |
| maxDist | DT_FLOAT16 | `(queryNum, ceil(blockSize / 128) * 2)` | 相似度极值结果。对每个查询，每 128 个连续相似度计算一个最大值及其位置，交替排列（value, position, value, position, ...） |
| flag | DT_UINT16 | `(coreNum, 16)` | 完成标志向量，初始化为全 0。每个 AICORE 完成计算后将对应行的首个元素置 1 |

### 约束

- `dim ∈ {256, 512, 1024}`，且 `codeSize = dim / 8` 为 32 的倍数
- `blockSize`（即 `shape[0] * shape[2]`）为 128（BURST_LEN）的倍数
- `base` 的 `shape[3]` 固定为 32，数据需按 4D 分组布局存储
- `queryNum ≤ 256`
- 支持芯片：Ascend910B、Ascend910_93

## 调用说明

### 单算子 aclnn 调用

```cpp
#include "acl/acl.h"
#include "aclnn_faiss_dist_binary_float.h"

// 第一段：获取 workspace 大小和执行器
aclnnStatus aclnnFaissDistBinaryFloatGetWorkspaceSize(
    const aclTensor* query,       // 查询向量 [queryNum, dim]  DT_FLOAT16
    const aclTensor* base,        // 底库向量 [blockSize/32, codeSize/32, 32, 32]  DT_UINT8
    const aclTensor* actualSize,  // 信息向量 [coreNum, 8]  DT_UINT32
    const aclTensor* dist,        // 输出相似度 [queryNum, blockSize]  DT_FLOAT16
    const aclTensor* maxDist,     // 输出极值 [queryNum, ceil(blockSize/128)*2]  DT_FLOAT16
    const aclTensor* flag,        // 完成标志 [coreNum, 16]  DT_UINT16
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

// 第二段：执行计算
aclnnStatus aclnnFaissDistBinaryFloat(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    const aclrtStream stream);
```

完整调用示例参见 [test_faiss_dist_binary_float.cpp](test/test_faiss_dist_binary_float.cpp)。

### Faiss 端到端调用

FaissDistBinaryFloat 算子本身不直接对外暴露，而是作为 `faiss.NpuIndexBinaryFlat` 索引在 float 搜索模式下的相似度计算环节被调用。`search()` 方法内部按查询 dtype 分派：uint8 查询走 Hamming 路径，浮点查询走该算子并依次执行 FaissDistBinaryFloat 和 TopK 两个算子：

```python
import faiss

resources = faiss.StandardNpuResources().getResources()

config = faiss.NpuIndexBinaryFlatConfig()
config.device = 0

d = 512
npu_index = faiss.NpuIndexBinaryFlat(resources, d, config)
npu_index.add(xb)                 # xb: packed uint8 array, shape (nb, d/8)
D, I = npu_index.search(xq, 10)   # xq: float32 array, shape (nq, d)，内部转为 fp16 走 BinaryFloat 路径
```

完整精度对比测试参见 [test_binary_flat_accuracy.py](../../../test/scripts/test_binary_flat_accuracy.py)，性能测试参见 [test_binary_flat_performance.py](../../../test/scripts/test_binary_flat_performance.py)。

## 测试说明

在 `test/` 目录下直接运行 `test.sh` 即可完成单算子测试：

```bash
cd test/
bash test.sh
```

`test.sh` 执行以下三个步骤：

1. **生成测试数据**：`python3 faiss_dist_binary_float_generate.py` — 生成 fp16 查询、packed uint8 底库及 Python 基准相似度
2. **运行 NPU 计算**：编译并执行 `test_faiss_dist_binary_float.cpp`，调用 `aclnnFaissDistBinaryFloat` 算子，输出 NPU 计算结果
3. **验证结果**：`python3 faiss_dist_binary_float_compare.py` — 对比 Python 基准与 NPU 结果，输出误差报告

环境要求：

- 已安装 CANN 工具链，并设置 `ASCEND_INSTALL_PATH` 或 `ASCEND_HOME_PATH` 环境变量
- 已编译安装自定义算子包，并设置 `ASCEND_CUSTOM_OPP_PATH` 环境变量
