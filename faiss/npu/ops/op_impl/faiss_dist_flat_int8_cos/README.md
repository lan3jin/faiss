# FaissDistFlatInt8Cos

## 功能说明

计算 INT8 量化查询向量与 INT8 底库向量之间的缩放余弦相似度，用于 FAISS NPU INT8 Flat IP 检索路径，其中 IP 模式表示余弦风格的归一化 INT8 相似度。

对于查询向量 `q` 和底库向量 `x`，算子核心计算为：

$$score = dot(q, x) \times 0.01 \times queryInvNorm[q] \times baseInvNorm[x]$$

`queryInvNorm` 和 `baseInvNorm` 是从 INT8 向量计算得到的 float16 倒数范数。输出为 float16。FAISS 将原始算子输出除以 `0.01` 还原为实际距离。

算子采用两段式接口，需先调用 `aclnnFaissDistFlatInt8CosGetWorkspaceSize` 获取 workspace 大小及执行器，再调用 `aclnnFaissDistFlatInt8Cos` 执行计算。

## 参数说明

### 输入

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| query | INT8 | `(queryNum, dim)` | 量化后的查询矩阵 |
| mask | UINT8 | `(queryNum, ceil(blockSize / 8))` | 可选位掩码，每个 bit 表示一个底库向量的有效性。设 `attr[3] = 0` 可禁用 mask |
| base | INT8 | `(blockSize / 16, dim / 32, 16, 32)` | 底库向量。GM 缓冲区按行主序 `[blockSize, dim]` 使用；4D shape 仅作为 tiling 元数据 |
| queryNorm | FLOAT16 | `(ceil(queryNum / 16) * 16,)` | 每个查询向量的 INT8 倒数范数，补齐到 16 对齐 |
| baseNorm | FLOAT16 | `(blockSize,)` | 每个底库向量的 INT8 倒数范数 |
| attr | UINT32 | `(coreNum, 16)` | 信息向量。索引 0 = 有效底库向量数；索引 1 = mask 基准偏移；索引 2 = mask 长度；索引 3 = mask 启用标志（0=不使用，非 0=使用） |

### 输出

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| dist | FLOAT16 | `(queryNum, blockSize)` | 缩放余弦相似度结果矩阵 |
| maxDist | FLOAT16 | `(queryNum, ceil(blockSize / 64) * 2)` | 距离极值结果。对每个查询，每 64 个连续相似度计算一个最大值及其位置，交替排列（value, position, value, position, ...） |
| flag | UINT16 | `(coreNum, 16)` | 完成标志向量，初始化为全 0。每个 AICORE 完成计算后将对应行的首个元素置 1 |

### 约束

- `dim >= 64`
- `dim % 32 == 0`
- `blockSize % 16 == 0`
- 底库数据在内存中需为行主序
- 支持芯片：参见 `op_host/faiss_dist_flat_int8_cos_def.cpp`

## 调用说明

### 单算子 aclnn 调用

```cpp
#include "acl/acl.h"
#include "aclnn_faiss_dist_flat_int8_cos.h"

// 第一段：获取 workspace 大小和执行器
aclnnStatus aclnnFaissDistFlatInt8CosGetWorkspaceSize(
    const aclTensor* query,       // 查询向量 [queryNum, dim]  INT8
    const aclTensor* mask,        // 过滤掩码 [queryNum, ceil(blockSize/8)]  UINT8
    const aclTensor* base,        // 底库向量 [blockSize/16, dim/32, 16, 32]  INT8
    const aclTensor* queryNorm,   // 查询倒数范数 [ceil(queryNum/16)*16]  FLOAT16
    const aclTensor* baseNorm,    // 底库倒数范数 [blockSize]  FLOAT16
    const aclTensor* attr,        // 信息向量 [coreNum, 16]  UINT32
    const aclTensor* dist,        // 输出距离 [queryNum, blockSize]  FLOAT16
    const aclTensor* maxDist,     // 输出极值 [queryNum, ceil(blockSize/64)*2]  FLOAT16
    const aclTensor* flag,        // 完成标志 [coreNum, 16]  UINT16
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

// 第二段：执行计算
aclnnStatus aclnnFaissDistFlatInt8Cos(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

完整调用示例参见 [test_faiss_dist_flat_int8_cos.cpp](test/test_faiss_dist_flat_int8_cos.cpp)。

### Faiss 端到端调用

FaissDistFlatInt8Cos 算子本身不直接对外暴露，而是作为 `faiss.NpuIndexFlatIP` 索引在 INT8 存储模式下的余弦相似度计算环节被调用。配置 INT8 存储后，`search()` 方法内部会依次执行 FaissDistFlatInt8Cos 和 TopK 两个算子，完成完整的向量检索流程：

```python
import faiss

resources = faiss.StandardNpuResources().getResources()

config = faiss.NpuIndexFlatConfig()
config.device = 0
config.storageType = faiss.NpuFlatStorageInt8

index = faiss.NpuIndexFlatIP(resources, 128, config)
index.add(xb)          # xb: int8 numpy array
D, I = index.search(xq, 10)
```

完整精度对比测试参见 [test_flat_accuracy.py](../../../test/scripts/test_flat_accuracy.py)。

## 测试说明

在 `test/` 目录下直接运行 `test.sh` 即可完成单算子测试：

```bash
cd test/
bash test.sh
```

`test.sh` 执行以下三个步骤：

1. **生成测试数据**：`python3 faiss_dist_flat_int8_cos_generate.py` — 生成 INT8 输入数据和 Python 基准参考结果
2. **运行 NPU 计算**：编译并执行 `test_faiss_dist_flat_int8_cos.cpp`，调用 `aclnnFaissDistFlatInt8Cos` 算子，输出 `int8_cos_dist_cpp.bin`
3. **验证结果**：`python3 faiss_dist_flat_int8_cos_compare.py` — 对比 Python 基准与 NPU 结果，输出误差报告

环境要求：

- 已安装 CANN 工具链，并设置 `ASCEND_INSTALL_PATH` 或 `ASCEND_HOME_PATH` 环境变量，或 CANN 安装于 `/usr/local/Ascend/cann`
- 已编译安装自定义算子包，并设置 `ASCEND_CUSTOM_OPP_PATH` 环境变量
