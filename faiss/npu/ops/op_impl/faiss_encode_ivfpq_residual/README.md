# FaissEncodeIvfpqResidual

## 功能说明

`FaissEncodeIvfpqResidual` 是 IVFPQ add 路径中的残差编码算子，负责在粗量化分配完成后，对每条向量的残差（query 减去所属 centroid）进行 PQ 编码，输出每条向量在每个子空间上的 PQ code。

在 IVFPQ add 流程中，`FaissAssignIvfpqCoarse` 先确定每条向量所属的粗量化 centroid，然后本算子计算残差向量并将残差编码为 PQ code。编码过程对每个子空间独立进行：计算残差子向量与 codebook 中所有 codeword 的 L2 距离，选择距离最小的 codeword 索引作为 PQ code。

核心编码逻辑如下：

$$
\mathrm{code}[i][m] = \arg\min_{k \in [0, 255]} \left\| \mathrm{residual}[i][m] - \mathrm{codebook}[m][k] \right\|^2
$$

其中：

- $\mathrm{residual}[i] = \mathrm{query}[i] - \mathrm{centroids}[\mathrm{assignments}[i]]$
- $\mathrm{residual}[i][m]$ 是第 $i$ 条向量在第 $m$ 个子空间上的残差子向量
- $\mathrm{codebook}[m][k]$ 是第 $m$ 个子空间上第 $k$ 个 codeword
- 距离计算为 L2 平方距离：$\sum_{d} (\mathrm{residual}_d - \mathrm{codeword}_d)^2$

如果某条向量的 `assignments[i]` 超出 `[0, nlist)` 范围，则该向量在所有子空间上的 PQ code 均设为 `-1`。

算子采用 aclnn 两段式接口：

1. 调用 `aclnnFaissEncodeIvfpqResidualGetWorkspaceSize` 获取 workspace 大小和 executor。
2. 调用 `aclnnFaissEncodeIvfpqResidual` 执行 kernel。

## 参数说明

### 输入

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| query | DT_FLOAT | `(batch, dim)` | 原始向量矩阵 |
| centroids | DT_FLOAT | `(nlist, dim)` | 聚类中心矩阵 |
| assignments | DT_INT32 | `(batch)` | 每条向量所属的粗量化 centroid label，由 `FaissAssignIvfpqCoarse` 输出 |
| codebook | DT_FLOAT | `(subSpaceNum, ksub, dSub)` | PQ codebook。每个子空间包含 `ksub` 个 codeword，每个 codeword 维度为 `dSub` |

### 输出

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| codes | DT_INT32 | `(batch, subSpaceNum)` | 每条向量在每个子空间上的 PQ code（0 到 255）。若 assignments 无效则为 -1 |

### 约束

- `query` 必须为 2 维，shape 为 `(batch, dim)`。
- `centroids` 必须为 2 维，shape 为 `(nlist, dim)`，且 `centroids` 的 dim 与 `query` 的 dim 必须一致。
- `assignments` 必须为 1 维，shape 为 `(batch)`。
- `codebook` 必须为 3 维，shape 为 `(subSpaceNum, ksub, dSub)`。
- `codes` 必须为 2 维，shape 为 `(batch, subSpaceNum)`。
- `ksub` 固定为 `256`。
- `dSub` 必须能被 8 整除。
- `dim` 必须等于 `subSpaceNum * dSub`。
- 支持芯片配置：`ascend910b`、`ascend910_93`、`ascend950`。

## 实现说明

### Host 侧 tiling

Host 侧 tiling 入口为 `op_host/faiss_encode_ivfpq_residual_tiling.cpp`，核心流程：

1. 读取 AIC 核数和 UB 大小。
2. 解析并校验输入 shape：`batch`、`dim`、`nlist`、`subSpaceNum`、`ksub`、`dSub`。
3. 校验 `ksub == 256`、`dSub % 8 == 0`、`dim == subSpaceNum * dSub`。
4. 校验 UB 是否足够容纳 codebook 子块、query/centroid 子向量、残差、距离缓冲区和归约缓冲区。
5. 以 `kVectorsPerTask = 128` 切分 batch 维度，总任务数 `taskNum = vectorTileNum * subSpaceNum`。
6. 设置 `usedCoreNum = min(max((taskNum + 1) / 2, 1), aicNum)`（`(taskNum + 1) / 2` 为向上取整），block dim 使用 `usedCoreNum`（mixed AIC/AIV 模式下每个 block 包含 2 个 vector core）。
7. workspace 仅包含 lib API workspace，无额外用户 workspace。

### Kernel 侧 tiling 数据

Kernel 侧手写 tiling 结构体定义在 `op_kernel/faiss_encode_ivfpq_residual_tiling_data.h`，包含 `batch`、`dim`、`nlist`、`subSpaceNum`、`dSub`、`vectorTile`、`taskNum`、`usedCoreNum`。

### Kernel 计算流程

Kernel 入口为 `op_kernel/faiss_encode_ivfpq_residual.cpp`，使用 mixed AIC/AIV 模式，但实际计算全部在 AIV 侧完成：

```cpp
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
if ASCEND_IS_AIV {
    AscendC::FaissEncodeIvfpqResidual op;
    op.Init(query, centroids, assignments, codebook, codes, tilingData);
    op.Process();
}
```

AIV 侧由 `FaissEncodeIvfpqResidual::Process()` 驱动，每个 vector core 按 `vectorCoreIdx_` 轮询处理 task：

1. **加载 codebook 子块**：`EncodeTile` 将当前子空间的 codebook（256 × dSub 个 float）整体搬入 UB。

2. **逐向量处理**：`EncodeVector` 对每个向量：
   - 读取 `assignments[vectorIdx]`，若 centroid label 无效（`< 0` 或 `>= nlist`），则写出 code = -1。
   - 从 GM 加载 query 子向量和 centroid 子向量到 UB。
   - 计算残差：`residual = query_sub - centroid_sub`。
   - 对 256 个 codeword 逐一计算 L2 平方距离：`diff = residual - codeword[k]`，`dist[k] = sum(diff^2)`。
   - 通过 `WholeReduceMin` 按 64 个 codeword 分段归约，得到每段的最小距离和局部索引。
   - 跨段比较得到全局最小距离对应的 codeword 索引，即为 PQ code。
   - 通过 `DataCopyPad` 将 code 写回 GM。

### 与 IVFPQ add 流程的关系

`FaissEncodeIvfpqResidual` 是 IVFPQ add 流程中的第二步，紧接在 `FaissAssignIvfpqCoarse` 之后：

```text
query + centroids + centroids_sqr
        |
        v
FaissAssignIvfpqCoarse
        |
        v
assignments (粗量化 label)
        |
        v
FaissEncodeIvfpqResidual (+ query + centroids + codebook)
        |
        v
codes (PQ code, shape = (batch, subSpaceNum))
```

## 调用说明

### 单算子 aclnn 调用

```cpp
#include "acl/acl.h"
#include "aclnn_faiss_encode_ivfpq_residual.h"

aclnnStatus aclnnFaissEncodeIvfpqResidualGetWorkspaceSize(
    const aclTensor *query,
    const aclTensor *centroids,
    const aclTensor *assignments,
    const aclTensor *codebook,
    aclTensor *codes,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnFaissEncodeIvfpqResidual(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

完整调用示例见 `test/test_faiss_encode_ivfpq_residual.cpp`。

## 测试说明

在 `test/` 目录下直接运行 `test.sh` 即可完成单算子测试：

```bash
cd test/
bash test.sh
```

`test.sh` 执行以下三个步骤：

1. **生成测试数据**：C++ 测试程序内联生成随机 query、centroids、assignments（含越界和负值边界）和 codebook 数据（`batch=7, dim=32, nlist=64, subSpaceNum=2, dSub=16, ksub=256`），并计算 CPU baseline
2. **运行 NPU 计算**：编译并执行 `test_faiss_encode_ivfpq_residual.cpp`，调用 `aclnnFaissEncodeIvfpqResidual` 算子
3. **验证结果**：对比 CPU baseline（逐 codeword 计算 L2 距离取 argmin）与 NPU 结果，验证 PQ code 正确性

环境要求：

- 已安装 CANN 工具链，并设置 `ASCEND_INSTALL_PATH` 或 `ASCEND_HOME_PATH` 环境变量
- 已编译安装自定义算子包，并设置 `ASCEND_CUSTOM_OPP_PATH` 环境变量
