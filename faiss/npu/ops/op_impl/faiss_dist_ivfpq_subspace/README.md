# FaissDistIvfpqSubspace

## 功能说明

`FaissDistIvfpqSubspace` 是 IVFPQ search 流程中的距离表预计算算子，负责在扫描倒排链之前，预先计算 query 与 PQ codebook 在每个子空间、每个 codeword 上的距离，生成 PQ 查表距离表。

在 IVFPQ 索引中，数据库向量已经被 PQ 压缩成多个子空间 code。检索时如果直接对每条压缩向量逐维计算距离，代价较高；因此先用该算子把 query 和 codebook 的距离预计算成 lookup table。后续 `faiss_dist_ivfpq_ip` 或 `faiss_dist_ivfpq_l2` 只需要根据每条向量的 PQ code 查表并累加，即可得到近似距离。

该算子的输出 `distance` 也就是后续 search distance 算子的 `queryPQ` 输入，shape 为 `(batch, subSpaceNum, ksub)`。对每个 query、每个子空间、每个 codeword，算子计算：

$$
\mathrm{distance}[\mathrm{batch}][m][k] = \mathrm{metric}\left(\mathrm{query_{sub}}[\mathrm{batch}][m], \mathrm{codeBook}[m][k]\right)
$$


其中：

- `metric_type = 0`：Inner Product，输出 `dot(query_sub, codeword)`。
- `metric_type = 1`：L2，输出 `sum((query_sub - codeword)^2)`。

该算子只负责生成 PQ 查表距离表，不扫描 IVF 倒排链，不处理 PQ code 列表，也不做 TopK。倒排链扫描、查表累加、跨 block TopK merge 和 label gather 由后续 search distance 算子完成。

算子采用 aclnn 两段式接口：

1. 调用 `aclnnFaissDistIvfpqSubspaceGetWorkspaceSize` 获取 workspace 大小和 executor。
2. 调用 `aclnnFaissDistIvfpqSubspace` 执行 kernel。

## 参数说明

### 输入

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| query | DT_FLOAT | `(batch, dim)` | 查询向量矩阵。`dim` 通常为 `subSpaceNum * dSub` |
| codeBook | DT_FLOAT | `(subSpaceNum, ksub, dSub)` | PQ codebook。每个子空间包含 `ksub` 个 codeword，每个 codeword 维度为 `dSub` |
| metric_type | int attr | scalar | 距离类型。`0` 表示 IP，`1` 表示 L2 |

### 输出

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| distance | DT_FLOAT | `(batch, subSpaceNum, ksub)` | 每个 query 在每个 PQ 子空间上的 codeword 距离表，也就是 search distance 算子的 `queryPQ` 输入 |

### 约束

- `query` 必须为 2 维，shape 为 `(batch, dim)`。
- `codeBook` 必须为 3 维，shape 为 `(subSpaceNum, ksub, dSub)`。
- `batch` 支持范围为 `[1, 256]`。
- `ksub` 固定为 `256`。
- `metric_type` 只支持 `0` 和 `1`。
- `dim` 应与 `subSpaceNum * dSub` 一致。
- `dSub` 支持小于 8 的场景；此时 kernel 使用补齐到 8 个 float 的纯 Vector 路径。`dSub >= 8` 时必须为 8 的倍数并使用 Cube + Vector 路径。典型的 `dim=128, subSpaceNum=32` 对应 `dSub=4`。
- codebook 在 `ksub` 维度按 `128` 个 codeword 分块处理。
- 支持芯片配置：`ascend910b`、`ascend910_93`、`ascend950`。

## 实现说明

### Host 侧 tiling

Host 侧 tiling 入口为 `op_host/faiss_dist_ivfpq_subspace_tiling.cpp`，核心流程在 `IvfpqSubspaceTiling::ProcessTiling()` 中完成：

1. 读取 AIC 核数和 UB 大小。
2. 解析输入 shape：`batch`、`dim`、`subSpaceNum`、`ksub`、`dSub`。
3. 校验 `metric_type`、`batch` 和 `ksub`。
4. 以 `nBlockTile = 128` 切分 codebook 的 `ksub` 维度。
5. 计算 `nBlockNum = ksub / nBlockTile`，`totalTaskNum = subSpaceNum * nBlockNum`。
6. 设置 `usedCoreNum = min(totalTaskNum, aicNum)`，至少使用 1 个 core。
7. 生成 Matmul API 的 `TCubeTiling`。
8. 设置 block dim、tiling key 和 workspace size。

workspace 包括 CANN Matmul lib API workspace，以及保存 AIC matmul 中间内积结果的用户 workspace：

```text
userWorkspaceSize = batch * nBlockTile * totalTaskNum * sizeof(float)
```

### Kernel 侧 tiling 数据

Kernel 侧手写 tiling 结构体定义在 `op_kernel/faiss_dist_ivfpq_subspace_tiling_data.h`。

其中 `TCubeTiling cubeTiling` 必须使用 `alignas(8)`，以匹配 host 侧 `TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, cubeTiling)` 的结构体对齐布局。否则 kernel 侧读取到的 matmul tiling 数据会发生偏移，可能导致在线编译或运行时异常。

### Kernel 计算流程

Kernel 入口为 `op_kernel/faiss_dist_ivfpq_subspace.cpp`，使用 mixed AIC/AIV 模式：

```cpp
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
REGISTER_TILING_DEFAULT(FaissDistIvfpqSubspaceTilingData);
GET_TILING_DATA_WITH_STRUCT(...);
```

整体分为 AIC 和 AIV 两条协作路径。

#### AIC 路径：计算内积

AIC 侧由 `IvfpqSubspaceDistanceMatmul` 完成：

1. 每个 task 对应一个 `(subSpaceIdx, nBlockIdx)`。
2. `nBlockIdx` 表示当前处理 codebook 中连续 `128` 个 codeword。
3. 使用 Matmul API 计算：

```text
ip = query_subvector * codeBook_block^T
```

4. 内积结果写入 workspace。
5. 通过 `CrossCoreSetFlag(IP_READY_ID)` 通知 AIV 侧内积结果已经就绪。

#### AIV 路径：输出 IP 或计算 L2

AIV 侧由 `FaissDistIvfpqSubspace` 完成。每个 AIC task 对应两个 vector sub-block，每个 vector sub-block 处理 `nBlockTile / 2 = 64` 个 codeword。

IP 模式：

1. 等待 AIC 侧 `IP_READY_ID`。
2. 从 workspace 读取内积结果。
3. 按 `(batch, subSpaceNum, ksub)` 布局写出到 `distance`。

L2 模式：

1. 计算当前子空间 query 的平方范数 `||q||^2`。
2. 计算当前 codebook block 的平方范数 `||c||^2`。
3. 等待 AIC 侧内积结果 `q dot c`。
4. 对内积结果乘以 `-2`。
5. 计算：

```text
distance = ||q||^2 + ||c||^2 - 2 * dot(q, c)
```

6. 按 `(batch, subSpaceNum, ksub)` 布局写出到 `distance`。

### 与 search distance 算子的关系

`FaissDistIvfpqSubspace` 是 `FaissDistIvfpqIp/FaissDistIvfpqL2` 的上游算子：

```text
query + codeBook
        |
        v
FaissDistIvfpqSubspace
        |
        v
distance/queryPQ
        |
        v
FaissDistIvfpqIp 或 FaissDistIvfpqL2
        |
        v
topkValueFinal + topkLabelFinal
```

subspace 算子只负责生成查表距离，不扫描倒排链，也不做 TopK；search distance 算子负责使用该距离表对 PQ code 查表累加，并完成 TopK merge 和 label gather。

## 调用说明

### 单算子 aclnn 调用

```cpp
#include "acl/acl.h"
#include "aclnn_faiss_dist_ivfpq_subspace.h"

aclnnStatus aclnnFaissDistIvfpqSubspaceGetWorkspaceSize(
    const aclTensor *query,
    const aclTensor *codeBook,
    int64_t metricType,
    aclTensor *distance,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnFaissDistIvfpqSubspace(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

完整调用示例见 `test/test_faiss_dist_ivfpq_subspace.cpp`。

## 测试说明

在 `test/` 目录下直接运行 `test.sh` 即可完成单算子测试：

```bash
cd test/
bash test.sh
```

`test.sh` 执行以下三个步骤：

1. **生成测试数据**：`python3 ivfpq_generate.py subspace --metric l2 --batch 2 --m 4 --dsub 32` — 生成 subspace 测试数据（query shape `(2, 128)`，codeBook shape `(4, 256, 32)`，distance shape `(2, 4, 256)`）和 Python baseline
2. **运行 NPU 计算**：编译并执行 `test_faiss_dist_ivfpq_subspace.cpp`，调用 `aclnnFaissDistIvfpqSubspace` 算子
3. **验证结果**：`python3 ivfpq_compare.py` — 对比 Python baseline 与 NPU 结果，输出误差报告

环境要求：

- 已安装 CANN 工具链，并设置 `ASCEND_INSTALL_PATH` 或 `ASCEND_HOME_PATH` 环境变量
- 已编译安装自定义算子包，并设置 `ASCEND_CUSTOM_OPP_PATH` 环境变量
