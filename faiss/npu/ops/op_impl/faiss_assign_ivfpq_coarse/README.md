# FaissAssignIvfpqCoarse

## 功能说明

`FaissAssignIvfpqCoarse` 是 IVFPQ 的粗量化分配算子，在 add 路径和训练路径中复用：add 路径中通过 `assignCentroidOnDevice` 为每条向量分配最近 centroid，训练路径中通过 `runKMeans_` 为粗量化和子量化器做 K-means 的 E-step（argmin 分配）。算子对每一条查询向量在所有聚类中心上做精确的 argmin 距离计算，输出每个 query 对应的最近 centroid label。

该算子计算 query 与所有 centroid 之间的距离（同时支持 L2 和 IP 两种度量），并通过分段归约的方式在 NPU 侧直接完成 argmin，无需将完整距离矩阵写出到 GM。距离计算使用 Cube 完成矩阵乘法，argmin 由 AIV 侧完成分段归约与跨段合并。

核心距离计算基于 L2 平方距离展开式，通过控制 `centroids_sqr` 项可同时覆盖 L2 和 IP 两种度量：

$$
\mathrm{dist}[q][c] = \underbrace{\|q\|^2}_{\text{AIV 计算}} + \underbrace{\|c\|^2}_{\text{centroids\_sqr 输入}} - 2 \cdot \underbrace{q \cdot c^T}_{\text{Cube Matmul}}
$$

其中：

- $\|q\|^2$ 是 query 每个维度的平方和，在 AIV 侧通过 WholeReduceSum 计算。
- $\|c\|^2$ 由上游预先计算好，通过 `centroids_sqr` 输入传入。**L2 模式**传真实平方范数，**IP 模式**传全零，此时公式退化为 $\mathrm{dist} = -2 \cdot q \cdot c^T$，argmin 等价于 argmax IP。
- $q \cdot c^T$ 由 AIC 侧通过 Cube Matmul 计算。

AIV 侧将距离矩阵按每 64 个 centroid 为一个 segment，在每个 segment 内通过 `WholeReduceMin` 得到 (min, index) 对，再跨 segment 维护 running argmin。由于 segment 按 centroid id 升序扫描，且比较使用严格小于，因此在距离相等时保留 centroid id 最小的那个，实现"首次出现"的 argmin 语义。

算子同时支持 L2 和 IP 两种距离度量：

- **L2 模式**：传入真实的 `centroids_sqr`，计算完整 L2 平方距离。
- **IP 模式**：传入全零 `centroids_sqr`，此时 `dist = -2 * dot(q, c)`，argmin 等价于 argmax IP。

算子采用 aclnn 两段式接口：

1. 调用 `aclnnFaissAssignIvfpqCoarseGetWorkspaceSize` 获取 workspace 大小和 executor。
2. 调用 `aclnnFaissAssignIvfpqCoarse` 执行 kernel。

## 参数说明

### 输入

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| query | DT_FLOAT | `(queryNum, dim)` | 查询向量矩阵 |
| centroids | DT_FLOAT | `(nlist, dim)` | 聚类中心矩阵 |
| centroids_sqr | DT_FLOAT | `(nlist)` | 每个聚类中心的 L2 平方范数。L2 模式传真实值，IP 模式传全零 |

### 输出

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| labels | DT_INT32 | `(queryNum)` | 每个 query 对应的最近 centroid label（0 到 nlist-1） |

### 约束

- `query` 必须为 2 维，shape 为 `(queryNum, dim)`。
- `centroids` 必须为 2 维，shape 为 `(nlist, dim)`，且 `centroids` 的 dim 与 `query` 的 dim 必须一致。
- `centroids_sqr` 必须为 1 维，shape 为 `(nlist)`。
- `labels` 必须为 1 维，shape 为 `(queryNum)`。
- `dim` 必须能被 8 整除；若 `dim > 64`，则 `dim` 必须能被 64 整除。
- `nlist` 必须能被 64 整除。
- query 和 centroid 的数据类型均为 `DT_FLOAT`。
- 支持芯片配置：`ascend910b`、`ascend910_93`、`ascend950`。

## 实现说明

### Host 侧 tiling

Host 侧 tiling 入口为 `op_host/faiss_assign_ivfpq_coarse_tiling.cpp`，核心流程：

1. 读取 AIC 和 AIV 核数、UB 大小、L1/L0C 大小。
2. 解析并校验输入 shape：`queryNum`、`dim`、`nlist`。
3. 以 `kBaseCode=4096` 切分 centroid 的 `nlist` 维度，作为单个 code tile 的处理长度。
4. 根据 UB 大小反算 query 维度的 tile 大小 `queryTile`。
5. 将 query 按 AIV 核数分片，优先使前 `formerCoreNum` 个核多处理一条 query，其余核处理 `queryNum / aivNum` 条。
6. 设置 Matmul API 的 `TCubeTiling`（fix split 为 `1 × min(128, baseCodesNumLength) × -1`）。
7. 设置 block dim 为 AIC 核数，workspace 包含 lib API workspace 和用户 workspace（AIV 核数 × bufferSize × 2 × sizeof(float)）。

### Kernel 侧 tiling 数据

Kernel 侧手写 tiling 结构体定义在 `op_kernel/faiss_assign_ivfpq_coarse_tiling_data.h`。其中 `TCubeTiling gemmQbTiling` 需与 host 侧 `TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, ...)` 对齐。

### Kernel 计算流程

Kernel 入口为 `op_kernel/faiss_assign_ivfpq_coarse.cpp`，使用 mixed AIC/AIV 模式：

```cpp
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
REGIST_MATMUL_OBJ(&op.pipe, GetSysWorkSpacePtr(), op.gemm_qb, &tilingData.gemmQbTiling);
```

#### AIC 路径：Matmul

AIC 侧通过 `LaunchGemmQB` 和 `WaitGemmQB` 完成 query 与 centroid 的矩阵乘法：

```text
workspace = query[queryTile × dim] × centroids[codeTile × dim]^T
```

结果写入用户 workspace 的 ping-pong buffer 中。Matmul 使用 `IterateAll<false>` 禁用流水线。

#### AIV 路径：距离计算与 argmin

AIV 侧由 `FaissAssignIvfpqCoarse::Process()` 驱动，通过流水线方式交替执行 AIC matmul 和 AIV 计算：

1. **Query 平方范数计算**：每个 query tile 开始时，将 query 子块搬入 UB，计算 `Mul(q, q, q)` 后通过 `WholeReduceSum` 或分段 `Add` + `WholeReduceSum` 得到 `||q||^2`。

2. **距离计算**：`VecProcess` → `CopyIn` 将 centroid 平方范数和 matmul 结果搬入 UB，`Compute` 中完成：
   - 将 `||q||^2` broadcast 到 (queryLength, codesLength)。
   - 加上 `||c||^2`。
   - 减去两倍 matmul 结果：`dist = ||q||^2 + ||c||^2 - 2 * workspace`。

3. **分段 argmin**：`Compute` 中按每 64 个 centroid 为一个 segment，调用 `WholeReduceMin` 得到 (min, segment-local index) 对。

4. **跨段合并**：`ReduceTile` 将当前 code tile 的 (min, index) 与 running minimum 比较，严格小于时更新 running minimum 和全局 centroid id。

5. **写出结果**：当一个 query tile 的所有 code tile 处理完毕后，`CopyLabels` 将 running argmin 的 centroid id 通过 `DataCopyPad` 写回 GM。

## 调用说明

### 单算子 aclnn 调用

```cpp
#include "acl/acl.h"
#include "aclnn_faiss_assign_ivfpq_coarse.h"

aclnnStatus aclnnFaissAssignIvfpqCoarseGetWorkspaceSize(
    const aclTensor *query,
    const aclTensor *centroids,
    const aclTensor *centroidsSqr,
    aclTensor *labels,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnFaissAssignIvfpqCoarse(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

完整调用示例见 `test/test_faiss_assign_ivfpq_coarse.cpp`。

## 测试说明

在 `test/` 目录下直接运行 `test.sh` 即可完成单算子测试：

```bash
cd test/
bash test.sh
```

`test.sh` 执行以下三个步骤：

1. **生成测试数据**：C++ 测试程序内联生成随机 query（`queryNum=41, dim=128`）、centroids（`nlist=4160, dim=128`）和 centroids_sqr 数据，并计算 CPU baseline
2. **运行 NPU 计算**：编译并执行 `test_faiss_assign_ivfpq_coarse.cpp`，调用 `aclnnFaissAssignIvfpqCoarse` 算子，分别执行 L2 和 IP 两种模式
3. **验证结果**：对比 CPU baseline 与 NPU 结果，验证 argmin label 正确性

环境要求：

- 已安装 CANN 工具链，并设置 `ASCEND_INSTALL_PATH` 或 `ASCEND_HOME_PATH` 环境变量
- 已编译安装自定义算子包，并设置 `ASCEND_CUSTOM_OPP_PATH` 环境变量
