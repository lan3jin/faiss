# FaissDistIvfpqL2

## 功能说明

计算 IVFPQ 检索中查询向量的 PQ 距离表与压缩库向量 PQ code 之间的L2距离，并在 NPU 侧完成 block 内 TopK、跨 block TopK 合并以及 label gather，输出每个 query 的最终 TopK 距离和 label。

核心距离计算逻辑如下：

$$
\mathrm{dist}[\mathrm{query}][\mathrm{block}][\mathrm{code}]
\sum_{m=0}^{\mathrm{subSpaceNum}-1}
\mathrm{queryPQ}[\mathrm{query}][\mathrm{queryPQBlock}][m][\mathrm{code}[m]]
$$

其中 `queryPQ` 是上游 IVFPQ subspace distance 算子生成的查表距离，`queryPQBlock` 在非残差场景固定为 0，在 residual L2 场景等于当前 code block；`code[m]` 是数据库向量在第 `m` 个子空间上的 PQ code。L2 模式下 TopK 取距离最小值。

算子采用 aclnn 两段式接口：

1. 调用 `aclnnFaissDistIvfpqL2GetWorkspaceSize` 获取 workspace 大小和 executor。
2. 调用 `aclnnFaissDistIvfpqL2` 执行 kernel。

## 参数说明

### 输入

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| queryPQ | DT_FLOAT | `(batch, queryPQBlockNum, subSpaceNum, ksub)` | PQ 距离表。非残差场景 `queryPQBlockNum=1`，所有 code block 共用第 0 张表；residual L2 场景 `queryPQBlockNum=codeBlockNum`，每个 code block 使用独立距离表。`ksub` 固定为 256 |
| codeBase | DT_UINT8 | `(totalCodeBytes)` | 压缩库向量 PQ code 的连续存储，每条向量占 `subSpaceNum` 个 uint8 code |
| codeOffset | DT_INT64 | `(batch, codeBlockNum)` | 每个 query、每个 code block 在 `codeBase` 中的起始偏移 |
| codeSize | DT_INT64 | `(batch, codeBlockNum)` | 每个 query、每个 code block 中有效 code 数量 |
| topk | DT_INT32 | `(topk)` | TopK 输入占位张量，shape 的长度表示最终返回的 `topk` |
| labelBase | DT_UINT64 | `(totalLabelNum)` | 数据库向量 label 的连续存储 |
| labelOffset | DT_INT64 | `(batch, codeBlockNum)` | 每个 query、每个 label block 在 `labelBase` 中的起始偏移 |

### 输出

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| topkIndex | DT_INT32 | `(batch, codeBlockNum, topk)` | 每个 code block 内 TopK 的局部 index |
| topkValue | DT_FLOAT | `(batch, codeBlockNum, topk)` | 每个 code block 内 TopK 的距离值 |
| topkLabelFinal | DT_UINT64 | `(batch, topk)` | 跨 block 合并后的最终 TopK label |
| topkValueFinal | DT_FLOAT | `(batch, topk)` | 跨 block 合并后的最终 TopK 距离值 |
| flag | DT_UINT16 | `(16)` | 完成标记，kernel 执行结束后由 block 0 初始化为 1 |

### 约束

- `queryPQ` 必须为 4 维，第二维必须为 `1` 或等于 `codeBlockNum`。
- `codeBase` 必须为 1 维。
- `codeOffset` 和 `codeSize` 必须为 2 维，第二维均为 `codeBlockNum`。
- `topk` 必须为 1 维，shape 长度表示 TopK 大小，取值范围为 `1 <= topk <= 4096`。
- `subSpaceNum` 支持 `2`、`4`、`8`、`16`、`32`。
- `ksub` 固定为 `256`。
- `codeBlockNum <= 256`。
- 单个 code block 的最大向量数固定为 `262144`。
- block 内距离计算按 `16384` 条向量分片处理；`subSpaceNum=32` 时按 `8192` 条分片。单轮 TopK 内轴长度为 `4096`。
- 支持芯片配置：`ascend910b`、`ascend910_93`、`ascend950`。

## 实现说明

### Host 侧 tiling

Host 侧 tiling 入口为 `op_host/faiss_dist_ivfpq_l2_tiling.cpp`，通过：

```cpp
ivfpqTiling.ProcessTiling(context, tilingData, ReduceMode::L2);
```

进入通用 IVFPQ search tiling 流程。L2 模式下 `reduceMode` 设为 `0`，kernel 侧以最大 float 初始化距离并使用最小值 TopK。

`op_host/faiss_dist_ivfpq_l2_tiling.h` 主要完成：

1. 读取 AIV 核数、UB 大小和 lib API workspace 大小。
2. 校验输入 shape 和关键参数。
3. 计算 block 内 TopK、block 内多轮合并、跨 block 首轮合并、尾块合并和最终合并所需的 `TopkTiling`。
4. 设置 block dim、tiling key、local memory size 和 workspace size。
5. 填充 `AscendcIvfpqSearchDistanceTopKTilingData`，由框架写入 tiling buffer。

### Kernel 侧 tiling 数据

Kernel 侧手写 tiling 结构体定义在 `op_kernel/faiss_dist_ivfpq_l2_tiling_data.h`。

需要特别注意：host 侧 `TILING_DATA_FIELD_DEF_STRUCT(TopkTiling, ...)` 会按结构体对齐规则组织字段，kernel 侧手写结构体必须保持一致。因此所有 `TopkTiling` 字段均使用 `alignas(8)`，避免后续字段偏移错误导致 `batch`、merge 参数或 TopK tiling 数据读取异常。

### Kernel 计算流程

Kernel 入口为 `op_kernel/faiss_dist_ivfpq_l2.cpp`，核心流程是：

```cpp
REGISTER_TILING_DEFAULT(AscendcIvfpqSearchDistanceTopKTilingData);
GET_TILING_DATA_WITH_STRUCT(...);

op.Init(...);
op.Process();
op.ProcessMerge();
```

`Process()` 完成 block 内距离计算和 block 内 TopK：

1. 每个 AIV core 按 `blockIdx` 分配若干 code block。
2. 将当前 batch 的 `queryPQ` 搬入 UB；四维输入按当前 code block 选择对应距离表。
3. 对每个 code block 按 `16384` 条向量分片。
4. 在分片内读取 `codeBase`，根据 PQ code gather `queryPQ` 查表值并按子空间累加。
5. 先对每个 `4096` 小段做 TopK，再把同一 code block 内多个小段的 TopK 结果合并。
6. 将 block 内 `topkValue` 和 `topkIndex` 写回 GM。

`ProcessMerge()` 完成跨 block TopK 合并和 label gather：

1. 从 GM 读取每个 code block 的 TopK 结果。
2. 将 block 内局部 index 加上 `blockId * 262144`，转换为全局 index。
3. 对多个 code block 的 TopK 结果分轮 merge。
4. 对最终 TopK index 调用 `SearchGatherV1()`，根据 `labelOffset` 和 `labelBase` 取出真实 label。
5. 写出 `topkLabelFinal` 和 `topkValueFinal`。

IP 与 L2 的主要差异是 TopK 方向：IP 选择最大距离，L2 选择最小距离。

## 调用说明

### 单算子 aclnn 调用

```cpp
#include "acl/acl.h"
#include "aclnn_faiss_dist_ivfpq_l2.h"

aclnnStatus aclnnFaissDistIvfpqL2GetWorkspaceSize(
    const aclTensor *queryPQ,
    const aclTensor *codeBase,
    const aclTensor *codeOffset,
    const aclTensor *codeSize,
    const aclTensor *topk,
    const aclTensor *labelBase,
    const aclTensor *labelOffset,
    aclTensor *topkIndex,
    aclTensor *topkValue,
    aclTensor *topkLabelFinal,
    aclTensor *topkValueFinal,
    aclTensor *flag,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnFaissDistIvfpqL2(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

完整调用示例见 `test/test_faiss_dist_ivfpq_l2.cpp`。

## 测试说明

在 `test/` 目录下直接运行 `test.sh` 即可完成单算子测试：

```bash
cd test/
bash test.sh
```

`test.sh` 执行以下三个步骤：

1. **生成测试数据**：`python3 ivfpq_generate.py search --metric l2 --m 4 --code-block-num 12 --code-size 1024 --topk 320` — 生成 L2 search 测试数据和 Python baseline
2. **运行 NPU 计算**：编译并执行 `test_faiss_dist_ivfpq_l2.cpp`，调用 `aclnnFaissDistIvfpqL2` 算子
3. **验证结果**：`python3 ivfpq_compare.py search` — 对比 Python baseline 与 NPU 结果，输出误差报告

该用例覆盖多 code block、block 内 TopK、跨 block merge 和最终 label gather。

注意：kernel 侧 TopK 对相等距离值的输出次序未约定（Python baseline 使用 stable argsort），平局时最终 label 的顺序可能与 baseline 不同；`ivfpq_compare.py` 已对相等 value 组内的 label 顺序做容错比较。

环境要求：

- 已安装 CANN 工具链，并设置 `ASCEND_INSTALL_PATH` 或 `ASCEND_HOME_PATH` 环境变量
- 已编译安装自定义算子包，并设置 `ASCEND_CUSTOM_OPP_PATH` 环境变量
