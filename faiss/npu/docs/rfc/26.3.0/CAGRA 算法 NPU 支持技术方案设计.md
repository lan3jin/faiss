# CAGRA 算法 NPU 支持技术方案设计

<!-- markdownlint-configure-file {"MD024": {"siblings_only": true}} -->

**状态 (Status):** Draft <br>
**作者 (Authors):** @meijq <br>
**创建日期 (Created):** 2026-10-21 <br>
**更新日期 (Updated):** 2026-11-02 <br>
**相关 Issue/PR:** [Issue #64](https://gitcode.com/Ascend/faiss/issues/64)，[Issue #59](https://gitcode.com/Ascend/faiss/issues/59)，[PR #228](https://gitcode.com/Ascend/faiss/merge_requests/228) <br>

## 1. 概述

### 1.1 简介

本提案为 faiss-npu 提供 **CAGRA 图索引在 Ascend 950（A5）上的构图与检索能力**。通过 Faiss 的资源管理与 ACLNN 算子接口，在 NPU 上执行构图和 RaBitQ 图遍历计算，提供 C++ 和 Python 调用方式。

主要工作包括：

- 新增接口层 `NpuIndexCagra`，提供完整建库、查询、图导出和索引重置功能。
- 新增实现层 `Cagra`，管理构图工作区、NN-Descent 迭代、连通性处理、量化准备和查询分页。
- 接入六个构图算子与 `FaissTopkCagraRabitq` 检索算子，使用 A5 执行主要图计算。
- 接入 Cloner、Python 绑定、正式 UT 和用户文档。

### 1.2 动机

#### 背景

Faiss 用户需要在既有索引 API 和 Python 生态内使用 CAGRA，完成底库构建和近似近邻查询。利用 A5 的 SIMT 并行能力执行构图和图检索，可以将这套流程接入现有 NPU 运行环境。

#### 痛点

- Faiss NPU 侧缺少 CAGRA 索引类型和完整构图调用链。
- 百万级底库需要配套的图构建和检索流程，构图产物需要直接用于后续查询。
- 调用方需要统一管理底库、图、量化数据和设备资源，并按相同方法测量查询精度与吞吐。

#### 价值

- 补齐 Faiss NPU 图索引能力，复用 A5 的 SIMT 并行资源。
- 将构图、底库准备和查询封装为统一索引接口，降低调用方接入成本。
- 提供固定数据、参数和完整查询计时方法，便于功能验证和性能回归。

### 1.3 目标

- 支持单张 A5 标卡上的 CAGRA NPU 构图和 RaBitQ 图检索。
- 构图产物直接用于后续查询，支持图导出和完整重建。
- 支持 `{64,128,256,512,1024,1536,3072}` 维向量的构图与检索。
- 提供 C++、Python 和索引转换接口，接入 Faiss 的资源管理和测试框架。
- 完成代码评审、主干集成与社区版本交付。

## 2. 用例分析

### 2.1 功能需求

#### 核心功能

| 功能 | 说明 |
| --- | --- |
| 索引构建 | `train` 对完整 FP32 底库执行 NN-Descent、剪枝、反向边合并和可选连通性保障 |
| 入库与重建 | `add` 对传入底库完整构建索引，完成图上传和底库量化准备；再次调用执行完整重建 |
| 检索 | `search` 准备当前 query 的量化数据，在 NPU 上遍历图并输出距离与 ID |
| 图导出 | `get_knngraph` 返回行优先的固定出度邻接图，节点 ID 对应底库行号 |
| 索引转换 | `copyFrom`、`copyTo` 和 Cloner 支持与 `IndexHNSWCagra` 交换底库和图结构 |
| 生命周期 | `reset` 清空数据与缓冲，恢复未训练状态 |

#### 参数规格

| 参数 | 默认值 | 支持规格与含义 |
| --- | --- | --- |
| 平台 | A5 | 单张 Ascend 950 标卡，算子目标 `ascend950` |
| 数据类型与距离 | FP32、L2 | 有限 FP32 输入；构图采用 L2 平方距离，查询采用 RaBitQ 距离估算 |
| 底库规模 N | 调用时传入 | N>M，且不超过 INT32_MAX；受 Host/Device 内存限制 |
| 向量维度 D | 构造时传入 | `{64,128,256,512,1024,1536,3072}` |
| 中间图度数 M | 128 | `{64,128}`，G≤M |
| 最终图度数 G | 64 | `{64,128}` |
| `nn_descent_niter` | 20 | 正整数，配置值不超过 uint32 上限 |
| `termination_threshold` | 0.0001 | 有限值 `[0,1]`，控制 NN-Descent 提前停止 |
| `guarantee_connectivity` | true | 开启 Host 连通性保障 |
| TopK | 查询时传入 | `1..min(1024,N)`；常用测试档位 `{32,64,128,256,512,1024}` |
| Q | 查询时传入 | Host 自动分页执行 |
| `verbose` | false | 输出构图迭代更新数和收敛状态 |

图度数组合为 `(M,G)=(64,64)`、`(128,64)`、`(128,128)`。

#### 随机种子规范

| 用途 | 种子或生成方式 | 说明 |
| --- | --- | --- |
| 初始邻居 | 固定 `Mix32` 哈希 | 根据节点行号和邻居序号生成候选，排除自身和重复节点 |
| 量化旋转矩阵 | `std::mt19937(42)` | Host 生成随机矩阵并执行正交化 |
| 正式 UT 数据 | 102 | 由测试入口统一设置 |

#### 功能要求

- 建库成功后，`ntotal` 等于本次输入规模，索引处于可查询状态。
- 邻接图保持固定出度、合法节点 ID、无自环和行内无重复。
- 查询结果按距离升序排列，输出 ID 为 Faiss `idx_t`。
- 每次查询包含 query 准备、算子执行、同步和结果回传。
- 七档维度均完成构图、图结构和查询衔接验证，无功能异常。
- 当前提供整库构建与重建；增量追加、业务 ID、删除、过滤检索和多卡构图不在本次功能范围内。

### 2.2 性能需求

#### 验收标准

在单张 A5 标卡上，使用以下 SIFT1M 配置验证查询精度和完整查询吞吐。

| 配置项 | 统一设置 |
| --- | --- |
| 数据集 | 原始 SIFT1M，N=1,000,000、D=128，不额外归一化 |
| query | 前 100 条 query，Q=100 |
| 构图 | M=128、G=64、最多 20 轮、阈值 0.0001、连通性保障开启 |
| 查询 | TopK=32、内部 64 项候选，使用 RaBitQ 量化距离 |
| GT | 在相同原始 FP32 底库上，通过 `IndexFlatL2` 计算精确近邻 |

使用底库子集时，针对该子集重新计算 GT。

```text
Recall@K = average(|predicted_topK ∩ exact_topK| / K)
```

| 验收项 | 指标 | 通过条件 |
| --- | --- | --- |
| 查询精度 | 标准 Recall@32 | >90% |
| 查询吞吐 | 完整查询 QPS | >35000 |

Recall 和 QPS 等于阈值均不通过。图结构、维度覆盖和索引生命周期通过功能用例验证。

#### 性能测量

检索吞吐以包含 query 准备的完整查询时间计算。预热 3 次，正式执行 20 次，复用调用方的输出数组。

完整 `search` 计时包含 query 准备和量化、上传、NPU 检索、同步、下载及输出处理。

```text
average_batch_ms = 正式 20 次完整查询耗时的平均值
QPS = Q × 1000 / average_batch_ms
```

底库加载、构图、底库量化、GT 生成和结果校验在查询计时区间外完成。测试脚本另行记录 `index.add` 的整体耗时，包含构图、连通性处理和底库准备。

稳定性按研发自测、Demo 功能演示、业务场景实测的顺序验证，记录重复查询、重建和资源释放情况。

### 2.3 DFX 要求

#### 可靠性

- 校验输入规模、维度、度数关系、TopK 和收敛参数。
- 算子准备、执行、同步和内存申请失败向调用方报告。
- 使用 RAII 管理张量与设备缓冲，支持重建及重复 `reset`。
- 向量输入要求为有限 FP32 数值；当前入口不执行整库 NaN/Inf 扫描。

#### 可测试性

- 正式 UT 覆盖参数校验、图结构、查询结果、分页边界、大 TopK、重建、重置、索引转换和需求维度。
- Host 连通性逻辑单独测试，设备构图和查询在 A5 上测试。
- SIFT1M 回归记录查询 Recall、完整查询耗时及 QPS。

#### 兼容性

- 复用 Faiss 的 `NpuResources`、设备上下文、Cloner 和 SWIG 绑定。
- CAGRA 算子注册于 `ascend950`；运行时使用对应版本的 `faiss_npu_math` 算子包。

## 3. 方案设计

### 3.1 总体方案

#### 设计思路

在 Faiss 中组织 CAGRA 构图和 RaBitQ 图检索流程。主要图计算在 NPU 上执行，Host 管理阶段调度、收敛判断、连通性处理及量化准备，统一封装为索引 API。

构图阶段直接使用原始 FP32 向量计算 L2 平方距离。查询阶段使用 RaBitQ 近似距离沿图遍历，候选筛选后生成 TopK 结果。

#### 技术架构

| 层次 | 实现 | 职责 |
| --- | --- | --- |
| 接口层 | `NpuIndexCagra` | 配置、索引状态、建库、查询和图导出 |
| 实现层 | `Cagra`、`CagraConnectivity` | 设备缓冲、算子编排、连通性、量化和分页 |
| 算子接口层 | `CagraOpApi` | 加载并缓存 ACLNN 两阶段执行接口 |
| 算子层 | 六个构图算子、`FaissTopkCagraRabitq` | 图计算、图遍历、候选排序和结果生成 |
| 资源层 | `NpuResources`、ACLNN/ACL | 设备上下文、流、张量和工作区 |

#### 核心流程

```mermaid
flowchart TD
    A[FP32 底库] --> B[train 或 add]
    B --> C[FaissCagraNndInit]
    C --> D[FaissCagraNndSampleReverse]
    D --> E[FaissCagraNndLocalJoin]
    E --> F[FaissCagraNndUpdate]
    F --> H{更新数判断}
    H -->|继续| D
    H -->|停止| I[FaissCagraPruneReverse]
    I --> J[FaissCagraMerge]
    J --> K[Host 连通性处理]
    K --> L[图和底库上传 / 底库量化]
    L --> M[可查询索引]
    Q[FP32 query] --> R[search 内准备 query]
    R --> S[NPU RaBitQ 图检索]
    M --> S
    S --> T[距离与 ID 回传]
```

##### 训练阶段

`train(n,x)` 对完整底库执行图构建和底库准备。初始图生成一次，采样、Local Join 和更新循环执行，结束后剪枝到目标度数 G 并合入反向边。

##### 入库阶段

`add(n,x)` 调用相同的完整建库流程。构图后按配置处理连通性，上传最终图与底库，生成底库量化编码；索引随后可直接查询。再次调用 `add` 会替换底库并重建。

##### 检索阶段

`search` 在 Host 准备当前 query 的量化数据，按最多 64 条 query 分页执行 `FaissTopkCagraRabitq`，回传距离并将 uint32 节点 ID 转换为 Faiss `idx_t`。

### 3.2 技术选型

| 技术 | 选择与原因 |
| --- | --- |
| 构图计算 | 采用 SIMT 路径，处理离散图邻居访问及分组距离计算 |
| 算子调用 | 使用自定义算子包和 ACLNN，运行时通过 Tiling 处理 shape 与属性 |
| 距离与编码 | 构图使用 FP32 L2；RaBitQ 查询使用 Host 中心化、正交变换和 6 bit 编码 |
| 候选排序 | 根据内部容量选用 bitonic 或 radix，对 RaBitQ 量化距离进行排序 |
| 连通性 | Host 使用并查集构造受度数约束的双向骨架，再与最终图合并 |

算子通过 ACLNN 执行，由运行时 Tiling 校验形状和属性、确定启动参数。

### 3.3 功能与性能设计

#### 功能实现方案

##### NpuIndexCagra（接口层，`faiss/npu/NpuIndexCagra.h/.cpp`）

继承 `NpuIndex`，将配置转换为内部 `CagraBuildConfig`。提供 `train`、`add`、`search`、`reset`、`get_knngraph` 和索引转换接口，维护 `ntotal` 与 `is_trained`。

##### Cagra（实现层，`faiss/npu/impl/Cagra.h/.cpp`）

构图使用图和距离双缓冲，候选池宽度为 M，采样度数 `S=min(32,M)`。每轮清零采样、候选及更新计数，执行采样、Local Join 和更新后交换缓冲。

初始化每批 4 个候选复用 16 维 lhs 数据块，按原维度顺序累加距离，再依次插入有序邻居表。反向边和候选计数记录原子预约次数，实际写入和后续读取均受对应缓冲容量约束。

```text
stopUpdates = floor(double(termination_threshold) × N × M)
updateCount <= stopUpdates 时提前结束
否则最多执行 nn_descent_niter 轮
```

Local Join 采用 8 线程距离组：D≤128 缓存 lhs，128<D≤512 分组计算候选，更高维使用双 rhs 流式计算。剪枝采用 32 线程协作并复用邻接表读取。

查询每批最多准备 1024 条 query 的量化数据，设备执行按 64 条分页，一次 `search` 内复用设备输出缓冲。

##### 自定义算子（`faiss/npu/ops/op_impl/`）

| 算子 | 处理 | 输出 |
| --- | --- | --- |
| `FaissCagraNndInit` | 生成无自环、不重复的初始邻居，按 FP32 L2 距离组织顺序 | N×M 中间图与距离 |
| `FaissCagraNndSampleReverse` | 采样正向 new/old 邻居并收集反向邻居 | 四组采样及行计数 |
| `FaissCagraNndLocalJoin` | 计算 new-new、new-old 组合的距离并写入有界候选池 | 候选 ID、距离和计数 |
| `FaissCagraNndUpdate` | 合并、去重、排序，保留 M 个邻居并统计更新 | 下一轮图、距离和更新数 |
| `FaissCagraPruneReverse` | 按两跳绕路计数剪枝到 G 度，并收集反向边 | 剪枝图、反向图和计数 |
| `FaissCagraMerge` | 保留剪枝图前半部分，将有效反向边合入后半部分 | N×G 邻接图 |
| `FaissTopkCagraRabitq` | 沿图扩展邻居、计算量化距离、筛选候选并生成结果 | TopK 距离与节点 ID |

初始化只执行一次；`SampleReverse → LocalJoin → Update` 组成 NN-Descent 循环。new/old 标记区分尚待扩展和已经参与采样扩展的邻居。Local Join 计算距离并产生候选，Update 完成候选与当前邻居的合并。

剪枝优先保留不易由其他邻居的两跳路径替代的边。最终 G 度图用于导航，行内顺序由剪枝、反向边合并及连通性处理共同决定。

`guarantee_connectivity=true` 时，Host 根据中间图选取双向骨架，通过并查集连接分量，再与 G 度图合并。正向边、反向边和骨架边的比例由数据及去重结果决定。

检索的内部候选宽度为：

```text
internal_candidates = next_power_of_two(max(TopK, 64))
```

内部容量由 TopK 自动确定，TopK=32 时使用 64 项候选。搜索宽度为 1，最多 64 轮，patience 为 16；这些字段由检索实现固定，构图迭代配置只控制 NN-Descent。

候选筛选和最终结果均使用 RaBitQ 量化距离。返回值为 L2 平方距离估算，接近零的距离可能出现负估算。

##### 算子与 Host 的调用约定

六个构图算子在 Tiling 中检查全部输入输出的 rank 和维度一致性：采样列表为 `[N,S]`，`sizes` 为 `[N,4]`，节点计数为 `[N]`，`update_count` 为 `[1]`。`intermediate_degree`、`candidate_degree`、`output_degree` 必须与相应输出宽度一致，不匹配时返回 `GRAPH_FAILED`。

Host 在调用前清零原子计数，并在同一执行流上按阶段传递缓冲。连通性处理检查图缓冲长度和度数关系，补边后将新连接的节点纳入后续端点选择，保持骨架度数约束。

##### 影响范围

- 新增公共索引、Host 实现、连通性模块和 ACLNN 接口加载代码。
- 新增六个构图算子与一个检索算子，扩展多算子目录及 A5 打包支持。
- 修改 Cloner、索引类型判断、Faiss 源码清单与 Python 绑定。
- 新增正式 UT、API 用户文档和本 RFC。

### 3.4 安全隐私与 DFX 设计

#### 安全隐私

向量和图保存在进程内及设备缓冲中。日志输出迭代统计，不记录原始向量或查询结果。

#### 兼容性

CAGRA 算子注册于 `ascend950`；既有算法按自身芯片配置参与构建。运行时通过 `ASCEND_CUSTOM_OPP_PATH` 选择匹配的 `faiss_npu_math` 算子包。

#### 可维护性

接口、Host 编排、连通性和设备计算分层实现。六个构图 kernel 共用计算逻辑与 Tiling 数据结构，注册和独立编译入口分别保留。

#### 可测试性

Host 连通性具有独立 UT；设备测试覆盖不同 TopK 排序路径的量化距离一致性、查询分页和索引生命周期。

#### DFX 日志设计

开启 `verbose` 后输出每轮更新数、停止阈值、实际轮数和收敛状态。异常包含失败算子及调用阶段。

#### 可靠性

设备资源通过 RAII 管理。每轮原子计数缓冲在 Host 清零，图与距离缓冲成对交换；图载入时检查节点范围和自环，UT 检查重复边和连通性。

### 3.5 编程与调用设计

#### 3.5.1 编程模型基本设计

##### 开发环境

使用支持 Ascend 950 的 CANN、驱动及匹配的 Host 编译环境。按[安装指南](../../zh/02_installation_guide.md)构建 Faiss NPU，并安装 CAGRA 自定义算子包。

```bash
cd "${FAISS_ROOT}/faiss/npu/ops"
bash ops_build.sh --compute-unit=ascend950 --ops=faiss_build_cagra,faiss_topk_cagra_rabitq
```

##### 开发约束

- 输入为连续 FP32 数组，距离度量为 `METRIC_L2`。
- `train` 和 `add` 都完成整库构建，调用其中一个即可建库。
- 配置在构造索引时复制，随后修改原配置对象不会改变已有索引。
- 查询 `params` 当前只接受空值；输出 ID 对应底库行号。

#### 3.5.2 接口定义与设计

##### 配置

公共定义见 [NpuIndexCagra.h](../../../NpuIndexCagra.h)。`NpuIndexCagraConfig` 包含设备、M/G、迭代次数、收敛阈值、连通性和日志开关，默认值见第 2.1 节。

##### 构造 / 训练 / 检索（Python）

下面示例中的 `xb`、`xq` 为已加载的 128 维连续 FP32 底库和查询数组。

```python
import faiss

resources = faiss.StandardNpuResources()
config = faiss.NpuIndexCagraConfig()
config.device = 0
index = faiss.NpuIndexCagra(resources, 128, faiss.METRIC_L2, config)
index.add(xb)
distances, labels = index.search(xq, 32)
graph = index.get_knngraph()
index.reset()
```

| API | 行为 |
| --- | --- |
| 构造器 | 传入资源、维度、L2 和配置 |
| `train(n,x)` | 对完整输入建库，成功后 `ntotal=N`、`is_trained=true` |
| `add(n,x)` | 执行完整建库；再次调用替换底库并重建 |
| `search(n,x,k,D,I,params)` | 输出 Q×k 的距离与 ID，内部完成准备、执行和同步 |
| `get_knngraph()` | 返回长度 N×G 的行优先邻接图，元素为 Faiss `idx_t` |
| `reset()` | 释放数据与缓冲，恢复未训练状态 |
| `copyFrom/copyTo` 与 Cloner | 与 `IndexHNSWCagra` 交换底库及图结构 |

导入要求 CPU 索引已训练、N>1，FP32 存储规模和维度匹配。外部图可使用 G=64/128/256/512，成功导入后将 M 调整为 `max(原 M,G)` 并同时更新内部配置，失败保留原状态。G=256/512 仅用于外部图检索；自建图仍要求 G=64/128，重建此类外部图需按自建图规格新建索引。已建库时，`search` 的 `n=0` 或 `k=0` 为无操作，输出不变。

##### 用户文档

参数、环境配置与测试命令见 [CAGRA API](../../zh/api/cagra.md)。

## 4. 缺点和风险

### 4.1 潜在风险

#### 精度风险

量化误差、候选容量和图遍历预算共同影响查询 Recall。原子候选写入顺序也可能使多次构建产生不同邻接边。

#### 性能风险

Local Join 的离散访问、Host 量化准备和执行同步会影响建库时间。候选宽度和图度数增大时，查询的访存、排序和工作区开销增加。

#### 兼容性风险

CAGRA 算子依赖 A5；IndexSDK 与 Faiss 共存时需要选择匹配的算子包。现有自动部署脚本中的 Host 架构相关包名也需要与实际环境一致。

### 4.2 负面影响

新增图构建工作区和底库量化副本，增加 Host 与设备内存占用。公共调用保持 Faiss 索引形式，但 `add` 采用整库重建语义。

### 4.3 实现成本

需维护公共接口、七个算子、Tiling、打包、Python 绑定和测试。规格扩展时，需要同步检查模板实例、工作区和边界校验。

### 4.4 应对措施

按层组织实现和 UT，固定数据与配置执行回归；记录算子包、代码版本及设备环境。图构建质量和查询质量分别测量，性能分析按构图、底库准备与完整查询划分阶段。

## 5. 现有技术

### faiss 开源实现

复用 Faiss 的 `Index`/`NpuIndex` 调用形式、`IndexHNSWCagra` 图存储结构及 Cloner 转换机制。

### 可复用的 faiss-npu 组件

- `NpuResources` 与 `StandardNpuResources`：资源与执行流管理。
- `DeviceScope`：设备上下文管理。
- `getOpApiFunc`：自定义 ACLNN 接口加载。
- SWIG 与 CTest：Python 接入和正式测试管理。

### 借鉴与差异

构图与量化图检索来自 IndexSDK 的 A5 实现。迁移主要完成 Faiss 对象生命周期、ACLNN 接口、运行时 Tiling、算子打包和 Python 接入；TopK=32 时采用内部 64 项候选的量化查询路径。

## 6. 测试结果

### 6.1 精度测试

#### 测试环境与参数

使用第 2.2 节的 SIFT1M 配置，记录 A5 型号、设备、Host 架构、CANN/驱动、代码 SHA、算子包版本、CPU 线程及设备占用情况。查询 GT 由测试脚本针对相同底库通过 `IndexFlatL2` 生成。

#### 结果

下表为已有 SIFT1M 日志中的查询精度参考。该历史日志未提供代码 SHA，当前集成版本需重新测试并归档。

| 指标 | 历史结果 | 通过条件 |
| --- | --- | --- |
| 查询 Recall@32 | 0.9159 | >0.90 |

当前正式 UT 源码共 25 项，覆盖如下：

| 测试入口 | 用例数 | 覆盖内容 |
| --- | ---: | --- |
| `TestNpuCagraConnectivity` | 5 | 多分量连接、标记位、固定出度与强连通、非法参数和短缓冲、不完整合并及度数 1 |
| `TestNpuCagra` 参数校验 | 5 | 构造配置、训练输入、度数/阈值、未训练状态及加载失败后的状态保持 |
| `TestNpuCagra` 构图与查询 | 8 | TopK、量化距离一致性、结果合法性、分页对照、重建/reset、连通性开关和索引转换 |
| `RequiredDimensions/TestCagraDimensions` | 7 | 64/128/256/512/1024/1536/3072 维构图及查询 |

历史版本已有 23 项 UT 通过记录。新增连通性边界用例及后续检视修改后的 A5 回归仍需执行；最终 main 回归归档对应提交及完整日志。

UT 构建与执行入口：

```bash
cd "${FAISS_ROOT}"
cmake -S . -B build-cagra-review \
  -DCMAKE_BUILD_TYPE=Release \
  -DFAISS_ENABLE_NPU=ON -DFAISS_ENABLE_GPU=OFF \
  -DFAISS_ENABLE_MKL=OFF -DFAISS_ENABLE_PYTHON=OFF \
  -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=ON
cmake --build build-cagra-review \
  --target TestNpuCagra TestNpuCagraConnectivity -j16
CAGRA_DEVICE_ID=0 ctest --test-dir build-cagra-review \
  -R '^TestNpuCagra(Connectivity)?$' --output-on-failure
```

Host 连通性用例无需 NPU，参数校验用例需要设备上下文，实际构图与查询用例在 Ascend 950 上执行。

### 6.2 性能测试

#### 测试环境与参数

使用第 2.2 节的 SIFT1M 配置，预热 3 次、正式 20 次，复用输出缓冲并统计完整查询平均耗时。底库准备、GT 计算和结果校验在查询计时区间外完成。

安装匹配的 NPU Faiss Python 包和算子包后，在仓库根目录执行：

```bash
set -o pipefail
python3 -u faiss/npu/test/scripts/test_cagra_accuracy.py \
  --sift-dir /data/sift --device 0 \
  2>&1 | tee cagra_faiss_sift1m.log
```

脚本同时检查结果合法性、Recall@32>0.90 和完整查询 QPS>35000，任一项不满足则返回非零状态，等于阈值也不通过。指标使用未格式化的数值比较。
`--min-qps` 在 SIFT 模式默认 35000、synthetic 模式默认 0，允许显式指定有限非负值；合成数据仅用于功能检查。TopK 允许 `1..min(1024,nb)`，主基准使用 32，其他测试档位按实际 TopK 计算 GT 与 Recall。

#### 结果

下表为与第 6.1 节同一历史日志中的完整查询计时参考，本次资料同步没有重新运行 A5 基准。

| 指标 | 历史结果 | 通过条件 |
| --- | --- | --- |
| 完整查询 QPS | 37279.66 | >35000 |
| 平均每批查询耗时 | 2.6824 ms | Q=100 时小于约 2.8571 ms |

脚本的 `add_total_ms` 记录 `index.add` 整体耗时，包含构图、连通性处理、底库量化及设备数据准备。

### 6.3 结论

以第 2.2 节的查询精度和完整查询 QPS 为通过条件，结合七档维度、索引生命周期、转换和既有功能回归验证功能完整性。最终 main 测试按提交 SHA 归档配置与原始日志，随后完成 Demo 功能演示和业务场景实测。

## 附录

### 参考资料

- [Issue #64](https://gitcode.com/Ascend/faiss/issues/64)
- [Issue #59](https://gitcode.com/Ascend/faiss/issues/59)
- [CAGRA API](../../zh/api/cagra.md)
- [IVFPQ RFC](../26.2.0/IVFPQ%20算法%20NPU%20支持技术方案设计.md)
- [OPQ RFC](../26.2.0/OPQ%20算法%20NPU%20支持技术方案设计.md)
- [IVFRaBitQ RFC](IVFRaBitQ%20算法%20NPU%20支持技术方案设计.md)
- [公共接口实现](../../../NpuIndexCagra.cpp)
- [Host 构图与查询编排](../../../impl/Cagra.cpp)
- [连通性实现](../../../impl/CagraConnectivity.cpp)
- [构图与查询 UT](../../../test/TestNpuCagra.cpp)
- [Host 连通性 UT](../../../test/TestNpuCagraConnectivity.cpp)

### 术语表

| 术语 | 含义 |
| --- | --- |
| N/D/Q | 底库规模、向量维度和 query 数 |
| M/G | 中间图度数与最终图度数 |
| NN-Descent | 迭代传播近邻候选、逐步改进邻接图的构图方法 |
| RaBitQ | 使用量化距离进行图遍历的查询路径 |
| GT | 精确近邻参考结果 |
