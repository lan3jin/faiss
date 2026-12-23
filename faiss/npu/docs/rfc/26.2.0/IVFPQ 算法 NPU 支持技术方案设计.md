# IVFPQ 算法 NPU 支持技术方案设计

**状态 (Status):** Implemented <br>
**作者 (Authors):** 兰鑫 <br>
**创建日期 (Created):** 2026-08-13 <br>
**更新日期 (Updated):** 2026-12-01 <br>
**相关 Issue/PR:** [issue#12](https://gitcode.com/Ascend/faiss/issues/12), [PR#15](https://gitcode.com/Ascend/faiss/pull/15), [PR#23](https://gitcode.com/Ascend/faiss/pull/23), [PR#27](https://gitcode.com/Ascend/faiss/pull/27), [PR#28](https://gitcode.com/Ascend/faiss/pull/28), [PR#34](https://gitcode.com/Ascend/faiss/pull/34), [PR#41](https://gitcode.com/Ascend/faiss/pull/41)<br>

## 1. 概述

### 1.1 简介

本提案为 faiss-npu 提供 **IVFPQ（Inverted File with Product Quantization，倒排乘积量化）** 索引在 NPU 平台上的完整能力：训练（粗量化器 + PQ 码本）、入库（粗量化分配 + PQ 编码）、检索（L1 粗量化 → L2 子空间距离 → L3 PQ 扫描）全流程在昇腾 NPU 上执行，并提供与 CPU `IndexIVFPQ` 的互转（`copyFrom` / `copyTo`）与多卡（分片 / 复制）部署能力。

主要工作包括：

- 开发 NPU 版本 `NpuIndexIVFPQ`（接口层，继承 `faiss::IndexIVFPQ`），API 与 faiss 标准 API 完全兼容，调用方持有 `IndexIVFPQ*` 即可直接使用
- 开发实现层 `IVFPQ`（`faiss/npu/impl/IVFPQ.cpp`，继承 `IVFBase`），实现三段式检索管线（L1/L2/L3）与 NPU K-means 训练
- 自定义 6 个 IVFPQ 专属算子：`FaissAssignIvfpqCoarse`（L1 粗量化分配）、`FaissDistIvfpqSubspace`（L2 子空间距离查表）、`FaissDistIvfpqIp/FaissDistIvfpqL2`（L3 PQ 扫描 + TopK）、`FaissEncodeIvfpqResidual`（残差 PQ 编码）、`FaissTopkIvfpqL3Cpu`（L3 TopK 合并，AICPU）
- 支持 `useNpuTrain`（粗量化器 / PQ 码本在 NPU 训练）与 CPU `Clustering` 两种训练路径
- 支持多卡部署：倒排列表**分片**（sharded，默认）与**全量复制**（replicated，`replicateData=true`）两种模式
- 支持 float16 距离查表（`useFloat16LookupTables`），降低列表扫描算子的内存与带宽开销
- 支持残差模式（`by_residual`）：训练/入库对原始向量与粗量化质心做残差（`x - centroid`）后编码 PQ 码；检索端 IP 使用粗量化偏置，L2 使用每个 probe 独立的 residual LUT

### 1.2 动机

#### 背景

IVFPQ 是 faiss 中最常用的倒排 + 乘积量化组合索引：先用粗量化器（K-means 聚类）将向量分配到倒排列表，再对残差/原始向量做 PQ 编码压缩，检索时只扫描 nprobe 个倒排列表并基于查表距离做 TopK，在规模与精度之间取得良好平衡。开源 Faiss 中 IVFPQ 仅有 CPU（`IndexIVFPQ`，BLAS 实现）与 GPU（`GpuIndexIVFPQ`）两种路径，NPU 平台缺少对应实现。

#### 痛点

- **NPU 适配缺失**：faiss-npu 早期仅支持 `NpuIndexFlat`，大规模向量检索场景（百万 ~ 亿级）依赖的 IVFPQ 无法在 NPU 上运行
- **检索性能瓶颈**：CPU 端 IVFPQ 检索需对每个 query 扫描 nprobe 个倒排列表并逐条解码 PQ code，随底库规模增大耗时显著
- **训练耗时瓶颈**：粗量化器与 PQ 码本训练包含多轮 K-means，在百万级训练数据、大 nlist（如 262144）场景下 CPU 训练耗时显著

#### 价值

- 补齐 NPU 平台 IVFPQ 能力，形成训练、入库、检索的完整链路，与 OPQ 预变换（OPQ-IVFPQ）端到端搭配
- 检索与训练均下沉 NPU 算子（AICORE/AICPU），相比 CPU 基线显著提升吞吐（详见 [6. 测试结果](#6-测试结果)）
- 与开源 Faiss 保持 API 与数据布局一致，`copyFrom` / `copyTo` 支持 CPU ↔ NPU 索引无损互转，降低迁移成本
- 支持多卡分片/复制部署，横向扩展底库容量与查询吞吐

### 1.3 目标

- 支持 IVFPQ 在 NPU 上的**训练**（`train`）、**入库**（`add` / `add_with_ids`）、**检索**（`search` / `search_preassigned`）全流程
- 检索精度与 CPU `IndexIVFPQ` 基线对齐（同一码本/倒排数据下，ID 匹配率与距离误差满足验收阈值，详见 [2.2 节性能需求](#22-性能需求)）
- 支持 `copyFrom` / `copyTo` CPU ↔ NPU 索引互转，训练后的倒排列表与码本完整迁移
- 支持多卡部署：分片（sharded）与全量复制（replicated）两种模式
- 支持与 `NpuOPQMatrix` 端到端搭配（OPQ-IVFPQ），检索精度与 CPU 基线对齐
- 支持残差模式（`by_residual=true`）：训练、入库、检索全流程在残差空间执行，与 CPU `IndexIVFPQ` 的 L2 和 IP 残差语义对齐

## 2. 用例分析

### 2.1 功能需求

#### 核心功能

| 功能 | 说明 |
| ------ | ------ |
| 索引构建 | `train` 训练粗量化器（K-means）与 PQ 码本，`initProductQuantizer_` 初始化 `pq` 字段（M/ksub/dsub/nbits） |
| 粗量化器训练 | `useNpuTrain=true` 时在 NPU 执行 K-means（`IVFPQ::trainKMeansOnNpu`，距离/topk 算子 + host 质心更新）；否则走 CPU `trainQuantizer_`（faiss `Clustering`） |
| PQ 码本训练 | `trainPQCodeBook_` 对 M 个子空间独立训练 K-means（ksub=256），多卡时按设备并行（`std::async`），NPU/CPU 两种路径 |
| 入库 | `add` / `add_with_ids`：L1 粗量化分配（NPU `assignCentroidOnDevice` 或 CPU `quantizer->assign`）+ L2 PQ 编码（CPU `pq.compute_codes`）并行执行，按 listId 分桶暂存后批量上传设备 |
| 检索 | `search` 三段式管线：L1（粗量化距离 + nprobe 选择）→ L2（子空间距离查表）→ L3（PQ code 扫描 + TopK 合并）；支持 `search_preassigned`（跳过 L1） |
| 索引互转 | `copyFrom`（CPU → NPU，`addPQCodesBulk` 大块导入避免逐 list 分配）与 `copyTo`（NPU → CPU） |
| 多卡部署 | `deviceList` 配置多卡：分片模式倒排列表按 list 路由到各卡，检索结果 `mergeSearchResults_` 合并；`replicateData=true` 每卡持有全量倒排列表，query 切分并行搜索 |
| OPQ-IVFPQ 搭配 | OPQ 训练/变换结果作为 `NpuIndexIVFPQ` 输入，支持训练、入库、检索全流程 |
| 残差模式 | `by_residual` 继承自 CPU 源索引或由构造参数传入：训练/入库对 `x - centroid` 编码 PQ 码；检索端支持 L2 的逐 probe residual LUT 和 IP 的粗量化偏置 |

#### 参数规格

| 参数 | 取值 | 备注 |
| ------ | ------ | ------ |
| 输入维度 `d` | 正整数，且 `d % M == 0` | `verifyPQSettings_` 校验：须为 M 的倍数（如 128 / 1024）；**d > 1024 时打印非致命告警**（显存占用与检索时延显著上升） |
| 倒排列表数 `nlist` | 正整数 | **NPU 约束**：须为 64 的倍数（`getCoarseBlockLayout` 校验，`IVF_PQ_BURST_LEN=64`） |
| 子量化器个数 `M` | ∈ {2, 4, 8, 16, 32} | **NPU 约束**：L3 算子 `subSpaceNum` 仅支持 2/4/8/16/32 |
| 每子向量比特数 `nbits` | 8 | **NPU 约束**：ksub = 2^nbits 固定为 256 |
| 子向量维度 `dsub` | `d / M` | L2 算子支持 dsub < 8（Vector 路径）与 dsub ≥ 8（Cube + Vector 路径） |
| 探测数 `nprobe` | [1, nlist] | `searchImpl_` 校验范围 |
| top-k `k` | [1, MAX_TOPK=320] | `search` 校验 `k <= MAX_TOPK`；`computeTopk` 按 32 对齐 |
| 距离度量 | L2 / IP | L3 TopK 方向：L2 取最小距离，IP 取最大距离 |
| `useFloat16LookupTables` | false（默认）/ true | PQ 质心以 fp16 存储，降低列表扫描内存/带宽 |
| `useNpuTrain` | false（默认）/ true | 粗量化器与 PQ 码本训练在 NPU 执行 |
| `trainSamplesPerList` | 默认 40 | 每个质心最大采样训练向量数（大 nlist 训练策略） |
| `replicateData` | false（默认）/ true | 全量复制模式：每设备持有完整倒排列表 |
| `deviceList` | 空（默认）→ {device} | 共同持有索引的设备列表 |
| `indicesOptions` | INDICES_64_BIT | 索引存储选项（64-bit） |
| `by_residual` | false（默认）/ true | 残差模式开关，支持 `METRIC_L2` 和 `METRIC_INNER_PRODUCT` |

#### 随机种子规范

| 用途 | 种子值 | 说明 |
| ------ | -------- | ------ |
| K-means 初始质心采样（`initTraining_`） | `rand_perm`（seed 1234 + 1） | NPU 训练路径初始质心选择 |
| 训练数据采样（`sampleTrainData`） | `cp.seed`（默认 12345） | 粗量化器/PQ 码本训练的向量降采样 |

#### 功能要求

- 支持完整的训练 → 入库 → 检索流程，检索结果与 CPU 基线对齐
- `copyFrom` / `copyTo` 支持 CPU ↔ NPU 索引无损互转（`ntotal`、每 list 长度、PQ 码本一致）
- 大 batch 入库自动分页（`ADD_PAGE_SIZE_ = 4GB - 2048` 或 `ADD_VEC_SIZE_ = 10M` 向量触发），避免一次性上传超限
- 大 nlist（≥ 262144）下提前释放入库工作区（`LARGE_NLIST_THRESHOLD_`），降低峰值内存
- 每个算子调用后执行 `aclrtSynchronizeStream` 同步，返回即完成，调用端无需手动同步
- 多卡模式下每卡持有独立 `NpuResources` 与 `IVFPQ` 实例，`DeviceScope` 管理设备上下文

### 2.2 性能需求

#### 精度验收标准

以 CPU `IndexIVFPQ` 为基线，覆盖**组件级**（距离/分配一致）与**端到端**（检索结果一致）两层验收。具体测试方法见 [6. 测试结果](#6-测试结果) 与 Python 脚本 `test_ivfpq_accuracy.py`。

**验收指标**：

| 验收项 | 指标 |
| -------- | ------ |
| ID 匹配率（集合口径） | ≥ 95%（`--min-match-ratio` 配置阈值，脚本默认 0.0 即不设限，验收时建议按 0.95 设置） |
| 距离相对误差 | < 1%（`--dist-eps-rel` 默认 0.01） |
| 距离绝对误差 | < 0.5（`--dist-eps-abs` 默认 0.5） |
| `copyTo` roundtrip | `ntotal`、每 list 长度与 CPU 完全一致 |

#### 性能验收标准

对比 CPU 与 NPU 的构建索引耗时和检索 QPS（参数网格 nlist × nprobe × batch），测试方法见 `test_ivfpq_performance.py`（参数网格见 [6.2 节](#62-性能测试ivfpq-检索-qps-参数网格)）。

**验收指标**：

| 验收项 | 指标 | 备注 |
| -------- | ------ | ------ |
| NPU IVFPQ 构建索引耗时 | < CPU 基线耗时 | 推荐使用 replicateData=False 模式 |
| NPU IVFPQ 检索 QPS | ≥ CPU 基线 QPS | 推荐使用 replicateData=True 模式 |

### 2.3 DFX 要求

#### 可靠性

- 算法计算结果正确性保证（与 CPU 基线对齐）
- 异常输入与算子调用失败时抛出明确的 `FaissException`（具体校验项见 [3.4 节可靠性](#可靠性)）

#### 可测试性

- C++ 单元测试（Google Test）覆盖：实现层构造/重置/码本设置/入库、集成层 copyFrom/copyTo roundtrip（含残差模式 `by_residual` 透传校验）、分布式 roundtrip、端到端 train+add+search 与 CPU 对齐
- 无 NPU 设备时测试自动跳过（`FAISS_NPU_SKIP_IF_NO_DEVICE`）
- Python 精度/性能脚本支持参数网格与多卡模式（`--device-list`、`--replicate-data`）

#### 兼容性

- API 与 faiss 标准 API 保持一致（`NpuIndexIVFPQ` 继承 `faiss::IndexIVFPQ`），不影响主干代码与其他算法
- 自定义算子随 ops 工程一并编译部署（`ops_build.sh` / `ops_deploy.sh`），详见 [3.4 节兼容性](#兼容性)

## 3. 方案设计

### 3.1 总体方案

#### 设计思路

参考 faiss CPU `IndexIVFPQ` 的算法流程与 faiss GPU 的分层架构（用户层 → 实现层 → 算子层 → 资源层），在 NPU 平台上开发 `NpuIndexIVFPQ`（接口层）+ `IVFPQ`（实现层，继承 `IVFBase`）。核心设计要点：

1. **三段式检索管线镜像 CPU**：L1 粗量化（距离 + nprobe TopK）、L2 子空间距离查表、L3 PQ code 扫描 + TopK 合并，与 CPU `IndexIVFPQ::search` 的「粗量化 → 距离表 → 列表扫描」结构一一对应，保证检索结果对齐。
2. **数值路径在 NPU**：L1 距离用 `FaissAssignIvfpqCoarse` / `FaissDistFlatExtremaFp32` + `FaissTopkFlatFp32Cpu`（AICPU），L2 子空间距离用 `FaissDistIvfpqSubspace`，L3 扫描用 `FaissDistIvfpqIp/FaissDistIvfpqL2` + `FaissTopkIvfpqL3Cpu`（AICPU 合并）；PQ 编码（`pq.compute_codes`）、质心更新、分桶暂存等轻量逻辑留在 host 端，与 CPU 语义一致。
3. **训练双路径**：`useNpuTrain=true` 时粗量化器与 PQ 码本的 K-means 在 NPU 执行（距离/topk 算子 + host 质心更新），`false` 时复用 CPU `Clustering`，保证训练结果与 CPU 对齐。
4. **接口零改动**：`NpuIndexIVFPQ` 继承 CPU `IndexIVFPQ`，公开 `pq` 成员与 faiss 一致，调用方持有 `IndexIVFPQ*` 即可直接替换使用；`copyFrom` / `copyTo` 支持与 CPU 索引无损互转。

#### 技术架构

```text
┌──────────────────────────────────────────────────────────┐
│                   用户应用层                              │
│  NpuIndexIVFPQ (继承 faiss::IndexIVFPQ, 接口零改动)      │
│  IndexPreTransform / OPQ-IVFPQ / 用户代码                │
└──────────────────────────────────────────────────────────┘
                       ↓
┌──────────────────────────────────────────────────────────┐
│                API 层 (NpuIndexIVFPQ)                    │
│  - NpuIndexIVFPQConfig: deviceList / useNpuTrain /       │
│    useFloat16LookupTables / replicateData / ...          │
│  - train / add / add_with_ids / search /                 │
│    search_preassigned / copyFrom / copyTo                │
└──────────────────────────────────────────────────────────┘
                       ↓
┌──────────────────────────────────────────────────────────┐
│             实现层 (IVFPQ : IVFBase)                     │
│  ├── 训练: trainKMeansOnNpu (NPU K-means)                │
│  │         trainPQCodeBook_ (逐子空间训练)               │
│  ├── 入库: addPQCodes_ / assignCentroidOnDevice          │
│  └── 检索: searchStageL1_ (粗量化+TopK+L2)               │
│            searchStageL3_ (PQ 扫描 + TopK 合并)          │
└──────────────────────────────────────────────────────────┘
                       ↓
┌──────────────────────────────────────────────────────────┐
│                   算子层 (ops)                           │
│  FaissAssignIvfpqCoarse   (L1 粗量化分配, AICORE)        │
│  FaissDistIvfpqSubspace   (L2 距离查表, AIC+AIV)         │
│  FaissDistIvfpqIp         (L3 IP 扫描+TopK, AICORE)      │
│  FaissDistIvfpqL2         (L3 L2 扫描+TopK, AICORE)      │
│  FaissTopkFlatFp32Cpu     (L1 TopK 合并, AICPU)          │
│  FaissTopkIvfpqL3Cpu      (L3 TopK 合并, AICPU)          │
└──────────────────────────────────────────────────────────┘
                       ↓
┌──────────────────────────────────────────────────────────┐
│              ACL Runtime + NPU                           │
└──────────────────────────────────────────────────────────┘
```

#### 核心流程

##### 训练阶段

```text
输入训练数据 x (n × d)
  │
  ├─ 1. verifyPQSettings_ / verifyIVFSettings_ / initProductQuantizer_
  │        (校验 M/ksub/dsub, 初始化 pq 字段)
  │
  ├─ 2. 粗量化器训练 (nlist 个质心):
  │        useNpuTrain=true → sampleTrainData 采样
  │            → IVFPQ::trainKMeansOnNpu (NPU K-means)
  │        useNpuTrain=false → trainQuantizer_ (CPU Clustering)
  │
  ├─ 3. PQ 码本训练 (M 个子空间, 每个 ksub=256 质心):
  │        sampleTrainData 采样 → 按子空间切分 subspaceData[m]
  │        → 多设备并行 indexTrainImpl_ (NPU) 或 trainSubQuantizer_ (CPU)
  │        → savePQCodeBook_ 写入 pqCodeBook_ [M][ksub][dsub]
  │        (残差模式: 先 addL1_ 粗分配 → quantizer->compute_residual_n,
  │         对 x - centroid 残差向量训练码本)
  │
  └─ 4. setIndex_ 初始化实现层 (上传 PQ 质心)
          → updatePQCodeBook_ (setPQCentroids)
          → updateQuantizer (同步粗量化质心)
          → is_trained = true
```

##### 入库阶段

```text
输入 x (n × d) / ids
  │
  ├─ addPaged_: n 超过阈值时按 ADD_PAGE_SIZE_ 分页
  │
  └─ 每页 addImplCore_:
        a. L1: addL1_ → NPU assignCentroidOnDevice (多卡并行) 或 CPU quantizer->assign
        b. L2: addL2_ → pq.compute_codes (CPU, 与 L1 并行)
              (残差模式: L1 与 L2 串行, L2 需先取 L1 分配结果做残差;
               NPU FaissEncodeIvfpqResidual 算子 或 CPU
               compute_residual_n + compute_codes 兜底)
        c. 按 listId 分桶: assignCounts_ host 暂存 (codes + ids)
        d. copyVectorToDevice_ → IVFPQ::addPQCodes_ 批量上传
```

##### 检索阶段

```text
输入 query (n × d, Half) / nprobe / k
  │
  ├─ searchStageL1_ (合并 L1+L2):
  │    1. Half → FP32 (DataCast)
  │    2. L1 距离: runL1DistOp_ (FaissAssignIvfpqCoarse/FaissDistFlatExtremaFp32)
  │    3. L1 TopK: runL1TopkOp_ (FaissTopkFlatFp32Cpu, k=nprobe, AICPU)
  │    4. L2 子空间距离: runL2DistOp_ (FaissDistIvfpqSubspace)
  │    5. 结果拷回 coarseDistances/coarseIndices (D2D)
  │
  └─ searchStageL3_ (PQ 扫描 + TopK):
        a. coarseIndices D2H → 计算 tiling (tile/segment/chunk)
        b. fillL3InputData_ 填充 offset/baseSize/labelOffset
        c. runL3DistOp_ × launchNum (FaissDistIvfpqIp/FaissDistIvfpqL2)
        d. runL3TopkOp_ (FaissTopkIvfpqL3Cpu, AICPU 合并, launchNum>1 时)
        e. 结果 D2H → outDistances/outIndices
        (残差模式: L3 以粗量化距离 coarseScores 作偏置 coarseBias
         叠加到 PQ 查表距离; L2 粗距离经 0.5(||q||²+||c||²-d) 转 IP 分数)
```

### 3.2 技术选型

| 项 | 选型 | 说明 |
| ---- | ------ | ------ |
| NPU 编程框架 | ACL Runtime + aclnn 自定义算子 | 三段式检索与训练 K-means 全部使用自定义算子 |
| L1 算子 | `FaissAssignIvfpqCoarse` / `FaissDistFlatExtremaFp32` + `FaissTopkFlatFp32Cpu` | 粗量化距离计算 + nprobe TopK（AICPU） |
| L2 算子 | `FaissDistIvfpqSubspace` | query × codebook 距离查表，AIC（Matmul 内积）+ AIV（L2 范数/输出）混合 |
| L3 算子 | `FaissDistIvfpqIp/FaissDistIvfpqL2` + `FaissTopkIvfpqL3Cpu` | PQ code 查表累加 + block 内 TopK + 跨 block 合并 + label gather |
| 算子加载方式 | 函数指针延迟加载 | `getOpApiFuncAddr` 运行时获取，文件作用域加载一次 |
| 数值对齐 | 与 CPU `IndexIVFPQ` 语义对齐 | 同一码本/倒排数据下检索结果对齐；训练质心对齐（NPU 路径复用同源 K-means 语义） |
| 资源管理 | `NpuResources`（shared_ptr） | 每设备独立资源，多卡 `deviceShards_` 持有各卡资源与实现层实例 |
| 设备内存管理 | `DeviceVector` / `DeviceTensor` 缓存复用 | L3 各缓冲区（offset/baseSize/labelOffset/topk 等）跨调用缓存复用，避免频繁 `aclrtMalloc/aclrtFree`；`AclTensorGuard` RAII 管理 `aclTensor*` 生命周期 |
| Host 缓冲管理 | `std::vector` / `std::async` | 分桶暂存、质心更新、多卡并行任务 |
| 并发模型 | OpenMP + `std::async` | PQ 编码、质心更新（omp）、多卡训练/检索任务（async） |

### 3.3 功能与性能设计

#### 功能实现方案

##### NpuIndexIVFPQ（接口层，`faiss/npu/NpuIndexIVFPQ.h/.cpp`）

- 继承 CPU `faiss::IndexIVFPQ`，公开 `pq` 成员（`ProductQuantizer`）与 faiss 一致；持有配置 `NpuIndexIVFPQConfig`、主实现层 `std::shared_ptr<IVFPQ> index_` 与多卡 `deviceShards_`（每卡一个 `IVFPQ` 实例）
- `byResidual_`：残差模式开关，构造时从 CPU 源索引 `by_residual` 继承（`copyFrom`）或由构造参数传入，`copyTo` 时写回 `index->by_residual`；支持 L2 和 IP
- 构造（三种）：`(provider, const IndexIVFPQ*, config)` 从已训练 CPU 索引拷贝；`(provider, d, nlist, M, nbits, metric, byResidual, config)` 新建；`(provider, coarseQuantizer, d, nlist, M, nbits, metric, byResidual, config)` 自定义粗量化器
- `train(n, x)`：`verifyPQSettings_` → `initProductQuantizer_` → 粗量化器训练（NPU `trainKMeansOnNpu` 或 CPU `trainQuantizer_`）→ `trainPQCodeBook_`（逐子空间；残差模式先 `addL1_` 粗分配 + `quantizer->compute_residual_n` 得到残差向量再训练）→ `setIndex_` + `updatePQCodeBook_` + `updateQuantizer` → `is_trained = true`
- `add` / `add_with_ids`：`addImpl_` → `addPaged_`（大 batch 分页）→ `addImplCore_`（L1 + L2 并行、分桶；**残差模式 L1 与 L2 串行**，L2 需先取 L1 分配结果做残差）→ `copyVectorToDevice_`（批量上传）
- `searchImpl_`：单卡直连 `index_->search`；多卡分片走「CPU 粗量化 → `filterShardProbes` → 各卡 `searchPreassigned` → `mergeSearchResults_`」；多卡复制走「query 切分并行全量搜索」
- `copyFrom` / `copyTo`：与 CPU `IndexIVFPQ` 互转，`copyFrom` 使用 `addPQCodesBulk` 大块导入（`IVF_BULK_STAGING_PAGE_BYTES = 256MB` 分页），避免大 nlist 下逐 list 分配
- `setIndex_`：校验维度/nlist/M/nbits 后构造 `IVFPQ` 实现层，上传 PQ 质心（`setPQCentroids`）

##### IVFPQ（实现层，`faiss/npu/impl/IVFPQ.h/.cpp`，继承 `IVFBase`）

| 函数 | 实现要点 |
| ------ | ---------- |
| `trainKMeansOnNpu` | NPU K-means 完整流程（静态）：`initTraining_`（`rand_perm` seed 1234+1 选初始质心 + `normL2_` 归一化）→ `trainImpl_` 主循环 → `runKMeans_`（分 batch {64,32,16,8,4,2,1}）→ `trainBatchImpl_`（上传质心/平方范数/sizes/flags/attrs）→ `execTrainBatch_`（默认流跑距离算子 + AICPU 流跑 topk 算子）→ `updateCentroids_`（host 端按归属累加，omp 并行）。粗量化器（dim=D, nlist=nlist）与各子量化器（dim=dsub, nlist=ksub）复用同一实现 |
| `trainKMeansOnNpuDistributed` | 多卡 K-means：训练数据按卡分片、分块（`CoarseBlockLayout`）计算距离，`TrainingState` 管理各卡设备缓冲与归属统计，跨卡聚合质心更新 |
| `assignCentroidOnDevice` | 入库 L1 快路径：专用 fused 算子 `FaissAssignIvfpqCoarse`（query × 质心 L2 距离 argmin，输出 int32 质心 id，batch 上限 512），避免物化 batch × nlist 距离矩阵 |
| `trainPQ` | CPU 路径：基于残差向量（`x - centroid`）用 faiss `Clustering` 训练 PQ 码本（`useNpuTrain=false` 时由接口层逐子空间调用） |
| `encodeResidualsOnDevice` | 残差 PQ 编码（NPU 路径）：上传 query/assignments/codebook，`FaissEncodeIvfpqResidual` 算子按 batch 8192 编码残差 PQ 码；`dsub % 8 != 0` 或算子缺失时返回 false 走 CPU 兜底（`quantizer->compute_residual_n` + `pq.compute_codes`，分块 2^20 向量） |
| `addPQCodes_` | 块式倒排存储：`resizeBasePQ_` 按 `getPQVecCapacity_` 扩容（块大小 `IVF_PQ_BLOCK_SIZE = 16384*16` 向量），host→device 拷贝 PQ code + 追加 label，更新 `listVecNum_` 与设备端 list 信息 |
| `search` | 三段式检索入口：校验 `k ∈ [1, MAX_TOPK=320]`，预分配 maxBatch 缓冲，`searchBatchSizes_` 多级 batch（64→1）逐批执行 `searchStageL1_` + `searchStageL3_` |
| `searchStageL1_` | 合并 L1+L2：Half→FP32 转换 → `runL1DistOp_`（L1 距离）→ `runL1TopkOp_`（k=nprobe，AICPU）→ `runL2DistOp_`（子空间距离表）；分块 `CoarseBlockLayout`（blockNum/blockSize 由 nlist 与 gcd 推导），blockNum>1 时先 dist 后 topk 并同步，单块时先 topk 后 dist（Dir2 握手） |
| `searchStageL2_` | L2 独立调用：Half→FP32 → `runL2DistOp_`（query × `pqCentroidsDev_` → `(batch, M, ksub)` 距离表） |
| `searchStageL3_` | PQ 扫描 + TopK：coarseIndices D2H → 按 tile/segment/chunk 三层切分（`tileNum = ceil(nprobe/coreNum)`、`segNum = ceil(maxLen/vecsPerBlock)`、`chunkNum = ceil(maxSegmentLen/scanChunkSize)`，`scanChunkSize` 按 M≥32 取 8192 否则 16384）→ `fillL3InputData_` 填充 offset/baseSize/labelOffset → `runL3DistOp_` × launchNum（`FaissDistIvfpqIp/FaissDistIvfpqL2`，block 内 TopK + `computeTopk` 32 对齐）→ `runL3TopkOp_`（`FaissTopkIvfpqL3Cpu` AICPU 跨 block 合并，launchNum>1 时）→ D2H 输出 |
| `setPQCentroids` | 从 host 上传 PQ 码本到 `pqCentroidsDev_`（fp32）；`useFloat16LookupTables_` 时同时生成 `pqCentroidsHalfDev_`（fp16） |
| `ensureAicpuStream_` | 惰性创建 AICPU 流（FaissTopkFlatFp32Cpu / FaissTopkIvfpqL3Cpu 在 AICPU 执行），训练路径用独立内部 AICPU 流（`ensureAicpuStreamInternal_`） |

##### 自定义算子（`faiss/npu/ops/op_impl/`）

| 算子 | 功能 | 关键约束 |
| ------ | ------ | ------ |
| `FaissAssignIvfpqCoarse` | L1 粗量化分配：query × centroids L2 距离 argmin，输出 int32 label | 输入 FP32 ND；支持 ascend910b / 910_93 / 910_95 |
| `FaissEncodeIvfpqResidual` | 残差 PQ 编码：query − centroid（按 assignments 归属）后逐子空间查 codebook 输出 PQ code（int32） | 输入 FP32 ND；要求 `dsub % 8 == 0`；支持 ascend910b / 910_93 / 910_95 |
| `FaissDistIvfpqSubspace` | L2 距离查表：query × codebook → `(batch, M, ksub)` 距离表 | batch ∈ [1,256]；ksub 固定 256；metric 0=IP / 1=L2；dsub<8 走 Vector 路径、dsub≥8 走 Cube+Vector 路径；AIC 算内积 + AIV 算 L2 范数（`||q||² + ||c||² - 2·dot`） |
| `FaissDistIvfpqIp/FaissDistIvfpqL2` | L3 PQ 扫描：`dist = Σ_m queryPQ[q][m][code[m]]`，block 内 TopK（分片 16384/8192，小段 4096）+ 跨 block 合并 + label gather | `subSpaceNum ∈ {2,4,8,16,32}`；ksub 固定 256；codeBlockNum ≤ 256；单 block 最大 262144 向量；IP 取最大 / L2 取最小 |
| `FaissTopkFlatFp32Cpu`（AICPU） | L1/训练 topk：对距离矩阵取 top-k（含 argmin 场景 topk=1） | attrs[9] = {asc, k, burstLen, blockNum, pageId, pageNum, pageSize, quickTopk, blockSize} |
| `FaissTopkIvfpqL3Cpu`（AICPU） | L3 跨 block TopK 合并 | attrs[4] = {asc, k, blockNum, batchNum}；合并输入长度 32 对齐 |

##### 与 CPU 对齐的关键点

| 环节 | CPU 实现 | NPU 实现对齐方式 |
| ------ | ---------- | ------------------ |
| 粗量化距离 | `IndexFlatL2::compute_distance` / `search` | `FaissAssignIvfpqCoarse`（argmin）/ L1 距离 + `FaissTopkFlatFp32Cpu`（topk=nprobe） |
| PQ 编码 | `pq.compute_codes` | 相同（host 端，`addL2_` 直接调用） |
| 子空间距离表 | `pq.compute_distance_table` | `FaissDistIvfpqSubspace`（IP 直接输出内积，L2 用 `\|\|q\|\|² + \|\|c\|\|² - 2·dot` 展开） |
| 列表扫描 | `pq.compute_inner_prod_table` 查表累加 | `FaissDistIvfpqIp/FaissDistIvfpqL2` 按 code 查表累加 |
| TopK | 堆排序 | 设备端分块 TopK + AICPU 跨 block 合并，`computeTopk` 按 32 对齐（TopK 算子要求） |
| 残差计算 | `x - centroid`（`by_residual=true` 时） | 训练/入库：`quantizer->compute_residual_n`（或 NPU `FaissEncodeIvfpqResidual` 算子）对残差编码 PQ 码；检索：L2 为每个 probe 计算 `q-centroid` 的独立 LUT，IP 通过 `coarseBias` 修正 |
| K-means 质心更新 | `Clustering` + `compute_centroids` | `updateCentroids_` 按归属累加后除以计数，空簇保持 0；种子与 CPU 路径不同（NPU 路径 `rand_perm` seed 1234+1） |

##### 影响范围

| 文件/模块 | 开发类型 | 说明 |
| ----------- | ---------- | ------ |
| `faiss/npu/NpuIndexIVFPQ.h` | 新增 | NPU IVFPQ 公共 API（继承 CPU `IndexIVFPQ`）+ `NpuIndexIVFPQConfig` |
| `faiss/npu/NpuIndexIVFPQ.cpp` | 新增 | 接口层实现（train/add/search/copyFrom/copyTo/多卡） |
| `faiss/npu/impl/IVFPQ.h/.cpp` | 新增 | 实现层（三段式检索 + NPU K-means 训练 + 块式倒排存储） |
| `faiss/npu/impl/IVFBase.h/.cpp` | 新增 | IVF 公共基类（倒排列表、质心、list 信息同步） |
| `faiss/npu/ops/op_impl/faiss_assign_ivfpq_coarse/`、`faiss_encode_ivfpq_residual/`、`faiss_dist_ivfpq_*` | 新增 | 6 个 IVFPQ 专属自定义算子（含 `faiss_encode_ivfpq_residual` 残差编码算子） |
| `faiss/npu/ops/op_impl/faiss_topk_flat_fp32_cpu/` | 新增 | L1/训练 TopK（AICPU） |
| `faiss/npu/ops/op_impl/faiss_topk_ivfpq_l3_cpu/` | 新增 | L3 TopK 合并（AICPU） |
| `faiss/npu/test/TestNpuIVFPQ.cpp` | 新增 | 单元测试（实现层 + 集成层 + 扩展） |
| `faiss/npu/test/scripts/test_ivfpq_accuracy.py` | 新增 | Python 精度测试（含 `--opq` 模式） |
| `faiss/npu/test/scripts/test_ivfpq_performance.py` | 新增 | Python 性能测试（QPS 参数网格） |

### 3.4 安全隐私与DFX设计

#### 安全隐私

- 不涉及用户敏感数据处理
- 算子调用遵循 CANN 安全编码规范，所有 ACL 返回码均显式检查（`ACL_VERIFY`）
- Python 脚本对缓存目录做路径校验（`_validate_cache_dir`），禁止路径遍历（`../`）与绝对路径注入

#### 兼容性

- API 设计与 faiss 标准 API 保持一致（`NpuIndexIVFPQ` 继承 CPU `IndexIVFPQ`，调用方持有 `IndexIVFPQ*` 即可直接使用）
- 不影响 faiss 主干代码及其他算法，所有 NPU 实现位于 `faiss/npu/` 目录
- 自定义算子通过 ops 工程（`ops_build.sh`）编译部署为 custom op 包，随 CANN `ASCEND_CUSTOM_OPP_PATH` 加载；`useNpuTrain=false` 时仅依赖 `FaissTopkFlatFp32Cpu` 等检索算子
- 多卡能力依赖硬件（`getNumDevices()`），单卡环境自动退化为单卡路径

#### 可维护性

- 分层设计（API 层 → 实现层 → 算子层 → 资源层），职责清晰
- 训练（K-means）、入库、检索三段式结构与 CPU `IndexIVFPQ` 对应，便于后续跟进 faiss 主干演进
- L3 算子 host 侧 tiling 由 IP/L2 各自维护 `faiss_dist_ivfpq_ip_tiling.h`、`faiss_dist_ivfpq_l2_tiling.h`（tiling 流程复用），kernel 侧 tiling 结构体使用 `alignas(8)` 对齐 host 侧 `TILING_DATA_FIELD_DEF_STRUCT` 布局，注释明确说明避免字段偏移
- `IVFBase` 抽象倒排列表、质心、list 信息同步等公共能力，`IVFPQ` 只负责 PQ 特定逻辑，为后续 IVFFlat / IVFSQ 等索引复用

#### 可测试性

- Google Test 单元测试框架，无 NPU 设备自动跳过（`FAISS_NPU_SKIP_IF_NO_DEVICE`）
- **C++ 单元测试**（`faiss/npu/test/TestNpuIVFPQ.cpp`）：
  - `TestNpuIVFPQ`（实现层）：构造、reset、setPQCentroids、addVectors、addVectorsMultipleCalls（多次入库 list 长度校验）
  - `TestNpuIVFPQIntegration`（集成层）：构造（默认/自定义粗量化器）、copyFrom/copyTo roundtrip（ntotal、code_size、每 list 长度一致）、分布式 copyFrom/copyTo（≥2 卡）、端到端 train+add+search 与 CPU 对齐
  - `TestNpuIVFPQExtended`（扩展）：大 nlist / 多卡 / 复制模式等场景
- **Python 测试脚本**：
  - `faiss/npu/test/scripts/test_ivfpq_accuracy.py`：精度测试，支持 `--opq`、`--replicate-data`、`--check-copy-to`、`--search-only`、`--cache-mode` 等模式；对比 CPU/NPU 的 ID 匹配率（set/ranked）与距离误差
  - `faiss/npu/test/scripts/test_ivfpq_performance.py`：性能测试，nlist × nprobe × batch 参数网格 QPS 测量，支持 `--opq` 模式

#### DFX 日志设计

训练与搜索路径支持 `verbose` 日志（继承 faiss `Index` 的 `verbose` 字段）。关键日志点：

| 日志点 | 内容 | 说明 |
| -------- | ------ | ------ |
| 训练开始 | `AscendIndex::train: training %ld vectors of dims %d into %ld clusters` | `indexTrainImpl_` 打印训练向量数、维度、聚类数 |
| 训练完成 | `is_trained` 置位 | train 流程结束标志 |

#### 可靠性

- 算法计算结果正确性保证（与 CPU 基线对齐）
- 异常情况处理：
  - `resources` 为空、训练数据无效（`n <= 0 || x == nullptr`）、`niter <= 0` 时抛出 `FaissException`
  - `nlist % 64 != 0`（`getCoarseBlockLayout`）、`nlist < IVF_PQ_BURST_LEN` 时抛出异常，提示 NPU 算子约束
  - `k` 超出 `[1, MAX_TOPK]`、`nprobe` 超出 `[1, nlist]` 时抛出带参数的 `FaissException`
  - 无法获取当前设备向量核数，或设备返回非法核数时抛出异常
  - 算子调用失败（ACL 返回非 0）时抛出明确异常并附错误码
  - 残差模式支持 `METRIC_L2` 和 `METRIC_INNER_PRODUCT`；其他度量在构造参数校验时抛出异常
  - PQ 训练数据不足（`n < M * ksub`）或粗量化器未训练时抛出异常

### 3.5 编程与调用设计

#### 3.5.1 编程模型基本设计

##### 开发环境

| 项 | 要求 |
| ---- | ------ |
| 硬件平台 | Ascend NPU（Atlas 系列，ascend910b / 910_93 / 910_95） |
| 编程语言 | C++（AscendC 算子）+ Python（测试脚本） |
| NPU 编程框架 | ACL Runtime + aclnn 自定义算子（AICORE + AICPU） |
| 构建系统 | CMake（`FAISS_ENABLE_NPU` option）+ ops 独立构建（`ops_build.sh`） |
| 测试框架 | Google Test（C++）/ pytest 风格脚本（Python） |

##### 开发约束

- 必须安装 CANN 工具链与 NPU 驱动，设置 `ASCEND_CUSTOM_OPP_PATH` 指向自定义算子包
- 自定义算子须先 `bash ops_build.sh` 构建、`bash ops_deploy.sh` 部署
- 检索/训练依赖的算子约束：`nlist % 64 == 0`、`M ∈ {2,4,8,16,32}`、`ksub = 256`、`k ≤ 320`

##### 可验收设计

| 验收类型 | 环境 | 标准 |
| ---------- | ------ | ------ |
| 功能验收 | NPU 单卡 | 单元测试全部通过（TestNpuIVFPQ 系列用例） |
| 精度验收 | NPU 单卡 | 详见 [2.2 节精度验收标准](#精度验收标准) |
| 性能验收 | NPU 单卡 | 详见 [2.2 节性能验收标准](#性能验收标准) |

#### 3.5.2 接口定义与设计

##### 3.5.2.1 NpuIndexIVFPQ 构造

- **接口描述**：构造 NPU IVFPQ 索引对象，继承 CPU `IndexIVFPQ`，内部持有 `NpuResources`（shared_ptr）与实现层 `IVFPQ`。支持三种构造方式（新建 / 从 CPU 索引拷贝 / 自定义粗量化器），校验 provider 非空。
- **接口原型**：

```cpp
NpuIndexIVFPQ(
        NpuResourcesProvider* provider,
        const faiss::IndexIVFPQ* index,
        NpuIndexIVFPQConfig config = NpuIndexIVFPQConfig());

NpuIndexIVFPQ(
        NpuResourcesProvider* provider,
        int dims,
        idx_t nlist,
        idx_t subQuantizers,
        idx_t bitsPerCode,
        faiss::MetricType metric = faiss::METRIC_L2,
        bool byResidual = false,
        NpuIndexIVFPQConfig config = NpuIndexIVFPQConfig());

NpuIndexIVFPQ(
        NpuResourcesProvider* provider,
        Index* coarseQuantizer,
        int dims,
        idx_t nlist,
        idx_t subQuantizers,
        idx_t bitsPerCode,
        faiss::MetricType metric = faiss::METRIC_L2,
        bool byResidual = false,
        NpuIndexIVFPQConfig config = NpuIndexIVFPQConfig());
```

- **参数说明**：

| 参数名称 | 输入/输出 | 类型 | 描述 | 取值范围 |
| ---------- | ----------- | ------ | ------ | ---------- |
| provider | 输入 | NpuResourcesProvider* | NPU 资源提供者（如 `StandardNpuResources`） | 非空 |
| index | 输入 | const IndexIVFPQ* | 已训练的 CPU 索引（构造时拷贝到 NPU） | 已训练 |
| dims / d | 输入 | int | 向量维度 | 正整数，且 `d % M == 0`；`d > 1024` 触发非致命告警 |
| nlist | 输入 | idx_t | 倒排列表数 | 64 的倍数 |
| subQuantizers / M | 输入 | idx_t | 子量化器个数 | {2,4,8,16,32} |
| bitsPerCode / nbits | 输入 | idx_t | 每子向量比特数 | 8（ksub=256） |
| metric | 输入 | MetricType | 距离度量 | METRIC_L2 / METRIC_INNER_PRODUCT |
| byResidual | 输入 | bool | 是否使用残差编码 | true / false，默认 false |
| config | 输入 | NpuIndexIVFPQConfig | NPU IVFPQ 配置 | 见配置结构体 |
| coarseQuantizer | 输入 | Index* | 自定义粗量化器 | 已训练（train 前） |

- **调用参考代码**：

```cpp
#include <faiss/npu/NpuIndexIVFPQ.h>
#include <faiss/npu/StandardNpuResources.h>

auto provider = std::make_shared<faiss::npu::StandardNpuResources>();

faiss::npu::NpuIndexIVFPQConfig config;
config.useNpuTrain = true;               // 粗量化器/PQ 码本在 NPU 训练
config.useFloat16LookupTables = true;    // fp16 距离查表

faiss::npu::NpuIndexIVFPQ index(
        provider.get(), 128, 4096, 8, 8,
        faiss::METRIC_L2, false, config);
```

##### 3.5.2.2 train / add / search

- **接口描述**：在 NPU 上训练 / 入库 / 检索 IVFPQ 索引。
- **接口原型**：

```cpp
void train(idx_t n, const float* x) override;                          // x: n * d, 行主序, host
void add(idx_t n, const float* x) override;                            // 自动分配 id
void add_with_ids(idx_t n, const float* x, const idx_t* ids) override; // 显式 id
void search(
        idx_t n, const float* x, idx_t k,
        float* distances, idx_t* labels,
        const SearchParameters* params = nullptr) const override;      // x: n * d, host
void search_preassigned(
        idx_t n, const float* x, idx_t k,
        const idx_t* assign, const float* centroid_dis,
        float* distances, idx_t* labels,
        bool store_pairs,
        const SearchParametersIVF* params = nullptr,
        IndexIVFStats* stats = nullptr) const override;                // 跳过 L1
```

- **参数说明**：

| 参数名称 | 输入/输出 | 类型 | 描述 | 取值范围 |
| ---------- | ----------- | ------ | ------ | ---------- |
| n | 输入 | idx_t | 向量数量 | 正整数 |
| x | 输入 | const float* | 训练/入库/查询数据，shape [n, d] | 非空 |
| ids | 输入 | const idx_t* | 入库向量 id（add_with_ids） | 非空 |
| k | 输入 | idx_t | top-k | [1, MAX_TOPK=320] |
| distances | 输出 | float* | 检索距离，shape [n, k] | 非空 |
| labels | 输出 | idx_t* | 检索 id，shape [n, k] | 非空 |
| assign / centroid_dis | 输入 | const idx_t*/float* | 预分配结果（search_preassigned） | 非空 |

- **异常处理**：
  - `search` 前校验 `is_trained`、`k ∈ [1, MAX_TOPK]`、`nprobe ∈ [1, nlist]`（`getCurrentNProbe_`），不满足抛出 `FaissException`
  - `search_preassigned` 不支持 `store_pairs=true` 与 `stats != nullptr`，否则抛出异常
  - 所有 ACL 算子调用失败抛出带错误码的 `FaissException`

- **调用参考代码（OPQ + IVFPQ 端到端）**：

```cpp
// ---- 1. OPQ 训练 + 变换 (NPU) ----
faiss::npu::NpuOPQMatrix opq(provider.get(), d, M);
opq.niter = 3;
opq.train(nb, xb);                 // A 写入 opq.A (d2 × d, 行主序)

std::vector<float> xbT(nb * d), xqT(nq * d);
opq.apply_noalloc(nb, xb, xbT.data());
opq.apply_noalloc(nq, xq, xqT.data());

// ---- 2. NPU IVFPQ 训练 + 入库 + 检索（旋转后的数据）----
faiss::npu::NpuIndexIVFPQConfig config;
config.useNpuTrain = true;
config.useFloat16LookupTables = true;
faiss::npu::NpuIndexIVFPQ npuIvfpq(
        provider.get(), d, nlist, M, nbits,
        faiss::METRIC_INNER_PRODUCT, false, config);
npuIvfpq.train(nb, xbT.data());
npuIvfpq.add_with_ids(nb, xbT.data(), ids.data());
npuIvfpq.nprobe = nprobe;
npuIvfpq.search(nq, xqT.data(), k, distances, labels);
```

##### 3.5.2.3 多卡部署（分片 / 复制）

```cpp
faiss::npu::NpuIndexIVFPQConfig config;
config.deviceList = {0, 1};          // 多卡联合持有（≥2 训练卡自动启用分布式 K-means）
config.useNpuTrain = true;
// 分片模式（默认）：倒排列表按 list 路由到各卡, 检索结果合并
// faiss::npu::NpuIndexIVFPQ sharded(provider.get(), d, nlist, M, nbits, metric, false, config);

// 复制模式：每卡持有全量倒排列表, query 切分并行搜索
config.replicateData = true;
faiss::npu::NpuIndexIVFPQ replicated(
        provider.get(), d, nlist, M, nbits, metric, false, config);
replicated.train(nb, xb);
replicated.add(nb, xb);
replicated.nprobe = nprobe;
replicated.search(nq, xq, k, distances, labels);
```

##### 3.5.2.4 Python 侧使用

```python
import faiss
import numpy as np

d, nb, nq = 128, 50000, 64
nlist, M, nbits, nprobe, k = 1024, 8, 8, 32, 10

np.random.seed(12345)
xb = np.random.random((nb, d)).astype('float32')
xq = np.random.random((nq, d)).astype('float32')

res = faiss.StandardNpuResources()

config = faiss.NpuIndexIVFPQConfig()
config.useNpuTrain = True
config.useFloat16LookupTables = True

npu_idx = faiss.NpuIndexIVFPQ(res, d, nlist, M, nbits,
                              faiss.METRIC_INNER_PRODUCT, False, config)
npu_idx.train(xb)
npu_idx.add(xb)
npu_idx.nprobe = nprobe
D, I = npu_idx.search(xq, k)
```

**Python 接口说明**：

| 方法 | 说明 |
| ------ | ------ |
| `train(x)` | 训练 IVFPQ 索引，`x` 为 `(n, d)` float32 numpy 数组 |
| `add(x)` / `add_with_ids(x, ids)` | 入库 |
| `search(x, k)` | 检索，返回 `(D, I)` |
| `copy_from(index)` / `copy_to()` | 与 CPU 索引互转 |
| `nprobe` | 属性，探测列表数 |

**Python 属性（继承 faiss 标准接口）**：

| 属性 | 类型 | 说明 |
| ------ | ------ | ------ |
| `nprobe` | `int` | 探测列表数 |
| `is_trained` | `bool` | 是否已训练 |
| `ntotal` | `int` | 入库向量总数 |
| `pq` | `ProductQuantizer` | PQ 量化器（M/nbits/ksub/centroids） |

## 4. 缺点和风险

### 4.1 潜在风险

#### 精度风险

- NPU 自定义算子（距离、TopK）与 CPU BLAS 的浮点累加顺序不同，距离值存在微小差异；边界样本（距离接近的候选）在 TopK 取舍上可能不同，属可接受的数值噪声范围
- `useNpuTrain=true` 训练路径的 K-means 初始质心选择（`rand_perm` seed 1234+1）与 CPU `Clustering` 种子不同，训练出的质心/码本可能不同，但检索精度验收以 ID 匹配率与距离误差为口径，不要求质心逐点一致
- L2 子空间距离算子用 `||q||² + ||c||² - 2·dot` 展开计算，fp16 查表（`useFloat16LookupTables`）在 M×ksub 较大时引入量化误差，通过精度验收阈值控制

#### 性能风险

- 检索路径存在多次 host↔device 拷贝（query 上传、L1 TopK 结果 D2H 后 L3 tiling 用、coarseIndices D2H、最终结果 D2H），小 batch 下拷贝开销可能掩盖 NPU 算力优势
- 多卡分片模式检索在 host 端执行粗量化（CPU `quantizer->search`）后按卡过滤 probe，host 串行部分可能成为瓶颈；`replicateData` 模式以 N× 显存为代价换取吞吐
- L3 算子按 tile/segment/chunk 三层切分，launchNum 较大时多次算子启动 + AICPU 合并的调度开销需评估
- **SoC 核心数适配**：训练算子 tiling 与检索 L1 缓冲区均按当前设备的向量核数计算，同一进程可使用向量核数不同的设备
- 入库 L2（PQ 编码）在 host 端执行，M 较大时编码耗时可能成为入库瓶颈

#### 兼容性风险

- **nlist 约束**：`nlist % 64 == 0`（`IVF_PQ_BURST_LEN`），非 64 倍数 nlist 需先对齐
- **M 约束**：`M ∈ {2,4,8,16,32}`（L3 算子 `subSpaceNum` 限制），与 CPU 任意 M 不同
- **ksub 约束**：固定 256（nbits=8），不支持其他 nbits 配置
- **残差模式约束**：支持 `METRIC_L2` 和 `METRIC_INNER_PRODUCT`；NPU 残差编码算子 `FaissEncodeIvfpqResidual` 要求 `dsub % 8 == 0`（不满足时自动回退 CPU `compute_residual_n` + `compute_codes`）
- **k 上限**：`k ≤ MAX_TOPK=320`，超出需多次检索合并

### 4.2 负面影响

#### 对 faiss 主干的影响

- 不修改 faiss 主干代码，所有 NPU 实现在 `faiss/npu/` 目录下独立开发
- 不影响其他算法（Flat、IVFFlat、OPQ 等）

### 4.3 实现成本

#### 维护成本

- 需跟进 CANN 版本更新对 aclnn 自定义算子（Ascendc 框架、tiling 接口）的影响
- 需跟进 faiss 主干 `IndexIVFPQ` 实现的演进（训练流程、默认参数、新增接口）
- 5 个自定义算子的 host tiling 与 kernel 实现需随芯片（ascend910b / 910_93 / 910_95）验证
- 多卡路径（分片/复制/分布式训练）的同步与合并逻辑复杂，回归面较大

### 4.4 应对措施

- **精度风险**：以 CPU `IndexIVFPQ` 检索结果为基线，建立 ID 匹配率 + 距离误差双重验收；边界差异通过容差参数（`--dist-eps-rel` / `--dist-eps-abs`）量化
- **性能风险**：检索 QPS 对比 CPU 基线；若拷贝开销明显，可评估 query 常驻 device、减少往返拷贝的优化方向
- **充分的单元测试与集成测试**：覆盖实现层、集成层（copyFrom/copyTo roundtrip）、多卡、复制模式与 Python 端到端
- **维护成本**：与 OPQ 共用工具函数（`DeviceTensor`/`DeviceVector`/`DataCast`），算子在 ops 工程统一构建部署

## 5. 现有技术

### faiss 开源实现

- **faiss CPU `IndexIVFPQ`**（`faiss/IndexIVFPQ.h/.cpp`）：本提案 NPU 实现的精度基线。训练流程：粗量化器 K-means（`Clustering`）→ PQ 码本训练（`ProductQuantizer::train`，逐子空间 K-means）→ 入库（粗量化 `quantizer->assign` + `pq.compute_codes`）→ 检索（`search_preassigned`：粗量化 → 距离表 `compute_distance_table` → 列表扫描 `decode` 累加 → heap TopK）
- **faiss GPU `GpuIndexIVFPQ`**（`faiss/gpu/GpuIndexIVFPQ.h`）：架构参考，分层设计（用户层 → 实现层 → 算子层 → 资源层），`GpuIndexIVFPQConfig` 的配置项语义（`useFloat16LookupTables` / `usePrecomputedTables` / `interleavedLayout` / `indicesOptions`）在 `NpuIndexIVFPQConfig` 中保持对齐

### 可复用的 faiss 组件

| 组件 | 来源 | 复用方式 |
| --- | ---- | ------- |
| `IndexIVFPQ` | faiss CPU | 作为 `NpuIndexIVFPQ` 的基类，`pq` 成员、`nprobe`、`is_trained`、`ntotal` 等直接继承 |
| `ProductQuantizer` | faiss CPU | `pq.compute_codes`（编码）、`pq.centroids`（码本数据源）直接复用 |
| `Clustering` / `ClusteringParameters` | faiss CPU | `useNpuTrain=false` 时粗量化器与 PQ 码本训练路径 |
| `IndexFlatL2` | faiss CPU | 默认粗量化器（多卡分片模式的 host 端粗量化） |
| `FAISS_THROW_IF_NOT*` / `FAISS_ASSERT` | faiss impl | 异常检查体系 |
| `DeviceTensor` / `DeviceVector` / `DataCast` | faiss/npu utils | 设备张量与数据类型转换 |
| `aclrtGetDeviceInfo` | AscendCL Runtime | 按当前设备获取向量核数，用于检索 L1 缓冲区布局 |

### 借鉴与差异

- **借鉴**：CPU `IndexIVFPQ` 的三段式检索流程与数值语义、faiss GPU 的分层架构与配置项语义、`ProductQuantizer` 编码复用
- **差异**：检索三段式（L1/L2/L3）全部由 NPU 自定义算子执行（AICORE + AICPU），训练支持 NPU K-means 双路径；多卡部署提供分片（sharded）与全量复制（replicated）两种模式，≥2 训练设备时自动启用分布式 K-means 训练

## 6. 测试结果

### 6.1 精度测试（CPU vs NPU 检索结果一致性）

#### 测试环境与参数

对比 CPU `IndexIVFPQ` 与 NPU `NpuIndexIVFPQ` 在同一训练数据、同一参数下的检索结果（ID 匹配率 + 距离误差），测试方法见 `test_ivfpq_accuracy.py`。

| 参数 | 值 | 说明 |
| --- | --- | --- |
| 维度 d | 128（默认，可配 1024 等） | 向量维度 |
| nbase | 50,000（默认） | 底库向量数（随机生成，seed=12345） |
| nq | 4（默认） | 查询向量数 |
| nlist | 1,024（默认） | 聚类中心数 |
| M | 4（默认） | PQ 子量化器数 |
| nbits | 8 | 每子量化器比特数 |
| nprobe | 32（默认） | 探测聚类数 |
| k | 10 | top-k |
| metric | L2 / IP | 距离度量 |
| useFloat16LookupTables | true（默认） | fp16 查表 |
| 对比容差 | dist-eps-rel=0.01, dist-eps-abs=0.5 | 距离相对/绝对容差 |
| ID 匹配口径 | set（默认）/ ranked | 集合匹配 / 逐位匹配 |
| 数据精度 | float16（默认）/ float32 | 查询数据精度 |

#### 结果

```text
============================================================
  CPU vs NPU 结果一致性对比
============================================================

配置: 查询数=4, top-k=10, 度量=IP, 总元素数=40
ID 匹配模式: set
距离容差: 相对 1% + 绝对 0.5

Query   MatchRate    DistPass     MaxDiff
--------------------------------------------------
[PASS] Query 0   100.0      % 100.0      % 0.000000
[PASS] Query 1   100.0      % 100.0      % 0.000000
[PASS] Query 2   100.0      % 100.0      % 0.000000
[PASS] Query 3   100.0      % 100.0      % 0.000000

==================================================
整体统计:
  ID 匹配 (set): 40/40 (100.00%)
  距离精度: 40/40 (100.00%)
  最大绝对误差: 0.0000002384
  平均绝对误差: 0.0000000298
结果完全一致
```

### 6.2 性能测试（IVFPQ 检索 QPS 参数网格）

#### 测试环境与参数

对比 CPU 与 NPU 的检索 QPS，遍历 nlist × nprobe × batch 参数网格，测试方法见 `test_ivfpq_performance.py`。

| 参数 | 值 | 说明 |
| ------ | ----- | ------ |
| 维度 d | 128（默认） | 向量维度 |
| nbase | 50,000（默认） | 底库向量数 |
| nq | 1,024（默认） | 查询向量数 |
| nlist | [1024, 2048, 4096]（默认网格） | 聚类中心数列表 |
| nprobe | [8, 16, 32, 64]（默认网格） | 探测聚类数列表 |
| batch | [1, 4, 16, 64, 256]（默认网格） | 查询 batch 大小列表 |
| M / nbits | 4 / 8 | PQ 参数 |
| warmup / repeat | 2 / 5 | 预热与正式测量次数（取平均） |
| metric | L2 / IP | 距离度量 |

#### 结果

```text
============================================================
  nlist=1024 QPS 网格测量
============================================================
----------------------------------------------------------------------------------------
nprobe   batch    avg(ms)      std(ms)      min(ms)      max(ms)      QPS
----------------------------------------------------------------------------------------
8        1        1.345        0.032        1.296        1.384        743.51
8        4        1.323        0.040        1.276        1.373        3024.45
8        16       1.504        0.013        1.484        1.518        10638.69
8        64       2.204        0.015        2.181        2.220        29040.14
8        256      7.886        0.043        7.828        7.938        32462.67
16       1        1.304        0.016        1.286        1.326        766.64
16       4        2.391        1.916        1.320        6.216        1673.27
16       16       1.639        0.021        1.614        1.666        9764.13
16       64       2.830        0.043        2.783        2.908        22617.66
16       256      10.274       0.036        10.231       10.324       24917.54
32       1        1.276        0.025        1.247        1.322        783.63
32       4        1.632        0.388        1.426        2.407        2450.73
32       16       1.896        0.023        1.863        1.936        8437.97
32       64       4.017        0.020        3.990        4.042        15933.72
32       256      15.457       0.732        15.041       16.920       16562.12
64       1        1.337        0.021        1.311        1.371        747.83
64       4        1.564        0.022        1.540        1.602        2558.20
64       16       5.937        6.762        2.536        19.461       2694.81
64       64       6.418        0.158        6.329        6.733        9972.34
64       256      24.833       0.609        24.427       26.035       10308.74
----------------------------------------------------------------------------------------
```

### 6.3 结论

- **结果对齐**：NPU 与 CPU 在同一码本/倒排数据下检索结果一致（ID 匹配率与距离误差满足 [2.2 节精度验收标准](#精度验收标准)），`copyFrom` / `copyTo` roundtrip 数据完整。
- **检索加速**：NPU 检索吞吐相对 CPU 基线提升，nlist/nprobe/batch 越大优势越明显（待实测数据）。
- **训练加速**：`useNpuTrain=true` 时粗量化器/PQ 码本训练下沉 NPU（待实测数据）。
- 偏差主要来源于 NPU 与 CPU 在浮点累加顺序上的数值差异，属可接受的数值噪声范围。

## 附录

### 参考资料

- faiss CPU IVFPQ 实现：`faiss/IndexIVFPQ.h/.cpp`、`faiss/impl/ProductQuantizer.h/.cpp`、`faiss/Clustering.h`
- faiss GPU IVFPQ 架构：`faiss/gpu/GpuIndexIVFPQ.h`
- NPU IVFPQ 实现：`faiss/npu/NpuIndexIVFPQ.h/.cpp`、`faiss/npu/impl/IVFPQ.h/.cpp`、`faiss/npu/impl/IVFBase.h/.cpp`
- NPU IVFPQ 自定义算子：`faiss/npu/ops/op_impl/faiss_assign_ivfpq_coarse/`、`faiss_dist_ivfpq_subspace/`、`faiss_dist_ivfpq_ip/`、`faiss_dist_ivfpq_l2/`、`faiss_encode_ivfpq_residual/`、`faiss_topk_flat_fp32_cpu/`、`faiss_topk_ivfpq_l3_cpu/`
- NPU IVFPQ 测试：`faiss/npu/test/TestNpuIVFPQ.cpp`
- NPU IVFPQ Python 测试脚本：`faiss/npu/test/scripts/test_ivfpq_accuracy.py`、`test_ivfpq_performance.py`、`test_ivfpq_common.py`
- NPU 工具组件：`faiss/npu/utils/DeviceUtils.h`（按设备查询向量核数）、`faiss/npu/utils/DeviceTensor.h` / `DeviceVector.h`（设备张量）、`faiss/npu/utils/DataCast.h`（Half↔FP32 转换）

### 术语表

| 术语 | 含义 |
| --- | --- |
| IVFPQ | Inverted File with Product Quantization，倒排乘积量化索引 |
| IVF | Inverted File，倒排文件（粗量化器 + 倒排列表） |
| PQ | Product Quantization，乘积量化（M 个子空间各自量化） |
| nlist | 倒排列表（聚类中心）数量 |
| M (subSpaceNum) | PQ 子空间数量（NPU 约束 {2,4,8,16,32}） |
| nbits | 每子空间编码比特数（NPU 固定 8，ksub=256） |
| ksub | 每子空间聚类中心数，`ksub = 2^nbits = 256` |
| dsub | 子向量维度，`dsub = d / M` |
| nprobe | 检索时探测的倒排列表数 |
| L1 | 检索第一阶段：粗量化（query → 最近 nprobe 个质心） |
| L2 | 检索第二阶段：子空间距离查表（query × codebook 距离表） |
| L3 | 检索第三阶段：PQ code 扫描 + 距离累加 + TopK 合并 |
| AICORE | AI Core，NPU 计算核心（距离/扫描算子） |
| AICPU | AI CPU，NPU 控制核心（TopK 合并算子） |
| AIC / AIV | AI Core Cube / Vector 单元（子空间距离算子混合模式） |
| TopK | 取距离最大/最小的 k 个结果 |
| MAX_TOPK | 单次检索 k 上限（320） |
| useNpuTrain | 粗量化器/PQ 码本是否在 NPU 训练 |
| useFloat16LookupTables | PQ 质心是否以 fp16 存储（降低内存/带宽） |
| by_residual | 残差模式开关：训练/入库对 `x - centroid` 编码 PQ 码；检索支持 L2 逐 probe residual LUT 和 IP 粗量化偏置 |
| replicateData | 全量复制模式（每设备持有完整倒排列表） |
| deviceList | 共同持有索引的设备列表 |
| CoarseBlockLayout | L1 距离算子的分块布局（blockNum/blockSize） |
| vectorCoreNum | 运行时按当前设备获取的向量核数 |
| DeviceScope | 设备上下文管理器，自动设置 NPU 设备号 |
| copyFrom / copyTo | CPU ↔ NPU 索引互转 |
