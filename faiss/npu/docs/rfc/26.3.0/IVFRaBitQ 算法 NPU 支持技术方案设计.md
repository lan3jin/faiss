# IVFRaBitQ 算法 NPU 支持技术方案设计

**状态 (Status):** Implemented

**作者 (Authors):** 杜利强(@duliqiang)

**创建日期 (Created):** 2026-09-09

**更新日期 (Updated):** 2026-09-21


## 1. 概述

### 1.1 简介

本提案为 faiss-npu 提供 **IVFRaBitQ（倒排 + 1-bit RaBitQ）** 索引在昇腾 NPU 上的完整能力：训练、入库、检索与 CPU `IndexIVFRaBitQ` 互转，并支持多卡分片 / 副本部署。

主要工作包括：

- 开发接口层 `NpuIndexIVFRaBitQ`（继承 `NpuIndexIVF` / 对齐 CPU `IndexIVFRaBitQ` 语义），覆盖 `train` / `add` / `search` / `search_preassigned` / `copyFrom` / `copyTo` / `remove_ids` / `update`
- 开发实现层 `IVFRaBitQ`（`faiss/npu/impl/IVFRaBitQ.*`，继承 `IVFBase`），维护设备侧 codes / L1 / L2 因子与质心 LUT。产品约束 **d == 128**。
- 接入自定义算子：`faiss_rotate_fp32_l2`、`faiss_dist_ivf_rabitq_fp32_l2`、`faiss_topk_ivf_rabitq_fp32`（AICPU）、`faiss_encode_rabitq_precompute`。粗排、Query LUT、入库 k=1 分配则直接调用 CANN 已有的 ACLNN 接口（`aclnnMm`、Expand、Add、`aclnnTopk`），不再单独写算子
- 支持可选随机正交旋转、CPU Refine、ID 过滤（Range / Bitmap / Not / `IDSelectorRoaring`：id 列表或 CRoaring frozen/portable 字节，Host 物化 bitmap）
- 支持 `deviceList` 多卡：**分片**（默认，按 list 路由）与 **全量复制**（`replicateData=true`，检索按 query 切分并行）
- 设备粗排、Query LUT、设备 TopK 均可通过 `NpuIndexIVFRaBitQConfig` 开关；热路径分段耗时用环境变量 `FAISS_NPU_RABITQ_PROFILE=1` 打印



### 1.2 动机



#### 背景

RaBitQ 以极低比特对向量做近似编码，结合 IVF 倒排可在大规模底库上取得压缩率与召回的折中。开源 Faiss 提供 CPU `IndexIVFRaBitQ`；GPU / cuVS 亦有 IVF-RaBitQ 路径。IndexSDK tech_v26.2.0 已具备 Ascend 侧距离 / TopK 算子，faiss-npu 需将其工程化为与 Faiss API 一致的索引类型。

#### 痛点

- **NPU 适配缺失**：早期 faiss-npu 以 Flat / IVFPQ 为主，缺少 IVFRaBitQ 的训练—入库—检索闭环
- **检索瓶颈**：CPU NotQ 扫描随 `nb × nprobe` 增长，百万～千万级底库吞吐不足
- **粗排带宽浪费**：早期设备粗排曾把完整 `[nq, nlist]` 距离矩阵 D2H 后再做 host top-nprobe，成为热路径主导耗时



#### 价值

- 补齐 NPU 上 IVF + 1-bit RaBitQ 能力，与 IVFPQ / OPQ 形成互补的压缩检索选项
- 距离核与 AICPU TopK 下沉 NPU；相对 CPU 的加速比只跟 **同脚本、同线程** 的 CPU 基线比（见 [6. 测试结果](#6-测试结果)），不作跨场景 SLA
- `copyFrom` / `copyTo` / Cloner 与 CPU 索引互转，降低迁移成本
- 多卡分片扩展容量、副本切 query 提升吞吐；环境开关便于精度对照与性能剖析



### 1.3 目标

- 支持 IVFRaBitQ 在 NPU 上的 **训练**、**入库**、**检索**全流程
- 单位正交矩阵下，检索精度与 CPU `IndexIVFRaBitQ`（NotQ）对齐
- 支持 `copyFrom` / `copyTo` 与 `index_cpu_to_npu` / `index_npu_to_cpu` / 多卡 Cloner
- 支持多卡分片与副本；支持可选 Refine、ID 过滤、删除 / 更新
- 粗排默认在 NPU 上完成：每个 query 只把选中的 `nprobe` 个倒排编号及其分数拷回 Host，不再回传整张 `nq × nlist` 距离表



## 2. 用例分析



### 2.1 功能需求



#### 核心功能


| 功能      | 说明                                                                                                                                                                                     |
| ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 索引构建    | `train` 训粗量化质心：`nlist≥64` 且 NPU 可用时走 `IVFPQ::trainKMeansOnNpu`，否则 CPU `Clustering`。质心写入 CPU `IndexFlat` 并同步到各 shard。可选随机正交矩阵。                                                          |
| 入库      | `add` / `add_with_ids`：可选旋转后做 k=1 粗分配（设备按批 8192，失败则 CPU `assign`），再按 inverted list 做 1-bit 编码（大 list 用 `faiss_encode_rabitq_precompute`，否则 host `RaBitQuantizer`），最后按分片或副本写入设备。 |
| 检索      | `search` / `search_preassigned`：在首卡做旋转、Query LUT 和粗排（d=128 无需 pad）；各卡 `BoundDeviceWorker` 扫倒排并做 TopK；分片结果再 merge，副本按 query 切到各卡。`search_preassigned(..., store_pairs=true)` 抛错。可选 Refine（**仅 L2 语义**；IP+Refine 未定义）。 |
| 索引互转    | `copyFrom` / `copyTo`：CPU 侧 packed 布局（codes 后接 L2、L1 两个 float）与 NPU 三分量互转。Cloner 双向。                                                                                                   |
| 多卡部署    | `deviceList` 指定卡。默认分片（`listId % 卡数`）；`replicateData=true` 时每卡一份全量，检索把 query 均分到各卡并行。                                                                                                   |
| ID 过滤   | `SearchParametersIVF.sel`：Range / Bitmap / Not 直接进距离核；Array / Batch / All / `IDSelectorRoaring`（id 列表或 CRoaring frozen/portable 字节）在 **`ntotal > 0`** 时 Host 物化成 bitmap（核不解析 roaring）。`ntotal==0` 时 Roaring 视为不支持并抛错。其余类型在 search 上抛错。 |
| 删除 / 更新 | `remove_ids` 按选择器压缩倒排；`update` 按 id 删除后再 add，返回底库中不存在的 id。                                                                                                                             |
| Refine  | `needRefine=true` 时先放大粗排宽度 `coarseK`，再用 host 原始向量做 **`fvec_L2sqr` 重排**。仅对 `METRIC_L2` 有定义；IP 索引不要开 Refine（当前不会按内积精排）。 |




#### 参数规格


| 参数                           | 取值                                              | 备注                                                                            |
| ---------------------------- | ----------------------------------------------- | ----------------------------------------------------------------------------- |
| 输入维度 `d`                     | **仅 128**                                         | 构造 / copyFrom / `ensureSearchOnNpu_` 均校验 `d == 128`（不是 `d%8==0`）。`kernelDim == 128`，无需 pad |
| 倒排列表数 `nlist`                | 正整数                                             | 粗量化质心数                                                                        |
| 探测数 `nprobe`                 | `[1, nlist]`                                    | `search` / `search_preassigned`                                               |
| top-k `k`                    | `k ≥ 1`                                         | AIV heap / AICPU 输出宽等于 `k`（或 Refine 的 `coarseK`）；失败则 **host heap**（距离仍可在 NPU） |
| 距离度量                         | **L2 / IP**                                     | 设备粗排：L2 为 mm→L2→`aclnnTopk(min)`；IP 为 mm→`aclnnTopk(max)`                     |
| 量化比特                         | **1-bit only**                                  | `code_size = (d+7)/8 + 8`（codes + L2 + L1）                                    |
| `device` / `deviceList`      | 默认 `device=0`；空 `deviceList` → `{device}`       | 逻辑 device id                                                                  |
| `replicateData`              | false（默认）/ true                                 | false=分片；true=每卡副本                                                            |
| `useRandomOrthogonalMatrix`  | true（默认）                                        | 精度对比须设 **false**（单位阵）                                                         |
| `matrixSeed`                 | 12345                                           | 正交矩阵种子                                                                        |
| `needRefine` / `refineAlpha` | false / 2.0                                     | `coarseK = max(k, ceil(k*alpha))`；Refine 仅 L2                               |
| `maintainHostVectors`        | true（默认）                                        | Refine / update 需要；`needRefine` 时强制                                           |
| `useDeviceLut`               | true（默认）                                        | 设备 Query LUT（`aclnnMm`）；失败回退 host sgemm                                       |
| `useDeviceCoarse`            | true（默认）                                        | 设备粗排；失败回退 CPU Flat                                                            |
| `useDeviceEncode`            | true（默认）                                        | list≥2048 时设备编码（d 固定 128，满足 64 对齐）                                      |
| `useDeviceTopk`              | true（默认）                                        | 无过滤且 `k≤1024` 且 `maxList≤2048` 走 AIV heap；否则 AICPU                            |
| CPU 侧未暴露                     | `qb` / `centered` / `IVFRaBitQSearchParameters` | NPU 固定 1-bit NotQ 语义路径                                                        |




#### 随机种子规范


| 用途    | 种子值                      | 说明                                 |
| ----- | ------------------------ | ---------------------------------- |
| 正交矩阵  | `matrixSeed`（默认 12345）   | `useRandomOrthogonalMatrix=true` 时 |
| 粗量化训练 | faiss `Clustering` / 调用方 | 与 CPU IVF 训练路径一致                   |




#### 功能要求

- 支持完整 train → add → search；单位正交下与 CPU NotQ 结果对齐
- `copyFrom` / `copyTo` 保持 `ntotal`、list 长度与 packed 布局可互转
- 自定义算子经 `ops_build.sh` / 部署后由 `ASCEND_CUSTOM_OPP_PATH` 加载；`RaBitQOpApi` 动态解析符号
- 多卡时每 shard 持有独立 `IVFRaBitQ` 实例；检索用 `BoundDeviceWorker` 绑定设备上下文
- `NpuIndexIVFRaBitQ.search` 必须走设备路径；未训练、`d != 128`、算子未加载、不支持的 `IDSelector` 均抛错。CPU 检索请用 `IndexIVFRaBitQ`



### 2.2 性能需求



#### 精度验收标准

以 CPU `IndexIVFRaBitQ` 为基线（**双方均关闭随机正交**），覆盖 copyFrom 同码本对齐与独立 train 场景。**产品回归以 Python `test_ivfrabitq_accuracy.py` 为准**（脚本默认 `--min-match-ratio 0.99`）。C++ `TestNpuIVFRaBitQ.cpp` 需打开 CMake `BUILD_TESTING`。


| 验收项                  | 指标                                     |
| -------------------- | -------------------------------------- |
| 日常门禁（accuracy 脚本）    | ID 匹配 ≥ **0.99**（`--min-match-ratio`） |
| 历史宽松阈值               | 小库（<2048）独立训练允许 ≥ 80%                |
| 距离相对误差               | 典型 max_rel ≪ 1e-3（实测见 [6.1](#61-精度测试)） |
| `copyTo` roundtrip   | `ntotal`、`code_size`、list 布局一致         |
| 多卡 shard / replicate | 日常与单卡 ID 匹配目标 1.0（实测可达）；历史宽松 ≥ 80% 不作门禁 |




#### 性能验收标准

对比 CPU 与 NPU 检索时延 / QPS（`test_ivfrabitq_performance.py`）。NPU-only 大库吞吐可用 `bench_ivfrabitq_qps.py`。


| 验收项        | 指标                 | 备注                                          |
| ---------- | ------------------ | ------------------------------------------- |
| NPU 检索 QPS | ≥ CPU 基线           | 须同脚本同 OpenBLAS/OMP 线程。合成数据百万级约 4×（§6.2）；SIFT 加速比因 CPU 基线更慢可到百倍，**不作 SLA** |
| 设备粗排       | 稳态 `coarse_*` 为毫秒级 | 仅 D2H `[nq, nprobe]` 下标与分数                  |




### 2.3 DFX 要求



#### 可靠性

- 与 CPU NotQ 对齐的正确性保证（单位正交）
- 非法参数 / 算子失败抛出明确 `FaissException`



#### 可测试性

- **门禁**：Python `test_ivfrabitq_accuracy.py`（22 用例；默认 `--device-list 0 1`：单卡用首元素 0，多卡 shard/replicate/cloner 用整表 0+1；卡被占用时改 CLI，如 `--device-list 2 4`）
- C++ Google Test：`TestNpuIVFRaBitQ.cpp`（需 `BUILD_TESTING=ON`；无设备 skip）
- 性能 / 召回：`test_ivfrabitq_performance.py`、`bench_ivfrabitq_qps.py`、`bench_ivfrabitq_sift1m.py`
- `FAISS_NPU_RABITQ_PROFILE=1` 打印热路径分段耗时（`train kmeans path=npu|cpu`；search `prep lut/coarse_*`、shard `kernel/topk`）



#### 兼容性

- API 位于 `faiss/npu/`，不影响主干其他索引
- 算子随 custom op 包部署，芯片：`ascend910b` / `ascend910_93` / `ascend910_95`



## 3. 方案设计



### 3.1 总体方案



#### 设计思路

1. **分层对齐 Faiss GPU / NPU 惯例**：接口层 `NpuIndexIVFRaBitQ` + 实现层 `IVFRaBitQ` + 算子层 + 资源层。
2. **数值语义对齐 CPU NotQ**：距离公式、LUT 展开、L1/L2 因子与 IndexSDK / CPU 一致；精度对照默认关正交。
3. **热路径下沉设备**：距离核（含可选 AIV heap）+ AICPU TopK；粗排默认设备 mm→（L2 合成或 IP）→`aclnnTopk`，仅回传 nprobe 下标与分数；Query LUT 默认 `aclnnMm`。
4. **轻量逻辑留 host**：小 list 1-bit 编码（`RaBitQuantizer`）、粗量化训练回退、Refine、部分过滤物化。
5. **失败即暴露**：算子不可用 / 未训练 / `d != 128` / 不支持的 `IDSelector` → `FAISS_THROW`。段内粗排 mm 失败仍可回退 CPU Flat，AIV heap / AICPU TopK 失败仍可回退 host heap。检索 **无** CPU NotQ 整段回退。



#### 技术架构

```text
┌──────────────────────────────────────────────────────────┐
│                   用户应用层                              │
│  Python / C++：NpuIndexIVFRaBitQ、Cloner、SearchParameters │
└──────────────────────────────────────────────────────────┘
                       ↓
┌──────────────────────────────────────────────────────────┐
│            API 层 (NpuIndexIVFRaBitQ)                     │
│  Config: deviceList / replicateData / ortho / refine      │
│  train / add / search / copyFrom / copyTo / remove / update│
│  BoundDeviceWorker + SearchScratch（多卡常驻线程 / 工作区）    │
└──────────────────────────────────────────────────────────┘
                       ↓
┌──────────────────────────────────────────────────────────┐
│         实现层 (IVFRaBitQ : IVFBase)                      │
│  codes / L1 / L2 分张量、质心 LUT、同步状态（d=128 无 pad）  │
└──────────────────────────────────────────────────────────┘
                       ↓
┌──────────────────────────────────────────────────────────┐
│  算子层：RaBitQOpApi + ACLNN                             │
│  faiss_rotate_fp32_l2 · faiss_dist_ivf_rabitq_fp32_l2    │
│  faiss_topk_ivf_rabitq_fp32 (AICPU)                      │
│  aclnnMm / Expand / Add / aclnnTopk（粗排 / 默认 LUT）   │
└──────────────────────────────────────────────────────────┘
                       ↓
┌──────────────────────────────────────────────────────────┐
│              ACL Runtime + Ascend NPU                     │
└──────────────────────────────────────────────────────────┘
```



#### 核心流程



##### 训练阶段

```text
输入 x (n × d)
  │
  ├─ 校验：d == 128；metric ∈ {L2, IP}
  ├─ 粗量化训练：
  │     useNpuTrain 且 nlist≥64 且 NPU 可用 → IVFPQ::trainKMeansOnNpu（失败回退 CPU）
  │     否则 CPU Clustering + IndexFlat
  ├─ buildOrthogonalMatrix_（identity 或随机正交）
  └─ updateQuantizer → 各 shard setIVFCentroids
```



##### 入库阶段

```text
输入 x / ids
  │
  ├─ applyRotation_（单位阵 memcpy / rotate 算子；identity 标志在 train 时缓存）
  ├─ 粗分配：设备 mm→（L2 合成或 IP）→aclnnTopk(k=1)，按 kRabitqAssignBatch=8192 分批
  │     失败 / useDeviceCoarse=false → CPU assign
  ├─ 按 list 分桶
  ├─ 编码：list≥2048 时 faiss_encode_rabitq_precompute；否则 host RaBitQuantizer（OpenMP）
  ├─ addSplitEncodedVectors 写入 host 倒排（分片路由 / 副本写全卡）
  └─ 可选 maintainHostVectors 保存原始向量
```

> **说明：** `useDeviceEncode=false` 强制 host 编码；小 list（默认 <2048）始终走 host。设备编码写出的 L1 再 `*= 0.5` 以对齐 CPU `dp_multiplier`（核公式为 `2 * ||r||^2 * sqrt(d) / ||r||_1`）。d 固定 128 时 `kernelDim == d`，`deviceL1Scale` 为 1。



##### 检索阶段

`search` / `search_preassigned` 均经 `searchHost_` → `ensureSearchOnNpu_` → `searchNpu_`（`searchHost_` 为历史命名，内部就是设备路径，**不整段回退 CPU NotQ**）。

```text
输入 query (n × d) / nprobe / k
  │
  ├─ ensureSearchOnNpu_：未训练 / d != 128 / 算子未加载 / 不支持的 IDSelector → FAISS_THROW
  │
  ├─ 【首卡 prep，只做一次】
  │     旋转（d=128，不 pad）
  │     Query LUT：useDeviceLut → aclnnMm（失败或关闭 → host sgemm）
  │     粗量化：
  │         useDeviceCoarse：Q@C^T
  │             L2 → Expand+Add → aclnnTopk(min, nprobe)
  │             IP → aclnnTopk(max, nprobe)
  │             D2H indices + TopK 分数 → DistJob.centroidL2
  │             （L2 为合成 L2；IP 为内积；search_preassigned 无 coarseDis 时 host 重算 L2）
  │         失败或 useDeviceCoarse=false → CPU Flat
  │     多卡时 LUT 从首卡 D2H，各 worker H2D
  │
  ├─ 【各卡 scanOneShard】BoundDeviceWorker 常驻线程 + searchScratchByDevice_
  │     分片：只扫 listId % ndev 本卡 list
  │     副本：q0 = n*si/nd … q1，query 行互不重叠
  │     DistJob 按 (queryId, listId) 稳定排序（保 query 分组）
  │     faiss_dist_ivf_rabitq_fp32_l2（+ filter_attrs）
  │         LUT tiling：queryLutResident；UB 不够则切 LUT tile
  │     TopK 三级：
  │         无过滤且 coarseK≤1024 且 maxListLength≤2048 → AIV heap（topk attr=coarseK）+ host 归并
  │         AIV 失败 → 切全量距离矩阵
  │         过滤 / 长 list → AICPU faiss_topk_ivf_rabitq_fp32（宽=coarseK）
  │         AICPU 失败 → 置 aicpuTopkFailed_，本进程后续 host heap
  │
  ├─ 分片 → mergeSearchResults_；副本 query 切分无需 merge
  └─ needRefine（仅 L2）→ host fvec_L2sqr 重排
```

```mermaid
flowchart TB
  prep[PrimaryDevice_rotate]
  lut[QueryLUT_aclnnMm_or_sgemm]
  coarse[DeviceCoarse_mm_L2orIP_aclnnTopk]
  workers[BoundDeviceWorker_per_shard]
  dist[faiss_dist_ivf_rabitq_fp32_l2]
  topk[AIV_heap_or_AICPU_or_host_heap]
  merge[shard_merge_or_query_split]
  refine[optional_CPU_L2_refine]
  prep --> lut
  prep --> coarse
  lut --> workers
  coarse --> workers
  workers --> dist
  dist --> topk
  topk --> merge
  merge --> refine
```





### 3.2 技术选型


| 选型        | 方案                                                                         | 理由                                       |
| --------- | -------------------------------------------------------------------------- | ---------------------------------------- |
| 编码位置      | list≥2048：`faiss_encode_rabitq_precompute`；否则 Host `RaBitQuantizer` | d 固定 128，与 CPU 比特布局对齐；避免中等 list 的逐核 launch |
| Query LUT | 默认 `aclnnMm`；失败回退 host sgemm                                               | 热路径下沉 Cube；数值失败可回退 NotQ 基线 sgemm         |
| 粗排 / 入库分配 | 设备 mm + L2 + `aclnnTopk`（检索 nprobe / 入库 k=1，入库批 8192）                      | 对齐 cuVS：避免全矩阵 D2H                        |
| 距离        | `faiss_dist_ivf_rabitq_fp32_l2`（含 AIV heap / LUT tile）                       | IndexSDK 迁移主核                            |
| TopK      | AIV 核内 heap（无过滤、短 list）+ AICPU + host heap 回退                              | 短 list 避免 AICPU 自旋等待                     |
| 多卡        | 单索引多 shard；`BoundDeviceWorker` 常驻；副本按 query 切分并行                           | 与 `NpuIndexIVFPQ` 一致；摊销 `aclrtSetDevice` |




### 3.3 功能与性能设计



#### 功能实现方案



##### NpuIndexIVFRaBitQ（接口层）

- 文件：`faiss/npu/NpuIndexIVFRaBitQ.h` / `.cpp`
- 职责：配置、分片路由、train/add/search 编排、Refine、过滤准备、Cloner 协作、环境开关与 profile
- 多卡：`BoundDeviceWorker` 每设备一条常驻线程；`searchScratchByDevice_` 复用 LUT / 粗排 / 距离工作区



##### IVFRaBitQ（实现层）

- 文件：`faiss/npu/impl/IVFRaBitQ.h` / `.cpp`
- 职责：设备倒排存储、质心 / LUT-B 同步、`deviceCentroidSqrSums()`（供粗排 L2）。`kernelDim()` / `deviceL1Scale()` 仍按 64 对齐公式实现；**d=128 时恒等、scale=1**
- `copyFrom` 只写 host 倒排；设备缓冲在首次 search 的 `syncDeviceSearchState` 上传



##### RaBitQOpApi

- 文件：`faiss/npu/utils/RaBitQOpApi.h` / `.cpp`
- `available()`：要求 `rotate_*` 与 `distance_*` 符号就绪；`topk_*` / `faiss_encode_rabitq_precompute` 可选



##### CRoaring（过滤解码）

- 路径：`thirdparty/CRoaring` **v5.1.0** git submodule；根目录 `CMakeLists.txt` `EXCLUDE_FROM_ALL` 静态 PIC，`faiss` PRIVATE 链接 `roaring`
- 用途：`IDSelectorRoaring` 在 Host 解码 id 列表 / frozen_view / portable_deserialize_safe，再物化 bitmap 交给距离核。**frozen_view 须 `roaring_bitmap_free`**
- 核内不跑 CRoaring

##### 自定义算子（`faiss/npu/ops/op_impl/`）

| 算子                                 | 接线状态                     | 用途                                                             |
| ---------------------------------- | ------------------------ | -------------------------------------------------------------- |
| `faiss_rotate_fp32_l2`            | **检索/旋转路径使用**            | 非单位正交旋转                                                        |
| `faiss_dist_ivf_rabitq_fp32_l2`      | **必需**                   | 列表扫描距离；`topk>0` 时 AIV 核内 heap；LUT 支持 `queryLutResident` / tile |
| `faiss_topk_ivf_rabitq_fp32`             | **可选**（AICPU）            | 过滤 / 长 list 设备 TopK                                            |
| `faiss_matmul_fp32`                   | 仓库存在 / **未用于热路径**        | LUT/粗排改用库存 `aclnnMm`                                           |
| `faiss_encode_rabitq_precompute`        | **入库大 list 使用**（host 回退） | 1-bit 编码 + L1/L2                                               |
| `faiss_dist_ivf_rabitq_fp32_l2_simt` | 仓库存在 / **未动态加载**         | —                                                              |




##### 与 CPU 对齐的关键点

- 单位正交下距离语义对齐 NotQ（LUT 展开注释见实现）
- 正交布局对齐 IndexSDK：`x @ P`
- CPU packed ↔ NPU 分张量互转
- Cloner 从 CPU 拷贝时强制 `useRandomOrthogonalMatrix=false`
- 设备编码 L1 `*= 0.5` 对齐 CPU `dp_multiplier`



##### 影响范围


| 路径                                 | 变更                |
| ---------------------------------- | ----------------- |
| `faiss/npu/NpuIndexIVFRaBitQ.*`    | 新增 / 维护           |
| `faiss/npu/impl/IVFRaBitQ.*`       | 新增 / 维护           |
| `faiss/npu/utils/RaBitQOpApi.*`    | 动态加载              |
| `faiss/npu/NpuCloner.cpp`          | IVFRaBitQ 单卡 / 多卡 |
| `faiss/npu/ops/op_impl/*rabitq*` 等 | 自定义算子             |
| `faiss/npu/test/*ivfrabitq*`       | 精度 / 性能 / GTest   |
| `thirdparty/CRoaring`              | Roaring 过滤解码        |
| `faiss/impl/IDSelector.*`          | CRoaring frozen/portable |




### 3.4 安全隐私与 DFX 设计



#### 安全隐私

- 不处理用户敏感业务语义；ACL 返回码经 `ACL_VERIFY` / 显式检查



#### 兼容性

- 仅扩展 `faiss/npu/`；依赖 CANN + custom opp + **CRoaring v5.1.0**（过滤）
- 单卡自动退化为 `deviceList={device}`



#### 可维护性

- API / 实现 / 算子分层；环境开关便于 A/B 与回归
- Profile 字段：prep `lut` / `coarse_mm|l2|topk|d2h`；shard `lut_h2d` / `kernel` / `topk` / `d2h` / `heap`；add `rotate/assign/encode`



#### 可测试性

- 产品回归以 Python accuracy 为准（默认 `--min-match-ratio 0.99`，`--device-list 0 1`）
- C++ 用例（需 `BUILD_TESTING`）：`ConstructTrainAddSearch`、`CopyFromCopyToRoundtrip`、`CopyFromDistanceRelativeError`、`SelectorParityVsCpu`、`RemoveIdsAndUpdate`（含 Roaring search）、`RefineAndCloner`、`SearchPreassigned`、`AcceptIpAndLargeK`、`RejectNon128Dim`、`MultiDeviceIfAvailable`、`DeviceEncodeIndependentTrain`、`NpuKmeansTrain`、`CpuKmeansTrainStillWorks`
- Python accuracy：independent train（含 device encode / npu kmeans / IP）、`reject_non128_dim`、copyFrom d128、copyTo、cloner、selector（roaring/range/bitmap）、remove/update、refine、preassigned、`k_le_320`（k=321 亦走设备路径）、`metric_ip_allowed`、list layout、ortho smoke、multi_device shard/replicate、multi cloner
- GTest `AcceptIpAndLargeK`：允许 IP 构造；`k=321` 不抛错



#### DFX 日志设计


| 机制                           | 内容              |
| ---------------------------- | --------------- |
| `FAISS_NPU_RABITQ_PROFILE=1` | stderr 打印分段毫秒耗时 |
| `verbose`（Index）             | 常规 Faiss 日志     |




#### 可靠性

- `d != 128`、空资源、未训练、`needRefine` 缺 host 向量等抛异常
- `needRefine` + IP：实现仍走 L2 精排，**语义未定义，调用方不要开**
- `search_preassigned` 不支持 `store_pairs`
- Roaring / 需物化的选择器在 `ntotal==0` 时不支持
- 设备粗排任一步失败 → 回退 CPU Flat，不静默给错结果
- 过滤器不支持 / 算子未加载 → 抛错（改用 CPU `IndexIVFRaBitQ`）
- AICPU TopK 失败后 `aicpuTopkFailed_` 粘滞，本进程后续检索走 host heap，避免反复失败



### 3.5 编程与调用设计



#### 3.5.1 编程模型基本设计



##### 开发环境


| 项   | 要求                                        |
| --- | ----------------------------------------- |
| 硬件  | Ascend 910B / 910_93 / 910_95             |
| 语言  | C++（AscendC / AICPU）+ Python              |
| 框架  | ACL Runtime + aclnn                       |
| 构建  | CMake `FAISS_ENABLE_NPU` + `ops_build.sh`；CRoaring submodule |
| 测试  | 门禁 Python；Google Test 需 `BUILD_TESTING`                   |




##### 开发约束

- 设置 `ASCEND_CUSTOM_OPP_PATH`；可选 `ASCEND_RT_VISIBLE_DEVICES` 绑定物理卡
- **`d == 128`**；1-bit only
- Python 填写 `deviceList` 须用 `faiss.Int32Vector` + `push_back`，**不可**用 Python `set`（如 `{0,1}`）直接赋值；填 **空闲逻辑 device**（accuracy / SIFT 默认均为 `0` / `0,1`）
- Query LUT：距离核优先常驻 UB（`queryLutResident`），放不下则切 LUT tile。d=128 下应可放下；历史曾对更大 `d` 做 pad / 体积告警，**现已锁死维度**



##### 环境变量（仅调试）


| 变量                         | 默认        | 作用    |
| -------------------------- | --------- | ----- |
| `FAISS_NPU_RABITQ_PROFILE` | 关（`=1` 开） | 热路径计时 |




#### 3.5.2 接口定义与设计



##### 配置

```cpp
struct NpuIndexIVFRaBitQConfig : public NpuIndexIVFConfig {
    std::vector<int32_t> deviceList;
    bool replicateData = false;
    bool useRandomOrthogonalMatrix = true;
    int matrixSeed = 12345;
    bool needRefine = false;
    float refineAlpha = 2.0f;
    bool maintainHostVectors = true;
    bool useNpuTrain = true;
    bool useDeviceCoarse = true;
    bool useDeviceEncode = true;
    bool useDeviceLut = true;   // aclnnMm; failure falls back to host sgemm
    bool useDeviceTopk = true;
};
```



##### 构造 / 训练 / 检索（Python）

```python
import faiss

res = faiss.StandardNpuResources()
cfg = faiss.NpuIndexIVFRaBitQConfig()
cfg.useRandomOrthogonalMatrix = False
cfg.maintainHostVectors = False
cfg.deviceList = faiss.Int32Vector()
# 逻辑 device：填空闲卡（与 accuracy 默认 0,1 一致）
for dev in (0, 1):
    cfg.deviceList.push_back(int(dev))
cfg.replicateData = False  # 分片

npu = faiss.NpuIndexIVFRaBitQ(res, d, nlist, faiss.METRIC_L2, cfg)
npu.nprobe = nprobe
npu.train(xt)
npu.add(xb)
D, I = npu.search(xq, k)
```



##### 多卡部署


| 模式     | 配置                                          | 行为                                                                                |
| ------ | ------------------------------------------- | --------------------------------------------------------------------------------- |
| 分片     | `replicateData=false`                       | `routeDevice_ = listId % ndev`；各卡 `BoundDeviceWorker` 并行扫描后 `mergeSearchResults_` |
| 副本     | `replicateData=true`                        | 入库写全卡；检索按 `q0=n*si/nd … q1` 切 query 并行，无需 merge                                   |
| Cloner | `index_cpu_to_npus_list(..., co.shard=...)` | `replicateData = !shard`                                                          |




##### 用户文档

接口细节见 `[docs/zh/api/ivfrabitq.md](../../zh/api/ivfrabitq.md)`。

## 4. 缺点和风险



### 4.1 潜在风险



#### 精度风险

- 默认开启随机正交时，与未旋转的 CPU 索引 **不可** 逐 ID 对比
- 设备 LUT（Cube）存在数值差异风险；默认开启，**失败回退 host sgemm**，精度对照仍以单位正交 + 必要时关 `useDeviceLut` 为准
- `kernelDim` pad / `deviceL1Scale`：实现层公式仍在，**产品 d=128 时不生效**
- `needRefine` 对 IP 仍调用 `fvec_L2sqr`，不要在 IP 索引上开 Refine



#### 性能风险

- 小 shape 下设备粗排 L2 路径可能失败并回退 Flat（profile 中 `coarse_l2=0`）
- 首包 warmup 显著（含距离核 tiling / workspace）；应用侧应预热
- 长倒排 / 过滤走 AICPU TopK（`WAITING_FLAG_READY` 会吃掉距离核真实算时）
- AICPU 一旦失败即粘滞为 host heap，后续检索吞吐下降直至进程重启
- LUT tiling 在 d=128 下应可放下；算子未加载仍会抛错



#### 兼容性风险

- C++ 断言已与实现一致（允许 IP、`k>320`）
- 未接线算子（SIMT / `faiss_matmul_fp32`）增加 ops 包体积与维护面



### 4.2 负面影响

- 对 faiss 主干无侵入；增加 NPU 目录、custom opp，以及 CRoaring submodule（过滤）



### 4.3 实现成本

- 需维护 IndexSDK 迁移算子与 faiss-npu 编排层双端演进
- Profile / 环境开关增加测试矩阵



### 4.4 应对措施

- 精度验收固定 `useRandomOrthogonalMatrix=false`；日常门禁 Python `--min-match-ratio 0.99`
- 粗排 / LUT / AIV heap / AICPU 失败显式 fallback；PROFILE 定位瓶颈
- 加速比只引用同脚本同线程 CPU 基线；GTest 需 `BUILD_TESTING`
- 文档标明未接线算子、d=128、IP+Refine 未定义、CRoaring NOTICE



## 5. 现有技术



### faiss 开源实现

- CPU：`faiss/IndexIVFRaBitQ.h`、`RaBitQuantizer`
- GPU / cuVS：IVF-RaBitQ 设备粗排（mm → L2 → device `select_k`）可供粗排设计参考



### 可复用的 faiss-npu 组件

- `IVFBase`：倒排与质心设备存储
- `NpuCloner` / `StandardNpuResources` / `DeviceScope`
- 库存 ACLNN：`aclnnMm`、`aclnnTopk`、Expand、Add



### 借鉴与差异


| 来源              | 借鉴                        | 差异                                                                                |
| --------------- | ------------------------- | --------------------------------------------------------------------------------- |
| CPU NotQ        | 距离语义、精度基线                 | NPU 核 + 设备粗排 / 默认设备 LUT                                                           |
| IndexSDK 26.2.0 | 距离 / TopK / rotate / 编码算子 | 小 list 编码回退 host；距离核增加 AIV heap 与 LUT tile；产品 d 锁 128 |
| cuVS            | 设备侧 L2 + topk，少 D2H       | 粗排 D2H nprobe 下标与分数写入 `DistJob.centroidL2`（L2 为合成距离，IP 为内积）；无 coarseDis 时 host 重算 |




## 6. 测试结果



### 6.1 精度测试



#### 测试环境与参数

- 硬件：Ascend 910B（可见多卡）。**逻辑 device**：accuracy 默认 `--device-list 0 1`（单卡首元素 0，多卡整表 0+1）；SIFT 默认 `--devices-one 0 --devices-two 0,1`。卡被占用时改 CLI（如 `--device-list 2 4` / `--devices-one 2 --devices-two 2,4`）
- 脚本：`python faiss/npu/test/scripts/test_ivfrabitq_accuracy.py`（默认 `--min-match-ratio 0.99`）
- 条件：`useRandomOrthogonalMatrix=false`（精度用例）



#### 结果

某次全量跑通：**22 / 22 passed**。代表项：


| 用例                                               | 结果摘要                            |
| ------------------------------------------------ | ------------------------------- |
| independent_train_add_search                     | id_match=1.0，max_rel≈4.5e-4     |
| independent_train_device_encode / npu_kmeans     | 与 CPU 同约束下可跑通独立训练               |
| copyFrom_d128_k10 / k100                         | id_match=1.0                    |
| copyTo / index_cpu_to_npu                        | ntotal 与布局一致；id_match=1.0       |
| selector_roaring / range / bitmap                | id 列表与 frozen CRoaring 均物化 bitmap；Range / Bitmap 走 NPU |
| reject_non128_dim                                | d=32 构造抛错                       |
| remove_ids_and_update / needRefine / preassigned | 通过                              |
| multi_device_shard / replicate / multi cloner    | id_match=1.0                    |
| independent_train_ip / metric_ip_allowed         | IP 设备粗排 ID match                |
| k_le_320                                         | k=320 与 k=321 均不抛错（宽=`k`）       |


> 注：若历史 JSON 仍出现 `metric_l2_only` / `k=321 rejected` / `copyFrom_d32`，为旧脚本产物，以当前 `test_ivfrabitq_accuracy.py` 为准。



### 6.2 性能测试



#### 测试环境与参数

- 脚本：`test_ivfrabitq_performance.py --scale all`（CPU vs NPU）；`bench_ivfrabitq_qps.py`（NPU-only 大库 QPS）；`bench_ivfrabitq_sift1m.py`（SIFT1M 召回）
- 加速比只与 **同一次运行、同 OpenBLAS/OMP 线程** 的 CPU 对照。合成表与 SIFT 表不可横比
- 单卡默认；`FAISS_NPU_RABITQ_PROFILE=1` 采集分段
- warmup / repeat：脚本默认（如 performance warmup=2，repeat=5；QPS 脚本 warmup=3，repeat=5）



#### 结果（代表配置，稳态 search）


| 配置                                      | CPU search (ms) / QPS | NPU search (ms) / QPS | 加速比   | ID match |
| --------------------------------------- | --------------------- | --------------------- | ----- | -------- |
| d=128, nb=200k, nq=256, nprobe=16, k=10 | 25.4 / 10090          | 6.54 / 39120          | 3.88× | 1.0      |
| d=128, nb=1M, nq=512, nprobe=32, k=10   | 110.4 / 4637          | 27.2 / 18803          | 4.05× | 1.0      |
| d=128, nb=2M, nq=512, nprobe=32, k=10   | 128.9 / 3971          | 29.2 / 17515          | 4.41× | 1.0      |


相对 CPU 的加速比随 CPU 线程/负载波动较大。上表为合成随机向量、脚本默认线程下的约 4×。千万级（d=128, nb=10M, nlist=1024, nq=128, nprobe=128, k=30）单卡稳态 search 约 **45 ms / 2816 QPS**，PROFILE 中 AICPU `topk` 占主导。

`copyFrom` 只写 host 倒排；设备缓冲在首次 search 的 `syncDeviceSearchState` 上传。

#### SIFT1M 召回（CPU / NPU 实测，GPU 公开引用）

- 数据：ANN_SIFT1M（ann-benchmarks `sift-128-euclidean`），`nlist=1024`，`k=10`，nq=10k，单位正交 1-bit NotQ
- NPU：单卡 device=0；双卡 shard / replicate devices=0,1（与 accuracy 默认对齐；实测表曾用 2 / 2,4）。CPU 与 NPU 共用同一套 CPU 训好的 IVF 质心
- 口径：**1-R@1 / 1-R@10** = 真近邻是否落在 top-1 / top-10（Faiss GPU SIFT 脚本常用）；**Recall@10** = `|pred[:10] ∩ gt[:10]| / 10`（cuVS / IVF-RaBitQ 论文 Recall@K）
- GPU 本机未跑（未开 `FAISS_ENABLE_GPU`）

实测（warmup=2，repeat=5）：


| nprobe | 路径 | 1-R@1 | 1-R@10 | Recall@10 | vs CPU QPS | id_match |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | CPU NotQ | 0.280 | 0.680 | 0.354 | 1×（597 QPS） | — |
| 16 | NPU 1-card | 0.279 | 0.680 | 0.354 | 115× | 0.999 |
| 16 | NPU 2-shard | 0.280 | 0.680 | 0.354 | 139× | 0.999 |
| 16 | NPU 2-repl | 0.279 | 0.680 | 0.354 | 175× | 0.999 |
| 32 | CPU / NPU-1 / 2-shard / 2-repl | 0.279 | 0.683 | 0.352 | 1× / 171× / 207× / 232× | ≥0.999 |
| 64 | CPU / NPU-1 / 2-shard / 2-repl | 0.278 | 0.679 | 0.349 | 1× / 180× / 270× / 302× | ≥0.999 |

NPU 与 CPU 召回对齐（id_match ≥ 0.999）。提高 nprobe 几乎不拉高 1-bit 召回，瓶颈在量化而非 IVF 探测宽度。SIFT 的 115–302× 是 `OPENBLAS_NUM_THREADS=8` 下相对较慢的 CPU NotQ，**不是**产品加速 SLA，也不可与 §6.2 合成表 4× 横比。

公开 GPU 对照（算法 / 比特 / 平台不同，不能直接当加速比）：


| 来源 | 索引 | 口径 | 数字 | 说明 |
| --- | --- | --- | --- | --- |
| Shi et al., IVF-RaBitQ GPU，[arXiv:2602.23999](https://arxiv.org/abs/2602.23999)（cuVS） | IVF-RaBitQ，SIFT-1M 在 Figure 3 | Recall@10 | **1-bit 面向低召回（文中约 &lt; 0.6）**；约 **5 bit/维 Recall&gt;0.95**；同比特下 GPU 与 CPU RaBitQLib 召回一致 | 无逐 nprobe 点表；本实现固定 1-bit，实测 Recall@10≈0.35 落在 1-bit 低召回区间 |
| Faiss `benchs/README.md` GPU SIFT1M | `IVF4096,PQ64`，Titan X | 1-recall @1 / @10 | nprobe=16：**0.75 / 0.89**；nprobe=32：**0.80 / 0.95**；nprobe=64：**0.81 / 0.98** | **PQ64 不是 1-bit RaBitQ**，仅作 SIFT1M 标尺 |

结论：在 1-bit IVFRaBitQ 设定下，NPU 召回与 CPU NotQ 一致；公开 GPU IVF-RaBitQ 要到更高比特才到 Recall@10≈0.95，与本 NPU 1-bit 产品约束不是同一工作点。

### 6.3 结论

- **精度**：单位正交下与 CPU NotQ 对齐（accuracy **22/22**，门禁 match≥0.99；SIFT1M 1-bit **1-R@10≈0.68、Recall@10≈0.35**，NPU/CPU id_match≥0.999）
- **检索**：短 list 可走 AIV 核内 heap；长 list / 过滤走 AICPU TopK。千万级 d=128 单卡约 **45 ms / 2816 QPS**。加速比随 CPU 基线变
- **粗排**：设备 top-nprobe + 有限 D2H（下标与分数），稳态 `coarse_`* 仍为亚毫秒
- **多卡**：分片 merge；副本按 query 切分并行
- 残留风险见第 4 章（warmup、AICPU 粘滞、未接线 SIMT、IP+Refine 未定义）



## 附录



### 参考资料

- CPU：`faiss/IndexIVFRaBitQ.h`、RaBitQuantizer
- NPU API：`faiss/npu/NpuIndexIVFRaBitQ.h/.cpp`
- 实现层：`faiss/npu/impl/IVFRaBitQ.h/.cpp`、`IVFBase`
- 算子加载：`faiss/npu/utils/RaBitQOpApi.h/.cpp`
- 算子实现：`faiss/npu/ops/op_impl/faiss_dist_ivf_rabitq_fp32_l2/`、`faiss_topk_ivf_rabitq_fp32/`、`faiss_rotate_fp32_l2/` 等
- Cloner：`faiss/npu/NpuCloner.cpp`
- 用户 API 文档：`faiss/npu/docs/zh/api/ivfrabitq.md`
- 测试：`faiss/npu/test/TestNpuIVFRaBitQ.cpp`（需 `BUILD_TESTING`）、`test/scripts/test_ivfrabitq_accuracy.py`（门禁）、`test_ivfrabitq_performance.py`、`bench_ivfrabitq_qps.py`、`bench_ivfrabitq_sift1m.py`
- CRoaring：`thirdparty/CRoaring` v5.1.0；NOTICE：`faiss/npu/docs/Third_Party_Open_Source_Software_Notice`
- 同目录 RFC：`IVFPQ 算法 NPU 支持技术方案设计.md`、`OPQ 算法 NPU 支持技术方案设计.md`



### 术语表


| 术语                | 含义                                                        |
| ----------------- | --------------------------------------------------------- |
| IVFRaBitQ         | 倒排 + RaBitQ 1-bit 量化索引                                    |
| NotQ              | CPU 侧非对称距离扫描路径（精度基线）                                      |
| nlist / nprobe    | 倒排列表数 / 探测列表数                                             |
| kernelDim         | 实现层 `ceil(d/64)*64`；**产品 d=128 时等于 128**                |
| deviceL1Scale     | pad 后 L1 缩放；d=128 时为 1（与设备编码 L1×0.5 无关）               |
| useDeviceCoarse   | Config：设备粗排，失败回退 CPU Flat                                 |
| useDeviceLut      | Config：设备 Query LUT（`aclnnMm`），失败回退 host sgemm            |
| queryLutResident  | 距离核 tiling：整表 LUT 是否常驻 UB；否则切 tile                        |
| AIV heap          | 距离核 `topk>0` 时核内维护 list heap，再 host 归并                    |
| BoundDeviceWorker | 每逻辑设备一条常驻检索线程，摊销 `aclrtSetDevice`                         |
| AICPU TopK        | `faiss_topk_ivf_rabitq_fp32`，输出宽等于 `k`/`coarseK`；失败粘滞 host heap |
| Refine            | 粗排后 host `fvec_L2sqr` 重排；仅 L2 有定义                        |
| replicateData     | 多卡全量副本模式；检索按 query 切分并行                                   |
| deviceList        | 共同持有索引的逻辑设备列表                                             |
| filter_attrs      | 距离核 ID 过滤属性                                               |
| copyFrom / copyTo | CPU ↔ NPU 索引互转                                            |
