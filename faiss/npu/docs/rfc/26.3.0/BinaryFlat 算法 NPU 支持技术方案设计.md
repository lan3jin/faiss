# BinaryFlat 算法 NPU 支持技术方案设计

**状态 (Status):** Implemented <br>
**作者 (Authors):** 马千里 <br>
**创建日期 (Created):** 2026-11-09 <br>
**更新日期 (Updated):** 2026-11-23 <br>
**相关 Issue:** [[Feature]: BinaryFlat 算法适配](https://gitcode.com/Ascend/faiss/issues/54) <br>

## 1. 概述

本提案为 faiss-npu 提供**二值暴力检索（BinaryFlat / `IndexBinaryFlat`）在 Ascend 910 系列上的加速能力**。在保留 Faiss `IndexBinary` 接口语义的前提下，把汉明距离计算与 TopK 选择卸载到 NPU，提供 C++、Python 与索引克隆接口。

**动机**：

- Faiss NPU 侧缺少二值索引类型，用户无法在 NPU 上使用 `IndexBinaryFlat`；
- 二值底库规模大（单页 4,194,304 条），需要分页执行与跨页归并；
- TopK 在 CPU/AICPU 上执行时，大底库场景成为端到端瓶颈。

**能力边界**：

- 单张 Ascend 910 系列标卡；`d ∈ {256, 512, 1024}`（按位计，存储为 `d/8` 字节打包 `uint8`）；
- 单次查询 `nq` 无上限：距离算子单次调用上限 256 条查询（`MAX_QUERY_NUM`），超出时 Host 侧按 256 条自动切片并拼接结果；`k ∈ [1, 100000]`；
- 设备 TopK 加速路径要求 `k ≤ 256` 且 `k ≤ ntotal`，float 模式还要求查询转 FP16 后各分量绝对值 ≤ `32752/d`；不满足或内核库缺失时自动回退 AICPU TopK（距离值一致；存在相同距离的平局时，选中的 ID 及顺序可能不同）；
- 底库超过 4,194,304 条/页时自动分页并归并，对外仍表现为单个索引；
- 不支持 `add_with_ids`、过滤检索、多卡分片/副本；索引不实现序列化，跨进程迁移走 Cloner。

## 2. 整体架构

### 2.1 分层架构

| 层次 | 实现 | 职责 |
| --- | --- | --- |
| 接口层 | `NpuIndexBinaryFlat` | 构造、add、search/searchFloat、reconstruct、reset、copyFrom/copyTo |
| Python 绑定层 | `npu_wrappers.py`、`__init__.py` | 按查询 dtype 自动分派 uint8 / float 路径 |
| 实现层 | `BinaryFlatIndex` | 底库 z-region 分块存储、nq 按 256 切片、单页/多页查询、算子编排、距离换算、结果回传 |
| TopK 封装层 | `BinaryFlatTopK` | `IsAvailable`、`ScratchSize`、`Select`；运行时经 opapi 库句柄解析内核符号 |
| 算子层 | 距离算子 ×2 + TopK 内核库 ×1 | 汉明距离、float 相似度、两级 TopK、跨页归并 |
| 资源层 | `NpuResources`、ACL/ACLNN | 设备上下文、流、张量、workspace |

### 2.2 新增索引与功能

新增 `NpuIndexBinaryFlat`（继承 `IndexBinary`，`is_trained` 恒为 `true`，无需训练）：

| 功能 | 说明 |
| --- | --- |
| 构造 | 空构造或从 CPU `IndexBinaryFlat` 拷贝构造；构造与 `copyFrom` 均强制校验维度 ∈ {256, 512, 1024} |
| 查询约束 | `nq` 无上限（内部按 256 条切片调用距离算子）；`1 ≤ k ≤ 100000`，且 `k` 在零查询短路前校验（`n == 0` 时非法 `k` 同样抛异常） |
| 入库 | `add(n, x)` 接收 `(n, d/8)` 打包 `uint8`，追加语义 |
| 汉明检索 | `search(n, xq_uint8, k, D_int32, I_int64)`，距离越小越近，`distance = popcount(query XOR base[label])` 自洽 |
| float 检索 | `searchFloat(n, xq_fp32, k, D_fp32, I_int64)`，输出 ±1 展开后内积相似度，越大越近；Python 侧按 dtype 自动分派 |
| 分页检索 | 底库 > 4,194,304 条时逐页计算并 `merge` 归并，`pageOffset` 修正全局 ID |
| 重建/重置 | `reconstruct(key)` 取回单条；`reset()` 清空底库并释放设备缓冲 |
| 索引转换 | `copyFrom`/`copyTo`、`index_binary_cpu_to_npu` / `index_binary_npu_to_cpu` |
| 边界约定 | `k > ntotal` 时未填充位置 label 为 `-1`、距离为哨兵值；空索引检索返回哨兵值（label `-1`，Hamming 距离 `INT32_MAX`，float 相似度 `-FLT_MAX`）；`n ≤ 0` 为 no-op；`params` 为空或 `sel == nullptr` 时接受，仅 `sel` 过滤未实现并抛异常 |

### 2.3 新增算子：两类形态

本方案新增 3 个算子，**分属两类完全不同的形态**（区别详见 3.1）：

| 算子 | 形态 | 作用 |
| --- | --- | --- |
| `faiss_dist_flat_hamming` | 标准 aclnn 自定义算子（op_host def/tiling + op_kernel） | packed 位展开 ±1 做 INT4 matmul，输出原始点积 + 每 128 条一个 burst 的极值/位置 |
| `faiss_dist_binary_float` | 标准 aclnn 自定义算子 | 二值底库 ±1 展开后与 FP16 查询做 matmul，输出相似度 + burst 极值/位置 |
| `faiss_topk_binary_flat` | **4 个 AscendC kernel 组成的内核库，静态并入 opapi so 交付**（非 aclnn 算子） | prepare / gather / labels / merge 两级剪枝 TopK 流水线 |

### 2.4 内核库的交付形态

`faiss_topk_binary_flat` 的 4 个 AscendC kernel + `aclrtlaunch_*` wrapper 由 `ascendc_library` 编译为静态库 `libfaiss_topk_binary_flat_kernels.a`，再经 `-Wl,--whole-archive` 链接进 `libfaiss_npu_opapi.so`——**交付物只有一个算子 so**，安装到 `opp/vendors/faiss_npu_math/op_api/lib/`；上层运行时 `dlopen` opapi 库 + `dlsym` 取函数指针调用。

**为什么并入 opapi so，而不是其他载体**：

| 方案 | 问题 |
| --- | --- |
| ❌ 独立 `libfaiss_topk_binary_flat_kernels.so` | 交付两个 so，部署目录、版本对齐成本翻倍 |
| ❌ 以框架算子形式进 `.run` 包 | ops 框架链路面向**注册式算子**：要求 `op_host` def 声明固定输入/输出原型 + tiling，运行时经 aclnn 接口由 CANN 统一调度。本方案的 4 个 kernel 是 Host 编排的**流水线片段**：中间需两次穿插 Host 侧 `aclnnTopk`，入参是运行时推导的标量（width/selected/candidateWidth）与共享 scratch 切片，无固定原型可注册，也不适合单算子调度 |
| ❌ 合并到 `libfaiss.so` 主库 | AscendC 编译链（bisheng + ascendc_library）与 faiss 主项目 CMake 链不兼容，会让主项目构建依赖 CANN AscendC 工具链 |
| ✅ 静态归档 whole-archive 并入 opapi so（本方案） | 单一 so 交付；kernels 目标 `EXCLUDE_FROM_ALL` + 按文件路径链接，opapi 不依赖 ascendc ExternalProject target，避免其在 preinstall 阶段重入；`libfaiss.so` 仍无对 opapi 的 DT_NEEDED，缺失时回退 AICPU TopK |

**关键设计**：`BinaryFlatTopK.cpp` **不 #include** AscendC 生成的 `aclrtlaunch_*.h`，而是运行时 `dlopen` opapi 库 + `dlsym` 拿 4 个函数指针间接调用——因此 `libfaiss.so` 编译成功不依赖 opapi 库存在（无 DT_NEEDED）。opapi 库自身的 DT_NEEDED（`libacl_rt.so` 等）覆盖 `aclrtlaunch_*` wrapper 的符号需求，dlopen 时在库组内即可完成解析。

### 2.5 修改的现有文件

| 文件 | 修改内容 |
| --- | --- |
| `utils/DeviceUtils.h/.cpp` | 新增 `getTopkBinaryFlatKernelsLibHandler()`：定位并缓存 opapi 库句柄（kernels 已并入其中） |
| `impl/BinaryFlatIndex.cpp` | `query()` / `queryFloat()` 以 `kMaxQuerySlice = 256` 切分 `nq`，逐片调用 `queryImpl()` / `queryFloatImpl()` 并拼接结果；两个 `*Impl` 内增加 device TopK 分支：`IsAvailable() && SoC 名以 Ascend910 开头 && nq≤256 && 0<k≤256 && pageSize≤MAX_PAGE && k≤ntotal`（float 模式附加 `boundedScores`）时调 `BinaryFlatTopK::Select()`，否则走原 AICPU TopK |
| `NpuCloner.h/.cpp` | 注册 `index_binary_cpu_to_npu` / `index_binary_npu_to_cpu` |
| `python/npu_wrappers.py`、`python/__init__.py`、`swigfaiss.swig` | Python 绑定与索引注册 |
| `utils/FlatOpApi.h/.cpp` | 新增距离算子 aclnn 接口声明与封装 |
| `ops/ops_build.sh`、`ops/cmake/package.cmake`、`ops/op_impl/CMakeLists.txt` | kernels 静态库先于 opapi 构建，由 `package.cmake` 以 whole-archive 并入 `libfaiss_npu_opapi.so` |
| `test/CMakeLists.txt` | 新增 `TestNpuBinaryFlat.cpp` UT target |

### 2.6 检索核心流程

```mermaid
flowchart TD
    A[uint8 / float32 查询] --> B[NpuIndexBinaryFlat.search / searchFloat<br/>nq 按 256 切片]
    B --> C[BinaryFlatIndex 按页拆分]
    C --> D[上传查询与页参数<br/>底库常驻设备]
    D --> Q[faiss_dist_flat_hamming / faiss_dist_binary_float<br/>写 dist + maxDist + flag]
    Q --> E{SoC / k / 分数上界满足加速条件}
    E -->|是| F[faiss_topk_binary_flat: prepare]
    E -->|否| O[AICPU TopK<br/>消费同一份 dist / maxDist / flag]
    F --> H[Host aclnnTopk: summaries]
    H --> I[gather: 取出 selected 个 burst]
    I --> J[Host aclnnTopk: candidates]
    J --> K[labels: rank → 全局 ID + pageOffset]
    K --> L{是否多页}
    L -->|是| M[merge: 与已有 top-k 归并]
    L -->|否| N[装填最终结果]
    M --> N
    O --> N
    N --> P[Host 换算汉明距离 / 相似度并回传]
```

## 3. 关键设计

### 3.1 BinaryTopK 与其他算子的区别

三个算子虽然都叫“算子”，但**构建体系、调用方式、回退能力完全不同**：

| 维度 | `faiss_dist_flat_hamming` / `faiss_dist_binary_float` | `faiss_topk_binary_flat` |
| --- | --- | --- |
| 本质 | 单个 aclnn 自定义算子 | 4 个 AscendC kernel 组成的**流水线**，Host 侧还编排两次 `aclnnTopk` |
| 构建方式 | ops 框架 `add_all_modules_sources(ACLNNTYPE aclnn)`：框架 opc 流程编译 op_kernel 的 AscendC 源码 + auto-gen aclnn 接口 + op_host 注册 | CANN `ascendc_library` 编译为静态库 kernels.a（不走框架注册链路） |
| 打包 | 进 `.run` 算子包，装到 `opp/vendors/faiss_npu_math` | kernels.a 以 whole-archive 并入 `libfaiss_npu_opapi.so` 后随包交付，`op_api/lib/` 下只有一个算子 so |
| 调用方式 | 两阶段 aclnn 接口（`aclnnXxxGetWorkspaceSize` + `aclnnXxx`） | Host 侧 `dlopen` opapi 库 + `dlsym` 拿 `aclrtlaunch_*` 函数指针直接下发 kernel |
| 灵活回退 | 必须安装算子包才能用 | opapi 库缺失/shape 不满足时静默回退 AICPU TopK，不阻断查询 |
| 复杂度来源 | 单纯距离计算，kernel 一次完成 | 跨 device/host 协同编排：`Select()` 依次启动 prepare → host TopK → gather → host TopK → labels（→ merge），Scratch 布局必须与 kernel 严格同步 |

**为什么 TopK 不做成 aclnn 算子**：TopK 需要在流水线中间穿插 Host 侧 `aclnnTopk`（两级剪枝的第一、二级），不是单 kernel 一次调用能完成的形态；做成独立内核库 + Host 编排可以复用 CANN 现成的 aclnnTopk，只把 prepare/gather/labels/merge 四个数据搬运与还原步骤下放设备。

### 3.2 两级剪枝 TopK

TopK 是 BinaryFlat 的核心性能瓶颈，大底库全量排序不可接受。距离算子按 block 输出 `dist[blockNum, nq, blockSize]`（FP16 原始分数），并输出 `maxDist[blockNum, nq, burstSize]`（`burstSize = ceil(blockSize / 128) * 2`；每 128 条底库为一个 burst，输出极值及其位置，value/position 交替排列），据此做**burst 极值两级剪枝**：

```
第1级 TopK（Host aclnnTopk）
  对 maxDist 做 TopK，选出 selected = min(k, burst数) 个
  极值最大的 burst → groupScores + groups（burst 索引）
        │
        ▼
gather kernel
  按 groups 索引把 selected 个 burst（每个 128 条）的原始
  dist 搬入 candidates；越界/不足填 -65504
        │
        ▼
第2级 TopK（Host aclnnTopk）
  对 candidates 做精确 TopK，得到最终 k 个分数 → ranks
        │
        ▼
labels kernel
  ranks 还原为 burstIndex*128 + offset + pageOffset，
  无效名次输出 -1
        │
        ▼
merge kernel（仅多页时）
  当前页 top-k 与已有 best top-k 按分数降序归并
```

**正确性保证**：每个 burst 的 maxDist 是该 burst 内所有距离的上界。被丢弃 burst 的 maxDist ≤ 已选 burst 的最小 maxDist，其内部不可能有更优的距离值；第 2 级在候选内做精确 TopK，结果等价于对全量 pageSize 做 TopK。

**性能收益**：TopK 处理规模从单页 `pageSize`（4,194,304）降到 `selected × 128`（上界 `k × 128`，k ≤ 256 时 ≤ 32,768），k=256 时约 **128× 缩减**。

`BinaryFlatTopK.h` 中 `Width`/`Selected`/`CandidateWidth`/`ScratchSize` 为 inline 工具函数：`ScratchSize` 汇总 7 个 512 对齐切片 + 16 MB aclnnTopk workspace，**布局必须与 kernel 侧严格一致**。

### 3.3 距离计算与存储布局

- **汉明模式**：算子内将 packed 位展开为 ±1 做 **INT4 matmul** 输出原始点积，Host 按 `(dim - dot) / 2` 还原汉明距离（`int32`）；
- **float 模式**：二值底库 ±1 展开后与 FP16 查询做 **FP16 matmul**，直接输出相似度（`float32` 回传）；设备 TopK 还要求查询转 FP16 后各分量绝对值 ≤ `32752/d`（保证 -65504 padding 不会胜出），超出时本次查询回退 AICPU TopK；两种模式可混用，不改变底库；
- **存储**：`add` 时按 32 条一组重排为 4D z-region 布局 `[blocksize/32][codesize/32][32][32]` 上传，匹配算子 tiling 粒度；
- **分页**：Host 按 4,194,304 条/页拆分，页内一次性计算，跨页 `merge` 归并（基于 FP16 位的全序映射比较，兼容 -65504 哨兵值），多页复用同一组 scratch。

## 4. 编程与调用

### 4.1 编译与部署

**标准构建**：ops 子项目一条命令完成算子与 `.run` 包的构建。kernels 静态库虽以 `EXCLUDE_FROM_ALL` 独立编译（不进默认 `all` 目标），但 `ops_build.sh` 会先显式构建它，再由 `cmake/package.cmake` 以 whole-archive 链接进 `libfaiss_npu_opapi.so`：

```bash
cd faiss/npu/ops && bash ops_build.sh    # 算子（kernels 并入 opapi）+ .run 包一起产出
```

**部署**：安装 `.run` 包即可，`opp/vendors/faiss_npu_math/op_api/lib/` 下只有 `libfaiss_npu_opapi.so`（kernels 已并入），无需手动拷贝；faiss 主库按常规构建安装。运行前设置 `ASCEND_CUSTOM_OPP_PATH` 指向 `opp/vendors/faiss_npu_math`。

**解耦验证**（可选）——opapi 库与 faiss 主项目互无编译依赖，可分别独立构建、任意顺序，缺失任一方不影响另一方编译：

```bash
# 验证合并产物：4 个 aclrtlaunch_* 符号与 .ascend.kernel 设备二进制段
nm -D <opapi安装路径>/libfaiss_npu_opapi.so | grep aclrtlaunch
readelf -S <opapi安装路径>/libfaiss_npu_opapi.so | grep ascend.kernel

# faiss 主项目构建不需要 opapi 库存在（无 DT_NEEDED）
cd faiss && cmake -S . -B build -DFAISS_ENABLE_NPU=ON \
    -DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_ROCM=OFF && \
    cmake --build build --target faiss swigfaiss
readelf -d build/faiss/libfaiss.so | grep NEEDED    # 期望不含 opapi 库
```

### 4.2 Python 用法

```python
import faiss

resources = faiss.StandardNpuResources()
config = faiss.NpuIndexBinaryFlatConfig()
config.device = 0
index = faiss.NpuIndexBinaryFlat(resources, 512, config)
index.add(xb)                                # (N, d/8) uint8

dist, ids = index.search(xq, 10)             # uint8 查询 → int32 汉明距离
fdist, fids = index.search(xq_float, 10)     # float32 查询 → float32 相似度
```

参数与约束明细见 [BinaryFlat API](../../zh/api/binaryflat.md)。

## 5. 测试方案

| 测试 | 入口 | 覆盖内容 |
| --- | --- | --- |
| 索引 UT | `test/TestNpuBinaryFlat.cpp` | 参数校验、零长度/负长度调用与 reset、CPU 构造/copy、add/reset/reconstruct、`d=256/512/1024`、`k=1/256/300/ntotal` 边界、`nq>256` 切片（Hamming 与 searchFloat）、`k > ntotal` 填 -1、汉明 CPU 逐名次对比、float 参考对比、float 无界分数的 AICPU 回退、双模式混用、接口异常校验（零查询仍校验 `k`、`k` 溢出、空 `params` 接受 / 非空 `sel` 抛异常） |
| 精度脚本 | `test/scripts/test_binary_flat_accuracy.py` | 汉明距离逐名次相等且 label 自洽；float 模式 ULP 容差 + 集合匹配率 ≥85% |
| 性能脚本 | `test/scripts/test_binary_flat_performance.py` | `d=256`、`N=1,000,000`、`Q ∈ {1,2,4,8,16,32,64,128}`、`k=10`；输出 add 耗时、搜索时延与 QPS 基线 |

精度判据以“距离逐名次相等 + label 自洽”为主，避免 tie 导致的 ID 顺序误判；性能脚本的 `nq` 网格均落在设备 TopK 快路径内，AICPU 回退路径需另行以 `k > 256` 或 `nq > 256` 构造对比。实测数据需在设备环境执行后回填。

## 6. 风险与应对

| 风险 | 应对 |
| --- | --- |
| 并列距离（tie）导致 ID 顺序差异 | 判据按距离相等 + label 自洽，不做 ID 严格排序比较 |
| FP16 精度（float 模式） | 按 ULP 容差评估 |
| 内核库缺失时静默回退 | 部署检查中暴露 opapi 库存在性并明确提示（kernels 已并入其中） |
| 尾页不足整 burst | kernel 尾部 `WholeReduceMax` 处理，测试覆盖 `total=64` 用例 |
| Scratch 布局与 kernel 不同步 | `ScratchSize` 头文件 inline 实现保持单一事实来源 |

## 附录

### 参考资料

- [BinaryFlat API（中文）](../../zh/api/binaryflat.md) / [English API](../../en/api/binaryflat.md)
- [faiss_topk_binary_flat 算子说明](../../../ops/op_impl/faiss_topk_binary_flat/README.md)
- [faiss_dist_flat_hamming 算子说明](../../../ops/op_impl/faiss_dist_flat_hamming/README.md)
- [faiss_dist_binary_float 算子说明](../../../ops/op_impl/faiss_dist_binary_float/README.md)
- [索引 UT](../../../test/TestNpuBinaryFlat.cpp) / [Host 编排](../../../impl/BinaryFlatIndex.cpp) / [设备 TopK 封装](../../../impl/BinaryFlatTopK.cpp)

### 术语表

| 术语 | 含义 |
| --- | --- |
| 汉明距离 | 两个等长比特串不同位的个数，`popcount(a XOR b)` |
| packed uint8 | 每字节存 8 bit，每向量 `d/8` 字节的二值编码 |
| burst | 距离算子每 128 条底库分数组成的分组，输出极值及其位置（value/position 交替） |
| 两级剪枝 | 先按 burst 极值保留 `selected` 个 burst，再在候选内做第二次 TopK |
| pageOffset | 多页检索时当前页在全局底库中的起始偏移，用于还原全局 ID |
| z-region 布局 | 底库按 32 条一组、组内按 32 字节分段重排的存储格式 |
| AICPU TopK | 不满足设备加速条件时使用的 AICPU TopK 算子路径 |
