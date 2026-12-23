# IVFRaBitQ 索引 API 文档

## 概述

IVFRaBitQ 将 IVF 倒排与 1-bit RaBitQ 量化结合，用于近似最近邻。NPU 版本 `NpuIndexIVFRaBitQ` 对齐 IndexSDK tech_v26.2.0，接口覆盖训练 / 入库 / 检索、与 CPU `IndexIVFRaBitQ` 的 `copyFrom` / `copyTo`、可选 CPU Refine、ID 过滤、删除 / 更新，以及 `deviceList` 多卡分片或副本。Python 类与 C++ 同名，由 `swigfaiss.swig` 导出。

本轮支持 **METRIC_L2 / METRIC_INNER_PRODUCT**、**1-bit**（`code_size = (d+7)/8 + 8`）、**仅 `d == 128`**。AICPU TopK 输出宽等于调用方 `k`（算子失败则 host heap，距离仍可在 NPU）。设备粗排：L2 为 `Q@C^T`→L2→`aclnnTopk(min)`；IP 为 `Q@C^T`→`aclnnTopk(max)`。

精度对比请将 `useRandomOrthogonalMatrix=false`（单位正交阵）。正交矩阵开启时，入库与查询会先做随机旋转，与未旋转的 CPU `IndexIVFRaBitQ` 不再逐 ID 对齐。

过滤：`IDSelectorRange` / `IDSelectorBitmap` / `IDSelectorNot` / `IDSelectorRoaring`（ID 列表或 CRoaring frozen/portable 字节）以及可物化为 bitmap 的 Array/Batch 走 NPU `filter_attrs`（Host 物化，核内不解析 roaring）。其余 `IDSelector` 在 `NpuIndexIVFRaBitQ.search` 上直接抛错。

调试用环境变量（进程级，非产品 API）：

- `FAISS_NPU_RABITQ_PROFILE=1`：打印热路径耗时（add：`rotate/assign/encode`；search：粗排分段、`kernel`、`topk`）

技术方案 RFC：[`docs/rfc/26.3.0/IVFRaBitQ 算法 NPU 支持技术方案设计.md`](../../rfc/26.3.0/IVFRaBitQ%20算法%20NPU%20支持技术方案设计.md)。

---

## 一、配置参数：`NpuIndexIVFRaBitQConfig`

| 参数名 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `device` | `int` | `0` | 主设备 ID |
| `deviceList` | `vector<int32_t>` | `{}` | 多卡列表，空则退化为 `{device}` |
| `replicateData` | `bool` | `false` | `false`=按 list 分片；`true`=每卡完整副本 |
| `useRandomOrthogonalMatrix` | `bool` | `true` | 是否使用随机正交旋转（Givens/RandomRotation） |
| `matrixSeed` | `int` | `12345` | 正交矩阵种子 |
| `needRefine` | `bool` | `false` | 粗排后用 host 原始向量做 CPU L2 精排 |
| `refineAlpha` | `float` | `2.0` | 粗排 TopK 放大倍数，`coarseK = max(k, ceil(k * alpha))` |
| `maintainHostVectors` | `bool` | `true` | 是否在 host 保留原始向量（Refine / update 需要） |
| `useNpuTrain` | `bool` | `true` | `nlist≥64` 且 NPU 可用时用 NPU K-means 训粗量化质心；失败或小 nlist 回退 CPU `Clustering` |
| `useDeviceCoarse` | `bool` | `true` | 设备粗排（L2：mm→L2→min TopK；IP：mm→max TopK）；失败回退 CPU Flat |
| `useDeviceEncode` | `bool` | `true` | 设备编码（list≥2048）；否则 host `RaBitQuantizer` |
| `useDeviceLut` | `bool` | `true` | 设备 query LUT（`aclnnMm`）；失败回退 host sgemm |
| `useDeviceTopk` | `bool` | `true` | 无过滤、`k≤1024` 且 `maxListLength≤2048` 时走距离核 AIV heap；否则 AICPU；失败回退 host heap |

`needRefine=true` 且未保存原始向量时，`search` 会报错。

---

## 二、构造方法

```cpp
NpuIndexIVFRaBitQ(NpuResourcesProvider* provider,
                  const faiss::IndexIVFRaBitQ* index,
                  NpuIndexIVFRaBitQConfig config = {});

NpuIndexIVFRaBitQ(NpuResourcesProvider* provider,
                  int dims,
                  idx_t nlist,
                  faiss::MetricType metric = faiss::METRIC_L2,
                  NpuIndexIVFRaBitQConfig config = {});
```

**Python 示例：**

```python
import faiss
import numpy as np

d, nlist, nprobe = 128, 16, 4
res = faiss.StandardNpuResources()
cfg = faiss.NpuIndexIVFRaBitQConfig()
cfg.useRandomOrthogonalMatrix = False
cfg.needRefine = False

npu_idx = faiss.NpuIndexIVFRaBitQ(res, d, nlist, faiss.METRIC_L2, cfg)
npu_idx.nprobe = nprobe
npu_idx.train(xb)
npu_idx.add(xb)
D, I = npu_idx.search(xq, 10)
```

从 CPU 拷贝：

```python
quantizer = faiss.IndexFlatL2(d)
cpu = faiss.IndexIVFRaBitQ(quantizer, d, nlist, faiss.METRIC_L2)
cpu.nprobe = nprobe
cpu.train(xb)
cpu.add(xb)
npu_idx = faiss.NpuIndexIVFRaBitQ(res, cpu, cfg)
```

`index_cpu_to_npu` / `index_npu_to_cpu` 已接入 `IndexIVFRaBitQ` ↔ `NpuIndexIVFRaBitQ`。多卡时 `index_cpu_to_npu_multiple` 用 `shard` 控制分片（`replicateData=false`）或副本。

---

## 三、主要接口

| 方法 | 说明 |
| --- | --- |
| `train` / `add` / `add_with_ids` | 粗量化 + 1-bit 编码入库 |
| `search` / `search_preassigned` | 粗分配 + RaBitQ 距离 + 可选 Refine |
| `copyFrom` / `copyTo` | 与 CPU 倒排互转（CPU packed `[codes\|L2\|L1]` ↔ NPU 分张量） |
| `remove_ids` | 按 `IDSelector` 压缩倒排 |
| `update` | 按 id 删除后重新 add；返回底库中不存在的 id |
| `getListLength` / `getListVectorData` / `getListIndices` | 倒排访问；`npuFormat=true` 为 `[codes][L2][L1]` |

检索过滤：把 `SearchParametersIVF.sel` 设为 Range / Bitmap / Not / `IDSelectorRoaring`（id 列表或 CRoaring 字节）或可物化 Array。其余 `IDSelector` 会抛错。Python：

```python
sel = faiss.IDSelectorRoaring(np.arange(64, dtype="int64"))
params = faiss.SearchParametersIVF()
params.nprobe = nprobe
params.sel = sel
D, I = npu_idx.search(xq, 10, params=params)
```

---

## 四、约束与验收

- 度量：`METRIC_L2` / `METRIC_INNER_PRODUCT`；1-bit；**仅 `d == 128`**
- TopK：AICPU 输出宽等于 `k`；算子失败则 host heap（不抛错）
- 返回数：`k` 必须 > 0；`search` / `search_preassigned` 即使 `n == 0`，`k <= 0` 也会抛异常
- 芯片：`ascend910b` / `ascend910_93` / `ascend950`
- 单位正交阵时，相对 CPU `IndexIVFRaBitQ` 的 ID 匹配率目标 ≥ 95%（小库集成测试阈值可放宽到 80%）
- 检索路径接线算子：`faiss_rotate_fp32_l2`、`faiss_dist_ivf_rabitq_fp32_l2`、可选 `faiss_topk_ivf_rabitq_fp32`；库存 ACLNN 用于粗排 / 可选 LUT
- 入库接线算子：`faiss_encode_rabitq_precompute`（list≥2048）；其余走 host `RaBitQuantizer`
- 仓库内另有 `faiss_matmul_fp32`、`faiss_dist_ivf_rabitq_fp32_l2_simt`（当前检索热路径未接线）

精度脚本：`faiss/npu/test/scripts/test_ivfrabitq_accuracy.py`（无设备则 skip）。运行输出中 `[SKIP]` 表示当前环境无法执行，不计入通过项。C++ 测试：`faiss/npu/test/TestNpuIVFRaBitQ.cpp`（需 `BUILD_TESTING=ON`，无设备则 skip）。

多卡用例说明：单卡可见（如 `ASCEND_RT_VISIBLE_DEVICES=0`）时，`multi_device_shard`、`multi_device_replicate`、`index_cpu_to_npu_multiple_shard` 会显示 `[SKIP]`，Summary 会分别统计 passed / skipped / failed（例如 `19 passed, 3 skipped, 0 failed (22 total)`），不代表多卡分片/副本能力已验证。多卡验证需至少暴露 2 张卡，并让 `--device-list` 指向对应逻辑卡：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
python faiss/npu/test/scripts/test_ivfrabitq_accuracy.py --device-list 0 1
```

Python：

```bash
python faiss/npu/test/scripts/test_ivfrabitq_accuracy.py
python faiss/npu/test/scripts/test_ivfrabitq_performance.py
```
