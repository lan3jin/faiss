# BinaryFlat 索引 API 文档

## 概述

BinaryFlat（二值暴力检索 / `IndexBinaryFlat`）对打包的二进制底库向量做汉明距离（Hamming）暴力比较并选取 TopK，适合二进制哈希描述子、二值量化检索等场景。NPU 版 BinaryFlat（`NpuIndexBinaryFlat`）在保留 Faiss `IndexBinary` 接口的基础上，将距离计算与 TopK 选择卸载到昇腾 NPU：距离由 `faiss_dist_flat_hamming` 类算子完成，TopK 在满足条件时由 `faiss_topk_binary_flat` 内核库（配合 Host 侧 `aclnnTopk`）完成，否则回退到 AICPU TopK；两条路径返回的距离值一致，主要差异在性能。

除标准的 uint8 打包查询（汉明距离）外，NPU 版还支持 **float32 查询向量对二值底库做相似度检索**（把底库位展开为 ±1，与 float 查询做内积），通过 `search()` 的输入类型自动分派，或显式调用 `searchFloat()`。

BinaryFlat **无需训练**（`is_trained` 恒为 `True`）；当前实现 **不支持 `add_with_ids()`**。

底层 TopK 内核库的接口与独立测试说明见：[faiss_topk_binary_flat](../../../ops/op_impl/faiss_topk_binary_flat/README.md)。

---

## 一、配置参数：`NpuIndexBinaryFlatConfig`

`NpuIndexBinaryFlatConfig` 继承自 `NpuIndexConfig`，BinaryFlat 专用字段如下。

### 完整参数列表

| 参数名 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `device` | `int` | `0` | NPU 设备 ID（与 `ASCEND_RT_VISIBLE_DEVICES` 映射后的逻辑卡号一致） |
| `memorySpace` | `MemorySpace` | `Device` | 底库向量存储空间；当前 NPU 实现仅支持 `Device` |

### Python 示例

```python
import faiss

config = faiss.NpuIndexBinaryFlatConfig()
config.device = 0
```

---

## 二、构造方法

`NpuIndexBinaryFlat` 有两种构造方式，均要求 `d ∈ {256, 512, 1024}`（bit 数，即打包字节数 `d/8 ∈ {32, 64, 128}`），否则构造时抛出异常。

### 2.1 从 CPU `IndexBinaryFlat` 构造

将已填充数据的 CPU 二值索引拷贝到 NPU。

```cpp
NpuIndexBinaryFlat(NpuResourcesProvider* provider,
                   const faiss::IndexBinaryFlat* index,
                   NpuIndexBinaryFlatConfig config = NpuIndexBinaryFlatConfig());
```

**Python 示例：**

```python
import faiss
import numpy as np

d, nb = 512, 10000
xb = np.random.randint(0, 256, size=(nb, d // 8), dtype=np.uint8)

cpu_idx = faiss.IndexBinaryFlat(d)
cpu_idx.add(xb)

res = faiss.StandardNpuResources()
config = faiss.NpuIndexBinaryFlatConfig()
config.device = 0
npu_idx = faiss.NpuIndexBinaryFlat(res, cpu_idx, config)
print(f"ntotal={npu_idx.ntotal}, d={npu_idx.d}")
```

### 2.2 空构造

创建空索引，随后 `add()` 写入底库。

```cpp
NpuIndexBinaryFlat(NpuResourcesProvider* provider,
                   int dims,
                   NpuIndexBinaryFlatConfig config = NpuIndexBinaryFlatConfig());
```

**Python 示例：**

```python
d = 512
res = faiss.StandardNpuResources()
config = faiss.NpuIndexBinaryFlatConfig()
config.device = 0

npu_idx = faiss.NpuIndexBinaryFlat(res, d, config)
```

### 2.3 使用 `index_binary_cpu_to_npu` 克隆

```python
cpu_idx = faiss.IndexBinaryFlat(d)
cpu_idx.add(xb)

res = faiss.StandardNpuResources()
opts = faiss.NpuClonerOptions()
npu_idx = faiss.index_binary_cpu_to_npu(res, 0, cpu_idx, opts)
```

> 该克隆接口只接受 `IndexBinaryFlat`，其它二值索引类型会抛出异常。

---

## 三、核心方法

### 3.1 训练：`train()`

BinaryFlat 无需训练，调用为空操作。

```python
npu_idx.is_trained   # True
```

### 3.2 添加向量：`add()`

```cpp
void add(faiss::idx_t n, const uint8_t* x) override;
```

`x` 为打包的底库向量，行优先布局，形状 `(n, d/8)`，类型 `uint8`。

**Python 示例：**

```python
# xb: uint8 ndarray, shape (nb, d/8)
npu_idx.add(xb)
print(npu_idx.ntotal)
```

**不支持自定义 ID：**

```python
# 以下会抛异常 — BinaryFlat NPU 当前无 ID 映射存储
# npu_idx.add_with_ids(xb, ids)
```

### 3.3 搜索（uint8 打包查询，汉明距离）

```cpp
void search(idx_t n, const uint8_t* x, idx_t k,
            int32_t* distances, faiss::idx_t* labels,
            const faiss::SearchParameters* params = nullptr) const override;
```

- 输入：`(n, d/8)` 的 `uint8` 打包查询
- 单次查询 `nq` 无上限：距离算子单次调用上限 256 条查询，超出时由 Host 侧按 256 条自动切片，各片结果按查询序拼接
- 输出 `distances`：`int32` 汉明距离，**越小越近**
- 输出 `labels`：`int64` 底库 ID；`k > ntotal` 时未填满的槽位 label 为 `-1`，对应距离为 `INT32_MAX`
- `params`：为空或 `sel == nullptr` 时接受（不生效）；`sel` 过滤尚未实现，传入非空 `sel` 会抛异常
- `k` 在零查询短路前校验：即使 `n == 0`，`k ∉ [1, 100000]` 也会抛异常

**Python 示例：**

```python
nq, k = 64, 10
xq = np.random.randint(0, 256, size=(nq, d // 8), dtype=np.uint8)

D, I = npu_idx.search(xq, k)
print(D.dtype, I.dtype)      # int32, int64
print(D.shape, I.shape)      # (nq, k), (nq, k)
```

> [!NOTE]
> **TopK 快慢路径**：`search()` 与 `searchFloat()` 的 TopK 选择有快慢两条实现路径。在 **A2/A3（Ascend910 系列）芯片、`k ≤ 256`、`k ≤ ntotal` 且内核库已加载** 时，走设备 TopK **快路径**（`faiss_topk_binary_flat` 内核库，AIV 上两级 burst 剪枝）；任一条件不满足时，自动回退到 AICPU TopK **慢路径**。`nq ≤ 256`、`pageSize ≤ MAX_PAGE` 等其余形状条件由内部切片 / 分页机制自动保证，无需用户关注。
>
> 快慢路径返回的距离值一致，但当存在多个相同距离的向量（平局）时，选中的 ID 及顺序可能不同，不影响召回正确性。

### 3.4 搜索（float 查询，原始相似度）：`searchFloat()`

```cpp
void searchFloat(idx_t n, const float* x, idx_t k,
                 float* distances, faiss::idx_t* labels) const;
```

- 输入：`(n, d)` 的 `float32` 查询向量（`d` 为 bit 数，不是 `d/8`）
- 实现：底库位展开为 ±1 后与 float 查询做内积，返回值**不做汉明换算**；查询在 Host 侧转 FP16 后上传
- 位序：打包字节内采用 **LSB-first**，即第 `p` 维（0 起）对应第 `p/8` 字节的第 `p%8` 位（自低位起），bit=1 展开为 `+1`、bit=0 为 `-1`，与 Faiss `real_to_binary` / `binary_to_real` 一致。自行打包底库时需保持同一约定，例如 `np.packbits(..., bitorder='little')`。汉明距离与位序无关，仅本节的相似度依赖位序
- 单次查询 `nq` 无上限：距离算子单次调用上限 256 条查询，超出时由 Host 侧按 256 条自动切片，各片结果按查询序拼接（与 Hamming 路径一致）
- 设备 TopK 加速要求查询转 FP16 后各分量绝对值 ≤ `32752/d`，否则本次查询回退 AICPU TopK
- 输出 `distances`：`float32` 原始相似度，**越大越近**
- 输出 `labels`：`int64` 底库 ID，`-1` 表示空槽；`k > ntotal` 时未填满槽位的距离为 `-FLT_MAX`

Python 侧无需手动转换，对 `NpuIndexBinaryFlat.search()` 传入任意 float dtype 数组（内部统一转 `float32`）即可自动分派：

**Python 示例：**

```python
xq_f = np.random.random((nq, d)).astype('float32')
D, I = npu_idx.search(xq_f, k)   # 自动走 searchFloat 路径
print(D.dtype)                   # float32
```

> `searchFloat` 未做命名重载，是因为 Faiss 的 `handle_IndexBinary` 包装假定 uint8 输入与 int32 距离；在 C++ 侧需显式调用该方法。

如需自行管理输出缓冲区，Python 侧也可以直接调用 `searchFloat`：

```python
D = np.empty((nq, k), dtype='float32')
I = np.empty((nq, k), dtype='int64')
npu_idx.searchFloat(nq, faiss.swig_ptr(xq_f), k,
                    faiss.swig_ptr(D), faiss.swig_ptr(I))
```

### 3.5 向量重建：`reconstruct()`

从 NPU 索引读回单条向量到 Host，输出为 `d/8` 字节的打包数据。

```cpp
void reconstruct(faiss::idx_t key, uint8_t* recons) const override;
```

**Python 示例：**

```python
vec = npu_idx.reconstruct(0)     # shape (d/8,) 的 uint8 ndarray
```

### 3.6 重置：`reset()`

清空底库并释放 Device 内存，保留维度与配置。

```python
npu_idx.reset()
assert npu_idx.ntotal == 0
```

---

## 四、数据拷贝

### 4.1 从 CPU 拷贝：`copyFrom()`

```cpp
void copyFrom(const faiss::IndexBinaryFlat* index);
```

### 4.2 拷贝到 CPU：`copyTo()`

```cpp
void copyTo(faiss::IndexBinaryFlat* index) const;
```

**Python 示例：**

```python
cpu_out = faiss.IndexBinaryFlat(d)
npu_idx.copyTo(cpu_out)
print(cpu_out.ntotal)
```

### 4.3 使用 cloner

```python
# CPU → NPU
res = faiss.StandardNpuResources()
opts = faiss.NpuClonerOptions()
npu_idx = faiss.index_binary_cpu_to_npu(res, 0, cpu_idx, opts)

# NPU → CPU
cpu_idx = faiss.index_binary_npu_to_cpu(npu_idx)
```

---

## 五、约束与限制

| 项目 | 限制 | 说明 |
|---|---|---|
| 维度 `d` | 256 / 512 / 1024 | 构造与 `copyFrom` 时强制校验（分块对齐约束） |
| 打包输入 | `uint8`，形状 `(n, d/8)` | 标准汉明距离路径 |
| float 输入 | `float32`，形状 `(n, d)` | 相似度路径，内部转 FP16 计算 |
| 打包位序 | LSB-first | 第 `p` 维对应第 `p/8` 字节的第 `p%8` 位（自低位起），与 `real_to_binary` / `binary_to_real` 一致；自行打包需使用相同约定 |
| 单次查询 `nq` | 无上限 | 距离算子单次调用上限 256 条；超出时 Host 侧按 256 条切片，结果按查询序拼接；`n ≤ 0` 为 no-op |
| `k` 范围 | `1 ≤ k ≤ 100000` | Faiss 层 `validateKSelectBinaryFlat` 限制，在零查询短路前校验（`n == 0` 时非法 `k` 同样抛异常） |
| 设备 TopK 快路径条件 | A2/A3（Ascend910 系列）芯片；`1 ≤ k ≤ 256` 且 `k ≤ ntotal`；内核库已加载 | 不满足时自动回退 AICPU TopK 慢路径 |
| float 快路径附加条件 | 查询转 FP16 后各分量绝对值 ≤ `32752/d` | 不满足时本次查询回退 AICPU TopK 慢路径，结果一致 |
| 分页 | 每页 4,194,304 条向量 | 超过单页自动多页检索；输入达到 256 MB 时自动分批上传 |
| 零长度调用 | `add(n ≤ 0)` / `search(n ≤ 0)` / `searchFloat(n ≤ 0)` 为 no-op | 直接返回；非法 `k` 仍先校验并抛异常 |
| `reconstruct` 范围 | `0 ≤ key < ntotal` | 越界抛异常 |
| `memorySpace` | 仅 `Device` | Host 存储路径未实现 |
| `SearchParameters` | 部分支持 | 为空或 `sel == nullptr` 时接受；`sel` 过滤未实现，非空 `sel` 抛异常 |
| 空索引检索 | 返回哨兵值 | label 填 `-1`，Hamming 距离填 `INT32_MAX`，float 相似度填 `-FLT_MAX` |
| 多卡 | 暂不支持 | 未提供二值索引的多卡克隆接口 |
| ID 映射 | 不支持 | 无 `add_with_ids()` |
| 删除向量 | 不支持 | 未重写 `remove_ids()`，基类抛 `remove_ids not implemented for this type of index` |
| 序列化 | 不支持 | 未实现 `write` / `read`，跨进程迁移走 Cloner |

---

## 六、配置查询方法

| 方法 | 返回值 | 说明 |
|---|---|---|
| `getDevice()` | `int` | 索引所在 NPU 设备 ID |
| `getResources()` | `std::shared_ptr<NpuResources>` | 资源对象（流、内存、算子句柄） |
| `d` | `int` | 维度（bit 数），`IndexBinary` 属性 |
| `code_size` | `int` | 打包字节数 `d/8`，`IndexBinary` 属性 |
| `ntotal` | `idx_t`（int64） | 底库向量条数，`IndexBinary` 属性 |
| `is_trained` | `bool` | 恒为 `True` |

**Python 示例：**

```python
print(npu_idx.getDevice())
print(npu_idx.d, npu_idx.code_size, npu_idx.ntotal)
```

---

## 七、完整使用示例

以下示例展示 **CPU 参考 → NPU BinaryFlat 构造 → 汉明检索 → 结果校验** 的最小闭环，可直接保存为 `demo_binaryflat_smoke.py` 运行。

```python
#!/usr/bin/env python3
"""BinaryFlat API 文档配套 smoke 示例 — 需在已安装 faiss-npu 的 NPU 环境运行。"""
import sys
import numpy as np
import faiss

def main():
    if faiss.get_num_npus() == 0:
        print("ERROR: 未检测到 NPU，请确认 CANN/驱动已加载")
        sys.exit(1)

    d, nb, nq, k = 512, 20000, 32, 10
    device = 0

    np.random.seed(1234)
    xb = np.random.randint(0, 256, size=(nb, d // 8), dtype=np.uint8)
    xq = np.random.randint(0, 256, size=(nq, d // 8), dtype=np.uint8)

    # CPU 参考
    cpu_idx = faiss.IndexBinaryFlat(d)
    cpu_idx.add(xb)
    cpu_D, cpu_I = cpu_idx.search(xq, k)

    # NPU BinaryFlat
    res = faiss.StandardNpuResources()
    config = faiss.NpuIndexBinaryFlatConfig()
    config.device = device
    npu_idx = faiss.NpuIndexBinaryFlat(res, d, config)
    npu_idx.add(xb)
    npu_D, npu_I = npu_idx.search(xq, k)

    # 校验：汉明距离与 top-k ID 集合
    matches = sum(len(set(cpu_I[q]) & set(npu_I[q])) for q in range(nq))
    hamming_ok = bool(np.array_equal(cpu_D, npu_D))
    print(f"NPU ntotal={npu_idx.ntotal}, set-ID matches={matches}/{nq * k}, "
          f"distances equal={hamming_ok}")
    if matches < nq * k * 0.9 or not hamming_ok:
        sys.exit(1)
    print("PREFLIGHT_OK binaryflat smoke passed")

if __name__ == '__main__':
    main()
```

**运行方式（示例）：**

```bash
# 指定物理卡（仅本机/测试环境使用，勿写入公开 Issue/PR）
export ASCEND_RT_VISIBLE_DEVICES=5
export ASCEND_CUSTOM_OPP_PATH=/usr/local/Ascend/cann/opp/vendors/faiss_npu_math
python demo_binaryflat_smoke.py
```

更完整的汉明 / float 查询精度对比见：`faiss/npu/test/scripts/test_binary_flat_accuracy.py`。

---

## 八、NPU 特有功能一览

| 功能 | 对应参数/接口 | 说明 |
|---|---|---|
| 二值暴力检索 | `NpuIndexBinaryFlat` + uint8 打包输入 | 汉明距离 `(d - dot) / 2`，由 `faiss_dist_flat_hamming` 算子完成 |
| float 查询模式 | `search()` 传入 float32 或 `searchFloat()` | 底库展开为 ±1 做内积，返回原始相似度 |
| 设备 TopK 加速 | `faiss_topk_binary_flat`（prepare/gather/labels/merge） | 两级 burst 剪枝，支持长底库分页与结果合并 |
| TopK 自动回退 | 形状/芯片不满足加速条件、`k > ntotal` 或内核库缺失时 | 切换 AICPU TopK，接口不变 |
| 自动分页 | 超过单页 4,194,304 条 | 页内检索后跨页合并最优结果 |
| CPU↔NPU 克隆 | `index_binary_cpu_to_npu` / `index_binary_npu_to_cpu` | 在 CPU `IndexBinaryFlat` 与 NPU 索引间互转 |

---

## 九、相关类与头文件

| 类 | C++ 头文件 | 说明 |
|---|---|---|
| `NpuIndexBinaryFlat` | `faiss/npu/NpuIndexBinaryFlat.h` | NPU 二值 Flat 索引 |
| `NpuIndexBinaryFlatConfig` | 同上 | 配置结构体 |
| `NpuResources` / `NpuResourcesProvider` | `faiss/npu/NpuResources.h` | 设备资源与流管理 |
| `index_binary_cpu_to_npu` / `index_binary_npu_to_cpu` | `faiss/npu/NpuCloner.h` | 二值索引克隆接口 |
| `BinaryFlatIndex` | `faiss/npu/impl/BinaryFlatIndex.h` | 内部块分区存储与查询实现 |
| `BinaryFlatTopK` | `faiss/npu/impl/BinaryFlatTopK.h` | 设备 TopK 内核库的运行时封装（`IsAvailable` / `ScratchSize` / `Select`） |
