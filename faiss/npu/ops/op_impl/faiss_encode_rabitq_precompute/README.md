# FaissEncodeRabitqPrecompute

## 功能说明

对旋转后的入库向量做 1-bit RaBitQ 编码并预计算 L1/L2 常数。

核心计算：

设 `diff = indexes - centroid`（`n × d`），`ip = <indexes, centroid>`，`d2 = ||indexes||^2 - 2 \cdot ip + ||centroid||^2 = ||diff||^2`：

$$\text{codes\_result} = \text{sign}(\text{diff}) \quad \text{（每维 1 bit，LSB-first 打包为 } n \times d/8 \text{ 字节）}$$

$$\text{l2\_result} = d2 = \|\text{indexes} - \text{centroid}\|^{2}$$

$$\text{l1\_result} = \frac{2 \cdot d2 \cdot \sqrt{d}}{\max(\|\text{diff}\|_{1},\ 10^{-12})}$$

其中 `||indexes||^2` 由输入 `indexesl2` 提供，`||centroid||^2` 由输入 `centroidl2` 提供。

`metric_type = 1`（内积）时，`l2_result` 在 `d2` 基础上再减去 `||indexes||^2`：

$$\text{l2\_result} = d2 - \|\text{indexes}\|^{2} = \|\text{indexes} - \text{centroid}\|^{2} - \|\text{indexes}\|^{2}$$

算子采用两段式接口，需先调用 `aclnnFaissEncodeRabitqPrecomputeGetWorkspaceSize` 获取 workspace 大小及执行器，再调用 `aclnnFaissEncodeRabitqPrecompute` 执行计算。kernel 分两个 stage：stage1 计算 1-bit codes、内积 `ip` 与 `||diff||_1`；stage2 用 `indexesl2` / `centroidl2` / `ip` / `||diff||_1` 融合出 `l2_result` 与 `l1_result`。

## 参数说明

### 输入

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| vectorNum | DT_INT32 | `(1,)` | 有效向量数 `n`，标量张量 |
| indexes | DT_FLOAT | `(n, d)` | 旋转后的入库向量 |
| indexesl2 | DT_FLOAT | `(n,)` | 每个入库向量的 L2 范数平方 `||indexes||^2` |
| centroid | DT_FLOAT | `(1, d)` | 聚类中心 |
| centroidl2 | DT_FLOAT | `(1,)` | 聚类中心的 L2 范数平方 `||centroid||^2` |
| metric_type | int 属性 | 标量 | 距离度量：`0` = L2，`1` = IP |

### 输出

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| codes_result | DT_UINT8 | `(n, d/8)` | 1-bit 编码，`diff >= 0` 取符号位，LSB-first 打包 |
| l2_result | DT_FLOAT | `(n,)` | 距离平方。L2 为 `||diff||^2`；IP 为 `||diff||^2 - ||indexes||^2` |
| l1_result | DT_FLOAT | `(n,)` | L1 预计算因子 `2 * d2 * sqrt(d) / max(||diff||_1, 1e-12)` |

### 约束

- `d`（indexes 第 2 维）：必须为 64 的正整数倍（tiling 校验 `dim % 8 == 0` 且 `dim % 64 == 0`，非对齐维度在 tiling 阶段失败）
- `metric_type` 仅支持 `0`（L2）/ `1`（IP）
- `indexesl2` shape 为 `(n,)`；`centroid` shape 为 `(1, d)`；`centroidl2` shape 为 `(1,)`
- `codes_result` 第 2 维为 `d/8`
- 支持芯片：Ascend910B、Ascend910_93、ascend950

## 调用说明

### 单算子 aclnn 调用

```cpp
#include "acl/acl.h"
#include "aclnn_faiss_encode_rabitq_precompute.h"

// 第一段：获取 workspace 大小和执行器
aclnnStatus aclnnFaissEncodeRabitqPrecomputeGetWorkspaceSize(
  const aclTensor *vectorNum,     // [1]       DT_INT32
  const aclTensor *indexes,       // [n, d]    DT_FLOAT
  const aclTensor *indexesl2,     // [n]       DT_FLOAT
  const aclTensor *centroid,      // [1, d]    DT_FLOAT
  const aclTensor *centroidl2,    // [1]       DT_FLOAT
  int64_t          metricType,    // 0=L2, 1=IP
  aclTensor       *codesResult,   // [n, d/8]  DT_UINT8
  aclTensor       *l2Result,      // [n]       DT_FLOAT
  aclTensor       *l1Result,      // [n]       DT_FLOAT
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor);

// 第二段：执行计算
aclnnStatus aclnnFaissEncodeRabitqPrecompute(
  void              *workspace,
  uint64_t           workspaceSize,
  aclOpExecutor     *executor,
  const aclrtStream  stream);
```

完整调用示例参见 [test_faiss_encode_rabitq_precompute.cpp](test/test_faiss_encode_rabitq_precompute.cpp)。

### 构建与注册

上层生产链路通过 `RaBitQOpApi`（`faiss::npu::getRaBitQNpuOps()`）动态加载 `aclnnFaissEncodeRabitqPrecompute` 执行（注册名 `FaissEncodeRabitqPrecompute`）。构建：

```bash
cd faiss/npu/ops && bash ops_build.sh
```

## 测试说明

在 `test/` 目录下直接运行 `test.sh` 即可完成单算子测试：

```bash
cd test/
bash test.sh
```

`test.sh` 执行以下三个步骤：

1. **生成测试数据**：`python3 faiss_encode_rabitq_precompute_generate.py` — 生成随机入库向量、聚类中心，并按上文公式计算 Python 基准（`codes` / `l2` / `l1`）
2. **运行 NPU 计算**：编译并执行 `test_faiss_encode_rabitq_precompute.cpp`，调用 `aclnnFaissEncodeRabitqPrecompute` 算子，将 `codes_result` / `l2_result` / `l1_result` 落盘
3. **验证结果**：`python3 faiss_encode_rabitq_precompute_compare.py` — 对比 Python 基准与 NPU 结果，输出误差报告（`atol = rtol = 2e-3`；codes 按字节精确匹配）

覆盖的 case：

| case | n | d | metric | 覆盖点 |
|------|-----|-----|--------|--------|
| `encode_l2_dim128_n37` | 37 | 128 | L2 | 常规路径 |
| `encode_ip_dim128_n37` | 37 | 128 | IP | `metric=1` 换算分支 |
| `encode_l2_dim64_n400` | 400 | 64 | L2 | 多核余数分支（`n` 不整除核数） |
| `encode_l2_dim128_n5` | 5 | 128 | L2 | 极小 `n`，`vec_num < blockNum` 每核至多 1 个向量 |

环境要求：

- 已安装 CANN 工具链，并设置 `ASCEND_INSTALL_PATH` 或 `ASCEND_HOME_PATH` 环境变量
- 已编译安装自定义算子包，并设置 `ASCEND_CUSTOM_OPP_PATH` 环境变量
