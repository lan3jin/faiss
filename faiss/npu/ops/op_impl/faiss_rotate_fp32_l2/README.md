# FaissRotateFp32L2

## 功能说明

对向量做正交旋转并计算 L2 平方范数，用于质心/入库/查询预处理。

核心计算：

$$\text{rotate\_result} = \text{vectors} \times \text{matrix}$$

$$\text{l2\_result}[i] = \|\text{vectors}[i]\|^{2}$$

其中 `vectors` 为 `n × d` 输入向量矩阵，`matrix` 为 `d × d` 正交旋转矩阵。`rotate_result` 为旋转后的 `n × d` 矩阵；`l2_result` 为每个输入向量的 L2 平方范数（长度 `n`）。由于正交旋转不改变 L2 范数，`l2_result` 基于原始 `vectors` 计算。

算子采用两段式接口，需先调用 `aclnnFaissRotateFp32L2GetWorkspaceSize` 获取 workspace 大小及执行器，再调用 `aclnnFaissRotateFp32L2` 执行计算。kernel 为 `KERNEL_TYPE_MIX_AIC_1_2` 混合核：AIC 完成 `vectors @ matrix` 矩阵乘，AIV 完成逐向量 L2 归约。

## 参数说明

### 输入

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| vectors | DT_FLOAT | `(n, d)` | 输入向量矩阵 |
| vectorSize | DT_INT32 | `(1,)` | 有效向量数 `n`，标量张量 |
| matrix | DT_FLOAT | `(d, d)` | 正交旋转矩阵 |

### 输出

| 参数名 | 数据类型 | Shape | 说明 |
|--------|----------|-------|------|
| rotate_result | DT_FLOAT | `(n, d)` | 旋转结果 `vectors @ matrix` |
| l2_result | DT_FLOAT | `(n,)` | L2 平方范数 `||vectors||^2`，每个向量一个值 |

### 约束

- `d`（vectors 第 2 维）：必须为 64 的正整数倍。L2 归约按 64 宽掩码计算，非对齐维度会在 tiling 阶段失败
- `matrix` shape 必须为 `(d, d)`
- `vectorSize` 为标量张量，值为有效向量数 `n`
- 支持芯片：Ascend910B、Ascend910_93、ascend950

## 调用说明

### 单算子 aclnn 调用

```cpp
#include "acl/acl.h"
#include "aclnn_faiss_rotate_fp32_l2.h"

// 第一段：获取 workspace 大小和执行器
aclnnStatus aclnnFaissRotateFp32L2GetWorkspaceSize(
  const aclTensor *vectors,       // [n, d]  DT_FLOAT
  const aclTensor *vectorSize,    // [1]     DT_INT32
  const aclTensor *matrix,        // [d, d]  DT_FLOAT
  aclTensor       *rotateResult,  // [n, d]  DT_FLOAT
  aclTensor       *l2Result,      // [n]     DT_FLOAT
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor);

// 第二段：执行计算
aclnnStatus aclnnFaissRotateFp32L2(
  void              *workspace,
  uint64_t           workspaceSize,
  aclOpExecutor     *executor,
  const aclrtStream  stream);
```

完整调用示例参见 [test_faiss_rotate_fp32_l2.cpp](test/test_faiss_rotate_fp32_l2.cpp)。

### 构建与注册

上层生产链路通过 `RaBitQOpApi`（`faiss::npu::getRaBitQNpuOps()`）动态加载 `aclnnFaissRotateFp32L2` 执行（注册名 `FaissRotateFp32L2`）。构建：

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

1. **生成测试数据**：`python3 faiss_rotate_fp32_l2_generate.py` — 生成随机输入向量、正交旋转矩阵（QR 分解的 Q），并按公式计算 Python 基准（`rotate = vectors @ matrix`，`l2 = ||vectors||^2`）
2. **运行 NPU 计算**：编译并执行 `test_faiss_rotate_fp32_l2.cpp`，调用 `aclnnFaissRotateFp32L2` 算子，将 `rotate_result` / `l2_result` 落盘
3. **验证结果**：`python3 faiss_rotate_fp32_l2_compare.py` — 对比 Python 基准与 NPU 结果，输出误差报告（`atol = rtol = 2e-3`）

覆盖的 case：

| case | n | d | 覆盖点 |
|------|-----|-----|--------|
| `rot_l2_dim64_n5` | 5 | 64 | `n < blockNum`，每核至多处理 1 个向量 |
| `rot_l2_dim128_n33` | 33 | 128 | `n` 与核数不整除，走 former/tail 核余数分支 |
| `rot_l2_dim128_n300` | 300 | 128 | 多核均分 + 余数分支 |

环境要求：

- 已安装 CANN 工具链，并设置 `ASCEND_INSTALL_PATH` 或 `ASCEND_HOME_PATH` 环境变量
- 已编译安装自定义算子包，并设置 `ASCEND_CUSTOM_OPP_PATH` 环境变量
