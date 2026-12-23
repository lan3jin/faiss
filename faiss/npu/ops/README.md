# NPU 自定义算子模块

本目录是 Faiss NPU 的自定义算子构建模块，独立于 Faiss 库本体。模块将距离计算、TopK、PQ 编码等核心计算实现为昇腾自定义算子（AscendC / AICPU），构建产出可直接安装到 CANN 环境的 `.run` 包，供上层 `faiss/npu` 索引代码通过 aclnn 接口调用。

## 目录结构

```
ops/
├── ops_build.sh      # 构建入口脚本（产物输出到 build_out/）
├── ops_deploy.sh     # 一键部署脚本（构建 + 安装 .run 包到 CANN）
├── op_impl/          # 算子实现（单目录可包含单个或多个算子，如 *With950 变体、faiss_build_cagra）
│   ├── <op_name>/
│   │   ├── op_host/       # host 侧：tiling、算子注册
│   │   ├── op_kernel/     # device 侧：AscendC kernel 实现
│   │   ├── test/          # 单算子测试（含 test.sh）
│   │   └── README.md      # 算子详细文档（CAGRA 详见对应 RFC 文档）
│   └── common/            # 算子间共享代码（kernel/host 公共头与实现）
├── conversion/       # 数据转换类算子（slice、cast、transpose 等）
├── common/           # 公共依赖（tiling 工具、aclnn 接口头等）
└── cmake/            # CMake 构建模块
```

说明：AICPU 类算子（如 `faiss_topk_flat_cpu`）目录结构为 `op_api/`（aclnn 接口）+ `op_kernel_aicpu/`（kernel 实现），与 AscendC 算子略有不同。`build/`、`build_out/` 为构建产物目录，不入库。

## 算子清单

| 分类 | 算子 | 功能 |
| --- | --- | --- |
| Flat 距离 | [faiss_dist_flat_ip](./op_impl/faiss_dist_flat_ip/README.md) | Flat 内积距离 |
| Flat 距离 | [faiss_dist_flat_l2](./op_impl/faiss_dist_flat_l2/README.md) | Flat L2 距离 |
| Flat 距离 | [faiss_dist_flat_extrema_fp32](./op_impl/faiss_dist_flat_extrema_fp32/README.md) | Flat L2/IP 距离（FP32） |
| Flat 距离 | [faiss_dist_flat_int8_cos](./op_impl/faiss_dist_flat_int8_cos/README.md) | Int8 Flat 余弦距离 |
| Flat 距离 | [faiss_dist_flat_int8_l2](./op_impl/faiss_dist_flat_int8_l2/README.md) | Int8 Flat L2 距离 |
| BinaryFlat 距离 | [faiss_dist_flat_hamming](./op_impl/faiss_dist_flat_hamming/README.md) | 二值 Flat 汉明距离（packed uint8 查询与二值底库） |
| BinaryFlat 距离 | [faiss_dist_binary_float](./op_impl/faiss_dist_binary_float/README.md) | 二值底库 × float 查询相似度（float 搜索模式） |
| IVFPQ | [faiss_assign_ivfpq_coarse](./op_impl/faiss_assign_ivfpq_coarse/README.md) | 粗量化分配（add 与训练 K-means 复用） |
| IVFPQ | [faiss_encode_ivfpq_residual](./op_impl/faiss_encode_ivfpq_residual/README.md) | 残差 PQ 编码 |
| IVFPQ | [faiss_dist_ivfpq_subspace](./op_impl/faiss_dist_ivfpq_subspace/README.md) | 子空间距离计算 |
| IVFPQ | [faiss_dist_ivfpq_ip](./op_impl/faiss_dist_ivfpq_ip/README.md) | 检索阶段 IP 距离计算 |
| IVFPQ | [faiss_dist_ivfpq_l2](./op_impl/faiss_dist_ivfpq_l2/README.md) | 检索阶段 L2 距离计算 |
| IVFRaBitQ | [faiss_rotate_fp32_l2](./op_impl/faiss_rotate_fp32_l2/README.md) | 正交旋转 + L2 范数 |
| IVFRaBitQ | [faiss_matmul_fp32](./op_impl/faiss_matmul_fp32/README.md) | LUT / 质心矩阵乘 |
| IVFRaBitQ | [faiss_encode_rabitq_precompute](./op_impl/faiss_encode_rabitq_precompute/README.md) | 1-bit 编码与 L1/L2 预计算 |
| IVFRaBitQ | [faiss_dist_ivf_rabitq_fp32_l2_simt](./op_impl/faiss_dist_ivf_rabitq_fp32_l2_simt/README.md) | IVFRaBitQ L2 距离 SIMT 路径 |
| IVFRaBitQ | [faiss_dist_ivf_rabitq_fp32_l2](./op_impl/faiss_dist_ivf_rabitq_fp32_l2/README.md) | IVFRaBitQ L2 粗排距离 |
| TopK | [faiss_topk_flat_cpu](./op_impl/faiss_topk_flat_cpu/README.md) | Flat 算法 TopK 选择 |
| TopK | [faiss_topk_flat_fp32_cpu](./op_impl/faiss_topk_flat_fp32_cpu/README.md) | Flat 算法 TopK 选择（FP32） |
| TopK | [faiss_topk_ivfpq_l3_cpu](./op_impl/faiss_topk_ivfpq_l3_cpu/README.md) | IVFPQ L3 阶段 TopK 归并 |
| TopK | [faiss_topk_ivf_rabitq_fp32](./op_impl/faiss_topk_ivf_rabitq_fp32/README.md) | IVFRaBitQ AICPU TopK（含 ID 过滤） |
| TopK | [faiss_topk_binary_flat](./op_impl/faiss_topk_binary_flat/README.md) | 二值 Flat 两级 TopK 选择（burst 剪枝 + 跨页归并，无 aclnn 接口） |
| CAGRA | [faiss_build_cagra](../docs/rfc/26.3.0/CAGRA%20算法%20NPU%20支持技术方案设计.md) | CAGRA 构图多算子目录（6 个注册算子：`FaissCagraNndInit`、`FaissCagraNndSampleReverse`、`FaissCagraNndLocalJoin`、`FaissCagraNndUpdate`、`FaissCagraPruneReverse`、`FaissCagraMerge`） |
| CAGRA | [faiss_topk_cagra_rabitq](../docs/rfc/26.3.0/CAGRA%20算法%20NPU%20支持技术方案设计.md) | CAGRA + RaBitQ 图检索与 TopK 选择（`FaissTopkCagraRabitq`） |

## 算子命名

自本版本起所有自定义算子注册名统一以 `Faiss` 开头（AscendC 与 AICPU 算子一致），ACLNN 接口名由注册名派生为 `aclnnFaiss*`。`ops_build.sh --ops=` 与 `ci/run_all_op_tests.sh` 使用新的算子目录名。

## 构建

前置条件：已安装 CANN 工具链（`ASCEND_HOME_PATH` 未设置时默认 `/usr/local/Ascend/cann`）。

```bash
cd faiss/npu/ops

# 默认芯片 ascend910b，编译全部算子
bash ops_build.sh

# 指定芯片类型（支持分号分隔多个）
bash ops_build.sh --compute-unit=ascend910_93

# 也可通过环境变量指定
COMPUTE_UNIT=ascend910_93 bash ops_build.sh
```

支持的芯片类型：`ascend910b`、`ascend910_93`、`ascend950`。

构建产物（`.run` 包）输出到 `build_out/`。

## 部署

`ops_deploy.sh` 会先执行构建，再将 `.run` 包安装到 CANN 的自定义算子路径（`opp/vendors/faiss_npu_math`），并覆盖安装旧版本：

```bash
bash ops_deploy.sh
bash ops_deploy.sh --compute-unit=ascend910_93
```

部署完成后需设置环境变量：

```bash
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math/op_api/lib/:${LD_LIBRARY_PATH}
export ASCEND_CUSTOM_OPP_PATH=${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math:${ASCEND_CUSTOM_OPP_PATH}
```

## 单算子测试

每个算子目录下的 `test/` 提供独立的精度验证测试，入口为 `test.sh`（编译测试程序 → 生成数据 → 运行算子 → 与基准对比）：

```bash
cd faiss/npu/ops/op_impl/faiss_dist_flat_ip/test
bash test.sh
```

## 新增算子

1. 在 `op_impl/` 下新建算子目录，参考现有算子组织 `op_host/`（tiling 与注册）、`op_kernel/`（AscendC kernel）、`test/`（精度测试）及 `CMakeLists.txt`；
2. 编写算子 `README.md` 说明功能、参数与约束；
3. 执行 `bash ops_build.sh` 验证构建，通过 `test/test.sh` 验证精度。
