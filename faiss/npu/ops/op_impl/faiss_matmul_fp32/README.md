# FaissMatmulFp32

## 功能说明

FP32 矩阵乘，用于 RaBitQ LUT 查找表生成。

该算子由 IndexSDK tech_v26.2.0 IVFRaBitQ 路径迁移，按 Faiss NPU 算子目录结构改写。芯片配置：ascend910b / ascend910_93 / ascend950。

## 调用说明

上层生产链路通过 `RaBitQOpApi`（`faiss::npu::getRaBitQNpuOps()`）动态加载 `aclnnFaissMatmulFp32` 执行（注册名 `FaissMatmulFp32`）。构建：

```bash
cd faiss/npu/ops && bash ops_build.sh
```
