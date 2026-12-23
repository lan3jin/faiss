# FaissDistIvfRabitqFp32L2Simt

## 功能说明

IVFRaBitQ L2 距离 SIMT 路径。

该算子由 IndexSDK tech_v26.2.0 IVFRaBitQ 路径迁移，按 Faiss NPU 算子目录结构改写。芯片配置：ascend910b / ascend910_93 / ascend950。

## 调用说明

算子注册名为 `FaissDistIvfRabitqFp32L2Simt`，生成 ACLNN 接口 `aclnnFaissDistIvfRabitqFp32L2Simt`。构建：

```bash
cd faiss/npu/ops && bash ops_build.sh
```
