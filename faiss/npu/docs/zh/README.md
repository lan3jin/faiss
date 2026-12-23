中文 | [English](../en/README.md)

# 欢迎使用 Faiss NPU

<div style="text-align: center; margin: 0.5rem 0 0.3rem 0; font-family: 'Avenir Next', 'Avenir', 'Century Gothic', 'Segoe UI', sans-serif;">
  <span style="font-size: 4.5rem; font-weight: 300; letter-spacing: 0.02em;">Faiss NPU</span>
</div> Faiss NPU 是基于昇腾 NPU 的 Faiss 异构加速框架，完整保留 Meta Faiss 的功能和 API，通过自主研发的 AscendC 自定义算子将核心计算高效执行于昇腾 NPU 上。本 docs 仓提供 Faiss NPU 的相关指导文档。

## 文档介绍

|文件夹|文档|文档名称|内容介绍|跳转链接|
|--|--|--|--|--|
|-|简介|00_introduction.md|介绍 Faiss NPU 的背景、定义以及产品价值。|[简介](./00_introduction.md)|
|-|快速入门|01_quick_start.md|提供快速使用 Faiss NPU 的示例。|[快速入门](./01_quick_start.md)|
|-|安装部署|02_installation_guide.md|介绍 Faiss NPU 的依赖安装、编译与部署方式。|[安装部署](./02_installation_guide.md)|
|-|FAQ|03_faq.md|介绍 Faiss NPU 的常见问题。|[FAQ](./03_faq.md)|
|api|IVFPQ API|api/ivfpq.md|NPU IVFPQ 索引 Python/C++ 接口说明。|[IVFPQ API](./api/ivfpq.md)|
|api|IVFRaBitQ API|api/ivfrabitq.md|NPU IVFRaBitQ 索引 Python/C++ 接口说明。|[IVFRaBitQ API](./api/ivfrabitq.md)|
|api|Flat API|api/flat.md|NPU Flat 索引 Python/C++ 接口说明。|[Flat API](./api/flat.md)|
|api|BinaryFlat API|api/binaryflat.md|NPU BinaryFlat 索引 Python/C++ 接口说明。|[BinaryFlat API](./api/binaryflat.md)|
|api|OPQ API|api/opq.md|NPU OPQ 训练与旋转矩阵接口说明。|[OPQ API](./api/opq.md)|
|api|CAGRA API|api/cagra.md|A5 CAGRA 构图、检索与参数约束。|[CAGRA API](./api/cagra.md)|
|rfc|技术方案设计|rfc/|收录索引及算法技术方案设计。|[RFC](../rfc/)|
|-|贡献指南|CONTRIBUTING.md|介绍 Faiss NPU 的贡献方式与 PR 流程。|[贡献指南](./CONTRIBUTING.md)|
|-|免责声明|disclaimer.md|提供免责声明。|[免责声明](./disclaimer.md)|
|-|版本说明|release_notes_index.md|介绍版本特性、版本配套与兼容性说明。|[版本说明](./release_notes_index.md)|
|-|第三方开源声明|Third_Party_Open_Source_Software_Notice|列出第三方开源软件、版权与许可证文本。|[第三方开源声明](../Third_Party_Open_Source_Software_Notice)|
|figures|-|-|提供 docs 内各文档使用到的图片文件。|[figures](./figures/)|
