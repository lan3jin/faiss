[中文](../zh/README.md) | English

# Welcome to Faiss NPU

<div style="text-align: center; margin: 0.5rem 0 0.3rem 0; font-family: 'Avenir Next', 'Avenir', 'Century Gothic', 'Segoe UI', sans-serif;">
  <span style="font-size: 4.5rem; font-weight: 300; letter-spacing: 0.02em;">Faiss NPU</span>
</div> Faiss NPU is a heterogeneous acceleration framework of Faiss based on Ascend NPUs. It fully retains the features and APIs of Meta Faiss and uses in-house AscendC custom operators to run core computation efficiently on Ascend NPUs. This docs repository provides guides for Faiss NPU.

## Documentation

|Folder|Document|File Name|Description|Link|
|--|--|--|--|--|
|-|Introduction|`00_introduction.md`|Introduces the background, definition, and product value of Faiss NPU.|[Introduction](./00_introduction.md)|
|-|Quick Start|`01_quick_start.md`|Provides examples for quickly using Faiss NPU.|[Quick Start](./01_quick_start.md)|
|-|Installation and Deployment|`02_installation_guide.md`|Describes how to install dependencies, compile, and deploy Faiss NPU.|[Installation and Deployment](./02_installation_guide.md)|
|-|FAQ|`03_faq.md`|Describes frequently asked questions about Faiss NPU.|[FAQ](./03_faq.md)|
|`api`|IVFPQ API|`api/ivfpq.md`|Describes the Python and C++ interfaces of the NPU IVFPQ index.|[IVFPQ API](./api/ivfpq.md)|
|`api`|IVFRaBitQ API|`api/ivfrabitq.md`|Describes the Python and C++ interfaces of the NPU IVFRaBitQ index.|[IVFRaBitQ API](./api/ivfrabitq.md)|
|`api`|Flat API|`api/flat.md`|Describes the Python and C++ interfaces of the NPU Flat index.|[Flat API](./api/flat.md)|
|`api`|BinaryFlat API|`api/binaryflat.md`|Describes the Python and C++ interfaces of the NPU BinaryFlat index.|[BinaryFlat API](./api/binaryflat.md)|
|`api`|OPQ API|`api/opq.md`|Describes the NPU OPQ training and rotation matrix interfaces.|[OPQ API](./api/opq.md)|
|`api`|CAGRA API|`api/cagra.md`|A5 CAGRA graph construction, search, and parameter constraints.|[CAGRA API](./api/cagra.md)|
|`rfc`|Technical Design RFCs|`rfc/`|Contains index and algorithm design documents.|[RFCs](../rfc/)|
|-|Contribution Guide|`CONTRIBUTING.md`|Describes how to contribute to Faiss NPU and the PR process.|[Contribution Guide](./CONTRIBUTING.md)|
|-|Disclaimer|`disclaimer.md`|Provides the disclaimer.|[Disclaimer](./disclaimer.md)|
|-|Release Notes|`release_notes_index.md`|Describes version features, version compatibility, and release information.|[Release Notes](./release_notes_index.md)|
|-|Third-Party Open Source Notice|`Third_Party_Open_Source_Software_Notice`|Lists third-party open source software, copyright notices, and license texts.|[Third-Party Open Source Notice](../Third_Party_Open_Source_Software_Notice)|
|figures|-|-|Provides the image files used by the documents in the docs directory.|[figures](./figures/)|
