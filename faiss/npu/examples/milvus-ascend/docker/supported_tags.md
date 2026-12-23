### Supported Tags

A full list of tags that are supported with the Milvus Atlas example image. Every image is built on the CANN 9.2.0 base image, contains the NPU operators and Milvus v2.5.19 (Knowhere v2.5.13), and is built on `aarch64` hosts. Each variant has its own self-contained Dockerfile named `Dockerfile.<chip>.<os>`.

#### Milvus 2.5.19 / CANN 9.2.0

| Tag | Dockerfile | Image Content |
|---|---|----|
| `2.5.19-cann9.2.0-910b-openeuler24.03-aarch64` | [Dockerfile](https://gitcode.com/Ascend/faiss/blob/main/faiss/npu/examples/milvus-ascend/docker/Dockerfile.910b.openeuler) | CANN Toolkit 9.2.0 + NPU operators + Milvus v2.5.19 (Atlas A2 / 910B, openEuler 24.03) |
| `2.5.19-cann9.2.0-910b-ubuntu22.04-aarch64` | [Dockerfile](https://gitcode.com/Ascend/faiss/blob/main/faiss/npu/examples/milvus-ascend/docker/Dockerfile.910b.ubuntu) | CANN Toolkit 9.2.0 + NPU operators + Milvus v2.5.19 (Atlas A2 / 910B, Ubuntu 22.04) |
| `2.5.19-cann9.2.0-a3-openeuler24.03-aarch64` | [Dockerfile](https://gitcode.com/Ascend/faiss/blob/main/faiss/npu/examples/milvus-ascend/docker/Dockerfile.a3.openeuler) | CANN Toolkit 9.2.0 + NPU operators + Milvus v2.5.19 (Atlas A3 / 910_93, openEuler 24.03) |
| `2.5.19-cann9.2.0-a3-ubuntu22.04-aarch64` | [Dockerfile](https://gitcode.com/Ascend/faiss/blob/main/faiss/npu/examples/milvus-ascend/docker/Dockerfile.a3.ubuntu) | CANN Toolkit 9.2.0 + NPU operators + Milvus v2.5.19 (Atlas A3 / 910_93, Ubuntu 22.04) |
