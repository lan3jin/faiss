# Introduction

## Faiss NPU Introduction

With the rapid development of artificial intelligence technologies, vector search has become a core technology in fields such as recommendation systems, image search, and natural language processing. Traditional CPU-based vector search often faces performance bottlenecks when handling massive amounts of data. GPU-based solutions deliver excellent performance, but they have limitations in cost and deployment in certain scenarios. Faiss NPU rises to the challenge by fully leveraging the powerful computing capability of Ascend NPUs to provide a high-performance, low-cost, and easy-to-deploy vector search solution.

This project fully retains all the features and APIs of Meta Faiss, ensuring seamless compatibility with the existing Faiss ecosystem. In addition, it uses in-house AscendC custom operators, deeply optimized for the hardware features of Ascend NPUs, to run core computation efficiently on the NPU. Whether you migrate from the CPU version or develop a new NPU application, you can enjoy a smooth experience.

### Project Features

- **Fully compatible with the original Faiss**: retains all the features and APIs of Meta Faiss for seamless migration of existing code
- **NPU hardware acceleration**: runs core computation on Ascend NPUs through AscendC custom operators, greatly improving search performance
- **Multi-platform support**: supports the aarch64 and x86_64 architectures, and is compatible with the Ascend A2/A3/A5 chip series
- **Rich index types**: supports Flat, BinaryFlat (binary Hamming search), IVFPQ, IVFRaBitQ, CAGRA and other indexes, as well as the OPQ pre-transform, to meet the needs of different scenarios
- **Massive data processing**: supports vector search at the scale of hundreds of millions of vectors, suitable for large-scale vector search scenarios

### Core Capabilities

Faiss is a library for efficient similarity search and clustering of dense vectors, containing algorithms for searching sets of vectors of any size. Building on all the features of the original Faiss, this project is deeply optimized for Ascend NPUs:

- Use AscendC custom operators to implement core distance computation (inner product, L2 distance, and so on)
- Support Float16 computation to improve performance while maintaining accuracy
- Provide NPU resource management and memory optimization mechanisms
- Support batch search and paginated search to optimize large-scale data processing

## Software Architecture

Faiss NPU adopts an architecture design similar to that of the GPU version:

```
┌─────────────────────────────────────────┐
│          Faiss API Layer                │
│  (IndexFlat, IndexIVF, IndexHNSW, ...)  │
└─────────────────┬───────────────────────┘
                  │
    ┌─────────────┼─────────────┐
    │             │             │
┌───▼────┐    ┌───▼────┐    ┌───▼────┐
│ CPU    │    │ GPU    │    │ NPU    │
│ Impl   │    │ Impl   │    │ Impl   │
└────────┘    └────────┘    └───┬────┘
                                │
                       ┌────────▼────────┐
                       │   AscendC Ops   │
                       └─────────────────┘
```

## Supported Hardware and OS

The following table lists the verified hardware and OS combinations. Faiss NPU is not limited to these combinations. Other Ascend hardware and OSs may also be supported, but they have not been fully verified. Therefore, rely on the results of actual testing.

| Product Series | Product Model | Verified OS Versions (64-bit only) |
|--|--|--|
| Atlas A2 products | Atlas 800I A2 | Ubuntu 22.04, openEuler 24.03 |
| Atlas A3 products | Atlas 800I A3 | Ubuntu 22.04, openEuler 24.03 |
| Ascend 950PR products | Atlas 350 accelerator cards | Ubuntu 22.04, openEuler 24.03 |
