# Release Notes

## Key Features

1. IVFRaBitQ index support: supports NPU-side training and insertion, inverted-list scanning and low-precision search based on RaBitQ quantization, and ID filtering; compatible with Atlas A2 inference series products and Atlas A3 inference series products, and Ascend 950PR series products.
2. CAGRA graph index support: supports NPU-side NN-Descent graph construction (graph initialization, neighbor sampling, reverse-edge collection, candidate computation, pruning and merging) and graph search; only supports Ascend 950PR series products (single device).
3. BinaryFlat index support: supports Hamming distance search and floating-point queries; compatible with Atlas A2 inference series products and Atlas A3 inference series products.
4. Flat index support: provides FP16 (default) / INT8 storage precisions and L2 / inner product (IP) metrics; compatible with Atlas A2 inference series products, Atlas A3 inference series products and Ascend 950PR series products.

## Version Compatibility

### Product Version Information

<table><tbody><tr><th class="firstcol" valign="top" width="25%"><p>Product Name</p>
</th>
<td class="cellrowborder" valign="top" width="75%"><p>Faiss NPU</p>
</td>
</tr>
<tr><th class="firstcol" valign="top" width="25%"><p>Product Version</p>
</th>
<td class="cellrowborder" valign="top" width="75%"><p>26.3.0</p>
</td>
</tr>
<tr><th class="firstcol" valign="top" width="25%"><p>Version Type</p>
</th>
<td class="cellrowborder" valign="top" width="75%"><p>Release version</p>
</td>
</tr>
<tr><th class="firstcol" valign="top" width="25%"><p>Maintenance Period</p>
</th>
<td class="cellrowborder" valign="top" width="75%"><p>See the <a href="https://gitcode.com/Ascend/faiss/blob/main/README_en.md#version-maintenance-policy">Version Maintenance Policy</a></p>
</td>
</tr>
</tbody>
</table>

### Related Product Version Compatibility

**Table 1** Faiss NPU software version compatibility

<table><thead align="left"><tr><th class="cellrowborder" valign="top" width="25%"><p>Product Name</p>
</th>
<th class="cellrowborder" valign="top" width="75%"><p>Version</p>
</th>
</tr>
</thead>
<tbody><tr><td class="cellrowborder" valign="top" width="25%"><p>Ascend HDK</p>
</td>
<td class="cellrowborder" valign="top" width="75%"><p>26.3.0</p>
</td>
</tr>
<tr><td class="cellrowborder" valign="top" width="25%"><p>CANN</p>
</td>
<td class="cellrowborder" valign="top" width="75%"><p>9.3.0</p>
</td>
</tr>
</tbody>
</table>

## Version Compatibility Notes

> [!NOTE]
>
> In the tables below, "/" indicates incompatible version pairs, and "Y" indicates compatible version pairs.

**Table 2** Faiss NPU and CANN version compatibility

<table style="table-layout: fixed; width: 600px; text-align:center">
  <colgroup>
    <col style="width: 120px">
    <col style="width: 120px">
    <col style="width: 120px">
    <col style="width: 120px">
    <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th rowspan="2">Faiss NPU</th>
      <th colspan="4" style="text-align: center;">CANN Version</th>
    </tr>
    <tr>
      <th>9.0.0</th>
      <th>9.1.0</th>
      <th>9.2.0</th>
      <th>9.3.0</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>26.2.0</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
    <tr>
      <td>26.3.0</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
  </tbody>
</table>

**Table 3** Faiss NPU and Ascend HDK version compatibility

<table style="table-layout: fixed; width: 600px; text-align:center">
  <colgroup>
    <col style="width: 120px">
    <col style="width: 120px">
    <col style="width: 120px">
    <col style="width: 120px">
    <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th rowspan="2">Faiss NPU</th>
      <th colspan="4" style="text-align: center;">Ascend HDK Version</th>
    </tr>
    <tr>
      <th>26.0.0</th>
      <th>26.1.0</th>
      <th>26.2.0</th>
      <th>26.3.0</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>26.2.0</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
    <tr>
      <td>26.3.0</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
  </tbody>
</table>

## Version Usage Notes

None.

## Update Description

### New Features

**Faiss NPU**

- IVFRaBitQ index (NpuIndexIVFRaBitQ): supports NPU-side training and insertion, inverted-list scanning and search preparation; supports L2 distance SIMT operators and AICPU TopK operators; supports ID filtering during search; provides Python bindings and accuracy and throughput test scripts.
- CAGRA graph index: supports NPU-side NN-Descent graph construction, covering graph initialization, neighbor sampling and reverse-edge collection, Local Join candidate computation, NN-Descent updates, pruning and merging, and connectivity repair; supports graph search orchestration and benchmarking.
- BinaryFlat index (NpuIndexBinaryFlat): supports Hamming distance search and floating-point queries; adds the `dist_binary_float` / `dist_flat_hamming` / `faiss_topk_binary_flat` operators.
- IVFPQ index adds L2 metric support.
- ID filtering: introduces CRoaring and adds the `IDSelectorRoaring` selector for use with index search.
- Ascend 950PR (A5) platform adaptation: adds A5-specific operators for Flat L2 / IP and INT8 Flat L2 / COS, with `FlatOpApi` dispatching operators by chip model at runtime; CAGRA and IVFRaBitQ related operators are adapted for A5.

### Key Feature Changes

**Faiss NPU**

- No key feature changes are involved in this version.

### Service Interface Changes

**Faiss NPU**

- No service interface changes are involved in this version.

### Resolved Issues

- Fixed the issue where Flat index IP distances were polluted when `nq >= 256`.
- Fixed the issue where, with an empty index (`ntotal=0`), algorithms such as CAGRA, IVFPQ, and Flat returned values inconsistent with the CPU version.
- Fixed the issue where an invalid device ID caused the process to abort, and improved the error message.
- Removed the unimplemented FP32 storage path of the Flat algorithm.
- Aligned exception handling of all index type interfaces with faiss-cpu.

### Known Issues

None.

## Upgrade Impact

### Impact of the Upgrade Process on the Current System

None

### Impact on the Current System After the Upgrade

None

## Version Documentation

<table><thead align="left"><tr><th class="cellrowborder" valign="top" width="25%"><p>Document Name</p>
</th>
<th class="cellrowborder" valign="top" width="50%"><p>Description</p>
</th>
<th class="cellrowborder" valign="top" width="25%"><p>Update Notes</p>
</th>
</tr>
</thead>
<tbody><tr><td class="cellrowborder" valign="top" width="25%"><p>Faiss NPU 26.3.0 User Guide</p>
</td>
<td class="cellrowborder" valign="top" width="50%"><p>Mainly covers the introduction, quick start, installation and deployment, FAQ, the Python / C++ interface descriptions of the Flat / IVFPQ / IVFRaBitQ / CAGRA / BinaryFlat / OPQ indexes, the contribution guide, and other common content of Faiss NPU.</p>
</td>
<td class="cellrowborder" valign="top" width="25%"><p>For details, see the <a href="https://gitcode.com/Ascend/faiss/blob/main/faiss/npu/docs/en/00_introduction.md">Faiss NPU 26.3.0 User Guide</a>.</p>
</td>
</tr>
</tbody>
</table>

## Virus Scan Result

The virus scan passed.

## Vulnerability Fix List

None.

## Revision History

| Document Version | Release Date | Change Description |
| --- | --- | --- |
| 01 | 2026-12-12 | First official release. |
