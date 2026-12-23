# 版本说明

## 关键特性

1. 支持 IVFRaBitQ 索引：支持 NPU 侧训练与入库、倒排扫描与基于 RaBitQ 量化的低精度检索，支持 ID 过滤；适配 Atlas A2推理系列产品和 Atlas A3推理系列产品与 Ascend 950PR系列产品。
2. 支持 CAGRA 图索引：支持 NPU 侧 NN-Descent 构图（图初始化、邻居采样、反向边收集、候选计算、剪枝与合并）与图检索；仅支持 Ascend 950PR系列产品（单卡）。
3. 支持 BinaryFlat 索引：支持 Hamming 距离检索与浮点查询；适配 Atlas A2推理系列产品和 Atlas A3推理系列产品。
4. 支持 Flat 索引：提供 FP16（默认）/ INT8 两种存储精度与 L2 / 内积（IP）两种度量，适配 Atlas A2推理系列产品和 Atlas A3推理系列产品与 Ascend 950PR系列产品。

## 版本配套说明

### 产品版本信息

<table><tbody><tr><th class="firstcol" valign="top" width="25%"><p>产品名称</p>
</th>
<td class="cellrowborder" valign="top" width="75%"><p>Faiss NPU</p>
</td>
</tr>
<tr><th class="firstcol" valign="top" width="25%"><p>产品版本</p>
</th>
<td class="cellrowborder" valign="top" width="75%"><p>26.3.0</p>
</td>
</tr>
<tr><th class="firstcol" valign="top" width="25%"><p>版本类型</p>
</th>
<td class="cellrowborder" valign="top" width="75%"><p>Release版本</p>
</td>
</tr>
<tr><th class="firstcol" valign="top" width="25%"><p>维护周期</p>
</th>
<td class="cellrowborder" valign="top" width="75%"><p>参考<a href="https://gitcode.com/Ascend/faiss#%E7%89%88%E6%9C%AC%E7%BB%B4%E6%8A%A4%E7%AD%96%E7%95%A5">版本维护策略</a></p>
</td>
</tr>
</tbody>
</table>

### 相关产品版本配套说明

**表 1** Faiss NPU 软件版本配套表

<table><thead align="left"><tr><th class="cellrowborder" valign="top" width="25%"><p>产品名称</p>
</th>
<th class="cellrowborder" valign="top" width="75%"><p>版本</p>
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

## 版本兼容性说明

> [!NOTE]
>
> 本节表格中“/”表示不可配套，“Y”表示可配套。

**表 2** Faiss NPU 与 CANN 版本兼容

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
      <th colspan="4" style="text-align: center;">CANN 版本</th>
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

**表 3** Faiss NPU 与 Ascend HDK 版本兼容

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
      <th colspan="4" style="text-align: center;">Ascend HDK 版本</th>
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

## 版本使用注意事项

无。

## 更新说明

### 新增特性说明

**Faiss NPU**

- IVFRaBitQ 索引（NpuIndexIVFRaBitQ）：支持 NPU 侧训练与入库、倒排扫描与检索准备；支持 L2 距离 SIMT 算子与 AICPU TopK 算子；支持检索阶段的 ID 过滤；提供 Python 绑定与精度、吞吐测试脚本。
- CAGRA 图索引：支持 NPU 侧 NN-Descent 构图，包括图初始化、邻居采样与反向边收集、Local Join 候选计算、NN-Descent 更新、剪枝与合并、连通性修复等阶段；支持图检索编排与基准测试。
- BinaryFlat 索引（NpuIndexBinaryFlat）：支持 Hamming 距离检索与浮点查询；新增 `dist_binary_float` / `dist_flat_hamming` / `faiss_topk_binary_flat` 算子。
- IVFPQ 索引新增 L2 度量支持。
- ID 过滤：引入 CRoaring，新增 `IDSelectorRoaring` 选择器，配合索引检索使用。
- Ascend 950PR（A5）平台适配：Flat L2 / IP、INT8 Flat L2 / COS 新增 A5 专用算子，`FlatOpApi` 运行时按芯片型号分派算子；CAGRA 与 IVFRaBitQ 相关算子适配 A5。

### 关键特性变更

**Faiss NPU**

- 不涉及关键特性变更。

### 业务接口变更

**Faiss NPU**

- 不涉及业务接口变更。

### 已解决的问题

- 修复 Flat 索引 IP 距离在 `nq >= 256` 时查询结果被污染的问题。
- 修复空索引（`ntotal=0`）场景下 CAGRA、IVFPQ、Flat 等算法与 CPU 版本返回值不统一的问题。
- 修复非法设备号导致进程 abort 的问题，完善异常提示。
- 移除 Flat 算法未实现的 FP32 存储路径。
- 各索引类型接口异常处理对齐 faiss-cpu。

### 遗留问题

无。

## 升级影响

### 升级过程对现行系统的影响

无

### 升级后对现行系统的影响

无

## 版本配套文档

<table><thead align="left"><tr><th class="cellrowborder" valign="top" width="25%"><p>文档名称</p>
</th>
<th class="cellrowborder" valign="top" width="50%"><p>内容简介</p>
</th>
<th class="cellrowborder" valign="top" width="25%"><p>更新说明</p>
</th>
</tr>
</thead>
<tbody><tr><td class="cellrowborder" valign="top" width="25%"><p>《Faiss NPU 26.3.0 用户指南》</p>
</td>
<td class="cellrowborder" valign="top" width="50%"><p>主要包括 Faiss NPU 的简介、快速入门、安装部署、FAQ、Flat / IVFPQ / IVFRaBitQ / CAGRA / BinaryFlat / OPQ 索引 Python / C++ 接口说明以及贡献指南等其他常用内容。</p>
</td>
<td class="cellrowborder" valign="top" width="25%"><p>详见《<a href="https://gitcode.com/Ascend/faiss/blob/main/faiss/npu/docs/zh/00_introduction.md">Faiss NPU 26.3.0 用户指南</a>》。</p>
</td>
</tr>
</tbody>
</table>

## 病毒扫描结果

病毒扫描通过。

## 漏洞修补列表

无。

## 修订记录

| 文档版本 | 发布日期 | 修改说明 |
| --- | --- | --- |
| 01 | 2026-12-12 | 第一次正式发布。 |
