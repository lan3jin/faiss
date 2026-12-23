# Faiss Ascend 镜像

> [English](./OVERVIEW.md) | 中文

## 快速参考

- Faiss Ascend 由 [MindSDK community](https://www.hiascend.com/cn/developer/software/mindsdk) 维护

- 从哪里获取帮助

    - [AscendHub 镜像仓库](https://www.hiascend.com/developer/ascendhub)
    - [Faiss Ascend 仓库](https://gitcode.com/Ascend/faiss)
    - [Faiss Ascend 文档](https://gitcode.com/Ascend/faiss/blob/main/faiss/npu/docs/zh/README.md)
    - [昇腾社区](https://www.hiascend.com)
    - [问题反馈](https://gitcode.com/Ascend/faiss/issues)

---

## Faiss Ascend

Faiss Ascend 是 Faiss 项目的一个子模块，用于在昇腾 AI 处理器上运行 Faiss 算法。它提供了 Faiss 算法的 NPU 实现，以利用昇腾 AI 处理器的高性能计算能力。

---

## 支持的 Tags 及 Dockerfile 链接

### Tag 规范

Faiss Ascend 镜像的所有 Tag 遵循以下格式：

```
<faiss版本>-<faiss-ascend版本>-<cann版本>-<芯片系列>-<操作系统>-<python版本>
```

| 字段 | 示例值 | 说明 |
|---|---|---|
| `faiss版本` | `1.13.2` | Faiss 版本号 |
| `faiss-ascend版本` | `26.3.0` | Faiss Ascend 版本号 |
| `cann版本` | `9.2.0` | CANN 版本号 |
| `芯片系列` | `a3`, `910b`, `950` | 目标昇腾芯片系列 |
| `操作系统` | `ubuntu22.04`、`openeuler24.03` | 基础操作系统 |
| `python版本` | `py3.12` | Python 版本 |

### 最新版本 Faiss Ascend 1.13.2-26.3.0

如下所示是 Faiss Ascend 最新发布的 26.3.0 版本的所有镜像，历史版本所有的 Tag 请参考 [Supported Tags](https://gitcode.com/Ascend/faiss/blob/release_v1.13.2-26.3.0/faiss/npu/docker/supported_tags.md)

| Tag | Dockerfile | 镜像内容 |
|---|---|----|
| `1.13.2-26.3.0-cann9.2.0-910b-openeuler24.03-py3.12` | [Dockerfile](https://gitcode.com/Ascend/faiss/blob/release_v1.13.2-26.3.0/faiss/npu/docker/Dockerfile.910b.openeuler) | CANN Toolkit + Faiss Ascend（Ascend 910B，openEuler 24.03） |
| `1.13.2-26.3.0-cann9.2.0-910b-ubuntu22.04-py3.12` | [Dockerfile](https://gitcode.com/Ascend/faiss/blob/release_v1.13.2-26.3.0/faiss/npu/docker/Dockerfile.910b.ubuntu) | CANN Toolkit + Faiss Ascend（Ascend 910B，Ubuntu 22.04） |
| `1.13.2-26.3.0-cann9.2.0-a3-openeuler24.03-py3.12` | [Dockerfile](https://gitcode.com/Ascend/faiss/blob/release_v1.13.2-26.3.0/faiss/npu/docker/Dockerfile.a3.openeuler) | CANN Toolkit + Faiss Ascend（Ascend A3，openEuler 24.03） |
| `1.13.2-26.3.0-cann9.2.0-a3-ubuntu22.04-py3.12` | [Dockerfile](https://gitcode.com/Ascend/faiss/blob/release_v1.13.2-26.3.0/faiss/npu/docker/Dockerfile.a3.ubuntu) | CANN Toolkit + Faiss Ascend（Ascend A3，Ubuntu 22.04） |
| `1.13.2-26.3.0-cann9.2.0-950-openeuler24.03-py3.12` | [Dockerfile](https://gitcode.com/Ascend/faiss/blob/release_v1.13.2-26.3.0/faiss/npu/docker/Dockerfile.950.openeuler) | CANN Toolkit + Faiss Ascend（Ascend 950PR，openEuler 24.03） |
| `1.13.2-26.3.0-cann9.2.0-950-ubuntu22.04-py3.12` | [Dockerfile](https://gitcode.com/Ascend/faiss/blob/release_v1.13.2-26.3.0/faiss/npu/docker/Dockerfile.950.ubuntu) | CANN Toolkit + Faiss Ascend（Ascend 950PR，Ubuntu 22.04） |

---

## 快速开始

### 前置要求（可选）

#### 安装驱动

主机上必须安装与容器内 CANN 版本兼容的昇腾 NPU 驱动。请参阅 [CANN 兼容性矩阵](https://www.hiascend.com/developer/download/compatibility) 了解驱动与 CANN 版本的对应关系。

---

### 运行 Faiss Ascend 容器

```bash
docker run \
    --name faiss_container \
    --device /dev/davinci1 \
    --device /dev/davinci_manager \
    --device /dev/devmm_svm \
    --device /dev/hisi_hdc \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
    -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    -it faiss-ascend:tag bash
```

### 如何本地构建

在 Faiss 仓库根目录执行。以下示例构建 Ascend 910B、Ubuntu 22.04 对应的镜像：

```bash
docker build \
  -f faiss/npu/docker/Dockerfile.910b.ubuntu \
  -t faiss-ascend:1.13.2-26.3.0-cann9.2.0-910b-ubuntu22.04-py3.12 \
  .
```

构建时可通过 `--build-arg` 调整以下参数：

| 构建参数 | 默认值 | 说明 |
| --- | --- | --- |
| `CANN_VERSION` | `9.2.0` | 更换版本前确认对应基础镜像 Tag 已发布，并同步更新 `-t` 中的 CANN 版本字段 |
| `FAISS_ASCEND_WHEEL_URL` | 空（自动选择） | 指定 wheel 的完整下载地址；为空时按构建架构（`uname -m`）自动选择 `aarch64` 或 `x86_64` 的 wheel |
| `FAISS_BUILD_JOBS` | `min(nproc, 32)` | 必须为正整数 |
| `FAISS_PIP_INDEX_URL` | `https://repo.huaweicloud.com/repository/pypi/simple` | Python 构建依赖下载源 |
| `FAISS_PIP_DEFAULT_TIMEOUT` | `120` | pip 网络套接字超时秒数，必须为正整数 |
| `FAISS_PIP_RETRIES` | `10` | pip 每个连接的重试次数，必须为非负整数 |

如需使用其他 CANN 版本，可通过 `CANN_VERSION` 指定。该参数只替换基础镜像 Tag 中的 CANN 版本字段，因此必须确认对应芯片、操作系统和 Python 组合的镜像已经发布，并同步修改本地镜像 Tag。以下使用当前默认版本演示参数位置：

```bash
docker build \
  --build-arg CANN_VERSION=9.2.0 \
  -f faiss/npu/docker/Dockerfile.a3.openeuler \
  -t faiss-ascend:1.13.2-26.3.0-cann9.2.0-a3-openeuler24.03-py3.12 \
  .
```

默认构建并行度为 `min(nproc, 32)`。可使用正整数 `FAISS_BUILD_JOBS` 覆盖该值：

```bash
docker build \
  --build-arg FAISS_BUILD_JOBS=16 \
  -f faiss/npu/docker/Dockerfile.910b.ubuntu \
  -t faiss-ascend:1.13.2-26.3.0-cann9.2.0-910b-ubuntu22.04-py3.12 \
  .
```

如果默认 Python 包索引访问较慢或不适用于当前网络，可覆盖索引地址、超时时间和重试次数。例如：

```bash
docker build \
  --build-arg FAISS_PIP_INDEX_URL=https://pypi.org/simple \
  --build-arg FAISS_PIP_DEFAULT_TIMEOUT=180 \
  --build-arg FAISS_PIP_RETRIES=5 \
  -f faiss/npu/docker/Dockerfile.910b.ubuntu \
  -t faiss-ascend:1.13.2-26.3.0-cann9.2.0-910b-ubuntu22.04-py3.12 \
  .
```

### 如何二次开发

```bash
# 以 Faiss Ascend 镜像为基础镜像，叠加用户软件
FROM faiss-ascend:1.13.2-26.3.0-cann9.2.0-910b-ubuntu22.04-py3.12

RUN apt update -y && \
    apt install gcc ...

...
```

## 安全风险

在运行容器时，需要注意以下安全风险：

- 使用 `root` 用户运行：容器默认以 `root` 用户身份运行，可能带来安全隐患。建议在生产环境中创建非特权用户来运行应用程序。

- 缺少 CPU 和内存资源限制：未设置资源限制可能导致容器消耗过多系统资源，影响宿主机性能。建议使用 `--cpus` 和 `--memory` 参数限制资源使用。

- 设备使用 `rwm` 权限：为 NPU 设备分配了读写和 `mknod` 权限，虽然功能运行需要，但在安全敏感环境中应谨慎评估权限范围。

## 许可证

查看这些镜像中包含的 CANN 和 Mind 系列软件的[许可证信息](https://github.com/Ascend/cann-container-image/blob/main/LICENSE)。

与所有容器镜像一样，预装软件包（Python、系统库等）可能受其自身许可证约束。
