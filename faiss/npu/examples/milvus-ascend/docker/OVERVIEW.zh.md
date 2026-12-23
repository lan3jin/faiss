# Milvus 镜像

> [English](./OVERVIEW.md) | 中文

## 快速参考

- 本页面提供两类 Milvus 镜像，均运行 Milvus v2.5.19 并提供 NPU 检索能力：`v2.5.19-ascend-arm`（Index SDK 算子）与 `2.5.19-cann9.2.0-<芯片系列>-<操作系统>-aarch64`（faiss-npu 后端算子，4 个变体）。两类镜像算子来源不同，使用方式互不通用，运行步骤分别见“运行 Milvus 容器”对应的两个小节

- 从哪里获取帮助

    - [AscendHub 镜像仓库](https://www.hiascend.com/developer/ascendhub)
    - [Faiss Ascend 仓库](https://gitcode.com/Ascend/faiss)
    - [示例说明](https://gitcode.com/Ascend/faiss/blob/main/faiss/npu/examples/milvus-ascend/README.md)
    - [昇腾社区](https://www.hiascend.com)
    - [问题反馈](https://gitcode.com/Ascend/faiss/issues)

---

## 镜像简介

| 镜像 | NPU 算子 | 支持芯片 | 特点 |
|---|---|---|---|
| `v2.5.19-ascend-arm` | Index SDK 7.2.RC1 | 310P | 提供运行 Index SDK 和 Milvus 服务的基础环境；etcd、minio 等依赖与算子需按步骤手动准备 |
| `2.5.19-cann9.2.0-<芯片系列>-<操作系统>-aarch64` | faiss-npu 后端算子 | A2/A3 | 基于 [Faiss Ascend 仓库](https://gitcode.com/Ascend/faiss)中的 `faiss/npu/examples/milvus-ascend` 示例构建；算子已在镜像内编译完成，内置嵌入式 etcd，容器启动即自动运行带 `ASCEND_FLAT` 索引的 Milvus standalone 服务并执行 flat 检索 demo，开箱即用 |

faiss-npu 算子版镜像的构建阶段在 CANN 9.2.0 基础镜像中完成示例的全部准备与编译步骤：

1. `prepare.sh`：拉取 `versions.env` 固定版本的 Milvus v2.5.19 与 Knowhere v2.5.13 源码，并应用示例自带的 5 个补丁。
2. `build.sh ops`：按 `COMPUTE_UNIT` 指定的目标芯片编译 Faiss NPU 算子，并安装到 `$WORK_ROOT/install/faiss-npu-opp`。
3. `build.sh milvus`：编译启用 `ASCEND_FLAT` 索引的 Milvus。

容器启动后，入口脚本 `docker/entrypoint.sh` 启动 Milvus standalone 服务并等待 healthz 就绪，随后执行 flat 检索 demo（对比 CPU `FLAT` 与 `ASCEND_FLAT`），最后保持容器运行。设置 `RUN_DEMO=0` 可跳过 demo。

镜像保留了完整的 CANN 工具链、源码与构建树，可在容器内重新执行 `./build.sh ops|milvus review.env` 进行二次开发，因此镜像体积较大。源码与构建产物位于 `/workspace/milvus-ascend`（`WORK_ROOT`），示例目录位于 `/opt/faiss/faiss/npu/examples/milvus-ascend`。

---

## 支持的 Tags 及 Dockerfile 链接

### Tag 规范

Milvus 镜像的 Tag 遵循以下格式：

```
<milvus版本>-cann<cann版本>-<芯片系列>-<操作系统>-<架构>
```

| 字段 | 示例值 | 说明 |
|---|---|---|
| `milvus版本` | `2.5.19` | Milvus 版本号 |
| `cann版本` | `9.2.0` | CANN 版本号，与 `faiss/npu/docker` 保持一致 |
| `芯片系列` | `910b`, `a3` | 目标昇腾芯片系列，由 Dockerfile 决定 |
| `操作系统` | `ubuntu22.04`、`openeuler24.03` | 基础操作系统 |
| `架构` | `aarch64` | 仅支持 `aarch64` |

Index SDK 算子版镜像 Tag 为 `v2.5.19-ascend-arm`，由 AscendHub 发布，无本地 Dockerfile。

### 镜像列表

| Tag | Dockerfile | 镜像内容 |
|---|---|---|
| `2.5.19-cann9.2.0-910b-openeuler24.03-aarch64` | [Dockerfile](https://gitcode.com/Ascend/faiss/blob/main/faiss/npu/examples/milvus-ascend/docker/Dockerfile.910b.openeuler) | CANN Toolkit 9.2.0 + NPU 算子 + Milvus v2.5.19（Ascend A2 / 910B，openEuler 24.03） |
| `2.5.19-cann9.2.0-910b-ubuntu22.04-aarch64` | [Dockerfile](https://gitcode.com/Ascend/faiss/blob/main/faiss/npu/examples/milvus-ascend/docker/Dockerfile.910b.ubuntu) | CANN Toolkit 9.2.0 + NPU 算子 + Milvus v2.5.19（Ascend A2 / 910B，Ubuntu 22.04） |
| `2.5.19-cann9.2.0-a3-openeuler24.03-aarch64` | [Dockerfile](https://gitcode.com/Ascend/faiss/blob/main/faiss/npu/examples/milvus-ascend/docker/Dockerfile.a3.openeuler) | CANN Toolkit 9.2.0 + NPU 算子 + Milvus v2.5.19（Ascend A3 / 910_93，openEuler 24.03） |
| `2.5.19-cann9.2.0-a3-ubuntu22.04-aarch64` | [Dockerfile](https://gitcode.com/Ascend/faiss/blob/main/faiss/npu/examples/milvus-ascend/docker/Dockerfile.a3.ubuntu) | CANN Toolkit 9.2.0 + NPU 算子 + Milvus v2.5.19（Ascend A3 / 910_93，Ubuntu 22.04） |
| `v2.5.19-ascend-arm` | —（AscendHub 发布） | CANN 8.3.RC2 + Index SDK 7.2.RC1 + Milvus v2.5.19（Atlas 300I Duo，aarch64） |

`910b` 变体的算子按 `ascend910b` 编译，`a3` 变体按 `ascend910_93` 编译；Milvus、Knowhere 等源码版本由示例目录下的 `versions.env` 固定。

---

## 快速开始

### 前置要求

- 物理机已安装 Docker。

- 物理机上有与所选镜像配套的昇腾 NPU 芯片。

- NPU 驱动与镜像内 CANN 版本兼容：faiss-npu 算子版请参阅 [CANN 兼容性矩阵](https://www.hiascend.com/developer/download/compatibility)；Index SDK 算子版（HDK 24.1.rc2.3）配套的驱动与固件安装指南：

    - Atlas 800I A2推理产品：《Atlas A2 中心推理和训练硬件 24.1.RC3 NPU驱动和固件安装指南 04》中的“[物理机安装与卸载](https://support.huawei.com/enterprise/zh/doc/EDOC1100422574/b1977c97?idPath=23710424%7C251366513%7C254884019%7C261408772%7C252764743)”章节。
    - Atlas 800I A3推理产品：《Atlas A3 中心推理和训练硬件 24.1.RC3 NPU驱动和固件安装指南 05》中的“[物理机安装与卸载](https://support.huawei.com/enterprise/zh/doc/EDOC1100430867/906e964a?idPath=23710424%7C251366513%7C254884019%7C261408772%7C252764743)”章节。
    - Ascend 310p推理产品：《Atlas 300I 推理卡 24.1.RC2 NPU驱动和固件安装指南（型号 3010）06》中的“[物理机安装与卸载](https://support.huawei.com/enterprise/zh/doc/EDOC1100388848/b1977c97?idPath=23710424%7C251366513%7C254884019%7C261408772%7C252764743)”章节。

- 如果容器以普通用户 HwHiAiUser 运行，物理机安装驱动时需添加 `--install-for-all` 选项。

---

### 运行 Milvus 容器（faiss-npu 算子版）

以 910B / openEuler 24.03 变体为例（其他变体替换镜像 Tag 即可）：

```bash
docker run -d \
    --name milvus_ascend \
    --network host \
    --device /dev/davinci0 \
    --device /dev/davinci_manager \
    --device /dev/devmm_svm \
    --device /dev/hisi_hdc \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
    -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    milvus:2.5.19-cann9.2.0-910b-openeuler24.03-aarch64
```

说明：

- 必须使用 `--network host`。Milvus gRPC（19530）与嵌入式 etcd 只绑定 `127.0.0.1`，host 网络下宿主机上的客户端可以直接访问 `127.0.0.1:19530`。运行前请确认宿主机的 19530、9091、2379、2380 端口未被占用；若 etcd 端口冲突，追加 `-e ETCD_CLIENT_PORT=12379 -e ETCD_PEER_PORT=12380` 更换端口。

- 容器启动后无需任何手动配置：入口脚本自动启动 Milvus standalone 服务（内置嵌入式 etcd，无需外挂 etcd、minio）、等待 healthz 就绪，随后执行 flat 检索 demo。只启动服务不执行 demo 时，追加 `-e RUN_DEMO=0`。

- 可选：挂载数据卷，在容器重建后保留 Milvus 数据（etcd、本地存储与日志）：追加 `-v milvus-ascend-data:/workspace/milvus-ascend/run`。

通过日志查看启动进度与 demo 结果：

```bash
docker logs -f milvus_ascend
```

依次出现以下日志即验证通过：

1. `服务已启动：PID=...`，随后 `[entrypoint] Milvus 已就绪：gRPC=127.0.0.1:19530...` —— 服务就绪（通常 1 分钟内）。
2. demo 输出 `READY metric=... index=FLAT/ASCEND_FLAT ...` —— CPU 与 NPU 两组索引分别就绪。
3. demo 输出 `PERF metric=...` 与 `all_repeat_top10_overlap=1.000000` —— NPU 检索结果与 CPU 完全一致，demo 跑完并输出 `执行边界`。

容器内常用操作：

```bash
# 查看服务状态
docker exec milvus_ascend ./service.sh status review.env

# 重新执行 flat 检索 demo（可附加 demo 参数，例如 -rows 20000）
docker exec milvus_ascend ./run_demo.sh --env review.env

# 查看 Milvus 服务日志
docker exec milvus_ascend tail -n 100 /workspace/milvus-ascend/run/native/milvus.log
```

`docker exec` 的工作目录为镜像的 `WORKDIR`（示例目录），可直接执行示例脚本。若容器异常退出后遗留了 `milvus.pid`，`service.sh start` 会拒绝重复启动，请按[示例说明](https://gitcode.com/Ascend/faiss/blob/main/faiss/npu/examples/milvus-ascend/README.md)人工核对进程后再启动。

停止容器时请预留足够时间让 Milvus 退出：

```bash
docker stop -t 90 milvus_ascend
```

---

### 运行 Milvus 容器（Index SDK 算子版）

适用 Tag：`v2.5.19-ascend-arm`。该镜像不内置 etcd、minio 与算子（算子需按 Index SDK 文档生成），按以下步骤运行。

#### 1. 运行容器

【方式一】Ascend Docker Runtime 启动。如果尚未安装 Ascend Docker Runtime，请先[获取安装包](https://gitee.com/ascend/mind-cluster/releases)，并参考 [Ascend Docker Runtime 安装部署](https://www.hiascend.com/document/detail/zh/mindx-dl/600/clusterscheduling/clusterschedulingig/clusterschedulingig/dlug_installation_017.html)指南完成安装。

```bash
docker run -u <user> -e ASCEND_VISIBLE_DEVICES=0 -itd --name=milvus-standalone-ascend --network=milvus \
 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
 -v /etc/ascend_install.info:/etc/ascend_install.info \
 -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
 --publish=0.0.0.0:19666:19666 \
 <镜像名称>:<镜像tag>
```

【方式二】手动挂载设备启动。通过 `--device` 参数将宿主机的设备文件映射到容器：`/dev/davinci` 为 NPU 加速卡（按需挂载），`/dev/davinci_manager`、`/dev/hisi_hdc`、`/dev/devmm_svm` 为 NPU 管理设备（全部挂载）；`/dev/davinci0` 表示挂载 0 号设备。

```bash
docker run -u <user> -itd --name=milvus-standalone-ascend --network=milvus \
 --device=/dev/davinci_manager \
 --device=/dev/hisi_hdc \
 --device=/dev/devmm_svm \
 --device=/dev/davinci0 \
 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
 -v /etc/ascend_install.info:/etc/ascend_install.info \
 -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
 --publish=0.0.0.0:19666:19666 \
 <镜像名称>:<镜像tag>
```

**关键参数解释**：

- `<user>`：容器运行用户，可配置为 root 或 HwHiAiUser；不配置默认使用 root。建议以普通用户 HwHiAiUser 运行，降低容器运行相关安全风险。

- `<镜像名称>:<镜像tag>`：从 AscendHub 网上拉取镜像后的镜像 ID，可通过以下命令查询获取：

    ```bash
    docker images | grep milvus
    ```

#### 2. 启动 etcd、minio 服务

```bash
# 首先下载配置文件:
wget https://github.com/milvus-io/milvus/releases/download/v2.5.19/milvus-standalone-docker-compose.yml -O docker-compose.yml
# 由于一会要手动启动 milvus，在这里先删除 docker-compose.yml 文件中 milvus-standalone 的相关部分，然后执行:
docker-compose up -d
```

#### 3. 进入容器并检查驱动

```bash
docker exec -it milvus-standalone-ascend bash
npu-smi info
```

#### 4. 设置环境变量

在容器里面的 `/home/milvus` 目录下执行：

```bash
cd /home/milvus
source env.sh
```

#### 5. 配置 milvus.yaml

编辑容器内的 `/home/milvus/config/milvus.yaml`：

```yaml
etcd:
 endpoints: milvus-etcd:2379  # 根据 docker-compose.yml 中 etcd 服务名进行修改

minio:
 address: milvus-minio       # 根据 docker-compose.yml 中 minio 服务名进行修改
 port: 9000

proxy:
 port: 19666                 # 启动容器时映射的端口
```

#### 6. 生成算子并启动 Milvus

参考[此文档](https://www.hiascend.com/document/detail/zh/mindsdk/72rc1/indexn/indexug/mxindexfrug_0014.html)生成并配置算子路径后，启动 milvus 服务：

```bash
cd /home/milvus
./bin/milvus run standalone
```

#### 错误处理

若镜像中生成算子时报错：PATH is invalid when executing the cmd python3-config --prefix，执行：

```bash
ln -s /usr/local/python3.11.13/bin/python3.11-config /usr/local/python3.11.13/bin/python3-config
```

---

### 如何本地构建

仅 faiss-npu 算子版提供 Dockerfile。构建要求：Linux `aarch64` 主机（不支持 x86_64）、Docker 23 及以上版本（默认启用 BuildKit）、建议预留 64 GB 以上可用磁盘、可联网访问 GitHub（Milvus / Knowhere 源码）、Milvus 的 Conan 远端（`milvus01.jfrog.io`）以及 Go、Rust、Conan 的下载站点。

在 Faiss 仓库根目录执行，以下示例构建 910B / Ubuntu 22.04 变体：

```bash
docker build \
  -f faiss/npu/examples/milvus-ascend/docker/Dockerfile.910b.ubuntu \
  -t milvus:2.5.19-cann9.2.0-910b-ubuntu22.04-aarch64 \
  .
```

构建其他变体时，相应地更换 `-f` 指定的 Dockerfile 与镜像 Tag。

构建时可通过 `--build-arg` 调整以下参数：

| 构建参数 | 默认值 | 说明 |
| --- | --- | --- |
| `CANN_VERSION` | `9.2.0` | 基础镜像的 CANN 版本，基础镜像为 `cann:<版本>-<芯片系列>-<操作系统>-py3.12`，更换前确认对应 Tag 已发布 |
| `GO_VERSION` | `1.24.6` | Go 版本；`build.sh` 会校验该版本，须与 `versions.env` 一致 |
| `RUST_VERSION` | `1.83.0` | Rust 工具链版本 |
| `CONAN_VERSION` | `1.64.1` | Conan 版本 |
| `CMAKE_VERSION` | `3.31.6` | 仅 Ubuntu 变体使用：通过 pip 安装的 CMake 版本；apt 自带的 CMake 3.22 低于 Knowhere 要求的 3.26.4。openEuler 变体使用 dnf 安装的 CMake |
| `BUILD_JOBS` | `16` | 构建并行度，必须是 8-32 的整数 |
| `COMPUTE_UNIT` | `910b` 变体为 `ascend910b`，`a3` 变体为 `ascend910_93` | 算子编译目标芯片；必须与基础镜像的芯片系列一致，通常无需覆盖 |
| `PIP_INDEX_URL` | `https://repo.huaweicloud.com/repository/pypi/simple` | pip 下载源，用于安装 Conan（Ubuntu 变体还用于安装 CMake） |
| `GO_DOWNLOAD_URL` | `https://golang.google.cn/dl/go1.24.6.linux-arm64.tar.gz` | Go 压缩包（linux-arm64）下载地址 |
| `RUSTUP_DIST_SERVER` | `https://rsproxy.cn` | Rust 工具链下载服务器；官方地址为 `https://static.rust-lang.org` |
| `RUSTUP_UPDATE_ROOT` | `https://rsproxy.cn/rustup` | rustup-init 下载地址；官方地址为 `https://static.rust-lang.org/rustup` |
| `CARGO_REGISTRY` | `sparse+https://rsproxy.cn/index/` | crates 稀疏索引镜像，写入镜像内 `/root/.cargo/config.toml` 用于替换 crates.io；官方地址为 `sparse+https://index.crates.io/` |
| `MILVUS_REPO_URL` | 空（使用 `versions.env` 中的地址） | 覆盖 Milvus 源码仓库地址，用于镜像站 |
| `KNOWHERE_REPO_URL` | 空（使用 `versions.env` 中的地址） | 覆盖 Knowhere 源码仓库地址，用于镜像站 |
| `MILVUS_PROTO_REPO_URL` | 空（使用 `https://github.com/milvus-io/milvus-proto.git`） | 覆盖 Milvus 构建脚本写死为 GitHub 地址的 milvus-proto 仓库；镜像站须提供与 Milvus 版本对应的 tag（如 `v2.5.19`） |

通过镜像站拉取 Milvus 与 Knowhere 源码的示例：

```bash
docker build \
  --build-arg MILVUS_REPO_URL=https://<mirror-host>/milvus-io/milvus.git \
  --build-arg KNOWHERE_REPO_URL=https://<mirror-host>/zilliztech/knowhere.git \
  -f faiss/npu/examples/milvus-ascend/docker/Dockerfile.910b.ubuntu \
  -t milvus:2.5.19-cann9.2.0-910b-ubuntu22.04-aarch64 \
  .
```

以上构建参数对 4 个 Dockerfile 同样适用。

### 如何二次开发

faiss-npu 算子版镜像保留了源码、构建树和工具链。进入运行中的容器修改源码后重新构建：

```bash
docker exec -it milvus_ascend bash
./build.sh milvus review.env
./service.sh stop review.env && ./service.sh start review.env
```

重新构建算子（`./build.sh ops review.env`）前，需要在 `review.env` 中更换 `CUSTOM_OPP_ROOT`，脚本不会覆盖已有安装。

也可以在本镜像的基础上叠加软件：

```dockerfile
FROM milvus:2.5.19-cann9.2.0-910b-ubuntu22.04-aarch64

RUN apt-get update && apt-get install -y <package>
```

基于 openEuler 变体叠加软件时，改用 `dnf install -y <package>`。

## 安全风险

在运行容器时，需要注意以下安全风险：

- 使用 `root` 用户运行：容器默认以 `root` 用户身份运行，可能带来安全隐患。建议在生产环境中创建非特权用户来运行应用程序。

- 使用主机网络：`--network host` 使容器与宿主机共享网络命名空间；Milvus metrics 端口（9091）监听所有接口，请按现有网络策略限制访问，仅在可信隔离主机上运行。

- 缺少 CPU 和内存资源限制：未设置资源限制可能导致容器消耗过多系统资源，影响宿主机性能。建议使用 `--cpus` 和 `--memory` 参数限制资源使用。

- 设备使用 `rwm` 权限：为 NPU 设备分配了读写和 `mknod` 权限，虽然功能运行需要，但在安全敏感环境中应谨慎评估权限范围。

## 许可证

查看这些镜像中包含的 CANN 和 Mind 系列软件的[许可证信息](https://github.com/Ascend/cann-container-image/blob/main/LICENSE)。

镜像中的 Milvus 与 Knowhere 源码及二进制分别遵循其各自的许可证；Faiss Ascend 示例代码遵循 MIT 许可证。与所有容器镜像一样，预装软件包（Python、系统库等）可能受其自身许可证约束。
