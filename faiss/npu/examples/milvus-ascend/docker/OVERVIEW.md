# Milvus Image

> English | [中文](./OVERVIEW.zh.md)

## Quick Reference

- This page provides two series of Milvus images, both running Milvus v2.5.19 with NPU-backed search: `v2.5.19-ascend-arm` (Index SDK operators) and `2.5.19-cann9.2.0-<chip>-<os>-aarch64` (faiss-npu backend operators, four variants). The two series differ in where the NPU operators come from and are not interchangeable; see the two "Running the Milvus Container" sections for the respective steps

- Where to get help

    - [AtlasHub Image Registry](https://www.hiascend.com/en/developer/ascendhub)
    - [Faiss Atlas Repository](https://gitcode.com/Ascend/faiss)
    - [Example README](https://gitcode.com/Ascend/faiss/blob/main/faiss/npu/examples/milvus-ascend/README.md)
    - [Atlas Community](https://www.hiascend.com)
    - [Issue Tracker](https://gitcode.com/Ascend/faiss/issues)

---

## Image Overview

| Image | NPU Operators | Supported Chips | Highlights |
|---|---|---|---|
| `v2.5.19-ascend-arm` | Index SDK 7.2.RC1 | 310P | Provides the base environment for running Index SDK and the Milvus service; etcd, MinIO, and the operators must be prepared manually |
| `2.5.19-cann9.2.0-<chip>-<os>-aarch64` | faiss-npu backend operators | A2/A3 | Built from the `faiss/npu/examples/milvus-ascend` example in the [Faiss Atlas repository](https://gitcode.com/Ascend/faiss); the operators are pre-built into the image and an embedded etcd is bundled, so one `docker run` starts a self-contained Milvus standalone service with the `ASCEND_FLAT` index and runs a flat search demo out of the box |

The build stage of the faiss-npu operator series performs all preparation and compilation inside the CANN 9.2.0 base image:

1. `prepare.sh`: fetches the Milvus v2.5.19 and Knowhere v2.5.13 sources pinned by `versions.env` and applies the five patches shipped with the example.
2. `build.sh ops`: compiles the Faiss NPU operators for the target chip given by `COMPUTE_UNIT` and installs them to `$WORK_ROOT/install/faiss-npu-opp`.
3. `build.sh milvus`: builds Milvus with the `ASCEND_FLAT` index enabled.

After the container starts, the entry script `docker/entrypoint.sh` starts the Milvus standalone service, waits for healthz, runs the flat search demo (comparing CPU `FLAT` with `ASCEND_FLAT`), and keeps the container running. Set `RUN_DEMO=0` to skip the demo.

The image keeps the full CANN toolchain, the sources, and the build tree, so `./build.sh ops|milvus review.env` can be re-run inside the container for further development; this is why the image is large. The sources and build artifacts live under `/workspace/milvus-ascend` (`WORK_ROOT`); the example directory is `/opt/faiss/faiss/npu/examples/milvus-ascend`.

---

## Supported Tags and Dockerfile Links

### Tag Specification

Tags of the Milvus image follow this format:

```
<milvus-version>-cann<cann-version>-<chip>-<os>-<arch>
```

| Field | Example Values | Description |
|---|---|---|
| `milvus-version` | `2.5.19` | Milvus version |
| `cann-version` | `9.2.0` | CANN version, kept in sync with `faiss/npu/docker` |
| `chip` | `910b`, `a3` | Target chip series, determined by the Dockerfile |
| `os` | `ubuntu22.04`, `openeuler24.03` | Base operating system |
| `arch` | `aarch64` | `aarch64` only |

The Index SDK operator image is tagged `v2.5.19-ascend-arm`; it is published on AtlasHub and has no local Dockerfile.

### Image List

| Tag | Dockerfile | Image Content |
|---|---|---|
| `2.5.19-cann9.2.0-910b-openeuler24.03-aarch64` | [Dockerfile](https://gitcode.com/Ascend/faiss/blob/main/faiss/npu/examples/milvus-ascend/docker/Dockerfile.910b.openeuler) | CANN Toolkit 9.2.0 + NPU operators + Milvus v2.5.19 (Atlas A2 / 910B, openEuler 24.03) |
| `2.5.19-cann9.2.0-910b-ubuntu22.04-aarch64` | [Dockerfile](https://gitcode.com/Ascend/faiss/blob/main/faiss/npu/examples/milvus-ascend/docker/Dockerfile.910b.ubuntu) | CANN Toolkit 9.2.0 + NPU operators + Milvus v2.5.19 (Atlas A2 / 910B, Ubuntu 22.04) |
| `2.5.19-cann9.2.0-a3-openeuler24.03-aarch64` | [Dockerfile](https://gitcode.com/Ascend/faiss/blob/main/faiss/npu/examples/milvus-ascend/docker/Dockerfile.a3.openeuler) | CANN Toolkit 9.2.0 + NPU operators + Milvus v2.5.19 (Atlas A3 / 910_93, openEuler 24.03) |
| `2.5.19-cann9.2.0-a3-ubuntu22.04-aarch64` | [Dockerfile](https://gitcode.com/Ascend/faiss/blob/main/faiss/npu/examples/milvus-ascend/docker/Dockerfile.a3.ubuntu) | CANN Toolkit 9.2.0 + NPU operators + Milvus v2.5.19 (Atlas A3 / 910_93, Ubuntu 22.04) |
| `v2.5.19-ascend-arm` | — (published on AtlasHub) | CANN 8.3.RC2 + Index SDK 7.2.RC1 + Milvus v2.5.19 (Atlas 300I Duo, aarch64) |

The operators of the `910b` variants are compiled for `ascend910b` and those of the `a3` variants for `ascend910_93`; the Milvus, Knowhere, and other source versions are pinned by `versions.env` in the example directory.

---

## Quick Start

### Prerequisites

- Docker is installed on the host.

- A matching NPU is installed on the host.

- The NPU driver is compatible with the CANN version in the image: for the faiss-npu operator series see the [CANN Compatibility Matrix](https://www.hiascend.com/en/developer/download/compatibility); for the Index SDK operator series (HDK 24.1.rc2.3), follow these driver and firmware installation guides:

    - Atlas 800I A2 inference products: the "Installing and Uninstalling on a Physical Machine" section of the *Atlas A2 Central Inference and Training Hardware 24.1.RC3 NPU Driver and Firmware Installation Guide 04* ([link](https://support.huawei.com/enterprise/zh/doc/EDOC1100422574/b1977c97?idPath=23710424%7C251366513%7C254884019%7C261408772%7C252764743)).
    - Atlas 800I A3 inference products: the "Installing and Uninstalling on a Physical Machine" section of the *Atlas A3 Central Inference and Training Hardware 24.1.RC3 NPU Driver and Firmware Installation Guide 05* ([link](https://support.huawei.com/enterprise/zh/doc/EDOC1100430867/906e964a?idPath=23710424%7C251366513%7C254884019%7C261408772%7C252764743)).
    - Atlas 310p inference products: the "Installing and Uninstalling on a Physical Machine" section of the *Atlas 300I Inference Card 24.1.RC2 NPU Driver and Firmware Installation Guide (Model 3010) 06* ([link](https://support.huawei.com/enterprise/zh/doc/EDOC1100388848/b1977c97?idPath=23710424%7C251366513%7C254884019%7C261408772%7C252764743)).

- If the container runs as the `HwHiAiUser` user, the host driver must be installed with the `--install-for-all` option.

---

### Running the Milvus Container (faiss-npu operators)

Taking the 910B / openEuler 24.03 variant as an example (for the other variants, replace the tag):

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

Notes:

- `--network host` is required. The Milvus gRPC port (19530) and the embedded etcd bind to `127.0.0.1` only, so with host networking, clients on the host can reach `127.0.0.1:19530` directly. Before starting, make sure ports 19530, 9091, 2379, and 2380 are free on the host; for etcd port conflicts, add `-e ETCD_CLIENT_PORT=12379 -e ETCD_PEER_PORT=12380` to remap them.

- No manual configuration is needed after the container starts: the entry script starts the Milvus standalone service (with the bundled embedded etcd — no external etcd or MinIO), waits for healthz, and then runs the flat search demo. To start the service without the demo, add `-e RUN_DEMO=0`.

- Optional: mount a volume to keep the Milvus data (etcd, local storage, and logs) across container re-creation by adding `-v milvus-ascend-data:/workspace/milvus-ascend/run`.

Watch the startup and the demo through the logs:

```bash
docker logs -f milvus_ascend
```

The verification is complete when the following lines appear in order:

1. `服务已启动：PID=...` followed by `[entrypoint] Milvus 已就绪：gRPC=127.0.0.1:19530...` — the service is ready (usually within 1 minute).
2. Demo output `READY metric=... index=FLAT/ASCEND_FLAT ...` — the CPU and NPU indexes are both ready.
3. Demo output `PERF metric=...` and `all_repeat_top10_overlap=1.000000` — the NPU results match the CPU results exactly, and the demo finishes with `执行边界`.

Common operations inside the container:

```bash
# Check the service status
docker exec milvus_ascend ./service.sh status review.env

# Run the flat search demo again (demo flags such as -rows 20000 can be appended)
docker exec milvus_ascend ./run_demo.sh --env review.env

# Read the Milvus service log
docker exec milvus_ascend tail -n 100 /workspace/milvus-ascend/run/native/milvus.log
```

The working directory of `docker exec` is the `WORKDIR` of the image (the example directory), so the example scripts can be run directly. If the container exits abnormally and leaves a stale `milvus.pid`, `service.sh start` refuses to start again; verify the process manually following the [example README](https://gitcode.com/Ascend/faiss/blob/main/faiss/npu/examples/milvus-ascend/README.md) before starting.

Allow enough time for Milvus to exit when stopping the container:

```bash
docker stop -t 90 milvus_ascend
```

---

### Running the Milvus Container (Index SDK operators)

Applicable tag: `v2.5.19-ascend-arm`. This image does not bundle etcd, MinIO, or the operators (they must be generated following the Index SDK documentation); run it as follows.

#### 1. Run the container

Option 1: start with Atlas Docker Runtime. If it is not installed yet, [get the package](https://gitee.com/ascend/mind-cluster/releases) and follow the [Atlas Docker Runtime installation guide](https://www.hiascend.com/document/detail/zh/mindx-dl/600/clusterscheduling/clusterschedulingig/clusterschedulingig/dlug_installation_017.html).

```bash
docker run -u <user> -e ASCEND_VISIBLE_DEVICES=0 -itd --name=milvus-standalone-ascend --network=milvus \
 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
 -v /etc/ascend_install.info:/etc/ascend_install.info \
 -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
 --publish=0.0.0.0:19666:19666 \
 <image>:<tag>
```

Option 2: start with the devices mounted manually. The `--device` flags map the host NPU devices into the container: `/dev/davinci` is the NPU accelerator card (mount as needed), while `/dev/davinci_manager`, `/dev/hisi_hdc`, and `/dev/devmm_svm` are management devices (mount all of them); `/dev/davinci0` mounts device 0.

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
 <image>:<tag>
```

**Key parameters**:

- `<user>`: the container user, either `root` or `HwHiAiUser`; it defaults to `root`. Running as the unprivileged `HwHiAiUser` user is recommended to reduce security risks.

- `<image>:<tag>`: the image pulled from AtlasHub; list it with:

    ```bash
    docker images | grep milvus
    ```

#### 2. Start the etcd and MinIO services

```bash
# Download the compose file first:
wget https://github.com/milvus-io/milvus/releases/download/v2.5.19/milvus-standalone-docker-compose.yml -O docker-compose.yml
# Milvus is started manually next, so remove the milvus-standalone section from docker-compose.yml, then run:
docker-compose up -d
```

#### 3. Enter the container and check the driver

```bash
docker exec -it milvus-standalone-ascend bash
npu-smi info
```

#### 4. Set up the environment

Inside the container, under `/home/milvus`:

```bash
cd /home/milvus
source env.sh
```

#### 5. Configure milvus.yaml

Edit `/home/milvus/config/milvus.yaml` in the container:

```yaml
etcd:
 endpoints: milvus-etcd:2379  # match the etcd service name in docker-compose.yml

minio:
 address: milvus-minio       # match the minio service name in docker-compose.yml
 port: 9000

proxy:
 port: 19666                 # the port mapped when starting the container
```

#### 6. Generate the operators and start Milvus

Generate and configure the operator path following [this document](https://www.hiascend.com/document/detail/zh/mindsdk/72rc1/indexn/indexug/mxindexfrug_0014.html), then start the Milvus service:

```bash
cd /home/milvus
./bin/milvus run standalone
```

#### Error Handling

If generating the operators inside the image fails with `PATH is invalid when executing the cmd python3-config --prefix`, run:

```bash
ln -s /usr/local/python3.11.13/bin/python3.11-config /usr/local/python3.11.13/bin/python3-config
```

---

### Building Locally

Only the faiss-npu operator series provides Dockerfiles. Build requirements: a Linux `aarch64` host (x86_64 is not supported), Docker 23 or later (BuildKit enabled by default), at least 64 GB of free disk space recommended, and network access to GitHub (Milvus / Knowhere sources), the Milvus Conan remote (`milvus01.jfrog.io`), and the download sites for Go, Rust, and Conan.

Run from the root directory of the Faiss repository; the following example builds the 910B / Ubuntu 22.04 variant:

```bash
docker build \
  -f faiss/npu/examples/milvus-ascend/docker/Dockerfile.910b.ubuntu \
  -t milvus:2.5.19-cann9.2.0-910b-ubuntu22.04-aarch64 \
  .
```

To build another variant, change `-f` and the tag accordingly.

The following parameters can be adjusted via `--build-arg` during the build:

| Build Argument | Default Value | Description |
| --- | --- | --- |
| `CANN_VERSION` | `9.2.0` | CANN version of the base image, the base image is `cann:<version>-<chip>-<os>-py3.12` — confirm the tag has been published before switching |
| `GO_VERSION` | `1.24.6` | Go version; `build.sh` verifies it and it must match `versions.env` |
| `RUST_VERSION` | `1.83.0` | Rust toolchain version |
| `CONAN_VERSION` | `1.64.1` | Conan version |
| `CMAKE_VERSION` | `3.31.6` | Used by the Ubuntu variants only: the CMake version installed via pip; the CMake 3.22 from apt is below the 3.26.4 required by Knowhere. The openEuler variants use the CMake from dnf |
| `BUILD_JOBS` | `16` | Build parallelism; must be an integer between 8 and 32 |
| `COMPUTE_UNIT` | `ascend910b` for the `910b` variants, `ascend910_93` for the `a3` variants | Target chip for the operator build; must match the chip series of the base image — normally no override needed |
| `PIP_INDEX_URL` | `https://repo.huaweicloud.com/repository/pypi/simple` | pip index used to install Conan (and CMake in the Ubuntu variants) |
| `GO_DOWNLOAD_URL` | `https://golang.google.cn/dl/go1.24.6.linux-arm64.tar.gz` | Download URL of the Go archive for linux-arm64 |
| `RUSTUP_DIST_SERVER` | `https://rsproxy.cn` | Rust toolchain download server; the official one is `https://static.rust-lang.org` |
| `RUSTUP_UPDATE_ROOT` | `https://rsproxy.cn/rustup` | rustup-init download location; the official one is `https://static.rust-lang.org/rustup` |
| `CARGO_REGISTRY` | `sparse+https://rsproxy.cn/index/` | Sparse crates index mirror written to `/root/.cargo/config.toml` in the image to replace crates.io; the official one is `sparse+https://index.crates.io/` |
| `MILVUS_REPO_URL` | Empty (uses the URL in `versions.env`) | Overrides the Milvus source repository, e.g. a mirror |
| `KNOWHERE_REPO_URL` | Empty (uses the URL in `versions.env`) | Overrides the Knowhere source repository, e.g. a mirror |
| `MILVUS_PROTO_REPO_URL` | Empty (uses `https://github.com/milvus-io/milvus-proto.git`) | Overrides the milvus-proto repository; the mirror must provide the tag matching the Milvus version (for example `v2.5.19`) |

Example of fetching the Milvus and Knowhere sources from a mirror:

```bash
docker build \
  --build-arg MILVUS_REPO_URL=https://<mirror-host>/milvus-io/milvus.git \
  --build-arg KNOWHERE_REPO_URL=https://<mirror-host>/zilliztech/knowhere.git \
  -f faiss/npu/examples/milvus-ascend/docker/Dockerfile.910b.ubuntu \
  -t milvus:2.5.19-cann9.2.0-910b-ubuntu22.04-aarch64 \
  .
```

The same build arguments apply to all four Dockerfiles.

### Development

The faiss-npu operator image keeps the sources, the build tree, and the toolchain. Enter the running container, modify the sources, and rebuild:

```bash
docker exec -it milvus_ascend bash
./build.sh milvus review.env
./service.sh stop review.env && ./service.sh start review.env
```

Before rebuilding the operators (`./build.sh ops review.env`), change `CUSTOM_OPP_ROOT` in `review.env`; the script never overwrites an existing installation.

You can also layer software on top of this image:

```dockerfile
FROM milvus:2.5.19-cann9.2.0-910b-ubuntu22.04-aarch64

RUN apt-get update && apt-get install -y <package>
```

For the openEuler variants, use `dnf install -y <package>` instead.

## Security Risks

When running the container, be aware of the following security risks:

- Running as the `root` user: The container runs as `root` by default, which can introduce security risks. In production environments, it is recommended to create a non-privileged user to run the application.

- Host networking: `--network host` shares the host network namespace with the container. The Milvus metrics port (9091) listens on all interfaces; restrict access according to your network policy and run only on a trusted, isolated host.

- Lack of CPU and memory resource limits: Not setting resource limits may cause a container to consume excessive system resources and affect host performance. It is recommended to use the `--cpus` and `--memory` parameters to limit resource usage.

- Device use with `rwm` permissions: The NPU device is assigned read, write, and `mknod` permissions. Although these are required for functionality, the scope of permissions should be carefully evaluated in security-sensitive environments.

## License

View the [license information](https://github.com/Ascend/cann-container-image/blob/main/LICENSE) for CANN and MindSeries software included in these images.

The Milvus and Knowhere sources and binaries in the images are subject to their respective licenses; the Faiss Atlas example code is licensed under the MIT License. As with all container images, the pre-installed packages (Python, system libraries, etc.) may be subject to their own licenses.
