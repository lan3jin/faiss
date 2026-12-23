# Faiss Atlas Image

> English | [中文](./OVERVIEW.zh.md)

## Quick Reference

- Faiss Atlas is maintained by the [MindSDK community](https://www.hiascend.com/en/developer/software/mindsdk)

- Where to get help

    - [AtlasHub Image Registry](https://www.hiascend.com/en/developer/ascendhub)
    - [Faiss Atlas Repository](https://gitcode.com/Ascend/faiss)
    - [Faiss Atlas Documentation](https://gitcode.com/Ascend/faiss/blob/main/faiss/npu/docs/en/README.md)
    - [Atlas Community](https://www.hiascend.com/en)
    - [Issue Tracker](https://gitcode.com/Ascend/faiss/issues)

---

## Faiss Atlas

Faiss Atlas is a submodule of the Faiss project for running Faiss algorithms on Atlas AI Processors. It provides NPU implementations of Faiss algorithms to leverage the high-performance computing capabilities of Atlas AI Processors.

---

## Supported Tags and Dockerfile Links

### Tag Naming Rules

All tags of Faiss Atlas images follow this format:

```
<faiss_version>-<faiss-ascend_version>-<cann_version>-<chip_series>-<os>-<python_version>
```

| Field | Example Values | Description |
|---|---|---|
| `faiss_version` | `1.13.2` | Faiss version number |
| `faiss-ascend_version` | `26.3.0` | Faiss Atlas version number |
| `cann_version` | `9.2.0` | CANN version number |
| `chip_series` | `a3`, `910b`, `950` | Target Atlas chip series |
| `os` | `ubuntu22.04`, `openeuler24.03` | Base operating system |
| `python_version` | `py3.12` | Python version |

### Latest Version: Faiss Atlas 1.13.2-26.3.0

The following table lists all images of the latest released Faiss Atlas version 26.3.0. For all historical tags, see [Supported Tags](https://gitcode.com/Ascend/faiss/blob/release_v1.13.2-26.3.0/faiss/npu/docker/supported_tags.md).

| Tag | Dockerfile | Image Content |
|---|---|----|
| `1.13.2-26.3.0-cann9.2.0-910b-openeuler24.03-py3.12` | [Dockerfile](https://gitcode.com/Ascend/faiss/blob/release_v1.13.2-26.3.0/faiss/npu/docker/Dockerfile.910b.openeuler) | CANN Toolkit + Faiss Atlas (Atlas 910B, openEuler 24.03) |
| `1.13.2-26.3.0-cann9.2.0-910b-ubuntu22.04-py3.12` | [Dockerfile](https://gitcode.com/Ascend/faiss/blob/release_v1.13.2-26.3.0/faiss/npu/docker/Dockerfile.910b.ubuntu) | CANN Toolkit + Faiss Atlas (Atlas 910B, Ubuntu 22.04) |
| `1.13.2-26.3.0-cann9.2.0-a3-openeuler24.03-py3.12` | [Dockerfile](https://gitcode.com/Ascend/faiss/blob/release_v1.13.2-26.3.0/faiss/npu/docker/Dockerfile.a3.openeuler) | CANN Toolkit + Faiss Atlas (Atlas A3, openEuler 24.03) |
| `1.13.2-26.3.0-cann9.2.0-a3-ubuntu22.04-py3.12` | [Dockerfile](https://gitcode.com/Ascend/faiss/blob/release_v1.13.2-26.3.0/faiss/npu/docker/Dockerfile.a3.ubuntu) | CANN Toolkit + Faiss Atlas (Atlas A3, Ubuntu 22.04) |
| `1.13.2-26.3.0-cann9.2.0-950-openeuler24.03-py3.12` | [Dockerfile](https://gitcode.com/Ascend/faiss/blob/release_v1.13.2-26.3.0/faiss/npu/docker/Dockerfile.950.openeuler) | CANN Toolkit + Faiss Atlas (Atlas 950PR, openEuler 24.03) |
| `1.13.2-26.3.0-cann9.2.0-950-ubuntu22.04-py3.12` | [Dockerfile](https://gitcode.com/Ascend/faiss/blob/release_v1.13.2-26.3.0/faiss/npu/docker/Dockerfile.950.ubuntu) | CANN Toolkit + Faiss Atlas (Atlas 950PR, Ubuntu 22.04) |

---

## Quick Start

### Prerequisites (optional)

#### Install Driver

An Atlas NPU driver compatible with the container's CANN version must be installed on the host. See the [CANN Compatibility Matrix](https://www.hiascend.com/en/developer/download/compatibility) for driver ↔ CANN version mapping.

---

### Running a Faiss Atlas Container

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

### How to Build Locally

Run from the root directory of the Faiss repository. The following example builds the image for Atlas 910B, Ubuntu 22.04:

```bash
docker build \
  -f faiss/npu/docker/Dockerfile.910b.ubuntu \
  -t faiss-ascend:1.13.2-26.3.0-cann9.2.0-910b-ubuntu22.04-py3.12 \
  .
```

The following parameters can be adjusted via `--build-arg` during the build:

| Build Argument | Default Value | Description |
| --- | --- | --- |
| `CANN_VERSION` | `9.2.0` | Before switching versions, confirm that the corresponding base image tag has been published, and update the CANN version field in `-t` accordingly |
| `FAISS_ASCEND_WHEEL_URL` | Empty (auto-selected) | Full download URL of a wheel; when empty, the `aarch64` or `x86_64` wheel is selected from the build architecture (`uname -m`) |
| `FAISS_BUILD_JOBS` | `min(nproc, 32)` | Must be a positive integer |
| `FAISS_PIP_INDEX_URL` | `https://repo.huaweicloud.com/repository/pypi/simple` | Download source for Python build dependencies |
| `FAISS_PIP_DEFAULT_TIMEOUT` | `120` | pip network socket timeout in seconds, must be a positive integer |
| `FAISS_PIP_RETRIES` | `10` | Number of retries per pip connection, must be a non-negative integer |

To use a different CANN version, specify it via `CANN_VERSION`. This argument only replaces the CANN version field in the base image tag, so you must confirm that the image for the corresponding chip, operating system, and Python combination has been published, and update the local image tag accordingly. The following example uses the current default version to show the argument position:

```bash
docker build \
  --build-arg CANN_VERSION=9.2.0 \
  -f faiss/npu/docker/Dockerfile.a3.openeuler \
  -t faiss-ascend:1.13.2-26.3.0-cann9.2.0-a3-openeuler24.03-py3.12 \
  .
```

The default build parallelism is `min(nproc, 32)`. You can override this value with a positive integer `FAISS_BUILD_JOBS`:

```bash
docker build \
  --build-arg FAISS_BUILD_JOBS=16 \
  -f faiss/npu/docker/Dockerfile.910b.ubuntu \
  -t faiss-ascend:1.13.2-26.3.0-cann9.2.0-910b-ubuntu22.04-py3.12 \
  .
```

If the default Python package index is slow or not suitable for your network, you can override the index URL, timeout, and retry count. For example:

```bash
docker build \
  --build-arg FAISS_PIP_INDEX_URL=https://pypi.org/simple \
  --build-arg FAISS_PIP_DEFAULT_TIMEOUT=180 \
  --build-arg FAISS_PIP_RETRIES=5 \
  -f faiss/npu/docker/Dockerfile.910b.ubuntu \
  -t faiss-ascend:1.13.2-26.3.0-cann9.2.0-910b-ubuntu22.04-py3.12 \
  .
```

### Development

```bash
# Use a Faiss Atlas image as the base image and add user software on top
FROM faiss-ascend:1.13.2-26.3.0-cann9.2.0-910b-ubuntu22.04-py3.12

RUN apt update -y && \
    apt install gcc ...

...
```

## Security Risks

When running containers, be aware of the following security risks:

- Running as the `root` user: Containers run as the `root` user by default, which can introduce security risks. In production environments, it is recommended to create a non-privileged user to run the application.

- Lack of CPU and memory resource limits: Not setting resource limits may cause a container to consume excessive system resources and affect host performance. It is recommended to use the `--cpus` and `--memory` parameters to limit resource usage.

- Device use with `rwm` permissions: The NPU device is assigned read, write, and `mknod` permissions. Although these are required for functionality, the scope of permissions should be carefully evaluated in security-sensitive environments.

## License

View the [license information](https://github.com/Ascend/cann-container-image/blob/main/LICENSE) for CANN and MindSeries software included in these images.

As with all container images, the pre-installed packages (Python, system libraries, etc.) may be subject to their own licenses.
