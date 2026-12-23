# Quick Start

This tutorial uses the Flat index type as an example to help you quickly learn the basic usage of Faiss NPU with the Faiss NPU image. The image comes with the CANN environment and the Faiss NPU package, and embeds the NPU operator run package (installed automatically on the first `import faiss` in the container). To install Faiss NPU natively on the host, see the [Installation Guide](./02_installation_guide.md).

## Prerequisites

Before you start, ensure that:

- **Hardware**: Atlas 800I A2, Atlas 800I A3, or Ascend 950PR.
- **Docker**: Docker is installed and correctly configured, and the current user can run containers.
- **Ascend driver**: The Ascend driver is installed and configured (the `npu-smi info` command can query NPU information correctly).

## Step 1: Pulling the Image and Creating the Container

> **Architecture note**: The current image is a multi-architecture image that provides both **aarch64** and **x86_64** variants. `docker pull` automatically fetches the image matching the host architecture, so `--platform` is not required. Use `uname -m` to confirm the host architecture.

> **Execution location**: All commands in this step run on the **HOST** (docker is not available inside the container, and driver updates can only be done on the host).

1. **Driver self-check and device confirmation**
    - Use the `npu-smi info` command to verify the NPU driver status.
    - Check whether the driver version matches the CANN version in the image (see the [Firmware and Drivers](https://www.hiascend.com/hardware/firmware-drivers) document). If the driver version installed in the current environment is incompatible with the CANN version in the image, **update the NPU driver on the host** to the corresponding version (for guidance, see the [Driver and Firmware Installation Guide](https://www.hiascend.com/hardware/firmware-drivers)); do not continue creating the container until the driver matches.
    - Use the `ls -al /dev/davinci*` command to confirm the device files that can be mounted.

2. **Selecting the matching version**
    - Access the [Faiss NPU image repository](https://www.hiascend.com/developer/ascendhub/detail/faiss-ascend).
    - Note the differences between chip series (`910b`/`a3`/`950`), operating systems (`ubuntu22.04`/`openeuler24.03`), and Python versions. The image tag format is `<faiss_version>-<faiss-ascend_version>-<cann_version>-<chip_series>-<os>-<python_version>`.

3. **Pulling the image and creating the container**
    ```bash
    # Pull the image (910b + ubuntu22.04 + faiss-ascend:1.13.2-26.3.0 as an example; see the image repository page for more tags)
    docker pull swr.cn-south-1.myhuaweicloud.com/ascendhub/faiss-ascend:1.13.2-26.3.0-cann9.2.0-910b-ubuntu22.04-py3.12

    # Create the container
    # Device ids differ per machine: check with `npu-smi info` or `ls /dev/davinci*`.
    DEV_ID=$(ls /dev/davinci[0-9]* 2>/dev/null | head -1 | sed 's/.*davinci//')
    if [ -z "${DEV_ID}" ]; then
      echo "ERROR: no NPU device found. Run 'npu-smi info' or 'ls /dev/davinci*' first." >&2
      exit 1
    fi
    echo "Using /dev/davinci${DEV_ID}"
    docker run -it \
        --name test_faiss_npu \
        --device /dev/davinci${DEV_ID} \
        --device /dev/davinci_manager \
        --device /dev/devmm_svm \
        --device /dev/hisi_hdc \
        -v /home:/home \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
        -v /etc/ascend_install.info:/etc/ascend_install.info \
        -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
        swr.cn-south-1.myhuaweicloud.com/ascendhub/faiss-ascend:1.13.2-26.3.0-cann9.2.0-910b-ubuntu22.04-py3.12 \
        bash
    ```

    The device id in `--device /dev/davinci${DEV_ID}` comes from the automatic detection above; always use the device file that actually exists on your host (`npu-smi info` reports the physical NPU id, which may differ from the logical device id inside the container).

## Step 2: Running the Test Case

> **Execution location**: `git clone` runs **under `/home` on the host** (Step 1 only mounts `/home`, and the image may not have `git` or network access); `export PATH`, `cd`, and `python3` run **inside the container**.

The image comes with the Faiss NPU package and a configured `ASCEND_CUSTOM_OPP_PATH` environment variable. The operator run package is embedded in the package and installed automatically on the first `import faiss`, so no manual compilation or installation is required. Use the `faiss/npu/test/scripts/test_flat_accuracy.py` script from the source repository to run the test. This script runs the flat index separately on the CPU and the NPU and compares their accuracy. The test script is not included in the image, so obtain the source code first:

```bash
# Run under /home on the host:
git clone https://gitcode.com/Ascend/faiss.git
# Runs inside the container:
cd /home/faiss/faiss/npu/test/scripts && python3 test_flat_accuracy.py
```

The run results are as follows:

| Case | ID match (reference, default config) | Tolerance |
| --- | --- | --- |
| `flat_fp16_l2` | 96% | 0.125 |
| `flat_fp16_ip` | 94% | 0.125 |
| `flat_int8_l2` | 100% | 1.0 |
| `flat_int8_cos` | 100% | 0.0002 |

> `[WARN]` messages are expected for FP16 variants.

If the comparison results are output correctly, the test succeeds:

```bash
...
============================================================
  [PASS] All tests passed
  yyyy-mm-dd hh:mm:ss
============================================================
```
