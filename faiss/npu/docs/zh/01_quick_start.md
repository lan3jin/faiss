# 快速入门

本教程以 Flat 索引类型为例，帮助开发者通过镜像快速掌握 Faiss NPU 的基本使用方法。镜像已预装 CANN 环境和 Faiss NPU 软件包，并内嵌 NPU 算子 run 包（容器内首次 `import faiss` 时自动安装）；如需在宿主机原生安装 Faiss NPU，请参考[安装指南](./02_installation_guide.md)。

## 前置条件

开始之前请确认：

- **硬件**：Atlas 800I A2、Atlas 800I A3、Ascend 950PR。
- **Docker**：已安装并正确配置 Docker 环境，且当前用户可运行容器。
- **Ascend 驱动**：已安装并配置好 Ascend 驱动（`npu-smi info` 命令可正常查询到 NPU 信息）。

## 步骤 1：拉取镜像并创建容器

> **架构说明**：当前镜像为多架构镜像，同时提供 **aarch64** 和 **x86_64** 版本，`docker pull` 会自动拉取与宿主机架构匹配的镜像，无需指定 `--platform`。可用 `uname -m` 确认宿主机架构。
> **执行位置**：本步骤全部命令在**宿主机**执行（容器内没有 Docker 命令，驱动升级也只能在宿主机完成）。

1. **驱动自检与设备确认**
    - 使用 `npu-smi info` 命令验证 NPU 驱动状态。
    - 检查驱动版本与镜像 CANN 版本匹配性（参考《[固件与驱动](https://www.hiascend.com/hardware/firmware-drivers)》文档）。如果和当前环境安装的驱动版本不配套，请**在宿主机**更新 NPU 驱动至对应版本（NPU 驱动更新指导详见[驱动和固件安装指南](https://www.hiascend.com/hardware/firmware-drivers)）；驱动未匹配前不要继续创建容器。
    - 使用 `ls -al /dev/davinci*` 命令确认可挂载的设备文件。

2. **选择匹配版本**
    - 访问 [Faiss NPU 镜像仓](https://www.hiascend.com/developer/ascendhub/detail/faiss-ascend)。
    - 注意区分芯片系列（`910b`/`a3`/`950`）、操作系统（`ubuntu22.04`/`openeuler24.03`）和 Python 版本，镜像 Tag 格式为 `<faiss版本>-<faiss-ascend版本>-<cann版本>-<芯片系列>-<操作系统>-<python版本>`。

3. **拉取镜像并创建容器**

    ```bash
    # 拉取镜像（以 910b + ubuntu22.04 + faiss-ascend:1.13.2-26.3.0 为例，更多 Tag 请见镜像仓页面）
    docker pull swr.cn-south-1.myhuaweicloud.com/ascendhub/faiss-ascend:1.13.2-26.3.0-cann9.2.0-910b-ubuntu22.04-py3.12

    # 创建容器
    # 设备号因机器而异，请先用 `npu-smi info` 或 `ls /dev/davinci*` 确认。
    DEV_ID=$(ls /dev/davinci[0-9]* 2>/dev/null | head -1 | sed 's/.*davinci//')
    if [ -z "${DEV_ID}" ]; then
      echo "ERROR: 未检测到 NPU 设备，请先执行 npu-smi info 或 ls /dev/davinci* 确认设备存在。" >&2
      exit 1
    fi
    echo "使用 /dev/davinci${DEV_ID}"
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

    `--device /dev/davinci${DEV_ID}` 中的设备号取自上文自动探测结果，请以宿主机实际存在的设备文件为准（`npu-smi info` 显示的物理 NPU ID 可能与容器内逻辑 device 号不同）。

## 步骤 2：用例测试

> **执行位置**：`git clone` 在**宿主机 `/home` 目录下**执行（步骤 1 只挂载了 `/home`，且镜像内可能无 `git`/网络）；`export PATH`、`cd`、`python3` 在**容器内**执行。

镜像已预装 Faiss NPU 软件包并配置好 `ASCEND_CUSTOM_OPP_PATH` 环境变量，算子 run 包内嵌在软件包中，首次 `import faiss` 时会自动安装算子，无需手动编译安装。使用源码仓库中的 `faiss/npu/test/scripts/test_flat_accuracy.py` 脚本进行测试，该脚本分别调用了 CPU 和 NPU 的 Flat 索引，并比较精度。镜像中未包含测试脚本，请先获取源码：

```bash
# 宿主机 /home 目录下执行：
git clone https://gitcode.com/Ascend/faiss.git
# 容器内执行：
cd /home/faiss/faiss/npu/test/scripts && python3 test_flat_accuracy.py
```

运行结果如下：

| 用例 | ID 匹配（默认配置参考观测值） | 容差 |
| --- | --- | --- |
| `flat_fp16_l2` | 96% | 0.125 |
| `flat_fp16_ip` | 94% | 0.125 |
| `flat_int8_l2` | 100% | 1.0 |
| `flat_int8_cos` | 100% | 0.0002 |

> FP16 出现 `[WARN]` 字样属正常。

正确输出对比结果则测试成功：

```output
...
============================================================
  [PASS] 全部测试通过
  yyyy-mm-dd hh:mm:ss
============================================================
```
