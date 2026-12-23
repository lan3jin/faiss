# 安装部署

本文档介绍 Faiss NPU 的安装部署，涵盖依赖准备、离线安装、镜像安装、源码安装三种方式以及升级和卸载操作，适用于需要在昇腾 NPU 环境部署 Faiss NPU 的开发者。

## 安装说明

Faiss NPU 当前支持[离线安装](#离线安装)、[镜像安装](#镜像安装)和[源码安装](#源码安装)三种方式。

采用源码安装或离线安装前，请首先完成[安装依赖说明](#安装依赖说明)中的依赖部署。

升级请参见[升级](#升级)，卸载请参见[卸载](#卸载)。

## 安装依赖说明

### 查询芯片类型

参考《[CANN 快速安装](https://www.hiascend.com/cann/download)》页面中的“我不知道硬件信息”进行芯片类型查询，查询结果为 A2、A3 或 A5 等芯片类型，后续安装和编译请以该查询结果为准。

### 安装 NPU 驱动固件和 CANN

Faiss NPU 项目依赖 NPU 驱动固件和 CANN 环境。首先请确保环境中存在 NPU 设备，根据上一步查询到的芯片类型，参考《[CANN 快速安装](https://www.hiascend.com/cann/download)》选择对应驱动版本安装昇腾 NPU 驱动固件，并安装 CANN 软件包（包含 Toolkit 和 Ops 包），或直接拉取 [CANN 镜像](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884)。

> [!NOTE]
> CANN 版本需 >= 9.0.0。

### 安装其他依赖

#### 其他依赖

| 依赖名称 | 版本建议 | 获取建议 |
| -- | -- | -- |
| gcc | >=7.5.0 | 建议通过包管理安装，安装命令参考如下。<br>Ubuntu：`apt-get install -y gcc g++`<br>openEuler：`yum install -y gcc gcc-c++` |
| CMake | >=3.24.0 | 建议通过包管理安装，安装命令参考如下。<br>Ubuntu：`apt-get install -y cmake`<br>openEuler：`yum install -y cmake`<br>若包管理中的版本不符合最低版本要求，可参考下文通过源码方式安装。|
| Python | >=3.9 | 建议通过包管理安装，安装命令参考如下。<br>Ubuntu：`apt-get install -y python3 python3-dev`<br>openEuler：`yum install -y python3 python3-devel` |
| swig | 无 | 建议通过包管理安装，安装命令参考如下。<br>Ubuntu：`apt-get install -y swig`<br>openEuler：`yum install -y swig` |
| gawk | 无 | 建议通过包管理安装，安装命令参考如下。<br>Ubuntu：`apt-get install -y gawk`<br>openEuler：`yum install -y gawk` |
| OpenBLAS | 无 | 建议通过包管理安装，安装命令参考如下。<br>Ubuntu：`apt-get install -y libopenblas-dev libopenblas0`<br>openEuler：`yum install -y openblas openblas-devel` |

若系统 CMake 版本低于 3.24.0，可参考如下命令通过源码方式安装 CMake 3.26.4：

```bash
# 根据 uname -m 的结果选择 aarch64 或 x86_64
ARCH=$(uname -m)
case "${ARCH}" in
    aarch64|x86_64) ;;
    *) echo "Unsupported architecture: ${ARCH}" >&2; exit 1 ;;
esac
wget "https://github.com/Kitware/CMake/releases/download/v3.26.4/cmake-3.26.4-linux-${ARCH}.tar.gz"
tar -xzf "cmake-3.26.4-linux-${ARCH}.tar.gz" -C /usr/local/
ln -sf "/usr/local/cmake-3.26.4-linux-${ARCH}/bin/cmake" /usr/local/bin/cmake
ln -sf "/usr/local/cmake-3.26.4-linux-${ARCH}/bin/ctest" /usr/local/bin/ctest
hash -r
```

#### Python 依赖

Python 安装好后，pip 所需依赖名称、对应版本及获取建议请参见下表：

| 依赖名称 | 版本建议 | 获取建议 |
| -- | -- | -- |
| numpy | >=1.19.2 | 安装命令参考如下。<br>`pip3 install "numpy>=1.19.2"`<br>使用时 numpy 版本需与已安装的 Python 版本配套使用。 |
| packaging | 无 | 安装命令参考如下。<br>`pip3 install packaging` |
| setuptools | 无 | 安装命令参考如下。<br>`pip3 install setuptools` |

## 安装方式

### 离线安装

请根据目标环境是否能访问华为云制品仓库，选择以下一种方式安装：

1. **通过网页下载 whl 后安装**：在联网设备打开[华为云 Ascend PyPI 仓库](https://mirror-centralrepo.devcloud.cn-north-4.huaweicloud.com/artifactory/api/pypi/ascend-pypi)，依次进入 `faiss-ascend/` 和所需版本目录（例如 `1.13.2/`），下载 `faiss_ascend-*.whl`，再将文件传输到目标环境。安装命令见下文。
2. **通过 pip 从镜像源直接安装**：在可访问镜像源的目标环境执行以下命令。示例安装 `1.13.2` 版本；如需其他版本，请替换版本号。

    ```bash
    pip3 install -i "https://mirror-centralrepo.devcloud.cn-north-4.huaweicloud.com/artifactory/api/pypi/ascend-pypi/simple" "faiss-ascend==1.13.2"
    ```

**安装须知**

- 算子 run 包已内嵌在 whl 包中，安装 whl 后首次 `import faiss` 时会自动安装算子并配置环境变量，无需单独获取和安装算子包。
- 若目标环境中已安装 `faiss-cpu`，请先卸载后再安装本包，二者不能共存。

**安装步骤**

1. 选择网页下载方式时，按照[安装依赖说明](#安装依赖说明)准备依赖，再进入目标环境中 whl 包所在目录并安装。通过 pip 从镜像源直接安装的用户可跳至步骤 2。

    ```bash
    # 如果已安装 faiss-cpu，先卸载（二者不能共存）
    pip3 uninstall -y faiss-cpu
    # 首次安装
    pip3 install --no-index --no-deps faiss_ascend-*.whl
    # 如需重新安装 faiss-ascend，先删除旧算子目录，再覆盖安装
    # （否则 import faiss 检测到算子已安装会跳过自动安装，仍使用旧算子）
    rm -rf ${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math
    pip3 install --force-reinstall --no-index --no-deps faiss_ascend-*.whl
    ```

2. 验证安装。两种安装方式均适用。

    在新 shell 中执行 `import faiss` 前，需要在同一 shell 中加载 CANN 运行环境，并选择已安装 wheel 的 Python 环境。例如：

    ```bash
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    # 使用自定义 Python 时，选择对应的 bin 目录（示例路径）。
    # export PATH=/usr/local/python3.12.15/bin:$PATH
    python3 -c "import faiss; print('version:', faiss.__version__); print('path   :', faiss.__file__)"
    ```

    请按实际安装位置调整路径。若提示缺少 `libascendcl.so`，请检查 CANN 运行库的安装和环境配置。`faiss_npu_math/op_api/lib` 目录存放的是 Faiss 自定义算子库。

    若打印的 `path` 不是目标环境的 site-packages，说明系统 site-packages 被写进了 `PYTHONPATH`，
    其优先级高于当前虚拟环境。先打印 `sys.path` 定位冲突项：

    ```bash
    python3 -c "import sys; print('\n'.join(sys.path))"
    ```

    确认后剔除该条目（若 `PYTHONPATH` 中的其他条目都不需要，直接清空即可），再执行一次上面的验证命令。
    不要用 `/lib/python3.*/site-packages` 这类宽泛正则，它会把当前虚拟环境的路径一并删掉。

    ```bash
    # 直接清空 PYTHONPATH；若需保留其他条目，注释掉下一行并改用再下一行的写法（路径替换为上面打印出的实际条目）
    unset PYTHONPATH
    # export PYTHONPATH=$(echo "$PYTHONPATH" | tr ':' '\n' | grep -vx '/usr/local/python3.12.13/lib/python3.12/site-packages' | paste -sd: -)
    ```

    首次执行 `import faiss` 时会自动安装 NPU 算子并配置环境变量，输出包含 `NPU ops installed successfully.` 即表示安装成功。若自动安装失败，请手动执行 `faiss-install-ops` 安装算子。

### 镜像安装

请参照 [Faiss NPU 镜像仓库](https://www.hiascend.com/developer/ascendhub/detail/faiss-ascend)中的说明，完成 Faiss NPU 的容器化部署。

### 源码安装

1. 安装依赖

    ```bash
    # Ubuntu
    apt-get update
    apt-get install -y gcc g++ cmake libopenblas-dev libopenblas0 swig python3-dev gawk
    # cpack 为打包阶段 `make package` 所需（完整 CMake 发行包自带）。
    cpack --version

    # openEuler
    yum makecache
    yum install -y gcc gcc-c++ cmake openblas openblas-devel swig python3-devel gawk
    # cpack 为打包阶段 `make package` 所需（完整 CMake 发行包自带）。
    cpack --version

    # Python 依赖
    pip3 install "numpy>=1.19.2" packaging setuptools
    ```

    若 `cpack --version` 提示 command not found，说明当前 CMake 缺少打包工具：请安装完整 CMake 发行包
    （上文 `apt-get install -y cmake`、`yum install -y cmake` 安装的发行版自带 `cpack`；若按“系统 CMake 版本低于 3.24.0”
    的源码方式安装，需把 `cpack` 一并软链），具体处理见 [FAQ](./03_faq.md) 中“`make package` 阶段提示找不到 cpack”。

2. 编译源码

    > [!NOTE]
    > 1. 默认编译环境为 A2，无需额外配置。
    > 2. 若查询芯片类型结果为 A3，需先设置环境变量：`export COMPUTE_UNIT=ascend910_93`。
    > 3. 若查询芯片类型结果为 A5，需先设置环境变量：`export COMPUTE_UNIT=ascend950`。
    > 4. 构建期自动启用 **OPP 沙箱隔离**：`ops_build.sh` 会将 `ASCEND_OPP_PATH` 临时重定向到仅含内置算子的沙箱目录（`ops/build/opp_sandbox`），使外部 vendor 算子（例如更名前的旧版 faiss_npu 算子包，或其他厂商注册的同名算子）对构建不可见，避免同名算子注册冲突。沙箱不修改系统全局 `ASCEND_OPP_PATH`，也不影响其他软件包。
    > 5. 同时构建脚本会扫描 `ASCEND_OPP_PATH/vendors/` 下的 vendor 包，若发现疑似残留（存在 `*.om` 或 `libopapi.so`）会打印 `[WARN]`：构建不受影响，但**部署/运行时**旧 vendor 包可能遮蔽新装的算子包，建议清理残留目录（如 `rm -rf ${ASCEND_HOME_PATH}/opp/vendors/<冲突包名>`）后重新执行 `ops_deploy.sh`。

    ```bash
    # 获取源码
    git clone https://gitcode.com/Ascend/faiss.git
    cd faiss
    export FAISS_ROOT=$(pwd)

    # 编译算子接口
    # 若只需编译部署 ops 算子模块，则在此目录下执行 ops_deploy.sh 并跳过其他步骤
    cd ${FAISS_ROOT}/faiss/npu/ops && bash ops_build.sh

    # 编译 faiss_npu
    # 若设置 -DBUILD_SHARED_LIBS=ON，生成的 so 要添加到 LD_LIBRARY_PATH 中
    cd ${FAISS_ROOT} && mkdir -p build && cd build
    cmake .. \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF \
        -DFAISS_ENABLE_GPU=OFF \
        -DFAISS_ENABLE_NPU=ON \
        -DBUILD_TESTING=OFF
    make -j$(nproc)

    # 打包
    cd ${FAISS_ROOT}/build/faiss/python && rm -rf dist && python3 setup.py bdist_wheel
    ```

3. 安装部署

    ```bash
    # 安装 whl 包
    cd ${FAISS_ROOT}/build/faiss/python/dist
    # 如果已安装 faiss-cpu，先卸载（二者不能共存）
    pip3 uninstall -y faiss-cpu
    # 首次安装
    pip3 install --no-index --no-deps faiss_ascend-*.whl
    # 如需重新安装 faiss-ascend，先删除旧算子目录，再覆盖安装
    # （否则 import faiss 检测到算子已安装会跳过自动安装，仍使用旧算子）
    rm -rf ${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math
    pip3 install --force-reinstall --no-index --no-deps faiss_ascend-*.whl
    ```

4. 验证算子部署

    ```bash
    # 验证算子包已部署：应能看到 op_api/lib 目录及算子文件
    ls ${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math

    # 验证版本与算子部署路径：输出中应包含 NPU ops deployed at ...
    python3 -c "import faiss; print('version:', faiss.__version__)"
    ```

> [!NOTE]
> 在正确安装 CANN 的 NPU 环境下，每次 `import faiss` 时会：
>
> 1. 未安装 NPU 算子 run 包时自动安装并配置环境变量。
> 2. 未配置环境变量时自动配置以下环境变量：
>
> ```bash
> export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math/op_api/lib/:${LD_LIBRARY_PATH}
> export ASCEND_CUSTOM_OPP_PATH=${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math:${ASCEND_CUSTOM_OPP_PATH}
> ```
>
>   若未自动安装或安装失败，请手动执行 `faiss-install-ops` 或 `python3 -m faiss.npu_setup` 安装。
>
> 3. 检测到环境中仍装有 `faiss-cpu` 时，会打印冲突警告（提示先卸载 `faiss-cpu` 再重装本包），请按提示处理。
>
> 本包与 `faiss-cpu` 安装到相同的顶层 `faiss` 模块，二者不能共存。请在安装本包**之前**手动执行 `pip3 uninstall faiss-cpu` 卸载；安装本包之后再卸载会删除两包共享的文件而损坏本包，重装本包即可恢复。

## 升级

Faiss NPU 由 whl 包（`faiss-ascend`）和算子 run 包（`faiss_npu_math`）两部分组成，建议两部分同步升级，可根据实际获取方式选择使用 whl 包升级或使用源码升级。

### 使用 whl 包升级

获取新版本的 whl 包（`faiss_ascend-*.whl`）后，执行如下命令完成升级：

```bash
# 安装新版 whl 包
pip3 install --force-reinstall --no-index --no-deps faiss_ascend-*.whl

# 手动卸载旧版算子包
rm -rf ${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math

# 验证：首次 import faiss 时会自动安装 whl 内嵌的新版算子
python3 -c "import faiss; print(faiss.__version__)"
```

> [!NOTE]
> 已安装的旧版算子包不会被自动替换（`import faiss` 检测到算子已安装时会跳过自动安装），因此使用 whl 包升级时必须先手动删除旧版算子目录，新版算子才会在首次 `import faiss` 时自动安装。

### 使用源码升级

拉取最新源码后，依次完成算子部署和 whl 包编译安装：

```bash
# 1. 重新编译算子并部署（部署脚本会自动清理环境中已安装的旧版算子，再安装新版本）
cd ${FAISS_ROOT}/faiss/npu/ops && bash ops_deploy.sh

# 2. 重新编译并安装 faiss-ascend（参见"源码安装"章节）
```

升级完成后，建议重新执行 `import faiss` 验证环境变量已正确配置。

## 卸载

卸载 Faiss NPU 时，需要分别卸载 whl 包和算子 run 包。

### 卸载 whl 包

```bash
pip3 uninstall faiss-ascend
```

### 卸载算子包

直接删除算子包目录：

```bash
rm -rf ${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math
```

> [!NOTE]
> 卸载算子包后，若相关环境变量（`LD_LIBRARY_PATH`、`ASCEND_CUSTOM_OPP_PATH`）中仍包含 `faiss_npu_math` 路径，请手动清理，避免残留失效路径。
