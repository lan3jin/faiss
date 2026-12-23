# Installation and Deployment

## Installation Overview

Faiss NPU currently supports three installation methods: [offline installation](#offline-installation), [container image installation](#container-image-installation), and [source installation](#source-installation).

Before installing from source or offline, first complete the dependency deployment described in [Installation Dependencies](#installation-dependencies).

For upgrade instructions, see [Upgrade](#upgrade). For uninstall instructions, see [Uninstall](#uninstall).

## Installation Dependencies

### Identifying the Chip Type

On the [CANN Quick Installation](https://www.hiascend.com/cann/download) page, use the "I don't know the hardware information" option to identify the chip type. The query result can be a chip type such as A2, A3, or A5. Use the query result as the basis for the subsequent installation and compilation.

### Installing the NPU Driver, Firmware, and CANN

The Faiss NPU project depends on the NPU driver, firmware, and CANN environment. First ensure that NPU devices are available in your environment. Then, based on the chip type identified in the preceding step, follow the [CANN Quick Installation](https://www.hiascend.com/cann/download) guide to select the matching driver version, install the Ascend NPU driver and firmware, and install the CANN software package (including the Toolkit and Ops packages). Alternatively, you can directly pull the [CANN image](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884).

> [!NOTE]
> The CANN version must be >= 9.0.0.

### Installing Other Dependencies

#### Other Dependencies

| Dependency Name | Recommended Version | How to Obtain |
| -- | -- | -- |
| gcc | >=7.5.0 | Install through the package manager. The commands are as follows.<br>Ubuntu: `apt-get install -y gcc g++`<br>openEuler: `yum install -y gcc gcc-c++` |
| cmake | >=3.24.0 | Install through the package manager. The commands are as follows.<br>Ubuntu: `apt-get install -y cmake`<br>openEuler: `yum install -y cmake`<br>If the version provided by the package manager does not meet the minimum version requirement, install it from source with the commands described in the following text. |
| Python | >=3.9 | Install through the package manager. The commands are as follows.<br>Ubuntu: `apt-get install -y python3 python3-dev`<br>openEuler: `yum install -y python3 python3-devel` |
| swig | None | Install through the package manager. The commands are as follows.<br>Ubuntu: `apt-get install -y swig`<br>openEuler: `yum install -y swig` |
| gawk | None | Install through the package manager. The commands are as follows.<br>Ubuntu: `apt-get install -y gawk`<br>openEuler: `yum install -y gawk` |
| OpenBLAS | None | Install through the package manager. The commands are as follows.<br>Ubuntu: `apt-get install -y libopenblas-dev libopenblas0`<br>openEuler: `yum install -y openblas openblas-devel` |

If the system CMake version is earlier than 3.24.0, install CMake 3.26.4 from source by running the following commands:

```bash
# Select aarch64 or x86_64 according to the output of uname -m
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

#### Python Dependencies

After you install Python, see the following table for the names, recommended versions, and installation commands of the pip dependencies:

| Dependency Name | Recommended Version | How to Obtain |
| -- | -- | -- |
| numpy | >=1.19.2 | The installation command is as follows.<br>`pip3 install "numpy>=1.19.2"`<br>Use a numpy version that is compatible with the installed Python version. |
| packaging | None | The installation command is as follows.<br>`pip3 install packaging` |
| setuptools | None | The installation command is as follows.<br>`pip3 install setuptools` |

## Installation Methods

### Offline Installation

Choose one of the following methods based on whether the target environment can access the Huawei Cloud artifact repository:

1. **Download the whl package from the web page and then install it**: On a networked device, open the [Huawei Cloud Ascend PyPI repository](https://mirror-centralrepo.devcloud.cn-north-4.huaweicloud.com/artifactory/api/pypi/ascend-pypi), go to `faiss-ascend/` and then the required version directory (for example, `1.13.2/`), download `faiss_ascend-*.whl`, and transfer the file to the target environment. The installation commands are provided below.
2. **Install directly from the mirror source with pip**: Run the following command in the target environment that can access the mirror source. The example installs version `1.13.2`; replace the version number if you need another version.

    ```bash
    pip3 install -i "https://mirror-centralrepo.devcloud.cn-north-4.huaweicloud.com/artifactory/api/pypi/ascend-pypi/simple" "faiss-ascend==1.13.2"
    ```

**Installation Notes**

- The operator run package is embedded in the whl package. When `import faiss` is executed for the first time after the whl package is installed, the operators are automatically installed and the environment variables are configured. You do not need to obtain or install the operator package separately.
- If `faiss-cpu` has been installed in the offline environment, uninstall it before installing this package. The two packages cannot coexist.

**Installation Steps**

1. If you choose the web download method, prepare the dependencies as described in [Installation Dependencies](#installation-dependencies), go to the directory that contains the whl package in the target environment, and install it. If you install directly from the mirror source with pip, skip to step 2.

    ```bash
    # If faiss-cpu is installed, uninstall it first (the two packages cannot coexist)
    pip3 uninstall -y faiss-cpu
    # First installation
    pip3 install --no-index --no-deps faiss_ascend-*.whl
    # To reinstall faiss-ascend, remove the old operator directory first, then overwrite the installation
    # (otherwise import faiss detects the operators as installed, skips the automatic installation, and keeps using the old ones)
    rm -rf ${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math
    pip3 install --force-reinstall --no-index --no-deps faiss_ascend-*.whl
    ```

2. Verify the installation. This applies to both installation methods.

    Before running `import faiss` in a new shell, select the Python environment containing the wheel and load the CANN runtime in that same shell. For example:

    ```bash
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    # If using a custom Python, select its bin directory (example path).
    # export PATH=/usr/local/python3.12.15/bin:$PATH
    python3 -c "import faiss; print('version:', faiss.__version__); print('path   :', faiss.__file__)"
    ```

    Adjust the paths for your installation. If the loader reports a missing `libascendcl.so`, check the CANN runtime installation and environment. The `faiss_npu_math/op_api/lib` directory contains Faiss custom operator libraries.

    If the printed `path` is not the `site-packages` of the target environment, a system
    site-packages may be listed in `PYTHONPATH` and take precedence over the active virtual
    environment. Print `sys.path` to locate the conflicting entry:

    ```bash
    python3 -c "import sys; print('\n'.join(sys.path))"
    ```

    Then remove that entry (or clear `PYTHONPATH` if none of its entries are needed) and run the
    verification command again. Do not use a broad pattern such as `/lib/python3.*/site-packages`:
    it also removes the paths of the active virtual environment.

    ```bash
    # Clear PYTHONPATH, or drop only the conflicting entry (replace the path with the one printed above).
    # export PYTHONPATH=$(echo "$PYTHONPATH" | tr ':' '\n' | grep -vx '/usr/local/python3.12.13/lib/python3.12/site-packages' | paste -sd: -)
    unset PYTHONPATH

    ```

    When `import faiss` is executed for the first time, the NPU operators are automatically installed and the environment variables are configured. If `NPU ops installed successfully.` is displayed, the installation is successful. If the automatic installation fails, manually run `faiss-install-ops` to install the operators.

### Container Image Installation

Follow the instructions in the [Faiss NPU image repository](https://www.hiascend.com/developer/ascendhub/detail/faiss-ascend) to deploy Faiss NPU in a container.

### Source Installation

1. Install dependencies

    ```bash
    # Ubuntu
    apt-get update
    apt-get install -y gcc g++ cmake libopenblas-dev libopenblas0 swig python3-dev gawk
    # cpack is required by `make package` (ships with the full CMake release).
    cpack --version

    # openEuler
    yum makecache
    yum install -y gcc gcc-c++ cmake openblas openblas-devel swig python3-devel gawk
    # cpack is required by `make package` (ships with the full CMake release).
    cpack --version

    # Python dependencies
    pip3 install "numpy>=1.19.2" packaging setuptools
    ```

    If `cpack --version` reports command not found, the CMake in use lacks the packaging tool. Install the
    complete CMake release (`apt-get install -y cmake` / `yum install -y cmake` above already ship `cpack`);
    if CMake was installed from source as described under "System CMake version earlier than 3.24.0", link `cpack` as well.
    See "CPack Not Found During `make package`" in the [FAQ](./03_faq.md).

2. Compile the source code

    > [!NOTE]
    > 1. The default build environment is A2. No additional configuration is required.
    > 2. If the identified chip type is A3, set the environment variable first: `export COMPUTE_UNIT=ascend910_93`.
    > 3. If the identified chip type is A5, set the environment variable first: `export COMPUTE_UNIT=ascend950`.
    > 4. **OPP sandbox isolation** is enabled automatically during the build: `ops_build.sh` temporarily redirects `ASCEND_OPP_PATH` to a sandbox directory (`ops/build/opp_sandbox`) that contains only the built-in operators, so external vendor operators (for example an older faiss_npu ops package that predates the rename, or a same-name operator deployed by another vendor) are invisible to the build and duplicate-operator registration conflicts are avoided. The sandbox does not modify the system-wide `ASCEND_OPP_PATH` nor affect other software packages.
    > 5. The build script also scans vendor packages under `ASCEND_OPP_PATH/vendors/`. If a suspected stale vendor is found (containing `*.om` or `libopapi.so`), a `[WARN]` is printed: the build is unaffected, but at **deployment/runtime** the old vendor package may shadow the newly installed operator package. Remove the stale directory (e.g. `rm -rf ${ASCEND_HOME_PATH}/opp/vendors/<conflicting-package>`) and run `ops_deploy.sh` again.

    ```bash
    # Obtain the source code
    git clone https://gitcode.com/Ascend/faiss.git
    cd faiss
    export FAISS_ROOT=$(pwd)

    # Compile the operator interfaces
    # If you only need to compile and deploy the ops operator module, run ops_deploy.sh in this directory and skip the other steps
    cd ${FAISS_ROOT}/faiss/npu/ops && bash ops_build.sh

    # Compile faiss_npu
    # If -DBUILD_SHARED_LIBS=ON is set, add the generated .so files to LD_LIBRARY_PATH
    cd ${FAISS_ROOT} && mkdir -p build && cd build
    cmake .. \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF \
        -DFAISS_ENABLE_GPU=OFF \
        -DFAISS_ENABLE_NPU=ON \
        -DBUILD_TESTING=OFF
    make -j$(nproc)

    # Package
    cd ${FAISS_ROOT}/build/faiss/python && rm -rf dist && python3 setup.py bdist_wheel
    ```

3. Install and deploy

    ```bash
    # Install the whl package
    cd ${FAISS_ROOT}/build/faiss/python/dist
    # If faiss-cpu is installed, uninstall it first (the two packages cannot coexist)
    pip3 uninstall -y faiss-cpu
    # First installation
    pip3 install --no-index --no-deps faiss_ascend-*.whl
    # To reinstall faiss-ascend, remove the old operator directory first, then overwrite the installation
    # (otherwise import faiss detects the operators as installed, skips the automatic installation, and keeps using the old ones)
    rm -rf ${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math
    pip3 install --force-reinstall --no-index --no-deps faiss_ascend-*.whl
    ```

4. Verify the operator deployment

    ```bash
    # Verify that the operator package is deployed: the op_api/lib directory and the operator files should be present
    ls ${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math

    # Verify the version and the operator deployment path: the output should contain "NPU ops deployed at ..."
    python3 -c "import faiss; print('version:', faiss.__version__)"
    ```

> [!NOTE]
> On an NPU environment with CANN correctly installed, each time you run `import faiss`, the following operations are performed:
> 1. If the NPU operator run package is not installed, it is automatically installed and the environment variables are configured.
> 2. If the environment variables are not configured, the following environment variables are automatically configured:
>
> ```bash
> export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math/op_api/lib/:${LD_LIBRARY_PATH}
> export ASCEND_CUSTOM_OPP_PATH=${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math:${ASCEND_CUSTOM_OPP_PATH}
> ```
>
>    If the automatic installation does not occur or fails, manually run `faiss-install-ops` or `python3 -m faiss.npu_setup` to install the package.
>
> 3. If `faiss-cpu` is still detected in the environment, a conflict warning is printed (indicating that you should uninstall `faiss-cpu` first and then reinstall this package). Follow the instructions in the warning.
>
> This package and `faiss-cpu` are installed in the same top-level `faiss` module and therefore cannot coexist. Manually run `pip3 uninstall faiss-cpu` to uninstall it **before** installing this package. If you uninstall it after installing this package, the files shared by the two packages are deleted and this package is damaged. To restore this package, reinstall it.

## Upgrade

Faiss NPU consists of two parts, the whl package (`faiss-ascend`) and the operator run package (`faiss_npu_math`). You are advised to upgrade the two parts at the same time. Choose to upgrade with the whl package or from source based on how you obtain the software.

### Upgrading with the whl Package

After you obtain the whl package of the new version (`faiss_ascend-*.whl`), run the following commands to complete the upgrade:

```bash
# Install the new whl package
pip3 install --force-reinstall --no-index --no-deps faiss_ascend-*.whl

# Manually uninstall the old operator package
rm -rf ${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math

# Verify: the operators embedded in the new whl package are automatically installed when import faiss is executed for the first time
python3 -c "import faiss; print(faiss.__version__)"
```

> [!NOTE]
> The old operator package installed in the environment is not automatically replaced (`import faiss` skips the automatic installation when it detects that the operators have been installed). Therefore, when upgrading with the whl package, you must manually delete the old operator directory first so that the new operators are automatically installed when `import faiss` is executed for the first time.

### Upgrading from Source

After pulling the latest source code, deploy the operators and then compile and install the whl package:

```bash
# 1. Recompile and deploy the operators (the deployment script automatically removes the old operators from the environment and then installs the new version)
cd ${FAISS_ROOT}/faiss/npu/ops && bash ops_deploy.sh

# 2. Recompile and install faiss-ascend (see the "Source Installation" section)
```

After the upgrade, you are advised to run `import faiss` again to verify that the environment variables are correctly configured.

## Uninstall

To uninstall Faiss NPU, uninstall the whl package and the operator run package separately.

### Uninstalling the whl Package

```bash
pip3 uninstall faiss-ascend
```

### Uninstalling the Operator Run Package

Delete the operator run package directory directly:

```bash
rm -rf ${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math
```

> [!NOTE]
> After you uninstall the operator run package, if the related environment variables (`LD_LIBRARY_PATH`, `ASCEND_CUSTOM_OPP_PATH`) still contain the `faiss_npu_math` path, clean it up manually to prevent invalid paths from remaining.
