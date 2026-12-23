# FAQ

本文档收录了 Faiss NPU 的常见问题及解答。您也可以查阅 [GitCode Issues](https://gitcode.com/Ascend/faiss/issues) 获取更多问题解决方案。若仍未找到答案，欢迎[新建 Issue](https://gitcode.com/Ascend/faiss/issues/create/choose) 提问。

## 安装部署常见问题

### import faiss 时提示 faiss-cpu 冲突警告

**问题现象**

执行 Python 用例时报错找不到 Faiss NPU 相关的某些属性。

**问题原因**

本包与 `faiss-cpu` 安装到相同的顶层 `faiss` 模块，二者不能共存，文件会互相覆盖，直接运行可能导致功能异常或返回错误结果。

**解决方案**

请在安装本包之前先卸载 `faiss-cpu`，再强制重装本包：

```bash
pip3 uninstall -y faiss-cpu
pip3 install --force-reinstall --no-deps faiss_ascend-*.whl
```

> [!NOTE]
> 若安装本包之后再卸载 `faiss-cpu`，会删除两包共享的文件而损坏本包，重新安装本包即可恢复。

### import faiss 时 NPU 算子未自动安装或安装失败

**问题现象**

执行 `import faiss` 时提示 NPU 算子 run 包安装失败，或首次使用时找不到自定义算子。

**问题原因**

whl 包内置了 NPU 算子 run 包（`ops_faiss_npu_<arch>.run`，`<arch>` 由 `platform.machine()` 决定，例如 `aarch64` 或 `x86_64`），首次 `import faiss` 时会自动安装并配置环境变量。安装失败通常由于 CANN 未正确安装、未配置 CANN 环境变量、当前用户对 `${ASCEND_HOME_PATH}/opp/vendors` 目录无写权限，或系统 PATH 中找不到 bash。

**解决方案**

请确认 CANN 已正确安装（版本 >= 9.0.0），配置 CANN 环境变量后尝试手动执行安装命令：

```bash
faiss-install-ops
# 或
python3 -m faiss.npu_setup
```

同时确认当前用户对 `${ASCEND_HOME_PATH}/opp/vendors` 目录有写权限。

### 运行时提示找不到自定义算子或相关动态库

#### `import faiss` 提示缺少 `libascendcl.so`

在新 shell 中执行 `import faiss`，若报错 `ImportError: libascendcl.so: cannot open shared object file: No such file or directory`，说明当前 Python 进程找不到 CANN 运行库。同时出现的 `Add LD_LIBRARY_PATH=.../faiss_npu_math/op_api/lib` 是 Faiss 配置自定义算子目录时打印的信息。仅添加该目录无法解决 CANN 运行库缺失的问题。

在启动 Python 的同一 shell 中加载 CANN 环境，再启动新的 Python 进程验证。自定义安装请替换脚本路径。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 -c "import faiss; print(faiss.__version__)"
```

#### 提示缺少 Faiss 自定义算子库

**问题现象**

程序运行时报自定义算子加载失败，或找不到 `faiss_npu_math` 相关的 op_api 动态库。

**问题原因**

环境变量 `LD_LIBRARY_PATH` 和 `ASCEND_CUSTOM_OPP_PATH` 中未包含 `faiss_npu_math` 路径。`import faiss` 时会自动配置并重启进程使环境变量生效，但在某些特殊场景下可能未生效。

**解决方案**

手动配置环境变量：

```bash
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math/op_api/lib/:${LD_LIBRARY_PATH}
export ASCEND_CUSTOM_OPP_PATH=${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math:${ASCEND_CUSTOM_OPP_PATH}
```

### Docker 容器内 NPU 初始化失败或驱动异常

**问题现象**

容器内执行 `npu-smi info` 异常，或 NPU 资源初始化失败。

**问题原因**

宿主机 NPU 驱动版本与容器镜像内的 CANN 版本不配套；或容器启动时未正确挂载 NPU 设备文件。

**解决方案**

1. 使用 `ls -al /dev/davinci*` 命令检查可挂载的设备文件，确认容器已挂载 `/dev/davinci0`、`/dev/davinci_manager`、`/dev/devmm_svm`、`/dev/hisi_hdc` 等设备。
2. 参考《[固件与驱动](https://www.hiascend.com/hardware/firmware-drivers)》文档检查驱动版本与镜像 CANN 版本的配套关系，必要时更新宿主机 NPU 驱动至配套版本。

## 编译常见问题

### 编译时提示 CMake 版本过低

**问题现象**

执行 CMake 配置时，出现报错信息，提示 "CMake 3.24.0 or higher is required"。

**问题原因**

当前 CMake 版本低于 3.24.0，不满足编译要求。

**解决方案**

安装 CMake 3.24.0 或以上版本。以通过源码方式安装 CMake 3.26.4 为例：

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

### 在 A3 芯片环境中编译的算子无法运行

**问题现象**

在 Atlas 800I A3 超节点服务器上，按默认配置编译部署的算子无法正常运行。

**问题原因**

ops 算子模块默认按 A2（Ascend 910B）编译环境构建，A3 芯片（Ascend 910_93）需要指定独立的计算单元类型。

**解决方案**

编译前设置环境变量，再重新执行构建脚本：

```bash
export COMPUTE_UNIT=ascend910_93
cd ${FAISS_ROOT}/faiss/npu/ops && bash ops_build.sh
```

### 编译时提示同名算子注册冲突（如旧版算子包中的 `AscendcIvfpqSubspaceDistance`）

**问题现象**

执行 `ops_build.sh` 编译算子时，`asc_opc` 报错提示算子已注册/重复定义，例如 `AscendcIvfpqSubspaceDistance`（旧版 faiss_npu 算子包或第三方包使用的注册名）。

**问题原因**

机器上的 `ASCEND_OPP_PATH` 下存在其他软件包（如 mxIndex）部署的 vendor 算子，其注册名与本次构建的算子相同（例如旧版 faiss_npu 包在更名前注册 `AscendcIvfpqSubspaceDistance`，或第三方包使用了相同名称；旧版不带 `metric_type` 属性，本仓库新版带该属性）。`asc_opc` 编译时会解析 `ASCEND_OPP_PATH` 下所有 vendor 的 op_proto，同名算子注册两次导致冲突。自本版本起 Faiss NPU 算子的注册名统一带 `Faiss` 前缀，与旧版包不再重名；若仍冲突，通常是旧版 faiss_npu 包或其他厂商包仍注册了相同名称。

**解决方案**

当前版本的 `ops_build.sh` 已内置 **OPP 沙箱隔离**：构建期自动将 `ASCEND_OPP_PATH` 重定向到仅含内置算子的沙箱目录（`ops/build/opp_sandbox`），外部 vendor 算子对构建不可见，正常情况下不会再出现该冲突。若仍遇到报错，请检查：

1. 构建日志中是否有 `[INFO] OPP sandbox enabled` 输出；若无，说明 `ASCEND_OPP_PATH` 未设置或路径下无 `built-in` 目录，请确认 CANN 环境变量已正确加载（`source set_env.sh`）。
2. 部署路径 `${ASCEND_HOME_PATH}/opp/vendors/` 下是否残留旧版本算子包（构建日志会以 `[WARN]` 提示）。构建不受影响，但部署/运行时旧 vendor 包可能遮蔽新装的算子包，建议清理残留目录后重新执行 `ops_deploy.sh`。

```bash
# 以冲突包名为 mxIndex 为例，请按实际包名替换
rm -rf ${ASCEND_HOME_PATH}/opp/vendors/mxIndex
cd ${FAISS_ROOT}/faiss/npu/ops && bash ops_deploy.sh
```

### `make package` 阶段提示找不到 cpack

**问题现象**

`ops_build.sh` 输出：

```output
gmake: /path/to/cmake/bin/cpack: No such file or directory
gmake: *** [Makefile:71: package] Error 127
```

**问题原因**

当前 CMake 只含 `cmake`/`ctest`，缺少 `cpack`，打包目标在算子已编译完成后才失败。

**解决方案**

先执行 `cpack --version` 确认；若提示 command not found，说明当前 CMake 缺少打包工具。安装完整 CMake 发行包后再验证：
包管理安装的发行版自带 `cpack`（版本需 >= 3.24.0）；若 CMake 是按[安装指南](./02_installation_guide.md)中
“系统 CMake 版本低于 3.24.0”的源码方式安装的，需把 `cpack` 一并软链到 `/usr/local/bin`：

```bash
ARCH=$(uname -m)
ln -sf /usr/local/cmake-3.26.4-linux-${ARCH}/bin/cpack /usr/local/bin/cpack
hash -r
cpack --version
```

算子此时已编译完成，无需重编，只需重跑打包目标：

```bash
cd ${FAISS_ROOT}/faiss/npu/ops/build && make package -j$(nproc)
```

## 运行使用常见问题

### NpuIndexIVFRaBitQ 检索时报 RaBitQ NPU operators are not loaded

**问题现象**

使用 `faiss.NpuIndexIVFRaBitQ` 时，`train()` 与 `add()` 正常，`search()` 报错：

```output
RaBitQ NPU operators are not loaded; missing: aclnnFaissRotateFp32L2GetWorkspaceSize, ...; custom op library libfaiss_npu_opapi.so is loaded; searched: ...
```

**问题原因**

`search()` 依赖 RaBitQ 自定义算子（`aclnnFaissRotateFp32L2`、`aclnnFaissMatmulFp32`、`aclnnFaissDistIvfRabitqFp32L2`、`aclnnFaissTopkIvfRabitqFp32` 等），这些算子由 `faiss_npu_math` 算子包提供。源码安装时重新安装 whl 不会自动更新已部署的算子包，或 `ASCEND_CUSTOM_OPP_PATH` / `LD_LIBRARY_PATH` 仍指向旧版本算子目录，导致运行库中找不到对应符号。

报错信息会列出缺失的算子名以及实际搜索过的 `libfaiss_npu_opapi.so` 路径，可据此判断是算子包未部署、部署路径不对，还是部署的版本过旧。

**解决方案**

按以下三步处理：

1. 确认环境变量与算子目录指向当前版本：

    ```bash
    echo "ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH}"
    echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH}"
    ls ${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math/op_api/lib
    ```

    期望 `ASCEND_CUSTOM_OPP_PATH` 包含 `${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math`，且 `op_api/lib` 下存在 `libfaiss_npu_opapi.so`。若不一致或包含其它旧版本目录，手动修正后重开终端：

    ```bash
    export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math/op_api/lib/:${LD_LIBRARY_PATH}
    export ASCEND_CUSTOM_OPP_PATH=${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math:${ASCEND_CUSTOM_OPP_PATH}
    ```

2. 重新部署算子包（部署脚本会先清理旧版算子）：

    ```bash
    cd ${FAISS_ROOT}/faiss/npu/ops && bash ops_deploy.sh
    # 若使用 whl 内置算子包，也可执行 faiss-install-ops
    ```

3. 复测用例。`import faiss` 会打印当前使用的算子目录（`NPU ops deployed at ...`），确认其为本次部署的目录，且 `search()` 不再报错。

### 运行时提示找不到动态库

**问题现象**

编译时设置了 `-DBUILD_SHARED_LIBS=ON`，运行程序时提示找不到 `libfaiss.so` 等动态库。

**问题原因**

采用共享库方式编译时，生成的 so 不在系统默认的库搜索路径中。

**解决方案**

将编译产物所在目录（如 `${FAISS_ROOT}/build/faiss`）添加到 `LD_LIBRARY_PATH` 环境变量中：

```bash
export LD_LIBRARY_PATH=${FAISS_ROOT}/build/faiss:$LD_LIBRARY_PATH
```

### NpuIndexBinaryFlat 在 k > 256 时检索性能出现波动

**问题现象**

使用 `faiss.NpuIndexBinaryFlat`（含 `search()` 与 `searchFloat()`）检索时，`k ≤ 256` 性能稳定；将 `k` 增大到 256 以上后，耗时明显上升且波动较大。

**问题原因**

BinaryFlat 的 TopK 选择有快慢两条路径（详见 [BinaryFlat API 文档](./api/binaryflat.md)）：在 A2/A3（Ascend910 系列）芯片且 `k ≤ 256` 时，走设备 TopK **快路径**（`faiss_topk_binary_flat` 算子，AIV 上两级 burst 剪枝）；`k > 256` 超出快路径算子支持的上限，本次检索自动回退到 AICPU TopK **慢路径**。慢路径单次耗时更高，且更易受 AICPU 负载影响，因此表现为性能波动。两条路径的检索结果完全一致，仅性能不同。

**解决方案**

属预期行为，无需修复。对时延敏感的场景建议将 `k` 控制在 256 以内以走快路径；确需 `k > 256` 时可接受慢路径的性能，检索正确性不受影响。
