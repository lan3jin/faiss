# 构建依赖与校验

本页列出构建 Milvus NPU 示例所需的软件、版本和获取检查方法。Milvus 与 Knowhere 的精确源码版本由示例目录中的 [`versions.env`](../versions.env) 固定，`prepare.sh` 会使用这些版本；不需要手工输入或修改 Faiss 提交号。

## 平台和版本要求

| 依赖 | 要求 | 获取 |
| --- | --- | --- |
| 系统与设备 | Linux `aarch64`，一张 Ascend 910B 系列 NPU；本示例按单卡运行 | 设备驱动及系统开发包按厂商、发行版说明安装 |
| CANN | Toolkit 版本为 9.2.0，驱动须与其配套 | [CANN 官方下载](https://www.hiascend.com/cann/download) |
| Faiss | 使用同时包含本示例和对应 `faiss/npu` 实现的同一份上游源码目录 | 获取方式见 [README](../README.md) |
| Milvus | v2.5.19；精确源码版本见 [`versions.env`](../versions.env) | `prepare.sh` 按版本文件获取 |
| Knowhere | v2.5.13；精确源码版本见 [`versions.env`](../versions.env) | `prepare.sh` 按版本文件获取 |
| Go | 1.24.6 | [Go 官方下载](https://go.dev/dl/) |
| Rust/Cargo | 1.83.0 | [Rust 官方安装说明](https://rust-lang.org/tools/install/) |
| Conan | 1.64.1 | [PyPI 发布页](https://pypi.org/project/conan/1.64.1/) |
| CMake | 3.27.9 | [CMake 官方下载](https://cmake.org/download/) |
| GCC/G++ | 12 | 使用目标发行版的开发包 |
| Python | 3.12.13 | [Python 发布页](https://www.python.org/downloads/release/python-31213/) |
| OpenBLAS | 0.3.25 | [OpenBLAS v0.3.25 发布页](https://github.com/OpenMathLib/OpenBLAS/releases/tag/v0.3.25) |
| 系统工具 | Git、Bash 4 或更新、make、pkg-config、curl、tar、sha256sum、md5sum、gfortran、OpenMP、libatomic 和 binutils（含 `strings`） | 使用系统发行版的开发包 |

Milvus 依赖的 Conan 配方以及 Go、Rust 模块的依赖版本由各源码中的配方、`go.sum` 和 `Cargo.lock` 管理。不要升级或清理现有缓存作为常规排障步骤。此示例不需要安装 Faiss Python wheel、`faiss-cpu`、`faiss-ascend` 或 pymilvus。

## 检查现有安装

先确认架构、设备和版本；如果配置文件尚未创建，可先按 [README](../README.md) 复制模板并填好本机路径：

```bash
uname -m
npu-smi info
source ./review.env
test -x "$GO_BIN"
"$GO_BIN" version
rustc --version
conan --version
cmake --version
gcc --version
g++ --version
python3 --version
pkg-config --modversion openblas
```

版本输出应分别对应 Go 1.24.6、Rust 1.83.0、Conan 1.64.1、CMake 3.27.9、GCC/G++ 12、Python 3.12.13 和 OpenBLAS 0.3.25。

还需确认 CANN 环境脚本可读，且编译器能找到 `libatomic`：

```bash
test -r "$CANN_ROOT/set_env.sh"
atomic_lib="$(g++ -print-file-name=libatomic.so)"
test -e "$atomic_lib"
```

若使用系统默认前缀之外的 OpenBLAS，将其 `include`、`lib` 和 `pkgconfig` 目录加入 `review.env` 中相应的 `CPATH`、`LIBRARY_PATH`、`LD_LIBRARY_PATH` 和 `PKG_CONFIG_PATH`，并保留已有路径。Milvus 的 Makefile 会重设 `LIBRARY_PATH`；示例的 `build.sh` 会把配置中的值传给 make。

## 官方安装包和发布校验

尽可能复用与设备、驱动配套的现有 CANN 安装。若需准备新安装包，只从对应的官方发布页下载，并按发布者提供的摘要或签名核验。Toolkit 发布配方提供 SHA-256；910B Ops 发布配方未提供 SHA-256，应使用华为官方签名验证流程，不要将自行计算的摘要写成发布者摘要。

| 安装件 | 官方位置 | 发布者校验信息 |
| --- | --- | --- |
| CANN Toolkit 9.2.0 | [安装包](https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.0/Ascend-cann-toolkit_9.2.0_linux-aarch64.run)，[固定发布配方](https://gitcode.com/cann/cann-spack-package/blob/41483d6be99502181d546c6f520ef78b7cf692fd/packages/cann-toolkit/package.py) | SHA-256 `5ca960e94b16922b370f4bc3e6cd8fda6da5ba06347bccf1f4f9d8a302279fc0`，并提供同名 `.asc` 签名 |
| CANN 910B Ops 9.2.0 | [安装包](https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.0/Ascend-cann-910b-ops_9.2.0_linux-aarch64.run) | 使用同名 `.asc` 签名；按[华为官方完整性验证说明](https://support.huaweicloud.com/eu/bpicg-bms/en-us_topic_0000001163456401.html)取得并核对官方 PGP 公钥，不能用未核验的同名密钥替代 |

| Python 3.12.13 源码包 | [官方下载](https://www.python.org/ftp/python/3.12.13/Python-3.12.13.tar.xz)，[发布页](https://www.python.org/downloads/release/python-31213/) | SHA-256 `c08bc65a81971c1dd5783182826503369466c7e67374d1646519adf05207b684` |
| OpenBLAS 0.3.25 源码包 | [官方下载](https://github.com/OpenMathLib/OpenBLAS/releases/download/v0.3.25/OpenBLAS-0.3.25.tar.gz)，[发布页](https://github.com/OpenMathLib/OpenBLAS/releases/tag/v0.3.25)，[安装说明](https://www.openmathlib.org/OpenBLAS/docs/install/) | MD5 `48384e324cd1cdcfbdb0d2e16ca55327`；发布页未列 SHA-256 |

CANN 包可按下面命令下载到当前目录：

```bash
set -euo pipefail
CANN_PACKAGE_BASE='https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.0'
CANN_TOOLKIT_PACKAGE='Ascend-cann-toolkit_9.2.0_linux-aarch64.run'
CANN_OPS_PACKAGE='Ascend-cann-910b-ops_9.2.0_linux-aarch64.run'
for package in "$CANN_TOOLKIT_PACKAGE" "$CANN_OPS_PACKAGE"; do
  curl -fLO "$CANN_PACKAGE_BASE/$package"
  curl -fLO "$CANN_PACKAGE_BASE/$package.asc"
done
printf '%s  %s\n' \
  '5ca960e94b16922b370f4bc3e6cd8fda6da5ba06347bccf1f4f9d8a302279fc0' \
  "$CANN_TOOLKIT_PACKAGE" | sha256sum --check
```

按官方指南核对并导入华为公钥后，验证两个 CANN 安装件的签名：

```bash
gpg --verify "$CANN_TOOLKIT_PACKAGE.asc" "$CANN_TOOLKIT_PACKAGE"
gpg --verify "$CANN_OPS_PACKAGE.asc" "$CANN_OPS_PACKAGE"
```

Python 与 OpenBLAS 源码包可用发布者摘要检查：

```bash
curl -fLO https://www.python.org/ftp/python/3.12.13/Python-3.12.13.tar.xz
printf '%s  %s\n' \
  'c08bc65a81971c1dd5783182826503369466c7e67374d1646519adf05207b684' \
  'Python-3.12.13.tar.xz' | sha256sum --check

curl -fLO https://github.com/OpenMathLib/OpenBLAS/releases/download/v0.3.25/OpenBLAS-0.3.25.tar.gz
printf '%s  %s\n' \
  '48384e324cd1cdcfbdb0d2e16ca55327' \
  'OpenBLAS-0.3.25.tar.gz' | md5sum --check
```

安装 CANN 时按华为官方安装说明选择与芯片匹配的 Toolkit、Ops 和驱动组合。不要用 nnrt 或其他芯片的 Ops 替换 910B Ops。

若需从源码准备 Python 3.12.13，可参考 [Python Unix 构建说明](https://docs.python.org/3.12/using/unix.html#building-python)，安装到单独前缀并使用 `make altinstall`，不要覆盖系统 `python3`。若 OpenBLAS 不在系统默认前缀，可按上表安装说明构建到专用目录；随后将该目录的 `include`、`lib` 和 `pkgconfig` 加到 `review.env` 的 `CPATH`、`LIBRARY_PATH`、`LD_LIBRARY_PATH` 和 `PKG_CONFIG_PATH`，保留原有路径。

```bash
OPENBLAS_PREFIX="${OPENBLAS_PREFIX:-$HOME/.local/openblas/0.3.25}"
tar -xzf OpenBLAS-0.3.25.tar.gz
cd OpenBLAS-0.3.25
make -j16
make install PREFIX="$OPENBLAS_PREFIX"
```

## 安装 Conan 和准备依赖

Conan 1 使用独立 Python 虚拟环境，避免改动系统 Python：

```bash
python3 -m venv "$HOME/.venvs/milvus-ascend-build"
source "$HOME/.venvs/milvus-ascend-build/bin/activate"
python -m pip install 'conan==1.64.1'
conan --version
```

Go、Rust/Cargo、CMake 和 GCC/G++ 若已是指定版本可直接复用。运行 `prepare.sh` 和构建 Milvus 需要按源码下载相应依赖；联网构建默认使用配置的 Go module proxy，并沿用已有 Conan、Cargo 和 Go 缓存。

若需离线准备，在联网环境中预置本例版本所需的 Milvus、Knowhere 源码及完整依赖缓存，再设置 `SOURCE_MODE=preloaded`、`DEPENDENCY_MODE=preloaded`；只有 Cargo 缓存也完整时才设置 `CARGO_NET_OFFLINE=true`。这些选项不会生成或补齐缺失的源码和缓存；缺少内容时命令会失败，应先补齐对应依赖。
