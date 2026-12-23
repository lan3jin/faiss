# FAQ

This document covers common Faiss NPU issues and how to solve them. You can also check [GitCode Issues](https://gitcode.com/Ascend/faiss/issues) for more solutions. If you still cannot find the answer you need, you are welcome to [create an issue](https://gitcode.com/Ascend/faiss/issues/create/choose) and ask a question.

## Installation and Deployment FAQs

### `faiss-cpu` Conflict Warning When You Run `import faiss`

**Symptom**

When you run a Python test case, an error is reported saying that some attributes related to Faiss NPU cannot be found.

**Cause**

This package and `faiss-cpu` are installed into the same top-level `faiss` module and therefore cannot coexist. The files of the two packages overwrite each other, and running the module directly may cause abnormal functionality or incorrect results.

**Solution**

Uninstall `faiss-cpu` before you install this package, and then force-reinstall this package:

```bash
pip3 uninstall -y faiss-cpu
pip3 install --force-reinstall --no-deps faiss_ascend-*.whl
```

> [!NOTE]
> If you uninstall `faiss-cpu` after installing this package, the files shared by the two packages are deleted, which damages this package. Reinstall this package to restore it.

### NPU Operators Not Automatically Installed or Installation Fails on `import faiss`

**Symptom**

When you run `import faiss`, an error indicates that the NPU operator run package fails to install, or that custom operators cannot be found on first use.

**Cause**

The whl package embeds the NPU operator run package (`ops_faiss_npu_<arch>.run`, where `<arch>` is determined by `platform.machine()`, such as `aarch64` or `x86_64`), which is automatically installed and configures the environment variables the first time you run `import faiss`. An installation failure is usually caused by any of the following: CANN is not installed correctly, the CANN environment variables are not configured, the current user has no write permission on the `${ASCEND_HOME_PATH}/opp/vendors` directory, or bash cannot be found in the system PATH.

**Solution**

Ensure that CANN (version >= 9.0.0) is installed correctly and that the CANN environment variables are configured, and then try to install the operators manually by running the following commands:

```bash
faiss-install-ops
# Or
python3 -m faiss.npu_setup
```

Also ensure that the current user has write permission on the `${ASCEND_HOME_PATH}/opp/vendors` directory.

### Custom Operators or Related Dynamic Libraries Not Found at Runtime

#### `import faiss` reports a missing `libascendcl.so`

If a fresh shell reports `ImportError: libascendcl.so: cannot open shared object file: No such file or directory`, the Python process cannot find the CANN runtime library. The accompanying `Add LD_LIBRARY_PATH=.../faiss_npu_math/op_api/lib` message reports the directory Faiss adds for its custom operators. Adding that directory alone does not make the CANN runtime available.

Load the CANN environment in the shell that starts Python, then verify the import in a new Python process. Adjust the script path for a custom installation.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 -c "import faiss; print(faiss.__version__)"
```

#### Faiss custom operator libraries are missing

**Symptom**

When the program runs, it reports that custom operators fail to load, or that the `op_api` dynamic library related to `faiss_npu_math` cannot be found.

**Cause**

The environment variables `LD_LIBRARY_PATH` and `ASCEND_CUSTOM_OPP_PATH` do not include the `faiss_npu_math` path. Normally, `import faiss` automatically configures these environment variables and restarts the process for the variables to take effect. In some special scenarios, however, the variables may fail to take effect.

**Solution**

Configure the environment variables manually:

```bash
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math/op_api/lib/:${LD_LIBRARY_PATH}
export ASCEND_CUSTOM_OPP_PATH=${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math:${ASCEND_CUSTOM_OPP_PATH}
```

### NPU Initialization Failure or Driver Exception in Docker Containers

**Symptom**

Running `npu-smi info` in the container returns abnormal results, or NPU resource initialization fails.

**Cause**

The NPU driver version on the host does not match the CANN version in the container image, or the NPU device files are not mounted correctly when the container starts.

**Solution**

1. Use the `ls -al /dev/davinci*` command to check the mountable device files, and confirm that devices such as `/dev/davinci0`, `/dev/davinci_manager`, `/dev/devmm_svm`, and `/dev/hisi_hdc` are mounted in the container.
2. Refer to the [Firmware and Drivers](https://www.hiascend.com/hardware/firmware-drivers) document to check the compatibility between the driver version and the CANN version in the image. If necessary, update the NPU driver on the host to the matching version.

## Compilation FAQs

### CMake Version Too Low During Compilation

**Symptom**

When you run `cmake` for project configuration, an error message is displayed: "CMake 3.24.0 or higher is required".

**Cause**

The current CMake version is earlier than 3.24.0. Therefore, it does not meet the compilation requirements.

**Solution**

Install CMake 3.24.0 or a later version. As an example, run the following commands to install CMake 3.26.4 from source:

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

### Operators Compiled in the A3 Chip Environment Cannot Run

**Symptom**

On an Atlas 800I A3 SuperPoD server, operators compiled and deployed with the default configuration cannot run properly.

**Cause**

By default, the ops operator module is built for the A2 (Ascend 910B) compilation environment. The A3 chip (Ascend 910_93) requires you to specify a dedicated compute unit type.

**Solution**

Set the environment variable before compilation, and then run the build script again:

```bash
export COMPUTE_UNIT=ascend910_93
cd ${FAISS_ROOT}/faiss/npu/ops && bash ops_build.sh
```

### Duplicate Operator Registration Conflict During Compilation (e.g. `AscendcIvfpqSubspaceDistance` from a Legacy Package)

**Symptom**

When running `ops_build.sh`, `asc_opc` fails with an error indicating that an operator is already registered or redefined, for example `AscendcIvfpqSubspaceDistance`, the registration name used by a legacy faiss_npu ops package or another vendor package.

**Cause**

Vendor operators deployed by another software package (e.g. mxIndex) exist under `ASCEND_OPP_PATH` on the machine and register the same operator name that this build uses (for example a legacy faiss_npu package that still registers `AscendcIvfpqSubspaceDistance`, or a third-party package that uses the same name; the old registration has no `metric_type` attribute, while the version in this repository has it). During compilation, `asc_opc` parses the op_proto of ALL vendors under `ASCEND_OPP_PATH`, so the same-name operator is registered twice and the conflict occurs. Since this version, Faiss NPU registrations carry the `Faiss` prefix and no longer share names with legacy packages; a remaining conflict therefore comes from a stale faiss_npu package or from another vendor that still registers the same name.

**Solution**

The current version of `ops_build.sh` has built-in **OPP sandbox isolation**: during the build, `ASCEND_OPP_PATH` is automatically redirected to a sandbox directory (`ops/build/opp_sandbox`) that contains only the built-in operators, so external vendor operators are invisible to the build and the conflict should no longer occur. If the error still appears, check the following:

1. Check the build log for the `[INFO] OPP sandbox enabled` message. If it is absent, `ASCEND_OPP_PATH` is not set or has no `built-in` directory. Verify that the CANN environment variables are loaded correctly (`source set_env.sh`).
2. Check whether stale operator packages remain under `${ASCEND_HOME_PATH}/opp/vendors/` (the build log prints a `[WARN]` if found). The build is unaffected, but at deployment/runtime the old vendor package may shadow the newly installed operator package. Remove the stale directory and run `ops_deploy.sh` again:

```bash
# mxIndex is used as an example; replace it with the actual package name
rm -rf ${ASCEND_HOME_PATH}/opp/vendors/mxIndex
cd ${FAISS_ROOT}/faiss/npu/ops && bash ops_deploy.sh
```

### CPack Not Found During `make package`

**Symptom**

`ops_build.sh` reports:

```
gmake: /path/to/cmake/bin/cpack: No such file or directory
gmake: *** [Makefile:71: package] Error 127
```

**Cause**

The CMake in use provides `cmake`/`ctest` but no `cpack`, so packaging fails after all operators are already compiled.

**Solution**

Run `cpack --version` first. If the command is not found, the CMake installation lacks the packaging tool.
Install a complete CMake release and verify again: a release installed from the package manager ships `cpack`
(the version must be >= 3.24.0). If CMake was installed from source as described under "System CMake version
is earlier than 3.24.0" in the [Installation Guide](./02_installation_guide.md), also link `cpack` into
`/usr/local/bin`:

```bash
ARCH=$(uname -m)
ln -sf /usr/local/cmake-3.26.4-linux-${ARCH}/bin/cpack /usr/local/bin/cpack
hash -r
cpack --version
```

The operators are already compiled, so re-run only the packaging target:

```bash
cd ${FAISS_ROOT}/faiss/npu/ops/build && make package -j$(nproc)
```

## Runtime and Usage FAQs

### RaBitQ NPU operators are not loaded When Searching with NpuIndexIVFRaBitQ

**Symptom**

When you use `faiss.NpuIndexIVFRaBitQ`, `train()` and `add()` work, but `search()` reports:

```
RaBitQ NPU operators are not loaded; missing: aclnnFaissRotateFp32L2GetWorkspaceSize, ...; custom op library libfaiss_npu_opapi.so is loaded; searched: ...
```

**Cause**

`search()` depends on the RaBitQ custom operators (`aclnnFaissRotateFp32L2`, `aclnnFaissMatmulFp32`, `aclnnFaissDistIvfRabitqFp32L2`, `aclnnFaissTopkIvfRabitqFp32`, etc.), which are provided by the `faiss_npu_math` operator package. When installing from source, reinstalling the whl package does not update the deployed operator package, or `ASCEND_CUSTOM_OPP_PATH` / `LD_LIBRARY_PATH` still point to an old operator directory, so the required symbols cannot be found in the runtime library.

The error message lists the missing operator names and the `libfaiss_npu_opapi.so` paths that were actually searched, which helps determine whether the operator package is not deployed, the deployment path is wrong, or the deployed version is outdated.

**Solution**

Perform the following three steps:

1. Check that the environment variables and the operator directory point to the current version:

    ```bash
    echo "ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH}"
    echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH}"
    ls ${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math/op_api/lib
    ```

    `ASCEND_CUSTOM_OPP_PATH` should contain `${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math`, and `libfaiss_npu_opapi.so` should exist under `op_api/lib`. If not, or if other old directories are present, correct the variables and open a new terminal:

    ```bash
    export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math/op_api/lib/:${LD_LIBRARY_PATH}
    export ASCEND_CUSTOM_OPP_PATH=${ASCEND_HOME_PATH}/opp/vendors/faiss_npu_math:${ASCEND_CUSTOM_OPP_PATH}
    ```

2. Redeploy the operator package (the deployment script removes the old operators first):

    ```bash
    cd ${FAISS_ROOT}/faiss/npu/ops && bash ops_deploy.sh
    # If you use the operator package bundled in the whl, you can also run faiss-install-ops
    ```

3. Re-run the test case. `import faiss` prints the operator directory in use (`NPU ops deployed at ...`); confirm that it is the directory deployed in this round and that `search()` no longer fails.

### Dynamic Libraries Not Found at Runtime

**Symptom**

If you compile the program with `-DBUILD_SHARED_LIBS=ON`, the program reports that dynamic libraries such as `libfaiss.so` cannot be found at runtime.

**Cause**

When you compile in shared library mode, the generated `.so` files are not in the system default library search path.

**Solution**

Add the directory that contains the build outputs (for example, `${FAISS_ROOT}/build/faiss`) to the `LD_LIBRARY_PATH` environment variable:

```bash
export LD_LIBRARY_PATH=${FAISS_ROOT}/build/faiss:$LD_LIBRARY_PATH
```
### NpuIndexBinaryFlat Search Performance Fluctuates When k > 256

**Symptom**

When you search with `faiss.NpuIndexBinaryFlat` (including `search()` and `searchFloat()`), performance is stable when `k ≤ 256`. When you increase `k` beyond 256, the latency rises significantly and fluctuates greatly.

**Cause**

The BinaryFlat TopK selection has a fast path and a slow path (see the [BinaryFlat API documentation](./api/binaryflat.md)): on A2/A3 (Ascend910 series) chips with `k ≤ 256`, it uses the device TopK **fast path** (the `faiss_topk_binary_flat` operator, with two-level burst pruning on AIV). When `k > 256`, the value exceeds the upper limit supported by the fast-path operator, and the search automatically falls back to the AICPU TopK **slow path**. A single slow-path search takes longer and is more sensitive to AICPU load, which appears as performance fluctuation. Both paths return identical search results and differ only in performance.

**Solution**

This is expected behavior and does not need to be fixed. For latency-sensitive scenarios, keep `k` within 256 to use the fast path. If you need `k > 256`, you can accept the performance of the slow path; search correctness is not affected.
