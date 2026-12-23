# 在 Milvus 中使用 NPU Flat 索引

本示例通过 `ASCEND_FLAT` 在 Milvus 中使用 Ascend NPU。请使用同一份 Faiss 上游源码，其中同时包含本示例目录与对应的 `faiss/npu` 实现；不需要另行克隆 Faiss 或手工填写 Faiss 提交号。脚本会从示例所在源码目录定位 Faiss 实现。

## 前置条件

- Linux `aarch64` 主机和一张 Ascend 910B 系列 NPU；本示例按单卡运行。
- 与设备和驱动配套的 CANN Toolkit 9.2.0 与 910B Ops。
- Milvus v2.5.19、Knowhere v2.5.13。`versions.env` 保存脚本使用的精确源码版本，通常无需修改。
- Go 1.24.6、Rust/Cargo 1.83.0、Conan 1.64.1、CMake 3.27.9、GCC/G++ 12；Python 3、OpenBLAS、make、Git、pkg-config 等构建工具。完整依赖与校验方法见[构建依赖](docs/dependencies.md)。

## 获取源码并配置

取得包含本示例的 Faiss 上游源码，然后进入示例目录：

```bash
git clone https://gitcode.com/Ascend/faiss.git faiss
cd faiss/faiss/npu/examples/milvus-ascend
```

如果已有这份源码，直接进入该目录。不要覆盖已有的 `review.env`；没有时复制模板：

```bash
if [[ ! -e review.env && ! -L review.env ]]; then cp review.env.example review.env; fi
```

`review.env` 会由构建和服务脚本作为 Bash 配置加载，只从可信源码运行。模板默认使用以下路径；按实际安装位置修改：

| 配置 | 模板默认值 |
| --- | --- |
| `WORK_ROOT` | `/workspace/milvus-ascend` |
| `CANN_ROOT` | `/usr/local/Ascend/ascend-toolkit/latest` |
| `GO_BIN` | 当前 `PATH` 中的 `go` 可执行文件 |
| `MILVUS_SOURCE_DIR` / `KNOWHERE_SOURCE_DIR` | `$WORK_ROOT` 下对应版本的源码目录 |
| `FAISS_NPU_SOURCE_DIR` | 自动定位到包含本示例的 Faiss 源码目录 |

`WORK_ROOT` 应指向本任务专用的本地高速盘；用 `df -T` 确认实际挂载。各路径填写为无空格的绝对路径，`GO_BIN` 指向可执行文件。确认 `CANN_ROOT/set_env.sh` 存在，且该 `go` 版本为 1.24.6。依赖准备方式见[构建依赖](docs/dependencies.md)。

## 准备源码

```bash
./prepare.sh review.env
```

脚本按 `versions.env` 取得固定的 Milvus 和 Knowhere 源码，并应用随示例提供的补丁。默认需要网络访问；已有完整源码时可在 `review.env` 中设置 `SOURCE_MODE=preloaded`，脚本会检查版本与补丁，不会在缺少源码时改为联网下载。已有目录版本不符、存在无关修改或补丁冲突时，脚本会停止并保留目录内容。

成功时会输出 `源码准备完成。下一步执行 build.sh ops。`

## 构建算子和 Milvus

先构建并安装 NPU 算子：

```bash
./build.sh ops review.env
```

成功时会输出 `算子安装完成` 和安装目录。目标安装目录已存在时脚本拒绝覆盖；请在 `review.env` 中指定新的 `CUSTOM_OPP_ROOT`。`ops_build.sh` 会清理 Faiss 源码下算子目录自己的 `build` 与 `build_out`，同一源码目录不要并行执行另一轮算子构建。

再编译 Milvus：

```bash
./build.sh milvus review.env
```

成功时会输出 `Milvus 构建完成。下一步执行 service.sh start。`。构建日志保存在 `$WORK_ROOT/results/`。首次构建可能需要下载和编译依赖；保留现有 Conan、Cargo 和 Go 缓存，不要为重试先清缓存。

## 启动与停止服务

```bash
./service.sh start review.env
./service.sh status review.env
```

首次启动会在 `SERVICE_RUN_ROOT` 创建本例专用数据目录。`status` 成功时会报告进程和 healthz 状态。停止服务不会删除数据和日志：

```bash
./service.sh stop review.env
```

启动成功会输出 `服务已启动`、PID、gRPC 地址和 healthz URL；状态正常时输出 `服务运行且 healthz 正常`。停止成功会输出 `服务已停止`，并说明数据目录和日志已保留。

Milvus gRPC 与 embedded etcd 使用回环地址；Milvus metrics 端口监听所有接口。请在可信隔离主机上运行，并按现有网络策略限制 metrics 端口访问。healthz 只表示服务可用；运行索引示例后，可结合日志中的 `ASCEND_FLAT backend=faiss-npu` 记录和设备进程确认 NPU 路径。

## 示例调用与可选回归

若所用源码版本包含 `run_demo.sh`，先启动服务，再执行：

```bash
./run_demo.sh --env review.env
```

需要查看该版本参数时执行 `./run_demo.sh --env review.env -h`。仅当需要清理本次新建的示例集合时，显式添加 `-cleanup`：

```bash
./run_demo.sh --env review.env -cleanup
```

该版本的示例以 FP32 向量作为输入，NPU 侧以 FP16 存储；与 CPU `FLAT` 的比较不要求浮点结果逐位相同。脚本会输出示例执行结果；具体集合与清理行为以同一源码版本中的脚本说明为准。此命令不会清理既有集合。

若所用源码版本同时包含 `review.sh` 和 `review-native.sh`，且已完成该版本要求的准备，可选运行：

```bash
./review.sh quick --env review.env
./review.sh full --env review.env
```

`quick` 检查索引生命周期；`full` 还会运行正确性和性能矩阵。若所用源码版本未包含这些文件，不要把以上命令当作该版本已提供的功能。

## 容器化运行

也可以通过 Docker 镜像完成上述准备与构建：`docker build` 阶段依次执行 `prepare.sh` → `build.sh ops` → `build.sh milvus`，容器启动后自动启动 Milvus standalone 服务并执行 flat 检索 demo。构建方法（默认 A2 / 910B，可切换 A3）、运行参数与安全注意事项见[容器化说明](docker/OVERVIEW.zh.md)。

## 常见问题

| 现象 | 检查项 |
| --- | --- |
| 找不到算子库 | `ASCEND_CUSTOM_OPP_PATH` 是否指向本次安装目录下的 `vendors/faiss_npu_math` |
| 服务健康但未看到 NPU 活动 | 是否使用 `ASCEND_FLAT` 并等待索引构建完成；仅有 growing 段查询不足以确认索引路径 |
| 返回 ACL 错误 | 保留首个错误码和服务日志，确认设备状态后重建受影响索引；不要假定故障时会自动切换到 CPU |
