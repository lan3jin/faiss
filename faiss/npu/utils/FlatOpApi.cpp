/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * All rights reserved.
 *
 * Licensed under the MIT License (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * https://opensource.org/license/mit
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cstdlib>

#include <faiss/impl/FaissAssert.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/FlatOpApi.h>
#include <faiss/npu/utils/NpuSocInfo.h>

namespace faiss {
namespace npu {
namespace {

template <typename FuncT>
FuncT loadRequiredOp(const char* symbolName) {
    auto func = getOpApiFunc<FuncT>(symbolName);
    FAISS_THROW_IF_NOT_FMT(
            func != nullptr, "Failed to load op symbol %s", symbolName);
    return func;
}

} // namespace

// A5 (Ascend950) 走 *With950 专用算子；A2/A3 (Ascend910B / Ascend910_93)
// 走基算子。两者 aclnn 接口签名一致，仅符号名不同。
bool isAscend950() {
    const auto& socName = NpuSocInfo::getInstance().getSocName();
    return socName.rfind("Ascend950", 0) == 0;
}

int64_t topkFastFlags() {
    // TopK 打包排序开关，编码进 attrs[7] 高位（低 16 位仍是 quickTopk）：
    //   bit32 = 末次重排（ReorderLastBlock）走 packed sort
    //   bit33 = stage two 的 burst 排序走 packed sort
    // 只在 A5(Ascend950) 上启用；A2/A3(Ascend910B / Ascend910_93)
    // 保持原堆实现。
    constexpr int64_t kPackedFlags = (int64_t{1} << 32) | (int64_t{1} << 33);
    static const int64_t flags = isAscend950() ? kPackedFlags : 0;
    return flags;
}

bool skipMDistMemset() {
    static const bool skip = isAscend950();
    return skip;
}

const FlatTopkCpuOps& getFlatTopkCpuOps() {
    static const FlatTopkCpuOps ops = {
            loadRequiredOp<aclnnFaissTopkFlatCpuGetWorkspaceSizeFuncType>(
                    "aclnnFaissTopkFlatCpuGetWorkspaceSize"),
            loadRequiredOp<aclnnFaissTopkFlatCpuFuncType>(
                    "aclnnFaissTopkFlatCpu")};
    return ops;
}

const FlatDistanceIPOps& getFlatDistanceIPOps() {
    static const FlatDistanceIPOps ops = isAscend950()
            ? FlatDistanceIPOps{loadRequiredOp<aclnnFaissDistFlatIpGetWorkspaceSizeFuncType>("aclnnFaissDistFlatIpWith950GetWorkspaceSize"), loadRequiredOp<aclnnFaissDistFlatIpFuncType>("aclnnFaissDistFlatIpWith950")}
            : FlatDistanceIPOps{
                      loadRequiredOp<
                              aclnnFaissDistFlatIpGetWorkspaceSizeFuncType>(
                              "aclnnFaissDistFlatIpGetWorkspaceSize"),
                      loadRequiredOp<aclnnFaissDistFlatIpFuncType>(
                              "aclnnFaissDistFlatIp")};
    return ops;
}

const FlatDistanceL2Ops& getFlatDistanceL2Ops() {
    static const FlatDistanceL2Ops ops = isAscend950()
            ? FlatDistanceL2Ops{loadRequiredOp<aclnnFaissDistFlatL2GetWorkspaceSizeFuncType>("aclnnFaissDistFlatL2With950GetWorkspaceSize"), loadRequiredOp<aclnnFaissDistFlatL2FuncType>("aclnnFaissDistFlatL2With950")}
            : FlatDistanceL2Ops{
                      loadRequiredOp<
                              aclnnFaissDistFlatL2GetWorkspaceSizeFuncType>(
                              "aclnnFaissDistFlatL2GetWorkspaceSize"),
                      loadRequiredOp<aclnnFaissDistFlatL2FuncType>(
                              "aclnnFaissDistFlatL2")};
    return ops;
}

const FlatDistanceInt8L2Ops& getFlatDistanceInt8L2Ops() {
    static const FlatDistanceInt8L2Ops ops = isAscend950()
            ? FlatDistanceInt8L2Ops{loadRequiredOp<aclnnFaissDistFlatInt8L2GetWorkspaceSizeFuncType>("aclnnFaissDistFlatInt8L2With950GetWorkspaceSize"), loadRequiredOp<aclnnFaissDistFlatInt8L2FuncType>("aclnnFaissDistFlatInt8L2With950")}
            : FlatDistanceInt8L2Ops{
                      loadRequiredOp<
                              aclnnFaissDistFlatInt8L2GetWorkspaceSizeFuncType>(
                              "aclnnFaissDistFlatInt8L2GetWorkspaceSize"),
                      loadRequiredOp<aclnnFaissDistFlatInt8L2FuncType>(
                              "aclnnFaissDistFlatInt8L2")};
    return ops;
}

const FlatDistanceInt8CosOps& getFlatDistanceInt8CosOps() {
    static const FlatDistanceInt8CosOps ops = isAscend950()
            ? FlatDistanceInt8CosOps{loadRequiredOp<aclnnFaissDistFlatInt8CosGetWorkspaceSizeFuncType>("aclnnFaissDistFlatInt8CosWith950GetWorkspaceSize"), loadRequiredOp<aclnnFaissDistFlatInt8CosFuncType>("aclnnFaissDistFlatInt8CosWith950")}
            : FlatDistanceInt8CosOps{
                      loadRequiredOp<
                              aclnnFaissDistFlatInt8CosGetWorkspaceSizeFuncType>(
                              "aclnnFaissDistFlatInt8CosGetWorkspaceSize"),
                      loadRequiredOp<aclnnFaissDistFlatInt8CosFuncType>(
                              "aclnnFaissDistFlatInt8Cos")};
    return ops;
}

const FlatDistanceHammingOps& getFlatDistanceHammingOps() {
    static const FlatDistanceHammingOps ops = {
            loadRequiredOp<aclnnFaissDistFlatHammingGetWorkspaceSizeFuncType>(
                    "aclnnFaissDistFlatHammingGetWorkspaceSize"),
            loadRequiredOp<aclnnFaissDistFlatHammingFuncType>(
                    "aclnnFaissDistFlatHamming")};
    return ops;
}

const FlatDistanceBinaryFloatOps& getFlatDistanceBinaryFloatOps() {
    static const FlatDistanceBinaryFloatOps ops = {
            loadRequiredOp<aclnnFaissDistBinaryFloatGetWorkspaceSizeFuncType>(
                    "aclnnFaissDistBinaryFloatGetWorkspaceSize"),
            loadRequiredOp<aclnnFaissDistBinaryFloatFuncType>(
                    "aclnnFaissDistBinaryFloat")};
    return ops;
}

} // namespace npu
} // namespace faiss
