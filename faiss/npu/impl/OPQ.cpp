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

#include <faiss/npu/impl/OPQ.h>

#include "aclnnop/aclnn_mm.h"
#include "aclnnop/aclnn_svd.h"

#include <faiss/impl/FaissAssert.h>
#include <faiss/npu/impl/IndexUtils.h>
#include <faiss/npu/utils/AclTensorUtils.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/NpuSocInfo.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/random.h>
#include <faiss/utils/utils.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>
#include <utility>

namespace faiss {
namespace npu {

using aclnnFaissDistFlatExtremaFp32GetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* query,
        const aclTensor* codes,
        const aclTensor* codesDouble,
        const int64_t metricType,
        aclTensor* distResult,
        aclTensor* minResult,
        aclTensor* flag,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);

using aclnnFaissDistFlatExtremaFp32FuncType = aclnnStatus (*)(
        void* workspace,
        uint64_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream);

using aclnnFaissTopkFlatFp32CpuGetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* indists,
        const aclTensor* vmdists,
        const aclTensor* size,
        const aclTensor* opflag,
        const aclTensor* attr,
        const int64_t topk,
        aclTensor* outdists,
        aclTensor* outlabels,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);

using aclnnFaissTopkFlatFp32CpuFuncType = aclnnStatus (*)(
        void* workspace,
        uint64_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream);

namespace {

// OPQ 子量化器 k-means 使用的常量
constexpr int OPQ_PQ_BURST_LEN = 64;
constexpr int OPQ_PQ_SIZE_ALIGN = 8;
constexpr int OPQ_PQ_FLAG_SIZE = 16;
constexpr int OPQ_TOPK_ATTR_IDX_COUNT = 9;
// 与 IVFPQ 分块策略一致, 按 512MB 自适应每批行数, 避免大底库 OOM。
constexpr size_t OPQ_BATCH_BUDGET_BYTES = 512ULL * 1024 * 1024;
constexpr double OPQ_VERBOSE_CONVERGENCE_TOL = 1e-6;

static double computeReconstructionError(
        idx_t n,
        int dim,
        const float* source,
        const float* reconstruction) {
    double error = 0.0;
    for (idx_t i = 0; i < n; ++i) {
        const float* sourceRow = source + i * dim;
        const float* reconstructionRow = reconstruction + i * dim;
        for (int j = 0; j < dim; ++j) {
            const double diff =
                    static_cast<double>(sourceRow[j]) - reconstructionRow[j];
            error += diff * diff;
        }
    }
    return error / static_cast<double>(n);
}

// 距离/topk 算子函数指针
const aclnnFaissDistFlatExtremaFp32GetWorkspaceSizeFuncType&
getDistanceGetWorkspaceSize() {
    static const auto fn =
            getOpApiFunc<aclnnFaissDistFlatExtremaFp32GetWorkspaceSizeFuncType>(
                    "aclnnFaissDistFlatExtremaFp32GetWorkspaceSize");
    FAISS_THROW_IF_NOT_MSG(
            fn != nullptr,
            "aclnnFaissDistFlatExtremaFp32GetWorkspaceSize not found");
    return fn;
}

const aclnnFaissDistFlatExtremaFp32FuncType& getDistanceExec() {
    static const auto fn = getOpApiFunc<aclnnFaissDistFlatExtremaFp32FuncType>(
            "aclnnFaissDistFlatExtremaFp32");
    FAISS_THROW_IF_NOT_MSG(
            fn != nullptr, "aclnnFaissDistFlatExtremaFp32 not found");
    return fn;
}

const aclnnFaissTopkFlatFp32CpuGetWorkspaceSizeFuncType&
getTopkGetWorkspaceSize() {
    static const auto fn =
            getOpApiFunc<aclnnFaissTopkFlatFp32CpuGetWorkspaceSizeFuncType>(
                    "aclnnFaissTopkFlatFp32CpuGetWorkspaceSize");
    FAISS_THROW_IF_NOT_MSG(
            fn != nullptr,
            "aclnnFaissTopkFlatFp32CpuGetWorkspaceSize not found");
    return fn;
}

const aclnnFaissTopkFlatFp32CpuFuncType& getTopkExec() {
    static const auto fn = getOpApiFunc<aclnnFaissTopkFlatFp32CpuFuncType>(
            "aclnnFaissTopkFlatFp32Cpu");
    FAISS_THROW_IF_NOT_MSG(
            fn != nullptr, "aclnnFaissTopkFlatFp32Cpu not found");
    return fn;
}

// 构造 ND 连续布局的 aclTensor (描述 device 内存的视图)
aclTensor* makeDeviceTensor(
        const std::vector<int64_t>& shape,
        const std::vector<int64_t>& strides,
        aclDataType dtype,
        void* data,
        const char* opName) {
    aclTensor* t = aclCreateTensor(
            shape.data(),
            static_cast<int64_t>(shape.size()),
            dtype,
            strides.data(),
            0,
            ACL_FORMAT_ND,
            shape.data(),
            static_cast<int64_t>(shape.size()),
            data);
    FAISS_THROW_IF_NOT_FMT(t != nullptr, "%s aclCreateTensor failed", opName);
    return t;
}

// k-means 质心初始化: 从数据中随机抽 nlist 个点作为初始质心
void initCentroidsRandom(
        idx_t n,
        int dim,
        int nlist,
        const float* x,
        std::vector<float>& centroids) {
    std::vector<int> perm(n);
    rand_perm(perm.data(), n, 1235);
    centroids.resize(static_cast<size_t>(nlist) * dim);
    for (int c = 0; c < nlist; c++) {
        memcpy(centroids.data() + static_cast<size_t>(c) * dim,
               x + static_cast<size_t>(perm[c]) * dim,
               sizeof(float) * dim);
    }
}

} // namespace

OPQ::OPQ(std::shared_ptr<NpuResources> resources, int d, int M, int d2)
        : resources_(std::move(resources)), d_(d), M_(M), d2_(d2) {
    FAISS_THROW_IF_NOT_MSG(
            resources_ != nullptr, "NpuResources must not be null");
    FAISS_THROW_IF_NOT_MSG(d_ > 0, "input dimension (d) must be positive");
    FAISS_THROW_IF_NOT_MSG(
            M_ > 0, "number of subquantizers (M) must be positive");
    FAISS_THROW_IF_NOT_MSG(d2_ > 0, "output dimension (d2) must be positive");
    FAISS_THROW_IF_NOT_MSG(
            d2_ % M_ == 0,
            "output dimension (d2) must be a multiple of M for OPQ training");
}

OPQ::~OPQ() {
    auto freeBuf = [](void*& p) {
        if (p) {
            aclrtFree(p);
            p = nullptr;
        }
    };
    freeBuf(cache_.mmA);
    freeBuf(cache_.mmB);
    freeBuf(cache_.mmC);
    freeBuf(cache_.mmWs);
    freeBuf(cache_.svdIn);
    freeBuf(cache_.svdSigma);
    freeBuf(cache_.svdU);
    freeBuf(cache_.svdV);
    freeBuf(cache_.svdWs);
    freeBuf(cache_.distQ);
    freeBuf(cache_.distC);
    freeBuf(cache_.distCs);
    freeBuf(cache_.distD);
    freeBuf(cache_.distMd);
    freeBuf(cache_.distFlag);
    freeBuf(cache_.distSizes);
    freeBuf(cache_.distAttr);
    freeBuf(cache_.distOd);
    freeBuf(cache_.distOl);
    freeBuf(cache_.distWs);
    freeBuf(cache_.topkWs);
    freeBuf(cache_.atDev);
}

void* OPQ::ensureBuffer_(void*& ptr, size_t& bytes, size_t need) const {
    if (need > 0 && ptr && bytes >= need) {
        return ptr;
    }
    if (ptr) {
        aclrtFree(ptr);
        ptr = nullptr;
        bytes = 0;
    }
    if (need == 0) {
        return nullptr;
    }
    FAISS_THROW_IF_NOT_FMT(
            aclrtMalloc(&ptr, need, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
            "aclrtMalloc(%zu bytes) failed",
            need);
    bytes = need;
    return ptr;
}

void OPQ::setNumSubQuantizers(int M) {
    FAISS_THROW_IF_NOT_MSG(M > 0, "M must be positive");
    FAISS_THROW_IF_NOT_MSG(
            d2_ % M == 0, "d2 must be a multiple of M for OPQ training");
    M_ = M;
}

// ============================================================
// host <-> device GEMM via aclnnMm: C(n*m) = A(n*k) @ B(k*m)
// ============================================================
void OPQ::matmul_(
        int64_t n,
        int64_t k,
        int64_t m,
        const float* A,
        const float* B,
        float* C,
        bool bOnDevice) const {
    FAISS_THROW_IF_NOT(n > 0 && k > 0 && m > 0);
    FAISS_THROW_IF_NOT(A && B && C);

    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();

    const size_t aBytes = static_cast<size_t>(n) * k * sizeof(float);
    const size_t bBytes = static_cast<size_t>(k) * m * sizeof(float);
    const size_t cBytes = static_cast<size_t>(n) * m * sizeof(float);

    // 复用缓存中的设备缓冲, 避免每次调用 aclrtMalloc/aclrtFree。
    void* aDev = ensureBuffer_(cache_.mmA, cache_.mmABytes, aBytes);
    void* bDev = bOnDevice ? const_cast<void*>(static_cast<const void*>(B))
                           : ensureBuffer_(cache_.mmB, cache_.mmBBytes, bBytes);
    void* cDev = ensureBuffer_(cache_.mmC, cache_.mmCBytes, cBytes);
    void* workspace = nullptr;
    AclTensorGuard aTensor, bTensor, cTensor;
    aclOpExecutor* executor = nullptr;

    auto check = [](aclError ret, const char* msg) {
        FAISS_THROW_IF_NOT_FMT(
                ret == ACL_SUCCESS, "aclnnMm %s failed: %d", msg, (int)ret);
    };

    check(aclrtMemcpy(aDev, aBytes, A, aBytes, ACL_MEMCPY_HOST_TO_DEVICE),
          "aclrtMemcpy(A)");
    if (!bOnDevice) {
        check(aclrtMemcpy(bDev, bBytes, B, bBytes, ACL_MEMCPY_HOST_TO_DEVICE),
              "aclrtMemcpy(B)");
    }

    std::vector<int64_t> aShape{n, k};
    std::vector<int64_t> bShape{k, m};
    std::vector<int64_t> cShape{n, m};
    std::vector<int64_t> aStrides(2, 1);
    aStrides[0] = k;
    std::vector<int64_t> bStrides(2, 1);
    bStrides[0] = m;
    std::vector<int64_t> cStrides(2, 1);
    cStrides[0] = m;

    aTensor = AclTensorGuard(
            makeDeviceTensor(aShape, aStrides, ACL_FLOAT, aDev, "aclnnMm"));
    bTensor = AclTensorGuard(
            makeDeviceTensor(bShape, bStrides, ACL_FLOAT, bDev, "aclnnMm"));
    cTensor = AclTensorGuard(
            makeDeviceTensor(cShape, cStrides, ACL_FLOAT, cDev, "aclnnMm"));

    int8_t cubeMathType = 1;
    uint64_t workspaceSize = 0;
    check(aclnnMmGetWorkspaceSize(
                  aTensor,
                  bTensor,
                  cTensor,
                  cubeMathType,
                  &workspaceSize,
                  &executor),
          "aclnnMmGetWorkspaceSize");
    if (workspaceSize > 0) {
        workspace = ensureBuffer_(cache_.mmWs, cache_.mmWsBytes, workspaceSize);
    }
    check(aclnnMm(workspace, workspaceSize, executor, stream), "aclnnMm");

    check(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
    check(aclrtMemcpy(C, cBytes, cDev, cBytes, ACL_MEMCPY_DEVICE_TO_HOST),
          "aclrtMemcpy(C)");
}

// ============================================================
// host A^T @ host B via aclnnMm with non-contiguous (transposed) stride
// view, 省去 host 转置或 aclnnTransposeV2 算子。aclnnMm 官方文档明确
// 支持非连续 Tensor, 这里通过 strides 表达转置视图直接喂给 GEMM。
//   C(n*m) = A^T(n*k) @ B(k*m)
// A 物理 row-major (k*n), 逻辑视图 A^T: shape={n,k}, strides={1,n}。
// 缓冲复用 cache_.mmA/mmB/mmC/mmWs (与 matmul_ 一致)。
// ============================================================
void OPQ::matmulTransposeA_(
        int64_t n,
        int64_t k,
        int64_t m,
        const float* A,
        const float* B,
        float* C) const {
    FAISS_THROW_IF_NOT(n > 0 && k > 0 && m > 0);
    FAISS_THROW_IF_NOT(A && B && C);

    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();

    const size_t aBytes = static_cast<size_t>(k) * n * sizeof(float);
    const size_t bBytes = static_cast<size_t>(k) * m * sizeof(float);
    const size_t cBytes = static_cast<size_t>(n) * m * sizeof(float);

    void* aDev = ensureBuffer_(cache_.mmA, cache_.mmABytes, aBytes);
    void* bDev = ensureBuffer_(cache_.mmB, cache_.mmBBytes, bBytes);
    void* cDev = ensureBuffer_(cache_.mmC, cache_.mmCBytes, cBytes);
    void* workspace = nullptr;
    AclTensorGuard aTensor, bTensor, cTensor;
    aclOpExecutor* executor = nullptr;

    auto check = [](aclError ret, const char* msg) {
        FAISS_THROW_IF_NOT_FMT(
                ret == ACL_SUCCESS, "aclnnMm %s failed: %d", msg, (int)ret);
    };

    check(aclrtMemcpy(aDev, aBytes, A, aBytes, ACL_MEMCPY_HOST_TO_DEVICE),
          "aclrtMemcpy(A)");
    check(aclrtMemcpy(bDev, bBytes, B, bBytes, ACL_MEMCPY_HOST_TO_DEVICE),
          "aclrtMemcpy(B)");

    // 物理 A 是 k×n row-major (data[i*n + j]); 逻辑 A^T 为 {n,k}, 转置
    // 视图 strides={1,n}: dim0(j) 步长 1, dim1(i) 步长 n。
    std::vector<int64_t> aShape{n, k};
    std::vector<int64_t> aStrides{1, n};
    std::vector<int64_t> bShape{k, m};
    std::vector<int64_t> bStrides{m, 1};
    std::vector<int64_t> cShape{n, m};
    std::vector<int64_t> cStrides{m, 1};

    aTensor = AclTensorGuard(
            makeDeviceTensor(aShape, aStrides, ACL_FLOAT, aDev, "aclnnMm"));
    bTensor = AclTensorGuard(
            makeDeviceTensor(bShape, bStrides, ACL_FLOAT, bDev, "aclnnMm"));
    cTensor = AclTensorGuard(
            makeDeviceTensor(cShape, cStrides, ACL_FLOAT, cDev, "aclnnMm"));

    int8_t cubeMathType = 1;
    uint64_t workspaceSize = 0;
    check(aclnnMmGetWorkspaceSize(
                  aTensor,
                  bTensor,
                  cTensor,
                  cubeMathType,
                  &workspaceSize,
                  &executor),
          "aclnnMmGetWorkspaceSize");
    if (workspaceSize > 0) {
        workspace = ensureBuffer_(cache_.mmWs, cache_.mmWsBytes, workspaceSize);
    }
    check(aclnnMm(workspace, workspaceSize, executor, stream), "aclnnMm");

    check(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
    check(aclrtMemcpy(C, cBytes, cDev, cBytes, ACL_MEMCPY_DEVICE_TO_HOST),
          "aclrtMemcpy(C)");
}

// ============================================================
// host <-> device SVD via aclnnSvd.
// 输入 xxr (d2 x d, 行主序 host), 计算 xxr = U * diag(S) * VT^T。
// 输出缓冲按与 CPU LAPACK sgesvd 相同的列主序布局填充, 因此调用方
// 读取 U / VT 的方式与原先 host 回退路径完全一致:
//   vt       存左奇异向量 U (d2 x d2, 列主序)
//   u        存右奇异向量转置 VT (d x d, 列主序)
//   sing_val 存奇异值 (min(d2, d))
// ============================================================
void OPQ::svd_(
        int d2,
        int d,
        const float* xxr,
        std::vector<float>& vt,
        std::vector<float>& u,
        std::vector<float>& sing_val) const {
    FAISS_THROW_IF_NOT(d2 > 0 && d > 0 && xxr);
    const int k = std::min(d2, d);
    FAISS_THROW_IF_NOT(vt.size() == (size_t)d2 * d2);
    FAISS_THROW_IF_NOT(u.size() == (size_t)d * d);
    FAISS_THROW_IF_NOT(sing_val.size() >= (size_t)k);

    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();

    const size_t inBytes = static_cast<size_t>(d2) * d * sizeof(float);
    const size_t sigmaBytes = static_cast<size_t>(k) * sizeof(float);
    const size_t uBytes = static_cast<size_t>(d2) * d2 * sizeof(float);
    const size_t vBytes = static_cast<size_t>(d) * d * sizeof(float);

    // 复用缓存中的设备缓冲, 避免每次调用 aclrtMalloc/aclrtFree。
    void* inDev = ensureBuffer_(cache_.svdIn, cache_.svdInBytes, inBytes);
    void* sigmaDev =
            ensureBuffer_(cache_.svdSigma, cache_.svdSigmaBytes, sigmaBytes);
    void* uDev = ensureBuffer_(cache_.svdU, cache_.svdUBytes, uBytes);
    void* vDev = ensureBuffer_(cache_.svdV, cache_.svdVBytes, vBytes);
    void* workspace = nullptr;
    AclTensorGuard inTensor, sigmaTensor, uTensor, vTensor;
    aclOpExecutor* executor = nullptr;

    auto check = [](aclError ret, const char* msg) {
        FAISS_THROW_IF_NOT_FMT(
                ret == ACL_SUCCESS, "aclnnSvd %s failed: %d", msg, (int)ret);
    };

    check(aclrtMemcpy(inDev, inBytes, xxr, inBytes, ACL_MEMCPY_HOST_TO_DEVICE),
          "aclrtMemcpy(xxr)");

    std::vector<int64_t> inShape{d2, d};
    std::vector<int64_t> inStrides{d, 1};
    std::vector<int64_t> sigmaShape{k};
    std::vector<int64_t> sigmaStrides{1};
    std::vector<int64_t> uShape{d2, d2};
    std::vector<int64_t> uStrides{d2, 1};
    std::vector<int64_t> vShape{d, d};
    std::vector<int64_t> vStrides{d, 1};
    inTensor = AclTensorGuard(
            makeDeviceTensor(inShape, inStrides, ACL_FLOAT, inDev, "aclnnSvd"));
    sigmaTensor = AclTensorGuard(makeDeviceTensor(
            sigmaShape, sigmaStrides, ACL_FLOAT, sigmaDev, "aclnnSvd"));
    uTensor = AclTensorGuard(
            makeDeviceTensor(uShape, uStrides, ACL_FLOAT, uDev, "aclnnSvd"));
    vTensor = AclTensorGuard(
            makeDeviceTensor(vShape, vStrides, ACL_FLOAT, vDev, "aclnnSvd"));

    // fullMatrices = true: u:[d2,d2], sigma:[k], v:[d,d]; computeUV = true
    uint64_t workspaceSize = 0;
    check(aclnnSvdGetWorkspaceSize(
                  inTensor,
                  /*fullMatrices=*/true,
                  /*computeUV=*/true,
                  sigmaTensor,
                  uTensor,
                  vTensor,
                  &workspaceSize,
                  &executor),
          "aclnnSvdGetWorkspaceSize");
    if (workspaceSize > 0) {
        workspace =
                ensureBuffer_(cache_.svdWs, cache_.svdWsBytes, workspaceSize);
    }
    check(aclnnSvd(workspace, workspaceSize, executor, stream), "aclnnSvd");

    check(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");

    // 左奇异矩阵 U (d2 x d2, 行主序) -> 转成列主序存入 vt: vt[i + j*d2] =
    // U_rm[i*d2 + j]
    std::vector<float> uHost(uBytes / sizeof(float));
    check(aclrtMemcpy(
                  uHost.data(),
                  uBytes,
                  uDev,
                  uBytes,
                  ACL_MEMCPY_DEVICE_TO_HOST),
          "aclrtMemcpy(u)");
    for (int i = 0; i < d2; i++) {
        for (int j = 0; j < d2; j++) {
            vt[i + j * d2] = uHost[i * d2 + j];
        }
    }
    // 右奇异矩阵 V (d x d, 行主序) -> VT(i,j) = V(j,i), 列主序存 u: u[i + j*d]
    // = V_rm[j*d + i]
    std::vector<float> vHost(vBytes / sizeof(float));
    check(aclrtMemcpy(
                  vHost.data(),
                  vBytes,
                  vDev,
                  vBytes,
                  ACL_MEMCPY_DEVICE_TO_HOST),
          "aclrtMemcpy(v)");
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) {
            u[i + j * d] = vHost[j * d + i];
        }
    }
    check(aclrtMemcpy(
                  sing_val.data(),
                  sigmaBytes,
                  sigmaDev,
                  sigmaBytes,
                  ACL_MEMCPY_DEVICE_TO_HOST),
          "aclrtMemcpy(sigma)");
}

// ============================================================
// apply: xt (n * d2) = x (n * d) @ A^T
// ============================================================
void OPQ::apply(idx_t n, const float* x, const float* A, float* xt) const {
    FAISS_THROW_IF_NOT(n > 0 && x && A && xt);

    // CPU apply_noalloc: xt[i][j] = sum_k A[j][k] * x[i][k],
    // 即 xt = x @ A^T。A 为 d2 x d 行主序 (行距 d), 构造 at (d x d2 行主序)
    // 使 at[k][j] = A[j][k]。
    // A 在训练完成后保持不变: 缓存其设备侧 A^T 副本, 仅在 A 内容变化时
    // 重建 host 转置并重新上传, 避免每次 apply 都做转置 + H2D。
    const size_t aCount = static_cast<size_t>(d_) * d2_;
    if (aHostCache_.size() != aCount ||
        memcmp(aHostCache_.data(), A, aCount * sizeof(float)) != 0) {
        std::vector<float> at(aCount);
        for (int k = 0; k < d_; ++k) {
            for (int j = 0; j < d2_; ++j) {
                at[static_cast<size_t>(k) * d2_ + j] =
                        A[static_cast<size_t>(j) * d_ + k];
            }
        }
        void* atDev = ensureBuffer_(
                cache_.atDev, cache_.atDevBytes, aCount * sizeof(float));
        FAISS_THROW_IF_NOT_MSG(
                aclrtMemcpy(
                        atDev,
                        aCount * sizeof(float),
                        at.data(),
                        aCount * sizeof(float),
                        ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
                "aclrtMemcpy(A^T) failed");
        aHostCache_.assign(A, A + aCount);
    }

    // 分批 GEMM 避免大底库一次性上传 x 超出显存。
    const size_t perRowBytes = static_cast<size_t>(d_ + d2_) * sizeof(float);
    const idx_t chunkRows = std::max<idx_t>(
            1, static_cast<idx_t>(OPQ_BATCH_BUDGET_BYTES / perRowBytes));
    for (idx_t off = 0; off < n; off += chunkRows) {
        const idx_t rows = std::min<idx_t>(chunkRows, n - off);
        matmul_(rows,
                d_,
                d2_,
                x + off * d_,
                static_cast<const float*>(cache_.atDev),
                xt + off * d2_,
                /*bOnDevice=*/true);
    }
}

// ============================================================
// distAssign_: 计算 x (n*dim) 到 centroids (nlist*dim) 的全量 L2 距离
// 矩阵并取最近质心 (argmin), 使用与 IVFPQ 相同的自定义算子:
//   aclnnFaissDistFlatExtremaFp32  (距离 + 每块最小距离)
//   aclnnFaissTopkFlatFp32Cpu           (topk=1 -> argmin)
// ============================================================
void OPQ::distAssign_(
        idx_t n,
        int dim,
        int nlist,
        const float* x,
        const float* centroids,
        std::vector<int64_t>& assign,
        void* xDev) const {
    FAISS_THROW_IF_NOT(n > 0 && dim > 0 && nlist > 0);
    FAISS_THROW_IF_NOT(x && centroids);
    FAISS_THROW_IF_NOT_MSG(
            nlist % OPQ_PQ_BURST_LEN == 0,
            "NPU OPQ k-means requires nlist (ksub) to be a multiple of 64");

    const auto& distGetWs = getDistanceGetWorkspaceSize();
    const auto& distExec = getDistanceExec();
    const auto& topkGetWs = getTopkGetWorkspaceSize();
    const auto& topkExec = getTopkExec();
    FAISS_THROW_IF_NOT_MSG(
            distGetWs && distExec && topkGetWs && topkExec,
            "Failed to load custom ops for NPU OPQ k-means");

    const int coreNum = NpuSocInfo::getInstance().getCoreNum();
    constexpr int OPQ_PQ_BLOCK_CAP = 16384 * 16;
    const int blockSize = std::gcd(nlist, OPQ_PQ_BLOCK_CAP);
    const int blockNum = nlist / blockSize;
    const int64_t minDistSizePerBlock = blockSize / OPQ_PQ_BURST_LEN * 2;
    const int64_t totalMinDistSize = nlist / OPQ_PQ_BURST_LEN * 2;

    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();

    // ---- nlist 侧固定缓冲 (与 n 无关, 分配一次复用) ----
    const size_t cBytes = static_cast<size_t>(nlist) * dim * sizeof(float);
    const size_t csBytes = static_cast<size_t>(nlist) * sizeof(float);
    const size_t flagBytes =
            static_cast<size_t>(coreNum) * OPQ_PQ_FLAG_SIZE * sizeof(uint16_t);
    const size_t sizesBytes = static_cast<size_t>(blockNum) * coreNum *
            OPQ_PQ_SIZE_ALIGN * sizeof(uint32_t);
    const size_t attrBytes =
            static_cast<size_t>(OPQ_TOPK_ATTR_IDX_COUNT) * sizeof(int64_t);

    void* cDev = ensureBuffer_(cache_.distC, cache_.distCBytes, cBytes);
    void* csDev = ensureBuffer_(cache_.distCs, cache_.distCsBytes, csBytes);
    void* flagDev =
            ensureBuffer_(cache_.distFlag, cache_.distFlagBytes, flagBytes);
    void* sizesDev =
            ensureBuffer_(cache_.distSizes, cache_.distSizesBytes, sizesBytes);
    void* attrDev =
            ensureBuffer_(cache_.distAttr, cache_.distAttrBytes, attrBytes);

    // 质心平方范数 host -> device
    std::vector<float> codesDouble(nlist);
    for (int c = 0; c < nlist; c++) {
        double s = 0;
        const float* pc = centroids + static_cast<size_t>(c) * dim;
        for (int j = 0; j < dim; j++) {
            s += (double)pc[j] * pc[j];
        }
        codesDouble[c] = (float)s;
    }
    FAISS_THROW_IF_NOT_MSG(
            aclrtMemcpy(
                    cDev,
                    cBytes,
                    centroids,
                    cBytes,
                    ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
            "memcpy codes failed");
    FAISS_THROW_IF_NOT_MSG(
            aclrtMemcpy(
                    csDev,
                    csBytes,
                    codesDouble.data(),
                    csBytes,
                    ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
            "memcpy codesDouble failed");

    // topk 算子固定输入 (sizes/attrs, 与 n 无关)
    std::vector<uint32_t> sizesHost(blockNum * coreNum * OPQ_PQ_SIZE_ALIGN, 0);
    sizesHost[0] = static_cast<uint32_t>(blockSize);
    std::vector<int64_t> attrsHost = {
            1, 1, OPQ_PQ_BURST_LEN, blockNum, 0, 1, 0, 1, blockSize};
    FAISS_THROW_IF_NOT_MSG(
            aclrtMemcpy(
                    sizesDev,
                    sizesBytes,
                    sizesHost.data(),
                    sizesBytes,
                    ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
            "memcpy sizes failed");
    FAISS_THROW_IF_NOT_MSG(
            aclrtMemcpy(
                    attrDev,
                    attrBytes,
                    attrsHost.data(),
                    attrBytes,
                    ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
            "memcpy attrs failed");

    const size_t perRowBytes = static_cast<size_t>(nlist) * sizeof(float) +
            static_cast<size_t>(totalMinDistSize) * sizeof(float) +
            sizeof(float) + sizeof(int64_t);
    const idx_t chunkRows = std::max<idx_t>(
            1, static_cast<idx_t>(OPQ_BATCH_BUDGET_BYTES / perRowBytes));

    assign.resize(n);
    for (idx_t off = 0; off < n; off += chunkRows) {
        const idx_t rows = std::min<idx_t>(chunkRows, n - off);

        const size_t qBytes = static_cast<size_t>(rows) * dim * sizeof(float);
        const size_t dBytes = static_cast<size_t>(rows) * nlist * sizeof(float);
        const size_t mdBytes =
                static_cast<size_t>(rows) * totalMinDistSize * sizeof(float);
        const size_t odBytes = static_cast<size_t>(rows) * sizeof(float);
        const size_t olBytes = static_cast<size_t>(rows) * sizeof(int64_t);

        // qDev: xDev 已提供则取偏移视图, 否则上传本批
        void* qDev;
        if (xDev != nullptr) {
            qDev = static_cast<float*>(xDev) + off * dim;
        } else {
            qDev = ensureBuffer_(cache_.distQ, cache_.distQBytes, qBytes);
            FAISS_THROW_IF_NOT_MSG(
                    aclrtMemcpy(
                            qDev,
                            qBytes,
                            x + off * dim,
                            qBytes,
                            ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
                    "memcpy queries failed");
        }
        void* dDev = ensureBuffer_(cache_.distD, cache_.distDBytes, dBytes);
        void* mdDev = ensureBuffer_(cache_.distMd, cache_.distMdBytes, mdBytes);
        void* odDev = ensureBuffer_(cache_.distOd, cache_.distOdBytes, odBytes);
        void* olDev = ensureBuffer_(cache_.distOl, cache_.distOlBytes, olBytes);

        FAISS_THROW_IF_NOT_MSG(
                aclrtMemset(flagDev, flagBytes, 0, flagBytes) == ACL_SUCCESS,
                "memset flag failed");

        // ---- 第一段: L2 距离 ----
        AclTensorGuard qT, cT, csT, dT, mdT, fT;
        ACL_VERIFY(CreateAclTensorFromDevice(
                qDev, {rows, dim}, ACL_FLOAT, qT.put()));
        ACL_VERIFY(CreateAclTensorFromDevice(
                cDev, {nlist, dim}, ACL_FLOAT, cT.put()));
        ACL_VERIFY(CreateAclTensorFromDevice(
                csDev, {nlist}, ACL_FLOAT, csT.put()));
        ACL_VERIFY(CreateAclTensorFromDevice(
                dDev, {rows, nlist}, ACL_FLOAT, dT.put()));
        ACL_VERIFY(CreateAclTensorFromDevice(
                mdDev, {rows, totalMinDistSize}, ACL_FLOAT, mdT.put()));
        ACL_VERIFY(CreateAclTensorFromDevice(
                flagDev, {coreNum, OPQ_PQ_FLAG_SIZE}, ACL_UINT16, fT.put()));

        uint64_t distWsSize = 0;
        aclOpExecutor* distExecutor = nullptr;
        ACL_VERIFY(distGetWs(
                qT, cT, csT, 1, dT, mdT, fT, &distWsSize, &distExecutor));
        void* distWs = nullptr;
        if (distWsSize > 0) {
            distWs = ensureBuffer_(
                    cache_.distWs, cache_.distWsBytes, distWsSize);
        }
        ACL_VERIFY(distExec(distWs, distWsSize, distExecutor, stream));

        // ---- 第二段: topk=1 取最近质心 ----
        AclTensorGuard dT2, mdT2, sT, fT2, aT, odT, olT;
        ACL_VERIFY(CreateAclTensorFromDevice(
                dDev, {blockNum, rows, blockSize}, ACL_FLOAT, dT2.put()));
        ACL_VERIFY(CreateAclTensorFromDevice(
                mdDev,
                {blockNum, rows, minDistSizePerBlock},
                ACL_FLOAT,
                mdT2.put()));
        ACL_VERIFY(CreateAclTensorFromDevice(
                sizesDev,
                {blockNum, coreNum, OPQ_PQ_SIZE_ALIGN},
                ACL_UINT32,
                sT.put()));
        ACL_VERIFY(CreateAclTensorFromDevice(
                flagDev,
                {blockNum, coreNum, OPQ_PQ_FLAG_SIZE},
                ACL_UINT16,
                fT2.put()));
        ACL_VERIFY(CreateAclTensorFromDevice(
                attrDev, {OPQ_TOPK_ATTR_IDX_COUNT}, ACL_INT64, aT.put()));
        ACL_VERIFY(CreateAclTensorFromDevice(
                odDev, {rows, 1}, ACL_FLOAT, odT.put()));
        ACL_VERIFY(CreateAclTensorFromDevice(
                olDev, {rows, 1}, ACL_INT64, olT.put()));

        uint64_t topkWsSize = 0;
        aclOpExecutor* topkExecutor = nullptr;
        ACL_VERIFY(topkGetWs(
                dT2,
                mdT2,
                sT,
                fT2,
                aT,
                1, // topk = 1 nearest centroid
                odT,
                olT,
                &topkWsSize,
                &topkExecutor));
        void* topkWs = nullptr;
        if (topkWsSize > 0) {
            topkWs = ensureBuffer_(
                    cache_.topkWs, cache_.topkWsBytes, topkWsSize);
        }
        ACL_VERIFY(topkExec(topkWs, topkWsSize, topkExecutor, stream));

        FAISS_THROW_IF_NOT_MSG(
                aclrtSynchronizeStream(stream) == ACL_SUCCESS,
                "aclrtSynchronizeStream failed");

        // 拷回本批最近质心索引
        FAISS_THROW_IF_NOT_MSG(
                aclrtMemcpy(
                        assign.data() + off,
                        olBytes,
                        olDev,
                        olBytes,
                        ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
                "memcpy assign failed");
    }
}

// ============================================================
// kmeansNpu_: NPU 距离/argmin + host 质心更新的一轮 k-means。
// centroids 为 in/out: 若为空则随机初始化; 返回最后一次 assign。
// ============================================================
void OPQ::kmeansNpu_(
        idx_t n,
        int dim,
        int nlist,
        const float* x,
        std::vector<float>& centroids,
        int niter,
        std::vector<int64_t>& assign) const {
    FAISS_THROW_IF_NOT(n > 0 && dim > 0 && nlist > 0 && niter > 0);
    FAISS_THROW_IF_NOT(x);

    if (centroids.empty()) {
        initCentroidsRandom(n, dim, nlist, x, centroids);
    }
    FAISS_THROW_IF_NOT(centroids.size() == static_cast<size_t>(nlist) * dim);

    // x 在整个 k-means 过程中不变: 只上传一次, 后续迭代复用设备缓冲。
    const size_t qBytes = static_cast<size_t>(n) * dim * sizeof(float);
    void* xDev = ensureBuffer_(cache_.distQ, cache_.distQBytes, qBytes);
    FAISS_THROW_IF_NOT_MSG(
            aclrtMemcpy(xDev, qBytes, x, qBytes, ACL_MEMCPY_HOST_TO_DEVICE) ==
                    ACL_SUCCESS,
            "memcpy kmeans queries failed");

    for (int iter = 0; iter < niter; iter++) {
        distAssign_(n, dim, nlist, x, centroids.data(), assign, xDev);

        // host 端更新质心: 按归属累加后除以计数 (与 CPU compute_centroids 等价)
        std::vector<float> hassign(nlist, 0.0f);
        std::vector<float> newCentroids(static_cast<size_t>(nlist) * dim, 0.0f);
        for (idx_t i = 0; i < n; i++) {
            const int64_t ci = assign[i];
            FAISS_ASSERT(ci >= 0 && ci < nlist);
            hassign[ci] += 1.0f;
            float* c = newCentroids.data() + ci * dim;
            const float* xi = x + i * dim;
            for (int j = 0; j < dim; j++) {
                c[j] += xi[j];
            }
        }
        // 归一化非空簇质心 (与 CPU compute_centroids 等价)
        for (int c = 0; c < nlist; c++) {
            if (hassign[c] > 0) {
                const float norm = 1.0f / hassign[c];
                float* pc = newCentroids.data() + static_cast<size_t>(c) * dim;
                for (int j = 0; j < dim; j++) {
                    pc[j] *= norm;
                }
            }
        }

        // 空簇处理: 分裂大簇
        if (n > nlist) {
            constexpr float EPS = 1.0f / 1024.0f;
            faiss::RandomGenerator rng(1234);
            for (int ci = 0; ci < nlist; ci++) {
                if (hassign[ci] != 0) {
                    continue;
                }
                // 按概率 p = (hassign[cj]-1) / (n-nlist) 轮询选择被分裂簇 cj,
                // 每个簇最多尝试一次; 若均未命中, 退回第一个非空簇
                int cj = 0;
                bool found = false;
                for (int attempt = 0; attempt < nlist; attempt++) {
                    float p = (hassign[cj] - 1.0f) /
                            static_cast<float>(n - nlist);
                    if (p > 0 && rng.rand_float() < p) {
                        found = true;
                        break;
                    }
                    cj = (cj + 1) % nlist;
                }
                if (!found) {
                    cj = 0;
                    while (cj < nlist && hassign[cj] == 0) {
                        cj++;
                    }
                }
                // 复制被分裂簇的质心
                memcpy(newCentroids.data() + static_cast<size_t>(ci) * dim,
                       newCentroids.data() + static_cast<size_t>(cj) * dim,
                       sizeof(float) * dim);
                // 微小对称扰动: 偶维一增一减, 奇维反向
                for (int j = 0; j < dim; j++) {
                    const size_t ciOff = static_cast<size_t>(ci) * dim + j;
                    const size_t cjOff = static_cast<size_t>(cj) * dim + j;
                    if (j % 2 == 0) {
                        newCentroids[ciOff] *= 1.0f + EPS;
                        newCentroids[cjOff] *= 1.0f - EPS;
                    } else {
                        newCentroids[ciOff] *= 1.0f - EPS;
                        newCentroids[cjOff] *= 1.0f + EPS;
                    }
                }
                // 假设成员对半拆分
                hassign[ci] = hassign[cj] / 2;
                hassign[cj] -= hassign[ci];
            }
        }
        centroids.swap(newCentroids);
    }

    distAssign_(n, dim, nlist, x, centroids.data(), assign, xDev);
}

// ============================================================
// train: 完整 OPQ 训练流程 (镜像 CPU OPQMatrix::train)
//
//   1. 降采样 (maxTrainPoints)
//   2. 中心化 (mean + 减均值)
//   3. 随机旋转初始化 (randn + QR), 或复用外部传入的 A
//   4. 外层迭代 niter 次:
//      a. 投影  xproj = xtrain @ rotation^T          (aclnnMm)
//      b. PQ 训练: 每个子空间独立 k-means  (aclnnFaissDistFlatExtremaFp32/
//                                         aclnnFaissTopkFlatFp32Cpu)
//      c. 编码 + 解码 → pq_recons
//      d. xxr = pq_recons^T @ xtrain                 (aclnnMm)
//      e. SVD(xxr) → U, VT                           (aclnnSvd)
//      f. rotation = V @ U^T                         (aclnnMm)
//   5. A 即为训练好的旋转矩阵 (d2 x d 行主序; d2_ > d_ 时压缩回 d2 x d_)
// ============================================================
void OPQ::train(
        idx_t n,
        const float* x,
        int niter,
        int niterPq0,
        int niterPq,
        size_t maxTrainPoints,
        bool verbose,
        std::vector<float>& A) {
    FAISS_THROW_IF_NOT(n > 0 && x);
    FAISS_THROW_IF_NOT(niter > 0);
    FAISS_THROW_IF_NOT_MSG(
            d2_ % M_ == 0, "d2 must be a multiple of M for OPQ training");

    if (verbose) {
        printf("NpuOPQ::train: training OPQ rotation matrix "
               "for M=%d from %" PRId64
               " vectors in %dD -> %dD "
               "niter=%d niter_pq0=%d niter_pq=%d\n",
               M_,
               n,
               d_,
               d2_,
               niter,
               niterPq0,
               niterPq);
    }

    // 与 CPU OPQMatrix::train 对齐: 训练维度 d = max(d_in, d_out),
    // 输出维度 d2 = d_out。d2 < d 为降维, d2 > d 时输入补零到 d2。
    const int d = std::max(d_, d2_);
    const int d2 = d2_;
    const int M = M_;
    const int dsub = d2 / M;
    const int ksub = 256; // nbits = 8

    // ---- 1. 降采样 (按输入维度 d_ 拷贝) ----
    std::vector<float> xSub;
    const float* xUsed = x;
    if ((size_t)n > maxTrainPoints) {
        if (verbose) {
            printf("  NpuOPQ::train: subsampling %" PRId64 " -> %zu\n",
                   n,
                   maxTrainPoints);
        }
        std::vector<int> perm(n);
        rand_perm(perm.data(), n, 1234);
        xSub.resize(maxTrainPoints * d_);
        for (size_t i = 0; i < maxTrainPoints; i++) {
            memcpy(xSub.data() + i * d_,
                   x + (size_t)perm[i] * d_,
                   sizeof(float) * d_);
        }
        xUsed = xSub.data();
        n = (idx_t)maxTrainPoints;
    }

    // ---- 2. 中心化 -> xtrain (n * d) ----
    // 均值只统计输入维度 d_ (与 CPU 一致), 其余 d - d_ 列补零。
    std::vector<float> sum(d, 0.0f);
    for (idx_t i = 0; i < n; i++) {
        const float* xi = xUsed + i * d_;
        for (int j = 0; j < d_; j++) {
            sum[j] += xi[j];
        }
    }
    for (int j = 0; j < d_; j++) {
        sum[j] /= (float)n;
    }
    std::vector<float> xtrain(n * d, 0.0f);
    for (idx_t i = 0; i < n; i++) {
        const float* xi = xUsed + i * d_;
        float* yi = xtrain.data() + i * d;
        for (int j = 0; j < d_; j++) {
            yi[j] = xi[j] - sum[j];
        }
    }

    // ---- 3. 旋转矩阵初始化 ----
    if (A.empty()) {
        // 先生成 d x d 正交矩阵, 再截取前 d * d2 个元素 (与 CPU 相同)
        A.resize(d * d);
        float_randn(A.data(), d * d, 1234);
        matrix_qr(d, d, A.data());
        // 只用前 d * d2 部分 (d2 == d 时即整个矩阵)
        A.resize(d * d2);
    } else {
        FAISS_THROW_IF_NOT(A.size() == (size_t)d * d2);
    }

    // ---- 临时缓冲 ----
    std::unique_ptr<float[]> xproj(new float[n * d2]);
    std::unique_ptr<float[]> pq_recons(new float[n * d2]);
    std::unique_ptr<uint8_t[]> codes(new uint8_t[n * M]);
    std::vector<float> xxr(d2 * d);
    std::vector<float> rotationT(d * d2); // rotation^T, 供投影 GEMM 使用
    // 子量化器质心: [M][ksub][dsub], 跨外层迭代保留 (热启动)
    std::vector<float> pqCentroids(M * ksub * dsub);
    std::vector<int64_t> assign(n);
    const size_t xxrPerRowBytes = static_cast<size_t>(d2 + d) * sizeof(float);
    const idx_t xxrChunk = std::max<idx_t>(
            1, static_cast<idx_t>(OPQ_BATCH_BUDGET_BYTES / xxrPerRowBytes));
    std::vector<float> xxrPart(d2 * d);
    std::vector<double> xxrAcc(
            d2 * d); // double 累加器, 避免大 n 下 float32 精度损失
    std::vector<float> u(d * d);
    std::vector<float> vt(d2 * d2);
    std::vector<float> sing_val(std::min(d2, d));
    std::vector<float> Umat(d2 * d2);
    std::vector<float> VTmat(d2 * d);

    const double t0 = verbose ? getmillisecs() : 0.0;
    double previousObjective = 0.0;
    bool hasPreviousObjective = false;
    for (int iter = 0; iter < niter; iter++) {
        // ---- a. 投影: xproj = xtrain @ rotation^T ----
        for (int k = 0; k < d; k++) {
            for (int j = 0; j < d2; j++) {
                rotationT[k * d2 + j] = A[j * d + k];
            }
        }

        const size_t projPerRowBytes =
                static_cast<size_t>(d + d2) * sizeof(float);
        const idx_t projChunk = std::max<idx_t>(
                1,
                static_cast<idx_t>(OPQ_BATCH_BUDGET_BYTES / projPerRowBytes));
        for (idx_t off = 0; off < n; off += projChunk) {
            const idx_t rows = std::min<idx_t>(projChunk, n - off);
            matmul_(rows,
                    d,
                    d2,
                    xtrain.data() + off * d,
                    rotationT.data(),
                    xproj.get() + off * d2);
        }

        // ---- b/c. 子空间 PQ 训练 + 编码 ----
        std::unique_ptr<float[]> xslice(new float[n * dsub]);
        for (int m = 0; m < M; m++) {
            // 提取第 m 个子空间切片
            for (idx_t i = 0; i < n; i++) {
                memcpy(xslice.get() + i * dsub,
                       xproj.get() + i * d2 + m * dsub,
                       sizeof(float) * dsub);
            }
            float* centroids = pqCentroids.data() + m * ksub * dsub;
            // 第一次外层迭代随机初始化, 之后热启动 (保留上一轮质心)
            if (iter == 0) {
                std::vector<float> tmp;
                initCentroidsRandom(n, dsub, ksub, xslice.get(), tmp);
                memcpy(centroids, tmp.data(), sizeof(float) * ksub * dsub);
            }
            // k-means: 得到质心 + 最近质心索引 (即 PQ 编码)
            const int pqIter = iter == 0 ? niterPq0 : niterPq;
            std::vector<float> centroidsVec(centroids, centroids + ksub * dsub);
            kmeansNpu_(
                    n, dsub, ksub, xslice.get(), centroidsVec, pqIter, assign);
            memcpy(centroids, centroidsVec.data(), sizeof(float) * ksub * dsub);
            for (idx_t i = 0; i < n; i++) {
                codes[i * M + m] = (uint8_t)assign[i];
            }
            // 解码: pq_recons[i] 的第 m 块 = 质心[codes[i*M+m]]
            for (idx_t i = 0; i < n; i++) {
                memcpy(pq_recons.get() + i * d2 + m * dsub,
                       centroids + (size_t)codes[i * M + m] * dsub,
                       sizeof(float) * dsub);
            }
        }

        if (verbose) {
            // This is the same PQ reconstruction error reported by the CPU
            // OPQ implementation, evaluated on the projected vectors.
            const double objective = computeReconstructionError(
                    n, d2, xproj.get(), pq_recons.get());
            const double delta =
                    hasPreviousObjective ? objective - previousObjective : 0.0;
            const double relativeChange = hasPreviousObjective
                    ? std::abs(delta) /
                            std::max(std::abs(previousObjective), 1.0)
                    : 0.0;
            const char* status = "initial";
            if (hasPreviousObjective) {
                status = relativeChange <= OPQ_VERBOSE_CONVERGENCE_TOL
                        ? "converged"
                        : delta < 0.0 ? "improving"
                                      : "regressed";
            }
            previousObjective = objective;
            hasPreviousObjective = true;
            printf("  NpuOPQ::train: iter %d/%d pq_iter=%d "
                   "objective=%.6e delta=%.6e rel_change=%.3e "
                   "status=%s elapsed=%.3f s\n",
                   iter + 1,
                   niter,
                   iter == 0 ? niterPq0 : niterPq,
                   objective,
                   delta,
                   relativeChange,
                   status,
                   (getmillisecs() - t0) / 1000.0);
        }

        // ---- d. xxr = pq_recons^T @ xtrain (d2 * d) ----
        // 按内积维 n 分批累加: 每次 reconsT_chunk(d2×rows) @
        // xtrain_chunk(rows×d) 得到部分 (d2×d), host 端用 double 累加避免大 n
        // 下 float32 精度损失。
        // pq_recons (物理 rows×d2 row-major) 不再做 host 转置, 直接交给
        // matmulTransposeA_: 它通过 strides={1,d2} 构造逻辑 {d2,rows} 转置
        // 视图, 由 aclnnMm 内部处理非连续访问。
        std::fill(xxrAcc.begin(), xxrAcc.end(), 0.0);
        for (idx_t off = 0; off < n; off += xxrChunk) {
            const idx_t rows = std::min<idx_t>(xxrChunk, n - off);
            matmulTransposeA_(
                    d2,
                    rows,
                    d,
                    pq_recons.get() + off * d2,
                    xtrain.data() + off * d,
                    xxrPart.data());
            for (size_t k = 0; k < (size_t)d2 * d; k++) {
                xxrAcc[k] += xxrPart[k];
            }
        }
        // double 累加结果转回 float, 供 SVD 使用
        for (size_t k = 0; k < (size_t)d2 * d; k++) {
            xxr[k] = (float)xxrAcc[k];
        }

        // ---- e. SVD (aclnnSvd): xxr = U * diag(S) * VT^T ----
        svd_(d2, d, xxr.data(), vt, u, sing_val);

        // ---- f. rotation = V @ U^T ----
        for (int i = 0; i < d2; i++) {
            for (int k = 0; k < d2; k++) {
                Umat[i * d2 + k] = vt[i + k * d2]; // U(i,k)
            }
        }
        for (int k = 0; k < d2; k++) {
            for (int j = 0; j < d; j++) {
                VTmat[k * d + j] = u[k + j * d]; // VT(k,j)
            }
        }
        matmul_(d2, d2, d, Umat.data(), VTmat.data(), A.data());
    }

    if (verbose) {
        printf("NpuOPQ::train done: %.3f s\n", (getmillisecs() - t0) / 1000.0);
    }

    if (d > d_) {
        for (int j = 0; j < d2; j++) {
            memmove(A.data() + (size_t)j * d_,
                    A.data() + (size_t)j * d,
                    sizeof(float) * d_);
        }
        A.resize((size_t)d2 * d_);
    }
}

} // namespace npu
} // namespace faiss
