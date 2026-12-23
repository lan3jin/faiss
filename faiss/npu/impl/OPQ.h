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

#pragma once

#include <acl/acl_rt.h>
#include <aclnn/acl_meta.h>
#include <faiss/MetricType.h>
#include <faiss/npu/NpuResources.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace faiss {
namespace npu {

/// OPQ rotation training / application implemented on the NPU.
///
/// Impl-layer counterpart of NpuOPQMatrix (the CPU-facing interface layer).
/// The training loop mirrors the CPU `OPQMatrix::train`:
///
///   for iter in 0..niter:
///     xproj = xtrain @ rotation^T                 (GEMM, aclnnMm)
///     PQ training on xproj (k-means per subspace) (custom distance/topk ops)
///     pq_recons = decode(encode(xproj))           (host, light)
///     xxr = pq_recons^T @ xtrain                  (GEMM, aclnnMm)
///     SVD(xxr) -> U, V                            (aclnnSvd)
///     rotation = V @ U^T                          (GEMM, aclnnMm)
class OPQ {
   public:
    /// @param resources NPU resources
    /// @param d         input dimension (d_in)
    /// @param M         number of subquantizers
    /// @param d2        output dimension (d_out); supports d2 < d (dimension
    ///                  reduction) and d2 > d (input padded with 0s to d2),
    ///                  aligned with CPU OPQMatrix
    OPQ(std::shared_ptr<NpuResources> resources, int d, int M, int d2);

    ~OPQ();

    /// Override the number of subquantizers (OPQMatrix::M can be changed
    /// after construction, like on the CPU). Requires d2 % M == 0.
    void setNumSubQuantizers(int M);

    /// Train the OPQ rotation matrix.
    ///
    /// @param n              number of training vectors
    /// @param x              training vectors, n * d (row-major, host)
    /// @param niter          outer iterations (OPQMatrix::niter)
    /// @param niterPq0       PQ k-means iterations for the first outer iter
    /// @param niterPq        PQ k-means iterations for later outer iters
    /// @param maxTrainPoints subsample threshold (OPQMatrix::max_train_points)
    /// @param A              output rotation, d2 * d (row-major, host);
    ///                       trained in dimension max(d, d2), then compacted
    ///                       back to d columns when d2 > d (CPU-aligned)
    void train(
            idx_t n,
            const float* x,
            int niter,
            int niterPq0,
            int niterPq,
            size_t maxTrainPoints,
            bool verbose,
            std::vector<float>& A);

    /// Apply the rotation: xt (n * d2) = x (n * d) @ A^T.
    /// @param A rotation matrix, d2 * d (row-major, host)
    void apply(idx_t n, const float* x, const float* A, float* xt) const;

   private:
    /// host <-> device GEMM via aclnnMm: C(n*m) = A(n*k) @ B(k*m).
    /// bOnDevice: B points to a device buffer already uploaded (used by
    /// apply() with the cached A^T), skipping the host->device copy.
    void matmul_(
            int64_t n,
            int64_t k,
            int64_t m,
            const float* A,
            const float* B,
            float* C,
            bool bOnDevice = false) const;

    /// host <-> device GEMM computing A^T @ B via aclnnMm
    /// C(n*m) = A^T(n*k) @ B(k*m), A/B/C all host row-major.
    void matmulTransposeA_(
            int64_t n,
            int64_t k,
            int64_t m,
            const float* A,
            const float* B,
            float* C) const;

    /// host <-> device SVD via aclnnSvd: xxr (d2*d, row-major host) is
    /// decomposed as U * diag(S) * VT^T. Output buffers are filled in the
    /// same column-major layout as the CPU LAPACK sgesvd fallback so the
    /// rotation step reads them identically:
    ///   vt       holds left singular vectors U      (d2*d2)
    ///   u        holds transposed right singular VT (d*d)
    ///   sing_val holds singular values              (min(d2, d))
    void svd_(
            int d2,
            int d,
            const float* xxr,
            std::vector<float>& vt,
            std::vector<float>& u,
            std::vector<float>& sing_val) const;

    /// One k-means pass on NPU: L2 distance (custom op) + argmin (topk op),
    /// centroids updated on host. assign[i] = nearest centroid of x[i].
    void kmeansNpu_(
            idx_t n,
            int dim,
            int nlist,
            const float* x,
            std::vector<float>& centroids,
            int niter,
            std::vector<int64_t>& assign) const;

    /// Compute full L2 distance matrix (n * nlist) + nearest centroid index.
    /// xDev: pre-uploaded device copy of x (k-means iterations reuse it),
    ///       nullptr means x is host memory and must be uploaded here.
    void distAssign_(
            idx_t n,
            int dim,
            int nlist,
            const float* x,
            const float* centroids,
            std::vector<int64_t>& assign,
            void* xDev = nullptr) const;

    /// Grow-only device buffer cache shared by matmul_/svd_/distAssign_:
    /// buffers are allocated once per (max) size and reused across calls,
    /// avoiding per-call aclrtMalloc/aclrtFree in the training loop.
    /// Freed in the destructor.
    struct DeviceBufferCache {
        void* mmA = nullptr;
        size_t mmABytes = 0;
        void* mmB = nullptr;
        size_t mmBBytes = 0;
        void* mmC = nullptr;
        size_t mmCBytes = 0;
        void* mmWs = nullptr;
        size_t mmWsBytes = 0;
        void* svdIn = nullptr;
        size_t svdInBytes = 0;
        void* svdSigma = nullptr;
        size_t svdSigmaBytes = 0;
        void* svdU = nullptr;
        size_t svdUBytes = 0;
        void* svdV = nullptr;
        size_t svdVBytes = 0;
        void* svdWs = nullptr;
        size_t svdWsBytes = 0;
        void* distQ = nullptr;
        size_t distQBytes = 0;
        void* distC = nullptr;
        size_t distCBytes = 0;
        void* distCs = nullptr;
        size_t distCsBytes = 0;
        void* distD = nullptr;
        size_t distDBytes = 0;
        void* distMd = nullptr;
        size_t distMdBytes = 0;
        void* distFlag = nullptr;
        size_t distFlagBytes = 0;
        void* distSizes = nullptr;
        size_t distSizesBytes = 0;
        void* distAttr = nullptr;
        size_t distAttrBytes = 0;
        void* distOd = nullptr;
        size_t distOdBytes = 0;
        void* distOl = nullptr;
        size_t distOlBytes = 0;
        void* distWs = nullptr;
        size_t distWsBytes = 0;
        void* topkWs = nullptr;
        size_t topkWsBytes = 0;
        void* atDev = nullptr; // cached A^T for apply()
        size_t atDevBytes = 0;
    };

    /// Ensure `ptr` can hold `bytes`; (re)allocate only when it grows.
    void* ensureBuffer_(void*& ptr, size_t& bytes, size_t need) const;

    mutable DeviceBufferCache cache_;

    /// Host copy of the last A uploaded for apply(); used to detect when the
    /// caller modifies the rotation matrix so the cached device A^T is rebuilt.
    mutable std::vector<float> aHostCache_;

    std::shared_ptr<NpuResources> resources_;
    int d_;
    int M_;
    int d2_;
};

} // namespace npu
} // namespace faiss
