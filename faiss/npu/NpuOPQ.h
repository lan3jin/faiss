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

#include <faiss/VectorTransform.h>
#include <faiss/npu/NpuResources.h>
#include <faiss/npu/impl/OPQ.h>

#include <memory>

namespace faiss {
namespace npu {

/// NPU implementation of OPQMatrix.
///
/// CPU-interface compatible: subclasses the CPU `faiss::OPQMatrix`, so callers
/// that hold an `OPQMatrix*` (e.g. an `IndexOPQ` / `IndexPreTransform`) can
/// use it directly with an unchanged call flow:
///
///   opq.train(n, x);             // trains the rotation on the NPU
///   opq.apply_noalloc(n, x, xt); // xt = x @ A^T, computed with aclnnMm
struct NpuOPQMatrix : OPQMatrix {
    /// @param provider  NPU resources provider (e.g. StandardNpuResources)
    /// @param d         input dimension (d_in)
    /// @param M         number of subquantizers
    /// @param d2        output dimension (d_out); -1 (default) -> d
    NpuOPQMatrix(NpuResourcesProvider* provider, int d, int M, int d2 = -1);

    ~NpuOPQMatrix() override;

    /// NPU device this transform runs on.
    int device = 0;

    /// Train the OPQ rotation matrix on the NPU.
    void train(idx_t n, const float* x) override;

    /// Apply the rotation: xt (n * d2) = x (n * d) @ A^T.
    void apply_noalloc(idx_t n, const float* x, float* xt) const override;

    /// Impl-layer handle (exposed for tests / advanced use).
    std::shared_ptr<OPQ> impl;
};

} // namespace npu
} // namespace faiss
