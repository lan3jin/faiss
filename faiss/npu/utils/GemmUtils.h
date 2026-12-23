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

#include <faiss/Index.h>

// Fortran BLAS symbol. FINTEGER follows the build system (faiss core defines
// FINTEGER=int by default); fall back to `long` when it is not defined.
#ifndef FINTEGER
#define FINTEGER long
#endif

extern "C" {
int sgemm_(
        const char* transa,
        const char* transb,
        FINTEGER* m,
        FINTEGER* n,
        FINTEGER* k,
        const float* alpha,
        const float* a,
        FINTEGER* lda,
        const float* b,
        FINTEGER* ldb,
        float* beta,
        float* c,
        FINTEGER* ldc);
}

namespace faiss {
namespace npu {

/// Row-major C[n x cols] = X[n x d] * B[d x cols].
///
/// Shared by the IVFRaBitQ host-side implementation and the
/// NpuIndexIVFRaBitQ host fallback, which previously carried identical
/// private copies of this wrapper.
inline void gemmNxDTimesDxC(
        idx_t n,
        int d,
        int cols,
        const float* x,
        const float* B,
        float* out) {
    FINTEGER m = cols;
    FINTEGER nn = static_cast<FINTEGER>(n);
    FINTEGER k = d;
    float one = 1.0f;
    float zero = 0.0f;
    sgemm_("Not transpose",
           "Not transpose",
           &m,
           &nn,
           &k,
           &one,
           B,
           &m,
           x,
           &k,
           &zero,
           out,
           &m);
}

} // namespace npu
} // namespace faiss
