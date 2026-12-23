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

#include <faiss/Index.h> // idx_t
#include <faiss/MetricType.h>
#include <faiss/impl/FaissAssert.h>

namespace faiss {
namespace npu {

/// Computes squared L2 distance between one query vector and one base vector.
///
/// Purpose: core distance primitive for Flat L2 search.
inline float l2sqr(const float* q, const float* x, int d) {
    float sum = 0.0f;
    for (int j = 0; j < d; ++j) {
        float diff = q[j] - x[j];
        sum += diff * diff;
    }
    return sum;
}

/// Computes inner product between one query vector and one base vector.
///
/// Purpose: similarity primitive for Flat IP search.
inline float innerProduct(const float* q, const float* x, int d) {
    float sum = 0.0f;
    for (int j = 0; j < d; ++j) {
        sum += q[j] * x[j];
    }
    return sum;
}

/// Computes the score/distance according to `metric`.
///
/// - METRIC_L2: returns L2^2 (smaller is better)
/// - METRIC_INNER_PRODUCT: returns IP (larger is better)
inline float computeDistance(
        const float* q,
        const float* x,
        int d,
        MetricType metric) {
    if (metric == METRIC_INNER_PRODUCT) {
        return innerProduct(q, x, d);
    }
    // minimal: default to L2
    return l2sqr(q, x, d);
}

} // namespace npu
} // namespace faiss
