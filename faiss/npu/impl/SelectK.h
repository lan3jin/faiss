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

#include <algorithm>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace faiss {
namespace npu {

/// CPU top-k selection for a single query's distance/score array.
///
/// Purpose: correctness-first fallback for NPU Flat search.
///
/// Metric behavior:
/// - METRIC_L2: smaller distances are better
/// - METRIC_INNER_PRODUCT: larger scores are better (dist[] stores IP directly)
inline void selectK(
        const float* dist,
        idx_t nb,
        int k,
        MetricType metric,
        float* outDist,
        idx_t* outIds) {
    FAISS_ASSERT(k > 0);
    FAISS_ASSERT(nb >= 0);

    // If empty database, fill with neutral values
    if (nb == 0) {
        for (int i = 0; i < k; ++i) {
            outIds[i] = -1;
            outDist[i] = (metric == METRIC_INNER_PRODUCT)
                    ? -std::numeric_limits<float>::infinity()
                    : std::numeric_limits<float>::infinity();
        }
        return;
    }

    std::vector<std::pair<float, idx_t>> items;
    items.reserve((size_t)nb);
    for (idx_t i = 0; i < nb; ++i) {
        items.emplace_back(dist[i], i);
    }

    // Deterministic ordering:
    // - primary key: distance (min for L2, max for IP)
    // - tie-break: smaller id first
    auto better = [metric](const auto& a, const auto& b) {
        if (a.first == b.first) {
            return a.second < b.second;
        }
        if (metric == METRIC_INNER_PRODUCT) {
            // bigger is better
            return a.first > b.first;
        }
        // smaller is better (L2 etc.)
        return a.first < b.first;
    };

    int kk = (int)std::min<idx_t>(k, nb);
    std::partial_sort(items.begin(), items.begin() + kk, items.end(), better);

    for (int i = 0; i < kk; ++i) {
        outDist[i] = items[i].first;
        outIds[i] = items[i].second;
    }
    // pad if k > nb
    for (int i = kk; i < k; ++i) {
        outIds[i] = -1;
        outDist[i] = (metric == METRIC_INNER_PRODUCT)
                ? -std::numeric_limits<float>::infinity()
                : std::numeric_limits<float>::infinity();
    }
}

} // namespace npu
} // namespace faiss
