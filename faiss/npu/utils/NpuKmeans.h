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

#include <faiss/MetricType.h>
#include <cstdint>
#include <vector>

namespace faiss {
namespace npu {

class NpuResources;

namespace kmeans {

/// Train on all n input vectors and return [numCentroids, dim] host centroids.
/// Callers select training samples and the assignment metric.
void train(
        NpuResources* resources,
        idx_t n,
        const float* x,
        int dim,
        int numCentroids,
        std::vector<float>& centroidsOut,
        int niter,
        int nredo,
        int64_t seed,
        bool spherical,
        int64_t assignmentMetric,
        bool verbose);

/// Shard the training vectors across devices to train a single codebook.
void trainDistributed(
        const std::vector<NpuResources*>& resources,
        const std::vector<int>& devices,
        idx_t n,
        const float* x,
        int dim,
        int numCentroids,
        std::vector<float>& centroidsOut,
        int niter,
        int nredo,
        int64_t seed,
        bool spherical,
        int64_t assignmentMetric,
        bool verbose);

/// Host buffers reused between centroid updates.
struct CentroidUpdateWorkspace {
    std::vector<int> threadOffsets;
    std::vector<int> clusterOffsets;
    // Integer counts are required to build bucket offsets.
    std::vector<int> clusterCounts;
    // Counts become fractional after empty-cluster splitting.
    std::vector<float> centroidCounts;
    std::vector<float> bucketedTrainData;
};

/// Recompute cluster means and split empty clusters using the assignments.
void updateCentroids(
        int numCentroids,
        int dim,
        int totalSize,
        const std::vector<int32_t>& totalAssigns,
        const std::vector<float>& trainDataHost,
        std::vector<float>& centroidsHost,
        CentroidUpdateWorkspace& workspace);

} // namespace kmeans
} // namespace npu
} // namespace faiss
