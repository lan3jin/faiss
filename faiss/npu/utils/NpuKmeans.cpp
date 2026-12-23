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

#include <faiss/npu/utils/NpuKmeans.h>

#include <faiss/impl/FaissAssert.h>
#include <faiss/npu/impl/IndexUtils.h>
#include <faiss/npu/utils/AclTensorUtils.h>
#include <faiss/npu/utils/CoarseAssignOp.h>
#include <faiss/npu/utils/DeviceTensor.h>
#include <faiss/npu/utils/DeviceVector.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/random.h>

#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <limits>
#include <memory>
#include <new>
#include <utility>

namespace faiss {
namespace npu {
namespace kmeans {
namespace {

constexpr int kMinCentroids = 64;
constexpr int kMaxAssignBatch = 1024;
// Match the redo initialization sequence used by faiss::Clustering.
constexpr int64_t kRedoSeedStride = 15486557LL;
constexpr double kConvergenceTolerance = 1e-6;

int getFusedAssignDim(int dim) {
    FAISS_ASSERT(dim > 0);
    const int alignment = dim <= 64 ? 8 : 64;
    return ((dim + alignment - 1) / alignment) * alignment;
}

double computeKMeansObjective(
        int dim,
        int totalSize,
        const std::vector<int32_t>& assignments,
        const std::vector<float>& data,
        const std::vector<float>& centroids,
        int64_t metricType) {
    double objective = 0.0;
    for (int i = 0; i < totalSize; ++i) {
        const float* x = data.data() + static_cast<size_t>(i) * dim;
        const float* c = centroids.data() +
                static_cast<size_t>(assignments[static_cast<size_t>(i)]) * dim;
        double value = 0.0;
        for (int j = 0; j < dim; ++j) {
            if (metricType == faiss::METRIC_INNER_PRODUCT) {
                value += static_cast<double>(x[j]) * c[j];
            } else {
                const double diff = static_cast<double>(x[j]) - c[j];
                value += diff * diff;
            }
        }
        objective += value;
    }
    return objective;
}

const char* getKMeansProgressStatus(
        double objective,
        double previousObjective,
        bool hasPreviousObjective,
        int64_t metricType) {
    if (!hasPreviousObjective) {
        return "initial";
    }
    const double delta = objective - previousObjective;
    const double relativeChange =
            std::abs(delta) / std::max(std::abs(previousObjective), 1.0);
    if (relativeChange <= kConvergenceTolerance) {
        return "converged";
    }
    const bool improved = metricType == faiss::METRIC_INNER_PRODUCT
            ? delta > 0.0
            : delta < 0.0;
    return improved ? "improving" : "regressed";
}

// Pad each centroid to the row stride required by the assignment operator.
void uploadCentroids(
        int numCentroids,
        int dim,
        int deviceDim,
        const std::vector<float>& centroidsHost,
        float* centroidsDev) {
    FAISS_ASSERT(deviceDim >= dim);
    const float* centroids = centroidsHost.data();
    std::vector<float> paddedCentroids;
    if (deviceDim != dim) {
        paddedCentroids.assign(
                static_cast<size_t>(numCentroids) * deviceDim, 0.0f);
        for (int i = 0; i < numCentroids; ++i) {
            std::memcpy(
                    paddedCentroids.data() + static_cast<size_t>(i) * deviceDim,
                    centroidsHost.data() + static_cast<size_t>(i) * dim,
                    static_cast<size_t>(dim) * sizeof(float));
        }
        centroids = paddedCentroids.data();
    }
    const size_t centroidsBytes =
            static_cast<size_t>(numCentroids) * deviceDim * sizeof(float);
    ACL_VERIFY(aclrtMemcpy(
            centroidsDev,
            centroidsBytes,
            centroids,
            centroidsBytes,
            ACL_MEMCPY_HOST_TO_DEVICE));
}

// Initialize training data and centroids from input vectors.
void initTraining(
        int totalSize,
        int dim,
        int numCentroids,
        const float* x,
        std::vector<float>& trainDataHost,
        std::vector<float>& centroidsHost,
        int64_t seed,
        bool spherical) {
    const size_t trainElems =
            static_cast<size_t>(totalSize) * static_cast<size_t>(dim);
    trainDataHost.resize(trainElems);
    std::memcpy(trainDataHost.data(), x, trainElems * sizeof(float));

    const int64_t actualSeed = seed >= 0
            ? seed
            : static_cast<int64_t>(std::chrono::high_resolution_clock::now()
                                           .time_since_epoch()
                                           .count());
    std::vector<int> perm(totalSize, 0);
    faiss::rand_perm(perm.data(), totalSize, actualSeed + 1);
    centroidsHost.resize(
            static_cast<size_t>(numCentroids) * static_cast<size_t>(dim));
    for (int i = 0; i < numCentroids; i++) {
        std::memcpy(
                centroidsHost.data() + static_cast<size_t>(i) * dim,
                trainDataHost.data() + static_cast<size_t>(perm[i]) * dim,
                static_cast<size_t>(dim) * sizeof(float));
    }
    if (spherical) {
        faiss::fvec_renorm_L2(dim, numCentroids, centroidsHost.data());
    }
}

void runAssignBatch(
        const CoarseAssignOp& op,
        int batch,
        float* queriesDev,
        float* centroidsDev,
        float* centroidsSqrDev,
        int32_t* labelsDev,
        int numCentroids,
        int dim,
        int64_t assignmentMetric,
        aclrtStream stream,
        DeviceVector<uint8_t>& workspaceDev) {
    AclTensorGuard queryTensor;
    AclTensorGuard centroidsTensor;
    AclTensorGuard centroidsSqrTensor;
    AclTensorGuard labelsTensor;
    ACL_VERIFY(CreateAclTensorFromDevice(
            queriesDev, {batch, dim}, ACL_FLOAT, queryTensor.put()));
    ACL_VERIFY(CreateAclTensorFromDevice(
            centroidsDev,
            {numCentroids, dim},
            ACL_FLOAT,
            centroidsTensor.put()));
    ACL_VERIFY(CreateAclTensorFromDevice(
            centroidsSqrDev,
            {numCentroids},
            ACL_FLOAT,
            centroidsSqrTensor.put()));
    ACL_VERIFY(CreateAclTensorFromDevice(
            labelsDev, {batch}, ACL_INT32, labelsTensor.put()));

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    // Throw (do not ACL_VERIFY/abort) so IVFRaBitQ::train can fall back to CPU
    // when FaissAssignIvfpqCoarse is missing for the current SoC package.
    const aclnnStatus getWsRet = op.getWorkspaceSize(
            queryTensor.get(),
            centroidsTensor.get(),
            centroidsSqrTensor.get(),
            assignmentMetric,
            labelsTensor.get(),
            &workspaceSize,
            &executor);
    FAISS_THROW_IF_NOT_FMT(
            getWsRet == ACL_SUCCESS,
            "FaissAssignIvfpqCoarse GetWorkspaceSize failed. ERROR: %d",
            static_cast<int>(getWsRet));
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        if (workspaceSize > workspaceDev.capacity()) {
            ACL_VERIFY(aclrtSynchronizeStream(stream));
        }
        workspaceDev.resize(workspaceSize, stream);
        workspace = workspaceDev.data();
    }
    const aclnnStatus execRet =
            op.execute(workspace, workspaceSize, executor, stream);
    FAISS_THROW_IF_NOT_FMT(
            execRet == ACL_SUCCESS,
            "FaissAssignIvfpqCoarse execution failed. ERROR: %d",
            static_cast<int>(execRet));
}

// Assign training vectors to the centroids already resident on this device.
void assignTrainingVectors(
        const CoarseAssignOp& op,
        NpuResources* resources,
        int numCentroids,
        int dim,
        int deviceDim,
        int totalSize,
        std::vector<float>& centroidsHost,
        float* dataDev,
        std::vector<int32_t>& totalAssigns,
        aclrtStream stream,
        float* centroidsDev,
        float* centroidsSqrDev,
        int32_t* assignmentLabelsDev,
        int64_t assignmentMetric) {
    std::vector<float> centroidsDoubleHost;
    if (assignmentMetric == faiss::METRIC_L2) {
        centroidsDoubleHost.resize(numCentroids);
#pragma omp parallel for if (numCentroids > 8192)
        for (int i = 0; i < numCentroids; i++) {
            float normSq = 0.0f;
            for (int j = 0; j < dim; j++) {
                float val = centroidsHost[static_cast<size_t>(i) * dim + j];
                normSq += val * val;
            }
            centroidsDoubleHost[i] = normSq;
        }
    } else {
        centroidsDoubleHost.assign(numCentroids, 0.0f);
    }

    ACL_VERIFY(aclrtMemcpy(
            centroidsSqrDev,
            static_cast<size_t>(numCentroids) * sizeof(float),
            centroidsDoubleHost.data(),
            static_cast<size_t>(numCentroids) * sizeof(float),
            ACL_MEMCPY_HOST_TO_DEVICE));

    const int maxBatch = kMaxAssignBatch;
    DeviceVector<uint8_t> workspaceDev(
            resources,
            AllocInfo(
                    AllocType::TemporaryMemoryBuffer,
                    getCurrentDevice(),
                    MemorySpace::Device,
                    stream));
    for (int processed = 0; processed < totalSize; processed += maxBatch) {
        const int batch = std::min(maxBatch, totalSize - processed);
        runAssignBatch(
                op,
                batch,
                dataDev + static_cast<idx_t>(processed) * deviceDim,
                centroidsDev,
                centroidsSqrDev,
                assignmentLabelsDev + processed,
                numCentroids,
                deviceDim,
                assignmentMetric,
                stream,
                workspaceDev);
    }
    ACL_VERIFY(aclrtSynchronizeStream(stream));

    std::vector<int32_t> labelsHost(static_cast<size_t>(totalSize));
    ACL_VERIFY(aclrtMemcpy(
            labelsHost.data(),
            labelsHost.size() * sizeof(int32_t),
            assignmentLabelsDev,
            labelsHost.size() * sizeof(int32_t),
            ACL_MEMCPY_DEVICE_TO_HOST));
    for (int i = 0; i < totalSize; ++i) {
        const int32_t label = labelsHost[static_cast<size_t>(i)];
        FAISS_THROW_IF_NOT_FMT(
                label >= 0 && label < numCentroids,
                "fused training assignment returned invalid centroid %d "
                "(nlist=%d)",
                label,
                numCentroids);
    }
    totalAssigns = std::move(labelsHost);
}

// Run one initialization through all iterations and return its final objective.
double trainOnce(
        const CoarseAssignOp& op,
        NpuResources* resources,
        int dim,
        int deviceDim,
        int numCentroids,
        aclrtStream stream,
        float* trainDataDev,
        float* centroidsDev,
        float* centroidsSqrDev,
        int32_t* assignmentLabelsDev,
        std::vector<float>& centroidsHost,
        std::vector<float>& trainDataHost,
        int niter,
        bool spherical,
        int64_t assignmentMetric,
        bool verbose,
        int redo,
        int nredo) {
    int totalSize = (int)(trainDataHost.size() / dim);
    std::vector<int32_t> totalAssigns(totalSize);
    CentroidUpdateWorkspace centroidWorkspace;
    double objective = 0.0;
    double previousObjective = 0.0;
    bool hasPreviousObjective = false;
    const auto trainStart = verbose ? std::chrono::steady_clock::now()
                                    : std::chrono::steady_clock::time_point{};
    for (int iter = 0; iter < niter; iter++) {
        uploadCentroids(
                numCentroids, dim, deviceDim, centroidsHost, centroidsDev);
        assignTrainingVectors(
                op,
                resources,
                numCentroids,
                dim,
                deviceDim,
                totalSize,
                centroidsHost,
                trainDataDev,
                totalAssigns,
                stream,
                centroidsDev,
                centroidsSqrDev,
                assignmentLabelsDev,
                assignmentMetric);

        // Verbose mode reports convergence every iteration; otherwise the
        // final objective alone is sufficient to select the best redo.
        if (verbose || iter == niter - 1) {
            objective = computeKMeansObjective(
                    dim,
                    totalSize,
                    totalAssigns,
                    trainDataHost,
                    centroidsHost,
                    assignmentMetric);
            if (verbose) {
                const double delta = hasPreviousObjective
                        ? objective - previousObjective
                        : 0.0;
                const double relativeChange = hasPreviousObjective
                        ? std::abs(delta) /
                                std::max(std::abs(previousObjective), 1.0)
                        : 0.0;
                printf("    NpuIVFPQ::train: redo %d/%d iter %d/%d "
                       "objective=%.6e delta=%.6e rel_change=%.3e "
                       "status=%s elapsed=%.3f s\n",
                       redo + 1,
                       nredo,
                       iter + 1,
                       niter,
                       objective,
                       delta,
                       relativeChange,
                       getKMeansProgressStatus(
                               objective,
                               previousObjective,
                               hasPreviousObjective,
                               assignmentMetric),
                       std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - trainStart)
                               .count());
                previousObjective = objective;
                hasPreviousObjective = true;
            }
        }

        updateCentroids(
                numCentroids,
                dim,
                totalSize,
                totalAssigns,
                trainDataHost,
                centroidsHost,
                centroidWorkspace);
        if (spherical) {
            faiss::fvec_renorm_L2(dim, numCentroids, centroidsHost.data());
        }
    }
    uploadCentroids(numCentroids, dim, deviceDim, centroidsHost, centroidsDev);
    return objective;
}

} // namespace

// Update centroids by stable bucketization, then divide by assignment count.
void updateCentroids(
        int numCentroids,
        int dim,
        int totalSize,
        const std::vector<int32_t>& totalAssigns,
        const std::vector<float>& trainDataHost,
        std::vector<float>& centroidsHost,
        CentroidUpdateWorkspace& workspace) {
    constexpr int kMinNlistForBucketedCentroidUpdate = 65536;
    bool useBucketedUpdate = numCentroids >= kMinNlistForBucketedCentroidUpdate;
    const int maxThreads = omp_get_max_threads();
    if (useBucketedUpdate) {
        try {
            workspace.threadOffsets.resize(
                    static_cast<size_t>(maxThreads) * numCentroids);
            workspace.clusterOffsets.resize(
                    static_cast<size_t>(numCentroids) + 1);
            workspace.clusterCounts.resize(numCentroids);
            workspace.centroidCounts.resize(numCentroids);
            workspace.bucketedTrainData.resize(
                    static_cast<size_t>(totalSize) * dim);
        } catch (const std::bad_alloc&) {
            workspace = {};
            useBucketedUpdate = false;
        }
    }

    std::vector<float> fallbackCounts;
    std::vector<float>& hassign =
            useBucketedUpdate ? workspace.centroidCounts : fallbackCounts;
    if (useBucketedUpdate) {
        // Use fixed logical chunks instead of OpenMP thread ids so the bucket
        // layout remains valid even when OpenMP changes the active team size.
#pragma omp parallel for schedule(static)
        for (int rank = 0; rank < maxThreads; ++rank) {
            const int begin = static_cast<int>(
                    static_cast<int64_t>(totalSize) * rank / maxThreads);
            const int end = static_cast<int>(
                    static_cast<int64_t>(totalSize) * (rank + 1) / maxThreads);
            int* localCounts = workspace.threadOffsets.data() +
                    static_cast<size_t>(rank) * numCentroids;
            std::fill(localCounts, localCounts + numCentroids, 0);
            for (int i = begin; i < end; ++i) {
                ++localCounts[totalAssigns[i]];
            }
        }
#pragma omp parallel for
        for (int ci = 0; ci < numCentroids; ++ci) {
            int count = 0;
            for (int rank = 0; rank < maxThreads; ++rank) {
                count +=
                        workspace.threadOffsets
                                [static_cast<size_t>(rank) * numCentroids + ci];
            }
            workspace.clusterCounts[ci] = count;
            hassign[ci] = static_cast<float>(count);
        }

        workspace.clusterOffsets[0] = 0;
        for (int ci = 0; ci < numCentroids; ++ci) {
            workspace.clusterOffsets[ci + 1] =
                    workspace.clusterOffsets[ci] + workspace.clusterCounts[ci];
        }

#pragma omp parallel for
        for (int ci = 0; ci < numCentroids; ++ci) {
            int cursor = workspace.clusterOffsets[ci];
            for (int rank = 0; rank < maxThreads; ++rank) {
                int& localCursor =
                        workspace.threadOffsets
                                [static_cast<size_t>(rank) * numCentroids + ci];
                const int count = localCursor;
                localCursor = cursor;
                cursor += count;
            }
        }

#pragma omp parallel for schedule(static)
        for (int rank = 0; rank < maxThreads; ++rank) {
            const int begin = static_cast<int>(
                    static_cast<int64_t>(totalSize) * rank / maxThreads);
            const int end = static_cast<int>(
                    static_cast<int64_t>(totalSize) * (rank + 1) / maxThreads);
            int* cursors = workspace.threadOffsets.data() +
                    static_cast<size_t>(rank) * numCentroids;
            for (int i = begin; i < end; ++i) {
                const int ci = totalAssigns[i];
                const int position = cursors[ci]++;
                const float* src =
                        trainDataHost.data() + static_cast<size_t>(i) * dim;
                float* dst = workspace.bucketedTrainData.data() +
                        static_cast<size_t>(position) * dim;
                std::copy(src, src + dim, dst);
            }
        }

        std::memset(
                centroidsHost.data(),
                0,
                static_cast<size_t>(numCentroids) * static_cast<size_t>(dim) *
                        sizeof(float));
#pragma omp parallel for
        for (int ci = 0; ci < numCentroids; ++ci) {
            float* c = centroidsHost.data() + static_cast<size_t>(ci) * dim;
            for (int i = workspace.clusterOffsets[ci];
                 i < workspace.clusterOffsets[ci + 1];
                 ++i) {
                const float* xi = workspace.bucketedTrainData.data() +
                        static_cast<size_t>(i) * dim;
#pragma omp simd
                for (int j = 0; j < dim; ++j) {
                    c[j] += xi[j];
                }
            }
        }
    } else {
        std::memset(
                centroidsHost.data(),
                0,
                static_cast<size_t>(numCentroids) * static_cast<size_t>(dim) *
                        sizeof(float));
        hassign.assign(numCentroids, 0.0f);
#pragma omp parallel
        {
            const int nt = omp_get_num_threads();
            const int rank = omp_get_thread_num();
            const int64_t c0 = (numCentroids * rank) / nt;
            const int64_t c1 = (numCentroids * (rank + 1)) / nt;
            for (int i = 0; i < totalSize; ++i) {
                const int ci = totalAssigns[i];
                if (ci >= c0 && ci < c1) {
                    float* c = centroidsHost.data() +
                            static_cast<size_t>(ci) * dim;
                    const float* xi =
                            trainDataHost.data() + static_cast<size_t>(i) * dim;
                    ++hassign[ci];
#pragma omp simd
                    for (int j = 0; j < dim; ++j) {
                        c[j] += xi[j];
                    }
                }
            }
        }
    }
#pragma omp parallel for
    for (int ci = 0; ci < numCentroids; ci++) {
        if (hassign[ci] <= 0.0f) {
            continue;
        }
        float norm = 1.0f / hassign[ci];
        float* c = centroidsHost.data() + static_cast<size_t>(ci) * dim;
        for (int j = 0; j < dim; j++) {
            c[j] *= norm;
        }
    }

    // Split empty clusters (matching CPU Clustering::split_clusters behavior).
    // Skip if every cluster has at most 1 sample (totalSize <= numCentroids).
    if (totalSize > numCentroids) {
        constexpr float EPS = 1.0f / 1024.0f;
        faiss::RandomGenerator rng(1234);
        for (int ci = 0; ci < numCentroids; ci++) {
            if (hassign[ci] != 0) {
                continue;
            }
            size_t cj;
            for (cj = 0; true; cj = (cj + 1) % numCentroids) {
                const float p = (hassign[cj] - 1.0f) /
                        static_cast<float>(totalSize - numCentroids);
                const float r = rng.rand_float();
                if (r < p) {
                    break;
                }
            }
            // Copy centroid
            std::memcpy(
                    centroidsHost.data() + static_cast<size_t>(ci) * dim,
                    centroidsHost.data() + static_cast<size_t>(cj) * dim,
                    static_cast<size_t>(dim) * sizeof(float));
            // Tiny perturbation in opposite directions on even/odd dimensions
            for (int j = 0; j < dim; j++) {
                const size_t ciOff = static_cast<size_t>(ci) * dim + j;
                const size_t cjOff = static_cast<size_t>(cj) * dim + j;
                if (j % 2 == 0) {
                    centroidsHost[ciOff] *= 1.0f + EPS;
                    centroidsHost[cjOff] *= 1.0f - EPS;
                } else {
                    centroidsHost[ciOff] *= 1.0f - EPS;
                    centroidsHost[cjOff] *= 1.0f + EPS;
                }
            }
            // Split membership evenly
            hassign[ci] = hassign[cj] / 2;
            hassign[cj] -= hassign[ci];
        }
    }
}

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
        bool verbose) {
    FAISS_ASSERT(resources != nullptr);
    FAISS_ASSERT(n > 0);
    FAISS_ASSERT(x != nullptr);
    FAISS_ASSERT(dim > 0);
    FAISS_THROW_IF_NOT_MSG(
            niter > 0, "K-means iteration count must be positive");
    FAISS_THROW_IF_NOT_MSG(nredo > 0, "K-means redo count must be positive");
    FAISS_ASSERT(n >= numCentroids);
    FAISS_ASSERT(numCentroids >= kMinCentroids);
    FAISS_THROW_IF_NOT_MSG(
            n <= std::numeric_limits<int>::max(),
            "K-means training size exceeds supported range");
    (void)getVectorCoreCount(getCurrentDevice());

    const int totalSize = static_cast<int>(n);
    const int deviceDim = getFusedAssignDim(dim);
    const int64_t actualSeed = seed >= 0
            ? seed
            : static_cast<int64_t>(std::chrono::high_resolution_clock::now()
                                           .time_since_epoch()
                                           .count());

    aclrtStream stream = resources->getDefaultStreamCurrentDevice();

    // Allocate all device tensors once (reused across iterations / batches).
    DeviceTensor<float, 2, true> dataDev(
            resources, {(idx_t)totalSize, (idx_t)deviceDim}, false, stream);
    DeviceTensor<float, 2, true> centroidsDev(
            resources, {(idx_t)numCentroids, (idx_t)deviceDim}, false, stream);
    DeviceTensor<float, 1, true> centroidsSqrDev(
            resources, {(idx_t)numCentroids}, false, stream);
    DeviceTensor<int32_t, 1, true> assignmentLabelsDev(
            resources, {(idx_t)totalSize}, false, stream);

    // Initialize training data and centroids on host.
    std::vector<float> trainDataHost(static_cast<size_t>(totalSize) * dim);
    std::vector<float> centroidsHost(static_cast<size_t>(numCentroids) * dim);
    initTraining(
            totalSize,
            dim,
            numCentroids,
            x,
            trainDataHost,
            centroidsHost,
            actualSeed,
            spherical);

    const auto op = getCoarseAssignOp(/*retryMissing=*/true);

    std::vector<float> trainDataDeviceHost;
    const float* trainDataDevice = trainDataHost.data();
    if (deviceDim != dim) {
        trainDataDeviceHost.assign(
                static_cast<size_t>(totalSize) * deviceDim, 0.0f);
        for (int i = 0; i < totalSize; ++i) {
            std::memcpy(
                    trainDataDeviceHost.data() +
                            static_cast<size_t>(i) * deviceDim,
                    trainDataHost.data() + static_cast<size_t>(i) * dim,
                    static_cast<size_t>(dim) * sizeof(float));
        }
        trainDataDevice = trainDataDeviceHost.data();
    }
    const size_t trainDataDeviceBytes =
            static_cast<size_t>(totalSize) * deviceDim * sizeof(float);
    ACL_VERIFY(aclrtMemcpy(
            dataDev.data(),
            trainDataDeviceBytes,
            trainDataDevice,
            trainDataDeviceBytes,
            ACL_MEMCPY_HOST_TO_DEVICE));

    std::vector<float> bestCentroids;
    double bestObjective = assignmentMetric == faiss::METRIC_INNER_PRODUCT
            ? -HUGE_VAL
            : HUGE_VAL;
    const auto trainStart = verbose ? std::chrono::steady_clock::now()
                                    : std::chrono::steady_clock::time_point{};
    for (int redo = 0; redo < nredo; ++redo) {
        if (redo != 0) {
            initTraining(
                    totalSize,
                    dim,
                    numCentroids,
                    x,
                    trainDataHost,
                    centroidsHost,
                    actualSeed + redo * kRedoSeedStride,
                    spherical);
        }
        const double objective = trainOnce(
                op,
                resources,
                dim,
                deviceDim,
                numCentroids,
                stream,
                dataDev.data(),
                centroidsDev.data(),
                centroidsSqrDev.data(),
                assignmentLabelsDev.data(),
                centroidsHost,
                trainDataHost,
                niter,
                spherical,
                assignmentMetric,
                verbose,
                redo,
                nredo);
        const bool isBetter = bestCentroids.empty() ||
                (assignmentMetric == faiss::METRIC_INNER_PRODUCT
                         ? objective > bestObjective
                         : objective < bestObjective);
        if (verbose) {
            printf("  NpuIVFPQ::train: redo %d/%d final objective=%.6e "
                   "selected=%s elapsed=%.3f s\n",
                   redo + 1,
                   nredo,
                   objective,
                   isBetter ? "yes" : "no",
                   std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - trainStart)
                           .count());
        }
        if (isBetter) {
            bestObjective = objective;
            bestCentroids = centroidsHost;
        }
    }
    centroidsOut = std::move(bestCentroids);
}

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
        bool verbose) {
    FAISS_THROW_IF_NOT_MSG(
            !resources.empty() && resources.size() == devices.size(),
            "distributed K-means requires one resource manager per device");
    FAISS_THROW_IF_NOT_MSG(x != nullptr, "training data must not be null");
    FAISS_THROW_IF_NOT_MSG(
            n >= numCentroids && n <= std::numeric_limits<int>::max(),
            "distributed K-means training size is invalid");
    FAISS_THROW_IF_NOT_MSG(dim > 0, "training dimension must be positive");
    FAISS_THROW_IF_NOT_MSG(
            niter > 0, "K-means iteration count must be positive");
    FAISS_THROW_IF_NOT_MSG(nredo > 0, "K-means redo count must be positive");

    struct TrainingState {
        int device = -1;
        int offset = 0;
        int size = 0;
        NpuResources* resources = nullptr;
        aclrtStream stream = nullptr;
        std::unique_ptr<DeviceTensor<float, 2, true>> dataDev;
        std::unique_ptr<DeviceTensor<float, 2, true>> centroidsDev;
        std::unique_ptr<DeviceTensor<float, 1, true>> centroidsSqrDev;
        std::unique_ptr<DeviceTensor<int32_t, 1, true>> assignmentLabelsDev;
        std::vector<int32_t> assignments;
    };

    const int totalSize = static_cast<int>(n);
    const int deviceDim = getFusedAssignDim(dim);
    const int workerCount = static_cast<int>(resources.size());
    const int fragmentSize = (totalSize + workerCount - 1) / workerCount;
    const int64_t actualSeed = seed >= 0
            ? seed
            : static_cast<int64_t>(std::chrono::high_resolution_clock::now()
                                           .time_since_epoch()
                                           .count());
    std::vector<float> trainDataHost(static_cast<size_t>(totalSize) * dim);
    std::vector<float> trainDataDeviceHost;
    std::vector<float> centroidsHost(static_cast<size_t>(numCentroids) * dim);
    initTraining(
            totalSize,
            dim,
            numCentroids,
            x,
            trainDataHost,
            centroidsHost,
            actualSeed,
            spherical);
    const float* trainDataDevice = trainDataHost.data();
    if (deviceDim != dim) {
        trainDataDeviceHost.assign(
                static_cast<size_t>(totalSize) * deviceDim, 0.0f);
        for (int i = 0; i < totalSize; ++i) {
            std::memcpy(
                    trainDataDeviceHost.data() +
                            static_cast<size_t>(i) * deviceDim,
                    trainDataHost.data() + static_cast<size_t>(i) * dim,
                    static_cast<size_t>(dim) * sizeof(float));
        }
        trainDataDevice = trainDataDeviceHost.data();
    }
    const auto op = getCoarseAssignOp(/*retryMissing=*/true);

    std::vector<std::unique_ptr<TrainingState>> states;
    states.reserve(resources.size());
    for (int worker = 0; worker < workerCount; ++worker) {
        const int offset = worker * fragmentSize;
        const int shardSize =
                std::min(fragmentSize, std::max(0, totalSize - offset));
        if (shardSize == 0) {
            continue;
        }

        auto state = std::make_unique<TrainingState>();
        state->device = devices[static_cast<size_t>(worker)];
        state->offset = offset;
        state->size = shardSize;
        state->resources = resources[static_cast<size_t>(worker)];
        FAISS_THROW_IF_NOT_MSG(
                state->resources != nullptr,
                "distributed K-means resource manager is null");

        DeviceScope scope(state->device);
        state->resources->initializeForDevice(state->device);
        state->stream = state->resources->getDefaultStream(state->device);
        (void)getVectorCoreCount(state->device);

        state->dataDev = std::make_unique<DeviceTensor<float, 2, true>>(
                state->resources,
                std::initializer_list<idx_t>{shardSize, deviceDim},
                false,
                state->stream);
        state->centroidsDev = std::make_unique<DeviceTensor<float, 2, true>>(
                state->resources,
                std::initializer_list<idx_t>{numCentroids, deviceDim},
                false,
                state->stream);
        state->centroidsSqrDev = std::make_unique<DeviceTensor<float, 1, true>>(
                state->resources,
                std::initializer_list<idx_t>{numCentroids},
                false,
                state->stream);
        state->assignmentLabelsDev =
                std::make_unique<DeviceTensor<int32_t, 1, true>>(
                        state->resources,
                        std::initializer_list<idx_t>{shardSize},
                        false,
                        state->stream);

        const size_t shardBytes =
                static_cast<size_t>(shardSize) * deviceDim * sizeof(float);
        ACL_VERIFY(aclrtMemcpy(
                state->dataDev->data(),
                shardBytes,
                trainDataDevice + static_cast<size_t>(offset) * deviceDim,
                shardBytes,
                ACL_MEMCPY_HOST_TO_DEVICE));

        state->assignments.resize(static_cast<size_t>(shardSize));
        states.push_back(std::move(state));
    }

    std::vector<int32_t> assignments(static_cast<size_t>(totalSize));
    std::vector<float> bestCentroids;
    double bestObjective = assignmentMetric == faiss::METRIC_INNER_PRODUCT
            ? -HUGE_VAL
            : HUGE_VAL;
    const auto trainStart = verbose ? std::chrono::steady_clock::now()
                                    : std::chrono::steady_clock::time_point{};
    for (int redo = 0; redo < nredo; ++redo) {
        if (redo != 0) {
            initTraining(
                    totalSize,
                    dim,
                    numCentroids,
                    x,
                    trainDataHost,
                    centroidsHost,
                    actualSeed + redo * kRedoSeedStride,
                    spherical);
        }
        CentroidUpdateWorkspace centroidWorkspace;
        double objective = 0.0;
        double previousObjective = 0.0;
        bool hasPreviousObjective = false;
        for (int iter = 0; iter < niter; ++iter) {
            std::vector<std::future<void>> workers;
            workers.reserve(states.size());
            for (const auto& statePtr : states) {
                TrainingState* state = statePtr.get();
                workers.emplace_back(std::async(
                        std::launch::async,
                        [state,
                         op,
                         &centroidsHost,
                         numCentroids,
                         dim,
                         deviceDim,
                         assignmentMetric]() {
                            DeviceScope scope(state->device);
                            uploadCentroids(
                                    numCentroids,
                                    dim,
                                    deviceDim,
                                    centroidsHost,
                                    state->centroidsDev->data());
                            assignTrainingVectors(
                                    op,
                                    state->resources,
                                    numCentroids,
                                    dim,
                                    deviceDim,
                                    state->size,
                                    centroidsHost,
                                    state->dataDev->data(),
                                    state->assignments,
                                    state->stream,
                                    state->centroidsDev->data(),
                                    state->centroidsSqrDev->data(),
                                    state->assignmentLabelsDev->data(),
                                    assignmentMetric);
                        }));
            }
            for (auto& worker : workers) {
                worker.get();
            }
            for (const auto& state : states) {
                std::copy(
                        state->assignments.begin(),
                        state->assignments.end(),
                        assignments.begin() + state->offset);
            }
            // Verbose mode reports convergence every iteration; otherwise the
            // final objective alone is sufficient to select the best redo.
            if (verbose || iter == niter - 1) {
                objective = computeKMeansObjective(
                        dim,
                        totalSize,
                        assignments,
                        trainDataHost,
                        centroidsHost,
                        assignmentMetric);
                if (verbose) {
                    const double delta = hasPreviousObjective
                            ? objective - previousObjective
                            : 0.0;
                    const double relativeChange = hasPreviousObjective
                            ? std::abs(delta) /
                                    std::max(std::abs(previousObjective), 1.0)
                            : 0.0;
                    printf("    NpuIVFPQ::train: redo %d/%d iter %d/%d "
                           "objective=%.6e delta=%.6e rel_change=%.3e "
                           "status=%s elapsed=%.3f s\n",
                           redo + 1,
                           nredo,
                           iter + 1,
                           niter,
                           objective,
                           delta,
                           relativeChange,
                           getKMeansProgressStatus(
                                   objective,
                                   previousObjective,
                                   hasPreviousObjective,
                                   assignmentMetric),
                           std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() -
                                   trainStart)
                                   .count());
                    previousObjective = objective;
                    hasPreviousObjective = true;
                }
            }
            updateCentroids(
                    numCentroids,
                    dim,
                    totalSize,
                    assignments,
                    trainDataHost,
                    centroidsHost,
                    centroidWorkspace);
            if (spherical) {
                faiss::fvec_renorm_L2(dim, numCentroids, centroidsHost.data());
            }
        }
        const bool isBetter = bestCentroids.empty() ||
                (assignmentMetric == faiss::METRIC_INNER_PRODUCT
                         ? objective > bestObjective
                         : objective < bestObjective);
        if (verbose) {
            printf("  NpuIVFPQ::train: redo %d/%d final objective=%.6e "
                   "selected=%s elapsed=%.3f s\n",
                   redo + 1,
                   nredo,
                   objective,
                   isBetter ? "yes" : "no",
                   std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - trainStart)
                           .count());
        }
        if (isBetter) {
            bestObjective = objective;
            bestCentroids = centroidsHost;
        }
    }

    centroidsOut = std::move(bestCentroids);
}

} // namespace kmeans
} // namespace npu
} // namespace faiss
