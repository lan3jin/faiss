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

#include <faiss/impl/FaissAssert.h>
#include <faiss/npu/impl/Cagra.h>
#include <faiss/npu/impl/CagraConnectivity.h>
#include <faiss/npu/utils/AclTensorUtils.h>
#include <faiss/npu/utils/CagraOpApi.h>
#include <faiss/npu/utils/DeviceUtils.h>

#include <acl/acl.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <utility>

namespace faiss {
namespace npu {
namespace {

constexpr uint32_t kMaxIntermediateDegree = 128;
constexpr uint32_t kSampleDegree = 32;
constexpr uint32_t kSizeChannels = 4;
constexpr uint32_t kMaxSearchBatch = 64;
// Amortize query quantization across pages without retaining every query.
constexpr uint32_t kMaxQuantizedQueries = 1024;
constexpr int kMaxSearchTopK = 1024;
constexpr int kQuantBits = 6;
constexpr int kPrecomputeSize = 4;

void validateCagraDevice(int device) {
    validateNpuDevice(device, "CAGRA");
}

bool isSearchDimensionSupported(int dim) {
    return dim == 64 || dim == 128 || dim == 256 || dim == 512 || dim == 1024 ||
            dim == 1536 || dim == 3072;
}

bool isSearchDegreeSupported(uint32_t degree) {
    return degree == 64 || degree == 128 || degree == 256 || degree == 512;
}

class DeviceBuffer {
   public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t bytes) {
        allocate(bytes);
    }
    ~DeviceBuffer() {
        reset();
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept
            : data_(other.data_), bytes_(other.bytes_) {
        other.data_ = nullptr;
        other.bytes_ = 0;
    }
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = other.data_;
            bytes_ = other.bytes_;
            other.data_ = nullptr;
            other.bytes_ = 0;
        }
        return *this;
    }
    void allocate(size_t bytes) {
        reset();
        if (bytes == 0) {
            return;
        }
        const aclError status =
                aclrtMalloc(&data_, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
        FAISS_THROW_IF_NOT_FMT(
                status == ACL_SUCCESS,
                "CAGRA aclrtMalloc(%zu bytes) failed: ACL error %d; details: %s",
                bytes,
                static_cast<int>(status),
                aclErrorDetails());
        bytes_ = bytes;
    }
    void reset() {
        if (data_ != nullptr) {
            aclrtFree(data_);
            data_ = nullptr;
            bytes_ = 0;
        }
    }
    void zero() {
        const aclError status = aclrtMemsetChunked(data_, bytes_, 0, bytes_);
        FAISS_THROW_IF_NOT_FMT(
                status == ACL_SUCCESS,
                "CAGRA aclrtMemset(%zu bytes) failed: ACL error %d; details: %s",
                bytes_,
                static_cast<int>(status),
                aclErrorDetails());
    }
    void copyFromHost(const void* source, size_t bytes) {
        FAISS_THROW_IF_NOT(bytes <= bytes_);
        const aclError status = aclrtMemcpyChunked(
                data_, bytes_, source, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
        FAISS_THROW_IF_NOT_FMT(
                status == ACL_SUCCESS,
                "CAGRA host-to-device copy (%zu bytes) failed: ACL error %d; details: %s",
                bytes,
                static_cast<int>(status),
                aclErrorDetails());
    }
    void copyToHost(void* destination, size_t bytes) const {
        FAISS_THROW_IF_NOT(bytes <= bytes_);
        const aclError status = aclrtMemcpyChunked(
                destination, bytes, data_, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
        FAISS_THROW_IF_NOT_FMT(
                status == ACL_SUCCESS,
                "CAGRA device-to-host copy (%zu bytes) failed: ACL error %d; details: %s",
                bytes,
                static_cast<int>(status),
                aclErrorDetails());
    }
    void* data() const {
        return data_;
    }
    size_t size() const {
        return bytes_;
    }

   private:
    void* data_ = nullptr;
    size_t bytes_ = 0;
};

template <typename T>
std::vector<T> copyToHost(const DeviceBuffer& buffer, size_t elements) {
    std::vector<T> result(elements);
    buffer.copyToHost(result.data(), elements * sizeof(T));
    return result;
}

AclTensorGuard makeTensor(
        void* data,
        aclDataType type,
        std::initializer_list<int64_t> dimensions) {
    std::vector<int64_t> shape(dimensions);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    aclTensor* tensor = aclCreateTensor(
            shape.data(),
            static_cast<int64_t>(shape.size()),
            type,
            strides.data(),
            0,
            ACL_FORMAT_ND,
            shape.data(),
            static_cast<int64_t>(shape.size()),
            data);
    FAISS_THROW_IF_NOT_FMT(
            tensor != nullptr,
            "CAGRA aclCreateTensor failed; ACL details: %s",
            aclErrorDetails());
    return AclTensorGuard(tensor);
}

template <typename Prepare>
void runOp(
        const char* name,
        aclrtStream stream,
        Prepare prepare,
        CagraOpExec execute) {
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus status = prepare(&workspaceSize, &executor);
    FAISS_THROW_IF_NOT_FMT(
            status == ACL_SUCCESS,
            "%s GetWorkspaceSize failed: %d; ACL details: %s",
            name,
            static_cast<int>(status),
            aclErrorDetails());
    DeviceBuffer workspace(workspaceSize);
    status = execute(workspace.data(), workspaceSize, executor, stream);
    FAISS_THROW_IF_NOT_FMT(
            status == ACL_SUCCESS,
            "%s launch failed: %d; ACL details: %s",
            name,
            static_cast<int>(status),
            aclErrorDetails());
    const aclError syncStatus = aclrtSynchronizeStream(stream);
    FAISS_THROW_IF_NOT_FMT(
            syncStatus == ACL_SUCCESS,
            "%s synchronization failed: ACL error %d; details: %s",
            name,
            static_cast<int>(syncStatus),
            aclErrorDetails());
}

std::vector<float> orthogonalMatrix(int dim) {
    std::mt19937 random(42);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> matrix(static_cast<size_t>(dim) * dim);
    std::vector<float> output(static_cast<size_t>(dim) * dim);
    for (float& value : matrix) {
        value = normal(random);
    }
    for (int row = 0; row < dim; ++row) {
        float* current = output.data() + static_cast<size_t>(row) * dim;
        std::copy(
                matrix.begin() + static_cast<size_t>(row) * dim,
                matrix.begin() + static_cast<size_t>(row + 1) * dim,
                current);
        for (int previous = 0; previous < row; ++previous) {
            const float* basis =
                    output.data() + static_cast<size_t>(previous) * dim;
            float projection = 0.0F;
            for (int column = 0; column < dim; ++column) {
                projection += current[column] * basis[column];
            }
            for (int column = 0; column < dim; ++column) {
                current[column] -= projection * basis[column];
            }
        }
        float norm = 0.0F;
        for (int column = 0; column < dim; ++column) {
            norm += current[column] * current[column];
        }
        norm = std::sqrt(norm);
        FAISS_THROW_IF_NOT_MSG(norm > 1e-10F, "Orthogonalization failed");
        for (int column = 0; column < dim; ++column) {
            current[column] /= norm;
        }
    }
    std::vector<float> transpose(static_cast<size_t>(dim) * dim);
    for (int row = 0; row < dim; ++row) {
        for (int column = 0; column < dim; ++column) {
            transpose[static_cast<size_t>(column) * dim + row] =
                    output[static_cast<size_t>(row) * dim + column];
        }
    }
    return transpose;
}

void packBits(const uint8_t* bits, int count, uint8_t* output) {
    int bytes = (count + 7) / 8;
    std::memset(output, 0, bytes);
    for (int i = 0; i < count; ++i) {
        if ((bits[i] & 1U) != 0) {
            output[i / 8] |= static_cast<uint8_t>(1U << (i % 8));
        }
    }
}

void storeFloat(float value, uint8_t* output) {
    std::memcpy(output, &value, sizeof(value));
}

} // namespace

struct Cagra::Impl {
    Impl(std::shared_ptr<NpuResources> resourcesValue,
         int deviceValue,
         int dimValue,
         CagraBuildConfig configValue)
            : resources(std::move(resourcesValue)),
              device(deviceValue),
              dim(dimValue),
              config(configValue) {}

    std::shared_ptr<NpuResources> resources;
    int device;
    int dim;
    CagraBuildConfig config;
    idx_t count = 0;
    int codeSize = 0;
    int rotatedSize = 0;
    std::vector<float> hostData;
    std::vector<uint32_t> hostGraph;
    std::vector<float> centroid;
    std::vector<float> rotation;
    DeviceBuffer dataDevice;
    DeviceBuffer graphDevice;
    DeviceBuffer visitedDevice;
    DeviceBuffer codeDevice;

    void validateData(idx_t n) const {
        FAISS_THROW_IF_NOT_MSG(resources != nullptr, "resources is null");
        FAISS_THROW_IF_NOT_FMT(
                device >= 0,
                "CAGRA device=%d; expected a nonnegative visible NPU device ID",
                device);
        FAISS_THROW_IF_NOT_FMT(
                isSearchDimensionSupported(dim),
                "CAGRA dim=%d; expected dim in {64, 128, 256, 512, 1024, 1536, 3072}",
                dim);
        FAISS_THROW_IF_NOT_FMT(
                n > 1 && n <= std::numeric_limits<int32_t>::max(),
                "CAGRA n=%lld; expected n in [2, %d]",
                static_cast<long long>(n),
                std::numeric_limits<int32_t>::max());
    }

    void validate(idx_t n) const {
        validateData(n);
        FAISS_THROW_IF_NOT_FMT(
                isSearchDegreeSupported(config.graphDegree) &&
                        config.graphDegree <= config.intermediateDegree &&
                        config.intermediateDegree <= kMaxIntermediateDegree,
                "CAGRA graph_degree=%u, intermediate_graph_degree=%u; "
                "expected graph_degree in {64, 128} and graph_degree <= intermediate_graph_degree <= 128",
                config.graphDegree,
                config.intermediateDegree);
        FAISS_THROW_IF_NOT_FMT(
                config.intermediateDegree < static_cast<uint64_t>(n),
                "CAGRA n=%lld, intermediate_graph_degree=%u; "
                "expected n > intermediate_graph_degree (minimum n=%u)",
                static_cast<long long>(n),
                config.intermediateDegree,
                config.intermediateDegree + 1);
        FAISS_THROW_IF_NOT_FMT(
                config.maxIterations > 0,
                "CAGRA nn_descent_niter=%u; expected nn_descent_niter in [1, %u]",
                config.maxIterations,
                std::numeric_limits<uint32_t>::max());
        FAISS_THROW_IF_NOT_FMT(
                config.terminationThreshold >= 0.0F &&
                        config.terminationThreshold <= 1.0F,
                "CAGRA termination_threshold=%g; expected a finite value in [0, 1]",
                static_cast<double>(config.terminationThreshold));
    }

    void quantizeBase() {
        centroid.assign(dim, 0.0F);
#pragma omp parallel for
        for (int column = 0; column < dim; ++column) {
            double sum = 0.0;
            for (idx_t row = 0; row < count; ++row) {
                sum += hostData[static_cast<size_t>(row) * dim + column];
            }
            centroid[column] = static_cast<float>(sum / count);
        }
        rotation = orthogonalMatrix(dim);
        int offset = (dim + 7) / 8;
        codeSize = offset * kQuantBits + 16;
        rotatedSize = offset * kQuantBits;
        std::vector<uint8_t> codes(static_cast<size_t>(count) * codeSize, 0);
        constexpr float shift = 32.0F;
        constexpr float halfRange = 31.0F;
#pragma omp parallel
        {
            std::vector<float> rotated(dim);
            std::vector<uint8_t> quantized(dim);
            std::vector<uint8_t> bits(dim);
#pragma omp for
            for (idx_t row = 0; row < count; ++row) {
                const float* source =
                        hostData.data() + static_cast<size_t>(row) * dim;
                float maxAbs = 0.0F;
                for (int output = 0; output < dim; ++output) {
                    float value = 0.0F;
                    for (int input = 0; input < dim; ++input) {
                        value += (source[input] - centroid[input]) *
                                rotation[static_cast<size_t>(input) * dim +
                                         output];
                    }
                    rotated[output] = value;
                    maxAbs = std::max(maxAbs, std::fabs(value));
                }
                float scale = maxAbs == 0.0F ? 1.0F : maxAbs / halfRange;
                float sum = 0.0F;
                for (int column = 0; column < dim; ++column) {
                    float value = std::round(rotated[column] / scale + shift);
                    value = std::max(0.0F, std::min(63.0F, value));
                    quantized[column] = static_cast<uint8_t>(value);
                    sum += value;
                }
                uint8_t* code =
                        codes.data() + static_cast<size_t>(row) * codeSize;
                for (int bit = 0; bit < kQuantBits; ++bit) {
                    for (int column = 0; column < dim; ++column) {
                        bits[column] = (quantized[column] >> bit) & 1U;
                    }
                    packBits(bits.data(), dim, code + bit * offset);
                }
                float norm = 0.0F;
                for (int column = 0; column < dim; ++column) {
                    float delta = source[column] - centroid[column];
                    norm += delta * delta;
                }
                int metadata = offset * kQuantBits;
                storeFloat(norm, code + metadata);
                storeFloat(shift, code + metadata + 4);
                storeFloat(scale, code + metadata + 8);
                storeFloat(sum, code + metadata + 12);
            }
        }
        codeDevice.allocate(codes.size());
        codeDevice.copyFromHost(codes.data(), codes.size());
    }

    void quantizeQueries(
            idx_t n,
            const float* queries,
            std::vector<float>& precompute,
            std::vector<uint8_t>& rotatedCodes) const {
        precompute.assign(static_cast<size_t>(n) * kPrecomputeSize, 0.0F);
        rotatedCodes.assign(static_cast<size_t>(n) * rotatedSize, 0);
        int offset = (dim + 7) / 8;
        constexpr float shift = 32.0F;
        constexpr float halfRange = 31.0F;
#pragma omp parallel
        {
            std::vector<float> rotated(dim);
            std::vector<uint8_t> quantized(dim);
            std::vector<uint8_t> bits(dim);
#pragma omp for
            for (idx_t row = 0; row < n; ++row) {
                const float* query = queries + static_cast<size_t>(row) * dim;
                float maxAbs = 0.0F;
                for (int output = 0; output < dim; ++output) {
                    float value = 0.0F;
                    for (int input = 0; input < dim; ++input) {
                        value += (query[input] - centroid[input]) *
                                rotation[static_cast<size_t>(input) * dim +
                                         output];
                    }
                    rotated[output] = value;
                    maxAbs = std::max(maxAbs, std::fabs(value));
                }
                float scale = maxAbs == 0.0F ? 1.0F : maxAbs / halfRange;
                float sum = 0.0F;
                for (int column = 0; column < dim; ++column) {
                    float value = std::round(rotated[column] / scale + shift);
                    value = std::max(0.0F, std::min(63.0F, value));
                    quantized[column] = static_cast<uint8_t>(value);
                    sum += value;
                }
                uint8_t* output = rotatedCodes.data() +
                        static_cast<size_t>(row) * rotatedSize;
                for (int bit = 0; bit < kQuantBits; ++bit) {
                    for (int column = 0; column < dim; ++column) {
                        bits[column] = (quantized[column] >> bit) & 1U;
                    }
                    packBits(bits.data(), dim, output + bit * offset);
                }
                float norm = 0.0F;
                for (int column = 0; column < dim; ++column) {
                    float delta = query[column] - centroid[column];
                    norm += delta * delta;
                }
                float* metadata = precompute.data() +
                        static_cast<size_t>(row) * kPrecomputeSize;
                metadata[0] = norm;
                metadata[1] = shift;
                metadata[2] = scale;
                metadata[3] = sum;
            }
        }
    }
};

Cagra::Cagra(
        std::shared_ptr<NpuResources> resources,
        int device,
        int dim,
        CagraBuildConfig config)
        : impl_(new Impl(std::move(resources), device, dim, config)) {
    // Reject invalid CAGRA configuration before any shared DeviceScope can
    // select it. Device count is queried once at construction, not per search.
    if (impl_->resources != nullptr) {
        validateCagraDevice(device);
    }
}

Cagra::~Cagra() = default;

void Cagra::build(idx_t n, const float* data) {
    impl_->validate(n);
    FAISS_THROW_IF_NOT_MSG(data != nullptr, "CAGRA data is null");
    DeviceScope scope(impl_->device);
    impl_->resources->initializeForDevice(impl_->device);
    aclrtStream stream = impl_->resources->getDefaultStream(impl_->device);
    const CagraOpApi& op = getCagraOpApi();
    const uint32_t nodeNum = static_cast<uint32_t>(n);
    const uint32_t intermediateDegree = impl_->config.intermediateDegree;
    const uint32_t graphDegree = impl_->config.graphDegree;
    const uint32_t sampleDegree = std::min(kSampleDegree, intermediateDegree);
    const size_t dataElements = static_cast<size_t>(n) * impl_->dim;
    const size_t intermediateElements =
            static_cast<size_t>(n) * intermediateDegree;
    const size_t sampleElements = static_cast<size_t>(n) * sampleDegree;
    const size_t graphElements = static_cast<size_t>(n) * graphDegree;
    DeviceBuffer dataDevice(dataElements * sizeof(float));
    DeviceBuffer graphA(intermediateElements * sizeof(uint32_t));
    DeviceBuffer graphB(intermediateElements * sizeof(uint32_t));
    DeviceBuffer distanceA(intermediateElements * sizeof(float));
    DeviceBuffer distanceB(intermediateElements * sizeof(float));
    DeviceBuffer forwardNew(sampleElements * sizeof(uint32_t));
    DeviceBuffer forwardOld(sampleElements * sizeof(uint32_t));
    DeviceBuffer reverseNew(sampleElements * sizeof(uint32_t));
    DeviceBuffer reverseOld(sampleElements * sizeof(uint32_t));
    DeviceBuffer sizes(
            static_cast<size_t>(n) * kSizeChannels * sizeof(uint32_t));
    DeviceBuffer candidateIds(intermediateElements * sizeof(uint32_t));
    DeviceBuffer candidateDistances(intermediateElements * sizeof(float));
    DeviceBuffer candidateCounts(static_cast<size_t>(n) * sizeof(uint32_t));
    DeviceBuffer updateCount(sizeof(uint32_t));
    DeviceBuffer prunedGraph(graphElements * sizeof(uint32_t));
    DeviceBuffer reverseGraph(graphElements * sizeof(uint32_t));
    DeviceBuffer reverseCounts(static_cast<size_t>(n) * sizeof(uint32_t));
    DeviceBuffer finalGraph(graphElements * sizeof(uint32_t));
    dataDevice.copyFromHost(data, dataElements * sizeof(float));

    auto dataTensor = makeTensor(dataDevice.data(), ACL_FLOAT, {n, impl_->dim});
    auto graphATensor =
            makeTensor(graphA.data(), ACL_UINT32, {n, intermediateDegree});
    auto graphBTensor =
            makeTensor(graphB.data(), ACL_UINT32, {n, intermediateDegree});
    auto distanceATensor =
            makeTensor(distanceA.data(), ACL_FLOAT, {n, intermediateDegree});
    auto distanceBTensor =
            makeTensor(distanceB.data(), ACL_FLOAT, {n, intermediateDegree});
    auto forwardNewTensor =
            makeTensor(forwardNew.data(), ACL_UINT32, {n, sampleDegree});
    auto forwardOldTensor =
            makeTensor(forwardOld.data(), ACL_UINT32, {n, sampleDegree});
    auto reverseNewTensor =
            makeTensor(reverseNew.data(), ACL_UINT32, {n, sampleDegree});
    auto reverseOldTensor =
            makeTensor(reverseOld.data(), ACL_UINT32, {n, sampleDegree});
    auto sizesTensor = makeTensor(sizes.data(), ACL_UINT32, {n, kSizeChannels});
    auto candidateIdsTensor = makeTensor(
            candidateIds.data(), ACL_UINT32, {n, intermediateDegree});
    auto candidateDistancesTensor = makeTensor(
            candidateDistances.data(), ACL_FLOAT, {n, intermediateDegree});
    auto candidateCountsTensor =
            makeTensor(candidateCounts.data(), ACL_UINT32, {n});
    auto updateCountTensor = makeTensor(updateCount.data(), ACL_UINT32, {1});
    auto prunedGraphTensor =
            makeTensor(prunedGraph.data(), ACL_UINT32, {n, graphDegree});
    auto reverseGraphTensor =
            makeTensor(reverseGraph.data(), ACL_UINT32, {n, graphDegree});
    auto reverseCountsTensor =
            makeTensor(reverseCounts.data(), ACL_UINT32, {n});
    auto finalGraphTensor =
            makeTensor(finalGraph.data(), ACL_UINT32, {n, graphDegree});

    runOp(
            "FaissCagraNndInit",
            stream,
            [&](uint64_t* workspace, aclOpExecutor** executor) {
                return op.nndInitWorkspace(
                        dataTensor,
                        intermediateDegree,
                        graphATensor,
                        distanceATensor,
                        workspace,
                        executor);
            },
            op.nndInit);

    aclTensor* currentGraph = graphATensor.get();
    aclTensor* nextGraph = graphBTensor.get();
    aclTensor* currentDistances = distanceATensor.get();
    aclTensor* nextDistances = distanceBTensor.get();
    DeviceBuffer* currentGraphBuffer = &graphA;
    uint64_t edges = static_cast<uint64_t>(n) * intermediateDegree;
    uint64_t stopUpdates = static_cast<uint64_t>(
            static_cast<double>(impl_->config.terminationThreshold) * edges);
    uint32_t iterationsExecuted = 0;
    uint32_t finalUpdates = 0;
    bool converged = false;
    for (uint32_t iteration = 0; iteration < impl_->config.maxIterations;
         ++iteration) {
        sizes.zero();
        candidateCounts.zero();
        updateCount.zero();
        runOp(
                "FaissCagraNndSampleReverse",
                stream,
                [&](uint64_t* workspace, aclOpExecutor** executor) {
                    return op.nndSampleReverseWorkspace(
                            currentGraph,
                            forwardNewTensor,
                            forwardOldTensor,
                            reverseNewTensor,
                            reverseOldTensor,
                            sizesTensor,
                            workspace,
                            executor);
                },
                op.nndSampleReverse);
        runOp(
                "FaissCagraNndLocalJoin",
                stream,
                [&](uint64_t* workspace, aclOpExecutor** executor) {
                    return op.nndLocalJoinWorkspace(
                            dataTensor,
                            forwardNewTensor,
                            forwardOldTensor,
                            reverseNewTensor,
                            reverseOldTensor,
                            sizesTensor,
                            intermediateDegree,
                            candidateIdsTensor,
                            candidateDistancesTensor,
                            candidateCountsTensor,
                            workspace,
                            executor);
                },
                op.nndLocalJoin);
        runOp(
                "FaissCagraNndUpdate",
                stream,
                [&](uint64_t* workspace, aclOpExecutor** executor) {
                    return op.nndUpdateWorkspace(
                            currentGraph,
                            currentDistances,
                            forwardNewTensor,
                            sizesTensor,
                            candidateIdsTensor,
                            candidateDistancesTensor,
                            candidateCountsTensor,
                            nextGraph,
                            nextDistances,
                            updateCountTensor,
                            workspace,
                            executor);
                },
                op.nndUpdate);
        FAISS_THROW_IF_NOT_MSG(
                aclrtSynchronizeStream(stream) == ACL_SUCCESS,
                "CAGRA NN-Descent synchronization failed");
        uint32_t updates = 0;
        updateCount.copyToHost(&updates, sizeof(updates));
        std::swap(currentGraph, nextGraph);
        std::swap(currentDistances, nextDistances);
        currentGraphBuffer =
                currentGraph == graphATensor.get() ? &graphA : &graphB;
        iterationsExecuted = iteration + 1;
        finalUpdates = updates;
        if (impl_->config.verbose) {
            std::fprintf(
                    stderr,
                    "CAGRA NN-Descent iteration=%u updates=%u threshold=%llu\n",
                    iteration,
                    updates,
                    static_cast<unsigned long long>(stopUpdates));
            std::fflush(stderr);
        }
        if (updates <= stopUpdates) {
            converged = true;
            break;
        }
    }
    if (impl_->config.verbose) {
        std::fprintf(
                stderr,
                "CAGRA NN-Descent summary iterations=%u final_updates=%u threshold=%llu converged=%s\n",
                iterationsExecuted,
                finalUpdates,
                static_cast<unsigned long long>(stopUpdates),
                converged ? "true" : "false");
        std::fflush(stderr);
    }

    std::vector<uint32_t> intermediateHost;
    if (impl_->config.guaranteeConnectivity) {
        intermediateHost.resize(intermediateElements);
        currentGraphBuffer->copyToHost(
                intermediateHost.data(),
                intermediateElements * sizeof(uint32_t));
    }
    reverseCounts.zero();
    runOp(
            "FaissCagraPruneReverse",
            stream,
            [&](uint64_t* workspace, aclOpExecutor** executor) {
                return op.pruneReverseWorkspace(
                        currentGraph,
                        graphDegree,
                        prunedGraphTensor,
                        reverseGraphTensor,
                        reverseCountsTensor,
                        workspace,
                        executor);
            },
            op.pruneReverse);
    runOp(
            "FaissCagraMerge",
            stream,
            [&](uint64_t* workspace, aclOpExecutor** executor) {
                return op.mergeWorkspace(
                        prunedGraphTensor,
                        reverseGraphTensor,
                        reverseCountsTensor,
                        finalGraphTensor,
                        workspace,
                        executor);
            },
            op.merge);
    FAISS_THROW_IF_NOT_MSG(
            aclrtSynchronizeStream(stream) == ACL_SUCCESS,
            "CAGRA graph-build synchronization failed");
    std::vector<uint32_t> graph(graphElements);
    finalGraph.copyToHost(graph.data(), graphElements * sizeof(uint32_t));
    if (impl_->config.guaranteeConnectivity) {
        guaranteeConnectivity(
                intermediateHost,
                nodeNum,
                intermediateDegree,
                graphDegree,
                graph);
    }
    dataDevice.reset();
    graphA.reset();
    graphB.reset();
    distanceA.reset();
    distanceB.reset();
    forwardNew.reset();
    forwardOld.reset();
    reverseNew.reset();
    reverseOld.reset();
    sizes.reset();
    candidateIds.reset();
    candidateDistances.reset();
    candidateCounts.reset();
    updateCount.reset();
    prunedGraph.reset();
    reverseGraph.reset();
    reverseCounts.reset();
    finalGraph.reset();
    load(n, data, graph.data(), graphDegree);
}

void Cagra::load(
        idx_t n,
        const float* data,
        const uint32_t* graph,
        uint32_t graphDegree) {
    impl_->validateData(n);
    FAISS_THROW_IF_NOT_MSG(data != nullptr, "CAGRA load data must not be null");
    FAISS_THROW_IF_NOT_MSG(
            graph != nullptr, "CAGRA load graph must not be null");
    FAISS_THROW_IF_NOT_FMT(
            isSearchDegreeSupported(graphDegree) &&
                    graphDegree < static_cast<uint64_t>(n),
            "CAGRA load graph_degree=%u, n=%lld; "
            "expected graph_degree in {64, 128, 256, 512} and graph_degree < n",
            graphDegree,
            static_cast<long long>(n));
    DeviceScope scope(impl_->device);
    auto loaded = std::make_unique<Impl>(
            impl_->resources, impl_->device, impl_->dim, impl_->config);
    loaded->count = n;
    loaded->config.graphDegree = graphDegree;
    loaded->hostData.assign(data, data + static_cast<size_t>(n) * impl_->dim);
    loaded->hostGraph.assign(
            graph, graph + static_cast<size_t>(n) * graphDegree);
    for (idx_t row = 0; row < n; ++row) {
        for (uint32_t rank = 0; rank < graphDegree; ++rank) {
            uint32_t node =
                    loaded->hostGraph
                            [static_cast<size_t>(row) * graphDegree + rank];
            FAISS_THROW_IF_NOT_FMT(
                    node < static_cast<uint64_t>(n) && node != row,
                    "CAGRA graph edge row=%lld, rank=%u, node=%u; "
                    "expected node in [0, %lld] and node != row",
                    static_cast<long long>(row),
                    rank,
                    node,
                    static_cast<long long>(n - 1));
        }
    }
    loaded->resources->initializeForDevice(loaded->device);
    loaded->dataDevice.allocate(loaded->hostData.size() * sizeof(float));
    loaded->dataDevice.copyFromHost(
            loaded->hostData.data(), loaded->hostData.size() * sizeof(float));
    loaded->graphDevice.allocate(loaded->hostGraph.size() * sizeof(uint32_t));
    loaded->graphDevice.copyFromHost(
            loaded->hostGraph.data(),
            loaded->hostGraph.size() * sizeof(uint32_t));
    size_t hashWords = (static_cast<size_t>(n) + 31) / 32;
    loaded->visitedDevice.allocate(
            kMaxSearchBatch * hashWords * sizeof(uint32_t));
    loaded->visitedDevice.zero();
    loaded->quantizeBase();
    impl_.swap(loaded);
}

void Cagra::search(
        idx_t n,
        const float* queries,
        int k,
        float* distances,
        idx_t* labels) const {
    DeviceScope scope(impl_->device);
    FAISS_THROW_IF_NOT_FMT(
            n >= 0,
            "CAGRA query count n=%lld; expected n >= 0",
            static_cast<long long>(n));
    if (n == 0) {
        return;
    }
    FAISS_THROW_IF_NOT_MSG(impl_->count > 0, "CAGRA index is empty");
    FAISS_THROW_IF_NOT_FMT(
            isSearchDimensionSupported(impl_->dim),
            "CAGRA search dim=%d; expected dim in {64, 128, 256, 512, 1024, 1536, 3072}",
            impl_->dim);
    FAISS_THROW_IF_NOT_FMT(
            isSearchDegreeSupported(impl_->config.graphDegree),
            "CAGRA search graph_degree=%u; expected graph_degree in {64, 128, 256, 512}",
            impl_->config.graphDegree);
    FAISS_THROW_IF_NOT_MSG(
            queries != nullptr, "CAGRA search queries must not be null");
    FAISS_THROW_IF_NOT_MSG(
            distances != nullptr, "CAGRA search distances must not be null");
    FAISS_THROW_IF_NOT_MSG(
            labels != nullptr, "CAGRA search labels must not be null");
    FAISS_THROW_IF_NOT_FMT(
            k > 0 && k <= kMaxSearchTopK && k <= impl_->count,
            "CAGRA search k=%d, ntotal=%lld; expected k in [1, %lld]",
            k,
            static_cast<long long>(impl_->count),
            static_cast<long long>(
                    std::min<idx_t>(kMaxSearchTopK, impl_->count)));
    const CagraOpApi& op = getCagraOpApi();
    aclrtStream stream = impl_->resources->getDefaultStream(impl_->device);
    size_t hashWords = (static_cast<size_t>(impl_->count) + 31) / 32;
    std::vector<float> precompute;
    std::vector<uint8_t> rotated;
    const idx_t maxBatch = std::min<idx_t>(n, kMaxSearchBatch);
    DeviceBuffer queryDevice(maxBatch * impl_->dim * sizeof(float));
    DeviceBuffer precomputeDevice(maxBatch * kPrecomputeSize * sizeof(float));
    DeviceBuffer rotatedDevice(maxBatch * impl_->rotatedSize);
    DeviceBuffer outputDistances(maxBatch * k * sizeof(float));
    DeviceBuffer outputIndices(maxBatch * k * sizeof(uint32_t));
    std::vector<uint32_t> pageLabels(maxBatch * k);
    idx_t quantizedBegin = 0;
    idx_t quantizedEnd = 0;
    for (idx_t begin = 0; begin < n; begin += kMaxSearchBatch) {
        if (begin == quantizedEnd) {
            quantizedBegin = begin;
            quantizedEnd =
                    begin + std::min<idx_t>(kMaxQuantizedQueries, n - begin);
            impl_->quantizeQueries(
                    quantizedEnd - quantizedBegin,
                    queries + static_cast<size_t>(quantizedBegin) * impl_->dim,
                    precompute,
                    rotated);
        }
        idx_t batch = std::min<idx_t>(kMaxSearchBatch, quantizedEnd - begin);
        const float* queryPage =
                queries + static_cast<size_t>(begin) * impl_->dim;
        const float* precomputePage = precompute.data() +
                static_cast<size_t>(begin - quantizedBegin) * kPrecomputeSize;
        const uint8_t* rotatedPage = rotated.data() +
                static_cast<size_t>(begin - quantizedBegin) *
                        impl_->rotatedSize;
        queryDevice.copyFromHost(
                queryPage,
                static_cast<size_t>(batch) * impl_->dim * sizeof(float));
        precomputeDevice.copyFromHost(
                precomputePage,
                static_cast<size_t>(batch) * kPrecomputeSize * sizeof(float));
        rotatedDevice.copyFromHost(
                rotatedPage, static_cast<size_t>(batch) * impl_->rotatedSize);

        auto queryTensor =
                makeTensor(queryDevice.data(), ACL_FLOAT, {batch, impl_->dim});
        auto graphTensor = makeTensor(
                impl_->graphDevice.data(),
                ACL_UINT32,
                {impl_->count, impl_->config.graphDegree});
        auto visitedTensor = makeTensor(
                impl_->visitedDevice.data(),
                ACL_UINT32,
                {kMaxSearchBatch, static_cast<int64_t>(hashWords)});
        auto dataTensor = makeTensor(
                impl_->dataDevice.data(),
                ACL_FLOAT,
                {impl_->count, impl_->dim});
        auto precomputeTensor = makeTensor(
                precomputeDevice.data(), ACL_FLOAT, {batch * kPrecomputeSize});
        auto codeTensor = makeTensor(
                impl_->codeDevice.data(),
                ACL_UINT8,
                {impl_->count * impl_->codeSize});
        auto rotatedTensor = makeTensor(
                rotatedDevice.data(), ACL_UINT8, {batch * impl_->rotatedSize});
        auto distancesTensor =
                makeTensor(outputDistances.data(), ACL_FLOAT, {batch, k});
        auto indicesTensor =
                makeTensor(outputIndices.data(), ACL_UINT32, {batch, k});
        runOp(
                "FaissTopkCagraRabitq",
                stream,
                [&](uint64_t* workspace, aclOpExecutor** executor) {
                    return op.rabitqWorkspace(
                            queryTensor,
                            graphTensor,
                            visitedTensor,
                            dataTensor,
                            precomputeTensor,
                            codeTensor,
                            rotatedTensor,
                            k,
                            distancesTensor,
                            indicesTensor,
                            workspace,
                            executor);
                },
                op.rabitq);
        outputDistances.copyToHost(
                distances + static_cast<size_t>(begin) * k,
                static_cast<size_t>(batch) * k * sizeof(float));
        outputIndices.copyToHost(
                pageLabels.data(),
                static_cast<size_t>(batch) * k * sizeof(uint32_t));
        for (idx_t row = 0; row < batch; ++row) {
            for (int rank = 0; rank < k; ++rank) {
                labels[static_cast<size_t>(begin + row) * k + rank] =
                        pageLabels[static_cast<size_t>(row) * k + rank];
            }
        }
    }
}

void Cagra::reset() {
    impl_->count = 0;
    impl_->hostData.clear();
    impl_->hostGraph.clear();
    impl_->centroid.clear();
    impl_->rotation.clear();
    impl_->dataDevice.reset();
    impl_->graphDevice.reset();
    impl_->visitedDevice.reset();
    impl_->codeDevice.reset();
}

idx_t Cagra::size() const {
    return impl_->count;
}

const std::vector<float>& Cagra::dataset() const {
    return impl_->hostData;
}

const std::vector<uint32_t>& Cagra::graph() const {
    return impl_->hostGraph;
}

uint32_t Cagra::graphDegree() const {
    return impl_->config.graphDegree;
}

} // namespace npu
} // namespace faiss
