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

#include <faiss/npu/impl/IVFPQ.h>

#include <algorithm>
#include <cfloat>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include <faiss/Clustering.h>
#include <faiss/IndexFlat.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/invlists/InvertedLists.h>
#include <faiss/npu/impl/IndexUtils.h>
#include <faiss/npu/utils/AclTensorUtils.h>
#include <faiss/npu/utils/CoarseAssignOp.h>
#include <faiss/npu/utils/DataCast.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/NpuKmeans.h>

namespace faiss {
namespace npu {

constexpr int IVF_PQ_BLOCK_SIZE = 16384 * 16;
constexpr int MAX_TOPK = 320;
constexpr int L3_SCAN_CHUNK_SIZE = 16384;
constexpr int L3_SCAN_CHUNK_SIZE_M32 = 8192;
constexpr int IVF_PQ_BURST_LEN = 64;
constexpr int IVF_PQ_SUBSPACE_MAX_BATCH = 256;
constexpr int IVF_PQ_SIZE_ALIGN = 8;
constexpr int IVF_PQ_FLAG_SIZE = 16;
constexpr int TOPK_FLAT_ATTR_IDX_COUNT = 9;
// L3 topk merge attrs indices (mirror of TopkIvfpqL3AttrIdx)
constexpr int TOPK_IVFPQ_L3_ATTR_ASC_IDX = 0;
constexpr int TOPK_IVFPQ_L3_ATTR_K_IDX = 1;
constexpr int TOPK_IVFPQ_L3_ATTR_BLOCK_NUM_IDX = 2;
constexpr int TOPK_IVFPQ_L3_ATTR_BATCH_NUM_IDX = 3;
constexpr int TOPK_IVFPQ_L3_ATTR_IDX_COUNT = 4;
constexpr size_t IVF_PQ_L3_TEMP_BUDGET_BYTES = 1536ULL * 1024 * 1024;
constexpr size_t IVF_BULK_STAGING_PAGE_BYTES = 256ULL * 1024 * 1024;

// Capacity computation constants for PQ inverted-list blocks.
constexpr size_t IVF_PQ_TOTAL_MIN_BUDGET = 512ULL * 1024 * 1024;
constexpr size_t IVF_PQ_MIN_CAPACITY_DEFAULT = 512 * 1024;
constexpr size_t IVF_PQ_MIN_CAPACITY_FLOOR = 4 * 1024;
constexpr size_t IVF_PQ_VEC_BATCH = 16; // vector batch / tile dimension
constexpr size_t IVF_PQ_LARGE_NLIST =
        256 * 1024; // threshold for large-nlist alignment
constexpr size_t IVF_PQ_ALIGN_SMALL = 16 * 1024;
constexpr size_t IVF_PQ_ALIGN_LARGE = 2 * 1024 * 1024;
constexpr size_t IVF_PQ_PADDING_PER_M = 2048;

class PagedHostToDeviceWriter {
   public:
    PagedHostToDeviceWriter(uint8_t* deviceData, size_t totalBytes)
            : deviceData_(deviceData),
              totalBytes_(totalBytes),
              deviceOffset_(0),
              pageSize_(0),
              page_(std::min(IVF_BULK_STAGING_PAGE_BYTES, totalBytes)) {
        FAISS_ASSERT(deviceData_ != nullptr);
        FAISS_ASSERT(totalBytes_ > 0);
    }

    void append(const void* source, size_t bytes) {
        const uint8_t* sourceBytes = static_cast<const uint8_t*>(source);
        while (bytes > 0) {
            const size_t available = page_.size() - pageSize_;
            const size_t chunk = std::min(available, bytes);
            std::memcpy(page_.data() + pageSize_, sourceBytes, chunk);
            pageSize_ += chunk;
            sourceBytes += chunk;
            bytes -= chunk;
            if (pageSize_ == page_.size()) {
                flush_();
            }
        }
    }

    void appendZeros(size_t bytes) {
        while (bytes > 0) {
            const size_t available = page_.size() - pageSize_;
            const size_t chunk = std::min(available, bytes);
            std::memset(page_.data() + pageSize_, 0, chunk);
            pageSize_ += chunk;
            bytes -= chunk;
            if (pageSize_ == page_.size()) {
                flush_();
            }
        }
    }

    void finish() {
        flush_();
        FAISS_THROW_IF_NOT_FMT(
                deviceOffset_ == totalBytes_,
                "bulk staging size mismatch: expected %zu, actual %zu",
                totalBytes_,
                deviceOffset_);
    }

   private:
    void flush_() {
        if (pageSize_ == 0) {
            return;
        }
        ACL_VERIFY(aclrtMemcpyChunked(
                deviceData_ + deviceOffset_,
                totalBytes_ - deviceOffset_,
                page_.data(),
                pageSize_,
                ACL_MEMCPY_HOST_TO_DEVICE));
        deviceOffset_ += pageSize_;
        pageSize_ = 0;
    }

    uint8_t* deviceData_;
    size_t totalBytes_;
    size_t deviceOffset_;
    size_t pageSize_;
    std::vector<uint8_t> page_;
};

struct CoarseBlockLayout {
    int blockSize;
    int blockNum;
    int64_t minDistSizePerBlock;
    int64_t totalMinDistSize;
};

static CoarseBlockLayout getCoarseBlockLayout(int nlist) {
    FAISS_THROW_IF_NOT_MSG(nlist > 0, "nlist must be positive");
    FAISS_THROW_IF_NOT_MSG(
            nlist % IVF_PQ_BURST_LEN == 0,
            "NPU IVFPQ requires nlist to be a multiple of 64");
    int blockSize = std::gcd(nlist, IVF_PQ_BLOCK_SIZE);
    int blockNum = nlist / blockSize;
    return {blockSize,
            blockNum,
            blockSize / IVF_PQ_BURST_LEN * 2,
            static_cast<int64_t>(nlist) / IVF_PQ_BURST_LEN * 2};
}

template <typename T>
static void ensureDeviceVectorSize(
        DeviceVector<T>& buffer,
        size_t size,
        aclrtStream stream) {
    if (buffer.size() != size) {
        buffer.resize(size, stream);
    }
}

template <typename T>
static DeviceVector<T>& ensureDeviceVectorCache(
        std::unique_ptr<DeviceVector<T>>& buffer,
        NpuResources* resources,
        aclrtStream stream) {
    if (!buffer) {
        buffer = std::make_unique<DeviceVector<T>>(
                resources,
                AllocInfo(
                        AllocType::TemporaryMemoryBuffer,
                        getCurrentDevice(),
                        MemorySpace::Device,
                        stream));
    }
    return *buffer;
}

template <typename T>
static void clearDeviceVectorCache(std::unique_ptr<DeviceVector<T>>& buffer) {
    if (buffer) {
        buffer->clear();
    }
}

// ============================================================
// ACLNN function pointer types for IVFPQ operators
// ============================================================

// L1 distance: aclnnFaissDistFlatExtremaFp32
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

using aclnnFaissEncodeIvfpqResidualGetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* query,
        const aclTensor* centroids,
        const aclTensor* assignments,
        const aclTensor* codebook,
        aclTensor* codes,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);
using aclnnFaissEncodeIvfpqResidualFuncType = aclnnStatus (*)(
        void* workspace,
        uint64_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream);

// L1 topk: aclnnFaissTopkFlatFp32Cpu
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

// L2 subspace distance: aclnnFaissDistIvfpqSubspace
using aclnnFaissDistIvfpqSubspaceGetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* query,
        const aclTensor* codeBook,
        const int64_t metricType,
        aclTensor* distance,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);
using aclnnFaissDistIvfpqSubspaceFuncType = aclnnStatus (*)(
        void* workspace,
        uint64_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream);

// L3 PQ search distance: aclnnFaissDistIvfpqIp
using aclnnFaissDistIvfpqIpGetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* queryPQ,
        const aclTensor* codeBase,
        const aclTensor* codeOffset,
        const aclTensor* codeSize,
        const aclTensor* coarseBias,
        const aclTensor* topk,
        const aclTensor* labelBase,
        const aclTensor* labelOffset,
        aclTensor* topkIndex,
        aclTensor* topkValue,
        aclTensor* topkLabelFinal,
        aclTensor* topkValueFinal,
        aclTensor* flag,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);
using aclnnFaissDistIvfpqIpFuncType = aclnnStatus (*)(
        void* workspace,
        uint64_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream);

// L3 PQ search distance: aclnnFaissDistIvfpqL2
using aclnnFaissDistIvfpqL2GetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* queryPQ,
        const aclTensor* codeBase,
        const aclTensor* codeOffset,
        const aclTensor* codeSize,
        const aclTensor* topk,
        const aclTensor* labelBase,
        const aclTensor* labelOffset,
        aclTensor* topkIndex,
        aclTensor* topkValue,
        aclTensor* topkLabelFinal,
        aclTensor* topkValueFinal,
        aclTensor* flag,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);
using aclnnFaissDistIvfpqL2FuncType = aclnnStatus (*)(
        void* workspace,
        uint64_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream);

// L3 topk merge: aclnnFaissTopkIvfpqL3Cpu
using aclnnFaissTopkIvfpqL3CpuGetWorkspaceSizeFuncType = aclnnStatus (*)(
        const aclTensor* topkLabels,
        const aclTensor* topkDists,
        const aclTensor* opflag,
        const aclTensor* attr,
        aclTensor* outdists,
        aclTensor* outlabels,
        uint64_t* workspaceSize,
        aclOpExecutor** executor);
using aclnnFaissTopkIvfpqL3CpuFuncType = aclnnStatus (*)(
        void* workspace,
        uint64_t workspaceSize,
        aclOpExecutor* executor,
        aclrtStream stream);

// ============================================================
// Load ACLNN function pointers via getOpApiFuncAddr
// ============================================================
auto aclnnFaissDistFlatExtremaFp32GetWorkspaceSize =
        (aclnnFaissDistFlatExtremaFp32GetWorkspaceSizeFuncType)getOpApiFuncAddr(
                "aclnnFaissDistFlatExtremaFp32GetWorkspaceSize");
auto aclnnFaissDistFlatExtremaFp32 =
        (aclnnFaissDistFlatExtremaFp32FuncType)getOpApiFuncAddr(
                "aclnnFaissDistFlatExtremaFp32");

auto aclnnFaissEncodeIvfpqResidualGetWorkspaceSize =
        (aclnnFaissEncodeIvfpqResidualGetWorkspaceSizeFuncType)getOpApiFuncAddr(
                "aclnnFaissEncodeIvfpqResidualGetWorkspaceSize");
auto aclnnFaissEncodeIvfpqResidual =
        (aclnnFaissEncodeIvfpqResidualFuncType)getOpApiFuncAddr(
                "aclnnFaissEncodeIvfpqResidual");

auto aclnnFaissTopkFlatFp32CpuGetWorkspaceSize =
        (aclnnFaissTopkFlatFp32CpuGetWorkspaceSizeFuncType)getOpApiFuncAddr(
                "aclnnFaissTopkFlatFp32CpuGetWorkspaceSize");
auto aclnnFaissTopkFlatFp32Cpu =
        (aclnnFaissTopkFlatFp32CpuFuncType)getOpApiFuncAddr(
                "aclnnFaissTopkFlatFp32Cpu");

auto aclnnFaissDistIvfpqSubspaceGetWorkspaceSize =
        (aclnnFaissDistIvfpqSubspaceGetWorkspaceSizeFuncType)getOpApiFuncAddr(
                "aclnnFaissDistIvfpqSubspaceGetWorkspaceSize");
auto aclnnFaissDistIvfpqSubspace =
        (aclnnFaissDistIvfpqSubspaceFuncType)getOpApiFuncAddr(
                "aclnnFaissDistIvfpqSubspace");

auto aclnnFaissDistIvfpqIpGetWorkspaceSize =
        (aclnnFaissDistIvfpqIpGetWorkspaceSizeFuncType)getOpApiFuncAddr(
                "aclnnFaissDistIvfpqIpGetWorkspaceSize");
auto aclnnFaissDistIvfpqIp = (aclnnFaissDistIvfpqIpFuncType)getOpApiFuncAddr(
        "aclnnFaissDistIvfpqIp");
auto aclnnFaissDistIvfpqL2GetWorkspaceSize =
        (aclnnFaissDistIvfpqL2GetWorkspaceSizeFuncType)getOpApiFuncAddr(
                "aclnnFaissDistIvfpqL2GetWorkspaceSize");
auto aclnnFaissDistIvfpqL2 = (aclnnFaissDistIvfpqL2FuncType)getOpApiFuncAddr(
        "aclnnFaissDistIvfpqL2");

auto aclnnFaissTopkIvfpqL3CpuGetWorkspaceSize =
        (aclnnFaissTopkIvfpqL3CpuGetWorkspaceSizeFuncType)getOpApiFuncAddr(
                "aclnnFaissTopkIvfpqL3CpuGetWorkspaceSize");
auto aclnnFaissTopkIvfpqL3Cpu =
        (aclnnFaissTopkIvfpqL3CpuFuncType)getOpApiFuncAddr(
                "aclnnFaissTopkIvfpqL3Cpu");

// Construct an IVFPQ impl index; initializes PQ codebook storage and search
// params.
IVFPQ::IVFPQ(
        NpuResources* resources,
        int dim,
        idx_t nlist,
        faiss::MetricType metric,
        float metricArg,
        int numSubQuantizers,
        int bitsPerSubQuantizer,
        bool useFloat16LookupTables,
        bool useResidual,
        IndicesOptions indicesOptions,
        MemorySpace space)
        : IVFBase(resources,
                  dim,
                  nlist,
                  metric,
                  metricArg,
                  false,
                  useResidual,
                  indicesOptions,
                  space),
          numSubQuantizers_(numSubQuantizers),
          bitsPerSubQuantizer_(bitsPerSubQuantizer),
          numSubQuantizerCodes_(1 << bitsPerSubQuantizer),
          dimPerSubQuantizer_(dim / numSubQuantizers),
          useFloat16LookupTables_(useFloat16LookupTables),
          pqCentroidsDev_(
                  resources,
                  AllocInfo(
                          AllocType::QuantizerPrecomputedCodes,
                          getCurrentDevice(),
                          space,
                          resources->getDefaultStreamCurrentDevice())),
          pqCentroidsHalfDev_(
                  resources,
                  AllocInfo(
                          AllocType::QuantizerPrecomputedCodes,
                          getCurrentDevice(),
                          space,
                          resources->getDefaultStreamCurrentDevice())),
          basePQCoder_(numLists_),
          blockSize_(IVF_PQ_BLOCK_SIZE),
          pBasePQCoder_(reinterpret_cast<uint8_t*>(0xffffffffffffffff)),
          totalCodeSpan_(0),
          pBaseLabels_(reinterpret_cast<idx_t*>(0xffffffffffffffff)),
          totalLabelSpan_(0),
          blockNum_(128),
          maxTopk_(MAX_TOPK),
          l1DistOpInitialized_(false),
          l1TopkOpInitialized_(false),
          l2DistOpInitialized_(false),
          l3DistOpInitialized_(false),
          l3TopkOpInitialized_(false),
          streamAicpu_(nullptr),
          streamAicpuInitialized_(false) {
    FAISS_ASSERT(dim % numSubQuantizers == 0);
    FAISS_ASSERT(bitsPerSubQuantizer == 8);
    initSearchParams_();
}

IVFPQ::~IVFPQ() {
    if (streamAicpuInitialized_) {
        DeviceScope scope(device_);
        auto ret = aclrtDestroyStream(streamAicpu_);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT(
                    "aclrtDestroyStream failed in IVFPQ::~IVFPQ. ERROR: %d\n",
                    ret);
        }
        streamAicpu_ = nullptr;
        streamAicpuInitialized_ = false;
    }
}

// Enable or disable precomputed distance tables (stub for now).
void IVFPQ::setPrecomputedCodes(Index* /*coarseQuantizer*/, bool enable) {
    precomputedCodes_ = enable;
}

void IVFPQ::trainKMeansOnNpu(
        NpuResources* resources,
        idx_t n,
        const float* x,
        int dim,
        int nlist,
        std::vector<float>& centroidsOut,
        int niter,
        int nredo,
        int64_t seed,
        bool spherical,
        int64_t assignmentMetric,
        bool verbose) {
    kmeans::train(
            resources,
            n,
            x,
            dim,
            nlist,
            centroidsOut,
            niter,
            nredo,
            seed,
            spherical,
            assignmentMetric,
            verbose);
}

void IVFPQ::trainKMeansOnNpuDistributed(
        const std::vector<NpuResources*>& resources,
        const std::vector<int>& devices,
        idx_t n,
        const float* x,
        int dim,
        int nlist,
        std::vector<float>& centroidsOut,
        int niter,
        int nredo,
        int64_t seed,
        bool spherical,
        int64_t assignmentMetric,
        bool verbose) {
    kmeans::trainDistributed(
            resources,
            devices,
            n,
            x,
            dim,
            nlist,
            centroidsOut,
            niter,
            nredo,
            seed,
            spherical,
            assignmentMetric,
            verbose);
}

void IVFPQ::assignCentroidOnDevice(
        idx_t n,
        const float* x,
        std::vector<int64_t>& assignments) {
    FAISS_ASSERT(resources_ != nullptr);
    FAISS_ASSERT(n > 0);
    FAISS_ASSERT(x != nullptr);
    FAISS_THROW_IF_NOT_MSG(
            n <= std::numeric_limits<int>::max(),
            "add assignment size exceeds supported range");
    (void)getVectorCoreCount(getCurrentDevice());

    // The add path needs only top-1 coarse assignment. The fused operator
    // uses direct IP argmax for IP indices and L2 argmin otherwise.
    const auto op = getCoarseAssignOp();

    const int totalSize = static_cast<int>(n);
    constexpr int kMaxBatch = 8192;
    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();
    DeviceVector<float>& dataDev =
            ensureDeviceVectorCache(assignDataDev_, resources_, stream);
    DeviceVector<int32_t>& labelsDev =
            ensureDeviceVectorCache(assignLabelsDev_, resources_, stream);
    DeviceVector<uint8_t>& workspaceDev =
            ensureDeviceVectorCache(assignWorkspaceDev_, resources_, stream);
    DeviceVector<float>* centroidNormsDev = &centroidsSqrSum_;
    dataDev.resize(static_cast<size_t>(totalSize) * dim_, stream);
    labelsDev.resize(totalSize, stream);

    ACL_VERIFY(aclrtMemcpy(
            dataDev.data(),
            static_cast<size_t>(totalSize) * dim_ * sizeof(float),
            x,
            static_cast<size_t>(totalSize) * dim_ * sizeof(float),
            ACL_MEMCPY_HOST_TO_DEVICE));

    for (int processed = 0; processed < totalSize;) {
        const int batch = std::min(kMaxBatch, totalSize - processed);
        AclTensorGuard queryTensor;
        AclTensorGuard centroidsTensor;
        AclTensorGuard centroidsSqrTensor;
        AclTensorGuard labelsTensor;
        ACL_VERIFY(CreateAclTensorFromDevice(
                dataDev.data() + static_cast<size_t>(processed) * dim_,
                {batch, dim_},
                ACL_FLOAT,
                queryTensor.put()));
        ACL_VERIFY(CreateAclTensorFromDevice(
                ivfCentroids_.data(),
                {numLists_, dim_},
                ACL_FLOAT,
                centroidsTensor.put()));
        ACL_VERIFY(CreateAclTensorFromDevice(
                centroidNormsDev->data(),
                {numLists_},
                ACL_FLOAT,
                centroidsSqrTensor.put()));
        ACL_VERIFY(CreateAclTensorFromDevice(
                labelsDev.data() + processed,
                {batch},
                ACL_INT32,
                labelsTensor.put()));

        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        ACL_VERIFY(op.getWorkspaceSize(
                queryTensor.get(),
                centroidsTensor.get(),
                centroidsSqrTensor.get(),
                metric_ == faiss::METRIC_INNER_PRODUCT
                        ? faiss::METRIC_INNER_PRODUCT
                        : faiss::METRIC_L2,
                labelsTensor.get(),
                &workspaceSize,
                &executor));
        void* workspace = nullptr;
        if (workspaceSize != 0) {
            if (workspaceSize > workspaceDev.capacity()) {
                ACL_VERIFY(aclrtSynchronizeStream(stream));
            }
            ensureDeviceVectorSize(workspaceDev, workspaceSize, stream);
            workspace = workspaceDev.data();
        }
        ACL_VERIFY(op.execute(workspace, workspaceSize, executor, stream));
        processed += batch;
    }
    ACL_VERIFY(aclrtSynchronizeStream(stream));

    std::vector<int32_t> labelsHost(static_cast<size_t>(totalSize));
    ACL_VERIFY(aclrtMemcpy(
            labelsHost.data(),
            labelsHost.size() * sizeof(int32_t),
            labelsDev.data(),
            labelsHost.size() * sizeof(int32_t),
            ACL_MEMCPY_DEVICE_TO_HOST));
    assignments.resize(static_cast<size_t>(totalSize));
    for (int i = 0; i < totalSize; ++i) {
        const int32_t label = labelsHost[static_cast<size_t>(i)];
        FAISS_THROW_IF_NOT_FMT(
                label >= 0 && label < numLists_,
                "fused coarse assignment returned invalid centroid %d "
                "(nlist=%ld)",
                label,
                static_cast<long>(numLists_));
        assignments[static_cast<size_t>(i)] = label;
    }
}

bool IVFPQ::encodeResidualsOnDevice(
        idx_t n,
        const float* x,
        const idx_t* assignments,
        uint8_t* codes) {
    FAISS_ASSERT(resources_ != nullptr);
    FAISS_ASSERT(n > 0);
    FAISS_ASSERT(x != nullptr);
    FAISS_ASSERT(assignments != nullptr);
    FAISS_ASSERT(codes != nullptr);
    // The residual encoder requires each sub-quantizer dimension to be
    // aligned to 8 elements; use the CPU fallback for unsupported sizes.
    if (dimPerSubQuantizer_ % 8 != 0) {
        return false;
    }
    if (!aclnnFaissEncodeIvfpqResidualGetWorkspaceSize ||
        !aclnnFaissEncodeIvfpqResidual) {
        return false;
    }
    FAISS_THROW_IF_NOT_MSG(
            n <= std::numeric_limits<int>::max(),
            "residual PQ encoding size exceeds supported range");
    FAISS_THROW_IF_NOT_MSG(
            numLists_ <= std::numeric_limits<int32_t>::max(),
            "residual PQ encoding nlist exceeds supported range");

    constexpr int kEncodeBatch = 8192;
    const int totalSize = static_cast<int>(n);
    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();
    DeviceVector<float>& dataDev =
            ensureDeviceVectorCache(encodeDataDev_, resources_, stream);
    DeviceVector<int32_t>& assignmentsDev =
            ensureDeviceVectorCache(encodeAssignmentsDev_, resources_, stream);
    DeviceVector<int32_t>& codesDev =
            ensureDeviceVectorCache(encodeCodesDev_, resources_, stream);
    DeviceVector<uint8_t>& workspaceDev =
            ensureDeviceVectorCache(encodeWorkspaceDev_, resources_, stream);
    dataDev.resize(static_cast<size_t>(kEncodeBatch) * dim_, stream);
    assignmentsDev.resize(kEncodeBatch, stream);
    codesDev.resize(
            static_cast<size_t>(kEncodeBatch) * numSubQuantizers_, stream);

    std::vector<int32_t> assignmentsHost(kEncodeBatch);
    std::vector<int32_t> codesHost(
            static_cast<size_t>(kEncodeBatch) * numSubQuantizers_);
    for (int offset = 0; offset < totalSize;) {
        const int batch = std::min(kEncodeBatch, totalSize - offset);
        for (int i = 0; i < batch; ++i) {
            const idx_t assignment = assignments[offset + i];
            FAISS_THROW_IF_NOT_FMT(
                    assignment >= 0 && assignment < numLists_,
                    "residual PQ encoding received invalid centroid %ld "
                    "(nlist=%ld)",
                    static_cast<long>(assignment),
                    static_cast<long>(numLists_));
            assignmentsHost[static_cast<size_t>(i)] =
                    static_cast<int32_t>(assignment);
        }
        ACL_VERIFY(aclrtMemcpy(
                dataDev.data(),
                dataDev.size() * sizeof(float),
                x + static_cast<size_t>(offset) * dim_,
                static_cast<size_t>(batch) * dim_ * sizeof(float),
                ACL_MEMCPY_HOST_TO_DEVICE));
        ACL_VERIFY(aclrtMemcpy(
                assignmentsDev.data(),
                assignmentsDev.size() * sizeof(int32_t),
                assignmentsHost.data(),
                static_cast<size_t>(batch) * sizeof(int32_t),
                ACL_MEMCPY_HOST_TO_DEVICE));

        AclTensorGuard queryTensor;
        AclTensorGuard centroidsTensor;
        AclTensorGuard assignmentsTensor;
        AclTensorGuard codebookTensor;
        AclTensorGuard codesTensor;
        ACL_VERIFY(CreateAclTensorFromDevice(
                dataDev.data(), {batch, dim_}, ACL_FLOAT, queryTensor.put()));
        ACL_VERIFY(CreateAclTensorFromDevice(
                ivfCentroids_.data(),
                {numLists_, dim_},
                ACL_FLOAT,
                centroidsTensor.put()));
        ACL_VERIFY(CreateAclTensorFromDevice(
                assignmentsDev.data(),
                {batch},
                ACL_INT32,
                assignmentsTensor.put()));
        ACL_VERIFY(CreateAclTensorFromDevice(
                pqCentroidsDev_.data(),
                {numSubQuantizers_, numSubQuantizerCodes_, dimPerSubQuantizer_},
                ACL_FLOAT,
                codebookTensor.put()));
        ACL_VERIFY(CreateAclTensorFromDevice(
                codesDev.data(),
                {batch, numSubQuantizers_},
                ACL_INT32,
                codesTensor.put()));

        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        const aclError workspaceStatus =
                aclnnFaissEncodeIvfpqResidualGetWorkspaceSize(
                        queryTensor.get(),
                        centroidsTensor.get(),
                        assignmentsTensor.get(),
                        codebookTensor.get(),
                        codesTensor.get(),
                        &workspaceSize,
                        &executor);
        if (workspaceStatus != ACL_SUCCESS) {
            return false;
        }
        void* workspace = nullptr;
        if (workspaceSize != 0) {
            if (workspaceSize > workspaceDev.capacity()) {
                ACL_VERIFY(aclrtSynchronizeStream(stream));
            }
            ensureDeviceVectorSize(workspaceDev, workspaceSize, stream);
            workspace = workspaceDev.data();
        }
        ACL_VERIFY(aclnnFaissEncodeIvfpqResidual(
                workspace, workspaceSize, executor, stream));
        ACL_VERIFY(aclrtSynchronizeStream(stream));
        ACL_VERIFY(aclrtMemcpy(
                codesHost.data(),
                static_cast<size_t>(batch) * numSubQuantizers_ *
                        sizeof(int32_t),
                codesDev.data(),
                static_cast<size_t>(batch) * numSubQuantizers_ *
                        sizeof(int32_t),
                ACL_MEMCPY_DEVICE_TO_HOST));
        for (int i = 0; i < batch * numSubQuantizers_; ++i) {
            const int32_t code = codesHost[static_cast<size_t>(i)];
            FAISS_THROW_IF_NOT_FMT(
                    code >= 0 && code < numSubQuantizerCodes_,
                    "residual PQ encoder returned invalid code %d",
                    code);
            codes[static_cast<size_t>(offset) * numSubQuantizers_ + i] =
                    static_cast<uint8_t>(code);
        }
        offset += batch;
    }
    return true;
}

// Initialize the multi-level batch sizes for search fallback.
void IVFPQ::initSearchParams_() {
    searchBatchSizes_ = {64, 32, 16, 8, 4, 2, 1};
}

size_t IVFPQ::getSearchBatchCap_() const {
    if (metric_ != faiss::METRIC_L2) {
        return searchBatchSizes_.empty() ? 1 : searchBatchSizes_.front();
    }

    const size_t bytesPerQuery =
            static_cast<size_t>(blockNum_) * IVF_PQ_BLOCK_SIZE * sizeof(float);
    const size_t memoryCap =
            std::max<size_t>(1, IVF_PQ_L3_TEMP_BUDGET_BYTES / bytesPerQuery);
    for (int batchSize : searchBatchSizes_) {
        if (static_cast<size_t>(batchSize) <= memoryCap) {
            return static_cast<size_t>(batchSize);
        }
    }
    return 1;
}

// Lazily create the AICPU stream on first use.
aclrtStream IVFPQ::ensureAicpuStream_() const {
    if (!streamAicpuInitialized_) {
        DeviceScope scope(device_);
        ACL_VERIFY(aclrtCreateStream(&streamAicpu_));
        streamAicpuInitialized_ = true;
    }
    return streamAicpu_;
}

// Reset the index: clear lists, PQ centroids, and operator initialization
// flags.
void IVFPQ::reset() {
    resetListData_();
    IVFBase::reset();
    pqCentroidsDev_.clear();
    pqCentroidsHalfDev_.clear();
    l1DistOpInitialized_ = false;
    l1TopkOpInitialized_ = false;
    l2DistOpInitialized_ = false;
    l3DistOpInitialized_ = false;
    l3TopkOpInitialized_ = false;
    clearDeviceVectorCache(l3OffsetDev_);
    clearDeviceVectorCache(l3BaseSizeDev_);
    clearDeviceVectorCache(l3LabelOffsetDev_);
    clearDeviceVectorCache(l3AttrsDev_);
    clearDeviceVectorCache(l3OpFlagDev_);
    clearDeviceVectorCache(l3TopkDev_);
    clearDeviceVectorCache(l3TopkIndexDev_);
    clearDeviceVectorCache(l3TopkValueDev_);
    clearDeviceVectorCache(l3TopkIndexFinalDev_);
    clearDeviceVectorCache(l3TopkValueFinalDev_);
    clearDeviceVectorCache(l3OutDistDev_);
    clearDeviceVectorCache(l3OutLabelDev_);
    clearDeviceVectorCache(l3DistWorkspaceDev_);
    clearDeviceVectorCache(l3TopkWorkspaceDev_);
    releaseAddWorkspace();
}

void IVFPQ::releaseAddWorkspace() {
    releaseAddInputBuffers();
    clearDeviceVectorCache(assignWorkspaceDev_);
}

void IVFPQ::releaseAddInputBuffers() {
    clearDeviceVectorCache(assignDataDev_);
    clearDeviceVectorCache(assignLabelsDev_);
    clearDeviceVectorCache(encodeDataDev_);
    clearDeviceVectorCache(encodeAssignmentsDev_);
    clearDeviceVectorCache(encodeCodesDev_);
    clearDeviceVectorCache(encodeWorkspaceDev_);
}

// Pre-allocate inverted list memory for the given number of vectors.
void IVFPQ::reserveMemory(idx_t numVecs) {
    IVFBase::reserveMemory(numVecs);
}

// Return the number of bytes per encoded vector.
size_t IVFPQ::getCodeSize_() const {
    return numSubQuantizers_;
}

void IVFPQ::resetListData_() {
    basePQCoder_.clear();
    basePQCodeSlabs_.clear();
    basePQCoder_.resize(numLists_);

    pBasePQCoder_ = reinterpret_cast<uint8_t*>(0xffffffffffffffff);
    totalCodeSpan_ = 0;
    pBaseLabels_ = reinterpret_cast<idx_t*>(0xffffffffffffffff);
    totalLabelSpan_ = 0;
}

size_t IVFPQ::reclaimListDataMemory_(aclrtStream stream) {
    size_t totalReclaimed = 0;
    for (auto& listBlocks : basePQCoder_) {
        for (auto& block : listBlocks) {
            if (block) {
                totalReclaimed += block->reclaim(true, stream);
            }
        }
    }
    return totalReclaimed;
}

void* IVFPQ::getListDataPointer_(idx_t listId) const {
    return basePQCoder_[listId].empty() ? nullptr
                                        : basePQCoder_[listId][0]->data();
}

void IVFPQ::copyListCodesFrom_(
        const InvertedLists* ivf,
        idx_t listId,
        aclrtStream stream) {
    const size_t codeSize = getCodeSize_();
    FAISS_THROW_IF_NOT_FMT(
            ivf->code_size == codeSize,
            "IVFPQ list %ld: code size is %zu bytes per vector, expected %zu",
            listId,
            ivf->code_size,
            codeSize);
    auto listSize = ivf->list_size(listId);
    auto codes = ivf->get_codes(listId);

    // blockSize_ is in vectors.
    // Each block stores blockSize_ * codeSize bytes.
    int numBlocks = (listSize + blockSize_ - 1) / blockSize_;
    basePQCoder_[listId].resize(numBlocks);

    for (int b = 0; b < numBlocks; ++b) {
        size_t blockStart = b * blockSize_;
        size_t blockSize =
                (b == numBlocks - 1) ? listSize - blockStart : blockSize_;
        size_t bytesInBlock = blockSize * codeSize;

        basePQCoder_[listId][b] = std::make_unique<DeviceVector<uint8_t>>(
                resources_,
                AllocInfo(
                        AllocType::IVFLists,
                        getCurrentDevice(),
                        space_,
                        stream));
        basePQCoder_[listId][b]->reserve(bytesInBlock, stream);
        basePQCoder_[listId][b]->resize(bytesInBlock, stream);

        ACL_VERIFY(aclrtMemcpyChunked(
                basePQCoder_[listId][b]->data(),
                bytesInBlock,
                codes + blockStart * codeSize,
                bytesInBlock,
                ACL_MEMCPY_HOST_TO_DEVICE));
    }
}

size_t IVFPQ::copyListDataTo_(
        idx_t listId,
        uint8_t* dest,
        size_t bytes,
        aclrtStream stream) const {
    (void)stream;
    const auto& blocks = basePQCoder_[listId];
    size_t numBlocks = blocks.size();
    if (numBlocks == 0) {
        return 0;
    }

    const size_t codeSizePerVector = getCodeSize_();
    const size_t totalVecsInList = listVecNum_[listId];

    size_t destOffset = 0;
    size_t processedVecs = 0;
    for (size_t blockIdx = 0; blockIdx < numBlocks; blockIdx++) {
        const auto& block = blocks[blockIdx];
        if (!block || block->size() == 0) {
            continue;
        }

        // Blocks are allocated with aligned capacity; copy only the bytes
        // of the vectors actually stored in this list.
        const size_t vecsInBlock = (blockIdx == numBlocks - 1)
                ? totalVecsInList - processedVecs
                : std::min(
                          static_cast<size_t>(blockSize_),
                          totalVecsInList - processedVecs);
        const size_t bytesInBlock = vecsInBlock * codeSizePerVector;
        FAISS_ASSERT(destOffset + bytesInBlock <= bytes);
        ACL_VERIFY(aclrtMemcpyChunked(
                dest + destOffset,
                bytesInBlock,
                block->data(),
                bytesInBlock,
                ACL_MEMCPY_DEVICE_TO_HOST));

        destOffset += bytesInBlock;
        processedVecs += vecsInBlock;
    }
    return destOffset;
}

void IVFPQ::refreshBaseSpans_() {
    uintptr_t minCodeAddr = std::numeric_limits<uintptr_t>::max();
    uintptr_t maxCodeEndAddr = 0;
    for (const auto& listBlocks : basePQCoder_) {
        for (const auto& block : listBlocks) {
            if (!block || block->size() == 0) {
                continue;
            }
            const uintptr_t start = reinterpret_cast<uintptr_t>(block->data());
            const uintptr_t end = start + block->size();
            minCodeAddr = std::min(minCodeAddr, start);
            maxCodeEndAddr = std::max(maxCodeEndAddr, end);
        }
    }
    if (maxCodeEndAddr == 0) {
        pBasePQCoder_ = reinterpret_cast<uint8_t*>(
                std::numeric_limits<uintptr_t>::max());
        totalCodeSpan_ = 0;
    } else {
        pBasePQCoder_ = reinterpret_cast<uint8_t*>(minCodeAddr);
        totalCodeSpan_ = static_cast<size_t>(maxCodeEndAddr - minCodeAddr);
    }

    uintptr_t minLabelAddr = std::numeric_limits<uintptr_t>::max();
    uintptr_t maxLabelEndAddr = 0;
    for (idx_t listId = 0; listId < numLists_; ++listId) {
        const size_t listSize = listVecNum_[listId];
        idx_t* labels = getDeviceListIndicesData_(listId);
        if (listSize == 0 || labels == nullptr) {
            continue;
        }
        const uintptr_t start = reinterpret_cast<uintptr_t>(labels);
        const uintptr_t end = start + listSize * sizeof(idx_t);
        minLabelAddr = std::min(minLabelAddr, start);
        maxLabelEndAddr = std::max(maxLabelEndAddr, end);
    }
    if (maxLabelEndAddr == 0) {
        pBaseLabels_ =
                reinterpret_cast<idx_t*>(std::numeric_limits<uintptr_t>::max());
        totalLabelSpan_ = 0;
    } else {
        pBaseLabels_ = reinterpret_cast<idx_t*>(minLabelAddr);
        totalLabelSpan_ = static_cast<size_t>(
                (maxLabelEndAddr - minLabelAddr) / sizeof(idx_t));
    }
}

// Return the total number of vectors across all lists.
idx_t IVFPQ::getSize() const {
    return std::accumulate(listVecNum_.begin(), listVecNum_.end(), (idx_t)0);
}

// Copy PQ centroids from host to device; also store float16 copy if enabled.
void IVFPQ::setPQCentroids(const float* data) {
    size_t numElements =
            numSubQuantizers_ * numSubQuantizerCodes_ * dimPerSubQuantizer_;

    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();
    pqCentroidsDev_.resize(numElements, stream);

    ACL_VERIFY(aclrtMemcpy(
            pqCentroidsDev_.data(),
            numElements * sizeof(float),
            data,
            numElements * sizeof(float),
            ACL_MEMCPY_HOST_TO_DEVICE));

    if (useFloat16LookupTables_) {
        size_t numHalfElements =
                numSubQuantizers_ * numSubQuantizerCodes_ * dimPerSubQuantizer_;
        pqCentroidsHalfDev_.resize(numHalfElements, stream);

        std::vector<Half> tmpHost(numHalfElements);
        floatToHalfArray(tmpHost.data(), data, numElements);

        ACL_VERIFY(aclrtMemcpy(
                pqCentroidsHalfDev_.data(),
                numHalfElements * sizeof(Half),
                tmpHost.data(),
                numHalfElements * sizeof(Half),
                ACL_MEMCPY_HOST_TO_DEVICE));
    }
}

// Return a 3D tensor view of the PQ centroids [M, ksub, dsub].
DeviceTensor<float, 3, true> IVFPQ::getPQCentroids() const {
    return DeviceTensor<float, 3, true>(
            const_cast<float*>(pqCentroidsDev_.data()),
            {numSubQuantizers_, numSubQuantizerCodes_, dimPerSubQuantizer_});
}

// Train the PQ codebook from residual vectors using CPU Clustering per
// sub-quantizer.
void IVFPQ::trainPQ(idx_t n, const float* residuals) {
    FAISS_ASSERT(n > 0);
    FAISS_ASSERT(
            n >= static_cast<idx_t>(numSubQuantizers_ * numSubQuantizerCodes_));

    std::vector<float> pqCentroids(
            numSubQuantizers_ * numSubQuantizerCodes_ * dimPerSubQuantizer_);

    for (int m = 0; m < numSubQuantizers_; m++) {
        std::vector<float> subspaceData(n * dimPerSubQuantizer_);
        for (idx_t i = 0; i < n; i++) {
            const float* subVec =
                    residuals + i * dim_ + m * dimPerSubQuantizer_;
            memcpy(subspaceData.data() + i * dimPerSubQuantizer_,
                   subVec,
                   dimPerSubQuantizer_ * sizeof(float));
        }

        faiss::ClusteringParameters cp;
        cp.niter = 25;
        cp.spherical = (metric_ == faiss::METRIC_INNER_PRODUCT);
        cp.nredo = 1;
        cp.verbose = false;

        faiss::IndexFlatL2 subIndex(dimPerSubQuantizer_);
        faiss::Clustering clus(dimPerSubQuantizer_, numSubQuantizerCodes_, cp);
        clus.train(n, subspaceData.data(), subIndex);

        for (int k = 0; k < numSubQuantizerCodes_; k++) {
            float* centroid = pqCentroids.data() +
                    (m * numSubQuantizerCodes_ + k) * dimPerSubQuantizer_;
            subIndex.reconstruct(k, centroid);
        }
    }

    setPQCentroids(pqCentroids.data());
}

// Encode residual vectors to PQ codes on CPU (nearest centroid per
// sub-quantizer).
void IVFPQ::encodeVectors_(idx_t n, const float* x, uint8_t* codes) const {
    size_t pqCentroidsSize = numSubQuantizers_ * numSubQuantizerCodes_ *
            dimPerSubQuantizer_ * sizeof(float);
    std::vector<float> pqCentroidsHost(
            numSubQuantizers_ * numSubQuantizerCodes_ * dimPerSubQuantizer_);
    ACL_VERIFY(aclrtMemcpy(
            pqCentroidsHost.data(),
            pqCentroidsSize,
            pqCentroidsDev_.data(),
            pqCentroidsSize,
            ACL_MEMCPY_DEVICE_TO_HOST));

    for (idx_t i = 0; i < n; i++) {
        const float* vec = x + i * dim_;
        for (int m = 0; m < numSubQuantizers_; m++) {
            const float* subVec = vec + m * dimPerSubQuantizer_;

            float minDist = FLT_MAX;
            uint8_t bestCode = 0;

            for (int k = 0; k < numSubQuantizerCodes_; k++) {
                const float* centroid = pqCentroidsHost.data() +
                        (m * numSubQuantizerCodes_ + k) * dimPerSubQuantizer_;
                float dist = 0.0f;
                for (int d = 0; d < dimPerSubQuantizer_; d++) {
                    float diff = subVec[d] - centroid[d];
                    dist += diff * diff;
                }

                if (dist < minDist) {
                    minDist = dist;
                    bestCode = static_cast<uint8_t>(k);
                }
            }

            codes[i * numSubQuantizers_ + m] = bestCode;
        }
    }
}

// Add vectors to the index: compute residuals, encode PQ codes, store into
// lists.
void IVFPQ::addVectors(
        idx_t n,
        const float* x,
        const idx_t* ivfAssign,
        const idx_t* ids) {
    FAISS_ASSERT(n > 0);
    FAISS_ASSERT(x != nullptr);
    FAISS_ASSERT(ivfAssign != nullptr);
    FAISS_ASSERT(ids != nullptr);
    FAISS_THROW_IF_NOT_MSG(
            !useResidual_,
            "IVFPQ::addVectors does not encode residuals; use "
            "NpuIndexIVFPQ::add instead");

    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();

    // Encode raw vectors to PQ codes directly (not residuals).
    std::vector<uint8_t> codes(n * numSubQuantizers_);
    encodeVectors_(n, x, codes.data());

    // Group codes and ids by list.
    std::vector<std::vector<uint8_t>> codesByList(numLists_);
    std::vector<std::vector<idx_t>> idsByList(numLists_);
    std::vector<idx_t> listIds;

    for (idx_t i = 0; i < n; i++) {
        idx_t listId = ivfAssign[i];
        FAISS_ASSERT(listId >= 0 && listId < numLists_);
        if (idsByList[listId].empty()) {
            listIds.push_back(listId);
        }
        codesByList[listId].insert(
                codesByList[listId].end(),
                codes.data() + i * numSubQuantizers_,
                codes.data() + (i + 1) * numSubQuantizers_);
        idsByList[listId].push_back(ids[i]);
    }

    // Append codes to per-list block storage.
    for (idx_t i = 0; i < numLists_; ++i) {
        if (codesByList[i].empty()) {
            continue;
        }
        addPQCodes_(
                i,
                codesByList[i].size() / numSubQuantizers_,
                codesByList[i].data(),
                idsByList[i].data());
    }

    finalizeAdd(listIds);
    ACL_VERIFY(aclrtSynchronizeStream(stream));
}

// Add PQ codes + indices to an inverted list with block-based storage.
void IVFPQ::addPQCodes(
        idx_t listId,
        size_t numVecs,
        const uint8_t* pqCodes,
        const idx_t* indices) {
    addPQCodes_(listId, numVecs, pqCodes, indices);
}

void IVFPQ::addPQCodesBulk(
        const std::vector<idx_t>& listIds,
        const faiss::InvertedLists* invlists) {
    FAISS_THROW_IF_NOT(invlists != nullptr);
    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();

    size_t totalIds = 0;
    size_t totalCodeBytes = 0;
    const size_t bytesPerVector = numSubQuantizers_;
    const size_t vectorsPerBlock = static_cast<size_t>(blockSize_);
    const size_t bytesPerBlock = vectorsPerBlock * bytesPerVector;

    for (idx_t listId : listIds) {
        FAISS_ASSERT(listId >= 0 && listId < numLists_);
        const size_t listSize = invlists->list_size(listId);
        totalIds += listSize;
        if (listSize == 0) {
            continue;
        }

        const size_t numBlocks =
                (listSize + vectorsPerBlock - 1) / vectorsPerBlock;
        for (size_t block = 0; block < numBlocks; ++block) {
            const size_t blockStart = block * vectorsPerBlock;
            const size_t vecsInBlock =
                    std::min(vectorsPerBlock, listSize - blockStart);
            const size_t capacity = (block + 1 == numBlocks)
                    ? getPQVecCapacity_(vecsInBlock, 0, numSubQuantizers_)
                    : bytesPerBlock;
            totalCodeBytes += capacity;
        }
    }

    std::unique_ptr<DeviceVector<uint8_t>> codeSlab;
    if (totalCodeBytes > 0) {
        codeSlab = std::make_unique<DeviceVector<uint8_t>>(
                resources_,
                AllocInfo(
                        AllocType::IVFLists,
                        getCurrentDevice(),
                        space_,
                        stream));
        codeSlab->reserveUninitialized(totalCodeBytes, stream);
        codeSlab->resize(totalCodeBytes, stream);
    }

    std::unique_ptr<DeviceVector<idx_t>> labelSlab;
    if (totalIds > 0) {
        labelSlab = std::make_unique<DeviceVector<idx_t>>(
                resources_,
                AllocInfo(
                        AllocType::IVFLists,
                        getCurrentDevice(),
                        space_,
                        stream));
        labelSlab->reserveUninitialized(totalIds, stream);
        labelSlab->resize(totalIds, stream);
    }

    size_t codeOffset = 0;
    if (codeSlab) {
        PagedHostToDeviceWriter codeWriter(codeSlab->data(), totalCodeBytes);
        for (idx_t listId : listIds) {
            const size_t listSize = invlists->list_size(listId);
            if (listSize == 0) {
                continue;
            }

            InvertedLists::ScopedCodes codes(invlists, listId);
            const uint8_t* listCodes = codes.get();
            const size_t numBlocks =
                    (listSize + vectorsPerBlock - 1) / vectorsPerBlock;
            basePQCoder_[listId].resize(numBlocks);

            for (size_t block = 0; block < numBlocks; ++block) {
                const size_t blockStart = block * vectorsPerBlock;
                const size_t vecsInBlock =
                        std::min(vectorsPerBlock, listSize - blockStart);
                const size_t payloadBytes = vecsInBlock * bytesPerVector;
                const size_t capacity = (block + 1 == numBlocks)
                        ? getPQVecCapacity_(vecsInBlock, 0, numSubQuantizers_)
                        : bytesPerBlock;
                FAISS_THROW_IF_NOT(capacity >= payloadBytes);

                basePQCoder_[listId][block] =
                        std::make_unique<DeviceVector<uint8_t>>(
                                resources_,
                                AllocInfo(
                                        AllocType::IVFLists,
                                        getCurrentDevice(),
                                        space_,
                                        stream),
                                codeSlab->data() + codeOffset,
                                capacity);
                codeOffset += capacity;

                codeWriter.append(
                        listCodes + blockStart * bytesPerVector, payloadBytes);
                codeWriter.appendZeros(capacity - payloadBytes);
            }
            listVecNum_[listId] = listSize;
        }
        codeWriter.finish();
        FAISS_ASSERT(codeOffset == totalCodeBytes);
    }

    size_t labelOffset = 0;
    if (labelSlab) {
        PagedHostToDeviceWriter labelWriter(
                reinterpret_cast<uint8_t*>(labelSlab->data()),
                totalIds * sizeof(idx_t));
        for (idx_t listId : listIds) {
            const size_t listSize = invlists->list_size(listId);
            if (listSize == 0) {
                continue;
            }

            InvertedLists::ScopedIds ids(invlists, listId);
            deviceListIndexPointersHost_[listId] =
                    labelSlab->data() + labelOffset;
            labelWriter.append(ids.get(), listSize * sizeof(idx_t));
            labelOffset += listSize;
        }
        labelWriter.finish();
        FAISS_ASSERT(labelOffset == totalIds);
    }

    if (labelSlab) {
        deviceListIndexSlabs_.push_back(std::move(labelSlab));
    }
    if (codeSlab) {
        basePQCodeSlabs_.push_back(std::move(codeSlab));
    }
}

void IVFPQ::finalizeAdd(const std::vector<idx_t>& listIds) {
    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();
    refreshBaseSpans_();
    for (idx_t listId : listIds) {
        FAISS_ASSERT(listId >= 0 && listId < numLists_);
        maxListLength_ = std::max(
                maxListLength_, static_cast<idx_t>(listVecNum_[listId]));
    }
    updateDeviceListInfo_(listIds, stream);
}

// Append PQ codes + indices to an inverted list with block-based storage.
void IVFPQ::addPQCodes_(
        idx_t listId,
        size_t numVecs,
        const uint8_t* pqCodes,
        const idx_t* indices) {
    FAISS_ASSERT(listId >= 0 && listId < numLists_);
    if (numVecs == 0) {
        return;
    }

    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();
    const size_t bytesPerVector = numSubQuantizers_;
    const size_t oldListSize = listVecNum_[listId];

    resizeBasePQ_(listId, numVecs);

    size_t vecNumInList = oldListSize;
    const size_t vectorsPerBlock = static_cast<size_t>(blockSize_);
    size_t curBlockIdx = vecNumInList / vectorsPerBlock;
    size_t curVecIdx = vecNumInList % vectorsPerBlock;

    size_t totalBytes = numVecs * bytesPerVector;
    const uint8_t* srcPtr = pqCodes;

    while (totalBytes > 0) {
        size_t remainingInBlock = (curBlockIdx < basePQCoder_[listId].size())
                ? basePQCoder_[listId][curBlockIdx]->size()
                : 0;
        size_t offsetInBlock = curVecIdx * bytesPerVector;
        FAISS_THROW_IF_NOT_FMT(
                remainingInBlock > offsetInBlock,
                "IVFPQ list %ld block %zu has invalid capacity: "
                "capacity=%zu, offset=%zu",
                static_cast<long>(listId),
                curBlockIdx,
                remainingInBlock,
                offsetInBlock);
        size_t copySize =
                std::min(remainingInBlock - offsetInBlock, totalBytes);

        if (copySize > 0 && basePQCoder_[listId][curBlockIdx]) {
            ACL_VERIFY(aclrtMemcpyChunked(
                    basePQCoder_[listId][curBlockIdx]->data() + offsetInBlock,
                    copySize,
                    srcPtr,
                    copySize,
                    ACL_MEMCPY_HOST_TO_DEVICE));
            srcPtr += copySize;
            totalBytes -= copySize;
            curVecIdx += copySize / bytesPerVector;
        }

        if (curVecIdx >= vectorsPerBlock) {
            curBlockIdx++;
            curVecIdx = 0;
        }
    }

    auto& listIndices = getOrCreateDeviceListIndices_(listId, stream);
    idx_t* oldIds = getDeviceListIndicesData_(listId);
    const bool oldIdsInSlab = oldIds != nullptr && oldIds != listIndices.data();
    const size_t newIndexSize = oldListSize + numVecs;
    if (newIndexSize > listIndices.capacity()) {
        listIndices.reserve(newIndexSize, stream);
    }
    listIndices.resize(newIndexSize, stream);
    if (oldIdsInSlab && oldListSize > 0) {
        ACL_VERIFY(aclrtMemcpyChunked(
                listIndices.data(),
                oldListSize * sizeof(idx_t),
                oldIds,
                oldListSize * sizeof(idx_t),
                ACL_MEMCPY_DEVICE_TO_DEVICE));
    }
    ACL_VERIFY(aclrtMemcpyChunked(
            listIndices.data() + oldListSize,
            numVecs * sizeof(idx_t),
            indices,
            numVecs * sizeof(idx_t),
            ACL_MEMCPY_HOST_TO_DEVICE));
    deviceListIndexPointersHost_[listId] = listIndices.data();
    listVecNum_[listId] = newIndexSize;
}

// Compute the capacity needed for a PQ block given the vector count.
size_t IVFPQ::getPQVecCapacity_(size_t vecNum, size_t size, int M) const {
    size_t minCapacity = std::min(
            IVF_PQ_MIN_CAPACITY_DEFAULT,
            IVF_PQ_TOTAL_MIN_BUDGET / static_cast<size_t>(numLists_));
    minCapacity = std::max(minCapacity, IVF_PQ_MIN_CAPACITY_FLOOR);

    const int vecAlign = M / static_cast<int>(IVF_PQ_VEC_BATCH);
    const size_t divisor = vecNum / IVF_PQ_VEC_BATCH;
    const size_t remainder = vecNum % IVF_PQ_VEC_BATCH;

    // PQ code tiles: each tile is IVF_PQ_VEC_BATCH vectors × M sub-quantizers,
    // laid out as (IVF_PQ_VEC_BATCH × IVF_PQ_VEC_BATCH) inner blocks.
    const size_t tileSize =
            static_cast<size_t>(vecAlign) * IVF_PQ_VEC_BATCH * IVF_PQ_VEC_BATCH;
    const size_t remainderSize = remainder * IVF_PQ_VEC_BATCH;
    size_t needSize = divisor * tileSize + remainderSize + tileSize;
    needSize = std::max(needSize, vecNum * static_cast<size_t>(M));

    const size_t align = (static_cast<size_t>(numLists_) >= IVF_PQ_LARGE_NLIST)
            ? IVF_PQ_ALIGN_SMALL
            : IVF_PQ_ALIGN_LARGE;
    if (needSize < minCapacity) {
        return minCapacity;
    }
    if (needSize <= size) {
        return size;
    }

    size_t retMemory =
            ((needSize + IVF_PQ_PADDING_PER_M * static_cast<size_t>(M) + align -
              1) /
             align) *
            align;
    const size_t dim1 =
            (static_cast<size_t>(blockSize_) + IVF_PQ_VEC_BATCH - 1) /
            IVF_PQ_VEC_BATCH;
    const size_t dim2PQ =
            (static_cast<size_t>(M) + IVF_PQ_VEC_BATCH - 1) / IVF_PQ_VEC_BATCH;
    const size_t devPQVecCapacity =
            dim1 * dim2PQ * IVF_PQ_VEC_BATCH * IVF_PQ_VEC_BATCH;
    return std::min(
            retMemory - IVF_PQ_PADDING_PER_M * static_cast<size_t>(M),
            devPQVecCapacity);
}

// Resize the PQ block storage for a list to accommodate new vectors.
void IVFPQ::resizeBasePQ_(idx_t listId, size_t numVecs) {
    const size_t bytesPerVector = numSubQuantizers_;
    const size_t vectorsPerBlock = static_cast<size_t>(blockSize_);
    const size_t bytesPerBlock = vectorsPerBlock * bytesPerVector;

    size_t newVecSize = (listVecNum_[listId] + numVecs + vectorsPerBlock - 1) /
            vectorsPerBlock;
    size_t vecSize =
            (listVecNum_[listId] + vectorsPerBlock - 1) / vectorsPerBlock;
    int addVecNum = static_cast<int>(newVecSize - vecSize);

    if (vecSize > 0) {
        size_t vecId = vecSize - 1;
        auto& block = basePQCoder_[listId][vecId];
        if (addVecNum > 0) {
            aclrtStream stream = resources_->getDefaultStreamCurrentDevice();
            if (bytesPerBlock > block->capacity()) {
                block->reserve(bytesPerBlock, stream);
            }
            block->resize(bytesPerBlock, stream);
        } else {
            size_t vecNumInLastBlock =
                    listVecNum_[listId] - vecId * vectorsPerBlock + numVecs;
            auto oldCapacity = block->size();
            auto capacity = getPQVecCapacity_(
                    vecNumInLastBlock, oldCapacity, numSubQuantizers_);
            aclrtStream stream = resources_->getDefaultStreamCurrentDevice();
            if (capacity > block->capacity()) {
                block->reserve(capacity, stream);
            }
            block->resize(capacity, stream);
        }
    }

    for (int i = 0; i < addVecNum; ++i) {
        basePQCoder_[listId].emplace_back(
                std::make_unique<DeviceVector<uint8_t>>(
                        resources_,
                        AllocInfo(
                                AllocType::IVFLists,
                                getCurrentDevice(),
                                space_,
                                resources_->getDefaultStreamCurrentDevice())));
        size_t newVecId = vecSize + i;
        size_t tailVecId = newVecSize <= 1 ? 0 : newVecSize - 1;

        if (newVecId == tailVecId) {
            size_t vecNumInLastBlock =
                    listVecNum_[listId] - newVecId * vectorsPerBlock + numVecs;
            auto capacity =
                    getPQVecCapacity_(vecNumInLastBlock, 0, numSubQuantizers_);
            aclrtStream stream = resources_->getDefaultStreamCurrentDevice();
            basePQCoder_[listId][newVecId]->reserve(capacity, stream);
            basePQCoder_[listId][newVecId]->resize(capacity, stream);
        } else {
            aclrtStream stream = resources_->getDefaultStreamCurrentDevice();
            basePQCoder_[listId][newVecId]->reserve(bytesPerBlock, stream);
            basePQCoder_[listId][newVecId]->resize(bytesPerBlock, stream);
        }
    }
}

// Three-stage search entry: L1 (coarse), L2 (subspace), L3 (PQ scan + topk).
// Splits queries into batches by searchBatchSizes_ for optimal NPU utilization.
void IVFPQ::search(
        idx_t n,
        const Half* queriesDev,
        int nprobe,
        int k,
        float* outDistances,
        idx_t* outIndices) const {
    FAISS_ASSERT(n > 0);
    FAISS_ASSERT(queriesDev != nullptr);
    FAISS_THROW_IF_NOT_FMT(
            k > 0 && k <= MAX_TOPK,
            "NPU IVFPQ only supports top-k in [1, %d] (requested %d)",
            MAX_TOPK,
            k);

    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();

    // Pre-allocate device buffers at the max batch size (reused across
    // batches).
    size_t maxBatch = getSearchBatchCap_();
    size_t coarseDistSizeBatch = maxBatch * nprobe * sizeof(float);
    size_t coarseIndexSizeBatch = maxBatch * nprobe * sizeof(idx_t);
    size_t subspaceDistSizeBatch = maxBatch * numSubQuantizers_ *
            numSubQuantizerCodes_ * sizeof(float);

    DeviceVector<float> coarseDistancesDev(
            resources_,
            AllocInfo(
                    AllocType::TemporaryMemoryBuffer,
                    getCurrentDevice(),
                    MemorySpace::Device,
                    stream));
    coarseDistancesDev.resize(coarseDistSizeBatch / sizeof(float), stream);
    DeviceVector<idx_t> coarseIndicesDev(
            resources_,
            AllocInfo(
                    AllocType::TemporaryMemoryBuffer,
                    getCurrentDevice(),
                    MemorySpace::Device,
                    stream));
    coarseIndicesDev.resize(coarseIndexSizeBatch / sizeof(idx_t), stream);
    DeviceVector<float> subspaceDistsDev(
            resources_,
            AllocInfo(
                    AllocType::TemporaryMemoryBuffer,
                    getCurrentDevice(),
                    MemorySpace::Device,
                    stream));
    subspaceDistsDev.resize(subspaceDistSizeBatch / sizeof(float), stream);

    // Bound each batch by the largest L3 workspace that fits the memory cap.
    int64_t searched = 0;
    const int64_t batchSize = static_cast<int64_t>(maxBatch);
    while (searched < static_cast<int64_t>(n)) {
        const int64_t curBatch =
                std::min(batchSize, static_cast<int64_t>(n) - searched);

        const Half* batchQueries = queriesDev + searched * dim_;
        float* batchOutDist = outDistances + searched * k;
        idx_t* batchOutIdx = outIndices + searched * k;

        // Stage L1+L2: coarse quantization + nprobe selection + subspace
        // distance computation (combined, matching Dir2 searchImplL1).
        searchStageL1_(
                curBatch,
                batchQueries,
                nprobe,
                coarseDistancesDev.data(),
                coarseIndicesDev.data(),
                subspaceDistsDev.data());

        // Stage L3: PQ code scanning + distance accumulation + topk.
        // Uses device-side buffers for operator integration.
        searchStageL3_(
                curBatch,
                batchQueries,
                metric_ != faiss::METRIC_INNER_PRODUCT,
                coarseDistancesDev.data(),
                coarseIndicesDev.data(),
                subspaceDistsDev.data(),
                nprobe,
                k,
                batchOutDist,
                batchOutIdx);

        searched += curBatch;
    }

    ACL_VERIFY(aclrtSynchronizeStream(stream));
}

// Search with pre-assigned coarse quantization results (skip L1).
void IVFPQ::searchPreassigned(
        idx_t n,
        const Half* queriesDev,
        const float* ivfDistancesDev,
        const idx_t* ivfAssignmentsDev,
        int nprobe,
        int k,
        bool coarseDistancesAreL2,
        float* outDistances,
        idx_t* outIndices) const {
    FAISS_ASSERT(n > 0);
    FAISS_ASSERT(queriesDev != nullptr);
    FAISS_THROW_IF_NOT_FMT(
            k > 0 && k <= MAX_TOPK,
            "NPU IVFPQ only supports top-k in [1, %d] (requested %d)",
            MAX_TOPK,
            k);

    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();

    const size_t l3BatchCap = getSearchBatchCap_();
    idx_t searched = 0;
    while (searched < n) {
        idx_t curBatch =
                std::min<idx_t>(static_cast<idx_t>(l3BatchCap), n - searched);

        size_t subspaceDistSize = curBatch * numSubQuantizers_ *
                numSubQuantizerCodes_ * sizeof(float);
        DeviceVector<float> subspaceDistsDev(
                resources_,
                AllocInfo(
                        AllocType::TemporaryMemoryBuffer,
                        getCurrentDevice(),
                        MemorySpace::Device,
                        stream));
        subspaceDistsDev.resize(subspaceDistSize / sizeof(float), stream);
        searchStageL2_(
                curBatch,
                queriesDev + searched * dim_,
                subspaceDistsDev.data());

        ACL_VERIFY(aclrtSynchronizeStream(stream));

        searchStageL3_(
                curBatch,
                queriesDev + searched * dim_,
                coarseDistancesAreL2,
                ivfDistancesDev + searched * nprobe,
                ivfAssignmentsDev + searched * nprobe,
                subspaceDistsDev.data(),
                nprobe,
                k,
                outDistances + searched * k,
                outIndices + searched * k);
        searched += curBatch;
    }
}

// L1: coarse quantization distance + nprobe selection.
// Input: queries [n, dim] (fp16), centroids [nlist, dim] (fp32).
// Output: coarseDistances [n, nprobe], coarseIndices [n, nprobe].
// CPU fallback: computes L2 distances on CPU, sorts, selects top-nprobe.
void IVFPQ::searchStageL1_(
        idx_t n,
        const Half* queriesDev,
        int nprobe,
        float* coarseDistancesDev,
        idx_t* coarseIndicesDev,
        float* subspaceDistsDev) const {
    FAISS_ASSERT(n > 0);
    FAISS_ASSERT(queriesDev != nullptr);
    FAISS_ASSERT(nprobe > 0);
    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();
    aclrtStream streamAicpu = ensureAicpuStream_();

    if (!l1DistOpInitialized_) {
        resetL1DistOp_((int)n);
        l1DistOpInitialized_ = true;
    }

    if (!l1TopkOpInitialized_) {
        resetL1TopkOp_((int)n);
        l1TopkOpInitialized_ = true;
    }

    const bool residualL2 = metric_ == faiss::METRIC_L2 && useResidual_;
    if (!residualL2 && !l2DistOpInitialized_) {
        resetL2DistOp_((int)n);
        l2DistOpInitialized_ = true;
    }

    // ---- Step 1: Cast Half queries to FP32 (operator requires FP32) ----
    DeviceTensor<float, 1, true> queriesFp32Dev(
            resources_, {(idx_t)(n * dim_)}, true, stream);
    {
        DataCastParams params;
        params.srcPtr = const_cast<Half*>(queriesDev);
        params.srcType = ACL_FLOAT16;
        params.isSrcHost = false;
        params.dstPtr = queriesFp32Dev.data();
        params.dstType = ACL_FLOAT;
        params.isDstHost = false;
        params.length = (size_t)(n * dim_);
        ACL_VERIFY(DataCast::cast(stream, params));
    }

    // ---- Step 2: Allocate device buffers for L1 distance outputs ----
    const CoarseBlockLayout blockLayout =
            getCoarseBlockLayout(static_cast<int>(numLists_));
    const int vectorCoreNum = getVectorCoreCount(getCurrentDevice());
    DeviceTensor<float, 1, true> l1DistsDev(
            resources_, {(idx_t)(n * numLists_)}, true, stream);
    DeviceTensor<float, 1, true> l1VmdistsDev(
            resources_,
            {(idx_t)(n * blockLayout.totalMinDistSize)},
            true,
            stream);
    DeviceTensor<uint16_t, 1, true> l1OpFlagDev(
            resources_,
            {(idx_t)(blockLayout.blockNum * vectorCoreNum * IVF_PQ_FLAG_SIZE)},
            true,
            stream);
    const size_t l1FlagBytes = static_cast<size_t>(blockLayout.blockNum) *
            vectorCoreNum * IVF_PQ_FLAG_SIZE * sizeof(uint16_t);
    ACL_VERIFY(aclrtMemset(l1OpFlagDev.data(), l1FlagBytes, 0, l1FlagBytes));

    // ---- Step 3: Prepare topk inputs (sizes, attrs on host → device) ----
    // attrs: [9] = {asc, k, burstLen, blockNum, pageId, pageNum, pageSize,
    //               quickTopk, blockSize}
    int64_t topkAttrSize = TOPK_FLAT_ATTR_IDX_COUNT;
    std::vector<int64_t> attrsHost(topkAttrSize);
    attrsHost[0] = (metric_ == faiss::METRIC_INNER_PRODUCT) ? 0 : 1;
    attrsHost[1] = nprobe;           // k = nprobe
    attrsHost[2] = IVF_PQ_BURST_LEN; // burstLen
    attrsHost[3] =
            blockLayout.blockNum; // blockNum (all centroids in one block)
    attrsHost[4] = 0;             // pageId
    attrsHost[5] = 1;             // pageNum
    attrsHost[6] = 0;             // pageSize (matching Dir2: 0)
    attrsHost[7] = 1;             // quickTopk (matching Dir2: 1)
    attrsHost[8] = blockLayout.blockSize; // blockSize

    DeviceTensor<int64_t, 1, true> attrsDev(
            resources_, {(idx_t)topkAttrSize}, true, stream);
    ACL_VERIFY(aclrtMemcpy(
            attrsDev.data(),
            topkAttrSize * sizeof(int64_t),
            attrsHost.data(),
            topkAttrSize * sizeof(int64_t),
            ACL_MEMCPY_HOST_TO_DEVICE));

    // sizes: per-core sizes buffer; sizes[0][0] = numLists (Dir2 convention)
    int64_t opSizeLen = static_cast<int64_t>(blockLayout.blockNum) *
            vectorCoreNum * IVF_PQ_SIZE_ALIGN;
    std::vector<uint32_t> sizesHost(opSizeLen, 0);
    for (int block = 0; block < blockLayout.blockNum; ++block) {
        sizesHost[block * vectorCoreNum * IVF_PQ_SIZE_ALIGN] =
                static_cast<uint32_t>(blockLayout.blockSize);
    }
    DeviceTensor<uint32_t, 1, true> sizesDev(
            resources_, {(idx_t)opSizeLen}, true, stream);
    ACL_VERIFY(aclrtMemcpy(
            sizesDev.data(),
            opSizeLen * sizeof(uint32_t),
            sizesHost.data(),
            opSizeLen * sizeof(uint32_t),
            ACL_MEMCPY_HOST_TO_DEVICE));

    // ---- Step 4/5: Launch L1 distance + topk ----
    DeviceTensor<float, 1, true> l1TopNprobeDistsDev(
            resources_, {(idx_t)(n * nprobe)}, true, stream);
    DeviceTensor<idx_t, 1, true> l1TopNprobeIndicesDev(
            resources_, {(idx_t)(n * nprobe)}, true, stream);

    const int64_t l1MetricType =
            (metric_ == faiss::METRIC_INNER_PRODUCT) ? 0 : 1;
    float* centroidNormsSrc = const_cast<float*>(centroidsSqrSum_.data());
    if (metric_ == faiss::METRIC_INNER_PRODUCT) {
        DeviceVector<float>& zeroNorms = ensureDeviceVectorCache(
                assignZeroCentroidNormsDev_, resources_, stream);
        const bool resized = zeroNorms.size() != static_cast<size_t>(numLists_);
        zeroNorms.resize(static_cast<size_t>(numLists_), stream);
        if (resized) {
            zeroNorms.setAll(0.0f, stream);
        }
        centroidNormsSrc = zeroNorms.data();
    }

    if (blockLayout.blockNum > 1) {
        // Step 5a: Dist first on AICORE stream.
        runL1DistOp_(
                (int)n,
                const_cast<float*>(queriesFp32Dev.data()),
                const_cast<float*>(ivfCentroids_.data()),
                centroidNormsSrc,
                l1MetricType,
                l1DistsDev.data(),
                l1VmdistsDev.data(),
                l1OpFlagDev.data());
        // Dist must fully populate every block's flag plane before TopK reads.
        ACL_VERIFY(aclrtSynchronizeStream(stream));
        // Step 5b: TopK after dist is complete.
        runL1TopkOp_(
                (int)n,
                l1DistsDev.data(),
                l1VmdistsDev.data(),
                sizesDev.data(),
                l1OpFlagDev.data(),
                attrsDev.data(),
                nprobe,
                l1TopNprobeDistsDev.data(),
                l1TopNprobeIndicesDev.data());
    } else {
        // Step 4: TopK first on AICPU stream (single-block handshake, Dir2
        // style).
        runL1TopkOp_(
                (int)n,
                l1DistsDev.data(),
                l1VmdistsDev.data(),
                sizesDev.data(),
                l1OpFlagDev.data(),
                attrsDev.data(),
                nprobe,
                l1TopNprobeDistsDev.data(),
                l1TopNprobeIndicesDev.data());
        // Step 5: Dist on AICORE stream.
        runL1DistOp_(
                (int)n,
                const_cast<float*>(queriesFp32Dev.data()),
                const_cast<float*>(ivfCentroids_.data()),
                centroidNormsSrc,
                l1MetricType,
                l1DistsDev.data(),
                l1VmdistsDev.data(),
                l1OpFlagDev.data());
    }

    // ---- Step 6: Launch L2 subspace distance on AICORE stream ----
    if (!residualL2) {
        runL2DistOp_(
                (int)n,
                const_cast<float*>(queriesFp32Dev.data()),
                const_cast<float*>(pqCentroidsDev_.data()),
                subspaceDistsDev);
    }

    // ---- Step 7: Sync both streams (matching Dir2's synchronizeStream) ----
    ACL_VERIFY(aclrtSynchronizeStream(stream));
    ACL_VERIFY(aclrtSynchronizeStream(streamAicpu));

    // ---- Step 8: Copy L1 topk results (coarse distances + indices) ----
    // coarseDistancesDev = l1TopNprobeDistsDev (float, [n, nprobe])
    ACL_VERIFY(aclrtMemcpy(
            coarseDistancesDev,
            n * nprobe * sizeof(float),
            l1TopNprobeDistsDev.data(),
            n * nprobe * sizeof(float),
            ACL_MEMCPY_DEVICE_TO_DEVICE));
    // coarseIndicesDev = l1TopNprobeIndicesDev (int64, [n, nprobe])
    ACL_VERIFY(aclrtMemcpy(
            coarseIndicesDev,
            n * nprobe * sizeof(idx_t),
            l1TopNprobeIndicesDev.data(),
            n * nprobe * sizeof(idx_t),
            ACL_MEMCPY_DEVICE_TO_DEVICE));
}

// L2: subspace distance computation for non-residual search.
// Residual L2 tables depend on the selected IVF list and are built in L3.
void IVFPQ::searchStageL2_(
        idx_t n,
        const Half* queriesDev,
        float* subspaceDistsDev) const {
    FAISS_ASSERT(n > 0);
    FAISS_ASSERT(queriesDev != nullptr);

    if (metric_ == faiss::METRIC_L2 && useResidual_) {
        return;
    }

    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();

    if (!l2DistOpInitialized_) {
        resetL2DistOp_((int)n);
        l2DistOpInitialized_ = true;
    }

    // ---- Step 1: Cast Half queries to FP32 (operator requires FP32) ----
    DeviceTensor<float, 1, true> queriesFp32Dev(
            resources_, {(idx_t)(n * dim_)}, true, stream);
    {
        DataCastParams params;
        params.srcPtr = const_cast<Half*>(queriesDev);
        params.srcType = ACL_FLOAT16;
        params.isSrcHost = false;
        params.dstPtr = queriesFp32Dev.data();
        params.dstType = ACL_FLOAT;
        params.isDstHost = false;
        params.length = (size_t)(n * dim_);
        ACL_VERIFY(DataCast::cast(stream, params));
    }

    // ---- Step 2: Run L2 subspace distance operator ----
    runL2DistOp_(
            (int)n,
            const_cast<float*>(queriesFp32Dev.data()),
            const_cast<float*>(pqCentroidsDev_.data()),
            subspaceDistsDev);

    ACL_VERIFY(aclrtSynchronizeStream(stream));
}

// L3: PQ code scanning + distance accumulation + top-k selection.
// For each query and selected list, reads PQ codes from device, accumulates
// the metric-specific lookup table values, and returns top-k.
void IVFPQ::searchStageL3_(
        idx_t n,
        const Half* queriesDev,
        bool coarseDistancesAreL2,
        const float* coarseDistancesDev,
        const idx_t* coarseIndicesDev,
        const float* subspaceDistsDev,
        int nprobe,
        int k,
        float* outDistances,
        idx_t* outIndices) const {
    FAISS_ASSERT(n > 0);
    FAISS_ASSERT(nprobe > 0);
    FAISS_ASSERT(k > 0);
    FAISS_ASSERT(k <= MAX_TOPK);

    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();
    const bool residualL2 = metric_ == faiss::METRIC_L2 && useResidual_;

    // Lazy operator initialization.
    if (!l3DistOpInitialized_) {
        resetL3DistOp_((int)n);
        l3DistOpInitialized_ = true;
    }

    if (!l3TopkOpInitialized_) {
        resetL3TopkOp_((int)n);
        l3TopkOpInitialized_ = true;
    }

    // ---- Step 0: Copy coarseIndices to host for L3 data preparation ----
    std::vector<idx_t> coarseIndicesHost(n * nprobe);
    std::vector<float> coarseScoresHost;
    ACL_VERIFY(aclrtMemcpy(
            coarseIndicesHost.data(),
            n * nprobe * sizeof(idx_t),
            coarseIndicesDev,
            n * nprobe * sizeof(idx_t),
            ACL_MEMCPY_DEVICE_TO_HOST));
    const bool convertCoarseL2ToIp = metric_ == faiss::METRIC_INNER_PRODUCT &&
            useResidual_ && coarseDistancesAreL2;
    if (metric_ == faiss::METRIC_INNER_PRODUCT && useResidual_) {
        coarseScoresHost.resize(n * nprobe);
        ACL_VERIFY(aclrtMemcpy(
                coarseScoresHost.data(),
                n * nprobe * sizeof(float),
                coarseDistancesDev,
                n * nprobe * sizeof(float),
                ACL_MEMCPY_DEVICE_TO_HOST));
    }
    ACL_VERIFY(aclrtSynchronizeStream(stream));

    if (convertCoarseL2ToIp) {
        FAISS_THROW_IF_NOT_MSG(
                queriesDev != nullptr,
                "L2 coarse distances require the corresponding queries");
        FAISS_THROW_IF_NOT_MSG(
                centroidsSqrSumHost_.size() == static_cast<size_t>(numLists_),
                "coarse centroid norms are not initialized");

        std::vector<Half> queriesHalfHost(n * dim_);
        ACL_VERIFY(aclrtMemcpy(
                queriesHalfHost.data(),
                queriesHalfHost.size() * sizeof(Half),
                queriesDev,
                queriesHalfHost.size() * sizeof(Half),
                ACL_MEMCPY_DEVICE_TO_HOST));
        std::vector<float> queriesHost(n * dim_);
        halfToFloatArray(
                queriesHost.data(), queriesHalfHost.data(), queriesHost.size());

        for (idx_t query = 0; query < n; ++query) {
            float querySqrSum = 0.0f;
            const float* queryData = queriesHost.data() + query * dim_;
            for (int dim = 0; dim < dim_; ++dim) {
                querySqrSum += queryData[dim] * queryData[dim];
            }
            for (int probe = 0; probe < nprobe; ++probe) {
                const idx_t listId = coarseIndicesHost[query * nprobe + probe];
                FAISS_THROW_IF_NOT(listId >= 0 && listId < numLists_);
                float& coarseScore = coarseScoresHost[query * nprobe + probe];
                coarseScore = 0.5f *
                        (querySqrSum + centroidsSqrSumHost_[listId] -
                         coarseScore);
            }
        }
    }

    std::vector<float> residualSourceQueriesHost;
    if (residualL2) {
        FAISS_THROW_IF_NOT_MSG(
                queriesDev != nullptr,
                "residual L2 search requires the corresponding queries");
        FAISS_THROW_IF_NOT_MSG(
                ivfCentroidsHost_.size() ==
                        static_cast<size_t>(numLists_) * dim_,
                "IVF centroids are not initialized for residual L2 search");

        std::vector<Half> queriesHalfHost(n * dim_);
        ACL_VERIFY(aclrtMemcpy(
                queriesHalfHost.data(),
                queriesHalfHost.size() * sizeof(Half),
                queriesDev,
                queriesHalfHost.size() * sizeof(Half),
                ACL_MEMCPY_DEVICE_TO_HOST));
        residualSourceQueriesHost.resize(n * dim_);
        halfToFloatArray(
                residualSourceQueriesHost.data(),
                queriesHalfHost.data(),
                residualSourceQueriesHost.size());
    }

    // ---- Step 1: Compute tiling parameters ----
    int coreNum = blockNum_; // number of AIV cores
    int tileNum = (nprobe + coreNum - 1) / coreNum;
    // Find max list length across all selected probes
    size_t maxLen = 0;
    for (idx_t i = 0; i < n; i++) {
        for (int p = 0; p < nprobe; p++) {
            idx_t listId = coarseIndicesHost[i * nprobe + p];
            if (listId >= 0 && listId < (idx_t)listVecNum_.size()) {
                size_t listNum = listVecNum_[listId];
                maxLen = std::max(maxLen, listNum);
            }
        }
    }
    if (maxLen == 0 || totalCodeSpan_ == 0 || totalLabelSpan_ == 0) {
        const float emptyDist = metric_ == faiss::METRIC_INNER_PRODUCT
                ? std::numeric_limits<float>::lowest()
                : std::numeric_limits<float>::max();
        for (idx_t i = 0; i < n; ++i) {
            for (int j = 0; j < k; ++j) {
                outDistances[i * k + j] = emptyDist;
                outIndices[i * k + j] = -1;
            }
        }
        return;
    }
    // blockSize_ is in vectors
    size_t vecsPerBlock = static_cast<size_t>(blockSize_);
    int segNum = (int)((maxLen + vecsPerBlock - 1) / vecsPerBlock);
    if (segNum < 1) {
        segNum = 1;
    }
    // The device TopK implementation requires all merge input lengths to be
    // 32-aligned. Keep only the requested candidate count internally, while
    // retaining the fixed Top-320 layout for all externally consumed buffers.
    // The L2 kernel packs batches using its requested top-k as the output
    // stride, while the shared L3 merge buffers use the fixed Top-320 layout.
    const int computeTopk =
            metric_ == faiss::METRIC_L2 ? MAX_TOPK : (k + 31) / 32 * 32;
    FAISS_ASSERT(computeTopk <= MAX_TOPK);
    const size_t scanChunkSize = numSubQuantizers_ >= 32
            ? L3_SCAN_CHUNK_SIZE_M32
            : L3_SCAN_CHUNK_SIZE;

    // A scan chunk is limited to the kernel's per-core distance buffer. Keep
    // chunk results as independent L3 launches and merge their fixed Top-320
    // outputs later; materializing every chunk in one launch would multiply
    // the L3 scratch buffer by the number of chunks.
    std::vector<int> launchTiles;
    std::vector<int> launchSegments;
    std::vector<int> launchChunks;
    for (int tIdx = 0; tIdx < tileNum; ++tIdx) {
        for (int segIdx = 0; segIdx < segNum; ++segIdx) {
            size_t maxSegmentLen = 0;
            const size_t segOffset = static_cast<size_t>(segIdx) * vecsPerBlock;
            for (idx_t qIdx = 0; qIdx < n; ++qIdx) {
                for (int cIdx = 0; cIdx < coreNum; ++cIdx) {
                    const int probeIdx = tIdx * coreNum + cIdx;
                    if (probeIdx >= nprobe) {
                        break;
                    }
                    const idx_t listId =
                            coarseIndicesHost[qIdx * nprobe + probeIdx];
                    if (listId < 0 || listId >= (idx_t)listVecNum_.size()) {
                        continue;
                    }
                    const size_t listNum = listVecNum_[listId];
                    if (segOffset < listNum) {
                        maxSegmentLen = std::max(
                                maxSegmentLen,
                                std::min(listNum - segOffset, vecsPerBlock));
                    }
                }
            }
            const int chunkNum = static_cast<int>(
                    (maxSegmentLen + scanChunkSize - 1) / scanChunkSize);
            for (int chunkIdx = 0; chunkIdx < chunkNum; ++chunkIdx) {
                launchTiles.push_back(tIdx);
                launchSegments.push_back(segIdx);
                launchChunks.push_back(chunkIdx);
            }
        }
    }
    const int launchNum = static_cast<int>(launchTiles.size());
    FAISS_ASSERT(launchNum > 0);

    // ---- Step 2: Allocate device buffers ----
    int64_t launchBatchCore = (int64_t)launchNum * n * coreNum;

    DeviceVector<int64_t>& offsetDev =
            ensureDeviceVectorCache(l3OffsetDev_, resources_, stream);
    offsetDev.resize(launchBatchCore, stream);
    DeviceVector<int64_t>& baseSizeDev =
            ensureDeviceVectorCache(l3BaseSizeDev_, resources_, stream);
    baseSizeDev.resize(launchBatchCore, stream);
    DeviceVector<int64_t>& labelOffsetDev =
            ensureDeviceVectorCache(l3LabelOffsetDev_, resources_, stream);
    labelOffsetDev.resize(launchBatchCore, stream);
    DeviceVector<int64_t>& attrsDev =
            ensureDeviceVectorCache(l3AttrsDev_, resources_, stream);
    attrsDev.resize(TOPK_IVFPQ_L3_ATTR_IDX_COUNT, stream);
    DeviceVector<float> coarseBiasDev(
            resources_,
            AllocInfo(
                    AllocType::TemporaryMemoryBuffer,
                    getCurrentDevice(),
                    MemorySpace::Device,
                    stream));
    coarseBiasDev.resize(n * coreNum, stream);

    // L3 topk merge attrs
    std::vector<int64_t> attrsHost(TOPK_IVFPQ_L3_ATTR_IDX_COUNT);
    attrsHost[TOPK_IVFPQ_L3_ATTR_ASC_IDX] =
            (metric_ == faiss::METRIC_L2) ? 1 : 0;
    attrsHost[TOPK_IVFPQ_L3_ATTR_K_IDX] = k;
    attrsHost[TOPK_IVFPQ_L3_ATTR_BLOCK_NUM_IDX] = launchNum;
    attrsHost[TOPK_IVFPQ_L3_ATTR_BATCH_NUM_IDX] = (int64_t)n;
    ACL_VERIFY(aclrtMemcpy(
            attrsDev.data(),
            TOPK_IVFPQ_L3_ATTR_IDX_COUNT * sizeof(int64_t),
            attrsHost.data(),
            TOPK_IVFPQ_L3_ATTR_IDX_COUNT * sizeof(int64_t),
            ACL_MEMCPY_HOST_TO_DEVICE));

    // ---- Step 3: Fill L3 input data (offset/baseSize/labelOffset) ----
    fillL3InputData_(
            (int)n,
            coarseIndicesHost.data(),
            nprobe,
            offsetDev,
            baseSizeDev,
            labelOffsetDev,
            attrsDev,
            launchTiles,
            launchSegments,
            launchChunks,
            coreNum,
            scanChunkSize);

    // ---- Step 4: Allocate output buffers for L3 distance op ----
    // opFlag: [launchNum, 16] uint16
    DeviceVector<uint16_t>& opFlagDev =
            ensureDeviceVectorCache(l3OpFlagDev_, resources_, stream);
    opFlagDev.resize((idx_t)(launchNum * IVF_PQ_FLAG_SIZE), stream);
    {
        size_t flagBytes =
                (size_t)launchNum * IVF_PQ_FLAG_SIZE * sizeof(uint16_t);
        ACL_VERIFY(aclrtMemset(opFlagDev.data(), flagBytes, 0, flagBytes));
    }

    // topk constant: [computeTopk] int32, all set to computeTopk.
    DeviceVector<int32_t>& topkDev =
            ensureDeviceVectorCache(l3TopkDev_, resources_, stream);
    topkDev.resize(computeTopk, stream);
    {
        std::vector<int32_t> topkHost(computeTopk, computeTopk);
        ACL_VERIFY(aclrtMemcpy(
                topkDev.data(),
                computeTopk * sizeof(int32_t),
                topkHost.data(),
                computeTopk * sizeof(int32_t),
                ACL_MEMCPY_HOST_TO_DEVICE));
    }

    // Keep the allocation at the fixed output stride. The kernel packs only
    // computeTopk values per block, but ACL output tensor shapes remain
    // Top-320.
    int64_t topkPerTileSeg = (int64_t)n * coreNum * MAX_TOPK;
    DeviceVector<int32_t>& topkIndexDev =
            ensureDeviceVectorCache(l3TopkIndexDev_, resources_, stream);
    topkIndexDev.resize(topkPerTileSeg, stream);
    DeviceVector<float>& topkValueDev =
            ensureDeviceVectorCache(l3TopkValueDev_, resources_, stream);
    topkValueDev.resize(topkPerTileSeg, stream);

    // topkIndexFinal/topkValueFinal: [launchNum, batch, MAX_TOPK].
    int64_t topkFinalPerTileSeg = (int64_t)n * MAX_TOPK;
    int64_t topkFinalSize = (int64_t)launchNum * topkFinalPerTileSeg;
    DeviceVector<uint64_t>& topkIndexFinalDev =
            ensureDeviceVectorCache(l3TopkIndexFinalDev_, resources_, stream);
    topkIndexFinalDev.resize(topkFinalSize, stream);
    DeviceVector<float>& topkValueFinalDev =
            ensureDeviceVectorCache(l3TopkValueFinalDev_, resources_, stream);
    topkValueFinalDev.resize(topkFinalSize, stream);

    {
        const float distSentinel = (metric_ == faiss::METRIC_L2)
                ? std::numeric_limits<float>::max()
                : -std::numeric_limits<float>::max();
        const uint64_t labelSentinel =
                std::numeric_limits<uint64_t>::max(); // invalid label, matches
                                                      // AICPU merge sentinel
        std::vector<float> valueInit(topkFinalSize, distSentinel);
        std::vector<uint64_t> indexInit(topkFinalSize, labelSentinel);
        ACL_VERIFY(aclrtMemcpy(
                topkValueFinalDev.data(),
                topkFinalSize * sizeof(float),
                valueInit.data(),
                topkFinalSize * sizeof(float),
                ACL_MEMCPY_HOST_TO_DEVICE));
        ACL_VERIFY(aclrtMemcpy(
                topkIndexFinalDev.data(),
                topkFinalSize * sizeof(uint64_t),
                indexInit.data(),
                topkFinalSize * sizeof(uint64_t),
                ACL_MEMCPY_HOST_TO_DEVICE));
    }

    // ---- Step 5: Prepare L3 topk merge operator (launch BEFORE L3 dist op,
    //              matching Dir2 searchImplL3 order) ----
    // Allocate output buffers for topk merge result
    DeviceVector<float>& outDistDev =
            ensureDeviceVectorCache(l3OutDistDev_, resources_, stream);
    outDistDev.resize(n * MAX_TOPK, stream);
    DeviceVector<uint64_t>& outLabelDev =
            ensureDeviceVectorCache(l3OutLabelDev_, resources_, stream);
    outLabelDev.resize(n * MAX_TOPK, stream);

    DeviceVector<uint8_t>& l3TopkWorkspace = ensureDeviceVectorCache(
            l3TopkWorkspaceDev_, resources_, ensureAicpuStream_());
    if (launchNum > 1) {
        // Merge candidates from all tile/segment/chunk launches.
        runL3TopkOp_(
                topkIndexFinalDev.data(),
                topkValueFinalDev.data(),
                opFlagDev.data(),
                attrsDev.data(),
                attrsHost[TOPK_IVFPQ_L3_ATTR_BLOCK_NUM_IDX],
                attrsHost[TOPK_IVFPQ_L3_ATTR_BATCH_NUM_IDX],
                outDistDev.data(),
                outLabelDev.data(),
                l3TopkWorkspace);
    }

    DeviceVector<uint8_t>& l3DistWorkspace =
            ensureDeviceVectorCache(l3DistWorkspaceDev_, resources_, stream);

    DeviceVector<float> residualQueriesDev(
            resources_,
            AllocInfo(
                    AllocType::TemporaryMemoryBuffer,
                    getCurrentDevice(),
                    MemorySpace::Device,
                    stream));
    DeviceVector<float> residualSubspaceDistsDev(
            resources_,
            AllocInfo(
                    AllocType::TemporaryMemoryBuffer,
                    getCurrentDevice(),
                    MemorySpace::Device,
                    stream));
    std::vector<float> residualQueriesHost;
    const size_t residualQueryCount =
            static_cast<size_t>(n) * static_cast<size_t>(coreNum);
    if (residualL2) {
        residualQueriesHost.resize(residualQueryCount * dim_);
        residualQueriesDev.resize(residualQueriesHost.size(), stream);
        residualSubspaceDistsDev.resize(
                residualQueryCount * numSubQuantizers_ * numSubQuantizerCodes_,
                stream);
        if (!l2DistOpInitialized_) {
            resetL2DistOp_(static_cast<int>(std::min<size_t>(
                    residualQueryCount, IVF_PQ_SUBSPACE_MAX_BATCH)));
            l2DistOpInitialized_ = true;
        }
    }

    // ---- Step 6: Call L3 distance operator for each (tile, segment, chunk)
    int preparedResidualTile = -1;
    for (int launchIdx = 0; launchIdx < launchNum; ++launchIdx) {
        const int64_t baseOffset = (int64_t)launchIdx * n * coreNum;
        const int64_t subFinalBase = (int64_t)launchIdx * n * MAX_TOPK;
        const int64_t subFlagBase = (int64_t)launchIdx * IVF_PQ_FLAG_SIZE;
        const int tile = launchTiles[launchIdx];
        float* l3SubspaceDists = const_cast<float*>(subspaceDistsDev);
        if (residualL2 && preparedResidualTile != tile) {
            for (idx_t query = 0; query < n; ++query) {
                const float* queryData = residualSourceQueriesHost.data() +
                        static_cast<size_t>(query) * dim_;
                for (int block = 0; block < coreNum; ++block) {
                    float* residual = residualQueriesHost.data() +
                            (static_cast<size_t>(query) * coreNum + block) *
                                    dim_;
                    const int probe = tile * coreNum + block;
                    if (probe >= nprobe) {
                        std::fill(residual, residual + dim_, 0.0f);
                        continue;
                    }
                    const idx_t listId =
                            coarseIndicesHost[query * nprobe + probe];
                    if (listId < 0 || listId >= numLists_) {
                        std::fill(residual, residual + dim_, 0.0f);
                        continue;
                    }
                    const float* centroid = ivfCentroidsHost_.data() +
                            static_cast<size_t>(listId) * dim_;
                    for (int dim = 0; dim < dim_; ++dim) {
                        residual[dim] = queryData[dim] - centroid[dim];
                    }
                }
            }
            ACL_VERIFY(aclrtMemcpy(
                    residualQueriesDev.data(),
                    residualQueriesHost.size() * sizeof(float),
                    residualQueriesHost.data(),
                    residualQueriesHost.size() * sizeof(float),
                    ACL_MEMCPY_HOST_TO_DEVICE));
            for (size_t offset = 0; offset < residualQueryCount;
                 offset += IVF_PQ_SUBSPACE_MAX_BATCH) {
                const int batch = static_cast<int>(std::min<size_t>(
                        IVF_PQ_SUBSPACE_MAX_BATCH,
                        residualQueryCount - offset));
                runL2DistOp_(
                        batch,
                        residualQueriesDev.data() + offset * dim_,
                        const_cast<float*>(pqCentroidsDev_.data()),
                        residualSubspaceDistsDev.data() +
                                offset * numSubQuantizers_ *
                                        numSubQuantizerCodes_);
            }
            preparedResidualTile = tile;
            l3SubspaceDists = residualSubspaceDistsDev.data();
        } else if (residualL2) {
            l3SubspaceDists = residualSubspaceDistsDev.data();
        }
        std::vector<float> coarseBiasHost(n * coreNum, 0.0f);
        if (!coarseScoresHost.empty()) {
            for (idx_t query = 0; query < n; ++query) {
                for (int block = 0; block < coreNum; ++block) {
                    const int probe = tile * coreNum + block;
                    if (probe < nprobe) {
                        coarseBiasHost[query * coreNum + block] =
                                coarseScoresHost[query * nprobe + probe];
                    }
                }
            }
        }
        ACL_VERIFY(aclrtMemcpy(
                coarseBiasDev.data(),
                coarseBiasHost.size() * sizeof(float),
                coarseBiasHost.data(),
                coarseBiasHost.size() * sizeof(float),
                ACL_MEMCPY_HOST_TO_DEVICE));

        runL3DistOp_(
                (int)n,
                coreNum,
                totalCodeSpan_,
                totalLabelSpan_,
                l3SubspaceDists,
                pBasePQCoder_,
                offsetDev.data() + baseOffset,
                baseSizeDev.data() + baseOffset,
                coarseBiasDev.data(),
                computeTopk,
                topkDev.data(),
                reinterpret_cast<uint64_t*>(pBaseLabels_),
                labelOffsetDev.data() + baseOffset,
                topkIndexDev.data(),
                topkValueDev.data(),
                topkIndexFinalDev.data() + subFinalBase,
                topkValueFinalDev.data() + subFinalBase,
                opFlagDev.data() + subFlagBase,
                l3DistWorkspace);
    }
    ACL_VERIFY(aclrtSynchronizeStream(stream));

    // ---- Step 7: Merge or copy final topk results ----
    if (launchNum == 1) {
        // No merge needed - directly copy topkIndexFinal/topkValueFinal
        std::vector<uint64_t> topkIndexFinalHost(n * MAX_TOPK, 0);
        std::vector<float> topkValueFinalHost(n * MAX_TOPK, 0);
        ACL_VERIFY(aclrtMemcpy(
                topkValueFinalHost.data(),
                n * MAX_TOPK * sizeof(float),
                topkValueFinalDev.data(),
                n * MAX_TOPK * sizeof(float),
                ACL_MEMCPY_DEVICE_TO_HOST));
        ACL_VERIFY(aclrtMemcpy(
                topkIndexFinalHost.data(),
                n * MAX_TOPK * sizeof(uint64_t),
                topkIndexFinalDev.data(),
                n * MAX_TOPK * sizeof(uint64_t),
                ACL_MEMCPY_DEVICE_TO_HOST));

        for (idx_t i = 0; i < n; i++) {
            for (int j = 0; j < k; j++) {
                outDistances[i * k + j] = topkValueFinalHost[i * MAX_TOPK + j];
                outIndices[i * k + j] =
                        (idx_t)topkIndexFinalHost[i * MAX_TOPK + j];
            }
        }
    } else {
        // The L3 topk merge was launched on the AICPU stream before the L3
        // distance launches. Wait for its merged result now.
        ACL_VERIFY(aclrtSynchronizeStream(ensureAicpuStream_()));

        // Copy results to output
        ACL_VERIFY(aclrtMemcpy(
                outDistances,
                n * k * sizeof(float),
                outDistDev.data(),
                n * k * sizeof(float),
                ACL_MEMCPY_DEVICE_TO_HOST));
        std::vector<uint64_t> outLabelHost(n * k, 0);
        ACL_VERIFY(aclrtMemcpy(
                outLabelHost.data(),
                n * k * sizeof(uint64_t),
                outLabelDev.data(),
                n * k * sizeof(uint64_t),
                ACL_MEMCPY_DEVICE_TO_HOST));
        for (idx_t i = 0; i < n * k; i++) {
            outIndices[i] = (idx_t)outLabelHost[i];
        }
    }

    ACL_VERIFY(aclrtSynchronizeStream(stream));
}

// L3 input data preparation: computes offset/size/labelOffset per
// (tile, segment, scan chunk, core) and copies to device buffers.
void IVFPQ::fillL3InputData_(
        int batch,
        const idx_t* coarseIndicesHost,
        int nprobe,
        DeviceVector<int64_t>& offsetDev,
        DeviceVector<int64_t>& baseSizeDev,
        DeviceVector<int64_t>& labelOffsetDev,
        DeviceVector<int64_t>& attrsDev,
        const std::vector<int>& launchTiles,
        const std::vector<int>& launchSegments,
        const std::vector<int>& launchChunks,
        int coreNum,
        size_t scanChunkSize) const {
    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();
    size_t vecsPerBlock = static_cast<size_t>(blockSize_);

    FAISS_ASSERT(
            launchTiles.size() == launchSegments.size() &&
            launchTiles.size() == launchChunks.size());
    const int launchNum = static_cast<int>(launchTiles.size());

    // Host buffers: [launchNum, batch * coreNum]
    int64_t totalSize = (int64_t)launchNum * batch * coreNum;
    std::vector<int64_t> offsetHost(totalSize, 0);
    std::vector<int64_t> baseSizeHost(totalSize, 0);
    std::vector<int64_t> labelOffsetHost(totalSize, 0);

    idx_t* labelBasePtr = pBaseLabels_;
    if (totalLabelSpan_ == 0 ||
        labelBasePtr ==
                reinterpret_cast<idx_t*>(
                        std::numeric_limits<uintptr_t>::max())) {
        labelBasePtr = nullptr;
        for (idx_t listId = 0; listId < (idx_t)listVecNum_.size(); ++listId) {
            if (listVecNum_[listId] != 0) {
                labelBasePtr = getDeviceListIndicesData_(listId);
            }
            if (labelBasePtr != nullptr) {
                break;
            }
        }
    }
    if (labelBasePtr == nullptr) {
        return;
    }
    const uint64_t labelBaseAddr = reinterpret_cast<uint64_t>(labelBasePtr);

    // Fill per (launch, batch, core).
    for (int launchIdx = 0; launchIdx < launchNum; ++launchIdx) {
        const int tIdx = launchTiles[launchIdx];
        const int segIdx = launchSegments[launchIdx];
        const int chunkIdx = launchChunks[launchIdx];
        for (int qIdx = 0; qIdx < batch; qIdx++) {
            for (int cIdx = 0; cIdx < coreNum; cIdx++) {
                int probeIdx = tIdx * coreNum + cIdx;
                if (probeIdx >= nprobe) {
                    continue;
                }

                idx_t listId = coarseIndicesHost[qIdx * nprobe + probeIdx];
                if (listId < 0 || listId >= (idx_t)listVecNum_.size()) {
                    continue;
                }

                size_t listNum = listVecNum_[listId];
                if (listNum == 0) {
                    continue;
                }

                // Compute processed length for this scan chunk.
                size_t segOffset = segIdx * vecsPerBlock +
                        static_cast<size_t>(chunkIdx) * scanChunkSize;
                if (segOffset >= listNum) {
                    continue;
                }
                size_t processLen =
                        std::min(listNum - segOffset, scanChunkSize);
                // Block index within the list for this segment
                int blockIdxInList = segIdx;
                if (blockIdxInList >= (int)basePQCoder_[listId].size()) {
                    continue;
                }

                const auto& codeBlock = basePQCoder_[listId][blockIdxInList];
                const size_t codeOffsetInBlock =
                        (segOffset -
                         static_cast<size_t>(segIdx) * vecsPerBlock) *
                        numSubQuantizers_;
                const size_t codeSize =
                        processLen * static_cast<size_t>(numSubQuantizers_);
                if (!codeBlock ||
                    codeOffsetInBlock + codeSize > codeBlock->size()) {
                    continue;
                }

                // Code offset (in bytes) relative to pBasePQCoder_
                uint64_t codeOffsetAddr =
                        reinterpret_cast<uint64_t>(codeBlock->data()) +
                        codeOffsetInBlock -
                        reinterpret_cast<uint64_t>(pBasePQCoder_);

                idx_t* listLabels = getDeviceListIndicesData_(listId);
                if (listLabels == nullptr || segOffset >= listNum) {
                    continue;
                }

                idx_t* labelBlockPtr = listLabels + segOffset;
                uint64_t labelOff = (reinterpret_cast<uint64_t>(labelBlockPtr) -
                                     labelBaseAddr) /
                        sizeof(idx_t);

                // Index into [launchIdx, qIdx * coreNum + cIdx]
                int64_t idx = (int64_t)launchIdx * (batch * coreNum) +
                        qIdx * coreNum + cIdx;
                offsetHost[idx] = (int64_t)codeOffsetAddr;
                baseSizeHost[idx] = (int64_t)processLen;
                labelOffsetHost[idx] = (int64_t)labelOff;
            }
        }
    }

    // Copy host buffers to device
    ACL_VERIFY(aclrtMemcpy(
            offsetDev.data(),
            totalSize * sizeof(int64_t),
            offsetHost.data(),
            totalSize * sizeof(int64_t),
            ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_VERIFY(aclrtMemcpy(
            baseSizeDev.data(),
            totalSize * sizeof(int64_t),
            baseSizeHost.data(),
            totalSize * sizeof(int64_t),
            ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_VERIFY(aclrtMemcpy(
            labelOffsetDev.data(),
            totalSize * sizeof(int64_t),
            labelOffsetHost.data(),
            totalSize * sizeof(int64_t),
            ACL_MEMCPY_HOST_TO_DEVICE));

    // attrs is already filled by caller (searchStageL3_)
    (void)attrsDev;
}

void IVFPQ::resetL1DistOp_(int batch) const {
    FAISS_THROW_IF_NOT_MSG(
            aclnnFaissDistFlatExtremaFp32GetWorkspaceSize,
            "Failed to load aclnnFaissDistFlatExtremaFp32GetWorkspaceSize");
    FAISS_THROW_IF_NOT_MSG(
            aclnnFaissDistFlatExtremaFp32,
            "Failed to load aclnnFaissDistFlatExtremaFp32");
    (void)batch;
}

void IVFPQ::resetL1TopkOp_(int batch) const {
    FAISS_THROW_IF_NOT_MSG(
            aclnnFaissTopkFlatFp32CpuGetWorkspaceSize,
            "Failed to load aclnnFaissTopkFlatFp32CpuGetWorkspaceSize");
    FAISS_THROW_IF_NOT_MSG(
            aclnnFaissTopkFlatFp32Cpu,
            "Failed to load aclnnFaissTopkFlatFp32Cpu");
    (void)batch;
}

void IVFPQ::resetL2DistOp_(int batch) const {
    FAISS_THROW_IF_NOT_MSG(
            aclnnFaissDistIvfpqSubspaceGetWorkspaceSize,
            "Failed to load "
            "aclnnFaissDistIvfpqSubspaceGetWorkspaceSize");
    FAISS_THROW_IF_NOT_MSG(
            aclnnFaissDistIvfpqSubspace,
            "Failed to load aclnnFaissDistIvfpqSubspace");
    (void)batch;
}

void IVFPQ::resetL3DistOp_(int batch) const {
    if (metric_ == faiss::METRIC_L2) {
        FAISS_THROW_IF_NOT_MSG(
                aclnnFaissDistIvfpqL2GetWorkspaceSize,
                "Failed to load "
                "aclnnFaissDistIvfpqL2GetWorkspaceSize");
        FAISS_THROW_IF_NOT_MSG(
                aclnnFaissDistIvfpqL2, "Failed to load aclnnFaissDistIvfpqL2");
    } else {
        FAISS_THROW_IF_NOT_MSG(
                aclnnFaissDistIvfpqIpGetWorkspaceSize,
                "Failed to load "
                "aclnnFaissDistIvfpqIpGetWorkspaceSize");
        FAISS_THROW_IF_NOT_MSG(
                aclnnFaissDistIvfpqIp, "Failed to load aclnnFaissDistIvfpqIp");
    }
    (void)batch;
}

void IVFPQ::resetL3TopkOp_(int batch) const {
    FAISS_THROW_IF_NOT_MSG(
            aclnnFaissTopkIvfpqL3CpuGetWorkspaceSize,
            "Failed to load aclnnFaissTopkIvfpqL3CpuGetWorkspaceSize");
    FAISS_THROW_IF_NOT_MSG(
            aclnnFaissTopkIvfpqL3Cpu,
            "Failed to load aclnnFaissTopkIvfpqL3Cpu");
    (void)batch;
}

// L1 distance operator: aclnnFaissDistFlatExtremaFp32
// Computes L2 distance (metricType=1) or inner product (metricType=0)
// between queries and IVF centroids.
void IVFPQ::runL1DistOp_(
        int batch,
        float* queries,
        float* centroidsDev,
        float* centroidsSqrSum,
        int64_t metricType,
        float* dists,
        float* vmdists,
        uint16_t* opFlag) const {
    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();
    const CoarseBlockLayout blockLayout =
            getCoarseBlockLayout(static_cast<int>(numLists_));
    const int vectorCoreNum = getVectorCoreCount(getCurrentDevice());

    for (int block = 0; block < blockLayout.blockNum; ++block) {
        const int64_t centroidOffset =
                static_cast<int64_t>(block) * blockLayout.blockSize;
        const int64_t distOffset = centroidOffset * batch;
        const int64_t minDistOffset = static_cast<int64_t>(block) * batch *
                blockLayout.minDistSizePerBlock;
        const int64_t flagOffset =
                static_cast<int64_t>(block) * vectorCoreNum * IVF_PQ_FLAG_SIZE;

        AclTensorGuard queryTensor;
        AclTensorGuard codesTensor;
        AclTensorGuard codesDoubleTensor;
        AclTensorGuard distResultTensor;
        AclTensorGuard minResultTensor;
        AclTensorGuard flagTensor;

        auto ret = CreateAclTensorFromDevice(
                const_cast<float*>(queries),
                {batch, dim_},
                ACL_FLOAT,
                queryTensor.put());
        FAISS_THROW_IF_NOT_FMT(
                ret == ACL_SUCCESS,
                "create queryTensor failed. ERROR: %d",
                ret);
        ret = CreateAclTensorFromDevice(
                const_cast<float*>(centroidsDev) + centroidOffset * dim_,
                {blockLayout.blockSize, dim_},
                ACL_FLOAT,
                codesTensor.put());
        FAISS_THROW_IF_NOT_FMT(
                ret == ACL_SUCCESS,
                "create codesTensor failed. ERROR: %d",
                ret);
        ret = CreateAclTensorFromDevice(
                const_cast<float*>(centroidsSqrSum) + centroidOffset,
                {blockLayout.blockSize},
                ACL_FLOAT,
                codesDoubleTensor.put());
        FAISS_THROW_IF_NOT_FMT(
                ret == ACL_SUCCESS,
                "create codesDoubleTensor failed. ERROR: %d",
                ret);
        ret = CreateAclTensorFromDevice(
                dists + distOffset,
                {batch, blockLayout.blockSize},
                ACL_FLOAT,
                distResultTensor.put());
        FAISS_THROW_IF_NOT_FMT(
                ret == ACL_SUCCESS,
                "create distResultTensor failed. ERROR: %d",
                ret);
        ret = CreateAclTensorFromDevice(
                vmdists + minDistOffset,
                {batch, blockLayout.minDistSizePerBlock},
                ACL_FLOAT,
                minResultTensor.put());
        FAISS_THROW_IF_NOT_FMT(
                ret == ACL_SUCCESS,
                "create minResultTensor failed. ERROR: %d",
                ret);
        ret = CreateAclTensorFromDevice(
                opFlag + flagOffset,
                {vectorCoreNum, IVF_PQ_FLAG_SIZE},
                ACL_UINT16,
                flagTensor.put());
        FAISS_THROW_IF_NOT_FMT(
                ret == ACL_SUCCESS, "create flagTensor failed. ERROR: %d", ret);

        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        ret = aclnnFaissDistFlatExtremaFp32GetWorkspaceSize(
                queryTensor.get(),
                codesTensor.get(),
                codesDoubleTensor.get(),
                metricType,
                distResultTensor.get(),
                minResultTensor.get(),
                flagTensor.get(),
                &workspaceSize,
                &executor);
        FAISS_THROW_IF_NOT_FMT(
                ret == ACL_SUCCESS,
                "aclnnFaissDistFlatExtremaFp32GetWorkspaceSize failed. "
                "ERROR: %d",
                ret);

        DeviceTensor<uint8_t, 1, true> workspaceBuf(
                resources_, {(idx_t)0}, true, stream);
        void* workspaceAddr = nullptr;
        if (workspaceSize > 0) {
            workspaceBuf = DeviceTensor<uint8_t, 1, true>(
                    resources_, {(idx_t)workspaceSize}, true, stream);
            workspaceAddr = workspaceBuf.data();
        }

        ret = aclnnFaissDistFlatExtremaFp32(
                workspaceAddr, workspaceSize, executor, stream);
        FAISS_THROW_IF_NOT_FMT(
                ret == ACL_SUCCESS,
                "aclnnFaissDistFlatExtremaFp32 failed. ERROR: %d",
                ret);
    }
}

// L1 topk operator: aclnnFaissTopkFlatFp32Cpu
// Selects top-nprobe nearest centroids from L1 distance results.
void IVFPQ::runL1TopkOp_(
        int batch,
        float* dists,
        float* vmdists,
        uint32_t* sizes,
        uint16_t* flags,
        int64_t* attrs,
        int nprobe,
        float* outdists,
        idx_t* outlabel) const {
    aclrtStream streamAicpu = ensureAicpuStream_();

    const CoarseBlockLayout blockLayout =
            getCoarseBlockLayout(static_cast<int>(numLists_));
    const int vectorCoreNum = getVectorCoreCount(getCurrentDevice());

    AclTensorGuard distsTensor;
    AclTensorGuard vmdistsTensor;
    AclTensorGuard sizeTensor;
    AclTensorGuard opflagTensor;
    AclTensorGuard attrTensor;
    AclTensorGuard outdistsTensor;
    AclTensorGuard outlabelsTensor;

    auto ret = CreateAclTensorFromDevice(
            const_cast<float*>(dists),
            {blockLayout.blockNum,
             (int64_t)batch,
             (int64_t)blockLayout.blockSize},
            ACL_FLOAT,
            distsTensor.put());
    FAISS_THROW_IF_NOT_FMT(
            ret == ACL_SUCCESS, "create distsTensor failed. ERROR: %d", ret);
    ret = CreateAclTensorFromDevice(
            vmdists,
            {blockLayout.blockNum,
             (int64_t)batch,
             blockLayout.minDistSizePerBlock},
            ACL_FLOAT,
            vmdistsTensor.put());
    FAISS_THROW_IF_NOT_FMT(
            ret == ACL_SUCCESS, "create vmdistsTensor failed. ERROR: %d", ret);
    ret = CreateAclTensorFromDevice(
            sizes,
            {blockLayout.blockNum, vectorCoreNum, IVF_PQ_SIZE_ALIGN},
            ACL_UINT32,
            sizeTensor.put());
    FAISS_THROW_IF_NOT_FMT(
            ret == ACL_SUCCESS, "create sizeTensor failed. ERROR: %d", ret);
    ret = CreateAclTensorFromDevice(
            flags,
            {blockLayout.blockNum, vectorCoreNum, IVF_PQ_FLAG_SIZE},
            ACL_UINT16,
            opflagTensor.put());
    FAISS_THROW_IF_NOT_FMT(
            ret == ACL_SUCCESS, "create opflagTensor failed. ERROR: %d", ret);
    ret = CreateAclTensorFromDevice(
            attrs, {TOPK_FLAT_ATTR_IDX_COUNT}, ACL_INT64, attrTensor.put());
    FAISS_THROW_IF_NOT_FMT(
            ret == ACL_SUCCESS, "create attrTensor failed. ERROR: %d", ret);
    ret = CreateAclTensorFromDevice(
            outdists,
            {(int64_t)batch, nprobe},
            ACL_FLOAT,
            outdistsTensor.put());
    FAISS_THROW_IF_NOT_FMT(
            ret == ACL_SUCCESS, "create outdistsTensor failed. ERROR: %d", ret);
    ret = CreateAclTensorFromDevice(
            outlabel,
            {(int64_t)batch, nprobe},
            ACL_INT64,
            outlabelsTensor.put());
    FAISS_THROW_IF_NOT_FMT(
            ret == ACL_SUCCESS,
            "create outlabelsTensor failed. ERROR: %d",
            ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnFaissTopkFlatFp32CpuGetWorkspaceSize(
            distsTensor.get(),
            vmdistsTensor.get(),
            sizeTensor.get(),
            opflagTensor.get(),
            attrTensor.get(),
            nprobe,
            outdistsTensor.get(),
            outlabelsTensor.get(),
            &workspaceSize,
            &executor);
    FAISS_THROW_IF_NOT_FMT(
            ret == ACL_SUCCESS,
            "aclnnFaissTopkFlatFp32CpuGetWorkspaceSize failed. ERROR: %d",
            ret);

    DeviceTensor<uint8_t, 1, true> workspaceBuf(
            resources_, {(idx_t)0}, true, streamAicpu);
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        workspaceBuf = DeviceTensor<uint8_t, 1, true>(
                resources_, {(idx_t)workspaceSize}, true, streamAicpu);
        workspaceAddr = workspaceBuf.data();
    }

    ret = aclnnFaissTopkFlatFp32Cpu(
            workspaceAddr, workspaceSize, executor, streamAicpu);
    FAISS_THROW_IF_NOT_FMT(
            ret == ACL_SUCCESS,
            "aclnnFaissTopkFlatFp32Cpu failed. ERROR: %d",
            ret);
}

// L2 subspace distance operator: aclnnFaissDistIvfpqSubspace
// Computes distance table from each query sub-vector to PQ codebook entries.
void IVFPQ::runL2DistOp_(
        int batch,
        float* queries,
        float* codeBook,
        float* dists) const {
    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();

    AclTensorGuard queryTensor;
    AclTensorGuard codeBookTensor;
    AclTensorGuard distTensor;

    auto ret = CreateAclTensorFromDevice(
            queries, {batch, dim_}, ACL_FLOAT, queryTensor.put());
    FAISS_THROW_IF_NOT_FMT(
            ret == ACL_SUCCESS, "create queryTensor failed. ERROR: %d", ret);
    ret = CreateAclTensorFromDevice(
            codeBook,
            {numSubQuantizers_, numSubQuantizerCodes_, dimPerSubQuantizer_},
            ACL_FLOAT,
            codeBookTensor.put());
    FAISS_THROW_IF_NOT_FMT(
            ret == ACL_SUCCESS, "create codeBookTensor failed. ERROR: %d", ret);
    ret = CreateAclTensorFromDevice(
            dists,
            {batch, numSubQuantizers_, numSubQuantizerCodes_},
            ACL_FLOAT,
            distTensor.put());
    FAISS_THROW_IF_NOT_FMT(
            ret == ACL_SUCCESS, "create distTensor failed. ERROR: %d", ret);

    // subspaceMetricType: 0 = IP (输出内积表), 1 = L2 (输出 L2 距离表).
    const int64_t subspaceMetricType =
            (metric_ == faiss::METRIC_INNER_PRODUCT) ? 0 : 1;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnFaissDistIvfpqSubspaceGetWorkspaceSize(
            queryTensor.get(),
            codeBookTensor.get(),
            subspaceMetricType,
            distTensor.get(),
            &workspaceSize,
            &executor);
    FAISS_THROW_IF_NOT_FMT(
            ret == ACL_SUCCESS,
            "aclnnFaissDistIvfpqSubspaceGetWorkspaceSize failed. "
            "ERROR: %d",
            ret);

    DeviceTensor<uint8_t, 1, true> workspaceBuf(
            resources_, {(idx_t)0}, true, stream);
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        workspaceBuf = DeviceTensor<uint8_t, 1, true>(
                resources_, {(idx_t)workspaceSize}, true, stream);
        workspaceAddr = workspaceBuf.data();
    }

    ret = aclnnFaissDistIvfpqSubspace(
            workspaceAddr, workspaceSize, executor, stream);
    FAISS_THROW_IF_NOT_FMT(
            ret == ACL_SUCCESS,
            "aclnnFaissDistIvfpqSubspace failed. ERROR: %d",
            ret);
}

// L3 PQ search distance operator. Selects the IP or L2 custom op according to
// the index metric, scans PQ codes, and selects per-block topk.
void IVFPQ::runL3DistOp_(
        int batch,
        int codeBlockNum,
        size_t codeBaseSize,
        size_t labelBaseSize,
        float* queryPQ,
        uint8_t* codeBase,
        int64_t* offset,
        int64_t* baseSize,
        float* coarseBias,
        int computeTopk,
        int32_t* topk,
        uint64_t* labelBase,
        int64_t* labelOffset,
        int32_t* topkIndex,
        float* topkValue,
        uint64_t* topkIndexFinal,
        float* topkValueFinal,
        uint16_t* opFlag,
        DeviceVector<uint8_t>& workspaceDev) const {
    aclrtStream stream = resources_->getDefaultStreamCurrentDevice();

    aclTensor* queryPQTensor = nullptr;
    aclTensor* codeBaseTensor = nullptr;
    aclTensor* codeOffsetTensor = nullptr;
    aclTensor* codeSizeTensor = nullptr;
    aclTensor* coarseBiasTensor = nullptr;
    aclTensor* topkTensor = nullptr;
    aclTensor* labelBaseTensor = nullptr;
    aclTensor* labelOffsetTensor = nullptr;
    aclTensor* topkIndexTensor = nullptr;
    aclTensor* topkValueTensor = nullptr;
    aclTensor* topkLabelFinalTensor = nullptr;
    aclTensor* topkValueFinalTensor = nullptr;
    aclTensor* flagTensor = nullptr;
    auto cleanupTensors = [&]() {
        if (queryPQTensor) {
            aclDestroyTensor(queryPQTensor);
        }
        if (codeBaseTensor) {
            aclDestroyTensor(codeBaseTensor);
        }
        if (codeOffsetTensor) {
            aclDestroyTensor(codeOffsetTensor);
        }
        if (codeSizeTensor) {
            aclDestroyTensor(codeSizeTensor);
        }
        if (coarseBiasTensor) {
            aclDestroyTensor(coarseBiasTensor);
        }
        if (topkTensor) {
            aclDestroyTensor(topkTensor);
        }
        if (labelBaseTensor) {
            aclDestroyTensor(labelBaseTensor);
        }
        if (labelOffsetTensor) {
            aclDestroyTensor(labelOffsetTensor);
        }
        if (topkIndexTensor) {
            aclDestroyTensor(topkIndexTensor);
        }
        if (topkValueTensor) {
            aclDestroyTensor(topkValueTensor);
        }
        if (topkLabelFinalTensor) {
            aclDestroyTensor(topkLabelFinalTensor);
        }
        if (topkValueFinalTensor) {
            aclDestroyTensor(topkValueFinalTensor);
        }
        if (flagTensor) {
            aclDestroyTensor(flagTensor);
        }
    };

    const bool queryPQ4D = metric_ == faiss::METRIC_L2;
    const std::vector<int64_t> queryPQShape = queryPQ4D
            ? std::vector<
                      int64_t>{batch, useResidual_ ? codeBlockNum : 1, numSubQuantizers_, numSubQuantizerCodes_}
            : std::vector<int64_t>{
                      batch, numSubQuantizers_, numSubQuantizerCodes_};
    auto ret = CreateAclTensorFromDevice(
            queryPQ, queryPQShape, ACL_FLOAT, &queryPQTensor);
    if (ret != ACL_SUCCESS) {
        cleanupTensors();
        FAISS_THROW_FMT("create queryPQTensor failed. ERROR: %d", ret);
    }
    ret = CreateAclTensorFromDevice(
            codeBase,
            {static_cast<int64_t>(codeBaseSize)},
            ACL_UINT8,
            &codeBaseTensor);
    if (ret != ACL_SUCCESS) {
        cleanupTensors();
        FAISS_THROW_FMT("create codeBaseTensor failed. ERROR: %d", ret);
    }
    ret = CreateAclTensorFromDevice(
            offset, {batch, codeBlockNum}, ACL_INT64, &codeOffsetTensor);
    if (ret != ACL_SUCCESS) {
        cleanupTensors();
        FAISS_THROW_FMT("create codeOffsetTensor failed. ERROR: %d", ret);
    }
    ret = CreateAclTensorFromDevice(
            baseSize, {batch, codeBlockNum}, ACL_INT64, &codeSizeTensor);
    if (ret != ACL_SUCCESS) {
        cleanupTensors();
        FAISS_THROW_FMT("create codeSizeTensor failed. ERROR: %d", ret);
    }
    ret = CreateAclTensorFromDevice(
            coarseBias, {batch, codeBlockNum}, ACL_FLOAT, &coarseBiasTensor);
    if (ret != ACL_SUCCESS) {
        cleanupTensors();
        FAISS_THROW_FMT("create coarseBiasTensor failed. ERROR: %d", ret);
    }
    ret = CreateAclTensorFromDevice(
            topk, {computeTopk}, ACL_INT32, &topkTensor);
    if (ret != ACL_SUCCESS) {
        cleanupTensors();
        FAISS_THROW_FMT("create topkTensor failed. ERROR: %d", ret);
    }
    ret = CreateAclTensorFromDevice(
            labelBase,
            {static_cast<int64_t>(labelBaseSize)},
            ACL_UINT64,
            &labelBaseTensor);
    if (ret != ACL_SUCCESS) {
        cleanupTensors();
        FAISS_THROW_FMT("create labelBaseTensor failed. ERROR: %d", ret);
    }
    ret = CreateAclTensorFromDevice(
            labelOffset, {batch, codeBlockNum}, ACL_INT64, &labelOffsetTensor);
    if (ret != ACL_SUCCESS) {
        cleanupTensors();
        FAISS_THROW_FMT("create labelOffsetTensor failed. ERROR: %d", ret);
    }
    ret = CreateAclTensorFromDevice(
            topkIndex,
            {batch, codeBlockNum, MAX_TOPK},
            ACL_INT32,
            &topkIndexTensor);
    if (ret != ACL_SUCCESS) {
        cleanupTensors();
        FAISS_THROW_FMT("create topkIndexTensor failed. ERROR: %d", ret);
    }
    ret = CreateAclTensorFromDevice(
            topkValue,
            {batch, codeBlockNum, MAX_TOPK},
            ACL_FLOAT,
            &topkValueTensor);
    if (ret != ACL_SUCCESS) {
        cleanupTensors();
        FAISS_THROW_FMT("create topkValueTensor failed. ERROR: %d", ret);
    }
    ret = CreateAclTensorFromDevice(
            topkIndexFinal,
            {batch, MAX_TOPK},
            ACL_UINT64,
            &topkLabelFinalTensor);
    if (ret != ACL_SUCCESS) {
        cleanupTensors();
        FAISS_THROW_FMT("create topkLabelFinalTensor failed. ERROR: %d", ret);
    }
    ret = CreateAclTensorFromDevice(
            topkValueFinal,
            {batch, MAX_TOPK},
            ACL_FLOAT,
            &topkValueFinalTensor);
    if (ret != ACL_SUCCESS) {
        cleanupTensors();
        FAISS_THROW_FMT("create topkValueFinalTensor failed. ERROR: %d", ret);
    }
    ret = CreateAclTensorFromDevice(
            opFlag, {IVF_PQ_FLAG_SIZE}, ACL_UINT16, &flagTensor);
    if (ret != ACL_SUCCESS) {
        cleanupTensors();
        FAISS_THROW_FMT("create flagTensor failed. ERROR: %d", ret);
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    if (metric_ == faiss::METRIC_L2) {
        ret = aclnnFaissDistIvfpqL2GetWorkspaceSize(
                queryPQTensor,
                codeBaseTensor,
                codeOffsetTensor,
                codeSizeTensor,
                topkTensor,
                labelBaseTensor,
                labelOffsetTensor,
                topkIndexTensor,
                topkValueTensor,
                topkLabelFinalTensor,
                topkValueFinalTensor,
                flagTensor,
                &workspaceSize,
                &executor);
    } else {
        ret = aclnnFaissDistIvfpqIpGetWorkspaceSize(
                queryPQTensor,
                codeBaseTensor,
                codeOffsetTensor,
                codeSizeTensor,
                coarseBiasTensor,
                topkTensor,
                labelBaseTensor,
                labelOffsetTensor,
                topkIndexTensor,
                topkValueTensor,
                topkLabelFinalTensor,
                topkValueFinalTensor,
                flagTensor,
                &workspaceSize,
                &executor);
    }
    if (ret != ACL_SUCCESS) {
        cleanupTensors();
        const char* detail = aclGetRecentErrMsg();
        FAISS_THROW_FMT(
                "IVFPQ L3 distance GetWorkspaceSize failed. ERROR: %d, detail: %s",
                ret,
                detail == nullptr ? "<none>" : detail);
    }

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ensureDeviceVectorSize(workspaceDev, workspaceSize, stream);
        workspaceAddr = workspaceDev.data();
    }

    ret = metric_ == faiss::METRIC_L2
            ? aclnnFaissDistIvfpqL2(
                      workspaceAddr, workspaceSize, executor, stream)
            : aclnnFaissDistIvfpqIp(
                      workspaceAddr, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        cleanupTensors();
        FAISS_THROW_FMT("IVFPQ L3 distance op failed. ERROR: %d", ret);
    }

    cleanupTensors();
}

// L3 topk merge operator: aclnnFaissTopkIvfpqL3Cpu
// Merges per-block topk results into final top-k results.
void IVFPQ::runL3TopkOp_(
        uint64_t* topkIndex,
        float* topkValue,
        uint16_t* flags,
        int64_t* attrs,
        int64_t tileNum,
        int64_t batch,
        float* outdists,
        uint64_t* outlabel,
        DeviceVector<uint8_t>& workspaceDev) const {
    aclrtStream streamAicpu = ensureAicpuStream_();

    aclTensor* topkLabelsTensor = nullptr;
    aclTensor* topkDistsTensor = nullptr;
    aclTensor* opflagTensor = nullptr;
    aclTensor* attrTensor = nullptr;
    aclTensor* outdistsTensor = nullptr;
    aclTensor* outlabelsTensor = nullptr;
    auto cleanupTensors = [&]() {
        if (topkLabelsTensor) {
            aclDestroyTensor(topkLabelsTensor);
        }
        if (topkDistsTensor) {
            aclDestroyTensor(topkDistsTensor);
        }
        if (opflagTensor) {
            aclDestroyTensor(opflagTensor);
        }
        if (attrTensor) {
            aclDestroyTensor(attrTensor);
        }
        if (outdistsTensor) {
            aclDestroyTensor(outdistsTensor);
        }
        if (outlabelsTensor) {
            aclDestroyTensor(outlabelsTensor);
        }
    };

    auto ret = CreateAclTensorFromDevice(
            topkIndex,
            {tileNum, batch, MAX_TOPK},
            ACL_INT64,
            &topkLabelsTensor);
    if (ret != ACL_SUCCESS) {
        cleanupTensors();
        FAISS_THROW_FMT("create topkLabelsTensor failed. ERROR: %d", ret);
    }
    ret = CreateAclTensorFromDevice(
            topkValue, {tileNum, batch, MAX_TOPK}, ACL_FLOAT, &topkDistsTensor);
    if (ret != ACL_SUCCESS) {
        cleanupTensors();
        FAISS_THROW_FMT("create topkDistsTensor failed. ERROR: %d", ret);
    }
    ret = CreateAclTensorFromDevice(
            flags, {tileNum, 1, IVF_PQ_FLAG_SIZE}, ACL_UINT16, &opflagTensor);
    if (ret != ACL_SUCCESS) {
        cleanupTensors();
        FAISS_THROW_FMT("create opflagTensor failed. ERROR: %d", ret);
    }
    ret = CreateAclTensorFromDevice(
            attrs, {TOPK_IVFPQ_L3_ATTR_IDX_COUNT}, ACL_INT64, &attrTensor);
    if (ret != ACL_SUCCESS) {
        cleanupTensors();
        FAISS_THROW_FMT("create attrTensor failed. ERROR: %d", ret);
    }
    ret = CreateAclTensorFromDevice(
            outdists, {batch, MAX_TOPK}, ACL_FLOAT, &outdistsTensor);
    if (ret != ACL_SUCCESS) {
        cleanupTensors();
        FAISS_THROW_FMT("create outdistsTensor failed. ERROR: %d", ret);
    }
    ret = CreateAclTensorFromDevice(
            outlabel, {batch, MAX_TOPK}, ACL_INT64, &outlabelsTensor);
    if (ret != ACL_SUCCESS) {
        cleanupTensors();
        FAISS_THROW_FMT("create outlabelsTensor failed. ERROR: %d", ret);
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnFaissTopkIvfpqL3CpuGetWorkspaceSize(
            topkLabelsTensor,
            topkDistsTensor,
            opflagTensor,
            attrTensor,
            outdistsTensor,
            outlabelsTensor,
            &workspaceSize,
            &executor);
    if (ret != ACL_SUCCESS) {
        cleanupTensors();
        FAISS_THROW_FMT(
                "aclnnFaissTopkIvfpqL3CpuGetWorkspaceSize failed. ERROR: %d",
                ret);
    }

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ensureDeviceVectorSize(workspaceDev, workspaceSize, streamAicpu);
        workspaceAddr = workspaceDev.data();
    }

    ret = aclnnFaissTopkIvfpqL3Cpu(
            workspaceAddr, workspaceSize, executor, streamAicpu);
    if (ret != ACL_SUCCESS) {
        cleanupTensors();
        FAISS_THROW_FMT("aclnnFaissTopkIvfpqL3Cpu failed. ERROR: %d", ret);
    }

    cleanupTensors();
}

} // namespace npu
} // namespace faiss
