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

#include <faiss/npu/NpuIndexIVFRaBitQ.h>

#include <faiss/IndexFlat.h>
#include <faiss/VectorTransform.h>
#include <faiss/clone_index.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/FaissException.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/impl/RaBitQuantizer.h>
#include <faiss/invlists/InvertedLists.h>
#include <faiss/npu/StandardNpuResources.h>
#include <faiss/npu/impl/IndexUtils.h>
#include <faiss/npu/utils/AclTensorUtils.h>
#include <faiss/npu/utils/DeviceTensor.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/Float16.h>
#include <faiss/npu/utils/GemmUtils.h>
#include <faiss/npu/utils/MathUtils.h>
#include <faiss/npu/utils/NpuKmeans.h>
#include <faiss/npu/utils/NpuSocInfo.h>
#include <faiss/npu/utils/RaBitQOpApi.h>
#include <faiss/utils/Heap.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/ordered_key_value.h>
#include <faiss/utils/random.h>
#include <faiss/utils/utils.h>

#include "aclnnop/aclnn_add.h"
#include "aclnnop/aclnn_expand.h"
#include "aclnnop/aclnn_mm.h"
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_topk.h"

#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace faiss {
namespace npu {

namespace {

NpuIndexIVFRaBitQConfig withDevices(NpuIndexIVFRaBitQConfig config) {
    if (config.deviceList.empty()) {
        config.deviceList.push_back(config.device);
    } else {
        config.device = config.deviceList.front();
    }
    return config;
}

void gemmRotate(
        idx_t n,
        int d,
        const float* x,
        const float* matrix,
        float* out) {
    // out = x * matrix^T if matrix is row-major d x d storing rows of P.
    // IndexSDK stores orthogonalMatrix as d*d row-major acting as x @ P.
    for (idx_t i = 0; i < n; ++i) {
        for (int j = 0; j < d; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < d; ++k) {
                acc += x[i * d + k] * matrix[k * d + j];
            }
            out[i * d + j] = acc;
        }
    }
}

int aivCoreCount() {
    int n = NpuSocInfo::getInstance().getCoreNum();
    FAISS_THROW_IF_NOT_MSG(n > 0, "NPU vector core count is unavailable");
    return n;
}

void runAclnnOp(
        NpuResources* resources,
        aclrtStream stream,
        const std::function<aclnnStatus(uint64_t*, aclOpExecutor**)>& getWs,
        const std::function<
                aclnnStatus(void*, uint64_t, aclOpExecutor*, aclrtStream)>&
                exec) {
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = getWs(&workspaceSize, &executor);
    FAISS_THROW_IF_NOT_FMT(
            ret == ACL_SUCCESS,
            "RaBitQ GetWorkspaceSize failed. ERROR: %d",
            ret);
    void* workspaceAddr = nullptr;
    std::unique_ptr<DeviceTensor<uint8_t, 1, true>> workspace;
    if (workspaceSize > 0) {
        workspace.reset(new DeviceTensor<uint8_t, 1, true>(
                resources, {(idx_t)workspaceSize}, false, stream));
        workspaceAddr = workspace->data();
    }
    ret = exec(workspaceAddr, workspaceSize, executor, stream);
    FAISS_THROW_IF_NOT_FMT(
            ret == ACL_SUCCESS, "RaBitQ op execution failed. ERROR: %d", ret);
    ACL_VERIFY(aclrtSynchronizeStream(stream));
}

bool runAclnnOpNoThrow(
        NpuResources* resources,
        aclrtStream stream,
        const std::function<aclnnStatus(uint64_t*, aclOpExecutor**)>& getWs,
        const std::function<
                aclnnStatus(void*, uint64_t, aclOpExecutor*, aclrtStream)>&
                exec,
        std::string* err) {
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = getWs(&workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        if (err) {
            *err = "GetWorkspaceSize " + std::to_string(ret);
        }
        return false;
    }
    void* workspaceAddr = nullptr;
    std::unique_ptr<DeviceTensor<uint8_t, 1, true>> workspace;
    if (workspaceSize > 0) {
        workspace.reset(new DeviceTensor<uint8_t, 1, true>(
                resources, {(idx_t)workspaceSize}, false, stream));
        workspaceAddr = workspace->data();
    }
    ret = exec(workspaceAddr, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        if (err) {
            *err = "exec " + std::to_string(ret);
        }
        return false;
    }
    aclError se = aclrtSynchronizeStream(stream);
    if (se != ACL_SUCCESS) {
        if (err) {
            *err = "sync " + std::to_string(se);
        }
        return false;
    }
    return true;
}

bool rabitqProfileOn() {
    const char* env = std::getenv("FAISS_NPU_RABITQ_PROFILE");
    return env && env[0] == '1';
}

constexpr size_t kRabitqMinDeviceEncode = 2048;
constexpr idx_t kRabitqAssignBatch = 8192;
constexpr idx_t kRabitqNpuKmeansMinNlist = 64;

// Distance-kernel filter_attrs layout: [mode, bitmapPtr, aux0, aux1, negate].
constexpr int64_t kRabitqFilterNone = 0;
constexpr int64_t kRabitqFilterRange = 1;
constexpr int64_t kRabitqFilterBitmap = 3;

aclTensor* makeMmTensor(
        const std::vector<int64_t>& shape,
        const std::vector<int64_t>& strides,
        void* data) {
    aclTensor* t = aclCreateTensor(
            shape.data(),
            static_cast<int64_t>(shape.size()),
            ACL_FLOAT,
            strides.data(),
            0,
            ACL_FORMAT_ND,
            shape.data(),
            static_cast<int64_t>(shape.size()),
            data);
    FAISS_THROW_IF_NOT_MSG(t != nullptr, "aclCreateTensor failed for aclnnMm");
    return t;
}

/// C[n,m] = A[n,k] @ B[k,m]. A/B may already be on device.
bool runDeviceMm(
        aclrtStream stream,
        int64_t n,
        int64_t k,
        int64_t m,
        float* aDev,
        const std::vector<int64_t>& aStrides,
        float* bDev,
        const std::vector<int64_t>& bStrides,
        float* cDev,
        std::unique_ptr<DeviceTensor<uint8_t, 1, true>>& workspaceSlot,
        NpuResources* res) {
    AclTensorGuard aT(makeMmTensor({n, k}, aStrides, aDev));
    AclTensorGuard bT(makeMmTensor({k, m}, bStrides, bDev));
    AclTensorGuard cT(makeMmTensor({n, m}, {m, 1}, cDev));
    int8_t cubeMathType = 0; // keep FP32; 1 allows HF32 and hurts RaBitQ recall
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    if (aclnnMmGetWorkspaceSize(
                aT.get(),
                bT.get(),
                cT.get(),
                cubeMathType,
                &workspaceSize,
                &executor) != ACL_SUCCESS) {
        return false;
    }
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        const idx_t need = static_cast<idx_t>(workspaceSize);
        if (!workspaceSlot || workspaceSlot->numElements() < need) {
            workspaceSlot.reset(new DeviceTensor<uint8_t, 1, true>(
                    res, std::initializer_list<idx_t>{need}, false, stream));
        }
        workspace = workspaceSlot->data();
    }
    if (aclnnMm(workspace, workspaceSize, executor, stream) != ACL_SUCCESS) {
        return false;
    }
    return true;
}

class AclScalarGuard {
   public:
    explicit AclScalarGuard(float v) {
        value_ = v;
        scalar_ = aclCreateScalar(&value_, ACL_FLOAT);
    }
    ~AclScalarGuard() {
        if (scalar_) {
            aclDestroyScalar(scalar_);
        }
    }
    AclScalarGuard(const AclScalarGuard&) = delete;
    AclScalarGuard& operator=(const AclScalarGuard&) = delete;
    aclScalar* get() const {
        return scalar_;
    }

   private:
    float value_ = 0.0f;
    aclScalar* scalar_ = nullptr;
};

bool ensureWorkspace(
        std::unique_ptr<DeviceTensor<uint8_t, 1, true>>& workspaceSlot,
        NpuResources* res,
        uint64_t workspaceSize,
        aclrtStream stream,
        void** workspaceOut) {
    *workspaceOut = nullptr;
    if (workspaceSize == 0) {
        return true;
    }
    const idx_t need = static_cast<idx_t>(workspaceSize);
    if (!workspaceSlot || workspaceSlot->numElements() < need) {
        workspaceSlot.reset(new DeviceTensor<uint8_t, 1, true>(
                res, std::initializer_list<idx_t>{need}, false, stream));
    }
    *workspaceOut = workspaceSlot->data();
    return *workspaceOut != nullptr;
}

template <typename T, int Dim>
void ensureScratchTensor(
        std::unique_ptr<DeviceTensor<T, Dim, true>>& slot,
        NpuResources* res,
        std::initializer_list<idx_t> shape,
        aclrtStream stream,
        bool temporary = false) {
    idx_t need = 1;
    for (idx_t extent : shape) {
        need *= extent;
    }
    if (!slot || slot->numElements() < need) {
        // Free the old block before allocating. Temporary blocks must be
        // released from the top of the pool.
        slot.reset();
        slot.reset(
                new DeviceTensor<T, Dim, true>(res, shape, temporary, stream));
    }
}

/// selfRef *= scale (in-place).
bool runDeviceInplaceMuls(
        aclrtStream stream,
        int64_t n,
        int64_t m,
        float* selfDev,
        float scale,
        std::unique_ptr<DeviceTensor<uint8_t, 1, true>>& workspaceSlot,
        NpuResources* res) {
    AclTensorGuard selfT(makeMmTensor({n, m}, {m, 1}, selfDev));
    AclScalarGuard scaleS(scale);
    if (!selfT.get() || !scaleS.get()) {
        return false;
    }
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    if (aclnnInplaceMulsGetWorkspaceSize(
                selfT.get(), scaleS.get(), &workspaceSize, &executor) !=
        ACL_SUCCESS) {
        return false;
    }
    void* workspace = nullptr;
    if (!ensureWorkspace(
                workspaceSlot, res, workspaceSize, stream, &workspace)) {
        return false;
    }
    return aclnnInplaceMuls(workspace, workspaceSize, executor, stream) ==
            ACL_SUCCESS;
}

/// out = self + alpha * other (out-of-place, supports broadcast).
bool runDeviceAdd(
        aclrtStream stream,
        int64_t n,
        int64_t m,
        float* selfDev,
        const std::vector<int64_t>& otherShape,
        const std::vector<int64_t>& otherStrides,
        float* otherDev,
        float alpha,
        float* outDev,
        std::unique_ptr<DeviceTensor<uint8_t, 1, true>>& workspaceSlot,
        NpuResources* res) {
    AclTensorGuard selfT(makeMmTensor({n, m}, {m, 1}, selfDev));
    AclTensorGuard otherT(makeMmTensor(otherShape, otherStrides, otherDev));
    AclTensorGuard outT(makeMmTensor({n, m}, {m, 1}, outDev));
    AclScalarGuard alphaS(alpha);
    if (!selfT.get() || !otherT.get() || !outT.get() || !alphaS.get()) {
        return false;
    }
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    if (aclnnAddGetWorkspaceSize(
                selfT.get(),
                otherT.get(),
                alphaS.get(),
                outT.get(),
                &workspaceSize,
                &executor) != ACL_SUCCESS) {
        return false;
    }
    void* workspace = nullptr;
    if (!ensureWorkspace(
                workspaceSlot, res, workspaceSize, stream, &workspace)) {
        return false;
    }
    return aclnnAdd(workspace, workspaceSize, executor, stream) == ACL_SUCCESS;
}

/// Expand srcDev (viewed as srcShape) into dst [n, m].
bool runDeviceExpand(
        aclrtStream stream,
        const std::vector<int64_t>& srcShape,
        const std::vector<int64_t>& srcStrides,
        float* srcDev,
        int64_t n,
        int64_t m,
        float* dstDev,
        std::unique_ptr<DeviceTensor<uint8_t, 1, true>>& workspaceSlot,
        NpuResources* res) {
    AclTensorGuard srcT(makeMmTensor(srcShape, srcStrides, srcDev));
    AclTensorGuard dstT(makeMmTensor({n, m}, {m, 1}, dstDev));
    const int64_t sizeVals[2] = {n, m};
    aclIntArray* sizeArr = aclCreateIntArray(sizeVals, 2);
    if (!srcT.get() || !dstT.get() || !sizeArr) {
        if (sizeArr) {
            aclDestroyIntArray(sizeArr);
        }
        return false;
    }
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    const aclnnStatus gs = aclnnExpandGetWorkspaceSize(
            srcT.get(), sizeArr, dstT.get(), &workspaceSize, &executor);
    aclDestroyIntArray(sizeArr);
    if (gs != ACL_SUCCESS) {
        return false;
    }
    void* workspace = nullptr;
    if (!ensureWorkspace(
                workspaceSlot, res, workspaceSize, stream, &workspace)) {
        return false;
    }
    return aclnnExpand(workspace, workspaceSize, executor, stream) ==
            ACL_SUCCESS;
}

/// Form L2 = ||q||^2 + ||c||^2 - 2 IP in-place on ipDev [n, m].
/// expandScratchDev is a same-shaped workspace (not aliased with ipDev).
bool runDeviceIpToL2(
        aclrtStream stream,
        int64_t n,
        int64_t m,
        float* ipDev,
        float* qNormDev,
        float* cNormDev,
        float* expandScratchDev,
        std::unique_ptr<DeviceTensor<uint8_t, 1, true>>& workspaceSlot,
        NpuResources* res) {
    if (!runDeviceInplaceMuls(stream, n, m, ipDev, -2.0f, workspaceSlot, res)) {
        return false;
    }
    // expand ||q||^2 [n,1] -> scratch, then scratch = (-2 IP) + ||q||^2
    if (!runDeviceExpand(
                stream,
                {n, 1},
                {1, 1},
                qNormDev,
                n,
                m,
                expandScratchDev,
                workspaceSlot,
                res)) {
        return false;
    }
    if (!runDeviceAdd(
                stream,
                n,
                m,
                ipDev,
                {n, m},
                {m, 1},
                expandScratchDev,
                1.0f,
                expandScratchDev,
                workspaceSlot,
                res)) {
        return false;
    }
    // expand ||c||^2 [1,m] into ipDev (safe: -2 IP no longer needed alone)
    if (!runDeviceExpand(
                stream,
                {1, m},
                {m, 1},
                cNormDev,
                n,
                m,
                ipDev,
                workspaceSlot,
                res)) {
        return false;
    }
    // ipDev = (-2 IP + ||q||^2) + ||c||^2
    if (!runDeviceAdd(
                stream,
                n,
                m,
                expandScratchDev,
                {n, m},
                {m, 1},
                ipDev,
                1.0f,
                ipDev,
                workspaceSlot,
                res)) {
        return false;
    }
    return true;
}

/// Per-row top-k on [n, m] → values/indices [n, k]. Indices are int64.
/// largest=false → min (L2); largest=true → max (IP).
bool runDeviceTopk(
        aclrtStream stream,
        int64_t n,
        int64_t m,
        int64_t k,
        bool largest,
        float* selfDev,
        float* valuesDev,
        int64_t* indicesDev,
        std::unique_ptr<DeviceTensor<uint8_t, 1, true>>& workspaceSlot,
        NpuResources* res) {
    AclTensorGuard selfT(makeMmTensor({n, m}, {m, 1}, selfDev));
    AclTensorGuard valuesT(makeMmTensor({n, k}, {k, 1}, valuesDev));
    const int64_t idxShape[2] = {n, k};
    const int64_t idxStrides[2] = {k, 1};
    aclTensor* idxRaw = aclCreateTensor(
            idxShape,
            2,
            ACL_INT64,
            idxStrides,
            0,
            ACL_FORMAT_ND,
            idxShape,
            2,
            indicesDev);
    AclTensorGuard indicesT(idxRaw);
    if (!selfT.get() || !valuesT.get() || !indicesT.get()) {
        return false;
    }
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    if (aclnnTopkGetWorkspaceSize(
                selfT.get(),
                k,
                /*dim=*/1,
                largest,
                /*sorted=*/true,
                valuesT.get(),
                indicesT.get(),
                &workspaceSize,
                &executor) != ACL_SUCCESS) {
        return false;
    }
    void* workspace = nullptr;
    if (!ensureWorkspace(
                workspaceSlot, res, workspaceSize, stream, &workspace)) {
        return false;
    }
    return aclnnTopk(workspace, workspaceSize, executor, stream) == ACL_SUCCESS;
}

struct PreparedIdFilter {
    bool supported = true;
    int64_t mode = kRabitqFilterNone;
    int64_t aux0 = 0;
    int64_t aux1 = 0;
    int64_t negate = 0;
    const uint8_t* hostBitmap = nullptr;
    size_t bitmapBytes = 0;
    /// Host pointer for AICPU topk (may alias hostBitmap / sorted ids).
    int64_t hostSelPtr = 0;
};

PreparedIdFilter prepareIdFilter(const IDSelector* sel, idx_t ntotalHint) {
    PreparedIdFilter out;
    if (!sel) {
        return out;
    }
    if (auto* n = dynamic_cast<const IDSelectorNot*>(sel)) {
        out = prepareIdFilter(n->sel, ntotalHint);
        if (out.supported) {
            out.negate ^= 1;
        }
        return out;
    }
    if (auto* r = dynamic_cast<const IDSelectorRange*>(sel)) {
        out.mode = kRabitqFilterRange;
        out.aux0 = r->imin;
        out.aux1 = r->imax;
        return out;
    }
    if (auto* b = dynamic_cast<const IDSelectorBitmap*>(sel)) {
        out.mode = kRabitqFilterBitmap;
        out.aux0 = static_cast<int64_t>(b->n);
        out.hostBitmap = b->bitmap;
        out.bitmapBytes = (b->n + 7) / 8;
        out.hostSelPtr =
                static_cast<int64_t>(reinterpret_cast<uintptr_t>(b->bitmap));
        return out;
    }
    if (dynamic_cast<const IDSelectorRoaring*>(sel)) {
        if (ntotalHint > 0) {
            out.mode = kRabitqFilterBitmap;
            out.aux0 = ntotalHint;
            out.bitmapBytes = (static_cast<size_t>(ntotalHint) + 7) / 8;
            return out; // caller fills bitmap via is_member
        }
        out.supported = false;
        return out;
    }
    // Dense bitmap materialization for Array/Batch when id space is bounded.
    if (ntotalHint > 0) {
        if (dynamic_cast<const IDSelectorArray*>(sel) ||
            dynamic_cast<const IDSelectorBatch*>(sel) ||
            dynamic_cast<const IDSelectorAll*>(sel)) {
            out.mode = kRabitqFilterBitmap;
            out.aux0 = ntotalHint;
            out.bitmapBytes = (static_cast<size_t>(ntotalHint) + 7) / 8;
            return out; // caller fills bitmap bytes
        }
    }
    out.supported = false;
    return out;
}

bool idPassesPreparedFilter(const PreparedIdFilter& f, idx_t id) {
    if (!f.supported || f.mode == kRabitqFilterNone) {
        return true;
    }
    bool selected = true;
    if (f.mode == kRabitqFilterRange) {
        selected = id >= f.aux0 && id < f.aux1;
    } else if (f.mode == kRabitqFilterBitmap) {
        selected = false;
        if (f.hostBitmap && id >= 0 && id < f.aux0) {
            const uint8_t val = f.hostBitmap[static_cast<size_t>(id) >> 3];
            selected = (val &
                        static_cast<uint8_t>(
                                1U << (static_cast<uint32_t>(id) & 7U))) != 0;
        }
    }
    return f.negate ? !selected : selected;
}

void fillBitmapFromSelector(
        const IDSelector* sel,
        idx_t ntotalHint,
        std::vector<uint8_t>& bitmap) {
    bitmap.assign((static_cast<size_t>(ntotalHint) + 7) / 8, 0);
    for (idx_t id = 0; id < ntotalHint; ++id) {
        if (sel->is_member(id)) {
            bitmap[static_cast<size_t>(id) >> 3] |=
                    static_cast<uint8_t>(1u << (id & 7));
        }
    }
}

constexpr int64_t kTopkAttrCount = 11;
constexpr int64_t kRabitqBurstLen = 64;

struct DistJob {
    uint32_t queryId = 0;
    uint32_t listId = 0;
    uint32_t actualSize = 0;
    uint64_t codeOffset = 0;
    uint64_t factorOffset = 0;
    int64_t idsPtr = 0;
    float centroidL2 = 0.0f;
};

void addListWithBurstSkip(
        size_t k,
        float* simi,
        idx_t* idxi,
        const float* distRow,
        const float* minRow,
        const idx_t* ids,
        size_t actualSize,
        bool maximize,
        const PreparedIdFilter* filter) {
    // Mirror AICPU FaissTopkIvfRabitqFp32 ComputeQuery: skip a burst of 64 when
    // the burst minimum/maximum cannot beat the current heap root.
    size_t idx = 0;
    const size_t burstSize = actualSize / static_cast<size_t>(kRabitqBurstLen);
    auto better = [&](float heapRoot, float cand) {
        return maximize ? (cand > heapRoot) : (cand < heapRoot);
    };
    auto keep = [&](idx_t id) {
        return filter == nullptr || idPassesPreparedFilter(*filter, id);
    };
    for (size_t b = 0; b < burstSize; ++b) {
        // Kernel packs per-burst extrema at even slots (min for L2, max for
        // IP).
        const float bound = minRow[b * 2];
        if (!better(simi[0], bound)) {
            idx += static_cast<size_t>(kRabitqBurstLen);
            continue;
        }
        for (size_t j = 0;
             j < static_cast<size_t>(kRabitqBurstLen) && idx < actualSize;
             ++j, ++idx) {
            const float ip = distRow[idx];
            if (keep(ids[idx]) && better(simi[0], ip)) {
                if (maximize) {
                    heap_replace_top<CMin<float, idx_t>>(
                            k, simi, idxi, ip, ids[idx]);
                } else {
                    heap_replace_top<CMax<float, idx_t>>(
                            k, simi, idxi, ip, ids[idx]);
                }
            }
        }
    }
    while (idx < actualSize) {
        const float ip = distRow[idx];
        if (keep(ids[idx]) && better(simi[0], ip)) {
            if (maximize) {
                heap_replace_top<CMin<float, idx_t>>(
                        k, simi, idxi, ip, ids[idx]);
            } else {
                heap_replace_top<CMax<float, idx_t>>(
                        k, simi, idxi, ip, ids[idx]);
            }
        }
        ++idx;
    }
}

void addChunkToHeapsOmp(
        const DistJob* jobs,
        size_t nThis,
        idx_t nQueries,
        idx_t padLen,
        idx_t minWidth,
        int k,
        const float* distHost,
        const float* minHost,
        const IVFRaBitQ& lists,
        float* heapVals,
        idx_t* heapIds,
        bool maximize,
        const PreparedIdFilter* filter) {
    std::vector<std::vector<size_t>> byQuery(static_cast<size_t>(nQueries));
    for (size_t i = 0; i < nThis; ++i) {
        const uint32_t qi = jobs[i].queryId;
        if (qi < static_cast<uint32_t>(nQueries)) {
            byQuery[qi].push_back(i);
        }
    }
#pragma omp parallel for schedule(dynamic)
    for (idx_t qi = 0; qi < nQueries; ++qi) {
        float* simi = heapVals + static_cast<size_t>(qi) * k;
        idx_t* idxi = heapIds + static_cast<size_t>(qi) * k;
        for (size_t i : byQuery[static_cast<size_t>(qi)]) {
            const DistJob& job = jobs[i];
            const auto& hostList = lists.hostList(job.listId);
            if (minHost) {
                addListWithBurstSkip(
                        static_cast<size_t>(k),
                        simi,
                        idxi,
                        distHost + i * static_cast<size_t>(padLen),
                        minHost + i * static_cast<size_t>(minWidth),
                        hostList.ids.data(),
                        job.actualSize,
                        maximize,
                        filter);
            } else if (maximize) {
                minheap_addn(
                        static_cast<size_t>(k),
                        simi,
                        idxi,
                        distHost + i * static_cast<size_t>(padLen),
                        hostList.ids.data(),
                        job.actualSize);
            } else {
                maxheap_addn(
                        static_cast<size_t>(k),
                        simi,
                        idxi,
                        distHost + i * static_cast<size_t>(padLen),
                        hostList.ids.data(),
                        job.actualSize);
            }
        }
    }
}

void addCompactHeapsOmp(
        const DistJob* jobs,
        size_t nThis,
        idx_t nQueries,
        int k,
        int stride,
        const float* distHost,
        const idx_t* localIdHost,
        const IVFRaBitQ& lists,
        float* heapVals,
        idx_t* heapIds,
        bool maximize,
        const PreparedIdFilter* filter) {
    std::vector<std::vector<size_t>> byQuery(static_cast<size_t>(nQueries));
    for (size_t i = 0; i < nThis; ++i) {
        const uint32_t qi = jobs[i].queryId;
        if (qi < static_cast<uint32_t>(nQueries)) {
            byQuery[qi].push_back(i);
        }
    }
#pragma omp parallel for schedule(dynamic)
    for (idx_t qi = 0; qi < nQueries; ++qi) {
        float* simi = heapVals + static_cast<size_t>(qi) * k;
        idx_t* idxi = heapIds + static_cast<size_t>(qi) * k;
        for (size_t i : byQuery[static_cast<size_t>(qi)]) {
            const float* rowDis = distHost + i * static_cast<size_t>(stride);
            const idx_t* rowLocal =
                    localIdHost + i * static_cast<size_t>(stride);
            const auto& hostIds =
                    lists.hostList(static_cast<idx_t>(jobs[i].listId)).ids;
            std::vector<float> keepDis;
            std::vector<idx_t> keepId;
            keepDis.reserve(static_cast<size_t>(k));
            keepId.reserve(static_cast<size_t>(k));
            for (int j = 0; j < k; ++j) {
                const idx_t local = rowLocal[j];
                if (local < 0 || static_cast<size_t>(local) >= hostIds.size()) {
                    continue;
                }
                const idx_t id = hostIds[static_cast<size_t>(local)];
                if (id < 0) {
                    continue;
                }
                if (filter && !idPassesPreparedFilter(*filter, id)) {
                    continue;
                }
                keepDis.push_back(rowDis[j]);
                keepId.push_back(id);
            }
            if (keepDis.empty()) {
                continue;
            }
            if (maximize) {
                minheap_addn(
                        static_cast<size_t>(k),
                        simi,
                        idxi,
                        keepDis.data(),
                        keepId.data(),
                        keepDis.size());
            } else {
                maxheap_addn(
                        static_cast<size_t>(k),
                        simi,
                        idxi,
                        keepDis.data(),
                        keepId.data(),
                        keepDis.size());
            }
        }
    }
}

size_t nextJobChunkEnd(
        const std::vector<DistJob>& jobs,
        size_t begin,
        size_t limit) {
    size_t end = std::min(begin + limit, jobs.size());
    if (end < jobs.size() && end > begin &&
        jobs[end].queryId == jobs[end - 1].queryId) {
        const uint32_t q = jobs[end].queryId;
        while (end > begin && jobs[end - 1].queryId == q) {
            --end;
        }
        if (end == begin) {
            while (end < jobs.size() && jobs[end].queryId == q) {
                ++end;
            }
        }
    }
    return end;
}

double nowSec() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch())
            .count();
}

/// Persistent thread pinned to one Ascend device. Avoids paying
/// aclrtSetDevice (~100ms+) on every multi-shard search when the main
/// thread flips DeviceScope across cards.
struct BoundDeviceWorker {
    int device = -1;
    std::mutex mu;
    std::condition_variable cv;
    std::function<void()> job;
    bool hasJob = false;
    bool done = true;
    bool stop = false;
    std::exception_ptr err;
    std::thread th;

    explicit BoundDeviceWorker(int deviceIn) : device(deviceIn) {
        th = std::thread([this]() {
            // Dedicated thread. Set the device here and reset it on the way
            // out. Do not restore another device after reset: this thread is
            // exiting, and a leftover context corrupts the heap at finalize.
            setCurrentDevice(device);
            // Touch the default stream once so later scans are warm.
            (void)getCurrentDevice();
            std::unique_lock<std::mutex> lk(mu);
            while (true) {
                cv.wait(lk, [&]() { return stop || hasJob; });
                if (!hasJob) {
                    break;
                }
                auto fn = std::move(job);
                job = nullptr;
                hasJob = false;
                done = false;
                err = nullptr;
                lk.unlock();
                try {
                    fn();
                } catch (...) {
                    err = std::current_exception();
                }
                lk.lock();
                done = true;
                cv.notify_all();
            }
            lk.unlock();
            (void)aclrtResetDevice(device);
        });
    }

    BoundDeviceWorker(const BoundDeviceWorker&) = delete;
    BoundDeviceWorker& operator=(const BoundDeviceWorker&) = delete;

    ~BoundDeviceWorker() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        if (th.joinable()) {
            th.join();
        }
    }

    void submit(std::function<void()> fn) {
        std::lock_guard<std::mutex> lk(mu);
        FAISS_THROW_IF_NOT_MSG(done && !hasJob, "BoundDeviceWorker busy");
        job = std::move(fn);
        hasJob = true;
        done = false;
        err = nullptr;
        cv.notify_all();
    }

    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&]() { return done; });
        if (err) {
            std::rethrow_exception(err);
        }
    }
};

} // namespace

struct NpuIndexIVFRaBitQ::SearchScratch {
    int device = -1;
    idx_t capJobs = 0;
    idx_t capPad = 0;
    idx_t capN = 0;
    idx_t capLutCols = 0;
    idx_t capK = 0;
    std::unique_ptr<DeviceTensor<float, 2, true>> distDev;
    std::unique_ptr<DeviceTensor<float, 2, true>> minDev;
    std::unique_ptr<DeviceTensor<uint16_t, 2, true>> flagDev;
    std::unique_ptr<DeviceTensor<uint32_t, 1, true>> queryIdDev;
    std::unique_ptr<DeviceTensor<uint32_t, 1, true>> listIdDev;
    std::unique_ptr<DeviceTensor<float, 1, true>> centroidL2Dev;
    std::unique_ptr<DeviceTensor<uint64_t, 1, true>> codeOffDev;
    std::unique_ptr<DeviceTensor<uint32_t, 1, true>> actualDev;
    std::unique_ptr<DeviceTensor<uint64_t, 1, true>> l2OffDev;
    std::unique_ptr<DeviceTensor<uint64_t, 1, true>> l1OffDev;
    std::unique_ptr<DeviceTensor<int64_t, 1, true>> idsPtrDev;
    std::unique_ptr<DeviceTensor<int64_t, 1, true>> filterDev;
    std::unique_ptr<DeviceTensor<int64_t, 1, true>> attrDev;
    std::unique_ptr<DeviceTensor<int64_t, 1, true>> blocknumsDev;
    std::unique_ptr<DeviceTensor<float, 2, true>> topkDistDev;
    std::unique_ptr<DeviceTensor<idx_t, 2, true>> topkLabDev;
    std::unique_ptr<DeviceTensor<idx_t, 2, true>> listTopkIdDev;
    std::unique_ptr<DeviceTensor<float, 2, true>> queryLutDev;
    std::unique_ptr<DeviceTensor<float, 1, true>> queryL2Dev;
    std::unique_ptr<DeviceTensor<float, 2, true>> queryDev;
    std::unique_ptr<DeviceTensor<float, 2, true>> coarseIpDev;
    std::unique_ptr<DeviceTensor<float, 2, true>> coarseExpandDev;
    std::unique_ptr<DeviceTensor<float, 2, true>> coarseTopkValDev;
    std::unique_ptr<DeviceTensor<int64_t, 2, true>> coarseTopkIdxDev;
    std::unique_ptr<DeviceTensor<uint8_t, 1, true>> mmWsDev;
    std::unique_ptr<DeviceTensor<uint8_t, 1, true>> bitmapDev;
    std::unique_ptr<DeviceTensor<uint8_t, 1, true>> jobMetaDev;
    aclrtStream auxStream = nullptr;
    bool queryLutReady = false;
    bool queryL2Ready = false;

    /// Destroy the auxiliary stream. Caller must already be on `device`.
    void releaseStream() {
        if (!auxStream) {
            return;
        }
        (void)aclrtSynchronizeStream(auxStream);
        (void)aclrtDestroyStream(auxStream);
        auxStream = nullptr;
    }

    /// Free all device tensors and the aux stream. Caller must already be on
    /// `device`. Marks device=-1 so a later destructor is a host-only no-op.
    void releaseDeviceResources() {
        distDev.reset();
        minDev.reset();
        flagDev.reset();
        queryIdDev.reset();
        listIdDev.reset();
        centroidL2Dev.reset();
        codeOffDev.reset();
        actualDev.reset();
        l2OffDev.reset();
        l1OffDev.reset();
        idsPtrDev.reset();
        filterDev.reset();
        attrDev.reset();
        blocknumsDev.reset();
        topkDistDev.reset();
        topkLabDev.reset();
        listTopkIdDev.reset();
        queryLutDev.reset();
        queryL2Dev.reset();
        queryDev.reset();
        coarseIpDev.reset();
        coarseExpandDev.reset();
        coarseTopkValDev.reset();
        coarseTopkIdxDev.reset();
        mmWsDev.reset();
        bitmapDev.reset();
        jobMetaDev.reset();
        releaseStream();
        device = -1;
    }

    ~SearchScratch() {
        if (device < 0) {
            return;
        }
        DeviceScope scope(device);
        releaseDeviceResources();
    }
};

struct NpuIndexIVFRaBitQ::DeviceWorkerMap {
    std::mutex mu;
    std::unordered_map<int, std::unique_ptr<BoundDeviceWorker>> byDevice;
};

void NpuIndexIVFRaBitQ::shutdownSearchWorkers_() {
    if (deviceWorkers_) {
        std::vector<BoundDeviceWorker*> workers;
        {
            std::lock_guard<std::mutex> lk(deviceWorkers_->mu);
            workers.reserve(deviceWorkers_->byDevice.size());
            for (auto& kv : deviceWorkers_->byDevice) {
                if (kv.second) {
                    workers.push_back(kv.second.get());
                }
            }
        }
        for (BoundDeviceWorker* worker : workers) {
            SearchScratch* scratch = nullptr;
            auto it = searchScratchByDevice_.find(worker->device);
            if (it != searchScratchByDevice_.end()) {
                scratch = it->second.get();
            }
            worker->submit([scratch]() {
                if (scratch) {
                    // Free tensors on the bound device before ResetDevice;
                    // freeing them later from the main thread corrupts ACL.
                    scratch->releaseDeviceResources();
                }
            });
        }
        for (BoundDeviceWorker* worker : workers) {
            worker->wait();
        }
        // Join after the release jobs so each thread resets its own device.
        deviceWorkers_.reset();
    }
    searchScratchByDevice_.clear();
}

NpuIndexIVFRaBitQ::~NpuIndexIVFRaBitQ() {
    shutdownSearchWorkers_();
}

void NpuIndexIVFRaBitQ::initConfig_(NpuIndexIVFRaBitQConfig config) {
    rabitqConfig_ = config;
    if (rabitqConfig_.deviceList.empty()) {
        rabitqConfig_.deviceList.push_back(rabitqConfig_.device);
    } else {
        rabitqConfig_.device = rabitqConfig_.deviceList.front();
    }
    devices_.assign(
            rabitqConfig_.deviceList.begin(), rabitqConfig_.deviceList.end());
    FAISS_THROW_IF_NOT_MSG(
            metric_type == faiss::METRIC_L2 ||
                    metric_type == faiss::METRIC_INNER_PRODUCT,
            "NpuIndexIVFRaBitQ supports METRIC_L2 and METRIC_INNER_PRODUCT");
    FAISS_THROW_IF_NOT(nlist > 0);
    FAISS_THROW_IF_NOT(d > 0);
    FAISS_THROW_IF_NOT_MSG(
            d == 128, "NpuIndexIVFRaBitQ only supports d == 128");
}

void NpuIndexIVFRaBitQ::initializeShards_() {
    deviceShards_.clear();
    deviceShards_.reserve(devices_.size());
    std::unordered_set<int> seenDevices;
    for (size_t i = 0; i < devices_.size(); ++i) {
        FAISS_THROW_IF_NOT_MSG(
                seenDevices.insert(devices_[i]).second,
                "deviceList contains a duplicate device");
        DeviceShard shard;
        shard.device = devices_[i];
        if (i == 0) {
            shard.resources = resources_;
        } else {
            shard.resources = resources_;
        }
        DeviceScope scope(shard.device);
        shard.index = std::make_shared<IVFRaBitQ>(
                shard.resources.get(),
                d,
                nlist,
                metric_type,
                this->metric_arg,
                ivfConfig_.indicesOptions,
                ivfConfig_.memorySpace);
        deviceShards_.push_back(std::move(shard));
    }
    index_ = deviceShards_.front().index;
    baseIndex_ = index_;
}

NpuIndexIVFRaBitQ::NpuIndexIVFRaBitQ(
        NpuResourcesProvider* provider,
        int dims,
        idx_t nlistIn,
        faiss::MetricType metric,
        NpuIndexIVFRaBitQConfig config)
        : NpuIndexIVF(
                  provider,
                  dims,
                  metric,
                  0.0f,
                  nlistIn,
                  withDevices(config)) {
    initConfig_(withDevices(std::move(config)));
    initializeShards_();
    buildOrthogonalMatrix_();
}

NpuIndexIVFRaBitQ::NpuIndexIVFRaBitQ(
        NpuResourcesProvider* provider,
        const faiss::IndexIVFRaBitQ* index,
        NpuIndexIVFRaBitQConfig config)
        : NpuIndexIVF(
                  provider,
                  index->d,
                  index->metric_type,
                  0.0f,
                  index->nlist,
                  withDevices(config)) {
    initConfig_(withDevices(std::move(config)));
    initializeShards_();
    copyFrom(index);
}

void NpuIndexIVFRaBitQ::buildOrthogonalMatrix_() {
    orthogonalMatrix_.assign(static_cast<size_t>(d) * d, 0.0f);
    if (rabitqConfig_.useRandomOrthogonalMatrix) {
        faiss::RandomRotationMatrix rot(d, d);
        rot.init(rabitqConfig_.matrixSeed);
        orthogonalMatrix_ = rot.A;
        identityOrthogonal_ = false;
    } else {
        for (int i = 0; i < d; ++i) {
            orthogonalMatrix_[static_cast<size_t>(i) * d + i] = 1.0f;
        }
        identityOrthogonal_ = true;
    }
    for (auto& shard : deviceShards_) {
        DeviceScope scope(shard.device);
        shard.index->setOrthogonalMatrix(orthogonalMatrix_.data(), d);
    }
}

void NpuIndexIVFRaBitQ::applyRotation_(
        idx_t n,
        const float* x,
        std::vector<float>& out) const {
    out.resize(static_cast<size_t>(n) * d);
    if (n == 0) {
        return;
    }
    if (isIdentityOrthogonal_()) {
        std::memcpy(out.data(), x, static_cast<size_t>(n) * d * sizeof(float));
        return;
    }
    const auto& ops = getRaBitQNpuOps();
    if (!ops.available() || deviceShards_.empty()) {
        gemmRotate(n, d, x, orthogonalMatrix_.data(), out.data());
        return;
    }
    const DeviceShard& shard = deviceShards_.front();
    DeviceScope scope(shard.device);
    NpuResources* res = shard.resources.get();
    aclrtStream stream = res->getDefaultStreamCurrentDevice();
    DeviceTensor<float, 2, true> src(res, {n, (idx_t)d}, true, stream);
    DeviceTensor<float, 2, true> dst(res, {n, (idx_t)d}, true, stream);
    DeviceTensor<float, 1, true> l2(res, {n}, true, stream);
    DeviceTensor<int32_t, 1, true> vecSize(res, {(idx_t)1}, true, stream);
    DeviceTensor<float, 2, true> matrix(
            res, {(idx_t)d, (idx_t)d}, true, stream);
    ACL_VERIFY(aclrtMemcpy(
            src.data(),
            static_cast<size_t>(n) * d * sizeof(float),
            x,
            static_cast<size_t>(n) * d * sizeof(float),
            ACL_MEMCPY_HOST_TO_DEVICE));
    const int32_t vecNum = static_cast<int32_t>(n);
    ACL_VERIFY(aclrtMemcpy(
            vecSize.data(),
            sizeof(int32_t),
            &vecNum,
            sizeof(int32_t),
            ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_VERIFY(aclrtMemcpy(
            matrix.data(),
            static_cast<size_t>(d) * d * sizeof(float),
            orthogonalMatrix_.data(),
            static_cast<size_t>(d) * d * sizeof(float),
            ACL_MEMCPY_HOST_TO_DEVICE));
    AclTensorGuard vectorsT;
    AclTensorGuard vecSizeT;
    AclTensorGuard matrixT;
    AclTensorGuard rotateT;
    AclTensorGuard l2T;
    FAISS_THROW_IF_NOT(
            CreateAclTensorFromDevice(
                    src.data(), {n, d}, ACL_FLOAT, vectorsT.put()) == 0);
    FAISS_THROW_IF_NOT(
            CreateAclTensorFromDevice(
                    vecSize.data(), {1}, ACL_INT32, vecSizeT.put()) == 0);
    FAISS_THROW_IF_NOT(
            CreateAclTensorFromDevice(
                    matrix.data(), {d, d}, ACL_FLOAT, matrixT.put()) == 0);
    FAISS_THROW_IF_NOT(
            CreateAclTensorFromDevice(
                    dst.data(), {n, d}, ACL_FLOAT, rotateT.put()) == 0);
    FAISS_THROW_IF_NOT(
            CreateAclTensorFromDevice(l2.data(), {n}, ACL_FLOAT, l2T.put()) ==
            0);
    runAclnnOp(
            res,
            stream,
            [&](uint64_t* ws, aclOpExecutor** ex) {
                return ops.rotateGetWorkspaceSize(
                        vectorsT.get(),
                        vecSizeT.get(),
                        matrixT.get(),
                        rotateT.get(),
                        l2T.get(),
                        ws,
                        ex);
            },
            ops.rotate);
    ACL_VERIFY(aclrtMemcpy(
            out.data(),
            static_cast<size_t>(n) * d * sizeof(float),
            dst.data(),
            static_cast<size_t>(n) * d * sizeof(float),
            ACL_MEMCPY_DEVICE_TO_HOST));
}

bool NpuIndexIVFRaBitQ::isIdentityOrthogonal_() const {
    return identityOrthogonal_;
}

size_t NpuIndexIVFRaBitQ::routeDevice_(idx_t listId) const {
    if (rabitqConfig_.replicateData || deviceShards_.size() == 1) {
        return 0;
    }
    return static_cast<size_t>(listId) % deviceShards_.size();
}

IVFRaBitQ* NpuIndexIVFRaBitQ::shardForList_(idx_t listId) {
    return deviceShards_[routeDevice_(listId)].index.get();
}

const IVFRaBitQ* NpuIndexIVFRaBitQ::shardForList_(idx_t listId) const {
    return deviceShards_[routeDevice_(listId)].index.get();
}

void NpuIndexIVFRaBitQ::updateQuantizer() {
    FAISS_THROW_IF_NOT(quantizer);
    auto* flat = dynamic_cast<faiss::IndexFlat*>(quantizer);
    FAISS_THROW_IF_NOT_MSG(flat, "coarse quantizer must be IndexFlat");
    FAISS_THROW_IF_NOT_MSG(
            flat->ntotal >= nlist, "coarse quantizer is not trained");
    std::vector<float> centroids(static_cast<size_t>(nlist) * d);
    if (isIdentityOrthogonal_()) {
        std::memcpy(
                centroids.data(),
                flat->get_xb(),
                centroids.size() * sizeof(float));
    } else {
        gemmRotate(
                nlist,
                d,
                flat->get_xb(),
                orthogonalMatrix_.data(),
                centroids.data());
    }
    for (auto& shard : deviceShards_) {
        DeviceScope scope(shard.device);
        shard.index->setIVFCentroids(centroids.data(), nlist);
    }
}

bool NpuIndexIVFRaBitQ::canTrainOnNpu_(idx_t n) const {
    if (!rabitqConfig_.useNpuTrain) {
        return false;
    }
    if (deviceShards_.empty() || nlist < kRabitqNpuKmeansMinNlist) {
        return false;
    }
    if (n < nlist || cp.niter <= 0) {
        return false;
    }
    return true;
}

bool NpuIndexIVFRaBitQ::trainCoarseNpu_(idx_t n, const float* x) {
    const int samplesPerCentroid =
            cp.max_points_per_centroid > 0 ? cp.max_points_per_centroid : 256;
    const idx_t trainCount = computeTrainSize(nlist, n, samplesPerCentroid);
    std::vector<float> sampled = sampleTrainData(x, n, d, trainCount, cp.seed);
    std::vector<float> centroids;
    const bool spherical =
            metric_type == faiss::METRIC_INNER_PRODUCT || cp.spherical;

    if (devices_.size() > 1) {
        std::vector<std::shared_ptr<NpuResources>> trainingResources;
        trainingResources.reserve(devices_.size());
        std::vector<NpuResources*> resourcePtrs;
        for (int device : devices_) {
            auto resource = std::make_shared<StandardNpuResourcesImpl>();
            DeviceScope scope(device);
            resource->initializeForDevice(device);
            resourcePtrs.push_back(resource.get());
            trainingResources.push_back(std::move(resource));
        }
        kmeans::trainDistributed(
                resourcePtrs,
                devices_,
                trainCount,
                sampled.data(),
                d,
                static_cast<int>(nlist),
                centroids,
                cp.niter,
                cp.nredo,
                cp.seed,
                spherical,
                static_cast<int64_t>(faiss::METRIC_L2),
                verbose);
    } else {
        const DeviceShard& shard = deviceShards_.front();
        DeviceScope scope(shard.device);
        shard.resources->initializeForDevice(shard.device);
        kmeans::train(
                shard.resources.get(),
                trainCount,
                sampled.data(),
                d,
                static_cast<int>(nlist),
                centroids,
                cp.niter,
                cp.nredo,
                cp.seed,
                spherical,
                static_cast<int64_t>(faiss::METRIC_L2),
                verbose);
    }

    setCoarseCentroids_(centroids);
    return true;
}

void NpuIndexIVFRaBitQ::train(idx_t n, const float* x) {
    FAISS_THROW_IF_NOT(x);
    FAISS_THROW_IF_NOT(n > 0);
    if (is_trained) {
        FAISS_THROW_MSG("Index is already trained");
    }
    if (metric_type == faiss::METRIC_INNER_PRODUCT) {
        cp.spherical = true;
    }

    const bool profile = rabitqProfileOn();
    const double t0 = getmillisecs();
    const char* path = "cpu";
    bool usedNpu = false;
    if (canTrainOnNpu_(n)) {
        try {
            usedNpu = trainCoarseNpu_(n, x);
            path = "npu";
        } catch (const std::exception& e) {
            if (verbose || profile) {
                fprintf(stderr,
                        "IVFRaBitQ NPU K-means failed (%s); falling back to CPU\n",
                        e.what());
            }
            usedNpu = false;
        }
    }
    if (!usedNpu) {
        trainQuantizer_(n, x);
        path = "cpu";
    }
    buildOrthogonalMatrix_();
    updateQuantizer();
    is_trained = true;
    if (profile) {
        fprintf(stderr,
                "[IVFRaBitQ profile] train kmeans=%.3fms path=%s n=%ld nlist=%ld\n",
                getmillisecs() - t0,
                path,
                static_cast<long>(n),
                static_cast<long>(nlist));
    }
}

bool NpuIndexIVFRaBitQ::assignOnDevice_(
        idx_t n,
        const float* xRotated,
        idx_t* assign) const {
    if (!rabitqConfig_.useDeviceCoarse) {
        return false;
    }
    const bool metricIsIp = metric_type == faiss::METRIC_INNER_PRODUCT;
    if (metric_type != faiss::METRIC_L2 && !metricIsIp) {
        return false;
    }
    if (n <= 0 || deviceShards_.empty()) {
        return n <= 0;
    }
    const DeviceShard& shard = deviceShards_.front();
    DeviceScope scope(shard.device);
    IVFRaBitQ& lists = *shard.index;
    if (!lists.deviceCentroids()) {
        return false;
    }
    if (!metricIsIp && !lists.deviceCentroidSqrSums()) {
        return false;
    }
    NpuResources* res = shard.resources.get();
    aclrtStream stream = res->getDefaultStreamCurrentDevice();

    std::unique_ptr<DeviceTensor<float, 2, true>> xDev;
    std::unique_ptr<DeviceTensor<float, 1, true>> qL2Dev;
    std::unique_ptr<DeviceTensor<float, 2, true>> ipDev;
    std::unique_ptr<DeviceTensor<float, 2, true>> expandDev;
    std::unique_ptr<DeviceTensor<float, 2, true>> topkValDev;
    std::unique_ptr<DeviceTensor<int64_t, 2, true>> topkIdxDev;
    std::unique_ptr<DeviceTensor<uint8_t, 1, true>> wsDev;
    std::vector<float> qL2Host;
    std::vector<int64_t> idxI64;

    for (idx_t off = 0; off < n; off += kRabitqAssignBatch) {
        const idx_t batch = std::min(kRabitqAssignBatch, n - off);
        ensureScratchTensor(xDev, res, {batch, (idx_t)d}, stream);
        ensureScratchTensor(ipDev, res, {batch, (idx_t)nlist}, stream);
        ensureScratchTensor(topkValDev, res, {batch, (idx_t)1}, stream);
        ensureScratchTensor(topkIdxDev, res, {batch, (idx_t)1}, stream);

        ACL_VERIFY(aclrtMemcpy(
                xDev->data(),
                static_cast<size_t>(batch) * d * sizeof(float),
                xRotated + static_cast<size_t>(off) * d,
                static_cast<size_t>(batch) * d * sizeof(float),
                ACL_MEMCPY_HOST_TO_DEVICE));

        if (!runDeviceMm(
                    stream,
                    batch,
                    d,
                    nlist,
                    xDev->data(),
                    {d, 1},
                    lists.deviceCentroids(),
                    {1, d},
                    ipDev->data(),
                    wsDev,
                    res)) {
            return false;
        }
        if (!metricIsIp) {
            ensureScratchTensor(qL2Dev, res, {batch}, stream);
            ensureScratchTensor(expandDev, res, {batch, (idx_t)nlist}, stream);
            qL2Host.assign(static_cast<size_t>(batch), 0.0f);
            ACL_VERIFY(aclrtMemcpy(
                    qL2Dev->data(),
                    static_cast<size_t>(batch) * sizeof(float),
                    qL2Host.data(),
                    static_cast<size_t>(batch) * sizeof(float),
                    ACL_MEMCPY_HOST_TO_DEVICE));
            if (!runDeviceIpToL2(
                        stream,
                        batch,
                        static_cast<int64_t>(nlist),
                        ipDev->data(),
                        qL2Dev->data(),
                        lists.deviceCentroidSqrSums(),
                        expandDev->data(),
                        wsDev,
                        res)) {
                return false;
            }
        }
        if (!runDeviceTopk(
                    stream,
                    batch,
                    nlist,
                    1,
                    metricIsIp,
                    ipDev->data(),
                    topkValDev->data(),
                    topkIdxDev->data(),
                    wsDev,
                    res)) {
            return false;
        }
        ACL_VERIFY(aclrtSynchronizeStream(stream));
        idxI64.resize(static_cast<size_t>(batch));
        ACL_VERIFY(aclrtMemcpy(
                idxI64.data(),
                idxI64.size() * sizeof(int64_t),
                topkIdxDev->data(),
                idxI64.size() * sizeof(int64_t),
                ACL_MEMCPY_DEVICE_TO_HOST));
        for (idx_t i = 0; i < batch; ++i) {
            const idx_t listId =
                    static_cast<idx_t>(idxI64[static_cast<size_t>(i)]);
            if (listId < 0 || listId >= nlist) {
                return false;
            }
            assign[off + i] = listId;
        }
    }
    return true;
}

void NpuIndexIVFRaBitQ::encodeListOnHost_(
        idx_t listId,
        size_t n,
        const float* xList,
        std::vector<uint8_t>& codes,
        std::vector<float>& l2,
        std::vector<float>& l1) {
    FAISS_THROW_IF_NOT(n > 0);
    auto* flat = dynamic_cast<faiss::IndexFlat*>(quantizer);
    FAISS_THROW_IF_NOT(flat);
    FAISS_THROW_IF_NOT_MSG(
            flat->ntotal >= nlist, "coarse quantizer is not trained");
    std::vector<float> centroid(static_cast<size_t>(d));
    const float* rawCentroid = flat->get_xb() + static_cast<size_t>(listId) * d;
    if (isIdentityOrthogonal_()) {
        std::memcpy(centroid.data(), rawCentroid, sizeof(float) * d);
    } else {
        gemmRotate(
                1, d, rawCentroid, orthogonalMatrix_.data(), centroid.data());
    }
    faiss::RaBitQuantizer rabitq(d, metric_type, /*nb_bits=*/1);
    const size_t codePart = (static_cast<size_t>(d) + 7) / 8;
    const size_t packed = codePart + 2 * sizeof(float);
    std::vector<uint8_t> packedCodes(n * packed);
    rabitq.compute_codes_core(xList, packedCodes.data(), n, centroid.data());

    codes.resize(n * codePart);
    l2.resize(n);
    l1.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* src = packedCodes.data() + i * packed;
        std::memcpy(codes.data() + i * codePart, src, codePart);
        std::memcpy(&l2[i], src + codePart, sizeof(float));
        std::memcpy(&l1[i], src + codePart + sizeof(float), sizeof(float));
    }
}

bool NpuIndexIVFRaBitQ::encodeListOnDevice_(
        idx_t listId,
        size_t n,
        const float* xList,
        std::vector<uint8_t>& codes,
        std::vector<float>& l2,
        std::vector<float>& l1) {
    if (!rabitqConfig_.useDeviceEncode || n < kRabitqMinDeviceEncode) {
        return false;
    }
    if (d % 64 != 0) {
        return false;
    }
    const auto& ops = getRaBitQNpuOps();
    if (!ops.encodeAvailable() || deviceShards_.empty()) {
        return false;
    }
    auto* flat = dynamic_cast<faiss::IndexFlat*>(quantizer);
    if (!flat || flat->ntotal < nlist) {
        return false;
    }
    std::vector<float> centroid(static_cast<size_t>(d));
    const float* rawCentroid = flat->get_xb() + static_cast<size_t>(listId) * d;
    if (isIdentityOrthogonal_()) {
        std::memcpy(centroid.data(), rawCentroid, sizeof(float) * d);
    } else {
        gemmRotate(
                1, d, rawCentroid, orthogonalMatrix_.data(), centroid.data());
    }
    const float centroidL2 = fvec_norm_L2sqr(centroid.data(), d);
    std::vector<float> xL2(n);
    for (size_t i = 0; i < n; ++i) {
        xL2[i] = fvec_norm_L2sqr(xList + i * static_cast<size_t>(d), d);
    }

    NpuResources* res = deviceShards_.front().resources.get();
    aclrtStream stream = res->getDefaultStreamCurrentDevice();
    const idx_t nn = static_cast<idx_t>(n);
    const idx_t codeCols = static_cast<idx_t>(d / 8);
    const size_t codePart = (static_cast<size_t>(d) + 7) / 8;
    DeviceTensor<float, 2, true> indexesDev(res, {nn, (idx_t)d}, true, stream);
    DeviceTensor<float, 1, true> indexesL2Dev(res, {nn}, true, stream);
    DeviceTensor<float, 2, true> centroidDev(
            res, {(idx_t)1, (idx_t)d}, true, stream);
    DeviceTensor<float, 1, true> centroidL2Dev(res, {(idx_t)1}, true, stream);
    DeviceTensor<uint8_t, 2, true> codesDev(res, {nn, codeCols}, true, stream);
    DeviceTensor<float, 1, true> l2Dev(res, {nn}, true, stream);
    DeviceTensor<float, 1, true> l1Dev(res, {nn}, true, stream);
    DeviceTensor<int32_t, 1, true> vecNumDev(res, {(idx_t)1}, true, stream);

    ACL_VERIFY(aclrtMemcpy(
            indexesDev.data(),
            n * static_cast<size_t>(d) * sizeof(float),
            xList,
            n * static_cast<size_t>(d) * sizeof(float),
            ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_VERIFY(aclrtMemcpy(
            indexesL2Dev.data(),
            n * sizeof(float),
            xL2.data(),
            n * sizeof(float),
            ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_VERIFY(aclrtMemcpy(
            centroidDev.data(),
            static_cast<size_t>(d) * sizeof(float),
            centroid.data(),
            static_cast<size_t>(d) * sizeof(float),
            ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_VERIFY(aclrtMemcpy(
            centroidL2Dev.data(),
            sizeof(float),
            &centroidL2,
            sizeof(float),
            ACL_MEMCPY_HOST_TO_DEVICE));
    const int32_t vecNum = static_cast<int32_t>(n);
    ACL_VERIFY(aclrtMemcpy(
            vecNumDev.data(),
            sizeof(int32_t),
            &vecNum,
            sizeof(int32_t),
            ACL_MEMCPY_HOST_TO_DEVICE));

    AclTensorGuard vecNumT;
    AclTensorGuard indexesT;
    AclTensorGuard indexesL2T;
    AclTensorGuard centroidT;
    AclTensorGuard centroidL2T;
    AclTensorGuard codesT;
    AclTensorGuard l2T;
    AclTensorGuard l1T;
    if (CreateAclTensorFromDevice(
                vecNumDev.data(), {1}, ACL_INT32, vecNumT.put()) != 0 ||
        CreateAclTensorFromDevice(
                indexesDev.data(), {nn, d}, ACL_FLOAT, indexesT.put()) != 0 ||
        CreateAclTensorFromDevice(
                indexesL2Dev.data(), {nn}, ACL_FLOAT, indexesL2T.put()) != 0 ||
        CreateAclTensorFromDevice(
                centroidDev.data(), {1, d}, ACL_FLOAT, centroidT.put()) != 0 ||
        CreateAclTensorFromDevice(
                centroidL2Dev.data(), {1}, ACL_FLOAT, centroidL2T.put()) != 0 ||
        CreateAclTensorFromDevice(
                codesDev.data(), {nn, codeCols}, ACL_UINT8, codesT.put()) !=
                0 ||
        CreateAclTensorFromDevice(l2Dev.data(), {nn}, ACL_FLOAT, l2T.put()) !=
                0 ||
        CreateAclTensorFromDevice(l1Dev.data(), {nn}, ACL_FLOAT, l1T.put()) !=
                0) {
        return false;
    }

    // Kernel attr: 0 = L2, 1 = IP (inverted vs faiss::MetricType).
    const int64_t kernelMetric =
            (metric_type == faiss::METRIC_INNER_PRODUCT) ? 1 : 0;
    std::string err;
    const bool ok = runAclnnOpNoThrow(
            res,
            stream,
            [&](uint64_t* ws, aclOpExecutor** ex) {
                return ops.encodeGetWorkspaceSize(
                        vecNumT.get(),
                        indexesT.get(),
                        indexesL2T.get(),
                        centroidT.get(),
                        centroidL2T.get(),
                        kernelMetric,
                        codesT.get(),
                        l2T.get(),
                        l1T.get(),
                        ws,
                        ex);
            },
            ops.encode,
            &err);
    if (!ok) {
        return false;
    }

    codes.resize(n * codePart);
    l2.resize(n);
    l1.resize(n);
    ACL_VERIFY(aclrtMemcpy(
            codes.data(),
            n * codePart,
            codesDev.data(),
            n * codePart,
            ACL_MEMCPY_DEVICE_TO_HOST));
    ACL_VERIFY(aclrtMemcpy(
            l2.data(),
            n * sizeof(float),
            l2Dev.data(),
            n * sizeof(float),
            ACL_MEMCPY_DEVICE_TO_HOST));
    ACL_VERIFY(aclrtMemcpy(
            l1.data(),
            n * sizeof(float),
            l1Dev.data(),
            n * sizeof(float),
            ACL_MEMCPY_DEVICE_TO_HOST));
    // Kernel L1 is 2 * ||r||^2 * sqrt(d) / ||r||_1; CPU dp_multiplier is half.
    for (size_t i = 0; i < n; ++i) {
        l1[i] *= 0.5f;
    }
    return true;
}

void NpuIndexIVFRaBitQ::addSplitToShards_(
        idx_t listId,
        size_t n,
        const uint8_t* codes,
        const float* l2,
        const float* l1,
        const idx_t* ids) {
    if (n == 0) {
        return;
    }
    if (rabitqConfig_.replicateData) {
        for (auto& shard : deviceShards_) {
            DeviceScope scope(shard.device);
            shard.index->addSplitEncodedVectors(listId, n, codes, l2, l1, ids);
        }
    } else {
        DeviceScope scope(devices_[routeDevice_(listId)]);
        shardForList_(listId)->addSplitEncodedVectors(
                listId, n, codes, l2, l1, ids);
    }
}

void NpuIndexIVFRaBitQ::encodeAndAdd_(
        IVFRaBitQ& dest,
        idx_t n,
        const float* xRotated,
        const idx_t* listNos,
        const idx_t* ids) {
    if (n <= 0) {
        return;
    }
    std::vector<std::vector<idx_t>> perListIdx(static_cast<size_t>(nlist));
    for (idx_t i = 0; i < n; ++i) {
        const idx_t listNo = listNos[i];
        FAISS_THROW_IF_NOT(listNo >= 0 && listNo < nlist);
        perListIdx[static_cast<size_t>(listNo)].push_back(i);
    }
    for (idx_t listId = 0; listId < nlist; ++listId) {
        const auto& idxs = perListIdx[static_cast<size_t>(listId)];
        if (idxs.empty()) {
            continue;
        }
        std::vector<float> xList(idxs.size() * static_cast<size_t>(d));
        std::vector<idx_t> listIds(idxs.size());
        for (size_t j = 0; j < idxs.size(); ++j) {
            std::memcpy(
                    xList.data() + j * static_cast<size_t>(d),
                    xRotated + static_cast<size_t>(idxs[j]) * d,
                    sizeof(float) * d);
            listIds[j] = ids ? ids[idxs[j]] : (ntotal + idxs[j]);
        }
        std::vector<uint8_t> codes;
        std::vector<float> l2;
        std::vector<float> l1;
        if (!encodeListOnDevice_(
                    listId, idxs.size(), xList.data(), codes, l2, l1)) {
            encodeListOnHost_(listId, idxs.size(), xList.data(), codes, l2, l1);
        }
        dest.addSplitEncodedVectors(
                listId,
                idxs.size(),
                codes.data(),
                l2.data(),
                l1.data(),
                listIds.data());
    }
}

void NpuIndexIVFRaBitQ::addImpl_(idx_t n, const float* x, const idx_t* ids) {
    FAISS_THROW_IF_NOT(is_trained);
    FAISS_THROW_IF_NOT(x);
    const bool profile = rabitqProfileOn();
    double tRot = 0, tAssign = 0, tEncode = 0;
    double t0 = getmillisecs();

    std::vector<float> rotated;
    applyRotation_(n, x, rotated);
    tRot = getmillisecs() - t0;

    t0 = getmillisecs();
    std::vector<idx_t> assign(static_cast<size_t>(n));
    if (!assignOnDevice_(n, rotated.data(), assign.data())) {
        if (isIdentityOrthogonal_()) {
            quantizer->assign(n, rotated.data(), assign.data());
        } else {
            auto* flat = dynamic_cast<faiss::IndexFlat*>(quantizer);
            FAISS_THROW_IF_NOT_MSG(flat, "coarse quantizer must be IndexFlat");
            FAISS_THROW_IF_NOT_MSG(
                    flat->ntotal >= nlist, "coarse quantizer is not trained");
            std::vector<float> centroids(static_cast<size_t>(nlist) * d);
            gemmRotate(
                    nlist,
                    d,
                    flat->get_xb(),
                    orthogonalMatrix_.data(),
                    centroids.data());
            faiss::IndexFlat rotatedFlat(d, metric_type);
            rotatedFlat.add(nlist, centroids.data());
            rotatedFlat.assign(n, rotated.data(), assign.data());
        }
    }
    tAssign = getmillisecs() - t0;

    t0 = getmillisecs();
    if (rabitqConfig_.replicateData) {
        DeviceScope scope(deviceShards_.front().device);
        std::vector<std::vector<idx_t>> perListIdx(static_cast<size_t>(nlist));
        for (idx_t i = 0; i < n; ++i) {
            const idx_t listNo = assign[i];
            FAISS_THROW_IF_NOT(listNo >= 0 && listNo < nlist);
            perListIdx[static_cast<size_t>(listNo)].push_back(i);
        }
        for (idx_t listId = 0; listId < nlist; ++listId) {
            const auto& idxs = perListIdx[static_cast<size_t>(listId)];
            if (idxs.empty()) {
                continue;
            }
            std::vector<float> xList(idxs.size() * static_cast<size_t>(d));
            std::vector<idx_t> listIds(idxs.size());
            for (size_t j = 0; j < idxs.size(); ++j) {
                std::memcpy(
                        xList.data() + j * static_cast<size_t>(d),
                        rotated.data() + static_cast<size_t>(idxs[j]) * d,
                        sizeof(float) * d);
                listIds[j] = ids ? ids[idxs[j]] : (ntotal + idxs[j]);
            }
            std::vector<uint8_t> codes;
            std::vector<float> l2;
            std::vector<float> l1;
            if (!encodeListOnDevice_(
                        listId, idxs.size(), xList.data(), codes, l2, l1)) {
                encodeListOnHost_(
                        listId, idxs.size(), xList.data(), codes, l2, l1);
            }
            addSplitToShards_(
                    listId,
                    idxs.size(),
                    codes.data(),
                    l2.data(),
                    l1.data(),
                    listIds.data());
        }
    } else if (deviceShards_.size() == 1) {
        DeviceScope scope(deviceShards_.front().device);
        encodeAndAdd_(
                *deviceShards_.front().index,
                n,
                rotated.data(),
                assign.data(),
                ids);
    } else {
        std::vector<std::vector<idx_t>> perDev(deviceShards_.size());
        for (idx_t i = 0; i < n; ++i) {
            perDev[routeDevice_(assign[i])].push_back(i);
        }
        for (size_t di = 0; di < deviceShards_.size(); ++di) {
            const auto& idxs = perDev[di];
            if (idxs.empty()) {
                continue;
            }
            std::vector<float> xDev(idxs.size() * static_cast<size_t>(d));
            std::vector<idx_t> assignDev(idxs.size());
            std::vector<idx_t> idsDev(idxs.size());
            for (size_t j = 0; j < idxs.size(); ++j) {
                std::memcpy(
                        xDev.data() + j * static_cast<size_t>(d),
                        rotated.data() + static_cast<size_t>(idxs[j]) * d,
                        sizeof(float) * d);
                assignDev[j] = assign[idxs[j]];
                idsDev[j] = ids ? ids[idxs[j]] : (ntotal + idxs[j]);
            }
            DeviceScope scope(deviceShards_[di].device);
            encodeAndAdd_(
                    *deviceShards_[di].index,
                    static_cast<idx_t>(idxs.size()),
                    xDev.data(),
                    assignDev.data(),
                    idsDev.data());
        }
    }
    tEncode = getmillisecs() - t0;

    if (rabitqConfig_.maintainHostVectors) {
        const idx_t base = static_cast<idx_t>(
                hostVectors_.size() / static_cast<size_t>(d));
        hostVectors_.insert(
                hostVectors_.end(), x, x + static_cast<size_t>(n) * d);
        for (idx_t i = 0; i < n; ++i) {
            idx_t id = ids ? ids[i] : ntotal + i;
            idToOffset_[id] = base + i;
        }
    }
    ntotal += n;
    if (profile) {
        fprintf(stderr,
                "[IVFRaBitQ profile] add rotate=%.3fms assign=%.3fms "
                "encode=%.3fms n=%ld\n",
                tRot,
                tAssign,
                tEncode,
                static_cast<long>(n));
    }
}

void NpuIndexIVFRaBitQ::ensureSearchOnNpu_(
        const SearchParameters* params) const {
    FAISS_THROW_IF_NOT_MSG(is_trained, "NpuIndexIVFRaBitQ is not trained");
    FAISS_THROW_IF_NOT_MSG(
            d == 128, "NpuIndexIVFRaBitQ only supports d == 128");
    if (params && params->sel) {
        PreparedIdFilter filt = prepareIdFilter(params->sel, ntotal);
        FAISS_THROW_IF_NOT_MSG(
                filt.supported,
                "NpuIndexIVFRaBitQ does not support this IDSelector; use "
                "IDSelectorRange/Bitmap/Not/Roaring (id list or CRoaring "
                "bytes), or search on CPU IndexIVFRaBitQ");
    }
    const auto& ops = getRaBitQNpuOps();
    if (!ops.available()) {
        std::string missing;
        for (const char* name : ops.missingOps()) {
            if (!missing.empty()) {
                missing += ", ";
            }
            missing += name;
        }
        FAISS_THROW_MSG(
                "RaBitQ NPU operators are not loaded; missing: " + missing +
                ". " + describeCustOpApiLoad() +
                ". Run 'cd faiss/npu/ops && bash ops_deploy.sh' (or "
                "'faiss-install-ops') to deploy the operator package, or use "
                "CPU IndexIVFRaBitQ");
    }
}

bool NpuIndexIVFRaBitQ::searchNpu_(
        idx_t n,
        const float* x,
        int k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params,
        const idx_t* preassigned,
        int preassignedNprobe) const {
    const auto& ops = getRaBitQNpuOps();
    FAISS_THROW_IF_NOT(ops.available());
    FAISS_THROW_IF_NOT(k > 0);
    FAISS_THROW_IF_NOT(!deviceShards_.empty());

    int requestedProbe = preassignedNprobe > 0 ? preassignedNprobe
                                               : getCurrentNProbe_(params);
    if (requestedProbe <= 0) {
        requestedProbe = static_cast<int>(nprobe);
    }
    int nprobeUse = std::min(requestedProbe, static_cast<int>(nlist));
    const int assignStride = preassigned ? requestedProbe : nprobeUse;
    FAISS_THROW_IF_NOT(nprobeUse > 0);

    int coarseK = k;
    if (rabitqConfig_.needRefine) {
        FAISS_THROW_IF_NOT_MSG(
                rabitqConfig_.maintainHostVectors &&
                        hostVectors_.size() >= static_cast<size_t>(ntotal) * d,
                "needRefine requires maintainHostVectors with stored raw vectors");
        coarseK = std::max(
                k, static_cast<int>(std::ceil(k * rabitqConfig_.refineAlpha)));
    }

    const int kDim = deviceShards_.front().index->kernelDim();
    const int groups = kDim / 8;
    const int lutCols = groups * 256;
    const int aivNum = aivCoreCount();
    const int64_t metricType =
            (metric_type == faiss::METRIC_INNER_PRODUCT) ? 1 : 0;
    const bool metricIsIp = metric_type == faiss::METRIC_INNER_PRODUCT;

    const bool listSharded =
            !rabitqConfig_.replicateData && deviceShards_.size() > 1;
    const bool replicateParallel =
            rabitqConfig_.replicateData && deviceShards_.size() > 1;
    std::vector<std::vector<float>> shardDistances;
    std::vector<std::vector<idx_t>> shardLabels;
    if (listSharded) {
        shardDistances.resize(deviceShards_.size());
        shardLabels.resize(deviceShards_.size());
        for (size_t si = 0; si < deviceShards_.size(); ++si) {
            shardDistances[si].assign(
                    static_cast<size_t>(n) * coarseK,
                    metricIsIp ? std::numeric_limits<float>::lowest()
                               : std::numeric_limits<float>::max());
            shardLabels[si].assign(static_cast<size_t>(n) * coarseK, -1);
        }
    }

    std::vector<float> coarseOut(static_cast<size_t>(n) * coarseK);
    std::vector<idx_t> coarseLab(static_cast<size_t>(n) * coarseK);
    for (idx_t qi = 0; qi < n; ++qi) {
        if (metricIsIp) {
            heap_heapify<CMin<float, idx_t>>(
                    static_cast<size_t>(coarseK),
                    coarseOut.data() + qi * coarseK,
                    coarseLab.data() + qi * coarseK);
        } else {
            heap_heapify<CMax<float, idx_t>>(
                    static_cast<size_t>(coarseK),
                    coarseOut.data() + qi * coarseK,
                    coarseLab.data() + qi * coarseK);
        }
    }
    std::vector<uint8_t> queryFinal(static_cast<size_t>(n), 0);

    idx_t filterIdLimit = ntotal;
    if (!idToOffset_.empty()) {
        idx_t maxId = 0;
        for (const auto& kv : idToOffset_) {
            FAISS_THROW_IF_NOT_MSG(kv.first >= 0, "IVFRaBitQ id is negative");
            if (kv.first > maxId) {
                maxId = kv.first;
            }
        }
        if (maxId + 1 > filterIdLimit) {
            filterIdLimit = maxId + 1;
        }
    }
    PreparedIdFilter idFilter =
            prepareIdFilter(params ? params->sel : nullptr, filterIdLimit);
    if (params && params->sel && !idFilter.supported) {
        FAISS_THROW_MSG("unsupported IDSelector for NPU IVFRaBitQ search");
    }
    std::vector<uint8_t> materializedBitmap;
    if (idFilter.supported && idFilter.mode == kRabitqFilterBitmap &&
        idFilter.hostBitmap == nullptr && params && params->sel &&
        idFilter.aux0 > 0) {
        if (idToOffset_.empty() && !rabitqConfig_.maintainHostVectors) {
            FAISS_THROW_MSG(
                    "materialized ID filter needs maintainHostVectors to bound ids");
        }
        fillBitmapFromSelector(
                params->sel,
                static_cast<idx_t>(idFilter.aux0),
                materializedBitmap);
        idFilter.hostBitmap = materializedBitmap.data();
        idFilter.bitmapBytes = materializedBitmap.size();
        idFilter.hostSelPtr = static_cast<int64_t>(
                reinterpret_cast<uintptr_t>(materializedBitmap.data()));
        // is_member already applied Not. Do not invert again.
        idFilter.negate = 0;
    }

    auto scratchFor = [&](int device) -> SearchScratch& {
        auto& slot = searchScratchByDevice_[device];
        if (!slot) {
            slot = std::make_unique<SearchScratch>();
            slot->device = device;
        }
        return *slot;
    };

    const bool profile = rabitqProfileOn();
    double tPrepLut = 0, tPrepCoarseMm = 0, tPrepCoarseL2 = 0,
           tPrepCoarseTopk = 0, tPrepCoarseD2h = 0;

    // -------- Shared prep: rotate / LUT / coarse once on primary device
    // --------
    std::vector<float> rotatedHost;
    applyRotation_(n, x, rotatedHost);
    std::vector<float> rotatedPadded;
    const float* queryForLut = rotatedHost.data();
    if (kDim != d) {
        rotatedPadded.assign(static_cast<size_t>(n) * kDim, 0.0f);
        for (idx_t i = 0; i < n; ++i) {
            std::memcpy(
                    rotatedPadded.data() + static_cast<size_t>(i) * kDim,
                    rotatedHost.data() + static_cast<size_t>(i) * d,
                    static_cast<size_t>(d) * sizeof(float));
        }
        queryForLut = rotatedPadded.data();
    }

    std::vector<float> qL2Host(static_cast<size_t>(n), 0.0f);
    for (idx_t i = 0; i < n; ++i) {
        qL2Host[static_cast<size_t>(i)] =
                fvec_norm_L2sqr(rotatedHost.data() + i * d, d);
    }

    std::vector<float> queryLutHost(static_cast<size_t>(n) * lutCols, 0.0f);
    std::vector<float> coarseDis;
    std::vector<idx_t> coarseIdxStorage;
    const idx_t* coarseIdx = preassigned;

    {
        const DeviceShard& primary = deviceShards_.front();
        DeviceScope scope(primary.device);
        IVFRaBitQ& lists = *primary.index;
        lists.syncDeviceSearchState();
        if (!lists.deviceSearchReady()) {
            FAISS_THROW_MSG("IVFRaBitQ device search buffers were not built");
        }
        NpuResources* res = primary.resources.get();
        aclrtStream stream = res->getDefaultStreamCurrentDevice();
        SearchScratch& sc = scratchFor(primary.device);

        double t0 = nowSec();
        ensureScratchTensor(sc.queryDev, res, {n, (idx_t)kDim}, stream, false);
        ACL_VERIFY(aclrtMemcpy(
                sc.queryDev->data(),
                static_cast<size_t>(n) * kDim * sizeof(float),
                queryForLut,
                static_cast<size_t>(n) * kDim * sizeof(float),
                ACL_MEMCPY_HOST_TO_DEVICE));

        ensureScratchTensor(sc.queryL2Dev, res, {n}, stream, false);
        ACL_VERIFY(aclrtMemcpy(
                sc.queryL2Dev->data(),
                n * sizeof(float),
                qL2Host.data(),
                n * sizeof(float),
                ACL_MEMCPY_HOST_TO_DEVICE));
        sc.queryL2Ready = true;

        ensureScratchTensor(
                sc.queryLutDev, res, {n, (idx_t)lutCols}, stream, false);
        bool lutOnDevice = false;
        if (rabitqConfig_.useDeviceLut && lists.deviceLutB()) {
            lutOnDevice = runDeviceMm(
                    stream,
                    n,
                    kDim,
                    lutCols,
                    sc.queryDev->data(),
                    {kDim, 1},
                    lists.deviceLutB(),
                    {lutCols, 1},
                    sc.queryLutDev->data(),
                    sc.mmWsDev,
                    res);
            if (lutOnDevice) {
                const bool needHostLut = deviceShards_.size() > 1;
                if (needHostLut) {
                    ACL_VERIFY(aclrtSynchronizeStream(stream));
                    ACL_VERIFY(aclrtMemcpy(
                            queryLutHost.data(),
                            queryLutHost.size() * sizeof(float),
                            sc.queryLutDev->data(),
                            queryLutHost.size() * sizeof(float),
                            ACL_MEMCPY_DEVICE_TO_HOST));
                }
                sc.queryLutReady = true;
            }
        }
        if (!lutOnDevice) {
            FAISS_THROW_IF_NOT(!lists.hostLutB().empty());
            gemmNxDTimesDxC(
                    n,
                    kDim,
                    lutCols,
                    queryForLut,
                    lists.hostLutB().data(),
                    queryLutHost.data());
            sc.queryLutReady = false;
        }
        tPrepLut = nowSec() - t0;

        if (!coarseIdx) {
            coarseDis.resize(static_cast<size_t>(n) * nprobeUse);
            coarseIdxStorage.resize(static_cast<size_t>(n) * nprobeUse);
            bool coarseOnDevice = false;
            if (rabitqConfig_.useDeviceCoarse && lists.deviceCentroids() &&
                (metricIsIp ||
                 (lists.deviceCentroidSqrSums() && sc.queryL2Dev))) {
                ensureScratchTensor(
                        sc.coarseIpDev, res, {n, (idx_t)nlist}, stream, false);
                ensureScratchTensor(
                        sc.coarseExpandDev,
                        res,
                        {n, (idx_t)nlist},
                        stream,
                        false);
                ensureScratchTensor(
                        sc.coarseTopkValDev,
                        res,
                        {n, (idx_t)nprobeUse},
                        stream,
                        false);
                ensureScratchTensor(
                        sc.coarseTopkIdxDev,
                        res,
                        {n, (idx_t)nprobeUse},
                        stream,
                        false);

                t0 = nowSec();
                coarseOnDevice = runDeviceMm(
                        stream,
                        n,
                        d,
                        nlist,
                        sc.queryDev->data(),
                        {kDim, 1},
                        lists.deviceCentroids(),
                        {1, d},
                        sc.coarseIpDev->data(),
                        sc.mmWsDev,
                        res);
                if (profile) {
                    ACL_VERIFY(aclrtSynchronizeStream(stream));
                    tPrepCoarseMm = nowSec() - t0;
                }

                if (coarseOnDevice && !metricIsIp) {
                    t0 = nowSec();
                    coarseOnDevice = runDeviceIpToL2(
                            stream,
                            n,
                            static_cast<int64_t>(nlist),
                            sc.coarseIpDev->data(),
                            sc.queryL2Dev->data(),
                            lists.deviceCentroidSqrSums(),
                            sc.coarseExpandDev->data(),
                            sc.mmWsDev,
                            res);
                    if (profile) {
                        ACL_VERIFY(aclrtSynchronizeStream(stream));
                        tPrepCoarseL2 = nowSec() - t0;
                    }
                }

                if (coarseOnDevice) {
                    t0 = nowSec();
                    coarseOnDevice = runDeviceTopk(
                            stream,
                            n,
                            nlist,
                            nprobeUse,
                            metricIsIp,
                            sc.coarseIpDev->data(),
                            sc.coarseTopkValDev->data(),
                            sc.coarseTopkIdxDev->data(),
                            sc.mmWsDev,
                            res);
                    if (profile) {
                        ACL_VERIFY(aclrtSynchronizeStream(stream));
                        tPrepCoarseTopk = nowSec() - t0;
                    }
                }

                if (coarseOnDevice) {
                    t0 = nowSec();
                    ACL_VERIFY(aclrtSynchronizeStream(stream));
                    std::vector<int64_t> idxI64(
                            static_cast<size_t>(n) * nprobeUse);
                    ACL_VERIFY(aclrtMemcpy(
                            idxI64.data(),
                            idxI64.size() * sizeof(int64_t),
                            sc.coarseTopkIdxDev->data(),
                            idxI64.size() * sizeof(int64_t),
                            ACL_MEMCPY_DEVICE_TO_HOST));
                    ACL_VERIFY(aclrtMemcpy(
                            coarseDis.data(),
                            coarseDis.size() * sizeof(float),
                            sc.coarseTopkValDev->data(),
                            coarseDis.size() * sizeof(float),
                            ACL_MEMCPY_DEVICE_TO_HOST));
                    for (idx_t qi = 0; qi < n; ++qi) {
                        for (int pi = 0; pi < nprobeUse; ++pi) {
                            const size_t off =
                                    static_cast<size_t>(qi) * nprobeUse + pi;
                            const idx_t listId =
                                    static_cast<idx_t>(idxI64[off]);
                            coarseIdxStorage[off] = listId;
                            if (listId < 0 ||
                                listId >= static_cast<idx_t>(nlist)) {
                                coarseDis[off] = metricIsIp
                                        ? std::numeric_limits<float>::lowest()
                                        : std::numeric_limits<float>::max();
                            }
                        }
                    }
                    tPrepCoarseD2h = nowSec() - t0;
                }
            }
            if (!coarseOnDevice) {
                t0 = nowSec();
                quantizer->search(
                        n,
                        rotatedHost.data(),
                        nprobeUse,
                        coarseDis.data(),
                        coarseIdxStorage.data());
                if (profile) {
                    fprintf(stderr,
                            "[IVFRaBitQ profile] device coarse fallback CPU "
                            "Flat %.3fms\n",
                            (nowSec() - t0) * 1e3);
                }
            }
            coarseIdx = coarseIdxStorage.data();
        }
    }

    if (profile) {
        fprintf(stderr,
                "[IVFRaBitQ profile] prep lut=%.3fms coarse_mm=%.3fms "
                "coarse_l2=%.3fms coarse_topk=%.3fms coarse_d2h=%.3fms\n",
                tPrepLut * 1e3,
                tPrepCoarseMm * 1e3,
                tPrepCoarseL2 * 1e3,
                tPrepCoarseTopk * 1e3,
                tPrepCoarseD2h * 1e3);
    }

    // -------- Per-shard list scan (distance + topk) --------
    auto scanOneShard = [&](size_t shardIdx,
                            SearchScratch& sc,
                            idx_t qBegin,
                            idx_t qEnd) {
        const DeviceShard& shard = deviceShards_[shardIdx];
        // Worker threads are already DeviceScope-bound; main-thread single
        // shard path sets scope in prep. Still set scope for safety on the
        // calling thread (no-op if already current).
        DeviceScope scope(shard.device);
        IVFRaBitQ& lists = *shard.index;
        lists.syncDeviceSearchState();
        if (!lists.deviceSearchReady()) {
            FAISS_THROW_MSG("IVFRaBitQ device search buffers were not built");
        }

        float* outDis = coarseOut.data();
        idx_t* outLab = coarseLab.data();
        if (listSharded) {
            outDis = shardDistances[shardIdx].data();
            outLab = shardLabels[shardIdx].data();
            for (idx_t qi = 0; qi < n; ++qi) {
                if (metricIsIp) {
                    heap_heapify<CMin<float, idx_t>>(
                            static_cast<size_t>(coarseK),
                            outDis + qi * coarseK,
                            outLab + qi * coarseK);
                } else {
                    heap_heapify<CMax<float, idx_t>>(
                            static_cast<size_t>(coarseK),
                            outDis + qi * coarseK,
                            outLab + qi * coarseK);
                }
            }
        }

        NpuResources* res = shard.resources.get();
        aclrtStream stream = res->getDefaultStreamCurrentDevice();
        const idx_t padLen = std::max<idx_t>(
                utils::roundUp(
                        std::max<idx_t>(lists.maxListLength(), 1), (idx_t)64),
                64);
        const size_t codePart = lists.deviceCodePartBytes();

        double tLut = 0, tKernel = 0, tD2h = 0, tHeap = 0, tTopk = 0,
               tTeardown = 0;
        size_t nLaunches = 0;

        double t0 = nowSec();
        if (!sc.queryL2Ready || sc.queryL2Dev == nullptr) {
            ensureScratchTensor(sc.queryL2Dev, res, {n}, stream, false);
            ACL_VERIFY(aclrtMemcpy(
                    sc.queryL2Dev->data(),
                    n * sizeof(float),
                    qL2Host.data(),
                    n * sizeof(float),
                    ACL_MEMCPY_HOST_TO_DEVICE));
        }
        if (!sc.queryLutReady || sc.queryLutDev == nullptr) {
            ensureScratchTensor(
                    sc.queryLutDev, res, {n, (idx_t)lutCols}, stream, false);
            ACL_VERIFY(aclrtMemcpy(
                    sc.queryLutDev->data(),
                    queryLutHost.size() * sizeof(float),
                    queryLutHost.data(),
                    queryLutHost.size() * sizeof(float),
                    ACL_MEMCPY_HOST_TO_DEVICE));
        }
        tLut = nowSec() - t0;

        std::vector<DistJob> jobs;
        jobs.reserve(static_cast<size_t>(qEnd - qBegin) * nprobeUse);
        for (idx_t qi = qBegin; qi < qEnd; ++qi) {
            for (int pi = 0; pi < nprobeUse; ++pi) {
                const idx_t listId = coarseIdx[qi * assignStride + pi];
                if (listId < 0) {
                    continue;
                }
                if (listSharded && routeDevice_(listId) != shardIdx) {
                    continue;
                }
                const auto& hostList = lists.hostList(listId);
                if (hostList.ids.empty()) {
                    continue;
                }
                DistJob job;
                job.queryId = static_cast<uint32_t>(qi);
                job.listId = static_cast<uint32_t>(listId);
                job.actualSize = static_cast<uint32_t>(hostList.ids.size());
                job.codeOffset = lists.listCodeByteOffset(listId);
                job.factorOffset = lists.listL2ByteOffset(listId);
                job.idsPtr = lists.listIdsDevicePtr(listId);
                if (!coarseDis.empty()) {
                    float centroidTerm = coarseDis[qi * nprobeUse + pi];
                    if (metricIsIp) {
                        auto* flat = dynamic_cast<faiss::IndexFlat*>(quantizer);
                        FAISS_THROW_IF_NOT(flat);
                        const float* centroid = flat->get_xb() +
                                static_cast<size_t>(listId) * d;
                        centroidTerm = qL2Host[static_cast<size_t>(qi)] +
                                fvec_norm_L2sqr(centroid, d) -
                                2.0f * centroidTerm;
                    }
                    job.centroidL2 = centroidTerm;
                } else {
                    auto* flat = dynamic_cast<faiss::IndexFlat*>(quantizer);
                    FAISS_THROW_IF_NOT(flat);
                    job.centroidL2 = fvec_L2sqr(
                            rotatedHost.data() + qi * d,
                            flat->get_xb() + listId * d,
                            d);
                }
                jobs.push_back(job);
            }
        }
        if (jobs.empty()) {
            return;
        }
        std::stable_sort(
                jobs.begin(),
                jobs.end(),
                [](const DistJob& a, const DistJob& b) {
                    if (a.queryId != b.queryId) {
                        return a.queryId < b.queryId;
                    }
                    return a.listId < b.listId;
                });

        const int64_t minResultWidth = (padLen + 63) / 64 * 2;
        const int64_t dummyIdsPtr = static_cast<int64_t>(
                reinterpret_cast<uintptr_t>(lists.dummyIds()));
        const size_t maxBytes = 512ull << 20;
        constexpr int kAivHeapMaxK = 1024;
        bool useAivHeap = rabitqConfig_.useDeviceTopk && coarseK > 0 &&
                coarseK <= kAivHeapMaxK &&
                (!idFilter.supported || idFilter.mode == kRabitqFilterNone) &&
                lists.maxListLength() <= 2048;
        const idx_t heapStride = static_cast<idx_t>((coarseK + 7) & ~7);
        size_t maxJobs = jobs.size();
        if (useAivHeap) {
            const size_t pairBytes = static_cast<size_t>(heapStride) *
                    (sizeof(float) + sizeof(idx_t));
            if (pairBytes > 0) {
                maxJobs = std::max<size_t>(
                        static_cast<size_t>(aivNum), maxBytes / pairBytes);
            }
        } else {
            const size_t rowBytes = static_cast<size_t>(padLen) * sizeof(float);
            if (rowBytes > 0) {
                maxJobs = std::max<size_t>(
                        static_cast<size_t>(aivNum), maxBytes / rowBytes);
            }
        }
        maxJobs = std::min(maxJobs, jobs.size());

        ensureScratchTensor(sc.filterDev, res, {(idx_t)5}, stream, false);
        {
            int64_t filterHost[5] = {0, 0, 0, 0, 0};
            if (idFilter.supported && idFilter.mode != kRabitqFilterNone) {
                filterHost[0] = idFilter.mode;
                filterHost[2] = idFilter.aux0;
                filterHost[3] = idFilter.aux1;
                filterHost[4] = idFilter.negate;
                if (idFilter.mode == kRabitqFilterBitmap &&
                    idFilter.hostBitmap && idFilter.bitmapBytes > 0) {
                    ensureScratchTensor(
                            sc.bitmapDev,
                            res,
                            {(idx_t)idFilter.bitmapBytes},
                            stream,
                            false);
                    ACL_VERIFY(aclrtMemcpy(
                            sc.bitmapDev->data(),
                            idFilter.bitmapBytes,
                            idFilter.hostBitmap,
                            idFilter.bitmapBytes,
                            ACL_MEMCPY_HOST_TO_DEVICE));
                    filterHost[1] = static_cast<int64_t>(
                            reinterpret_cast<uintptr_t>(sc.bitmapDev->data()));
                }
            }
            ACL_VERIFY(aclrtMemcpy(
                    sc.filterDev->data(),
                    sizeof(filterHost),
                    filterHost,
                    sizeof(filterHost),
                    ACL_MEMCPY_HOST_TO_DEVICE));
        }

        const idx_t capJobs = static_cast<idx_t>(maxJobs);
        const idx_t minW = static_cast<idx_t>(minResultWidth);
        if (useAivHeap) {
            ensureScratchTensor(
                    sc.distDev, res, {capJobs, heapStride}, stream, false);
            ensureScratchTensor(
                    sc.listTopkIdDev,
                    res,
                    {capJobs, heapStride},
                    stream,
                    false);
        } else {
            ensureScratchTensor(
                    sc.distDev, res, {capJobs, padLen}, stream, false);
            ensureScratchTensor(
                    sc.listTopkIdDev, res, {capJobs, 1}, stream, false);
        }
        ensureScratchTensor(sc.minDev, res, {capJobs, minW}, stream, false);
        ensureScratchTensor(sc.flagDev, res, {capJobs, 32}, stream, false);

        bool allowTopk = !aicpuTopkFailed_ && !useAivHeap &&
                rabitqConfig_.useDeviceTopk && ops.topk &&
                ops.topkGetWorkspaceSize && coarseK > 0 && idFilter.supported;

        auto h2d = [&](void* dst, const void* src, size_t bytes) {
            if (bytes == 0) {
                return;
            }
            ACL_VERIFY(aclrtMemcpy(
                    dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        };

        std::vector<float> distHost;
        std::vector<idx_t> idHost;
        std::vector<float> minHost;
        if (useAivHeap) {
            distHost.reserve(maxJobs * static_cast<size_t>(heapStride));
            idHost.reserve(maxJobs * static_cast<size_t>(heapStride));
        } else {
            distHost.reserve(maxJobs * static_cast<size_t>(padLen));
            minHost.reserve(maxJobs * static_cast<size_t>(minW));
        }

        for (size_t begin = 0; begin < jobs.size();) {
            const size_t end = nextJobChunkEnd(jobs, begin, maxJobs);
            const size_t nThis = end - begin;
            const idx_t nJob = static_cast<idx_t>(nThis);

            auto align8 = [](size_t v) { return (v + 7u) & ~size_t(7); };
            const size_t oQ = 0;
            const size_t oL = align8(nThis * sizeof(uint32_t));
            const size_t oC = align8(oL + nThis * sizeof(uint32_t));
            const size_t oA = align8(oC + nThis * sizeof(float));
            const size_t oCode = align8(oA + nThis * sizeof(uint32_t));
            const size_t oFac = align8(oCode + nThis * sizeof(uint64_t));
            const size_t oIds = align8(oFac + nThis * sizeof(uint64_t));
            const size_t packedBytes = align8(oIds + nThis * sizeof(int64_t));
            std::vector<uint8_t> packed(packedBytes, 0);
            auto* queryIds = reinterpret_cast<uint32_t*>(packed.data() + oQ);
            auto* listIds = reinterpret_cast<uint32_t*>(packed.data() + oL);
            auto* cL2 = reinterpret_cast<float*>(packed.data() + oC);
            auto* actual = reinterpret_cast<uint32_t*>(packed.data() + oA);
            auto* codeOff = reinterpret_cast<uint64_t*>(packed.data() + oCode);
            auto* facOff = reinterpret_cast<uint64_t*>(packed.data() + oFac);
            auto* idsPtr = reinterpret_cast<int64_t*>(packed.data() + oIds);
            for (size_t i = 0; i < nThis; ++i) {
                const DistJob& job = jobs[begin + i];
                queryIds[i] = job.queryId;
                listIds[i] = job.listId;
                cL2[i] = job.centroidL2;
                codeOff[i] = job.codeOffset;
                actual[i] = job.actualSize;
                facOff[i] = job.factorOffset;
                idsPtr[i] = job.idsPtr ? job.idsPtr : dummyIdsPtr;
            }
            ensureScratchTensor(
                    sc.jobMetaDev, res, {(idx_t)packedBytes}, stream, false);
            h2d(sc.jobMetaDev->data(), packed.data(), packedBytes);
            if (!useAivHeap) {
                sc.flagDev->zero(stream);
                ACL_VERIFY(aclrtSynchronizeStream(stream));
            }
            uint8_t* meta = static_cast<uint8_t*>(sc.jobMetaDev->data());

            AclTensorGuard queryL2T;
            AclTensorGuard queryLutT;
            AclTensorGuard centroidLutT;
            AclTensorGuard queryIdT;
            AclTensorGuard listIdT;
            AclTensorGuard cL2T;
            AclTensorGuard baseT;
            AclTensorGuard offT;
            AclTensorGuard actualT;
            AclTensorGuard indexL2T;
            AclTensorGuard indexL1T;
            AclTensorGuard l2OffT;
            AclTensorGuard l1OffT;
            AclTensorGuard idsT;
            AclTensorGuard filterT;
            AclTensorGuard resultT;
            AclTensorGuard minT;
            AclTensorGuard flagT;
            AclTensorGuard listTopkT;

            FAISS_THROW_IF_NOT(
                    CreateAclTensorFromDevice(
                            sc.queryL2Dev->data(),
                            {n},
                            ACL_FLOAT,
                            queryL2T.put()) == 0);
            FAISS_THROW_IF_NOT(
                    CreateAclTensorFromDevice(
                            sc.queryLutDev->data(),
                            {n * groups, 256},
                            ACL_FLOAT,
                            queryLutT.put()) == 0);
            FAISS_THROW_IF_NOT(
                    CreateAclTensorFromDevice(
                            lists.deviceCentroidLut(),
                            {(int64_t)nlist * groups, 256},
                            ACL_FLOAT,
                            centroidLutT.put()) == 0);
            FAISS_THROW_IF_NOT(
                    CreateAclTensorFromDevice(
                            meta + oQ, {nJob}, ACL_UINT32, queryIdT.put()) ==
                    0);
            FAISS_THROW_IF_NOT(
                    CreateAclTensorFromDevice(
                            meta + oL, {nJob}, ACL_UINT32, listIdT.put()) == 0);
            FAISS_THROW_IF_NOT(
                    CreateAclTensorFromDevice(
                            meta + oC, {nJob}, ACL_FLOAT, cL2T.put()) == 0);
            FAISS_THROW_IF_NOT(
                    CreateAclTensorFromDevice(
                            lists.deviceCodes(),
                            {padLen, (int64_t)codePart},
                            ACL_UINT8,
                            baseT.put()) == 0);
            FAISS_THROW_IF_NOT(
                    CreateAclTensorFromDevice(
                            meta + oCode, {nJob}, ACL_UINT64, offT.put()) == 0);
            FAISS_THROW_IF_NOT(
                    CreateAclTensorFromDevice(
                            meta + oA, {nJob}, ACL_UINT32, actualT.put()) == 0);
            const int64_t factorLen =
                    std::max<int64_t>(static_cast<int64_t>(lists.ntotal()), 1);
            FAISS_THROW_IF_NOT(
                    CreateAclTensorFromDevice(
                            lists.deviceIndexL2(),
                            {factorLen},
                            ACL_FLOAT,
                            indexL2T.put()) == 0);
            FAISS_THROW_IF_NOT(
                    CreateAclTensorFromDevice(
                            lists.deviceIndexL1(),
                            {factorLen},
                            ACL_FLOAT,
                            indexL1T.put()) == 0);
            FAISS_THROW_IF_NOT(
                    CreateAclTensorFromDevice(
                            meta + oFac, {nJob}, ACL_UINT64, l2OffT.put()) ==
                    0);
            // L1 and L2 live in separate buffers and share listFactorOffsets_.
            FAISS_THROW_IF_NOT(
                    CreateAclTensorFromDevice(
                            meta + oFac, {nJob}, ACL_UINT64, l1OffT.put()) ==
                    0);
            FAISS_THROW_IF_NOT(
                    CreateAclTensorFromDevice(
                            meta + oIds, {nJob}, ACL_INT64, idsT.put()) == 0);
            FAISS_THROW_IF_NOT(
                    CreateAclTensorFromDevice(
                            sc.filterDev->data(),
                            {5},
                            ACL_INT64,
                            filterT.put()) == 0);
            FAISS_THROW_IF_NOT(
                    CreateAclTensorFromDevice(
                            sc.minDev->data(),
                            {nJob, minW},
                            ACL_FLOAT,
                            minT.put()) == 0);
            FAISS_THROW_IF_NOT(
                    CreateAclTensorFromDevice(
                            sc.flagDev->data(),
                            {nJob, 32},
                            ACL_UINT16,
                            flagT.put()) == 0);

            auto bindResultAndIds = [&](bool heapMode) {
                const idx_t outK =
                        heapMode ? static_cast<idx_t>(coarseK) : padLen;
                const idx_t idW = heapMode ? static_cast<idx_t>(coarseK)
                                           : static_cast<idx_t>(1);
                FAISS_THROW_IF_NOT(
                        CreateAclTensorFromDevice(
                                sc.distDev->data(),
                                {nJob, outK},
                                ACL_FLOAT,
                                resultT.put()) == 0);
                FAISS_THROW_IF_NOT(
                        CreateAclTensorFromDevice(
                                sc.listTopkIdDev->data(),
                                {nJob, idW},
                                ACL_INT64,
                                listTopkT.put()) == 0);
            };
            bindResultAndIds(useAivHeap);

            auto launchDistance = [&](int64_t topkAttr,
                                      bool throwOnFail) -> bool {
                auto getWs = [&](uint64_t* ws, aclOpExecutor** ex) {
                    return ops.distanceGetWorkspaceSize(
                            queryL2T.get(),
                            queryLutT.get(),
                            centroidLutT.get(),
                            queryIdT.get(),
                            listIdT.get(),
                            cL2T.get(),
                            baseT.get(),
                            offT.get(),
                            actualT.get(),
                            indexL2T.get(),
                            indexL1T.get(),
                            l2OffT.get(),
                            l1OffT.get(),
                            idsT.get(),
                            filterT.get(),
                            metricType,
                            topkAttr,
                            resultT.get(),
                            minT.get(),
                            flagT.get(),
                            listTopkT.get(),
                            ws,
                            ex);
                };
                if (throwOnFail) {
                    runAclnnOp(res, stream, getWs, ops.distance);
                    return true;
                }
                std::string err;
                const bool ok = runAclnnOpNoThrow(
                        res, stream, getWs, ops.distance, &err);
                if (!ok && profile) {
                    fprintf(stderr,
                            "[IVFRaBitQ profile] AIV heap distance failed "
                            "(%s); falling back\n",
                            err.c_str());
                }
                return ok;
            };

            t0 = nowSec();
            bool distOk = false;
            if (useAivHeap) {
                distOk = launchDistance(coarseK, /*throwOnFail=*/false);
                if (!distOk) {
                    useAivHeap = false;
                    allowTopk = !aicpuTopkFailed_ &&
                            rabitqConfig_.useDeviceTopk && ops.topk &&
                            ops.topkGetWorkspaceSize && coarseK > 0 &&
                            idFilter.supported;
                    ensureScratchTensor(
                            sc.distDev, res, {nJob, padLen}, stream, false);
                    ensureScratchTensor(
                            sc.listTopkIdDev, res, {nJob, 1}, stream, false);
                    bindResultAndIds(false);
                    sc.flagDev->zero(stream);
                    ACL_VERIFY(aclrtSynchronizeStream(stream));
                    launchDistance(0, /*throwOnFail=*/true);
                    distOk = true;
                }
            } else {
                launchDistance(0, /*throwOnFail=*/true);
                distOk = true;
            }
            nLaunches += 1;
            tKernel += nowSec() - t0;
            (void)distOk;

            bool chunkDone = false;
            if (useAivHeap) {
                ACL_VERIFY(aclrtSynchronizeStream(stream));
                const size_t packedK = nThis * static_cast<size_t>(coarseK);
                distHost.resize(packedK);
                idHost.resize(packedK);
                t0 = nowSec();
                ACL_VERIFY(aclrtMemcpy(
                        distHost.data(),
                        packedK * sizeof(float),
                        sc.distDev->data(),
                        packedK * sizeof(float),
                        ACL_MEMCPY_DEVICE_TO_HOST));
                ACL_VERIFY(aclrtMemcpy(
                        idHost.data(),
                        packedK * sizeof(idx_t),
                        sc.listTopkIdDev->data(),
                        packedK * sizeof(idx_t),
                        ACL_MEMCPY_DEVICE_TO_HOST));
                tD2h += nowSec() - t0;
                t0 = nowSec();
                addCompactHeapsOmp(
                        jobs.data() + begin,
                        nThis,
                        n,
                        coarseK,
                        static_cast<int>(coarseK),
                        distHost.data(),
                        idHost.data(),
                        lists,
                        outDis,
                        outLab,
                        metricIsIp,
                        &idFilter);
                tHeap += nowSec() - t0;
                chunkDone = true;
            }

            if (allowTopk) {
                if (!sc.auxStream) {
                    ACL_VERIFY(aclrtCreateStream(&sc.auxStream));
                }
                std::vector<int64_t> qOrder;
                std::vector<int64_t> bnums;
                qOrder.reserve(nThis);
                bnums.reserve(nThis);
                for (size_t i = 0; i < nThis; ++i) {
                    const uint32_t qi = jobs[begin + i].queryId;
                    if (qOrder.empty() || qOrder.back() != qi) {
                        qOrder.push_back(qi);
                        bnums.push_back(1);
                    } else {
                        bnums.back() += 1;
                    }
                }
                const idx_t nqBatch = static_cast<idx_t>(qOrder.size());
                ensureScratchTensor(
                        sc.blocknumsDev, res, {nqBatch}, stream, false);
                ensureScratchTensor(
                        sc.attrDev,
                        res,
                        {(idx_t)kTopkAttrCount},
                        stream,
                        false);
                ensureScratchTensor(
                        sc.topkDistDev,
                        res,
                        {nqBatch, (idx_t)coarseK},
                        stream,
                        false);
                ensureScratchTensor(
                        sc.topkLabDev,
                        res,
                        {nqBatch, (idx_t)coarseK},
                        stream,
                        false);
                h2d(sc.blocknumsDev->data(),
                    bnums.data(),
                    qOrder.size() * sizeof(int64_t));

                int64_t attrHost[kTopkAttrCount];
                std::memset(attrHost, 0, sizeof(attrHost));
                attrHost[0] = metricIsIp ? 0 : 1;
                attrHost[1] = coarseK;
                attrHost[2] = kRabitqBurstLen;
                attrHost[3] = static_cast<int64_t>(nThis);
                attrHost[4] = static_cast<int64_t>(nqBatch);
                attrHost[5] = aivNum;
                attrHost[6] = idFilter.mode;
                attrHost[7] =
                        (idFilter.mode == kRabitqFilterBitmap && sc.bitmapDev)
                        ? static_cast<int64_t>(reinterpret_cast<uintptr_t>(
                                  sc.bitmapDev->data()))
                        : 0;
                attrHost[8] = idFilter.aux0;
                attrHost[9] = idFilter.aux1;
                attrHost[10] = idFilter.negate;
                h2d(sc.attrDev->data(), attrHost, sizeof(attrHost));

                AclTensorGuard inDistT;
                AclTensorGuard vmDistT;
                AclTensorGuard topkIdsT;
                AclTensorGuard topkSizeT;
                AclTensorGuard blocknumsT;
                AclTensorGuard opflagT;
                AclTensorGuard attrT;
                AclTensorGuard outDistT;
                AclTensorGuard outLabT;
                const bool okTensors = CreateAclTensorFromDevice(
                                               sc.distDev->data(),
                                               {nJob, padLen},
                                               ACL_FLOAT,
                                               inDistT.put()) == 0 &&
                        CreateAclTensorFromDevice(
                                sc.minDev->data(),
                                {nJob, minW},
                                ACL_FLOAT,
                                vmDistT.put()) == 0 &&
                        CreateAclTensorFromDevice(
                                meta + oIds,
                                {nJob},
                                ACL_INT64,
                                topkIdsT.put()) == 0 &&
                        CreateAclTensorFromDevice(
                                meta + oA,
                                {nJob},
                                ACL_UINT32,
                                topkSizeT.put()) == 0 &&
                        CreateAclTensorFromDevice(
                                sc.blocknumsDev->data(),
                                {nqBatch},
                                ACL_INT64,
                                blocknumsT.put()) == 0 &&
                        CreateAclTensorFromDevice(
                                sc.flagDev->data(),
                                {nJob, 32},
                                ACL_UINT16,
                                opflagT.put()) == 0 &&
                        CreateAclTensorFromDevice(
                                sc.attrDev->data(),
                                {kTopkAttrCount},
                                ACL_INT64,
                                attrT.put()) == 0 &&
                        CreateAclTensorFromDevice(
                                sc.topkDistDev->data(),
                                {nqBatch, (idx_t)coarseK},
                                ACL_FLOAT,
                                outDistT.put()) == 0 &&
                        CreateAclTensorFromDevice(
                                sc.topkLabDev->data(),
                                {nqBatch, (idx_t)coarseK},
                                ACL_INT64,
                                outLabT.put()) == 0;
                if (okTensors) {
                    std::string topkErr;
                    t0 = nowSec();
                    ACL_VERIFY(aclrtSynchronizeStream(stream));
                    const bool topkOk = runAclnnOpNoThrow(
                            res,
                            sc.auxStream ? sc.auxStream : stream,
                            [&](uint64_t* ws, aclOpExecutor** ex) {
                                return ops.topkGetWorkspaceSize(
                                        inDistT.get(),
                                        vmDistT.get(),
                                        topkIdsT.get(),
                                        topkSizeT.get(),
                                        blocknumsT.get(),
                                        opflagT.get(),
                                        attrT.get(),
                                        outDistT.get(),
                                        outLabT.get(),
                                        ws,
                                        ex);
                            },
                            ops.topk,
                            &topkErr);
                    tTopk += nowSec() - t0;
                    if (topkOk) {
                        const size_t packed = static_cast<size_t>(nqBatch) *
                                static_cast<size_t>(coarseK);
                        std::vector<float> topkDis(packed);
                        std::vector<idx_t> topkLab(packed);
                        t0 = nowSec();
                        ACL_VERIFY(aclrtMemcpy(
                                topkDis.data(),
                                packed * sizeof(float),
                                sc.topkDistDev->data(),
                                packed * sizeof(float),
                                ACL_MEMCPY_DEVICE_TO_HOST));
                        ACL_VERIFY(aclrtMemcpy(
                                topkLab.data(),
                                packed * sizeof(idx_t),
                                sc.topkLabDev->data(),
                                packed * sizeof(idx_t),
                                ACL_MEMCPY_DEVICE_TO_HOST));
                        tD2h += nowSec() - t0;
                        // nextJobChunkEnd keeps one query in a single chunk,
                        // so this copy replaces that query's row.
                        for (idx_t bi = 0; bi < nqBatch; ++bi) {
                            const idx_t qi = qOrder[static_cast<size_t>(bi)];
                            std::memcpy(
                                    outDis + qi * coarseK,
                                    topkDis.data() + bi * coarseK,
                                    static_cast<size_t>(coarseK) *
                                            sizeof(float));
                            std::memcpy(
                                    outLab + qi * coarseK,
                                    topkLab.data() + bi * coarseK,
                                    static_cast<size_t>(coarseK) *
                                            sizeof(idx_t));
                            if (!listSharded) {
                                queryFinal[static_cast<size_t>(qi)] = 1;
                            }
                        }
                        chunkDone = true;
                    } else {
                        allowTopk = false;
                        aicpuTopkFailed_ = true;
                        if (profile) {
                            fprintf(stderr,
                                    "[IVFRaBitQ profile] AICPU topk failed "
                                    "(%s); falling back to host heap\n",
                                    topkErr.c_str());
                        }
                    }
                } else {
                    allowTopk = false;
                }
            }

            if (!chunkDone) {
                ACL_VERIFY(aclrtSynchronizeStream(stream));
                distHost.resize(nThis * static_cast<size_t>(padLen));
                minHost.resize(nThis * static_cast<size_t>(minW));
                t0 = nowSec();
                ACL_VERIFY(aclrtMemcpy(
                        distHost.data(),
                        distHost.size() * sizeof(float),
                        sc.distDev->data(),
                        distHost.size() * sizeof(float),
                        ACL_MEMCPY_DEVICE_TO_HOST));
                ACL_VERIFY(aclrtMemcpy(
                        minHost.data(),
                        minHost.size() * sizeof(float),
                        sc.minDev->data(),
                        minHost.size() * sizeof(float),
                        ACL_MEMCPY_DEVICE_TO_HOST));
                tD2h += nowSec() - t0;
                t0 = nowSec();
                addChunkToHeapsOmp(
                        jobs.data() + begin,
                        nThis,
                        n,
                        padLen,
                        minW,
                        coarseK,
                        distHost.data(),
                        minHost.data(),
                        lists,
                        outDis,
                        outLab,
                        metricIsIp,
                        (idFilter.mode != kRabitqFilterNone) ? &idFilter
                                                             : nullptr);
                tHeap += nowSec() - t0;
            }
            begin = end;
            t0 = nowSec();
        }
        tTeardown += nowSec() - t0;
        if (profile) {
            fprintf(stderr,
                    "[IVFRaBitQ profile] shard=%zu jobs=%zu launches=%zu "
                    "lut_h2d=%.3fms kernel=%.3fms "
                    "topk=%.3fms d2h=%.3fms heap=%.3fms teardown=%.3fms\n",
                    shardIdx,
                    jobs.size(),
                    nLaunches,
                    tLut * 1e3,
                    tKernel * 1e3,
                    tTopk * 1e3,
                    tD2h * 1e3,
                    tHeap * 1e3,
                    tTeardown * 1e3);
        }
    };

    // Ensure persistent per-device workers (amortize aclrtSetDevice).
    auto workerFor = [&](int device) -> BoundDeviceWorker& {
        if (!deviceWorkers_) {
            deviceWorkers_ = std::make_unique<DeviceWorkerMap>();
        }
        std::lock_guard<std::mutex> lk(deviceWorkers_->mu);
        auto& slot = deviceWorkers_->byDevice[device];
        if (!slot) {
            slot = std::make_unique<BoundDeviceWorker>(device);
        }
        return *slot;
    };

    // Pre-create scratch entries on the main thread (map not thread-safe).
    std::vector<SearchScratch*> scratchPtrs(deviceShards_.size(), nullptr);
    for (size_t si = 0; si < deviceShards_.size(); ++si) {
        scratchPtrs[si] = &scratchFor(deviceShards_[si].device);
    }

    const double tShard0 = nowSec();
    auto waitAll = [](const std::vector<BoundDeviceWorker*>& ws) {
        std::exception_ptr first;
        for (auto* w : ws) {
            try {
                w->wait();
            } catch (...) {
                if (!first) {
                    first = std::current_exception();
                }
            }
        }
        if (first) {
            std::rethrow_exception(first);
        }
    };
    if (listSharded) {
        std::vector<BoundDeviceWorker*> workers;
        workers.reserve(deviceShards_.size());
        for (size_t si = 0; si < deviceShards_.size(); ++si) {
            auto& w = workerFor(deviceShards_[si].device);
            SearchScratch* scPtr = scratchPtrs[si];
            try {
                w.submit([&, si, scPtr]() { scanOneShard(si, *scPtr, 0, n); });
            } catch (...) {
                waitAll(workers);
                throw;
            }
            workers.push_back(&w);
        }
        waitAll(workers);
        mergeSearchResults_(
                shardDistances,
                shardLabels,
                n,
                coarseK,
                coarseOut.data(),
                coarseLab.data());
        std::fill(queryFinal.begin(), queryFinal.end(), 1);
    } else if (replicateParallel) {
        const size_t nd = deviceShards_.size();
        std::vector<BoundDeviceWorker*> workers;
        workers.reserve(nd);
        for (size_t si = 0; si < nd; ++si) {
            const idx_t q0 =
                    static_cast<idx_t>(static_cast<size_t>(n) * si / nd);
            const idx_t q1 =
                    static_cast<idx_t>(static_cast<size_t>(n) * (si + 1) / nd);
            auto& w = workerFor(deviceShards_[si].device);
            SearchScratch* scPtr = scratchPtrs[si];
            try {
                w.submit([&, si, scPtr, q0, q1]() {
                    scanOneShard(si, *scPtr, q0, q1);
                });
            } catch (...) {
                waitAll(workers);
                throw;
            }
            workers.push_back(&w);
        }
        waitAll(workers);
    } else {
        scanOneShard(0, *scratchPtrs[0], 0, n);
    }
    const double tR0 = nowSec();
    size_t nFinal = 0;
    for (uint8_t f : queryFinal) {
        nFinal += f ? 1 : 0;
    }
    if (nFinal == 0) {
        for (idx_t qi = 0; qi < n; ++qi) {
            if (metricIsIp) {
                heap_reorder<CMin<float, idx_t>>(
                        static_cast<size_t>(coarseK),
                        coarseOut.data() + qi * coarseK,
                        coarseLab.data() + qi * coarseK);
            } else {
                heap_reorder<CMax<float, idx_t>>(
                        static_cast<size_t>(coarseK),
                        coarseOut.data() + qi * coarseK,
                        coarseLab.data() + qi * coarseK);
            }
        }
    } else if (nFinal < static_cast<size_t>(n)) {
        for (idx_t qi = 0; qi < n; ++qi) {
            if (queryFinal[static_cast<size_t>(qi)]) {
                continue;
            }
            if (metricIsIp) {
                heap_reorder<CMin<float, idx_t>>(
                        static_cast<size_t>(coarseK),
                        coarseOut.data() + qi * coarseK,
                        coarseLab.data() + qi * coarseK);
            } else {
                heap_reorder<CMax<float, idx_t>>(
                        static_cast<size_t>(coarseK),
                        coarseOut.data() + qi * coarseK,
                        coarseLab.data() + qi * coarseK);
            }
        }
    }
    const double tR1 = nowSec();
    if (profile) {
        fprintf(stderr,
                "[IVFRaBitQ profile] scan_wall=%.3fms reorder=%.3fms n=%ld "
                "coarseK=%d shards=%zu\n",
                (tR0 - tShard0) * 1e3,
                (tR1 - tR0) * 1e3,
                (long)n,
                coarseK,
                deviceShards_.size());
    }

    if (!rabitqConfig_.needRefine) {
        std::memcpy(
                distances,
                coarseOut.data(),
                static_cast<size_t>(n) * k * sizeof(float));
        std::memcpy(
                labels,
                coarseLab.data(),
                static_cast<size_t>(n) * k * sizeof(idx_t));
        return true;
    }

    for (idx_t qi = 0; qi < n; ++qi) {
        const float* qraw = x + qi * d;
        const bool metricIsIp = metric_type == faiss::METRIC_INNER_PRODUCT;
        if (metricIsIp) {
            faiss::float_minheap_array_t heap{
                    1,
                    static_cast<size_t>(k),
                    labels + qi * k,
                    distances + qi * k};
            heap.heapify();
            for (int j = 0; j < coarseK; ++j) {
                idx_t id = coarseLab[qi * coarseK + j];
                if (id < 0) {
                    continue;
                }
                auto it = idToOffset_.find(id);
                if (it == idToOffset_.end()) {
                    continue;
                }
                const float* xb = hostVectors_.data() + it->second * d;
                float dist = fvec_inner_product(qraw, xb, d);
                heap.addn_with_ids(1, &dist, &id);
            }
            heap.reorder();
        } else {
            faiss::float_maxheap_array_t heap{
                    1,
                    static_cast<size_t>(k),
                    labels + qi * k,
                    distances + qi * k};
            heap.heapify();
            for (int j = 0; j < coarseK; ++j) {
                idx_t id = coarseLab[qi * coarseK + j];
                if (id < 0) {
                    continue;
                }
                auto it = idToOffset_.find(id);
                if (it == idToOffset_.end()) {
                    continue;
                }
                const float* xb = hostVectors_.data() + it->second * d;
                float dist = fvec_L2sqr(qraw, xb, d);
                heap.addn_with_ids(1, &dist, &id);
            }
            heap.reorder();
        }
    }
    return true;
}

void NpuIndexIVFRaBitQ::searchHost_(
        idx_t n,
        const float* x,
        int k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params,
        const idx_t* preassigned,
        int preassignedNprobe) const {
    FAISS_THROW_IF_NOT(k > 0);
    if (n == 0) {
        return;
    }
    ensureSearchOnNpu_(params);

    // 空索引（ntotal == 0）：与 CPU / NpuIndexFlat 语义对齐，返回哨兵值
    // （label = -1，L2 -> FLT_MAX，IP -> -FLT_MAX），而不是去构建空的设备
    // 缓冲并抛 "device search buffers were not built"。
    if (ntotal == 0) {
        const size_t count = static_cast<size_t>(n) * static_cast<size_t>(k);
        const float emptyDistance = metric_type == faiss::METRIC_INNER_PRODUCT
                ? std::numeric_limits<float>::lowest()
                : std::numeric_limits<float>::max();
        std::fill(labels, labels + count, static_cast<idx_t>(-1));
        std::fill(distances, distances + count, emptyDistance);
        return;
    }

    searchNpu_(
            n, x, k, distances, labels, params, preassigned, preassignedNprobe);
}

void NpuIndexIVFRaBitQ::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params) const {
    DeviceScope scope(devices_.empty() ? 0 : devices_.front());
    FAISS_THROW_IF_NOT_MSG(k > 0, "k must be > 0");
    const double t0 = nowSec();
    searchHost_(n, x, static_cast<int>(k), distances, labels, params);
    if (rabitqProfileOn()) {
        fprintf(stderr,
                "[IVFRaBitQ profile] search() total=%.3fms n=%ld k=%ld\n",
                (nowSec() - t0) * 1e3,
                (long)n,
                (long)k);
    }
}

void NpuIndexIVFRaBitQ::searchImpl_(
        idx_t n,
        const Half* x,
        int k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params) const {
    if (n == 0) {
        return;
    }
    const size_t count = static_cast<size_t>(n) * d;
    std::vector<Half> queriesHost(count);
    {
        DeviceScope scope(devices_.front());
        ACL_VERIFY(aclrtMemcpy(
                queriesHost.data(),
                count * sizeof(Half),
                x,
                count * sizeof(Half),
                ACL_MEMCPY_DEVICE_TO_HOST));
    }
    std::vector<float> queriesFp32(count);
    halfToFloatArray(queriesFp32.data(), queriesHost.data(), count);
    searchHost_(n, queriesFp32.data(), k, distances, labels, params);
}

void NpuIndexIVFRaBitQ::search_preassigned(
        idx_t n,
        const float* x,
        idx_t k,
        const idx_t* assign,
        const float* /*centroid_dis*/,
        float* distances,
        idx_t* labels,
        bool store_pairs,
        const SearchParametersIVF* params,
        IndexIVFStats* stats) const {
    FAISS_THROW_IF_NOT_MSG(stats == nullptr, "IVF stats not supported");
    FAISS_THROW_IF_NOT_MSG(
            !store_pairs,
            "search_preassigned does not currently support store_pairs");
    FAISS_THROW_IF_NOT(is_trained);
    FAISS_THROW_IF_NOT_MSG(k > 0, "k must be > 0");
    if (n == 0) {
        return;
    }
    int nprobeUse = getCurrentNProbe_(params);
    if (nprobeUse <= 0) {
        nprobeUse = static_cast<int>(nprobe);
    }
    FAISS_THROW_IF_NOT(assign);
    searchHost_(
            n,
            x,
            static_cast<int>(k),
            distances,
            labels,
            params,
            assign,
            nprobeUse);
}

void NpuIndexIVFRaBitQ::copyFrom(const faiss::IndexIVFRaBitQ* index) {
    FAISS_THROW_IF_NOT(index);
    FAISS_THROW_IF_NOT(index->d == d);
    FAISS_THROW_IF_NOT(static_cast<idx_t>(index->nlist) == nlist);
    FAISS_THROW_IF_NOT_MSG(
            index->rabitq.nb_bits == 1,
            "NPU IVFRaBitQ only supports 1-bit codes");
    reset();
    if (quantizer && own_fields) {
        delete quantizer;
        own_fields = false;
    }
    quantizer = faiss::clone_index(index->quantizer);
    own_fields = true;
    nprobe = index->nprobe;
    is_trained = index->is_trained;
    buildOrthogonalMatrix_();
    updateQuantizer();

    FAISS_THROW_IF_NOT(index->invlists);
    const size_t packed = index->code_size;
    for (idx_t listId = 0; listId < nlist; ++listId) {
        size_t listLen = index->invlists->list_size(listId);
        if (listLen == 0) {
            continue;
        }
        const idx_t* ids = index->invlists->get_ids(listId);
        const uint8_t* codes = index->invlists->get_codes(listId);
        if (rabitqConfig_.replicateData) {
            for (auto& shard : deviceShards_) {
                DeviceScope scope(shard.device);
                shard.index->addEncodedVectors(listId, listLen, codes, ids);
            }
        } else {
            DeviceScope scope(devices_[routeDevice_(listId)]);
            shardForList_(listId)->addEncodedVectors(
                    listId, listLen, codes, ids);
        }
        index->invlists->release_ids(listId, ids);
        index->invlists->release_codes(listId, codes);
        if (rabitqConfig_.maintainHostVectors) {
            for (size_t i = 0; i < listLen; ++i) {
                idToOffset_[ids[i]] = static_cast<idx_t>(idToOffset_.size());
            }
        }
    }
    ntotal = index->ntotal;
}

void NpuIndexIVFRaBitQ::copyTo(faiss::IndexIVFRaBitQ* index) const {
    FAISS_THROW_IF_NOT(index);
    FAISS_THROW_IF_NOT_MSG(
            isIdentityOrthogonal_(),
            "cannot copy NPU IVFRaBitQ codes to CPU while a random orthogonal matrix is active");
    index->d = d;
    index->metric_type = metric_type;
    index->metric_arg = this->metric_arg;
    index->nlist = nlist;
    index->nprobe = nprobe;
    index->is_trained = is_trained;
    index->ntotal = ntotal;
    index->by_residual = true;
    index->code_size = packedCodeSize();
    index->rabitq = faiss::RaBitQuantizer(d, metric_type, 1);
    if (index->quantizer && index->own_fields) {
        delete index->quantizer;
    }
    index->quantizer = faiss::clone_index(quantizer);
    index->own_fields = true;
    auto* invlists = new faiss::ArrayInvertedLists(nlist, packedCodeSize());
    index->replace_invlists(invlists, true);
    for (idx_t listId = 0; listId < nlist; ++listId) {
        std::vector<idx_t> ids = getListIndices(listId);
        std::vector<uint8_t> codes = getListVectorData(listId, false);
        if (!ids.empty()) {
            invlists->add_entries(listId, ids.size(), ids.data(), codes.data());
        }
    }
}

idx_t NpuIndexIVFRaBitQ::getListLength(idx_t listId) const {
    if (rabitqConfig_.replicateData) {
        return deviceShards_.front().index->getListLength(listId);
    }
    idx_t n = 0;
    for (const auto& shard : deviceShards_) {
        n += shard.index->getListLength(listId);
    }
    return n;
}

std::vector<uint8_t> NpuIndexIVFRaBitQ::getListVectorData(
        idx_t listId,
        bool npuFormat) const {
    if (rabitqConfig_.replicateData || deviceShards_.size() == 1) {
        return deviceShards_.front().index->getListVectorData(
                listId, npuFormat);
    }
    std::vector<uint8_t> out;
    for (const auto& shard : deviceShards_) {
        auto part = shard.index->getListVectorData(listId, false);
        out.insert(out.end(), part.begin(), part.end());
    }
    if (npuFormat) {
        // Rebuild npu layout from concatenated CPU packed codes.
        const size_t packed = packedCodeSize();
        const size_t n = out.size() / packed;
        const size_t codePart = (static_cast<size_t>(d) + 7) / 8;
        std::vector<uint8_t> npu(n * codePart + 2 * n * sizeof(float));
        uint8_t* codes = npu.data();
        uint8_t* l2 = codes + n * codePart;
        uint8_t* l1 = l2 + n * sizeof(float);
        for (size_t i = 0; i < n; ++i) {
            const uint8_t* src = out.data() + i * packed;
            std::memcpy(codes + i * codePart, src, codePart);
            std::memcpy(l2 + i * sizeof(float), src + codePart, sizeof(float));
            std::memcpy(
                    l1 + i * sizeof(float),
                    src + codePart + sizeof(float),
                    sizeof(float));
        }
        return npu;
    }
    return out;
}

std::vector<idx_t> NpuIndexIVFRaBitQ::getListIndices(idx_t listId) const {
    if (rabitqConfig_.replicateData || deviceShards_.size() == 1) {
        return deviceShards_.front().index->getListIndices(listId);
    }
    std::vector<idx_t> out;
    for (const auto& shard : deviceShards_) {
        auto part = shard.index->getListIndices(listId);
        out.insert(out.end(), part.begin(), part.end());
    }
    return out;
}

void NpuIndexIVFRaBitQ::reset() {
    shutdownSearchWorkers_();
    for (auto& shard : deviceShards_) {
        DeviceScope scope(shard.device);
        shard.index->reset();
    }
    ntotal = 0;
    hostVectors_.clear();
    idToOffset_.clear();
}

size_t NpuIndexIVFRaBitQ::remove_ids(const IDSelector& sel) {
    size_t removed = 0;
    std::vector<idx_t> toDrop;
    for (idx_t listId = 0; listId < nlist; ++listId) {
        std::vector<idx_t> drop;
        auto ids = getListIndices(listId);
        for (idx_t id : ids) {
            if (sel.is_member(id)) {
                drop.push_back(id);
            }
        }
        if (drop.empty()) {
            continue;
        }
        toDrop.insert(toDrop.end(), drop.begin(), drop.end());
        if (rabitqConfig_.replicateData) {
            for (auto& shard : deviceShards_) {
                DeviceScope scope(shard.device);
                shard.index->removeIds(listId, drop);
            }
            removed += drop.size();
        } else {
            DeviceScope scope(devices_[routeDevice_(listId)]);
            removed += shardForList_(listId)->removeIds(listId, drop);
        }
    }
    ntotal -= static_cast<idx_t>(removed);
    for (idx_t id : toDrop) {
        idToOffset_.erase(id);
    }
    return removed;
}

std::vector<idx_t> NpuIndexIVFRaBitQ::update(
        idx_t n,
        const float* x,
        const idx_t* ids) {
    FAISS_THROW_IF_NOT(ids);
    std::vector<idx_t> missing;
    std::unordered_set<idx_t> existed;
    if (rabitqConfig_.maintainHostVectors && !idToOffset_.empty()) {
        for (idx_t i = 0; i < n; ++i) {
            if (idToOffset_.count(ids[i])) {
                existed.insert(ids[i]);
            } else {
                missing.push_back(ids[i]);
            }
        }
    } else {
        for (idx_t i = 0; i < n; ++i) {
            bool found = false;
            for (idx_t listId = 0; listId < nlist && !found; ++listId) {
                auto listIds = getListIndices(listId);
                found = std::find(listIds.begin(), listIds.end(), ids[i]) !=
                        listIds.end();
            }
            if (found) {
                existed.insert(ids[i]);
            } else {
                missing.push_back(ids[i]);
            }
        }
    }
    struct IDSel : IDSelector {
        const idx_t* ids;
        idx_t n;
        bool is_member(idx_t id) const override {
            for (idx_t i = 0; i < n; ++i) {
                if (ids[i] == id) {
                    return true;
                }
            }
            return false;
        }
    } sel;
    sel.ids = ids;
    sel.n = n;
    remove_ids(sel);
    std::vector<idx_t> addIds;
    std::vector<float> addX;
    addIds.reserve(n);
    addX.reserve(static_cast<size_t>(n) * d);
    for (idx_t i = 0; i < n; ++i) {
        if (!existed.count(ids[i])) {
            continue;
        }
        addIds.push_back(ids[i]);
        addX.insert(addX.end(), x + i * d, x + (i + 1) * d);
    }
    if (!addIds.empty()) {
        add_with_ids(
                static_cast<idx_t>(addIds.size()), addX.data(), addIds.data());
    }
    return missing;
}

void NpuIndexIVFRaBitQ::mergeSearchResults_(
        const std::vector<std::vector<float>>& shardDistances,
        const std::vector<std::vector<idx_t>>& shardLabels,
        idx_t n,
        int k,
        float* distances,
        idx_t* labels) const {
    const size_t nd = shardDistances.size();
    const bool metricIsIp = metric_type == faiss::METRIC_INNER_PRODUCT;
    // Do not use HeapArray::heapify here — it always OpenMP-forks and
    // dominated multi-shard search wall time for small nq.
    for (idx_t qi = 0; qi < n; ++qi) {
        float* dis = distances + qi * k;
        idx_t* lab = labels + qi * k;
        if (metricIsIp) {
            heap_heapify<CMin<float, idx_t>>(static_cast<size_t>(k), dis, lab);
            for (size_t di = 0; di < nd; ++di) {
                heap_addn<CMin<float, idx_t>>(
                        static_cast<size_t>(k),
                        dis,
                        lab,
                        shardDistances[di].data() + qi * k,
                        shardLabels[di].data() + qi * k,
                        static_cast<size_t>(k));
            }
            heap_reorder<CMin<float, idx_t>>(static_cast<size_t>(k), dis, lab);
        } else {
            heap_heapify<CMax<float, idx_t>>(static_cast<size_t>(k), dis, lab);
            for (size_t di = 0; di < nd; ++di) {
                heap_addn<CMax<float, idx_t>>(
                        static_cast<size_t>(k),
                        dis,
                        lab,
                        shardDistances[di].data() + qi * k,
                        shardLabels[di].data() + qi * k,
                        static_cast<size_t>(k));
            }
            heap_reorder<CMax<float, idx_t>>(static_cast<size_t>(k), dis, lab);
        }
    }
}

} // namespace npu
} // namespace faiss
