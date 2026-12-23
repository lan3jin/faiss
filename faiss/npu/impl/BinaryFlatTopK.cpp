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

#include <faiss/npu/impl/BinaryFlatTopK.h>
#include <faiss/npu/utils/DeviceUtils.h>

#include <faiss/impl/FaissAssert.h>

#include <aclnnop/aclnn_topk.h>
#include <dlfcn.h>

#include <array>
#include <memory>
#include <mutex>

namespace faiss {
namespace npu {
namespace BinaryFlatTopK {

namespace {

// Shape limits accepted by the generated kernels.
constexpr uint32_t kMaxBatch = 256;
constexpr uint32_t kMaxK = 256;

// Signatures must match the ascends-generated aclrtlaunch_*.h wrappers
// exactly (uint32_t return, numBlocks/stream first, void* GM_ADDR params).
using PrepareFunc = uint32_t (*)(
        uint32_t numBlocks,
        aclrtStream stream,
        void* dist,
        void* pairs,
        void* summaries,
        uint32_t batch,
        uint32_t total,
        uint32_t width);
using GatherFunc = uint32_t (*)(
        uint32_t numBlocks,
        aclrtStream stream,
        void* dist,
        void* groups,
        void* candidates,
        uint32_t batch,
        uint32_t total,
        uint32_t selected,
        uint32_t candidateWidth);
using LabelsFunc = uint32_t (*)(
        uint32_t numBlocks,
        aclrtStream stream,
        void* groups,
        void* ranks,
        void* scores,
        void* labels,
        uint32_t batch,
        uint32_t total,
        uint32_t selected,
        uint32_t k,
        uint64_t pageOffset);
using MergeFunc = uint32_t (*)(
        uint32_t numBlocks,
        aclrtStream stream,
        void* currentScores,
        void* currentLabels,
        void* bestScores,
        void* bestLabels,
        uint32_t batch,
        uint32_t k);

// Lazily open the opapi library (the kernels are linked into it) and resolve
// the four launch wrappers. A missing library only disables the device TopK
// path.
struct KernelFuncs {
    PrepareFunc prepare{nullptr};
    GatherFunc gather{nullptr};
    LabelsFunc labels{nullptr};
    MergeFunc merge{nullptr};
    bool loaded{false};

    void Load() {
        if (loaded) {
            return;
        }
        void* handle = getTopkBinaryFlatKernelsLibHandler();
        if (handle == nullptr) {
            return;
        }

        prepare = reinterpret_cast<PrepareFunc>(
                dlsym(handle, "aclrtlaunch_faiss_topk_binary_flat_prepare"));
        gather = reinterpret_cast<GatherFunc>(
                dlsym(handle, "aclrtlaunch_faiss_topk_binary_flat_gather"));
        labels = reinterpret_cast<LabelsFunc>(
                dlsym(handle, "aclrtlaunch_faiss_topk_binary_flat_labels"));
        merge = reinterpret_cast<MergeFunc>(
                dlsym(handle, "aclrtlaunch_faiss_topk_binary_flat_merge"));

        loaded = prepare != nullptr && gather != nullptr && labels != nullptr &&
                merge != nullptr;
    }
};

const KernelFuncs& getKernels() {
    static KernelFuncs kernels;
    static std::mutex mutex;
    // Retry when a previous lookup failed: LD_LIBRARY_PATH / custom OPP path
    // may be configured after the first query attempt.
    if (!kernels.loaded) {
        std::lock_guard<std::mutex> guard(mutex);
        kernels.Load();
    }
    return kernels;
}

void Check(int status, const char* operation) {
    if (status != 0) {
        const char* detail = aclGetRecentErrMsg();
        FAISS_THROW_FMT(
                "%s status=%d %s", operation, status, detail ? detail : "");
    }
}

struct TensorViews {
    std::array<aclTensor*, 6> items{};
    size_t count{0};

    ~TensorViews() {
        for (auto tensor : items) {
            if (tensor != nullptr) {
                aclDestroyTensor(tensor);
            }
        }
    }

    void Add(aclTensor* tensor) {
        items[count++] = tensor;
    }
};

} // namespace

bool IsAvailable() {
    return getKernels().loaded;
}

void Select(
        void* dist,
        void* pairs,
        void* outScores,
        void* outLabels,
        void* scratch,
        uint32_t batch,
        uint32_t total,
        uint32_t k,
        uint64_t pageOffset,
        aclrtStream stream,
        uint32_t coreCount) {
    if (!getKernels().loaded) {
        FAISS_THROW_MSG("BinaryFlatTopK: kernels library is not available");
    }
    if (batch == 0 || batch > kMaxBatch || total == 0 || total > MAX_PAGE ||
        k == 0 || k > kMaxK || coreCount == 0) {
        FAISS_THROW_MSG("Unsupported BinaryFlatTopK shape");
    }

    const uint32_t width = Width(total);
    const uint32_t selected = Selected(total, k);
    const uint32_t candidateWidth = CandidateWidth(total, k);
    auto next = static_cast<uint8_t*>(scratch);
    auto allocate = [&](size_t bytes) {
        auto result = next;
        next += Align(bytes);
        return result;
    };
    auto summaries = allocate(batch * width * sizeof(uint16_t));
    auto groupScores = allocate(batch * selected * sizeof(uint16_t));
    auto groups = allocate(batch * selected * sizeof(int64_t));
    auto candidates = allocate(batch * candidateWidth * sizeof(uint16_t));
    auto ranks = allocate(batch * k * sizeof(int64_t));
    auto currentScores = allocate(batch * k * sizeof(uint16_t));
    auto currentLabels = allocate(batch * k * sizeof(int64_t));
    if (pageOffset == 0) {
        currentScores = static_cast<uint8_t*>(outScores);
        currentLabels = static_cast<uint8_t*>(outLabels);
    }
    void* workspace = next;

    TensorViews views;
    auto view = [&](void* data, int64_t columns, aclDataType type) {
        const int64_t shape[] = {static_cast<int64_t>(batch), columns};
        const int64_t strides[] = {columns, 1};
        auto tensor = aclCreateTensor(
                shape, 2, type, strides, 0, ACL_FORMAT_ND, shape, 2, data);
        if (tensor == nullptr) {
            FAISS_THROW_MSG("BinaryFlatTopK aclCreateTensor failed");
        }
        views.Add(tensor);
        return tensor;
    };
    auto summariesView = view(summaries, (int64_t)width, ACL_FLOAT16);
    auto groupScoresView = view(groupScores, (int64_t)selected, ACL_FLOAT16);
    auto groupsView = view(groups, (int64_t)selected, ACL_INT64);
    auto candidatesView =
            view(candidates, (int64_t)candidateWidth, ACL_FLOAT16);
    auto scoresView = view(currentScores, (int64_t)k, ACL_FLOAT16);
    auto ranksView = view(ranks, (int64_t)k, ACL_INT64);

    uint64_t summaryBytes = 0, candidateBytes = 0;
    aclOpExecutor* summaryExecutor = nullptr;
    aclOpExecutor* candidateExecutor = nullptr;
    Check(aclnnTopkGetWorkspaceSize(
                  summariesView,
                  (int64_t)selected,
                  -1,
                  true,
                  true,
                  groupScoresView,
                  groupsView,
                  &summaryBytes,
                  &summaryExecutor),
          "BinaryFlatTopK summary workspace");
    Check(aclnnTopkGetWorkspaceSize(
                  candidatesView,
                  (int64_t)k,
                  -1,
                  true,
                  true,
                  scoresView,
                  ranksView,
                  &candidateBytes,
                  &candidateExecutor),
          "BinaryFlatTopK candidate workspace");

    auto release = [stream](void* memory) {
        // Also wait during exception unwinding before releasing asynchronously
        // used memory.
        aclrtSynchronizeStream(stream);
        aclrtFree(memory);
    };
    std::unique_ptr<void, decltype(release)> expandedWorkspace(
            nullptr, release);
    const uint64_t required = std::max(summaryBytes, candidateBytes);
    if (required > WORKSPACE) {
        void* memory = nullptr;
        Check(aclrtMalloc(&memory, required, ACL_MEM_MALLOC_NORMAL_ONLY),
              "BinaryFlatTopK workspace allocation");
        expandedWorkspace.reset(memory);
        workspace = memory;
    }

    const auto& kernels = getKernels();

    // K selected burst maxima provide K candidates no worse than any omitted
    // burst.
    Check(kernels.prepare(
                  coreCount,
                  stream,
                  dist,
                  pairs,
                  summaries,
                  batch,
                  total,
                  width),
          "BinaryFlatTopK prepare");
    Check(aclnnTopk(workspace, summaryBytes, summaryExecutor, stream),
          "BinaryFlatTopK summary TopK");
    Check(kernels.gather(
                  coreCount,
                  stream,
                  dist,
                  groups,
                  candidates,
                  batch,
                  total,
                  selected,
                  candidateWidth),
          "BinaryFlatTopK gather");
    Check(aclnnTopk(workspace, candidateBytes, candidateExecutor, stream),
          "BinaryFlatTopK candidate TopK");
    Check(kernels.labels(
                  coreCount,
                  stream,
                  groups,
                  ranks,
                  currentScores,
                  currentLabels,
                  batch,
                  total,
                  selected,
                  k,
                  pageOffset),
          "BinaryFlatTopK labels");
    if (pageOffset != 0) {
        Check(kernels.merge(
                      coreCount,
                      stream,
                      currentScores,
                      currentLabels,
                      outScores,
                      outLabels,
                      batch,
                      k),
              "BinaryFlatTopK merge");
    }
    Check(aclrtSynchronizeStream(stream), "BinaryFlatTopK synchronize");
}

} // namespace BinaryFlatTopK
} // namespace npu
} // namespace faiss
