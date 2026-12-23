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

#include <faiss/npu/utils/OpManager.h>

namespace faiss {
namespace npu {

void OpsManager::initialize(size_t numGroups) {
    std::lock_guard<std::mutex> lock(mtx_);
    ops_.clear();
    ops_.resize(numGroups);
}

void OpsManager::uninitialize() {
    std::lock_guard<std::mutex> lock(mtx_);
    ops_.clear();
}

std::map<OpsMngKey, std::unique_ptr<Operator>>& OpsManager::getOps(int group) {
    FAISS_THROW_IF_NOT_MSG(group >= 0, "group must be >= 0");
    std::lock_guard<std::mutex> lock(mtx_);
    FAISS_THROW_IF_NOT_FMT(
            group < (int)ops_.size(),
            "group out of range: %d (numGroups=%d)",
            group,
            (int)ops_.size());
    return ops_[(size_t)group];
}

void OpsManager::resetOp(
        const std::string& opTypeName,
        int group,
        const OpsMngKey& opsKey,
        const std::vector<std::pair<aclDataType, std::vector<int64_t>>>& input,
        const std::vector<std::pair<aclDataType, std::vector<int64_t>>>& output,
        bool initNow) {
    FAISS_THROW_IF_NOT_MSG(group >= 0, "group must be >= 0");

    std::lock_guard<std::mutex> lock(mtx_);
    FAISS_THROW_IF_NOT_FMT(
            group < (int)ops_.size(),
            "group out of range: %d (numGroups=%d)",
            group,
            (int)ops_.size());

    OpDesc desc(opTypeName);
    for (const auto& d : input) {
        FAISS_THROW_IF_NOT_MSG(!d.second.empty(), "input dims is empty");
        desc.addInputTensorDesc(
                d.first, (int)d.second.size(), d.second.data(), ACL_FORMAT_ND);
    }
    for (const auto& d : output) {
        FAISS_THROW_IF_NOT_MSG(!d.second.empty(), "output dims is empty");
        desc.addOutputTensorDesc(
                d.first, (int)d.second.size(), d.second.data(), ACL_FORMAT_ND);
    }

    auto op = std::make_unique<Operator>(std::move(desc));
    if (initNow) {
        op->init();
    }

    ops_[(size_t)group][opsKey] = std::move(op);
}

void OpsManager::runOp(
        int group,
        const OpsMngKey& opsKey,
        const std::vector<const DeviceTensorBase*>& input,
        const std::vector<const DeviceTensorBase*>& output,
        aclrtStream stream) {
    FAISS_THROW_IF_NOT_MSG(group >= 0, "group must be >= 0");

    std::unique_ptr<Operator>* opPtr = nullptr;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        FAISS_THROW_IF_NOT_FMT(
                group < (int)ops_.size(),
                "group out of range: %d (numGroups=%d)",
                group,
                (int)ops_.size());

        auto& m = ops_[(size_t)group];
        auto it = m.find(opsKey);
        FAISS_THROW_IF_NOT_MSG(
                it != m.end(), "operator not found for (group, opsKey)");
        opPtr = &it->second;
    }

    FAISS_THROW_IF_NOT_MSG(opPtr && opPtr->get(), "operator pointer is null");

    std::vector<UniqueDataBuffer> inOwned;
    std::vector<UniqueDataBuffer> outOwned;
    inOwned.reserve(input.size());
    outOwned.reserve(output.size());

    std::vector<const aclDataBuffer*> inRaw;
    std::vector<aclDataBuffer*> outRaw;
    inRaw.reserve(input.size());
    outRaw.reserve(output.size());

    for (const auto* t : input) {
        FAISS_THROW_IF_NOT_MSG(t, "input tensor is null");
        auto buf = makeDataBuffer(t->getVoidData(), t->getSizeInBytes());
        inRaw.push_back(buf.get());
        inOwned.push_back(std::move(buf));
    }

    for (const auto* t : output) {
        FAISS_THROW_IF_NOT_MSG(t, "output tensor is null");
        auto buf = makeDataBuffer(t->getVoidData(), t->getSizeInBytes());
        outRaw.push_back(buf.get());
        outOwned.push_back(std::move(buf));
    }

    (*opPtr)->exec(inRaw, outRaw, stream);
}

} // namespace npu
} // namespace faiss
