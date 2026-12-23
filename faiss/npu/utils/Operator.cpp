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

#include <faiss/npu/utils/Operator.h>

#include <cstdlib>
#include <mutex>

namespace faiss {
namespace npu {

bool OperatorManager::initModelDirOnce() {
    std::string dir;
    if (const char* envCompat = std::getenv("MX_INDEX_MODELPATH")) {
        dir = envCompat;
    } else {
        dir = "modelpath";
    }

    if (dir.empty()) {
        return false;
    }

    OperatorManager::setModelDirOnce(dir);
    return true;
}

void OperatorManager::setModelDirOnce(const std::string& dir) {
    static std::mutex mtx;
    static bool isSet = false;

    std::lock_guard<std::mutex> lock(mtx);
    if (isSet) {
        return;
    }

    auto ret = aclopSetModelDir(dir.c_str());
    FAISS_THROW_IF_NOT_FMT(
            ret == ACL_ERROR_NONE || ret == ACL_ERROR_REPEAT_INITIALIZE,
            "aclopSetModelDir(%s) failed with ACL error %d",
            dir.c_str(),
            (int)ret);

    isSet = true;
}

OpDesc::OpDesc(std::string opType) : opType_(std::move(opType)) {
    opAttr_ = aclopCreateAttr();
    FAISS_THROW_IF_NOT_MSG(opAttr_, "aclopCreateAttr returned null");
}

OpDesc::OpDesc(OpDesc&& other) noexcept {
    *this = std::move(other);
}

OpDesc& OpDesc::operator=(OpDesc&& other) noexcept {
    if (this == &other) {
        return *this;
    }

    for (auto* d : inputDesc_) {
        aclDestroyTensorDesc(d);
    }
    for (auto* d : outputDesc_) {
        aclDestroyTensorDesc(d);
    }
    if (opAttr_) {
        aclopDestroyAttr(opAttr_);
    }

    opType_ = std::move(other.opType_);
    inputDesc_ = std::move(other.inputDesc_);
    outputDesc_ = std::move(other.outputDesc_);
    opAttr_ = other.opAttr_;

    other.opAttr_ = nullptr;
    other.inputDesc_.clear();
    other.outputDesc_.clear();

    return *this;
}

OpDesc::~OpDesc() {
    for (auto* d : inputDesc_) {
        aclDestroyTensorDesc(d);
    }
    for (auto* d : outputDesc_) {
        aclDestroyTensorDesc(d);
    }
    if (opAttr_) {
        aclopDestroyAttr(opAttr_);
        opAttr_ = nullptr;
    }
}

OpDesc& OpDesc::addInputTensorDesc(
        aclDataType dataType,
        int numDims,
        const int64_t* dims,
        aclFormat format) {
    auto* desc = aclCreateTensorDesc(dataType, numDims, dims, format);
    FAISS_THROW_IF_NOT_MSG(desc, "aclCreateTensorDesc returned null for input");
    inputDesc_.push_back(desc);
    return *this;
}

OpDesc& OpDesc::addOutputTensorDesc(
        aclDataType dataType,
        int numDims,
        const int64_t* dims,
        aclFormat format) {
    auto* desc = aclCreateTensorDesc(dataType, numDims, dims, format);
    FAISS_THROW_IF_NOT_MSG(
            desc, "aclCreateTensorDesc returned null for output");
    outputDesc_.push_back(desc);
    return *this;
}

Operator::Operator(OpDesc desc) : desc_(std::move(desc)) {}

Operator::~Operator() {
    if (handle_) {
        aclopDestroyHandle(handle_);
        handle_ = nullptr;
    }
}

void Operator::init() {
    // Ensure the offline model dir is configured (if applicable) before
    // creating any operator handles. This keeps model-dir policy within
    // operator code, avoiding coupling with resource initialization.
    (void)OperatorManager::initModelDirOnce();

    FAISS_THROW_IF_NOT_MSG(!handle_, "Operator::init called twice");

    const int numInputs = (int)desc_.inputDescs().size();
    const int numOutputs = (int)desc_.outputDescs().size();

    auto ret = aclopCreateHandle(
            desc_.opType().c_str(),
            numInputs,
            desc_.inputDescs().data(),
            numOutputs,
            desc_.outputDescs().data(),
            desc_.opAttr(),
            &handle_);
    FAISS_THROW_IF_NOT_FMT(
            ret == ACL_ERROR_NONE,
            "aclopCreateHandle(%s) failed with ACL error %d",
            desc_.opType().c_str(),
            (int)ret);
    FAISS_THROW_IF_NOT_MSG(
            handle_, "aclopCreateHandle succeeded but returned null handle");
}

void Operator::exec(
        const std::vector<const aclDataBuffer*>& inputBuffers,
        const std::vector<aclDataBuffer*>& outputBuffers,
        aclrtStream stream) const {
    FAISS_THROW_IF_NOT_MSG(handle_, "Operator::exec called before init()");
    FAISS_THROW_IF_NOT_FMT(
            (int)inputBuffers.size() == (int)desc_.inputDescs().size(),
            "inputBuffers size mismatch: got %d expected %d",
            (int)inputBuffers.size(),
            (int)desc_.inputDescs().size());
    FAISS_THROW_IF_NOT_FMT(
            (int)outputBuffers.size() == (int)desc_.outputDescs().size(),
            "outputBuffers size mismatch: got %d expected %d",
            (int)outputBuffers.size(),
            (int)desc_.outputDescs().size());

    auto ret = aclopExecWithHandle(
            handle_,
            (int)inputBuffers.size(),
            inputBuffers.data(),
            (int)outputBuffers.size(),
            outputBuffers.data(),
            stream);
    FAISS_THROW_IF_NOT_FMT(
            ret == ACL_ERROR_NONE,
            "aclopExecWithHandle(%s) failed with ACL error %d",
            desc_.opType().c_str(),
            (int)ret);
}

size_t Operator::getInputNumDims(int index) const {
    FAISS_THROW_IF_NOT_FMT(
            index >= 0 && index < (int)desc_.inputDescs().size(),
            "bad input index %d",
            index);
    return aclGetTensorDescNumDims(desc_.inputDescs()[(size_t)index]);
}

int64_t Operator::getInputDim(int index, int dimIndex) const {
    FAISS_THROW_IF_NOT_FMT(
            index >= 0 && index < (int)desc_.inputDescs().size(),
            "bad input index %d",
            index);
    FAISS_THROW_IF_NOT_FMT(
            dimIndex >= 0 && dimIndex < (int)getInputNumDims(index),
            "bad dim index %d",
            dimIndex);
    int64_t dimSize = 0;
    auto ret = aclGetTensorDescDimV2(
            desc_.inputDescs()[(size_t)index], (size_t)dimIndex, &dimSize);
    FAISS_THROW_IF_NOT_FMT(
            ret == ACL_ERROR_NONE,
            "aclGetTensorDescDimV2 failed with ACL error %d",
            (int)ret);
    return dimSize;
}

size_t Operator::getInputSizeBytes(int index) const {
    FAISS_THROW_IF_NOT_FMT(
            index >= 0 && index < (int)desc_.inputDescs().size(),
            "bad input index %d",
            index);
    return aclGetTensorDescSize(desc_.inputDescs()[(size_t)index]);
}

size_t Operator::getOutputNumDims(int index) const {
    FAISS_THROW_IF_NOT_FMT(
            index >= 0 && index < (int)desc_.outputDescs().size(),
            "bad output index %d",
            index);
    return aclGetTensorDescNumDims(desc_.outputDescs()[(size_t)index]);
}

int64_t Operator::getOutputDim(int index, int dimIndex) const {
    FAISS_THROW_IF_NOT_FMT(
            index >= 0 && index < (int)desc_.outputDescs().size(),
            "bad output index %d",
            index);
    FAISS_THROW_IF_NOT_FMT(
            dimIndex >= 0 && dimIndex < (int)getOutputNumDims(index),
            "bad dim index %d",
            dimIndex);
    int64_t dimSize = 0;
    auto ret = aclGetTensorDescDimV2(
            desc_.outputDescs()[(size_t)index], (size_t)dimIndex, &dimSize);
    FAISS_THROW_IF_NOT_FMT(
            ret == ACL_ERROR_NONE,
            "aclGetTensorDescDimV2 failed with ACL error %d",
            (int)ret);
    return dimSize;
}

size_t Operator::getOutputSizeBytes(int index) const {
    FAISS_THROW_IF_NOT_FMT(
            index >= 0 && index < (int)desc_.outputDescs().size(),
            "bad output index %d",
            index);
    return aclGetTensorDescSize(desc_.outputDescs()[(size_t)index]);
}

UniqueDataBuffer makeDataBuffer(void* data, size_t bytes) {
    auto* buf = aclCreateDataBuffer(data, bytes);
    FAISS_THROW_IF_NOT_MSG(buf, "aclCreateDataBuffer returned null");
    return UniqueDataBuffer(buf);
}

} // namespace npu
} // namespace faiss
