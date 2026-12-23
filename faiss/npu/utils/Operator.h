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

#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <faiss/impl/FaissAssert.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace faiss {
namespace npu {

/**
 * Sets ACL custom operator model directory once per process.
 *
 * Call this before creating handles for custom operators that are loaded from
 * a model directory.
 */
class OperatorManager {
   public:
    /// Configure the offline/custom operator model directory once per process,
    /// based on environment configuration:
    /// - `MX_INDEX_MODELPATH` if set, otherwise `"modelpath"`.
    /// Returns true if we attempted to configure the offline model dir.
    static bool initModelDirOnce();

    static void setModelDirOnce(const std::string& dir);
};

/**
 * Operator descriptor: op type + input/output tensor descriptors + attributes.
 */
class OpDesc {
   public:
    explicit OpDesc(std::string opType);

    OpDesc(OpDesc&& other) noexcept;
    OpDesc& operator=(OpDesc&& other) noexcept;

    OpDesc(const OpDesc&) = delete;
    OpDesc& operator=(const OpDesc&) = delete;

    ~OpDesc();

    OpDesc& addInputTensorDesc(
            aclDataType dataType,
            int numDims,
            const int64_t* dims,
            aclFormat format);

    OpDesc& addOutputTensorDesc(
            aclDataType dataType,
            int numDims,
            const int64_t* dims,
            aclFormat format);

    const std::string& opType() const {
        return opType_;
    }

    const std::vector<const aclTensorDesc*>& inputDescs() const {
        return inputDesc_;
    }

    const std::vector<const aclTensorDesc*>& outputDescs() const {
        return outputDesc_;
    }

    aclopAttr* opAttr() const {
        return opAttr_;
    }

   private:
    std::string opType_;
    std::vector<const aclTensorDesc*> inputDesc_;
    std::vector<const aclTensorDesc*> outputDesc_;
    aclopAttr* opAttr_{nullptr};
};

/**
 * RAII wrapper around `aclopHandle`, created from `OpDesc`.
 */
class Operator {
   public:
    explicit Operator(OpDesc desc);

    Operator(Operator&&) = delete;
    Operator& operator=(Operator&&) = delete;
    Operator(const Operator&) = delete;
    Operator& operator=(const Operator&) = delete;

    ~Operator();

    /// Create the internal `aclopHandle`.
    void init();

    /// Execute the operator on `stream`.
    void exec(
            const std::vector<const aclDataBuffer*>& inputBuffers,
            const std::vector<aclDataBuffer*>& outputBuffers,
            aclrtStream stream) const;

    size_t getInputNumDims(int index) const;
    int64_t getInputDim(int index, int dimIndex) const;
    size_t getInputSizeBytes(int index) const;

    size_t getOutputNumDims(int index) const;
    int64_t getOutputDim(int index, int dimIndex) const;
    size_t getOutputSizeBytes(int index) const;

   private:
    OpDesc desc_;
    aclopHandle* handle_{nullptr};
};

struct DataBufferDeleter {
    void operator()(aclDataBuffer* p) const noexcept {
        if (p) {
            aclDestroyDataBuffer(p);
        }
    }
};

using UniqueDataBuffer = std::unique_ptr<aclDataBuffer, DataBufferDeleter>;

/// Convenience wrapper for `aclCreateDataBuffer` + RAII destruction.
UniqueDataBuffer makeDataBuffer(void* data, size_t bytes);

} // namespace npu
} // namespace faiss
