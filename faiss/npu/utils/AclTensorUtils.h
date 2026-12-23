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
#include <aclnn/aclnn_base.h>

namespace faiss {
namespace npu {

/// RAII helper for a single aclTensor lifecycle.
class AclTensorGuard {
   public:
    explicit AclTensorGuard(aclTensor* tensor = nullptr) : tensor_(tensor) {}

    ~AclTensorGuard() {
        reset();
    }

    AclTensorGuard(const AclTensorGuard&) = delete;
    AclTensorGuard& operator=(const AclTensorGuard&) = delete;

    AclTensorGuard(AclTensorGuard&& other) noexcept : tensor_(other.tensor_) {
        other.tensor_ = nullptr;
    }

    AclTensorGuard& operator=(AclTensorGuard&& other) noexcept {
        if (this != &other) {
            reset();
            tensor_ = other.tensor_;
            other.tensor_ = nullptr;
        }
        return *this;
    }

    aclTensor* get() const {
        return tensor_;
    }

    aclTensor** put() {
        reset();
        return &tensor_;
    }

    operator aclTensor*() const {
        return tensor_;
    }

    explicit operator bool() const {
        return tensor_ != nullptr;
    }

    void reset() {
        if (tensor_ != nullptr) {
            aclDestroyTensor(tensor_);
            tensor_ = nullptr;
        }
    }

   private:
    aclTensor* tensor_ = nullptr;
};

} // namespace npu
} // namespace faiss
