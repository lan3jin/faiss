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

#ifndef AICPU_KERNEL_TENSOR_H
#define AICPU_KERNEL_TENSOR_H

namespace aicpu {
template <typename T>
class KernelTensor {
   public:
    KernelTensor() = delete;

    KernelTensor(Tensor* tensor) {
        data_ = static_cast<T*>(tensor->GetData());
        dims_ = tensor->GetTensorShape()->GetDimSizes();
        dim_ = dims_.size();
        strides_.resize(dim_);
        int64_t stride = 1;
        for (int i = dim_ - 1; i >= 0; i--) {
            strides_[i] = stride;
            stride *= dims_[i];
        }
    }

    T* GetSubTensorDim0(int64_t dim0) {
        if (dim_ < 1) { // must has least 1 dim
            return data_;
        }
        // return pointer to Tensor[dim0]
        return data_ + dim0 * strides_[0];
    }

    T* GetSubTensorDim1(int64_t dim0, int64_t dim1) {
        if (dim_ < 2) { // must has least 2 dim
            return data_;
        }
        // return pointer to Tensor[dim0][dim1]
        return data_ + dim0 * strides_[0] + dim1 * strides_[1];
    }

    T* GetSubTensorDim2(int64_t dim0, int64_t dim1, int64_t dim2) {
        if (dim_ < 3) { // must has least 3 dim
            return data_;
        }
        // return pointer to Tensor[dim0][dim1][dim2]
        return data_ + dim0 * strides_[0] + dim1 * strides_[1] +
                dim2 * strides_[2];
    }

    T* GetSubTensorDim3(
            int64_t dim0,
            int64_t dim1,
            int64_t dim2,
            int64_t dim3) {
        if (dim_ < 4) { // must has least 4 dim
            return data_;
        }
        // return pointer to Tensor[dim0][dim1][dim2][dim3]
        return data_ + dim0 * strides_[0] + dim1 * strides_[1] +
                dim2 * strides_[2] + dim3 * strides_[3];
    }

   private:
    T* data_;

    size_t dim_;
    std::vector<int64_t> dims_;
    std::vector<int64_t> strides_;
};
} // namespace aicpu

#endif
