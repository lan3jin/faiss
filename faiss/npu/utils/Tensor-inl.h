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
#include <cstring>
#include <limits>
#include <utility>

namespace faiss {
namespace npu {

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
__host__ __device__ Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::Tensor()
        : data_(nullptr) {
    static_assert(Dim > 0, "must have > 0 dimensions");

    for (int i = 0; i < Dim; ++i) {
        size_[i] = 0;
        stride_[i] = (IndexT)1;
    }
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
__host__ __device__ Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::Tensor(
        Tensor<T, Dim, InnerContig, IndexT, PtrTraits>& t) {
    this->operator=(t);
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
__host__ __device__ Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::Tensor(
        Tensor<T, Dim, InnerContig, IndexT, PtrTraits>&& t) {
    this->operator=(std::move(t));
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
__host__ __device__ Tensor<T, Dim, InnerContig, IndexT, PtrTraits>& Tensor<
        T,
        Dim,
        InnerContig,
        IndexT,
        PtrTraits>::operator=(Tensor<T, Dim, InnerContig, IndexT, PtrTraits>&
                                      t) {
    data_ = t.data_;
    for (int i = 0; i < Dim; ++i) {
        size_[i] = t.size_[i];
        stride_[i] = t.stride_[i];
    }

    return *this;
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
__host__ __device__ Tensor<T, Dim, InnerContig, IndexT, PtrTraits>& Tensor<
        T,
        Dim,
        InnerContig,
        IndexT,
        PtrTraits>::operator=(Tensor<T, Dim, InnerContig, IndexT, PtrTraits>&&
                                      t) {
    data_ = t.data_;
    for (int i = 0; i < Dim; ++i) {
        size_[i] = t.size_[i];
        stride_[i] = t.stride_[i];
    }

    t.data_ = nullptr;

    return *this;
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
__host__ __device__ Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::Tensor(
        DataPtrType data,
        const IndexT sizes[Dim]) {
    data_ = data;

    for (int i = 0; i < Dim; ++i) {
        size_[i] = sizes[i];
    }

    stride_[Dim - 1] = (IndexT)1;

    for (int i = Dim - 2; i >= 0; --i) {
        stride_[i] = stride_[i + 1] * size_[i + 1];
    }
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
__host__ __device__ Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::Tensor(
        DataPtrType data,
        std::initializer_list<IndexT> sizes) {
    data_ = data;

    int i = 0;
    for (auto s : sizes) {
        size_[i++] = s;
    }

    stride_[Dim - 1] = (IndexT)1;

    for (int j = Dim - 2; j >= 0; --j) {
        stride_[j] = stride_[j + 1] * size_[j + 1];
    }
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
__host__ __device__ Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::Tensor(
        DataPtrType data,
        const IndexT sizes[Dim],
        const IndexT strides[Dim]) {
    static_assert(
            !InnerContig,
            "cannot assign arbitrary stride to inner contig tensor");

    data_ = data;

    for (int i = 0; i < Dim; ++i) {
        size_[i] = sizes[i];
        stride_[i] = strides[i];
    }
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
__host__ __device__ Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::Tensor(
        DataPtrType data,
        std::initializer_list<IndexT> sizes,
        std::initializer_list<IndexT> strides) {
    static_assert(
            !InnerContig,
            "cannot assign arbitrary stride to inner contig tensor");

    data_ = data;

    int i = 0;
    for (auto s : sizes) {
        size_[i++] = s;
    }
    i = 0;
    for (auto s : strides) {
        stride_[i++] = s;
    }
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
__host__ __device__ IndexT
Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::getSize(int dim) const {
    return size_[dim];
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
__host__ __device__ IndexT
Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::getStride(int dim) const {
    return stride_[dim];
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
__host__ __device__ IndexT
Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::numElements() const {
    IndexT num = 1;
    for (int i = 0; i < Dim; ++i) {
        num *= size_[i];
    }
    return num;
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
__host__ __device__ void Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::
        setSize(const IndexT sizes[Dim]) {
    data_ = nullptr;

    for (int i = 0; i < Dim; ++i) {
        size_[i] = sizes[i];
    }

    stride_[Dim - 1] = (IndexT)1;
    for (int i = Dim - 2; i >= 0; --i) {
        stride_[i] = stride_[i + 1] * size_[i + 1];
    }
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
__host__ __device__ void Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::
        setSize(std::initializer_list<IndexT> sizes) {
    data_ = nullptr;

    int i = 0;
    for (auto s : sizes) {
        size_[i++] = s;
    }

    stride_[Dim - 1] = (IndexT)1;
    for (int j = Dim - 2; j >= 0; --j) {
        stride_[j] = stride_[j + 1] * size_[j + 1];
    }
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
__host__ __device__ void Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::
        setSizeAndStride(const IndexT sizes[Dim], const IndexT strides[Dim]) {
    static_assert(
            !InnerContig,
            "cannot assign arbitrary stride to inner contig tensor");

    data_ = nullptr;

    for (int i = 0; i < Dim; ++i) {
        size_[i] = sizes[i];
        stride_[i] = strides[i];
    }
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
__host__ __device__ void Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::
        setSizeAndStride(
                std::initializer_list<IndexT> sizes,
                std::initializer_list<IndexT> strides) {
    static_assert(
            !InnerContig,
            "cannot assign arbitrary stride to inner contig tensor");

    data_ = nullptr;

    int i = 0;
    for (auto s : sizes) {
        size_[i++] = s;
    }
    i = 0;
    for (auto s : strides) {
        stride_[i++] = s;
    }
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
template <int d>
__host__ __device__ typename std::enable_if<
        (d > 1),
        detail::SubTensor<
                Tensor<T, Dim, InnerContig, IndexT, PtrTraits>,
                Dim - 1,
                PtrTraits>>::type
Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::operator[](IndexT index) {
    FAISS_ASSERT_FMT(
            index >= 0 && index < size_[0], "idx %ld out of bounds", index);

    // Create a Dim-dimensional SubTensor at the base pointer, then index once.
    return detail::SubTensor<TensorType, Dim - 1, PtrTraits>(
            detail::SubTensor<TensorType, Dim, PtrTraits>(*this, data_)[index]);
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
template <int d>
__host__ __device__ typename std::enable_if<
        (d > 1),
        const detail::SubTensor<
                Tensor<T, Dim, InnerContig, IndexT, PtrTraits>,
                Dim - 1,
                PtrTraits>>::type
Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::operator[](IndexT index) const {
    FAISS_ASSERT_FMT(
            index >= 0 && index < size_[0], "idx %ld out of bounds", index);

    return detail::SubTensor<TensorType, Dim - 1, PtrTraits>(
            detail::SubTensor<TensorType, Dim, PtrTraits>(
                    const_cast<TensorType&>(*this), data_)[index]);
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
template <int d>
__host__ __device__ typename std::enable_if<d == 1, T>::type Tensor<
        T,
        Dim,
        InnerContig,
        IndexT,
        PtrTraits>::operator[](IndexT idx) const {
    FAISS_ASSERT(isContiguous());
    FAISS_ASSERT_FMT(idx >= 0 && idx < size_[0], "idx %ld out of bounds", idx);
    return data_[idx * stride_[0]];
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
template <int d>
__host__ __device__ typename std::enable_if<d == 1, T&>::type Tensor<
        T,
        Dim,
        InnerContig,
        IndexT,
        PtrTraits>::operator[](IndexT idx) {
    FAISS_ASSERT(isContiguous());
    FAISS_ASSERT_FMT(idx >= 0 && idx < size_[0], "idx %ld out of bounds", idx);
    return data_[idx * stride_[0]];
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
__host__ __device__
        typename Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::DataPtrType
        Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::data() const {
    return data_;
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
__host__ __device__ const typename Tensor<
        T,
        Dim,
        InnerContig,
        IndexT,
        PtrTraits>::IndexType*
Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::sizes() const {
    return size_;
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
__host__ __device__ const typename Tensor<
        T,
        Dim,
        InnerContig,
        IndexT,
        PtrTraits>::IndexType*
Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::strides() const {
    return stride_;
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
__host__ __device__ bool Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::
        isContiguous() const {
    // Ignore degenerate dimensions (size == 1) in contiguity checks.
    IndexT prevSize = (IndexT)1;

    for (int i = Dim - 1; i >= 0; --i) {
        if (getSize(i) != (IndexT)1) {
            if (getStride(i) == prevSize) {
                prevSize *= getSize(i);
            } else {
                return false;
            }
        }
    }

    return true;
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
template <typename U, template <typename> class Traits>
__host__ __device__ bool Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::isSame(
        const Tensor<U, Dim, InnerContig, IndexT, Traits>& t) const {
    if (data_ != t.data()) {
        return false;
    }

    for (int i = 0; i < Dim; ++i) {
        if (size_[i] != t.getSize(i) || stride_[i] != t.getStride(i)) {
            return false;
        }
    }

    return true;
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
template <typename U, template <typename> class Traits>
__host__ __device__ void Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::copyTo(
        Tensor<U, Dim, InnerContig, IndexT, Traits>& out) const {
    // sizes must be equal
    for (int i = 0; i < Dim; ++i) {
        FAISS_ASSERT(out.getSize(i) == size_[i]);
    }

    // We copy in contiguous regions, so neither tensor can be transposed
    FAISS_ASSERT(isContiguous());
    FAISS_ASSERT(out.isContiguous());

    // data types must be identical (we don't convert)
    FAISS_ASSERT(sizeof(T) == sizeof(U));

    // tensors must not alias each other
    FAISS_ASSERT(!isSame(out));

    // copy contiguous region
    IndexT num = getContiguousSize();
    ::memcpy(out.data(), data_, num * sizeof(T));
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
__host__ __device__ std::vector<T> Tensor<
        T,
        Dim,
        InnerContig,
        IndexT,
        PtrTraits>::copyToHost() const {
    std::vector<T> out(getContiguousSize());
    ::memcpy(out.data(), data_, out.size() * sizeof(T));
    return out;
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
__host__ __device__
        typename Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::IndexType
        Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::getContiguousSize()
                const {
    IndexT size = 1;
    for (int i = 0; i < Dim; ++i) {
        size *= size_[i];
    }

    return size;
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
template <typename U, template <typename> class Traits>
__host__ __device__ void Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::
        setToSubspace(
                const Tensor<U, Dim, InnerContig, IndexT, Traits>& t,
                IndexT start,
                IndexT size) {
    // We cannot set up an inner contiguous subspace of the parent tensor with
    // size that is not equal to the actual size. We need contiguously
    // descending dimensions for the size to match.
    FAISS_ASSERT(t.isContiguous());
    FAISS_ASSERT(isContiguous());

    data_ = t.data() + start * t.getStride(0);
    size_[0] = size;
    stride_[0] = t.getStride(0);

    for (int i = 1; i < Dim; ++i) {
        size_[i] = t.getSize(i);
        stride_[i] = t.getStride(i);
    }
}

template <
        typename TensorType,
        int SubDim,
        template <typename U>
        class PtrTraits>
__host__ __device__ detail::SubTensor<TensorType, SubDim, PtrTraits>::SubTensor(
        TensorType& t,
        DataPtrType data)
        : tensor_(t), data_(data) {}

template <
        typename TensorType,
        int SubDim,
        template <typename U>
        class PtrTraits>
__host__ __device__
        typename detail::SubTensor<TensorType, SubDim, PtrTraits>::IndexType
        detail::SubTensor<TensorType, SubDim, PtrTraits>::getSize(
                int dim) const {
    // SubTensor represents the last `SubDim` dimensions of the parent tensor.
    return tensor_.getSize(TensorType::NumDim - SubDim + dim);
}

template <
        typename TensorType,
        int SubDim,
        template <typename U>
        class PtrTraits>
__host__ __device__
        typename detail::SubTensor<TensorType, SubDim, PtrTraits>::IndexType
        detail::SubTensor<TensorType, SubDim, PtrTraits>::getStride(
                int dim) const {
    return tensor_.getStride(TensorType::NumDim - SubDim + dim);
}

template <
        typename TensorType,
        int SubDim,
        template <typename U>
        class PtrTraits>
template <int d>
__host__ __device__ typename std::enable_if<
        (d > 1),
        detail::SubTensor<TensorType, SubDim - 1, PtrTraits>>::type
detail::SubTensor<TensorType, SubDim, PtrTraits>::operator[](
        IndexType idx) const {
    FAISS_ASSERT_FMT(
            idx >= 0 && idx < getSize(0), "idx %ld out of bounds", idx);

    // Advance along this SubTensor's first dimension.
    auto baseStride = tensor_.getStride(TensorType::NumDim - SubDim);
    return detail::SubTensor<TensorType, SubDim - 1, PtrTraits>(
            tensor_, data_ + idx * baseStride);
}

template <
        typename TensorType,
        int SubDim,
        template <typename U>
        class PtrTraits>
template <int d>
__host__ __device__ typename std::enable_if<
        d == 1,
        typename detail::SubTensor<TensorType, SubDim, PtrTraits>::DataType>::
        type
        detail::SubTensor<TensorType, SubDim, PtrTraits>::operator[](
                IndexType idx) const {
    FAISS_ASSERT(tensor_.isContiguous());
    FAISS_ASSERT_FMT(
            idx >= 0 && idx < getSize(0), "idx %ld out of bounds", idx);
    auto stride = tensor_.getStride(TensorType::NumDim - SubDim);
    return data_[idx * stride];
}

template <
        typename TensorType,
        int SubDim,
        template <typename U>
        class PtrTraits>
template <int d>
__host__ __device__ typename std::enable_if<
        d == 1,
        typename detail::SubTensor<TensorType, SubDim, PtrTraits>::DataType&>::
        type
        detail::SubTensor<TensorType, SubDim, PtrTraits>::operator[](
                IndexType idx) {
    FAISS_ASSERT(tensor_.isContiguous());
    FAISS_ASSERT_FMT(
            idx >= 0 && idx < getSize(0), "idx %ld out of bounds", idx);
    auto stride = tensor_.getStride(TensorType::NumDim - SubDim);
    return const_cast<typename TensorType::DataType*>(data_)[idx * stride];
}

} // namespace npu
} // namespace faiss
