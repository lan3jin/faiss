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

#include <faiss/Index.h> // idx_t
#include <cassert>
#include <cstdint>
#include <initializer_list>
#include <type_traits>
#include <utility>
#include <vector>

// In non-CUDA builds, define empty __host__ / __device__ / __forceinline__.
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __forceinline__
#define __forceinline__
#endif

/// Multi-dimensional Tensor.
///
/// Notes:
/// - CUDA annotations are no-ops here.
/// - This is a CPU-only implementation used by NPU-side utilities and tests.

namespace faiss {
namespace npu {

/// Our tensor type
template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
class Tensor;

/// Type of a subspace of a tensor
namespace detail {
template <
        typename TensorType,
        int SubDim,
        template <typename U>
        class PtrTraits>
class SubTensor;
} // namespace detail

namespace traits {

template <typename T>
struct RestrictPtrTraits {
    typedef T* __restrict__ PtrType;
};

template <typename T>
struct DefaultPtrTraits {
    typedef T* PtrType;
};

} // namespace traits

/**
   Templated multi-dimensional array that supports strided access of
   elements. Main access is through `operator[]`; e.g.,
   `tensor[x][y][z]`.

   - `T` is the contained type (e.g., `float`)
   - `Dim` is the tensor rank
   - If `InnerContig` is true, then the tensor is assumed to be innermost
   - contiguous, and only operations that make sense on contiguous
   - arrays are allowed (e.g., no transpose). Strides are still
   - calculated, but innermost stride is assumed to be 1.
   - `IndexT` is the integer type used for size/stride arrays, and for
   - all indexing math. Default is `int`, but for large tensors, `long`
   - can be used instead.
   - `PtrTraits` are traits applied to our data pointer (T*). By default,
   - this is just T*, but RestrictPtrTraits can be used to apply T*
   - __restrict__ for alias-free analysis.
*/
template <
        typename T,
        int Dim,
        bool InnerContig = false,
        typename IndexT = idx_t,
        template <typename U> class PtrTraits = traits::DefaultPtrTraits>
class Tensor {
   public:
    enum { NumDim = Dim };
    typedef T DataType;
    typedef IndexT IndexType;
    enum { IsInnerContig = InnerContig };
    typedef typename PtrTraits<T>::PtrType DataPtrType;
    typedef Tensor<T, Dim, InnerContig, IndexT, PtrTraits> TensorType;

    /// Default constructor
    __host__ __device__ Tensor();

    /// Copy constructor
    __host__ __device__
    Tensor(Tensor<T, Dim, InnerContig, IndexT, PtrTraits>& t);

    /// Move constructor
    __host__ __device__
    Tensor(Tensor<T, Dim, InnerContig, IndexT, PtrTraits>&& t);

    /// Assignment
    __host__ __device__ Tensor<T, Dim, InnerContig, IndexT, PtrTraits>&
    operator=(Tensor<T, Dim, InnerContig, IndexT, PtrTraits>& t);

    /// Move assignment
    __host__ __device__ Tensor<T, Dim, InnerContig, IndexT, PtrTraits>&
    operator=(Tensor<T, Dim, InnerContig, IndexT, PtrTraits>&& t);

    /// Constructor that calculates strides with no padding
    __host__ __device__ Tensor(DataPtrType data, const IndexT sizes[Dim]);
    __host__ __device__
    Tensor(DataPtrType data, std::initializer_list<IndexT> sizes);

    /// Constructor that takes arbitrary size/stride arrays.
    /// Errors if you attempt to pass non-contiguous strides to a
    /// contiguous tensor.
    __host__ __device__
    Tensor(DataPtrType data,
           const IndexT sizes[Dim],
           const IndexT strides[Dim]);
    __host__ __device__
    Tensor(DataPtrType data,
           std::initializer_list<IndexT> sizes,
           std::initializer_list<IndexT> strides);

    /// Access functions for size, stride
    __host__ __device__ IndexT getSize(int dim) const;
    __host__ __device__ IndexT getStride(int dim) const;

    /// Number of elements
    __host__ __device__ IndexT numElements() const;

    /// Reshape the tensor to the given size; errors if the new size is not
    /// compatible with the old contiguous size. Strides are recomputed as
    /// contiguous.
    __host__ __device__ void setSize(const IndexT sizes[Dim]);
    __host__ __device__ void setSize(std::initializer_list<IndexT> sizes);

    /// Reshape the tensor to the given size and stride
    __host__ __device__ void setSizeAndStride(
            const IndexT sizes[Dim],
            const IndexT strides[Dim]);
    __host__ __device__ void setSizeAndStride(
            std::initializer_list<IndexT> sizes,
            std::initializer_list<IndexT> strides);

    /// Returns a view of a portion of our tensor (dimension Dim-1).
    /// Supports chained indexing like `tensor[x][y][z]`.
    template <int d = Dim>
    __host__ __device__ typename std::enable_if<
            (d > 1),
            detail::SubTensor<
                    Tensor<T, Dim, InnerContig, IndexT, PtrTraits>,
                    Dim - 1,
                    PtrTraits>>::type
    operator[](IndexT idx);

    /// Const view version.
    template <int d = Dim>
    __host__ __device__ typename std::enable_if<
            (d > 1),
            const detail::SubTensor<
                    Tensor<T, Dim, InnerContig, IndexT, PtrTraits>,
                    Dim - 1,
                    PtrTraits>>::type
    operator[](IndexT idx) const;

    /// Read-only element access for contiguous tensors of 1D
    template <int d = Dim>
    __host__ __device__ typename std::enable_if<d == 1, T>::type operator[](
            IndexT idx) const;

    /// Element access for contiguous tensors of 1D
    template <int d = Dim>
    __host__ __device__ typename std::enable_if<d == 1, T&>::type operator[](
            IndexT idx);

    /// The base data pointer
    __host__ __device__ DataPtrType data() const;

    /// The underlying sizes array
    __host__ __device__ const IndexT* sizes() const;

    /// The underlying stride array
    __host__ __device__ const IndexT* strides() const;

    /// Returns true if this tensor is contiguous in memory
    __host__ __device__ bool isContiguous() const;

    /// Returns true if this tensor represents the same memory as the given
    /// tensor
    template <typename U, template <typename> class Traits>
    __host__ __device__ bool isSame(
            const Tensor<U, Dim, InnerContig, IndexT, Traits>& t) const;

    /// Copies this tensor into the given output tensor. The output tensor
    /// may be a different size, however it must be contiguous.
    template <typename U, template <typename> class Traits>
    __host__ __device__ void copyTo(
            Tensor<U, Dim, InnerContig, IndexT, Traits>& out) const;

    /// Copies this tensor into a standard vector
    __host__ std::vector<T> copyToHost() const;

   protected:
    /// Set the base data pointer (for derived classes like DeviceTensor)
    __host__ __device__ void setData(DataPtrType p) {
        data_ = p;
    }

    /// Contiguous size in elements
    __host__ __device__ IndexT getContiguousSize() const;

    /// Sets the tensor to a subspace of the parent tensor with a reduced
    /// dimension; intended for use with SubTensor.
    template <typename U, template <typename> class Traits>
    __host__ __device__ void setToSubspace(
            const Tensor<U, Dim, InnerContig, IndexT, Traits>& t,
            IndexT start,
            IndexT size);

   private:
    DataPtrType data_;
    IndexT size_[Dim];
    IndexT stride_[Dim];
};

namespace detail {

/// Represents a subspace of a Tensor (t[slice][*])
template <
        typename TensorType,
        int SubDim,
        template <typename U> class PtrTraits = traits::DefaultPtrTraits>
class SubTensor {
   public:
    enum { NumDim = SubDim };
    typedef typename TensorType::DataType DataType;
    typedef typename TensorType::IndexType IndexType;
    enum { IsInnerContig = TensorType::IsInnerContig };
    typedef typename PtrTraits<DataType>::PtrType DataPtrType;

    /// Create a SubTensor view starting at the given data pointer.
    SubTensor(TensorType& t, DataPtrType data);

    /// Access functions for size, stride
    __host__ __device__ IndexType getSize(int dim) const;
    __host__ __device__ IndexType getStride(int dim) const;

    /// Returns a view of the data located at our offset (dimension SubDim-1).
    template <int d = SubDim>
    __host__ __device__ typename std::enable_if<
            (d > 1),
            detail::SubTensor<TensorType, SubDim - 1, PtrTraits>>::type
    operator[](IndexType idx) const;

    template <int d = SubDim>
    __host__ __device__ typename std::enable_if<(d == 1), DataType>::type
    operator[](IndexType idx) const;

    template <int d = SubDim>
    __host__ __device__ typename std::enable_if<(d == 1), DataType&>::type
    operator[](IndexType idx);

    /// Returns the underlying data pointer
    __host__ __device__ DataPtrType data() const {
        return data_;
    }

   private:
    TensorType& tensor_;
    DataPtrType const data_;
};

} // namespace detail

} // namespace npu
} // namespace faiss

#include <faiss/npu/utils/Tensor-inl.h>
