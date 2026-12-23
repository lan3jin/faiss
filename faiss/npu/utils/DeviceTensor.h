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
#include <faiss/npu/NpuResources.h>
#include <faiss/npu/utils/Tensor.h>

#include <cstddef>

namespace faiss {
namespace npu {

/**
 * Non-templated base for all `DeviceTensor<...>` instantiations.
 *
 * This allows passing different `DeviceTensor<T, Dim, ...>` objects uniformly
 * (e.g., as operator inputs/outputs) via a single base pointer type.
 */
class DeviceTensorBase {
   public:
    virtual ~DeviceTensorBase() = default;
    virtual void* getVoidData() const = 0;
    virtual size_t getSizeInBytes() const = 0;
};

template <
        typename T,
        int Dim,
        bool InnerContig = false,
        typename IndexT = idx_t,
        template <typename U> class PtrTraits = traits::DefaultPtrTraits>
class DeviceTensor : public DeviceTensorBase,
                     public Tensor<T, Dim, InnerContig, IndexT, PtrTraits> {
   public:
    typedef IndexT IndexType;
    typedef typename PtrTraits<T>::PtrType DataPtrType;
    typedef Tensor<T, Dim, InnerContig, IndexT, PtrTraits> TensorType;

    __host__ void* getVoidData() const override {
        return (void*)this->data();
    }

    __host__ size_t getSizeInBytes() const override {
        return (size_t)this->numElements() * sizeof(T);
    }

    /// Default constructor
    __host__ DeviceTensor();

    /// Destructor
    __host__ ~DeviceTensor();

    /// Move constructor
    __host__ DeviceTensor(
            DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>&& t);

    /// Move assignment
    __host__ DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>& operator=(
            DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>&& t);

    /// Constructs a tensor of the given size, allocating memory for it
    /// via temporary or other allocation.
    /// `stream` specifies the stream on which the memory will be used
    __host__ DeviceTensor(
            NpuResources* res,
            const AllocInfo& info,
            const IndexT sizes[Dim]);
    /// Convenience: allocates on device using resources. If `temporary` is
    /// true, uses the temporary pool (with overflow); otherwise device
    /// allocation. If `stream` is null, uses the resources' default stream for
    /// current device.
    __host__ DeviceTensor(
            NpuResources* res,
            const IndexT sizes[Dim],
            bool temporary,
            aclrtStream stream = nullptr);

    /// Constructs a tensor of the given size, allocating memory for it
    /// via temporary or other allocation.
    /// `stream` specifies the stream on which the memory will be used
    __host__ DeviceTensor(
            NpuResources* res,
            const AllocInfo& info,
            std::initializer_list<IndexT> sizes);
    /// Convenience: allocates on device using resources. If `temporary` is
    /// true, uses the temporary pool (with overflow); otherwise device
    /// allocation. If `stream` is null, uses the resources' default stream for
    /// current device.
    __host__ DeviceTensor(
            NpuResources* res,
            std::initializer_list<IndexT> sizes,
            bool temporary,
            aclrtStream stream = nullptr);

    /// Constructs a tensor of the given size and stride, referencing a
    /// memory region we do not own
    __host__ DeviceTensor(DataPtrType data, const IndexT sizes[Dim]);

    /// Constructs a tensor of the given size and stride, referencing a
    /// memory region we do not own
    __host__ DeviceTensor(
            DataPtrType data,
            std::initializer_list<IndexT> sizes);

    /// Constructs a tensor of the given size and stride, referencing a
    /// memory region we do not own
    __host__ DeviceTensor(
            DataPtrType data,
            const IndexT sizes[Dim],
            const IndexT strides[Dim]);

    /// Copies a tensor into ourselves, allocating memory for it.
    /// `stream` specifies the stream of the copy and thus the stream on which
    /// the memory will initially be used.
    __host__ DeviceTensor(
            NpuResources* res,
            const AllocInfo& info,
            Tensor<T, Dim, InnerContig, IndexT, PtrTraits>& t);

    /// Call to zero out memory
    __host__ DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>& zero(
            aclrtStream stream);

    /// Fill with a constant value (host-side staging).
    __host__ DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>& fill(
            T value,
            aclrtStream stream);

    /// Copy from another DeviceTensor (sizes must match).
    __host__ void copyFrom(
            const DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>& src,
            aclrtStream stream,
            bool async = false);

    /// Copy to another DeviceTensor (sizes must match).
    __host__ void copyTo(
            DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>& dst,
            aclrtStream stream,
            bool async = false) const;

   private:
    /// If we own the memory (temporary or non-temporary memory reservation),
    /// this holds the memory and will release it when we are destroyed
    NpuMemoryReservation reservation_;

    /// Remember allocation info when we own the memory (to support deep
    /// copies).
    AllocInfo allocInfo_{};
    NpuResources* res_{nullptr};
};

} // namespace npu
} // namespace faiss

#include <faiss/npu/utils/DeviceTensor-inl.h>
