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
#include <faiss/npu/NpuResources.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <faiss/npu/utils/Tensor.h>

#include <acl/acl_rt.h>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace faiss {
namespace npu {

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>::DeviceTensor() = default;

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>::~DeviceTensor() = default;

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>::DeviceTensor(
        DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>&& t)
        : Tensor<T, Dim, InnerContig, IndexT, PtrTraits>(std::move(t)),
          reservation_(std::move(t.reservation_)),
          allocInfo_(std::move(t.allocInfo_)),
          res_(t.res_) {
    t.res_ = nullptr;
}

// Copy constructor and assignment are deleted to match GPU implementation

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>& DeviceTensor<
        T,
        Dim,
        InnerContig,
        IndexT,
        PtrTraits>::
operator=(DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>&& t) {
    if (this != &t) {
        Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::operator=(std::move(t));
        reservation_ = std::move(t.reservation_);
        allocInfo_ = std::move(t.allocInfo_);
        res_ = t.res_;
        t.res_ = nullptr;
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
DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>::DeviceTensor(
        NpuResources* res,
        const AllocInfo& info,
        const IndexT sizes[Dim])
        : Tensor<T, Dim, InnerContig, IndexT, PtrTraits>(nullptr, sizes) {
    // Calculate size in bytes using numElements() method
    size_t sizeInBytes = (size_t)this->numElements() * sizeof(T);
    this->reservation_ =
            res->allocMemoryHandle(AllocRequest(info, sizeInBytes));
    this->setData((typename PtrTraits<T>::PtrType)reservation_.get());
    allocInfo_ = info;
    res_ = res;
    FAISS_ASSERT(this->data() || (sizeInBytes == 0));
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>::DeviceTensor(
        NpuResources* res,
        const IndexT sizes[Dim],
        bool temporary,
        aclrtStream stream)
        : DeviceTensor(
                  res,
                  temporary ? makeTempAlloc(AllocType::Other, stream)
                            : makeDevAlloc(AllocType::Other, stream),
                  sizes) {}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>::DeviceTensor(
        NpuResources* res,
        const AllocInfo& info,
        std::initializer_list<IndexT> sizes)
        : DeviceTensor(res, info, (const IndexT*)sizes.begin()) {}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>::DeviceTensor(
        NpuResources* res,
        std::initializer_list<IndexT> sizes,
        bool temporary,
        aclrtStream stream)
        : DeviceTensor(res, (const IndexT*)sizes.begin(), temporary, stream) {}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>::DeviceTensor(
        DataPtrType data,
        const IndexT sizes[Dim])
        : Tensor<T, Dim, InnerContig, IndexT, PtrTraits>(data, sizes) {}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>::DeviceTensor(
        DataPtrType data,
        std::initializer_list<IndexT> sizes)
        : Tensor<T, Dim, InnerContig, IndexT, PtrTraits>(data, sizes) {}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>::DeviceTensor(
        DataPtrType data,
        const IndexT sizes[Dim],
        const IndexT strides[Dim])
        : Tensor<T, Dim, InnerContig, IndexT, PtrTraits>(data, sizes, strides) {
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>::DeviceTensor(
        NpuResources* res,
        const AllocInfo& info,
        Tensor<T, Dim, InnerContig, IndexT, PtrTraits>& t)
        : Tensor<T, Dim, InnerContig, IndexT, PtrTraits>(
                  nullptr,
                  t.sizes(),
                  t.strides()) {
    // Calculate size in bytes using numElements() method
    size_t sizeInBytes = (size_t)this->numElements() * sizeof(T);
    this->reservation_ =
            res->allocMemoryHandle(AllocRequest(info, sizeInBytes));
    this->setData((typename PtrTraits<T>::PtrType)reservation_.get());

    FAISS_ASSERT(this->data() || (sizeInBytes == 0));

    // Copy data using synchronous ACL copy
    // Determine if source tensor is on device or host
    if (this->data() && sizeInBytes > 0) {
        // Try to determine if source is on device
        // Simple heuristic: if pointer is in high address range, assume device
        uintptr_t srcAddr = reinterpret_cast<uintptr_t>(t.data());
        bool isDeviceSrc =
                (srcAddr > 0x100000000ULL && srcAddr < 0x10000000000ULL);

        aclrtMemcpyKind copyKind = isDeviceSrc ? ACL_MEMCPY_DEVICE_TO_DEVICE
                                               : ACL_MEMCPY_HOST_TO_DEVICE;

        // Use synchronous copy (simpler and more robust)
        aclError ret = aclrtMemcpy(
                this->data(), sizeInBytes, t.data(), sizeInBytes, copyKind);
        // If device-to-device fails, try host-to-device (in case detection was
        // wrong)
        if (ret != ACL_SUCCESS && isDeviceSrc) {
            ret = aclrtMemcpy(
                    this->data(),
                    sizeInBytes,
                    t.data(),
                    sizeInBytes,
                    ACL_MEMCPY_HOST_TO_DEVICE);
        }
        ACL_VERIFY(ret);
    }
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>& DeviceTensor<
        T,
        Dim,
        InnerContig,
        IndexT,
        PtrTraits>::zero(aclrtStream stream) {
    if (this->data()) {
        // Region must be contiguous
        FAISS_ASSERT(this->isContiguous());

        size_t sizeInBytes = (size_t)this->numElements() * sizeof(T);
        (void)stream;
        // aclrtMemset(devPtr, destMax, value, count)
        ACL_VERIFY(aclrtMemset(this->data(), sizeInBytes, 0, sizeInBytes));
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
DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>& DeviceTensor<
        T,
        Dim,
        InnerContig,
        IndexT,
        PtrTraits>::fill(T value, aclrtStream stream) {
    if (!this->data() || this->numElements() == 0) {
        return *this;
    }
    // Host-side staging then H2D copy.
    size_t num = (size_t)this->numElements();
    std::vector<T> host(num, value);
    ACL_VERIFY(aclrtMemcpy(
            this->data(),
            num * sizeof(T),
            host.data(),
            num * sizeof(T),
            ACL_MEMCPY_HOST_TO_DEVICE));
    (void)stream;
    return *this;
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
void DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>::copyFrom(
        const DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>& src,
        aclrtStream stream,
        bool async) {
    FAISS_ASSERT(this->isContiguous());
    FAISS_ASSERT(src.isContiguous());
    for (int i = 0; i < Dim; ++i) {
        FAISS_ASSERT(this->getSize(i) == src.getSize(i));
    }
    size_t bytes = (size_t)this->numElements() * sizeof(T);
    if (bytes == 0) {
        return;
    }
    if (async) {
        ACL_VERIFY(aclrtMemcpyAsync(
                this->data(),
                bytes,
                src.data(),
                bytes,
                ACL_MEMCPY_DEVICE_TO_DEVICE,
                stream));
    } else {
        ACL_VERIFY(aclrtMemcpy(
                this->data(),
                bytes,
                src.data(),
                bytes,
                ACL_MEMCPY_DEVICE_TO_DEVICE));
    }
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
void DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>::copyTo(
        DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>& dst,
        aclrtStream stream,
        bool async) const {
    dst.copyFrom(*this, stream, async);
}

} // namespace npu
} // namespace faiss
