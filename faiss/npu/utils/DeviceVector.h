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

#include <acl/acl_rt.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/npu/NpuResources.h>
#include <faiss/npu/utils/DeviceUtils.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>
#include <vector>

namespace faiss {
namespace npu {

// Memory alignment for NPU allocations (similar to AscendMemory)
// Using 256-byte alignment for better performance
constexpr size_t kMemoryAlignment = 256;

// For growing NPU allocations:
// Below this size, we always round the allocation size up to the next highest
// power of 2
constexpr size_t kDeviceVector_2x_Limit = 4 * 1024 * 1024;

// Otherwise, below this size, we always round the allocation size up by a
// factor of 1.25. Otherwise, all reallocations are exact to the newly requested
// size.
constexpr size_t kDeviceVector_1_25x_Limit = 128 * 1024 * 1024;

// Helper function to align memory size (similar to AscendMemory implementation)
inline size_t alignMemorySize(size_t size) {
    return (size + kMemoryAlignment - 1) & ~(kMemoryAlignment - 1);
}

/// A simple version of device_vector<T> for NPU, but has more control
/// over streams, whether resize() initializes new space with T() (which we
/// don't want), and control on how much the reserved space grows by
/// upon resize/reserve. It is also meant for POD types only.
///
/// Any new memory allocated is automatically zeroed before being presented to
/// the user.
template <typename T>
class DeviceVector {
   public:
    DeviceVector(NpuResources* res, AllocInfo allocInfo)
            : num_(0),
              capacity_(0),
              res_(res),
              allocInfo_(allocInfo),
              externalData_(nullptr) {
        FAISS_ASSERT(res_);
    }

    DeviceVector(
            NpuResources* res,
            AllocInfo allocInfo,
            T* externalData,
            size_t size)
            : num_(size),
              capacity_(size),
              res_(res),
              allocInfo_(allocInfo),
              externalData_(externalData) {
        FAISS_ASSERT(res_);
        FAISS_ASSERT(externalData || size == 0);
    }

    ~DeviceVector() {
        clear();
    }

    // Clear all allocated memory; reset to zero size
    void clear() {
        alloc_.release();
        externalData_ = nullptr;
        num_ = 0;
        capacity_ = 0;
    }

    size_t size() const {
        return num_;
    }
    size_t capacity() const {
        return capacity_;
    }
    T* data() {
        return externalData_ ? externalData_ : (T*)alloc_.get();
    }
    const T* data() const {
        return externalData_ ? externalData_ : (const T*)alloc_.get();
    }

    template <typename OutT>
    std::vector<OutT> copyToHost(aclrtStream /*stream*/) const {
        FAISS_ASSERT(num_ * sizeof(T) % sizeof(OutT) == 0);

        std::vector<OutT> out((num_ * sizeof(T)) / sizeof(OutT));

        if (num_ > 0) {
            FAISS_ASSERT(data());
            size_t copySize = num_ * sizeof(T);
            size_t destMax = out.size() * sizeof(OutT);

            // Use synchronous copy (simpler and more robust, no alignment
            // issues)
            ACL_VERIFY(aclrtMemcpyChunked(
                    out.data(), // dst
                    destMax,    // destMax
                    data(),     // src
                    copySize,   // count
                    ACL_MEMCPY_DEVICE_TO_HOST));
        }

        return out;
    }

    // Returns true if we actually reallocated memory
    // Optimized append operation (similar to AscendStackMemory's push
    // operations)
    bool append(
            const T* d,
            size_t n,
            aclrtStream stream,
            bool reserveExact = false) {
        if (n == 0) {
            return false;
        }

        bool mem = false;
        size_t reserveSize = num_ + n;

        // Calculate new capacity with growth strategy
        if (!reserveExact) {
            reserveSize = getNewCapacity_(reserveSize);
        }

        mem = reserve(reserveSize, stream);

        size_t copySize = n * sizeof(T);
        size_t destMax = capacity_ * sizeof(T);
        void* dstPtr = data() + num_;

        // Try host-to-device first (most common case), then device-to-device
        // if that fails. This avoids unreliable pointer location detection.
        aclError ret = aclrtMemcpyChunked(
                dstPtr,   // dst
                destMax,  // destMax
                d,        // src
                copySize, // count
                ACL_MEMCPY_HOST_TO_DEVICE);

        // If host-to-device fails, try device-to-device (in case source is
        // actually on device)
        if (ret != ACL_SUCCESS) {
            ret = aclrtMemcpyChunked(
                    dstPtr,   // dst
                    destMax,  // destMax
                    d,        // src
                    copySize, // count
                    ACL_MEMCPY_DEVICE_TO_DEVICE);
        }

        if (ret != ACL_SUCCESS) {
            // On failure, roll back the size increase
            num_ = (mem && capacity_ > num_) ? num_ : 0;
            ACL_VERIFY(ret);
        }

        num_ += n;
        return mem;
    }

    // Returns true if we actually reallocated memory
    bool resize(size_t newSize, aclrtStream stream) {
        bool mem = false;

        if (newSize > capacity_) {
            mem = reserve(getNewCapacity_(newSize), stream);
        }

        // Don't bother zero initializing the newly accessible memory
        // (unlike std::vector)
        num_ = newSize;

        return mem;
    }

    // Set all entries in the vector to `value`
    // Optimized for common cases (similar to AscendMemory's fill operations)
    void setAll(const T& value, aclrtStream stream) {
        if (num_ == 0) {
            return;
        }

        // For zero-initialization, use memset directly
        if (std::is_same<T, uint8_t>::value || std::is_same<T, int8_t>::value) {
            uint8_t byteValue = *reinterpret_cast<const uint8_t*>(&value);
            size_t bytes = num_ * sizeof(T);
            // aclrtMemset(devPtr, destMax, value, count)
            ACL_VERIFY(aclrtMemsetChunked(data(), bytes, byteValue, bytes));
            return;
        }

        // Check if value is zero (common case)
        bool isZero = true;
        const uint8_t* valueBytes = reinterpret_cast<const uint8_t*>(&value);
        for (size_t i = 0; i < sizeof(T); ++i) {
            if (valueBytes[i] != 0) {
                isZero = false;
                break;
            }
        }

        if (isZero) {
            // Use memset for zero values (more efficient)
            size_t bytes = num_ * sizeof(T);
            // aclrtMemset(devPtr, destMax, value, count)
            ACL_VERIFY(aclrtMemsetChunked(data(), bytes, 0, bytes));
        } else {
            // For non-zero values, we need to copy
            // Use a small buffer on stack for small vectors, heap for large
            // ones
            constexpr size_t kStackBufferLimit = 1024;
            if (num_ * sizeof(T) <= kStackBufferLimit) {
                // Use stack buffer for small vectors (similar to
                // AscendStackMemory)
                T stackBuffer[kStackBufferLimit / sizeof(T)];
                std::fill(stackBuffer, stackBuffer + num_, value);
                size_t copySize = num_ * sizeof(T);
                size_t destMax = capacity_ * sizeof(T);

                // Use synchronous copy
                ACL_VERIFY(aclrtMemcpyChunked(
                        data(),      // dst
                        destMax,     // destMax
                        stackBuffer, // src
                        copySize,    // count
                        ACL_MEMCPY_HOST_TO_DEVICE));
            } else {
                // Use heap for large vectors
                std::vector<T> hostData(num_, value);
                size_t copySize = num_ * sizeof(T);
                size_t destMax = capacity_ * sizeof(T);

                // Use synchronous copy
                ACL_VERIFY(aclrtMemcpyChunked(
                        data(),          // dst
                        destMax,         // destMax
                        hostData.data(), // src
                        copySize,        // count
                        ACL_MEMCPY_HOST_TO_DEVICE));
            }
        }
    }

    // Set the specific value at a given index to `value`
    void setAt(size_t idx, const T& value, aclrtStream /*stream*/) {
        FAISS_ASSERT(idx < num_);

        void* dstPtr = data() + idx;
        size_t copySize = sizeof(T);
        size_t destMax = (capacity_ - idx) * sizeof(T);

        // Use synchronous copy
        ACL_VERIFY(aclrtMemcpyChunked(
                dstPtr,   // dst
                destMax,  // destMax
                &value,   // src
                copySize, // count
                ACL_MEMCPY_HOST_TO_DEVICE));
    }

    // Copy a specific value at a given index to the host
    T getAt(size_t idx, aclrtStream /*stream*/) {
        FAISS_ASSERT(idx < num_);

        T out;
        void* srcPtr = data() + idx;
        size_t copySize = sizeof(T);

        // Use synchronous copy
        ACL_VERIFY(aclrtMemcpyChunked(
                &out,      // dst
                sizeof(T), // destMax
                srcPtr,    // src
                copySize,  // count
                ACL_MEMCPY_DEVICE_TO_HOST));

        return out;
    }

    // Clean up after oversized allocations, while leaving some space to
    // remain for subsequent allocations (if `exact` false) or to
    // exactly the space we need (if `exact` true); returns space
    // reclaimed in bytes
    size_t reclaim(bool exact, aclrtStream stream) {
        size_t free = capacity_ - num_;

        if (exact) {
            realloc_(num_, stream, true);
            return free * sizeof(T);
        }

        // If more than 1/4th of the space is free, then we want to
        // truncate to only having 1/8th of the space free; this still
        // preserves some space for new elements, but won't force us to
        // double our size right away
        if (free > (capacity_ / 4)) {
            size_t newFree = capacity_ / 8;
            size_t newCapacity = num_ + newFree;

            size_t oldCapacity = capacity_;
            FAISS_ASSERT(newCapacity < oldCapacity);

            realloc_(newCapacity, stream, true);

            return (oldCapacity - newCapacity) * sizeof(T);
        }

        return 0;
    }

    // Returns true if we actually reallocated memory
    bool reserve(size_t newCapacity, aclrtStream stream) {
        if (newCapacity <= capacity_) {
            return false;
        }

        // Otherwise, we need new space.
        realloc_(newCapacity, stream, true);
        return true;
    }

    // Reserve fresh storage without zeroing it. The caller must overwrite the
    // entire logical capacity before exposing the vector to readers.
    bool reserveUninitialized(size_t newCapacity, aclrtStream stream) {
        FAISS_ASSERT(num_ == 0);
        FAISS_ASSERT(externalData_ == nullptr);
        if (newCapacity <= capacity_) {
            return false;
        }

        realloc_(newCapacity, stream, false);
        return true;
    }

   private:
    void realloc_(
            size_t newCapacity,
            aclrtStream stream,
            bool initializeNewSpace) {
        FAISS_ASSERT(num_ <= newCapacity);

        // Align size for better performance (similar to AscendMemory)
        size_t newSizeInBytes = alignMemorySize(newCapacity * sizeof(T));
        size_t oldSizeInBytes = num_ * sizeof(T);
        T* oldData = data();

        // The new allocation will occur on this stream
        allocInfo_.stream = stream;

        // Create allocation request with aligned size
        AllocRequest req(allocInfo_, newSizeInBytes);
        auto newAlloc = res_->allocMemoryHandle(req);

        // Copy over any old data (similar to AscendStackMemory's approach)
        if (num_ > 0 && oldData) {
            // Use synchronous copy
            aclError ret = aclrtMemcpyChunked(
                    newAlloc.get(), // dst
                    newSizeInBytes, // destMax
                    oldData,        // src
                    oldSizeInBytes, // count
                    ACL_MEMCPY_DEVICE_TO_DEVICE);
            if (ret != ACL_SUCCESS) {
                // Release new allocation on failure
                newAlloc.release();
                ACL_VERIFY(ret);
            }
        }

        // Zero out the new space past the data we just copied
        // This ensures memory is clean (similar to AscendMemory's
        // zero-initialization)
        if (initializeNewSpace && newSizeInBytes > oldSizeInBytes) {
            size_t bytes = newSizeInBytes - oldSizeInBytes;
            aclError ret = aclrtMemsetChunked(
                    (uint8_t*)newAlloc.get() + oldSizeInBytes, bytes, 0, bytes);
            if (ret != ACL_SUCCESS) {
                // Release new allocation on failure
                newAlloc.release();
                ACL_VERIFY(ret);
            }
        }

        // Move the old allocation out and replace with new one
        // Old allocation will be automatically released via RAII
        alloc_ = std::move(newAlloc);
        externalData_ = nullptr;
        capacity_ = newCapacity;
    }

    size_t getNewCapacity_(size_t preferredSize) {
        // Apply growth strategy (similar to AscendMemory's allocation strategy)
        size_t newCapacity;

        if (preferredSize <= kDeviceVector_2x_Limit) {
            // Small allocations: round up to next power of 2
            newCapacity = nextHighestPowerOf2(preferredSize);
        } else if (preferredSize <= kDeviceVector_1_25x_Limit) {
            // Medium allocations: grow by 25%
            newCapacity = preferredSize + (preferredSize >> 2);
        } else {
            // Large allocations: exact size (no over-allocation)
            newCapacity = preferredSize;
        }

        // Ensure alignment for better performance
        // This aligns the element count, which will result in aligned byte size
        return newCapacity;
    }

    // Helper function to calculate next highest power of 2
    static size_t nextHighestPowerOf2(size_t n) {
        if (n == 0) {
            return 1;
        }
        n--;
        n |= n >> 1;
        n |= n >> 2;
        n |= n >> 4;
        n |= n >> 8;
        n |= n >> 16;
        if (sizeof(size_t) > 4) {
            n |= n >> 32;
        }
        return n + 1;
    }

    /// Our current memory allocation, if any
    NpuMemoryReservation alloc_;

    /// current valid number of T present
    size_t num_;

    /// current space of T present (bytes is sizeof(T) * capacity_)
    size_t capacity_;

    /// Where we should allocate memory
    NpuResources* res_;

    /// How we should allocate memory
    AllocInfo allocInfo_;

    /// Optional non-owning view into memory owned by another DeviceVector.
    T* externalData_;
};

} // namespace npu
} // namespace faiss
