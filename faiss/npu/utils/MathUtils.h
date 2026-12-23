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

#include <cstdint>
#include <limits>
#include <type_traits>

namespace faiss {
namespace npu {
namespace utils {

template <typename U, typename V>
constexpr auto divDown(U a, V b) -> decltype(a + b) {
    using R = decltype(a + b);
    return (b == 0) ? std::numeric_limits<R>::max() : ((R)a / (R)b);
}

template <typename U, typename V>
constexpr auto divUp(U a, V b) -> decltype(a + b) {
    using R = decltype(a + b);
    return (b == 0) ? std::numeric_limits<R>::max()
                    : (((R)a + (R)b - 1) / (R)b);
}

template <typename U, typename V>
constexpr auto mod(U a, V b) -> decltype(a + b) {
    using R = decltype(a + b);
    return (b == 0) ? (R)a : ((R)a % (R)b);
}

template <typename U, typename V>
constexpr auto roundDown(U a, V b) -> decltype(a + b) {
    return divDown(a, b) * b;
}

template <typename U, typename V>
constexpr auto roundUp(U a, V b) -> decltype(a + b) {
    return divUp(a, b) * b;
}

template <typename T>
constexpr bool isPowerOf2(T v) {
    static_assert(
            std::is_integral<T>::value, "isPowerOf2 requires integral type");
    return (v && !(v & (v - 1)));
}

template <typename T>
constexpr T nextHighestPowerOf2(T v) {
    static_assert(
            std::is_integral<T>::value,
            "nextHighestPowerOf2 requires integral type");
    if (v == 0) {
        // Keep this safe for callers.
        return 1;
    }
    // If already power-of-2, return 2*v.
    if (isPowerOf2(v)) {
        return (T)2 * v;
    }
    // Compute next power-of-2 > v.
    T p = 1;
    while (p <= v) {
        p <<= 1;
    }
    return p;
}

} // namespace utils
} // namespace npu
} // namespace faiss
