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

#include <atomic>

#include <faiss/npu/utils/NpuLog.h>

namespace faiss {
namespace npu {

#ifdef SWIG
#define FAISS_NPU_NODISCARD
#else
#define FAISS_NPU_NODISCARD [[nodiscard]]
#endif

struct NpuLogCfg {
    std::atomic<int> mask{FAISS_NPU_LOG_MASK};

    NpuLogCfg() = default;

    NpuLogCfg(const NpuLogCfg& other) noexcept
            : mask(other.mask.load(std::memory_order_relaxed)) {}

    NpuLogCfg& operator=(const NpuLogCfg& other) noexcept {
        mask.store(
                other.mask.load(std::memory_order_relaxed),
                std::memory_order_relaxed);
        return *this;
    }

    int getMask() const noexcept {
        return mask.load(std::memory_order_relaxed);
    }

    /// Returns the log levels compiled into this binary.
    static constexpr int compiledMask() noexcept {
        return FAISS_NPU_LOG_MASK;
    }

    /// Sets the runtime mask, ignoring levels not compiled into this binary.
    void setMask(int value) noexcept {
        mask.store(value & FAISS_NPU_LOG_MASK, std::memory_order_relaxed);
    }

    bool error() const {
        return detail::isLogEnabled(
                FAISS_NPU_LOG_MASK,
                mask.load(std::memory_order_relaxed),
                FAISS_NPU_LVL_ERROR);
    }
    bool warning() const {
        return detail::isLogEnabled(
                FAISS_NPU_LOG_MASK,
                mask.load(std::memory_order_relaxed),
                FAISS_NPU_LVL_WARNING);
    }
    bool debug() const {
        return detail::isLogEnabled(
                FAISS_NPU_LOG_MASK,
                mask.load(std::memory_order_relaxed),
                FAISS_NPU_LVL_DEBUG);
    }
    bool verbose() const {
        return detail::isLogEnabled(
                FAISS_NPU_LOG_MASK,
                mask.load(std::memory_order_relaxed),
                FAISS_NPU_LVL_VERBOSE);
    }
    /// The set* methods return false without changing the mask when asked to
    /// enable a level that was not compiled into this binary.
    FAISS_NPU_NODISCARD bool setError(bool enabled) {
        return setLevel(FAISS_NPU_LVL_ERROR, enabled);
    }
    FAISS_NPU_NODISCARD bool setWarning(bool enabled) {
        return setLevel(FAISS_NPU_LVL_WARNING, enabled);
    }
    FAISS_NPU_NODISCARD bool setDebug(bool enabled) {
        return setLevel(FAISS_NPU_LVL_DEBUG, enabled);
    }
    FAISS_NPU_NODISCARD bool setVerbose(bool enabled) {
        return setLevel(FAISS_NPU_LVL_VERBOSE, enabled);
    }

   private:
    FAISS_NPU_NODISCARD bool setLevel(int level, bool enabled) {
        if (enabled && (FAISS_NPU_LOG_MASK & level) == 0) {
            return false;
        }
        if (enabled) {
            mask.fetch_or(level, std::memory_order_relaxed);
        } else {
            mask.fetch_and(~level, std::memory_order_relaxed);
        }
        return true;
    }
};

#undef FAISS_NPU_NODISCARD

/// Process-wide default/fallback for unscoped NPU components.
inline NpuLogCfg cfg;

} // namespace npu
} // namespace faiss
