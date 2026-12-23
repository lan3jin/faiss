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
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <new>
#include <stdexcept>
#include <string>

#ifndef FAISS_NPU_LOG_MASK
#error "FAISS_NPU_LOG_MASK must be defined by the build system"
#endif

#define FAISS_NPU_LVL_ERROR 1
#define FAISS_NPU_LVL_WARNING 2
#define FAISS_NPU_LVL_DEBUG 4
#define FAISS_NPU_LVL_VERBOSE 8

namespace faiss {
namespace npu {
namespace detail {

inline int toMask(int mask) {
    return mask;
}

inline int toMask(const std::atomic<int>& mask) {
    return mask.load(std::memory_order_relaxed);
}

inline bool isLogEnabled(int compiledMask, int runMask, int level) {
    // Runtime configuration cannot re-enable a level omitted at build time.
    return (compiledMask & level) != 0 && (runMask & level) != 0;
}

inline const char* levelName(int level) {
    switch (level) {
        case FAISS_NPU_LVL_ERROR:
            return "ERROR";
        case FAISS_NPU_LVL_WARNING:
            return "WARNING";
        case FAISS_NPU_LVL_DEBUG:
            return "DEBUG";
        case FAISS_NPU_LVL_VERBOSE:
            return "VERBOSE";
        default:
            return "UNKNOWN";
    }
}

inline std::FILE* getSink(int level) {
    switch (level) {
        case FAISS_NPU_LVL_ERROR:
        case FAISS_NPU_LVL_WARNING:
            return stderr;
        case FAISS_NPU_LVL_DEBUG:
        case FAISS_NPU_LVL_VERBOSE:
            return stdout;
        default:
            return stderr;
    }
}

inline const char* baseName(const char* path) {
    const char* slash = std::strrchr(path, '/');
    const char* backslash = std::strrchr(path, '\\');
    const char* name = path;
    if (slash && (!backslash || slash > backslash)) {
        name = slash;
    } else if (backslash) {
        name = backslash;
    }
    return name == path ? name : name + 1;
}

inline void logMessage(
        int level,
        const char* function,
        const char* file,
        int line,
        const char* format,
        ...) {
    std::FILE* sink = getSink(level);

    char message[1024];
    std::va_list args;
    va_start(args, format);
    const int messageLength =
            std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    if (messageLength < 0) {
        std::snprintf(
                message, sizeof(message), "[log message formatting failed]");
    } else if (static_cast<std::size_t>(messageLength) >= sizeof(message)) {
        try {
            std::string fullMessage(
                    static_cast<std::size_t>(messageLength) + 1, '\0');
            va_start(args, format);
            const int fullMessageLength = std::vsnprintf(
                    fullMessage.data(), fullMessage.size(), format, args);
            va_end(args);

            if (fullMessageLength == messageLength) {
                char truncationMarker[64];
                std::snprintf(
                        truncationMarker,
                        sizeof(truncationMarker),
                        "...[truncated, original %d bytes] ",
                        messageLength);

                const std::size_t markerLength = std::strlen(truncationMarker);
                const std::size_t tailLength =
                        sizeof(message) - 1 - markerLength;
                std::memcpy(message, truncationMarker, markerLength);
                std::memcpy(
                        message + markerLength,
                        fullMessage.data() + messageLength - tailLength,
                        tailLength);
                message[markerLength + tailLength] = '\0';
            } else {
                std::snprintf(
                        message,
                        sizeof(message),
                        "...[truncated, original %d bytes]",
                        messageLength);
            }
        } catch (const std::bad_alloc&) {
            std::snprintf(
                    message,
                    sizeof(message),
                    "...[truncated, original %d bytes]",
                    messageLength);
        } catch (const std::length_error&) {
            std::snprintf(
                    message,
                    sizeof(message),
                    "...[truncated, original %d bytes]",
                    messageLength);
        }
    }

    const char* levelText = levelName(level);
    const auto now = std::chrono::system_clock::now();
    const auto milliseconds =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                    now.time_since_epoch()) %
            1000;
    std::time_t seconds = std::chrono::system_clock::to_time_t(now);
    std::tm tmValue{};
#ifdef _WIN32
    const bool timestampValid = localtime_s(&tmValue, &seconds) == 0;
#else
    const bool timestampValid = localtime_r(&seconds, &tmValue) != nullptr;
#endif
    char timeBuffer[32];
    if (timestampValid) {
        const std::size_t timeLength = std::strftime(
                timeBuffer, sizeof(timeBuffer), "%Y-%m-%d %H:%M:%S", &tmValue);
        if (timeLength > 0) {
            std::snprintf(
                    timeBuffer + timeLength,
                    sizeof(timeBuffer) - timeLength,
                    ".%03lld",
                    static_cast<long long>(milliseconds.count()));
        } else {
            std::snprintf(timeBuffer, sizeof(timeBuffer), "unknown");
        }
    } else {
        std::snprintf(timeBuffer, sizeof(timeBuffer), "unknown");
    }
    std::fprintf(
            sink,
            "[%s] %s %s (%s:%d): %s\n",
            levelText,
            timeBuffer,
            function,
            baseName(file),
            line,
            message);

    if (level == FAISS_NPU_LVL_ERROR) {
        // Flush buffered diagnostics from other levels before fatal handling.
        std::fflush(stderr);
        std::fflush(stdout);
    }
}

} // namespace detail
} // namespace npu
} // namespace faiss

#define FAISS_NPU_LOG(level, mask, ...)                                        \
    do {                                                                       \
        if constexpr ((FAISS_NPU_LOG_MASK & (level)) != 0) {                   \
            const int faissNpuLogMaskSnapshot =                                \
                    ::faiss::npu::detail::toMask(mask);                        \
            if (::faiss::npu::detail::isLogEnabled(                            \
                        FAISS_NPU_LOG_MASK, faissNpuLogMaskSnapshot, level)) { \
                ::faiss::npu::detail::logMessage(                              \
                        level, __func__, __FILE__, __LINE__, __VA_ARGS__);     \
            }                                                                  \
        }                                                                      \
    } while (false)

#define NPU_LOG_ERROR(mask, ...) \
    FAISS_NPU_LOG(FAISS_NPU_LVL_ERROR, mask, __VA_ARGS__)
#define NPU_LOG_WARNING(mask, ...) \
    FAISS_NPU_LOG(FAISS_NPU_LVL_WARNING, mask, __VA_ARGS__)
#define NPU_LOG_DEBUG(mask, ...) \
    FAISS_NPU_LOG(FAISS_NPU_LVL_DEBUG, mask, __VA_ARGS__)
#define NPU_LOG_VERBOSE(mask, ...) \
    FAISS_NPU_LOG(FAISS_NPU_LVL_VERBOSE, mask, __VA_ARGS__)
