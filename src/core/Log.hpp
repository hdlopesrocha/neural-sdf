#pragma once

#include <cstdarg>
#include <cstdio>

namespace tsl {

enum class LogLevel { Debug = 0, Info = 1, Warn = 2, Error = 3 };

inline LogLevel& logLevel() {
    static LogLevel level = LogLevel::Info;
    return level;
}

inline void setLogLevel(LogLevel level) { logLevel() = level; }

inline void logMessage(LogLevel level, const char* tag, const char* fmt, ...) {
    if (static_cast<int>(level) < static_cast<int>(logLevel())) return;
    static const char* kNames[] = {"DEBUG", "INFO", "WARN", "ERROR"};
    std::fprintf(stderr, "[tsl][%s] %s: ", tag, kNames[static_cast<int>(level)]);
    va_list args;
    va_start(args, fmt);
    std::vfprintf(stderr, fmt, args);
    va_end(args);
    std::fputc('\n', stderr);
}

}  // namespace tsl

#define TSL_LOG_DEBUG(fmt, ...) ::tsl::logMessage(::tsl::LogLevel::Debug, "tsl", fmt, ##__VA_ARGS__)
#define TSL_LOG_INFO(fmt, ...) ::tsl::logMessage(::tsl::LogLevel::Info, "tsl", fmt, ##__VA_ARGS__)
#define TSL_LOG_WARN(fmt, ...) ::tsl::logMessage(::tsl::LogLevel::Warn, "tsl", fmt, ##__VA_ARGS__)
#define TSL_LOG_ERROR(fmt, ...) ::tsl::logMessage(::tsl::LogLevel::Error, "tsl", fmt, ##__VA_ARGS__)
