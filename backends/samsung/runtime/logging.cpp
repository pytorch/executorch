/*
 *  Copyright (c) 2025 Samsung Electronics Co. LTD
 *  All rights reserved
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 *
 */
#include <cstdarg>
#include <cstdio>
#ifdef __ANDROID__
#include <android/log.h>
#endif
#include <executorch/backends/samsung/runtime/logging.h>

void EnnLogImpl(ENN_LOG_LEVEL log_level, const char* format, ...) {
  va_list args;
  va_start(args, format);
#ifdef __ANDROID__
  va_list android_args;
  va_copy(android_args, args);
  int android_severity = ANDROID_LOG_DEBUG;
  switch (log_level) {
    case ENN_LOG_LEVEL::kDebug:
      android_severity = ANDROID_LOG_DEBUG;
      break;
    case ENN_LOG_LEVEL::INFO:
      android_severity = ANDROID_LOG_INFO;
      break;
    case ENN_LOG_LEVEL::WARNING:
      android_severity = ANDROID_LOG_WARN;
      break;
    case ENN_LOG_LEVEL::kError:
      android_severity = ANDROID_LOG_ERROR;
      break;
    default:
      android_severity = ANDROID_LOG_UNKNOWN;
      break;
  }
  __android_log_vprint(
      android_severity, "[Exynos ExecuTorch]", format, android_args);
  va_end(android_args);
#endif
  const char* serverity_name;
  switch (log_level) {
    case ENN_LOG_LEVEL::kDebug:
      serverity_name = "DEBUG";
      break;
    case ENN_LOG_LEVEL::INFO:
      serverity_name = "INFO";
      break;
    case ENN_LOG_LEVEL::WARNING:
      serverity_name = "WARN";
      break;
    case ENN_LOG_LEVEL::kError:
      serverity_name = "ERROR";
      break;
    default:
      serverity_name = "UNKNOWN";
      break;
  }
  fprintf(stderr, "[%s][Exynos ExecuTorch]", serverity_name);
  vfprintf(stderr, format, args);
  fputc('\n', stderr);
  va_end(args);
}

#if EXECUTORCH_LOG_LEVEL == INFO
ENN_LOG_LEVEL EnnLogManager::output_log_level_ = ENN_LOG_LEVEL::INFO;
#elif EXECUTORCH_LOG_LEVEL == WARNING
ENN_LOG_LEVEL EnnLogManager::output_log_level_ = ENN_LOG_LEVEL::WARNING;
#else
ENN_LOG_LEVEL EnnLogManager::output_log_level_ = ENN_LOG_LEVEL::kDebug;
#endif
std::mutex EnnLogManager::log_mutex_;

void EnnLogManager::setLogLevel(ENN_LOG_LEVEL log_level) {
  std::lock_guard<std::mutex> lgd(log_mutex_);
  output_log_level_ = log_level;
}

bool EnnLogManager::isLogOn(ENN_LOG_LEVEL log_level) {
  std::lock_guard<std::mutex> lgd(log_mutex_);
  return static_cast<int>(log_level) >= static_cast<int>(output_log_level_);
}
