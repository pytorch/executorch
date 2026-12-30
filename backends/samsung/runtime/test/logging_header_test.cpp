/*
 *  Copyright (c) 2026 Samsung Electronics Co. LTD
 *  All rights reserved
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 *
 */
#if defined(_WIN32)
#include <windows.h>
#else
#ifndef ERROR
#define ERROR 0
#endif
#endif
#ifndef DEBUG
#define DEBUG 1
#endif
#include <executorch/backends/samsung/runtime/test/logging_header_test_utils.h>

#include <gtest/gtest.h>

TEST(EnnLoggingHeaderTest, PreservesPlatformDebugAndErrorMacros) {
  EXPECT_EQ(DEBUG, 1);
  EXPECT_EQ(ERROR, 0);
  EXPECT_STREQ(loggingHeaderFileName(), "logging_header_test_utils.h");
  EXPECT_EQ(static_cast<int>(ENN_LOG_LEVEL::kDebug), 0);
  EXPECT_EQ(static_cast<int>(ENN_LOG_LEVEL::kError), 3);
  ENN_LOG_DEBUG("Logging header regression %d", 1);
  ENN_LOG_ERROR("Logging error header regression %d", 1);
}
