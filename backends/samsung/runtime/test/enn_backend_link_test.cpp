/*
 *  Copyright (c) 2026 Samsung Electronics Co. LTD
 *  All rights reserved
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 *
 */
#include <executorch/runtime/backend/interface.h>

#include <gtest/gtest.h>

TEST(EnnBackendLinkTest, StaticConsumerRegistersTheBackend) {
  EXPECT_NE(executorch::runtime::get_backend_class("EnnBackend"), nullptr);
}
