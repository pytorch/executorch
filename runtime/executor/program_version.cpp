/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/runtime/executor/program.h>

#include <executorch/schema/program_generated.h>

namespace executorch {
namespace ET_RUNTIME_NAMESPACE {

// Kept out of program.cpp, so that a binary that never calls it links none of
// it and Program::load() compiles as before.
uint32_t Program::version() const {
  return internal_program_->version();
}

} // namespace ET_RUNTIME_NAMESPACE
} // namespace executorch
