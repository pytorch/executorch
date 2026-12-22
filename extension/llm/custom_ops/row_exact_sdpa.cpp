/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/llm/custom_ops/row_exact_sdpa.h>

namespace executorch::extension::llm {
namespace {

thread_local bool row_exact = false;

} // namespace

RowExactSdpaScope::RowExactSdpaScope() : previous_(row_exact) {
  row_exact = true;
}

RowExactSdpaScope::~RowExactSdpaScope() {
  row_exact = previous_;
}

bool RowExactSdpaScope::active() {
  return row_exact;
}

} // namespace executorch::extension::llm
