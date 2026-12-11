// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// The CPU engine host for PTN test drivers.

#include <stdexcept>

#include <executorch/backends/native/runtime/cpu/CPUEngine.h>
#include <executorch/backends/native/test/runtime/PtnRunner.h>

namespace ptn::testing {

// cppcheck-suppress unusedFunction
std::unique_ptr<EngineHost> make_engine_host(const HostOptions& /*options*/) {
  return CPUEngineHost::create();
}

// cppcheck-suppress unusedFunction
bool quantizes_weight_only_activations(const HostOptions& /*options*/) {
  return false;
}

} // namespace ptn::testing
