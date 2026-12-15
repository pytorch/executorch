// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <functional>
#include <memory>
#include <string>

#include <executorch/backends/native/runtime/engine/Engine.h>

namespace ptn::testing {

// The optional engine features an engine implements. The engine contract runs
// a feature's cases on an engine that declares it and asserts the documented
// refusal on one that does not, so no engine implements half a feature.
struct EngineFeatures {
  // EngineContext::export_constants and
  // EngineHost::create_context_sharing_constants.
  bool shares_constants = false;
  // EngineHost::create_rows_buffer and copy_rows, and
  // EngineExecutable::write_output_rows and read_input_rows.
  bool rows_buffers = false;
  // A context's own CPU thread count (EngineExecutionPolicy::cpu_threads).
  bool cpu_thread_policy = false;
  // EngineExecutable::resize_input.
  bool dynamic_shapes = false;
  // Packages whose constants are GGUF blocks (PackedQuant "gguf:*"). Not part
  // of any feature's contract: the contract runs every case with float
  // weights, and again with GGUF Q4_K weights on an engine that loads them.
  bool loads_gguf = false;
};

// One engine as the contract runs it.
struct ContractEngine {
  std::string name;
  EngineFeatures features;
  // A new host on each call. Returns null when this machine has no device for
  // the engine, such as a GPU engine on a host without that GPU: the contract
  // then skips its cases, saying so.
  std::function<std::unique_ptr<EngineHost>()> make_host;
};

// Defined once per contract test binary by the engine under test.
ContractEngine contract_engine();

} // namespace ptn::testing
