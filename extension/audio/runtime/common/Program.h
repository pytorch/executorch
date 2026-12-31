/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <variant>
#include <vector>

#include <executorch/backends/native/runtime/api/Model.h>
#include <executorch/backends/native/runtime/api/Session.h>

namespace executorch::extension::audio {

// Buffers must be contiguous. Inputs are read-only.
struct TensorArg {
  ptn::ScalarType dtype;
  std::vector<int64_t> sizes;
  void* data;
};

// Empty lower_bounds means a static shape. Otherwise sizes are upper bounds.
struct TensorSpec {
  ptn::ScalarType dtype;
  std::vector<int64_t> sizes;
  std::vector<int64_t> lower_bounds = {};
};

// An empty vector means static. nullopt means the runtime omits lower bounds.
struct TensorShape {
  // Absent for non-tensor slots and unsupported element types.
  std::optional<ptn::ScalarType> dtype;
  std::vector<int64_t> sizes;
  std::optional<std::vector<int64_t>> lower_bounds;
};

struct MethodSignature {
  std::vector<TensorShape> inputs, outputs;
};

class Program {
 public:
  virtual ~Program() = default;

  // Missing keys return nullopt. Wrong types throw std::runtime_error.
  // metadata_double also accepts integers.
  virtual std::optional<int64_t> metadata_int(std::string_view key) const = 0;
  virtual std::optional<double> metadata_double(std::string_view key) const = 0;

  virtual std::optional<MethodSignature> signature(
      std::string_view method) const = 0;

  virtual void run(
      std::string_view method,
      const std::vector<TensorArg>& inputs,
      const std::vector<TensorArg>& outputs) = 0;
};

class ProgramRef {
 public:
  explicit(false) ProgramRef(const ptn::Model& model) : target_(&model) {}
  explicit ProgramRef(const Program& program) : target_(&program) {}

  std::optional<int64_t> metadata_int(std::string_view key) const;
  std::optional<double> metadata_double(std::string_view key) const;
  std::optional<MethodSignature> signature(std::string_view method) const;

 private:
  std::variant<const ptn::Model*, const Program*> target_;
};

class RunnerRef {
 public:
  explicit(false) RunnerRef(ptn::Session& session) : target_(&session) {}
  explicit RunnerRef(Program& program) : target_(&program) {}

  void run(
      std::string_view method,
      const std::vector<TensorArg>& inputs,
      const std::vector<TensorArg>& outputs) const;

 private:
  std::variant<ptn::Session*, Program*> target_;
};

} // namespace executorch::extension::audio
