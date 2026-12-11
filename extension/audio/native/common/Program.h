// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <variant>
#include <vector>

#include <executorch/backends/native/runtime/api/Model.h>
#include <executorch/backends/native/runtime/api/Session.h>

// What the model components need of a program: its metadata, the signatures of
// its methods and a way to run them, on the ptn runtime or on another.
namespace executorch::extension::audio {

// A contiguous tensor argument of a method; inputs are only read.
struct TensorArg {
  ptn::ScalarType dtype;
  std::vector<int64_t> sizes;
  void* data;
};

// A tensor a method takes or returns: static, or dynamic between lower_bounds
// and sizes.
struct TensorSpec {
  ptn::ScalarType dtype;
  std::vector<int64_t> sizes;
  std::vector<int64_t> lower_bounds = {};
};

// A tensor of a method as its runtime reports it. lower_bounds is nullopt when
// the runtime does not report them.
struct TensorShape {
  ptn::ScalarType dtype;
  std::vector<int64_t> sizes;
  std::optional<std::vector<int64_t>> lower_bounds;
};

struct MethodSignature {
  std::vector<TensorShape> inputs, outputs;
};

// A program on a runtime other than ptn, such as a .pte on ExecuTorch's.
class Program {
 public:
  virtual ~Program() = default;

  // Metadata recorded at export, by name. nullopt when absent; throws
  // std::runtime_error when the value has another type. Integers read as
  // doubles too.
  virtual std::optional<int64_t> metadata_int(std::string_view key) const = 0;
  virtual std::optional<double> metadata_double(std::string_view key) const = 0;

  // nullopt when the program lacks the method.
  virtual std::optional<MethodSignature> signature(
      std::string_view method) const = 0;

  // Runs `method` on contiguous buffers; the outputs hold the method's results
  // on return.
  virtual void run(
      std::string_view method,
      const std::vector<TensorArg>& inputs,
      const std::vector<TensorArg>& outputs) = 0;
};

// A reference to a model's description: a ptn::Model or a Program, so that
// code that reads either takes both.
class ProgramRef {
 public:
  ProgramRef(const ptn::Model& model) : target_(&model) {}
  ProgramRef(const Program& program) : target_(&program) {}

  std::optional<int64_t> metadata_int(std::string_view key) const;
  std::optional<double> metadata_double(std::string_view key) const;
  std::optional<MethodSignature> signature(std::string_view method) const;

 private:
  std::variant<const ptn::Model*, const Program*> target_;
};

// A reference to what runs a model's methods: a ptn::Session or a Program.
class RunnerRef {
 public:
  RunnerRef(ptn::Session& session) : target_(&session) {}
  RunnerRef(Program& program) : target_(&program) {}

  void run(
      std::string_view method,
      const std::vector<TensorArg>& inputs,
      const std::vector<TensorArg>& outputs) const;

 private:
  std::variant<ptn::Session*, Program*> target_;
};

} // namespace executorch::extension::audio
