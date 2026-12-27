// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <executorch/backends/native/runtime/api/Tensor.h>

namespace ptn {

namespace detail {
class SessionImpl;
} // namespace detail

// The method ran and produced a different shape from the caller's output view.
class OutputShapeMismatch final : public std::runtime_error {
 public:
  OutputShapeMismatch(size_t output_index, std::vector<int64_t> actual_sizes);

  size_t output_index() const {
    return output_index_;
  }
  std::span<const int64_t> actual_sizes() const {
    return actual_sizes_;
  }

 private:
  size_t output_index_;
  std::vector<int64_t> actual_sizes_;
};

// Mutable execution state for one Model. Methods share persistent state within
// a Session, while separate Sessions remain isolated. Not thread-safe or
// re-entrant; distinct Sessions may run concurrently when supported.
class Session final {
 public:
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;
  Session(Session&&) noexcept;
  Session& operator=(Session&&) noexcept;
  ~Session();

  // Compiles and caches `method_name`; a failure throws and leaves no entry.
  void prepare(std::string_view method_name);

  // Releases compiled method resources without resetting context-owned state.
  void release(std::string_view method_name);

  bool is_prepared(std::string_view method_name) const;

  // Each view carries its actual shape: a dynamic dimension may take any size
  // within the method's bounds, with contiguous strides for that shape.
  // Invalid views throw std::invalid_argument before execution. Inputs whose
  // shape changed are resized first. If a dynamic output's actual shape differs
  // from its view, run throws OutputShapeMismatch after execution, with the
  // session's state advanced. Engine errors propagate. Outputs are copied only
  // after all shape checks and engine reads succeed.
  void run(
      std::string_view method_name,
      std::span<const ConstTensorView> inputs,
      std::span<MutableTensorView> outputs);

 private:
  friend class Model;

  explicit Session(std::unique_ptr<detail::SessionImpl> impl);

  std::unique_ptr<detail::SessionImpl> impl_;
};

} // namespace ptn
