// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// This adapter implements the ET_EXPERIMENTAL prepared-input API.
// @lint-ignore-every CLANGTIDY facebook-hte-Deprecated
// @lint-ignore-every CLANGTIDY clang-diagnostic-deprecated-declarations

#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include <executorch/backends/native/llm/batching/native_executor.h>

namespace ptn {

// Fills the rows of prepared views for the decoder's embedding input, a
// slice at a time; the executor binds them. Producers fill only the
// requested rows, on the engine thread.
class NativeEmbeddingPrefill final {
 public:
  using FillRows = std::function<bool(
      size_t first_row,
      size_t rows,
      executorch::runtime::Span<float> destination)>;

  explicit NativeEmbeddingPrefill(size_t width);

  NativePreparedPrefill provider() const;
  // `identity`, when given, must cover every token's position; inputs and
  // their suffix views then report it (sliced) for prefix reuse.
  executorch::extension::llm::batching::PreparedInputPtr make_input(
      std::vector<executorch::extension::llm::batching::Token> tokens,
      std::optional<executorch::extension::llm::batching::Token> seed,
      FillRows fill_rows,
      executorch::extension::llm::batching::PrefixIdentityPtr identity =
          nullptr) const;

 private:
  struct Input;
  const size_t width_;
  // Shared by the inputs this provider makes. accepts() compares its
  // address, so a provider binds only its own inputs.
  const std::shared_ptr<const char> owner_;
};

} // namespace ptn
