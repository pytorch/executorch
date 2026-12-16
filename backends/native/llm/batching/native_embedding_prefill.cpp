// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// This adapter implements the ET_EXPERIMENTAL prepared-input API.
// @lint-ignore-every CLANGTIDY facebook-hte-Deprecated
// @lint-ignore-every CLANGTIDY clang-diagnostic-deprecated-declarations

#include <executorch/backends/native/llm/batching/native_embedding_prefill.h>

#include <algorithm>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>

namespace ptn {
namespace batching = executorch::extension::llm::batching;

namespace {
// bind_slice writes float rows of the provider's width.
bool matches_embedding_input(
    const EngineExecutable& executable,
    size_t slot,
    size_t width) {
  const auto shape = executable.input_sizes(slot);
  return shape.size() == 3 && shape[0] == 1 &&
      shape[2] == static_cast<int64_t>(width) &&
      executable.input_dtype(slot) == ScalarType::Float;
}
} // namespace

struct NativeEmbeddingPrefill::Input final : batching::PreparedInput {
  struct Backing {
    std::shared_ptr<const char> owner;
    std::vector<batching::Token> tokens;
    std::optional<batching::Token> seed;
    FillRows fill_rows;
  };

  Input(std::shared_ptr<const Backing> backing, size_t start)
      : backing(std::move(backing)), start(start) {}

  static const void* tag() {
    static char tag;
    return &tag;
  }

  const void* kind() const override {
    return tag();
  }

  size_t size() const override {
    return backing->tokens.size() - start;
  }

  std::optional<batching::Token> initial_detokenization_token() const override {
    return backing->seed;
  }

  batching::PreparedInputPtr suffix(size_t offset) const override {
    if (offset >= size()) {
      return nullptr;
    }
    return std::make_shared<const Input>(backing, start + offset);
  }

  const std::shared_ptr<const Backing> backing;
  const size_t start;
};

NativeEmbeddingPrefill::NativeEmbeddingPrefill(size_t width)
    : width_(width), owner_(std::make_shared<const char>()) {
  if (width == 0 || width > std::numeric_limits<int64_t>::max()) {
    throw std::invalid_argument("invalid prepared embedding width");
  }
}

batching::PreparedInputPtr NativeEmbeddingPrefill::make_input(
    std::vector<batching::Token> tokens,
    std::optional<batching::Token> seed,
    FillRows fill_rows) const {
  if (tokens.empty() || !fill_rows) {
    return nullptr;
  }
  auto backing = std::make_shared<const Input::Backing>(
      Input::Backing{owner_, std::move(tokens), seed, std::move(fill_rows)});
  return std::make_shared<const Input>(std::move(backing), 0);
}

NativePreparedPrefill NativeEmbeddingPrefill::provider() const {
  const auto accepts = [owner = owner_](const batching::PreparedInput& input) {
    return input.kind() == Input::tag() &&
        static_cast<const Input&>(input).backing->owner == owner;
  };
  // The rows of a slice of `batch`'s packed rows, every one from an input
  // this provider made; nullopt when an input is another or fails to fill.
  const auto fill_slice =
      [width = width_, accepts](
          const batching::BatchInput& batch,
          size_t offset,
          size_t rows) -> std::optional<std::vector<float>> {
    std::vector<float> data;
    if (rows == 0 || rows > data.max_size() / width ||
        rows > std::numeric_limits<int64_t>::max()) {
      return std::nullopt;
    }
    data.resize(rows * width);
    size_t written = 0;
    for (const auto& in : batch.inputs) {
      if (offset >= in.size) {
        offset -= in.size;
        continue;
      }
      const auto* input = std::get_if<batching::PreparedInputPtr>(&in.payload);
      if (!input || !*input || !accepts(**input)) {
        return std::nullopt;
      }
      const auto& view = static_cast<const Input&>(**input);
      if (in.offset > view.size() || in.size > view.size() - in.offset) {
        return std::nullopt;
      }
      const size_t count = std::min(in.size - offset, rows - written);
      if (!view.backing->fill_rows(
              view.start + in.offset + offset,
              count,
              executorch::runtime::Span<float>(
                  data.data() + written * width, count * width))) {
        return std::nullopt;
      }
      written += count;
      if (written == rows) {
        return data;
      }
      offset = 0;
    }
    return std::nullopt;
  };
  // The rows of each prepared slice of the current step, by its offset. The
  // executor prepares a step's slices in order, so an offset at or before the
  // last one starts a new step.
  auto staged =
      std::make_shared<std::vector<std::pair<size_t, std::vector<float>>>>();
  return {
      .accepts = accepts,
      .bind_slice =
          [width = width_, staged](
              EngineExecutable& executable,
              size_t slot,
              const batching::BatchInput&,
              size_t offset,
              size_t rows) {
            const auto found = std::find_if(
                staged->begin(), staged->end(), [&](const auto& slice) {
                  return slice.first == offset;
                });
            if (found == staged->end() ||
                found->second.size() != rows * width) {
              staged->clear();
              return false;
            }
            executable.resize_input(
                slot,
                {1, static_cast<int64_t>(rows), static_cast<int64_t>(width)});
            executable.set_input(
                slot,
                found->second.data(),
                found->second.size(),
                ScalarType::Float);
            staged->erase(found);
            return true;
          },
      .prepare_slice =
          [fill_slice, staged](
              const batching::BatchInput& batch, size_t offset, size_t rows) {
            if (!staged->empty() && offset <= staged->back().first) {
              staged->clear();
            }
            auto data = fill_slice(batch, offset, rows);
            if (!data) {
              // The step fails; nothing it staged is bound.
              staged->clear();
              return false;
            }
            staged->emplace_back(offset, std::move(*data));
            return true;
          },
      .validate =
          [width = width_](const EngineExecutable& executable, size_t slot) {
            return matches_embedding_input(executable, slot, width);
          }};
}

} // namespace ptn
