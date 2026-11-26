/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <utility>

#include <executorch/extension/llm/batching/types.h>
#include <executorch/extension/llm/cache/cache_registry.h>
#include <executorch/extension/llm/cache/paged_cache.h>
#include <executorch/runtime/backend/backend_options_map.h>
#include <executorch/runtime/core/exec_aten/util/scalar_type_util.h>
#include <executorch/runtime/core/result.h>
#include <executorch/runtime/platform/compiler.h> // ET_EXPERIMENTAL
#include <executorch/runtime/platform/log.h>

// The sampler utility requires the dtype-dispatch macros defined above.
#include <executorch/extension/llm/sampler/util.h>
#include <executorch/extension/tensor/tensor_ptr.h>

namespace executorch {
namespace extension {
namespace llm {
namespace batching {

// Samples a flattened row through a non-owning [vocab] view. Requires dense,
// row-major CPU logits and a sampler with matching vocabulary size.
ET_EXPERIMENTAL inline std::optional<Token>
sample_from_row(const aten::Tensor& logits, int64_t row, Sampler& sampler) {
  if (logits.dim() <= 0 || row < 0) {
    return std::nullopt;
  }
  const auto vocab_size = logits.size(logits.dim() - 1);
  if (vocab_size <= 0 ||
      vocab_size > std::numeric_limits<aten::SizesType>::max() ||
      row >= logits.numel() / vocab_size) {
    return std::nullopt;
  }
  auto one_row = make_tensor_ptr(
      {static_cast<aten::SizesType>(vocab_size)},
      static_cast<uint8_t*>(logits.mutable_data_ptr()) +
          static_cast<std::size_t>(row) * vocab_size *
              runtime::elementSize(logits.scalar_type()),
      logits.scalar_type());
  const auto token = sample_from_logits(*one_row, sampler);
  if (token < 0 || token >= vocab_size) {
    return std::nullopt;
  }
  return static_cast<Token>(token);
}

// Owns one newly allocated sequence until publication. The control must outlive
// the guard, and seq_rm must not throw, including during exception unwinding.
class ET_EXPERIMENTAL SequenceGuard final {
 public:
  SequenceGuard(cache::BatchControl& control, int32_t seq)
      : control_(control), seq_(seq) {}

  SequenceGuard(const SequenceGuard&) = delete;
  SequenceGuard& operator=(const SequenceGuard&) = delete;
  SequenceGuard(SequenceGuard&&) = delete;
  SequenceGuard& operator=(SequenceGuard&&) = delete;

  ~SequenceGuard() {
    if (owned_) {
      control_.seq_rm(seq_);
    }
  }

  void release() noexcept {
    owned_ = false;
  }

 private:
  cache::BatchControl& control_;
  int32_t seq_;
  bool owned_ = true;
};

// insert constructs the executor's state and publishes it atomically: false or
// an exception must leave no new session behind. Only true transfers ownership.
template <class Insert>
ET_EXPERIMENTAL std::optional<SessionId> publish_sequence(
    cache::BatchControl& control,
    int32_t seq,
    Position expected,
    SessionId& next,
    Insert&& insert) {
  SequenceGuard guard(control, seq);
  if (next == 0 || control.pos(seq) != expected) {
    return std::nullopt;
  }
  const SessionId session = next;
  if (!std::forward<Insert>(insert)(session, seq)) {
    return std::nullopt;
  }
  guard.release();
  next = session == std::numeric_limits<SessionId>::max() ? 0 : session + 1;
  return session;
}

// Constant methods a program lowered in the paged off-graph KV layout
// publishes beside get_offgraph_kv_max_seqs (backends/cuda/runtime/
// paged_kv.md): its page size (must be cache::kPageTokens), each group's pool
// extent, the table widths and ring window (cross-checks against the
// geometry), and the rollback margin its ring pool was sized for.
inline constexpr char kPagedPageSizeMethod[] = "get_offgraph_kv_page_size";
inline constexpr char kPagedMaxPagesGlobalMethod[] =
    "get_offgraph_kv_max_pages_global";
inline constexpr char kPagedMaxPagesRingMethod[] =
    "get_offgraph_kv_max_pages_ring";
inline constexpr char kPagedTableColsGlobalMethod[] =
    "get_offgraph_kv_page_table_cols_global";
inline constexpr char kPagedTableColsRingMethod[] =
    "get_offgraph_kv_page_table_cols_ring";
inline constexpr char kPagedRingWindowMethod[] = "get_offgraph_kv_ring_window";
inline constexpr char kPagedRollbackMarginMethod[] =
    "get_offgraph_kv_rollback_margin";

// Reads an int constant method; nullopt when the program does not publish it.
using IntMethodReader =
    std::function<runtime::Result<std::optional<int64_t>>(const char*)>;

// Completes `cfg` for a paged program and checks it, the same way for every
// executor. cfg.capacity, max_seqs and max_write must already hold the
// program's context, page-table rows less padding and widest step.
// - The page size must be cache::kPageTokens.
// - max_pages_global/ring come from the program (unset: the defaults).
// - The rollback margin is `margin`, else the program's, else one page; the
//   program's ring pool must hold it for every sequence at once.
// - The stated table widths and ring window must match the geometry.
// - The global pool must hold every resident session's full budget at once,
//   max_sessions * ceil(max_session_tokens / 64) + 1 pages, as a cell pool
//   must hold its sessions' cells: an overcommitted pool would refuse a step
//   in the middle of a generation. Prefix-cache snapshots share their
//   sessions' pages while both live and need more only once they diverge.
// `who` prefixes the log messages.
ET_EXPERIMENTAL inline runtime::Error configure_paged_cache(
    const IntMethodReader& read_int,
    const char* who,
    const cache::CacheGeometry& geometry,
    std::optional<int> margin,
    int max_sessions,
    int max_session_tokens,
    cache::CacheConfig& cfg) {
  using runtime::Error;
  constexpr int64_t kIntMax = std::numeric_limits<int>::max();
  auto read = [&](const char* name,
                  std::optional<int64_t>& out) -> runtime::Error {
    auto value = read_int(name);
    if (!value.ok()) {
      return value.error();
    }
    out = *value;
    return Error::Ok;
  };
  std::optional<int64_t> page_size;
  ET_CHECK_OK_OR_RETURN_ERROR(read(kPagedPageSizeMethod, page_size));
  ET_CHECK_OR_RETURN_ERROR(
      page_size && *page_size == cache::kPageTokens && cfg.max_seqs,
      InvalidProgram,
      "%s: a paged program needs %d-token pages and a sequence count",
      who,
      cache::kPageTokens);
  std::optional<int64_t> pages_global;
  std::optional<int64_t> pages_ring;
  ET_CHECK_OK_OR_RETURN_ERROR(read(kPagedMaxPagesGlobalMethod, pages_global));
  ET_CHECK_OK_OR_RETURN_ERROR(read(kPagedMaxPagesRingMethod, pages_ring));
  for (const auto& pages : {pages_global, pages_ring}) {
    ET_CHECK_OR_RETURN_ERROR(
        !pages || (*pages >= 2 && *pages <= kIntMax),
        InvalidProgram,
        "%s: invalid paged pool extent",
        who);
  }
  if (pages_global) {
    cfg.max_pages_global = static_cast<int>(*pages_global);
  }
  if (pages_ring) {
    cfg.max_pages_ring = static_cast<int>(*pages_ring);
  }
  std::optional<int64_t> declared_margin;
  ET_CHECK_OK_OR_RETURN_ERROR(
      read(kPagedRollbackMarginMethod, declared_margin));
  ET_CHECK_OR_RETURN_ERROR(
      !declared_margin ||
          (*declared_margin >= 0 && *declared_margin <= kIntMax),
      InvalidProgram,
      "%s: invalid %s",
      who,
      kPagedRollbackMarginMethod);
  const int chosen = margin.value_or(
      declared_margin ? static_cast<int>(*declared_margin)
                      : cache::kDefaultRollbackMargin);
  ET_CHECK_OR_RETURN_ERROR(
      chosen >= 0,
      InvalidArgument,
      "%s: the rollback margin must be nonnegative",
      who);
  cfg.rollback_margin = chosen;
  if (pages_ring) {
    // What the margin needs: the extent the cache would default to.
    auto undeclared = cfg;
    undeclared.max_pages_ring.reset();
    const auto needed = cache::paged_shape(geometry, undeclared);
    ET_CHECK_OR_RETURN_ERROR(
        !needed || !needed->has_ring ||
            *pages_ring >= needed->max_pages(cache::PageGroup::Ring),
        InvalidArgument,
        "%s: a %d-position rollback margin needs %d ring pages for %d "
        "sequences, but the program declares %" PRId64
        "; export with that margin or run with a smaller one",
        who,
        chosen,
        needed ? needed->max_pages(cache::PageGroup::Ring) : 0,
        cfg.max_seqs.value_or(0),
        *pages_ring);
  }
  const auto shape = cache::paged_shape(geometry, cfg);
  ET_CHECK_OR_RETURN_ERROR(
      shape.has_value(),
      InvalidProgram,
      "%s: the program's paged layout is unusable",
      who);
  for (const auto& [name, expected] :
       {std::pair{
            kPagedTableColsGlobalMethod,
            shape->has_global ? shape->table_width(cache::PageGroup::Global)
                              : 0},
        std::pair{
            kPagedTableColsRingMethod,
            shape->has_ring ? shape->table_width(cache::PageGroup::Ring) : 0},
        std::pair{kPagedRingWindowMethod, shape->window}}) {
    std::optional<int64_t> stated;
    ET_CHECK_OK_OR_RETURN_ERROR(read(name, stated));
    ET_CHECK_OR_RETURN_ERROR(
        !stated || *stated == expected,
        InvalidProgram,
        "%s: the program states %s = %" PRId64 " but its geometry gives %d",
        who,
        name,
        stated.value_or(0),
        expected);
  }
  if (shape->has_global) {
    const int64_t needed = int64_t{max_sessions} *
            ((int64_t{max_session_tokens} + cache::kPageTokens - 1) /
             cache::kPageTokens) +
        1;
    ET_CHECK_OR_RETURN_ERROR(
        shape->max_pages(cache::PageGroup::Global) >= needed,
        InvalidArgument,
        "%s: %d sessions of %d tokens need %" PRId64
        " global pages, scratch page included, but the program's global pool "
        "has %d",
        who,
        max_sessions,
        max_session_tokens,
        needed,
        shape->max_pages(cache::PageGroup::Global));
  }
  return Error::Ok;
}

// The caller owns both the module and the installed cache. The option storage
// stays live throughout load_method(), where backend initialization resolves
// it. `options` carries any further backend options and must have room for the
// cache key.
template <class ModuleLike, size_t N = 1>
ET_EXPERIMENTAL runtime::Error load_method_with_cache(
    ModuleLike& module,
    const std::string& method,
    const char* backend,
    const cache::InstallGuard& install_guard,
    runtime::BackendOptions<N> options = {}) {
  const auto option_error = install_guard.set_option(options);
  if (option_error != runtime::Error::Ok) {
    return option_error;
  }
  runtime::LoadBackendOptionsMap map;
  const auto map_error = map.set_options(backend, options.view());
  if (map_error != runtime::Error::Ok) {
    return map_error;
  }
  return module.load_method(method, nullptr, nullptr, &map);
}

} // namespace batching
} // namespace llm
} // namespace extension
} // namespace executorch
