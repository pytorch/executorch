/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>

#include <executorch/backends/cuda/runtime/backend_options.h>
#include <executorch/backends/cuda/runtime/cuda_delegate_handle.h>
#include <executorch/extension/cuda/runtime_api.h>
#include <executorch/extension/llm/cache/cache.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/evalue.h>
#include <executorch/runtime/core/result.h>
#include <executorch/runtime/core/span.h>

namespace executorch::backends::cuda {

namespace cache = ::executorch::extension::llm::cache;

struct OffGraphKVMetrics {
  int64_t logical_length{0};
  // Rows currently allocated for each flat layer.
  int64_t flat_capacity{0};
  // Times flat row storage has grown. Column resizes are counted separately.
  int64_t growth_count{0};
  // Live K/V allocations, excluding step buffers and allocator retention.
  int64_t allocated_bytes{0};
  // Physical/declared widths include the final scratch column.
  int64_t physical_columns{0};
  int64_t declared_columns{0};
  // Logical owners, including cloned prefix owners.
  int64_t live_sequences{0};
  int64_t column_resize_count{0};
  // Device memory the KV storage pool holds, live K/V included, and the most it
  // has held since the latest column resize began. 0 when storage comes from
  // the shared allocator: on ROCm, on devices without memory pools, or when
  // creating the KV pool failed.
  int64_t reserved_bytes{0};
  int64_t peak_reserved_bytes{0};
};

// Backend face of the off-graph KV cache: what the CUDA delegate needs from
// whatever cache the runner installed under its registry key.
//
// Named here rather than in cache.h for the same reason as MLXCache: a backend
// face speaks the backend's own types (here, AOTI delegate handles and CUDA
// streams) and the neutral header cannot know about them.
//
// The cache owns memory only. Lowering replaced kvcache::update_and_attend
// with index_copy_ + triton::sdpa over sequence-major (BSHD) storage declared
// at the maximum capacity. Every access is bounded by kv_len along the
// sequence, so a flat layer may be backed by fewer rows than declared and grow
// on demand; the cache points the program's storage constants at its current
// allocations.
class CudaKVCache {
 public:
  static constexpr const char* kFaceName = "cuda.CudaKVCache";

  virtual ~CudaKVCache() = default;

  // Load time. Discovers this program's KV storage constants. One cache serves
  // every method of a model, so this is called once per delegate handle.
  //
  // Answers whether this program carries off-graph storage at all: a method
  // that does not (an embedding or vision pass) has no use for the cache, and
  // the caller should stop associating it with one.
  virtual runtime::Result<bool> note_handle(CudaDelegateHandle* handle) = 0;
  virtual void forget_handle(CudaDelegateHandle* handle) = 0;

  // Execute time, after prepare_step. Points the program's storage constants
  // at the current allocations, which move whenever the cache grows.
  virtual runtime::Error rebind_for_execute(CudaDelegateHandle* handle) = 0;

  // Between steps. prepare_step() admits a step of write_length tokens and
  // grows the flat layers to fit it; commit_step() advances the logical length
  // past it. `stream` is the stream the step executes on: the growth copy and
  // the release of the old storage are ordered on it, behind every earlier
  // step that read that storage and ahead of the kernels that read the new.
  //
  // Named apart from the base's commit(SeqStepPlan), which applies one layer's
  // already-computed plan: these take a token count and speak for the whole
  // cache.
  virtual runtime::Error prepare_step(
      int64_t write_length,
      cudaStream_t stream) = 0;
  virtual runtime::Error commit_step(int64_t write_length) = 0;

  // A prepared forward failed. Fence its queued work before permitting
  // storage to move again. A batched-sequence target invalidates affected
  // owners until removal or clear(); an abandoned draft keeps its block
  // claimed until clear().
  virtual runtime::Error abort_step() {
    return runtime::Error::Ok;
  }

  virtual OffGraphKVMetrics metrics() const = 0;

  // Sequence-layout captures/launches and failed captures for a named method.
  // Other layouts do not expose these counters.
  // Read between executes under the executor's engine-thread contract.
  virtual CudaGraphMetrics graph_metrics(std::string_view) const {
    return {};
  }

  // Batched-sequence layout; other layouts ignore it. An admission (seq_new,
  // seq_clone) that needs another owner column grows to the widest width that
  // fits, aiming for a geometric spare width but at most `max_columns`
  // physical columns (scratch included), and never below its required width,
  // its live owners plus scratch. 0 therefore limits growth to the required
  // width; the default limit is max_seqs plus scratch. An admission that fits
  // the current width keeps it. Before the first forward an admission only
  // records a width, which the first allocation then aims for.
  virtual void set_max_growth_columns(int /*max_columns*/) {}

  // Reclaim only columns without live owners, between forwards. Live owners
  // retain their histories even if they have not run recently. When the
  // cache owns a KV storage memory pool, a contraction returns all of that
  // pool's unused memory to the driver, and other users of the shared
  // allocator keep their cached memory unless a K/V allocation runs out of
  // memory: then, during growth or contraction alike, the shared pool's unused
  // memory goes back to the driver first and, if there was any, the allocation
  // is retried once. Without its own pool, K/V storage comes from the shared
  // allocator and a K/V out-of-memory is not retried. Storage a contraction
  // frees then goes straight back to the driver on a device without memory
  // pools, returns to the device's default pool on ROCm, and stays cached in
  // the shared allocator's pool when creating the KV pool failed.
  // quiet_for is measured from mutations of the cache itself, including raw
  // owner operations. Zero explicitly bypasses the quiet interval.
  virtual runtime::Error compact_columns(
      int /*spare_columns*/,
      std::chrono::milliseconds /*quiet_for*/) {
    return runtime::Error::NotSupported;
  }
};

// For a caller that admits one owner into `first` and then one into `second`,
// such as a DFlash target and then its draft: admits `first`'s owner through
// `admit` (seq_new or seq_clone), with `set_growth_limit` applying a growth
// limit to `first` (CudaKVCache::set_max_growth_columns). Cap `second` at
// `first`'s width afterwards, so it holds no columns `first` lacks.
//
// When `first` needs another column, its resize frees all it held, and
// `second`'s replacement must fit afterwards. For the widest width W, from
// `first`'s geometric spare width down to its required one, at which the
// memory `second` needs at W beyond what `first` frees can be held from the
// shared allocator pool on the current device, `first` is admitted while
// that memory is held and its growth is limited to W: `first` cannot take the
// memory `second` needs to match `first`'s width. A `second` already W wide,
// such as one at its declared width, needs none. After a failed admission
// the next W halves the distance to the required width. If no such W admits
// `first`, the pair does not fit and nothing is admitted. While either cache
// holds no storage, its admissions only record a width and reserve nothing,
// so `first` grows only to its required width. Sizes are estimated from each
// cache's allocated bytes per column; with a shared allocator pool, freed
// storage counts only as far as the pool can reuse it. Call between
// forwards: holding and releasing memory synchronizes this thread's stream.
std::optional<int32_t> admit_first_of_pair(
    const OffGraphKVMetrics& first,
    const OffGraphKVMetrics& second,
    const std::function<void(int)>& set_growth_limit,
    const std::function<std::optional<int32_t>()>& admit);

// Compile spec naming where a method's inputs carry the step width.
inline constexpr char kOffGraphKVStepWidthSpec[] = "offgraph_kv_step_width";

namespace detail {
// Parses a non-negative decimal int that spans the whole of `text`.
inline bool parse_index(std::string_view text, int& out) {
  if (text.empty() || text.size() > 9) {
    return false;
  }
  int value = 0;
  for (const char c : text) {
    if (c < '0' || c > '9') {
      return false;
    }
    value = value * 10 + (c - '0');
  }
  out = value;
  return true;
}
} // namespace detail

// Parses the "input_index:dim" value of kOffGraphKVStepWidthSpec. Both fields
// must be non-negative decimal integers.
inline runtime::Result<OffGraphKVStepWidth> parse_offgraph_kv_step_width(
    std::string_view value) {
  const size_t colon = value.find(':');
  OffGraphKVStepWidth where;
  ET_CHECK_OR_RETURN_ERROR(
      colon != std::string_view::npos &&
          detail::parse_index(value.substr(0, colon), where.input) &&
          detail::parse_index(value.substr(colon + 1), where.dim),
      InvalidArgument,
      "%s must be \"input_index:dim\", got '%.*s'",
      kOffGraphKVStepWidthSpec,
      static_cast<int>(value.size()),
      value.data());
  return where;
}

// The number of tokens this step writes: the extent of the named input along
// the named dim. Shape metadata only -- never the tensor's contents, which
// live on device and would cost a synchronisation every step.
inline runtime::Result<int64_t> read_offgraph_kv_step_width(
    const OffGraphKVStepWidth& where,
    runtime::Span<runtime::EValue*> inputs) {
  ET_CHECK_OR_RETURN_ERROR(
      static_cast<size_t>(where.input) < inputs.size(),
      InvalidArgument,
      "offgraph_kv: step-width input %d is out of range (%zu inputs)",
      where.input,
      inputs.size());
  const runtime::EValue* input = inputs[where.input];
  ET_CHECK_OR_RETURN_ERROR(
      input != nullptr && input->isTensor(),
      InvalidArgument,
      "offgraph_kv: step-width input %d is not a tensor",
      where.input);
  const auto& tensor = input->toTensor();
  ET_CHECK_OR_RETURN_ERROR(
      where.dim < tensor.dim(),
      InvalidArgument,
      "offgraph_kv: step-width dim %d is out of range for a %zd-D input",
      where.dim,
      static_cast<ssize_t>(tensor.dim()));
  const int64_t width = tensor.size(where.dim);
  ET_CHECK_OR_RETURN_ERROR(
      width > 0,
      InvalidArgument,
      "offgraph_kv: step width is %lld",
      static_cast<long long>(width));
  return width;
}

// Load time. Resolves the cache the runner published under `cache_key` and
// associates it with `handle` if the program carries off-graph storage; a
// program that does not (an embedding or vision pass) is left without one.
// A program that does needs `step_width` from its compile specs.
//
// Defined only when the backend is built with EXECUTORCH_BUILD_EXTENSION_LLM,
// whose neutral cache the off-graph cache builds on.
runtime::Error attach_offgraph_kv_cache(
    CudaDelegateHandle& handle,
    const char* cache_key,
    const std::optional<OffGraphKVStepWidth>& step_width);

// Builder for cache::kind::kSingle. Returns null when the geometry or config is
// invalid, so CacheFactory reports the failure instead of the cache asserting
// during construction.
//
// Every layer starts at cfg.initial_capacity rows and grows geometrically: a
// flat layer up to cfg.capacity, a ring layer up to window + max_write - 1.
// Each layer stores what cfg.storage_for() names. A floating layer holds
// head_dim values of cfg.kv_dtype per token-head, an ExecuTorch ScalarType the
// slim enum the storage uses numbers alike; unsupported values are rejected
// here. A Q4_GS32_ZPF16 layer, for a power-of-two head_dim of at least 32,
// holds head_dim / 2 + head_dim / 8 bytes stored as Byte: head_dim / 2 bytes of
// unsigned 4-bit codes (element 2m in the low nibble of byte m), then for each
// group of 32 elements its fp16 scale and fp16 offset, little-endian; element
// d is (code[d] + offset[d / 32]) * scale[d / 32]. An NVFP4 layer, for a
// power-of-two head_dim of at least 32, holds head_dim / 2 + head_dim / 16
// bytes stored as Byte: head_dim / 2 bytes of E2M1 codes (element 2m in the
// low nibble of byte m), then one E4M3 scale per group of 16 elements; element
// d is e2m1(code[d]) * e4m3(scale[d / 16]) (unit global scale). Q4_1
// storage, and cfg.kv_quant_impl Emulated for a quantized layer, are refused:
// quantized layers are stored packed.
std::shared_ptr<cache::Cache> make_cuda_sequence_kv_cache(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg);

// Builder for cache::kind::kBatchedCell (and kBatched): many sequences over
// one pool of per-token cells, for a program lowered in the cell layout.
//
// cfg.capacity is the program's max_cells and cfg.max_write its widest step;
// both fix the shapes the program declared for its step buffers, so they must
// match the export exactly. Pools start at cfg.initial_capacity rows and grow
// geometrically up to cfg.capacity.
std::shared_ptr<cache::Cache> make_cuda_cell_kv_cache(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg);

// Segments of a batched-sequence step: runs of one sequence's query rows. The
// program declares seq_info [segments, 5], or [segments, 4] if exported before
// the physical pitch field.
inline int batched_sequence_max_segments(int max_seqs) {
  return 2 * max_seqs;
}

// A program lowered for one sequence (max_seqs 1) runs at its declared
// columns, its owner column and scratch: the CUDA backend's Helion attention
// swap addresses such a program's K and V at the declared pitch, not at
// seq_info's. Every batched-sequence step checks it: InvalidState for any
// other width.
runtime::Error check_one_sequence_columns(int max_seqs, int64_t columns);

// Builder for cache::kind::kBatchedSequence: many sequences, each with a
// private history in its own column, for a program lowered in the
// batched-sequence layout.
//
// The factory adapter uses cfg.capacity both as the runtime row limit and as
// the program's declared capacity. cfg.max_seqs and cfg.max_write must match
// the export's maximum sequence count and widest step.
// Every layer starts at cfg.initial_capacity rows and grows geometrically: a
// flat layer to cfg.capacity, a ring layer to min(capacity, window +
// max_write - 1). Physical owner columns start at one and grow on admission
// up to cfg.max_seqs, with one additional scratch column. A DFlash draft's
// owner columns grow the same way, between its committed forwards; both use the
// same sequence metadata.
// A column resize temporarily holds both the old and replacement storage.
// Under memory pressure, growth takes the widest width that fits, down to the
// live owners plus scratch. Admission can therefore fail below max_seqs if
// there is insufficient free device memory; the existing owners and their KV
// remain usable. CudaKVCache::set_max_growth_columns limits that growth.
// Admission before the first forward only records the width;
// the first forward's allocation falls back the same way, down to the highest
// owner column plus scratch, and fails, to be retried, if even that does not
// fit. Columns are administered over opaque storage rows, so every storage
// format, BF16 or packed q4_gs32_zpf16 or NVFP4 alike, grows the same way: the
// compiled stores and attention kernels take the physical pitch from seq_info.
// A program exported before seq_info carried that pitch declares
// seq_info [segments, 4] and addresses every declared column: its cache
// allocates them all at the first forward, without falling back, and never
// resizes them; compact_columns() reports NotSupported.
std::shared_ptr<cache::Cache> make_cuda_batched_sequence_kv_cache(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg);

// The program declares declared_capacity rows per sequence and cfg.max_seqs
// plus scratch columns. At runtime cfg.capacity limits both admission and
// backing rows per sequence, using the current physical width. A ring holds
// at most window + max_write - 1 rows per column in either shape.
std::shared_ptr<cache::Cache> make_cuda_batched_sequence_kv_cache_for_program(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg,
    int declared_capacity);

// Idle maintenance for a cache with runtime-sized columns, such as a target
// or DFlash draft cache: below 25% non-scratch occupancy, once `quiet_for` has
// passed without cache mutations, compacts to the live owners plus as many
// spare columns. Returns false only if a compaction attempt failed; a cache
// with fixed columns needs none.
bool compact_idle_columns(CudaKVCache& kv, std::chrono::milliseconds quiet_for);

} // namespace executorch::backends::cuda
