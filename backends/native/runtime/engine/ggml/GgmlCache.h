// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <ggml-backend.h>
#include <ggml-cpp.h>
#include <ggml.h>

#include <executorch/extension/llm/cache/cell_cache.h>
#include <executorch/extension/llm/cache/sequence_cache.h>

namespace ptn {

// What growing a GgmlKvPool past its first allocation must leave free on the
// device.
struct GgmlKvGrowthLimit {
  size_t headroom_bytes = 0;
};

// The rows a growth from at least `least` toward `most` rows takes when
// storage of n rows takes `bytes(n)`, which grows with n, and must fit in
// `room`: `most` if it fits, else the largest multiple of `step` from `least`
// up that fits, else exactly `least`; nullopt when even `least` does not fit.
std::optional<int> fit_kv_growth_rows(
    int least,
    int most,
    int step,
    size_t room,
    const std::function<size_t(int)>& bytes);

// Strategy chosen when growing an already-allocated GgmlKvPool on a device
// that reports free memory.
enum class GgmlKvGrowthMode {
  // Fast path: keep the old device buffer alive while allocating the new one
  // and copying device-to-device (zero host round-trip).
  Direct,
  // Fallback path: triggered ONLY when direct growth to `most` rows would not
  // fit in `free_bytes - headroom_bytes`. Stages the existing K/V tensors to
  // host RAM, invalidates bindings and releases the old device buffer so its
  // bytes are reclaimed before allocating the grown buffer, then restores each
  // head's slice.
  HostStaged,
};

struct GgmlKvGrowthDecision {
  GgmlKvGrowthMode mode = GgmlKvGrowthMode::Direct;
  int rows = 0;
};

// Chooses how to grow a KV pool from at least `least` toward `most` rows.
//  1. Fast path (Direct): if `bytes(most) <= free_bytes - headroom_bytes`,
//     keep the old buffer alive and double straight to `most` on device.
//  2. Fallback path (HostStaged): otherwise check whether freeing `old_bytes`
//     yields room for a valid step in `[least, most]` via fit_kv_growth_rows.
//  3. OOM (nullopt): even releasing the old buffer cannot fit `least` rows
//     plus `headroom_bytes`.
std::optional<GgmlKvGrowthDecision> plan_kv_growth(
    int least,
    int most,
    int step,
    size_t free_bytes,
    size_t old_bytes,
    size_t headroom_bytes,
    const std::function<size_t(int)>& bytes);

// K/V storage per cache layer in the buffer type of the first backend that
// binds it. Each layer's K and V are ggml [head_dim, rows, n_kv_heads] (torch
// [1, n_kv_heads, rows, head_dim]). A growing layer starts at `initial_rows`
// and doubles toward `capacity` as steps need more; a ring layer holds its
// fixed rows from the start. Not thread-safe.
class GgmlKvPool {
 public:
  struct Layer {
    ggml_tensor* k = nullptr;
    ggml_tensor* v = nullptr;
    // The layer's sliding window, 0 for none; layers sharing one share a mask.
    int window = 0;
    // A ring layer attends all its fixed rows; a growing one, a prefix.
    bool ring = false;
    // Block type floating rows are quantized and dequantized through as they
    // are written (emulated quantized storage); GGML_TYPE_COUNT for none.
    ggml_type emulate = GGML_TYPE_COUNT;
  };

  // A layer's storage type (F32, F16 or a block-quantized type such as Q4_1)
  // and the block type an emulated layer rounds its rows through.
  struct LayerType {
    ggml_type storage;
    ggml_type emulate = GGML_TYPE_COUNT;
  };

  // One allocation of K/V storage, replaced when the pool grows.
  struct Storage {
    ggml_context_ptr context;
    ggml_backend_buffer_ptr buffer;
    std::vector<Layer> layers;
    // Rows of every growing layer.
    int rows = 0;
  };

  // A borrower of the pool's tensors. Growth invalidates every binding before
  // releasing the old storage, including bindings in other engine contexts.
  class Binding {
   protected:
    Binding() = default;
    ~Binding();
    Binding(const Binding&) = delete;
    Binding& operator=(const Binding&) = delete;
    Binding(Binding&&) = delete;
    Binding& operator=(Binding&&) = delete;

    void observe_pool(GgmlKvPool& pool);

   private:
    friend class GgmlKvPool;
    virtual void invalidate_kv_storage() noexcept = 0;
    GgmlKvPool* pool_ = nullptr;
  };

  // `types` holds each layer's storage types; `ring_rows` each layer's fixed
  // rows, or 0 for a growing layer. The caches validate head_dims against
  // their storage before building a pool.
  GgmlKvPool(
      const executorch::extension::llm::cache::CacheGeometry& geometry,
      std::vector<LayerType> types,
      int initial_rows,
      int capacity,
      std::vector<int> ring_rows);

  // Ensures growing layers of at least `rows` rows in `backend`'s default
  // buffer type, moving the rows it holds into a larger allocation if needed.
  // Throws if `rows` exceeds capacity or an earlier call used another buffer
  // type. A growth that would leave less than `limit.headroom_bytes` free
  // takes fewer rows than a doubling, at least `rows`. Throws
  // ResourceExhausted, holding its storage, when even `rows` would, or when
  // the allocation fails.
  void reserve(
      ggml_backend_t backend,
      int rows,
      const GgmlKvGrowthLimit& limit = {});

  bool stores_f32() const;

  // @lint-ignore CLANGTIDY clang-diagnostic-deprecated-declarations
  const executorch::extension::llm::cache::CacheGeometry& geometry() const {
    return geometry_;
  }

  // Throws std::invalid_argument when attention with these engine options
  // could convert more of a packed layer to floats in one op than ggml's
  // conversion indexes (converts_packed_kv, kMaxQuantizedConversionElements).
  // It converts every KV head of the rows the layer holds: its ring or,
  // growing, every row up to the capacity, which a cell cache shares among
  // its sequences.
  void check_packed_conversions(
      bool gpu,
      bool flash_attention,
      bool f32_attention_kv) const;

  // The current storage; null before the first reserve.
  const std::shared_ptr<const Storage>& storage() const {
    return storage_;
  }

  GgmlKvPool(const GgmlKvPool&) = delete;
  GgmlKvPool& operator=(const GgmlKvPool&) = delete;
  GgmlKvPool(GgmlKvPool&&) = delete;
  GgmlKvPool& operator=(GgmlKvPool&&) = delete;
  ~GgmlKvPool();

 private:
  // Storage of `rows` growing rows, its tensors not yet allocated.
  std::shared_ptr<Storage> describe(int rows) const;
  // `next`, or fewer rows, at least `rows`, that leave `limit` free on the
  // device, as fit_kv_growth_rows chooses them in multiples of 64. Throws
  // ResourceExhausted when even `rows` would not.
  std::shared_ptr<Storage> fit_growth(
      ggml_backend_t backend,
      ggml_backend_buffer_type_t buffer_type,
      int rows,
      std::shared_ptr<Storage> next,
      const GgmlKvGrowthLimit& limit) const;

  executorch::extension::llm::cache::CacheGeometry geometry_;
  std::vector<int> ring_rows_;
  std::vector<LayerType> types_;
  int initial_rows_;
  int capacity_;
  ggml_backend_buffer_type_t buffer_type_ = nullptr;
  std::shared_ptr<const Storage> storage_;
  std::vector<Binding*> bindings_;
};

// Host-RAM copy of one K or V tensor captured during host-staged KV growth.
struct GgmlStagedKvTensor {
  std::vector<uint8_t> bytes;
  int64_t ne1 = 0;
  int64_t ne2 = 0;
  size_t nb1 = 0;
  size_t nb2 = 0;
};

// Stages every layer's K/V tensors of `from_storage` into host RAM.
std::vector<GgmlStagedKvTensor> stage_kv_storage_to_host(
    const GgmlKvPool::Storage& from_storage);

// Restores per-head slices from `staged` into `to_storage`. Throws
// std::runtime_error if the layer count, row stride, head count, or row/head
// capacities do not match the staged layout.
void restore_kv_storage_from_host(
    const std::vector<GgmlStagedKvTensor>& staged,
    const GgmlKvPool::Storage& to_storage);

// The off-graph KV cache of one sequence for the ggml engine: the neutral
// SequenceCache controller over a GgmlKvPool. A flat layer's row r holds
// logical position r; a ring layer holds its window + max_write - 1 rows, and
// the SequencePlanner says which rows a step writes and reads. Like
// SequenceCache, it is not thread-safe: executables bound to one cache must be
// serialized.
class GgmlSequenceCache final
    : public executorch::extension::llm::cache::SequenceCache {
 public:
  static constexpr const char* kFaceName = "ptn.ggml.SequenceCache";

  // Throws on geometry or config the ggml engine cannot serve.
  GgmlSequenceCache(
      const executorch::extension::llm::cache::CacheGeometry& geometry,
      const executorch::extension::llm::cache::CacheConfig& cfg);

  GgmlSequenceCache(const GgmlSequenceCache&) = delete;
  GgmlSequenceCache& operator=(const GgmlSequenceCache&) = delete;

  GgmlKvPool& pool() {
    return pool_;
  }

 protected:
  void* face(executorch::extension::llm::cache::FaceId id) override;

 private:
  GgmlKvPool pool_;
};

// The off-graph KV cache of many sequences for the ggml engine: the neutral
// CellCache over a GgmlKvPool whose rows are its cells, every layer growing
// toward the pool's capacity. A step's cells and masks come from place_step; a
// windowed layer keeps every cell and its mask narrows to the window. With a
// DFlash geometry, a step's queries are only its query_rows, and attention
// within a sequence is non-causal. Like CellCache, it is not thread-safe:
// executables bound to one cache must be serialized.
class GgmlCellCache final
    : public executorch::extension::llm::cache::CellCache {
 public:
  static constexpr const char* kFaceName = "ptn.ggml.CellCache";

  // Throws on geometry or config the ggml engine cannot serve.
  GgmlCellCache(
      const executorch::extension::llm::cache::CacheGeometry& geometry,
      const executorch::extension::llm::cache::CacheConfig& cfg);

  GgmlCellCache(const GgmlCellCache&) = delete;
  GgmlCellCache& operator=(const GgmlCellCache&) = delete;

  GgmlKvPool& pool() {
    return pool_;
  }

  // Whether a step queries only its query_rows (a DFlash geometry) rather
  // than every token it writes.
  bool block_queries() const {
    return block_queries_;
  }

 protected:
  void* face(executorch::extension::llm::cache::FaceId id) override;

 private:
  GgmlKvPool pool_;
  bool block_queries_;
};

// The off-graph cache an executable binds: its storage and its layout, one of
// a single sequence or cells.
struct GgmlKvCache {
  GgmlSequenceCache* sequence = nullptr;
  GgmlCellCache* cells = nullptr;

  explicit operator bool() const {
    return sequence != nullptr || cells != nullptr;
  }
  GgmlKvPool& pool() const {
    return sequence != nullptr ? sequence->pool() : cells->pool();
  }
  int capacity() const {
    return sequence != nullptr ? sequence->capacity() : cells->capacity();
  }
};

} // namespace ptn
