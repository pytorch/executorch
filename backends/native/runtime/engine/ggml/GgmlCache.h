// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <ggml-backend.h>
#include <ggml-cpp.h>
#include <ggml.h>

#include <executorch/extension/llm/cache/cell_cache.h>
#include <executorch/extension/llm/cache/sequence_cache.h>

namespace ptn {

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
  // type.
  void reserve(ggml_backend_t backend, int rows);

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
  executorch::extension::llm::cache::CacheGeometry geometry_;
  std::vector<int> ring_rows_;
  std::vector<LayerType> types_;
  int initial_rows_;
  int capacity_;
  ggml_backend_buffer_type_t buffer_type_ = nullptr;
  std::shared_ptr<const Storage> storage_;
  std::vector<Binding*> bindings_;
};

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
