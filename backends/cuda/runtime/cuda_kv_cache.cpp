/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/cuda/runtime/cuda_kv_cache.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include <executorch/backends/aoti/slim/c10/core/ScalarType.h>
#include <executorch/backends/aoti/slim/core/slim_tensor.h>
#include <executorch/backends/aoti/slim/factory/from_blob.h>
#include <executorch/backends/aoti/utils.h>
#include <executorch/backends/cuda/runtime/cuda_kv_pool.h>
#include <executorch/extension/cuda/cuda_allocator.h>
#include <executorch/extension/cuda/device_guard.h>
#include <executorch/extension/llm/cache/cache_registry.h>
#include <executorch/extension/llm/cache/cell_cache.h>
#include <executorch/extension/llm/cache/sequence_cache.h>
#include <executorch/runtime/platform/log.h>

namespace executorch::backends::cuda {
namespace {

namespace slimc10 = ::executorch::backends::aoti::slim::c10;
using ::executorch::extension::cuda::CUDAGuard;
using ::executorch::runtime::Error;

bool is_ring(const cache::LayerGeometry& layer) {
  return layer.policy.kind == cache::LayerPolicy::Kind::Ring;
}

// One token-head row of a layer's storage: `width` elements of `dtype`,
// which the program declares in place of head_dim.
struct RowStorage {
  slimc10::ScalarType dtype;
  int width;
};

// The slim enum shares ExecuTorch's ScalarType numbering. The storage layer
// accepts these dense scalar types; which one a program can use is decided
// by its compiled constants, which note_handle() checks the dtype against.
std::optional<RowStorage> dtype_row(int kv_dtype, int head_dim) {
  switch (static_cast<slimc10::ScalarType>(kv_dtype)) {
    case slimc10::ScalarType::Byte:
    case slimc10::ScalarType::Char:
    case slimc10::ScalarType::Short:
    case slimc10::ScalarType::Int:
    case slimc10::ScalarType::Long:
    case slimc10::ScalarType::Half:
    case slimc10::ScalarType::Float:
    case slimc10::ScalarType::Bool:
    case slimc10::ScalarType::BFloat16:
      return RowStorage{static_cast<slimc10::ScalarType>(kv_dtype), head_dim};
    case slimc10::ScalarType::Undefined:
    default:
      return std::nullopt;
  }
}

// Each layer's row as cfg.storage_for() names it. Storage the CUDA caches
// cannot provide is refused by name rather than as an invalid config:
// quantized layers are stored packed, read by the CUDA attention kernels, so
// Q4_1 and kv_quant_impl Emulated are refused.
std::optional<std::vector<RowStorage>> storage_rows(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg) {
  if (cfg.uses_quantized_storage() &&
      cfg.kv_quant_impl == cache::KVQuantImpl::Emulated) {
    ET_LOG(
        Error,
        "offgraph_kv: CUDA has no emulated KV quantization; it stores "
        "quantized layers packed (kv_quant_impl Auto)");
    return std::nullopt;
  }
  if (!cfg.layer_storage.empty() &&
      cfg.layer_storage.size() != geometry.layers.size()) {
    ET_LOG(
        Error,
        "offgraph_kv: %zu storage entries for %zu layers",
        cfg.layer_storage.size(),
        geometry.layers.size());
    return std::nullopt;
  }
  std::vector<RowStorage> rows;
  rows.reserve(geometry.layers.size());
  for (size_t index = 0; index < geometry.layers.size(); ++index) {
    const int head_dim = geometry.layers[index].head_dim;
    const cache::KVStorage kind = cfg.storage_for(index);
    switch (kind) {
      case cache::KVStorage::FP32: {
        const auto row = dtype_row(cfg.kv_dtype, head_dim);
        if (!row) {
          ET_LOG(
              Error,
              "offgraph_kv: kv_dtype %d is not a storage dtype",
              cfg.kv_dtype);
          return std::nullopt;
        }
        rows.push_back(*row);
        break;
      }
      case cache::KVStorage::Q4_GS32_ZPF16:
        // A power of two of at least 32, as the lowering requires.
        if (head_dim < 32 || (head_dim & (head_dim - 1)) != 0) {
          ET_LOG(
              Error,
              "offgraph_kv: layer %zu: q4_gs32_zpf16 KV storage needs a "
              "power-of-two head_dim of at least 32, not %d",
              index,
              head_dim);
          return std::nullopt;
        }
        rows.push_back(
            RowStorage{slimc10::ScalarType::Byte, head_dim / 2 + head_dim / 8});
        break;
      case cache::KVStorage::NVFP4:
        // A power of two of at least 32, as the lowering requires.
        if (head_dim < 32 || (head_dim & (head_dim - 1)) != 0) {
          ET_LOG(
              Error,
              "offgraph_kv: layer %zu: nvfp4 KV storage needs a power-of-two "
              "head_dim of at least 32, not %d",
              index,
              head_dim);
          return std::nullopt;
        }
        rows.push_back(RowStorage{
            slimc10::ScalarType::Byte, head_dim / 2 + head_dim / 16});
        break;
      case cache::KVStorage::Q4_1:
        ET_LOG(
            Error,
            "offgraph_kv: layer %zu: CUDA does not store q4_1 KV",
            index);
        return std::nullopt;
      default:
        ET_LOG(
            Error,
            "offgraph_kv: layer %zu: unknown KV storage %d",
            index,
            static_cast<int>(kind));
        return std::nullopt;
    }
  }
  return rows;
}

// Slots a ring layer needs to serve one step of up to max_write tokens: the
// step writes all of them before attending, and its earliest query still
// reads back window - 1 positions. Same formula as cache::RingPolicy and as
// ring_physical_capacity() in backends/cuda/passes/lower_offgraph_kv.py.
// make_cuda_sequence_kv_cache() refuses ring layers without max_write.
std::vector<CudaKVPool::Layer> sequence_pool_layers(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg,
    const std::vector<RowStorage>& rows) {
  std::vector<CudaKVPool::Layer> layers;
  layers.reserve(geometry.layers.size());
  for (size_t index = 0; index < geometry.layers.size(); ++index) {
    const cache::LayerGeometry& layer = geometry.layers[index];
    const bool ring = is_ring(layer);
    layers.push_back(CudaKVPool::Layer{
        layer.n_kv_heads,
        rows[index].width,
        ring ? static_cast<int64_t>(layer.policy.window) +
                cfg.max_write.value_or(1) - 1
             : static_cast<int64_t>(cfg.capacity),
        // A ring cannot wrap before it holds all its slots, so until then it
        // grows as a flat layer does, and a growth copies a plain prefix.
        /*growable=*/true,
        rows[index].dtype});
  }
  return layers;
}

// One sequence's KV storage on one CUDA device.
//
// The neutral base owns the logical length, admission and rewind; the pool
// owns the bytes and the AOTI bindings that point the compiled program at
// them. Physical slot math stays in the compiled program, on device, so a
// captured CUDA graph replays against the current positions rather than the
// ones live at capture.
class CudaSequenceKVCache final : public cache::SequenceCache,
                                  public CudaKVCache {
 public:
  CudaSequenceKVCache(
      const cache::CacheGeometry& geometry,
      const cache::CacheConfig& cfg,
      const std::vector<RowStorage>& rows)
      : cache::SequenceCache(geometry, cfg),
        geometry_(geometry),
        pool_(
            sequence_pool_layers(geometry, cfg, rows),
            /*side_buffers=*/{},
            cfg.initial_capacity) {}

  CudaSequenceKVCache(const CudaSequenceKVCache&) = delete;
  CudaSequenceKVCache& operator=(const CudaSequenceKVCache&) = delete;
  CudaSequenceKVCache(CudaSequenceKVCache&&) = delete;
  CudaSequenceKVCache& operator=(CudaSequenceKVCache&&) = delete;

  ~CudaSequenceKVCache() override = default;

  // cache::SequenceControl. Keeps the storage: a reset session reuses the
  // grown allocations, so it neither regrows nor invalidates captured graphs.
  void clear() override {
    std::lock_guard<std::mutex> guard(mutex_);
    cache::SequenceCache::clear();
    ET_LOG(
        Info,
        "offgraph_kv: reset flat_capacity=%lld allocated_bytes=%lld",
        static_cast<long long>(pool_.rows()),
        static_cast<long long>(pool_.allocated_bytes()));
  }

  // CudaKVCache.
  runtime::Result<bool> note_handle(CudaDelegateHandle* handle) override {
    std::lock_guard<std::mutex> guard(mutex_);
    auto serves = pool_.note_handle(handle);
    if (!serves.ok()) {
      error_ = serves.error();
    }
    return serves;
  }

  void forget_handle(CudaDelegateHandle* handle) override {
    std::lock_guard<std::mutex> guard(mutex_);
    pool_.forget_handle(handle);
  }

  Error rebind_for_execute(CudaDelegateHandle* handle) override {
    std::lock_guard<std::mutex> guard(mutex_);
    if (!pool_.serves(handle)) {
      return Error::Ok; // a handle with no off-graph storage
    }
    ET_CHECK_OK_OR_RETURN_ERROR(error_);
    ET_CHECK_OR_RETURN_ERROR(
        pool_.allocated(),
        InvalidState,
        "offgraph_kv: prepare_step must run before execute");
    return pool_.bind(handle);
  }

  Error prepare_step(int64_t write_length, cudaStream_t stream) override {
    std::lock_guard<std::mutex> guard(mutex_);
    ET_CHECK_OK_OR_RETURN_ERROR(check_write_length(write_length));
    ET_CHECK_OK_OR_RETURN_ERROR(error_);
    if (!validated_) {
      // Whole-model check, so it cannot run until every program has been
      // loaded and registered. The first step is the earliest moment that is
      // guaranteed.
      const Error valid = pool_.validate();
      if (valid != Error::Ok) {
        error_ = valid;
        return valid;
      }
      validated_ = true;
    }
    const int position = length();
    ET_CHECK_OK_OR_RETURN_ERROR(admit(position, write_length));
    return pool_.prepare(position + write_length, position, stream);
  }

  Error commit_step(int64_t write_length) override {
    std::lock_guard<std::mutex> guard(mutex_);
    ET_CHECK_OK_OR_RETURN_ERROR(check_write_length(write_length));
    ET_CHECK_OK_OR_RETURN_ERROR(error_);
    // Every layer, as prepare_step() admitted it: a ring layer can refuse a
    // step the flat layers accept.
    const int position = length();
    ET_CHECK_OK_OR_RETURN_ERROR(admit(position, write_length));
    const auto step = plan(0, position, static_cast<int>(write_length));
    ET_CHECK_OR_RETURN_ERROR(
        step.has_value(), InvalidArgument, "offgraph_kv: uncommittable step");
    cache::SequenceCache::commit(*step);
    return pool_.mark_step_done(pool_.stream());
  }

  OffGraphKVMetrics metrics() const override {
    std::lock_guard<std::mutex> guard(mutex_);
    OffGraphKVMetrics metrics;
    metrics.logical_length = length();
    // The pool's shared rows can exceed a small flat layer when a ring
    // ceiling dominates, so clamp to what the flat layers hold.
    metrics.flat_capacity = std::min<int64_t>(pool_.rows(), capacity());
    metrics.growth_count = pool_.growth_count();
    metrics.allocated_bytes = pool_.allocated_bytes();
    return metrics;
  }

 protected:
  void* face(cache::FaceId id) override {
    if (void* p = cache::SequenceCache::face(id)) {
      return p;
    }
    return cache::expose<CudaKVCache>(this, id);
  }

 private:
  static Error check_write_length(int64_t write_length) {
    ET_CHECK_OR_RETURN_ERROR(
        write_length > 0 && write_length <= std::numeric_limits<int>::max(),
        InvalidArgument,
        "offgraph_kv: write length %lld is out of range",
        static_cast<long long>(write_length));
    return Error::Ok;
  }

  // plan() is the neutral admission check: it rejects a step that runs past
  // capacity, and one wider than a ring layer can serve. It runs on the host
  // between executes, so it never lands inside a CUDA graph capture.
  Error admit(int position, int64_t write_length) const {
    for (size_t index = 0; index < geometry_.layers.size(); ++index) {
      ET_CHECK_OR_RETURN_ERROR(
          plan(
              static_cast<int>(index), position, static_cast<int>(write_length))
              .has_value(),
          InvalidArgument,
          "offgraph_kv: a %lld-token step at position %d does not fit layer %zu",
          static_cast<long long>(write_length),
          position,
          index);
    }
    return Error::Ok;
  }

  // Guards everything below. The engine serialises its own calls, but the
  // delegate reaches note_handle/rebind from whichever thread loads or runs a
  // method.
  mutable std::mutex mutex_;

  cache::CacheGeometry geometry_;
  CudaKVPool pool_;
  bool validated_{false};
  Error error_{Error::Ok};
};

// The window each layer attends over, 0 = its whole history. Layers agreeing
// on a window read one mask, as the lowering pass declares it.
int layer_window(const cache::LayerGeometry& layer) {
  return is_ring(layer) ? layer.policy.window : 0;
}

std::string cell_mask_fqn(int window) {
  return "__et_offgraph_kv_mask_w" + std::to_string(window);
}

// Side buffers of the cell layout, in the order CudaCellCache addresses them:
// cells, read_len, then one mask per distinct window. Names, dtypes and shapes
// match LowerOffGraphKVPass's cell layout.
constexpr size_t kCellsBuffer = 0;
constexpr size_t kReadLenBuffer = 1;
constexpr size_t kFirstMaskBuffer = 2;

// Many sequences over one pool of per-token cells on one CUDA device.
//
// The neutral base owns the cell table: placement, ownership, and the verbs a
// runner drives between forwards. The pool owns the bytes. Before each
// forward, prepare_step places the declared tokens and writes the placement
// (cells), the extent (read_len) and one visibility mask per window into
// buffers the program reads at fixed addresses -- so a captured CUDA graph
// serves any mix of sequences, and only growth forces a recapture.
//
// A program may be wider than the step it runs: a static method of width W
// serves any T <= W declared tokens, and rows T..W-1 are padding. Padding is
// never declared to the table. Its rows write their K/V to one scratch row, the
// last allocated pool row, which the table never hands out and every read_len
// stops short of, so no real row ever reads it. Each step rewrites all W rows:
// a padding row left from a wider step would otherwise still name a live cell
// and overwrite another sequence's history.
class CudaCellCache final : public cache::CellCache, public CudaKVCache {
 public:
  CudaCellCache(
      const cache::CacheGeometry& geometry,
      const cache::CacheConfig& cfg,
      const std::vector<RowStorage>& rows,
      std::vector<int> windows)
      : cache::CellCache(geometry, table_config(cfg)),
        pool_cells_(cfg.capacity),
        max_write_(*cfg.max_write),
        dflash_block_size_(geometry.dflash_block_size),
        windows_(std::move(windows)),
        pool_(
            pool_layers(geometry, cfg, rows),
            side_buffers(cfg, windows_),
            cfg.initial_capacity) {
    // The first layer of each window: placing through it memoizes that
    // window's step for the forward.
    for (const int window : windows_) {
      for (size_t index = 0; index < geometry.layers.size(); ++index) {
        if (layer_window(geometry.layers[index]) == window) {
          window_layers_.push_back(static_cast<int>(index));
          break;
        }
      }
    }
  }

  CudaCellCache(const CudaCellCache&) = delete;
  CudaCellCache& operator=(const CudaCellCache&) = delete;
  CudaCellCache(CudaCellCache&&) = delete;
  CudaCellCache& operator=(CudaCellCache&&) = delete;

  // The staging may still be read by the last step's uploads.
  ~CudaCellCache() override {
    if (staged_ != nullptr) {
      (void)cudaEventSynchronize(staged_);
      (void)cudaEventDestroy(staged_);
    }
    if (staging_ != nullptr) {
      (void)cudaFreeHost(staging_);
    }
  }

  // -- CacheControl / BatchControl, serialized against the delegate. Keeps the
  // storage: a reset reuses the grown pools.

  void clear() override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    if (dflash_block_size_ && pool_.allocated()) {
      // A failed forward may be abandoned on another host thread, where
      // cudaStreamPerThread no longer names the originating stream.
      if (pool_.synchronize(/*all_streams=*/true) != Error::Ok) {
        // Recycling cells a forward may still write is unsafe; a later clear()
        // retries the fence.
        poisoned_ = true;
        return;
      }
    }
    cache::CellCache::clear();
    step_seq_ids_.clear();
    active_owners_.clear();
    pending_width_ = 0;
    poisoned_ = false;
  }

  bool declare_step(const std::vector<int32_t>& seq_ids) override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    // A rejected declaration leaves an earlier accepted one standing, as the
    // base does.
    if (poisoned_ ||
        (dflash_block_size_ &&
         (pending_width_ != 0 ||
          seq_ids.size() > static_cast<size_t>(max_write_))) ||
        !cache::CellCache::declare_step(seq_ids)) {
      return false;
    }
    step_seq_ids_ = seq_ids;
    return true;
  }

  std::optional<int32_t> seq_new() override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    return cache::CellCache::seq_new();
  }

  std::optional<int32_t> seq_clone(int32_t src, std::optional<int> upto)
      override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    if (dflash_block_size_ && (pending_width_ != 0 || poisoned_)) {
      return std::nullopt;
    }
    return cache::CellCache::seq_clone(src, upto);
  }

  bool seq_rm(int32_t seq_id) override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    if (dflash_block_size_ && pending_width_ != 0) {
      return false;
    }
    return cache::CellCache::seq_rm(seq_id);
  }

  bool rewind(int32_t seq_id, int position) override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    if (dflash_block_size_ && (pending_width_ != 0 || poisoned_)) {
      return false;
    }
    return cache::CellCache::rewind(seq_id, position);
  }

  // -- CudaKVCache.

  runtime::Result<bool> note_handle(CudaDelegateHandle* handle) override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    auto serves = pool_.note_handle(handle);
    if (!serves.ok()) {
      error_ = serves.error();
    }
    return serves;
  }

  void forget_handle(CudaDelegateHandle* handle) override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    pool_.forget_handle(handle);
  }

  Error rebind_for_execute(CudaDelegateHandle* handle) override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    if (!pool_.serves(handle)) {
      return Error::Ok;
    }
    ET_CHECK_OK_OR_RETURN_ERROR(error_);
    ET_CHECK_OR_RETURN_ERROR(
        pool_.allocated(),
        InvalidState,
        "offgraph_kv: prepare_step must run before execute");
    ET_CHECK_OR_RETURN_ERROR(
        !dflash_block_size_ || (!poisoned_ && pending_width_ > 0),
        InvalidState,
        "offgraph_kv: execute requires a prepared, healthy draft step");
    const Error bound = pool_.bind(handle);
    if (bound != Error::Ok && dflash_block_size_) {
      poisoned_ = true;
    }
    return bound;
  }

  // Places the declared step and writes it where the program reads it. Runs on
  // the host between executes, so its copies never land inside a capture.
  Error prepare_step(int64_t write_length, cudaStream_t stream) override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    ET_CHECK_OK_OR_RETURN_ERROR(error_);
    ET_CHECK_OR_RETURN_ERROR(
        !poisoned_ && (!dflash_block_size_ || pending_width_ == 0),
        InvalidState,
        "offgraph_kv: uncommitted step or failed cache operation; clear required");
    if (!validated_) {
      const Error valid = pool_.validate();
      if (valid != Error::Ok) {
        error_ = valid;
        return valid;
      }
      validated_ = true;
    }
    const int width = static_cast<int>(write_length);
    ET_CHECK_OR_RETURN_ERROR(
        write_length > 0 && write_length <= max_write_,
        InvalidArgument,
        "offgraph_kv: a %lld-token step is outside [1, %d]",
        static_cast<long long>(write_length),
        max_write_);
    // A static draft program pads its tail with scratch rows, as a static
    // target forward does; every query row stays a declared block row.
    const int tokens = static_cast<int>(step_seq_ids_.size());
    ET_CHECK_OR_RETURN_ERROR(
        tokens > 0 && tokens <= width,
        InvalidState,
        "offgraph_kv: a %d-token program cannot run %d declared tokens",
        width,
        tokens);

    // Every declared token continues its sequence, so the positions follow
    // from the declaration; nothing is read back from the device.
    positions_.resize(tokens);
    std::vector<int32_t> next(kMaxSeqs, -1);
    for (int i = 0; i < tokens; ++i) {
      const int32_t seq_id = step_seq_ids_[i];
      if (next[seq_id] < 0) {
        next[seq_id] = cache::CellCache::pos(seq_id);
      }
      positions_[i] = next[seq_id]++;
    }

    // Grow before placing, to where placement could reach at most, so a
    // failed allocation leaves the table as it was. Lowest-free placement
    // fills holes first, so the step reaches past used_end only once every
    // cell below it is occupied: at most occupied + tokens. One more row is
    // the scratch row, which therefore lies past every cell and every
    // read_len.
    const int64_t live = used_end();
    const int64_t occupied = capacity() - free_cells();
    ET_CHECK_OK_OR_RETURN_ERROR(pool_.prepare(
        std::min<int64_t>(
            pool_cells_, std::max<int64_t>(live, occupied + tokens) + 1),
        live,
        stream));
    const int64_t scratch = pool_.rows() - 1;

    if (dflash_block_size_) {
      active_owners_.clear();
      for (const int32_t owner : step_seq_ids_) {
        if (active_owners_.empty() || active_owners_.back() != owner) {
          active_owners_.push_back(owner);
        }
      }
      pending_width_ = width;
    }
    std::vector<const cache::CellStep*> steps;
    steps.reserve(windows_.size());
    for (size_t index = 0; index < windows_.size(); ++index) {
      const cache::CellStep* step =
          place_step(window_layers_[index], positions_.data(), tokens);
      if (step == nullptr) {
        poisoned_ = dflash_block_size_.has_value();
        return Error::InvalidArgument;
      }
      steps.push_back(step);
    }
    const Error uploaded = upload_step(steps, width, scratch, stream);
    if (uploaded != Error::Ok) {
      poisoned_ = dflash_block_size_.has_value();
      return uploaded;
    }
    step_seq_ids_.clear();
    return Error::Ok;
  }

  // The cells were claimed when the step was placed; the forward only filled
  // them.
  Error commit_step(int64_t write_length) override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    ET_CHECK_OR_RETURN_ERROR(
        write_length > 0, InvalidArgument, "write length must be positive");
    ET_CHECK_OK_OR_RETURN_ERROR(error_);
    if (!dflash_block_size_) {
      return pool_.mark_step_done(pool_.stream());
    }
    if (poisoned_ || pending_width_ == 0 || write_length != pending_width_) {
      poisoned_ = true;
      return Error::InvalidState;
    }
    const Error marked = pool_.mark_step_done(pool_.stream());
    const Error fenced = marked == Error::Ok ? pool_.synchronize() : marked;
    if (fenced != Error::Ok) {
      poisoned_ = true;
      return fenced;
    }
    for (const int32_t owner : active_owners_) {
      if (!cache::CellCache::rewind(
              owner, cache::CellCache::pos(owner) - *dflash_block_size_)) {
        poisoned_ = true;
        return Error::InvalidState;
      }
    }
    active_owners_.clear();
    pending_width_ = 0;
    return Error::Ok;
  }

  // logical_length is the read extent: every occupied cell is below it.
  OffGraphKVMetrics metrics() const override {
    std::lock_guard<std::recursive_mutex> guard(mutex_);
    OffGraphKVMetrics metrics;
    metrics.logical_length = used_end();
    metrics.flat_capacity = pool_.rows();
    metrics.growth_count = pool_.growth_count();
    metrics.allocated_bytes = pool_.allocated_bytes();
    return metrics;
  }

 protected:
  void* face(cache::FaceId id) override {
    if (void* p = cache::CellCache::face(id)) {
      return p;
    }
    return cache::expose<CudaKVCache>(this, id);
  }

 private:
  // The table's cells are the pool's rows but one: the last is scratch.
  static cache::CacheConfig table_config(const cache::CacheConfig& cfg) {
    cache::CacheConfig table = cfg;
    table.capacity = cfg.capacity - 1;
    return table;
  }

  static std::vector<CudaKVPool::Layer> pool_layers(
      const cache::CacheGeometry& geometry,
      const cache::CacheConfig& cfg,
      const std::vector<RowStorage>& rows) {
    std::vector<CudaKVPool::Layer> layers;
    layers.reserve(geometry.layers.size());
    for (size_t index = 0; index < geometry.layers.size(); ++index) {
      layers.push_back(CudaKVPool::Layer{
          geometry.layers[index].n_kv_heads,
          rows[index].width,
          static_cast<int64_t>(cfg.capacity),
          /*growable=*/true,
          rows[index].dtype});
    }
    return layers;
  }

  static std::vector<CudaKVPool::SideBuffer> side_buffers(
      const cache::CacheConfig& cfg,
      const std::vector<int>& windows) {
    const int64_t max_write = *cfg.max_write;
    std::vector<CudaKVPool::SideBuffer> buffers{
        {"__et_offgraph_kv_cells", slimc10::ScalarType::Long, {max_write}},
        {"__et_offgraph_kv_read_len", slimc10::ScalarType::Long, {1}},
    };
    for (const int window : windows) {
      buffers.push_back(
          {cell_mask_fqn(window),
           slimc10::ScalarType::Bool,
           {1, 1, max_write, static_cast<int64_t>(cfg.capacity)}});
    }
    return buffers;
  }

  // Writes the step's cells, read_len and one mask per window where the
  // program reads them, padded to the program's width. Padding tokens write
  // to the scratch row. Padding mask rows repeat the last real row: they must
  // see some cell, so every value they carry stays finite. A padding row with
  // nothing to attend would turn NaN, and a batch-wide reduction (an
  // activation scale, say) would spread it to the real rows.
  //
  // The copies read pinned staging the cache owns, never the base's step,
  // which the next verb invalidates: an async copy from pageable memory may
  // still be reading it after the call returns. The staging is refilled only
  // once the previous step's copies are done.
  Error upload_step(
      const std::vector<const cache::CellStep*>& steps,
      int width,
      int64_t scratch,
      cudaStream_t stream) {
    const cache::CellStep& first = *steps.front();
    const size_t rows = static_cast<size_t>(width);
    const size_t tokens = first.cells.size();
    const size_t queries =
        first.query_rows.empty() ? tokens : first.query_rows.size();
    const size_t mask_rows = dflash_block_size_ ? queries : rows;
    const size_t read_len = static_cast<size_t>(first.read_len);
    const size_t cells_bytes = rows * sizeof(int64_t);
    const size_t mask_bytes = mask_rows * read_len;
    ET_CHECK_OK_OR_RETURN_ERROR(reserve_staging(
        cells_bytes + sizeof(int64_t) + steps.size() * mask_bytes));
    auto* cells = reinterpret_cast<int64_t*>(staging_);
    std::copy(first.cells.begin(), first.cells.end(), cells);
    std::fill(cells + tokens, cells + rows, scratch);
    cells[rows] = first.read_len;
    uint8_t* masks = staging_ + cells_bytes + sizeof(int64_t);
    for (size_t index = 0; index < steps.size(); ++index) {
      uint8_t* mask = masks + index * mask_bytes;
      const cache::CellStep& step = *steps[index];
      for (size_t row = 0; row < queries; ++row) {
        const size_t source =
            step.query_rows.empty() ? row : step.query_rows[row];
        std::memcpy(
            mask + row * read_len,
            step.mask_bits.data() + source * read_len,
            read_len);
      }
      const uint8_t* last = mask + (queries - 1) * read_len;
      for (size_t row = queries; row < mask_rows; ++row) {
        std::memcpy(mask + row * read_len, last, read_len);
      }
    }
    const Error enqueued =
        enqueue_uploads(steps.size(), rows, mask_rows, read_len, stream);
    // Fenced even when a copy failed: those issued before it may still read
    // the staging.
    const Error fenced = fence_staging(stream);
    ET_CHECK_OK_OR_RETURN_ERROR(enqueued);
    return fenced;
  }

  // Masks fill rows [0, width) over columns [0, read_len); the program bounds
  // its sweep by read_len, so columns past it keep whatever an earlier step
  // left.
  Error enqueue_uploads(
      size_t windows,
      size_t width,
      size_t mask_rows,
      size_t read_len,
      cudaStream_t stream) {
    const size_t cells_bytes = width * sizeof(int64_t);
    for (const auto& [index, offset, bytes] :
         {std::tuple{kCellsBuffer, size_t{0}, cells_bytes},
          std::tuple{kReadLenBuffer, cells_bytes, sizeof(int64_t)}}) {
      const cudaError_t error = cudaMemcpyAsync(
          pool_.side_buffer(index),
          staging_ + offset,
          bytes,
          cudaMemcpyHostToDevice,
          stream);
      ET_CHECK_OR_RETURN_ERROR(
          error == cudaSuccess,
          Internal,
          "offgraph_kv: cannot write the step placement: %s",
          cudaGetErrorString(error));
    }
    const uint8_t* masks = staging_ + cells_bytes + sizeof(int64_t);
    for (size_t index = 0; index < windows && read_len > 0; ++index) {
      const cudaError_t error = cudaMemcpy2DAsync(
          pool_.side_buffer(kFirstMaskBuffer + index),
          static_cast<size_t>(pool_cells_),
          masks + index * mask_rows * read_len,
          read_len,
          read_len,
          mask_rows,
          cudaMemcpyHostToDevice,
          stream);
      ET_CHECK_OR_RETURN_ERROR(
          error == cudaSuccess,
          Internal,
          "offgraph_kv: cannot write the step mask: %s",
          cudaGetErrorString(error));
    }
    return Error::Ok;
  }

  // Waits for the previous step's copies to finish reading the staging, then
  // makes it hold at least `bytes`.
  Error reserve_staging(size_t bytes) {
    if (staged_ != nullptr) {
      const cudaError_t error = cudaEventSynchronize(staged_);
      ET_CHECK_OR_RETURN_ERROR(
          error == cudaSuccess,
          Internal,
          "offgraph_kv: cannot wait for the previous step's uploads: %s",
          cudaGetErrorString(error));
    }
    if (bytes <= staging_bytes_) {
      return Error::Ok;
    }
    const size_t grown = std::max(bytes, 2 * staging_bytes_);
    if (staging_ != nullptr) {
      (void)cudaFreeHost(staging_);
      staging_ = nullptr;
      staging_bytes_ = 0;
    }
    void* data = nullptr;
    const cudaError_t error = cudaMallocHost(&data, grown);
    ET_CHECK_OR_RETURN_ERROR(
        error == cudaSuccess,
        MemoryAllocationFailed,
        "offgraph_kv: cannot allocate %zu bytes of pinned staging: %s",
        grown,
        cudaGetErrorString(error));
    staging_ = static_cast<uint8_t*>(data);
    staging_bytes_ = grown;
    return Error::Ok;
  }

  // Marks where this step's copies end, for the next step to wait on. If it
  // cannot be marked, waits for them here instead.
  Error fence_staging(cudaStream_t stream) {
    cudaError_t error = cudaSuccess;
    if (staged_ == nullptr) {
      error = cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming);
    }
    if (error == cudaSuccess) {
      error = cudaEventRecord(staged_, stream);
    }
    if (error != cudaSuccess) {
      (void)cudaStreamSynchronize(stream);
      ET_LOG(
          Error,
          "offgraph_kv: cannot fence the step uploads: %s",
          cudaGetErrorString(error));
      return Error::Internal;
    }
    return Error::Ok;
  }

  // Guards everything below and the base's table. The runner drives the verbs
  // and the delegate the steps, from whichever threads they run on. Recursive
  // because the base's verbs call each other virtually: seq_clone takes its
  // new id through seq_new.
  mutable std::recursive_mutex mutex_;

  // The program's declared cells: the pool's rows at most, and the mask row
  // pitch.
  const int pool_cells_;
  const int max_write_;
  const std::optional<int> dflash_block_size_;
  const std::vector<int> windows_;
  std::vector<int> window_layers_;
  CudaKVPool pool_;
  std::vector<int32_t> step_seq_ids_;
  std::vector<int32_t> positions_;
  std::vector<int32_t> active_owners_;
  int pending_width_{0};
  bool poisoned_{false};
  // Pinned host staging for one step's uploads, and the event marking where
  // the last step's copies from it end.
  uint8_t* staging_{nullptr};
  size_t staging_bytes_{0};
  cudaEvent_t staged_{nullptr};
  bool validated_{false};
  Error error_{Error::Ok};
};

// Batched-sequence layout: every sequence keeps a private history in its own
// column of each layer's storage, as MLX's batched-sequence cache keeps one
// buffer per sequence. A layer's storage is [rows, columns, H, D] (declared
// [1, rows * declared_columns, H, D]): seq_info supplies the physical row
// pitch in its fifth field. Row = the position, or position % rows on a ring
// layer. Attention reads only its own column, bounded by its own length.
// The last column is scratch,
// written by static-width padding and never read. A program exported before
// seq_info carried the pitch declares four fields and addresses every column
// at the declared width, so its cache allocates them all and never resizes.
//
// The neutral SequenceCache plans each sequence: admission against its
// capacity, ring limits, and rewind floors. The pool owns the bytes; rows grow
// together for every column. Before each forward, prepare_step writes each
// token's column (seq_cols) and one
// (q_start, q_len, column, length, physical_columns) row per
// run of one sequence's query rows (seq_info) into buffers the program reads
// at fixed addresses, so a captured CUDA graph serves any mix of sequences.
// Owner columns grow on admission and reserve a final scratch column.
//
// A DFlash draft step declares, per owner, its new context then its block;
// only the block is queried, it sees all of that owner's history, and it is
// dropped again after the forward, as on the cell layout. Draft owner columns
// grow on admission like any other. Admission is refused while a block is
// claimed, by a prepared forward or one aborted until clear(), so a resize
// never moves storage under a forward and only ever copies committed context.
constexpr char kSeqColsFqn[] = "__et_offgraph_kv_seq_cols";
constexpr char kSeqInfoFqn[] = "__et_offgraph_kv_seq_info";
constexpr size_t kSeqColsBuffer = 0;
constexpr size_t kSeqInfoBuffer = 1;
constexpr int kSequenceInfoFields = 5;
constexpr int kFixedWidthSequenceInfoFields = 4;

// One owner column and the scratch column.
constexpr int kInitialSequenceColumns = 2;

class CudaBatchedSequenceCache final : public cache::Cache,
                                       public cache::BatchControl,
                                       public CudaKVCache {
 public:
  CudaBatchedSequenceCache(
      const cache::CacheGeometry& geometry,
      const cache::CacheConfig& cfg,
      const std::vector<RowStorage>& rows,
      int declared_capacity)
      : geometry_(geometry),
        cfg_(cfg),
        max_seqs_(*cfg.max_seqs),
        max_write_(*cfg.max_write),
        max_segments_(batched_sequence_max_segments(*cfg.max_seqs)),
        dflash_block_size_(geometry.dflash_block_size),
        columns_(kInitialSequenceColumns),
        pool_(
            pool_layers(geometry, cfg, rows, declared_capacity),
            {{kSeqColsFqn, slimc10::ScalarType::Long, {*cfg.max_write}},
             {kSeqInfoFqn,
              slimc10::ScalarType::Int,
              {batched_sequence_max_segments(*cfg.max_seqs),
               kSequenceInfoFields}}},
            static_cast<int64_t>(cfg.initial_capacity) * (*cfg.max_seqs + 1),
            *cfg.max_seqs + 1,
            kInitialSequenceColumns) {
    for (const cache::LayerGeometry& layer : geometry.layers) {
      layer_rows_.push_back(rows_of(layer, cfg.capacity, max_write_));
    }
  }

  CudaBatchedSequenceCache(const CudaBatchedSequenceCache&) = delete;
  CudaBatchedSequenceCache& operator=(const CudaBatchedSequenceCache&) = delete;

  ~CudaBatchedSequenceCache() override {
    if (staged_ != nullptr) {
      (void)cudaEventSynchronize(staged_);
      (void)cudaEventDestroy(staged_);
    }
    if (staging_ != nullptr) {
      (void)cudaFreeHost(staging_);
    }
  }

  // -- CacheControl / BatchControl.

  // Every sequence's capacity, summed: the most the cache holds at once.
  int capacity() const override {
    return cfg_.capacity * max_seqs_;
  }

  // Drops every sequence and keeps the storage, so a reset neither regrows
  // nor invalidates captured graphs.
  void clear() override {
    std::lock_guard<std::mutex> guard(mutex_);
    if (pool_.allocated()) {
      // A failed forward can be abandoned by a different host thread. Fence
      // the originating stream before reusing its sequence columns.
      if (pool_.synchronize(/*all_streams=*/true) != Error::Ok) {
        // Recycling columns a forward may still write is unsafe; a later
        // clear() retries the fence.
        poisoned_ = true;
        return;
      }
    }
    seqs_.clear();
    step_seq_ids_.clear();
    pending_target_steps_.clear();
    pending_owners_.clear();
    poisoned_ = false;
    inflight_width_ = 0;
    last_activity_ = std::chrono::steady_clock::now();
  }

  bool declare_step(const std::vector<int32_t>& seq_ids) override {
    std::lock_guard<std::mutex> guard(mutex_);
    if (poisoned_ || inflight_width_ || seq_ids.empty() ||
        seq_ids.size() > static_cast<size_t>(max_write_)) {
      return false;
    }
    std::map<int32_t, int> counts;
    int runs = 0;
    for (size_t i = 0; i < seq_ids.size(); ++i) {
      const auto owner = seqs_.find(seq_ids[i]);
      if (owner == seqs_.end() || owner->second.invalid) {
        return false;
      }
      ++counts[seq_ids[i]];
      runs += (i == 0 || seq_ids[i] != seq_ids[i - 1]) ? 1 : 0;
    }
    if (runs > max_segments_ ||
        (dflash_block_size_ && runs != static_cast<int>(counts.size()))) {
      return false;
    }
    for (const auto& [seq_id, count] : counts) {
      const cache::SequenceCache& plan = seqs_.at(seq_id).plan;
      if (dflash_block_size_ && count < *dflash_block_size_) {
        return false;
      }
      for (size_t layer = 0; layer < geometry_.layers.size(); ++layer) {
        if (!plan.plan(static_cast<int>(layer), plan.length(), count)) {
          return false;
        }
      }
    }
    step_seq_ids_ = seq_ids;
    return true;
  }

  std::optional<int> max_seqs() const override {
    return max_seqs_;
  }

  std::optional<int32_t> seq_new() override {
    std::lock_guard<std::mutex> guard(mutex_);
    const auto id = free_sequence_id();
    // A pending draft block, even of an aborted forward, is still claimed.
    if (!id || poisoned_ || inflight_width_ || !pending_owners_.empty()) {
      return std::nullopt;
    }
    // ensure_columns() gives the new owner a free physical column.
    seqs_.emplace(*id, Sequence{-1, cache::SequenceCache(geometry_, cfg_)});
    bool admitted = false;
    aoti::ScopeGuard rollback([&]() noexcept {
      if (!admitted) {
        seqs_.erase(*id);
      }
    });
    const Error resized = ensure_columns(cudaStreamPerThread);
    if (resized != Error::Ok) {
      if (resized == Error::InvalidState) {
        poisoned_ = true;
      }
      return std::nullopt;
    }
    admitted = true;
    last_activity_ = std::chrono::steady_clock::now();
    return *id;
  }

  // Copies the retained prefix into a free column: a sequence's history is
  // private, so a fork cannot share it.
  std::optional<int32_t> seq_clone(int32_t src, std::optional<int> upto)
      override {
    std::lock_guard<std::mutex> guard(mutex_);
    const auto source = seqs_.find(src);
    const auto id = free_sequence_id();
    if (source == seqs_.end() || source->second.invalid || !id ||
        !pool_.allocated() || poisoned_ || inflight_width_ ||
        !pending_owners_.empty()) {
      return std::nullopt;
    }
    // The copies below run on this thread's stream, which may not be the
    // stream the previous step wrote on. Borrow the pool's device and order
    // behind that step first.
    const auto device = CUDAGuard::create(pool_.device());
    if (!device.ok()) {
      return std::nullopt;
    }
    const int length = source->second.plan.length();
    const int keep = std::min(upto.value_or(length), length);
    cache::SequenceCache plan(source->second.plan);
    if (keep <= 0 || !plan.rewind(keep)) {
      return std::nullopt;
    }
    seqs_.emplace(*id, Sequence{-1, std::move(plan)});
    bool admitted = false;
    aoti::ScopeGuard rollback([&]() noexcept {
      if (!admitted) {
        seqs_.erase(*id);
      }
    });
    const Error resized = ensure_columns(cudaStreamPerThread);
    if (resized != Error::Ok) {
      if (resized == Error::InvalidState) {
        poisoned_ = true;
      }
      return std::nullopt;
    }
    const cudaStream_t stream = cudaStreamPerThread;
    if (copy_column(
            source->second.column, seqs_.at(*id).column, keep, stream) !=
            Error::Ok ||
        pool_.mark_step_done(stream) != Error::Ok) {
      // A failed copy must finish before its column can be reused.
      if (pool_.synchronize(/*all_streams=*/true) != Error::Ok) {
        poisoned_ = true;
      }
      return std::nullopt;
    }
    admitted = true;
    last_activity_ = std::chrono::steady_clock::now();
    return *id;
  }

  bool seq_rm(int32_t seq_id) override {
    std::lock_guard<std::mutex> guard(mutex_);
    if (inflight_width_) {
      return false;
    }
    if (std::find(step_seq_ids_.begin(), step_seq_ids_.end(), seq_id) !=
        step_seq_ids_.end()) {
      step_seq_ids_.clear();
    }
    // Logical removal does not free storage; verbs run between forwards.
    const bool removed = seqs_.erase(seq_id) > 0;
    if (removed) {
      last_activity_ = std::chrono::steady_clock::now();
    }
    return removed;
  }

  bool rewind(int32_t seq_id, int position) override {
    std::lock_guard<std::mutex> guard(mutex_);
    const auto it = seqs_.find(seq_id);
    const bool rewound = !poisoned_ && !inflight_width_ && it != seqs_.end() &&
        !it->second.invalid && it->second.plan.rewind(position);
    if (rewound) {
      last_activity_ = std::chrono::steady_clock::now();
    }
    return rewound;
  }

  int pos(int32_t seq_id) const override {
    std::lock_guard<std::mutex> guard(mutex_);
    const auto it = seqs_.find(seq_id);
    return it == seqs_.end() ? 0 : it->second.plan.length();
  }

  // -- CudaKVCache.

  runtime::Result<bool> note_handle(CudaDelegateHandle* handle) override {
    std::lock_guard<std::mutex> guard(mutex_);
    const auto info = handle->offgraph_kv_sizes.find(kSeqInfoFqn);
    if (info_fields_ != kFixedWidthSequenceInfoFields &&
        info != handle->offgraph_kv_sizes.end() &&
        info->second ==
            std::vector<int64_t>{
                max_segments_, kFixedWidthSequenceInfoFields}) {
      Error fixed = pool_.set_side_buffer_sizes(kSeqInfoBuffer, info->second);
      if (fixed == Error::Ok) {
        fixed =
            resize_columns(max_seqs_ + 1, max_seqs_ + 1, cudaStreamPerThread);
      }
      if (fixed != Error::Ok) {
        error_ = fixed;
        return fixed;
      }
      info_fields_ = kFixedWidthSequenceInfoFields;
    }
    auto serves = pool_.note_handle(handle);
    if (!serves.ok()) {
      error_ = serves.error();
    }
    return serves;
  }

  void forget_handle(CudaDelegateHandle* handle) override {
    std::lock_guard<std::mutex> guard(mutex_);
    pool_.forget_handle(handle);
  }

  Error rebind_for_execute(CudaDelegateHandle* handle) override {
    std::lock_guard<std::mutex> guard(mutex_);
    if (!pool_.serves(handle)) {
      return Error::Ok;
    }
    ET_CHECK_OK_OR_RETURN_ERROR(error_);
    ET_CHECK_OR_RETURN_ERROR(
        pool_.allocated(),
        InvalidState,
        "offgraph_kv: prepare_step must run before execute");
    return pool_.bind(handle);
  }

  Error prepare_step(int64_t write_length, cudaStream_t stream) override {
    std::lock_guard<std::mutex> guard(mutex_);
    ET_CHECK_OK_OR_RETURN_ERROR(error_);
    ET_CHECK_OR_RETURN_ERROR(
        !poisoned_ && (!dflash_block_size_ || pending_owners_.empty()),
        InvalidState,
        "offgraph_kv: uncommitted step or failed cache operation; clear required");
    ET_CHECK_OR_RETURN_ERROR(
        !inflight_width_,
        InvalidState,
        "offgraph_kv: a forward is still prepared");
    if (!validated_) {
      const Error valid = pool_.validate();
      if (valid != Error::Ok) {
        error_ = valid;
        return valid;
      }
      validated_ = true;
    }
    const int tokens = static_cast<int>(step_seq_ids_.size());
    ET_CHECK_OR_RETURN_ERROR(
        write_length > 0 && write_length <= max_write_ && tokens > 0 &&
            tokens <= write_length,
        InvalidArgument,
        "offgraph_kv: a %lld-token program cannot run %d declared tokens",
        static_cast<long long>(write_length),
        tokens);

    // One run per segment, each continuing its sequence.
    struct Run {
      int32_t seq_id;
      int start;
      int length;
    };
    std::vector<Run> runs;
    std::map<int32_t, int> next;
    for (int i = 0; i < tokens; ++i) {
      const int32_t seq_id = step_seq_ids_[i];
      if (runs.empty() || runs.back().seq_id != seq_id) {
        runs.push_back({seq_id, i, 0});
      }
      ++runs.back().length;
      next.emplace(seq_id, seqs_.at(seq_id).plan.length());
    }
    // Rows every column must hold once this step lands, and those it holds now.
    int64_t live = 0;
    int64_t required = 0;
    for (const auto& [seq_id, sequence] : seqs_) {
      live = std::max<int64_t>(live, sequence.plan.length());
    }
    std::map<int32_t, int> ends = next;
    for (const Run& run : runs) {
      ends[run.seq_id] += run.length;
    }
    std::vector<std::pair<int32_t, cache::SeqStepPlan>> plans;
    plans.reserve(ends.size());
    for (const auto& [seq_id, end] : ends) {
      const auto& owner = seqs_.at(seq_id);
      const auto step =
          owner.plan.plan(0, owner.plan.length(), end - owner.plan.length());
      ET_CHECK_OR_RETURN_ERROR(
          step.has_value(), InvalidArgument, "offgraph_kv: uncommittable step");
      plans.emplace_back(seq_id, *step);
      required = std::max<int64_t>(required, end);
    }
    if (dflash_block_size_) {
      pending_owners_.reserve(plans.size());
    }
    ET_CHECK_OR_RETURN_ERROR(
        static_cast<int>(seqs_.size()) < columns_,
        InvalidState,
        "offgraph_kv: admission must provide every owner a column");
    bool prepared = false;
    aoti::ScopeGuard fence_failed_prepare([&]() noexcept {
      if (!prepared && pool_.synchronize(/*all_streams=*/true) != Error::Ok) {
        poisoned_ = true;
      }
    });
    // First allocation may fall back to the width needed by live owners and
    // scratch, unless the program addresses every declared column.
    int min_columns =
        info_fields_ == kFixedWidthSequenceInfoFields ? columns_ : 0;
    for (const auto& [seq_id, sequence] : seqs_) {
      min_columns = std::max(min_columns, sequence.column + 2);
    }
    const Error pooled = pool_.prepare(
        std::min<int64_t>(required, cfg_.capacity) * columns_,
        live * columns_,
        stream,
        min_columns);
    columns_ = pool_.columns();
    ET_CHECK_OK_OR_RETURN_ERROR(pooled);
    ET_CHECK_OK_OR_RETURN_ERROR(
        check_one_sequence_columns(max_seqs_, columns_));

    ET_CHECK_OK_OR_RETURN_ERROR(reserve_staging(
        static_cast<size_t>(max_write_) * sizeof(int64_t) +
        static_cast<size_t>(max_segments_) * info_fields_ * sizeof(int32_t)));
    auto* cols = reinterpret_cast<int64_t*>(staging_);
    auto* info = reinterpret_cast<int32_t*>(cols + max_write_);
    std::fill(cols, cols + write_length, static_cast<int64_t>(columns_ - 1));
    std::fill(info, info + max_segments_ * info_fields_, 0);
    if (info_fields_ == kSequenceInfoFields) {
      for (int index = 0; index < max_segments_; ++index) {
        info[index * kSequenceInfoFields + 4] = columns_;
      }
    }
    int q_start = 0;
    for (size_t index = 0; index < runs.size(); ++index) {
      const Run& run = runs[index];
      const int column = seqs_.at(run.seq_id).column;
      std::fill(cols + run.start, cols + run.start + run.length, column);
      int32_t* row = info + index * info_fields_;
      const int end = next[run.seq_id] + run.length;
      next[run.seq_id] = end;
      // A draft queries only each owner's block, packed owner by owner.
      const int queries = dflash_block_size_ ? *dflash_block_size_ : run.length;
      row[0] = dflash_block_size_ ? q_start : run.start;
      row[1] = queries;
      row[2] = column;
      row[3] = end;
      q_start += queries;
    }
    const Error enqueued = upload(static_cast<size_t>(write_length), stream);
    const Error fenced = fence_staging(stream);
    ET_CHECK_OK_OR_RETURN_ERROR(enqueued);
    ET_CHECK_OK_OR_RETURN_ERROR(fenced);

    if (dflash_block_size_) {
      // Draft blocks remain claimed until commit drops them or clear resets
      // the abandoned draft. Targets publish no frontier until commit.
      for (const auto& [owner, plan] : plans) {
        seqs_.at(owner).plan.commit(plan);
        pending_owners_.push_back(owner);
      }
    } else {
      pending_target_steps_ = std::move(plans);
    }
    step_seq_ids_.clear();
    inflight_width_ = write_length;
    prepared = true;
    last_activity_ = std::chrono::steady_clock::now();
    return Error::Ok;
  }

  Error commit_step(int64_t write_length) override {
    std::lock_guard<std::mutex> guard(mutex_);
    ET_CHECK_OR_RETURN_ERROR(
        write_length > 0, InvalidArgument, "write length must be positive");
    ET_CHECK_OR_RETURN_ERROR(
        inflight_width_,
        InvalidState,
        "offgraph_kv: no prepared forward to commit");
    ET_CHECK_OR_RETURN_ERROR(
        write_length == inflight_width_,
        InvalidArgument,
        "offgraph_kv: commit width must match the prepared forward");
    ET_CHECK_OK_OR_RETURN_ERROR(error_);
    ET_CHECK_OR_RETURN_ERROR(
        !poisoned_,
        InvalidState,
        "offgraph_kv: uncommitted step or failed cache operation; clear required");
    ET_CHECK_OK_OR_RETURN_ERROR(pool_.mark_step_done(pool_.stream()));
    for (const auto& [owner, plan] : pending_target_steps_) {
      seqs_.at(owner).plan.commit(plan);
    }
    pending_target_steps_.clear();
    inflight_width_ = 0;
    // A draft's block is scratch: the next draft rewrites it.
    for (const int32_t owner : pending_owners_) {
      const auto it = seqs_.find(owner);
      if (it != seqs_.end() &&
          !it->second.plan.rewind(
              it->second.plan.length() - *dflash_block_size_)) {
        pending_owners_.clear();
        return Error::InvalidState;
      }
    }
    pending_owners_.clear();
    last_activity_ = std::chrono::steady_clock::now();
    return Error::Ok;
  }

  Error abort_step() override {
    std::lock_guard<std::mutex> guard(mutex_);
    if (!inflight_width_) {
      return Error::Ok;
    }
    // Even the committed prefix is unsafe: a partial forward can overwrite
    // retained rows of a wrapped ring. Keep other owners usable.
    for (const auto& step : pending_target_steps_) {
      seqs_.at(step.first).invalid = true;
    }
    pending_target_steps_.clear();
    const Error error = pool_.synchronize(/*all_streams=*/true);
    if (error != Error::Ok) {
      poisoned_ = true;
      return error;
    }
    inflight_width_ = 0;
    return Error::Ok;
  }

  // logical_length is the longest sequence: every column holds that many rows.
  OffGraphKVMetrics metrics() const override {
    std::lock_guard<std::mutex> guard(mutex_);
    OffGraphKVMetrics metrics;
    for (const auto& [seq_id, sequence] : seqs_) {
      metrics.logical_length =
          std::max<int64_t>(metrics.logical_length, sequence.plan.length());
    }
    metrics.flat_capacity =
        std::min<int64_t>(pool_.rows() / columns_, cfg_.capacity);
    metrics.growth_count = pool_.growth_count();
    metrics.allocated_bytes = pool_.allocated_bytes();
    metrics.reserved_bytes = pool_.reserved_bytes();
    metrics.peak_reserved_bytes = pool_.peak_reserved_bytes();
    metrics.physical_columns = columns_;
    metrics.declared_columns = max_seqs_ + 1;
    metrics.live_sequences = seqs_.size();
    metrics.column_resize_count = pool_.column_resize_count();
    return metrics;
  }

  CudaGraphMetrics graph_metrics(std::string_view method) const override {
    std::lock_guard<std::mutex> guard(mutex_);
    return pool_.graph_metrics(method);
  }

  void set_max_growth_columns(int max_columns) override {
    std::lock_guard<std::mutex> guard(mutex_);
    max_growth_columns_ = max_columns;
  }

  Error compact_columns(int spare_columns, std::chrono::milliseconds quiet_for)
      override {
    std::lock_guard<std::mutex> guard(mutex_);
    if (info_fields_ == kFixedWidthSequenceInfoFields) {
      return Error::NotSupported;
    }
    ET_CHECK_OR_RETURN_ERROR(
        !poisoned_ && !inflight_width_ && pending_owners_.empty(),
        InvalidState,
        "offgraph_kv: compact only between committed forwards");
    ET_CHECK_OR_RETURN_ERROR(
        spare_columns >= 0 && spare_columns <= max_seqs_,
        InvalidArgument,
        "offgraph_kv: invalid spare columns");
    ET_CHECK_OR_RETURN_ERROR(
        quiet_for.count() >= 0,
        InvalidArgument,
        "offgraph_kv: negative quiet interval");
    if (std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - last_activity_) < quiet_for) {
      return Error::Ok;
    }
    const int live = static_cast<int>(seqs_.size());
    const int target = static_cast<int>(std::min<int64_t>(
        columns_,
        std::min<int64_t>(
            max_seqs_, std::max<int64_t>(1, live + int64_t{spare_columns})) +
            1));
    const auto device = CUDAGuard::create(pool_.device());
    ET_CHECK_OK_OR_RETURN_ERROR(device.error());
    const int old_columns = columns_;
    // Compaction keeps the requested spare columns or fails; it never falls
    // back to a narrower width.
    const Error resized = resize_columns(target, target, cudaStreamPerThread);
    last_activity_ = std::chrono::steady_clock::now();
    if (resized != Error::Ok) {
      if (resized == Error::InvalidState) {
        poisoned_ = true;
        return resized;
      }
      // A failed resize has freed and fenced any replacement storage it built.
      pool_.trim_storage();
      return resized;
    }
    if (columns_ < old_columns && pool_.allocated()) {
      // The new mappings are committed. Fence old-buffer frees before giving
      // unused storage back; never roll back into the retired addresses.
      const Error fenced = pool_.synchronize(/*all_streams=*/false);
      if (fenced != Error::Ok) {
        poisoned_ = true;
        return fenced;
      }
      // The storage pool holds only this cache's K/V, so everything unused
      // goes back, including whatever earlier growth and failed attempts freed
      // and no synchronization has returned yet.
      pool_.trim_storage();
    }
    return Error::Ok;
  }

 protected:
  void* face(cache::FaceId id) override {
    return cache::expose<cache::BatchControl, CudaKVCache>(this, id);
  }

 private:
  struct Sequence {
    int column;
    cache::SequenceCache plan;
    bool invalid = false;
  };

  // A ring never needs more rows than a sequence can hold; it then never wraps.
  static int64_t
  rows_of(const cache::LayerGeometry& layer, int capacity, int max_write) {
    if (!is_ring(layer)) {
      return capacity;
    }
    return std::min<int64_t>(
        capacity, static_cast<int64_t>(layer.policy.window) + max_write - 1);
  }

  static std::vector<CudaKVPool::Layer> pool_layers(
      const cache::CacheGeometry& geometry,
      const cache::CacheConfig& cfg,
      const std::vector<RowStorage>& rows,
      int declared_capacity) {
    const int64_t columns = *cfg.max_seqs + 1;
    std::vector<CudaKVPool::Layer> layers;
    for (size_t index = 0; index < geometry.layers.size(); ++index) {
      const cache::LayerGeometry& layer = geometry.layers[index];
      layers.push_back(CudaKVPool::Layer{
          layer.n_kv_heads,
          rows[index].width,
          rows_of(layer, declared_capacity, *cfg.max_write) * columns,
          // A ring cannot wrap before it holds all its rows, so until then
          // it grows with the flat layers.
          /*growable=*/true,
          rows[index].dtype,
          rows_of(layer, cfg.capacity, *cfg.max_write)});
    }
    return layers;
  }

  std::optional<int> free_sequence_id() const {
    for (int id = 0; id < max_seqs_; ++id) {
      if (seqs_.count(id) == 0) {
        return id;
      }
    }
    return std::nullopt;
  }

  Error ensure_columns(cudaStream_t stream) {
    const int live = static_cast<int>(seqs_.size());
    int target = live + 1 <= columns_
        ? columns_
        : static_cast<int>(std::min<int64_t>(
              max_seqs_ + 1LL,
              std::max<int64_t>(live + 1LL, 2LL * (columns_ - 1) + 1)));
    if (live + 1 > columns_) {
      target = std::max(live + 1, std::min(target, max_growth_columns_));
    }
    // Under memory pressure, take the widest width that fits, down to the
    // required one. A resize holds the old and new storage at once, so under
    // steady pressure the width reached here is usually final. Spare columns
    // avoid a failed attempt, a full KV copy and graph recapture on later
    // admissions. Failed resizing leaves storage, mapping and bindings intact.
    // Without growth nothing is copied, so every owner keeps its column.
    ET_CHECK_OK_OR_RETURN_ERROR(
        resize_columns(target, target == columns_ ? target : live + 1, stream));
    return Error::Ok;
  }

  // Resizes to `target` columns, or under memory pressure to the widest width
  // down to min_target that fits. Owners are mapped below min_target - 1.
  Error resize_columns(int target, int min_target, cudaStream_t stream) {
    std::map<int32_t, int> next;
    std::unordered_set<int> used;
    for (const auto& [id, sequence] : seqs_) {
      if (sequence.column < 0) {
        continue;
      }
      // Every valid state maps owners below the current scratch column, in
      // the grow, shrink and same-width paths alike.
      ET_CHECK_OR_RETURN_ERROR(
          sequence.column < columns_ - 1,
          InvalidState,
          "offgraph_kv: invalid physical owner mapping");
      if (sequence.column < min_target - 1) {
        ET_CHECK_OR_RETURN_ERROR(
            used.insert(sequence.column).second,
            InvalidState,
            "offgraph_kv: invalid physical owner mapping");
        next.emplace(id, sequence.column);
      }
    }
    for (const auto& [id, sequence] : seqs_) {
      if (next.count(id) != 0) {
        continue;
      }
      int column = 0;
      while (used.count(column) != 0) {
        ++column;
      }
      ET_CHECK_OR_RETURN_ERROR(
          column < min_target - 1,
          InvalidState,
          "offgraph_kv: missing physical column");
      next.emplace(id, column);
      used.insert(column);
    }
    if (target != columns_) {
      std::vector<std::pair<int, int>> retained;
      int live_rows = 0;
      for (const auto& [id, sequence] : seqs_) {
        if (sequence.column >= 0) {
          retained.emplace_back(sequence.column, next.at(id));
        }
        live_rows = std::max(live_rows, sequence.plan.length());
      }
      ET_CHECK_OK_OR_RETURN_ERROR(pool_.resize_columns(
          target, retained, live_rows, stream, min_target));
      columns_ = pool_.columns();
    }
    for (auto& [id, sequence] : seqs_) {
      sequence.column = next.at(id);
    }
    return Error::Ok;
  }

  // Copies rows [0, keep) of every flat layer, and a ring layer's whole ring,
  // from one column to another, ordered behind the previous step: the copies
  // run on this thread's stream, which may not be the stream that step wrote
  // on.
  Error copy_column(int from, int to, int keep, cudaStream_t stream) {
    ET_CHECK_OK_OR_RETURN_ERROR(pool_.follow_previous_step(stream));
    for (size_t index = 0; index < geometry_.layers.size(); ++index) {
      const cache::LayerGeometry& layer = geometry_.layers[index];
      const size_t slot = pool_.layer_row_bytes(index);
      const size_t pitch = slot * columns_;
      const int64_t held =
          std::min(layer_rows_[index], pool_.rows() / columns_);
      const int64_t rows =
          is_ring(layer) ? held : std::min<int64_t>(keep, held);
      for (const bool value : {false, true}) {
        auto* base = static_cast<uint8_t*>(pool_.layer_data(index, value));
        const cudaError_t error = cudaMemcpy2DAsync(
            base + slot * to,
            pitch,
            base + slot * from,
            pitch,
            slot,
            static_cast<size_t>(rows),
            cudaMemcpyDeviceToDevice,
            stream);
        if (error != cudaSuccess) {
          // Earlier layers may already have queued copies into the free
          // column. Fence them before a failed clone lets that column be
          // reused.
          (void)cudaStreamSynchronize(stream);
          ET_LOG(
              Error,
              "offgraph_kv: cannot copy a sequence's history: %s",
              cudaGetErrorString(error));
          return Error::Internal;
        }
      }
    }
    return Error::Ok;
  }

  Error upload(size_t width, cudaStream_t stream) {
    const size_t cols_bytes = static_cast<size_t>(max_write_) * sizeof(int64_t);
    for (const auto& [index, offset, bytes] :
         {std::tuple{kSeqColsBuffer, size_t{0}, width * sizeof(int64_t)},
          std::tuple{
              kSeqInfoBuffer,
              cols_bytes,
              static_cast<size_t>(max_segments_) * info_fields_ *
                  sizeof(int32_t)}}) {
      const cudaError_t error = cudaMemcpyAsync(
          pool_.side_buffer(index),
          staging_ + offset,
          bytes,
          cudaMemcpyHostToDevice,
          stream);
      ET_CHECK_OR_RETURN_ERROR(
          error == cudaSuccess,
          Internal,
          "offgraph_kv: cannot write the step's sequences: %s",
          cudaGetErrorString(error));
    }
    return Error::Ok;
  }

  // Waits for the previous step's copies to finish reading the staging, then
  // makes it hold at least `bytes`.
  Error reserve_staging(size_t bytes) {
    if (staged_ != nullptr) {
      const cudaError_t error = cudaEventSynchronize(staged_);
      ET_CHECK_OR_RETURN_ERROR(
          error == cudaSuccess,
          Internal,
          "offgraph_kv: cannot wait for the previous step's uploads: %s",
          cudaGetErrorString(error));
    }
    if (bytes <= staging_bytes_) {
      return Error::Ok;
    }
    if (staging_ != nullptr) {
      (void)cudaFreeHost(staging_);
      staging_ = nullptr;
      staging_bytes_ = 0;
    }
    void* data = nullptr;
    const cudaError_t error = cudaMallocHost(&data, bytes);
    ET_CHECK_OR_RETURN_ERROR(
        error == cudaSuccess,
        MemoryAllocationFailed,
        "offgraph_kv: cannot allocate %zu bytes of pinned staging: %s",
        bytes,
        cudaGetErrorString(error));
    staging_ = static_cast<uint8_t*>(data);
    staging_bytes_ = bytes;
    return Error::Ok;
  }

  Error fence_staging(cudaStream_t stream) {
    cudaError_t error = cudaSuccess;
    if (staged_ == nullptr) {
      error = cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming);
    }
    if (error == cudaSuccess) {
      error = cudaEventRecord(staged_, stream);
    }
    if (error != cudaSuccess) {
      (void)cudaStreamSynchronize(stream);
      ET_LOG(
          Error,
          "offgraph_kv: cannot fence the step uploads: %s",
          cudaGetErrorString(error));
      return Error::Internal;
    }
    return Error::Ok;
  }

  // Guards everything below. The runner drives the verbs and the delegate the
  // steps, from whichever threads they run on.
  mutable std::mutex mutex_;

  const cache::CacheGeometry geometry_;
  const cache::CacheConfig cfg_;
  const int max_seqs_;
  const int max_write_;
  const int max_segments_;
  const std::optional<int> dflash_block_size_;
  int columns_;
  // Fields per seq_info row the program was compiled with.
  int info_fields_{kSequenceInfoFields};
  // set_max_growth_columns(): the widest physical width growth aims for.
  int max_growth_columns_{std::numeric_limits<int>::max()};
  int64_t inflight_width_{0};
  std::chrono::steady_clock::time_point last_activity_ =
      std::chrono::steady_clock::now();
  std::vector<int64_t> layer_rows_;
  CudaKVPool pool_;
  std::map<int32_t, Sequence> seqs_;
  std::vector<int32_t> step_seq_ids_;
  std::vector<std::pair<int32_t, cache::SeqStepPlan>> pending_target_steps_;
  std::vector<int32_t> pending_owners_;
  uint8_t* staging_{nullptr};
  size_t staging_bytes_{0};
  cudaEvent_t staged_{nullptr};
  bool validated_{false};
  // A failed device fence requires a successful clear().
  bool poisoned_{false};
  Error error_{Error::Ok};
};

} // namespace

runtime::Error check_one_sequence_columns(int max_seqs, int64_t columns) {
  ET_CHECK_OR_RETURN_ERROR(
      max_seqs != 1 || columns == kInitialSequenceColumns,
      InvalidState,
      "offgraph_kv: a program of one sequence runs at its declared %d columns, "
      "not %lld: its prefill attention may address K and V at the declared "
      "pitch",
      kInitialSequenceColumns,
      static_cast<long long>(columns));
  return Error::Ok;
}

bool compact_idle_columns(
    CudaKVCache& kv,
    std::chrono::milliseconds quiet_for) {
  const auto metrics = kv.metrics();
  // Time controls when this runs, never which owners can be removed.
  if (metrics.physical_columns <= 2 ||
      4 * metrics.live_sequences + 1 >= metrics.physical_columns) {
    return true;
  }
  const Error error =
      kv.compact_columns(static_cast<int>(metrics.live_sequences), quiet_for);
  if (error == Error::NotSupported) {
    return true;
  }
  if (error != Error::Ok) {
    ET_LOG(
        Error,
        "offgraph_kv: idle KV compaction failed (%d)",
        static_cast<int>(error));
  }
  return error == Error::Ok;
}

std::shared_ptr<cache::Cache> make_cuda_sequence_kv_cache(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg) {
  if (geometry.dflash_block_size.has_value()) {
    ET_LOG(Error, "offgraph_kv: DFlash is unsupported on CUDA");
    return nullptr;
  }
  const auto rows = storage_rows(geometry, cfg);
  if (!rows) {
    return nullptr;
  }
  // Checked before constructing: SequenceCache asserts on an invalid geometry,
  // and returning null lets CacheFactory report the failure instead.
  if (!cache::valid(geometry, cfg) || geometry.dflash_block_size ||
      cfg.initial_capacity <= 0 || cfg.initial_capacity > cfg.capacity) {
    ET_LOG(Error, "offgraph_kv: invalid cache geometry or config");
    return nullptr;
  }
  // A ring layer is sized window + max_write - 1, and the lowered graph bakes
  // that same expression in when it traces index_copy_. Defaulting max_write
  // to the window here would allocate short of what the graph addresses.
  if (!cfg.max_write) {
    for (const cache::LayerGeometry& layer : geometry.layers) {
      if (is_ring(layer)) {
        ET_LOG(Error, "offgraph_kv: ring layers require max_write");
        return nullptr;
      }
    }
  }
  return std::make_shared<CudaSequenceKVCache>(geometry, cfg, *rows);
}

std::shared_ptr<cache::Cache> make_cuda_cell_kv_cache(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg) {
  const auto rows = storage_rows(geometry, cfg);
  if (!rows) {
    return nullptr;
  }
  if (!cache::valid(geometry, cfg) || cfg.initial_capacity <= 0 ||
      cfg.initial_capacity > cfg.capacity) {
    ET_LOG(Error, "offgraph_kv: invalid cache geometry or config");
    return nullptr;
  }
  // The step buffers are declared [max_write] and [max_write, max_cells]; a
  // cache without the program's widest step cannot address them.
  if (!cfg.max_write || *cfg.max_write <= 0 || *cfg.max_write > cfg.capacity) {
    ET_LOG(Error, "offgraph_kv: the cell layout requires max_write");
    return nullptr;
  }
  // One pool row is the padding scratch; the table needs at least one cell.
  if (cfg.capacity < 2 ||
      (geometry.dflash_block_size &&
       (*geometry.dflash_block_size >= cfg.capacity ||
        *geometry.dflash_block_size > *cfg.max_write))) {
    ET_LOG(Error, "offgraph_kv: the cell layout needs at least two cells");
    return nullptr;
  }
  std::set<int> windows;
  for (const cache::LayerGeometry& layer : geometry.layers) {
    windows.insert(layer_window(layer));
  }
  return std::make_shared<CudaCellCache>(
      geometry, cfg, *rows, std::vector<int>(windows.begin(), windows.end()));
}

std::shared_ptr<cache::Cache> make_cuda_batched_sequence_kv_cache(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg) {
  return make_cuda_batched_sequence_kv_cache_for_program(
      geometry, cfg, cfg.capacity);
}

std::shared_ptr<cache::Cache> make_cuda_batched_sequence_kv_cache_for_program(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg,
    int declared_capacity) {
  const auto rows = storage_rows(geometry, cfg);
  if (!rows) {
    return nullptr;
  }
  if (!cache::valid(geometry, cfg) || cfg.initial_capacity <= 0 ||
      cfg.initial_capacity > cfg.capacity) {
    ET_LOG(Error, "offgraph_kv: invalid cache geometry or config");
    return nullptr;
  }
  // The step width is for the whole batch, not for one sequence; even a
  // single sequence can run a wider compiled method with padding.
  if (!cfg.max_seqs || !cfg.max_write || *cfg.max_write > declared_capacity ||
      cfg.capacity > declared_capacity ||
      (geometry.dflash_block_size &&
       (*geometry.dflash_block_size <= 0 ||
        *geometry.dflash_block_size > *cfg.max_write ||
        *geometry.dflash_block_size > cfg.capacity))) {
    ET_LOG(Error, "offgraph_kv: invalid batched-sequence layout");
    return nullptr;
  }
  return std::make_shared<CudaBatchedSequenceCache>(
      geometry, cfg, *rows, declared_capacity);
}

runtime::Error attach_offgraph_kv_cache(
    CudaDelegateHandle& handle,
    const char* cache_key,
    const std::optional<OffGraphKVStepWidth>& step_width) {
  handle.kv_cache_shared = cache::CacheRegistry::global().get(cache_key);
  ET_CHECK_OR_RETURN_ERROR(
      handle.kv_cache_shared != nullptr,
      InvalidArgument,
      "init: cache_key '%s' is not installed in the CacheRegistry",
      cache_key);
  handle.kv_cache = handle.kv_cache_shared->as<CudaKVCache>();
  ET_CHECK_OR_RETURN_ERROR(
      handle.kv_cache != nullptr,
      InvalidArgument,
      "init: cache under key '%s' is not a CUDA cache",
      cache_key);
  auto serves = handle.kv_cache->note_handle(&handle);
  ET_CHECK_OK_OR_RETURN_ERROR(serves.error());
  if (!serves.get()) {
    // An embedding or vision pass: it carries no KV storage, so it has no use
    // for the cache and must not be asked to step it.
    handle.kv_cache = nullptr;
    handle.kv_cache_shared.reset();
    return runtime::Error::Ok;
  }
  ET_CHECK_OR_RETURN_ERROR(
      step_width.has_value(),
      InvalidArgument,
      "off-graph KV cache needs an %s compile spec",
      kOffGraphKVStepWidthSpec);
  handle.kv_step_width = *step_width;
  return runtime::Error::Ok;
}

namespace {

// Device memory held from the shared allocator pool, in chunks, so it can use
// whatever that pool keeps idle as well as memory the driver still has.
class SharedPoolHold {
 public:
  SharedPoolHold(int64_t bytes, int device) : device_(device) {
    constexpr int64_t kChunk = int64_t{64} << 20;
    // Nothing after the first allocation may throw.
    chunks_.reserve(static_cast<size_t>((bytes + kChunk - 1) / kChunk));
    for (int64_t left = bytes; left > 0; left -= kChunk) {
      void* chunk = allocate(static_cast<size_t>(std::min(left, kChunk)));
      if (chunk == nullptr) {
        release();
        ET_LOG(
            Info,
            "offgraph_kv: cannot hold %lld bytes for a paired admission; "
            "a narrower width or a refusal handles it",
            static_cast<long long>(bytes));
        return;
      }
      chunks_.push_back(chunk);
    }
    held_ = cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess;
    if (!held_) {
      release();
    }
  }
  SharedPoolHold(const SharedPoolHold&) = delete;
  SharedPoolHold& operator=(const SharedPoolHold&) = delete;
  ~SharedPoolHold() {
    release();
  }

  bool held() const {
    return held_;
  }

  // Frees the chunks and waits, so allocations on other streams can reuse
  // them.
  void release() {
    for (void* chunk : chunks_) {
      ::executorch::extension::cuda::CudaAllocator::deallocate_async(
          chunk, index(), cudaStreamPerThread);
    }
    if (!chunks_.empty()) {
      (void)cudaStreamSynchronize(cudaStreamPerThread);
    }
    chunks_.clear();
    held_ = false;
  }

 private:
  // Not from the allocator's second pool: a hold that does not fit must fail
  // before it takes the memory that the CPU needs.
  void* allocate(size_t bytes) const {
    using ::executorch::extension::cuda::CudaAllocator;
#if !defined(EXECUTORCH_USE_HIP)
    if (cudaMemPool_t pool = CudaAllocator::pool_for_device(index())) {
      void* chunk = nullptr;
      cudaError_t error =
          cudaMallocFromPoolAsync(&chunk, bytes, pool, cudaStreamPerThread);
      if (error == cudaErrorMemoryAllocation &&
          CudaAllocator::has_memory_after_device_wait(index())) {
        (void)cudaGetLastError();
        if (CudaAllocator::synchronize_device(index()) == cudaSuccess) {
          error =
              cudaMallocFromPoolAsync(&chunk, bytes, pool, cudaStreamPerThread);
        }
      }
      if (error != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
      }
      return chunk;
    }
#endif
    auto chunk =
        CudaAllocator::allocate_async(bytes, index(), cudaStreamPerThread);
    return chunk.ok() ? chunk.get() : nullptr;
  }

  ::executorch::runtime::etensor::DeviceIndex index() const {
    return static_cast<::executorch::runtime::etensor::DeviceIndex>(device_);
  }

  int device_;
  std::vector<void*> chunks_;
  bool held_{false};
};

} // namespace

std::optional<int32_t> admit_first_of_pair(
    const OffGraphKVMetrics& first,
    const OffGraphKVMetrics& second,
    const std::function<void(int)>& set_growth_limit,
    const std::function<std::optional<int32_t>()>& admit) {
  constexpr int kRequiredWidthOnly = 0;
  if (first.allocated_bytes <= 0 || second.allocated_bytes <= 0 ||
      first.physical_columns <= 0 || second.physical_columns <= 0) {
    set_growth_limit(kRequiredWidthOnly);
    return admit();
  }
  // Admitting one more owner than a cache holds needs it plus scratch.
  const auto required = [](const OffGraphKVMetrics& metrics) {
    return metrics.live_sequences + 2;
  };
  // An admission that fits needs no limit; one past the declared owners
  // fails without growing.
  if (required(first) <= first.physical_columns ||
      required(first) > first.declared_columns) {
    set_growth_limit(std::numeric_limits<int>::max());
    return admit();
  }
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    (void)cudaGetLastError();
    return std::nullopt;
  }
  const int64_t spare = std::min(
      first.declared_columns,
      std::max(required(first), 2 * (first.physical_columns - 1) + 1));
  const int64_t second_column =
      second.allocated_bytes / second.physical_columns;
  int64_t width = spare;
  while (width >= required(first)) {
    // A second cache already this wide, such as one at its declared width,
    // does not grow.
    const int64_t bytes = second.physical_columns >= width
        ? 0
        : second_column * width - first.allocated_bytes;
    std::optional<SharedPoolHold> hold;
    if (bytes > 0) {
      hold.emplace(bytes, device);
      if (!hold->held()) {
        --width;
        continue;
      }
    }
    set_growth_limit(static_cast<int>(width));
    std::optional<int32_t> admitted = admit();
    hold.reset();
    // Without held memory the admission already tried every narrower width.
    if (admitted || bytes <= 0 || width == required(first)) {
      return admitted;
    }
    // A smaller hold leaves the target more room: halve the distance to the
    // required width.
    width = required(first) + (width - required(first)) / 2;
  }
  // Not even the second cache's required width can be held: the pair does
  // not fit.
  return std::nullopt;
}

namespace {

// Publish this backend's off-graph KV cache layouts. A runner asks the factory
// for (backend_id, kind) and gets back a neutral Cache it can install, without
// naming any CUDA type. Lives beside the cache so a build without the LLM
// extension, which drops this file, registers nothing.
const bool cuda_cache_builders_registered = [] {
  const struct {
    const char* kind;
    cache::CacheBuilder builder;
  } builders[] = {
      {cache::kind::kSingle, make_cuda_sequence_kv_cache},
      {cache::kind::kBatchedCell, make_cuda_cell_kv_cache},
      {cache::kind::kBatchedSequence, make_cuda_batched_sequence_kv_cache},
      // The cell layout is the batch layout this backend serves.
      {cache::kind::kBatched, make_cuda_cell_kv_cache},
  };
  for (const auto& entry : builders) {
    const auto error = cache::CacheFactory::global().register_builder(
        kCudaBackendId, entry.kind, entry.builder);
    if (error != runtime::Error::Ok) {
      ET_LOG(
          Error,
          "Failed to register cache builder for %s:%s",
          kCudaBackendId,
          entry.kind);
    }
  }
  return true;
}();

} // namespace

} // namespace executorch::backends::cuda
