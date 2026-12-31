// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// This file implements the experimental KV cache API.
// @lint-ignore-every CLANGTIDY facebook-hte-Deprecated
// @lint-ignore-every CLANGTIDY clang-diagnostic-deprecated-declarations

#include <executorch/backends/native/runtime/engine/ggml/GgmlCache.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlTypes.h>
#include <executorch/backends/native/runtime/graph/ScalarType.h>
#include <executorch/extension/llm/cache/cache_registry.h>
#include <executorch/runtime/platform/assert.h>
#include <executorch/runtime/platform/log.h>

namespace ptn {

namespace cache = executorch::extension::llm::cache;

namespace {

ggml_type kv_type(int kv_dtype) {
  switch (static_cast<ScalarType>(kv_dtype)) {
    case ScalarType::Float:
      return GGML_TYPE_F32;
    case ScalarType::Half:
      return GGML_TYPE_F16;
    default:
      throw std::invalid_argument(
          "ggml cache: kv_dtype must be Float or Half, got " +
          std::to_string(kv_dtype));
  }
}

// Each layer's storage: kv_dtype unless the config asks for a format. A Q4_1
// layer stores its blocks with kv_quant_impl = auto and its rounded rows in
// kv_dtype with emulated. A layer whose format the engine cannot provide
// refuses the whole cache rather than silently storing floats.
std::vector<GgmlKvPool::LayerType> layer_types(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg) {
  const ggml_type floating = kv_type(cfg.kv_dtype);
  const bool emulated = cfg.kv_quant_impl == cache::KVQuantImpl::Emulated;
  std::vector<GgmlKvPool::LayerType> out;
  out.reserve(geometry.layers.size());
  for (size_t i = 0; i < geometry.layers.size(); ++i) {
    const auto storage = cfg.storage_for(i);
    switch (storage) {
      case cache::KVStorage::FP32:
        out.push_back({.storage = floating});
        break;
      case cache::KVStorage::Q4_1:
        out.push_back(
            emulated ? GgmlKvPool::LayerType{floating, GGML_TYPE_Q4_1}
                     : GgmlKvPool::LayerType{GGML_TYPE_Q4_1});
        break;
      case cache::KVStorage::Q4_GS32_ZPF16:
      default:
        throw std::invalid_argument(
            "ggml cache: layer " + std::to_string(i) +
            " requests unsupported KV storage " +
            cache::kv_storage_traits(storage).value().name);
    }
  }
  const auto packed = std::count_if(out.begin(), out.end(), [](const auto& t) {
    return ggml_is_quantized(t.storage);
  });
  const auto emulated_layers =
      std::count_if(out.begin(), out.end(), [](const auto& t) {
        return t.emulate != GGML_TYPE_COUNT;
      });
  if (packed + emulated_layers > 0) {
    ET_LOG(
        Info,
        "ggml cache: %zd of %zu layers store packed quantized K/V, %zd store "
        "emulated quantized K/V in kv_dtype (no memory saving)",
        static_cast<ssize_t>(packed),
        out.size(),
        static_cast<ssize_t>(emulated_layers));
  }
  return out;
}

const cache::CacheGeometry& checked(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg) {
  if (!cache::valid(geometry, cfg)) {
    throw std::invalid_argument("ggml cache: invalid geometry or config");
  }
  return geometry;
}

const cache::CacheGeometry& checked_sequence(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg) {
  if (checked(geometry, cfg).dflash_block_size) {
    throw std::invalid_argument(
        "ggml cache: DFlash geometry needs a batched cell cache");
  }
  return geometry;
}

// SequenceCache's ring: window + max_write - 1 slots, max_write defaulting to
// the window. Positions below capacity never reach a slot past it.
std::vector<int> ring_rows(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg) {
  std::vector<int> out;
  out.reserve(geometry.layers.size());
  for (const cache::LayerGeometry& layer : geometry.layers) {
    const int window = layer.policy.window;
    out.push_back(
        layer.policy.kind == cache::LayerPolicy::Kind::Ring
            ? std::min(
                  window + cfg.max_write.value_or(window) - 1, cfg.capacity)
            : 0);
  }
  return out;
}

} // namespace

GgmlKvPool::GgmlKvPool(
    const cache::CacheGeometry& geometry,
    std::vector<LayerType> types,
    int initial_rows,
    int capacity,
    std::vector<int> ring_rows)
    : geometry_(geometry),
      ring_rows_(std::move(ring_rows)),
      types_(std::move(types)),
      initial_rows_(std::clamp(initial_rows, 1, capacity)),
      capacity_(capacity) {
  if (types_.size() != geometry_.layers.size()) {
    throw std::invalid_argument("ggml cache: one storage type per layer");
  }
}

GgmlSequenceCache::GgmlSequenceCache(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg)
    : SequenceCache(checked_sequence(geometry, cfg), cfg),
      pool_(
          geometry,
          layer_types(geometry, cfg),
          cfg.initial_capacity,
          cfg.capacity,
          ring_rows(geometry, cfg)) {}

void GgmlKvPool::check_packed_conversions(
    bool gpu,
    bool flash_attention,
    bool f32_attention_kv) const {
  if (!ggml_detail::converts_packed_kv(
          gpu,
          flash_attention,
          f32_attention_kv,
          std::numeric_limits<int64_t>::max())) {
    return;
  }
  for (size_t i = 0; i < types_.size(); ++i) {
    if (!ggml_is_quantized(types_[i].storage)) {
      continue;
    }
    const cache::LayerGeometry& layer = geometry_.layers[i];
    const int64_t rows = ring_rows_[i] > 0 ? ring_rows_[i] : capacity_;
    const int64_t elements =
        rows * layer.n_kv_heads * static_cast<int64_t>(layer.head_dim);
    if (elements > ggml_detail::kMaxQuantizedConversionElements) {
      throw std::invalid_argument(
          "ggml cache: layer " + std::to_string(i) + " holds " +
          std::to_string(elements) + " packed " +
          ggml_type_name(types_[i].storage) +
          " K/V elements (rows x KV heads x head dim), which attention would "
          "convert to floats in one op, more than ggml's conversion indexes (" +
          std::to_string(ggml_detail::kMaxQuantizedConversionElements) +
          "); lower the capacity");
    }
  }
}

bool GgmlKvPool::stores_f32() const {
  return std::all_of(types_.begin(), types_.end(), [](const LayerType& layer) {
    return layer.storage == GGML_TYPE_F32;
  });
}

namespace {

bool has_batched_device_copy(ggml_backend_t backend) {
  const auto reg =
      ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
  if (reg == nullptr) {
    return false;
  }
  const std::string_view name = ggml_backend_reg_name(reg);
  return name == "CUDA" || name == "ROCm";
}

void copy_device_rows(
    const GgmlKvPool::Storage& from_storage,
    const GgmlKvPool::Storage& to_storage) {
  const size_t views = std::accumulate(
      from_storage.layers.begin(),
      from_storage.layers.end(),
      size_t{0},
      [](size_t count, const auto& layer) {
        return count +
            (layer.ring ? 0 : 4 * static_cast<size_t>(layer.k->ne[2]));
      });
  ggml_context_ptr context(ggml_init({
      .mem_size = ggml_tensor_overhead() * (views + 1),
      .mem_buffer = nullptr,
      .no_alloc = true,
  }));
  if (!context) {
    throw std::runtime_error("ggml cache: failed to create copy views");
  }
  auto view = [&](ggml_tensor* tensor, int64_t rows, int64_t head) {
    ggml_tensor* out = ggml_view_2d(
        context.get(),
        tensor,
        tensor->ne[0],
        rows,
        tensor->nb[1],
        static_cast<size_t>(head) * tensor->nb[2]);
    if (ggml_backend_view_init(out) != GGML_STATUS_SUCCESS) {
      throw std::runtime_error("ggml cache: failed to bind a copy view");
    }
    return out;
  };
  std::vector<const ggml_tensor*> sources;
  std::vector<ggml_tensor*> destinations;
  for (size_t i = 0; i < from_storage.layers.size(); ++i) {
    const auto& old = from_storage.layers[i];
    // reserve() checks the identical layer count before dispatch.
    // @lint-ignore CLANGTIDY facebook-hte-ParameterUncheckedArrayBounds
    const auto& next = to_storage.layers[i];
    for (const auto& [from, to] :
         {std::pair{old.k, next.k}, std::pair{old.v, next.v}}) {
      if (old.ring) {
        sources.push_back(from);
        destinations.push_back(to);
        continue;
      }
      // The flat layer's head stride grows; copy one old-row prefix per head.
      for (int64_t head = 0; head < from->ne[2]; ++head) {
        sources.push_back(view(from, from->ne[1], head));
        destinations.push_back(view(to, from->ne[1], head));
      }
    }
  }
  // CUDA and ROCm complete the batched copies before returning.
  ggml_backend_tensor_copy_n(
      sources.data(), destinations.data(), sources.size());
}

void copy_host_rows(
    const GgmlKvPool::Storage& from_storage,
    const GgmlKvPool::Storage& to_storage) {
  // Each head's rows are contiguous, but a flat layer's head stride grows with
  // its rows. A ring layer keeps its size, so its rows land where they were.
  std::vector<uint8_t> staging;
  for (size_t i = 0; i < from_storage.layers.size(); ++i) {
    const auto& old = from_storage.layers[i];
    // reserve() checks the identical layer count before dispatch.
    // @lint-ignore CLANGTIDY facebook-hte-ParameterUncheckedArrayBounds
    const auto& next = to_storage.layers[i];
    for (const auto& [from, to] :
         {std::pair{old.k, next.k}, std::pair{old.v, next.v}}) {
      staging.resize(ggml_nbytes(from));
      ggml_backend_tensor_get(from, staging.data(), 0, staging.size());
      const size_t head_bytes = static_cast<size_t>(from->ne[1]) * from->nb[1];
      for (int64_t h = 0; h < from->ne[2]; ++h) {
        ggml_backend_tensor_set(
            to, staging.data() + h * from->nb[2], h * to->nb[2], head_bytes);
      }
    }
  }
}

// Bytes `context`'s tensors take in `buffer_type`, as one allocation.
size_t allocation_bytes(
    ggml_context* context,
    ggml_backend_buffer_type_t buffer_type) {
  const size_t alignment = ggml_backend_buft_get_alignment(buffer_type);
  size_t bytes = 0;
  for (ggml_tensor* tensor = ggml_get_first_tensor(context); tensor != nullptr;
       tensor = ggml_get_next_tensor(context, tensor)) {
    bytes += GGML_PAD(
        ggml_backend_buft_get_alloc_size(buffer_type, tensor), alignment);
  }
  return bytes;
}

// A growth that cannot double takes a multiple of this many rows.
constexpr int kGrowthRowStep = 64;

// The free bytes of a GPU behind `backend`; nullopt for other devices or an
// unknown total.
std::optional<size_t> gpu_free_bytes(ggml_backend_t backend) {
  ggml_backend_dev_t device = ggml_backend_get_device(backend);
  if (device == nullptr) {
    return std::nullopt;
  }
  const enum ggml_backend_dev_type type = ggml_backend_dev_type(device);
  if (type != GGML_BACKEND_DEVICE_TYPE_GPU &&
      type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
    return std::nullopt;
  }
  size_t free = 0;
  size_t total = 0;
  ggml_backend_dev_memory(device, &free, &total);
  if (total == 0) {
    return std::nullopt;
  }
  return free;
}

} // namespace

GgmlKvPool::~GgmlKvPool() {
  ET_DCHECK_MSG(bindings_.empty(), "a KV pool must outlive its bindings");
}

GgmlKvPool::Binding::~Binding() {
  if (pool_ != nullptr) {
    std::erase(pool_->bindings_, this);
  }
}

void GgmlKvPool::Binding::observe_pool(GgmlKvPool& pool) {
  ET_DCHECK_MSG(pool_ == nullptr, "a KV binding observes one pool");
  pool.bindings_.push_back(this);
  pool_ = &pool;
}

std::shared_ptr<GgmlKvPool::Storage> GgmlKvPool::describe(int rows) const {
  auto next = std::make_shared<Storage>();
  next->rows = rows;

  ggml_init_params params{
      .mem_size = ggml_tensor_overhead() * (2 * geometry_.layers.size() + 1),
      .mem_buffer = nullptr,
      .no_alloc = true,
  };
  next->context.reset(ggml_init(params));
  if (!next->context) {
    throw std::runtime_error("ggml cache: failed to create tensor context");
  }
  for (size_t i = 0; i < geometry_.layers.size(); ++i) {
    const cache::LayerGeometry& layer = geometry_.layers[i];
    Layer out{
        .window = layer.policy.window,
        .ring = ring_rows_[i] > 0,
        .emulate = types_[i].emulate};
    for (ggml_tensor** t : {&out.k, &out.v}) {
      *t = ggml_new_tensor_3d(
          next->context.get(),
          types_[i].storage,
          layer.head_dim,
          ring_rows_[i] > 0 ? ring_rows_[i] : next->rows,
          layer.n_kv_heads);
      ggml_format_name(*t, "kv_cache.%s.%zu", t == &out.k ? "k" : "v", i);
    }
    next->layers.push_back(out);
  }
  return next;
}

std::optional<int> fit_kv_growth_rows(
    int least,
    int most,
    int step,
    size_t room,
    const std::function<size_t(int)>& bytes) {
  if (bytes(most) <= room) {
    return most;
  }
  // Multiples of `step` from `least` up to below `most`, searched by bisection.
  int low = (least + step - 1) / step;
  int high = (most - 1) / step;
  std::optional<int> fitted;
  while (low <= high) {
    const int middle = low + (high - low) / 2;
    if (bytes(middle * step) <= room) {
      fitted = middle * step;
      low = middle + 1;
    } else {
      high = middle - 1;
    }
  }
  if (!fitted && bytes(least) <= room) {
    fitted = least;
  }
  return fitted;
}

std::vector<GgmlStagedKvTensor> stage_kv_storage_to_host(
    const GgmlKvPool::Storage& from_storage) {
  std::vector<GgmlStagedKvTensor> staged;
  staged.reserve(from_storage.layers.size() * 2);
  for (const auto& old : from_storage.layers) {
    for (ggml_tensor* from : {old.k, old.v}) {
      GgmlStagedKvTensor entry;
      entry.bytes.resize(ggml_nbytes(from));
      entry.ne1 = from->ne[1];
      entry.ne2 = from->ne[2];
      entry.nb1 = from->nb[1];
      entry.nb2 = from->nb[2];
      ggml_backend_tensor_get(from, entry.bytes.data(), 0, entry.bytes.size());
      staged.push_back(std::move(entry));
    }
  }
  return staged;
}

void restore_kv_storage_from_host(
    const std::vector<GgmlStagedKvTensor>& staged,
    const GgmlKvPool::Storage& to_storage) {
  if (staged.size() != to_storage.layers.size() * 2) {
    throw std::runtime_error(
        "ggml cache: layer count mismatch when restoring staged K/V");
  }
  size_t idx = 0;
  for (const auto& next : to_storage.layers) {
    for (ggml_tensor* to : {next.k, next.v}) {
      const GgmlStagedKvTensor& entry = staged.at(idx++);
      const size_t head_bytes = static_cast<size_t>(entry.ne1) * entry.nb1;
      if (to->nb[1] != entry.nb1 || to->ne[1] < entry.ne1 ||
          to->ne[2] != entry.ne2 || to->nb[2] < head_bytes) {
        throw std::runtime_error(
            "ggml cache: incompatible tensor layout when restoring staged K/V");
      }
      for (int64_t h = 0; h < entry.ne2; ++h) {
        ggml_backend_tensor_set(
            to, entry.bytes.data() + h * entry.nb2, h * to->nb[2], head_bytes);
      }
    }
  }
}

std::optional<GgmlKvGrowthDecision> plan_kv_growth(
    int least,
    int most,
    int step,
    size_t free_bytes,
    size_t old_bytes,
    size_t headroom_bytes,
    const std::function<size_t(int)>& bytes) {
  // Fast path: keep old device storage alive and double straight to `most`.
  const size_t direct_room =
      free_bytes > headroom_bytes ? free_bytes - headroom_bytes : 0;
  if (bytes(most) <= direct_room) {
    return GgmlKvGrowthDecision{
        .mode = GgmlKvGrowthMode::Direct, .rows = most};
  }
  // Fallback path: direct doubling would exceed headroom while old storage is
  // resident. Stage old tensors to host RAM, release old storage, and pick the
  // largest valid size in [least, most] that fits once old_bytes are reclaimed.
  const size_t freed_room = free_bytes + old_bytes > headroom_bytes
      ? free_bytes + old_bytes - headroom_bytes
      : 0;
  const std::optional<int> fitted =
      fit_kv_growth_rows(least, most, step, freed_room, bytes);
  if (!fitted) {
    return std::nullopt;
  }
  return GgmlKvGrowthDecision{
      .mode = GgmlKvGrowthMode::HostStaged, .rows = *fitted};
}

std::shared_ptr<GgmlKvPool::Storage> GgmlKvPool::fit_growth(
    ggml_backend_t backend,
    ggml_backend_buffer_type_t buffer_type,
    int rows,
    std::shared_ptr<Storage> next,
    const GgmlKvGrowthLimit& limit) const {
  const std::optional<size_t> free = gpu_free_bytes(backend);
  if (!free) {
    return next;
  }
  const size_t room =
      *free > limit.headroom_bytes ? *free - limit.headroom_bytes : 0;
  const auto bytes = [&](int n) {
    const std::shared_ptr<Storage> storage =
        n == next->rows ? next : describe(n);
    return allocation_bytes(storage->context.get(), buffer_type);
  };
  const std::optional<int> fitted =
      fit_kv_growth_rows(rows, next->rows, kGrowthRowStep, room, bytes);
  if (!fitted) {
    throw ResourceExhausted(
        "ggml cache: growing K/V storage to " + std::to_string(rows) +
        " rows takes " + std::to_string(bytes(rows)) + " of the device's " +
        std::to_string(*free) + " free bytes, leaving less than the " +
        std::to_string(limit.headroom_bytes) + " bytes it must keep");
  }
  if (*fitted == next->rows) {
    return next;
  }
  ET_LOG(
      Info,
      "ggml cache: growing K/V storage to %d rows instead of %d, to keep "
      "%zu bytes free",
      *fitted,
      next->rows,
      limit.headroom_bytes);
  return describe(*fitted);
}

void GgmlKvPool::reserve(
    ggml_backend_t backend,
    int rows,
    const GgmlKvGrowthLimit& limit) {
  ggml_backend_buffer_type_t buffer_type =
      ggml_backend_get_default_buffer_type(backend);
  if (storage_ && buffer_type != buffer_type_) {
    throw std::runtime_error(
        std::string("ggml cache: storage lives in ") +
        ggml_backend_buft_name(buffer_type_) + ", not " +
        ggml_backend_buft_name(buffer_type));
  }
  if (rows > capacity_) {
    throw std::out_of_range(
        "ggml cache: " + std::to_string(rows) +
        " rows exceed the capacity of " + std::to_string(capacity_));
  }
  if (storage_ && rows <= storage_->rows) {
    return;
  }
  int64_t target = storage_ ? storage_->rows : initial_rows_;
  while (target < rows) {
    target *= 2;
  }
  std::shared_ptr<Storage> next =
      describe(static_cast<int>(std::min<int64_t>(target, capacity_)));
  if (storage_) {
    const std::optional<size_t> free = gpu_free_bytes(backend);
    if (free) {
      const size_t old_bytes =
          allocation_bytes(storage_->context.get(), buffer_type);
      const auto bytes = [&](int n) {
        const std::shared_ptr<Storage> storage =
            n == next->rows ? next : describe(n);
        return allocation_bytes(storage->context.get(), buffer_type);
      };
      const std::optional<GgmlKvGrowthDecision> decision = plan_kv_growth(
          rows,
          next->rows,
          kGrowthRowStep,
          *free,
          old_bytes,
          limit.headroom_bytes,
          bytes);
      if (!decision) {
        throw ResourceExhausted(
            "ggml cache: growing K/V storage to " + std::to_string(rows) +
            " rows takes " + std::to_string(bytes(rows)) +
            " bytes (free=" + std::to_string(*free) +
            ", old=" + std::to_string(old_bytes) +
            ", headroom=" + std::to_string(limit.headroom_bytes) + ")");
      }
      if (decision->mode == GgmlKvGrowthMode::HostStaged) {
        // Fallback path: direct doubling would exceed device headroom while
        // the old buffer is still alive. Copy to host RAM, drop bindings and
        // old device storage so its memory is freed, allocate the grown buffer,
        // and restore each head's slice.
        ET_LOG(
            Info,
            "ggml cache: free VRAM (%zu B) insufficient for direct growth to "
            "%d rows (%zu B + %zu B headroom); staging %zu B to host RAM and "
            "reallocating %d rows",
            *free,
            next->rows,
            bytes(next->rows),
            limit.headroom_bytes,
            old_bytes,
            decision->rows);
        std::vector<GgmlStagedKvTensor> staged =
            stage_kv_storage_to_host(*storage_);
        const size_t old_layers = storage_->layers.size();
        for (Binding* binding : bindings_) {
          binding->invalidate_kv_storage();
        }
        storage_.reset();
        next = describe(decision->rows);
        ET_DCHECK_MSG(
            next->layers.size() == old_layers,
            "KV growth cannot change the layer count");
        next->buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(
            next->context.get(), buffer_type));
        if (!next->buffer) {
          throw ResourceExhausted(
              "ggml cache: failed to allocate K/V storage of " +
              std::to_string(next->rows) + " rows after host staging");
        }
        ggml_backend_buffer_clear(next->buffer.get(), 0);
        restore_kv_storage_from_host(staged, *next);
        buffer_type_ = buffer_type;
        storage_ = std::move(next);
        return;
      }
      // Fast path: direct doubling fits on device alongside old storage.
      if (decision->rows != next->rows) {
        next = describe(decision->rows);
      }
    }
    // Devices without a free-memory report (e.g. CPU) always take the direct
    // path without host staging.
  }
  next->buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(
      next->context.get(), buffer_type));
  if (!next->buffer) {
    throw ResourceExhausted(
        "ggml cache: failed to allocate K/V storage of " +
        std::to_string(next->rows) + " rows");
  }
  ggml_backend_buffer_clear(next->buffer.get(), 0);

  if (storage_) {
    // Both allocations use this pool's immutable geometry.
    ET_DCHECK_MSG(
        next->layers.size() == storage_->layers.size(),
        "KV growth cannot change the layer count");
    if (has_batched_device_copy(backend)) {
      copy_device_rows(*storage_, *next);
    } else {
      copy_host_rows(*storage_, *next);
    }
    for (Binding* binding : bindings_) {
      binding->invalidate_kv_storage();
    }
  }

  buffer_type_ = buffer_type;
  storage_ = std::move(next);
}

void* GgmlSequenceCache::face(cache::FaceId id) {
  return cache::
      expose<cache::SequenceControl, cache::SequencePlanner, GgmlSequenceCache>(
          this, id);
}

GgmlCellCache::GgmlCellCache(
    const cache::CacheGeometry& geometry,
    const cache::CacheConfig& cfg)
    : CellCache(checked(geometry, cfg), cfg),
      pool_(
          geometry,
          layer_types(geometry, cfg),
          cfg.initial_capacity,
          cfg.capacity,
          std::vector<int>(geometry.layers.size(), 0)),
      block_queries_(geometry.dflash_block_size.has_value()) {
  if (block_queries_) {
    mask_query_rows_only();
  }
}

void* GgmlCellCache::face(cache::FaceId id) {
  return cache::expose<cache::BatchControl, cache::CellStepper, GgmlCellCache>(
      this, id);
}

namespace {

// CacheFactory::build reports a null cache as an error, so a cache the engine
// cannot serve comes back as one rather than as an exception.
template <typename CacheT>
cache::CacheBuilder builder() {
  return [](const cache::CacheGeometry& geometry,
            const cache::CacheConfig& cfg) -> std::shared_ptr<cache::Cache> {
    try {
      return std::make_shared<CacheT>(geometry, cfg);
    } catch (const std::exception& error) {
      ET_LOG(Error, "%s", error.what());
      return nullptr;
    }
  };
}

} // namespace

// cppcheck-suppress unusedFunction
void register_ggml_cache_builders() {
  // Registering twice is harmless; the first builder stays.
  (void)cache::CacheFactory::global().register_builder(
      kGgmlCacheBackendId, cache::kind::kSingle, builder<GgmlSequenceCache>());
  for (const char* kind : {cache::kind::kBatched, cache::kind::kBatchedCell}) {
    (void)cache::CacheFactory::global().register_builder(
        kGgmlCacheBackendId, kind, builder<GgmlCellCache>());
  }
}

} // namespace ptn
