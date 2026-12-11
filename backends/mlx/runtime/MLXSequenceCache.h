/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "MLXCache.h"
#include "MLXKVCodec.h"

#include <executorch/extension/llm/cache/cache.h>

namespace executorch::backends::mlx {

class MLXSequenceCache;

namespace cache = ::executorch::extension::llm::cache;
namespace sequence {

struct KV {
  Tensor k;
  Tensor v;
};

namespace detail {

class KVAttentionLayer;

inline void require(bool condition, const char* message) {
  if (!condition) {
    throw std::invalid_argument(message);
  }
}

inline bool floating(::mlx::core::Dtype dtype) {
  return dtype == ::mlx::core::float16 || dtype == ::mlx::core::bfloat16 ||
      dtype == ::mlx::core::float32;
}

inline Tensor
cast_if_needed(const Tensor& t, ::mlx::core::Dtype dtype, StreamOrDevice s) {
  return t.dtype() == dtype ? t : ::mlx::core::astype(t, dtype, s);
}

inline int count(const std::optional<KV>& kv) {
  return kv ? kv->k.shape(2) : 0;
}

inline Tensor tokens(const Tensor& t, int start, int length, StreamOrDevice s) {
  return ::mlx::core::slice(
      t, {0, 0, start, 0}, {1, t.shape(1), start + length, t.shape(3)}, s);
}

struct Segments {
  std::optional<KV> head;
  std::optional<KV> tail;
};

// One cache-owned mask, shared across layers but never owned by a policy.
struct CachedMask {
  int T, S, window;
  Tensor mask;
  ::mlx::core::Stream stream;
};

} // namespace detail

// Bound attention behavior and mutable per-sequence state. KV is the raw input
// pair, not a constraint on the layer's persistent representation.
class AttentionLayer {
 public:
  struct QuerySpan {
    int begin;
    int count;
  };
  struct UpdateInfo {
    int end;
    bool overwrite;
  };

  virtual ~AttentionLayer() = default;
  virtual int length() const = 0;
  virtual QuerySpan query_span(int kv_tokens) const = 0;
  virtual std::optional<int> admission(int position, int kv_tokens) const = 0;
  // n is logical persistent growth, not a raw input K/V count.
  virtual bool can_extend(int n) const = 0;
  virtual bool can_rewind(int position) const = 0;
  // Zero must reset even unfinished state; other targets are preflighted.
  virtual void rewind(int position) = 0;
  virtual void clear() = 0;
  virtual std::unique_ptr<AttentionLayer> clone(int keep) const = 0;
  // The K/V format of this new, empty layer (CacheConfig::layer_storage) and
  // whether a quantized one may be kept compressed (kv_quant_impl = auto). A
  // layer that stores no K/V takes FP32 only.
  virtual void set_storage(cache::KVStorage format, bool compress) {
    (void)compress;
    detail::require(
        format == cache::KVStorage::FP32,
        "sequence: layer stores floating K/V only");
  }
  virtual UpdateInfo validate(
      int position,
      int complete_prefix,
      const Tensor& q,
      const KV& incoming,
      float scale) const = 0;
  // Transactional: failure preserves this layer's state; success publishes the
  // validated logical end (or preserves the later suffix for an overwrite).
  virtual Tensor update_and_attend(
      int position,
      const Tensor& q,
      const KV& incoming,
      float scale,
      const UpdateInfo& update,
      StreamOrDevice s,
      std::optional<detail::CachedMask>& mask) = 0;

  // Staging (MLXCacheStaging): update_and_attend(), except that `attention`
  // may attend over the written storage, and that the write is published only
  // by the result's keep(), which does not throw; nothing is published if it
  // throws.
  virtual bool can_stage() const {
    return false;
  }
  struct StagedWrite {
    Tensor output;
    std::function<void()> keep;
  };
  virtual StagedWrite attend_staged(
      int /*position*/,
      const Tensor& /*q*/,
      const KV& /*incoming*/,
      float /*scale*/,
      const UpdateInfo& /*update*/,
      StreamOrDevice /*s*/,
      std::optional<detail::CachedMask>& /*mask*/,
      const StagedAttention& /*attention*/) {
    throw std::logic_error("sequence: layer cannot stage");
  }
};

// Immutable shared factory for attention layers. Invoke the hook on the owner
// passed to it so implementations can safely retain typed factory ownership.
class AttentionLayerFactory {
 public:
  virtual ~AttentionLayerFactory() = default;

 private:
  friend class ::executorch::backends::mlx::MLXSequenceCache;

  static std::unique_ptr<AttentionLayer> create(
      std::shared_ptr<const AttentionLayerFactory> owner,
      const cache::LayerGeometry& geometry,
      const cache::CacheConfig& cfg) {
    detail::require(owner != nullptr, "sequence: null layer factory");
    auto layer = owner->create_layer(owner, geometry, cfg);
    detail::require(layer != nullptr, "sequence: null attention layer");
    detail::require(
        layer->length() == 0, "sequence: initial layer must be empty");
    return layer;
  }

  virtual std::unique_ptr<AttentionLayer> create_layer(
      const std::shared_ptr<const AttentionLayerFactory>& owner,
      const cache::LayerGeometry& geometry,
      const cache::CacheConfig& cfg) const = 0;
};

namespace detail {

// Integer layout and storage only: attention intervals and masks belong to
// policies. Copies share functional arrays during graph construction. Publish
// the new roots before caller-side execution so old owners do not block
// donation.
class Storage {
 public:
  Storage(const cache::LayerGeometry& geometry, const cache::CacheConfig& cfg)
      : capacity_(cfg.capacity),
        ring_(geometry.policy.kind == cache::LayerPolicy::Kind::Ring),
        heads_(geometry.n_kv_heads),
        head_dim_(geometry.head_dim),
        dtype_(::mlx::core::float32) {
    detail::require(
        cache::valid(cfg) && heads_ > 0 && head_dim_ > 0 &&
            ((ring_ && geometry.policy.window > 0) ||
             (geometry.policy.kind == cache::LayerPolicy::Kind::Flat &&
              geometry.policy.window == 0)),
        "storage: invalid geometry/config");
    detail::require(
        cfg.kv_dtype == static_cast<int>(ScalarType::Half) ||
            cfg.kv_dtype == static_cast<int>(ScalarType::BFloat16) ||
            cfg.kv_dtype == static_cast<int>(ScalarType::Float),
        "storage: dtype must be float16, bfloat16 or float32");
    dtype_ = resolve_dtype(static_cast<int8_t>(cfg.kv_dtype));
    max_write_ =
        cfg.max_write.value_or(ring_ ? geometry.policy.window : capacity_);
    const int64_t slots =
        ring_ ? int64_t{geometry.policy.window} + max_write_ - 1 : capacity_;
    detail::require(
        slots > 0 && slots <= std::numeric_limits<int>::max(),
        "storage: physical storage exceeds integer bounds");
    slots_ = static_cast<int>(slots);
    initial_slots_ = ring_ ? slots_ : std::min(cfg.initial_capacity, slots_);
    check_allocation_bounded(
        {1, heads_, slots_, head_dim_}, dtype_, "sequence storage");
  }

  int capacity() const {
    return capacity_;
  }
  int length() const {
    return length_;
  }
  int highwater() const {
    return highwater_;
  }
  int max_write() const {
    return max_write_;
  }
  int slots() const {
    return slots_;
  }
  // Addressable slots in the current view, not the backing allocation size.
  int buffer_slots() const {
    return buffers_ ? buffers_->k.shape(2)
        : planes_   ? planes_->codes.k.shape(2)
                    : 0;
  }
  int heads() const {
    return heads_;
  }
  int head_dim() const {
    return head_dim_;
  }

  // Selects the K/V format of this empty storage: a quantized one rounds every
  // written row through it, and a full-attention layer allowed to (`compress`)
  // keeps the rows compressed, its codes and parameters (compressed()), and
  // decodes them where it reads them.
  void set_format(cache::KVStorage format, bool compress) {
    detail::require(
        !buffers_ && !planes_ && length_ == 0,
        "storage: format set after a write");
    detail::require(
        format == cache::KVStorage::FP32 ||
            cache::fills_storage_groups(format, head_dim_),
        "storage: head_dim does not fill the format's groups");
    format_ = format;
    compressed_ = compress && format != cache::KVStorage::FP32 && !ring_;
  }
  cache::KVStorage format() const {
    return format_;
  }
  bool compressed() const {
    return compressed_;
  }
  // The dtype rows are stored in, or, compressed, decode to.
  ::mlx::core::Dtype dtype() const {
    return dtype_;
  }

  bool retains(int begin, int end) const {
    const int oldest = ring_ ? std::max(0, highwater_ - slots_) : 0;
    return begin >= oldest && begin <= end && end <= length_;
  }

  bool can_rewind(int position, int required_begin) const {
    return position == 0 ||
        (position > 0 && position <= length_ &&
         retains(required_begin, position));
  }

  void rewind(int position, int required_begin) {
    detail::require(
        can_rewind(position, required_begin), "storage: unavailable rewind");
    length_ = position;
    // Only a full logical reset can forget the previous eviction boundary.
    if (position == 0) {
      highwater_ = 0;
    }
  }

  void clear() {
    buffers_.reset();
    planes_.reset();
    length_ = highwater_ = 0;
  }

  Storage clone(int keep, int required_begin, StreamOrDevice s = {}) const {
    detail::require(
        keep == length_ || can_rewind(keep, required_begin),
        "storage: unavailable clone");
    Storage result = *this;
    if (keep == 0) {
      result.clear();
      return result;
    }
    result.length_ = keep;
    // Rings are already bounded. Keep their mapping and eviction boundary;
    // functional updates preserve the shared snapshot when either owner writes.
    if (ring_) {
      return result;
    }
    // Keep existing slack unless the next append needs a smaller buffer.
    // The first checks also bound keep + 1 by slots_.
    if (keep >= buffer_slots() || keep >= slots_ ||
        growth_target(keep, keep + 1) >= buffer_slots()) {
      return result;
    }
    const int target = growth_target(keep, keep);
    // Share the source allocation. The smaller view bounds future copies
    // without materializing an intermediate compact buffer.
    const auto view = [&](const KV& kv) {
      return KV{
          detail::tokens(kv.k, 0, target, s),
          detail::tokens(kv.v, 0, target, s)};
    };
    if (planes_) {
      result.planes_ = Planes{view(planes_->codes), view(planes_->params)};
    } else {
      result.buffers_ = view(*buffers_);
    }
    return result;
  }

  // Cache has already validated tensor ranks, geometry, dtypes and paired
  // lengths. Check storage invariants, then write every supplied K/V token.
  // Updates may overlap retained history but never truncate its later suffix.
  void update(int position, const std::optional<KV>& kv, StreamOrDevice s) {
    const int n = detail::count(kv);
    detail::require(
        position >= 0 && position <= length_ && n >= 0 && n <= max_write_ &&
            n <= slots_ && n <= capacity_ - position,
        "storage: update must be dense and within capacity/max_write");
    detail::require(
        retains(position, position), "storage: update start has been evicted");
    if (!kv) {
      return;
    }
    detail::require(n > 0, "storage: use nullopt for empty K/V");
    const int end = position + n;
    grow(ring_ ? slots_ : end, s);
    const int offset = ring_ ? position % slots_ : position;
    if (compressed_) {
      const CompressedKV k = compress_kv_storage(kv->k, format_, s);
      const CompressedKV v = compress_kv_storage(kv->v, format_, s);
      write(planes_->codes.k, k.codes, offset, s);
      write(planes_->params.k, k.params, offset, s);
      write(planes_->codes.v, v.codes, offset, s);
      write(planes_->params.v, v.params, offset, s);
    } else {
      write(buffers_->k, emulate_kv_storage(kv->k, format_, s), offset, s);
      write(buffers_->v, emulate_kv_storage(kv->v, format_, s), offset, s);
    }
    length_ = std::max(length_, end);
    highwater_ = std::max(highwater_, length_);
  }

  // The physical K/V buffers, [1, heads, buffer_slots, head_dim], of storage
  // that is not compressed.
  const KV& buffers() const {
    detail::require(buffers_.has_value(), "storage: no buffers yet");
    return *buffers_;
  }

  // Compressed storage's physical planes, [1, heads, buffer_slots, ...]: the
  // codes, [..., head_dim / 2] uint8, and the parameters, [..., head_dim / 16]
  // float16, of K and V (compress_kv_storage's layout).
  struct Planes {
    KV codes, params;
  };
  const Planes& planes() const {
    detail::require(planes_.has_value(), "storage: no planes yet");
    return *planes_;
  }

  // Slice views in logical order, without joining a wrapped interval.
  detail::Segments read_segments(int begin, int end, StreamOrDevice s) const {
    detail::require(
        retains(begin, end), "storage: requested interval is unavailable");
    if (begin == end) {
      return {};
    }
    const int offset = ring_ ? begin % slots_ : begin;
    const int n = end - begin;
    const int first = std::min(n, slots_ - offset);
    // Compressed storage is flat, so it never wraps.
    if (planes_) {
      const auto decoded = [&](const Tensor& codes, const Tensor& params) {
        return decompress_kv_storage(
            detail::tokens(codes, offset, n, s),
            detail::tokens(params, offset, n, s),
            format_,
            dtype_,
            s);
      };
      return {
          KV{decoded(planes_->codes.k, planes_->params.k),
             decoded(planes_->codes.v, planes_->params.v)},
          std::nullopt};
    }
    detail::Segments segments{
        KV{detail::tokens(buffers_->k, offset, first, s),
           detail::tokens(buffers_->v, offset, first, s)},
        std::nullopt};
    if (first < n) {
      segments.tail =
          KV{detail::tokens(buffers_->k, 0, n - first, s),
             detail::tokens(buffers_->v, 0, n - first, s)};
    }
    return segments;
  }

  // Reads [begin, end) in logical token order, joining wrapped slices only
  // when necessary. Views and joins remain lazy.
  std::optional<KV> read(int begin, int end, StreamOrDevice s) const {
    auto segments = read_segments(begin, end, s);
    if (!segments.tail) {
      return segments.head;
    }
    return KV{
        ::mlx::core::concatenate({segments.head->k, segments.tail->k}, 2, s),
        ::mlx::core::concatenate({segments.head->v, segments.tail->v}, 2, s)};
  }

 private:
  int growth_target(int current, int needed) const {
    detail::require(
        needed >= 0 && needed <= slots_, "storage: allocation exceeds storage");
    int target = std::max(current, std::max(initial_slots_, 1));
    while (target < needed) {
      // Saturate before adding so doubling cannot overflow.
      target += std::min(target, slots_ - target);
    }
    return target;
  }

  void grow(int needed, StreamOrDevice s) {
    const int current = buffer_slots();
    const int target = growth_target(current, needed);
    if (needed <= current) {
      return;
    }
    // Separate bases permit independent donation on the initial write.
    const auto grown =
        [&](std::optional<KV> kv, int width, ::mlx::core::Dtype dtype) {
          const ::mlx::core::Shape shape{1, heads_, target - current, width};
          if (!kv) {
            return KV{
                ::mlx::core::zeros(shape, dtype, s),
                ::mlx::core::zeros(shape, dtype, s)};
          }
          const Tensor pad = ::mlx::core::zeros(shape, dtype, s);
          return KV{
              ::mlx::core::concatenate({kv->k, pad}, 2, s),
              ::mlx::core::concatenate({kv->v, pad}, 2, s)};
        };
    if (compressed_) {
      const auto at = [&](KV Planes::*plane) {
        return planes_ ? std::optional<KV>((*planes_).*plane) : std::nullopt;
      };
      planes_ = Planes{
          grown(at(&Planes::codes), head_dim_ / 2, ::mlx::core::uint8),
          grown(at(&Planes::params), head_dim_ / 16, ::mlx::core::float16)};
    } else {
      buffers_ = grown(buffers_, head_dim_, dtype_);
    }
  }

  // Writes all input tokens starting at physical slot offset, converting to
  // the storage object's dtype. Any tokens past the end wrap to slot 0.
  // Replaces buffer with the lazy update result; does not execute or
  // synchronize.
  void write(Tensor& buffer, const Tensor& input, int offset, StreamOrDevice s)
      const {
    using namespace ::mlx::core;
    const int n = input.shape(2);
    const int width = buffer.shape(3);
    const int first = std::min(n, slots_ - offset);
    const Tensor stored = detail::cast_if_needed(input, buffer.dtype(), s);
    buffer = slice_update(
        buffer,
        detail::tokens(stored, 0, first, s),
        {0, 0, offset, 0},
        {1, heads_, offset + first, width},
        s);
    const int rest = n - first;
    if (rest > 0) {
      buffer = slice_update(
          buffer,
          detail::tokens(stored, first, rest, s),
          {0, 0, 0, 0},
          {1, heads_, rest, width},
          s);
    }
  }

  int capacity_, max_write_, slots_;
  bool ring_;
  int initial_slots_, heads_, head_dim_;
  ::mlx::core::Dtype dtype_;
  cache::KVStorage format_ = cache::KVStorage::FP32;
  bool compressed_ = false;
  std::optional<KV> buffers_;
  std::optional<Planes> planes_;
  int length_ = 0, highwater_ = 0;
};

// K/V attention behavior and factory for KVAttentionLayer. Counts describe raw
// Q/K/V before staging; policies own splitting, retention and direct attention.
class KVAttentionPolicy : public AttentionLayerFactory {
 private:
  friend class detail::KVAttentionLayer;

  const bool is_causal;
  // Historical update permission is independent of attention causality.
  const bool allows_history_updates;
  virtual int query_tokens(int kv_tokens) const {
    return kv_tokens;
  }
  virtual int persistent_tokens(int kv_tokens) const {
    return kv_tokens;
  }
  virtual int required_history_begin(int position) const = 0;
  virtual int64_t required_slots(int capacity, int max_write) const = 0;

  // Check that the configured storage can satisfy this policy's retention.
  virtual void validate(const Storage& storage) const {
    detail::require(
        storage.slots() >=
            required_slots(storage.capacity(), storage.max_write()),
        "sequence: storage cannot cover policy history/write span");
  }

  // Read-only count/storage checks shared by append admission and updates.
  // A successful result is persistent growth, excluding temporary block tokens.
  virtual std::optional<int>
  admission(const Storage& storage, int position, int kv_tokens) const {
    if (kv_tokens <= 0 || position < 0 || position > storage.length()) {
      return std::nullopt;
    }
    const int queries = query_tokens(kv_tokens);
    const int persistent = persistent_tokens(kv_tokens);
    if (queries <= 0 || queries > kv_tokens ||
        (is_causal && queries != kv_tokens) || persistent < 0 ||
        persistent > kv_tokens || persistent > storage.max_write() ||
        persistent > storage.slots() ||
        int64_t{position} + persistent > storage.capacity() ||
        int64_t{position} + kv_tokens > std::numeric_limits<int>::max() ||
        !storage.retains(required_history_begin(position), position)) {
      return std::nullopt;
    }
    return persistent;
  }

  // Validate without mutation and return the persistent token count.
  // complete_prefix is the cache's last fully constructed multi-layer prefix.
  virtual int validate(
      const Storage& storage,
      int position,
      int complete_prefix,
      const Tensor& q,
      const KV& incoming,
      float scale) const {
    using detail::require;
    if (allows_history_updates) {
      require(
          position >= 0 && position <= storage.length(),
          "sequence: aligned update must not leave a hole");
    } else {
      require(
          position >= 0 && position == complete_prefix,
          "sequence: update must start at complete prefix");
    }
    require(
        q.ndim() == 4 && q.shape(0) == 1 && q.shape(1) > 0 &&
            q.shape(1) % storage.heads() == 0 && q.shape(2) > 0 &&
            q.shape(3) == storage.head_dim() && detail::floating(q.dtype()) &&
            std::isfinite(scale),
        "sequence: invalid query geometry, dtype or scale");
    for (const Tensor* t : {&incoming.k, &incoming.v}) {
      require(
          t->ndim() == 4 && t->shape(0) == 1 &&
              t->shape(1) == storage.heads() &&
              t->shape(3) == storage.head_dim() && t->shape(2) > 0 &&
              t->dtype() == q.dtype(),
          "sequence: invalid K/V geometry or dtype");
    }
    const int n = incoming.k.shape(2);
    require(
        incoming.v.shape(2) == n && q.shape(2) == query_tokens(n),
        "sequence: K/V or policy query counts differ");
    const auto persistent = admission(storage, position, n);
    require(
        persistent.has_value(),
        "sequence: invalid policy counts, capacity/write limits, positions "
        "or retained prefix");
    return *persistent;
  }

  // The write, then attend_stored(); a policy that does more overrides it.
  virtual Tensor update_and_attend(
      Storage& storage,
      int position,
      const Tensor& q,
      const KV& incoming,
      float scale,
      StreamOrDevice s,
      std::optional<detail::CachedMask>& mask) const {
    storage.update(position, incoming, s);
    return attend_stored(
        storage, position, incoming.k.shape(2), q, scale, s, mask);
  }

  // Staging: whether this policy's layers stage writes (MLXCacheStaging), the
  // window their staged view reports (0: full attention), and their attention
  // over `storage` after a write of `n` tokens at `position`.
  virtual bool stages() const {
    return false;
  }
  virtual int staged_window() const {
    return 0;
  }
  virtual Tensor attend_stored(
      const Storage& /*storage*/,
      int /*position*/,
      int /*n*/,
      const Tensor& /*q*/,
      float /*scale*/,
      StreamOrDevice /*s*/,
      std::optional<detail::CachedMask>& /*mask*/) const {
    throw std::logic_error("sequence: policy cannot attend staged storage");
  }

 protected:
  explicit KVAttentionPolicy(bool causal, bool history_updates = false)
      : is_causal(causal), allows_history_updates(history_updates) {}

 private:
  std::unique_ptr<AttentionLayer> create_layer(
      const std::shared_ptr<const AttentionLayerFactory>& owner,
      const cache::LayerGeometry& geometry,
      const cache::CacheConfig& cfg) const final;
};

class Full final : public KVAttentionPolicy {
 public:
  Full() : KVAttentionPolicy(true, true) {}

 private:
  int required_history_begin(int /*position*/) const override {
    return 0;
  }
  int64_t required_slots(int capacity, int /*max_write*/) const override {
    return capacity;
  }
  bool stages() const override {
    return true;
  }
  Tensor attend_stored(
      const Storage& storage,
      int position,
      int n,
      const Tensor& q,
      float scale,
      StreamOrDevice s,
      std::optional<detail::CachedMask>& /*mask*/) const override {
    const int end = position + n;
    const KV kv = *storage.read(0, end, s);
    return ::mlx::core::fast::scaled_dot_product_attention(
        q,
        detail::cast_if_needed(kv.k, q.dtype(), s),
        detail::cast_if_needed(kv.v, q.dtype(), s),
        scale,
        -1,
        "causal",
        std::nullopt,
        std::nullopt,
        false,
        s);
  }
};

class SWA final : public KVAttentionPolicy {
 public:
  explicit SWA(int window) : KVAttentionPolicy(true, true), window_(window) {
    detail::require(window > 0, "SWA: window must be positive");
  }

 private:
  int required_history_begin(int position) const override {
    return std::max(0, position - window_ + 1);
  }
  int64_t required_slots(int capacity, int max_write) const override {
    return std::min<int64_t>(capacity, int64_t{window_} + max_write - 1);
  }
  bool stages() const override {
    return true;
  }
  int staged_window() const override {
    return window_;
  }
  Tensor attend_stored(
      const Storage& storage,
      int position,
      int n,
      const Tensor& q,
      float scale,
      StreamOrDevice s,
      std::optional<detail::CachedMask>& cached_mask) const override {
    using namespace ::mlx::core;
    const int begin = required_history_begin(position);
    const int end = position + n;
    const KV kv = *storage.read(begin, end, s);
    const int T = q.shape(2), S = kv.k.shape(2);
    const bool windowed = T > 1 && window_ < S;
    std::optional<Tensor> mask;
    if (windowed) {
      const Stream stream = to_stream(s);
      if (!cached_mask || cached_mask->T != T || cached_mask->S != S ||
          cached_mask->window != window_ || !(cached_mask->stream == stream)) {
        check_allocation_bounded({T, S}, int32, "SWA mask");
        // Lower-right causal alignment, additionally bounded on the left.
        Tensor diff = subtract(
            reshape(arange(S, int32, stream), {1, S}, stream),
            reshape(arange(T, int32, stream), {T, 1}, stream),
            stream);
        Tensor built = reshape(
            logical_and(
                less_equal(diff, array(S - T), stream),
                greater_equal(diff, array(S - T - window_ + 1), stream),
                stream),
            {1, 1, T, S},
            stream);
        cached_mask =
            detail::CachedMask{T, S, window_, std::move(built), stream};
      }
      mask = cached_mask->mask;
    }
    return fast::scaled_dot_product_attention(
        q,
        detail::cast_if_needed(kv.k, q.dtype(), s),
        detail::cast_if_needed(kv.v, q.dtype(), s),
        scale,
        -1,
        T == 1 || windowed ? "" : "causal",
        mask,
        std::nullopt,
        false,
        s);
  }

  const int window_;
};

// Incoming K/V are [new context, block]. Positive blocks require exactly
// dflash_block_size queries; zero persists all K/V with one dummy query.
// Block size comes from shared cache geometry; retention is layer-specific.
class DFlash final : public KVAttentionPolicy {
 public:
  explicit DFlash(
      const cache::CacheGeometry& geometry,
      std::optional<int> window = std::nullopt)
      : KVAttentionPolicy(false),
        block_size_(geometry.dflash_block_size.value_or(-1)),
        window_(window) {
    detail::require(
        block_size_ >= 0,
        "DFlash: geometry must specify a nonnegative block size");
    detail::require(
        !window_ || *window_ > 0, "DFlash: window must be positive");
  }

 private:
  int query_tokens(int /*kv_tokens*/) const override {
    return block_size_ > 0 ? block_size_ : 1;
  }
  int persistent_tokens(int kv_tokens) const override {
    return kv_tokens - block_size_;
  }
  int required_history_begin(int position) const override {
    return window_ ? std::max(0, position - *window_) : 0;
  }
  int64_t required_slots(int capacity, int /*max_write*/) const override {
    return window_ ? std::min(capacity, *window_) : capacity;
  }
  Tensor update_and_attend(
      Storage& storage,
      int position,
      const Tensor& q,
      const KV& incoming,
      float scale,
      StreamOrDevice s,
      std::optional<detail::CachedMask>& /*mask*/) const override {
    const int context = persistent_tokens(incoming.k.shape(2));
    std::optional<KV> prefix;
    if (context > 0) {
      prefix = block_size_ == 0 ? incoming
                                : KV{detail::tokens(incoming.k, 0, context, s),
                                     detail::tokens(incoming.v, 0, context, s)};
    }
    storage.update(position, prefix, s);
    const std::optional<KV> block = block_size_ > 0
        ? std::optional<KV>(
              KV{detail::tokens(incoming.k, context, block_size_, s),
                 detail::tokens(incoming.v, context, block_size_, s)})
        : std::nullopt;
    const int end = position + context;
    const auto segments =
        storage.read_segments(required_history_begin(end), end, s);
    const KV kv = [&]() -> KV {
      if (!segments.tail && !(segments.head && block)) {
        const auto& part = segments.head ? segments.head : block;
        detail::require(part.has_value(), "DFlash: empty attention interval");
        return KV{
            detail::cast_if_needed(part->k, q.dtype(), s),
            detail::cast_if_needed(part->v, q.dtype(), s)};
      }
      std::vector<Tensor> keys, values;
      keys.reserve(3);
      values.reserve(3);
      // Cast every history segment and the block before the single join.
      for (const auto* part : {&segments.head, &segments.tail, &block}) {
        if (*part) {
          keys.push_back(detail::cast_if_needed((*part)->k, q.dtype(), s));
          values.push_back(detail::cast_if_needed((*part)->v, q.dtype(), s));
        }
      }
      return KV{
          ::mlx::core::concatenate(keys, 2, s),
          ::mlx::core::concatenate(values, 2, s)};
    }();
    return ::mlx::core::fast::scaled_dot_product_attention(
        q,
        kv.k,
        kv.v,
        scale,
        window_.value_or(-1),
        "",
        std::nullopt,
        std::nullopt,
        false,
        s);
  }

  const int block_size_;
  const std::optional<int> window_;
};

class KVAttentionLayer final : public AttentionLayer {
 public:
  KVAttentionLayer(
      std::shared_ptr<const KVAttentionPolicy> policy,
      const cache::LayerGeometry& geometry,
      const cache::CacheConfig& cfg)
      : policy_(std::move(policy)), storage_(geometry, cfg) {
    require(policy_ != nullptr, "sequence: null KV policy");
    policy_->validate(storage_);
  }

 private:
  int length() const override {
    return storage_.length();
  }
  QuerySpan query_span(int kv_tokens) const override {
    require(kv_tokens > 0, "sequence: query span needs positive K/V count");
    const int count = policy_->query_tokens(kv_tokens);
    require(
        count > 0 && count <= kv_tokens &&
            (!policy_->is_causal || count == kv_tokens),
        "sequence: invalid policy query span");
    return {kv_tokens - count, count};
  }
  std::optional<int> admission(int position, int kv_tokens) const override {
    return policy_->admission(storage_, position, kv_tokens);
  }
  bool can_extend(int n) const override {
    return n >= 0 && n <= storage_.capacity() - length() &&
        storage_.retains(policy_->required_history_begin(length()), length());
  }
  bool can_rewind(int position) const override {
    if (position < 0 || position > length()) {
      return false;
    }
    return storage_.can_rewind(
        position,
        position == 0 ? 0 : policy_->required_history_begin(position));
  }
  void rewind(int position) override {
    storage_.rewind(
        position,
        position == 0 ? 0 : policy_->required_history_begin(position));
  }
  void clear() override {
    storage_.clear();
  }
  void set_storage(cache::KVStorage format, bool compress) override {
    storage_.set_format(format, compress);
  }
  std::unique_ptr<AttentionLayer> clone(int keep) const override {
    auto result = std::make_unique<KVAttentionLayer>(*this);
    result->storage_ = storage_.clone(
        keep, keep == 0 ? 0 : policy_->required_history_begin(keep));
    return result;
  }
  UpdateInfo validate(
      int position,
      int complete_prefix,
      const Tensor& q,
      const KV& incoming,
      float scale) const override {
    const int persistent = policy_->validate(
        storage_, position, complete_prefix, q, incoming, scale);
    require(
        position >= 0 && persistent >= 0 &&
            int64_t{position} + persistent <= storage_.capacity(),
        "sequence: invalid KV update end");
    const int end = position + persistent;
    return {end, policy_->allows_history_updates && end <= length()};
  }
  Tensor update_and_attend(
      int position,
      const Tensor& q,
      const KV& incoming,
      float scale,
      const UpdateInfo& update,
      StreamOrDevice s,
      std::optional<CachedMask>& mask) override {
    Storage staged = storage_;
    Tensor output = policy_->update_and_attend(
        staged, position, q, incoming, scale, s, mask);
    require(
        staged.length() == std::max(length(), update.end),
        "sequence: policy changed persistent growth");
    static_assert(std::is_nothrow_move_assignable_v<Storage>);
    storage_ = std::move(staged);
    return output;
  }

  bool can_stage() const override {
    return policy_->stages();
  }
  StagedWrite attend_staged(
      int position,
      const Tensor& q,
      const KV& incoming,
      float scale,
      const UpdateInfo& update,
      StreamOrDevice s,
      std::optional<CachedMask>& mask,
      const StagedAttention& attention) override {
    Storage staged = storage_;
    staged.update(position, incoming, s);
    require(
        staged.length() == std::max(length(), update.end),
        "sequence: policy changed persistent growth");
    const int window = policy_->staged_window();
    const StagedView view = [&] {
      if (staged.compressed()) {
        const Storage::Planes& p = staged.planes();
        return StagedView{
            p.codes.k,
            p.codes.v,
            position,
            window,
            static_cast<int8_t>(staged.format()),
            p.params.k,
            p.params.v,
            staged.dtype()};
      }
      const KV& kv = staged.buffers();
      return StagedView{kv.k, kv.v, position, window};
    }();
    std::optional<Tensor> output = attention(view, q);
    if (!output && staged.compressed()) {
      // No chain reads the codes: one over floats may attend the rows they
      // decode to, a full layer's [0, end). MLX is lazy, so the decode costs
      // nothing when no chain takes it.
      const KV kv = *staged.read(0, position + incoming.k.shape(2), s);
      output = attention(StagedView{kv.k, kv.v, position, window}, q);
    }
    if (!output) {
      output = policy_->attend_stored(
          staged, position, incoming.k.shape(2), q, scale, s, mask);
    }
    static_assert(std::is_nothrow_move_assignable_v<Storage>);
    return {*output, [this, staged = std::move(staged)]() mutable noexcept {
              storage_ = std::move(staged);
            }};
  }

  std::shared_ptr<const KVAttentionPolicy> policy_;
  Storage storage_;
};

struct LayerEntry {
  std::unique_ptr<AttentionLayer> attention;
  bool visited = false;
};

inline std::unique_ptr<AttentionLayer> KVAttentionPolicy::create_layer(
    const std::shared_ptr<const AttentionLayerFactory>& owner,
    const cache::LayerGeometry& geometry,
    const cache::CacheConfig& cfg) const {
  return std::make_unique<detail::KVAttentionLayer>(
      std::shared_ptr<const KVAttentionPolicy>(owner, this), geometry, cfg);
}

} // namespace detail
} // namespace sequence

// Single-sequence implementation used by MLXBatchedCache.
// Capacity limits persistent logical length per sequence, not temporary blocks.
// Example (one layer, flat storage, four-token draft block):
//   geometry.dflash_block_size = 4;
//   MLXSequenceCache c(geometry, cfg);
//   Tensor out = c.attend(0, positions, q, k, v, scale, stream);
// K/V contain [new context, block]; positions cover both, and Q covers the
// block.
//
// A layer ID selects independently owned state. Full/SWA allow retained
// overwrites, writing supplied K/V and preserving later cached values;
// attention is bounded by the call's persistent end, excluding that later
// suffix. Overwrites do not change forward bookkeeping. A forward advances each
// state once, in any order, to an identical persistent end. DFlash keeps one
// visit per forward even with zero growth. Mixed policies require aligned
// logical growth. Updating other layers after a semantic prefix change is the
// caller's duty. length() reports the last fully constructed forward, not GPU
// completion. Graph-construction failures preserve the failing layer, not
// earlier layers. Execution failures cannot roll back published state;
// clear() drops its roots.
//
// Inputs must use MLX-managed storage, not non-owning external-memory wrappers.
// Graphs retain the storage they need. Execution and synchronization belong to
// the caller; neither attend() nor clear() executes work or waits.
// Calls and lifecycle controls must be externally serialized.
class MLXSequenceCache final : public cache::Cache,
                               public MLXCache,
                               public MLXCacheStaging,
                               public cache::SequenceControl {
 public:
  MLXSequenceCache(
      const cache::CacheGeometry& geometry,
      const cache::CacheConfig& cfg)
      : MLXSequenceCache(geometry, cfg, make_factories(geometry)) {}

  MLXSequenceCache(
      const cache::CacheGeometry& geometry,
      const cache::CacheConfig& cfg,
      std::vector<std::shared_ptr<const sequence::AttentionLayerFactory>>
          factories)
      : capacity_(cfg.capacity) {
    using sequence::detail::require;
    require(cache::valid(cfg), "sequence: invalid config");
    require(
        cfg.layer_storage.empty() || cache::valid(geometry, cfg),
        "sequence: invalid KV storage");
    require(
        !cfg.uses_quantized_storage() || !geometry.dflash_block_size,
        "sequence: a DFlash cache stores floating K/V only");
    require(!geometry.layers.empty(), "sequence: no layers");
    note_kv_storage(cfg, /*compresses_full_attention=*/true);
    require(
        factories.size() == geometry.layers.size(), "sequence: factory count");
    layers_.reserve(geometry.layers.size());
    for (size_t l = 0; l < geometry.layers.size(); ++l) {
      // A DFlash layer attends temporary block K/V that are never stored, so
      // its K/V stay floating whatever geometry its factory came from.
      require(
          cfg.storage_for(l) == cache::KVStorage::FP32 ||
              dynamic_cast<const sequence::detail::DFlash*>(
                  factories[l].get()) == nullptr,
          "sequence: a DFlash cache stores floating K/V only");
      auto attention = sequence::AttentionLayerFactory::create(
          std::move(factories[l]), geometry.layers[l], cfg);
      attention->set_storage(
          cfg.storage_for(l), cfg.kv_quant_impl == cache::KVQuantImpl::Auto);
      layers_.push_back({std::move(attention)});
    }
  }

  // Lazy, independently writable fork with prefix-aware per-layer storage.
  MLXSequenceCache(const MLXSequenceCache& source, int keep)
      : capacity_(source.capacity_) {
    using sequence::detail::require;
    require(source.can_fork(keep), "sequence: unavailable fork");
    cached_mask_ = source.cached_mask_;
    layers_.reserve(source.layers_.size());
    for (const auto& layer : source.layers_) {
      auto attention = layer.attention->clone(keep);
      require(
          attention != nullptr && attention->length() == keep,
          "sequence: invalid cloned layer");
      layers_.push_back({std::move(attention)});
    }
    reset_forward(keep);
  }

  MLXSequenceCache(const MLXSequenceCache&) = delete;
  MLXSequenceCache& operator=(const MLXSequenceCache&) = delete;

  // Maximum persistent logical length of this sequence.
  int capacity() const override {
    return capacity_;
  }
  int length() const {
    return length_;
  }
  // Includes persistent growth in a partially constructed forward.
  int reserved_length() const {
    return pending_end_.value_or(length_);
  }
  using QuerySpan = sequence::AttentionLayer::QuerySpan;

  // Layout only: valid for placed overwrites and unfinished forwards too.
  QuerySpan query_span(int layer, int kv_tokens) const {
    using sequence::detail::require;
    const auto& attention = layers_[checked_layer(layer)].attention;
    require(kv_tokens > 0, "sequence: query span needs positive K/V count");
    const auto span = attention->query_span(kv_tokens);
    require(
        span.begin >= 0 && span.count > 0 &&
            int64_t{span.begin} + span.count <= kv_tokens,
        "sequence: invalid layer query span");
    return span;
  }

  // Append preflight only; no tensors are constructed or evaluated.
  // Temporary block tokens do not consume this sequence's persistent capacity.
  std::optional<int> admission_growth(int kv_tokens) const {
    if (kv_tokens <= 0 || pending_end_ ||
        int64_t{length_} + kv_tokens > std::numeric_limits<int>::max()) {
      return std::nullopt;
    }
    std::optional<int> growth;
    for (const auto& layer : layers_) {
      const auto admitted = layer.attention->admission(length_, kv_tokens);
      if (!admitted || *admitted < 0 || *admitted > kv_tokens ||
          *admitted > capacity_ - length_ || (growth && *growth != *admitted)) {
        return std::nullopt;
      }
      growth = admitted;
    }
    return growth;
  }

  bool can_admit(int kv_tokens) const {
    return admission_growth(kv_tokens).has_value();
  }

  bool can_extend(int n = 1) const override {
    if (pending_end_ || n < 0 || n > capacity_ - length_) {
      return false;
    }
    for (const auto& layer : layers_) {
      if (!layer.attention->can_extend(n)) {
        return false;
      }
    }
    return true;
  }
  bool can_fork(int keep) const {
    return !pending_end_ && keep >= 0 && keep <= length_ &&
        (keep == length_ || can_rewind(keep));
  }
  bool can_rewind(int position) const {
    if (position == 0) {
      return true;
    }
    if (pending_end_ || position < 0 || position > length_) {
      return false;
    }
    for (const auto& layer : layers_) {
      if (!layer.attention->can_rewind(position)) {
        return false;
      }
    }
    return true;
  }
  // Zero resets all states even in an unfinished forward.
  bool rewind(int position) override {
    if (!can_rewind(position)) {
      return false;
    }
    for (auto& layer : layers_) {
      layer.attention->rewind(position);
    }
    reset_forward(position);
    return true;
  }
  void clear() override {
    for (auto& layer : layers_) {
      layer.attention->clear();
    }
    cached_mask_.reset();
    reset_forward(0);
  }

  Tensor attend(
      int layer,
      const std::vector<int32_t>& positions,
      const Tensor& q,
      const Tensor& k,
      const Tensor& v,
      float scale,
      StreamOrDevice s) override {
    const size_t l = checked_layer(layer);
    const sequence::KV incoming{k, v};
    const auto update = validated(l, positions, q, incoming, scale);
    return attend_validated(
        l, positions.front(), q, incoming, update, scale, s);
  }

  std::optional<Tensor> attend_staged(
      int layer,
      const std::vector<int32_t>& positions,
      const Tensor& q,
      const Tensor& k,
      const Tensor& v,
      float scale,
      StreamOrDevice s,
      const StagedAttention& attention) override {
    auto staged = stage(layer, positions, q, k, v, scale, s, attention);
    if (!staged) {
      return std::nullopt;
    }
    staged->keep();
    return std::move(staged->output);
  }

  // attend_staged() but for publishing the write, which the result's keep()
  // does, as attend_staged() would have; it does not throw. A batched step
  // stages each of its sequences before it keeps any.
  using Staged = sequence::AttentionLayer::StagedWrite;
  std::optional<Staged> stage(
      int layer,
      const std::vector<int32_t>& positions,
      const Tensor& q,
      const Tensor& k,
      const Tensor& v,
      float scale,
      StreamOrDevice s,
      const StagedAttention& attention) {
    const size_t l = checked_layer(layer);
    if (!layers_[l].attention->can_stage()) {
      return std::nullopt;
    }
    const sequence::KV incoming{k, v};
    const auto update = validated(l, positions, q, incoming, scale);
    check_update(l, positions.front(), incoming, update);
    auto write = layers_[l].attention->attend_staged(
        positions.front(),
        q,
        incoming,
        scale,
        update,
        s,
        cached_mask_,
        attention);
    return Staged{
        std::move(write.output),
        [this, l, update, keep = std::move(write.keep)]() noexcept {
          keep();
          advance(l, update);
        }};
  }

 private:
  sequence::AttentionLayer::UpdateInfo validated(
      size_t l,
      const std::vector<int32_t>& positions,
      const Tensor& q,
      const sequence::KV& incoming,
      float scale) const {
    using sequence::detail::require;
    const Tensor& k = incoming.k;
    require(!positions.empty(), "sequence: positions must not be empty");
    require(
        k.ndim() > 2 && k.shape(2) > 0 &&
            positions.size() == static_cast<size_t>(k.shape(2)),
        "sequence: expected one position per incoming K/V token");
    require(
        positions.front() >= 0 &&
            int64_t{positions.front()} + k.shape(2) <=
                std::numeric_limits<int>::max(),
        "sequence: incoming K/V positions exceed integer bounds");
    for (size_t i = 0; i < positions.size(); ++i) {
      require(
          int64_t{positions[i]} ==
              int64_t{positions.front()} + static_cast<int64_t>(i),
          "sequence: positions must be contiguous and dense");
    }
    return layers_[l].attention->validate(
        positions.front(), length_, q, incoming, scale);
  }

 protected:
  void* face(cache::FaceId id) override {
    return cache::expose<cache::SequenceControl, MLXCache, MLXCacheStaging>(
        this, id);
  }

 private:
  static std::vector<std::shared_ptr<const sequence::AttentionLayerFactory>>
  make_factories(const cache::CacheGeometry& geometry) {
    std::vector<std::shared_ptr<const sequence::AttentionLayerFactory>>
        factories;
    factories.reserve(geometry.layers.size());
    for (const auto& layer : geometry.layers) {
      const bool windowed = layer.policy.kind == cache::LayerPolicy::Kind::Ring;
      if (geometry.dflash_block_size.has_value()) {
        factories.push_back(std::make_shared<sequence::detail::DFlash>(
            geometry,
            windowed ? std::optional<int>(layer.policy.window) : std::nullopt));
      } else if (windowed) {
        factories.push_back(
            std::make_shared<sequence::detail::SWA>(layer.policy.window));
      } else {
        factories.push_back(std::make_shared<sequence::detail::Full>());
      }
    }
    return factories;
  }

  void reset_forward(int length) noexcept {
    length_ = length;
    pending_end_.reset();
    visited_count_ = 0;
    for (auto& layer : layers_) {
      layer.visited = false;
    }
  }

  Tensor attend_validated(
      size_t l,
      int position,
      const Tensor& q,
      const sequence::KV& incoming,
      const sequence::AttentionLayer::UpdateInfo& update,
      float scale,
      StreamOrDevice s) {
    check_update(l, position, incoming, update);
    Tensor output = layers_[l].attention->update_and_attend(
        position, q, incoming, scale, update, s, cached_mask_);
    advance(l, update);
    return output;
  }

  // The bookkeeping checks of a validated update, before any write.
  void check_update(
      size_t l,
      int position,
      const sequence::KV& incoming,
      const sequence::AttentionLayer::UpdateInfo& update) const {
    using sequence::detail::require;
    const auto& layer = layers_[l];
    require(
        update.end >= position && update.end <= capacity_ &&
            int64_t{update.end} - position <= incoming.k.shape(2) &&
            (update.overwrite ? update.end <= layer.attention->length()
                              : update.end >= length_),
        "sequence: invalid layer update end");
    if (!update.overwrite) {
      require(!layer.visited, "sequence: repeated layer within forward");
      require(
          !pending_end_ || *pending_end_ == update.end,
          "sequence: unequal persistent ends");
    }
  }

  // The K/V a layer stores: quantized storage is emulated by rounding the
  // incoming rows before they are written or attended over.
  // The forward's bookkeeping after layer l's update is published.
  void advance(size_t l, const sequence::AttentionLayer::UpdateInfo& update) {
    if (!update.overwrite) {
      pending_end_ = update.end;
      layers_[l].visited = true;
      if (++visited_count_ == layers_.size()) {
        reset_forward(update.end);
      }
    }
  }

  size_t checked_layer(int layer) const {
    if (layer < 0 || static_cast<size_t>(layer) >= layers_.size()) {
      throw std::out_of_range("sequence: layer out of range");
    }
    return static_cast<size_t>(layer);
  }

  int capacity_;
  std::vector<sequence::detail::LayerEntry> layers_;
  std::optional<sequence::detail::CachedMask> cached_mask_;
  size_t visited_count_ = 0;
  int length_ = 0;
  std::optional<int> pending_end_;
};

} // namespace executorch::backends::mlx
