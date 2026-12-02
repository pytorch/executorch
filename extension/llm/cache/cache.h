/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// Neutral, tensor-free, ET-independent KV-cache core shared across backends. A
// cache exposes a runner-facing control face and a backend-facing planner face,
// recovered from the owning Cache* with as<T>(). Which pair it implements
// depends on the layout: one sequence over per-layer runs, or many sequences
// over a pool of per-token cells.
//
// Here: the face machinery, the runner-facing faces, and the config a caller
// fills in, all usable without picking a layout. Each backend-facing planner
// face lives with its layout, in sequence_cache.h or cell_cache.h.

#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

#include <executorch/runtime/platform/compiler.h> // ET_EXPERIMENTAL

namespace executorch {
namespace extension {
namespace llm {
namespace cache {

// A face is named by a non-null string it declares itself, so a backend can
// add one without this header learning about it. Names are stable ABI
// identifiers: each must identify exactly one interface across all binaries.
using FaceId = const char*;

// Pointer equality covers the common case. The strcmp catches a cache built in
// one shared object and queried from another, where the literals may differ.
ET_EXPERIMENTAL inline bool same_face(FaceId a, FaceId b) {
  return a != nullptr && b != nullptr && (a == b || std::strcmp(a, b) == 0);
}

// Hands back `self` as each face it names, or nullptr for one it does not.
// static_cast applies the pointer adjustment a face at a non-zero offset needs
// and refuses to compile if Self does not derive from it. Each cast is bound to
// its own name in the pack, so a name cannot be paired with the wrong face.
template <class... Fs, class Self>
ET_EXPERIMENTAL void* expose(Self* self, FaceId id) {
  void* out = nullptr;
  const bool matched[] = {
      (same_face(id, Fs::kFaceName) ? (out = static_cast<Fs*>(self), true)
                                    : false)...};
  (void)matched;
  return out;
}

// Registry ownership anchor. A cache names the faces it implements from
// face(); everything else it is asked for comes back null.
class ET_EXPERIMENTAL Cache {
 public:
  virtual ~Cache() = default;

  // Naming T::kFaceName means a type that is not a face fails to compile,
  // rather than quietly returning null at run time.
  template <class T>
  T* as() {
    return static_cast<T*>(face(T::kFaceName));
  }

 protected:
  // Implemented with expose<...>(this, id). Kept behind as<T>() so callers do
  // not handle erased pointers or face names directly.
  virtual void* face(FaceId id) = 0;
};

// Lifecycle, tensor-free.
class ET_EXPERIMENTAL CacheControl {
 public:
  virtual ~CacheControl() = default;
  virtual int capacity() const = 0; // logical cap
  virtual void clear() = 0; // reset for reuse
};

// Application face of a single-sequence cache: one history to extend and one
// position to rewind to.
class ET_EXPERIMENTAL SequenceControl : public CacheControl {
 public:
  static constexpr const char* kFaceName = "et.cache.SequenceControl";

  // Room for n more tokens within capacity.
  virtual bool can_extend(int n = 1) const = 0;
  // Keep [0, position), dropping the rest. False = a target it has not
  // reached, or one older than an evicting layer still retains.
  virtual bool rewind(int position) = 0;
};

// Application face of any multi-sequence cache: the sequence verbs. They run
// between forwards, never during one.
class ET_EXPERIMENTAL BatchControl : public CacheControl {
 public:
  static constexpr const char* kFaceName = "et.cache.BatchControl";

  // Which sequence each of the next forward's tokens belongs to, one entry per
  // token; every id must be one seq_new handed out. Also the admission gate:
  // false = rejected and nothing changed, so a refusal leaves an earlier
  // declaration standing, and a step that passes has room for its tokens.
  // Whether the positions are well-formed is checked when the step is placed.
  virtual bool declare_step(const std::vector<int32_t>& seq_ids) = 0;
  // How many sequences may be live at once. nullopt = no fixed bound, so the
  // capacity they share is the only limit. This is the logical owner limit;
  // seq_new() may still refuse below it if storage allocation fails.
  virtual std::optional<int> max_seqs() const = 0;
  // An id no live sequence is using, held until that sequence's last slot is
  // freed. nullopt = no free id, insufficient resources to admit it, a
  // forward prepared but not yet committed or aborted, rows an aborted
  // forward claimed and has not dropped (a DFlash draft's block) until
  // clear(), or a cache poisoned by a failed device fence, until a successful
  // clear(). Ids may also be chosen by the caller; this only guarantees the
  // one it returns is not already taken.
  virtual std::optional<int32_t> seq_new() = 0;
  // An independently writable snapshot of src below `upto`, all of it when
  // unset. The source is unchanged, and later writes to either sequence must
  // not affect the other. A layout may share slots or copy them; cloning can
  // therefore require capacity as well as a free id. nullopt = an unknown or
  // empty source, unavailable retained history, insufficient resources, the
  // prepared forward or aborted rows that seq_new() also refuses for, or a
  // cache poisoned by a failed device fence, until a successful clear().
  // The caller owns the returned id until seq_rm. On failure, including an
  // allocation exception, the implementation retains no new caller-owned id.
  virtual std::optional<int32_t> seq_clone(
      int32_t src,
      std::optional<int> upto) = 0;
  // Release the whole sequence and its id. A slot frees only once no sequence
  // owns it. False = an unknown sequence. A layout may drop a declared step
  // that names the sequence; the caller then declares again before the
  // forward.
  virtual bool seq_rm(int32_t seq_id) = 0;
  // Keep the sequence's [0, position), dropping the rest. False = an unknown
  // sequence, a target it has not reached, or one older than an evicting layer
  // still retains.
  virtual bool rewind(int32_t seq_id, int position) = 0;
  // Where the sequence stands: one past its newest position, and so where it
  // continues. Positions are dense from 0, so this is also how many it holds.
  virtual int pos(int32_t seq_id) const = 0;
  // The lowest position a rewind of the sequence can keep, other than a
  // rewind to 0: a layout that releases history below a sliding window raises
  // it as the sequence grows. 0 when every position is retained.
  virtual int retained_from(int32_t /*seq_id*/) const {
    return 0;
  }
  // While set, the sequence keeps the history a clone at an earlier boundary
  // needs, as far back as the layout can serve one, rather than only what its
  // own rewinds need; a prefix capture sets it for the prompt it will clone.
  // A layout that never releases history ignores it. Clearing it releases
  // what only it kept.
  virtual void retain_history(int32_t /*seq_id*/, bool /*retain*/) {}
};

// Per-layer cache kind and its parameters.
struct ET_EXPERIMENTAL LayerPolicy {
  enum class Kind : int {
    Flat = 0,
    Ring = 1
  }; // serialized values: append-only
  Kind kind = Kind::Flat;
  int window = 0; // Ring: sliding-window size; must be 0 when Flat
};

// Immutable per-layer architecture facts + cache policy.
struct ET_EXPERIMENTAL LayerGeometry {
  LayerPolicy policy; // default Flat
  int n_kv_heads;
  int head_dim;
};

// Model facts and the policy the byte layer sizes its pools from. There is
// exactly one entry per model layer.
struct ET_EXPERIMENTAL CacheGeometry {
  std::vector<LayerGeometry> layers;
  // Unset means ordinary attention. DFlash K/V are [new context, block].
  // Nonnegative temporary block length; zero persists all K/V with one dummy Q.
  std::optional<int> dflash_block_size = std::nullopt;
};

// Runtime-selected cache sizing and storage settings.
struct ET_EXPERIMENTAL CacheConfig {
  int capacity; // logical cap in cells
  int kv_dtype; // ET ScalarType the byte layer stores K/V in
  // Starting slots for a layer that keeps its history; it doubles from here
  // toward capacity. A windowed layer takes its whole window at once instead.
  // A layout holding a private history per sequence pays this per sequence.
  int initial_capacity = 512;
  // Max tokens per step; a ring layer sizes slots to window + max_write - 1.
  // Unset = each ring layer uses its own window.
  std::optional<int> max_write;
  // Sequences a batch layout must hold at once, for a byte layer whose
  // storage width is fixed when the program is compiled. Unset = no fixed
  // bound; the capacity they share is the only limit.
  std::optional<int> max_seqs;
  // Paged layout: ring positions a sequence keeps below its window when a
  // step ends, so a rewind or clone up to that far behind the length the step
  // ended at succeeds unless an earlier step had already released them (a
  // rewind keeps the retained boundary; see PagedCache::retained_from). One
  // further back is refused. Unset = one page (64 positions); nonnegative,
  // and the ring pool must hold it (see paged_cache.h). Other layouts ignore
  // it.
  std::optional<int> rollback_margin;
  // Paged layout: each window group's declared pool extent in pages, scratch
  // page included, as the program was lowered with. Unset = the smallest
  // pool every sequence fits at once (paged_cache.h). Other layouts ignore
  // them.
  std::optional<int> max_pages_global;
  std::optional<int> max_pages_ring;
};

ET_EXPERIMENTAL inline bool valid(const CacheGeometry& geometry) {
  if (geometry.layers.empty() ||
      (geometry.dflash_block_size && *geometry.dflash_block_size < 0)) {
    return false;
  }
  for (const LayerGeometry& layer : geometry.layers) {
    if (layer.n_kv_heads <= 0 || layer.head_dim <= 0) {
      return false;
    }
    if ((layer.policy.kind != LayerPolicy::Kind::Flat &&
         layer.policy.kind != LayerPolicy::Kind::Ring) ||
        (layer.policy.kind == LayerPolicy::Kind::Flat &&
         layer.policy.window != 0) ||
        (layer.policy.kind == LayerPolicy::Kind::Ring &&
         layer.policy.window <= 0)) {
      return false;
    }
  }
  return true;
}

ET_EXPERIMENTAL inline bool valid(const CacheConfig& cfg) {
  // initial_capacity may be 0 but not negative, and may exceed capacity -- the
  // byte layer clamps it.
  return cfg.capacity > 0 && cfg.initial_capacity >= 0 &&
      (!cfg.max_write || *cfg.max_write > 0) &&
      (!cfg.max_seqs || *cfg.max_seqs > 0) &&
      (!cfg.rollback_margin || *cfg.rollback_margin >= 0) &&
      (!cfg.max_pages_global || *cfg.max_pages_global >= 2) &&
      (!cfg.max_pages_ring || *cfg.max_pages_ring >= 2);
}

ET_EXPERIMENTAL inline bool valid(
    const CacheGeometry& geometry,
    const CacheConfig& cfg) {
  return valid(geometry) && valid(cfg);
}

} // namespace cache
} // namespace llm
} // namespace extension
} // namespace executorch
