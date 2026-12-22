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

#include <chrono>
#include <cstddef>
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

// Runtime K/V format of a layer, chosen per layer by the user of an exported
// program; the program itself is unchanged. A quantized format fixes the
// values attention sees, the ones kv_codec.h's encode and decode produce,
// rounded once when a row is written. It does not fix the bytes: each backend
// stores them in its own layout. A backend that cannot provide a requested
// format refuses the cache when it is built, naming the layer; it never
// stores another format instead. Values are append-only.
enum class ET_EXPERIMENTAL KVStorage : int {
  // Not quantized: rows are stored as kv_dtype values, as without this
  // option.
  FP32 = 0,
  // 4-bit codes with an FP16 scale and an FP16 zero point (in units of the
  // scale, not necessarily an integer) per group of 32 values along head_dim.
  Q4_GS32_ZPF16 = 1,
  // ggml's block_q4_1: 4-bit codes with an FP16 scale and an FP16 minimum per
  // 32 values along head_dim.
  Q4_1 = 2,
  // NVFP4 at a unit global scale: E2M1 codes with an E4M3 scale per 16
  // values along head_dim.
  NVFP4 = 3,
};

// What a storage type puts in a cache row, whatever the backend.
struct ET_EXPERIMENTAL KVStorageTraits {
  // The type's name in runtime options.
  const char* name;
  // Values per group along head_dim; head_dim must fill whole groups.
  int group_size;
  // Bytes a group takes in an encoded row; 0 when rows hold kv_dtype values.
  int group_bytes;
};

// nullopt for a value that names no storage type.
ET_EXPERIMENTAL constexpr std::optional<KVStorageTraits> kv_storage_traits(
    KVStorage storage) {
  switch (storage) {
    case KVStorage::FP32:
      return KVStorageTraits{"fp32", 1, 0};
    case KVStorage::Q4_GS32_ZPF16:
      return KVStorageTraits{"q4_gs32_zpf16", 32, 20};
    case KVStorage::Q4_1:
      return KVStorageTraits{"q4_1", 32, 20};
    case KVStorage::NVFP4:
      return KVStorageTraits{"nvfp4", 16, 9};
  }
  return std::nullopt;
}

// Whether a head of `head_dim` values fills whole groups of `storage`.
ET_EXPERIMENTAL inline bool fills_storage_groups(
    KVStorage storage,
    int head_dim) {
  const std::optional<KVStorageTraits> traits = kv_storage_traits(storage);
  return traits && head_dim > 0 && head_dim % traits->group_size == 0;
}

// How a cache provides its quantized layers; one choice for the whole cache.
// Either way attention sees the format's values; the two differ in memory and
// speed. FP32 layers ignore it.
enum class ET_EXPERIMENTAL KVQuantImpl : int {
  // Compressed storage when the backend has it for the format: the memory
  // saving is the point. The backend reads the blocks however is fastest for
  // each attention, with a kernel that reads them or by converting the
  // attended K/V to floats first, so results match Emulated within the
  // backend's attention tolerance, not bit for bit. Expect less memory, not
  // more speed: without a fast kernel for the format, attention over
  // compressed K/V can be several times slower than FP32 storage. A backend
  // without compressed storage for the format falls back to Emulated and
  // reports that it saves no memory.
  Auto = 0,
  // The accuracy reference: each row is quantized and dequantized as it is
  // written and stored as kv_dtype values, read by the backend's usual
  // floating attention. Every backend implements it for every format it
  // accepts. No memory saving; near-FP32 speed with a Half kv_dtype; with a
  // Float kv_dtype it holds exactly the format's values.
  Emulated = 1,
};

// Default quiet interval for automatic maintenance of runtime-sized columns.
ET_EXPERIMENTAL inline constexpr std::chrono::milliseconds
    kDefaultColumnCompactionDelay{500};

// Runtime-selected cache sizing and storage settings.
struct ET_EXPERIMENTAL CacheConfig {
  int capacity; // logical cap in cells
  int kv_dtype; // ET ScalarType the byte layer stores floating K/V in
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
  // Each layer's K/V format; empty keeps every layer FP32. Otherwise one entry
  // per layer, whose head_dim must fill whole groups of its format. K and V of
  // a layer share one format. full_attention_storage() fills it for window-0
  // layers.
  std::vector<KVStorage> layer_storage;
  KVQuantImpl kv_quant_impl = KVQuantImpl::Auto;
  // When a batch stores a private history per sequence, each history needs
  // room for at most this many tokens. Unset uses the whole shared capacity.
  // This does not change the size of a shared cell pool.
  std::optional<int> max_sequence_tokens = std::nullopt;

  KVStorage storage_for(size_t layer) const {
    return layer_storage.empty() ? KVStorage::FP32 : layer_storage.at(layer);
  }

  bool uses_quantized_storage() const {
    for (const KVStorage layer : layer_storage) {
      if (layer != KVStorage::FP32) {
        return true;
      }
    }
    return false;
  }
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
  if (cfg.kv_quant_impl != KVQuantImpl::Auto &&
      cfg.kv_quant_impl != KVQuantImpl::Emulated) {
    return false;
  }
  for (const KVStorage storage : cfg.layer_storage) {
    if (!kv_storage_traits(storage)) {
      return false;
    }
  }
  // initial_capacity may be 0 but not negative, and may exceed capacity -- the
  // byte layer clamps it.
  return cfg.capacity > 0 && cfg.initial_capacity >= 0 &&
      (!cfg.max_write || *cfg.max_write > 0) &&
      (!cfg.max_seqs || *cfg.max_seqs > 0) &&
      (!cfg.max_sequence_tokens || *cfg.max_sequence_tokens > 0);
}

ET_EXPERIMENTAL inline bool valid(
    const CacheGeometry& geometry,
    const CacheConfig& cfg) {
  if (!valid(geometry) || !valid(cfg) ||
      (!cfg.layer_storage.empty() &&
       cfg.layer_storage.size() != geometry.layers.size())) {
    return false;
  }
  for (size_t i = 0; i < geometry.layers.size(); ++i) {
    if (!fills_storage_groups(
            cfg.storage_for(i), geometry.layers[i].head_dim)) {
      return false;
    }
  }
  return true;
}

// One storage per layer: `storage` for every full-attention layer (window 0),
// floating for every windowed one. The windows come from the model's own
// metadata, so callers need no hand-written layer list.
ET_EXPERIMENTAL inline std::vector<KVStorage> full_attention_storage(
    const CacheGeometry& geometry,
    KVStorage storage) {
  std::vector<KVStorage> out;
  out.reserve(geometry.layers.size());
  for (const LayerGeometry& layer : geometry.layers) {
    out.push_back(layer.policy.window == 0 ? storage : KVStorage::FP32);
  }
  return out;
}

} // namespace cache
} // namespace llm
} // namespace extension
} // namespace executorch
