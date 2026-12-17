/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "MLXExecutor.h" // Tensor, StreamOrDevice

namespace executorch {
namespace backends {
namespace mlx {

// The K/V window to attend over + how to mask it. `kind` mirrors MLX's mask
// forms: no mask, its fused "causal", or an explicit tensor for other patterns.
//
// One attention's worth. A layout holding a private window per sequence builds
// one of these per sequence and attends each in turn.
struct AttendSpec {
  Tensor K;
  Tensor V;
  enum class Mask { None, Causal, Explicit } kind;
  std::optional<Tensor> mask; // Explicit only
};

// Apply `spec` to `q`: match the stored K/V to the query dtype, translate the
// mask kind into what MLX takes, and run SDPA.
inline Tensor
attend(const AttendSpec& spec, const Tensor& q, float scale, StreamOrDevice s) {
  // No-op when equal; the storage precision may differ from the compute dtype.
  Tensor K = spec.K.dtype() == q.dtype()
      ? spec.K
      : ::mlx::core::astype(spec.K, q.dtype(), s);
  Tensor V = spec.V.dtype() == q.dtype()
      ? spec.V
      : ::mlx::core::astype(spec.V, q.dtype(), s);
  // MLX takes the mask as a mode string plus an optional tensor. None and
  // Explicit both map to "" and are told apart only by spec.mask, so an
  // Explicit with no mask would silently attend unmasked.
  std::string mask_mode;
  switch (spec.kind) {
    case AttendSpec::Mask::None:
      break;
    case AttendSpec::Mask::Causal:
      mask_mode = "causal";
      break;
    case AttendSpec::Mask::Explicit:
      if (!spec.mask) {
        throw std::runtime_error(
            "attend: Explicit mask kind with no mask tensor");
      }
      break;
  }
  return ::mlx::core::fast::scaled_dot_product_attention(
      q, K, V, scale, -1, mask_mode, spec.mask, std::nullopt, false, s);
}

// Tensor-typed op face of the off-graph KV cache, kept separate from the
// neutral Cache (which is tensor-free) so a cache can expose both without a
// diamond. ExecutionState holds one; nothing assigns it yet -- the registry
// that owns the cache and hands this pointer to the executor lands in a
// follow-up, until which exec_update_and_attend is unreachable.
class MLXCache {
 public:
  // Named here, not in cache.h: a backend face is tensor-typed and the
  // neutral header cannot know about it.
  static constexpr const char* kFaceName = "mlx.MLXCache";

  virtual ~MLXCache() = default;

  // Write this step's K/V for `layer` at `positions`, one host int per query
  // token, then attend `q` over it. q/k/v are BHSD.
  //
  // A layout holding one window answers with a single SDPA; one holding a
  // private window per sequence answers with several and rejoins them. The
  // layout makes that choice, so it owns the call.
  virtual Tensor attend(
      int layer,
      const std::vector<int32_t>& positions,
      const Tensor& q,
      const Tensor& k,
      const Tensor& v,
      float scale,
      StreamOrDevice s) = 0;

  // The stream for work the cache starts between steps, such as copying cells
  // to fork a sequence. Bound at init, and by the last of several delegates
  // that share the cache.
  virtual void bind_controller_stream(::mlx::core::Stream /*s*/) {}
};

// One attention call's write, staged but not published (MLXCacheStaging): the
// layer's K/V storage after the write, as stored, and where the call sits.
struct StagedView {
  Tensor k; // [1, G, slots, D]: a window's ring keeps position p in slot
  Tensor v; // p % slots, a full layer in slot p
  int start; // the queries' first position
  int window; // the layer's sliding window, 0 for full attention
  // Compressed storage (kv_quant_impl = auto) of a quantized format, an
  // ExecuTorch KVStorage (0: floats): k and v are its codes, [1, G, slots,
  // D / 2] uint8, and these its parameters, [1, G, slots, D / 16] float16
  // (MLXKVCodec.h's compress_kv_storage layout).
  int8_t storage = 0;
  std::optional<Tensor> k_params = std::nullopt;
  std::optional<Tensor> v_params = std::nullopt;
  // The dtype compressed rows decode to: the cache's, which its own
  // attention reads them in.
  std::optional<::mlx::core::Dtype> rows_dtype = std::nullopt;
};

// An attention of `q`, the queries of the staged write's sequence (in a
// batched step, that sequence's rows of the call's), over the staged write (a
// pinned kernel chain), or nullopt for the cache's own.
using StagedAttention = std::function<
    std::optional<Tensor>(const StagedView& view, const Tensor& q)>;

// For pinned attention kernels (MLXCacheKernels.h): attend_staged()
// attends as MLXCache::attend() does, except that once the call's K/V is
// written into new, unpublished storage, `attention` may compute the result
// over it; only then is the write published, and not at all if `attention`
// throws. MLX is lazy, so an error `attention`'s graph raises only when it is
// evaluated (a kernel that fails to compile or launch) fails the execution
// after the write is published, as a MetalKernelNode's would. A face of its
// own, versioned by its name, so a cache that cannot stage simply does not
// expose it.
class MLXCacheStaging {
 public:
  static constexpr const char* kFaceName = "mlx.MLXCacheStaging.v4";

  virtual ~MLXCacheStaging() = default;

  // nullopt when this cache cannot stage the call (its policy, or a step of
  // several sequences); nothing changed then, and the caller attends instead.
  virtual std::optional<Tensor> attend_staged(
      int layer,
      const std::vector<int32_t>& positions,
      const Tensor& q,
      const Tensor& k,
      const Tensor& v,
      float scale,
      StreamOrDevice s,
      const StagedAttention& attention) = 0;
};

} // namespace mlx
} // namespace backends
} // namespace executorch
