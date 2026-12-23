//
// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.
//

#pragma once

#include "MLXCache.h"
#include "MLXExecutor.h"

#include <algorithm>
#include <limits>
#include <string_view>
#include <vector>

#include <mlx/array.h>
#include <mlx/backend/metal/metal.h>
#include <mlx/fast.h>
#include <mlx/mlx.h>
#include <mlx/ops.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace executorch {
namespace backends {
namespace mlx {

namespace ops {

using namespace ::mlx::core;

/**
 * Normalize axis to be in range [0, rank) and validate.
 * @param axis The axis value (can be negative)
 * @param rank The tensor rank
 * @param op_name Name of the operation for error messages
 * @return Normalized axis in range [0, rank)
 * @throws std::out_of_range if axis is out of range
 */
inline int normalize_axis(int axis, int rank, const char* op_name) {
  if (axis < -rank || axis >= rank) {
    throw std::out_of_range(std::string(op_name) + ": axis out of range");
  }
  if (axis < 0)
    axis += rank;
  return axis;
}

/**
 * Infers dimensions with -1 in a reshape-like operation.
 *
 * PyTorch allows -1 in shapes to mean "infer this dimension from total size".
 * MLX requires concrete positive integers, so we must resolve -1 values.
 *
 * @param shape The shape to resolve (may contain -1)
 * @param input_size Total number of elements in the input tensor
 * @return Resolved shape with all positive integers
 * @throws std::runtime_error if shape has multiple -1 or incompatible sizes
 */
inline std::vector<int> infer_shape_with_minus_one(
    const std::vector<int>& shape,
    size_t input_size) {
  std::vector<int> resolved_shape = shape;
  int neg_one_idx = -1;
  int64_t known_size = 1; // Use int64_t to avoid overflow

  // Find -1 dimension and compute product of known dimensions
  for (size_t i = 0; i < resolved_shape.size(); i++) {
    if (resolved_shape[i] == -1) {
      if (neg_one_idx != -1) {
        throw std::runtime_error("infer_shape: only one dimension can be -1");
      }
      neg_one_idx = static_cast<int>(i);
    } else {
      known_size *= static_cast<int64_t>(resolved_shape[i]);
    }
  }

  // Infer the -1 dimension if present
  if (neg_one_idx != -1) {
    if (known_size == 0) {
      throw std::runtime_error(
          "infer_shape: cannot infer -1 dimension when known product is 0");
    }
    int64_t input_size_i64 = static_cast<int64_t>(input_size);
    if (input_size_i64 % known_size != 0) {
      throw std::runtime_error(
          "infer_shape: cannot infer dimension - size mismatch");
    }
    int64_t inferred_dim = input_size_i64 / known_size;

    // Check that inferred dimension fits in int
    if (inferred_dim > std::numeric_limits<int>::max()) {
      throw std::runtime_error(
          "infer_shape: inferred dimension exceeds int max");
    }

    resolved_shape[static_cast<size_t>(neg_one_idx)] =
        static_cast<int>(inferred_dim);
  }

  return resolved_shape;
}

// Formula: 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x³)))
inline array gelu_tanh_impl(const array& x, StreamOrDevice s = {}) {
  constexpr float sqrt_2_over_pi = 0.7978845608f;
  auto dtype = x.dtype();

  auto x3 = multiply(x, multiply(x, x, s), s);
  auto term = multiply(array(0.044715f, dtype), x3, s);
  auto inner = add(x, term, s);
  inner = multiply(array(sqrt_2_over_pi, dtype), inner, s);
  auto tanh_val = tanh(inner, s);
  auto one_plus_tanh = add(array(1.0f, dtype), tanh_val, s);
  auto out = multiply(x, one_plus_tanh, s);
  out = multiply(array(0.5f, dtype), out, s);
  return out;
}

// Formula: 0.5 * x * (1 + erf(x / sqrt(2)))
inline array gelu_none_impl(const array& x, StreamOrDevice s = {}) {
  constexpr float inv_sqrt_2 = 0.7071067812f;
  auto dtype = x.dtype();

  auto scaled = multiply(array(inv_sqrt_2, dtype), x, s);
  auto erf_val = erf(scaled, s);
  auto one_plus_erf = add(array(1.0f, dtype), erf_val, s);
  auto out = multiply(x, one_plus_erf, s);
  out = multiply(array(0.5f, dtype), out, s);
  return out;
}

inline void exec_noop(const NoopNode&, ExecutionState&, StreamOrDevice) {}

inline void
exec_id_copy(const IdCopyNode& n, ExecutionState& st, StreamOrDevice) {
  st.set_tensor(n.out, st.const_tensor_ref(n.x));
}

inline void
exec_addmm(const AddmmNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& mat1 = st.const_tensor_ref(n.mat1);
  const auto& mat2 = st.const_tensor_ref(n.mat2);

  array Y = n.bias ? addmm(
                         st.const_tensor_ref(*n.bias),
                         mat1,
                         mat2,
                         /*alpha=*/n.alpha,
                         /*beta=*/n.beta,
                         s)
                   : matmul(mat1, mat2, s);

  st.set_tensor(n.out, std::move(Y));
}

inline void
exec_item_int(const ItemIntNode& n, ExecutionState& st, StreamOrDevice) {
  // Intentional sync: item() requires a concrete scalar value for SymInt
  // shape computation, so we must force GPU evaluation here.
  auto x = st.const_tensor_ref(n.x);
  eval(x);
  int item = x.item<int>();
  st.set_value(n.out, item);
}

inline void exec_expand_dims(
    const ExpandDimsNode& n,
    ExecutionState& st,
    StreamOrDevice s) {
  st.set_tensor(n.out, expand_dims(st.const_tensor_ref(n.x), n.axis, s));
}

inline void exec_tile(const TileNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  auto reps = resolve_ints(n.reps, st);
  st.set_tensor(n.out, tile(x, reps, s));
}

// Bounds match int64 indices, the torch default, so MLX does not cast them.
// Other dtypes keep int32 bounds, since -size or size - 1 may not fit them.
inline array clamp_indices(const array& indices, int size, StreamOrDevice s) {
  const Dtype t = indices.dtype() == int64 ? int64 : int32;
  return clip(indices, array(-size, t), array(size - 1, t), s);
}

inline void exec_take_along_axis(
    const TakeAlongAxisNode& n,
    ExecutionState& st,
    StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  const int axis =
      normalize_axis(n.axis, static_cast<int>(x.ndim()), "TakeAlongAxis");
  const int size = x.shape(axis);
  const auto& indices = st.const_tensor_ref(n.indices);
  // An empty axis has no position to clamp to.
  if (size == 0 && indices.size() != 0) {
    throw std::runtime_error("TakeAlongAxis: cannot take from an empty axis");
  }
  // Clamped like ScatterNode: mlx::take_along_axis would read out of range.
  const auto clamped = clamp_indices(indices, size, s);
  st.set_tensor(n.out, take_along_axis(x, clamped, axis, s));
}

inline void exec_take(const TakeNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  int axis = normalize_axis(n.axis, static_cast<int>(x.ndim()), "Take");
  switch (n.index.kind) {
    case 0: { // literal int
      int index = normalize_axis(
          clamp_to_int32(n.index.literal), x.shape(axis), "Take");
      st.set_tensor(n.out, take(x, index, axis, s));
      break;
    }
    case 1: { // Vid (dynamic int)
      int index = normalize_axis(
          st.const_value_ref<int32_t>(n.index.vid), x.shape(axis), "Take");
      st.set_tensor(n.out, take(x, index, axis, s));
      break;
    }
    case 2: { // Tid (tensor of indices)
      const int size = x.shape(axis);
      const auto& indices = st.const_tensor_ref(n.index.tid);
      // Clamped like ScatterNode: mlx::take would read out of range. On an
      // empty axis, mlx::take itself rejects a non-empty index.
      const auto clamped = clamp_indices(indices, size, s);
      st.set_tensor(n.out, take(x, clamped, axis, s));
      break;
    }
    default:
      throw std::runtime_error(
          "TakeNode: invalid index kind: " + std::to_string(n.index.kind));
  }
}

inline void
exec_rms_norm(const RMSNormNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  std::optional<array> w = std::nullopt;
  if (n.weight) {
    w = st.const_tensor_ref(*n.weight);
  }
  st.set_tensor(n.out, fast::rms_norm(x, w, n.eps, s));
}

inline void
exec_layer_norm(const LayerNormNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);

  std::optional<array> w = std::nullopt;
  if (n.weight) {
    w = st.const_tensor_ref(*n.weight);
  }
  std::optional<array> bias = std::nullopt;
  if (n.bias) {
    bias = st.const_tensor_ref(*n.bias);
  }
  st.set_tensor(n.out, fast::layer_norm(x, w, bias, n.eps, s));
}

inline void exec_rope(const RopeNode& n, ExecutionState& st, StreamOrDevice s) {
  const array& x = st.const_tensor_ref(n.x);

  std::optional<array> freqs_arr = std::nullopt;
  if (n.freqs) {
    freqs_arr = st.const_tensor_ref(*n.freqs);
  }

  // MLX requires exactly one of base or freqs — when freqs is provided,
  // base must be nullopt.
  std::optional<float> base =
      freqs_arr ? std::nullopt : std::optional<float>(n.base);

  // MLX has two overloads: rope(..., int offset, ...) and rope(..., const
  // array& offset, ...) Call the appropriate one based on is_vid
  if (n.offset.is_vid) {
    // Scalar offset from Vid
    int offset = st.const_value_ref<int32_t>(n.offset.vid);
    st.set_tensor(
        n.out,
        fast::rope(
            x, n.dims, n.traditional, base, n.scale, offset, freqs_arr, s));
  } else {
    // Tensor offset from Tid
    const array& offset = st.const_tensor_ref(n.offset.tid);
    st.set_tensor(
        n.out,
        fast::rope(
            x, n.dims, n.traditional, base, n.scale, offset, freqs_arr, s));
  }
}

inline void exec_sdpa(const SdpaNode& n, ExecutionState& st, StreamOrDevice s) {
  array Q = st.const_tensor_ref(n.q);
  array K = st.const_tensor_ref(n.k);
  array V = st.const_tensor_ref(n.v);

  std::string mask_mode = "";
  std::optional<array> mask_arr = std::nullopt;
  std::optional<array> sinks = std::nullopt;

  if (n.mask) {
    array M = st.const_tensor_ref(*n.mask);
    // MLX's SDPA handles bool masks natively (True=attend, False=masked)
    // For non-bool masks, ensure dtype matches Q
    if (M.dtype() != bool_ && M.dtype() != Q.dtype()) {
      M = astype(M, Q.dtype(), s);
    }
    mask_arr = std::move(M);
  }
  if (n.causal) {
    mask_mode = "causal";
  }

  array out = fast::scaled_dot_product_attention(
      Q,
      K,
      V,
      static_cast<float>(n.scale),
      -1,
      mask_mode,
      mask_arr,
      sinks,
      false,
      s);
  if (n.mask) {
    const auto& M = st.const_tensor_ref(*n.mask);
    array allowed = M.dtype() == bool_
        ? M
        : not_equal(
              M, array(-std::numeric_limits<float>::infinity(), M.dtype()), s);
    array has_key = M.ndim() == 0 ? allowed : any(allowed, -1, true, s);
    // MLX can return nonzero values or NaNs for empty rows. Select, rather
    // than multiply, to preserve PyTorch's zero-row semantics in both cases.
    out = where(has_key, out, array(0, out.dtype()), s);
  }
  st.set_tensor(n.out, std::move(out));
}

// Reads a 1-D int32/int64 tensor on the host. Free for a materialized input;
// only indices computed in the graph, which can be a strided view, cost a sync.
inline std::vector<int64_t>
read_host_indices(array a, const char* op, StreamOrDevice s) {
  eval(a);
  if (!a.flags().row_contiguous) {
    a = contiguous(a, false, s);
    eval(a);
  }
  const size_t size = a.size();
  std::vector<int64_t> values(size);
  switch (a.dtype()) {
    case ::mlx::core::int32:
      std::copy(a.data<int32_t>(), a.data<int32_t>() + size, values.begin());
      break;
    case ::mlx::core::int64:
      std::copy(a.data<int64_t>(), a.data<int64_t>() + size, values.begin());
      break;
    default:
      throw std::invalid_argument(
          std::string(op) + ": indices must be int32 or int64, got " +
          ExecutionState::dtype_str(a.dtype()));
  }
  return values;
}

// The built-in chains for a GPU named `chip`: those of the sets pinned for
// it or that also run on it. Binds them, and the cache's staging face
// `staging` they need: none without the face.
inline void bind_cache_kernels(
    ExecutionState& st,
    MLXCacheStaging* staging,
    const std::vector<CacheKernelSet>& sets,
    const std::string& chip) {
  st.staging = staging;
  st.cache_kernels.clear();
  if (!staging || chip.empty()) {
    return;
  }
  for (const auto& set : sets) {
    if (set.chip == chip ||
        std::find(set.also_runs_on.begin(), set.also_runs_on.end(), chip) !=
            set.also_runs_on.end()) {
      for (const auto& k : set.chains) {
        st.cache_kernels.push_back(&k);
      }
    }
  }
}

// The chain of `kernels` that serves a staged call of q at `scale`, or null.
inline const CacheAttentionKernel* match_cache_kernel(
    const std::vector<const CacheAttentionKernel*>& kernels,
    const StagedView& view,
    const array& q,
    float scale) {
  if (q.ndim() != 4 || q.shape(0) != 1 || view.k.ndim() != 4 ||
      view.k.shape(0) != 1 || view.v.shape() != view.k.shape()) {
    return nullptr;
  }
  // Compressed storage holds codes, two to a byte. A chain over them
  // decodes K/V to q's dtype (cache_attention_compressed's reference) where
  // the cache's own attention decodes them to the cache's, so it serves only
  // a cache of q's dtype.
  const bool compressed = view.storage != 0;
  const int64_t head_dim = view.k.shape(3) * (compressed ? 2 : 1);
  for (const auto* k : kernels) {
    if (k->heads == q.shape(1) && q.shape(2) >= k->rows_lo &&
        q.shape(2) <= k->rows_hi && k->head_dim == q.shape(3) &&
        q.dtype() == resolve_dtype(k->q_dtype) && k->scale == scale &&
        k->groups == view.k.shape(1) && k->head_dim == head_dim &&
        k->window == view.window && view.k.shape(2) >= k->slots_lo &&
        view.k.shape(2) <= k->slots_hi && view.start >= k->start_lo &&
        view.start <= k->start_hi && k->kv_storage == view.storage &&
        (compressed ? view.rows_dtype == q.dtype()
                    : view.k.dtype() == resolve_dtype(k->kv_dtype)) &&
        view.v.dtype() == view.k.dtype()) {
      return k;
    }
  }
  return nullptr;
}

// The op log's line for a staged call: the call as a target's variant pins
// it, which is what the pin tool selects variants for, and the chain of
// `kernels` that serves it, if any.
inline void log_staged_call(
    const StagedView& view,
    const array& q,
    const CacheAttentionKernel* chain,
    const std::vector<const CacheAttentionKernel*>& kernels) {
  auto dims = [](const ::mlx::core::Shape& shape) {
    std::string out;
    for (size_t i = 0; i < shape.size(); ++i) {
      out += (i ? "x" : "") + std::to_string(shape[i]);
    }
    return out;
  };
  std::cout << "  cache call: q " << dims(q.shape()) << " "
            << ExecutionState::dtype_str(q.dtype()) << ", kv "
            << dims(view.k.shape()) << " "
            << ExecutionState::dtype_str(view.k.dtype()) << ", window "
            << view.window << ", start " << view.start;
  if (chain) {
    std::cout << " -> chain "
              << (std::find(kernels.begin(), kernels.end(), chain) -
                  kernels.begin())
              << " (rows " << chain->rows_lo << "-" << chain->rows_hi
              << ", slots " << chain->slots_lo << "-" << chain->slots_hi
              << ", start " << chain->start_lo << "-" << chain->start_hi
              << ")\n";
  } else {
    std::cout << " -> no chain matches; the cache's own attention\n";
  }
}

// Runs a built-in attention chain over a staged layer; the result viewed as q.
inline array run_cache_kernel(
    const CacheAttentionKernel& chain,
    const StagedView& view,
    const array& q,
    ExecutionState& st,
    StreamOrDevice s) {
  const int64_t rows = q.shape(2);
  const int64_t slots = view.k.shape(2);
  auto as = [rows, slots](const CacheKernelShape& shape) {
    const std::vector<int32_t> dims = shape(rows, slots);
    return ::mlx::core::Shape(dims.begin(), dims.end());
  };
  std::vector<std::vector<array>> outputs;
  outputs.reserve(chain.launches.size());
  for (const auto& l : chain.launches) {
    auto fn = st.cache_kernel_functions.find(&l);
    if (fn == st.cache_kernel_functions.end()) {
      std::string header;
      for (size_t i = 0; i < l.header.size(); ++i) {
        header += i ? "\n\n" : "";
        header += l.header[i];
      }
      fn = st.cache_kernel_functions
               .emplace(
                   &l,
                   ::mlx::core::fast::metal_kernel(
                       std::string(l.name),
                       l.input_names,
                       l.output_names,
                       std::string(l.source),
                       header,
                       /*ensure_row_contiguous=*/true,
                       /*atomic_outputs=*/false))
               .first;
    }
    std::vector<array> inputs;
    for (const auto& in : l.inputs) {
      const auto stored = [&](const array& a) {
        return reshape(
            in.view_dtype < 0
                ? a
                : ::mlx::core::view(a, resolve_dtype(in.view_dtype), s),
            as(in.shape),
            s);
      };
      switch (in.source) {
        case CacheKernelSource::Q:
          inputs.push_back(reshape(q, as(in.shape), s));
          break;
        case CacheKernelSource::K:
          inputs.push_back(stored(view.k));
          break;
        case CacheKernelSource::V:
          inputs.push_back(stored(view.v));
          break;
        case CacheKernelSource::KParams:
          inputs.push_back(stored(view.k_params.value()));
          break;
        case CacheKernelSource::VParams:
          inputs.push_back(stored(view.v_params.value()));
          break;
        case CacheKernelSource::Positions:
          inputs.push_back(reshape(
              arange(
                  view.start, view.start + q.shape(2), ::mlx::core::int64, s),
              as(in.shape),
              s));
          break;
        case CacheKernelSource::Output:
          inputs.push_back(reshape(
              outputs.at(static_cast<size_t>(in.launch))
                  .at(static_cast<size_t>(in.index)),
              as(in.shape),
              s));
          break;
      }
    }
    std::vector<::mlx::core::Shape> out_shapes;
    for (const auto& shape : l.output_shapes) {
      out_shapes.push_back(as(shape));
    }
    std::vector<::mlx::core::Dtype> out_dtypes;
    for (int8_t d : l.output_dtypes) {
      out_dtypes.push_back(resolve_dtype(d));
    }
    const std::array<int32_t, 3> grid = l.grid(rows, slots);
    outputs.push_back(fn->second(
        inputs,
        out_shapes,
        out_dtypes,
        {grid[0], grid[1], grid[2]},
        {l.threadgroup[0], l.threadgroup[1], l.threadgroup[2]},
        {},
        std::nullopt,
        /*verbose=*/false,
        s));
  }
  return reshape(
      outputs.at(static_cast<size_t>(chain.result_launch))
          .at(static_cast<size_t>(chain.result_index)),
      q.shape(),
      s);
}

inline void exec_update_and_attend(
    const UpdateAndAttendNode& n,
    ExecutionState& st,
    StreamOrDevice s) {
  if (!st.cache) {
    throw std::runtime_error("update_and_attend: no cache installed");
  }
  if (!n.layer_id) {
    throw std::runtime_error("update_and_attend: layer_id is not set");
  }
  if (!n.scale) {
    throw std::runtime_error("update_and_attend: scale is not set");
  }
  // The cache places the step and attends over whatever storage its layout
  // uses; the handler reads the query side off the graph.
  const array& q = st.const_tensor_ref(n.q);
  // Read positions host-side so the cache stays pure graph + integer
  // bookkeeping. Every layer of a step reads the same position
  // tensor, so evaluating it in place costs one sync for the first layer and
  // nothing for the rest.
  const std::vector<int64_t> host_positions = read_host_indices(
      st.const_tensor_ref(n.position), "update_and_attend", s);
  std::vector<int32_t> positions(host_positions.size());
  std::transform(
      host_positions.begin(),
      host_positions.end(),
      positions.begin(),
      [](int64_t p) { return static_cast<int32_t>(p); });
  const array& k = st.const_tensor_ref(n.k);
  const array& v = st.const_tensor_ref(n.v);
  const float scale = static_cast<float>(*n.scale);
  array out = [&] {
    // With built-in chains, the cache stages the write, the chain matching
    // the staged call runs over its storage (else the cache's own attention
    // over it), and the cache publishes the write, or nothing if the chain
    // throws. A cache that cannot stage the call attends as without chains.
    if (!st.cache_kernels.empty() && st.staging) {
      auto chain_attention = [&](const StagedView& view,
                                 const array& q) -> std::optional<array> {
        const CacheAttentionKernel* chain =
            match_cache_kernel(st.cache_kernels, view, q, scale);
        if (isOpLoggingEnabled()) {
          log_staged_call(view, q, chain, st.cache_kernels);
        }
        if (!chain) {
          return std::nullopt;
        }
        return run_cache_kernel(*chain, view, q, st, s);
      };
      if (auto out = st.staging->attend_staged(
              *n.layer_id, positions, q, k, v, scale, s, chain_attention)) {
        return *out;
      }
      if (isOpLoggingEnabled()) {
        std::cout << "  cache call: the cache cannot stage it; its own "
                     "attention\n";
      }
    }
    return st.cache->attend(*n.layer_id, positions, q, k, v, scale, s);
  }();
  // Honor the op's output-dtype contract (unset -> SDPA's native output).
  if (n.out_dtype) {
    out = astype(out, resolve_dtype(*n.out_dtype), s);
  }
  st.set_tensor(n.out, std::move(out));
}

inline void exec_add(const AddNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(
      n.out, add(st.const_tensor_ref(n.a), st.const_tensor_ref(n.b), s));
}

inline void
exec_add_int(const AddIntNode& n, ExecutionState& st, StreamOrDevice) {
  int64_t a = resolve_int(n.a, st);
  int64_t b = resolve_int(n.b, st);
  int64_t result = a + b;
  if (result > std::numeric_limits<int32_t>::max() ||
      result < std::numeric_limits<int32_t>::min()) {
    throw std::runtime_error("add_int: overflow");
  }
  st.set_value(n.out, static_cast<int32_t>(result));
}

inline void exec_subtract_int(
    const SubtractIntNode& n,
    ExecutionState& st,
    StreamOrDevice) {
  int64_t a = resolve_int(n.a, st);
  int64_t b = resolve_int(n.b, st);
  int64_t result = a - b;
  if (result > std::numeric_limits<int32_t>::max() ||
      result < std::numeric_limits<int32_t>::min()) {
    throw std::runtime_error("subtract_int: overflow");
  }
  st.set_value(n.out, static_cast<int32_t>(result));
}

inline void exec_multiply_int(
    const MultiplyIntNode& n,
    ExecutionState& st,
    StreamOrDevice) {
  int64_t a = resolve_int(n.a, st);
  int64_t b = resolve_int(n.b, st);
  int64_t result = a * b;
  if (result > std::numeric_limits<int32_t>::max() ||
      result < std::numeric_limits<int32_t>::min()) {
    throw std::runtime_error("multiply_int: overflow");
  }
  st.set_value(n.out, static_cast<int32_t>(result));
}

inline void exec_floor_divide_int(
    const FloorDivideIntNode& n,
    ExecutionState& st,
    StreamOrDevice) {
  int32_t a = resolve_int(n.a, st);
  int32_t b = resolve_int(n.b, st);
  if (b == 0) {
    throw std::runtime_error("floor_divide_int: division by zero");
  }
  if (a == std::numeric_limits<int32_t>::min() && b == -1) {
    throw std::runtime_error("floor_divide_int: overflow (INT32_MIN / -1)");
  }
  // Floor division for integers (Python semantics: rounds towards negative
  // infinity)
  int32_t result = a / b;
  // Adjust for floor division when signs differ and there's a remainder
  if ((a % b != 0) && ((a < 0) != (b < 0))) {
    result -= 1;
  }
  st.set_value(n.out, result);
}

inline void
exec_mod_int(const ModIntNode& n, ExecutionState& st, StreamOrDevice) {
  int32_t a = resolve_int(n.a, st);
  int32_t b = resolve_int(n.b, st);
  if (b == 0) {
    throw std::runtime_error("mod_int: division by zero");
  }
  // Python modulo semantics: result has same sign as divisor
  int32_t result = a % b;
  if ((result != 0) && ((result < 0) != (b < 0))) {
    result += b;
  }
  st.set_value(n.out, result);
}

inline void
exec_sym_size(const SymSizeNode& n, ExecutionState& st, StreamOrDevice) {
  const array& a = st.const_tensor_ref(n.a);
  int rank = static_cast<int>(a.ndim());
  int dim = n.dim;
  if (dim < 0) {
    dim += rank;
  }
  if (dim < 0 || dim >= rank) {
    throw std::out_of_range("SYM_SIZE: dim out of range");
  }
  int32_t size = static_cast<int32_t>(a.shape()[static_cast<size_t>(dim)]);
  st.set_value(n.out, size);
}

inline void
exec_multiply(const MultiplyNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(
      n.out, multiply(st.const_tensor_ref(n.a), st.const_tensor_ref(n.b), s));
}

inline void
exec_divide(const DivideNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(
      n.out, divide(st.const_tensor_ref(n.a), st.const_tensor_ref(n.b), s));
}

inline void
exec_subtract(const SubtractNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(
      n.out, subtract(st.const_tensor_ref(n.a), st.const_tensor_ref(n.b), s));
}

inline void
exec_conv1d(const Conv1DNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  const auto& w = st.const_tensor_ref(n.w);
  auto out = conv1d(x, w, n.stride, n.padding, n.dilation, n.groups, s);
  st.set_tensor(n.out, std::move(out));
}

inline void
exec_conv2d(const Conv2DNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  const auto& w = st.const_tensor_ref(n.w);

  std::pair<int, int> stride = {n.stride_h, n.stride_w};
  std::pair<int, int> padding = {n.padding_h, n.padding_w};
  std::pair<int, int> dilation = {n.dilation_h, n.dilation_w};

  auto out = conv2d(x, w, stride, padding, dilation, n.groups, s);
  st.set_tensor(n.out, std::move(out));
}

inline void
exec_conv3d(const Conv3DNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  const auto& w = st.const_tensor_ref(n.w);

  std::tuple<int, int, int> stride = {n.stride_d, n.stride_h, n.stride_w};
  std::tuple<int, int, int> padding = {n.padding_d, n.padding_h, n.padding_w};
  std::tuple<int, int, int> dilation = {
      n.dilation_d, n.dilation_h, n.dilation_w};

  auto out = conv3d(x, w, stride, padding, dilation, n.groups, s);
  st.set_tensor(n.out, std::move(out));
}

inline void exec_conv_transpose1d(
    const ConvTranspose1DNode& n,
    ExecutionState& st,
    StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  const auto& w = st.const_tensor_ref(n.w);
  auto out = conv_transpose1d(
      x, w, n.stride, n.padding, n.dilation, n.output_padding, n.groups, s);
  st.set_tensor(n.out, std::move(out));
}

inline void exec_conv_transpose2d(
    const ConvTranspose2DNode& n,
    ExecutionState& st,
    StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  const auto& w = st.const_tensor_ref(n.w);

  std::pair<int, int> stride = {n.stride_h, n.stride_w};
  std::pair<int, int> padding = {n.padding_h, n.padding_w};
  std::pair<int, int> dilation = {n.dilation_h, n.dilation_w};
  std::pair<int, int> output_padding = {n.output_padding_h, n.output_padding_w};

  auto out = conv_transpose2d(
      x, w, stride, padding, dilation, output_padding, n.groups, s);
  st.set_tensor(n.out, std::move(out));
}

inline void exec_conv_transpose3d(
    const ConvTranspose3DNode& n,
    ExecutionState& st,
    StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  const auto& w = st.const_tensor_ref(n.w);

  std::tuple<int, int, int> stride = {n.stride_d, n.stride_h, n.stride_w};
  std::tuple<int, int, int> padding = {n.padding_d, n.padding_h, n.padding_w};
  std::tuple<int, int, int> dilation = {
      n.dilation_d, n.dilation_h, n.dilation_w};
  std::tuple<int, int, int> output_padding = {
      n.output_padding_d, n.output_padding_h, n.output_padding_w};

  auto out = conv_transpose3d(
      x, w, stride, padding, dilation, output_padding, n.groups, s);
  st.set_tensor(n.out, std::move(out));
}

inline void exec_gelu(const GeluNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  if (n.approximate == "tanh") {
    st.set_tensor(n.out, gelu_tanh_impl(x, s));
  } else {
    // "none" or any other value uses exact GELU
    st.set_tensor(n.out, gelu_none_impl(x, s));
  }
}

inline void
exec_arange(const ARangeNode& n, ExecutionState& st, StreamOrDevice s) {
  // Get start, stop, step - may be literal int64 or dynamic Vid
  int start_val = resolve_int(n.start, st);
  int stop_val = resolve_int(n.stop, st);
  int step_val = resolve_int(n.step, st);

  if (step_val == 0) {
    throw std::runtime_error("arange: step must not be zero");
  }

  // Bound the output size: numel = ceil((stop - start) / step)
  int64_t range = static_cast<int64_t>(stop_val) - start_val;
  int64_t numel = 0;
  if ((range > 0 && step_val > 0) || (range < 0 && step_val < 0)) {
    numel = (range / step_val) + (range % step_val != 0 ? 1 : 0);
  }
  auto dtype = n.scalar_type.has_value() ? resolve_dtype(n.scalar_type.value())
                                         : ::mlx::core::int32;
  check_allocation_bounded(
      {static_cast<int>(std::min(
          numel, static_cast<int64_t>(std::numeric_limits<int>::max())))},
      dtype,
      "arange");

  if (n.scalar_type.has_value()) {
    st.set_tensor(n.out, arange(start_val, stop_val, step_val, dtype, s));
  } else {
    // No dtype specified - use MLX's default (infers from inputs).
    // The bounds check above conservatively assumes int32.
    st.set_tensor(n.out, arange(start_val, stop_val, step_val, s));
  }
}

inline void exec_silu(const SiluNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  if (x.dtype() == float16 || x.dtype() == bfloat16) {
    // Match eager SiLU: compute in FP32 and round once at the output.
    const auto xf = astype(x, float32, s);
    const auto denominator = add(array(1.0f), exp(negative(xf, s), s), s);
    st.set_tensor(n.out, astype(divide(xf, denominator, s), x.dtype(), s));
    return;
  }
  st.set_tensor(n.out, multiply(x, sigmoid(x, s), s));
}

inline void
exec_sigmoid(const SigmoidNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  st.set_tensor(n.out, sigmoid(x, s));
}

inline void exec_tanh(const TanhNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  st.set_tensor(n.out, tanh(x, s));
}

inline void
exec_squeeze(const SqueezeNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  const auto& dims_fb = n.dims;

  if (dims_fb.size() > 0) {
    // Squeeze specific dimensions, filtering out non-size-1 dims to match
    // PyTorch semantics where squeeze on a non-size-1 dim is a no-op.
    std::vector<int> dims;
    for (auto d : dims_fb) {
      int axis = d < 0 ? d + static_cast<int>(x.ndim()) : d;
      if (axis >= 0 && axis < static_cast<int>(x.ndim()) &&
          x.shape(axis) == 1) {
        dims.push_back(d);
      }
    }
    if (dims.size() > 0) {
      st.set_tensor(n.out, squeeze(x, dims, s));
    } else {
      st.set_tensor(n.out, x);
    }
  } else {
    // Squeeze all dimensions of size 1
    st.set_tensor(n.out, squeeze(x, s));
  }
}

inline void
exec_split(const SplitNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);

  // Resolve dynamic sizes to std::vector<int>
  std::vector<int32_t> sizes_vec = resolve_ints(n.sizes, st);

  // Get results based on split mode
  auto outs_fb = n.outs;

  if (sizes_vec.size() == 1) {
    // Single value means split_size (chunk size)
    // Compute actual sizes: e.g., dim_size=10, split_size=3 -> [3, 3, 3, 1]
    int split_size = sizes_vec[0];
    if (split_size <= 0) {
      throw std::runtime_error(
          "split: split_size must be positive, got " +
          std::to_string(split_size));
    }
    int axis = n.axis < 0 ? n.axis + static_cast<int>(x.ndim()) : n.axis;
    int dim_size = x.shape(axis);

    std::vector<int> indices;
    for (int pos = split_size; pos < dim_size; pos += split_size) {
      indices.push_back(pos);
    }

    auto results = split(x, to_shape(indices), n.axis, s);
    if (results.size() != outs_fb.size()) {
      throw std::runtime_error("Split: output count mismatch");
    }
    for (size_t i = 0; i < results.size(); ++i) {
      st.set_tensor(outs_fb[i], std::move(results[i]));
    }
  } else {
    // Multiple sizes: convert to cumulative indices for MLX
    // sizes=[10, 20, 30] -> indices=[10, 30] (split at positions 10 and 30)
    std::vector<int> indices;
    indices.reserve(sizes_vec.size() - 1);
    int64_t cumsum = 0;
    for (size_t i = 0; i < sizes_vec.size() - 1; ++i) {
      cumsum += static_cast<int64_t>(sizes_vec[i]);
      if (cumsum > std::numeric_limits<int32_t>::max() ||
          cumsum < std::numeric_limits<int32_t>::min()) {
        throw std::runtime_error("split: cumulative size overflow");
      }
      indices.push_back(static_cast<int>(cumsum));
    }
    auto results = split(x, to_shape(indices), n.axis, s);
    if (results.size() != outs_fb.size()) {
      throw std::runtime_error("Split: output count mismatch");
    }
    for (size_t i = 0; i < results.size(); ++i) {
      st.set_tensor(outs_fb[i], std::move(results[i]));
    }
  }
}

inline void
exec_rsqrt(const RsqrtNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  st.set_tensor(n.out, rsqrt(x, s));
}

inline void
exec_maximum(const MaximumNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(
      n.out, maximum(st.const_tensor_ref(n.a), st.const_tensor_ref(n.b), s));
}

inline void
exec_minimum(const MinimumNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(
      n.out, minimum(st.const_tensor_ref(n.a), st.const_tensor_ref(n.b), s));
}

inline void exec_log(const LogNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  st.set_tensor(n.out, log(x, s));
}

inline void
exec_softmax(const SoftmaxNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  st.set_tensor(n.out, softmax(x, n.axis, n.precise, s));
}

inline void exec_broadcast_to(
    const BroadcastToNode& n,
    ExecutionState& st,
    StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  auto shape_vec = resolve_ints(n.shape, st);

  // Replace -1 with actual input dimensions (PyTorch expand semantics:
  // -1 means "keep this dimension unchanged from input").
  // Dimensions are aligned from the RIGHT (broadcast semantics).
  const auto& x_shape = x.shape();
  int offset =
      static_cast<int>(shape_vec.size()) - static_cast<int>(x_shape.size());
  for (size_t i = 0; i < shape_vec.size(); i++) {
    if (shape_vec[i] == -1) {
      int input_dim = static_cast<int>(i) - offset;
      if (input_dim >= 0 && input_dim < static_cast<int>(x_shape.size())) {
        shape_vec[i] =
            static_cast<int>(x_shape[static_cast<size_t>(input_dim)]);
      }
    }
  }

  st.set_tensor(
      n.out,
      broadcast_to(
          x, ::mlx::core::Shape(shape_vec.begin(), shape_vec.end()), s));
}

inline void exec_pad(const PadNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);

  // Convert flat pad_width to vector of pairs
  std::vector<std::pair<int, int>> pad_width_pairs;
  auto pad_width_resolved = resolve_ints(n.pad_width, st);
  if (pad_width_resolved.size() % 2 != 0) {
    throw std::runtime_error(
        "pad: pad_width must have even length, got " +
        std::to_string(pad_width_resolved.size()));
  }
  for (size_t i = 0; i < pad_width_resolved.size(); i += 2) {
    pad_width_pairs.push_back(
        {pad_width_resolved[i], pad_width_resolved[i + 1]});
  }

  // MLX pad signature: pad(array, pad_width, pad_value, mode, stream)
  if (n.mode == "constant") {
    array pad_value(n.constant_value);
    st.set_tensor(n.out, pad(x, pad_width_pairs, pad_value, "constant", s));
  } else if (n.mode == "edge") {
    array pad_value(0.0f);
    st.set_tensor(n.out, pad(x, pad_width_pairs, pad_value, "edge", s));
  } else {
    throw std::runtime_error("Unsupported pad mode: " + n.mode);
  }
}

inline void
exec_where(const WhereNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& condition = st.const_tensor_ref(n.condition);
  const auto& x = st.const_tensor_ref(n.x);
  const auto& y = st.const_tensor_ref(n.y);
  st.set_tensor(n.out, where(condition, x, y, s));
}

inline void
exec_reshape(const ReshapeNode& n, ExecutionState& st, StreamOrDevice s) {
  auto new_shape = to_shape(n.shape, st);
  st.set_tensor(n.out, reshape(st.const_tensor_ref(n.x), new_shape, s));
}

inline void
exec_transpose(const TransposeNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, transpose(st.const_tensor_ref(n.x), n.perm, s));
}

inline void exec_flip(const FlipNode& n, ExecutionState& st, StreamOrDevice s) {
  std::vector<int> axes(n.axes.begin(), n.axes.end());
  st.set_tensor(n.out, flip(st.const_tensor_ref(n.x), axes, s));
}

inline void
exec_as_strided(const AsStridedNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  auto shape = to_shape(n.shape, st);
  auto resolved_strides = resolve_ints(n.strides, st);
  Strides strides(resolved_strides.begin(), resolved_strides.end());
  st.set_tensor(n.out, as_strided(x, shape, strides, n.offset, s));
}

inline void
exec_contiguous(const ContiguousNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, contiguous(st.const_tensor_ref(n.x), false, s));
}

inline void
exec_gather(const GatherNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  const int rank = static_cast<int>(x.ndim());

  if (n.indices.size() != n.axes.size()) {
    throw std::runtime_error(
        "GatherNode: indices count (" + std::to_string(n.indices.size()) +
        ") must match axes count (" + std::to_string(n.axes.size()) + ")");
  }

  if (static_cast<int>(n.slice_sizes.size()) != rank) {
    throw std::runtime_error(
        "GatherNode: slice_sizes length (" +
        std::to_string(n.slice_sizes.size()) + ") must match input ndim (" +
        std::to_string(rank) + ")");
  }

  for (auto axis : n.axes) {
    if (axis < 0 || axis >= rank) {
      throw std::runtime_error(
          "GatherNode: axis " + std::to_string(axis) +
          " out of range for input with ndim " + std::to_string(rank));
    }
    // The clamp below only keeps the start of a slice inside x, so a slice on
    // an indexed axis must have size 1, which the handler always emits.
    if (n.slice_sizes[static_cast<size_t>(axis)] != 1) {
      throw std::runtime_error(
          "GatherNode: slice size must be 1 on indexed axis " +
          std::to_string(axis));
    }
  }

  Shape slice_sizes(n.slice_sizes.begin(), n.slice_sizes.end());
  check_allocation_bounded(slice_sizes, x.dtype(), "gather");

  // Clamped like ScatterNode: mlx::gather checks each slice size against its
  // axis, but not the index values, so a bad index would read outside x. On an
  // empty indexed axis, mlx::gather itself rejects a non-empty read.
  std::vector<array> indices;
  indices.reserve(n.indices.size());
  for (size_t i = 0; i < n.indices.size(); ++i) {
    const int size = x.shape(n.axes[i]);
    indices.push_back(
        clamp_indices(st.const_tensor_ref(n.indices[i]), size, s));
  }

  st.set_tensor(n.out, gather(x, indices, n.axes, slice_sizes, s));
}

inline void exec_scatter_add(
    const ScatterAddNode& n,
    ExecutionState& st,
    StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  const int axis =
      normalize_axis(n.axis, static_cast<int>(x.ndim()), "ScatterAdd");
  const int size = x.shape(axis);
  // Clamped like ScatterNode: mlx::scatter_add_axis would write out of range.
  // It writes nothing into an empty x, so an empty axis needs no check.
  const auto indices = clamp_indices(st.const_tensor_ref(n.indices), size, s);
  const auto& updates = st.const_tensor_ref(n.updates);
  st.set_tensor(n.out, scatter_add_axis(x, indices, updates, axis, s));
}

inline void
exec_scatter(const ScatterNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  const int rank = static_cast<int>(x.ndim());

  if (n.indices.size() != n.axes.size()) {
    throw std::runtime_error(
        "ScatterNode: indices count (" + std::to_string(n.indices.size()) +
        ") must match axes count (" + std::to_string(n.axes.size()) + ")");
  }

  for (auto axis : n.axes) {
    if (axis < 0 || axis >= rank) {
      throw std::runtime_error(
          "ScatterNode: axis " + std::to_string(axis) +
          " out of range for input with ndim " + std::to_string(rank));
    }
  }

  std::vector<array> indices;
  indices.reserve(n.indices.size());
  size_t index_ndim = 0;
  for (auto tid : n.indices) {
    indices.push_back(st.const_tensor_ref(tid));
    index_ndim = std::max(index_ndim, indices.back().ndim());
  }

  // mlx::scatter checks neither the index values nor where a slice ends, and
  // either one out of range would write outside x. The handler always emits
  // a slice of size 1 on each indexed axis.
  const auto& updates = st.const_tensor_ref(n.updates);
  for (auto axis : n.axes) {
    const auto dim = index_ndim + static_cast<size_t>(axis);
    if (updates.ndim() <= dim || updates.shape()[dim] != 1) {
      throw std::runtime_error(
          "ScatterNode: updates must have size 1 on indexed axis " +
          std::to_string(axis));
    }
  }
  // Clamped on the device: a host range check has to wait for indices that
  // are computed on the device, which made a MoE block several times slower.
  for (size_t i = 0; i < indices.size(); ++i) {
    const int size = x.shape(n.axes[i]);
    if (size == 0) {
      // x is empty, so there is nowhere to write.
      st.set_tensor(n.out, x);
      return;
    }
    indices[i] = clamp_indices(indices[i], size, s);
  }

  if (n.reduce == "none") {
    st.set_tensor(n.out, scatter(x, indices, updates, n.axes, s));
  } else if (n.reduce == "sum") {
    st.set_tensor(n.out, scatter_add(x, indices, updates, n.axes, s));
  } else {
    throw std::runtime_error("ScatterNode: unsupported reduce: " + n.reduce);
  }
}

inline void
exec_slice(const SliceNode& n, ExecutionState& st, StreamOrDevice s) {
  const array& x = st.const_tensor_ref(n.x);
  const int rank = static_cast<int>(x.ndim());

  int axis = normalize_axis(resolve_int(n.axis, st), rank, "Slice");
  int start = resolve_int(n.start, st);
  int stop = resolve_int(n.stop, st);

  std::vector<int> vstart(static_cast<size_t>(rank), 0);
  std::vector<int> vstop;
  vstop.reserve(static_cast<size_t>(rank));
  auto sh = x.shape();
  for (size_t i = 0; i < static_cast<size_t>(rank); ++i) {
    vstop.push_back(static_cast<int>(sh[i]));
  }

  if (n.step == 0) {
    throw std::invalid_argument("Slice: step must not be 0");
  }

  vstart[static_cast<size_t>(axis)] = start;
  vstop[static_cast<size_t>(axis)] = stop;

  std::vector<int> vstrides(static_cast<size_t>(rank), 1);
  vstrides[static_cast<size_t>(axis)] = n.step;
  st.set_tensor(
      n.out,
      slice(x, to_shape(vstart), to_shape(vstop), to_shape(vstrides), s));
}

inline void
exec_astype(const AsTypeNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(
      n.out, astype(st.const_tensor_ref(n.x), resolve_dtype(n.scalar_type), s));
}

inline void exec_quantized_matmul(
    const QuantizedMatmulNode& n,
    ExecutionState& st,
    StreamOrDevice s) {
  array X = st.const_tensor_ref(n.x);
  array Wq = st.const_tensor_ref(n.w);
  array Sc = st.const_tensor_ref(n.scales);

  std::optional<array> Qb = std::nullopt;
  if (n.biases.has_value()) {
    Qb = st.const_tensor_ref(*n.biases);
  }

  array Y = quantized_matmul(
      X, Wq, Sc, Qb, n.transpose, n.group_size, n.bits, n.mode, s);

  st.set_tensor(n.out, std::move(Y));
}

inline void
exec_gather_mm(const GatherMmNode& n, ExecutionState& st, StreamOrDevice s) {
  array A = st.const_tensor_ref(n.a);
  array B = st.const_tensor_ref(n.b);

  std::optional<array> lhs_idx = std::nullopt;
  if (n.lhs_indices.has_value()) {
    lhs_idx = st.const_tensor_ref(*n.lhs_indices);
  }
  std::optional<array> rhs_idx = std::nullopt;
  if (n.rhs_indices.has_value()) {
    rhs_idx = st.const_tensor_ref(*n.rhs_indices);
  }

  bool sorted = n.sorted_indices_flag.has_value()
      ? (resolve_int(*n.sorted_indices_flag, st) != 0)
      : n.sorted_indices;
  array Y = gather_mm(A, B, lhs_idx, rhs_idx, sorted, s);
  st.set_tensor(n.out, std::move(Y));
}

inline void
exec_gather_qmm(const GatherQmmNode& n, ExecutionState& st, StreamOrDevice s) {
  array X = st.const_tensor_ref(n.x);
  array Wq = st.const_tensor_ref(n.w);
  array Sc = st.const_tensor_ref(n.scales);

  std::optional<array> Qb = std::nullopt;
  if (n.biases.has_value()) {
    Qb = st.const_tensor_ref(*n.biases);
  }
  std::optional<array> lhs_idx = std::nullopt;
  if (n.lhs_indices.has_value()) {
    lhs_idx = st.const_tensor_ref(*n.lhs_indices);
  }
  std::optional<array> rhs_idx = std::nullopt;
  if (n.rhs_indices.has_value()) {
    rhs_idx = st.const_tensor_ref(*n.rhs_indices);
  }

  bool sorted = n.sorted_indices_flag.has_value()
      ? (resolve_int(*n.sorted_indices_flag, st) != 0)
      : n.sorted_indices;
  array Y = gather_qmm(
      X,
      Wq,
      Sc,
      Qb,
      lhs_idx,
      rhs_idx,
      n.transpose,
      n.group_size,
      n.bits,
      n.mode,
      std::nullopt,
      sorted,
      s);
  st.set_tensor(n.out, std::move(Y));
}

// What metal_kernel() reads from a node, plus the ordered template argument
// names.
inline std::string metal_kernel_key(const MetalKernelNode& n) {
  std::string key;
  auto add = [&key](std::string_view s) {
    key += std::to_string(s.size());
    key += ':';
    key += s;
  };
  add(n.name);
  for (const auto* names :
       {&n.input_names, &n.output_names, &n.template_arg_names}) {
    key += std::to_string(names->size());
    key += ';';
    for (const auto& name : *names) {
      add(name);
    }
  }
  add(n.source ? std::string_view(*n.source) : std::string_view());
  add(n.header ? std::string_view(*n.header) : std::string_view());
  key += n.ensure_row_contiguous ? '1' : '0';
  key += n.atomic_outputs ? '1' : '0';
  return key;
}

inline void exec_metal_kernel(
    const MetalKernelNode& n,
    ExecutionState& st,
    StreamOrDevice s) {
#ifndef ET_MLX_ALLOW_CUSTOM_KERNEL_EXECUTION
  throw std::runtime_error(
      "MetalKernelNode: custom kernel execution is disabled. "
      "Rebuild with -DET_MLX_ALLOW_CUSTOM_KERNEL_EXECUTION to enable. "
      "WARNING: enabling this allows .pte files to execute arbitrary GPU code.");
#else

  // Validate parallel array lengths
  if (n.input_names.size() != n.inputs.size()) {
    throw std::runtime_error(
        "MetalKernelNode: input_names length (" +
        std::to_string(n.input_names.size()) + ") must match inputs length (" +
        std::to_string(n.inputs.size()) + ")");
  }
  if (n.output_names.size() != n.outputs.size()) {
    throw std::runtime_error(
        "MetalKernelNode: output_names length (" +
        std::to_string(n.output_names.size()) +
        ") must match outputs length (" + std::to_string(n.outputs.size()) +
        ")");
  }
  if (n.outputs.empty()) {
    throw std::runtime_error("MetalKernelNode: outputs must not be empty");
  }
  if (n.inputs.empty()) {
    throw std::runtime_error("MetalKernelNode: inputs must not be empty");
  }
  if (n.output_shape_lengths.size() != n.outputs.size()) {
    throw std::runtime_error(
        "MetalKernelNode: output_shape_lengths length (" +
        std::to_string(n.output_shape_lengths.size()) +
        ") must match outputs length (" + std::to_string(n.outputs.size()) +
        ")");
  }
  if (n.output_dtypes.size() != n.outputs.size()) {
    throw std::runtime_error(
        "MetalKernelNode: output_dtypes length (" +
        std::to_string(n.output_dtypes.size()) +
        ") must match outputs length (" + std::to_string(n.outputs.size()) +
        ")");
  }

  // Validate output_shapes_flat length matches sum of output_shape_lengths
  size_t expected_flat_len = 0;
  for (int32_t len : n.output_shape_lengths) {
    if (len < 0) {
      throw std::runtime_error(
          "MetalKernelNode: output_shape_lengths contains negative value " +
          std::to_string(len));
    }
    expected_flat_len += static_cast<size_t>(len);
  }
  if (n.output_shapes_flat.size() != expected_flat_len) {
    throw std::runtime_error(
        "MetalKernelNode: output_shapes_flat length (" +
        std::to_string(n.output_shapes_flat.size()) +
        ") must equal sum of output_shape_lengths (" +
        std::to_string(expected_flat_len) + ")");
  }

  // Validate template arg parallel arrays
  if (n.template_arg_kinds.size() != n.template_arg_names.size() ||
      n.template_arg_values.size() != n.template_arg_names.size()) {
    throw std::runtime_error(
        "MetalKernelNode: template_arg_names/kinds/values must have same length (" +
        std::to_string(n.template_arg_names.size()) + "/" +
        std::to_string(n.template_arg_kinds.size()) + "/" +
        std::to_string(n.template_arg_values.size()) + ")");
  }

  auto node_it = st.metal_kernel_of_node.find(&n);
  if (node_it == st.metal_kernel_of_node.end()) {
    auto key = metal_kernel_key(n);
    auto it = st.metal_kernels.find(key);
    if (it == st.metal_kernels.end()) {
      it = st.metal_kernels
               .emplace(
                   std::move(key),
                   ::mlx::core::fast::metal_kernel(
                       n.name,
                       n.input_names,
                       n.output_names,
                       n.source ? *n.source : std::string{},
                       n.header ? *n.header : std::string{},
                       n.ensure_row_contiguous,
                       n.atomic_outputs))
               .first;
    }
    node_it = st.metal_kernel_of_node.emplace(&n, &it->second).first;
  }
  const auto& kernel_fn = *node_it->second;

  // Resolve inputs
  std::vector<array> inputs;
  inputs.reserve(n.inputs.size());
  for (const auto& tid : n.inputs) {
    inputs.push_back(st.const_tensor_ref(tid));
  }

  // Resolve grid and threadgroup (IntOrVid → int)
  auto grid_ints = resolve_ints(n.grid, st);
  auto tg_ints = resolve_ints(n.threadgroup, st);
  if (grid_ints.size() != 3) {
    throw std::runtime_error(
        "MetalKernelNode: grid must have exactly 3 elements, got " +
        std::to_string(grid_ints.size()));
  }
  if (tg_ints.size() != 3) {
    throw std::runtime_error(
        "MetalKernelNode: threadgroup must have exactly 3 elements, got " +
        std::to_string(tg_ints.size()));
  }
  std::tuple<int, int, int> grid{grid_ints[0], grid_ints[1], grid_ints[2]};
  std::tuple<int, int, int> threadgroup{tg_ints[0], tg_ints[1], tg_ints[2]};

  // Resolve output shapes from flattened representation (lengths already
  // validated)
  std::vector<::mlx::core::Shape> output_shapes;
  size_t flat_offset = 0;
  for (int32_t len : n.output_shape_lengths) {
    ::mlx::core::Shape shape;
    for (int32_t j = 0; j < len; ++j) {
      shape.push_back(resolve_int(n.output_shapes_flat[flat_offset++], st));
    }
    output_shapes.push_back(std::move(shape));
  }

  // Resolve output dtypes
  std::vector<::mlx::core::Dtype> output_dtypes;
  for (int32_t d : n.output_dtypes) {
    output_dtypes.push_back(resolve_dtype(static_cast<int8_t>(d)));
  }

  // Resolve template args from parallel arrays (lengths already validated)
  std::vector<std::pair<std::string, ::mlx::core::fast::TemplateArg>>
      template_args;
  for (size_t i = 0; i < n.template_arg_names.size(); ++i) {
    int32_t kind = n.template_arg_kinds[i];
    int32_t value = n.template_arg_values[i];
    ::mlx::core::fast::TemplateArg arg;
    if (kind == 0) {
      arg = value; // int
    } else if (kind == 1) {
      arg = static_cast<bool>(value); // bool
    } else {
      arg = resolve_dtype(static_cast<int8_t>(value)); // Dtype
    }
    template_args.push_back({n.template_arg_names[i], std::move(arg)});
  }

  // Invoke the kernel
  auto results = kernel_fn(
      inputs,
      output_shapes,
      output_dtypes,
      grid,
      threadgroup,
      template_args,
      n.init_value,
      /*verbose=*/false,
      s);

  // Store outputs
  for (size_t i = 0; i < results.size() && i < n.outputs.size(); ++i) {
    st.set_tensor(n.outputs[i], std::move(results[i]));
  }

#endif // ET_MLX_ALLOW_CUSTOM_KERNEL_EXECUTION
}

inline void exec_concatenate(
    const ConcatenateNode& n,
    ExecutionState& st,
    StreamOrDevice s) {
  auto tensors_fb = n.tensors;
  std::vector<array> tensors;
  for (auto tid : tensors_fb) {
    tensors.push_back(st.const_tensor_ref(tid));
  }
  st.set_tensor(n.out, concatenate(tensors, n.axis, s));
}

inline void exec_full(const FullNode& n, ExecutionState& st, StreamOrDevice s) {
  auto shape = to_shape(n.shape, st);
  auto dtype = resolve_dtype(n.scalar_type);
  check_allocation_bounded(shape, dtype, "full");
  st.set_tensor(n.out, full(shape, resolve_fill(n.v, dtype, st), dtype, s));
}

inline void
exec_full_like(const FullLikeNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  // Use input dtype if not specified
  auto dtype = n.scalar_type.has_value() ? resolve_dtype(n.scalar_type.value())
                                         : x.dtype();
  st.set_tensor(n.out, full_like(x, resolve_fill(n.v, dtype, st), dtype, s));
}

inline void exec_slice_update(
    const SliceUpdateNode& n,
    ExecutionState& st,
    StreamOrDevice s) {
  // When out == dst, use direct assignment to preserve MLX buffer donation.
  // TODO: I'm not sure if this is needed as a special case since the standard
  // st.set_tensor does a std::move. Keeping for now, but should investigate and
  // possibly remove in future.
  const bool in_place = (n.out.idx == n.dst.idx);
  // Only the in-place form writes dst. Otherwise dst may be a constant.
  const array& dst = st.const_tensor_ref(n.dst);
  const array& upd = st.const_tensor_ref(n.update);

  const int rank = static_cast<int>(dst.ndim());

  int axis = normalize_axis(resolve_int(n.axis, st), rank, "SliceUpdate");
  int start = resolve_int(n.start, st);
  int stop = resolve_int(n.stop, st);

  std::vector<int> vstart(static_cast<size_t>(rank), 0);
  std::vector<int> vstop;
  vstop.reserve(static_cast<size_t>(rank));
  auto sh = dst.shape();
  for (size_t i = 0; i < static_cast<size_t>(rank); ++i) {
    vstop.push_back(static_cast<int>(sh[i]));
  }

  const int dst_dim = vstop[static_cast<size_t>(axis)];

  if (start < 0)
    start += dst_dim;
  start = std::max(0, std::min(start, dst_dim));
  if (stop < 0)
    stop += dst_dim;
  stop = std::max(0, std::min(stop, dst_dim));

  vstart[static_cast<size_t>(axis)] = start;
  vstop[static_cast<size_t>(axis)] = stop;

  std::vector<int> vstrides(static_cast<size_t>(rank), 1);
  if (n.step < 1) {
    throw std::invalid_argument(
        "SliceUpdate: step must be >= 1, got " + std::to_string(n.step) + "");
  }
  vstrides[static_cast<size_t>(axis)] = n.step;

  if (in_place) {
    if (start == stop) {
      return;
    }
    if (n.step == 1) {
      st.tensor_ref(n.dst) =
          slice_update(dst, upd, to_shape(vstart), to_shape(vstop), s);
    } else {
      st.tensor_ref(n.dst) = slice_update(
          dst, upd, to_shape(vstart), to_shape(vstop), to_shape(vstrides), s);
    }

  } else {
    if (start == stop) {
      st.set_tensor(n.out, dst);
      return;
    }
    if (n.step == 1) {
      st.set_tensor(
          n.out, slice_update(dst, upd, to_shape(vstart), to_shape(vstop), s));
    } else {
      st.set_tensor(
          n.out,
          slice_update(
              dst,
              upd,
              to_shape(vstart),
              to_shape(vstop),
              to_shape(vstrides),
              s));
    }
  }
}

// Helper: finds next contiguous run in indices starting at offset
// Returns (dst_start, dst_stop, upd_start, upd_stop) for the run
// Returns (0, 0, 0, 0) when no more runs
inline std::tuple<int, int, int, int> next_contiguous_run(
    const std::vector<int32_t>& indices,
    size_t offset) {
  if (offset >= indices.size())
    return {0, 0, 0, 0};

  int dst_start = indices[offset];
  int upd_start = static_cast<int>(offset);
  size_t len = 1;
  while (offset + len < indices.size() &&
         len < static_cast<size_t>(std::numeric_limits<int>::max()) &&
         indices[offset + len] == dst_start + static_cast<int>(len)) {
    ++len;
  }
  int dst_stop = dst_start + static_cast<int>(len);
  int upd_stop = upd_start + static_cast<int>(len);
  return {dst_start, dst_stop, upd_start, upd_stop};
}

// Copies update tensor into dst at positions specified by 1D indices along axis
// Optimizes into slice_update calls for contiguous runs
inline void
exec_index_copy(const IndexCopyNode& n, ExecutionState& st, StreamOrDevice s) {
  // When out == dst, use direct assignment to preserve MLX buffer donation.
  // Only then is dst written, so a functional update may read a constant.
  const bool in_place = (n.out.idx == n.dst.idx);
  const array& dst =
      in_place ? st.tensor_ref(n.dst) : st.const_tensor_ref(n.dst);
  const array& upd = st.const_tensor_ref(n.update);
  const array& indices = st.const_tensor_ref(n.indices);
  if (indices.ndim() != 1) {
    throw std::invalid_argument("IndexCopyNode: indices must be 1D");
  }
  const int rank = static_cast<int>(dst.ndim());
  int axis = normalize_axis(n.axis, rank, "IndexCopyNode");
  const size_t uaxis = static_cast<size_t>(axis);
  const int dst_dim = static_cast<int>(dst.shape()[uaxis]);

  // Like ATen, negative indices are rejected rather than wrapped. Export
  // accepts int32 indices too.
  const std::vector<int64_t> host_indices =
      read_host_indices(indices, "IndexCopyNode", s);
  std::vector<int32_t> idx_vec(host_indices.size());
  for (size_t i = 0; i < host_indices.size(); ++i) {
    const int64_t idx = host_indices[i];
    if (idx < 0 || idx >= dst_dim) {
      throw std::out_of_range(
          "index_copy: index " + std::to_string(idx) +
          " is out of bounds for dimension " + std::to_string(axis) +
          " with size " + std::to_string(dst_dim));
    }
    if (idx > std::numeric_limits<int32_t>::max()) {
      throw std::out_of_range(
          "IndexCopyNode: index " + std::to_string(idx) +
          " exceeds int32 range");
    }
    idx_vec[i] = static_cast<int>(idx);
  }

  // TODO: I'm not sure the in-place case is needed as a special case since the
  // standard st.set_tensor does a std::move. Keeping for now, but should
  // investigate and possibly remove in future.

  if (idx_vec.empty()) {
    if (!in_place) {
      st.set_tensor(n.out, dst);
    }
    return;
  }

  // Build base start/stop vectors for slice_update
  const size_t urank = static_cast<size_t>(rank);
  std::vector<int> dst_vstart(urank, 0);
  std::vector<int> dst_vstop;
  dst_vstop.reserve(urank);
  auto sh = dst.shape();
  for (size_t i = 0; i < urank; ++i) {
    dst_vstop.push_back(static_cast<int>(sh[i]));
  }

  std::vector<int> upd_vstart(urank, 0);
  std::vector<int> upd_vstop;
  upd_vstop.reserve(urank);
  auto upd_sh = upd.shape();
  for (size_t i = 0; i < urank; ++i) {
    upd_vstop.push_back(static_cast<int>(upd_sh[i]));
  }

  array result = dst; // copy of dst to accumulate into

  // Process contiguous runs
  size_t offset = 0;
  while (offset < idx_vec.size()) {
    auto [dst_start, dst_stop, upd_start, upd_stop] =
        next_contiguous_run(idx_vec, offset);

    // Set axis range for dst
    dst_vstart[uaxis] = dst_start;
    dst_vstop[uaxis] = dst_stop;

    // Set axis range for upd slice
    upd_vstart[uaxis] = upd_start;
    upd_vstop[uaxis] = upd_stop;

    // Slice update - skip slicing if using entire update tensor
    array upd_slice =
        (upd_start == 0 && upd_stop == static_cast<int>(upd_sh[uaxis]))
        ? upd
        : slice(upd, to_shape(upd_vstart), to_shape(upd_vstop), s);

    if (in_place) {
      array& target = st.tensor_ref(n.dst);
      target = slice_update(
          target, upd_slice, to_shape(dst_vstart), to_shape(dst_vstop), s);
    } else {
      result = slice_update(
          result, upd_slice, to_shape(dst_vstart), to_shape(dst_vstop), s);
    }

    offset = static_cast<size_t>(upd_stop);
  }

  if (!in_place) {
    st.set_tensor(n.out, result);
  }
}

inline void
exec_dequantize(const DequantizeNode& n, ExecutionState& st, StreamOrDevice s) {
  array Wq = st.const_tensor_ref(n.w);
  array Sc = st.const_tensor_ref(n.scales);

  std::optional<array> Qb = std::nullopt;
  if (n.biases) {
    Qb = st.const_tensor_ref(*n.biases);
  }

  std::optional<array> global_scale = std::nullopt;
  if (n.global_scale) {
    global_scale = st.const_tensor_ref(*n.global_scale);
  }

  std::optional<Dtype> dtype = std::nullopt;
  if (n.dtype) {
    dtype = resolve_dtype(*n.dtype);
  }

  array Y = dequantize(
      Wq, Sc, Qb, n.group_size, n.bits, n.mode, global_scale, dtype, s);

  st.set_tensor(n.out, std::move(Y));
}

inline void exec_less(const LessNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(
      n.out, less(st.const_tensor_ref(n.a), st.const_tensor_ref(n.b), s));
}

inline void
exec_less_equal(const LessEqualNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(
      n.out, less_equal(st.const_tensor_ref(n.a), st.const_tensor_ref(n.b), s));
}

inline void
exec_greater(const GreaterNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(
      n.out, greater(st.const_tensor_ref(n.a), st.const_tensor_ref(n.b), s));
}

inline void exec_greater_equal(
    const GreaterEqualNode& n,
    ExecutionState& st,
    StreamOrDevice s) {
  st.set_tensor(
      n.out,
      greater_equal(st.const_tensor_ref(n.a), st.const_tensor_ref(n.b), s));
}

inline void
exec_equal(const EqualNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(
      n.out, equal(st.const_tensor_ref(n.a), st.const_tensor_ref(n.b), s));
}

inline void
exec_not_equal(const NotEqualNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(
      n.out, not_equal(st.const_tensor_ref(n.a), st.const_tensor_ref(n.b), s));
}

inline void exec_logical_not(
    const LogicalNotNode& n,
    ExecutionState& st,
    StreamOrDevice s) {
  st.set_tensor(n.out, logical_not(st.const_tensor_ref(n.x), s));
}

inline void exec_bitwise_invert(
    const BitwiseInvertNode& n,
    ExecutionState& st,
    StreamOrDevice s) {
  st.set_tensor(n.out, bitwise_invert(st.const_tensor_ref(n.x), s));
}

inline void exec_logical_and(
    const LogicalAndNode& n,
    ExecutionState& st,
    StreamOrDevice s) {
  st.set_tensor(
      n.out,
      logical_and(st.const_tensor_ref(n.a), st.const_tensor_ref(n.b), s));
}

inline void
exec_logical_or(const LogicalOrNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(
      n.out, logical_or(st.const_tensor_ref(n.a), st.const_tensor_ref(n.b), s));
}

inline void exec_bitwise_and(
    const BitwiseAndNode& n,
    ExecutionState& st,
    StreamOrDevice s) {
  st.set_tensor(
      n.out,
      bitwise_and(st.const_tensor_ref(n.a), st.const_tensor_ref(n.b), s));
}

inline void
exec_bitwise_or(const BitwiseOrNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(
      n.out, bitwise_or(st.const_tensor_ref(n.a), st.const_tensor_ref(n.b), s));
}

inline void exec_bitwise_xor(
    const BitwiseXorNode& n,
    ExecutionState& st,
    StreamOrDevice s) {
  st.set_tensor(
      n.out,
      bitwise_xor(st.const_tensor_ref(n.a), st.const_tensor_ref(n.b), s));
}

inline void exec_tri(const TriNode& n, ExecutionState& st, StreamOrDevice s) {
  int rows = resolve_int(n.n, st);
  int cols = resolve_int(n.m, st);
  auto dtype = resolve_dtype(n.scalar_type);
  check_allocation_bounded({rows, cols}, dtype, "tri");
  st.set_tensor(n.out, tri(rows, cols, n.k, dtype, s));
}

inline void exec_tril(const TrilNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  st.set_tensor(n.out, tril(x, n.k, s));
}

inline void exec_triu(const TriuNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  st.set_tensor(n.out, triu(x, n.k, s));
}

inline void
exec_floor(const FloorNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, floor(st.const_tensor_ref(n.x), s));
}

inline void exec_ceil(const CeilNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, ceil(st.const_tensor_ref(n.x), s));
}

inline void
exec_trunc(const TruncNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, trunc(st.const_tensor_ref(n.x), s));
}

inline void
exec_square(const SquareNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, square(st.const_tensor_ref(n.x), s));
}

inline void exec_exp(const ExpNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, exp(st.const_tensor_ref(n.x), s));
}

inline void exec_sin(const SinNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, sin(st.const_tensor_ref(n.x), s));
}

inline void exec_cos(const CosNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, cos(st.const_tensor_ref(n.x), s));
}

inline void exec_tan(const TanNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, tan(st.const_tensor_ref(n.x), s));
}

inline void
exec_arcsin(const ArcsinNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, arcsin(st.const_tensor_ref(n.x), s));
}

inline void
exec_arccos(const ArccosNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, arccos(st.const_tensor_ref(n.x), s));
}

inline void
exec_arctan(const ArctanNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, arctan(st.const_tensor_ref(n.x), s));
}

inline void exec_sinh(const SinhNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, sinh(st.const_tensor_ref(n.x), s));
}

inline void exec_cosh(const CoshNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, cosh(st.const_tensor_ref(n.x), s));
}

inline void
exec_arcsinh(const ArcsinhNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, arcsinh(st.const_tensor_ref(n.x), s));
}

inline void
exec_arccosh(const ArccoshNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, arccosh(st.const_tensor_ref(n.x), s));
}

inline void
exec_arctanh(const ArctanhNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, arctanh(st.const_tensor_ref(n.x), s));
}

inline void exec_log2(const Log2Node& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, log2(st.const_tensor_ref(n.x), s));
}

inline void
exec_log10(const Log10Node& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, log10(st.const_tensor_ref(n.x), s));
}

inline void
exec_log1p(const Log1pNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, log1p(st.const_tensor_ref(n.x), s));
}

inline void exec_erf(const ErfNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, erf(st.const_tensor_ref(n.x), s));
}

inline void
exec_expm1(const Expm1Node& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, expm1(st.const_tensor_ref(n.x), s));
}

inline void
exec_round(const RoundNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, round(st.const_tensor_ref(n.x), n.decimals, s));
}

inline void
exec_reciprocal(const ReciprocalNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, reciprocal(st.const_tensor_ref(n.x), s));
}

inline void exec_sqrt(const SqrtNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, sqrt(st.const_tensor_ref(n.x), s));
}

inline void exec_abs(const AbsNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, abs(st.const_tensor_ref(n.x), s));
}

inline void exec_neg(const NegNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, negative(st.const_tensor_ref(n.x), s));
}

inline void
exec_atan2(const Atan2Node& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(
      n.out, arctan2(st.const_tensor_ref(n.a), st.const_tensor_ref(n.b), s));
}

inline void
exec_logaddexp(const LogAddExpNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(
      n.out, logaddexp(st.const_tensor_ref(n.a), st.const_tensor_ref(n.b), s));
}

inline void exec_floor_divide(
    const FloorDivideNode& n,
    ExecutionState& st,
    StreamOrDevice s) {
  const array& a = st.const_tensor_ref(n.a);
  const array& b = st.const_tensor_ref(n.b);

  if (!issubdtype(a.dtype(), inexact)) {
    // mlx::floor_divide for integer types uses C++ truncation toward zero,
    // but PyTorch floor_divide floors toward negative infinity.
    // Adjust: floor_div(a, b) = trunc_div(a, b) - ((a % b != 0) & (sign(a) !=
    // sign(b)))
    auto quot = divide(a, b, s);
    auto rem = remainder(a, b, s);
    auto zero = array(0, a.dtype());
    auto has_rem = not_equal(rem, zero, s);
    auto a_neg = less(a, zero, s);
    auto b_neg = less(b, zero, s);
    auto signs_differ = not_equal(a_neg, b_neg, s);
    auto adjust = logical_and(has_rem, signs_differ, s);
    st.set_tensor(n.out, subtract(quot, astype(adjust, a.dtype(), s), s));
  } else {
    st.set_tensor(n.out, floor_divide(a, b, s));
  }
}

inline void
exec_remainder(const RemainderNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(
      n.out, remainder(st.const_tensor_ref(n.a), st.const_tensor_ref(n.b), s));
}

inline void
exec_power(const PowerNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(
      n.out, power(st.const_tensor_ref(n.a), st.const_tensor_ref(n.b), s));
}

inline void
exec_logsumexp(const LogSumExpNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  std::vector<int> axes(n.axes.begin(), n.axes.end());
  st.set_tensor(n.out, logsumexp(x, axes, n.keepdims, s));
}

inline void exec_sum(const SumNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  std::vector<int> axes(n.axes.begin(), n.axes.end());
  if (axes.empty()) {
    st.set_tensor(n.out, sum(x, n.keepdims, s));
  } else {
    st.set_tensor(n.out, sum(x, axes, n.keepdims, s));
  }
}

inline void exec_mean(const MeanNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  const bool promote = x.dtype() == float16 || x.dtype() == bfloat16;
  if (n.axes.size() == 1 && (promote || x.dtype() == float32)) {
    const int axis =
        normalize_axis(n.axes.front(), static_cast<int>(x.ndim()), "mean");
    if (x.shape(axis) == 1) {
      // A floating-point singleton mean can use the input storage directly.
      st.set_tensor(n.out, n.keepdims ? x : squeeze(x, axis, s));
      return;
    }
  }
  // MLX sums in the input dtype. Match eager by rounding only the final mean.
  const auto input = promote ? astype(x, float32, s) : x;
  std::vector<int> axes(n.axes.begin(), n.axes.end());
  auto out = axes.empty() ? mean(input, n.keepdims, s)
                          : mean(input, axes, n.keepdims, s);
  if (promote) {
    out = astype(out, x.dtype(), s);
  }
  st.set_tensor(n.out, std::move(out));
}

inline void exec_var(const VarNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  std::vector<int> axes(n.axes.begin(), n.axes.end());
  if (axes.empty()) {
    st.set_tensor(n.out, var(x, n.keepdims, n.ddof, s));
  } else {
    st.set_tensor(n.out, var(x, axes, n.keepdims, n.ddof, s));
  }
}

inline void exec_std(const StdNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  std::vector<int> axes(n.axes.begin(), n.axes.end());
  if (axes.empty()) {
    st.set_tensor(n.out, ::mlx::core::std(x, n.keepdims, n.ddof, s));
  } else {
    st.set_tensor(n.out, ::mlx::core::std(x, axes, n.keepdims, n.ddof, s));
  }
}

inline void exec_prod(const ProdNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  std::vector<int> axes(n.axes.begin(), n.axes.end());
  if (axes.empty()) {
    st.set_tensor(n.out, prod(x, n.keepdims, s));
  } else {
    st.set_tensor(n.out, prod(x, axes, n.keepdims, s));
  }
}

inline void exec_max(const MaxNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  std::vector<int> axes(n.axes.begin(), n.axes.end());
  if (axes.empty()) {
    st.set_tensor(n.out, max(x, n.keepdims, s));
  } else {
    st.set_tensor(n.out, max(x, axes, n.keepdims, s));
  }
}

inline void exec_min(const MinNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  std::vector<int> axes(n.axes.begin(), n.axes.end());
  if (axes.empty()) {
    st.set_tensor(n.out, min(x, n.keepdims, s));
  } else {
    st.set_tensor(n.out, min(x, axes, n.keepdims, s));
  }
}

// MLX's argmax and argmin reject any empty input, but eager returns an empty
// result unless the reduced axis itself is empty.
inline std::optional<array> empty_arg_reduce(
    const array& x,
    int axis,
    bool keepdims,
    const char* op_name,
    StreamOrDevice s) {
  if (x.size() != 0) {
    return std::nullopt;
  }
  axis = normalize_axis(axis, static_cast<int>(x.ndim()), op_name);
  if (x.shape(axis) == 0) {
    return std::nullopt;
  }
  auto shape = x.shape();
  if (keepdims) {
    shape[static_cast<size_t>(axis)] = 1;
  } else {
    shape.erase(shape.begin() + axis);
  }
  return zeros(shape, uint32, s);
}

inline void
exec_argmax(const ArgmaxNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  auto empty = empty_arg_reduce(x, n.axis, n.keepdims, "Argmax", s);
  st.set_tensor(n.out, empty ? *empty : argmax(x, n.axis, n.keepdims, s));
}

inline void exec_random_bits(
    const RandomBitsNode& n,
    ExecutionState& st,
    StreamOrDevice s) {
  // random::bits supports width (bytes/element) in {1, 2, 4} ->
  // uint8/uint16/uint32.
  if (n.width != 1 && n.width != 2 && n.width != 4) {
    throw std::runtime_error("random_bits: width must be 1, 2, or 4");
  }
  auto shape = to_shape(n.shape, st);
  // uint32 (4 bytes, the widest supported) is a safe upper bound for the guard.
  check_allocation_bounded(shape, uint32, "random_bits");
  std::optional<array> key = std::nullopt;
  if (n.seed.has_value()) {
    key = random::key(
        static_cast<uint64_t>(st.const_value_ref<int32_t>(n.seed.value())));
  }
  st.set_tensor(n.out, random::bits(shape, n.width, key, s));
}

inline void
exec_argmin(const ArgminNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  auto empty = empty_arg_reduce(x, n.axis, n.keepdims, "Argmin", s);
  st.set_tensor(n.out, empty ? *empty : argmin(x, n.axis, n.keepdims, s));
}

inline void
exec_median(const MedianNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  std::vector<int> axes(n.axes.begin(), n.axes.end());
  if (axes.empty()) {
    st.set_tensor(n.out, median(x, n.keepdims, s));
  } else {
    st.set_tensor(n.out, median(x, axes, n.keepdims, s));
  }
}

inline void exec_clip(const ClipNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  std::optional<array> a_min = n.a_min
      ? std::optional<array>(st.const_tensor_ref(*n.a_min))
      : std::nullopt;
  std::optional<array> a_max = n.a_max
      ? std::optional<array>(st.const_tensor_ref(*n.a_max))
      : std::nullopt;
  st.set_tensor(n.out, clip(x, a_min, a_max, s));
}

inline void
exec_cumsum(const CumsumNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  st.set_tensor(n.out, cumsum(x, n.axis, n.reverse, n.inclusive, s));
}

inline void
exec_cummax(const CummaxNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  st.set_tensor(
      n.out, cummax(x, n.axis, /*reverse=*/false, /*inclusive=*/true, s));
}

inline void
exec_stack(const StackNode& n, ExecutionState& st, StreamOrDevice s) {
  std::vector<array> tensors;
  for (auto tid : n.tensors) {
    tensors.push_back(st.const_tensor_ref(tid));
  }
  st.set_tensor(n.out, stack(tensors, n.axis, s));
}

inline void exec_sign(const SignNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, sign(st.const_tensor_ref(n.x), s));
}

inline void exec_any(const AnyNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  std::vector<int> axes(n.axes.begin(), n.axes.end());
  if (axes.empty()) {
    st.set_tensor(n.out, any(x, n.keepdims, s));
  } else {
    st.set_tensor(n.out, any(x, axes, n.keepdims, s));
  }
}

inline void exec_all(const AllNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  std::vector<int> axes(n.axes.begin(), n.axes.end());
  if (axes.empty()) {
    st.set_tensor(n.out, all(x, n.keepdims, s));
  } else {
    st.set_tensor(n.out, all(x, axes, n.keepdims, s));
  }
}

inline void exec_roll(const RollNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  auto shifts = to_shape(n.shift, st);
  std::vector<int> axes(n.axes.begin(), n.axes.end());
  st.set_tensor(n.out, roll(x, shifts, axes, s));
}

inline void
exec_repeat(const RepeatNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  int repeats = static_cast<int>(resolve_int(n.repeats, st));
  if (repeats < 0) {
    throw std::invalid_argument(
        "repeat: repeats must be non-negative, got " + std::to_string(repeats));
  }
  auto out_shape = x.shape();
  int axis = n.axis < 0 ? n.axis + static_cast<int>(x.ndim()) : n.axis;
  out_shape[static_cast<size_t>(axis)] *= repeats;
  check_allocation_bounded(out_shape, x.dtype(), "repeat");
  st.set_tensor(n.out, repeat(x, repeats, n.axis, s));
}

inline void exec_sort(const SortNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, sort(st.const_tensor_ref(n.x), n.axis, s));
}

inline void
exec_argsort(const ArgsortNode& n, ExecutionState& st, StreamOrDevice s) {
  st.set_tensor(n.out, argsort(st.const_tensor_ref(n.x), n.axis, s));
}

struct FusedTopKCache {
  uintptr_t x_id = 0;
  int k = 0;
  std::optional<array> vals;
  std::optional<array> idxs;
};

// Fast 2-stage register-resident top-k along the last axis for large vocabularies
// (e.g. DFlash-2 candidate selector: [M, 202048], k=16). Replaces MLX's full
// O(V log V) multi-block sort for Partition+Slice and ArgPartition+Slice pairs
// when the intermediate partition slot dies immediately at the slice.
inline bool try_exec_fused_topk_slice(
    const std::vector<Instruction>& chain,
    const std::vector<uint32_t>* last_use,
    uint32_t part_idx,
    ExecutionState& st,
    StreamOrDevice s,
    FusedTopKCache& cache) {
  const auto& part_instr = chain[part_idx];
  const auto& slice_instr = chain[part_idx + 1];
  if (slice_instr.op != OpCode::SLICE) {
    return false;
  }
  const bool is_arg = (part_instr.op == OpCode::ARG_PARTITION);
  if (!is_arg && part_instr.op != OpCode::PARTITION) {
    return false;
  }
  Tid x_tid{};
  Tid part_out{};
  int64_t kth_raw = 0;
  int32_t axis_raw = 0;
  if (is_arg) {
    const auto& n = std::get<ArgPartitionNode>(part_instr.node);
    x_tid = n.x;
    part_out = n.out;
    kth_raw = resolve_int(n.kth, st);
    axis_raw = n.axis;
  } else {
    const auto& n = std::get<PartitionNode>(part_instr.node);
    x_tid = n.x;
    part_out = n.out;
    kth_raw = resolve_int(n.kth, st);
    axis_raw = n.axis;
  }
  const auto& sl = std::get<SliceNode>(slice_instr.node);
  if (sl.x.idx != part_out.idx || sl.step != 1) {
    return false;
  }
  // Only fuse when `part_out` is a temp slot consumed solely by this slice.
  if (part_out.idx < st.mutable_buffer_end) {
    return false;
  }
  if (last_use != nullptr) {
    if ((*last_use)[st.tensor_index(part_out)] != part_idx + 1) {
      return false;
    }
  } else {
    // Chains containing an earlier IF/SCAN opt out of temp_last_use; verify
    // directly that no later instruction (and no later IF/SCAN) touches part_out.
    for (size_t j = part_idx + 2; j < chain.size(); ++j) {
      if (chain[j].op == OpCode::SCAN || chain[j].op == OpCode::IF) {
        return false;
      }
      bool used = false;
      for_each_tid(chain[j], [&](Tid id) {
        if (id.idx == part_out.idx) {
          used = true;
        }
      });
      if (used) {
        return false;
      }
    }
  }
  const array& x = st.const_tensor_ref(x_tid);
  if (x.dtype() != ::mlx::core::float32 || x.ndim() < 1) {
    return false;
  }
  const int rank = static_cast<int>(x.ndim());
  const int axis = axis_raw < 0 ? axis_raw + rank : axis_raw;
  int sl_axis = static_cast<int>(resolve_int(sl.axis, st));
  if (sl_axis < 0) {
    sl_axis += rank;
  }
  if (axis != rank - 1 || sl_axis != rank - 1) {
    return false;
  }
  const int64_t V = x.shape(rank - 1);
  const int64_t k = (kth_raw < 0) ? -kth_raw : (V - kth_raw);
  if (V < 2048 || k < 1 || k > 64) {
    return false;
  }
  int64_t sl_start = resolve_int(sl.start, st);
  int64_t sl_stop = resolve_int(sl.stop, st);
  if (sl_start < 0) {
    sl_start += V;
  }
  if (sl_stop < 0) {
    sl_stop += V;
  }
  if (sl_start != V - k || sl_stop != V) {
    return false;
  }
  // Ensure stage 1 fits <=16 regs/thread (128 threads/tg) and stage 2 fits
  // n_chunks * k <= 2048 (128 threads * 16 regs).
  const int64_t min_chunks = (V + 128 * 16 - 1) / (128 * 16);
  const int64_t max_chunks = (128 * 16) / k;
  if (min_chunks > max_chunks) {
    return false;
  }
  const int64_t n_chunks =
      std::min<int64_t>(max_chunks, std::max<int64_t>(min_chunks, 128));

  int64_t M = 1;
  ::mlx::core::Shape out_shape;
  out_shape.reserve(rank);
  for (int d = 0; d < rank - 1; ++d) {
    M *= x.shape(d);
    out_shape.push_back(x.shape(d));
  }
  out_shape.push_back(static_cast<int>(k));
  if (M <= 0) {
    return false;
  }

  if (cache.x_id != x.id() || cache.k != static_cast<int>(k) ||
      !cache.vals.has_value() || !cache.idxs.has_value()) {
    static const char* kHeader = R"METAL(
inline bool topk_better(float a, uint ai, float b, uint bi) {
  bool na = isnan(a);
  bool nb = isnan(b);
  if (na != nb) return na;
  if (na && nb) return ai < bi;
  return (a > b) || (a == b && ai < bi);
}
)METAL";
    static const char* kStage1 = R"METAL(
uint tid = thread_position_in_threadgroup.x;
uint chunk = threadgroup_position_in_grid.x;
uint row = threadgroup_position_in_grid.y;
uint n_chunks = threadgroups_per_grid.x;
uint V = x_shape[x_ndim - 1];

uint chunk_size = (V + n_chunks - 1) / n_chunks;
uint base = chunk * chunk_size;
uint end = min(base + chunk_size, V);
uint row_off = row * V;

float regs[16];
uint ridx[16];
uint n_local = 0;
float cur_v = -INFINITY;
uint cur_i = 0xFFFFFFFFu;
uint cur_s = 16;
for (uint pos = base + tid; pos < end && n_local < 16; pos += 128) {
  float v = x[row_off + pos];
  regs[n_local] = v;
  ridx[n_local] = pos;
  if (topk_better(v, pos, cur_v, cur_i)) {
    cur_v = v;
    cur_i = pos;
    cur_s = n_local;
  }
  n_local++;
}

threadgroup float sg_val[4];
threadgroup uint sg_idx[4];
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint out_off = (row * n_chunks + chunk) * K_VAL;

for (uint step = 0; step < K_VAL; ++step) {
  float best_v = cur_v;
  uint best_i = cur_i;
  for (ushort off = 16; off > 0; off >>= 1) {
    float ov = simd_shuffle_down(best_v, off);
    uint oi = simd_shuffle_down(best_i, off);
    if (topk_better(ov, oi, best_v, best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    sg_val[sg] = best_v;
    sg_idx[sg] = best_i;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float wv = (lane < 4) ? sg_val[lane] : -INFINITY;
    uint wi = (lane < 4) ? sg_idx[lane] : 0xFFFFFFFFu;
    for (ushort off = 2; off > 0; off >>= 1) {
      float ov = simd_shuffle_down(wv, off);
      uint oi = simd_shuffle_down(wi, off);
      if (topk_better(ov, oi, wv, wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      sg_val[0] = wv;
      sg_idx[0] = wi;
      out_vals[out_off + step] = wv;
      out_idxs[out_off + step] = wi;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (cur_i == sg_idx[0] && cur_s < n_local) {
    regs[cur_s] = -INFINITY;
    ridx[cur_s] = 0xFFFFFFFFu;
    cur_v = -INFINITY;
    cur_i = 0xFFFFFFFFu;
    cur_s = 16;
    for (uint j = 0; j < n_local; ++j) {
      if (topk_better(regs[j], ridx[j], cur_v, cur_i)) {
        cur_v = regs[j];
        cur_i = ridx[j];
        cur_s = j;
      }
    }
  }
}
)METAL";
    static const char* kStage2 = R"METAL(
uint tid = thread_position_in_threadgroup.x;
uint row = threadgroup_position_in_grid.y;
uint N = in_vals_shape[1];
uint in_off = row * N;
uint out_off = row * K_VAL;

float regs[16];
uint ridx[16];
uint n_local = 0;
float cur_v = -INFINITY;
uint cur_i = 0xFFFFFFFFu;
uint cur_s = 16;
for (uint pos = tid; pos < N && n_local < 16; pos += 128) {
  float v = in_vals[in_off + pos];
  uint i = in_idxs[in_off + pos];
  regs[n_local] = v;
  ridx[n_local] = i;
  if (topk_better(v, i, cur_v, cur_i)) {
    cur_v = v;
    cur_i = i;
    cur_s = n_local;
  }
  n_local++;
}

threadgroup float sg_val[4];
threadgroup uint sg_idx[4];
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;

for (uint step = 0; step < K_VAL; ++step) {
  float best_v = cur_v;
  uint best_i = cur_i;
  for (ushort off = 16; off > 0; off >>= 1) {
    float ov = simd_shuffle_down(best_v, off);
    uint oi = simd_shuffle_down(best_i, off);
    if (topk_better(ov, oi, best_v, best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    sg_val[sg] = best_v;
    sg_idx[sg] = best_i;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float wv = (lane < 4) ? sg_val[lane] : -INFINITY;
    uint wi = (lane < 4) ? sg_idx[lane] : 0xFFFFFFFFu;
    for (ushort off = 2; off > 0; off >>= 1) {
      float ov = simd_shuffle_down(wv, off);
      uint oi = simd_shuffle_down(wi, off);
      if (topk_better(ov, oi, wv, wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      sg_val[0] = wv;
      sg_idx[0] = wi;
      out_vals[out_off + step] = wv;
      out_idxs[out_off + step] = wi;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (cur_i == sg_idx[0] && cur_s < n_local) {
    regs[cur_s] = -INFINITY;
    ridx[cur_s] = 0xFFFFFFFFu;
    cur_v = -INFINITY;
    cur_i = 0xFFFFFFFFu;
    cur_s = 16;
    for (uint j = 0; j < n_local; ++j) {
      if (topk_better(regs[j], ridx[j], cur_v, cur_i)) {
        cur_v = regs[j];
        cur_i = ridx[j];
        cur_s = j;
      }
    }
  }
}
)METAL";
    static const auto s1_fn = ::mlx::core::fast::metal_kernel(
        "et_mlx_fast_topk_s1",
        {"x"},
        {"out_vals", "out_idxs"},
        kStage1,
        kHeader,
        /*ensure_row_contiguous=*/true,
        /*atomic_outputs=*/false);
    static const auto s2_fn = ::mlx::core::fast::metal_kernel(
        "et_mlx_fast_topk_s2",
        {"in_vals", "in_idxs"},
        {"out_vals", "out_idxs"},
        kStage2,
        kHeader,
        /*ensure_row_contiguous=*/true,
        /*atomic_outputs=*/false);

    array x2d = reshape(x, {static_cast<int>(M), static_cast<int>(V)}, s);
    auto st1 = s1_fn(
        {x2d},
        {{static_cast<int>(M), static_cast<int>(n_chunks * k)},
         {static_cast<int>(M), static_cast<int>(n_chunks * k)}},
        {::mlx::core::float32, ::mlx::core::uint32},
        {static_cast<int>(n_chunks * 128), static_cast<int>(M), 1},
        {128, 1, 1},
        {{"K_VAL", static_cast<int>(k)}},
        std::nullopt,
        /*verbose=*/false,
        s);
    auto st2 = s2_fn(
        {st1[0], st1[1]},
        {{static_cast<int>(M), static_cast<int>(k)},
         {static_cast<int>(M), static_cast<int>(k)}},
        {::mlx::core::float32, ::mlx::core::uint32},
        {128, static_cast<int>(M), 1},
        {128, 1, 1},
        {{"K_VAL", static_cast<int>(k)}},
        std::nullopt,
        /*verbose=*/false,
        s);
    cache.x_id = x.id();
    cache.k = static_cast<int>(k);
    cache.vals = reshape(st2[0], out_shape, s);
    cache.idxs = reshape(st2[1], out_shape, s);
  }
  st.set_tensor(sl.out, is_arg ? *cache.idxs : *cache.vals);
  return true;
}

inline void
exec_partition(const PartitionNode& n, ExecutionState& st, StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  int kth = static_cast<int>(resolve_int(n.kth, st));
  st.set_tensor(n.out, partition(x, kth, n.axis, s));
}

inline void exec_argpartition(
    const ArgPartitionNode& n,
    ExecutionState& st,
    StreamOrDevice s) {
  const auto& x = st.const_tensor_ref(n.x);
  int kth = static_cast<int>(resolve_int(n.kth, st));
  st.set_tensor(n.out, argpartition(x, kth, n.axis, s));
}

} // namespace ops

class Interpreter {
 public:
  // Threshold in bytes of pending intermediates before the live per-execution
  // tensors are evaluated. 0 (the default) disables the mechanism entirely:
  // no traversal, no nbytes() queries, no accumulation, no root collection.
  // Set from the kEvalThresholdBytesKey runtime spec, before init() runs the
  // init chain. See backend_options.h for why this is a threshold and not a
  // hard limit.
  void set_eval_threshold_bytes(size_t bytes) {
    eval_threshold_bytes_ = bytes;
  }
  size_t eval_threshold_bytes() const {
    return eval_threshold_bytes_;
  }

  // Test-only instrumentation: counts calls to accumulate_instruction_bytes.
  // Only ever incremented on the enabled path, so the disabled path can be
  // asserted to be free of the accounting work.
  static uint64_t accounting_calls() {
    return accounting_calls_.load(std::memory_order_relaxed);
  }
  static void reset_accounting_calls() {
    accounting_calls_.store(0, std::memory_order_relaxed);
  }

  void run(
      const MLXProgram& prog,
      ExecutionState& st,
      StreamOrDevice stream = {}) const {
    run_chain(prog, prog.main_chain_idx, st, stream);
  }

  // Entry point: owns the pending-bytes counter for this execution.
  void run_chain(
      const MLXProgram& prog,
      uint32_t chain_idx,
      ExecutionState& st,
      StreamOrDevice stream = {}) const {
    size_t pending_bytes = 0;
    run_chain(
        prog,
        chain_idx,
        st,
        stream,
        pending_bytes,
        /*accumulate_only=*/false);
  }

  // Nested chains (IF branches, SCAN bodies) share the caller's counter and
  // pass accumulate_only=true: they add their instructions' estimates but must
  // not trigger a threshold evaluation themselves. Deferring the check until
  // control returns to the enclosing chain means a SCAN's collected outputs
  // have been stacked into state and are reachable from the evaluation roots;
  // evaluating inside the body could otherwise reset the shared counter while
  // earlier outputs were still retained only in `collected`.
  //
  // accumulate_only suppresses only the threshold-triggered evaluation here.
  // Op-internal evaluations are unaffected.
  void run_chain(
      const MLXProgram& prog,
      uint32_t chain_idx,
      ExecutionState& st,
      StreamOrDevice stream,
      size_t& pending_bytes,
      bool accumulate_only) const {
    if (chain_idx >= prog.instruction_chains.size()) {
      throw std::runtime_error(
          "run_chain: chain_idx " + std::to_string(chain_idx) +
          " out of range (num_chains=" +
          std::to_string(prog.instruction_chains.size()) + ")");
    }
    const auto& chain = prog.instruction_chains[chain_idx];
    const size_t threshold = eval_threshold_bytes_;

    // Drop a temp as soon as this chain is done with it: ExecutionState holds
    // every value a chain produces, and an AOT plan that assigns one slot per
    // instruction leaves a long chain holding all of them. The table is built
    // once at load; an empty one means this chain opts out.
    const std::vector<uint32_t>* last_use = nullptr;
    if (chain_idx < st.temp_last_use.size() &&
        !st.temp_last_use[chain_idx].empty()) {
      last_use = &st.temp_last_use[chain_idx];
    }

    ops::FusedTopKCache topk_cache;
    for (size_t idx = 0; idx < chain.size();) {
      const auto& instr = chain[idx];
      if (!st.is_init_chain && idx + 1 < chain.size() &&
          (instr.op == OpCode::PARTITION ||
           instr.op == OpCode::ARG_PARTITION) &&
          ops::try_exec_fused_topk_slice(
              chain,
              last_use,
              static_cast<uint32_t>(idx),
              st,
              stream,
              topk_cache)) {
        if (threshold != 0) {
          accumulate_instruction_bytes(chain[idx + 1], st, pending_bytes);
        }
        if (last_use != nullptr) {
          release_temp_slots(instr, st, *last_use, static_cast<uint32_t>(idx));
          release_temp_slots(
              chain[idx + 1], st, *last_use, static_cast<uint32_t>(idx + 1));
        }
        idx += 2;
        if (threshold != 0 && !accumulate_only && pending_bytes >= threshold) {
          evaluate_state_tensors(st);
          pending_bytes = 0;
        }
        continue;
      }
      st.begin_op(idx, op_name(instr.op));
      if (instr.op == OpCode::SCAN) {
        exec_scan(
            prog, std::get<ScanNode>(instr.node), st, stream, pending_bytes);
      } else if (instr.op == OpCode::IF) {
        exec_if(prog, std::get<IfNode>(instr.node), st, stream, pending_bytes);
      } else {
        dispatch(instr, st, stream);
      }
      st.end_op();

      // Account before releasing: a shrinking op's widest tensor is often an
      // input it was the last to read. SCAN and IF already accumulated their
      // own child instructions through the shared counter; charging the parent
      // for them again would double count.
      if (threshold != 0 && instr.op != OpCode::SCAN &&
          instr.op != OpCode::IF) {
        accumulate_instruction_bytes(instr, st, pending_bytes);
      }

      // Release before evaluating, so the barrier skips dead temps.
      if (last_use != nullptr) {
        release_temp_slots(instr, st, *last_use, static_cast<uint32_t>(idx));
      }

      ++idx;

      if (threshold != 0 && !accumulate_only && pending_bytes >= threshold) {
        evaluate_state_tensors(st);
        pending_bytes = 0;
      }
    }
  }

 private:
  // Drop every temp whose last use in this chain is the instruction just run.
  // Ids run Constant -> Input -> Output -> MutableBuffer -> Temp, so
  // `>= mutable_buffer_end` is neither a method output nor a caller-visible
  // buffer and dropping one cannot be observed from outside the chain.
  static void release_temp_slots(
      const Instruction& instr,
      ExecutionState& st,
      const std::vector<uint32_t>& last_use,
      uint32_t idx) {
    for_each_tid(instr, [&](Tid id) {
      if (id.idx >= st.mutable_buffer_end) {
        const uint32_t slot = st.tensor_index(id);
        if (last_use[slot] == idx) {
          st.tensors[slot].reset();
        }
      }
    });
  }

  // Charge `pending_bytes` for one instruction. The estimate is the largest
  // per-execution tensor the instruction touches, which tracks the size of what
  // it just produced without needing to know which tid is its output.
  // Constants and mutable buffers are excluded: they are not intermediates and
  // evaluating does not release them.
  //
  // Only ever called when the mechanism is enabled.
  static void accumulate_instruction_bytes(
      const Instruction& instr,
      const ExecutionState& st,
      size_t& pending_bytes) {
    accounting_calls_.fetch_add(1, std::memory_order_relaxed);
    size_t widest = 0;
    for_each_tid(instr, [&](Tid id) {
      if (id.idx >= st.num_constants && !st.is_mutable_buffer(id)) {
        uint32_t slot = st.tensor_index(id);
        if (slot < st.tensors.size() && st.tensors[slot].has_value()) {
          widest = std::max(widest, st.tensors[slot]->nbytes());
        }
      }
    });
    add_saturating(pending_bytes, widest);
  }

  // Saturating add: a pathological program must not wrap the counter back
  // under the threshold and silently disable the mechanism.
  static void add_saturating(size_t& acc, size_t add) {
    if (add > std::numeric_limits<size_t>::max() - acc) {
      acc = std::numeric_limits<size_t>::max();
    } else {
      acc += add;
    }
  }

  // Materialize every live per-execution tensor, releasing the graph that
  // produced them. Results are unchanged by evaluating early.
  static void evaluate_state_tensors(ExecutionState& st) {
    std::vector<::mlx::core::array> live;
    live.reserve(st.tensors.size());
    for (auto& t : st.tensors) {
      if (t.has_value()) {
        live.push_back(*t);
      }
    }
    if (!live.empty()) {
      ::mlx::core::eval(live);
    }
  }

  size_t eval_threshold_bytes_{0};
  inline static std::atomic<uint64_t> accounting_calls_{0};

  void exec_if(
      const MLXProgram& prog,
      const IfNode& n,
      ExecutionState& st,
      StreamOrDevice s,
      size_t& pending_bytes) const {
    // Select one branch at runtime based on the integer condition.
    // Nonzero -> then_chain, zero -> else_chain. The selected chain's
    // instructions write the output slot(s) directly.
    const int64_t cond = resolve_int(n.cond, st);
    const uint32_t chain_idx =
        (cond != 0) ? n.then_chain_idx : n.else_chain_idx;
    run_chain(prog, chain_idx, st, s, pending_bytes, /*accumulate_only=*/true);
  }

  void exec_scan(
      const MLXProgram& prog,
      const ScanNode& n,
      ExecutionState& st,
      StreamOrDevice s,
      size_t& pending_bytes) const {
    int axis = n.scan_axis;
    int T_int = st.const_tensor_ref(n.originals[0]).shape(axis);
    size_t T = static_cast<size_t>(T_int);
    size_t num_outputs = n.outputs.size();

    std::vector<std::vector<::mlx::core::array>> collected(num_outputs);
    for (size_t i = 0; i < num_outputs; ++i) {
      collected[i].reserve(T);
    }

    for (size_t t = 0; t < T; ++t) {
      for (size_t i = 0; i < n.originals.size(); ++i) {
        st.set_tensor(
            n.sliced[i],
            ::mlx::core::take(
                st.const_tensor_ref(n.originals[i]),
                static_cast<int>(t),
                axis,
                s));
      }

      run_chain(
          prog,
          static_cast<uint32_t>(n.body_chain_idx),
          st,
          s,
          pending_bytes,
          /*accumulate_only=*/true);

      for (size_t i = 0; i < num_outputs; ++i) {
        collected[i].push_back(st.const_tensor_ref(n.outputs[i]));
      }
    }

    for (size_t i = 0; i < num_outputs; ++i) {
      st.set_tensor(n.outputs[i], ::mlx::core::stack(collected[i], axis, s));
    }

    // The stacked outputs are new allocations the body's per-instruction
    // estimates never saw, so charge for them here. Guarded like every other
    // piece of the accounting.
    if (eval_threshold_bytes_ != 0) {
      for (size_t i = 0; i < num_outputs; ++i) {
        const Tid id = n.outputs[i];
        if (id.idx >= st.num_constants && !st.is_mutable_buffer(id)) {
          uint32_t slot = st.tensor_index(id);
          if (slot < st.tensors.size() && st.tensors[slot].has_value()) {
            add_saturating(pending_bytes, st.tensors[slot]->nbytes());
          }
        }
      }
    }
  }
  void dispatch(const Instruction& instr, ExecutionState& st, StreamOrDevice s)
      const {
    switch (instr.op) {
      case OpCode::NOOP:
        ops::exec_noop(std::get<NoopNode>(instr.node), st, s);
        break;
      case OpCode::ID_COPY:
        ops::exec_id_copy(std::get<IdCopyNode>(instr.node), st, s);
        break;
      case OpCode::ADDMM:
        ops::exec_addmm(std::get<AddmmNode>(instr.node), st, s);
        break;
      case OpCode::DEVICE_HAS_NAX: {
        // Resolve against the executing GPU once. This is a host scalar.
        static const int32_t has_nax = ::mlx::core::metal::is_nax_available();
        st.set_value(std::get<DeviceHasNaxNode>(instr.node).out, has_nax);
        break;
      }
      case OpCode::HELION_LINEAR_KERNELS_ENABLED: {
        // Read once per process; only "0" turns the kernels off.
        static const int32_t enabled = [] {
          const char* v = std::getenv("ET_MLX_ENABLE_HELION_LINEAR_KERNELS");
          return v == nullptr || std::strcmp(v, "0") != 0 ? 1 : 0;
        }();
        st.set_value(
            std::get<HelionLinearKernelsEnabledNode>(instr.node).out, enabled);
        break;
      }
      case OpCode::ITEM_INT:
        ops::exec_item_int(std::get<ItemIntNode>(instr.node), st, s);
        break;
      case OpCode::EXPAND_DIMS:
        ops::exec_expand_dims(std::get<ExpandDimsNode>(instr.node), st, s);
        break;
      case OpCode::TILE:
        ops::exec_tile(std::get<TileNode>(instr.node), st, s);
        break;
      case OpCode::TAKE_ALONG_AXIS:
        ops::exec_take_along_axis(
            std::get<TakeAlongAxisNode>(instr.node), st, s);
        break;
      case OpCode::TAKE:
        ops::exec_take(std::get<TakeNode>(instr.node), st, s);
        break;
      case OpCode::RMS_NORM:
        ops::exec_rms_norm(std::get<RMSNormNode>(instr.node), st, s);
        break;
      case OpCode::LAYER_NORM:
        ops::exec_layer_norm(std::get<LayerNormNode>(instr.node), st, s);
        break;
      case OpCode::ROPE:
        ops::exec_rope(std::get<RopeNode>(instr.node), st, s);
        break;
      case OpCode::SDPA:
        ops::exec_sdpa(std::get<SdpaNode>(instr.node), st, s);
        break;
      case OpCode::UPDATE_AND_ATTEND:
        ops::exec_update_and_attend(
            std::get<UpdateAndAttendNode>(instr.node), st, s);
        break;
      case OpCode::ADD:
        ops::exec_add(std::get<AddNode>(instr.node), st, s);
        break;
      case OpCode::ADD_INT:
        ops::exec_add_int(std::get<AddIntNode>(instr.node), st, s);
        break;
      case OpCode::SUBTRACT_INT:
        ops::exec_subtract_int(std::get<SubtractIntNode>(instr.node), st, s);
        break;
      case OpCode::MULTIPLY_INT:
        ops::exec_multiply_int(std::get<MultiplyIntNode>(instr.node), st, s);
        break;
      case OpCode::FLOOR_DIVIDE_INT:
        ops::exec_floor_divide_int(
            std::get<FloorDivideIntNode>(instr.node), st, s);
        break;
      case OpCode::MOD_INT:
        ops::exec_mod_int(std::get<ModIntNode>(instr.node), st, s);
        break;
      case OpCode::SYM_SIZE:
        ops::exec_sym_size(std::get<SymSizeNode>(instr.node), st, s);
        break;
      case OpCode::MULTIPLY:
        ops::exec_multiply(std::get<MultiplyNode>(instr.node), st, s);
        break;
      case OpCode::DIVIDE:
        ops::exec_divide(std::get<DivideNode>(instr.node), st, s);
        break;
      case OpCode::SUBTRACT:
        ops::exec_subtract(std::get<SubtractNode>(instr.node), st, s);
        break;
      case OpCode::CONV1D:
        ops::exec_conv1d(std::get<Conv1DNode>(instr.node), st, s);
        break;
      case OpCode::CONV2D:
        ops::exec_conv2d(std::get<Conv2DNode>(instr.node), st, s);
        break;
      case OpCode::CONV3D:
        ops::exec_conv3d(std::get<Conv3DNode>(instr.node), st, s);
        break;
      case OpCode::GELU:
        ops::exec_gelu(std::get<GeluNode>(instr.node), st, s);
        break;
      case OpCode::ARANGE:
        ops::exec_arange(std::get<ARangeNode>(instr.node), st, s);
        break;
      case OpCode::SILU:
        ops::exec_silu(std::get<SiluNode>(instr.node), st, s);
        break;
      case OpCode::SIGMOID:
        ops::exec_sigmoid(std::get<SigmoidNode>(instr.node), st, s);
        break;
      case OpCode::TANH:
        ops::exec_tanh(std::get<TanhNode>(instr.node), st, s);
        break;
      case OpCode::SQUEEZE:
        ops::exec_squeeze(std::get<SqueezeNode>(instr.node), st, s);
        break;
      case OpCode::SPLIT:
        ops::exec_split(std::get<SplitNode>(instr.node), st, s);
        break;
      case OpCode::RSQRT:
        ops::exec_rsqrt(std::get<RsqrtNode>(instr.node), st, s);
        break;
      case OpCode::MAXIMUM:
        ops::exec_maximum(std::get<MaximumNode>(instr.node), st, s);
        break;
      case OpCode::MINIMUM:
        ops::exec_minimum(std::get<MinimumNode>(instr.node), st, s);
        break;
      case OpCode::LOG:
        ops::exec_log(std::get<LogNode>(instr.node), st, s);
        break;
      case OpCode::SOFTMAX:
        ops::exec_softmax(std::get<SoftmaxNode>(instr.node), st, s);
        break;
      case OpCode::BROADCAST_TO:
        ops::exec_broadcast_to(std::get<BroadcastToNode>(instr.node), st, s);
        break;
      case OpCode::PAD:
        ops::exec_pad(std::get<PadNode>(instr.node), st, s);
        break;
      case OpCode::WHERE:
        ops::exec_where(std::get<WhereNode>(instr.node), st, s);
        break;
      case OpCode::RESHAPE:
        ops::exec_reshape(std::get<ReshapeNode>(instr.node), st, s);
        break;
      case OpCode::TRANSPOSE:
        ops::exec_transpose(std::get<TransposeNode>(instr.node), st, s);
        break;
      case OpCode::FLIP:
        ops::exec_flip(std::get<FlipNode>(instr.node), st, s);
        break;
      case OpCode::AS_STRIDED:
        ops::exec_as_strided(std::get<AsStridedNode>(instr.node), st, s);
        break;
      case OpCode::CONTIGUOUS:
        ops::exec_contiguous(std::get<ContiguousNode>(instr.node), st, s);
        break;
      case OpCode::GATHER:
        ops::exec_gather(std::get<GatherNode>(instr.node), st, s);
        break;
      case OpCode::SLICE:
        ops::exec_slice(std::get<SliceNode>(instr.node), st, s);
        break;
      case OpCode::ASTYPE:
        ops::exec_astype(std::get<AsTypeNode>(instr.node), st, s);
        break;
      case OpCode::CONCATENATE:
        ops::exec_concatenate(std::get<ConcatenateNode>(instr.node), st, s);
        break;
      case OpCode::FULL:
        ops::exec_full(std::get<FullNode>(instr.node), st, s);
        break;
      case OpCode::FULL_LIKE:
        ops::exec_full_like(std::get<FullLikeNode>(instr.node), st, s);
        break;
      case OpCode::ARGMAX:
        ops::exec_argmax(std::get<ArgmaxNode>(instr.node), st, s);
        break;
      case OpCode::RANDOM_BITS:
        ops::exec_random_bits(std::get<RandomBitsNode>(instr.node), st, s);
        break;
      case OpCode::SLICE_UPDATE:
        ops::exec_slice_update(std::get<SliceUpdateNode>(instr.node), st, s);
        break;
      case OpCode::INDEX_COPY:
        ops::exec_index_copy(std::get<IndexCopyNode>(instr.node), st, s);
        break;
      case OpCode::DEQUANTIZE:
        ops::exec_dequantize(std::get<DequantizeNode>(instr.node), st, s);
        break;
      case OpCode::LESS:
        ops::exec_less(std::get<LessNode>(instr.node), st, s);
        break;
      case OpCode::LESS_EQUAL:
        ops::exec_less_equal(std::get<LessEqualNode>(instr.node), st, s);
        break;
      case OpCode::GREATER:
        ops::exec_greater(std::get<GreaterNode>(instr.node), st, s);
        break;
      case OpCode::GREATER_EQUAL:
        ops::exec_greater_equal(std::get<GreaterEqualNode>(instr.node), st, s);
        break;
      case OpCode::EQUAL:
        ops::exec_equal(std::get<EqualNode>(instr.node), st, s);
        break;
      case OpCode::NOT_EQUAL:
        ops::exec_not_equal(std::get<NotEqualNode>(instr.node), st, s);
        break;
      case OpCode::LOGICAL_NOT:
        ops::exec_logical_not(std::get<LogicalNotNode>(instr.node), st, s);
        break;
      case OpCode::BITWISE_INVERT:
        ops::exec_bitwise_invert(
            std::get<BitwiseInvertNode>(instr.node), st, s);
        break;
      case OpCode::LOGICAL_AND:
        ops::exec_logical_and(std::get<LogicalAndNode>(instr.node), st, s);
        break;
      case OpCode::LOGICAL_OR:
        ops::exec_logical_or(std::get<LogicalOrNode>(instr.node), st, s);
        break;
      case OpCode::BITWISE_AND:
        ops::exec_bitwise_and(std::get<BitwiseAndNode>(instr.node), st, s);
        break;
      case OpCode::BITWISE_OR:
        ops::exec_bitwise_or(std::get<BitwiseOrNode>(instr.node), st, s);
        break;
      case OpCode::BITWISE_XOR:
        ops::exec_bitwise_xor(std::get<BitwiseXorNode>(instr.node), st, s);
        break;
      case OpCode::TRI:
        ops::exec_tri(std::get<TriNode>(instr.node), st, s);
        break;
      case OpCode::TRIL:
        ops::exec_tril(std::get<TrilNode>(instr.node), st, s);
        break;
      case OpCode::TRIU:
        ops::exec_triu(std::get<TriuNode>(instr.node), st, s);
        break;
      // Math ops - Unary
      case OpCode::FLOOR:
        ops::exec_floor(std::get<FloorNode>(instr.node), st, s);
        break;
      case OpCode::CEIL:
        ops::exec_ceil(std::get<CeilNode>(instr.node), st, s);
        break;
      case OpCode::TRUNC:
        ops::exec_trunc(std::get<TruncNode>(instr.node), st, s);
        break;
      case OpCode::SQUARE:
        ops::exec_square(std::get<SquareNode>(instr.node), st, s);
        break;
      case OpCode::EXP:
        ops::exec_exp(std::get<ExpNode>(instr.node), st, s);
        break;
      case OpCode::SIN:
        ops::exec_sin(std::get<SinNode>(instr.node), st, s);
        break;
      case OpCode::COS:
        ops::exec_cos(std::get<CosNode>(instr.node), st, s);
        break;
      case OpCode::TAN:
        ops::exec_tan(std::get<TanNode>(instr.node), st, s);
        break;
      case OpCode::ARCSIN:
        ops::exec_arcsin(std::get<ArcsinNode>(instr.node), st, s);
        break;
      case OpCode::ARCCOS:
        ops::exec_arccos(std::get<ArccosNode>(instr.node), st, s);
        break;
      case OpCode::ARCTAN:
        ops::exec_arctan(std::get<ArctanNode>(instr.node), st, s);
        break;
      case OpCode::SINH:
        ops::exec_sinh(std::get<SinhNode>(instr.node), st, s);
        break;
      case OpCode::COSH:
        ops::exec_cosh(std::get<CoshNode>(instr.node), st, s);
        break;
      case OpCode::ARCSINH:
        ops::exec_arcsinh(std::get<ArcsinhNode>(instr.node), st, s);
        break;
      case OpCode::ARCCOSH:
        ops::exec_arccosh(std::get<ArccoshNode>(instr.node), st, s);
        break;
      case OpCode::ARCTANH:
        ops::exec_arctanh(std::get<ArctanhNode>(instr.node), st, s);
        break;
      case OpCode::LOG2:
        ops::exec_log2(std::get<Log2Node>(instr.node), st, s);
        break;
      case OpCode::LOG10:
        ops::exec_log10(std::get<Log10Node>(instr.node), st, s);
        break;
      case OpCode::LOG1P:
        ops::exec_log1p(std::get<Log1pNode>(instr.node), st, s);
        break;
      case OpCode::ERF:
        ops::exec_erf(std::get<ErfNode>(instr.node), st, s);
        break;
      case OpCode::EXPM1:
        ops::exec_expm1(std::get<Expm1Node>(instr.node), st, s);
        break;
      case OpCode::ROUND:
        ops::exec_round(std::get<RoundNode>(instr.node), st, s);
        break;
      case OpCode::RECIPROCAL:
        ops::exec_reciprocal(std::get<ReciprocalNode>(instr.node), st, s);
        break;
      case OpCode::SQRT:
        ops::exec_sqrt(std::get<SqrtNode>(instr.node), st, s);
        break;
      case OpCode::ABS:
        ops::exec_abs(std::get<AbsNode>(instr.node), st, s);
        break;
      case OpCode::NEG:
        ops::exec_neg(std::get<NegNode>(instr.node), st, s);
        break;
      // Math ops - Binary
      case OpCode::ATAN2:
        ops::exec_atan2(std::get<Atan2Node>(instr.node), st, s);
        break;
      case OpCode::LOG_ADD_EXP:
        ops::exec_logaddexp(std::get<LogAddExpNode>(instr.node), st, s);
        break;
      case OpCode::FLOOR_DIVIDE:
        ops::exec_floor_divide(std::get<FloorDivideNode>(instr.node), st, s);
        break;
      case OpCode::REMAINDER:
        ops::exec_remainder(std::get<RemainderNode>(instr.node), st, s);
        break;
      case OpCode::POWER:
        ops::exec_power(std::get<PowerNode>(instr.node), st, s);
        break;
      // Math ops - Reduction
      case OpCode::LOG_SUM_EXP:
        ops::exec_logsumexp(std::get<LogSumExpNode>(instr.node), st, s);
        break;
      case OpCode::SUM:
        ops::exec_sum(std::get<SumNode>(instr.node), st, s);
        break;
      case OpCode::MEAN:
        ops::exec_mean(std::get<MeanNode>(instr.node), st, s);
        break;
      case OpCode::VAR:
        ops::exec_var(std::get<VarNode>(instr.node), st, s);
        break;
      case OpCode::STD:
        ops::exec_std(std::get<StdNode>(instr.node), st, s);
        break;
      case OpCode::PROD:
        ops::exec_prod(std::get<ProdNode>(instr.node), st, s);
        break;
      case OpCode::MAX:
        ops::exec_max(std::get<MaxNode>(instr.node), st, s);
        break;
      case OpCode::MIN:
        ops::exec_min(std::get<MinNode>(instr.node), st, s);
        break;
      case OpCode::ARGMIN:
        ops::exec_argmin(std::get<ArgminNode>(instr.node), st, s);
        break;
      case OpCode::MEDIAN:
        ops::exec_median(std::get<MedianNode>(instr.node), st, s);
        break;
      case OpCode::CONV_TRANSPOSE1D:
        ops::exec_conv_transpose1d(
            std::get<ConvTranspose1DNode>(instr.node), st, s);
        break;
      case OpCode::CONV_TRANSPOSE2D:
        ops::exec_conv_transpose2d(
            std::get<ConvTranspose2DNode>(instr.node), st, s);
        break;
      case OpCode::CONV_TRANSPOSE3D:
        ops::exec_conv_transpose3d(
            std::get<ConvTranspose3DNode>(instr.node), st, s);
        break;
      case OpCode::CLIP:
        ops::exec_clip(std::get<ClipNode>(instr.node), st, s);
        break;
      case OpCode::CUMSUM:
        ops::exec_cumsum(std::get<CumsumNode>(instr.node), st, s);
        break;
      case OpCode::CUMMAX:
        ops::exec_cummax(std::get<CummaxNode>(instr.node), st, s);
        break;
      case OpCode::STACK:
        ops::exec_stack(std::get<StackNode>(instr.node), st, s);
        break;
      case OpCode::SIGN:
        ops::exec_sign(std::get<SignNode>(instr.node), st, s);
        break;
      case OpCode::ANY:
        ops::exec_any(std::get<AnyNode>(instr.node), st, s);
        break;
      case OpCode::ALL:
        ops::exec_all(std::get<AllNode>(instr.node), st, s);
        break;
      case OpCode::REPEAT:
        ops::exec_repeat(std::get<RepeatNode>(instr.node), st, s);
        break;
      case OpCode::ROLL:
        ops::exec_roll(std::get<RollNode>(instr.node), st, s);
        break;
      case OpCode::SORT:
        ops::exec_sort(std::get<SortNode>(instr.node), st, s);
        break;
      case OpCode::ARGSORT:
        ops::exec_argsort(std::get<ArgsortNode>(instr.node), st, s);
        break;
      case OpCode::PARTITION:
        ops::exec_partition(std::get<PartitionNode>(instr.node), st, s);
        break;
      case OpCode::ARG_PARTITION:
        ops::exec_argpartition(std::get<ArgPartitionNode>(instr.node), st, s);
        break;
      case OpCode::QUANTIZED_MATMUL:
        ops::exec_quantized_matmul(
            std::get<QuantizedMatmulNode>(instr.node), st, s);
        break;
      case OpCode::SCATTER_ADD:
        ops::exec_scatter_add(std::get<ScatterAddNode>(instr.node), st, s);
        break;
      case OpCode::SCATTER:
        ops::exec_scatter(std::get<ScatterNode>(instr.node), st, s);
        break;
      case OpCode::GATHER_MM:
        ops::exec_gather_mm(std::get<GatherMmNode>(instr.node), st, s);
        break;
      case OpCode::GATHER_QMM:
        ops::exec_gather_qmm(std::get<GatherQmmNode>(instr.node), st, s);
        break;
      case OpCode::METAL_KERNEL:
        ops::exec_metal_kernel(std::get<MetalKernelNode>(instr.node), st, s);
        break;
      default:
        throw std::runtime_error(
            "Unknown opcode: " + std::to_string(static_cast<int>(instr.op)));
    }
  }
};

} // namespace mlx
} // namespace backends
} // namespace executorch
