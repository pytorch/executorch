// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/engine/ggml/GgmlGraphBuilder.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include <ggml.h>

#include <executorch/backends/native/runtime/Method.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlTypes.h>

namespace ptn::ggml_detail {

void GraphBuilder::lower_update_cache(const Node& node) {
  const TensorRef update = tensor_arg(node, "value", 0);
  const TensorRef cache = tensor_arg(node, "cache", 1);
  const int64_t start = int_arg(node, "start_pos", 2, 0);
  if (cache.sizes.size() != update.sizes.size() || cache.sizes.size() != 4 ||
      update.sizes[0] != cache.sizes[0] || update.sizes[2] != cache.sizes[2] ||
      update.sizes[3] != cache.sizes[3] || start < 0 ||
      start > cache.sizes[1] - update.sizes[1]) {
    throw std::runtime_error("ggml: invalid KV cache update");
  }
  std::vector<int64_t> sizes = cache.sizes;
  sizes[1] = update.sizes[1];
  const size_t offset = static_cast<size_t>(start) * cache.tensor->nb[2];
  ggml_tensor* destination =
      view_with_shape(instance_.context.get(), cache.tensor, sizes, offset);
  ggml_tensor* source = cache.tensor->type == GGML_TYPE_F16
      ? skip_f16_cast(update.tensor)
      : update.tensor;
  invalidate_cached_transforms(destination);
  mark_written(destination);
  ggml_tensor* write = ggml_cpy(instance_.context.get(), source, destination);
  expand_write(write);
  const std::vector<ValueId> ids = output_ids(node);
  if (!ids.empty()) {
    set(ids.front(), TensorRef{write, sizes});
  }
}

TensorRef GraphBuilder::active_cache(const TensorRef& cache, int64_t length) {
  if (cache.sizes.size() != 4 || length <= 0 || length > cache.sizes[1]) {
    throw std::runtime_error("ggml: invalid active KV-cache length");
  }
  std::vector<int64_t> sizes = cache.sizes;
  sizes[1] = length;
  return TensorRef{
      view_with_shape(instance_.context.get(), cache.tensor, sizes, 0), sizes};
}

TensorRef
GraphBuilder::causal_mask(int64_t tokens, int64_t keys, int64_t start) {
  const std::vector<int64_t> sizes{1, 1, tokens, keys};
  ggml_tensor* mask = new_tensor(instance_.context.get(), GGML_TYPE_F16, sizes);
  ggml_set_input(mask);
  Upload upload;
  upload.tensor = mask;
  upload.bytes.resize(static_cast<size_t>(tokens * keys) * sizeof(ggml_fp16_t));
  auto* data = reinterpret_cast<ggml_fp16_t*>(upload.bytes.data());
  for (int64_t query = 0; query < tokens; ++query) {
    for (int64_t key = 0; key < keys; ++key) {
      const float bias =
          key <= start + query ? 0.0f : -std::numeric_limits<float>::infinity();
      data[query * keys + key] = ggml_fp32_to_fp16(bias);
    }
  }
  instance_.uploads.push_back(std::move(upload));
  return TensorRef{mask, sizes};
}

bool sdpa_shapes_compatible(
    const std::vector<int64_t>& query,
    const std::vector<int64_t>& key,
    const std::vector<int64_t>& value) {
  return query.size() == 4 && key.size() == 4 && value.size() == 4 &&
      key[0] == query[0] && value[0] == query[0] && key[1] == value[1] &&
      key[1] > 0 && query[1] % key[1] == 0 && key[2] == value[2] &&
      key[3] == query[3];
}

bool custom_sdpa_shapes_compatible(
    const std::vector<int64_t>& query,
    const std::vector<int64_t>& key,
    const std::vector<int64_t>& value) {
  return query.size() == 4 && key.size() == 4 && value == key &&
      key[0] == query[0] && key[3] == query[3] && key[2] > 0 &&
      query[2] % key[2] == 0;
}

ggml_tensor* GraphBuilder::attend(
    ggml_tensor* q,
    ggml_tensor* k,
    ggml_tensor* v,
    ggml_tensor* mask,
    float scale) {
  ggml_context* ctx = instance_.context.get();
  if (flash_attention_) {
    ggml_tensor* result = ggml_flash_attn_ext(
        ctx, q, attention_kv(k), attention_kv(v), mask, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(result, GGML_PREC_F32);
    return result;
  }
  // The reference GGUF runtime's attention without flash attention.
  ggml_tensor* kq = ggml_mul_mat(ctx, k, q);
  ggml_prec_set_acc(kq, GGML_PREC_BF16);
  kq = ggml_soft_max_ext(ctx, kq, mask, scale, 0.0f);
  ggml_tensor* kqv =
      ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), kq);
  return ggml_cont(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3));
}

void GraphBuilder::lower_custom_sdpa(const Node& node) {
  const TensorRef query = tensor_arg(node, "query", 0);
  const TensorRef key_cache = tensor_arg(node, "key", 1);
  const TensorRef value_cache = tensor_arg(node, "value", 2);
  if (query.sizes.size() != 4) {
    throw std::runtime_error("ggml: custom_sdpa query must be [B,T,H,D]");
  }
  if (!custom_sdpa_shapes_compatible(
          query.sizes, key_cache.sizes, value_cache.sizes)) {
    throw std::runtime_error("ggml: custom_sdpa q/k/v shapes are incompatible");
  }
  const int64_t start = int_arg(node, "start_pos", 3, 0);
  const int64_t tokens = query.sizes[1];
  if (start < 0 || start > key_cache.sizes[1] - tokens) {
    throw std::runtime_error(
        "ggml: custom_sdpa start_pos is outside the KV cache");
  }
  const NamedArgument* mask_arg = find_arg(node, "attn_mask", 4);
  const bool masked = mask_arg != nullptr &&
      mask_arg->arg.kind() == ArgKind::Tensor &&
      valid(mask_arg->arg.as_tensor().id);
  // As in ExecuTorch's kernel, a masked call ignores start_pos and attends
  // the whole cache.
  const int64_t keys = masked ? key_cache.sizes[1] : start + tokens;
  const bool is_causal = bool_arg(node, "is_causal", 6, false);
  if (float_arg(node, "dropout_p", 5, 0.0, true) != 0.0) {
    throw std::runtime_error("ggml: custom_sdpa dropout is unsupported");
  }
  const TensorRef key = active_cache(key_cache, keys);
  const TensorRef val = active_cache(value_cache, keys);
  // flash_attn_ext kernels read the query as F32.
  ggml_tensor* q = query.tensor->type == GGML_TYPE_F32
      ? query.tensor
      : ggml_cast(instance_.context.get(), query.tensor, GGML_TYPE_F32);
  q = ggml_permute(instance_.context.get(), q, 0, 2, 1, 3);
  ggml_tensor* k =
      ggml_permute(instance_.context.get(), key.tensor, 0, 2, 1, 3);
  ggml_tensor* v =
      ggml_permute(instance_.context.get(), val.tensor, 0, 2, 1, 3);

  ggml_tensor* mask = nullptr;
  if (masked) {
    if (is_causal) {
      throw std::runtime_error(
          "ggml: custom_sdpa cannot take a mask and is_causal");
    }
    const TensorRef attn_mask = tensor(mask_arg->arg.as_tensor().id);
    const size_t rank = attn_mask.sizes.size();
    // flash_attn_ext reads [tokens, keys] mask rows without bounds checks.
    if (rank < 2 || attn_mask.sizes[rank - 2] < tokens ||
        attn_mask.sizes[rank - 1] < keys) {
      throw std::runtime_error(
          "ggml: custom_sdpa mask does not cover every query and key");
    }
    mask = ggml_cast(instance_.context.get(), attn_mask.tensor, GGML_TYPE_F16);
  } else if (is_causal && tokens > 1) {
    mask = causal_mask(tokens, keys, start).tensor;
  }
  const double default_scale =
      1.0 / std::sqrt(static_cast<double>(query.sizes.back()));
  const float scale =
      static_cast<float>(float_arg(node, "scale", 7, default_scale, true));
  ggml_tensor* result = attend(q, k, v, mask, scale);
  set_single_output(node, TensorRef{result, query.sizes});
}

void GraphBuilder::lower_rope(const Node& node) {
  // ggml_rope_ext reads strided rows; rotating the [D, heads, tokens] view
  // of a transposed projection then needs no copy.
  const TensorRef input = rows_arg(node, "input", 0);
  const TensorRef positions = tensor_arg(node, "position_ids", 1);
  const ValueId inv_freq = require_arg(node, "inv_freq", 2).arg.as_tensor().id;
  const auto found = rope_factors_.find(inv_freq);
  if (found == rope_factors_.end()) {
    throw std::runtime_error("ggml: rope inv_freq was not indexed at load");
  }
  // The table may be padded past this rope's pairs: index_rope_frequencies.
  const auto pairs = static_cast<int64_t>(
      checked_numel(method_.graph.value(inv_freq).tensor_meta().sizes));
  ggml_tensor* factors = found->second;
  if (ggml_nelements(factors) != pairs) {
    factors = ggml_view_1d(instance_.context.get(), factors, pairs, 0);
  }
  const bool interleaved = bool_arg(node, "interleaved", 3, false);
  const double scale = float_arg(node, "attention_scale", 4, 1.0, true);
  const int n_dims = 2 * static_cast<int>(pairs);
  if (input.sizes.size() != 4 || positions.sizes.size() != 2 ||
      positions.sizes[0] != 1 || positions.sizes[1] != input.sizes[2] ||
      n_dims > input.sizes[3]) {
    throw std::runtime_error(
        "ggml: rope expects input [B,H,T,D] and position_ids [1,T]");
  }
  ggml_context* ctx = instance_.context.get();
  // ggml-cuda fuses a norm into the rope that follows it only if no view
  // nodes sit between them, so the rope reads positions that just reshape a
  // vector from the vector, and an input view that reads its whole storage
  // in order from the storage, e.g. a projection transposed and back.
  ggml_tensor* pos = contiguous(as_i32(positions.tensor));
  while (pos->op == GGML_OP_RESHAPE) {
    pos = pos->src[0];
  }
  if (ggml_nrows(pos) != 1) {
    pos = ggml_reshape_1d(ctx, pos, positions.sizes[1]);
  }
  // ggml-cpu ropes F32 and F16 only; a BF16 input is rotated in F32 and its
  // result rounded back when it is set.
  ggml_tensor* source = input.tensor;
  if (source->type != GGML_TYPE_F32 && source->type != GGML_TYPE_F16) {
    source = ggml_cast(ctx, source, GGML_TYPE_F32);
  }
  // ggml_rope_ext rotates [D, heads, tokens, B]; torch order is [B,H,T,D].
  ggml_tensor* rows = ggml_permute(ctx, source, 0, 2, 1, 3);
  ggml_tensor* storage = rows->view_src;
  bool whole_storage = storage != nullptr && rows->view_offs == 0 &&
      ggml_is_contiguous(rows) && ggml_is_contiguous(storage) &&
      ggml_are_same_shape(rows, storage);
  for (const ggml_tensor* t = rows; whole_storage && t != storage;
       t = t->src[0]) {
    whole_storage = t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
        t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
  }
  if (whole_storage) {
    rows = storage;
  }
  ggml_tensor* rotated = ggml_rope_ext(
      ctx,
      rows,
      pos,
      factors,
      n_dims,
      interleaved ? GGML_ROPE_TYPE_NORMAL : GGML_ROPE_TYPE_NEOX,
      /*n_ctx_orig=*/0,
      /*freq_base=*/1.0f,
      /*freq_scale=*/1.0f,
      /*ext_factor=*/0.0f,
      static_cast<float>(scale),
      /*beta_fast=*/0.0f,
      /*beta_slow=*/0.0f);
  set_single_view(
      node, TensorRef{ggml_permute(ctx, rotated, 0, 2, 1, 3), input.sizes});
}

// native::gated_delta_rule's [B, T, H, D] query, key and value are ggml's
// [D, H, T, B], the layout ggml_gated_delta_net takes, and its value-major
// [B, H, V, K] state is that op's [S, S, H, B] state, so only g and beta
// gain a unit dimension. The op scales by 1 / sqrt(K) and exponentiates g
// itself, and its result holds the output, then the final state.
void GraphBuilder::lower_gated_delta_rule(const Node& node) {
  const TensorRef query = rows_arg(node, "query", 0);
  const TensorRef key = rows_arg(node, "key", 1);
  const TensorRef value = rows_arg(node, "value", 2);
  const TensorRef g = tensor_arg(node, "g", 3);
  const TensorRef beta = tensor_arg(node, "beta", 4);
  const TensorRef state = tensor_arg(node, "state", 5);
  if (query.sizes.size() != 4 || key.sizes != query.sizes ||
      value.sizes.size() != 4 || node.outputs.size() != 2) {
    throw std::runtime_error(
        "ggml: gated_delta_rule expects query, key and value [B,T,H,D]");
  }
  const int64_t batch = query.sizes[0];
  const int64_t tokens = query.sizes[1];
  const int64_t heads = query.sizes[2];
  const int64_t dim = query.sizes[3];
  const int64_t snapshots = int_arg(node, "snapshots", 7, 1);
  std::vector<int64_t> state_sizes{batch, heads, dim, dim};
  if (snapshots > 1) {
    state_sizes.insert(state_sizes.begin() + 1, snapshots);
  }
  if (value.sizes != query.sizes || state.sizes != state_sizes) {
    throw std::runtime_error(
        "ggml: gated_delta_rule needs equal key and value head dims");
  }
  if (snapshots > 1 && batch != 1) {
    throw std::runtime_error(
        "ggml: gated_delta_rule snapshots need a batch of 1");
  }
  ggml_context* ctx = instance_.context.get();
  ggml_tensor* q = as_f32(query.tensor);
  ggml_tensor* k = as_f32(key.tensor);
  if (bool_arg(node, "qk_l2norm", 6, false)) {
    // x * rsqrt(sum(x^2) + eps) is rms_norm with eps / D, over sqrt(D).
    // ggml_l2_norm divides by max(norm, eps) instead, which differs for
    // small norms.
    const float inv_sqrt_dim = 1.0f / std::sqrt(static_cast<float>(dim));
    const float eps = 1e-6f / static_cast<float>(dim);
    q = ggml_scale(ctx, ggml_rms_norm(ctx, q, eps), inv_sqrt_dim);
    k = ggml_scale(ctx, ggml_rms_norm(ctx, k, eps), inv_sqrt_dim);
  } else if (!ggml_are_same_stride(q, k)) {
    q = contiguous(q);
    k = contiguous(k);
  }
  const auto per_head = [&](ggml_tensor* t) {
    return ggml_reshape_4d(ctx, contiguous(as_f32(t)), 1, heads, tokens, batch);
  };
  ggml_tensor* v = as_f32(value.tensor);
  ggml_tensor* gate = per_head(g.tensor);
  ggml_tensor* rate = per_head(beta.tensor);
  // ggml writes K snapshots, newest first, but only the last n_tokens of
  // them when n_tokens < K, and only the newest when n_tokens > K: the
  // tokens before the last S run first, and the input's newest states fill
  // the slots the call leaves.
  ggml_tensor* states = contiguous(as_f32(state.tensor));
  ggml_tensor* initial = states;
  const size_t row = ggml_row_size(GGML_TYPE_F32, dim);
  const size_t state_bytes = row * dim * heads * batch;
  if (snapshots > 1) {
    initial = ggml_view_4d(
        ctx, states, dim, dim, heads, 1, row, row * dim, state_bytes, 0);
  }
  const auto tokens_of = [&](ggml_tensor* t, int64_t start, int64_t count) {
    return ggml_view_4d(
        ctx,
        t,
        t->ne[0],
        t->ne[1],
        count,
        t->ne[3],
        t->nb[1],
        t->nb[2],
        t->nb[3],
        static_cast<size_t>(start) * t->nb[2]);
  };
  // [out, newest states]; out covers `count` tokens from `start`.
  const auto run =
      [&](ggml_tensor* from, int64_t start, int64_t count, int64_t slots) {
        const bool whole = start == 0 && count == tokens;
        return ggml_gated_delta_net(
            ctx,
            whole ? q : contiguous(tokens_of(q, start, count)),
            whole ? k : contiguous(tokens_of(k, start, count)),
            whole ? v : contiguous(tokens_of(v, start, count)),
            whole ? gate : contiguous(tokens_of(gate, start, count)),
            whole ? rate : contiguous(tokens_of(rate, start, count)),
            from,
            slots);
      };
  const auto out_of = [&](ggml_tensor* result, int64_t count) {
    return ggml_view_4d(
        ctx,
        result,
        dim,
        heads,
        count,
        batch,
        row,
        row * heads,
        row * heads * count,
        0);
  };
  const auto states_of =
      [&](ggml_tensor* result, int64_t count, int64_t slots) {
        return ggml_view_4d(
            ctx,
            result,
            dim,
            dim,
            heads,
            slots * batch,
            row,
            row * dim,
            row * dim * heads,
            row * heads * count * batch);
      };
  ggml_tensor* out = nullptr;
  ggml_tensor* final_states = nullptr;
  if (snapshots == 1) {
    ggml_tensor* result = run(initial, 0, tokens, 1);
    out = out_of(result, tokens);
    final_states = states_of(result, tokens, 1);
  } else if (tokens > snapshots) {
    const int64_t head = tokens - snapshots;
    ggml_tensor* first = run(initial, 0, head, 1);
    ggml_tensor* last =
        run(contiguous(states_of(first, head, 1)), head, snapshots, snapshots);
    out = ggml_concat(
        ctx, out_of(first, head), out_of(last, snapshots), /*dim=*/2);
    final_states = states_of(last, snapshots, snapshots);
  } else {
    ggml_tensor* result = run(initial, 0, tokens, snapshots);
    out = out_of(result, tokens);
    final_states = states_of(result, tokens, tokens);
    if (tokens < snapshots) {
      ggml_tensor* kept = ggml_view_4d(
          ctx,
          states,
          dim,
          dim,
          heads,
          snapshots - tokens,
          row,
          row * dim,
          state_bytes,
          0);
      final_states = ggml_concat(ctx, final_states, kept, /*dim=*/3);
    }
  }
  if (const ValueId id = node.outputs[0].value_id; valid(id)) {
    set_as_output_type(id, TensorRef{out, value.sizes});
  }
  if (const ValueId id = node.outputs[1].value_id; valid(id)) {
    set_as_output_type(id, TensorRef{final_states, state.sizes});
  }
}

// set_rows into an F16 destination and attention over F16 keys round F32
// values exactly like a cast, so they can read a fresh F32 -> F16 cast's
// source directly. ggml_cast is a CPY whose destination is its own result.
// Skipping the cast moves the read of its source to the consumer, so a
// source in a persistent buffer or in storage the graph writes in place
// keeps its cast.
ggml_tensor* GraphBuilder::skip_f16_cast(ggml_tensor* rows) const {
  ggml_tensor* source = rows->src[0];
  if (rows->type != GGML_TYPE_F16 || rows->op != GGML_OP_CPY ||
      rows->src[1] != rows || source->type != GGML_TYPE_F32 ||
      !ggml_are_same_shape(rows, source) || !ggml_is_contiguous_rows(source)) {
    return rows;
  }
  const ggml_tensor* root = storage_root(source);
  return persistent_storage_.contains(root) || written_storage_.contains(root)
      ? rows
      : source;
}

void GraphBuilder::lower_index_put(const Node& node) {
  const TensorRef self = tensor_arg(node, "self", 0);
  const Argument& indices_arg = require_arg(node, "indices", 1).arg;
  // set_rows reads rows with any outer strides, so the values may be a
  // deferred permutation.
  const TensorRef values = rows_arg(node, "values", 2);
  const size_t rank = self.sizes.size();
  const std::vector<ValueId> indices =
      indices_arg.kind() == ArgKind::OptionalTensorList
      ? indices_arg.as_optional_tensor_list().ids
      : std::vector<ValueId>{};
  const auto is_index = [](ValueId id) { return valid(id); };
  const bool rows_only = rank >= 2 && indices.size() == rank - 1 &&
      is_index(indices.back()) &&
      std::none_of(indices.begin(), indices.end() - 1, is_index);
  const TensorRef index = rows_only ? tensor(indices.back()) : TensorRef{};
  std::vector<int64_t> row_sizes = self.sizes;
  if (rows_only && index.sizes.size() == 1) {
    row_sizes[rank - 2] = index.sizes[0];
  }
  if (!rows_only || index.sizes.size() != 1 || values.sizes != row_sizes ||
      bool_arg(node, "accumulate", 3, false)) {
    throw std::runtime_error(
        "ggml: index_put_ only supports writing whole rows along dim -2");
  }
  const ScalarType index_dtype =
      method_.graph.value(indices.back()).tensor_meta().dtype;
  if (index_dtype != ScalarType::Long && index_dtype != ScalarType::Int) {
    throw std::runtime_error("ggml: index_put_ indices must be int64 or int32");
  }
  check_row_indices(indices.back(), self.sizes[rank - 2]);
  ggml_tensor* rows = values.tensor->type == GGML_TYPE_F16
      ? values.tensor
      : as_f32(values.tensor);
  if (self.tensor->type == GGML_TYPE_F16) {
    rows = skip_f16_cast(rows);
  }
  invalidate_cached_transforms(self.tensor);
  mark_written(self.tensor);
  ggml_tensor* result = ggml_set_rows(
      instance_.context.get(), self.tensor, rows, as_i32(index.tensor));
  expand_write(result);
  set_single_output(node, TensorRef{result, self.sizes});
}

namespace {

void check_attention_mask(
    const std::vector<int64_t>& sizes,
    int64_t tokens,
    int64_t keys) {
  const size_t rank = sizes.size();
  if (rank < 2 || rank > 4 ||
      (sizes[rank - 2] != tokens && sizes[rank - 2] != 1) ||
      sizes.back() != keys) {
    throw std::runtime_error("ggml: attention mask must end in [T|1, S]");
  }
}

// An F32 additive mask as soft_max_ext's bias: contiguous, a row per query,
// broadcasting over the query's `heads` and `batch` as soft_max_ext requires.
ggml_tensor* attention_bias(
    ggml_context* ctx,
    const TensorRef& mask,
    int64_t tokens,
    int64_t keys,
    int64_t heads,
    int64_t batch) {
  check_attention_mask(mask.sizes, tokens, keys);
  ggml_tensor* bias = mask.tensor;
  if (heads % bias->ne[2] != 0 || batch % bias->ne[3] != 0) {
    throw std::runtime_error(
        "ggml: attention mask must broadcast over the query's batch and heads");
  }
  if (bias->ne[1] != tokens) {
    return ggml_repeat_4d(ctx, bias, keys, tokens, bias->ne[2], bias->ne[3]);
  }
  return ggml_is_contiguous(bias) ? bias : ggml_cont(ctx, bias);
}

// Each row of `rows` where `keep` is 1, else zeros. As in lower_where, a row
// select, so that no infinity of a dropped row reaches the result.
ggml_tensor*
rows_or_zeros(ggml_context* ctx, ggml_tensor* rows, ggml_tensor* keep) {
  const int64_t width = rows->ne[0];
  const int64_t count = ggml_nrows(rows);
  ggml_tensor* flat = ggml_reshape_3d(ctx, rows, width, 1, count);
  ggml_tensor* candidates =
      ggml_concat(ctx, ggml_fill(ctx, flat, 0.0f), flat, /*dim=*/1);
  ggml_tensor* picks =
      ggml_cast(ctx, ggml_reshape_2d(ctx, keep, 1, count), GGML_TYPE_I32);
  return ggml_reshape_4d(
      ctx,
      ggml_get_rows(ctx, candidates, picks),
      width,
      rows->ne[1],
      rows->ne[2],
      rows->ne[3]);
}

// softmax(scale * q k^T + bias) v unfused in F32, as llama.cpp attends with a
// KQ bias. q [D, T, H, B], k [D, S, Hkv, B] and v [Dv, S, Hkv, B] (ggml
// order) under bias [S, T, H|1, B|1] give [Dv, T, H, B], torch's [B, H, T, Dv].
// A query whose bias row is all -inf attends no key, and torch's SDPA gives it
// zeros; softmax would divide 0 by 0, so it attends under a zero bias instead
// and its result is zeroed.
ggml_tensor* biased_attention(
    ggml_context* ctx,
    ggml_tensor* q,
    ggml_tensor* k,
    ggml_tensor* v,
    ggml_tensor* bias,
    float scale) {
  // x / 2 + FLT_MAX > 0 for every x but -inf and NaN.
  constexpr float kMax = std::numeric_limits<float>::max();
  ggml_tensor* attends = ggml_step(
      ctx,
      ggml_sum_rows(
          ctx, ggml_step(ctx, ggml_scale_bias(ctx, bias, 0.5f, kMax))));
  ggml_tensor* scores = ggml_mul_mat(ctx, k, q);
  ggml_prec_set_acc(scores, GGML_PREC_F32);
  ggml_tensor* weights = ggml_soft_max_ext(
      ctx, scores, rows_or_zeros(ctx, bias, attends), scale, 0.0f);
  ggml_tensor* result =
      ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), weights);
  ggml_prec_set_acc(result, GGML_PREC_F32);
  return ggml_mul(ctx, result, attends);
}

} // namespace

ggml_tensor* GraphBuilder::attention_mask(
    ValueId id,
    int64_t tokens,
    int64_t start,
    int64_t keys) {
  const TensorRef mask = tensor(id);
  const size_t rank = mask.sizes.size();
  check_attention_mask(mask.sizes, tokens, keys);
  // Out-of-place repeat/scale/mul results, and views of them, are stable
  // until an explicit graph write to their storage (which invalidates this
  // cache). Reuse their additive F16 mask across attention ops; never cache
  // writable inputs.
  const ggml_tensor* root = storage_root(mask.tensor);
  const bool reusable = root->op == GGML_OP_REPEAT ||
      root->op == GGML_OP_SCALE || root->op == GGML_OP_MUL;
  const auto cache_key = std::make_pair(id, tokens);
  if (reusable) {
    const auto found = attention_masks_.find(cache_key);
    if (found != attention_masks_.end()) {
      return found->second;
    }
  }
  ggml_context* ctx = instance_.context.get();
  ggml_tensor* additive = mask.tensor;
  const bool boolean =
      method_.graph.value(id).tensor_meta().dtype == ScalarType::Bool;
  if (boolean) {
    // max - max is exactly 0; -max saturates to -inf in F16.
    constexpr float kMax = std::numeric_limits<float>::max();
    additive =
        ggml_scale_bias(ctx, contiguous(as_f32(mask.tensor)), kMax, -kMax);
  }
  // flash_attn_ext broadcasts the mask over heads and batch but reads one
  // row per query.
  if (mask.sizes[rank - 2] != tokens) {
    std::vector<int64_t> rows = mask.sizes;
    rows[rank - 2] = tokens;
    additive = ggml_repeat(
        ctx, as_f32(additive), new_tensor(ctx, GGML_TYPE_F32, rows));
  }
  // flash_attn_ext needs a contiguous F16 mask. soft_max_ext, without it,
  // reads an F32 mask as the reference GGUF runtime's does; a bool mask stays
  // F16, where -max saturates to that runtime's -inf.
  const ggml_type type =
      flash_attention_ || boolean ? GGML_TYPE_F16 : GGML_TYPE_F32;
  ggml_tensor* result = additive->type == type ? contiguous(additive)
                                               : ggml_cast(ctx, additive, type);
  if (start > 0) {
    // The columns from the start; one query's row needs no copy.
    result = contiguous(ggml_view_4d(
        ctx,
        result,
        keys - start,
        result->ne[1],
        result->ne[2],
        result->ne[3],
        result->nb[1],
        result->nb[2],
        result->nb[3],
        start * result->nb[0]));
  }
  if (reusable) {
    attention_masks_.emplace(cache_key, result);
  }
  return result;
}

// An F32 key or value is cast to F16 before flash attention, as the reference
// GGUF runtime does, unless f32_attention_kv_for_testing is set.
ggml_tensor* GraphBuilder::attention_kv(ggml_tensor* kv) const {
  return !f32_attention_kv_ && kv->type == GGML_TYPE_F32
      ? ggml_cast(instance_.context.get(), kv, GGML_TYPE_F16)
      : kv;
}

void GraphBuilder::lower_sdpa(const Node& node) {
  // flash_attn_ext takes strided q/k/v with contiguous rows, e.g. the
  // head-transposed projections, without copies.
  const TensorRef query = rows_arg(node, "query", 0);
  const TensorRef key = rows_arg(node, "key", 1);
  const TensorRef val = rows_arg(node, "value", 2);
  const bool is_causal = bool_arg(node, "is_causal", 5, false);
  if (query.sizes.size() != 4 || key.sizes.size() != 4 ||
      val.sizes.size() != 4 ||
      float_arg(node, "dropout_p", 4, 0.0, true) != 0.0) {
    throw std::runtime_error(
        "ggml: scaled_dot_product_attention expects [B,H,T,D] without dropout");
  }
  if (!sdpa_shapes_compatible(query.sizes, key.sizes, val.sizes)) {
    throw std::runtime_error(
        "ggml: scaled_dot_product_attention q/k/v shapes are incompatible");
  }
  const int64_t tokens = query.sizes[2];
  int64_t keys = key.sizes[2];
  ggml_tensor* k = key.tensor;
  ggml_tensor* v = val.tensor;
  ggml_tensor* mask = nullptr;
  ggml_tensor* bias = nullptr;
  ggml_context* ctx = instance_.context.get();
  const NamedArgument* mask_arg = find_arg(node, "attn_mask", 3);
  if (mask_arg != nullptr && mask_arg->arg.kind() == ArgKind::Tensor &&
      valid(mask_arg->arg.as_tensor().id)) {
    if (is_causal) {
      throw std::runtime_error("ggml: sdpa cannot take a mask and is_causal");
    }
    const ValueId mask_id = mask_arg->arg.as_tensor().id;
    const auto extent = key_extents_.find(mask_id);
    const auto found = key_starts_.find(mask_id);
    const int64_t start = found == key_starts_.end() ? 0 : found->second;
    if (extent != key_extents_.end() || start > 0) {
      // Every query masks the keys past the extent and before the start:
      // attend the keys between.
      if (extent != key_extents_.end()) {
        keys = extent->second;
      }
      const auto attended = [&](ggml_tensor* t) {
        return ggml_view_4d(
            ctx,
            t,
            t->ne[0],
            keys - start,
            t->ne[2],
            t->ne[3],
            t->nb[1],
            t->nb[2],
            t->nb[3],
            start * t->nb[1]);
      };
      k = attended(k);
      v = attended(v);
    }
    // flash_attn_ext reads its mask in F16, which rounds an F32 additive
    // bias, such as a relative position score, by up to 2^-11 of its value.
    if (method_.graph.value(mask_id).tensor_meta().dtype == ScalarType::Float) {
      bias = attention_bias(
          ctx, tensor(mask_id), tokens, keys, query.sizes[1], query.sizes[0]);
    } else {
      mask = attention_mask(mask_id, tokens, start, keys);
    }
  } else if (is_causal) {
    mask = causal_mask(tokens, keys, 0).tensor;
  }
  const double default_scale =
      1.0 / std::sqrt(static_cast<double>(query.sizes.back()));
  const float scale =
      static_cast<float>(float_arg(node, "scale", 6, default_scale, true));
  if (bias != nullptr) {
    set_single_output(
        node,
        TensorRef{
            biased_attention(ctx, as_f32(query.tensor), k, v, bias, scale),
            {query.sizes[0], query.sizes[1], tokens, val.sizes[3]}});
    return;
  }
  // The kernels read the query as F32 and round it to the F16 key's dot
  // product type themselves (CPU vec_dot, Metal and CUDA shared memory), so
  // an F32 -> F16 cast that only makes the query match an F16 cache for
  // torch's SDPA is the identity on the result. Use its F32 source, where
  // skip_f16_cast allows, rather than round trip through F16.
  ggml_tensor* q = query.tensor;
  if (key.tensor->type == GGML_TYPE_F16) {
    q = skip_f16_cast(q);
  }
  ggml_tensor* result = attend(as_f32(q), k, v, mask, scale);
  // attend returns [Dv, H, T, B]; torch order is [B, H, T, Dv].
  set_single_view(
      node,
      TensorRef{
          ggml_permute(ctx, result, 0, 2, 1, 3),
          {query.sizes[0], query.sizes[1], tokens, val.sizes[3]}});
}

// Writes this step's K/V into the cache rows the executor uploads, then
// attends the layer's rows under the uploaded mask: a prefix, or all of a
// ring layer. Q/K/V are [B,H,T,D].
void GraphBuilder::lower_update_and_attend(const Node& node) {
  if (offgraph_cache_ == nullptr) {
    throw std::runtime_error(
        "ggml: kvcache.update_and_attend needs an off-graph KV cache; create "
        "the context with the llm_cache_registry_key option");
  }
  const TensorRef query = rows_arg(node, "q", 0);
  const TensorRef key = rows_arg(node, "k", 1);
  const TensorRef val = rows_arg(node, "v", 2);
  const int64_t layer = int_arg(node, "layer_id", 4, -1);
  const auto num_layers = static_cast<int64_t>(offgraph_cache_->layers.size());
  if (layer < 0 || layer >= num_layers) {
    throw std::runtime_error(
        "ggml: update_and_attend layer_id " + std::to_string(layer) +
        " is outside the cache's " + std::to_string(num_layers) + " layers");
  }
  const auto [k_cache, v_cache, window, ring] =
      offgraph_cache_->layers[static_cast<size_t>(layer)];
  if (query.sizes.size() != 4 || key.sizes.size() != 4 ||
      val.sizes.size() != 4 || query.sizes[0] != 1 || key.sizes[0] != 1 ||
      val.sizes[0] != 1) {
    throw std::runtime_error(
        "ggml: update_and_attend expects batch-1 [B,H,T,D] q/k/v");
  }
  const int64_t tokens = query.sizes[2];
  if (key.sizes != val.sizes || key.sizes[2] != tokens ||
      key.sizes[3] != query.sizes[3] || key.sizes[1] <= 0 ||
      query.sizes[1] % key.sizes[1] != 0) {
    throw std::runtime_error(
        "ggml: update_and_attend q/k/v shapes are incompatible");
  }
  if (k_cache->ne[0] != key.sizes[3] || k_cache->ne[2] != key.sizes[1]) {
    throw std::runtime_error(
        "ggml: update_and_attend layer " + std::to_string(layer) +
        " K/V shape disagrees with the cache geometry");
  }
  const int64_t keys = ring ? k_cache->ne[1] : offgraph_cache_->keys;
  ggml_context* ctx = instance_.context.get();
  if (!instance_.offgraph) {
    instance_.offgraph = OffGraphUploads{.tokens = tokens};
  } else if (instance_.offgraph->tokens != tokens) {
    throw std::runtime_error(
        "ggml: every update_and_attend in a method must see the same tokens");
  }
  std::vector<OffGraphUploads::Group>& groups = instance_.offgraph->groups;
  auto group =
      std::ranges::find(groups, window, &OffGraphUploads::Group::window);
  if (group == groups.end()) {
    ggml_tensor* rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tokens);
    ggml_format_name(rows, "kv_cache.rows.w%d", window);
    ggml_set_input(rows);
    ggml_tensor* mask = new_tensor(ctx, GGML_TYPE_F16, {1, 1, tokens, keys});
    ggml_format_name(mask, "kv_cache.mask.w%d", window);
    ggml_set_input(mask);
    groups.push_back(OffGraphUploads::Group{
        .window = window,
        .layer = static_cast<int>(layer),
        .rows = instance_.uploads.size(),
        .mask = instance_.uploads.size() + 1,
        .keys = keys});
    instance_.uploads.push_back(Upload{.tensor = rows});
    instance_.uploads.push_back(Upload{.tensor = mask});
    group = groups.end() - 1;
  } else if (group->keys != keys) {
    throw std::runtime_error(
        "ggml: update_and_attend layers with one window must hold the same "
        "rows");
  }
  ggml_tensor* rows = instance_.uploads[group->rows].tensor;
  ggml_tensor* mask = instance_.uploads[group->mask].tensor;

  const auto write = [&](ggml_tensor* cache, ggml_tensor* step) {
    // set_rows converts F32 to either cache type, but not F16 to F32 on
    // every backend.
    ggml_tensor* source =
        cache->type == GGML_TYPE_F16 && step->type == GGML_TYPE_F16
        ? skip_f16_cast(step)
        : as_f32(step);
    ggml_tensor* written = ggml_set_rows(ctx, cache, source, rows);
    ggml_build_forward_expand(instance_.graph, written);
    // Viewing the write orders the read after it.
    return ggml_view_3d(
        ctx,
        written,
        cache->ne[0],
        keys,
        cache->ne[2],
        cache->nb[1],
        cache->nb[2],
        0);
  };
  ggml_tensor* k = write(k_cache, key.tensor);
  ggml_tensor* v = write(v_cache, val.tensor);

  ggml_tensor* q = query.tensor;
  if (k_cache->type == GGML_TYPE_F16) {
    q = skip_f16_cast(q);
  }
  const auto scale = static_cast<float>(float_arg(node, "scale", 5, 1.0));
  ggml_tensor* result = attend(as_f32(q), k, v, mask, scale);
  // attend returns [Dv, H, T, B]; torch order is [B, H, T, Dv].
  TensorRef out{
      ggml_permute(ctx, result, 0, 2, 1, 3),
      {query.sizes[0], query.sizes[1], tokens, val.sizes[3]}};
  const std::vector<ValueId> ids = output_ids(node);
  const ggml_type out_type = ids.empty()
      ? GGML_TYPE_F32
      : compute_type(method_.graph.value(ids.front()).tensor_meta());
  if (out_type != GGML_TYPE_F32) {
    out.tensor = ggml_cast(ctx, out.tensor, out_type);
    set_single_output(node, out);
  } else {
    set_single_view(node, out);
  }
}

} // namespace ptn::ggml_detail
