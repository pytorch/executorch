// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/vulkan/passes/LowerHFAttention.h>

#include <algorithm>
#include <any>
#include <array>
#include <cmath>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <executorch/backends/native/runtime/graph/Argument.h>
#include <executorch/backends/native/runtime/graph/Node.h>
#include <executorch/backends/native/runtime/graph/ScalarType.h>
#include <executorch/backends/native/runtime/graph/utils/GraphUtils.h>
#include <executorch/backends/native/runtime/vulkan/passes/LowerSDPA.h>

namespace ptn::vulkan {
namespace {

constexpr std::string_view kSDPA =
    "torch.ops.aten.scaled_dot_product_attention.default";
constexpr std::string_view kRope = "torch.ops.native.rope.default";
constexpr std::string_view kIndexPut = "torch.ops.aten.index_put_.default";
constexpr std::string_view kAdd = "torch.ops.aten.add.Tensor";
constexpr std::string_view kArange = "torch.ops.aten.arange.start_step";
constexpr std::string_view kLe = "torch.ops.aten.le.Tensor";
constexpr std::array<std::string_view, 2> kPermutes{
    "torch.ops.aten.permute.default",
    "torch.ops.aten.permute_copy.default"};
constexpr std::array<std::string_view, 2> kUnsqueezes{
    "torch.ops.aten.unsqueeze.default",
    "torch.ops.aten.unsqueeze_copy.default"};
constexpr std::array<std::string_view, 2> kViews{
    "torch.ops.aten.view.default",
    "torch.ops.aten.view_copy.default"};
constexpr std::array<std::string_view, 2> kExpands{
    "torch.ops.aten.expand.default",
    "torch.ops.aten.expand_copy.default"};
constexpr std::array<std::string_view, 2> kAliases{
    "torch.ops.aten.alias.default",
    "torch.ops.aten.alias_copy.default"};
constexpr std::string_view kClone = "torch.ops.aten.clone.default";
constexpr std::array<std::string_view, 2> kSlices{
    "torch.ops.aten.slice.Tensor",
    "torch.ops.aten.slice_copy.Tensor"};
constexpr const char* kSelectAsSymInt =
    "torch.ops.et_vk.select_as_symint.default";
constexpr const char* kPrepack = "torch.ops.et_vk.prepack.default";
constexpr const char* kRopeHF = "torch.ops.et_vk.apply_rotary_emb_hf.default";
constexpr const char* kUpdateCache = "torch.ops.llama.update_cache.default";
constexpr const char* kCustomSDPA = "torch.ops.llama.custom_sdpa.default";

template <size_t N>
bool is_any(
    std::string_view target,
    const std::array<std::string_view, N>& names) {
  return std::ranges::find(names, target) != names.end();
}

bool is_int(const Argument* arg, int64_t value) {
  return arg != nullptr && arg->kind() == ArgKind::Int &&
      !valid(arg->as_int().id) && arg->as_int().value == value;
}

bool is_int_list(const Argument* arg, const std::vector<int64_t>& values) {
  return arg != nullptr && arg->kind() == ArgKind::IntList &&
      arg->as_int_list().ids.empty() && arg->as_int_list().values == values;
}

// Absent optional arguments take their schema default.
bool is_int_or_absent(const Argument* arg, int64_t value) {
  return arg == nullptr || is_int(arg, value);
}

bool is_graph_input(const Graph& graph, ValueId id) {
  return std::ranges::find(graph.input_ids, id) != graph.input_ids.end();
}

const Node* producer(const Graph& graph, ValueId id) {
  const NodeId producer_id = graph.value(id).producer_id;
  if (!valid(producer_id) || !graph.node(producer_id).is_call()) {
    return nullptr;
  }
  return &graph.node(producer_id);
}

// Graph outputs are consumed by the output node; they are replaced separately.
bool only_consumer(const Graph& graph, ValueId id, NodeId consumer) {
  return std::ranges::all_of(
      graph.value(id).consumer_ids, [&](NodeId consumer_id) {
        return consumer_id == consumer || graph.node(consumer_id).is_output();
      });
}

bool outputs_are_dead(const Graph& graph, const Node& node) {
  return !node.output_value_ids().empty() &&
      std::ranges::all_of(node.output_value_ids(), [&](ValueId id) {
        return graph.value(id).consumer_ids.empty() &&
            std::ranges::find(graph.output_ids, id) == graph.output_ids.end();
      });
}

const std::vector<int64_t>& sizes_of(const Graph& graph, ValueId id) {
  return graph.value(id).tensor_meta().sizes;
}

// Whisper's attention materializes permuted q/k/v with .contiguous()
// (aten.clone) where Llama's feeds the permute straight into SDPA / the
// cache write. The clone only realizes layout, so matching looks through it.
ValueId uncloned(const Graph& graph, ValueId id) {
  while (const Node* node = producer(graph, id)) {
    if (node->target != kClone) {
      break;
    }
    const std::optional<ValueId> self = tensor_id(find_arg(*node, "self", 0));
    if (!self) {
      break;
    }
    id = *self;
  }
  return id;
}

// Returns x for permute(x, [0, 2, 1, 3]).
std::optional<ValueId> unpermuted(const Graph& graph, ValueId id) {
  id = uncloned(graph, id);
  const Node* node = producer(graph, id);
  if (node == nullptr || !is_any(node->target, kPermutes) ||
      !is_int_list(find_arg(*node, "dims", 1), {0, 2, 1, 3})) {
    return std::nullopt;
  }
  return tensor_id(find_arg(*node, "self", 0));
}

struct Rope {
  ValueId input; // [1, T, H, D], before the head-major permute
  ValueId position_ids;
  ValueId inv_freq;
  double attention_scale;
};

std::optional<Rope> match_rope(const Graph& graph, ValueId id) {
  id = uncloned(graph, id);
  const Node* node = producer(graph, id);
  if (node == nullptr || node->target != kRope ||
      !is_bool_or_absent(find_arg(*node, "interleaved", 3), false)) {
    return std::nullopt;
  }
  const std::optional<ValueId> input = tensor_id(find_arg(*node, "input", 0));
  const std::optional<ValueId> position_ids =
      tensor_id(find_arg(*node, "position_ids", 1));
  const std::optional<ValueId> inv_freq =
      tensor_id(find_arg(*node, "inv_freq", 2));
  const std::optional<double> scale =
      float_or_absent(find_arg(*node, "attention_scale", 4), 1.0);
  if (!input || !position_ids || !inv_freq || !scale) {
    return std::nullopt;
  }
  const std::optional<ValueId> unpermuted_input = unpermuted(graph, *input);
  if (!unpermuted_input) {
    return std::nullopt;
  }
  return Rope{*unpermuted_input, *position_ids, *inv_freq, *scale};
}

struct CacheWrite {
  NodeId node_id;
  ValueId cache;
  ValueId cache_position;
  ValueId values;
};

// index_put_(cache, [None, None, cache_position], values) on a [1, H, S, D]
// buffer.
std::optional<CacheWrite> match_cache_write(const Graph& graph, ValueId id) {
  const Node* node = producer(graph, id);
  if (node == nullptr || node->target != kIndexPut ||
      !is_bool_or_absent(find_arg(*node, "accumulate", 3), false)) {
    return std::nullopt;
  }
  const std::optional<ValueId> cache = tensor_id(find_arg(*node, "self", 0));
  const Argument* indices = find_arg(*node, "indices", 1);
  const std::optional<ValueId> values = tensor_id(find_arg(*node, "values", 2));
  if (!cache || !values || indices == nullptr ||
      indices->kind() != ArgKind::OptionalTensorList ||
      graph.value(*cache).role != ValueRole::Buffer) {
    return std::nullopt;
  }
  const std::vector<ValueId>& ids = indices->as_optional_tensor_list().ids;
  if (ids.size() != 3 || valid(ids[0]) || valid(ids[1]) || !valid(ids[2])) {
    return std::nullopt;
  }
  return CacheWrite{graph.value(id).producer_id, *cache, ids[2], *values};
}

// Returns x for op(x, ...) when op is one of names.
template <size_t N>
std::optional<ValueId> operand_of(
    const Graph& graph,
    ValueId id,
    const std::array<std::string_view, N>& names) {
  const Node* node = producer(graph, id);
  if (node == nullptr || !is_any(node->target, names)) {
    return std::nullopt;
  }
  return tensor_id(find_arg(*node, "self", 0));
}

// arange(0, cache_len), optionally plus HF's kv_offset, a one-element constant
// returned in `offset`. HF static caches set it to 0; the pass cannot read it,
// so the rewrite marks it for the engine to check.
bool is_kv_index(
    const Graph& graph,
    ValueId id,
    int64_t cache_len,
    std::optional<ValueId>& offset) {
  const Node* node = producer(graph, id);
  if (node != nullptr && node->target == kAdd) {
    const std::optional<ValueId> self = tensor_id(find_arg(*node, "self", 0));
    offset = tensor_id(find_arg(*node, "other", 1));
    if (!self || !offset || !is_int_or_absent(find_arg(*node, "alpha", 2), 1) ||
        is_graph_input(graph, *offset) || producer(graph, *offset) != nullptr ||
        graph.value(*offset).tensor_meta().numel() != 1) {
      return false;
    }
    node = producer(graph, *self);
  }
  return node != nullptr && node->target == kArange &&
      is_int(find_arg(*node, "start", 0), 0) &&
      is_int(find_arg(*node, "end", 1), cache_len) &&
      is_int_or_absent(find_arg(*node, "step", 2), 1);
}

// The base value under a chain of unsqueeze/alias/clone wrappers.
ValueId source_through_wrappers(const Graph& graph, ValueId id) {
  while (true) {
    id = uncloned(graph, id);
    if (const std::optional<ValueId> inner =
            operand_of(graph, id, kUnsqueezes)) {
      id = *inner;
      continue;
    }
    if (const std::optional<ValueId> inner = operand_of(graph, id, kAliases)) {
      id = *inner;
      continue;
    }
    return id;
  }
}

// The attention's query, key and value before their head-major permutes.
using Qkv = std::array<ValueId, 3>;

// The number of query tokens: a literal equal to the static lengths of
// cache_position and the query, or the SymInt that sizes the token axis of the
// view producing the query, key or value. A dimension of another input with
// the same declared extents can hold a different length at run time.
bool is_token_count(
    const Graph& graph,
    const Argument* arg,
    ValueId cache_position,
    const Qkv& qkv) {
  if (arg == nullptr || arg->kind() != ArgKind::Int) {
    return false;
  }
  const IntArg& count = arg->as_int();
  if (!valid(count.id)) {
    const TensorMeta& positions = graph.value(cache_position).tensor_meta();
    const TensorMeta& query = graph.value(qkv[0]).tensor_meta();
    return positions.sizes.size() == 1 && query.sizes.size() > 1 &&
        positions.lower_bounds.empty() && query.lower_bounds.empty() &&
        count.value == positions.sizes[0] && count.value == query.sizes[1];
  }
  return std::ranges::any_of(qkv, [&](ValueId id) {
    const Node* view = producer(graph, id);
    if (view == nullptr || !is_any(view->target, kViews)) {
      return false;
    }
    const Argument* size = find_arg(*view, "size", 1);
    return size != nullptr && size->kind() == ArgKind::IntList &&
        size->as_int_list().ids.size() > 1 &&
        size->as_int_list().ids[1] == count.id;
  });
}

// cache_position[0:1], through clones and aliases.
bool is_first_position(const Graph& graph, ValueId id, ValueId cache_position) {
  while (true) {
    id = uncloned(graph, id);
    const std::optional<ValueId> inner = operand_of(graph, id, kAliases);
    if (!inner) {
      break;
    }
    id = *inner;
  }
  const Node* node = producer(graph, id);
  return node != nullptr && is_any(node->target, kSlices) &&
      tensor_id(find_arg(*node, "self", 0)) == cache_position &&
      is_int_or_absent(find_arg(*node, "dim", 1), 0) &&
      is_int_or_absent(find_arg(*node, "start", 2), 0) &&
      is_int(find_arg(*node, "end", 3), 1) &&
      is_int_or_absent(find_arg(*node, "step", 4), 1);
}

// int32 and int64 positions are exact, as the lowered kernels use them;
// floating ones would round (2049 in half precision is 2048).
bool is_integer(const Graph& graph, ValueId id) {
  const ScalarType dtype = graph.value(id).tensor_meta().dtype;
  return dtype == ScalarType::Long || dtype == ScalarType::Int;
}

// arange(0, T) + cache_position[0:1] in integers, with T the number of query
// tokens: the positions transformers 5 derives from the cache length. They
// equal cache_position because the engine checks that it holds contiguous
// positions.
bool is_offset_arange(
    const Graph& graph,
    ValueId id,
    ValueId cache_position,
    const Qkv& qkv) {
  const Node* add = producer(graph, id);
  if (add == nullptr || add->target != kAdd || !is_integer(graph, id) ||
      !is_int_or_absent(find_arg(*add, "alpha", 2), 1)) {
    return false;
  }
  const std::optional<ValueId> lhs = tensor_id(find_arg(*add, "self", 0));
  const std::optional<ValueId> rhs = tensor_id(find_arg(*add, "other", 1));
  if (!lhs || !rhs) {
    return false;
  }
  for (const auto& [range, offset] :
       {std::pair{*lhs, *rhs}, std::pair{*rhs, *lhs}}) {
    const Node* node = producer(graph, range);
    if (node != nullptr && node->target == kArange &&
        is_integer(graph, range) && is_integer(graph, offset) &&
        is_int(find_arg(*node, "start", 0), 0) &&
        is_token_count(graph, find_arg(*node, "end", 1), cache_position, qkv) &&
        is_int_or_absent(find_arg(*node, "step", 2), 1) &&
        sizes_of(graph, offset) == std::vector<int64_t>{1} &&
        is_first_position(graph, offset, cache_position)) {
      return true;
    }
  }
  return false;
}

// RoPE position_ids: unsqueeze(positions, 0) of cache_position, or of the
// positions transformers 5 builds.
bool is_unsqueezed_positions(
    const Graph& graph,
    ValueId id,
    ValueId cache_position,
    const Qkv& qkv) {
  const Node* node = producer(graph, id);
  if (node == nullptr || !is_any(node->target, kUnsqueezes) ||
      !is_int(find_arg(*node, "dim", 1), 0)) {
    return false;
  }
  const std::optional<ValueId> self = tensor_id(find_arg(*node, "self", 0));
  return self &&
      (*self == cache_position ||
       is_offset_arange(graph, *self, cache_position, qkv));
}

// HF's static-cache causal mask le(kv_index, view(cache_position, [-1, 1])),
// bare [T, cache_len] or broadcast to [1, 1, T, cache_len] through any
// interleaving of clones,
// aliases, expands and unsqueezes. Every wrapper must preserve the query/key
// axes, even when T == cache_len. The query positions may also take the form
// transformers 5 builds. Sliding-window and padding masks add terms and do not
// match.
bool is_causal_mask(
    const Graph& graph,
    ValueId mask,
    ValueId cache_position,
    int64_t cache_len,
    const Qkv& qkv,
    std::optional<ValueId>& kv_offset) {
  const std::vector<int64_t>& position_sizes = sizes_of(graph, cache_position);
  if (position_sizes.size() != 1) {
    return false;
  }
  const std::vector<int64_t> mask_sizes{1, 1, position_sizes[0], cache_len};
  ValueId cur = mask;
  const Node* compare = nullptr;
  while (true) {
    std::vector<int64_t> sizes = sizes_of(graph, cur);
    if (sizes.size() < 2 || sizes.size() > 4) {
      return false;
    }
    sizes.insert(sizes.begin(), 4 - sizes.size(), 1);
    if (sizes != mask_sizes) {
      return false;
    }
    compare = producer(graph, cur);
    if (compare == nullptr) {
      return false;
    }
    if (compare->target == kLe) {
      break;
    }
    if (compare->target != kClone && !is_any(compare->target, kAliases) &&
        !is_any(compare->target, kExpands) &&
        !is_any(compare->target, kUnsqueezes)) {
      return false;
    }
    const std::optional<ValueId> self =
        tensor_id(find_arg(*compare, "self", 0));
    if (!self) {
      return false;
    }
    cur = *self;
  }
  const std::optional<ValueId> lhs = tensor_id(find_arg(*compare, "self", 0));
  const std::optional<ValueId> rhs = tensor_id(find_arg(*compare, "other", 1));
  if (!lhs || !rhs) {
    return false;
  }
  std::vector<int64_t> kv_sizes = sizes_of(graph, *lhs);
  std::vector<int64_t> query_sizes = sizes_of(graph, *rhs);
  if (kv_sizes.size() > 4 || query_sizes.size() > 4) {
    return false;
  }
  kv_sizes.insert(kv_sizes.begin(), 4 - kv_sizes.size(), 1);
  query_sizes.insert(query_sizes.begin(), 4 - query_sizes.size(), 1);
  if (kv_sizes != std::vector<int64_t>{1, 1, 1, cache_len} ||
      query_sizes != std::vector<int64_t>{1, 1, position_sizes[0], 1}) {
    return false;
  }
  const ValueId kv_source = source_through_wrappers(graph, *lhs);
  ValueId query_source = source_through_wrappers(graph, *rhs);
  if (const std::optional<ValueId> viewed =
          operand_of(graph, query_source, kViews)) {
    query_source = *viewed;
  }
  return (query_source == cache_position ||
          is_offset_arange(graph, query_source, cache_position, qkv)) &&
      is_kv_index(graph, kv_source, cache_len, kv_offset);
}

struct Match {
  NodeId sdpa_id;
  std::optional<NodeId> output_view_id;
  NodeId output_permute_id;
  ValueId output; // [1, T, Hq, D], after the token-major permute
  // Set for RoPE blocks (Llama), whose q and k rotate alike; learned-position
  // blocks (Whisper) feed q_input/k_input to the kernels unrotated.
  std::optional<Rope> q_rope;
  ValueId q_input; // [1, T, Hq, D], before the head-major permute
  ValueId k_input; // [1, T, Hkv, D], before the head-major permute
  CacheWrite k_write;
  CacheWrite v_write;
  ValueId v_input; // [1, T, Hkv, D], before the head-major permute
  std::optional<ValueId> kv_offset;
  Argument scale = NoneArg{};
};

bool compatible_shapes(const Graph& graph, const Match& m) {
  const std::vector<int64_t>& q = sizes_of(graph, m.q_input);
  const std::vector<int64_t>& k = sizes_of(graph, m.k_input);
  const std::vector<int64_t>& v = sizes_of(graph, m.v_input);
  const TensorMeta& kc = graph.value(m.k_write.cache).tensor_meta();
  const TensorMeta& vc = graph.value(m.v_write.cache).tensor_meta();
  const ScalarType dtype = graph.value(m.q_input).tensor_meta().dtype;
  if (q.size() != 4 || k.size() != 4 || k != v || kc.sizes != vc.sizes ||
      kc.sizes.size() != 4 || kc.sizes[2] <= 0 || !kc.lower_bounds.empty() ||
      !vc.lower_bounds.empty() || dtype != ScalarType::Float) {
    return false;
  }
  const int64_t head_dim = q[3];
  if (!(q[0] == 1 && k[0] == 1 && q[1] == k[1] && k[3] == head_dim &&
        kc.sizes[0] == 1 && kc.sizes[1] == k[2] && kc.sizes[3] == head_dim &&
        kc.dtype == dtype && vc.dtype == dtype &&
        graph.value(m.k_input).tensor_meta().dtype == dtype &&
        graph.value(m.v_input).tensor_meta().dtype == dtype)) {
    return false;
  }
  if (!m.q_rope) {
    return true;
  }
  const TensorMeta& inv_freq = graph.value(m.q_rope->inv_freq).tensor_meta();
  if (inv_freq.sizes.size() != 1 || inv_freq.sizes[0] <= 0 ||
      inv_freq.dtype != ScalarType::Float) {
    return false;
  }
  const int64_t rotary_dim = 2 * inv_freq.sizes[0];
  return rotary_dim <= head_dim && rotary_dim % 8 == 0;
}

bool supported_sdpa_args(const Graph& graph, const Node& sdpa, Match& m) {
  const std::optional<ValueId> mask = tensor_id(find_arg(sdpa, "attn_mask", 3));
  const bool causal_mask = mask &&
      is_causal_mask(graph,
                     *mask,
                     m.k_write.cache_position,
                     sizes_of(graph, m.k_write.cache)[2],
                     {m.q_input, m.k_input, m.v_input},
                     m.kv_offset);
  const std::optional<double> dropout =
      float_or_absent(find_arg(sdpa, "dropout_p", 4), 0.0);
  const Argument* scale = find_arg(sdpa, "scale", 6);
  bool scale_ok = false;
  if (scale == nullptr || scale->kind() == ArgKind::None) {
    scale_ok = true;
  } else if (
      scale->kind() == ArgKind::Float && !valid(scale->as_float().id) &&
      std::isfinite(scale->as_float().value) && scale->as_float().value > 0) {
    m.scale = *scale;
    scale_ok = true;
  }
  return causal_mask && dropout == 0.0 && scale_ok &&
      is_bool_or_absent(find_arg(sdpa, "is_causal", 5), false);
}

std::optional<Match> match(const Graph& graph, NodeId sdpa_id) {
  const Node& sdpa = graph.node(sdpa_id);
  // An input of an unknown name would read as absent, dropping a flag that
  // changes the result.
  if (!sdpa.is_call() || sdpa.target != kSDPA || sdpa.outputs.size() != 1 ||
      !inputs_fit_schema(sdpa, kSDPAParams)) {
    return std::nullopt;
  }
  const std::optional<ValueId> query = tensor_id(find_arg(sdpa, "query", 0));
  const std::optional<ValueId> key = tensor_id(find_arg(sdpa, "key", 1));
  const std::optional<ValueId> value = tensor_id(find_arg(sdpa, "value", 2));
  const ValueId sdpa_out = sdpa.outputs[0].value_id;
  if (!query || !key || !value || !valid(sdpa_out) ||
      graph.value(sdpa_out).consumer_ids.size() != 1) {
    return std::nullopt;
  }
  std::optional<NodeId> output_view_id;
  ValueId attention = sdpa_out;
  NodeId permute_id = graph.value(sdpa_out).consumer_ids.front();
  const Node& maybe_view = graph.node(permute_id);
  if (maybe_view.is_call() && is_any(maybe_view.target, kViews) &&
      maybe_view.outputs.size() == 1 &&
      tensor_id(find_arg(maybe_view, "self", 0)) == sdpa_out) {
    const ValueId viewed = maybe_view.outputs[0].value_id;
    if (!valid(viewed) || !graph.value(viewed).is_tensor() ||
        !graph.value(sdpa_out).is_tensor() ||
        graph.value(viewed).tensor_meta().dtype !=
            graph.value(sdpa_out).tensor_meta().dtype ||
        sizes_of(graph, viewed) != sizes_of(graph, sdpa_out) ||
        graph.value(viewed).tensor_meta().lower_bounds !=
            graph.value(sdpa_out).tensor_meta().lower_bounds ||
        graph.value(viewed).consumer_ids.size() != 1) {
      return std::nullopt;
    }
    output_view_id = permute_id;
    attention = viewed;
    permute_id = graph.value(viewed).consumer_ids.front();
  }
  const Node& permute = graph.node(permute_id);
  if (permute.outputs.size() != 1 ||
      unpermuted(graph, permute.outputs[0].value_id) != attention) {
    return std::nullopt;
  }

  const std::optional<Rope> q_rope = match_rope(graph, *query);
  const std::optional<CacheWrite> k_write = match_cache_write(graph, *key);
  const std::optional<CacheWrite> v_write = match_cache_write(graph, *value);
  if (!k_write || !v_write) {
    return std::nullopt;
  }
  const std::optional<Rope> k_rope = match_rope(graph, k_write->values);
  const std::optional<ValueId> v_input = unpermuted(graph, v_write->values);
  if (!v_input) {
    return std::nullopt;
  }
  // Both q and k are RoPE-rotated (Llama), or neither is (Whisper's
  // learned positions are added before the block). Mixed forms have no
  // kernel story.
  std::optional<ValueId> q_input;
  std::optional<ValueId> k_input;
  if (q_rope && k_rope) {
    if (k_rope->position_ids != q_rope->position_ids ||
        k_rope->inv_freq != q_rope->inv_freq ||
        k_rope->attention_scale != q_rope->attention_scale ||
        !is_unsqueezed_positions(
            graph,
            q_rope->position_ids,
            k_write->cache_position,
            {q_rope->input, k_rope->input, *v_input})) {
      return std::nullopt;
    }
    q_input = q_rope->input;
    k_input = k_rope->input;
  } else if (!q_rope && !k_rope) {
    q_input = unpermuted(graph, *query);
    k_input = unpermuted(graph, k_write->values);
    if (!q_input || !k_input) {
      return std::nullopt;
    }
  } else {
    return std::nullopt;
  }
  if (!is_graph_input(graph, k_write->cache_position) ||
      v_write->cache_position != k_write->cache_position ||
      k_write->cache == v_write->cache) {
    return std::nullopt;
  }

  // The rewrite erases the cache writes and transposes the caches, so nothing
  // else may read either. It reads q, k and v from before their permutes and
  // RoPE, and leaves those producers to erase_dead_nodes.
  if (!only_consumer(graph, *key, sdpa_id) ||
      !only_consumer(graph, *value, sdpa_id) ||
      !only_consumer(graph, k_write->cache, k_write->node_id) ||
      !only_consumer(graph, v_write->cache, v_write->node_id)) {
    return std::nullopt;
  }

  Match m{
      .sdpa_id = sdpa_id,
      .output_view_id = output_view_id,
      .output_permute_id = permute_id,
      .output = permute.outputs[0].value_id,
      .q_rope = q_rope,
      .q_input = *q_input,
      .k_input = *k_input,
      .k_write = *k_write,
      .v_write = *v_write,
      .v_input = *v_input,
  };
  if (!compatible_shapes(graph, m) || !supported_sdpa_args(graph, sdpa, m)) {
    return std::nullopt;
  }
  return m;
}

ValueId add_tensor(Graph& graph, std::string name, TensorMeta meta) {
  meta.dim_order_hint.clear();
  return graph.append_value(Value(std::move(name), std::move(meta)));
}

class Lowering {
 public:
  explicit Lowering(Graph& graph) : graph_(graph) {}

  void rewrite(const Match& m) {
    const ValueId start_pos =
        start_pos_for(m.k_write.cache_position, m.sdpa_id);
    const int64_t max_seq_len = sizes_of(graph_, m.k_write.cache)[2];
    mark_cache_position(m.k_write.cache_position, max_seq_len);
    if (m.kv_offset) {
      graph_.value(*m.kv_offset).attrs.try_emplace(kZeroConstantAttr, true);
    }
    const IntArg start_pos_arg{.id = start_pos};
    // Copies: appending nodes and values reallocates the graph's lists.
    const std::string name = graph_.node(m.sdpa_id).name;
    ValueId q = m.q_input;
    ValueId k = m.k_input;
    if (m.q_rope) {
      const auto [cos, sin] = tables_for(*m.q_rope, max_seq_len, m.sdpa_id);
      const TensorMeta q_meta = graph_.value(m.q_input).tensor_meta();
      const TensorMeta k_meta = graph_.value(m.k_input).tensor_meta();
      q = add_tensor(graph_, name + "_rope_q", q_meta);
      k = add_tensor(graph_, name + "_rope_k", k_meta);
      insert(
          m.sdpa_id,
          Node{
              .name = name + "_rope",
              .target = kRopeHF,
              .inputs =
                  {{.name = "xq", .arg = TensorArg{m.q_input}},
                   {.name = "xk", .arg = TensorArg{m.k_input}},
                   {.name = "freqs_cos", .arg = TensorArg{cos}},
                   {.name = "freqs_sin", .arg = TensorArg{sin}},
                   {.name = "start_pos", .arg = start_pos_arg}},
              .outputs = {{.value_id = q}, {.value_id = k}},
          });
    }
    update_cache(
        m.sdpa_id, name + "_k_update", k, m.k_write.cache, start_pos_arg);
    update_cache(
        m.sdpa_id,
        name + "_v_update",
        m.v_input,
        m.v_write.cache,
        start_pos_arg);

    const ValueId output = add_tensor(
        graph_, name + "_custom_sdpa", graph_.value(m.output).tensor_meta());
    insert(
        m.sdpa_id,
        Node{
            .name = name + "_custom_sdpa",
            .target = kCustomSDPA,
            .inputs =
                {{.name = "query", .arg = TensorArg{q}},
                 {.name = "key", .arg = TensorArg{m.k_write.cache}},
                 {.name = "value", .arg = TensorArg{m.v_write.cache}},
                 {.name = "start_pos", .arg = start_pos_arg},
                 {.name = "attn_mask", .arg = NoneArg{}},
                 {.name = "drpout_p", .arg = FloatArg{.value = 0.0}},
                 {.name = "is_causal", .arg = BoolArg{.value = true}},
                 {.name = "scale", .arg = m.scale}},
            .outputs = {{.value_id = output}},
        });

    for (const ValueId cache : {m.k_write.cache, m.v_write.cache}) {
      TensorMeta& meta = graph_.value(cache).tensor_meta();
      meta.sizes = {meta.sizes[0], meta.sizes[2], meta.sizes[1], meta.sizes[3]};
      meta.dim_order_hint.clear();
      graph_.value(cache).attrs.try_emplace(kWrittenBeforeReadAttr, true);
    }
    const ValueId k_written =
        graph_.node(m.k_write.node_id).outputs.at(0).value_id;
    const ValueId v_written =
        graph_.node(m.v_write.node_id).outputs.at(0).value_id;
    graph_.replace_all_uses(m.output, output);
    graph_.replace_all_uses(k_written, m.k_write.cache, m.k_write.node_id);
    graph_.replace_all_uses(v_written, m.v_write.cache, m.v_write.node_id);
    graph_.erase_node(m.output_permute_id);
    if (m.output_view_id) {
      graph_.erase_node(*m.output_view_id);
    }
    for (const NodeId node_id :
         {m.sdpa_id, m.k_write.node_id, m.v_write.node_id}) {
      graph_.erase_node(node_id);
    }
  }

 private:
  void insert(NodeId before, Node node) {
    graph_.insert_node_before(before, std::move(node));
  }

  void update_cache(
      NodeId before,
      const std::string& name,
      ValueId value,
      ValueId cache,
      const IntArg& start_pos) {
    const ValueId out = graph_.append_value(Value(
        name,
        graph_.value(cache).tensor_meta().dtype,
        std::vector<int64_t>{1}));
    insert(
        before,
        Node{
            .name = name,
            .target = kUpdateCache,
            .inputs =
                {{.name = "value", .arg = TensorArg{value}},
                 {.name = "cache", .arg = TensorArg{cache}, .mutated = true},
                 {.name = "start_pos", .arg = start_pos}},
            .outputs = {{.value_id = out}},
        });
  }

  // Blocks may read caches of different lengths; the shortest bounds them all.
  void mark_cache_position(ValueId source, int64_t cache_len) {
    const auto [it, inserted] = graph_.value(source).attrs.try_emplace(
        kCachePositionAttr, CachePosition{.cache_len = cache_len});
    if (!inserted) {
      auto& bound = std::any_cast<CachePosition&>(it->second);
      bound.cache_len = std::min(bound.cache_len, cache_len);
    }
  }

  // The first block's start_pos is scheduled before it, so later blocks reuse
  // it; the position input is never mutated.
  ValueId start_pos_for(ValueId source, NodeId before) {
    const auto found = start_pos_.find(source);
    if (found != start_pos_.end()) {
      return found->second;
    }
    const std::string name = graph_.value(source).name + "_start_pos";
    const ValueId start_pos = graph_.append_value(Value(name));
    insert(
        before,
        Node{
            .name = name,
            .target = kSelectAsSymInt,
            .inputs =
                {{.name = "x", .arg = TensorArg{source}},
                 {.name = "dim", .arg = IntArg{.value = 0}},
                 {.name = "index", .arg = IntArg{.value = 0}}},
            .outputs = {{.kind = OutputValueKind::Int, .value_id = start_pos}},
        });
    start_pos_.emplace(source, start_pos);
    return start_pos;
  }

  std::pair<ValueId, ValueId>
  tables_for(const Rope& rope, int64_t max_seq_len, NodeId before) {
    const auto key =
        std::make_tuple(rope.inv_freq, rope.attention_scale, max_seq_len);
    const auto found = tables_.find(key);
    if (found != tables_.end()) {
      return found->second;
    }
    const auto pair = std::make_pair(
        table(rope, max_seq_len, false, before),
        table(rope, max_seq_len, true, before));
    tables_.emplace(key, pair);
    return pair;
  }

  ValueId
  table(const Rope& rope, int64_t max_seq_len, bool use_sin, NodeId before) {
    const std::string name = graph_.value(rope.inv_freq).name +
        (use_sin ? "_rope_sin_" : "_rope_cos_") +
        std::to_string(tables_.size());
    const TensorMeta meta{
        .dtype = graph_.value(rope.input).tensor_meta().dtype,
        .sizes =
            {max_seq_len,
             2 * graph_.value(rope.inv_freq).tensor_meta().sizes[0]},
    };
    Value source(name, meta);
    source.role = ValueRole::ConstantTensor;
    source.attrs.emplace(
        kRopeTableAttr,
        RopeTable{
            .inv_freq_id = rope.inv_freq,
            .use_sin = use_sin,
            .attention_scale = rope.attention_scale});
    const ValueId source_id = graph_.append_value(std::move(source));
    graph_.insert_node_before(
        graph_.schedule.front(),
        Node{
            .name = name,
            .op_kind = OpKind::Placeholder,
            .outputs = {{.value_id = source_id}},
        });
    // ET-VK's rotary kernel reads tensors, not tensor references.
    Value prepacked(name + "_vulkan_prepacked", meta);
    prepacked.role = ValueRole::ConstantTensor;
    const ValueId prepacked_id = graph_.append_value(std::move(prepacked));
    insert(
        before,
        Node{
            .name = name + "_vulkan_prepack",
            .target = kPrepack,
            .inputs = {{.name = "self", .arg = TensorArg{source_id}}},
            .outputs = {{.value_id = prepacked_id}},
        });
    return prepacked_id;
  }

  Graph& graph_;
  std::map<ValueId, ValueId> start_pos_;
  std::map<std::tuple<ValueId, double, int64_t>, std::pair<ValueId, ValueId>>
      tables_;
};

bool has_mutated_input(const Node& node) {
  return std::ranges::any_of(
      node.inputs, [](const NamedArgument& arg) { return arg.mutated; });
}

// Drops call nodes whose outputs nothing reads, such as the mask and position
// subgraphs the rewritten blocks no longer use. Nodes that mutate an input or
// have no outputs run for their effects and stay.
void erase_dead_nodes(Graph& graph) {
  bool changed = true;
  while (changed) {
    changed = false;
    graph.rebuild_def_use();
    const std::vector<NodeId> schedule = graph.schedule;
    for (auto it = schedule.rbegin(); it != schedule.rend(); ++it) {
      const Node& node = graph.node(*it);
      if (node.is_call() && !has_mutated_input(node) &&
          outputs_are_dead(graph, node)) {
        graph.erase_node(*it);
        changed = true;
      }
    }
  }
}

} // namespace

// cppcheck-suppress unusedFunction
void check_cache_positions(
    std::span<const int64_t> positions,
    const CachePosition& bound,
    int64_t& rows_written) {
  if (positions.empty()) {
    return;
  }
  const int64_t start = positions.front();
  const auto count = static_cast<int64_t>(positions.size());
  if (start < 0 || count > bound.cache_len || start > bound.cache_len - count) {
    throw std::runtime_error(
        "vulkan: cache_position starting at " + std::to_string(start) +
        " with " + std::to_string(count) + " positions does not fit the " +
        std::to_string(bound.cache_len) + "-row KV cache");
  }
  for (int64_t i = 0; i < count; ++i) {
    if (positions[static_cast<size_t>(i)] != start + i) {
      throw std::runtime_error(
          "vulkan: cache_position must hold contiguous positions");
    }
  }
  if (start > rows_written) {
    throw std::runtime_error(
        "vulkan: cache_position starting at " + std::to_string(start) +
        " skips KV cache rows; only " + std::to_string(rows_written) +
        " have been written");
  }
  rows_written = std::max(rows_written, start + count);
}

// cppcheck-suppress unusedFunction
size_t lower_hf_attention(Graph& graph) {
  graph.rebuild_def_use();
  Lowering lowering(graph);
  size_t count = 0;
  for (const NodeId node_id : std::vector<NodeId>(graph.schedule)) {
    const std::optional<Match> m = match(graph, node_id);
    if (m) {
      lowering.rewrite(*m);
      ++count;
    }
  }
  if (count > 0) {
    erase_dead_nodes(graph);
    validate_graph(graph);
  }
  return count;
}

} // namespace ptn::vulkan
