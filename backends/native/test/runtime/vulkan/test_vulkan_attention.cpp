// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/test/runtime/vulkan/VulkanTestProgram.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <tuple>

#include <gtest/gtest.h>

#include <executorch/backends/vulkan/runtime/vk_api/Runtime.h>

namespace ptn::vulkan_test {
namespace {

// Grouped-query causal attention of a query with a dynamic sequence length,
// starting at the position equal to that length, over caches of kSdpaCache.
constexpr int64_t kSdpaSeq = 4;
constexpr int64_t kSdpaCache = 8;
constexpr int64_t kSdpaHeads = 2;
constexpr int64_t kSdpaKvHeads = 1;
constexpr int64_t kSdpaDim = 8;

std::vector<uint8_t> make_dynamic_sdpa_program() {
  flatbuffers::FlatBufferBuilder builder;
  const auto query_meta = create_tensor_meta(
      builder,
      fbs::ScalarType::FLOAT,
      {1, kSdpaSeq, kSdpaHeads, kSdpaDim},
      {1, 1, kSdpaHeads, kSdpaDim});
  const auto cache_meta = create_tensor_meta(
      builder, fbs::ScalarType::FLOAT, {1, kSdpaCache, kSdpaKvHeads, kSdpaDim});
  const auto flat_meta = create_tensor_meta(
      builder,
      fbs::ScalarType::FLOAT,
      {1, kSdpaSeq, kSdpaHeads * kSdpaDim},
      {1, 1, kSdpaHeads * kSdpaDim});
  const std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(builder, "query", query_meta),
      fbs::CreateTensorValueDirect(builder, "key", cache_meta),
      fbs::CreateTensorValueDirect(builder, "value", cache_meta),
      fbs::CreateTensorValueDirect(builder, "attention", query_meta),
      fbs::CreateTensorValueDirect(builder, "flat", flat_meta),
  };

  const std::vector<flatbuffers::Offset<fbs::Output>> query_outputs = {
      fbs::CreateOutputDirect(builder, "query")};
  const std::vector<flatbuffers::Offset<fbs::Output>> key_outputs = {
      fbs::CreateOutputDirect(builder, "key")};
  const std::vector<flatbuffers::Offset<fbs::Output>> value_outputs = {
      fbs::CreateOutputDirect(builder, "value")};
  const std::vector<flatbuffers::Offset<fbs::Output>> pos_outputs = {
      fbs::CreateOutputDirect(
          builder, "pos", nullptr, fbs::OutputValueKind::INT)};
  const std::vector<flatbuffers::Offset<fbs::Output>> attention_outputs = {
      fbs::CreateOutputDirect(builder, "attention")};
  const std::vector<flatbuffers::Offset<fbs::Output>> view_outputs = {
      fbs::CreateOutputDirect(builder, "flat", "attention")};
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> sym_size_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "query")),
      fbs::CreateNamedArgumentDirect(
          builder, "dim", create_int_arg(builder, 1)),
  };
  const auto start_pos = fbs::CreateIntArgDirect(builder, 0, "pos");
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> sdpa_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "query", create_tensor_arg(builder, "query")),
      fbs::CreateNamedArgumentDirect(
          builder, "key", create_tensor_arg(builder, "key")),
      fbs::CreateNamedArgumentDirect(
          builder, "value", create_tensor_arg(builder, "value")),
      fbs::CreateNamedArgumentDirect(
          builder,
          "start_pos",
          fbs::CreateArgument(
              builder, fbs::ArgumentValue::IntArg, start_pos.Union())),
      fbs::CreateNamedArgumentDirect(
          builder, "attn_mask", create_none_arg(builder)),
      fbs::CreateNamedArgumentDirect(
          builder, "drpout_p", create_float_arg(builder, 0.0)),
      fbs::CreateNamedArgumentDirect(
          builder, "is_causal", create_bool_arg(builder, true)),
      fbs::CreateNamedArgumentDirect(
          builder, "scale", create_none_arg(builder)),
  };
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> view_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "self", create_tensor_arg(builder, "attention")),
      fbs::CreateNamedArgumentDirect(
          builder,
          "size",
          create_int_list_arg(builder, {1, -1, kSdpaHeads * kSdpaDim})),
  };
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "", create_tensor_arg(builder, "flat"))};
  const std::vector<flatbuffers::Offset<fbs::Node>> nodes = {
      fbs::CreateNodeDirect(
          builder,
          "query",
          fbs::OpKind::PLACEHOLDER,
          "",
          nullptr,
          &query_outputs),
      fbs::CreateNodeDirect(
          builder, "key", fbs::OpKind::PLACEHOLDER, "", nullptr, &key_outputs),
      fbs::CreateNodeDirect(
          builder,
          "value",
          fbs::OpKind::PLACEHOLDER,
          "",
          nullptr,
          &value_outputs),
      fbs::CreateNodeDirect(
          builder,
          "pos",
          fbs::OpKind::CALL_FUNCTION,
          "torch.ops.aten.sym_size.int",
          &sym_size_inputs,
          &pos_outputs),
      fbs::CreateNodeDirect(
          builder,
          "sdpa",
          fbs::OpKind::CALL_FUNCTION,
          "torch.ops.llama.custom_sdpa.default",
          &sdpa_inputs,
          &attention_outputs),
      fbs::CreateNodeDirect(
          builder,
          "view",
          fbs::OpKind::CALL_FUNCTION,
          "torch.ops.aten.view.default",
          &view_inputs,
          &view_outputs),
      fbs::CreateNodeDirect(
          builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs),
  };
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, {"query", "key", "value"}),
      create_strings(builder, {"flat"}),
      builder.CreateVector(tensor_values));
  return finish_program(
      builder, graph, {fbs::CreateOutputSpecDirect(builder, "flat")});
}

// Cache-free SDPA over query [B, H, S, D] and key/value [B, H, L, D]. An
// identity index on dimension 0 after SDPA places its output in buffer storage;
// one before it places key and value there while the output stays in texture.
struct CacheFreeSdpaCase {
  int64_t batch = 2;
  int64_t heads = 2;
  int64_t queries = 3;
  int64_t keys = 9;
  // When nonzero, key, value and mask are dynamic along the key axis up to
  // max_keys, and run resized to `keys`.
  int64_t max_keys = 0;
  int64_t dim = 8;
  // Of query, key, value and output.
  fbs::ScalarType dtype = fbs::ScalarType::FLOAT;
  fbs::ScalarType mask_dtype = fbs::ScalarType::BOOL;
  std::vector<int64_t> mask_sizes;
  bool constant_mask = false;
  bool index_output = false;
  bool index_key_value = false;
  // Key and value arrive as [B, L, H * D] projections, viewed as [B, L, H, D]
  // and permuted to [B, H, L, D].
  bool permute_key_value = false;

  bool indexed() const {
    return index_output || index_key_value;
  }
};

int64_t numel_of(const std::vector<int64_t>& sizes) {
  int64_t numel = 1;
  for (const int64_t size : sizes) {
    numel *= size;
  }
  return numel;
}

// Masks key positions pseudo-randomly, and masks a whole query row when the
// mask has a query axis.
bool cache_free_sdpa_keeps(const CacheFreeSdpaCase& c, int64_t i, int salt) {
  const bool has_query_axis =
      c.mask_sizes.size() >= 2 && c.mask_sizes[c.mask_sizes.size() - 2] > 1;
  return !(has_query_axis && i < c.keys) && (i * salt + salt) % 5 != 0;
}

// The additive bias the mask stands for, one entry per mask element.
std::vector<float> cache_free_sdpa_bias(const CacheFreeSdpaCase& c, int salt) {
  std::vector<float> bias(numel_of(c.mask_sizes));
  for (int64_t i = 0; i < static_cast<int64_t>(bias.size()); ++i) {
    const bool keep = cache_free_sdpa_keeps(c, i, salt);
    if (!keep) {
      bias[i] = -std::numeric_limits<float>::infinity();
    } else if (c.mask_dtype != fbs::ScalarType::BOOL) {
      bias[i] = 0.25f * static_cast<float>((i * 3) % 5) - 0.5f;
    }
  }
  return bias;
}

std::vector<uint8_t> cache_free_sdpa_keep(
    const CacheFreeSdpaCase& c,
    int salt) {
  std::vector<uint8_t> keep(numel_of(c.mask_sizes));
  for (int64_t i = 0; i < static_cast<int64_t>(keep.size()); ++i) {
    keep[i] = cache_free_sdpa_keeps(c, i, salt);
  }
  return keep;
}

std::vector<uint8_t> make_cache_free_sdpa_program(const CacheFreeSdpaCase& c) {
  flatbuffers::FlatBufferBuilder builder;
  const int64_t max_keys = c.max_keys == 0 ? c.keys : c.max_keys;
  const auto key_axis_meta = [&](fbs::ScalarType dtype,
                                 const std::vector<int64_t>& sizes,
                                 size_t key_axis,
                                 const std::vector<int32_t>& dim_order = {}) {
    std::vector<int64_t> lower_bounds;
    if (c.max_keys != 0) {
      lower_bounds = sizes;
      lower_bounds.at(key_axis) = 1;
    }
    return create_tensor_meta(builder, dtype, sizes, lower_bounds, dim_order);
  };
  const auto query_meta = create_tensor_meta(
      builder, c.dtype, {c.batch, c.heads, c.queries, c.dim});
  const auto kv_meta = key_axis_meta(
      c.dtype,
      {c.batch, c.heads, max_keys, c.dim},
      2,
      c.permute_key_value ? std::vector<int32_t>{0, 2, 1, 3}
                          : std::vector<int32_t>{});
  std::vector<int64_t> mask_sizes = c.mask_sizes;
  mask_sizes.back() = max_keys;
  const auto mask_meta =
      key_axis_meta(c.mask_dtype, mask_sizes, mask_sizes.size() - 1);
  std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values = {
      fbs::CreateTensorValueDirect(builder, "query", query_meta),
      fbs::CreateTensorValueDirect(builder, "key", kv_meta),
      fbs::CreateTensorValueDirect(builder, "value", kv_meta),
      fbs::CreateTensorValueDirect(builder, "attention", query_meta),
  };
  std::vector<std::string> input_names = {"query"};
  if (c.index_key_value || c.permute_key_value) {
    const auto src_meta = c.permute_key_value
        ? create_tensor_meta(
              builder, c.dtype, {c.batch, c.keys, c.heads * c.dim})
        : kv_meta;
    input_names.insert(input_names.end(), {"key_src", "value_src"});
    tensor_values.push_back(
        fbs::CreateTensorValueDirect(builder, "key_src", src_meta));
    tensor_values.push_back(
        fbs::CreateTensorValueDirect(builder, "value_src", src_meta));
  } else {
    input_names.insert(input_names.end(), {"key", "value"});
  }
  if (!c.constant_mask) {
    input_names.emplace_back("mask");
    tensor_values.push_back(
        fbs::CreateTensorValueDirect(builder, "mask", mask_meta));
  }
  if (c.indexed()) {
    input_names.emplace_back("index");
    tensor_values.push_back(fbs::CreateTensorValueDirect(
        builder,
        "index",
        create_tensor_meta(builder, fbs::ScalarType::LONG, {c.batch})));
  }
  if (c.index_output) {
    tensor_values.push_back(
        fbs::CreateTensorValueDirect(builder, "gathered", query_meta));
  }
  if (c.permute_key_value) {
    const auto tokens_meta =
        create_tensor_meta(builder, c.dtype, {c.batch, c.keys, c.heads, c.dim});
    tensor_values.push_back(
        fbs::CreateTensorValueDirect(builder, "key_tokens", tokens_meta));
    tensor_values.push_back(
        fbs::CreateTensorValueDirect(builder, "value_tokens", tokens_meta));
  }

  std::vector<flatbuffers::Offset<fbs::Node>> nodes;
  const auto add_placeholder = [&](const std::string& name) {
    const std::vector<flatbuffers::Offset<fbs::Output>> outputs = {
        fbs::CreateOutputDirect(builder, name.c_str())};
    nodes.push_back(fbs::CreateNodeDirect(
        builder,
        name.c_str(),
        fbs::OpKind::PLACEHOLDER,
        "",
        nullptr,
        &outputs));
  };
  for (const auto& name : input_names) {
    add_placeholder(name);
  }
  if (c.constant_mask) {
    add_placeholder("mask");
  }
  const auto add_index = [&](const char* self, const char* output) {
    const auto indices = fbs::CreateOptionalTensorListArg(
        builder,
        create_strings(builder, {"index"}),
        builder.CreateVector(std::vector<uint8_t>{1}));
    const std::vector<flatbuffers::Offset<fbs::NamedArgument>> inputs = {
        fbs::CreateNamedArgumentDirect(
            builder, "self", create_tensor_arg(builder, self)),
        fbs::CreateNamedArgumentDirect(
            builder,
            "indices",
            fbs::CreateArgument(
                builder,
                fbs::ArgumentValue::OptionalTensorListArg,
                indices.Union())),
    };
    const std::vector<flatbuffers::Offset<fbs::Output>> outputs = {
        fbs::CreateOutputDirect(builder, output)};
    nodes.push_back(fbs::CreateNodeDirect(
        builder,
        output,
        fbs::OpKind::CALL_FUNCTION,
        "torch.ops.aten.index.Tensor",
        &inputs,
        &outputs));
  };
  if (c.index_key_value) {
    add_index("key_src", "key");
    add_index("value_src", "value");
  }
  // A view op whose output aliases `self`.
  const auto add_view = [&](const char* target,
                            const char* self,
                            const char* output,
                            const char* arg,
                            const std::vector<int64_t>& values) {
    const std::vector<flatbuffers::Offset<fbs::NamedArgument>> inputs = {
        fbs::CreateNamedArgumentDirect(
            builder, "self", create_tensor_arg(builder, self)),
        fbs::CreateNamedArgumentDirect(
            builder, arg, create_int_list_arg(builder, values)),
    };
    const std::vector<flatbuffers::Offset<fbs::Output>> outputs = {
        fbs::CreateOutputDirect(builder, output, self)};
    nodes.push_back(fbs::CreateNodeDirect(
        builder,
        output,
        fbs::OpKind::CALL_FUNCTION,
        target,
        &inputs,
        &outputs));
  };
  if (c.permute_key_value) {
    for (const auto& [src, tokens, heads_major] :
         {std::tuple{"key_src", "key_tokens", "key"},
          std::tuple{"value_src", "value_tokens", "value"}}) {
      add_view(
          "torch.ops.aten.view.default",
          src,
          tokens,
          "size",
          {c.batch, c.keys, c.heads, c.dim});
      add_view(
          "torch.ops.aten.permute.default",
          tokens,
          heads_major,
          "dims",
          {0, 2, 1, 3});
    }
  }
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> sdpa_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "query", create_tensor_arg(builder, "query")),
      fbs::CreateNamedArgumentDirect(
          builder, "key", create_tensor_arg(builder, "key")),
      fbs::CreateNamedArgumentDirect(
          builder, "value", create_tensor_arg(builder, "value")),
      fbs::CreateNamedArgumentDirect(
          builder, "attn_mask", create_tensor_arg(builder, "mask")),
  };
  const std::vector<flatbuffers::Offset<fbs::Output>> sdpa_outputs = {
      fbs::CreateOutputDirect(builder, "attention")};
  nodes.push_back(fbs::CreateNodeDirect(
      builder,
      "sdpa",
      fbs::OpKind::CALL_FUNCTION,
      "torch.ops.aten.scaled_dot_product_attention.default",
      &sdpa_inputs,
      &sdpa_outputs));
  if (c.index_output) {
    add_index("attention", "gathered");
  }
  const char* output_name = c.index_output ? "gathered" : "attention";
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "", create_tensor_arg(builder, output_name))};
  nodes.push_back(fbs::CreateNodeDirect(
      builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs));
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, input_names),
      create_strings(builder, {output_name}),
      builder.CreateVector(tensor_values));
  std::vector<flatbuffers::Offset<fbs::NamedTensorRef>> constants;
  if (c.constant_mask) {
    constants.push_back(fbs::CreateNamedTensorRefDirect(
        builder, "mask", "mask", mask_meta, fbs::InputKind::CONSTANT_TENSOR));
  }
  return finish_program(
      builder,
      graph,
      {fbs::CreateOutputSpecDirect(builder, output_name)},
      constants);
}

// The stored mask of make_cache_free_sdpa_program when it is a constant.
std::vector<uint8_t> make_cache_free_sdpa_tensors(
    const CacheFreeSdpaCase& c,
    int salt) {
  std::vector<uint8_t> payload;
  if (c.mask_dtype == fbs::ScalarType::BOOL) {
    payload = cache_free_sdpa_keep(c, salt);
  } else {
    const std::vector<float> bias = cache_free_sdpa_bias(c, salt);
    payload.resize(bias.size() * sizeof(float));
    std::memcpy(payload.data(), bias.data(), payload.size());
  }
  std::string shape;
  for (const int64_t size : c.mask_sizes) {
    shape += (shape.empty() ? "" : ",") + std::to_string(size);
  }
  const std::string header = std::string(R"({"mask":{"dtype":")") +
      (c.mask_dtype == fbs::ScalarType::BOOL ? "BOOL" : "F32") +
      R"(","shape":[)" + shape + R"(],"data_offsets":[0,)" +
      std::to_string(payload.size()) + "]}}";
  std::vector<uint8_t> tensors =
      testing::make_safetensors(header, payload.size());
  std::memcpy(
      tensors.data() + sizeof(uint64_t) + header.size(),
      payload.data(),
      payload.size());
  return tensors;
}

// softmax(q k^T / sqrt(D) + bias) v, with rows masked entirely set to zero as
// in ATen. `bias` broadcasts against [B, H, S, L] from the right.
std::vector<float> cache_free_sdpa_reference(
    const CacheFreeSdpaCase& c,
    const std::vector<float>& query,
    const std::vector<float>& key,
    const std::vector<float>& value,
    const std::vector<float>& bias) {
  const std::array<int64_t, 4> score_sizes{c.batch, c.heads, c.queries, c.keys};
  const size_t offset = score_sizes.size() - c.mask_sizes.size();
  const float scale = 1.0f / std::sqrt(static_cast<float>(c.dim));
  std::vector<float> output(query.size(), 0.0f);
  for (int64_t b = 0; b < c.batch; ++b) {
    for (int64_t h = 0; h < c.heads; ++h) {
      const int64_t bh = b * c.heads + h;
      for (int64_t s = 0; s < c.queries; ++s) {
        const float* q = &query[(bh * c.queries + s) * c.dim];
        std::vector<float> scores(c.keys);
        float max_score = -std::numeric_limits<float>::infinity();
        for (int64_t l = 0; l < c.keys; ++l) {
          const std::array<int64_t, 4> coords{b, h, s, l};
          int64_t mask_index = 0;
          for (size_t i = 0; i < c.mask_sizes.size(); ++i) {
            mask_index = mask_index * c.mask_sizes[i] +
                (c.mask_sizes[i] == 1 ? 0 : coords[offset + i]);
          }
          const float* k = &key[(bh * c.keys + l) * c.dim];
          float dot = 0.0f;
          for (int64_t d = 0; d < c.dim; ++d) {
            dot += q[d] * k[d];
          }
          scores[l] = dot * scale + bias[mask_index];
          max_score = std::max(max_score, scores[l]);
        }
        if (std::isinf(max_score)) {
          continue;
        }
        float total = 0.0f;
        for (float& score : scores) {
          score = std::exp(score - max_score);
          total += score;
        }
        float* out = &output[(bh * c.queries + s) * c.dim];
        for (int64_t l = 0; l < c.keys; ++l) {
          for (int64_t d = 0; d < c.dim; ++d) {
            out[d] += scores[l] / total * value[(bh * c.keys + l) * c.dim + d];
          }
        }
      }
    }
  }
  return output;
}

float sdpa_input_value(size_t index, int64_t salt) {
  return 0.125f * static_cast<float>((static_cast<int64_t>(index) * salt) % 9) -
      0.5f;
}

constexpr int64_t kHfTokens = 4;
constexpr int64_t kHfHeads = 4;
constexpr int64_t kHfKvHeads = 2;
constexpr int64_t kHfDim = 16;
constexpr int64_t kHfCache = 32;

// One HF static-cache attention block as torch.export emits it: index_put_
// into zero-initialized KV caches at cache_position, and SDPA under the causal
// mask le(arange(0, cache) + kv_offset, cache_position). kv_offset is a stored
// buffer, as in HF's StaticCache. With `use_rope`, a Llama block rotates q and
// k, and the mask unsqueezes le's [T, cache] result; inv_freq keeps kHfDim / 2
// entries, so RoPE needs head_dim = kHfDim. Otherwise a Whisper block clones
// the permuted q, k and v, as .contiguous() does, and le compares operands
// unsqueezed to [1, 1, 1, cache] and [1, 1, T, 1]. An absent `scale` is None.
std::vector<uint8_t> make_hf_attention_program(
    bool use_rope = true,
    int64_t head_dim = kHfDim,
    std::optional<double> scale = std::nullopt) {
  flatbuffers::FlatBufferBuilder builder;
  using fbs::ScalarType;
  std::vector<flatbuffers::Offset<fbs::TensorValue>> tensor_values;
  std::vector<flatbuffers::Offset<fbs::Node>> nodes;
  const auto tensor = [&](const char* name,
                          ScalarType dtype,
                          const std::vector<int64_t>& shape) {
    tensor_values.push_back(fbs::CreateTensorValueDirect(
        builder, name, create_tensor_meta(builder, dtype, shape)));
  };
  const auto placeholder = [&](const char* name) {
    const std::vector<flatbuffers::Offset<fbs::Output>> outputs = {
        fbs::CreateOutputDirect(builder, name)};
    nodes.push_back(fbs::CreateNodeDirect(
        builder, name, fbs::OpKind::PLACEHOLDER, "", nullptr, &outputs));
  };
  const auto call =
      [&](const char* name,
          const char* target,
          const std::vector<flatbuffers::Offset<fbs::NamedArgument>>& inputs,
          const char* alias_of = nullptr) {
        const std::vector<flatbuffers::Offset<fbs::Output>> outputs = {
            fbs::CreateOutputDirect(builder, name, alias_of)};
        nodes.push_back(fbs::CreateNodeDirect(
            builder,
            name,
            fbs::OpKind::CALL_FUNCTION,
            target,
            &inputs,
            &outputs));
      };
  const auto arg = [&](const char* name,
                       flatbuffers::Offset<fbs::Argument> value,
                       bool mutated = false) {
    return fbs::CreateNamedArgumentDirect(builder, name, value, mutated);
  };
  const auto cache_indices = [&]() {
    const std::vector<uint8_t> has_value = {0, 0, 1};
    return fbs::CreateArgument(
        builder,
        fbs::ArgumentValue::OptionalTensorListArg,
        fbs::CreateOptionalTensorListArg(
            builder,
            create_strings(builder, {"", "", "cache_position"}),
            builder.CreateVector(has_value))
            .Union());
  };

  const std::vector<int64_t> q_shape = {1, kHfTokens, kHfHeads, head_dim};
  const std::vector<int64_t> kv_shape = {1, kHfTokens, kHfKvHeads, head_dim};
  const std::vector<int64_t> q_heads = {1, kHfHeads, kHfTokens, head_dim};
  const std::vector<int64_t> kv_heads = {1, kHfKvHeads, kHfTokens, head_dim};
  const std::vector<int64_t> cache_shape = {1, kHfKvHeads, kHfCache, head_dim};
  const std::vector<int64_t> mask_shape = {1, 1, kHfTokens, kHfCache};
  tensor("q", ScalarType::FLOAT, q_shape);
  tensor("k", ScalarType::FLOAT, kv_shape);
  tensor("v", ScalarType::FLOAT, kv_shape);
  tensor("cache_position", ScalarType::LONG, {kHfTokens});
  tensor("inv_freq", ScalarType::FLOAT, {kHfDim / 2});
  tensor("key_cache", ScalarType::FLOAT, cache_shape);
  tensor("value_cache", ScalarType::FLOAT, cache_shape);
  tensor("kv_offset", ScalarType::LONG, {1});
  tensor("position_ids", ScalarType::LONG, {1, kHfTokens});
  tensor("q_perm", ScalarType::FLOAT, q_heads);
  tensor("k_perm", ScalarType::FLOAT, kv_heads);
  tensor("v_perm", ScalarType::FLOAT, kv_heads);
  if (use_rope) {
    tensor("q_rope", ScalarType::FLOAT, q_heads);
    tensor("k_rope", ScalarType::FLOAT, kv_heads);
    tensor("query_index", ScalarType::LONG, {kHfTokens, 1});
    tensor("le", ScalarType::BOOL, {kHfTokens, kHfCache});
    tensor("mask_0", ScalarType::BOOL, {1, kHfTokens, kHfCache});
    tensor("mask_1", ScalarType::BOOL, mask_shape);
    tensor("mask_2", ScalarType::BOOL, mask_shape);
  } else {
    tensor("q_clone", ScalarType::FLOAT, q_heads);
    tensor("k_clone", ScalarType::FLOAT, kv_heads);
    tensor("v_clone", ScalarType::FLOAT, kv_heads);
    tensor("kv_u0", ScalarType::LONG, {1, kHfCache});
    tensor("kv_u1", ScalarType::LONG, {1, 1, kHfCache});
    tensor("kv_u2", ScalarType::LONG, {1, 1, 1, kHfCache});
    tensor("q_u0", ScalarType::LONG, {1, kHfTokens});
    tensor("q_u1", ScalarType::LONG, {1, 1, kHfTokens});
    tensor("q_u2", ScalarType::LONG, {1, 1, kHfTokens, 1});
    tensor("le", ScalarType::BOOL, mask_shape);
  }
  tensor("k_all", ScalarType::FLOAT, cache_shape);
  tensor("v_all", ScalarType::FLOAT, cache_shape);
  tensor("kv_arange", ScalarType::LONG, {kHfCache});
  tensor("kv_index", ScalarType::LONG, {kHfCache});
  tensor("mask", ScalarType::BOOL, mask_shape);
  tensor("attention", ScalarType::FLOAT, q_heads);
  tensor("out", ScalarType::FLOAT, q_shape);

  for (const char* name :
       {"q",
        "k",
        "v",
        "cache_position",
        "inv_freq",
        "key_cache",
        "value_cache",
        "kv_offset"}) {
    placeholder(name);
  }
  call(
      "position_ids",
      "torch.ops.aten.unsqueeze_copy.default",
      {arg("self", create_tensor_arg(builder, "cache_position")),
       arg("dim", create_int_arg(builder, 0))});
  const auto permute = [&](const char* name, const char* input) {
    call(
        name,
        "torch.ops.aten.permute_copy.default",
        {arg("self", create_tensor_arg(builder, input)),
         arg("dims", create_int_list_arg(builder, {0, 2, 1, 3}))});
  };
  const auto rope = [&](const char* name, const char* input) {
    call(
        name,
        "torch.ops.native.rope.default",
        {arg("input", create_tensor_arg(builder, input)),
         arg("position_ids", create_tensor_arg(builder, "position_ids")),
         arg("inv_freq", create_tensor_arg(builder, "inv_freq")),
         arg("interleaved", create_bool_arg(builder, false)),
         arg("attention_scale", create_float_arg(builder, 1.0))});
  };
  const auto cache_write =
      [&](const char* name, const char* cache, const char* values) {
        call(
            name,
            "torch.ops.aten.index_put_.default",
            {arg("self", create_tensor_arg(builder, cache), true),
             arg("indices", cache_indices()),
             arg("values", create_tensor_arg(builder, values)),
             arg("accumulate", create_bool_arg(builder, false))},
            cache);
      };
  const auto clone = [&](const char* name, const char* input) {
    call(
        name,
        "torch.ops.aten.clone.default",
        {arg("self", create_tensor_arg(builder, input))});
  };
  const auto unsqueeze = [&](const char* name, const char* input, int64_t dim) {
    call(
        name,
        "torch.ops.aten.unsqueeze_copy.default",
        {arg("self", create_tensor_arg(builder, input)),
         arg("dim", create_int_arg(builder, dim))});
  };
  permute("q_perm", "q");
  permute("k_perm", "k");
  permute("v_perm", "v");
  if (use_rope) {
    rope("q_rope", "q_perm");
    rope("k_rope", "k_perm");
  } else {
    clone("q_clone", "q_perm");
    clone("k_clone", "k_perm");
    clone("v_clone", "v_perm");
  }
  cache_write("k_all", "key_cache", use_rope ? "k_rope" : "k_clone");
  cache_write("v_all", "value_cache", use_rope ? "v_perm" : "v_clone");
  call(
      "kv_arange",
      "torch.ops.aten.arange.start_step",
      {arg("start", create_int_arg(builder, 0)),
       arg("end", create_int_arg(builder, kHfCache))});
  call(
      "kv_index",
      "torch.ops.aten.add.Tensor",
      {arg("self", create_tensor_arg(builder, "kv_arange")),
       arg("other", create_tensor_arg(builder, "kv_offset"))});
  if (use_rope) {
    call(
        "query_index",
        "torch.ops.aten.view_copy.default",
        {arg("self", create_tensor_arg(builder, "cache_position")),
         arg("size", create_int_list_arg(builder, {-1, 1}))});
    call(
        "le",
        "torch.ops.aten.le.Tensor",
        {arg("self", create_tensor_arg(builder, "kv_index")),
         arg("other", create_tensor_arg(builder, "query_index"))});
    unsqueeze("mask_0", "le", 0);
    unsqueeze("mask_1", "mask_0", 1);
    call(
        "mask_2",
        "torch.ops.aten.expand_copy.default",
        {arg("self", create_tensor_arg(builder, "mask_1")),
         arg("size", create_int_list_arg(builder, {1, -1, -1, -1}))});
    call(
        "mask",
        "torch.ops.aten.alias_copy.default",
        {arg("self", create_tensor_arg(builder, "mask_2"))});
  } else {
    unsqueeze("kv_u0", "kv_index", 0);
    unsqueeze("kv_u1", "kv_u0", 1);
    unsqueeze("kv_u2", "kv_u1", 2);
    unsqueeze("q_u0", "cache_position", 0);
    unsqueeze("q_u1", "q_u0", 1);
    unsqueeze("q_u2", "q_u1", 3);
    call(
        "le",
        "torch.ops.aten.le.Tensor",
        {arg("self", create_tensor_arg(builder, "kv_u2")),
         arg("other", create_tensor_arg(builder, "q_u2"))});
    call(
        "mask",
        "torch.ops.aten.expand_copy.default",
        {arg("self", create_tensor_arg(builder, "le")),
         arg("size", create_int_list_arg(builder, mask_shape))});
  }
  call(
      "attention",
      "torch.ops.aten.scaled_dot_product_attention.default",
      {arg("query",
           create_tensor_arg(builder, use_rope ? "q_rope" : "q_clone")),
       arg("key", create_tensor_arg(builder, "k_all")),
       arg("value", create_tensor_arg(builder, "v_all")),
       arg("attn_mask", create_tensor_arg(builder, "mask")),
       arg("dropout_p", create_float_arg(builder, 0.0)),
       arg("is_causal", create_bool_arg(builder, false)),
       arg("scale",
           scale ? create_float_arg(builder, *scale)
                 : create_none_arg(builder)),
       arg("enable_gqa", create_bool_arg(builder, true))});
  permute("out", "attention");
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
      arg("", create_tensor_arg(builder, "k_all")),
      arg("", create_tensor_arg(builder, "v_all")),
      arg("", create_tensor_arg(builder, "out"))};
  nodes.push_back(fbs::CreateNodeDirect(
      builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs));

  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, {"q", "k", "v", "cache_position"}),
      create_strings(builder, {"k_all", "v_all", "out"}),
      builder.CreateVector(tensor_values));
  const std::vector<flatbuffers::Offset<fbs::NamedTensorRef>> constants = {
      fbs::CreateNamedTensorRefDirect(
          builder,
          "inv_freq",
          "inv_freq",
          create_tensor_meta(builder, ScalarType::FLOAT, {kHfDim / 2}),
          fbs::InputKind::CONSTANT_TENSOR),
      fbs::CreateNamedTensorRefDirect(
          builder,
          "kv_offset",
          "kv_offset",
          create_tensor_meta(builder, ScalarType::LONG, {1}),
          fbs::InputKind::BUFFER),
  };
  const std::vector<flatbuffers::Offset<fbs::OutputSpec>> output_specs = {
      fbs::CreateOutputSpecDirect(
          builder, "k_all", fbs::OutputKind::BUFFER_MUTATION, "key_cache"),
      fbs::CreateOutputSpecDirect(
          builder, "v_all", fbs::OutputKind::BUFFER_MUTATION, "value_cache"),
      fbs::CreateOutputSpecDirect(builder, "out"),
  };
  const std::vector<flatbuffers::Offset<fbs::MutableBufferSpec>>
      mutable_buffers = {
          fbs::CreateMutableBufferSpecDirect(builder, "key_cache", "key_cache"),
          fbs::CreateMutableBufferSpecDirect(
              builder, "value_cache", "value_cache")};
  const auto method = fbs::CreateMethod(
      builder,
      builder.CreateString("forward"),
      graph,
      builder.CreateVector(constants),
      builder.CreateVector(output_specs),
      builder.CreateVector(mutable_buffers));
  const auto program = fbs::CreateProgram(
      builder,
      builder.CreateString("1.0"),
      builder.CreateVector(
          std::vector<flatbuffers::Offset<fbs::Method>>{method}));
  fbs::FinishProgramBuffer(builder, program);
  return {
      builder.GetBufferPointer(),
      builder.GetBufferPointer() + builder.GetSize()};
}

std::vector<uint8_t> make_hf_attention_tensors(int64_t kv_offset) {
  const std::string header =
      R"({"inv_freq":{"dtype":"F32","shape":[8],"data_offsets":[0,32]},)"
      R"("kv_offset":{"dtype":"I64","shape":[1],"data_offsets":[32,40]}})";
  std::vector<uint8_t> tensors = testing::make_safetensors(header, 40);
  uint8_t* data = tensors.data() + sizeof(uint64_t) + header.size();
  for (int64_t i = 0; i < kHfDim / 2; ++i) {
    const float inv_freq = std::pow(10000.0f, -2.0f * i / kHfDim);
    std::memcpy(data + i * sizeof(float), &inv_freq, sizeof(inv_freq));
  }
  std::memcpy(data + 32, &kv_offset, sizeof(kv_offset));
  return tensors;
}

// cppcheck-suppress-begin syntaxError
TEST(VulkanEngineTest, ExecutesCausalSdpaOnResizedQuery) {
  CompiledProgram compiled = compile_program(make_dynamic_sdpa_program());
  constexpr int64_t kSeq = 3;
  compiled.executable->resize_input(0, {1, kSeq, kSdpaHeads, kSdpaDim});

  std::vector<float> query(kSeq * kSdpaHeads * kSdpaDim);
  std::vector<float> key(kSdpaCache * kSdpaKvHeads * kSdpaDim);
  std::vector<float> value(key.size());
  for (size_t i = 0; i < query.size(); ++i) {
    query[i] = sdpa_input_value(i, 5);
  }
  for (size_t i = 0; i < key.size(); ++i) {
    key[i] = sdpa_input_value(i, 7);
    value[i] = sdpa_input_value(i, 4);
  }
  compiled.executable->set_input(
      0, query.data(), query.size(), ScalarType::Float);
  compiled.executable->set_input(1, key.data(), key.size(), ScalarType::Float);
  compiled.executable->set_input(
      2, value.data(), value.size(), ScalarType::Float);
  compiled.executable->execute();

  EXPECT_EQ(
      compiled.executable->output_sizes(0),
      (std::vector<int64_t>{1, kSeq, kSdpaHeads * kSdpaDim}));
  std::vector<float> output(query.size());
  compiled.executable->get_output(
      0, output.data(), output.size(), ScalarType::Float);

  const float scale = 1.0f / std::sqrt(static_cast<float>(kSdpaDim));
  for (int64_t s = 0; s < kSeq; ++s) {
    const int64_t context = kSeq + s + 1;
    for (int64_t h = 0; h < kSdpaHeads; ++h) {
      const int64_t kv_head = h / (kSdpaHeads / kSdpaKvHeads);
      const float* q = &query[(s * kSdpaHeads + h) * kSdpaDim];
      std::vector<float> weights(context);
      float total = 0.0f;
      for (int64_t c = 0; c < context; ++c) {
        const float* k = &key[(c * kSdpaKvHeads + kv_head) * kSdpaDim];
        float dot = 0.0f;
        for (int64_t d = 0; d < kSdpaDim; ++d) {
          dot += q[d] * k[d];
        }
        weights[c] = std::exp(dot * scale);
        total += weights[c];
      }
      for (int64_t d = 0; d < kSdpaDim; ++d) {
        float expected = 0.0f;
        for (int64_t c = 0; c < context; ++c) {
          expected += weights[c] / total *
              value[(c * kSdpaKvHeads + kv_head) * kSdpaDim + d];
        }
        EXPECT_NEAR(
            output[(s * kSdpaHeads + h) * kSdpaDim + d], expected, 1e-4f)
            << "position " << s << " head " << h << " dim " << d;
      }
    }
  }
}

void expect_cache_free_sdpa_matches_reference(const CacheFreeSdpaCase& c) {
  constexpr int kConstantSalt = 3;
  CompiledProgram compiled = compile_program(
      make_cache_free_sdpa_program(c),
      c.constant_mask ? make_cache_free_sdpa_tensors(c, kConstantSalt)
                      : std::vector<uint8_t>{});
  std::vector<float> query(c.batch * c.heads * c.queries * c.dim);
  std::vector<float> key(c.batch * c.heads * c.keys * c.dim);
  std::vector<float> value(key.size());
  for (size_t i = 0; i < query.size(); ++i) {
    query[i] = sdpa_input_value(i, 5);
  }
  for (size_t i = 0; i < key.size(); ++i) {
    key[i] = sdpa_input_value(i, 7);
    value[i] = sdpa_input_value(i, 4);
  }
  // [B, H, L, D] to the [B, L, H, D] order of permuted inputs.
  const auto as_input = [&](const std::vector<float>& heads_major) {
    if (!c.permute_key_value) {
      return heads_major;
    }
    std::vector<float> token_major(heads_major.size());
    for (int64_t b = 0; b < c.batch; ++b) {
      for (int64_t h = 0; h < c.heads; ++h) {
        for (int64_t l = 0; l < c.keys; ++l) {
          std::copy_n(
              &heads_major[((b * c.heads + h) * c.keys + l) * c.dim],
              c.dim,
              &token_major[((b * c.keys + l) * c.heads + h) * c.dim]);
        }
      }
    }
    return token_major;
  };
  const std::vector<float> key_input = as_input(key);
  const std::vector<float> value_input = as_input(value);
  if (c.max_keys != 0) {
    compiled.executable->resize_input(1, {c.batch, c.heads, c.keys, c.dim});
    compiled.executable->resize_input(2, {c.batch, c.heads, c.keys, c.dim});
    if (!c.constant_mask) {
      compiled.executable->resize_input(3, c.mask_sizes);
    }
  }
  size_t input = 0;
  compiled.executable->set_input(
      input++, query.data(), query.size(), ScalarType::Float);
  compiled.executable->set_input(
      input++, key_input.data(), key_input.size(), ScalarType::Float);
  compiled.executable->set_input(
      input++, value_input.data(), value_input.size(), ScalarType::Float);
  const size_t mask_input = input;
  if (!c.constant_mask) {
    ++input;
  }
  if (c.indexed()) {
    std::vector<int64_t> index(c.batch);
    std::iota(index.begin(), index.end(), 0);
    compiled.executable->set_input(
        input, index.data(), index.size(), ScalarType::Long);
  }
  // Repeated execution with new masks, unless the mask is a constant.
  for (const int salt : c.constant_mask ? std::vector<int>{kConstantSalt}
                                        : std::vector<int>{3, 7}) {
    SCOPED_TRACE(salt);
    const std::vector<float> bias = cache_free_sdpa_bias(c, salt);
    if (!c.constant_mask && c.mask_dtype == fbs::ScalarType::BOOL) {
      const std::vector<uint8_t> keep = cache_free_sdpa_keep(c, salt);
      compiled.executable->set_input(
          mask_input, keep.data(), keep.size(), ScalarType::Bool);
    } else if (!c.constant_mask) {
      compiled.executable->set_input(
          mask_input, bias.data(), bias.size(), ScalarType::Float);
    }
    compiled.executable->execute();
    std::vector<float> output(query.size());
    compiled.executable->get_output(
        0, output.data(), output.size(), ScalarType::Float);
    const std::vector<float> expected =
        cache_free_sdpa_reference(c, query, key, value, bias);
    const float tolerance = c.dtype == fbs::ScalarType::HALF ? 1e-2f : 1e-4f;
    for (size_t i = 0; i < output.size(); ++i) {
      EXPECT_NEAR(output[i], expected[i], tolerance) << i;
    }
  }
}

TEST(VulkanEngineTest, CacheFreeSdpaMatchesReference) {
  for (const int64_t keys : {1, 8, 9}) {
    for (const auto& [dtype, mask_sizes] :
         std::vector<std::pair<fbs::ScalarType, std::vector<int64_t>>>{
             {fbs::ScalarType::BOOL, {2, 2, 3, keys}},
             {fbs::ScalarType::FLOAT, {1, 1, 3, keys}},
             {fbs::ScalarType::FLOAT, {2, 2, 1, keys}},
             {fbs::ScalarType::FLOAT, {3, keys}},
             {fbs::ScalarType::BOOL, {keys}}}) {
      for (const auto& [index_output, index_key_value] :
           {std::pair{false, false},
            std::pair{true, false},
            std::pair{false, true}}) {
        SCOPED_TRACE(
            "keys " + std::to_string(keys) + " mask rank " +
            std::to_string(mask_sizes.size()) + " index_output " +
            std::to_string(index_output) + " index_key_value " +
            std::to_string(index_key_value));
        expect_cache_free_sdpa_matches_reference({
            .keys = keys,
            .mask_dtype = dtype,
            .mask_sizes = mask_sizes,
            .index_output = index_output,
            .index_key_value = index_key_value,
        });
      }
    }
  }
}

TEST(VulkanEngineTest, CacheFreeSdpaWithKeysExceedingTextureLimit) {
  auto* adapter = vkcompute::vkapi::runtime()->get_adapter_p();
  const int64_t texture_limit = adapter->max_texture3d_dim();
  CacheFreeSdpaCase c;
  c.batch = 1;
  c.heads = 1;
  c.queries = 1;
  c.keys = texture_limit + 1;
  c.mask_sizes = {c.keys};
  for (const auto dtype : {fbs::ScalarType::FLOAT, fbs::ScalarType::BOOL}) {
    if (dtype == fbs::ScalarType::BOOL &&
        !adapter->has_full_int8_buffers_support()) {
      continue;
    }
    for (const bool constant_mask : {false, true}) {
      SCOPED_TRACE(
          "dtype " + std::to_string(static_cast<int>(dtype)) +
          " constant_mask " + std::to_string(constant_mask));
      c.mask_dtype = dtype;
      c.constant_mask = constant_mask;
      expect_cache_free_sdpa_matches_reference(c);
    }
  }
}

TEST(VulkanEngineTest, CacheFreeSdpaReadsPermutedKeysAndValues) {
  const int64_t texture_limit =
      vkcompute::vkapi::runtime()->get_adapter_p()->max_texture3d_dim();
  // Past the texture limit, the views and permutes stay buffer views, the
  // permutes strided.
  for (const int64_t keys : {int64_t{9}, texture_limit + 1}) {
    SCOPED_TRACE(keys);
    expect_cache_free_sdpa_matches_reference({
        .queries = 1,
        .keys = keys,
        .mask_dtype = fbs::ScalarType::FLOAT,
        .mask_sizes = {keys},
        .permute_key_value = true,
    });
  }
}

// Buffer rows are padded to whole texels, like texture rows.
TEST(VulkanEngineTest, CacheFreeSdpaReadsHeadWidthNotMultipleOfFour) {
  for (const auto& [index_output, index_key_value] :
       {std::pair{false, false},
        std::pair{true, false},
        std::pair{false, true}}) {
    SCOPED_TRACE(
        "index_output " + std::to_string(index_output) + " index_key_value " +
        std::to_string(index_key_value));
    expect_cache_free_sdpa_matches_reference({
        .dim = 6,
        .mask_dtype = fbs::ScalarType::FLOAT,
        .mask_sizes = {1, 1, 3, 9},
        .index_output = index_output,
        .index_key_value = index_key_value,
    });
  }
}

TEST(VulkanEngineTest, CacheFreeSdpaRunsInHalf) {
  for (const auto mask_dtype : {fbs::ScalarType::BOOL, fbs::ScalarType::HALF}) {
    for (const bool index_output : {false, true}) {
      SCOPED_TRACE(
          "mask dtype " + std::to_string(static_cast<int>(mask_dtype)) +
          " index_output " + std::to_string(index_output));
      expect_cache_free_sdpa_matches_reference({
          .dtype = fbs::ScalarType::HALF,
          .mask_dtype = mask_dtype,
          .mask_sizes = {1, 1, 3, 9},
          .index_output = index_output,
      });
    }
  }
}

// The attention weights resize to whole texels per row.
TEST(VulkanEngineTest, CacheFreeSdpaResizesKeys) {
  for (const int64_t keys : {9, 1}) {
    for (const auto mask_dtype :
         {fbs::ScalarType::FLOAT, fbs::ScalarType::BOOL}) {
      for (const bool index_output : {false, true}) {
        SCOPED_TRACE(
            "keys " + std::to_string(keys) + " mask dtype " +
            std::to_string(static_cast<int>(mask_dtype)) + " index_output " +
            std::to_string(index_output));
        expect_cache_free_sdpa_matches_reference({
            .keys = keys,
            .max_keys = 12,
            .mask_dtype = mask_dtype,
            .mask_sizes = {1, 1, 3, keys},
            .index_output = index_output,
        });
      }
    }
  }
}

TEST(VulkanEngineTest, CacheFreeSdpaReadsConstantMasks) {
  for (const auto dtype : {fbs::ScalarType::BOOL, fbs::ScalarType::FLOAT}) {
    for (const bool index_output : {false, true}) {
      SCOPED_TRACE(
          "dtype " + std::to_string(static_cast<int>(dtype)) +
          " index_output " + std::to_string(index_output));
      expect_cache_free_sdpa_matches_reference({
          .mask_dtype = dtype,
          .mask_sizes = {1, 1, 3, 9},
          .constant_mask = true,
          .index_output = index_output,
      });
    }
  }
}

TEST(VulkanEngineTest, RejectsHFAttentionWithNonzeroKvOffset) {
  try {
    compile_program(make_hf_attention_program(), make_hf_attention_tensors(1));
    FAIL() << "expected the nonzero kv_offset to be rejected";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(
        std::string(e.what()).find("constant 'kv_offset' must all be zero"),
        std::string::npos)
        << e.what();
  }
}

// Prefill then a decode call, against keys and values accumulated across both
// calls. With RoPE, q and k rotate by their positions as HF's rotate_half does.
// Buffer rows are padded to whole texels, so head widths need not be multiples
// of 4.
void expect_hf_attention_across_calls(
    bool use_rope,
    int64_t head_dim,
    std::optional<double> scale) {
  CompiledProgram compiled = compile_program(
      make_hf_attention_program(use_rope, head_dim, scale),
      make_hf_attention_tensors(0));
  const auto rotated = [&](std::vector<float> x,
                           int64_t heads,
                           const std::vector<int64_t>& positions) {
    if (!use_rope) {
      return x;
    }
    const int64_t half = head_dim / 2;
    for (int64_t t = 0; t < kHfTokens; ++t) {
      for (int64_t h = 0; h < heads; ++h) {
        float* row = x.data() + (t * heads + h) * head_dim;
        for (int64_t i = 0; i < half; ++i) {
          const float angle = static_cast<float>(positions[t]) *
              std::pow(10000.0f, -2.0f * i / kHfDim);
          const float first = row[i];
          const float second = row[i + half];
          row[i] = first * std::cos(angle) - second * std::sin(angle);
          row[i + half] = second * std::cos(angle) + first * std::sin(angle);
        }
      }
    }
    return x;
  };
  const float effective_scale = static_cast<float>(
      scale.value_or(1.0 / std::sqrt(static_cast<double>(head_dim))));
  std::vector<float> all_k;
  std::vector<float> all_v;
  for (int64_t call = 0; call < 2; ++call) {
    SCOPED_TRACE(call);
    std::vector<int64_t> positions(kHfTokens);
    std::iota(positions.begin(), positions.end(), call * kHfTokens);
    std::vector<float> q(kHfTokens * kHfHeads * head_dim);
    std::vector<float> k(kHfTokens * kHfKvHeads * head_dim);
    std::vector<float> v(k.size());
    for (size_t i = 0; i < q.size(); ++i) {
      q[i] = sdpa_input_value(i, 5 + call);
    }
    for (size_t i = 0; i < k.size(); ++i) {
      k[i] = sdpa_input_value(i, 7 + call);
      v[i] = sdpa_input_value(i, 2 + call);
    }
    const std::vector<float> q_rotated = rotated(q, kHfHeads, positions);
    const std::vector<float> k_rotated = rotated(k, kHfKvHeads, positions);
    all_k.insert(all_k.end(), k_rotated.begin(), k_rotated.end());
    all_v.insert(all_v.end(), v.begin(), v.end());
    compiled.executable->set_input(0, q.data(), q.size(), ScalarType::Float);
    compiled.executable->set_input(1, k.data(), k.size(), ScalarType::Float);
    compiled.executable->set_input(2, v.data(), v.size(), ScalarType::Float);
    compiled.executable->set_input(
        3, positions.data(), positions.size(), ScalarType::Long);
    compiled.executable->execute();
    // Reuse the recorded commands at the same positions before advancing.
    compiled.executable->execute();
    std::vector<float> output(q.size());
    compiled.executable->get_output(
        0, output.data(), output.size(), ScalarType::Float);

    for (int64_t t = 0; t < kHfTokens; ++t) {
      const int64_t context = positions[t] + 1;
      for (int64_t h = 0; h < kHfHeads; ++h) {
        const int64_t kv_head = h / (kHfHeads / kHfKvHeads);
        std::vector<float> weights(context, 0.0f);
        for (int64_t s = 0; s < context; ++s) {
          for (int64_t d = 0; d < head_dim; ++d) {
            weights[s] += q_rotated[(t * kHfHeads + h) * head_dim + d] *
                all_k[(s * kHfKvHeads + kv_head) * head_dim + d];
          }
          weights[s] *= effective_scale;
        }
        const float max_score =
            *std::max_element(weights.begin(), weights.end());
        float sum = 0.0f;
        for (float& weight : weights) {
          weight = std::exp(weight - max_score);
          sum += weight;
        }
        for (int64_t d = 0; d < head_dim; ++d) {
          float expected = 0.0f;
          for (int64_t s = 0; s < context; ++s) {
            expected += weights[s] / sum *
                all_v[(s * kHfKvHeads + kv_head) * head_dim + d];
          }
          EXPECT_NEAR(
              output[(t * kHfHeads + h) * head_dim + d], expected, 1e-4f)
              << "token " << t << ", head " << h << ", dimension " << d;
        }
      }
    }
  }
}

TEST(VulkanStateWritebackTest, ExecutesLearnedPositionAttentionAcrossCalls) {
  for (const auto& [head_dim, scale] :
       {std::pair{kHfDim, 1.0},
        std::pair{int64_t{6}, 1.0},
        std::pair{kHfDim, 0.125}}) {
    SCOPED_TRACE(
        "head_dim " + std::to_string(head_dim) + " scale " +
        std::to_string(scale));
    expect_hf_attention_across_calls(/*use_rope=*/false, head_dim, scale);
  }
}

TEST(VulkanStateWritebackTest, ExecutesRopeAttentionAcrossCalls) {
  for (const std::optional<double> scale :
       {std::optional<double>{}, std::optional<double>{0.5}}) {
    SCOPED_TRACE(scale ? std::to_string(*scale) : "default");
    expect_hf_attention_across_calls(/*use_rope=*/true, kHfDim, scale);
  }
}

TEST(VulkanStateWritebackTest, CountsHFAttentionCacheRowsOnlyAfterExecute) {
  CompiledProgram compiled = compile_program(
      make_hf_attention_program(), make_hf_attention_tensors(0));
  const std::vector<int64_t> prefill = {0, 1, 2, 3};
  const std::vector<int64_t> next = {4, 5, 6, 7};
  std::vector<float> q(kHfTokens * kHfHeads * kHfDim);
  std::vector<float> kv(kHfTokens * kHfKvHeads * kHfDim);
  for (size_t i = 0; i < q.size(); ++i) {
    q[i] = sdpa_input_value(i, 5);
  }
  for (size_t i = 0; i < kv.size(); ++i) {
    kv[i] = sdpa_input_value(i, 7);
  }

  // Setting a position input without executing writes no cache rows.
  compiled.executable->set_input(
      3, prefill.data(), prefill.size(), ScalarType::Long);
  EXPECT_THROW(
      compiled.executable->set_input(
          3, next.data(), next.size(), ScalarType::Long),
      std::runtime_error);

  compiled.executable->set_input(
      3, prefill.data(), prefill.size(), ScalarType::Long);
  compiled.executable->set_input(0, q.data(), q.size(), ScalarType::Float);
  compiled.executable->set_input(1, kv.data(), kv.size(), ScalarType::Float);
  compiled.executable->set_input(2, kv.data(), kv.size(), ScalarType::Float);
  compiled.executable->execute();
  EXPECT_NO_THROW(compiled.executable->set_input(
      3, next.data(), next.size(), ScalarType::Long));
}
// cppcheck-suppress-end syntaxError

} // namespace
} // namespace ptn::vulkan_test
