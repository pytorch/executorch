/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <ATen/ATen.h>

#include <executorch/backends/vulkan/runtime/api/api.h>
#include <executorch/backends/vulkan/runtime/graph/ComputeGraph.h>
#include <executorch/backends/vulkan/runtime/graph/ops/OperatorRegistry.h>
#include <executorch/backends/vulkan/runtime/graph/ops/impl/Staging.h>

#include <executorch/extension/aten_util/make_aten_functor_from_et_functor.h>
#include <executorch/extension/kernel_util/make_boxed_from_unboxed_functor.h>
#include <executorch/extension/llm/custom_ops/op_sdpa.h>

#include "test_utils.h"

#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <optional>
#include <utility>

//
// SDPA Mode Enum
//

enum class SDPAMode { DECOMPOSED, FUSED, ATTN_WEIGHT_ONLY };

std::ostream& operator<<(std::ostream& os, const SDPAMode& mode) {
  switch (mode) {
    case SDPAMode::DECOMPOSED:
      return os << "DECOMPOSED";
    case SDPAMode::FUSED:
      return os << "FUSED";
    case SDPAMode::ATTN_WEIGHT_ONLY:
      return os << "ATTN_WEIGHT_ONLY";
  }
  return os;
}

namespace torch {
namespace executor {
namespace native {

// The below are copied from executorch/extension/llm/custom_ops/op_sdpa_aot.cpp
// They are needed because the original definitions are inaccessible due to
// being defined in an anonymous namespace.

Tensor& sdpa_with_kv_cache_out_no_context(
    const Tensor& q_projected,
    const Tensor& k_projected,
    const Tensor& v_projected,
    Tensor& key_cache,
    Tensor& value_cache,
    const int64_t start_pos,
    const int64_t seq_len,
    // @lint-ignore CLANGTIDY facebook-hte-ConstantArgumentPassByValue
    // @lint-ignore CLANGTIDY facebook-hte-ParameterMightThrowOnCopy
    const optional<Tensor> attn_mask,
    const double dropout_p,
    const bool is_causal,
    // @lint-ignore CLANGTIDY facebook-hte-ParameterMightThrowOnCopy
    const optional<double> scale,
    Tensor& output) {
  executorch::runtime::KernelRuntimeContext context{};
  return torch::executor::native::sdpa_with_kv_cache_out(
      context,
      q_projected,
      k_projected,
      v_projected,
      key_cache,
      value_cache,
      start_pos,
      seq_len,
      attn_mask,
      dropout_p,
      is_causal,
      scale,
      output);
}

at::Tensor sdpa_with_kv_cache_aten(
    const at::Tensor& q_projected,
    const at::Tensor& k_projected,
    const at::Tensor& v_projected,
    at::Tensor& key_cache,
    at::Tensor& value_cache,
    const int64_t start_pos,
    const int64_t seq_len,
    // @lint-ignore CLANGTIDY facebook-hte-ConstantArgumentPassByValue
    // @lint-ignore CLANGTIDY facebook-hte-ParameterMightThrowOnCopy
    const std::optional<at::Tensor>& attn_mask,
    const double dropout_p,
    const bool is_causal,
    // @lint-ignore CLANGTIDY facebook-hte-ParameterMightThrowOnCopy
    const std::optional<double> scale) {
  auto output = at::empty_like(q_projected);
  WRAP_TO_ATEN(sdpa_with_kv_cache_out_no_context, 11)
  (q_projected,
   k_projected,
   v_projected,
   key_cache,
   value_cache,
   start_pos,
   seq_len,
   attn_mask,
   dropout_p,
   is_causal,
   scale,
   output);
  return output;
}

} // namespace native
} // namespace executor
} // namespace torch

//
// Reference Implementation
//

/*
 * Converts a boolean mask to an additive mask. Values that are false are
 * converted to -inf, and values that are true are converted to 0.
 */
at::Tensor convert_boolean_attn_mask(
    const at::Tensor& attn_mask,
    caffe2::TypeMeta dtype) {
  // Convert boolean mask to additive mask; need to invert mask to indicate what
  // to mask *out*.
  if (attn_mask.dtype() == at::kBool) {
    return at::where(
        attn_mask.logical_not(),
        -std::numeric_limits<double>::infinity(),
        at::scalar_tensor(
            0.0, at::TensorOptions().dtype(dtype).device(attn_mask.device())));
  }
  // Otherwise, attn_mask represents an additive attention tensor
  return attn_mask;
}

/*
 * Construct an attention mask for SDPA.
 * 1. Construct a square matrix of ones with each dim equal to start_pos +
 *    seq_len
 * 2. Keep the lower triangular elements as 1 and set the rest to 0
 * 3. Slice the mask to keep only seq_len rows starting from input_pos
 * 4. Convert the mask to an additive mask
 */
at::Tensor construct_attention_mask(
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const int start_pos) {
  const int max_seq_len = k_cache.size(1);
  const int seq_len = q.size(1);

  const int length = start_pos + seq_len;
  at::Tensor attn_mask_base =
      at::ones({length, length}, q.options().dtype(at::kBool)).tril();

  at::Tensor attn_mask_sliced =
      at::slice(attn_mask_base, 0, start_pos, start_pos + seq_len);

  attn_mask_sliced = convert_boolean_attn_mask(attn_mask_sliced, q.dtype());
  return attn_mask_sliced;
}

/*
 * Reference implementation of SDPA
 */
at::Tensor sdpa_reference_impl(
    const at::Tensor& q_projected,
    const at::Tensor& k_projected,
    const at::Tensor& v_projected,
    at::Tensor& key_cache,
    at::Tensor& value_cache,
    const int64_t start_pos,
    const int64_t seq_len,
    const std::optional<at::Tensor>& __attn_mask_ignored,
    const double dropout_p,
    const bool is_causal,
    const std::optional<double> scale,
    SDPAMode mode = SDPAMode::DECOMPOSED) {
  at::Tensor attn_mask =
      construct_attention_mask(q_projected, key_cache, start_pos);

  // Cache update
  at::Tensor key_cache_updated = at::slice_scatter(
      key_cache, k_projected, 1, start_pos, start_pos + k_projected.size(1));
  at::Tensor value_cache_updated = at::slice_scatter(
      value_cache, v_projected, 1, start_pos, start_pos + v_projected.size(1));

  // Write back to input
  key_cache = key_cache_updated;
  value_cache = value_cache_updated;

  at::Tensor key_cache_sliced =
      at::slice(key_cache_updated, 1, 0, start_pos + q_projected.size(1));

  at::Tensor value_cache_sliced =
      at::slice(value_cache_updated, 1, 0, start_pos + q_projected.size(1));

  // Since n_heads may not be the same as n_kv_heads, the sliced k and v cache
  // matrices need to be "expanded" to match
  const int num_repeats = q_projected.size(2) / key_cache.size(2);
  at::Tensor key_cache_sliced_repeated =
      at::repeat_interleave(key_cache_sliced, num_repeats, 2);
  at::Tensor value_cache_sliced_repeated =
      at::repeat_interleave(value_cache_sliced, num_repeats, 2);

  at::Tensor q_transposed = q_projected.transpose(1, 2);
  at::Tensor k_transposed = key_cache_sliced_repeated.transpose(1, 2);
  at::Tensor v_transposed = value_cache_sliced_repeated.transpose(1, 2);

  at::Tensor k_transposed_2 = k_transposed.transpose(-2, -1);
  at::Tensor attn_weight_prescale = at::matmul(q_transposed, k_transposed_2);

  float scale_factor = 1.0 / sqrt(q_transposed.size(-1));
  at::Tensor attn_weight = attn_weight_prescale * scale_factor + attn_mask;

  if (mode == SDPAMode::ATTN_WEIGHT_ONLY) {
    return attn_weight;
  }

  at::Tensor attn_weight_softmax = at::softmax(attn_weight, -1);
  at::Tensor out = at::matmul(attn_weight_softmax, v_transposed);

  return out.transpose(1, 2);
}

//
// Test functions
//

void test_reference_sdpa(
    const int start_input_pos,
    const int sequence_len,
    const int head_dim,
    const int num_heads,
    const int num_kv_heads,
    const int batch_size,
    const int max_seq_len,
    at::ScalarType dtype = at::kFloat) {
  // K and V caches. Need an extra set for the reference implementation
  at::Tensor k_cache = at::zeros(
      {batch_size, max_seq_len, num_kv_heads, head_dim},
      at::device(at::kCPU).dtype(dtype));
  at::Tensor v_cache = at::zeros_like(k_cache);

  at::Tensor k_cache_ref = at::zeros_like(k_cache);
  at::Tensor v_cache_ref = at::zeros_like(v_cache);

  for (int input_pos = start_input_pos; input_pos + sequence_len < max_seq_len;
       input_pos += sequence_len) {
    at::Tensor q = at::rand(
        {batch_size, sequence_len, num_heads, head_dim},
        at::device(at::kCPU).dtype(dtype));
    at::Tensor k = at::rand(
        {batch_size, sequence_len, num_kv_heads, head_dim},
        at::device(at::kCPU).dtype(dtype));
    at::Tensor v = at::rand_like(k);

    at::Tensor reference_impl_out = sdpa_reference_impl(
        q, k, v, k_cache, v_cache, input_pos, sequence_len, {}, 0.0, true, {});

    at::Tensor reference_out = torch::executor::native::sdpa_with_kv_cache_aten(
        q,
        k,
        v,
        k_cache_ref,
        v_cache_ref,
        input_pos,
        sequence_len,
        {},
        0.0,
        true,
        {});

    ASSERT_TRUE(at::allclose(reference_impl_out, reference_out));
  }
}

void test_vulkan_sdpa(
    const int start_input_pos,
    const std::vector<int>& sequence_lens,
    const int head_dim,
    const int num_heads,
    const int num_kv_heads,
    const int batch_size,
    vkcompute::utils::StorageType storage_type,
    at::ScalarType dtype = at::kFloat,
    SDPAMode mode = SDPAMode::DECOMPOSED) {
  // compute the max sequence length
  int max_seq_len = start_input_pos;
  for (int i = 0; i < sequence_lens.size(); ++i) {
    max_seq_len += sequence_lens[i];
  }
  // Add some extra space to the max sequence length
  max_seq_len += 128;

  const int init_seq_len = max_seq_len;
  // K and V caches
  at::Tensor k_cache = at::zeros(
      {batch_size, max_seq_len, num_kv_heads, head_dim},
      at::device(at::kCPU).dtype(dtype));

  at::Tensor v_cache = at::zeros_like(k_cache);

  // Reference input data
  at::Tensor q = at::empty(
      {batch_size, init_seq_len, num_heads, head_dim},
      at::device(at::kCPU).dtype(dtype));
  at::Tensor k = at::empty(
      {batch_size, init_seq_len, num_kv_heads, head_dim},
      at::device(at::kCPU).dtype(dtype));
  at::Tensor v = at::empty_like(k);

  // Get reference output
  at::Tensor out = at::empty_like(q);
  if (mode == SDPAMode::ATTN_WEIGHT_ONLY) {
    out = at::empty(
        {batch_size, num_heads, init_seq_len, init_seq_len},
        at::device(at::kCPU).dtype(dtype));
  }

  // Build Vulkan SDPA graph
  using namespace vkcompute;

  GraphConfig config;
  ComputeGraph graph(config);

  // "Data" variant for vulkan initialization

  at::Tensor k_cache_data = at::zeros_like(k_cache);
  at::Tensor v_cache_data = at::zeros_like(v_cache);

#define MAKE_TENSORREF_FOR(x)              \
  ValueRef r_##x = graph.add_tensorref(    \
      x.sizes().vec(),                     \
      from_at_scalartype(x.scalar_type()), \
      x.const_data_ptr());

  MAKE_TENSORREF_FOR(k_cache_data);
  MAKE_TENSORREF_FOR(v_cache_data);

#define MAKE_INPUT_FOR(x)                    \
  IOValueRef r_##x = graph.add_input_tensor( \
      x.sizes().vec(), from_at_scalartype(x.scalar_type()), storage_type);

  MAKE_INPUT_FOR(q);
  MAKE_INPUT_FOR(k);
  MAKE_INPUT_FOR(v);
#undef MAKE_INPUT_FOR

  const ValueRef r_input_pos_symint = graph.add_symint(start_input_pos);
  const ValueRef r_out = graph.add_tensor(
      out.sizes().vec(), from_at_scalartype(out.scalar_type()), storage_type);

  switch (mode) {
    case SDPAMode::DECOMPOSED: {
      const ValueRef r_k_cache = graph.add_tensor(
          k_cache_data.sizes().vec(),
          from_at_scalartype(k_cache_data.scalar_type()),
          storage_type);
      const ValueRef r_v_cache = graph.add_tensor(
          v_cache_data.sizes().vec(),
          from_at_scalartype(v_cache_data.scalar_type()),
          storage_type);
      const ValueRef r_dummy_out = graph.add_tensor(
          {1}, from_at_scalartype(out.scalar_type()), utils::kBuffer);
      VK_GET_OP_FN("update_cache.default")
      (graph,
       {
           r_k.value,
           r_k_cache,
           r_input_pos_symint,
           r_dummy_out,
       });
      VK_GET_OP_FN("update_cache.default")
      (graph,
       {
           r_v.value,
           r_v_cache,
           r_input_pos_symint,
           r_dummy_out,
       });
      VK_GET_OP_FN("llama.custom_sdpa.default")
      (graph,
       {
           r_q.value,
           r_k_cache,
           r_v_cache,
           r_input_pos_symint,
           kDummyValueRef, // attn_mask
           kDummyValueRef, // dropout_p
           kDummyValueRef, // is_causal
           kDummyValueRef, // scale
           r_out,
       });
    } break;
    case SDPAMode::FUSED:
      VK_GET_OP_FN("sdpa_with_kv_cache.default")
      (graph,
       {
           r_q.value,
           r_k.value,
           r_v.value,
           r_k_cache_data,
           r_v_cache_data,
           r_input_pos_symint,
           kDummyValueRef, // sequence_len
           kDummyValueRef, // attn_mask
           kDummyValueRef, // dropout_p
           kDummyValueRef, // is_causal
           kDummyValueRef, // scale
           r_out,
       });
      break;
    case SDPAMode::ATTN_WEIGHT_ONLY:
      VK_GET_OP_FN("testing.compute_attn_weight_with_kv_cache.default")
      (graph,
       {
           r_q.value,
           r_k.value,
           r_v.value,
           r_k_cache_data,
           r_v_cache_data,
           r_input_pos_symint,
           kDummyValueRef, // sequence_len
           kDummyValueRef, // attn_mask
           kDummyValueRef, // dropout_p
           kDummyValueRef, // is_causal
           kDummyValueRef, // scale
           r_out,
       });
      break;
    default:
      VK_THROW("Unsupported SDPA mode");
  }

  ValueRef staging_out = graph.set_output_tensor(r_out);

  graph.prepare();

  graph.prepack();

  //
  // Run model
  //

#define COPY_INPUT(x)                     \
  graph.maybe_cast_and_copy_into_staging( \
      r_##x.staging,                      \
      x.const_data_ptr(),                 \
      x.numel(),                          \
      from_at_scalartype(x.scalar_type()));

#define EXTRACT_TENSOR(x)                             \
  at::Tensor vk_##x = at::zeros_like(x).contiguous(); \
  graph.maybe_cast_and_copy_from_staging(             \
      staging_##x,                                    \
      vk_##x.mutable_data_ptr(),                      \
      vk_##x.numel(),                                 \
      from_at_scalartype(vk_##x.scalar_type()));

  torch::manual_seed(0);

  int input_pos = start_input_pos;
  for (auto seq_len : sequence_lens) {
    q = at::rand(
        {batch_size, seq_len, num_heads, head_dim},
        at::device(at::kCPU).dtype(dtype));
    k = at::rand(
        {batch_size, seq_len, num_kv_heads, head_dim},
        at::device(at::kCPU).dtype(dtype));
    v = at::rand_like(k);

    at::Tensor reference_out = sdpa_reference_impl(
        q, k, v, k_cache, v_cache, input_pos, seq_len, {}, 0.0, true, {}, mode);

    graph.set_symint(r_input_pos_symint, input_pos);
    graph.resize_input(0, q.sizes().vec());
    graph.resize_input(1, k.sizes().vec());
    graph.resize_input(2, v.sizes().vec());
    graph.propagate_resize();

    // Run Vulkan SDPA
    COPY_INPUT(q);
    COPY_INPUT(k);
    COPY_INPUT(v);

    graph.execute();

    if (mode == SDPAMode::ATTN_WEIGHT_ONLY) {
      const int context_len = input_pos + seq_len;
      const int context_len_align_up4 = (context_len + 3) & ~3;
      const int seq_len_align_up4 = (seq_len + 3) & ~3;

      out = at::empty(
          {batch_size, num_heads, seq_len_align_up4, context_len_align_up4},
          q.options());
    } else {
      out = at::empty_like(q);
    }
    EXTRACT_TENSOR(out);

    if (mode == SDPAMode::ATTN_WEIGHT_ONLY) {
      // Index vk_out to only include the relevant seq_len and context_len
      // dimensions
      int context_len = input_pos + seq_len;
      vk_out = vk_out.index(
          {at::indexing::Slice(),
           at::indexing::Slice(),
           at::indexing::Slice(0, seq_len),
           at::indexing::Slice(0, context_len)});
    }

    if (mode == SDPAMode::ATTN_WEIGHT_ONLY && dtype == at::kHalf) {
      // Masked weights are -inf, which fp16 shader math need not preserve on
      // GPUs without shaderSignedZeroInfNanPreserveFloat16. DECOMPOSED and
      // FUSED still check the mask end to end through the softmax.
      vk_out = at::where(at::isneginf(reference_out), reference_out, vk_out);
    }

    const double rtol = dtype == at::kHalf ? 1e-2 : 1e-5;
    const double atol = dtype == at::kHalf ? 1e-2 : 1e-8;
    const bool output_correct = at::allclose(reference_out, vk_out, rtol, atol);
    if (!output_correct) {
      // Print only differing tensor elements side by side for easier comparison
      auto ref_flat = reference_out.flatten();
      auto vk_flat = vk_out.flatten();
      auto numel = ref_flat.numel();
      std::cout << "While testing " << mode << " mode with " << storage_type
                << " storage" << std::endl;
      std::cout << "reference_out\tvk_out\tindex" << std::endl;
      int first_diff_idx = -1;
      auto sizes = reference_out.sizes();
      int d0 = sizes[0], d1 = sizes[1], d2 = sizes[2], d3 = sizes[3];
      for (int i = 0; i < numel; ++i) {
        if (std::abs(ref_flat[i].item<double>() - vk_flat[i].item<double>()) >
            1e-4) {
          // Compute 4-D index from flat index
          int i0 = i / (d1 * d2 * d3);
          int rem0 = i % (d1 * d2 * d3);
          int i1 = rem0 / (d2 * d3);
          int rem1 = rem0 % (d2 * d3);
          int i2 = rem1 / d3;
          int i3 = rem1 % d3;
          std::cout << ref_flat[i].item() << "\t" << vk_flat[i].item() << "\t["
                    << i0 << ", " << i1 << ", " << i2 << ", " << i3 << "]"
                    << std::endl;
          if (first_diff_idx == -1) {
            first_diff_idx = i;
          }
          break;
        }
      }
      if (first_diff_idx != -1) {
        // Compute 4-D index from flat index
        int i0 = first_diff_idx / (d1 * d2 * d3);
        int rem0 = first_diff_idx % (d1 * d2 * d3);
        int i1 = rem0 / (d2 * d3);
        int rem1 = rem0 % (d2 * d3);
        int i2 = rem1 / d3;
        int i3 = rem1 % d3;
        std::cout << "First difference at flat index " << first_diff_idx
                  << " which is tensor index [" << i0 << ", " << i1 << ", "
                  << i2 << ", " << i3 << "]" << std::endl;
      }

      at::Tensor diffs = at::abs(reference_out - vk_out);

      std::cout << "Failed at input_pos " << input_pos << " with seq_len "
                << seq_len << std::endl;

      std::cout << "Maximum difference: " << std::endl;
      std::cout << at::max(diffs).item() << std::endl;
      std::cout << "Found at index " << std::endl;
      std::cout << at::argmax(diffs).item() << std::endl;

      std::cout << "Maximum value observed: " << std::endl;
      std::cout << at::max(at::abs(at::cat({reference_out, vk_out}, -1))).item()
                << std::endl;
    }
    ASSERT_TRUE(output_correct);

    input_pos += seq_len;
  }
}

void test_vulkan_sdpa(
    const int start_input_pos,
    const std::vector<int>& sequence_lens,
    const int head_dim,
    const int num_heads,
    const int num_kv_heads,
    const int batch_size,
    at::ScalarType dtype = at::kFloat) {
  for (SDPAMode mode :
       {SDPAMode::ATTN_WEIGHT_ONLY, SDPAMode::DECOMPOSED, SDPAMode::FUSED}) {
    // Test texture
    test_vulkan_sdpa(
        start_input_pos,
        sequence_lens,
        head_dim,
        num_heads,
        num_kv_heads,
        batch_size,
        vkcompute::utils::kTexture3D,
        dtype,
        mode);

    // Test buffer
    test_vulkan_sdpa(
        start_input_pos,
        sequence_lens,
        head_dim,
        num_heads,
        num_kv_heads,
        batch_size,
        vkcompute::utils::kBuffer,
        dtype,
        mode);
  }
}

//
// General-purpose fused SDPA tests (et_vk.sdpa)
//

// Bias shapes: kBroadcast is [B, 1, 1, L]. kPerQuery is [B, 1, S, L], with one
// row per query; kPerQueryFirstRowMasked also masks query 0 entirely with -inf.
enum class BiasKind { kNone, kBroadcast, kPerQuery, kPerQueryFirstRowMasked };

void test_vulkan_general_sdpa(
    const int batch_size,
    const int num_heads,
    const int q_seq_len,
    const int kv_seq_len,
    const int head_dim,
    const BiasKind bias_kind,
    at::ScalarType dtype = at::kFloat,
    vkcompute::utils::StorageType storage = vkcompute::utils::kBuffer,
    // If nonzero, the graph is built for this many keys, then resized.
    const int max_kv_seq_len = 0,
    // The query's dtype if unset.
    std::optional<at::ScalarType> mask_dtype = std::nullopt) {
  const bool has_bias = bias_kind != BiasKind::kNone;
  const at::ScalarType bias_dtype = mask_dtype.value_or(dtype);
  torch::manual_seed(42);

  // Generate random inputs in [B, H, S, D] layout
  at::Tensor q = at::rand(
      {batch_size, num_heads, q_seq_len, head_dim},
      at::device(at::kCPU).dtype(at::kFloat));
  at::Tensor k = at::rand(
      {batch_size, num_heads, kv_seq_len, head_dim},
      at::device(at::kCPU).dtype(at::kFloat));
  at::Tensor v = at::rand(
      {batch_size, num_heads, kv_seq_len, head_dim},
      at::device(at::kCPU).dtype(at::kFloat));

  std::optional<at::Tensor> bias = std::nullopt;
  if (has_bias) {
    const int bias_seq_len = bias_kind == BiasKind::kBroadcast ? 1 : q_seq_len;
    bias = at::rand(
               {batch_size, 1, bias_seq_len, kv_seq_len},
               at::device(at::kCPU).dtype(at::kFloat)) *
            2.0 -
        1.0;
    if (bias_kind == BiasKind::kPerQueryFirstRowMasked) {
      bias.value().select(2, 0).fill_(-std::numeric_limits<float>::infinity());
    }
  }

  // Compute reference output in fp32
  at::Tensor reference_out = at::scaled_dot_product_attention(q, k, v, bias);

  // Cast to test dtype for Vulkan
  q = q.to(dtype);
  k = k.to(dtype);
  v = v.to(dtype);
  if (bias.has_value()) {
    bias = bias.value().to(bias_dtype);
  }

  // Build Vulkan compute graph
  using namespace vkcompute;

  GraphConfig config;
  ComputeGraph graph(config);

  const auto built_sizes = [&](const at::Tensor& t, int64_t key_axis) {
    std::vector<int64_t> sizes = t.sizes().vec();
    if (max_kv_seq_len > 0) {
      sizes.at(key_axis) = max_kv_seq_len;
    }
    return sizes;
  };
  IOValueRef r_q = graph.add_input_tensor(
      q.sizes().vec(), from_at_scalartype(dtype), storage);
  IOValueRef r_k = graph.add_input_tensor(
      built_sizes(k, 2), from_at_scalartype(dtype), storage);
  IOValueRef r_v = graph.add_input_tensor(
      built_sizes(v, 2), from_at_scalartype(dtype), storage);

  ValueRef r_bias = kDummyValueRef;
  IOValueRef r_bias_io = {};
  if (has_bias) {
    r_bias_io = graph.add_input_tensor(
        built_sizes(bias.value(), 3), from_at_scalartype(bias_dtype), storage);
    r_bias = r_bias_io.value;
  }

  const ValueRef r_out = graph.add_tensor(
      {batch_size, num_heads, q_seq_len, head_dim},
      from_at_scalartype(dtype),
      storage);

  VK_GET_OP_FN("et_vk.sdpa.default")
  (graph,
   {
       r_q.value,
       r_k.value,
       r_v.value,
       r_bias,
       kDummyValueRef, // scale (None -> 1/sqrt(head_dim))
       r_out,
   });

  ValueRef staging_out = graph.set_output_tensor(r_out);

  graph.prepare();
  graph.prepack();

  if (max_kv_seq_len > 0) {
    graph.resize_input(1, k.sizes().vec());
    graph.resize_input(2, v.sizes().vec());
    if (has_bias) {
      graph.resize_input(3, bias.value().sizes().vec());
    }
    graph.propagate_resize();
  }

  // Copy inputs
  graph.maybe_cast_and_copy_into_staging(
      r_q.staging, q.const_data_ptr(), q.numel(), from_at_scalartype(dtype));
  graph.maybe_cast_and_copy_into_staging(
      r_k.staging, k.const_data_ptr(), k.numel(), from_at_scalartype(dtype));
  graph.maybe_cast_and_copy_into_staging(
      r_v.staging, v.const_data_ptr(), v.numel(), from_at_scalartype(dtype));
  if (has_bias) {
    graph.maybe_cast_and_copy_into_staging(
        r_bias_io.staging,
        bias.value().const_data_ptr(),
        bias.value().numel(),
        from_at_scalartype(bias_dtype));
  }

  graph.execute();

  // Extract output
  at::Tensor vk_out = at::zeros(
                          {batch_size, num_heads, q_seq_len, head_dim},
                          at::device(at::kCPU).dtype(dtype))
                          .contiguous();
  graph.maybe_cast_and_copy_from_staging(
      staging_out,
      vk_out.mutable_data_ptr(),
      vk_out.numel(),
      from_at_scalartype(dtype));

  // Compare in fp32
  vk_out = vk_out.to(at::kFloat);

  // Use appropriate tolerance based on dtype
  double atol = dtype == at::kHalf ? 1e-2 : 1e-4;
  double rtol = dtype == at::kHalf ? 1e-2 : 1e-5;

  const bool output_correct = at::allclose(reference_out, vk_out, rtol, atol);
  if (!output_correct) {
    at::Tensor diffs = at::abs(reference_out - vk_out);
    std::cout << "General SDPA test failed:" << " B=" << batch_size
              << " H=" << num_heads << " S=" << q_seq_len << " L=" << kv_seq_len
              << " D=" << head_dim << " bias=" << static_cast<int>(bias_kind)
              << " dtype=" << dtype << " storage=" << storage << std::endl;
    std::cout << "Max diff: " << at::max(diffs).item() << std::endl;
    std::cout << "Max value: "
              << at::max(at::abs(at::cat({reference_out, vk_out}, -1))).item()
              << std::endl;

    // Print all elements for small tensors
    if (reference_out.numel() <= 64) {
      auto ref_flat = reference_out.flatten();
      auto vk_flat = vk_out.flatten();
      std::cout << "Reference vs Vulkan:" << std::endl;
      for (int i = 0; i < ref_flat.numel(); ++i) {
        std::cout << "  [" << i << "] ref=" << ref_flat[i].item<float>()
                  << " vk=" << vk_flat[i].item<float>() << " diff="
                  << std::abs(
                         ref_flat[i].item<float>() - vk_flat[i].item<float>())
                  << std::endl;
      }
    }
  }
  ASSERT_TRUE(output_correct);
}

// Basic correctness: small sizes, no bias, fp32
TEST(VulkanGeneralSDPATest, test_general_sdpa_small_no_bias) {
  test_vulkan_general_sdpa(1, 2, 4, 4, 8, BiasKind::kNone);
}

// With additive bias mask
TEST(VulkanGeneralSDPATest, test_general_sdpa_small_with_bias) {
  test_vulkan_general_sdpa(1, 2, 4, 8, 8, BiasKind::kBroadcast);
}

// Cross-attention: Q and K have different sequence lengths
TEST(VulkanGeneralSDPATest, test_general_sdpa_cross_attention) {
  test_vulkan_general_sdpa(1, 4, 4, 16, 16, BiasKind::kNone);
}

// Batch size > 1
TEST(VulkanGeneralSDPATest, test_general_sdpa_batched) {
  test_vulkan_general_sdpa(2, 4, 8, 8, 16, BiasKind::kNone);
}

// Larger head_dim with bias (EdgeTAM-like)
TEST(VulkanGeneralSDPATest, test_general_sdpa_large_head_dim) {
  test_vulkan_general_sdpa(1, 8, 4, 4, 32, BiasKind::kBroadcast);
}

// Non-aligned S (S is height dim, not width — no padding issue)
TEST(VulkanGeneralSDPATest, test_general_sdpa_non_aligned_s) {
  test_vulkan_general_sdpa(1, 2, 5, 4, 32, BiasKind::kNone);
}

// Non-aligned L and D are width dims, so their buffer rows carry padding
TEST(VulkanGeneralSDPATest, test_general_sdpa_non_aligned_l_and_d) {
  for (const auto bias_kind : {BiasKind::kNone, BiasKind::kBroadcast}) {
    for (const int kv_seq_len : {1, 5, 7}) {
      for (const int head_dim : {3, 6, 8}) {
        SCOPED_TRACE(
            ::testing::Message() << "bias=" << static_cast<int>(bias_kind)
                                 << " L=" << kv_seq_len << " D=" << head_dim);
        test_vulkan_general_sdpa(1, 2, 5, kv_seq_len, head_dim, bias_kind);
      }
    }
  }
}

TEST(VulkanGeneralSDPATest, test_general_sdpa_non_aligned_l_and_d_fp16) {
  test_vulkan_general_sdpa(
      /*batch_size=*/1,
      /*num_heads=*/2,
      /*q_seq_len=*/5,
      /*kv_seq_len=*/7,
      /*head_dim=*/6,
      /*bias_kind=*/BiasKind::kBroadcast,
      /*dtype=*/at::kHalf);
}

// Large number of heads
TEST(VulkanGeneralSDPATest, test_general_sdpa_many_heads) {
  test_vulkan_general_sdpa(1, 8, 4, 8, 32, BiasKind::kNone);
}

// fp16 — validates fp32 internal accumulation
TEST(VulkanGeneralSDPATest, test_general_sdpa_fp16) {
  test_vulkan_general_sdpa(
      /*batch_size=*/1,
      /*num_heads=*/4,
      /*q_seq_len=*/8,
      /*kv_seq_len=*/8,
      /*head_dim=*/16,
      /*bias_kind=*/BiasKind::kNone,
      /*dtype=*/at::kHalf);
}

// fp16 with bias
TEST(VulkanGeneralSDPATest, test_general_sdpa_fp16_with_bias) {
  test_vulkan_general_sdpa(
      /*batch_size=*/1,
      /*num_heads=*/4,
      /*q_seq_len=*/8,
      /*kv_seq_len=*/16,
      /*head_dim=*/16,
      /*bias_kind=*/BiasKind::kBroadcast,
      /*dtype=*/at::kHalf);
}

// L % 4 != 0: padded bias and attention weight rows.
TEST(VulkanGeneralSDPATest, test_general_sdpa_non_aligned_l_per_query_bias) {
  for (const auto storage :
       {vkcompute::utils::kBuffer, vkcompute::utils::kTexture3D}) {
    for (const int kv_seq_len : {1, 9}) {
      test_vulkan_general_sdpa(
          /*batch_size=*/2,
          /*num_heads=*/2,
          /*q_seq_len=*/3,
          kv_seq_len,
          /*head_dim=*/8,
          BiasKind::kPerQuery,
          at::kFloat,
          storage);
    }
  }
}

TEST(VulkanGeneralSDPATest, test_general_sdpa_fully_masked_row_is_zero) {
  for (const auto dtype : {at::kFloat, at::kHalf}) {
    for (const auto storage :
         {vkcompute::utils::kBuffer, vkcompute::utils::kTexture3D}) {
      test_vulkan_general_sdpa(
          /*batch_size=*/1,
          /*num_heads=*/2,
          /*q_seq_len=*/3,
          /*kv_seq_len=*/9,
          /*head_dim=*/8,
          BiasKind::kPerQueryFirstRowMasked,
          dtype,
          storage);
    }
  }
}

// Texture shaders sample the mask as floats, whatever its float dtype.
TEST(VulkanGeneralSDPATest, test_general_sdpa_texture_mask_of_another_dtype) {
  for (const auto& [dtype, mask_dtype] :
       {std::pair{at::kFloat, at::kHalf}, std::pair{at::kHalf, at::kFloat}}) {
    test_vulkan_general_sdpa(
        /*batch_size=*/1,
        /*num_heads=*/2,
        /*q_seq_len=*/3,
        /*kv_seq_len=*/9,
        /*head_dim=*/8,
        BiasKind::kPerQuery,
        dtype,
        vkcompute::utils::kTexture3D,
        /*max_kv_seq_len=*/0,
        mask_dtype);
  }
}

TEST(
    VulkanGeneralSDPATest,
    test_general_sdpa_fp16_non_aligned_l_per_query_bias) {
  test_vulkan_general_sdpa(
      /*batch_size=*/1,
      /*num_heads=*/2,
      /*q_seq_len=*/3,
      /*kv_seq_len=*/9,
      /*head_dim=*/8,
      BiasKind::kPerQuery,
      at::kHalf);
}

TEST(VulkanGeneralSDPATest, test_general_sdpa_resize_to_non_aligned_l) {
  for (const auto storage :
       {vkcompute::utils::kBuffer, vkcompute::utils::kTexture3D}) {
    for (const int kv_seq_len : {1, 9}) {
      test_vulkan_general_sdpa(
          /*batch_size=*/2,
          /*num_heads=*/2,
          /*q_seq_len=*/3,
          kv_seq_len,
          /*head_dim=*/8,
          BiasKind::kPerQuery,
          at::kFloat,
          storage,
          /*max_kv_seq_len=*/12);
    }
  }
}

void expect_general_sdpa_rejected(
    vkcompute::ComputeGraph& graph,
    const std::vector<vkcompute::ValueRef>& args,
    const std::string& message) {
  try {
    VK_GET_OP_FN("et_vk.sdpa.default")(graph, args);
    FAIL() << "expected fused SDPA to reject its arguments";
  } catch (const vkcompute::vkapi::Error& e) {
    EXPECT_NE(std::string(e.what()).find(message), std::string::npos)
        << e.what();
  }
}

TEST(VulkanGeneralSDPATest, test_general_sdpa_rejects_strided_buffer_input) {
  using namespace vkcompute;
  GraphConfig config;
  ComputeGraph graph(config);
  const std::vector<int64_t> sizes = {1, 2, 4, 8};
  const auto add = [&](const std::vector<int64_t>& s) {
    return graph.add_tensor(
        s, vkapi::kFloat, utils::kBuffer, utils::kWidthPacked);
  };
  // Token-major [B, L, H, D] storage viewed as [B, H, L, D].
  const ValueRef k =
      graph.add_tensor_view(add({1, 4, 2, 8}), sizes, {0, 2, 1, 3});
  expect_general_sdpa_rejected(
      graph,
      {add(sizes), k, add(sizes), kDummyValueRef, kDummyValueRef, add(sizes)},
      "contiguous buffer tensors");
}

TEST(VulkanGeneralSDPATest, test_general_sdpa_rejects_mask_of_another_dtype) {
  using namespace vkcompute;
  for (const auto storage : {utils::kBuffer, utils::kTexture3D}) {
    GraphConfig config;
    ComputeGraph graph(config);
    const std::vector<int64_t> sizes = {1, 2, 4, 8};
    // Half may be stored as float on some devices, so use an int mask.
    const auto add = [&](const std::vector<int64_t>& s,
                         vkapi::ScalarType dtype) {
      return graph.add_tensor(s, dtype, storage, utils::kWidthPacked);
    };
    expect_general_sdpa_rejected(
        graph,
        {add(sizes, vkapi::kFloat),
         add(sizes, vkapi::kFloat),
         add(sizes, vkapi::kFloat),
         add({1, 1, 4, 4}, vkapi::kInt),
         kDummyValueRef,
         add(sizes, vkapi::kFloat)},
        storage == utils::kBuffer ? "attn_mask of the query's dtype"
                                  : "Float or Half attn_mask texture");
  }
}

TEST(
    VulkanGeneralSDPATest,
    test_general_sdpa_rejects_mask_or_output_in_another_storage) {
  using namespace vkcompute;
  for (const auto& [mask_storage, out_storage] :
       {std::pair{utils::kTexture3D, utils::kBuffer},
        std::pair{utils::kBuffer, utils::kTexture3D}}) {
    GraphConfig config;
    ComputeGraph graph(config);
    const std::vector<int64_t> sizes = {1, 2, 4, 8};
    const auto add = [&](const std::vector<int64_t>& s,
                         utils::StorageType storage) {
      return graph.add_tensor(s, vkapi::kFloat, storage, utils::kWidthPacked);
    };
    expect_general_sdpa_rejected(
        graph,
        {add(sizes, utils::kBuffer),
         add(sizes, utils::kBuffer),
         add(sizes, utils::kBuffer),
         add({1, 1, 4, 4}, mask_storage),
         kDummyValueRef,
         add(sizes, out_storage)},
        "in the query's storage");
  }
}

TEST(
    VulkanGeneralSDPATest,
    test_general_sdpa_rejects_attention_weights_beyond_buffer_range) {
  using namespace vkcompute;
  GraphConfig config;
  ComputeGraph graph(config);
  // Square fp32 attention weights just past the byte range.
  const int64_t seq_len =
      static_cast<int64_t>(std::sqrt(
          static_cast<double>(graph.max_buffer_numel()) / sizeof(float))) +
      1;
  const std::vector<int64_t> sizes = {1, 1, seq_len, 4};
  const auto add = [&]() {
    return graph.add_tensor(
        sizes, vkapi::kFloat, utils::kBuffer, utils::kWidthPacked);
  };
  expect_general_sdpa_rejected(
      graph,
      {add(), add(), add(), kDummyValueRef, kDummyValueRef, add()},
      "storage buffer range");
}

//
// Existing KV-cache SDPA tests
//

TEST(VulkanSDPATest, test_sdpa_op_small_params) {
  const int base_sequence_len = 3;
  const int num_heads = 8;
  const int head_dim = 4;
  const int num_kv_heads = 4;

  test_vulkan_sdpa(
      0, {3, 1, 1, 5, 1, 1, 2}, head_dim, num_heads, num_kv_heads, 1);
}

TEST(VulkanSDPATest, test_sdpa_op_small_params_dynamic) {
  const int base_sequence_len = 3;
  const int head_dim = 8;
  const int num_heads = 6;
  const int num_kv_heads = 2;

  test_vulkan_sdpa(0, {3, 1, 1, 5, 1, 1}, head_dim, num_heads, num_kv_heads, 1);
}

TEST(VulkanSDPATest, test_sdpa_op_llama3_params_dynamic) {
  const int head_dim = 128;
  const int num_heads = 24;
  const int num_kv_heads = 8;

  test_vulkan_sdpa(
      0, {111, 1, 1, 1, 57, 1, 1}, head_dim, num_heads, num_kv_heads, 1);
}

// GQA group size G = Hq / Hkv = 4 (Llama-style). The other decode tests cover
// G=2 (small_params: 8/4) and G=3 (small_params_dynamic: 6/2, llama3: 24/8);
// this exercises the G=4 path of the AV coop-GQA shader, which reuses each V
// texel across all query heads in a group.
TEST(VulkanSDPATest, test_sdpa_op_gqa_group4) {
  const int head_dim = 64;
  const int num_heads = 8;
  const int num_kv_heads = 2;

  test_vulkan_sdpa(
      0, {5, 1, 1, 1, 1, 3, 1}, head_dim, num_heads, num_kv_heads, 1);
}

//
// KV-cache SDPA with an optional additive attn_mask and an optional scale. As
// in the CPU op, a mask replaces the causal mask and covers every key in the
// cache.
//

enum class LLMSDPAMask {
  // No mask, is_causal = true
  CAUSAL,
  // Each query sees the last sliding_window keys up to its own position
  SLIDING_WINDOW,
  // Random finite values over every key in the cache, so keys after
  // input_pos + S contribute to the output
  RANDOM,
};

struct LLMSDPAStep {
  int input_pos;
  int seq_len;
};

std::vector<LLMSDPAStep> consecutive_steps(const std::vector<int>& seq_lens) {
  std::vector<LLMSDPAStep> steps;
  int input_pos = 0;
  for (const int seq_len : seq_lens) {
    steps.push_back({input_pos, seq_len});
    input_pos += seq_len;
  }
  return steps;
}

void test_vulkan_llm_sdpa(
    const std::vector<LLMSDPAStep>& steps,
    const int head_dim,
    const int num_heads,
    const int num_kv_heads,
    const int max_context_len,
    const LLMSDPAMask mask_kind,
    const int sliding_window,
    const std::optional<double> scale,
    vkcompute::utils::StorageType storage_type,
    at::ScalarType dtype = at::kFloat,
    const bool use_custom_sdpa = false,
    const bool constant_mask = false,
    const std::optional<at::ScalarType> mask_dtype_override = std::nullopt) {
  using namespace vkcompute;

  // The CPU op takes an fp32 mask, also for an fp16 query
  const at::ScalarType mask_dtype = mask_dtype_override.value_or(dtype);
  const bool has_mask = mask_kind != LLMSDPAMask::CAUSAL;
  // A constant mask is a TensorRef that the op prepacks. It cannot be resized,
  // so every step must use the full seq_len.
  const bool has_input_mask = has_mask && !constant_mask;

  int max_seq_len = 0;
  for (const LLMSDPAStep& step : steps) {
    ASSERT_LE(step.input_pos + step.seq_len, max_context_len);
    max_seq_len = std::max(max_seq_len, step.seq_len);
  }
  if (constant_mask) {
    ASSERT_EQ(mask_kind, LLMSDPAMask::RANDOM);
    for (const LLMSDPAStep& step : steps) {
      ASSERT_EQ(step.seq_len, max_seq_len);
    }
  }
  // Kept alive until prepack, which reads the TensorRef's data
  const at::Tensor constant_mask_data = constant_mask
      ? (at::randn({max_seq_len, max_context_len}) * 2)
            .to(mask_dtype)
            .contiguous()
      : at::Tensor();

  // Reference caches are kept in fp32
  at::Tensor k_cache = at::zeros(
      {1, max_context_len, num_kv_heads, head_dim},
      at::device(at::kCPU).dtype(at::kFloat));
  at::Tensor v_cache = at::zeros_like(k_cache);
  at::Tensor k_cache_data = at::zeros_like(k_cache).to(dtype);
  at::Tensor v_cache_data = at::zeros_like(v_cache).to(dtype);

  GraphConfig config;
  ComputeGraph graph(config);

  IOValueRef r_q = graph.add_input_tensor(
      {1, max_seq_len, num_heads, head_dim},
      from_at_scalartype(dtype),
      storage_type);
  IOValueRef r_k = graph.add_input_tensor(
      {1, max_seq_len, num_kv_heads, head_dim},
      from_at_scalartype(dtype),
      storage_type);
  IOValueRef r_v = graph.add_input_tensor(
      {1, max_seq_len, num_kv_heads, head_dim},
      from_at_scalartype(dtype),
      storage_type);
  IOValueRef r_mask = {kDummyValueRef, kDummyValueRef};
  if (constant_mask) {
    r_mask.value = graph.add_tensorref(
        constant_mask_data.sizes().vec(),
        from_at_scalartype(mask_dtype),
        constant_mask_data.const_data_ptr());
  } else if (has_mask) {
    r_mask = graph.add_input_tensor(
        {max_seq_len, max_context_len},
        from_at_scalartype(mask_dtype),
        storage_type);
  }

  const ValueRef r_input_pos_symint = graph.add_symint(0);
  const ValueRef r_out = graph.add_tensor(
      {1, max_seq_len, num_heads, head_dim},
      from_at_scalartype(dtype),
      storage_type);
  const ValueRef r_is_causal = graph.add_scalar<bool>(!has_mask);
  const ValueRef r_scale = scale.has_value()
      ? graph.add_scalar<double>(scale.value())
      : kDummyValueRef;

  if (use_custom_sdpa) {
    // Prepacked from the zero caches, as in a delegated model, so that cache
    // rows a mask attends before they are written match the reference.
    const ValueRef r_k_cache = prepack_standard(
        graph,
        graph.add_tensorref(
            k_cache_data.sizes().vec(),
            from_at_scalartype(dtype),
            k_cache_data.const_data_ptr()),
        storage_type,
        utils::kWidthPacked,
        /*passthrough=*/true);
    const ValueRef r_v_cache = prepack_standard(
        graph,
        graph.add_tensorref(
            v_cache_data.sizes().vec(),
            from_at_scalartype(dtype),
            v_cache_data.const_data_ptr()),
        storage_type,
        utils::kWidthPacked,
        /*passthrough=*/true);
    const ValueRef r_dummy_out =
        graph.add_tensor({1}, from_at_scalartype(dtype), utils::kBuffer);
    VK_GET_OP_FN("update_cache.default")
    (graph, {r_k.value, r_k_cache, r_input_pos_symint, r_dummy_out});
    VK_GET_OP_FN("update_cache.default")
    (graph, {r_v.value, r_v_cache, r_input_pos_symint, r_dummy_out});
    VK_GET_OP_FN("llama.custom_sdpa.default")
    (graph,
     {
         r_q.value,
         r_k_cache,
         r_v_cache,
         r_input_pos_symint,
         r_mask.value,
         kDummyValueRef, // dropout_p
         r_is_causal,
         r_scale,
         r_out,
     });
  } else {
    const ValueRef r_k_cache_data = graph.add_tensorref(
        k_cache_data.sizes().vec(),
        from_at_scalartype(dtype),
        k_cache_data.const_data_ptr());
    const ValueRef r_v_cache_data = graph.add_tensorref(
        v_cache_data.sizes().vec(),
        from_at_scalartype(dtype),
        v_cache_data.const_data_ptr());
    VK_GET_OP_FN("sdpa_with_kv_cache.default")
    (graph,
     {
         r_q.value,
         r_k.value,
         r_v.value,
         r_k_cache_data,
         r_v_cache_data,
         r_input_pos_symint,
         kDummyValueRef, // sequence_len
         r_mask.value,
         kDummyValueRef, // dropout_p
         r_is_causal,
         r_scale,
         r_out,
     });
  }

  ValueRef staging_out = graph.set_output_tensor(r_out);

  graph.prepare();
  graph.prepack();

  torch::manual_seed(0);

  const double scale_val =
      scale.has_value() ? scale.value() : 1.0 / std::sqrt(head_dim);

  for (const LLMSDPAStep& step : steps) {
    const int input_pos = step.input_pos;
    const int seq_len = step.seq_len;

    const at::Tensor q =
        (at::rand({1, seq_len, num_heads, head_dim}) * 2 - 1).to(dtype);
    const at::Tensor k =
        (at::rand({1, seq_len, num_kv_heads, head_dim}) * 2 - 1).to(dtype);
    const at::Tensor v =
        (at::rand({1, seq_len, num_kv_heads, head_dim}) * 2 - 1).to(dtype);

    // Query i is at position input_pos + i
    const at::Tensor q_pos = at::arange(seq_len).unsqueeze(1) + input_pos;
    const at::Tensor k_pos = at::arange(max_context_len).unsqueeze(0);
    at::Tensor visible = k_pos <= q_pos;
    if (mask_kind == LLMSDPAMask::SLIDING_WINDOW) {
      visible = at::logical_and(visible, k_pos > q_pos - sliding_window);
    }
    at::Tensor mask = constant_mask ? constant_mask_data
        : mask_kind == LLMSDPAMask::RANDOM
        ? at::randn({seq_len, max_context_len}) * 2
        : at::zeros({seq_len, max_context_len})
              .masked_fill(at::logical_not(visible), -INFINITY);
    mask = mask.to(mask_dtype);

    // Reference, in fp32 from the dtype-rounded inputs
    k_cache.slice(1, input_pos, input_pos + seq_len).copy_(k.to(at::kFloat));
    v_cache.slice(1, input_pos, input_pos + seq_len).copy_(v.to(at::kFloat));
    const int num_repeats = num_heads / num_kv_heads;
    const at::Tensor q_t = q.to(at::kFloat).transpose(1, 2);
    const at::Tensor k_t =
        at::repeat_interleave(k_cache, num_repeats, 2).transpose(1, 2);
    const at::Tensor v_t =
        at::repeat_interleave(v_cache, num_repeats, 2).transpose(1, 2);
    const at::Tensor attn = at::matmul(q_t, k_t.transpose(-2, -1)) * scale_val +
        mask.to(at::kFloat);
    const at::Tensor reference_out =
        at::matmul(at::softmax(attn, -1), v_t).transpose(1, 2);

    graph.set_symint(r_input_pos_symint, input_pos);
    graph.resize_input(0, q.sizes().vec());
    graph.resize_input(1, k.sizes().vec());
    graph.resize_input(2, v.sizes().vec());
    if (has_input_mask) {
      graph.resize_input(3, mask.sizes().vec());
    }
    graph.propagate_resize();

    graph.maybe_cast_and_copy_into_staging(
        r_q.staging, q.const_data_ptr(), q.numel(), from_at_scalartype(dtype));
    graph.maybe_cast_and_copy_into_staging(
        r_k.staging, k.const_data_ptr(), k.numel(), from_at_scalartype(dtype));
    graph.maybe_cast_and_copy_into_staging(
        r_v.staging, v.const_data_ptr(), v.numel(), from_at_scalartype(dtype));
    if (has_input_mask) {
      graph.maybe_cast_and_copy_into_staging(
          r_mask.staging,
          mask.const_data_ptr(),
          mask.numel(),
          from_at_scalartype(mask_dtype));
    }

    graph.execute();

    at::Tensor vk_out = at::zeros_like(q).contiguous();
    graph.maybe_cast_and_copy_from_staging(
        staging_out,
        vk_out.mutable_data_ptr(),
        vk_out.numel(),
        from_at_scalartype(dtype));
    vk_out = vk_out.to(at::kFloat);

    const double atol = dtype == at::kHalf ? 1e-2 : 1e-4;
    const double rtol = dtype == at::kHalf ? 1e-2 : 1e-5;
    const bool output_correct = at::allclose(reference_out, vk_out, rtol, atol);
    if (!output_correct) {
      std::cout << "LLM SDPA failed at input_pos " << input_pos
                << " with seq_len " << seq_len << " (" << storage_type
                << " storage, dtype " << dtype << "), max diff "
                << at::max(at::abs(reference_out - vk_out)).item() << std::endl;
    }
    ASSERT_TRUE(output_correct);
  }
}

constexpr std::array<vkcompute::utils::StorageType, 2> kLLMSDPAStorageTypes = {
    vkcompute::utils::kTexture3D,
    vkcompute::utils::kBuffer};

TEST(VulkanSDPATest, test_sdpa_op_sliding_window_mask) {
  for (const auto storage_type : kLLMSDPAStorageTypes) {
    test_vulkan_llm_sdpa(
        consecutive_steps({7, 1, 1, 1, 5, 1, 1}),
        64,
        8,
        2,
        32,
        LLMSDPAMask::SLIDING_WINDOW,
        4,
        1.0,
        storage_type);
  }
}

// A cache length that is not a multiple of 4 leaves the buffer-backed mask's
// rows unaligned to texels.
TEST(VulkanSDPATest, test_sdpa_op_sliding_window_mask_unaligned_context) {
  for (const auto storage_type : kLLMSDPAStorageTypes) {
    test_vulkan_llm_sdpa(
        consecutive_steps({6, 1, 1, 3, 1}),
        32,
        6,
        2,
        30,
        LLMSDPAMask::SLIDING_WINDOW,
        5,
        0.25,
        storage_type);
  }
}

TEST(VulkanSDPATest, test_sdpa_op_sliding_window_mask_fp16) {
  for (const auto storage_type : kLLMSDPAStorageTypes) {
    test_vulkan_llm_sdpa(
        consecutive_steps({7, 1, 1, 1, 5, 1, 1}),
        64,
        8,
        2,
        32,
        LLMSDPAMask::SLIDING_WINDOW,
        4,
        1.0,
        storage_type,
        at::kHalf);
  }
}

// Without a scale argument the mask path uses 1/sqrt(head_dim). MHA (no GQA)
// takes a different decode AV shader than the GQA cases above.
TEST(VulkanSDPATest, test_sdpa_op_sliding_window_mask_mha_default_scale) {
  for (const auto storage_type : kLLMSDPAStorageTypes) {
    test_vulkan_llm_sdpa(
        consecutive_steps({5, 1, 1, 2, 1}),
        32,
        4,
        4,
        24,
        LLMSDPAMask::SLIDING_WINDOW,
        6,
        std::nullopt,
        storage_type);
  }
}

// After a first step fills the whole cache, the later steps rewind input_pos so
// that keys after input_pos + S hold real values, and the random mask gives
// them a finite weight. The output only matches the reference if every key in
// the cache is attended, i.e. if the shaders are given C - S as input_pos.
TEST(VulkanSDPATest, test_sdpa_op_random_mask_attends_full_cache) {
  const std::vector<LLMSDPAStep> steps = {
      {0, 30}, {5, 1}, {12, 3}, {20, 1}, {3, 6}, {29, 1}};
  for (const auto storage_type : kLLMSDPAStorageTypes) {
    for (const auto dtype : {at::kFloat, at::kHalf}) {
      // GQA
      test_vulkan_llm_sdpa(
          steps,
          32,
          6,
          2,
          30,
          LLMSDPAMask::RANDOM,
          0,
          0.25,
          storage_type,
          dtype);
      // MHA
      test_vulkan_llm_sdpa(
          steps,
          32,
          4,
          4,
          30,
          LLMSDPAMask::RANDOM,
          0,
          0.25,
          storage_type,
          dtype);
    }
  }
}

// The same through the unfused update_cache + llama.custom_sdpa entry point.
TEST(VulkanSDPATest, test_sdpa_op_custom_sdpa_random_mask) {
  const std::vector<LLMSDPAStep> steps = {{0, 30}, {5, 1}, {12, 3}, {29, 1}};
  for (const auto storage_type : kLLMSDPAStorageTypes) {
    test_vulkan_llm_sdpa(
        steps,
        32,
        6,
        2,
        30,
        LLMSDPAMask::RANDOM,
        0,
        0.25,
        storage_type,
        at::kFloat,
        /*use_custom_sdpa=*/true);
  }
}

// A constant mask arrives as a TensorRef that the op prepacks with q's storage
// type. In fp16 on a device without full fp16 buffer support, q falls back to
// fp32 and so does the prepacked mask.
TEST(VulkanSDPATest, test_sdpa_op_constant_mask) {
  const std::vector<LLMSDPAStep> steps = {{0, 4}, {2, 4}, {4, 4}};
  for (const auto storage_type : kLLMSDPAStorageTypes) {
    for (const auto dtype : {at::kFloat, at::kHalf}) {
      for (const bool use_custom_sdpa : {false, true}) {
        test_vulkan_llm_sdpa(
            steps,
            8,
            2,
            1,
            8,
            LLMSDPAMask::RANDOM,
            0,
            std::nullopt,
            storage_type,
            dtype,
            use_custom_sdpa,
            /*constant_mask=*/true);
      }
    }
  }
}

// The CPU op takes an fp32 mask, so an fp16 model has an fp32 mask. Texture
// shaders sample the mask as floats whatever q's dtype is.
TEST(VulkanSDPATest, test_sdpa_op_fp32_mask_fp16_query) {
  for (const bool use_custom_sdpa : {false, true}) {
    test_vulkan_llm_sdpa(
        consecutive_steps({7, 1, 1, 1, 5, 1, 1}),
        64,
        8,
        2,
        32,
        LLMSDPAMask::SLIDING_WINDOW,
        4,
        1.0,
        vkcompute::utils::kTexture3D,
        at::kHalf,
        use_custom_sdpa,
        /*constant_mask=*/false,
        at::kFloat);
    test_vulkan_llm_sdpa(
        {{0, 4}, {2, 4}, {4, 4}},
        8,
        2,
        1,
        8,
        LLMSDPAMask::RANDOM,
        0,
        std::nullopt,
        vkcompute::utils::kTexture3D,
        at::kHalf,
        use_custom_sdpa,
        /*constant_mask=*/true,
        at::kFloat);
  }
}

// An explicit scale on the causal (unmasked) path.
TEST(VulkanSDPATest, test_sdpa_op_causal_explicit_scale) {
  for (const auto storage_type : kLLMSDPAStorageTypes) {
    test_vulkan_llm_sdpa(
        consecutive_steps({7, 1, 1, 3, 1}),
        64,
        8,
        2,
        32,
        LLMSDPAMask::CAUSAL,
        0,
        0.3,
        storage_type);
  }
}

TEST(VulkanSDPATest, test_sdpa_op_unaligned_head_dim) {
  const int head_dim = 6;
  const int num_heads = 4;
  const int num_kv_heads = 2;

  test_vulkan_sdpa(0, {3, 1, 1, 2}, head_dim, num_heads, num_kv_heads, 1);
}

// Decode within 256 tokens of context is served by the fused QK+softmax node,
// and beyond it by the separate attn-weights and softmax pair. A 250-token
// prefill is followed by decode steps that cross that cutoff, so one graph
// switches paths on resize. The steps start at position 0 because the
// update_cache path leaves earlier cache rows unwritten.
const std::vector<int> kDecodeAcrossFusedCutoff =
    {250, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};

TEST(VulkanSDPATest, test_sdpa_op_decode_crosses_fused_cutoff) {
  test_vulkan_sdpa(0, kDecodeAcrossFusedCutoff, 64, 8, 2, 1);
}

TEST(VulkanSDPATest, test_sdpa_op_decode_crosses_fused_cutoff_fp16) {
  test_vulkan_sdpa(0, kDecodeAcrossFusedCutoff, 64, 8, 2, 1, at::kHalf);
}

TEST(VulkanSDPATest, test_sdpa_op_decode_crosses_fused_cutoff_unaligned_dim) {
  test_vulkan_sdpa(0, kDecodeAcrossFusedCutoff, 6, 4, 2, 1);
}

// Above a head_dim of 64 the fused node is not built, so the separate pair
// serves every decode step, including a short context.
const std::vector<int> kShortDecode = {10, 1, 1, 1, 1};

TEST(VulkanSDPATest, test_sdpa_op_short_decode_head_dim_128) {
  test_vulkan_sdpa(0, kShortDecode, 128, 8, 2, 1);
}

TEST(VulkanSDPATest, test_sdpa_op_short_decode_head_dim_128_fp16) {
  test_vulkan_sdpa(0, kShortDecode, 128, 8, 2, 1, at::kHalf);
}

TEST(VulkanSDPATest, test_sdpa_op_short_decode_head_dim_256) {
  test_vulkan_sdpa(0, kShortDecode, 256, 8, 1, 1);
}

TEST(VulkanSDPATest, test_sdpa_op_short_decode_head_dim_256_fp16) {
  test_vulkan_sdpa(0, kShortDecode, 256, 8, 1, 1, at::kHalf);
}

// q, k and v arrive with NaN in their head_dim padding, as when the ops that
// produce them leave padding unwritten. Only the logical head_dim may be read.
void test_vulkan_sdpa_ignores_head_dim_padding(const int seq_len) {
  using namespace vkcompute;
  const int64_t head_dim = 6;
  const int64_t num_heads = 2;
  const int64_t num_kv_heads = 1;
  const int64_t max_seq_len = 8;
  const std::vector<int64_t> q_sizes = {1, seq_len, num_heads, head_dim};
  const std::vector<int64_t> kv_sizes = {1, seq_len, num_kv_heads, head_dim};
  const std::vector<int64_t> cache_sizes = {
      1, max_seq_len, num_kv_heads, head_dim};

  ComputeGraph graph(GraphConfig{});
  // Each input is a view of a buffer that holds its row padding explicitly.
  const auto add_padded_input = [&](const std::vector<int64_t>& sizes) {
    std::vector<int64_t> padded_sizes = sizes;
    padded_sizes.back() = utils::align_up_4(head_dim);
    const IOValueRef padded =
        graph.add_input_tensor(padded_sizes, vkapi::kFloat, utils::kBuffer);
    return std::make_pair(
        padded, graph.add_tensor_view(padded.value, sizes, {0, 1, 2, 3}));
  };
  const auto [q_padded, r_q] = add_padded_input(q_sizes);
  const auto [k_padded, r_k] = add_padded_input(kv_sizes);
  const auto [v_padded, r_v] = add_padded_input(kv_sizes);
  const ValueRef r_k_cache =
      graph.add_tensor(cache_sizes, vkapi::kFloat, utils::kBuffer);
  const ValueRef r_v_cache =
      graph.add_tensor(cache_sizes, vkapi::kFloat, utils::kBuffer);
  const ValueRef r_input_pos = graph.add_symint(0);
  const ValueRef r_out =
      graph.add_tensor(q_sizes, vkapi::kFloat, utils::kBuffer);
  const ValueRef r_dummy_out =
      graph.add_tensor({1}, vkapi::kFloat, utils::kBuffer);

  VK_GET_OP_FN("update_cache.default")
  (graph, {r_k, r_k_cache, r_input_pos, r_dummy_out});
  VK_GET_OP_FN("update_cache.default")
  (graph, {r_v, r_v_cache, r_input_pos, r_dummy_out});
  VK_GET_OP_FN("llama.custom_sdpa.default")
  (graph,
   {
       r_q,
       r_k_cache,
       r_v_cache,
       r_input_pos,
       kDummyValueRef, // attn_mask
       kDummyValueRef, // dropout_p
       kDummyValueRef, // is_causal
       kDummyValueRef, // scale
       r_out,
   });
  const ValueRef staging_out = graph.set_output_tensor(r_out);
  graph.prepare();
  graph.prepack();

  const auto options = at::device(at::kCPU).dtype(at::kFloat);
  const at::Tensor q = at::rand(q_sizes, options);
  const at::Tensor k = at::rand(kv_sizes, options);
  const at::Tensor v = at::rand(kv_sizes, options);
  const auto copy_with_nan_padding = [&](const IOValueRef& padded,
                                         const at::Tensor& x) {
    const at::Tensor data = at::constant_pad_nd(
        x, {0, utils::align_up_4(head_dim) - head_dim}, NAN);
    graph.maybe_cast_and_copy_into_staging(
        padded.staging, data.const_data_ptr(), data.numel(), vkapi::kFloat);
  };
  copy_with_nan_padding(q_padded, q);
  copy_with_nan_padding(k_padded, k);
  copy_with_nan_padding(v_padded, v);
  graph.execute();

  at::Tensor vk_out = at::empty(q_sizes, options);
  graph.maybe_cast_and_copy_from_staging(
      staging_out, vk_out.mutable_data_ptr(), vk_out.numel(), vkapi::kFloat);

  at::Tensor k_cache = at::zeros(cache_sizes, options);
  at::Tensor v_cache = at::zeros(cache_sizes, options);
  const at::Tensor reference_out = sdpa_reference_impl(
      q, k, v, k_cache, v_cache, 0, seq_len, {}, 0.0, true, {});
  EXPECT_TRUE(at::allclose(reference_out, vk_out));
}

TEST(VulkanSDPATest, test_sdpa_op_ignores_head_dim_padding) {
  // A single token uses the cooperative attention kernel; more use the tiled
  // one.
  for (const int seq_len : {1, 3}) {
    SCOPED_TRACE(::testing::Message() << "seq_len=" << seq_len);
    test_vulkan_sdpa_ignores_head_dim_padding(seq_len);
  }
}

// Fused SDPA counterpart of test_vulkan_sdpa_ignores_head_dim_padding.
TEST(VulkanSDPATest, test_general_sdpa_ignores_head_dim_padding) {
  using namespace vkcompute;
  const int64_t head_dim = 6;
  const int64_t padded_head_dim = utils::align_up_4(head_dim);
  const std::vector<int64_t> q_sizes = {1, 2, 3, head_dim};
  const std::vector<int64_t> kv_sizes = {1, 2, 5, head_dim};

  ComputeGraph graph(GraphConfig{});
  // Each input is a view of a buffer that holds its row padding explicitly.
  const auto add_padded_input = [&](const std::vector<int64_t>& sizes) {
    std::vector<int64_t> padded_sizes = sizes;
    padded_sizes.back() = padded_head_dim;
    const IOValueRef padded =
        graph.add_input_tensor(padded_sizes, vkapi::kFloat, utils::kBuffer);
    return std::make_pair(
        padded, graph.add_tensor_view(padded.value, sizes, {0, 1, 2, 3}));
  };
  const auto [q_padded, r_q] = add_padded_input(q_sizes);
  const auto [k_padded, r_k] = add_padded_input(kv_sizes);
  const auto [v_padded, r_v] = add_padded_input(kv_sizes);
  const ValueRef r_out =
      graph.add_tensor(q_sizes, vkapi::kFloat, utils::kBuffer);

  VK_GET_OP_FN("et_vk.sdpa.default")
  (graph,
   {
       r_q,
       r_k,
       r_v,
       kDummyValueRef, // attn_mask
       kDummyValueRef, // scale
       r_out,
   });
  const ValueRef staging_out = graph.set_output_tensor(r_out);
  graph.prepare();
  graph.prepack();

  const auto options = at::device(at::kCPU).dtype(at::kFloat);
  const at::Tensor q = at::rand(q_sizes, options);
  const at::Tensor k = at::rand(kv_sizes, options);
  const at::Tensor v = at::rand(kv_sizes, options);
  const auto copy_with_nan_padding = [&](const IOValueRef& padded,
                                         const at::Tensor& x) {
    const at::Tensor data =
        at::constant_pad_nd(x, {0, padded_head_dim - head_dim}, NAN);
    graph.maybe_cast_and_copy_into_staging(
        padded.staging, data.const_data_ptr(), data.numel(), vkapi::kFloat);
  };
  copy_with_nan_padding(q_padded, q);
  copy_with_nan_padding(k_padded, k);
  copy_with_nan_padding(v_padded, v);
  graph.execute();

  at::Tensor vk_out = at::empty(q_sizes, options);
  graph.maybe_cast_and_copy_from_staging(
      staging_out, vk_out.mutable_data_ptr(), vk_out.numel(), vkapi::kFloat);
  EXPECT_TRUE(at::allclose(at::scaled_dot_product_attention(q, k, v), vk_out));
}
