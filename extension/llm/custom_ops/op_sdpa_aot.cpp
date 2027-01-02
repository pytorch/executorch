/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/aten_util/make_aten_functor_from_et_functor.h>
#include <executorch/extension/kernel_util/make_boxed_from_unboxed_functor.h>
#include <executorch/extension/llm/custom_ops/op_sdpa.h>
#include <executorch/extension/llm/custom_ops/op_update_cache.h>

#include <torch/library.h>

namespace torch {
namespace executor {

namespace native {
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
    Tensor& output);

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
    const std::optional<at::Tensor> attn_mask,
    const double dropout_p,
    const bool is_causal,
    // @lint-ignore CLANGTIDY facebook-hte-ParameterMightThrowOnCopy
    const std::optional<double> scale);

Tensor& custom_sdpa_out_no_context(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const int64_t start_pos,
    // @lint-ignore CLANGTIDY facebook-hte-ConstantArgumentPassByValue
    // @lint-ignore CLANGTIDY facebook-hte-ParameterMightThrowOnCopy
    const optional<Tensor> attn_mask,
    const double dropout_p,
    const bool is_causal,
    // @lint-ignore CLANGTIDY facebook-hte-ParameterMightThrowOnCopy
    const optional<double> scale,
    Tensor& output);

at::Tensor custom_sdpa_aten(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const int64_t start_pos,
    // @lint-ignore CLANGTIDY facebook-hte-ConstantArgumentPassByValue
    // @lint-ignore CLANGTIDY facebook-hte-ParameterMightThrowOnCopy
    const std::optional<at::Tensor> attn_mask,
    const double dropout_p,
    const bool is_causal,
    // @lint-ignore CLANGTIDY facebook-hte-ParameterMightThrowOnCopy
    const std::optional<double> scale);

Tensor& custom_quantized_sdpa_out_no_context(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const int64_t start_pos,
    // @lint-ignore CLANGTIDY facebook-hte-ConstantArgumentPassByValue
    // @lint-ignore CLANGTIDY facebook-hte-ParameterMightThrowOnCopy
    const optional<Tensor> attn_mask,
    const double dropout_p,
    const bool is_causal,
    // @lint-ignore CLANGTIDY facebook-hte-ParameterMightThrowOnCopy
    const optional<double> scale,
    const optional<Tensor> q_zero_points,
    const optional<Tensor> q_scales,
    const optional<Tensor> k_zero_points,
    const optional<Tensor> k_scales,
    const optional<Tensor> v_zero_points,
    const optional<Tensor> v_scales,
    const bool is_seq_at_dim_2,
    Tensor& output);

at::Tensor custom_quantized_sdpa_aten(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const int64_t start_pos,
    // @lint-ignore CLANGTIDY facebook-hte-ConstantArgumentPassByValue
    // @lint-ignore CLANGTIDY facebook-hte-ParameterMightThrowOnCopy
    const std::optional<at::Tensor> attn_mask,
    const double dropout_p,
    const bool is_causal,
    // @lint-ignore CLANGTIDY facebook-hte-ParameterMightThrowOnCopy
    const std::optional<double> scale,
    const std::optional<at::Tensor>& q_zero_points,
    const std::optional<at::Tensor>& q_scales,
    const std::optional<at::Tensor>& k_zero_points,
    const std::optional<at::Tensor>& k_scales,
    const std::optional<at::Tensor>& v_zero_points,
    const std::optional<at::Tensor>& v_scales,
    const bool is_seq_at_dim_2);

Tensor& update_cache_out_no_context(
    const Tensor& value,
    Tensor& cache,
    const int64_t start_pos,
    Tensor& output);

at::Tensor update_cache_aten(
    const at::Tensor& value,
    at::Tensor& cache,
    const int64_t start_pos);

// New functions for update_cache_with_indices
Tensor& update_cache_with_indices_out_no_context(
    const Tensor& value,
    Tensor& cache,
    const int64_t start_pos,
    const Tensor& indices,
    Tensor& output);

at::Tensor update_cache_with_indices_aten(
    const at::Tensor& value,
    at::Tensor& cache,
    const int64_t start_pos,
    const at::Tensor& indices);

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
  Tensor& result = torch::executor::native::sdpa_with_kv_cache_out(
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
  TORCH_CHECK(
      context.failure_state() == executorch::runtime::Error::Ok,
      "sdpa_with_kv_cache failed with ",
      executorch::runtime::to_string(context.failure_state()));
  return result;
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
    const std::optional<at::Tensor> attn_mask,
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

Tensor& custom_sdpa_out_no_context(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const int64_t start_pos,
    // @lint-ignore CLANGTIDY facebook-hte-ConstantArgumentPassByValue
    // @lint-ignore CLANGTIDY facebook-hte-ParameterMightThrowOnCopy
    const optional<Tensor> attn_mask,
    const double dropout_p,
    const bool is_causal,
    // @lint-ignore CLANGTIDY facebook-hte-ParameterMightThrowOnCopy
    const optional<double> scale,
    Tensor& output) {
  executorch::aten::RuntimeContext context{};
  Tensor& result = torch::executor::native::custom_sdpa_out(
      context,
      q,
      k,
      v,
      start_pos,
      attn_mask,
      dropout_p,
      is_causal,
      scale,
      output);
  TORCH_CHECK(
      context.failure_state() == executorch::runtime::Error::Ok,
      "custom_sdpa failed with ",
      executorch::runtime::to_string(context.failure_state()));
  return result;
}

at::Tensor custom_sdpa_aten(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const int64_t start_pos,
    // @lint-ignore CLANGTIDY facebook-hte-ConstantArgumentPassByValue
    // @lint-ignore CLANGTIDY facebook-hte-ParameterMightThrowOnCopy
    const std::optional<at::Tensor> attn_mask,
    const double dropout_p,
    const bool is_causal,
    // @lint-ignore CLANGTIDY facebook-hte-ParameterMightThrowOnCopy
    const std::optional<double> scale) {
  auto output = at::empty(q.sizes(), q.options());
  WRAP_TO_ATEN(custom_sdpa_out_no_context, 8)
  (q, k, v, start_pos, attn_mask, dropout_p, is_causal, scale, output);
  return output;
}

Tensor& custom_quantized_sdpa_out_no_context(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const int64_t start_pos,
    // @lint-ignore CLANGTIDY facebook-hte-ConstantArgumentPassByValue
    // @lint-ignore CLANGTIDY facebook-hte-ParameterMightThrowOnCopy
    const optional<Tensor> attn_mask,
    const double dropout_p,
    const bool is_causal,
    // @lint-ignore CLANGTIDY facebook-hte-ParameterMightThrowOnCopy
    const optional<double> scale,
    const optional<Tensor> q_zero_points,
    const optional<Tensor> q_scales,
    const optional<Tensor> k_zero_points,
    const optional<Tensor> k_scales,
    const optional<Tensor> v_zero_points,
    const optional<Tensor> v_scales,
    const bool is_seq_at_dim_2,
    Tensor& output) {
  executorch::aten::RuntimeContext context{};
  Tensor& result = torch::executor::native::custom_quantized_sdpa_out(
      context,
      q,
      k,
      v,
      start_pos,
      attn_mask,
      dropout_p,
      is_causal,
      scale,
      q_zero_points,
      q_scales,
      k_zero_points,
      k_scales,
      v_zero_points,
      v_scales,
      is_seq_at_dim_2,
      output);
  TORCH_CHECK(
      context.failure_state() == executorch::runtime::Error::Ok,
      "custom_quantized_sdpa failed with ",
      executorch::runtime::to_string(context.failure_state()));
  return result;
}

at::Tensor custom_quantized_sdpa_aten(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const int64_t start_pos,
    // @lint-ignore CLANGTIDY facebook-hte-ConstantArgumentPassByValue
    // @lint-ignore CLANGTIDY facebook-hte-ParameterMightThrowOnCopy
    const std::optional<at::Tensor> attn_mask,
    const double dropout_p,
    const bool is_causal,
    // @lint-ignore CLANGTIDY facebook-hte-ParameterMightThrowOnCopy
    const std::optional<double> scale,
    const std::optional<at::Tensor>& q_zero_points,
    const std::optional<at::Tensor>& q_scales,
    const std::optional<at::Tensor>& k_zero_points,
    const std::optional<at::Tensor>& k_scales,
    const std::optional<at::Tensor>& v_zero_points,
    const std::optional<at::Tensor>& v_scales,
    const bool is_seq_at_dim_2) {
  auto output = at::empty(q.sizes());
  WRAP_TO_ATEN(custom_quantized_sdpa_out_no_context, 15)
  (q,
   k,
   v,
   start_pos,
   attn_mask,
   dropout_p,
   is_causal,
   scale,
   q_zero_points,
   q_scales,
   k_zero_points,
   k_scales,
   v_zero_points,
   v_scales,
   is_seq_at_dim_2,
   output);
  return output;
}

Tensor& update_cache_out_no_context(
    const Tensor& value,
    Tensor& cache,
    const int64_t start_pos,
    Tensor& output) {
  executorch::aten::RuntimeContext context{};
  return torch::executor::native::update_cache_out(
      context, value, cache, start_pos, output);
}

at::Tensor update_cache_aten(
    const at::Tensor& value,
    at::Tensor& cache,
    const int64_t start_pos) {
  auto output = at::empty({1});
  WRAP_TO_ATEN(update_cache_out_no_context, 3)
  (value, cache, start_pos, output);
  return output;
}

// Implementations for update_cache_with_indices
Tensor& update_cache_with_indices_out_no_context(
    const Tensor& value,
    Tensor& cache,
    const int64_t start_pos,
    const Tensor& indices,
    Tensor& output) {
  executorch::aten::RuntimeContext context{};
  return torch::executor::native::update_cache_with_indices_out(
      context, value, cache, start_pos, indices, output);
}

at::Tensor update_cache_with_indices_aten(
    const at::Tensor& value,
    at::Tensor& cache,
    const int64_t start_pos,
    const at::Tensor& indices) {
  auto output = at::empty({1});
  WRAP_TO_ATEN(update_cache_with_indices_out_no_context, 4)
  (value, cache, start_pos, indices, output);
  return output;
}

std::tuple<Tensor&, Tensor&> gated_delta_rule_out_no_context(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const Tensor& decay,
    const Tensor& beta,
    const Tensor& initial_state,
    Tensor& out,
    Tensor& final_state_out);

std::tuple<at::Tensor, at::Tensor> gated_delta_rule_aten(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& decay,
    const at::Tensor& beta,
    const at::Tensor& initial_state);

std::tuple<at::Tensor&, at::Tensor&> gated_delta_rule_out_aten(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& decay,
    const at::Tensor& beta,
    const at::Tensor& initial_state,
    at::Tensor& out,
    at::Tensor& final_state_out);

std::tuple<Tensor&, Tensor&> gated_delta_rule_out_no_context(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const Tensor& decay,
    const Tensor& beta,
    const Tensor& initial_state,
    Tensor& out,
    Tensor& final_state_out) {
  executorch::aten::RuntimeContext context{};
  auto result = torch::executor::native::gated_delta_rule_out(
      context,
      query,
      key,
      value,
      decay,
      beta,
      initial_state,
      out,
      final_state_out);
  TORCH_CHECK(
      context.failure_state() == executorch::runtime::Error::Ok,
      "gated_delta_rule failed");
  return result;
}

std::tuple<at::Tensor, at::Tensor> gated_delta_rule_aten(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& decay,
    const at::Tensor& beta,
    const at::Tensor& initial_state) {
  auto output = at::empty(
      {query.size(0), query.size(1), query.size(2), value.size(3)},
      query.options());
  auto final_state = at::empty_like(initial_state);
  gated_delta_rule_out_aten(
      query, key, value, decay, beta, initial_state, output, final_state);
  return {output, final_state};
}

std::tuple<at::Tensor&, at::Tensor&> gated_delta_rule_out_aten(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& decay,
    const at::Tensor& beta,
    const at::Tensor& initial_state,
    at::Tensor& out,
    at::Tensor& final_state_out) {
  TORCH_CHECK(
      !initial_state.is_alias_of(final_state_out),
      "gated_delta_rule final_state_out must not alias initial_state.");
  return WRAP_TO_ATEN(gated_delta_rule_out_no_context, 6)(
      query, key, value, decay, beta, initial_state, out, final_state_out);
}

} // namespace native
} // namespace executor
} // namespace torch

TORCH_LIBRARY_FRAGMENT(llama, m) {
  m.def(
      "sdpa_with_kv_cache(Tensor query, Tensor key, Tensor value, Tensor(a!) key_cache, "
      "Tensor(b!) value_cache, SymInt start_pos, SymInt seq_len, Tensor? attn_mask=None, "
      "float drpout_p=0.0, bool is_causal=False, float? scale=None) -> Tensor");
  m.def(
      "sdpa_with_kv_cache.out(Tensor query, Tensor key, Tensor value, Tensor(a!) key_cache, "
      "Tensor(b!) value_cache, SymInt start_pos, SymInt seq_len, Tensor? attn_mask=None, "
      "float drpout_p=0.0, bool is_causal=False, float? scale=None, *, Tensor(c!) out) -> Tensor(c!)");
  m.def(
      "custom_sdpa(Tensor query, Tensor key, Tensor value, SymInt start_pos, "
      "Tensor? attn_mask=None, float drpout_p=0.0, bool is_causal=False, "
      "float? scale=None) -> Tensor");
  m.def(
      "custom_sdpa.out(Tensor query, Tensor key, Tensor value, SymInt start_pos, "
      "Tensor? attn_mask=None, float drpout_p=0.0, bool is_causal=False, "
      "float? scale=None, *, Tensor(a!) out) -> Tensor(a!)");
  m.def(
      "update_cache(Tensor value, Tensor(a!) cache, "
      "SymInt start_pos) -> Tensor");
  m.def(
      "update_cache.out(Tensor value, Tensor(a!) cache, "
      "SymInt start_pos, *, Tensor(b!) out) -> Tensor(b!)");
  m.def(
      "update_cache_with_indices(Tensor value, Tensor(a!) cache, "
      "SymInt start_pos, Tensor indices) -> Tensor");
  m.def(
      "update_cache_with_indices.out(Tensor value, Tensor(a!) cache, "
      "SymInt start_pos, Tensor indices, *, Tensor(b!) out) -> Tensor(b!)");
  m.def(
      "custom_quantized_sdpa(Tensor query, Tensor key, Tensor value, SymInt start_pos, "
      "Tensor? attn_mask=None, float drpout_p=0.0, bool is_causal=False, "
      "float? scale=None, Tensor? q_zero_points=None, Tensor? q_scales=None, "
      "Tensor? k_zero_points=None, Tensor? k_scales=None, Tensor? v_zero_points=None, "
      "Tensor? v_scales=None, bool is_seq_at_dim_2=False) -> Tensor");
  m.def(
      "custom_quantized_sdpa.out(Tensor query, Tensor key, Tensor value, SymInt start_pos, "
      "Tensor? attn_mask=None, float drpout_p=0.0, bool is_causal=False, "
      "float? scale=None, Tensor? q_zero_points=None, Tensor? q_scales=None, "
      "Tensor? k_zero_points=None, Tensor? k_scales=None, Tensor? v_zero_points=None, "
      "Tensor? v_scales=None, bool is_seq_at_dim_2=False, *, Tensor(a!) out) -> Tensor(a!)");
  m.def(
      "gated_delta_rule(Tensor query, Tensor key, Tensor value, Tensor decay, "
      "Tensor beta, Tensor initial_state) -> (Tensor, Tensor)");
  m.def(
      "gated_delta_rule.out(Tensor query, Tensor key, Tensor value, Tensor decay, "
      "Tensor beta, Tensor initial_state, *, Tensor(a!) out, Tensor(b!) final_state_out) "
      "-> (Tensor(a!), Tensor(b!))");
  // Deprecated alias of gated_delta_rule, kept so graphs and .pte files built
  // against the pre-scalar-decay name keep working. Remove once re-exported.
  m.def(
      "channelwise_gated_delta_rule(Tensor query, Tensor key, Tensor value, Tensor decay, "
      "Tensor beta, Tensor initial_state) -> (Tensor, Tensor)");
  m.def(
      "channelwise_gated_delta_rule.out(Tensor query, Tensor key, Tensor value, Tensor decay, "
      "Tensor beta, Tensor initial_state, *, Tensor(a!) out, Tensor(b!) final_state_out) "
      "-> (Tensor(a!), Tensor(b!))");
}

// TODO: Rename this file to op_custom_ops_aot.cpp
TORCH_LIBRARY_IMPL(llama, CompositeExplicitAutograd, m) {
  m.impl(
      "sdpa_with_kv_cache", torch::executor::native::sdpa_with_kv_cache_aten);
  m.impl(
      "sdpa_with_kv_cache.out",
      WRAP_TO_ATEN(
          torch::executor::native::sdpa_with_kv_cache_out_no_context, 11));
  m.impl("custom_sdpa", torch::executor::native::custom_sdpa_aten);
  m.impl(
      "custom_sdpa.out",
      WRAP_TO_ATEN(torch::executor::native::custom_sdpa_out_no_context, 8));
  m.impl("update_cache", torch::executor::native::update_cache_aten);
  m.impl(
      "update_cache.out",
      WRAP_TO_ATEN(torch::executor::native::update_cache_out_no_context, 3));
  m.impl(
      "update_cache_with_indices",
      torch::executor::native::update_cache_with_indices_aten);
  m.impl(
      "update_cache_with_indices.out",
      WRAP_TO_ATEN(
          torch::executor::native::update_cache_with_indices_out_no_context,
          4));
  m.impl(
      "custom_quantized_sdpa",
      torch::executor::native::custom_quantized_sdpa_aten);
  m.impl(
      "custom_quantized_sdpa.out",
      WRAP_TO_ATEN(
          torch::executor::native::custom_quantized_sdpa_out_no_context, 15));
  m.impl("gated_delta_rule", torch::executor::native::gated_delta_rule_aten);
  m.impl(
      "gated_delta_rule.out",
      torch::executor::native::gated_delta_rule_out_aten);
  m.impl(
      "channelwise_gated_delta_rule",
      torch::executor::native::gated_delta_rule_aten);
  m.impl(
      "channelwise_gated_delta_rule.out",
      torch::executor::native::gated_delta_rule_out_aten);
}
