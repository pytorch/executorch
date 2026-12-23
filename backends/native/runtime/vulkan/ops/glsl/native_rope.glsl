/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#version 450 core

${define_required_extensions("buffer", DTYPE)}
${define_required_extensions("buffer", POS_DTYPE)}
${define_required_extensions("buffer", FREQ_DTYPE)}

#define PRECISION ${PRECISION}
#define T ${buffer_scalar_type(DTYPE)}
${define_active_storage_type("buffer")}

layout(std430) buffer;
#include "indexing.glslh"

${layout_declare_tensor(B, "w", "t_out", DTYPE, "buffer")}
${layout_declare_tensor(B, "r", "t_in", DTYPE, "buffer")}
${layout_declare_tensor(B, "r", "t_pos", POS_DTYPE, "buffer")}
${layout_declare_tensor(B, "r", "t_freq", FREQ_DTYPE, "buffer")}
${layout_declare_ubo(B, "BufferMetadata", "outp")}
${layout_declare_ubo(B, "BufferMetadata", "inp")}
${layout_declare_ubo(B, "BufferMetadata", "posp")}
${layout_declare_ubo(B, "BufferMetadata", "freqp")}
layout(push_constant) uniform restrict Block {
  float attention_scale;
};
layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;
${layout_declare_spec_const(C, "int", "interleaved", 0)}

#include "dispatch.glslh"

// Vulkan bounds sin and cos error only on [-pi, pi]. Subtract the nearest
// multiple of 2 * pi in two parts. The first product, k * 201 / 32, is
// exact while |k| * 201 < 2^24 (phases up to about 5.2e5 radians).
// Larger products can introduce rounding error before the subtraction.
float reduce_phase(const float phase) {
  precise const float k = round(phase * 0.15915494309189535);
  precise const float reduced = phase - k * 6.28125;
  precise const float result = reduced - k * 1.9353071795864769e-3;
  return result;
}

void main() {
  const uint offset = linear_idx_from_gid();
  if (out_of_bounds(offset, outp)) {
    return;
  }
  TensorIndex idx = linear_idx_to_tensor_idx(outp, offset);
  if (out_of_bounds(idx, outp)) {
    t_out[offset] = T(0);
    return;
  }
  const uint d = idx_at(idx, 0);
  const uint nfreq = width(freqp);
  if (d >= 2u * nfreq) {
    t_out[offset] = t_in[tensor_idx_to_linear_idx(inp, idx)];
    return;
  }
  if (interleaved != 0 ? (d & 1u) != 0u : d >= nfreq) {
    return;
  }
  const uint f = interleaved != 0 ? d / 2u : d;
  const uint batch = height(posp) == 1u ? 0u : idx_at(idx, 3);
  const uint pos_idx = batch * stride_at(posp, 1) + idx_at(idx, 1) * stride_at(posp, 0);
  // Match the fused path's FP32 phase. The reference uses host sin/cos
  // tables, so device trig can round differently. Long streams need FP32
  // inv_freq since reduction cannot recover precision lost in stored halves.
  const float phase = reduce_phase(
      float(t_pos[pos_idx]) * float(t_freq[f * stride_at(freqp, 0)]));
  const float a = float(t_in[tensor_idx_to_linear_idx(inp, idx)]);
  idx.data[0].x += interleaved != 0 ? 1u : nfreq;
  const float b = float(t_in[tensor_idx_to_linear_idx(inp, idx)]);
  const float c = cos(phase) * attention_scale;
  const float s = sin(phase) * attention_scale;
  t_out[offset] = T(a * c - b * s);
  t_out[tensor_idx_to_linear_idx(outp, idx)] = T(b * c + a * s);
}
