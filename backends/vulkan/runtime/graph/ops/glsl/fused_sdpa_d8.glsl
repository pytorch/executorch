/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#version 450 core

#define PRECISION ${PRECISION}

${layout_declare_tensor(B, "w", "t_out", "half", "texture3d", is_scalar_array=False)}
${layout_declare_tensor(B, "r", "t_q", "half", "texture3d", is_scalar_array=False)}
${layout_declare_tensor(B, "r", "t_k", "half", "texture3d", is_scalar_array=False)}
${layout_declare_tensor(B, "r", "t_v", "half", "texture3d", is_scalar_array=False)}
${layout_declare_ubo(B, "ivec4", "q_sizes")}
${layout_declare_ubo(B, "ivec4", "k_sizes")}
${layout_declare_spec_const(C, "float", "inv_scale", "1.0")}

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

shared vec4 keys[512];
shared vec4 values[512];

void main() {
  const int head = int(gl_GlobalInvocationID.z);
  const int query = int(gl_GlobalInvocationID.x);
  const int lane = int(gl_LocalInvocationID.x);
  const int length = k_sizes.y;
  for (int i = lane; i < length * 2; i += 64) {
    const ivec3 pos = ivec3(i % 2, i / 2, head);
    keys[i] = texelFetch(t_k, pos, 0);
    values[i] = texelFetch(t_v, pos, 0);
  }
  barrier();
  if (query >= q_sizes.y) {
    return;
  }

  const vec4 q0 = texelFetch(t_q, ivec3(0, query, head), 0);
  const vec4 q1 = texelFetch(t_q, ivec3(1, query, head), 0);
  float maximum = -3.402823466e38;
  for (int i = 0; i < length; ++i) {
    const float score = (dot(q0, keys[2 * i]) + dot(q1, keys[2 * i + 1])) * inv_scale;
    maximum = max(maximum, score);
  }

  float denominator = 0.0;
  vec4 out0 = vec4(0.0);
  vec4 out1 = vec4(0.0);
  for (int i = 0; i < length; ++i) {
    const float score = (dot(q0, keys[2 * i]) + dot(q1, keys[2 * i + 1])) * inv_scale;
    const float weight = exp(score - maximum);
    denominator += weight;
    out0 += weight * values[2 * i];
    out1 += weight * values[2 * i + 1];
  }
  imageStore(t_out, ivec3(0, query, head), out0 / denominator);
  imageStore(t_out, ivec3(1, query, head), out1 / denominator);
}
