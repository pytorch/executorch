/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#version 450 core

#define PRECISION ${PRECISION}
#define VEC4_T ${buffer_gvec_type(DTYPE, 4)}
#define T ${buffer_scalar_type(DTYPE)}

#extension GL_EXT_control_flow_attributes : require

${define_required_extensions("buffer", DTYPE)}

layout(std430) buffer;

#include "common.glslh"

${layout_declare_tensor(B, "w", "t_weight_packed", DTYPE, "buffer", is_scalar_array=False)}
${layout_declare_tensor(B, "r", "t_weight_src", DTYPE, "buffer", is_scalar_array=True)}

layout(push_constant) uniform restrict Block {
  ivec4 dims0; // (C_out, C_in, K_h, K_w)
  ivec4 dims1; // (packed K rows, _unused, _unused, _unused)
};

#define C_OUT dims0.x
#define C_IN dims0.y
#define K_H dims0.z
#define K_W dims0.w
#define PACKED_K4 dims1.x

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

// Packs the serialized conv2d weight [C_out, C_in, K_h, K_w] into the 4OC x
// 4IC blocked buffer conv2d_wmma.glsl reads: row k4 = tap * C4 + c4 holds
// input channels 4 * c4 .. 4 * c4 + 3 of kernel tap `tap` (row-major over K_h
// x K_w, C4 = ceil(C_in / 4)), and element (k4 * N4 + n4) * 4 + dk holds input
// channel 4 * c4 + dk for output channels 4 * n4 .. 4 * n4 + 3. Channels at or
// above C_in or C_out are zero, and so are the rows from K_h * K_w * C4 to
// PACKED_K4, which pad the K axis to a whole number of the kernel's K steps.

T load_weight(const int n, const int ci, const int tap) {
  if (n >= C_OUT || ci >= C_IN || tap >= K_H * K_W) {
    return T(0);
  }
  return T(t_weight_src[(n * C_IN + ci) * K_H * K_W + tap]);
}

void main() {
  const int n4 = int(gl_GlobalInvocationID.x);
  const int k4 = int(gl_GlobalInvocationID.y);

  const int N4 = div_up_4(C_OUT);
  const int C4 = div_up_4(C_IN);

  if (n4 >= N4 || k4 >= PACKED_K4) {
    return;
  }

  const int tap = k4 / C4;
  const int c4 = k4 - tap * C4;

  [[unroll]] for (int dk = 0; dk < 4; dk++) {
    const int ci = c4 * 4 + dk;
    t_weight_packed[(k4 * N4 + n4) * 4 + dk] = VEC4_T(
        load_weight(n4 * 4, ci, tap),
        load_weight(n4 * 4 + 1, ci, tap),
        load_weight(n4 * 4 + 2, ci, tap),
        load_weight(n4 * 4 + 3, ci, tap));
  }
}
