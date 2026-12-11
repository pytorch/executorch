/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#version 450 core

${define_required_extensions("buffer", DTYPE)}

#define PRECISION ${PRECISION}

#define T ${buffer_scalar_type(DTYPE)}

${define_active_storage_type("buffer")}

layout(std430) buffer;

#include "indexing.glslh"

${layout_declare_tensor(B, "rw", "t_out", DTYPE, "buffer")}

$for i in range(NUM_INPUTS):
  ${layout_declare_tensor(B, "r", "t_inp" + str(i), DTYPE, "buffer")}

${layout_declare_tensor(B, "r", "t_concat_offset", "int", "buffer")}

${layout_declare_ubo(B, "BufferMetadata", "outp")}

$for i in range(NUM_INPUTS):
  ${layout_declare_ubo(B, "BufferMetadata", "inp" + str(i) + "p")}

${layout_declare_spec_const(C, "int", "concat_dim", "0")}
${layout_declare_spec_const(C, "int", "out_layout", "CONTIG_LAYOUT_INT")}

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

#include "dispatch.glslh"

void main() {
  // Each dispatch covers only the inputs in this batch.
  BufferMetadata volume = outp;
  uint batch_extent = 0u;
  $for i in range(NUM_INPUTS):
    batch_extent += size_at(inp${i}p, concat_dim);
  volume.sizes[div_4(concat_dim)][mod_4(concat_dim)] = batch_extent;
  if (any(equal(volume.sizes[0], uvec4(0))) ||
      any(equal(volume.sizes[1], uvec4(0)))) {
    return;
  }

  TensorIndex idx = contiguous_idx_to_tensor_idx(volume, linear_idx_from_gid());
  if (out_of_bounds(idx, volume)) {
    return;
  }
  const uint out_bufi = tensor_idx_to_linear_idx(outp, idx) +
      uint(t_concat_offset[0]) * stride_at(outp, concat_dim);

  $for i in range(NUM_INPUTS):
    if (idx_at(idx, concat_dim) < size_at(inp${i}p, concat_dim)) {
      t_out[out_bufi] = t_inp${i}[tensor_idx_to_linear_idx(inp${i}p, idx)];
      return;
    }
    idx.data[div_4(concat_dim)][mod_4(concat_dim)] -= size_at(inp${i}p, concat_dim);
}
