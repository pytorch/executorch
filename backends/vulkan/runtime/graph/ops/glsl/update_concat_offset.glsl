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

${layout_declare_tensor(B, "w", "concat_offset", DTYPE, "buffer")}

$for i in range(NUM_INPUTS):
  ${layout_declare_ubo(B, "BufferMetadata" if INPUT_STORAGE == "buffer" else "TextureMetadata", "inp" + str(i))}

${layout_declare_spec_const(C, "int", "concat_dim", "0")}

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

#include "dispatch.glslh"

void main() {
  // Only one thread needs to update the offset
  if (linear_idx_from_gid() != 0) {
    return;
  }

  // Sum up the sizes along the concat dimension for all input tensors
  int total_size = 0;
  $for i in range(NUM_INPUTS):
    total_size += int(size_at(inp${i}, concat_dim));

  // Add to the current offset
  concat_offset[0] += T(total_size);
}
