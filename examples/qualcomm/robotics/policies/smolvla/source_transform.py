# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from collections.abc import Iterator
from contextlib import contextmanager

import torch

from lerobot.policies.smolvla import smolvlm_with_expert
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


@contextmanager
def replace_rope_with_table_rope(
    policy: SmolVLAPolicy, num_positions: int, max_wavelength: int = 10_000
) -> Iterator[None]:
    """Source transformation: within the context, the apply_rope that
    SmolVLMWithExpertModel attention calls looks its cos and sin up in tables
    precomputed for the positions 0 to num_positions - 1, instead of computing them in
    runtime.

    - Runtime: lerobot recomputes the frequencies, the angles, and their cos and sin in
      every attention layer, for every Euler step of the action expert. With the tables
      the graphs only gather from them.
    - Quantization accuracy: lerobot computes the timescale 10000 ** (2i / head_dim) in
      the graph, from 1 to about 7500, whose 16 bit steps of about 0.11 make the angles
      miss more the larger the position. The tables are constants in [-1, 1], which 16
      bits hold.

    The tables are computed with the float32 ops of lerobot's apply_rope, so the result
    is bit-exact with it. They are buffers of the policy's vlm_with_expert, so the
    graphs traced in the context keep them, and lerobot's apply_rope is restored on
    exit, so other policies are left alone."""
    vlm_with_expert = policy.model.vlm_with_expert
    head_dim = vlm_with_expert.get_vlm_model().text_model.layers[0].self_attn.head_dim
    freq_exponents = (2.0 / head_dim) * torch.arange(head_dim // 2, dtype=torch.float32)
    timescale = max_wavelength**freq_exponents
    radians = torch.arange(num_positions)[:, None].to(torch.float32) / timescale[
        None, :
    ].to(torch.float32)
    vlm_with_expert.register_buffer("rope_cos", torch.cos(radians), persistent=False)
    vlm_with_expert.register_buffer("rope_sin", torch.sin(radians), persistent=False)

    def table_apply_rope(
        x: torch.Tensor, positions: torch.Tensor, max_wavelength: int = 10_000
    ) -> torch.Tensor:
        d_half = x.shape[-1] // 2
        dtype = x.dtype
        x = x.to(torch.float32)
        cos = vlm_with_expert.rope_cos[positions][..., None, :]
        sin = vlm_with_expert.rope_sin[positions][..., None, :]
        x1, x2 = x.split(d_half, dim=-1)
        return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(dtype)

    lerobot_apply_rope, smolvlm_with_expert.apply_rope = (
        smolvlm_with_expert.apply_rope,
        table_apply_rope,
    )
    try:
        yield
    finally:
        smolvlm_with_expert.apply_rope = lerobot_apply_rope
