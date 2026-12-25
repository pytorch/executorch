# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Activation dtypes of the NVFP4 linears (CUDA).

Every NVFP4 weight stays NVFP4; ``mark_nvfp4_act_dtypes`` sets each linear's
``CudaNVFP4Tensor.act_dtype``: the FFN projections (fused ``gate_up`` or
``gate`` / ``up``, and ``down``) compute with NVFP4 activations (static scales
where the weights carry ``act_per_tensor_scale``), the LM head with BF16
activations (weight-only), and the attention projections (fused ``qko`` /
``qkv`` or ``q`` / ``k`` / ``og``, ``v`` and ``o``) with ``attn_act_dtype``:
``bf16`` (the CUDA export default), ``mxfp8`` or ``mxfp8_prefill``.
The embedding is a gather and has no activation dtype.

``mxfp8_prefill`` runs a projection on the ``bf16`` path in methods whose M is
bounded by 64 at export (decode, ``forward_{N}`` with N <= 64, DFlash verify)
and on the ``mxfp8`` path in all others (prefill, ``forward_{N}`` with N > 64,
``forward_others`` unless ``--max-step-tokens`` is at most 64), decided per
method at export. A mixed prefill + decode step through ``forward_others``
therefore takes the MXFP8 path for all its rows, and the prompt KV carries the
MXFP8 activation and weight-conversion error.

The marking does not look at the GPU; ``export_solo`` accepts ``mxfp8`` and
``mxfp8_prefill`` only on an export GPU with native MXFP8 tensor cores (SM100,
SM103 or SM120+).
"""

import torch.nn as nn

from executorch.backends.cuda import nvfp4_tensor
from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor

DEFAULT_ATTN_ACT_DTYPE = "bf16"
ATTN_ACT_DTYPES = ("bf16", "mxfp8", "mxfp8_prefill")
LM_HEAD_ACT_DTYPE = "bf16"
FFN_ACT_DTYPE = "nvfp4"

ATTN_PROJECTIONS = (
    "qko_proj",
    "qkv_proj",
    "q_proj",
    "k_proj",
    "og_proj",
    "v_proj",
    "o_proj",
)


def _policy(model: nn.Module, attn_act_dtype: str):
    """``(name, linear, act_dtype)`` of every NVFP4 linear: the attention
    projections, the FFN projections and the LM head."""
    linears = [("lm_head", model.lm_head, LM_HEAD_ACT_DTYPE)]
    for i, layer in enumerate(model.layers):
        for name, linear in layer.self_attn.named_children():
            if name in ATTN_PROJECTIONS:
                linears.append((f"layers.{i}.self_attn.{name}", linear, attn_act_dtype))
        for name, linear in layer.mlp.named_children():
            if isinstance(linear, nn.Linear):
                linears.append((f"layers.{i}.mlp.{name}", linear, FFN_ACT_DTYPE))
    return [item for item in linears if isinstance(item[1].weight, CudaNVFP4Tensor)]


def mark_nvfp4_act_dtypes(
    model: nn.Module, attn_act_dtype: str, required: bool = True
) -> int:
    """Set ``act_dtype`` on every NVFP4 linear; returns the number of NVFP4
    attention projections.

    With ``required``, raises if the model has no NVFP4 attention projection.
    Static activation scales must be all-or-nothing over the linears with
    NVFP4 activations, so a checkpoint cannot silently mix static and per-row
    scales.
    """
    if attn_act_dtype not in ATTN_ACT_DTYPES:
        raise ValueError(f"attn_act_dtype must be one of {ATTN_ACT_DTYPES}")
    if attn_act_dtype not in nvfp4_tensor.ACT_DTYPES:
        raise ValueError(
            f"The CUDA backend does not support act_dtype={attn_act_dtype!r}"
        )
    linears = _policy(model, attn_act_dtype)
    attn = sum(".self_attn." in name for name, _, _ in linears)
    if attn == 0 and required:
        raise ValueError("No NVFP4 attention projection to set act_dtype on")
    nvfp4_act = [(name, w) for name, w, act in linears if act == "nvfp4"]
    dynamic = [n for n, w in nvfp4_act if w.weight.act_per_tensor_scale is None]
    static = len(nvfp4_act) - len(dynamic)
    if static and dynamic:
        raise ValueError(
            "Linears with NVFP4 activations need a static activation scale on "
            f"all of them or none; without one: {dynamic}"
        )
    for _, linear, act in linears:
        linear.weight = nn.Parameter(
            linear.weight.with_act_dtype(act), requires_grad=False
        )
    if linears:
        print(
            f"[muse_glimmer cuda] NVFP4 act_dtype: {attn} attention projections "
            f"{attn_act_dtype}, FFN {FFN_ACT_DTYPE} with "
            f"{'static' if static else 'per-row'} scales, LM head "
            f"{LM_HEAD_ACT_DTYPE}"
        )
    return attn
