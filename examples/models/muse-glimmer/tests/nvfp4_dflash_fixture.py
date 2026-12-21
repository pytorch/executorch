# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A tiny Muse Glimmer target with NVFP4 weights, as the CUDA export takes it."""

from dataclasses import replace

import torch


def nvfp4_tiny_target(config):
    """Every linear and embedding weight of a random ``config`` model quantized
    to NVFP4, packed by the CUDA loader tail and marked with the export's
    activation policy (attention and LM head BF16, FFN NVFP4)."""
    from executorch.examples.models.muse_glimmer.export.export_solo import (
        apply_nvfp4_attn_act,
    )
    from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
        _finalize,
    )
    from executorch.examples.models.muse_glimmer.model.model import MuseGlimmerModel
    from executorch.extension.llm.export.nvfp4 import ExportableNVFP4Config
    from torchao.quantization import quantize_

    config = replace(config, fuse_qkv=False, fuse_gate_up=False)
    model = MuseGlimmerModel(config).to(torch.bfloat16).eval()
    quantize_(
        model,
        ExportableNVFP4Config(),
        filter_fn=lambda m, _: isinstance(m, (torch.nn.Linear, torch.nn.Embedding)),
    )
    target = _finalize(model.state_dict(), "cuda", config, torch.bfloat16)
    apply_nvfp4_attn_act(target, "cuda", None)
    target.activation_dtype = torch.bfloat16
    return target, config


def nvfp4_target_kv_layout(kv_layout=None):
    """The KV layout of a tiny NVFP4-target DFlash fixture: the sequence
    layout, the only one the CUDA DFlash export takes for an NVFP4 target;
    ``None`` picks it."""
    if kv_layout not in (None, "sequence"):
        raise ValueError("an NVFP4 DFlash target requires --kv-layout sequence")
    return "sequence"
