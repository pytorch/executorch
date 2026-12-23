# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A small Muse Glimmer, its mmproj, and the runner, for image encoder tests."""

import contextlib
import copy
import os
import subprocess
from pathlib import Path
from unittest import mock

import gguf
import numpy as np
import torch
import transformers
from executorch.backends.native.examples.hf_llm.export_image_encoder import (
    build_image_encoder,
)
from executorch.backends.native.examples.hf_llm.gguf_mmproj import load_mmproj
from transformers.models.muse_glimmer import modeling_muse_glimmer


_LAYER_TENSORS = {
    "attn_q": "attn.q_proj",
    "attn_k": "attn.k_proj",
    "attn_v": "attn.v_proj",
    "attn_out": "attn.proj",
    "ffn_up": "mlp.fc1",
    "ffn_down": "mlp.fc2",
    "ln1": "norm1",
    "ln2": "norm2",
}


def reference_model():
    config = transformers.MuseGlimmerConfig(
        text_config={
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "pos_emb_height": 4,
            "pos_emb_width": 4,
            "patch_size": 2,
        },
        projector_hidden_size=32,
        out_hidden_size=128,
    )
    model = transformers.MuseGlimmerForConditionalGeneration(config)
    model.eval().requires_grad_(False)
    generator = torch.Generator().manual_seed(17)
    with torch.no_grad():
        for name, value in model.model.named_parameters():
            if name.startswith(
                ("vision_tower.", "vision_adapter.", "vision_projection.")
            ):
                value.copy_(torch.randn(value.shape, generator=generator) * 0.07)
                if name.endswith("weight") and ("norm" in name or "ln_" in name):
                    value.add_(1)
    return model


def mmproj_tensors(reference):
    body = reference.model
    top = {
        "v.patch_embd.weight": "vision_tower.patch_embedder.patch_embedding.weight",
        "v.position_embd.weight": "vision_tower.patch_embedder.position_embedding_table.weight",
        "v.pre_ln.weight": "vision_tower.ln_pre.weight",
        "v.pre_ln.bias": "vision_tower.ln_pre.bias",
        "v.post_ln.weight": "vision_tower.ln_post.weight",
        "v.post_ln.bias": "vision_tower.ln_post.bias",
        "mm.0.weight": "vision_adapter.fc1.weight",
        "mm.1.weight": "vision_adapter.fc2.weight",
        "mm.2.weight": "vision_projection.weight",
    }
    result = {
        name: body.get_parameter(fqn).detach().clone() for name, fqn in top.items()
    }
    vc = reference.config.vision_config
    result["v.patch_embd.weight"] = (
        result["v.patch_embd.weight"]
        .reshape(vc.hidden_size, vc.patch_temporal, 3, vc.patch_size, vc.patch_size)
        .sum(1)
    )
    for i in range(vc.num_hidden_layers):
        for role, part in _LAYER_TENSORS.items():
            for kind in ("weight", "bias"):
                value = (
                    body.get_parameter(f"vision_tower.layers.{i}.{part}.{kind}")
                    .detach()
                    .clone()
                )
                if role in ("attn_q", "attn_k"):
                    value = (
                        value.reshape(
                            vc.num_attention_heads,
                            2,
                            vc.hidden_size // vc.num_attention_heads // 2,
                            *value.shape[1:],
                        )
                        .transpose(1, 2)
                        .reshape(value.shape)
                    )
                result[f"v.blk.{i}.{role}.{kind}"] = value
    return result


def mmproj_metadata(reference):
    vc = reference.config.vision_config
    return {
        "clip.projector_type": "muse-glimmer",
        "clip.has_vision_encoder": True,
        "clip.has_text_encoder": False,
        "clip.vision.embedding_length": vc.hidden_size,
        "clip.vision.feed_forward_length": vc.intermediate_size,
        "clip.vision.block_count": vc.num_hidden_layers,
        "clip.vision.attention.head_count": vc.num_attention_heads,
        "clip.vision.attention.layer_norm_epsilon": vc.layer_norm_eps,
        "clip.vision.patch_size": vc.patch_size,
        "clip.vision.image_size": vc.pos_emb_height * vc.patch_size,
        "clip.vision.projection_dim": reference.config.text_config.hidden_size,
        "clip.vision.spatial_merge_size": vc.merge_size,
    }


def write_mmproj(
    path,
    reference,
    tensors=None,
    metadata=None,
    packed=False,
    dtypes=None,
    arch="clip",
    quant_types=None,
):
    """Writes an mmproj as the converter does. ``packed`` packs every 2-D
    linear as Q8_0, or only the names it lists, and ``quant_types`` packs the
    names it maps in another block type; ``dtypes`` stores the tensors it
    names in other numpy dtypes."""
    tensors = mmproj_tensors(reference) if tensors is None else tensors
    metadata = mmproj_metadata(reference) if metadata is None else metadata
    dtypes = dtypes or {}
    writer = gguf.GGUFWriter(str(path), arch=arch)
    for name, value in metadata.items():
        if isinstance(value, bool):
            writer.add_bool(name, value)
        elif isinstance(value, str):
            writer.add_string(name, value)
        elif isinstance(value, int):
            writer.add_uint32(name, value)
        else:
            writer.add_float32(name, value)
    raw = {}
    for name, value in tensors.items():
        data = value.numpy().astype(dtypes.get(name, np.float32))
        # The 4-D patch kernel and the position table stay float, as the
        # converter keeps them.
        if packed is True:
            pack = data.ndim == 2 and name != "v.position_embd.weight"
        else:
            pack = bool(packed) and name in packed
        if pack:
            qtype = (quant_types or {}).get(name, gguf.GGMLQuantizationType.Q8_0)
            data = gguf.quants.quantize(data, qtype)
            writer.add_tensor(name, data, raw_dtype=qtype)
            raw[name] = data.copy()
        else:
            writer.add_tensor(name, data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return raw


def dequantized_reference(reference, raw, quant_types=None):
    result = copy.deepcopy(reference)
    vc = reference.config.vision_config
    heads = vc.num_attention_heads
    half = vc.hidden_size // heads // 2
    projector = {
        "mm.0.weight": "vision_adapter.fc1.weight",
        "mm.1.weight": "vision_adapter.fc2.weight",
        "mm.2.weight": "vision_projection.weight",
    }
    with torch.no_grad():
        for name, data in raw.items():
            qtype = (quant_types or {}).get(name, gguf.GGMLQuantizationType.Q8_0)
            value = torch.from_numpy(gguf.quants.dequantize(data, qtype))
            if name in projector:
                fqn = projector[name]
            else:
                parts = name.split(".")
                role = parts[3]
                fqn = f"vision_tower.layers.{parts[2]}.{_LAYER_TENSORS[role]}.weight"
                if role in ("attn_q", "attn_k"):
                    value = (
                        value.reshape(heads, half, 2, value.shape[-1])
                        .transpose(1, 2)
                        .reshape(value.shape)
                    )
            result.model.get_parameter(fqn).copy_(value)
    return result


def image(reference, hw, seed):
    vc = reference.config.vision_config
    generator = torch.Generator().manual_seed(seed)
    patch = torch.randn(hw[0] * hw[1], 3 * vc.patch_size**2, generator=generator) * 0.3
    return patch.repeat(1, vc.patch_temporal), torch.tensor([[1, *hw]])


def load_encoder(path, reference, accept_projector_types=()):
    encoder = build_image_encoder(reference.config)
    load_mmproj(encoder, str(path), accept_projector_types)
    return encoder


def encoder_inputs(encoder, patches, grid):
    return {"patches": patches, **encoder.geometry(*grid[0, 1:].tolist())}


@contextlib.contextmanager
def reference_positions():
    """Makes Transformers before 5.24 read the position table at (w, h), as
    the reference model and later releases do."""
    release = tuple(int(part) for part in transformers.__version__.split(".")[:2])
    if release >= (5, 24):
        yield
        return
    name = "get_vision_interpolation_indices_and_weights"
    original = getattr(modeling_muse_glimmer, name)

    def at_wh(grid_thw, *args, **kwargs):
        return original(grid_thw[:, [0, 2, 1]], *args, **kwargs)

    with mock.patch.object(modeling_muse_glimmer, name, side_effect=at_wh):
        yield


def eager_rows(reference, patches, grid):
    """Transformers' rows for the image, as ``[1, N, H]``."""
    with torch.no_grad(), reference_positions():
        return reference.model.get_image_features(patches, grid).pooler_output[0][None]


def write_inputs(directory, stem, inputs):
    paths = []
    for i, tensor in enumerate(inputs.values()):
        path = Path(directory, f"{stem}_{i}.bin")
        path.write_bytes(tensor.contiguous().numpy().tobytes())
        paths.append(str(path))
    shapes = ",".join("x".join(map(str, t.shape)) for t in inputs.values())
    return ",".join(paths), shapes


def run_vision(package, inputs, output, shape, options=()):
    paths, shapes = write_inputs(output.parent, output.stem, inputs)
    command = [
        os.environ["GGML_VISION_PTN_RUNNER"],
        "--package",
        str(package),
        "--method",
        "vision_encoder",
        "--inputs",
        paths,
        "--input_sizes",
        shapes,
        "--outputs",
        str(output),
        "--device",
        "cpu",
        *options,
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise AssertionError(result.stderr)
    # The runner prints each output's shape last.
    printed = result.stdout.strip().splitlines()[-1]
    if printed.split() != [str(size) for size in shape]:
        raise AssertionError(f"output shape {printed!r}, expected {tuple(shape)}")
    return torch.from_numpy(np.fromfile(output, dtype=np.float32)).reshape(shape)
