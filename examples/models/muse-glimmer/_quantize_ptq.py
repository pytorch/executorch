# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

r"""Test script for naive post-training quantization of the Muse Glimmer BF16 text decoder.

Example using the original checkpoint from https://huggingface.co/meta-models/Muse-Glimmer-30B:

    hf download meta-models/Muse-Glimmer-30B --local-dir assets/Muse-Glimmer-30B
    python -m executorch.examples.models.muse_glimmer._quantize_ptq \
        --checkpoint-dir assets/Muse-Glimmer-30B --output-dir assets/8da4w-g256 \
        --scheme 8da4w --group-size 256

Output: assets/8da4w-g256/model.safetensors (text weights only).
"""

import argparse
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

GROUP_SIZES = (32, 64, 128, 256)


def _decoder_weights(config):
    """Map HF names to native decoder names and expected shapes."""
    d, f, h = config["hidden_size"], config["intermediate_size"], config["head_dim"]
    q, kv = h * config["num_attention_heads"], h * config["num_key_value_heads"]
    embedding = (config["vocab_size"], d)
    names = {
        "model.language_model.embed_tokens.weight": ("embed_tokens.weight", embedding),
        "model.language_model.norm.weight": ("output_norm.weight", (d,)),
        "lm_head.weight": ("lm_head.weight", embedding),
    }
    for i in range(config["num_hidden_layers"]):
        layer = f"layers.{i}."
        for hf, native, shape in (
            ("input_layernorm", "self_attn.qkv_proj_norm", (d,)),
            ("post_attention_layernorm", "post_attn_norm", (d,)),
            ("pre_feedforward_layernorm", "mlp.norm", (d,)),
            ("post_feedforward_layernorm", "post_ffn_norm", (d,)),
            ("self_attn.q_proj", "self_attn.q_proj", (q, d)),
            ("self_attn.k_proj", "self_attn.k_proj", (kv, d)),
            ("self_attn.v_proj", "self_attn.v_proj", (kv, d)),
            ("self_attn.gate_proj", "self_attn.og_proj", (q, d)),
            ("self_attn.o_proj", "self_attn.o_proj", (d, q)),
            ("mlp.gate_proj", "mlp.gate_proj", (f, d)),
            ("mlp.up_proj", "mlp.up_proj", (f, d)),
            ("mlp.down_proj", "mlp.down_proj", (d, f)),
        ):
            names[f"model.language_model.{layer}{hf}.weight"] = (
                f"{layer}{native}.weight",
                shape,
            )
    return names


def _pack(weight, group_size):
    n, k = weight.shape
    if k % group_size:
        raise ValueError(f"Input width {k} is not divisible by group size {group_size}")
    codes = torch.empty(n, k // 2, dtype=torch.uint8)
    scales = torch.empty(n, k // group_size, dtype=torch.float16)
    offsets = torch.empty_like(scales)
    for start in range(0, n, 256):
        rows = slice(start, start + 256)
        x = weight[rows].float().reshape(-1, k // group_size, group_size)
        lo, hi = torch.aminmax(x, dim=-1)
        span = torch.where(hi > lo, hi - lo, hi.abs())
        scale = (span / 15).clamp_min_(2**-24).half()
        offset = (lo / scale.float()).half()
        if not (torch.isfinite(scale).all() and torch.isfinite(offset).all()):
            raise ValueError("Nonfinite INT4 scale or offset")
        q = (
            (x / scale.float().unsqueeze(-1) - offset.float().unsqueeze(-1))
            .round_()
            .clamp_(0, 15)
            .byte()
            .flatten(1)
        )
        codes[rows] = q[:, ::2] | (q[:, 1::2] << 4)
        scales[rows], offsets[rows] = scale, offset
    return {"codes": codes, "scale": scales, "offset": offsets}


@torch.no_grad()
def quantize_checkpoint(checkpoint_dir, output_dir, group_size=256):
    """Write one model.safetensors file to a new directory."""
    src, out = Path(checkpoint_dir), Path(output_dir)
    if group_size not in GROUP_SIZES:
        raise ValueError(f"group_size must be one of {GROUP_SIZES}")
    if os.path.lexists(out):
        raise FileExistsError(out)
    hf = json.loads((src / "config.json").read_text())
    if (
        hf.get("model_type") != "muse_glimmer"
        or hf.get("quantization_config")
        or hf.get("quantization")
    ):
        raise ValueError("Expected the original Muse Glimmer BF16 checkpoint")
    config = hf["text_config"]
    names = _decoder_weights(config)
    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    shards = defaultdict(list)
    for hf_name in names:
        file = index[hf_name]
        if Path(file).name != file or not file.endswith(".safetensors"):
            raise ValueError(f"Invalid shard filename: {file}")
        shards[file].append(hf_name)
    packed = {}
    for file, tensors in shards.items():
        with safe_open(src / file, framework="pt", device="cpu") as shard:
            for hf_name in tensors:
                key, shape = names[hf_name]
                weight = shard.get_tensor(hf_name)
                if weight.dtype != torch.bfloat16 or tuple(weight.shape) != shape:
                    raise ValueError(f"Expected BF16 {shape} for {key}")
                if weight.ndim == 1:
                    gain = weight.float()
                    if key != "output_norm.weight":
                        gain += 1
                    if not torch.isfinite(gain).all():
                        raise ValueError(f"Nonfinite norm: {key}")
                    packed[key] = gain
                    continue
                if key.endswith(
                    (".self_attn.q_proj.weight", ".self_attn.k_proj.weight")
                ):
                    # HF stores rotary pairs in separate halves; the native decoder interleaves them.
                    h = config["head_dim"]
                    weight = (
                        weight.unflatten(0, (-1, 2, h // 2))
                        .transpose(1, 2)
                        .reshape_as(weight)
                    )
                for suffix, field in _pack(weight, group_size).items():
                    packed[f"{key}.{suffix}"] = field
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as tmp:
        stage = Path(tmp)
        save_file(
            packed,
            stage / "model.safetensors",
            metadata={"scheme": "8da4w", "group_size": str(group_size)},
        )
        if os.path.lexists(out):
            raise FileExistsError(out)
        stage.rename(out)


def _main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--scheme", choices=("8da4w",), default="8da4w")
    p.add_argument(
        "--group-size", "--groupsize", type=int, choices=GROUP_SIZES, default=256
    )
    args = p.parse_args()
    quantize_checkpoint(args.checkpoint_dir, args.output_dir, args.group_size)


if __name__ == "__main__":
    _main()
