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

Output: assets/8da4w-g256/model.pt and params.json (native decoder configuration).
Requires torchao and safetensors. To run a trusted checkpoint on CPU:

    import torch
    from executorch.examples.models.muse_glimmer._quantize_ptq import Int4WeightInt8ActTensor
    from executorch.examples.models.muse_glimmer.model.model import (
        MuseGlimmerConfig, MuseGlimmerModel, materialize_runtime_buffers,
    )

    with torch.serialization.safe_globals([Int4WeightInt8ActTensor]):
        state = torch.load("assets/8da4w-g256/model.pt", weights_only=True, mmap=True)
    config = MuseGlimmerConfig.from_json("assets/8da4w-g256/params.json")
    config.max_seq_len = 256
    with torch.device("meta"):
        model = MuseGlimmerModel(config)
    model.load_state_dict(state, strict=True, assign=True)
    materialize_runtime_buffers(model, torch.bfloat16)
    with torch.inference_mode():
        logits = model.eval()(torch.tensor([[200000, 42]]), torch.arange(2))
"""

import argparse
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
from torchao.prototype.mx_formats.kernels import pack_uint4, unpack_uint4
from torchao.utils import TorchAOBaseTensor

GROUP_SIZES = (32, 64, 128, 256)


class Int4WeightInt8ActTensor(TorchAOBaseTensor):
    """BF16 inference weight with even-low packed nibbles and per-group FP16 metadata.

    Linear takes BF16 or FP32 input, rounds it to BF16 before per-token INT8
    quantization, and returns BF16. Embedding only reconstructs the selected rows.
    """

    tensor_data_names = ["codes", "scale", "offset"]
    tensor_attribute_names = ["group_size"]

    def __new__(cls, codes, scale, offset, group_size):
        if codes.ndim != 2 or codes.dtype != torch.uint8:
            raise ValueError("codes must be a uint8 matrix")
        n, packed_k = codes.shape
        k = 2 * packed_k
        if (
            type(group_size) is not int
            or group_size <= 0
            or not n
            or not k
            or k % group_size
        ):
            raise ValueError("group_size must divide the positive unpacked row width")
        for t in (scale, offset):
            if (
                t.shape != (n, k // group_size)
                or t.dtype != torch.float16
                or t.device != codes.device
            ):
                raise ValueError(
                    "scale and offset must be FP16 [N, K/group_size] on the codes device"
                )
        return torch.Tensor._make_wrapper_subclass(
            cls, (n, k), dtype=torch.bfloat16, device=codes.device, requires_grad=False
        )

    def __init__(self, codes, scale, offset, group_size):
        super().__init__()
        self.codes, self.scale, self.offset = codes, scale, offset
        self.group_size = group_size

    def _rows(self, rows):
        q = unpack_uint4(self.codes[rows].contiguous()).unflatten(
            -1, (self.scale.shape[1], self.group_size)
        )
        return (
            (
                (q.float() + self.offset[rows].float().unsqueeze(-1))
                * self.scale[rows].float().unsqueeze(-1)
            )
            .flatten(-2)
            .bfloat16()
        )


@Int4WeightInt8ActTensor.implements(torch.ops.aten._to_copy.default)
def _packed_to_copy(func, types, args, kwargs):
    w = args[0]
    opts = dict(kwargs)
    if opts.pop("dtype", w.dtype) != torch.bfloat16:
        raise ValueError(
            "packed weights support only BF16 compute; FP16 metadata is never cast"
        )
    return w._apply_fn_to_data(lambda t: func(t, **opts))


def _packed_linear(input, weight, bias=None):
    if input.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("packed linear expects BF16 or FP32 input")
    x = input.bfloat16().float()
    scale = (x.abs().amax(-1, keepdim=True) / 127).clamp_min(2**-24).half().float()
    if not torch.isfinite(scale).all():
        raise ValueError("Per-token FP16 activation scale is not finite")
    x = ((x / scale).round().clamp(-127, 127) * scale).bfloat16()
    tiles = []
    for i in range(0, weight.shape[0], 128):
        rows = slice(i, i + 128)
        b = None if bias is None else bias[rows].bfloat16()
        tiles.append(torch.nn.functional.linear(x, weight._rows(rows), b))
    return torch.cat(tiles, dim=-1)


@Int4WeightInt8ActTensor.implements_torch_function(torch.nn.functional.linear)
@Int4WeightInt8ActTensor.implements(torch.ops.aten.linear.default)
def _packed_linear_dispatch(func, types, args, kwargs):
    return _packed_linear(*args, **kwargs)


@Int4WeightInt8ActTensor.implements(torch.ops.aten.embedding.default)
def _packed_embedding(func, types, args, kwargs):
    weight, indices = args[:2]
    if indices.dtype not in (torch.int32, torch.int64):
        raise RuntimeError("embedding indices must be int32 or int64")
    if indices.numel() == 0:
        return weight.codes.new_empty(
            (*indices.shape, weight.shape[1]), dtype=torch.bfloat16
        )
    # index_select rejects negative IDs, unlike advanced indexing.
    flat = indices.reshape(-1)
    selected = weight._apply_fn_to_data(lambda t: t.index_select(0, flat))
    return selected._rows(slice(None)).reshape(*indices.shape, weight.shape[1])


def _native_params(text):
    """Translate the original HF text config into the example's params.json format."""
    from dataclasses import asdict

    from executorch.examples.models.muse_glimmer.model.model import MuseGlimmerConfig

    window = text["sliding_window"]
    config = MuseGlimmerConfig(
        dim=text["hidden_size"],
        n_layers=text["num_hidden_layers"],
        n_heads=text["num_attention_heads"],
        n_kv_heads=text["num_key_value_heads"],
        head_dim=text["head_dim"],
        vocab_size=text["vocab_size"],
        ffn_dim_multiplier=text["intermediate_size"] / text["hidden_size"],
        max_seq_len=text["max_position_embeddings"],
        norm_eps=text["rms_norm_eps"],
        post_norm_eps=text["post_norm_eps"],
        rope_theta=text["rope_parameters"]["rope_theta"],
        output_multiplier=text["output_multiplier"],
        output_soft_cap_temp=text["final_logit_softcapping"],
        global_attn_cfg=f"[{window},{window},{window},0]",
    )
    for i, kind, theta in zip(
        range(config.n_layers),
        text["layer_types"],
        text["layer_rope_theta"],
        strict=True,
    ):
        if (kind, theta) != (
            "sliding_attention" if config.layer_window_size(i) else "full_attention",
            config.rope_theta if config.layer_use_rope(i) else 0,
        ):
            raise ValueError(f"Unsupported attention schedule at layer {i}")
    return asdict(config)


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
        codes[rows] = pack_uint4(q)
        scales[rows], offsets[rows] = scale, offset
    return {"codes": codes, "scale": scales, "offset": offsets}


def _load_and_pack_weights(src, config, group_size):
    from safetensors import safe_open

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
                packed[key] = _pack(weight, group_size)
    return packed


@torch.no_grad()
def quantize_checkpoint(checkpoint_dir, output_dir, group_size=256):
    """Write a state dict for the default fused text decoder."""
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
    params = _native_params(config)
    packed = _load_and_pack_weights(src, config, group_size)
    for i in range(config["num_hidden_layers"]):
        for module, projections, fused in (
            ("self_attn", ("q", "k", "v", "og"), "qkv"),
            ("mlp", ("gate", "up"), "gate_up"),
        ):
            prefix = f"layers.{i}.{module}."
            parts = [packed.pop(f"{prefix}{name}_proj.weight") for name in projections]
            packed[f"{prefix}{fused}_proj.weight"] = {
                field: torch.cat([part[field] for part in parts]) for field in parts[0]
            }
    for key, value in packed.items():
        if isinstance(value, dict):
            packed[key] = Int4WeightInt8ActTensor(**value, group_size=group_size)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as tmp:
        stage = Path(tmp)
        torch.save(packed, stage / "model.pt")
        (stage / "params.json").write_text(json.dumps(params, indent=2) + "\n")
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
    # Persist an importable type, not a class under __main__.
    from executorch.examples.models.muse_glimmer._quantize_ptq import _main as main

    main()
