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
    from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import Int4WeightInt8ActTensor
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

``--scheme nvfp4`` writes every linear and embedding weight as an
``ExportableNVFP4Tensor`` (E2M1 values in blocks of 16 along K, E4M3 block
scales, one FP32 global scale ``gs = 2688 / amax`` per tensor, decoded as
``bf16(e2m1 * (scale / gs))``) under the decoder's unfused names, so
params.json disables ``fuse_qkv`` and ``fuse_gate_up``. Q, K, V and the output
gate share one global scale, as do the MLP gate and up projections, so a
backend can fuse each group without requantizing. Without ``--input-scales``
the FFN activations are quantized dynamically per token; with it, the gate, up
and down projections carry static activation global scales (see
``_load_input_scales``). The CUDA export reads model.pt with ``--torchao``.
"""

import argparse
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
from executorch.examples.models.muse_glimmer.loaders.convert_hf_checkpoint import (
    decoder_weights as _decoder_weights,
    fuse_projections,
    GROUP_SIZES,
    interleave_rotary_rows,
    native_params as _native_params,
    norm_gain,
    nvfp4_global_scale as _nvfp4_global_scale,
    NVFP4_GLOBAL_SCALE_NUMERATOR as _NVFP4_GLOBAL_SCALE_NUMERATOR,
    nvfp4_group as _nvfp4_group,
    ROTARY_PROJECTIONS,
)
from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
    Int4WeightInt8ActTensor,
)
from executorch.extension.llm.export.nvfp4 import ExportableNVFP4Tensor
from torchao.prototype.mx_formats.kernels import pack_uint4

SCHEMES = ("8da4w", "nvfp4")
_FFN_INPUTS = {"gate_proj": "fc1", "up_proj": "fc1", "down_proj": "fc2"}
# Block scales follow NVFP4 fake quantization on CUDA, where dividing the block
# maximum by 6 multiplies it by FP32(1/6).
_ONE_SIXTH = torch.tensor(1 / 6, dtype=torch.float32)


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


def _pack_nvfp4(weight, global_scale):
    """NVFP4 codes and E4M3 block scales of ``weight`` at ``global_scale``.

    Block scale ``e4m3(clamp(block_amax / 6 * gs, 0, 448))``, value
    ``e2m1(x * (gs / scale))``, both rounded to nearest even; a block whose
    scale is 0 holds signed zeros. A value that rounds to zero keeps its
    sign, so ``-0.0`` decodes to ``-0.0``.
    """
    n, k = weight.shape
    if k % 16:
        raise ValueError(f"Input width {k} is not divisible by the NVFP4 block size 16")
    codes = torch.empty(n, k // 2, dtype=torch.uint8)
    scales = torch.empty(n, k // 16, dtype=torch.uint8)
    for start in range(0, n, 4096):
        rows = slice(start, start + 4096)
        x = weight[rows].float().unflatten(-1, (k // 16, 16))
        block_max = x.abs().amax(-1, keepdim=True)
        scale_e4m3 = (block_max * _ONE_SIXTH * global_scale).clamp_(0, 448)
        scale_e4m3 = scale_e4m3.to(torch.float8_e4m3fn)
        scale = scale_e4m3.float()
        nonzero = scale > 0
        a = (x * (global_scale / torch.where(nonzero, scale, 1.0))).abs_()
        # Ties round to the even E2M1 magnitude: 0, 1, 2, 4 at 0.25, 1.25, 2.5, 5.
        q = (a > 0.25).byte()
        for threshold in (0.75, 1.25, 1.75, 2.5, 3.5, 5.0):
            q += a >= threshold if threshold in (0.75, 1.75, 3.5) else a > threshold
        q *= nonzero
        q |= x.signbit().byte() << 3
        codes[rows] = pack_uint4(q.flatten(1))
        scales[rows] = scale_e4m3.view(torch.uint8).flatten(1)
    return codes, scales


def _load_input_scales(path, n_layers):
    """Per-layer static FFN activation scales from a JSON file.

    The file maps ``fc1`` (the gate and up projection input) and ``fc2`` (the
    down projection input) to one ``input_scale = amax / 2688`` per layer, the
    reciprocal of the activation global scale. A calibration file holding
    that mapping under ``modelopt_input_scale_2x`` is accepted as is.
    """
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict):
        data = data.get("modelopt_input_scale_2x", data)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object of input scales")
    scales = {}
    for name in ("fc1", "fc2"):
        values = data.get(name)
        if (
            not isinstance(values, list)
            or len(values) != n_layers
            or not all(
                type(v) in (int, float) and math.isfinite(v) and v > 0 for v in values
            )
        ):
            raise ValueError(
                f"{path}: expected {n_layers} positive finite '{name}' input scales"
            )
        scales[name] = [float(v) for v in values]
    return scales


def _iter_decoder_weights(src, config):
    """Yield native names with norm gains (FP32) and BF16 matrices."""
    from safetensors import safe_open

    names = _decoder_weights(config)
    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    shards = defaultdict(list)
    for hf_name in names:
        file = index[hf_name]
        if Path(file).name != file or not file.endswith(".safetensors"):
            raise ValueError(f"Invalid shard filename: {file}")
        shards[file].append(hf_name)
    for file, tensors in shards.items():
        with safe_open(src / file, framework="pt", device="cpu") as shard:
            for hf_name in tensors:
                key, shape = names[hf_name]
                weight = shard.get_tensor(hf_name)
                if weight.dtype != torch.bfloat16 or tuple(weight.shape) != shape:
                    raise ValueError(f"Expected BF16 {shape} for {key}")
                if weight.ndim == 1:
                    yield key, norm_gain(key, weight)
                    continue
                if key.endswith(ROTARY_PROJECTIONS):
                    weight = interleave_rotary_rows(weight, config["head_dim"])
                yield key, weight


def _load_and_pack_weights(src, config, group_size):
    packed = {
        key: weight if weight.ndim == 1 else _pack(weight, group_size)
        for key, weight in _iter_decoder_weights(src, config)
    }
    fuse_projections(packed, config["num_hidden_layers"])
    for key, value in packed.items():
        if isinstance(value, dict):
            packed[key] = Int4WeightInt8ActTensor(**value, group_size=group_size)
    return packed


def _static_act_scale(key, input_scales):
    """The static activation scale of an FFN projection, else None."""
    parts = key.split(".")
    if input_scales is None or len(parts) != 5 or parts[2] != "mlp":
        return None
    return input_scales[_FFN_INPUTS[parts[3]]][int(parts[1])]


def _load_and_pack_nvfp4(src, config, input_scales):
    packed, pending = {}, defaultdict(dict)
    for key, weight in _iter_decoder_weights(src, config):
        if weight.ndim == 1:
            packed[key] = weight
            continue
        group, size = _nvfp4_group(key)
        pending[group][key] = weight
        if len(pending[group]) < size:
            continue
        parts = pending.pop(group)
        amax = torch.stack([part.abs().max() for part in parts.values()]).max()
        if not torch.isfinite(amax):
            raise ValueError(f"Nonfinite weight in {group}")
        global_scale = _nvfp4_global_scale(amax)
        for name, part in parts.items():
            codes, scales = _pack_nvfp4(part, global_scale)
            packed[name] = ExportableNVFP4Tensor(
                codes.view(torch.uint32),
                scales,
                # 1 / gs as torchao's per_tensor_amax_to_scale forms it, for
                # kernels that apply the global scale in an FP32 epilogue.
                amax.float() / _NVFP4_GLOBAL_SCALE_NUMERATOR,
                block_size=16,
                orig_dtype=torch.bfloat16,
                act_per_tensor_scale=_static_act_scale(name, input_scales),
                global_scale=global_scale.item(),
            )
    if pending:
        raise ValueError(f"Incomplete fused projections: {sorted(pending)}")
    return packed


@torch.no_grad()
def quantize_checkpoint(
    checkpoint_dir, output_dir, group_size=256, *, scheme="8da4w", input_scales=None
):
    """Write a state dict and params.json for the native text decoder.

    ``8da4w`` writes the default fused decoder. ``nvfp4`` writes unfused
    projections and, with ``input_scales`` (a JSON path, see
    ``_load_input_scales``), static FFN activation scales. The norm gains are
    the BF16 sums ``bf16(w + 1)`` (``w`` for ``output_norm``) of the BF16
    weights, held in FP32.
    """
    src, out = Path(checkpoint_dir), Path(output_dir)
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}")
    if scheme == "8da4w" and group_size not in GROUP_SIZES:
        raise ValueError(f"group_size must be one of {GROUP_SIZES}")
    if scheme != "nvfp4" and input_scales is not None:
        raise ValueError("input_scales requires the nvfp4 scheme")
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
    if scheme == "nvfp4":
        if input_scales is not None:
            input_scales = _load_input_scales(input_scales, config["num_hidden_layers"])
        packed = _load_and_pack_nvfp4(src, config, input_scales)
        params.update(fuse_qkv=False, fuse_gate_up=False)
    else:
        packed = _load_and_pack_weights(src, config, group_size)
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
    p.add_argument("--scheme", choices=SCHEMES, default="8da4w")
    p.add_argument(
        "--group-size",
        "--groupsize",
        type=int,
        choices=GROUP_SIZES,
        help="8da4w only (default 256)",
    )
    p.add_argument(
        "--input-scales",
        type=Path,
        help="nvfp4 only: JSON with per-layer static fc1/fc2 activation scales",
    )
    args = p.parse_args()
    if args.scheme != "8da4w" and args.group_size is not None:
        p.error("--group-size requires --scheme 8da4w")
    if args.scheme != "nvfp4" and args.input_scales is not None:
        p.error("--input-scales requires --scheme nvfp4")
    quantize_checkpoint(
        args.checkpoint_dir,
        args.output_dir,
        args.group_size or 256,
        scheme=args.scheme,
        input_scales=args.input_scales,
    )


if __name__ == "__main__":
    _main()
