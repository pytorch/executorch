# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Helpers shared by the solo and DFlash export paths."""

import importlib
import json
import math
import os

import torch
import torch.nn as nn

# CLI choice -> torch dtype for the activation compute path (and, for the MLX
# backend, the KV cache + unquantized weights/buffers).
ACTIVATION_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}
# KV storage: BF16 everywhere, or q4_gs32_zpf16 (off-graph) or nvfp4 (in-graph or
# off-graph; a DFlash target off-graph only) on the full-attention layers.
KV_CACHE_DTYPES = ("bf16", "q4_gs32_zpf16", "nvfp4")


def validate_video_vision_export(
    backend: str, use_offgraph_kv_cache: bool, max_vision_patches: int
) -> None:
    if backend not in ("mlx", "cuda") or not use_offgraph_kv_cache:
        raise ValueError(
            "Video vision export requires MLX or CUDA with an off-graph KV cache"
        )
    if max_vision_patches < 16:
        raise ValueError("Video vision export requires at least 16 vision patches")


def has_torchao_8da4w_weights(model: nn.Module) -> bool:
    if not isinstance(model, nn.Module):
        return False
    from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
        Int4WeightInt8ActTensor,
    )

    return any(
        isinstance(weight, Int4WeightInt8ActTensor) for weight in model.parameters()
    )


def check_nvfp4_prefill_output() -> None:
    """Refuse the FP32 NVFP4 prefill output policy (read as
    backends/cuda/triton/kernels/nvfp4_output.py reads it) for a model with
    NVFP4 weights over the off-graph KV cache."""
    if os.environ.get("ET_CUDA_NVFP4_PREFILL_OUTPUT", "input") == "fp32":
        raise ValueError(
            "ET_CUDA_NVFP4_PREFILL_OUTPUT=fp32 gives NVFP4 weights FP32 K/V "
            "and hidden taps in multi-row steps, which the off-graph KV cache "
            "and a DFlash draft do not take; unset it or set it to input"
        )


NVFP4_IN_GRAPH_VISION = (
    "NVFP4 weights export a --mmproj vision encoder only with "
    "--use-offgraph-kv-cache"
)


def check_loaded_nvfp4_export(
    model: nn.Module, backend: str, *, use_offgraph_kv_cache: bool, vision: bool
) -> None:
    """Refuse what a loaded CUDA model with NVFP4 weights cannot export with:
    a ``vision`` encoder with the in-graph cache, and the FP32 prefill output
    policy with the off-graph one."""
    if backend != "cuda" or not isinstance(model, nn.Module):
        return
    from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor
    from executorch.extension.llm.export.nvfp4 import ExportableNVFP4Tensor

    nvfp4 = (CudaNVFP4Tensor, ExportableNVFP4Tensor)
    if not any(isinstance(weight, nvfp4) for weight in model.parameters()):
        return
    if use_offgraph_kv_cache:
        check_nvfp4_prefill_output()
    elif vision:
        raise NotImplementedError(NVFP4_IN_GRAPH_VISION)


def is_nvfp4_torchao_checkpoint(checkpoint_dir: str) -> bool:
    """Whether ``checkpoint_dir`` holds an NVFP4 ``model.pt`` written by
    ``_quantize_ptq.py --scheme nvfp4`` (read memory-mapped, so the weights'
    data is not loaded)."""
    from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
        Int4WeightInt8ActTensor,
    )
    from executorch.extension.llm.export.nvfp4 import ExportableNVFP4Tensor

    path = os.path.join(checkpoint_dir, "model.pt")
    if not os.path.isfile(path):
        return False
    with torch.serialization.safe_globals(
        [Int4WeightInt8ActTensor, ExportableNVFP4Tensor]
    ):
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return isinstance(state, dict) and any(
        isinstance(value, ExportableNVFP4Tensor) for value in state.values()
    )


def validate_torchao_export(
    backend: str,
    activation_dtype: torch.dtype,
    *,
    use_offgraph_kv_cache: bool,
    nvfp4: bool = False,
    vision: bool = False,
    dflash: bool = False,
    kv_layout: str | None = None,
) -> None:
    """Check the supported serving configuration for a PTQ checkpoint: packed
    8da4w needs the off-graph KV cache; NVFP4 (``nvfp4``) also exports the CUDA
    text decoder with the in-graph cache, takes a ``vision`` encoder only with
    the off-graph cache, and is a ``dflash`` target only with the off-graph
    cache and the sequence ``kv_layout``."""
    scheme = "NVFP4" if nvfp4 else "8da4w"
    if not use_offgraph_kv_cache and not nvfp4:
        raise ValueError("TorchAO 8da4w export requires --use-offgraph-kv-cache")
    if activation_dtype != torch.bfloat16:
        raise ValueError(f"TorchAO {scheme} export requires bfloat16 activations")
    if nvfp4 and backend != "cuda":
        raise NotImplementedError("TorchAO NVFP4 export requires --backend cuda")
    if nvfp4 and dflash and not (use_offgraph_kv_cache and kv_layout == "sequence"):
        raise ValueError(
            "NVFP4 DFlash targets require --use-offgraph-kv-cache and "
            "--kv-layout sequence"
        )
    if nvfp4 and vision and not use_offgraph_kv_cache:
        raise NotImplementedError(NVFP4_IN_GRAPH_VISION)
    if backend not in ("cuda", "mlx"):
        raise NotImplementedError(
            f"TorchAO {scheme} PTE export for {backend} is not implemented"
        )


class _FusedRMSNormPackedLinear(torch.nn.Module):
    def __init__(self, norm_mod: torch.nn.Module, packed_mod: torch.nn.Module, op):
        super().__init__()
        if isinstance(norm_mod.weight, torch.nn.Parameter):
            self.weight = norm_mod.weight
        else:
            self.register_buffer("weight", norm_mod.weight)
        self.eps = float(norm_mod.eps)
        self.register_buffer("codes", packed_mod.codes)
        self.register_buffer("scale", packed_mod.scale)
        self.register_buffer("offset", packed_mod.offset)
        self._op = op

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.float32:
            x = x.bfloat16()
        return self._op(x, self.weight, self.eps, self.codes, self.scale, self.offset)


class _FusedSwiGLUPackedMLP(torch.nn.Module):
    def __init__(self, mlp: torch.nn.Module, op):
        super().__init__()
        self.norm = mlp.norm
        self.gate_up_proj = mlp.gate_up_proj
        self.down_proj = mlp.down_proj
        self._op = op

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.gate_up_proj(self.norm(x))
        if h.dtype == torch.float32:
            h = h.bfloat16()
        return self._op(
            h,
            self.down_proj.codes,
            self.down_proj.scale,
            self.down_proj.offset,
        )


def _is_fusable_rmsnorm_pair(norm_mod, linear_mod, packed_cls) -> bool:
    return (
        isinstance(linear_mod, packed_cls)
        and getattr(linear_mod, "bias", None) is None
        and norm_mod is not None
        and getattr(norm_mod, "weight", None) is not None
        and norm_mod.weight.dtype == torch.float32
        and getattr(norm_mod, "out_dtype", None) in (None, torch.bfloat16)
        and abs(float(norm_mod.eps) - 1e-5) < 1e-12
    )


def _is_fusable_swiglu_mlp(mlp, packed_cls) -> bool:
    return (
        mlp is not None
        and getattr(mlp, "fuse_gate_up", False)
        and getattr(mlp, "swiglu_fp32", False)
        and isinstance(getattr(mlp, "down_proj", None), packed_cls)
        and getattr(mlp.down_proj, "bias", None) is None
    )


def _fuse_helion_prologues(
    model, packed_cls, use_rms: bool, use_swi: bool, rms_op, swi_op
) -> tuple[int, int]:
    n_rms, n_swi = 0, 0
    for layer in getattr(model, "layers", ()):
        attn = getattr(layer, "self_attn", None)
        if (
            use_rms
            and attn is not None
            and getattr(attn, "fuse_qkv", False)
            and _is_fusable_rmsnorm_pair(
                getattr(attn, "qkv_proj_norm", None),
                getattr(attn, "qkv_proj", None),
                packed_cls,
            )
        ):
            attn.qkv_proj = _FusedRMSNormPackedLinear(
                attn.qkv_proj_norm, attn.qkv_proj, rms_op
            )
            attn.qkv_proj_norm = torch.nn.Identity()
            n_rms += 1
        mlp = getattr(layer, "mlp", None)
        if (
            use_rms
            and mlp is not None
            and getattr(mlp, "fuse_gate_up", False)
            and _is_fusable_rmsnorm_pair(
                getattr(mlp, "norm", None),
                getattr(mlp, "gate_up_proj", None),
                packed_cls,
            )
        ):
            mlp.gate_up_proj = _FusedRMSNormPackedLinear(
                mlp.norm, mlp.gate_up_proj, rms_op
            )
            mlp.norm = torch.nn.Identity()
            n_rms += 1
        if use_swi and _is_fusable_swiglu_mlp(mlp, packed_cls):
            layer.mlp = _FusedSwiGLUPackedMLP(mlp, swi_op)
            n_swi += 1
    return n_rms, n_swi


def transform_torchao_model_for_mlx(model) -> None:
    """Route the packed linears to ``mlx::packed_8da4w_linear``, or to its Helion
    lowering once ``packed_int4_linear_helion.load_kernels`` has run."""
    from executorch.backends.mlx.custom_kernel_ops.packed_int4_linear import (
        packed_8da4w_linear,
    )
    from executorch.backends.mlx.custom_kernel_ops.packed_int4_linear_helion import (
        kernels_loaded,
        packed_8da4w_linear_helion,
    )
    from executorch.examples.models.muse_glimmer.source_transformations.torchao_8da4w import (
        _PackedLinear,
        replace_8da4w_weights,
    )

    linear = packed_8da4w_linear_helion if kernels_loaded() else packed_8da4w_linear

    def mlx_linear(x, codes, scale, offset):
        # The eager decoder also accepts FP32 and rounds it to BF16 before A8.
        if x.dtype == torch.float32:
            x = x.bfloat16()
        return linear(x, codes, scale, offset)

    replace_8da4w_weights(model, packed_linear=mlx_linear, quantize_activations=False)

    if not kernels_loaded():
        return

    from executorch.backends.mlx.custom_kernel_ops.packed_int4_linear_helion import (
        has_fused_prologue,
        rmsnorm_packed_8da4w_linear_helion,
        swiglu_packed_8da4w_linear_helion,
    )

    n_rms, n_swi = _fuse_helion_prologues(
        model,
        _PackedLinear,
        has_fused_prologue("rmsnorm"),
        has_fused_prologue("swiglu"),
        rmsnorm_packed_8da4w_linear_helion,
        swiglu_packed_8da4w_linear_helion,
    )
    if n_rms or n_swi:
        print(
            f"[muse_glimmer mlx] Fused Helion 8da4w prologues: "
            f"{n_rms} RMSNorm->quant_i8, {n_swi} SwiGLU(gate_up)->quant_i8"
        )


#: The 8da4w Helion targets by the Metal device name of the GPU each is pinned
#: for, which is also the GPU that must capture it.
HELION_8DA4W_TARGETS = {
    "Apple M5 Max": "executorch.examples.models.muse_glimmer.helion_kernels.m5_max_8da4w",
    "Apple M4 Max": "executorch.examples.models.muse_glimmer.helion_kernels.m4_max_8da4w",
}
HELION_8DA4W_KERNELS_FILE = "helion_8da4w_kernels.json"


def add_torchao_helion_argument(parser, torchao_flag: str) -> None:
    parser.add_argument(
        "--torchao-helion-kernels",
        metavar="JSON|auto|TARGET[,...]",
        help=f"With {torchao_flag}: lower the packed linears to Helion kernels, for "
        "the GPU they were pinned for, where it has them. Pass one entry or a "
        "comma-separated pair (one NAX and one non-NAX) to embed both in a single "
        "program dispatched at runtime via DeviceHasNaxNode. A .json file embeds "
        "the kernels backends/mlx/helion/tools/generate_packed_int4_kernels.py "
        "wrote; 'auto' captures the target pinned for this GPU first, and a target "
        "module captures that one (both need the target's pinned Helion and an "
        f"MPS device, and write the kernels to {HELION_8DA4W_KERNELS_FILE} in "
        "--output-dir to reuse).",
    )


def helion_8da4w_target(value: str, gpu: str) -> str:
    """The target module ``--torchao-helion-kernels`` names: ``auto`` names the
    target pinned for the GPU whose Metal device name is ``gpu``. The capture
    checks the imported target's own pins (``check_capture``), whatever name
    it is given by."""
    if value != "auto":
        return value
    if gpu not in HELION_8DA4W_TARGETS:
        raise ValueError(
            f"no 8da4w Helion target is pinned for {gpu or 'this GPU'}; "
            "pass a kernels JSON or a target module"
        )
    return HELION_8DA4W_TARGETS[gpu]


def _load_torchao_helion_kernel_item(parser, item: str, output_dir: str):
    if item.endswith(".json") or os.path.isfile(item):
        with open(item) as f:
            return json.load(f)
    import mlx.core as mx
    from executorch.backends.mlx.helion.tools.generate_packed_int4_kernels import (
        check_capture,
        generate,
    )

    gpu = str(mx.device_info(mx.Device(mx.gpu)).get("device_name", ""))
    try:
        target = helion_8da4w_target(item, gpu)
    except ValueError as e:
        parser.error(f"--torchao-helion-kernels={item}: {e}")
    module = importlib.import_module(target)
    try:
        check_capture(module, gpu)
    except RuntimeError as e:
        parser.error(f"--torchao-helion-kernels={item}: {e}")
    print(f"Capturing the Helion 8da4w kernels of {target} on {gpu}...")
    kernels = generate(module)
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, HELION_8DA4W_KERNELS_FILE)
    with open(path, "w") as f:
        f.write(json.dumps(kernels, sort_keys=True))
    count = sum(len(v["exact"]) for v in kernels.values())
    print(f"  {count} pipelines for {len(kernels)} weight shapes, saved to {path}")
    return kernels


def load_torchao_helion_kernels(parser, args, torchao_dir) -> None:
    value = args.torchao_helion_kernels
    if value is None:
        return
    if args.backend != "mlx":
        parser.error("--torchao-helion-kernels needs --backend mlx.")
    if torchao_dir is None:
        parser.error("--torchao-helion-kernels needs a TorchAO 8da4w checkpoint.")
    from executorch.backends.mlx.custom_kernel_ops.packed_int4_linear_helion import (
        use_kernels,
    )

    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        parser.error("--torchao-helion-kernels must not be empty.")
    kernel_sets = [
        _load_torchao_helion_kernel_item(parser, item, args.output_dir)
        for item in items
    ]
    try:
        use_kernels(*kernel_sets)
    except ValueError as e:
        parser.error(f"--torchao-helion-kernels={value}: {e}")


def activation_dtype_for_cli(
    parser, args, *, torchao_flag=None, nvfp4=False, dflash=False
):
    default = "bfloat16" if torchao_flag or args.backend != "mlx" else "float16"
    dtype = ACTIVATION_DTYPES[args.activation_dtype or default]
    if torchao_flag:
        try:
            validate_torchao_export(
                args.backend,
                dtype,
                use_offgraph_kv_cache=args.use_offgraph_kv_cache,
                nvfp4=nvfp4,
                vision=args.mmproj is not None,
                dflash=dflash,
                kv_layout=args.kv_layout,
            )
        except (ValueError, NotImplementedError) as error:
            parser.error(f"{torchao_flag}: {error}")
    return dtype


def validate_kv_cache_dtype_cli(parser, args, *, dflash: bool = False) -> None:
    # Solo nvfp4 is checked by export_solo._validate_nvfp4_args: it also has an
    # in-graph NVFP4 KV cache.
    if args.kv_cache_dtype == "bf16" or (args.kv_cache_dtype == "nvfp4" and not dflash):
        return
    if args.backend != "cuda" or not args.use_offgraph_kv_cache:
        parser.error(
            f"--kv-cache-dtype {args.kv_cache_dtype} requires --backend cuda and "
            "--use-offgraph-kv-cache."
        )
    if args.kv_layout != "sequence":
        parser.error(
            f"--kv-cache-dtype {args.kv_cache_dtype} requires --kv-layout sequence."
        )


class BoundMethodForward:
    """Context manager: temporarily set ``model.forward`` to a bound method.

    All exported methods live on the SAME model instance, so exporting each with
    ``torch.export.export(model, ...)`` requires shadowing the class ``forward``
    with an instance-attribute bound method for the duration of the export. The
    model's class identity never changes, so every ExportedProgram shares
    identical mutable-buffer FQNs (``layers.X.self_attn.kv_cache.*``) and the
    CUDA backend can unify the prefill/decode KV-cache buffers at runtime.
    """

    def __init__(self, model: nn.Module, bound_method) -> None:
        self._model = model
        self._bound = bound_method

    def __enter__(self):
        self._model.forward = self._bound  # instance-attr shadows class method
        return self._model

    def __exit__(self, *exc):
        try:
            del self._model.forward
        except AttributeError:
            pass
        return False


def check_nvfp4_kv_columns(model: nn.Module) -> None:
    """``sdpa_varlen`` reads packed KV columns at 4-byte aligned strides, and
    an NVFP4 column holds ``head_dim / 2`` code and ``head_dim / 16`` scale
    bytes per KV head: head_dim 32 with an odd KV head count does not fit."""
    for i, layer in enumerate(model.layers):
        attn = layer.self_attn
        head = attn.head_dim // 2 + attn.head_dim // 16
        if not attn.is_sliding and attn.n_kv_heads * head % 4:
            raise ValueError(
                f"kv_cache_dtype='nvfp4' packs layer {i}'s K/V columns into "
                f"{attn.n_kv_heads * head} bytes ({attn.n_kv_heads} KV heads of "
                f"{head} bytes at head_dim {attn.head_dim}), but sdpa_varlen "
                "needs a multiple of 4; use the bf16 or q4_gs32_zpf16 cache"
            )


def mutable_buffer_metadata(model: nn.Module) -> str:
    """JSON list of per-session mutable KV-cache buffer FQNs.

    The serving worker (muse_glimmer_engine) reads this via the ``get_mutable_buffer_metadata``
    constant method to bind each session's own KV cache, so one loaded model can
    host multiple isolated conversations. Matches gemma4_31b's filter.
    """
    mutable = [name for name, _ in model.named_buffers() if ".kv_cache." in name]
    return json.dumps({"version": 1, "mutable_buffers": mutable})


def activation_dtype_tag(dtype: torch.dtype) -> str:
    """Canonical string tag recorded in the .pte as ``get_activation_dtype``."""
    return {
        torch.bfloat16: "bfloat16",
        torch.float16: "float16",
    }[dtype]


def sample_vision_inputs(
    pos_embed_table: torch.Tensor,
    vision_config,
    grid_side: int = 32,
    *,
    grid_width: int | None = None,
):
    """Build sample tensors with valid permutations and attention masks."""
    from executorch.examples.models.muse_glimmer.vision.precompute import (
        precompute_vision_inputs,
    )

    height = grid_side * vision_config.patch_size
    width = (grid_side if grid_width is None else grid_width) * vision_config.patch_size
    image = torch.zeros(3, height, width, dtype=torch.float32)
    inputs = precompute_vision_inputs(image, pos_embed_table, vision_config)
    return inputs.as_args()


def vision_sample_grid_side(max_patches: int, downsample_factor: int) -> int:
    side = min(32, math.isqrt(max_patches))
    side -= side % downsample_factor
    if side < downsample_factor:
        raise ValueError(
            "max_vision_patches must fit at least one downsampled patch group"
        )
    return side


def export_vision_encoder(
    vision_model: nn.Module,
    pos_embed_table: torch.Tensor,
    max_vision_patches: int,
):
    """Export ``vision_encoder`` with num_patches dynamic across all 9 inputs.

    The dynamic-shape spec is positional, so it must stay in step with the
    tensor order ``sample_vision_inputs`` produces.
    """
    from torch.export import Dim, export

    vis_cfg = vision_model.config
    enable_video = vis_cfg.enable_video
    if enable_video and vision_model.conv1_linear.weight.dtype == torch.float16:
        projection = vision_model.blocks[-1].mlp.c_proj
        if projection.weight.dtype != torch.float32:
            projection.weight = nn.Parameter(
                projection.weight.to(torch.float32),
                requires_grad=projection.weight.requires_grad,
            )
    group_size = vis_cfg.downsample_factor**2
    max_groups = max_vision_patches // group_size
    if enable_video and max_groups < 4:
        raise ValueError("Shared vision export requires at least four patch groups")
    sample_side = vision_sample_grid_side(max_vision_patches, vis_cfg.downsample_factor)
    sample_width = 2 * sample_side if 1 < max_groups < 4 else sample_side

    print(
        f"Exporting vision encoder (P in [{group_size}, {group_size * max_groups}])..."
    )
    vis_args = sample_vision_inputs(
        pos_embed_table,
        vis_cfg,
        grid_side=sample_side,
        grid_width=sample_width,
    )
    if enable_video:
        # Trace the four-sample axis to allow both video and singleton image plans.
        plan = vis_args[-1].expand(-1, -1, 4).contiguous()
        vis_args = (*vis_args[:-1], plan)
    num_patches = (
        group_size * Dim("vis_groups", min=1, max=max_groups)
        if max_groups > 1
        else None
    )
    # Shared dynamic num_patches across all vision inputs (masks use it on
    # both the query and key axes).
    plan_shape = {0: num_patches}
    if enable_video:
        plan_shape = {
            0: Dim("vision_tokens", min=1, max=max_groups),
            2: Dim("vision_pool_samples", min=1, max=4),
        }
    vis_dynamic = (
        {1: num_patches},  # patches [1,P,1176]
        {1: num_patches},  # pos_emb [1,P,1536]
        {0: num_patches},  # cos_2d [P,48]
        {0: num_patches},  # sin_2d [P,48]
        {0: num_patches},  # sparse_perm [P]
        {0: num_patches},  # inv_perm [P]
        {2: num_patches, 3: num_patches},  # global_mask [1,1,P,P]
        {2: num_patches, 3: num_patches},  # sparse_mask [1,1,P,P]
        plan_shape,  # pixel_perm [P] or [N, 4, K]
    )
    with torch.no_grad():
        return export(
            vision_model,
            vis_args,
            dynamic_shapes=vis_dynamic if num_patches is not None else None,
            strict=True,
        )


def save_pte(et_program, output_dir: str, pos_embed_table: torch.Tensor | None) -> None:
    """Write ``model.pte``, any ``.ptd`` tensor data, and the vision pos-embed table."""
    os.makedirs(output_dir, exist_ok=True)
    pte_path = os.path.join(output_dir, "model.pte")
    print(f"Saving to {pte_path}...")
    with open(pte_path, "wb") as f:
        et_program.write_to_file(f)
    print(f"  {os.path.getsize(pte_path) / 1024**2:.1f} MB")

    if et_program._tensor_data:
        et_program.write_tensor_data_to_file(output_dir)
        print(f"  Saved tensor data (.ptd) to {output_dir}/")

    if pos_embed_table is not None:
        # The 32x32 positional-embedding table is used by the runner for host
        # grid_sample interpolation. Written as raw float32 [pos_tokens, latent].
        pe_path = os.path.join(output_dir, "pos_embed.bin")
        pe = pos_embed_table.to(torch.float32).contiguous()
        with open(pe_path, "wb") as f:
            f.write(pe.numpy().tobytes())
        print(f"  Saved vision pos-embed table ({tuple(pe.shape)} f32) to {pe_path}")
