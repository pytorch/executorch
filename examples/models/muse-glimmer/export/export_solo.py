# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export a Muse Glimmer target checkpoint to ExecuTorch.

Supports GGUF, consolidated BF16, atomic safetensors, TorchAO 8da4w or NVFP4
PTQ, and MLX-affine inputs. Vision exports add ``vision_encoder`` and write
``pos_embed.bin``.

``--use-offgraph-kv-cache`` keeps the KV cache out of the program and exports
the batching runtime's contract. On MLX that is the selected-logits decoder. On
CUDA it is the artifact CudaExecutor (backends/cuda/batching) drives: the text
forwards plus, with ``--mmproj``, ``vision_encoder``/``embed_text``/
``forward_from_embeddings``; without the flag CUDA keeps its in-graph prefill
and decode methods:

- ``forward_{N}`` for each N in ``--forward-sizes`` (default 1, 2, 4, ..., 64):
  T = K = N, static, each captured into a CUDA graph at runtime, its quantized
  linears traced through the smallest QuantizedGemmFamily bucket holding N.
- ``forward_others``: T in [max N, ``--max-step-tokens``], dynamic.
- ``sample`` / ``sample_argmax`` (extension/llm/batching/sampler.py), so logits
  stay on the device; ``sample`` applies top-k, then top-p over the top-k
  distribution. ``--logits`` returns the logits to the host instead.

Every sequence of a batch shares one pool of ``--max-cells`` per-token cells.
The sizes stop at 64, the widest quantized GEMM bucket: above it the quantized
linears take dequant + matmul, which ``forward_others`` runs unpadded.
"""

import argparse
import gc
import json
import logging
import types
import warnings

import torch
import torch.nn as nn
from executorch.examples.models.muse_glimmer.export import common
from executorch.examples.models.muse_glimmer.model.model import (
    materialize_runtime_buffers,
    MuseGlimmerConfig,
    MuseGlimmerModel,
    RMSNormNoWeight,
)

# Smallest CUDA chunk that runs the dynamic ``prefill`` method (shorter tails
# fall back to the static ``decode`` method).
_CUDA_MIN_PREFILL_CHUNK = 5


# Input formats share the loading and backend-packing pipeline in
# ``checkpoint_loader``.


def load_prequantized_model(
    prequantized_dir: str,
    max_seq_len: int | None = 16384,
    backend: str = "cuda",
    activation_dtype: torch.dtype = torch.bfloat16,
    *,
    defer_runtime_buffers: bool = False,
) -> tuple[MuseGlimmerModel, MuseGlimmerConfig]:
    """Load an atomic quantized checkpoint and pack for the target backend."""
    from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
        load_prequantized_model as _load_prequantized_model,
    )

    return _load_prequantized_model(
        prequantized_dir,
        max_seq_len,
        backend,
        activation_dtype,
        defer_runtime_buffers=defer_runtime_buffers,
    )


def load_and_quantize(
    checkpoint_dir: str,
    recipe_name: str,
    max_seq_len: int | None = 16384,
    backend: str = "cuda",
    activation_dtype: torch.dtype = torch.bfloat16,
    *,
    defer_runtime_buffers: bool = False,
) -> tuple[MuseGlimmerModel, MuseGlimmerConfig]:
    """Load bf16 checkpoint, quantize, pack — one shot."""
    from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
        load_and_quantize as _load_and_quantize,
    )
    from executorch.examples.models.muse_glimmer.loaders.quantize_and_save import (
        build_recipes,
    )

    recipe = build_recipes()[recipe_name]
    return _load_and_quantize(
        checkpoint_dir,
        recipe,
        max_seq_len,
        backend,
        activation_dtype,
        defer_runtime_buffers=defer_runtime_buffers,
    )


# Backend dispatch helpers


_SUPPORTED_BACKENDS = ("cuda", "mlx")


# Export + lower


def _check_kv_cache_dtype(
    kv_cache_dtype: str, backend: str, use_offgraph_kv_cache: bool, use_turboquant: bool
) -> None:
    if kv_cache_dtype not in common.KV_CACHE_DTYPES:
        raise ValueError(
            f"kv_cache_dtype must be one of {common.KV_CACHE_DTYPES}, got {kv_cache_dtype!r}"
        )
    if kv_cache_dtype == "nvfp4" and (backend != "cuda" or use_turboquant):
        raise ValueError("The NVFP4 KV cache requires CUDA without TurboQuant")
    if kv_cache_dtype == "q4_gs32_zpf16" and not (
        backend == "cuda" and use_offgraph_kv_cache
    ):
        raise ValueError(
            f"the {kv_cache_dtype} KV cache requires the CUDA off-graph KV cache"
        )


def export_and_lower(  # noqa: C901
    model: MuseGlimmerModel,
    config: MuseGlimmerConfig,
    output_dir: str,
    backend: str = "cuda",
    sample: bool = True,
    use_turboquant: bool = False,
    use_offgraph_kv_cache: bool = False,
    activation_dtype: torch.dtype = torch.bfloat16,
    max_prefill_chunk: int = 512,
    vision_model: nn.Module | None = None,
    pos_embed_table: torch.Tensor | None = None,
    max_vision_patches: int = 16384,
    vision_fp32_mm: str = "none",
    forward_sizes=None,
    max_step_tokens: int = 4096,
    max_cells: int = 65536,
    kv_layout: str = "cell",
    max_kv_seqs: int = 4,
    kv_cache_dtype: str = "bf16",
    nvfp4_attn_act: str | None = None,
    helion_attention: bool = False,
    helion_q4_gemm: bool = False,
    helion_capability: tuple[int, int] | None = None,
    min_glibc_version: str | None = None,
) -> None:
    common.check_min_glibc_version(backend, min_glibc_version)
    if helion_q4_gemm and not helion_attention:
        raise ValueError(_HELION_Q4_GEMM_ERROR)
    if helion_capability is not None and not helion_attention:
        raise ValueError(_HELION_CAPABILITY_ERROR)
    if helion_attention and not (backend == "cuda" and use_offgraph_kv_cache):
        raise ValueError("helion_attention requires the CUDA off-graph KV cache")
    if helion_attention and kv_layout != "sequence":
        raise ValueError(_HELION_ATTENTION_LAYOUT_ERROR)
    if use_offgraph_kv_cache and use_turboquant:
        raise ValueError("off-graph KV cache and TurboQuant are mutually exclusive")
    if vision_model is not None and vision_model.config.enable_video:
        common.validate_video_vision_export(
            backend, use_offgraph_kv_cache, max_vision_patches
        )
    _check_kv_cache_dtype(
        kv_cache_dtype, backend, use_offgraph_kv_cache, use_turboquant
    )
    if backend == "mlx" and use_offgraph_kv_cache:
        if activation_dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(
                "off-graph MLX export requires float16 or bfloat16 activations"
            )
        if not 1 <= max_prefill_chunk <= config.max_seq_len:
            raise ValueError("max_prefill_chunk must be within [1, max_seq_len]")
    if config.fp32_norm_gains and activation_dtype != torch.bfloat16:
        raise ValueError(
            "A checkpoint with FP32 norm gains requires bfloat16 activations"
        )
    torchao_checkpoint = common.has_torchao_8da4w_weights(model)
    if torchao_checkpoint:
        common.validate_torchao_export(
            backend,
            activation_dtype,
            use_offgraph_kv_cache=use_offgraph_kv_cache,
        )
    common.check_loaded_nvfp4_export(
        model,
        backend,
        use_offgraph_kv_cache=use_offgraph_kv_cache,
        vision=vision_model is not None,
    )
    apply_nvfp4_attn_act(model, backend, nvfp4_attn_act)
    if backend == "cuda" and use_offgraph_kv_cache:
        if vision_fp32_mm != "none":
            raise ValueError("CUDA batching does not support vision_fp32_mm")
        export_cuda_batching(
            model,
            config,
            output_dir,
            max_step_tokens=max_step_tokens,
            max_cells=max_cells,
            forward_sizes=forward_sizes or DEFAULT_FORWARD_SIZES,
            device_sampling=sample,
            kv_layout=kv_layout,
            max_kv_seqs=max_kv_seqs,
            kv_cache_dtype=kv_cache_dtype,
            helion_attention=helion_attention,
            helion_q4_gemm=helion_q4_gemm,
            helion_capability=helion_capability,
            vision_model=vision_model,
            pos_embed_table=pos_embed_table,
            max_vision_patches=max_vision_patches,
            min_glibc_version=min_glibc_version,
        )
    elif backend == "cuda":
        _export_cuda(
            model,
            config,
            output_dir,
            sample=sample,
            use_turboquant=use_turboquant,
            vision_model=vision_model,
            pos_embed_table=pos_embed_table,
            max_vision_patches=max_vision_patches,
            vision_fp32_mm=vision_fp32_mm,
            kv_cache_dtype=kv_cache_dtype,
            min_glibc_version=min_glibc_version,
        )
    elif backend == "mlx":
        _export_mlx(
            model,
            config,
            output_dir,
            activation_dtype=activation_dtype,
            max_prefill_chunk=max_prefill_chunk,
            use_offgraph_kv_cache=use_offgraph_kv_cache,
            vision_model=vision_model,
            pos_embed_table=pos_embed_table,
            max_vision_patches=max_vision_patches,
            torchao_checkpoint=torchao_checkpoint,
        )
    else:
        raise ValueError(
            f"Unsupported backend: {backend!r}. Supported: {_SUPPORTED_BACKENDS}."
        )


def _solo_constant_methods(
    *,
    config: MuseGlimmerConfig,
    max_prefill: int,
    activation_dtype: torch.dtype,
    mutable_buffer_metadata: str | None,
    has_vision: bool,
    max_vision_patches: int,
    use_offgraph_kv_cache: bool = False,
    vision_pos_emb_ij: bool = False,
) -> dict[str, object]:
    """Constant methods baked into the .pte and read back by the runners.

    ``use_kv_cache`` / ``use_sdpa_with_kv_cache`` / ``enable_dynamic_shape`` /
    ``get_vocab_size`` are the standard ExecuTorch LLM metadata keys read by
    ``llm::get_llm_metadata``; the rest are muse_glimmer-specific. CUDA additionally
    sets ``get_min_prefill_chunk``, since only it has a separate static
    ``decode`` method for short prefill tails.
    """
    constant_methods: dict[str, object] = {
        "get_max_seq_len": config.max_seq_len,
        "get_vocab_size": config.vocab_size,
        "get_max_prefill_chunk": max_prefill,
        "use_kv_cache": True,
        "use_sdpa_with_kv_cache": False,
        "enable_dynamic_shape": True,
        "has_vision_encoder": bool(has_vision),
    }
    if use_offgraph_kv_cache:
        from executorch.extension.llm.export.model_metadata import (
            write_activation_dtype,
            write_cache_geometry,
            write_logits_to_keep_mode,
            write_max_context_len,
            write_max_seq_len,
        )

        dtype_names = {torch.float16: "fp16", torch.bfloat16: "bf16"}
        constant_methods.update(write_activation_dtype(dtype_names[activation_dtype]))
        constant_methods.update(write_max_context_len(config.max_seq_len))
        constant_methods.update(write_max_seq_len(max_prefill))
        constant_methods.update(write_logits_to_keep_mode("selected"))
        constant_methods.update(
            write_cache_geometry(
                [config.n_kv_heads] * config.n_layers,
                [config.head_dim] * config.n_layers,
                [config.layer_window_size(i) for i in range(config.n_layers)],
            )
        )
    else:
        constant_methods["get_activation_dtype"] = common.activation_dtype_tag(
            activation_dtype
        )
        if mutable_buffer_metadata is not None:
            constant_methods["get_mutable_buffer_metadata"] = mutable_buffer_metadata
    if has_vision:
        constant_methods["get_vision_hidden_size"] = config.dim
        constant_methods["get_max_vision_patches"] = int(max_vision_patches)
        # Absent means the legacy xy position grid, so older exports keep it.
        if vision_pos_emb_ij:
            constant_methods["get_vision_pos_emb_ij"] = True
    return constant_methods


# CUDA batching export (--use-offgraph-kv-cache), over a cell-layout KV cache.

# Read by CudaExecutor: the cell pool's size, which fixes its step buffers.
MAX_CELLS_METHOD = "get_offgraph_kv_max_cells"
# Read by CudaExecutor for the declared sequence owner limit.
MAX_KV_SEQS_METHOD = "get_offgraph_kv_max_seqs"
# Read by MuseGlimmerCudaDFlashExecutor for the draft's own sequence columns,
# mirroring kMaxSeqs in runtime/cuda_dflash_executor.h.
DRAFT_MAX_KV_SEQS_METHOD = "get_draft_offgraph_kv_max_seqs"
KV_LAYOUTS = ("cell", "sequence")
# Static methods by default: powers of two up to the widest GEMM bucket.
DEFAULT_FORWARD_SIZES = (1, 2, 4, 8, 16, 32, 64)
# The device samplers' widest call: one row per resident session, and the cell
# cache holds at most 64 sequences.
MAX_SAMPLE_ROWS = 64
# The device samplers trace, and so autotune, at 2 rows: the narrowest width a
# dynamic size traces at (a size-1 example specializes), near what most decode
# steps sample.
SAMPLE_TUNE_ROWS = 2
SAMPLE_METHOD = "sample"
ARGMAX_METHOD = "sample_argmax"


def step_width_spec(method: str) -> bytes:
    """``delegate_input:dim`` of input_pos[T], the step's token count.

    Every forward method's delegate keeps the exported (tokens, input_pos,
    logits_to_keep) input order. The CUDA backend's CheckOffGraphKVStepWidthPass
    fails the export if this is wrong.
    """
    return b"1:0"


# Image prompts reach the batching cache through this method.
EMBEDDINGS_METHOD = "forward_from_embeddings"
# forward_others with its prefill attention on Helion's SM120 BF16-KV attention
# plan (--helion-attention); the CUDA worker runs it in place of forward_others
# unless ET_CUDA_ENABLE_HELION_ATTENTION turns it off (0, false, off or no;
# backends/cuda/batching/cuda_executor.h).
HELION_ATTENTION_METHOD = "forward_others_helion"
# The compute capability (major * 10 + minor) HELION_ATTENTION_METHOD's CuTe
# kernels were compiled for: the CUDA worker runs that method only on a device
# of that capability (backends/cuda/batching/cuda_executor.h).
HELION_ATTENTION_CAPABILITY_METHOD = "get_helion_attention_capability"
# The swap serves the sdpa_varlen calls the off-graph KV cache lowers attention
# to in its sequence layout; a cell-layout program has none to swap.
_HELION_Q4_GEMM_ERROR = (
    "helion_q4_gemm swaps the q4_zpf16_a8 prefill GEMMs of the Helion prefill "
    "method only: it needs helion_attention (--helion-q4-gemm implies "
    "--helion-attention)"
)
_HELION_CAPABILITY_ERROR = (
    "helion_capability names the GPU the Helion prefill method's kernels are for: "
    "it needs helion_attention"
)
_HELION_ATTENTION_LAYOUT_ERROR = (
    "helion_attention requires kv_layout='sequence' (--kv-layout sequence): the "
    "Helion attention swap serves the sequence layout's attention, and a "
    "cell-layout program's forward_others_helion would swap nothing"
)


def step_forward(
    model: MuseGlimmerModel,
    tokens: torch.Tensor,
    input_pos: torch.Tensor,
    logits_to_keep: torch.Tensor,
) -> torch.Tensor:
    """Logits for the selected tokens of one packed step: [K, vocab] float32.

    The whole step runs through the decoder so every token's K/V reaches the
    cache; only the rows the batch samples from go through the LM head.
    """
    return embeddings_step_forward(
        model, model.embed_text(tokens), input_pos, logits_to_keep
    )


def embeddings_step_forward(
    model: MuseGlimmerModel,
    x: torch.Tensor,
    input_pos: torch.Tensor,
    logits_to_keep: torch.Tensor,
) -> torch.Tensor:
    """``step_forward`` from decoder inputs [1, T, dim], e.g. spliced images."""
    taps = None
    if hasattr(model, "_dflash_target_layer_ids"):
        sliding_mask, global_mask = model._build_masks(input_pos)
        if model.config.residual_fp32:
            x = x.float()
        tapped = []
        for i, layer in enumerate(model.layers):
            if i in model._dflash_target_layer_ids:
                tapped.append(x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16))
            x = layer(x, input_pos, sliding_mask, global_mask)
        taps = torch.cat(tapped, dim=-1)
    else:
        x = model._run_blocks(x, input_pos)
    x = model.output_norm(x[:, logits_to_keep, :])
    logits = model._soft_cap(model.lm_head(x))[0]
    return logits if taps is None else (logits, taps)


def add_kv_layout_arguments(parser) -> None:
    parser.add_argument(
        "--kv-layout",
        choices=KV_LAYOUTS,
        default="cell",
        help="CUDA with --use-offgraph-kv-cache: cell shares one pool of "
        "--max-cells among every sequence; sequence keeps --max-kv-seqs private "
        "histories of up to --max-seq-len each, as MLX batching does.",
    )
    parser.add_argument(
        "--max-kv-seqs",
        type=int,
        default=4,
        help="CUDA with --kv-layout sequence: sequences resident at once.",
    )


def batched_sequence_manifest(
    sequence_manifest: str,
    max_seqs: int,
    causal: bool = True,
    context_window: bool = False,
    symmetric_window: bool = False,
) -> str:
    """The batched-sequence lowering manifest: one column per sequence."""
    from executorch.backends.cuda.passes.lower_offgraph_kv import (
        batched_sequence_max_segments,
    )

    manifest = json.loads(sequence_manifest)
    manifest["layout"] = "batched-sequence"
    manifest["max_seqs"] = max_seqs
    manifest["max_segments"] = batched_sequence_max_segments(max_seqs)
    manifest["causal"] = causal
    if context_window:
        manifest["context_window"] = True
    if symmetric_window:
        manifest["symmetric_window"] = True
    return json.dumps(manifest, sort_keys=True, separators=(",", ":"))


def cell_manifest(sequence_manifest: str, max_cells: int) -> str:
    """The cell-layout lowering manifest for the model's off-graph layers."""
    manifest = json.loads(sequence_manifest)
    manifest["layout"] = "cell"
    manifest["max_cells"] = max_cells
    return json.dumps(manifest, sort_keys=True, separators=(",", ":"))


def sampler_programs(vocab_size: int, max_rows: int = MAX_SAMPLE_ROWS):
    """The device samplers, over up to ``max_rows`` float32 logits rows."""
    from executorch.examples.models.muse_glimmer.model.dflash_token_sampler import (
        TOP_K_THEN_TOP_P,
    )
    from executorch.extension.llm.batching.sampler import (
        BatchArgmax,
        BatchSampler,
        NUM_PARAMS,
    )
    from torch.export import Dim, export

    rows = Dim("sample_rows", min=1, max=max_rows)
    tune_rows = min(SAMPLE_TUNE_ROWS, max_rows)
    logits = torch.zeros(tune_rows, vocab_size)
    params = torch.zeros(tune_rows, NUM_PARAMS)
    keys = torch.zeros(tune_rows, 2, dtype=torch.long)
    return {
        SAMPLE_METHOD: export(
            BatchSampler(top_k_then_top_p=TOP_K_THEN_TOP_P),
            (logits, params, keys),
            dynamic_shapes=({0: rows}, {0: rows}, {0: rows}),
            strict=True,
        ),
        ARGMAX_METHOD: export(
            BatchArgmax(), (logits,), dynamic_shapes=({0: rows},), strict=True
        ),
    }


def device_residency(
    forward_methods, device_sampling: bool, samplers=(), device_inputs=()
):
    """Per-method ``PropagateDeviceConfig`` for ``to_executorch``.

    With device sampling the forwards keep their logits in device memory, and
    the samplers consume them there without a host round trip. Forwards named
    in ``device_inputs``, such as the DFlash drafts that read the target's
    hidden states, also take their inputs from device memory.
    """
    from executorch.exir.passes.propagate_device_config import PropagateDeviceConfig

    device = {
        name: PropagateDeviceConfig(
            skip_d2h_for_method_outputs=device_sampling,
            skip_h2d_for_method_inputs=device_sampling and name in device_inputs,
        )
        for name in forward_methods
    }
    if device_sampling:
        for name in (SAMPLE_METHOD, ARGMAX_METHOD, *samplers):
            device[name] = PropagateDeviceConfig(skip_h2d_for_method_inputs=True)
    return device


# Keep target and draft assembly under one shared-weight collector.
def export_cuda_batching(  # noqa: C901
    model: MuseGlimmerModel,
    config: MuseGlimmerConfig,
    output_dir: str,
    max_step_tokens: int,
    max_cells: int,
    forward_sizes=DEFAULT_FORWARD_SIZES,
    device_sampling: bool = True,
    *,
    dflash_draft: nn.Module | None = None,
    max_draft_owners: int = 4,
    draft_max_cells: int | None = None,
    vision_model: nn.Module | None = None,
    pos_embed_table: torch.Tensor | None = None,
    max_vision_patches: int = 16384,
    kv_layout: str = "cell",
    max_kv_seqs: int = 4,
    kv_cache_dtype: str = "bf16",
    helion_attention: bool = False,
    helion_q4_gemm: bool = False,
    helion_capability: tuple[int, int] | None = None,
    min_glibc_version: str | None = None,
):
    """Exports the forward methods and writes the artifact.

    ``kv_layout`` picks the KV cache the program addresses: ``cell`` shares
    one pool of ``max_cells`` cells among every sequence, ``sequence`` keeps
    ``max_kv_seqs`` private histories of up to ``config.max_seq_len`` each.
    ``kv_cache_dtype="q4_gs32_zpf16"`` stores the full-attention layers' K/V as
    q4_gs32_zpf16 rows (the sliding-window layers keep BF16), in the sequence
    layout only. ``kv_cache_dtype="nvfp4"`` stores them as NVFP4 rows
    (``nvfp4_kv.py``; the sliding-window layers keep BF16), in the sequence
    layout only. Either applies to the target: a DFlash draft keeps its own
    BF16 cache.

    ``helion_attention`` also exports ``HELION_ATTENTION_METHOD``,
    ``forward_others`` with the CUDA backend's attention swap on (ON,
    strict: an SM120 export GPU and a Helion with the plan), and keeps the swap
    off on every other method; the worker picks one of the two at run time.
    ``helion_q4_gemm`` (with ``helion_attention``) also swaps that method's
    q4_zpf16_a8 prefill GEMMs for Helion's kernels (``q4_zpf16_a8_swap``), and
    only that method's: ``forward_others`` keeps the Triton ops, so the run-time
    capability check covers both swaps. ``helion_capability`` (major, minor)
    records that capability as the method's and turns its swaps on only on an
    export GPU of it: exported elsewhere the method compiles the default kernels,
    and the worker, on that GPU, runs ``forward_others``. Exports of one model on
    two GPUs with the same ``helion_capability`` are one program, which
    ``backends/cuda/merge_ptes.py`` merges into one .pte with each GPU's
    libraries: Helion's kernels on a GPU of that capability, the default ones on
    the other.

    With ``vision_model`` the token forwards are unchanged, and image prompts run
    through three more methods: ``vision_encoder``, ``embed_text`` and a dynamic
    ``forward_from_embeddings`` over the same cache and weights.

    Returns the ExecutorchProgramManager so callers can inspect it.
    """
    from executorch.examples.models.muse_glimmer.model.vision_tower import (
        MuseGlimmerVisionEncoder,
    )
    from executorch.exir import (
        EdgeCompileConfig,
        ExecutorchBackendConfig,
        to_edge_transform_and_lower,
    )
    from executorch.exir.backend.compile_spec_schema import CompileSpec
    from executorch.exir.passes import MemoryPlanningPass
    from executorch.extension.llm.export.model_metadata import (
        write_logits_to_keep_mode,
        write_max_context_len,
        write_offgraph_kv_formats,
    )
    from torch.export import Dim, export

    if kv_layout not in KV_LAYOUTS:
        raise ValueError(f"kv_layout must be one of {KV_LAYOUTS}, got {kv_layout!r}")
    sequence_layout = kv_layout == "sequence"
    if helion_attention and not sequence_layout:
        raise ValueError(_HELION_ATTENTION_LAYOUT_ERROR)
    if helion_q4_gemm and not helion_attention:
        raise ValueError(_HELION_Q4_GEMM_ERROR)
    if helion_capability is not None and not helion_attention:
        raise ValueError(_HELION_CAPABILITY_ERROR)
    if sequence_layout and max_kv_seqs <= 0:
        raise ValueError("the sequence layout needs max_kv_seqs > 0")
    if kv_cache_dtype not in common.KV_CACHE_DTYPES:
        raise ValueError(
            f"kv_cache_dtype must be one of {common.KV_CACHE_DTYPES}, got {kv_cache_dtype!r}"
        )
    if not sequence_layout:
        if kv_cache_dtype == "q4_gs32_zpf16":
            # The cell layout gives every layer the whole pool, so the BF16
            # sliding-window layers would keep every token too.
            raise ValueError(
                "the q4_gs32_zpf16 KV cache needs kv_layout='sequence': the cell "
                "layout keeps the full history of the BF16 sliding-window layers too"
            )
        if kv_cache_dtype == "nvfp4":
            raise NotImplementedError(
                "NVFP4 off-graph KV is implemented only for kv_layout='sequence' "
                f"(batched-sequence), not {kv_layout!r}"
            )

    # The CUDA cache helpers import Triton. Check the model before loading them.
    if kv_cache_dtype == "q4_gs32_zpf16":
        for layer in model.layers:
            attn = layer.self_attn
            if not attn.is_sliding and attn.use_rope:
                raise ValueError(
                    "The q4_gs32_zpf16 KV cache requires NoPE full-attention layers"
                )
    elif kv_cache_dtype == "nvfp4":
        for layer in model.layers:
            attn = layer.self_attn
            if not attn.is_sliding and not isinstance(attn.k_norm, RMSNormNoWeight):
                raise ValueError("The NVFP4 KV cache requires the gainless QK norm")
        common.check_nvfp4_kv_columns(model)

    has_vision = vision_model is not None and pos_embed_table is not None
    if (vision_model is None) != (pos_embed_table is None):
        raise ValueError("vision_model and pos_embed_table must be given together")
    if has_vision and isinstance(vision_model, MuseGlimmerVisionEncoder):
        # The loaded weight, which assign_state_dict does not check against
        # the Linear's declared out_features.
        width = vision_model.vision_proj.weight.shape[0]
        if width != config.dim:
            raise ValueError(
                f"the vision projection outputs {width} features, but the "
                f"decoder's dim is {config.dim}"
            )
    vision_pos_emb_ij = has_vision and vision_model.config.pos_emb_ij

    forward_sizes = tuple(sorted({int(n) for n in forward_sizes}))
    widest_static = forward_sizes[-1] if forward_sizes else 0
    if not forward_sizes or forward_sizes[0] != 1:
        raise ValueError(f"forward_sizes must include 1, got {forward_sizes}")
    # forward_others is dynamic from the widest static size, and its linears
    # trace from five tokens.
    if widest_static < _CUDA_MIN_PREFILL_CHUNK - 1:
        raise ValueError(
            f"the widest forward size must be at least {_CUDA_MIN_PREFILL_CHUNK - 1}, "
            f"got {widest_static}"
        )
    if not (
        widest_static < max_step_tokens
        and (sequence_layout or max_step_tokens < max_cells)
    ):
        bound = config.max_seq_len if sequence_layout else max_cells
        raise ValueError(
            f"max_step_tokens must be in ({widest_static}, {bound}), "
            f"got {max_step_tokens}"
        )
    if max_step_tokens >= config.max_seq_len:
        raise ValueError("max_step_tokens must be below the model's context")

    # Validate inputs before importing GPU modules that require Triton.
    import executorch.backends.cuda.quantize_op_dispatch  # noqa: F401
    import torch._inductor.config as inductor_config
    from executorch.backends.cuda.cuda_backend import CudaBackend
    from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
    from executorch.backends.cuda.passes.lower_offgraph_kv import (
        OFFGRAPH_KV_COMPILE_SPEC,
        offgraph_kv_layer_dtypes,
        OFFGRAPH_KV_STEP_WIDTH_COMPILE_SPEC,
        parse_offgraph_kv_manifest,
    )
    from executorch.examples.models.muse_glimmer.source_transformations.cuda import (
        enable_offgraph_kv_cache,
        nvfp4_kv_layer_dtypes,
        offgraph_kv_cache_geometry,
        q4_gs32_zpf16_kv_layer_dtypes,
        replace_8da4w_weights_for_cuda,
    )
    from executorch.examples.models.muse_glimmer.source_transformations.nvfp4 import (
        install_nvfp4_gate_up_epilogues,
    )

    # The Helion method's swaps: on, unless helion_capability names another GPU
    # than the export GPU.
    helion_swaps = helion_attention
    if helion_capability is not None:
        from executorch.backends.cuda.helion import helion_attention_swap

        export_gpu = helion_attention_swap.plan_capability()
        helion_swaps = export_gpu == tuple(helion_capability)
        if not helion_swaps:
            print(
                f"{HELION_ATTENTION_METHOD}: the default kernels (Helion's are for "
                f"compute capability {helion_capability[0]}.{helion_capability[1]}, "
                f"the export GPU's plan capability is {export_gpu})"
            )

    layer_kv_dtypes = None
    if kv_cache_dtype == "q4_gs32_zpf16":
        layer_kv_dtypes = q4_gs32_zpf16_kv_layer_dtypes(model)
    elif kv_cache_dtype == "nvfp4":
        layer_kv_dtypes = nvfp4_kv_layer_dtypes(model)

    inductor_config.coordinate_descent_tuning = False
    inductor_config.aot_inductor.compile_wrapper_opt_level = "O0"
    # The PCH path shells out to `openssl sha512` and is flaky; it is only a
    # compile-time optimization.
    inductor_config.aot_inductor.precompile_headers = False
    if hasattr(inductor_config, "cpp_cache_precompile_headers"):
        inductor_config.cpp_cache_precompile_headers = False

    if common.has_torchao_8da4w_weights(model):
        # Draft export captures the target's embedding and head by reference.
        # torchao's packed MLPs hold no NVFP4 weights.
        replace_8da4w_weights_for_cuda(model)
        nvfp4_epilogues = 0
    else:
        nvfp4_epilogues = install_nvfp4_gate_up_epilogues(model)
    if nvfp4_epilogues:
        print(
            f"[muse_glimmer cuda batching] NVFP4 gate/up epilogues: {nvfp4_epilogues}"
        )
    if dflash_draft is not None:
        from executorch.examples.models.muse_glimmer.export.export_dflash import (
            prepare_cuda_packed_draft,
        )

        draft_programs, draft_manifest, draft_metadata = prepare_cuda_packed_draft(
            model,
            config,
            dflash_draft,
            max_step_tokens=max_step_tokens,
            max_cells=max_cells if draft_max_cells is None else draft_max_cells,
            max_owners=max_draft_owners,
            kv_layout=kv_layout,
            max_kv_seqs=max_kv_seqs,
        )

    single_manifest = enable_offgraph_kv_cache(model, max_step_tokens, layer_kv_dtypes)
    manifest = (
        batched_sequence_manifest(single_manifest, max_kv_seqs)
        if sequence_layout
        else cell_manifest(single_manifest, max_cells)
    )
    if dflash_draft is not None:
        # Deferred checkpoints still need scalar/RoPE buffers, after KV removal.
        materialize_runtime_buffers(model, dtype=torch.bfloat16)
    geometry = offgraph_kv_cache_geometry(model)

    # The selected logits feed the device samplers, which take at most
    # MAX_SAMPLE_ROWS rows, so a step never selects more. Bounding the selector
    # there instead of at the step width keeps the memory-planned FP32 logits
    # output at MAX_SAMPLE_ROWS * vocab rather than max_step_tokens * vocab.
    max_selected_rows = min(max_step_tokens, MAX_SAMPLE_ROWS)
    example_rows = _CUDA_MIN_PREFILL_CHUNK if sequence_layout else max_selected_rows
    width = Dim(
        "width", min=max(widest_static, _CUDA_MIN_PREFILL_CHUNK), max=max_step_tokens
    )
    rows = Dim("rows", min=_CUDA_MIN_PREFILL_CHUNK, max=max_selected_rows)
    programs = {}
    with (
        common.BoundMethodForward(model, types.MethodType(step_forward, model)),
        torch.no_grad(),
    ):
        for n in forward_sizes:
            print(f"Exporting forward_{n} (T={n})...")
            programs[f"forward_{n}"] = export(
                model,
                (
                    torch.zeros((1, n), dtype=torch.long),
                    torch.arange(n, dtype=torch.long),
                    torch.zeros(n, dtype=torch.long),
                ),
                strict=True,
            )
        print(
            f"Exporting forward_others (T in [{max(widest_static, _CUDA_MIN_PREFILL_CHUNK)}, "
            f"{max_step_tokens}])..."
        )
        for name in ["forward_others"] + (
            [HELION_ATTENTION_METHOD] if helion_attention else []
        ):
            programs[name] = export(
                model,
                (
                    torch.zeros((1, max_step_tokens), dtype=torch.long),
                    torch.arange(max_step_tokens, dtype=torch.long),
                    torch.zeros(example_rows, dtype=torch.long),
                ),
                dynamic_shapes=({1: width}, {0: width}, {0: rows}),
                strict=True,
            )
    if has_vision:
        embeddings_width = Dim(
            "embeddings_width", min=_CUDA_MIN_PREFILL_CHUNK, max=max_step_tokens
        )
        with (
            common.BoundMethodForward(
                model, types.MethodType(embeddings_step_forward, model)
            ),
            torch.no_grad(),
        ):
            print(
                f"Exporting {EMBEDDINGS_METHOD} (T in [{_CUDA_MIN_PREFILL_CHUNK}, "
                f"{max_step_tokens}])..."
            )
            programs[EMBEDDINGS_METHOD] = export(
                model,
                (
                    torch.zeros((1, max_step_tokens, config.dim), dtype=torch.bfloat16),
                    torch.arange(max_step_tokens, dtype=torch.long),
                    torch.zeros(example_rows, dtype=torch.long),
                ),
                dynamic_shapes=(
                    {1: embeddings_width},
                    {0: embeddings_width},
                    {0: rows},
                ),
                strict=True,
            )
        with common.BoundMethodForward(model, model.embed_text), torch.no_grad():
            print("Exporting embed_text...")
            programs["embed_text"] = export(
                model,
                (torch.zeros((1, max_step_tokens), dtype=torch.long),),
                dynamic_shapes=({1: Dim("embed_width", min=1, max=max_step_tokens)},),
                strict=True,
            )
        programs["vision_encoder"] = common.export_vision_encoder(
            vision_model, pos_embed_table, max_vision_patches
        )
        del vision_model
    del model
    gc.collect()
    torch.cuda.empty_cache()
    forward_methods = [
        name for name in programs if name not in ("embed_text", "vision_encoder")
    ]
    if dflash_draft is not None:
        programs.update(draft_programs)
        del draft_programs, dflash_draft
    draft_methods = [name for name in programs if name.startswith("draft_forward")]
    cache_methods = forward_methods + draft_methods
    speculative_methods = {}
    if device_sampling:
        print(f"Exporting {SAMPLE_METHOD} and {ARGMAX_METHOD}...")
        programs.update(sampler_programs(config.vocab_size))
        if "draft_forward" in programs:
            from executorch.examples.models.muse_glimmer.export.export_dflash import (
                cuda_owner_verifier_programs,
                SELECTOR_TOP_K_METHOD,
            )

            speculative_methods = cuda_owner_verifier_programs(
                config.vocab_size,
                max_draft_owners,
                draft_metadata["get_block_size"],
                draft_metadata.get(SELECTOR_TOP_K_METHOD, 0),
            )
            print(f"Exporting {', '.join(speculative_methods)}...")
            programs.update(speculative_methods)

    def partitioner(name: str) -> CudaPartitioner:
        specs = [
            CudaBackend.generate_method_name_compile_spec(name),
            *common.min_glibc_version_specs(min_glibc_version),
        ]
        if name not in cache_methods:
            return CudaPartitioner(specs)
        is_draft = name in draft_methods
        specs += [
            CompileSpec("low_memory_mode", b"ON"),
            CompileSpec(
                OFFGRAPH_KV_COMPILE_SPEC,
                (draft_manifest if is_draft else manifest).encode(),
            ),
            CompileSpec(
                OFFGRAPH_KV_STEP_WIDTH_COMPILE_SPEC,
                b"2:0" if is_draft else step_width_spec(name),
            ),
        ]
        if draft_methods:
            specs.append(
                CompileSpec(
                    "llm_cache_registry_key",
                    b"muse_glimmer_draft" if is_draft else b"muse_glimmer_target",
                )
            )
        if helion_attention:
            from executorch.backends.cuda.helion import helion_attention_swap

            on = name == HELION_ATTENTION_METHOD and helion_swaps
            specs += [
                CompileSpec(
                    helion_attention_swap.COMPILE_SPEC_KEY, b"ON" if on else b"OFF"
                ),
                CompileSpec(
                    helion_attention_swap.STRICT_COMPILE_SPEC_KEY,
                    b"ON" if on else b"OFF",
                ),
            ]
            if helion_q4_gemm:
                from executorch.backends.cuda.helion import q4_zpf16_a8_swap

                specs.append(
                    CompileSpec(
                        q4_zpf16_a8_swap.COMPILE_SPEC_KEY, b"ON" if on else b"OFF"
                    )
                )
        return CudaPartitioner(specs)

    constant_methods = _solo_constant_methods(
        config=config,
        max_prefill=max_step_tokens,
        activation_dtype=torch.bfloat16,
        mutable_buffer_metadata=None,
        has_vision=has_vision,
        max_vision_patches=max_vision_patches,
        vision_pos_emb_ij=vision_pos_emb_ij,
    )
    constant_methods.update(geometry)
    constant_methods.update(write_max_context_len(config.max_seq_len))
    constant_methods.update(write_logits_to_keep_mode("selected"))
    constant_methods.update(
        write_offgraph_kv_formats(
            offgraph_kv_layer_dtypes(parse_offgraph_kv_manifest(manifest.encode()))
        )
    )
    constant_methods["get_min_prefill_chunk"] = _CUDA_MIN_PREFILL_CHUNK
    constant_methods["use_sampling"] = False
    if helion_attention:
        from executorch.backends.cuda.helion import helion_attention_swap

        # (an export GPU the plan does not run on fails in the strict swap)
        capability = (
            tuple(helion_capability)
            if helion_capability is not None
            else helion_attention_swap.plan_capability()
        )
        if capability is not None:
            constant_methods[HELION_ATTENTION_CAPABILITY_METHOD] = (
                capability[0] * 10 + capability[1]
            )
    if sequence_layout:
        constant_methods[MAX_KV_SEQS_METHOD] = max_kv_seqs
    else:
        constant_methods[MAX_CELLS_METHOD] = max_cells
    if "draft_forward" in programs:
        constant_methods.update(draft_metadata)

    print(f"Lowering {', '.join(programs)} to ExecuTorch (CUDA)...")
    edge = to_edge_transform_and_lower(
        programs,
        partitioner={name: [partitioner(name)] for name in programs},
        compile_config=EdgeCompileConfig(
            _check_ir_validity=False,
            _skip_dim_order=True,
        ),
        constant_methods=constant_methods,
    )
    del programs
    gc.collect()
    torch.cuda.empty_cache()

    et_program = edge.to_executorch(
        config=ExecutorchBackendConfig(
            extract_delegate_segments=True,
            do_quant_fusion_and_const_prop=True,
            memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False),
            propagate_device_config=device_residency(
                cache_methods,
                device_sampling,
                tuple(speculative_methods),
                device_inputs=draft_methods,
            ),
            emit_mutable_buffer_names=True,
        ),
    )
    del edge
    gc.collect()

    common.save_pte(et_program, output_dir, pos_embed_table)
    if torch.cuda.is_available():
        peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
        print(f"EXPORT_GPU_PEAK_MEMORY_MB: {peak_mb:.1f}")
    print("Done.")
    return et_program


def _export_cuda(
    model: MuseGlimmerModel,
    config: MuseGlimmerConfig,
    output_dir: str,
    sample: bool = True,
    use_turboquant: bool = False,
    vision_model: nn.Module | None = None,
    pos_embed_table: torch.Tensor | None = None,
    max_vision_patches: int = 16384,
    vision_fp32_mm: str = "none",
    kv_cache_dtype: str = "bf16",
    min_glibc_version: str | None = None,
) -> None:
    import torch._inductor.config as inductor_config
    from executorch.backends.cuda.cuda_backend import CudaBackend
    from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
    from executorch.exir import (
        EdgeCompileConfig,
        ExecutorchBackendConfig,
        to_edge_transform_and_lower,
    )
    from executorch.exir.backend.compile_spec_schema import CompileSpec
    from executorch.exir.passes import MemoryPlanningPass
    from executorch.exir.passes.propagate_device_pass import PropagateDeviceConfig
    from torch.export import Dim, export

    inductor_config.coordinate_descent_tuning = False
    inductor_config.aot_inductor.compile_wrapper_opt_level = "O0"
    # Disable precompiled headers: the PCH path shells out to `openssl sha512`
    # and does `stdout.split()[-1]`, which raises IndexError when the
    # preprocessed header is missing/empty in some environments (flaky). PCH is
    # only a compile-time optimization, so turning it off is safe.
    inductor_config.aot_inductor.precompile_headers = False
    if hasattr(inductor_config, "cpp_cache_precompile_headers"):
        inductor_config.cpp_cache_precompile_headers = False

    if vision_fp32_mm == "native":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

    import executorch.backends.cuda.quantize_op_dispatch  # noqa: F401
    from executorch.examples.models.muse_glimmer.source_transformations.cuda import (
        add_on_device_sampler,
        cuda_source_transformations,
        vision_cuda_source_transformations,
    )

    # Swaps fused NVFP4 gate/up MLPs for the fused gated kernel and bounds
    # global-attention SDPA to the valid context via a runtime kv_len
    # (O(context) decode). With use_turboquant=True it also swaps the global KV
    # caches for TurboQuant TQ4; with kv_cache_dtype="nvfp4" the full-attention
    # layers get an NVFP4 KV cache instead.

    max_prefill = min(config.max_seq_len - 1, model._sliding_window * 2)
    model.set_max_prefill_chunk(max_prefill)
    cuda_source_transformations(
        model,
        use_turboquant=use_turboquant,
        use_nvfp4_kv_cache=kv_cache_dtype == "nvfp4",
    )

    has_vision = vision_model is not None
    vision_pos_emb_ij = has_vision and vision_model.config.pos_emb_ij
    programs: dict[str, "torch.export.ExportedProgram"] = {}

    if sample:
        add_on_device_sampler(model)

    hidden = config.dim
    temp = torch.tensor([1.0], dtype=torch.float32)
    et_seq = Dim("embed_seq_len", min=1, max=max_prefill)
    print(f"Exporting embed_text (T in [1, {max_prefill}])...")
    embed_method = model.embed_text_forward if sample else model.embed_text
    with common.BoundMethodForward(model, embed_method), torch.no_grad():
        programs["embed_text"] = export(
            model,
            (torch.zeros((1, max_prefill), dtype=torch.long),),
            dynamic_shapes=({1: et_seq},),
            strict=True,
        )

    seq_dim = Dim("seq_len", min=5, max=max_prefill)
    print(f"Exporting forward_from_embeddings (T in [5, {max_prefill}], embeds)...")
    forward_method = (
        model.forward_from_embeddings if sample else model.prefill_from_embeds
    )
    forward_args = (
        torch.zeros((1, max_prefill, hidden), dtype=torch.bfloat16),
        torch.arange(max_prefill, dtype=torch.long),
    ) + ((temp,) if sample else ())
    forward_dynamic_shapes = ({1: seq_dim}, {0: seq_dim}) + ((None,) if sample else ())
    with common.BoundMethodForward(model, forward_method), torch.no_grad():
        programs["forward_from_embeddings"] = export(
            model,
            forward_args,
            dynamic_shapes=forward_dynamic_shapes,
            strict=True,
        )

    print("Exporting decode_from_embedding (T=1, embeds)...")
    decode_method = model.decode_from_embedding if sample else model.prefill_from_embeds
    decode_args = (
        torch.zeros((1, 1, hidden), dtype=torch.bfloat16),
        torch.tensor([0], dtype=torch.long),
    ) + ((temp,) if sample else ())
    with common.BoundMethodForward(model, decode_method), torch.no_grad():
        programs["decode_from_embedding"] = export(
            model,
            decode_args,
            strict=True,
        )

    if has_vision:
        if vision_fp32_mm != "none":
            # CUDA-only: applied as a source transform so vision_tower.py stays
            # backend-neutral for the MLX export, which lowers the encoder with
            # no transform at all.
            vision_cuda_source_transformations(
                vision_model,
                start=0,
                end=34,
                use_triton_mm=vision_fp32_mm == "triton",
            )
        programs["vision_encoder"] = common.export_vision_encoder(
            vision_model, pos_embed_table, max_vision_patches
        )

    mutable_buffer_metadata = common.mutable_buffer_metadata(model)
    del model, vision_model
    gc.collect()
    torch.cuda.empty_cache()

    def _partitioner_for(name: str) -> "CudaPartitioner":
        return CudaPartitioner(
            [
                CudaBackend.generate_method_name_compile_spec(name),
                CompileSpec("low_memory_mode", b"ON"),
                *common.min_glibc_version_specs(min_glibc_version),
            ]
        )

    constant_methods = _solo_constant_methods(
        config=config,
        max_prefill=max_prefill,
        activation_dtype=torch.bfloat16,
        mutable_buffer_metadata=mutable_buffer_metadata,
        has_vision=bool(has_vision),
        max_vision_patches=max_vision_patches,
        vision_pos_emb_ij=vision_pos_emb_ij,
    )
    constant_methods["get_min_prefill_chunk"] = _CUDA_MIN_PREFILL_CHUNK
    constant_methods["use_sampling"] = sample

    print(
        f"Lowering {len(programs)} methods to ExecuTorch (CUDA): "
        f"{', '.join(programs.keys())}..."
    )
    et_prog = to_edge_transform_and_lower(
        programs,
        partitioner={name: [_partitioner_for(name)] for name in programs},
        compile_config=EdgeCompileConfig(
            _check_ir_validity=False,
            _skip_dim_order=True,
        ),
        constant_methods=constant_methods,
    )
    del programs
    gc.collect()
    torch.cuda.empty_cache()

    et_program = et_prog.to_executorch(
        config=ExecutorchBackendConfig(
            extract_delegate_segments=True,
            do_quant_fusion_and_const_prop=True,
            memory_planning_pass=MemoryPlanningPass(
                alloc_graph_input=False,
            ),
            emit_mutable_buffer_names=True,
            # Keep method outputs device-resident so the CUDA backend does not
            # insert a per-step boundary D2H copy. The runner reads the sampled
            # token back with its own on-device D2H (solo.cpp read_token).
            propagate_device_config=PropagateDeviceConfig(
                skip_d2h_for_method_outputs=True,
            ),
        ),
    )

    del et_prog
    gc.collect()
    torch.cuda.empty_cache()

    common.save_pte(et_program, output_dir, pos_embed_table if has_vision else None)

    # GPU peak memory marker — emitted on its own line for CI grep.
    if torch.cuda.is_available():
        peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
        print(f"EXPORT_GPU_PEAK_MEMORY_MB: {peak_mb:.1f}")
    print("Done.")


def _export_mlx(
    model: MuseGlimmerModel,
    config: MuseGlimmerConfig,
    output_dir: str,
    activation_dtype: torch.dtype = torch.bfloat16,
    max_prefill_chunk: int = 512,
    vision_model: nn.Module | None = None,
    pos_embed_table: torch.Tensor | None = None,
    max_vision_patches: int = 4096,
    use_offgraph_kv_cache: bool = False,
    *,
    torchao_checkpoint: bool = False,
) -> None:
    """Export to .pte via torch.export + MLX backend.

    MLX exports ``embed_text`` and dynamic ``forward_from_embeddings``. The
    latter handles both prefill and single-token decode so one delegated method
    owns the KV cache, and returns last-token logits for host-side sampling.
    With ``use_offgraph_kv_cache``, the runtime owns the cache and the decoder
    takes a third Long[R] selected-row input, returning Float[1, R, V]. Its
    metadata separates forward width from context and uses integer ScalarType.

    Vision (``vision_model`` given) is purely additive: it appends a third
    ``vision_encoder`` method (the 9-input host-precompute graph). The runner
    runs ``vision_encoder`` on host-preprocessed patches, splices the image
    soft-tokens into the ``embed_text`` output at ``<|patch|>`` positions, then
    runs ``forward_from_embeddings`` on the spliced embeddings. The vision
    encoder lowers to MLX with no source transform (LayerNorm, bidirectional
    SDPA with a bool mask, GELU, quantized/bf16 Linear and 2D RoPE all have
    direct MLX handlers).

    CUDA additionally exports a static ``decode_from_embedding`` method, with
    on-device sampling by default.
    """
    import gc

    # Register GGUF pattern handlers + custom op so ExportableGGUFTensor weights
    # (Q4_K, Q6_K) lower to the MLX GGUF custom kernels.
    import executorch.backends.mlx.custom_kernel_ops.gguf.patterns  # noqa: F401

    # Register the Int4 export op + MLX pattern handlers so ExportableInt4Tensor
    # weights lower to the MLX quantized matmul. IntxUnpackedToInt8Tensor (int8
    # embedding) already lowers via dequantize_affine -> linear, no import needed.
    import executorch.backends.mlx.patterns  # noqa: F401
    import executorch.extension.llm.export.gguf  # noqa: F401
    import executorch.extension.llm.export.int4  # noqa: F401

    # Register the NVFP4 / MX export ops so block-scaled MLX checkpoints
    # (ExportableNVFP4Tensor / ExportableMXTensor) lower to the MLX
    # mode="nvfp4"/"mxfp8" quantized matmul + gather kernels.
    import executorch.extension.llm.export.mx  # noqa: F401
    import executorch.extension.llm.export.nvfp4  # noqa: F401
    from executorch.backends.mlx import MLXPartitioner
    from executorch.backends.mlx.passes import get_default_passes
    from executorch.examples.models.muse_glimmer.source_transformations.mlx import (
        mlx_source_transformations,
    )
    from executorch.exir import (
        EdgeCompileConfig,
        ExecutorchBackendConfig,
        to_edge_transform_and_lower,
    )
    from executorch.exir.passes import MemoryPlanningPass
    from torch.export import Dim, export

    if torchao_checkpoint:
        common.transform_torchao_model_for_mlx(model)

    has_vision = vision_model is not None
    vision_pos_emb_ij = has_vision and vision_model.config.pos_emb_ij
    max_prefill = max_prefill_chunk
    # Trace dynamic axes with an example >= 2 to avoid specializing them to 1.
    # min=1 still admits decode; a width-one artifact is deliberately static.
    seq_dim = Dim.STATIC if max_prefill == 1 else Dim("seq_len", min=1, max=max_prefill)

    # Size sliding-window ring buffers to the prefill chunk (window +
    # max_write_len - 1) rather than 2*window, since the runner chunks prefill
    # to get_max_prefill_chunk == max_prefill.
    mlx_source_transformations(
        model,
        dtype=activation_dtype,
        max_write_len=max_prefill,
        use_offgraph_kv_cache=use_offgraph_kv_cache,
    )
    materialize_runtime_buffers(model, dtype=activation_dtype)

    # The TorchAO target keeps its checkpoint metadata, FP32 norm gains and
    # FP32 runtime constants (including RoPE and logit scaling), and so does a
    # checkpoint with FP32 norm gains (Muse Glimmer 1.5). Other formats need
    # matching activation and weight-scale dtypes for MLX matmul and SDPA.
    keep_precision = torchao_checkpoint or config.fp32_norm_gains
    if not keep_precision:
        model.to(activation_dtype)
    mutable_buffer_metadata = (
        None if use_offgraph_kv_cache else common.mutable_buffer_metadata(model)
    )

    programs: dict[str, "torch.export.ExportedProgram"] = {}

    # Unified MLX contract: embed_text + embeds-input forward_from_embeddings,
    # with vision_encoder added only when a vision tower is present. Only
    # forward_from_embeddings mutates the KV cache (decode reuses it), mirroring
    # the gemma4 MLX vision export.
    hidden = config.dim

    et_seq = (
        Dim.STATIC if max_prefill == 1 else Dim("embed_seq_len", min=1, max=max_prefill)
    )
    print(f"Exporting embed_text (T in [1, {max_prefill}])...")
    with common.BoundMethodForward(model, model.mlx_embed_text), torch.no_grad():
        programs["embed_text"] = export(
            model,
            (torch.zeros((1, max_prefill), dtype=torch.long),),
            dynamic_shapes=({1: et_seq},),
            strict=True,
        )

    print(f"Exporting forward_from_embeddings (T in [1, {max_prefill}], embeds)...")
    forward_args = (
        torch.zeros((1, max_prefill, hidden), dtype=activation_dtype),
        torch.arange(max_prefill, dtype=torch.long),
    )
    forward_dynamic_shapes = ({1: seq_dim}, {0: seq_dim})
    if use_offgraph_kv_cache:
        selected_dim = (
            Dim.STATIC
            if max_prefill == 1
            else Dim("selected_len", min=1, max=max_prefill)
        )
        # R is independent of T: callers may select reordered/repeated rows.
        # Both are nonempty and bounded by the advertised forward width.
        forward_args += (torch.arange(max_prefill, dtype=torch.long),)
        forward_dynamic_shapes += ({0: selected_dim},)
    with common.BoundMethodForward(model, model.mlx_prefill_forward), torch.no_grad():
        programs["forward_from_embeddings"] = export(
            model,
            forward_args,
            dynamic_shapes=forward_dynamic_shapes,
            strict=True,
        )

    if has_vision:
        if use_offgraph_kv_cache and not (
            vision_model.config.enable_video
            and activation_dtype == torch.float16
            and vision_model.conv1_linear.weight.dtype == activation_dtype
        ):
            # API callers can supply a tower loaded in a different dtype.
            # Batching image embeddings must match embed_text and the decoder.
            # A matching tower may keep its FP16 overflow-prone weight in FP32.
            vision_model.to(activation_dtype)
        programs["vision_encoder"] = common.export_vision_encoder(
            vision_model, pos_embed_table, max_vision_patches
        )

    del model
    if has_vision:
        del vision_model
    gc.collect()

    constant_methods = _solo_constant_methods(
        config=config,
        max_prefill=max_prefill,
        activation_dtype=activation_dtype,
        mutable_buffer_metadata=mutable_buffer_metadata,
        has_vision=bool(has_vision),
        max_vision_patches=max_vision_patches,
        use_offgraph_kv_cache=use_offgraph_kv_cache,
        vision_pos_emb_ij=vision_pos_emb_ij,
    )
    constant_methods["use_sampling"] = False

    print(
        f"Lowering {len(programs)} method(s) to ExecuTorch (MLX): "
        f"{', '.join(programs.keys())}..."
    )
    et_prog = to_edge_transform_and_lower(
        programs,
        transform_passes=get_default_passes(
            allow_lossy_rms_norm_weight_casts=not keep_precision
        ),
        partitioner={name: [MLXPartitioner()] for name in programs},
        compile_config=EdgeCompileConfig(
            _check_ir_validity=False,
            _skip_dim_order=True,
        ),
        constant_methods=constant_methods,
    )
    del programs
    gc.collect()

    et_program = et_prog.to_executorch(
        config=ExecutorchBackendConfig(
            extract_delegate_segments=True,
            memory_planning_pass=MemoryPlanningPass(
                alloc_graph_input=False,
                share_mutable_buffers=True,
            ),
            emit_mutable_buffer_names=True,
        ),
    )

    del et_prog
    gc.collect()

    common.save_pte(et_program, output_dir, pos_embed_table if has_vision else None)
    print("Done.")


def add_nvfp4_attn_act_argument(parser) -> None:
    parser.add_argument(
        "--nvfp4-attn-act",
        choices=("bf16", "mxfp8", "mxfp8_prefill"),
        default=None,
        help="CUDA: activation dtype of the NVFP4 attention projections (qko/qkv "
        "or q/k/og, v, o). bf16 (default) runs them weight-only on the exact "
        "NVFP4 weights; mxfp8 quantizes their activations to MXFP8 and "
        "runs the block-scaled MXFP8 MMA on NVFP4 weight tiles requantized to "
        "MXFP8 at every M; "
        "mxfp8_prefill runs bf16 in methods whose M is bounded by 64 at "
        "export (decode, forward_N with N <= 64, DFlash verify) and mxfp8 in "
        "all others (prefill, forward_N with N > 64, forward_others unless "
        "--max-step-tokens <= 64; a mixed prefill + decode step through "
        "forward_others then runs MXFP8 for every row). The FFN always runs "
        "NVFP4 activations and the "
        "LM head BF16 activations. "
        "Checkpoints without NVFP4 attention projections ignore the default; "
        "an explicit value requires them. mxfp8 and mxfp8_prefill need native "
        "MXFP8 tensor cores (SM120) on the export GPU: on any other GPU, or "
        "without one, the export fails before tracing instead of building the "
        "exact but 3-4x slower emulation.",
    )


def _nvfp4_attn_act_gpu_error(nvfp4_attn_act: str | None) -> str | None:
    """Why the export GPU cannot take ``nvfp4_attn_act``, or None. MXFP8
    attention activations need the native MXFP8 MMA (SM120); elsewhere the
    dispatch's capability check picks the exact but 3-4x slower emulation."""
    if nvfp4_attn_act not in ("mxfp8", "mxfp8_prefill"):
        return None
    # The NVFP4 kernels' native-FP4 test, without importing them (and Triton).
    if (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability()[0] >= 12
    ):
        return None
    needs = (
        f"--nvfp4-attn-act {nvfp4_attn_act} needs native MXFP8 tensor cores "
        "(SM120, RTX 50-series)"
    )
    if not torch.cuda.is_available():
        return (
            f"{needs}; no CUDA GPU is visible. Export on an SM120 GPU or use "
            "--nvfp4-attn-act bf16."
        )
    major, minor = torch.cuda.get_device_capability()
    return (
        f"{needs}; on this GPU (sm_{major}{minor}) it would run an exact but "
        "3-4x slower emulation. Use --nvfp4-attn-act bf16."
    )


def apply_nvfp4_attn_act(model, backend: str, nvfp4_attn_act: str | None) -> None:
    """Set the NVFP4 linears' activation dtypes (``mark_nvfp4_act_dtypes``):
    the attention projections ``bf16`` unless ``nvfp4_attn_act`` says
    otherwise; an explicit value requires NVFP4 attention projections and the
    CUDA backend, and MXFP8 activations an SM120 export GPU."""
    if backend != "cuda":
        if nvfp4_attn_act is not None:
            raise ValueError("nvfp4_attn_act requires the CUDA backend")
        return
    error = _nvfp4_attn_act_gpu_error(nvfp4_attn_act)
    if error:
        raise RuntimeError(error)
    from executorch.examples.models.muse_glimmer.source_transformations.nvfp4_attn_act import (
        DEFAULT_ATTN_ACT_DTYPE,
        mark_nvfp4_act_dtypes,
    )

    mark_nvfp4_act_dtypes(
        model,
        nvfp4_attn_act or DEFAULT_ATTN_ACT_DTYPE,
        required=nvfp4_attn_act is not None,
    )


def check_nvfp4_attn_act(backend: str, nvfp4_attn_act: str | None) -> None:
    """Refuse an explicit ``nvfp4_attn_act`` before any checkpoint is read: an
    unknown value, a backend other than CUDA, or MXFP8 off SM120
    (``_nvfp4_attn_act_gpu_error``). Whether the target has NVFP4 attention
    projections is checked once it is loaded (``apply_nvfp4_attn_act``)."""
    if nvfp4_attn_act is None:
        return
    from executorch.examples.models.muse_glimmer.source_transformations.nvfp4_attn_act import (
        ATTN_ACT_DTYPES,
    )

    if nvfp4_attn_act not in ATTN_ACT_DTYPES:
        raise ValueError(
            f"--nvfp4-attn-act must be one of {ATTN_ACT_DTYPES}, "
            f"got {nvfp4_attn_act!r}."
        )
    if backend != "cuda":
        raise ValueError("--nvfp4-attn-act requires --backend cuda.")
    error = _nvfp4_attn_act_gpu_error(nvfp4_attn_act)
    if error:
        raise RuntimeError(error)


def validate_nvfp4_attn_act_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    try:
        check_nvfp4_attn_act(args.backend, args.nvfp4_attn_act)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))


def _validate_nvfp4_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    validate_nvfp4_attn_act_args(parser, args)
    if args.kv_cache_dtype == "nvfp4" and (args.backend != "cuda" or args.turboquant):
        parser.error("--kv-cache-dtype nvfp4 requires CUDA without --turboquant.")
    if (
        args.kv_cache_dtype == "nvfp4"
        and args.use_offgraph_kv_cache
        and args.kv_layout == "cell"
    ):
        parser.error(
            "NVFP4 off-graph KV is implemented only for --kv-layout sequence "
            "(batched-sequence); pass --kv-layout sequence (the default is cell)."
        )


def _validate_offgraph_prefill(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    native_context: int | None = None,
) -> None:
    if args.backend != "mlx" or not args.use_offgraph_kv_cache:
        return
    if args.max_prefill_chunk < 1:
        parser.error("--max-prefill-chunk must be positive.")
    if native_context is not None and args.max_prefill_chunk > native_context:
        parser.error(
            "--max-prefill-chunk must not exceed the checkpoint's native "
            f"context limit ({native_context})."
        )


def _load_vision_encoder(
    args, activation_dtype: torch.dtype, *, vision_video: bool = False
) -> tuple:
    """The vision encoder and positional table for --mmproj."""
    if args.mmproj:
        from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
            load_mmproj_vision_model,
        )
        from executorch.examples.models.muse_glimmer.vision.precompute import (
            MuseGlimmerVisionConfig,
        )

        vision_model, pos_embed_table, _ = load_mmproj_vision_model(
            args.mmproj,
            config=MuseGlimmerVisionConfig(
                pos_emb_ij=args.vision_pos_emb_ij or vision_video,
                enable_video=vision_video,
            ),
            backend=args.backend,
            activation_dtype=activation_dtype,
        )
        return vision_model, pos_embed_table
    return None, None


def main() -> None:  # noqa: C901
    from executorch.examples.models.muse_glimmer.loaders.quantize_and_save import (
        RECIPE_NAMES,
    )

    parser = argparse.ArgumentParser(description="Export Muse Glimmer to ExecuTorch.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Path to consolidated checkpoint. Triggers load + quantize + export.",
    )
    src.add_argument(
        "--prequantized",
        default=None,
        help="Path to an atomic quantized safetensors checkpoint directory.",
    )
    src.add_argument(
        "--torchao",
        metavar="DIR",
        help="8da4w or NVFP4 directory as written by _quantize_ptq.py, or by "
        "loaders/convert_hf_checkpoint.py from the official INT4 checkpoint "
        "(model.pt and params.json). Requires BF16 activations. 8da4w requires "
        "--use-offgraph-kv-cache; NVFP4 requires --backend cuda, takes the "
        "in-graph or the off-graph KV cache, and --mmproj needs the off-graph "
        "cache.",
    )
    src.add_argument(
        "--gguf",
        default=None,
        help="Path to a GGUF file (e.g. Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf). Streams and "
        "converts weights for the target backend, preserving quant bit-widths.",
    )
    src.add_argument(
        "--mlx",
        default=None,
        help="Path to an MLX affine-quantized safetensors dir (mlx_lm output, "
        "e.g. muse-glimmer-target-mlx-q5-lang). Converts weights to torchao intx "
        "and packs for the selected backend.",
    )
    parser.add_argument(
        "--output-dir",
        default="./muse_glimmer_exports",
        help="Output directory for model.pte / model.ptd.",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=131072,
        help="Context/KV cache size for CUDA and legacy MLX export. Ignored for MLX off-graph "
        "export, which uses the checkpoint's native context limit.",
    )
    parser.add_argument(
        "--quant-recipe",
        default="default",
        choices=RECIPE_NAMES,
        help="Quantization recipe (only with --checkpoint-dir).",
    )
    parser.add_argument(
        "--backend",
        default="cuda",
        choices=list(_SUPPORTED_BACKENDS),
        help="Target backend for export.",
    )
    parser.add_argument(
        "--logits",
        action="store_true",
        help="Export full logits instead of on-device sampling (for NLL "
        "validation). Default samples on-device and returns a token.",
    )
    parser.add_argument(
        "--turboquant",
        action="store_true",
        help="Use TurboQuant TQ4 KV cache on global (NoPE) layers (CUDA).",
    )
    parser.add_argument(
        "--use-offgraph-kv-cache",
        action="store_true",
        help="Allocate the KV cache at runtime and export the batching runtime's "
        "contract: MLX's selected-logits decoder, or CUDA's "
        "forward_{N} + forward_others over a cell-layout cache (plus the vision "
        "methods with --mmproj). Without it CUDA "
        "exports its in-graph prefill and decode methods.",
    )
    parser.add_argument(
        "--forward-sizes",
        default=",".join(map(str, DEFAULT_FORWARD_SIZES)),
        help="CUDA with --use-offgraph-kv-cache: comma-separated token counts "
        "of the static forward_{N} methods.",
    )
    parser.add_argument(
        "--max-step-tokens",
        type=int,
        default=4096,
        help="CUDA with --use-offgraph-kv-cache: forward_others' widest step, "
        "the most tokens one forward carries.",
    )
    parser.add_argument(
        "--max-cells",
        type=int,
        default=65536,
        help="CUDA with --use-offgraph-kv-cache: cells in the shared KV pool, "
        "the tokens every resident session together may hold. Memory grows with "
        "use, up to this.",
    )
    add_kv_layout_arguments(parser)
    parser.add_argument(
        "--helion-attention",
        action="store_true",
        help="CUDA with --use-offgraph-kv-cache: also export "
        f"{HELION_ATTENTION_METHOD}, forward_others with its prefill attention on "
        "Helion's SM120 BF16-KV attention plan (an SM120 export GPU and Helion; "
        "--kv-layout sequence); the CUDA worker runs it unless "
        "ET_CUDA_ENABLE_HELION_ATTENTION is 0, false, off or no",
    )
    parser.add_argument(
        "--helion-q4-gemm",
        action="store_true",
        help="With a TorchAO 8da4w checkpoint: also run the Helion prefill "
        f"method's ({HELION_ATTENTION_METHOD}'s) int4 x int8 prefill GEMMs on "
        "Helion's CuTe kernels, for the export GPU (SM120 or SM89); implies "
        "--helion-attention. forward_others keeps the Triton kernels.",
    )
    parser.add_argument(
        "--helion-capability",
        type=lambda value: tuple(int(part) for part in value.split(".")),
        help="With --helion-attention: the compute capability (MAJOR.MINOR, such as "
        f"8.9) {HELION_ATTENTION_METHOD}'s Helion kernels are for. On an export GPU "
        "of another capability the method compiles the default kernels, so exports "
        "on two GPUs merge into one .pte (backends/cuda/merge_ptes.py).",
    )
    parser.add_argument(
        "--kv-cache-dtype",
        choices=common.KV_CACHE_DTYPES,
        default="bf16",
        help="CUDA with --use-offgraph-kv-cache --kv-layout sequence: q4_gs32_zpf16 "
        "stores the full-attention layers' K (after its norm) and V as unsigned "
        "4-bit codes with an fp16 scale and offset per 32 head_dim elements, 80 "
        "bytes per token-head at head_dim 128 against 256; the sliding-window "
        "layers keep BF16. CUDA (in-graph, or --use-offgraph-kv-cache "
        "--kv-layout sequence): nvfp4 stores the full-attention layers' K (after "
        "its norm) and V as E2M1 codes with E4M3 block scales per 16 head_dim "
        "elements and a unit global scale (72 bytes per token-head at head_dim "
        "128), read by attention kernels that decode K/V exactly in registers; "
        "the in-graph cache is written by one fused norm/quantize kernel, and "
        "the sliding-window layers keep BF16.",
    )
    parser.add_argument(
        "--activation-dtype",
        default=None,
        choices=list(common.ACTIVATION_DTYPES),
        help="Activation compute dtype. TorchAO 8da4w and NVFP4 require bfloat16. "
        "Other MLX inputs default to float16; CUDA uses bfloat16.",
    )
    parser.add_argument(
        "--max-prefill-chunk",
        type=int,
        default=512,
        help="Max prefill chunk size (MLX backend only): the largest number of "
        "tokens processed per prefill forward, and the dynamic seq_len upper "
        "bound baked into the .pte (get_max_prefill_chunk). Larger values improve "
        "prefill GPU utilization/throughput at the cost of more memory. "
        "Default 512.",
    )
    parser.add_argument(
        "--mmproj",
        default=None,
        help="Optional path to the vision projector GGUF "
        "(e.g. mmproj-Muse-Glimmer-30B-Q4_K_M.gguf). When given (CUDA or "
        "MLX backend), a `vision_encoder` method is exported and the runner can "
        "take image input. Omit to export the text-only (TITO) model.",
    )
    parser.add_argument(
        "--vision-video",
        action="store_true",
        help="Share vision_encoder across images and Glimmer 1.5 video (off-graph MLX or CUDA).",
    )
    parser.add_argument(
        "--vision-pos-emb-ij",
        action="store_true",
        help="The mmproj encoder samples its position grid with ij coordinates "
        "(Muse Glimmer 1.5); the default is the 1.0 xy grid.",
    )
    parser.add_argument(
        "--max-vision-patches",
        type=int,
        default=16384,
        help="Max input patches to the vision encoder (upper bound on the "
        "dynamic num_patches dim before 2x2 downsampling). Default 16384 "
        "corresponds to 4096 output image tokens.",
    )
    parser.add_argument(
        "--vision-fp32-mm",
        choices=("triton", "native", "none"),
        default="none",
        help="Optional FP32-output linear implementation for vision blocks "
        "0-34. The default preserves the original all-BF16 encoder.",
    )
    common.add_min_glibc_version_argument(parser)
    common.add_torchao_helion_argument(parser, "--torchao")
    add_nvfp4_attn_act_argument(parser)
    args = parser.parse_args()
    logging.basicConfig()
    logging.getLogger("executorch.backends.cuda.cuda_backend").setLevel(logging.INFO)
    _validate_nvfp4_args(parser, args)
    try:
        common.check_min_glibc_version(args.backend, args.min_glibc_version)
    except ValueError as error:
        parser.error(str(error))

    if args.vision_video:
        if not args.mmproj:
            parser.error("--vision-video requires --mmproj")
        try:
            common.validate_video_vision_export(
                args.backend, args.use_offgraph_kv_cache, args.max_vision_patches
            )
        except ValueError as error:
            parser.error(str(error))
    common.validate_kv_cache_dtype_cli(parser, args)
    _validate_offgraph_prefill(parser, args)

    activation_dtype = common.activation_dtype_for_cli(
        parser,
        args,
        torchao_flag="--torchao" if args.torchao else None,
        nvfp4=bool(args.torchao) and common.is_nvfp4_torchao_checkpoint(args.torchao),
    )
    common.load_torchao_helion_kernels(parser, args, args.torchao)
    if args.backend == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is required for the cuda backend.")
    if args.backend != "mlx" and activation_dtype != torch.bfloat16:
        parser.error("--activation-dtype is only supported with --backend mlx.")
    if args.backend != "mlx" and args.max_prefill_chunk != 512:
        parser.error("--max-prefill-chunk is only supported with --backend mlx.")
    if args.use_offgraph_kv_cache and args.turboquant:
        parser.error("--use-offgraph-kv-cache cannot be combined with --turboquant.")
    use_native_context = args.backend == "mlx" and args.use_offgraph_kv_cache
    if use_native_context and args.max_seq_len != parser.get_default("max_seq_len"):
        warnings.warn(
            f"--max-seq-len={args.max_seq_len} is ignored for MLX off-graph export; "
            "using the checkpoint's native context limit.",
            stacklevel=2,
        )
    max_seq_len = None if use_native_context else args.max_seq_len
    loader_kwargs = {"defer_runtime_buffers": True} if use_native_context else {}
    if args.gguf:
        from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
            load_gguf_model,
        )

        model, config = load_gguf_model(
            args.gguf,
            max_seq_len=max_seq_len,
            backend=args.backend,
            activation_dtype=activation_dtype,
            **loader_kwargs,
        )
    elif args.mlx:
        from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
            load_mlx_model,
        )

        model, config = load_mlx_model(
            args.mlx,
            backend=args.backend,
            max_seq_len=max_seq_len,
            activation_dtype=activation_dtype,
            **loader_kwargs,
        )
    elif args.torchao:
        from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
            load_torchao_model,
        )

        model, config = load_torchao_model(
            args.torchao,
            max_seq_len=max_seq_len,
            activation_dtype=activation_dtype,
            backend=args.backend,
            **loader_kwargs,
        )
    elif args.prequantized:
        model, config = load_prequantized_model(
            args.prequantized,
            max_seq_len=max_seq_len,
            backend=args.backend,
            activation_dtype=activation_dtype,
            **loader_kwargs,
        )
    else:
        model, config = load_and_quantize(
            args.checkpoint_dir,
            args.quant_recipe,
            max_seq_len=max_seq_len,
            backend=args.backend,
            activation_dtype=activation_dtype,
            **loader_kwargs,
        )

    _validate_offgraph_prefill(parser, args, config.max_seq_len)

    vision_model, pos_embed_table = _load_vision_encoder(
        args, activation_dtype, vision_video=args.vision_video
    )

    export_and_lower(
        model,
        config,
        args.output_dir,
        backend=args.backend,
        sample=not args.logits,
        use_turboquant=args.turboquant,
        use_offgraph_kv_cache=args.use_offgraph_kv_cache,
        activation_dtype=activation_dtype,
        max_prefill_chunk=args.max_prefill_chunk,
        vision_model=vision_model,
        pos_embed_table=pos_embed_table,
        max_vision_patches=args.max_vision_patches,
        vision_fp32_mm=args.vision_fp32_mm,
        forward_sizes=[int(n) for n in args.forward_sizes.split(",") if n],
        max_step_tokens=args.max_step_tokens,
        max_cells=args.max_cells,
        kv_layout=args.kv_layout,
        max_kv_seqs=args.max_kv_seqs,
        kv_cache_dtype=args.kv_cache_dtype,
        nvfp4_attn_act=args.nvfp4_attn_act,
        helion_attention=args.helion_attention or args.helion_q4_gemm,
        helion_q4_gemm=args.helion_q4_gemm,
        helion_capability=args.helion_capability,
        min_glibc_version=args.min_glibc_version,
    )


if __name__ == "__main__":
    main()
