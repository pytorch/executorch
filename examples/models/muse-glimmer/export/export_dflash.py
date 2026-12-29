# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export Muse Glimmer target and DFlash draft models to one ExecuTorch file.

The target accepts GGUF, MLX-affine, or TorchAO 8da4w or NVFP4 PTQ weights;
NVFP4 PTQ targets export for CUDA with the off-graph KV cache in the sequence
layout. The draft accepts GGUF, MLX-affine or (CUDA) ModelOpt W4A16 NVFP4
weights and shares the target embeddings and output head. ``--mmproj`` adds
vision to any target.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import warnings
from typing import TYPE_CHECKING

import torch
from executorch.examples.models.muse_glimmer.export import common

if TYPE_CHECKING:
    from executorch.exir.passes.propagate_device_pass import PropagateDeviceConfig


def validate_dflash_export_options(
    backend: str, use_offgraph_kv_cache=False, draft_config=None
) -> None:
    if backend not in {"cuda", "mlx"}:
        raise ValueError(f"Unsupported DFlash backend: {backend}")
    if (
        draft_config is not None
        and (draft_config.selector_top_k or draft_config.conv_kernel_size)
        and not use_offgraph_kv_cache
    ):
        raise ValueError("DFlash2 currently requires --use-offgraph-kv-cache")


def _share_graph_mutable_buffers(backend: str) -> bool:
    # CUDA/AOTI lifts state into delegates and shares it by FQN at runtime.
    # MLX keeps mutable state at the graph level and needs the shared arena.
    return backend != "cuda"


def _embed_text_max_len(
    backend: str, target_max_len: int, max_target_prefill: int
) -> int:
    return max_target_prefill if backend == "cuda" else target_max_len


def _max_draft_prefill_len(draft_config, max_target_prefill: int) -> int:
    if (
        draft_config.sliding_window
        and draft_config.sliding_window_pattern is not None
        and all(draft_config.sliding_window_pattern)
    ):
        return min(draft_config.sliding_window, max_target_prefill)
    return max_target_prefill


def _export_cuda_sampler_methods(
    max_draft_tokens: int, vocab_size: int
) -> dict[str, torch.export.ExportedProgram]:
    from executorch.examples.models.muse_glimmer.model.dflash_token_sampler import (
        DFlashSpeculativeVerifier,
        DFlashTokenSampler,
    )
    from torch.export import Dim, export

    proposals = Dim("dflash_proposals", min=1, max=max_draft_tokens)
    temperature = torch.tensor([1.0])
    top_k = torch.tensor([0], dtype=torch.long)
    top_p = torch.tensor([1.0])
    return {
        "dflash_sample_tokens": export(
            DFlashTokenSampler(),
            (torch.zeros(max_draft_tokens, vocab_size), temperature, top_k, top_p),
            dynamic_shapes=({0: proposals}, None, None, None),
            strict=True,
        ),
        "dflash_verify_speculative": export(
            DFlashSpeculativeVerifier(),
            (
                torch.zeros(max_draft_tokens + 1, vocab_size),
                torch.zeros(max_draft_tokens, vocab_size),
                torch.zeros(max_draft_tokens + 1, dtype=torch.long),
                temperature,
                top_k,
                top_p,
                torch.tensor([False]),
            ),
            dynamic_shapes=(
                {0: proposals + 1},
                {0: proposals},
                {0: proposals + 1},
                None,
                None,
                None,
                None,
            ),
            strict=True,
        ),
    }


STATIC_DRAFT_PREFIX = "draft_forward_"
VERIFY_METHOD = "dflash_verify"
VERIFY_GUMBEL_METHOD = "dflash_verify_gumbel"
VERIFY_ARGMAX_METHOD = "dflash_verify_argmax"
SELECTOR_TOP_K_METHOD = "get_dflash_selector_top_k"
DFLASH2_SAMPLE_METHOD = "dflash2_sample"
TARGET_SAMPLE_METHOD = "dflash_target_sample"


def cuda_owner_verifier_programs(
    vocab_size: int, max_owners: int, block: int, selector_top_k: int = 0
) -> dict[str, torch.export.ExportedProgram]:
    """Export target verification, target row sampling and DFlash2 proposal
    sampling.

    Like the solo sampler, the Gumbel methods serve every temperature, and zero
    selects the argmax. ``dflash2_sample`` couples DFlash2 proposals to the
    target's samples. ``dflash_verify`` keeps rejection sampling for top-k and
    top-p. As the solo sampler keeps ``sample_argmax``, ``dflash_verify_argmax``
    verifies greedy owners without computing the Gumbel noise.
    """
    from executorch.examples.models.muse_glimmer.export.export_solo import (
        MAX_SAMPLE_ROWS,
    )
    from executorch.examples.models.muse_glimmer.model.dflash_token_sampler import (
        DFlash2Sampler,
        DFlashOwnerArgmaxVerifier,
        DFlashOwnerGumbelVerifier,
        DFlashOwnerVerifier,
        DFlashTargetSampler,
    )
    from torch.export import Dim, export

    if block < 3:
        raise ValueError("CUDA DFlash verifiers need a block of at least 3")
    owners = (
        Dim("verify_owners", min=1, max=max_owners) if max_owners > 1 else Dim.STATIC
    )
    # A one-proposal width would specialize its size-1 proposal axis.
    width = Dim("verify_width", min=3, max=block)
    logits = torch.zeros(max_owners, block, vocab_size)
    candidates = torch.zeros(max_owners, block, dtype=torch.long)
    params = torch.zeros(max_owners, block + 3)
    temperature = torch.ones(max_owners)
    keys = torch.zeros(max_owners, 2, dtype=torch.long)
    owner_shape = {0: owners}
    methods = {
        VERIFY_METHOD: export(
            DFlashOwnerVerifier(),
            (logits, candidates, params),
            dynamic_shapes=(
                {0: owners, 1: width},
                {0: owners, 1: width},
                {0: owners, 1: width + 3},
            ),
            strict=True,
        ),
        VERIFY_GUMBEL_METHOD: export(
            DFlashOwnerGumbelVerifier(),
            (logits, candidates, temperature, keys),
            dynamic_shapes=(
                {0: owners, 1: width},
                {0: owners, 1: width},
                owner_shape,
                owner_shape,
            ),
            strict=True,
        ),
        VERIFY_ARGMAX_METHOD: export(
            DFlashOwnerArgmaxVerifier(),
            (logits, candidates),
            dynamic_shapes=({0: owners, 1: width}, {0: owners, 1: width}),
            strict=True,
        ),
    }
    # Coupled target rows outside verification, as many as the target
    # samplers take.
    max_rows = MAX_SAMPLE_ROWS
    rows = {0: Dim("gumbel_rows", min=1, max=max_rows)}
    methods[TARGET_SAMPLE_METHOD] = export(
        DFlashTargetSampler(),
        (
            torch.zeros(max_rows, vocab_size),
            torch.ones(max_rows),
            torch.zeros(max_rows, 2, dtype=torch.long),
        ),
        dynamic_shapes=(rows, rows, rows),
        strict=True,
    )
    if selector_top_k:
        # Register the CUDA Triton implementation used by the exported sampler.
        from executorch.examples.models.muse_glimmer.source_transformations import (  # noqa: F401
            cuda,
        )

        # CUDA's off-graph draft keeps both of these outputs on device.
        proposals = Dim("sample_proposals", min=1, max=block - 1)
        shape = {0: owners, 1: proposals}
        ids = torch.zeros(max_owners, block - 1, selector_top_k, dtype=torch.long)
        scores = torch.zeros(*ids.shape, selector_top_k)
        methods[DFLASH2_SAMPLE_METHOD] = export(
            DFlash2Sampler(),
            (ids, scores, temperature, keys),
            dynamic_shapes=(shape, shape, owner_shape, owner_shape),
            strict=True,
        )
    return methods


def _cuda_propagate_device_config() -> dict[str, PropagateDeviceConfig]:
    """Keeps the speculative chain's vocabulary-wide tensors on the device."""
    from executorch.exir.passes.propagate_device_pass import PropagateDeviceConfig

    device_resident = PropagateDeviceConfig(
        skip_h2d_for_method_inputs=True,
        skip_d2h_for_method_outputs=True,
    )
    draft = PropagateDeviceConfig(skip_d2h_for_method_outputs=True)
    return {
        "embed_text": device_resident,
        "target_forward_from_embeddings": device_resident,
        "target_prefill_from_embeddings": device_resident,
        "draft_forward": draft,
        "draft_prefill": draft,
        "dflash_sample_tokens": device_resident,
        "dflash_verify_speculative": device_resident,
    }


def _load_target(
    target_gguf,
    target_mlx,
    target_torchao,
    backend,
    activation_dtype,
    max_seq_len,
    use_offgraph_kv_cache,
):
    from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
        load_gguf_model,
        load_mlx_model,
        load_torchao_model,
    )

    if sum(src is not None for src in (target_gguf, target_mlx, target_torchao)) != 1:
        raise ValueError("Choose exactly one target checkpoint")
    options = {"activation_dtype": activation_dtype, "max_seq_len": max_seq_len}
    if use_offgraph_kv_cache:
        options["defer_runtime_buffers"] = True
        # As in export_solo.py: CUDA takes --max-seq-len, MLX off-graph export
        # the checkpoint's native context.
        if backend == "mlx":
            options["max_seq_len"] = None
    if target_torchao is not None:
        return load_torchao_model(target_torchao, backend=backend, **options)
    if target_mlx is not None:
        return load_mlx_model(target_mlx, backend=backend, **options)
    return load_gguf_model(target_gguf, backend=backend, **options)


def _check_target_kv_cache_dtype(
    kv_cache_dtype: str, backend: str, use_offgraph_kv_cache: bool, kv_layout: str
) -> None:
    if kv_cache_dtype not in common.KV_CACHE_DTYPES:
        raise ValueError(
            f"kv_cache_dtype must be one of {common.KV_CACHE_DTYPES}, "
            f"got {kv_cache_dtype!r}"
        )
    if kv_cache_dtype != "bf16" and not (
        backend == "cuda" and use_offgraph_kv_cache and kv_layout == "sequence"
    ):
        raise ValueError(
            f"kv_cache_dtype={kv_cache_dtype!r} requires the CUDA off-graph KV "
            "cache in the sequence layout"
        )


def _check_nvfp4_target(
    target_model: torch.nn.Module,
    backend: str,
    use_offgraph_kv_cache: bool,
    kv_layout: str,
) -> None:
    """Refuse what a loaded CUDA target with NVFP4 weights cannot export with,
    before anything is traced: the in-graph cache, the cell layout, and the
    FP32 prefill output policy, whose multi-row K/V and hidden taps neither
    the off-graph KV cache nor the DFlash draft takes."""
    if backend != "cuda":
        return
    from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor

    if not any(isinstance(p, CudaNVFP4Tensor) for p in target_model.parameters()):
        return
    if not (use_offgraph_kv_cache and kv_layout == "sequence"):
        raise ValueError(
            "NVFP4 DFlash targets require --use-offgraph-kv-cache and "
            "--kv-layout sequence"
        )
    common.check_nvfp4_prefill_output()


def _draft_loader(
    draft_gguf, draft_mlx, draft_modelopt, backend, use_offgraph_kv_cache
):
    """The one draft checkpoint's loader, its path, and a check of its config
    to run before any weights load."""
    from executorch.examples.models.muse_glimmer.loaders import dflash_loader

    drafts = [
        (path, load, read)
        for path, load, read in (
            (
                draft_gguf,
                dflash_loader.load_dflash_gguf,
                dflash_loader.read_dflash_gguf_config,
            ),
            (
                draft_mlx,
                dflash_loader.load_dflash_mlx,
                dflash_loader.read_dflash_mlx_config,
            ),
            (
                draft_modelopt,
                dflash_loader.load_dflash_modelopt,
                dflash_loader.read_dflash_modelopt_config,
            ),
        )
        if path is not None
    ]
    if len(drafts) != 1:
        raise ValueError("Choose exactly one draft checkpoint")
    if draft_modelopt is not None:
        if not (backend == "cuda" and use_offgraph_kv_cache):
            raise ValueError(
                "A ModelOpt NVFP4 draft requires the CUDA backend with an off-graph "
                "KV cache"
            )
        # The draft's NVFP4 K/V feed the off-graph cache whatever the target.
        common.check_nvfp4_prefill_output()
    path, load, read = drafts[0]

    def check_config():
        config = read(path)
        if draft_mlx is None:
            validate_dflash_export_options(backend, use_offgraph_kv_cache, config)

    return load, path, check_config


def export_dflash(
    output_dir: str,
    target_gguf: str | None = None,
    target_mlx: str | None = None,
    draft_gguf: str | None = None,
    draft_mlx: str | None = None,
    max_seq_len: int = 131072,
    activation_dtype: torch.dtype = torch.bfloat16,
    backend: str = "mlx",
    mmproj: str | None = None,
    max_vision_patches: int = 16384,
    use_offgraph_kv_cache: bool = False,
    max_step_tokens: int = 4096,
    max_cells: int = 65536,
    draft_max_cells: int | None = None,
    max_draft_owners: int = 4,
    forward_sizes=None,
    kv_layout: str = "cell",
    max_kv_seqs: int = 4,
    *,
    target_torchao: str | None = None,
    draft_modelopt: str | None = None,
    kv_cache_dtype: str = "bf16",
    helion_attention: bool = False,
    helion_q4_gemm: bool = False,
    helion_capability: tuple[int, int] | None = None,
    nvfp4_attn_act: str | None = None,
    vision_pos_emb_ij: bool = False,
    vision_video: bool = False,
    min_glibc_version: str | None = None,
) -> None:
    """Export DFlash target + draft to one CUDA or MLX .pte.

    Choose a GGUF, MLX-affine, or TorchAO target, and a GGUF, MLX-affine or
    (CUDA) ModelOpt W4A16 NVFP4 draft, whose NVFP4 linears take BF16
    activations. TorchAO targets require BF16 activations and an off-graph KV cache;
    NVFP4 ones also the CUDA backend and the sequence ``kv_layout``.
    Supplying ``mmproj`` adds the ordinary target vision encoder.
    ``kv_cache_dtype`` sets the target's off-graph CUDA KV cache, BF16,
    q4_gs32_zpf16 or NVFP4 on its full-attention layers whatever its weights
    (see ``export_cuda_batching``); the draft keeps a BF16 cache. NVFP4
    target linears take the activation dtypes of ``export_solo``
    (``apply_nvfp4_attn_act``); the draft calls the target's LM head, so its
    logits also take BF16 activations.
    ``helion_attention`` also exports the target's prefill method with the CUDA
    backend's Helion attention swap on (``export_cuda_batching``), and with
    ``helion_q4_gemm`` that method's q4_zpf16_a8 prefill GEMMs on Helion's kernels.
    ``helion_capability`` names the GPU those kernels are for; exported on
    another, that method compiles the default kernels (``export_cuda_batching``).
    ``min_glibc_version`` fails a CUDA export whose libraries need a newer glibc.
    """
    from executorch.examples.models.muse_glimmer.export.export_solo import (
        _HELION_CAPABILITY_ERROR,
        apply_nvfp4_attn_act,
        check_nvfp4_attn_act,
    )

    validate_dflash_export_options(backend, use_offgraph_kv_cache)
    common.check_min_glibc_version(backend, min_glibc_version)
    if helion_attention and not (backend == "cuda" and use_offgraph_kv_cache):
        raise ValueError("helion_attention requires the CUDA off-graph KV cache")
    if helion_capability is not None and not helion_attention:
        raise ValueError(_HELION_CAPABILITY_ERROR)
    check_nvfp4_attn_act(backend, nvfp4_attn_act)
    if vision_video:
        if not mmproj:
            raise ValueError("vision_video requires an mmproj")
        common.validate_video_vision_export(
            backend, use_offgraph_kv_cache, max_vision_patches
        )
    load_draft, draft_path, check_draft_config = _draft_loader(
        draft_gguf, draft_mlx, draft_modelopt, backend, use_offgraph_kv_cache
    )
    _check_target_kv_cache_dtype(
        kv_cache_dtype, backend, use_offgraph_kv_cache, kv_layout
    )
    if target_torchao is not None:
        common.validate_torchao_export(
            backend,
            activation_dtype,
            use_offgraph_kv_cache=use_offgraph_kv_cache,
            nvfp4=common.is_nvfp4_torchao_checkpoint(target_torchao),
            vision=mmproj is not None,
            dflash=True,
            kv_layout=kv_layout,
        )

    import executorch.extension.llm.export.gguf  # noqa: F401
    import executorch.extension.llm.export.int4  # noqa: F401

    check_draft_config()

    # -- Load target model --
    print("=" * 60)
    print("Loading target model...")
    print("=" * 60)
    target_model, target_config = _load_target(
        target_gguf,
        target_mlx,
        target_torchao,
        backend,
        activation_dtype,
        max_seq_len,
        use_offgraph_kv_cache,
    )

    _check_nvfp4_target(target_model, backend, use_offgraph_kv_cache, kv_layout)
    if kv_cache_dtype == "nvfp4":
        # export_cuda_batching checks it too; checked here before the draft
        # loads.
        common.check_nvfp4_kv_columns(target_model)
    # All transformed target entry points cast through this shared contract.
    target_model.activation_dtype = activation_dtype
    apply_nvfp4_attn_act(target_model, backend, nvfp4_attn_act)
    if use_offgraph_kv_cache:
        max_seq_len = target_config.max_seq_len

    # -- Load draft model --
    print("=" * 60)
    print("Loading draft model...")
    print("=" * 60)
    draft_model, draft_config = load_draft(
        draft_path,
        backend=backend,
        max_seq_len=max_seq_len,
        activation_dtype=activation_dtype,
    )

    vision_model = None
    pos_embed_table = None
    if mmproj is not None:
        from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
            load_mmproj_vision_model,
        )

        print("=" * 60)
        print("Loading vision encoder...")
        print("=" * 60)
        from executorch.examples.models.muse_glimmer.vision.precompute import (
            MuseGlimmerVisionConfig,
        )

        vision_model, pos_embed_table, _ = load_mmproj_vision_model(
            mmproj,
            config=MuseGlimmerVisionConfig(
                pos_emb_ij=vision_pos_emb_ij or vision_video,
                enable_video=vision_video,
            ),
            backend=backend,
            activation_dtype=activation_dtype,
        )

    if use_offgraph_kv_cache and backend == "cuda":
        from executorch.examples.models.muse_glimmer.export.export_solo import (
            DEFAULT_FORWARD_SIZES,
            export_cuda_batching,
        )

        export_cuda_batching(
            target_model,
            target_config,
            output_dir,
            max_step_tokens=max_step_tokens,
            max_cells=max_cells,
            forward_sizes=(
                DEFAULT_FORWARD_SIZES if forward_sizes is None else forward_sizes
            ),
            dflash_draft=draft_model,
            max_draft_owners=max_draft_owners,
            draft_max_cells=draft_max_cells,
            vision_model=vision_model,
            pos_embed_table=pos_embed_table,
            max_vision_patches=max_vision_patches,
            kv_layout=kv_layout,
            max_kv_seqs=max_kv_seqs,
            kv_cache_dtype=kv_cache_dtype,
            helion_attention=helion_attention,
            helion_q4_gemm=helion_q4_gemm,
            helion_capability=helion_capability,
            min_glibc_version=min_glibc_version,
        )
        return

    backend_export = _export_dflash_mlx if backend == "mlx" else _export_dflash_cuda
    backend_export(
        target_model,
        target_config,
        draft_model,
        draft_config,
        vision_model,
        pos_embed_table,
        output_dir,
        max_seq_len,
        activation_dtype,
        max_vision_patches,
        **({"use_offgraph_kv_cache": True} if use_offgraph_kv_cache else {}),
        **({"min_glibc_version": min_glibc_version} if backend == "cuda" else {}),
    )


def _cuda_static_draft_programs(combined, block, hidden_width, max_owners, max_write):
    """Trace fixed owner counts that the CUDA runtime can capture in a graph."""
    from torch.export import export

    programs = {}
    with torch.no_grad():
        for count in range(1, max_owners + 1):
            width = count * block
            # Context and queries write 2 * width K/V rows into one step.
            if 2 * width > max_write:
                break
            programs[f"{STATIC_DRAFT_PREFIX}{count}"] = export(
                combined,
                (
                    torch.zeros((count, block), dtype=torch.long),
                    torch.zeros(
                        (1, width, hidden_width),
                        dtype=torch.bfloat16,
                    ),
                    torch.arange(2 * width, dtype=torch.long),
                    torch.arange(2 * width, dtype=torch.long),
                ),
                strict=True,
            )
    return programs


def prepare_cuda_packed_draft(
    target_model,
    target_config,
    draft_model,
    *,
    max_step_tokens: int,
    max_cells: int,
    max_owners: int,
    kv_layout: str = "cell",
    max_kv_seqs: int = 4,
):
    """Trace the packed draft and publish its independent cache geometry.

    On the sequence layout the draft keeps one private history per resident
    session. Sliding layers use a symmetric per-query window; flat layers see
    all of the context and draft block.
    """
    from executorch.examples.models.muse_glimmer.export.export_solo import (
        batched_sequence_manifest,
        cell_manifest,
        DRAFT_MAX_KV_SEQS_METHOD,
    )
    from executorch.examples.models.muse_glimmer.model.dflash_model import (
        DFlashPackedExportModel,
    )
    from executorch.examples.models.muse_glimmer.source_transformations.cuda import (
        add_dflash_hidden_tapping,
        dflash2_top_candidates,
        enable_dflash_offgraph_kv_cache,
        offgraph_kv_cache_geometry,
    )
    from torch.export import Dim, export

    config = draft_model.config
    block = config.block_size
    if (
        type(block) is not int
        or block < 2
        or type(max_owners) is not int
        or not 1 <= max_owners <= 4
    ):
        raise ValueError("packed DFlash requires a trained block >= 2 and 1..4 owners")
    if type(max_step_tokens) is not int or max_step_tokens < 2:
        raise ValueError("packed DFlash max_step_tokens must be an integer >= 2")
    max_write = max_step_tokens + max_owners * block
    if kv_layout not in ("cell", "sequence"):
        raise ValueError(f"kv_layout must be 'cell' or 'sequence', got {kv_layout!r}")
    sequence_layout = kv_layout == "sequence"
    if sequence_layout and (type(max_kv_seqs) is not int or max_kv_seqs <= 0):
        raise ValueError("the sequence layout needs max_kv_seqs > 0")
    if not sequence_layout and (type(max_cells) is not int or max_cells <= max_write):
        raise ValueError("draft max_cells must exceed context plus all owner blocks")
    if config.dim != target_config.dim:
        raise ValueError("draft and target hidden dimensions must agree")
    if target_model.activation_dtype != torch.bfloat16:
        raise ValueError("CUDA packed DFlash requires bfloat16 activations")
    if not 0 <= config.mask_token_id < target_config.vocab_size or (
        config.selector_top_k and config.vocab_size != target_config.vocab_size
    ):
        raise ValueError(
            "draft mask_token_id must be in the target vocabulary, whose "
            f"{target_config.vocab_size} tokens a DFlash2 selector must cover "
            f"(draft vocabulary {config.vocab_size})"
        )
    add_dflash_hidden_tapping(target_model, list(config.target_layers))
    from executorch.examples.models.gemma4_31b.cuda_packers import (
        convert_quantized_tensors_for_cuda,
    )

    convert_quantized_tensors_for_cuda(draft_model)
    draft_model.to(torch.bfloat16)
    single_manifest = enable_dflash_offgraph_kv_cache(draft_model, max_write)
    manifest = (
        batched_sequence_manifest(
            single_manifest, max_kv_seqs, causal=False, symmetric_window=True
        )
        if sequence_layout
        else cell_manifest(single_manifest, max_cells)
    )
    combined = DFlashPackedExportModel(
        target_model, draft_model, dflash2_top_candidates
    )
    owners = (
        Dim.STATIC if max_owners == 1 else Dim("draft_owners", min=1, max=max_owners)
    )
    context = Dim("draft_new_context", min=0, max=max_step_tokens)
    kv_width = (
        context + block
        if max_owners == 1
        else Dim("draft_kv_width", min=block, max=max_write)
    )
    sample_owners = min(2, max_owners)
    sample_queries = sample_owners * block
    proposal_inputs, proposal_shapes = (), ()
    if config.selector_top_k:
        proposal_inputs = (torch.arange(1, block),)
        proposal_shapes = (
            {0: Dim("draft_proposals", min=1, max=block - 1)} if block > 2 else None,
        )
    with torch.no_grad():
        program = export(
            combined,
            (
                torch.zeros((sample_owners, block), dtype=torch.long),
                torch.zeros(
                    (1, 2, config.n_target_layers * config.dim), dtype=torch.bfloat16
                ),
                torch.arange(2 + sample_queries, dtype=torch.long),
                torch.arange(2 + sample_queries, dtype=torch.long),
            )
            + proposal_inputs,
            dynamic_shapes=(
                {0: owners} if max_owners > 1 else None,
                {1: context},
                {0: kv_width},
                {0: kv_width},
            )
            + proposal_shapes,
            strict=True,
        )
    programs = {"draft_forward": program}
    geometry = offgraph_kv_cache_geometry(draft_model)
    metadata = {
        key.replace("get_", "get_draft_", 1): value for key, value in geometry.items()
    }
    metadata.update(
        {
            "get_block_size": block,
            "get_mask_token_id": config.mask_token_id,
            "get_n_target_layers": config.n_target_layers,
            "get_dflash_target_layers": torch.tensor(
                config.target_layers, dtype=torch.int32
            ),
            "get_draft_max_step_tokens": max_write,
            "get_draft_max_owners": max_owners,
            "get_draft_dflash_block_size": block,
            "get_dflash_target_cache_key": "muse_glimmer_target",
            "get_dflash_draft_cache_key": "muse_glimmer_draft",
        }
    )
    if config.selector_top_k:
        # One dynamic method projects the prefix chosen at worker startup.
        # Capturing the full prefix would add a static method per owner count.
        metadata[SELECTOR_TOP_K_METHOD] = config.selector_top_k
    else:
        programs.update(
            _cuda_static_draft_programs(
                combined,
                block,
                config.n_target_layers * config.dim,
                max_owners,
                max_write,
            )
        )
    if sequence_layout:
        metadata[DRAFT_MAX_KV_SEQS_METHOD] = max_kv_seqs
        # Fixes each sequence column's rows, which the runtime must match.
        metadata["get_draft_offgraph_kv_seq_capacity"] = json.loads(single_manifest)[
            "maximum_capacity"
        ]
    else:
        metadata["get_draft_offgraph_kv_max_cells"] = max_cells
    return programs, manifest, metadata


def _dflash_constant_methods(
    *,
    target_config,
    draft_config,
    max_prefill: int,
    activation_dtype: torch.dtype,
    mutable_buffer_metadata: str,
    exported_block_size: int,
    has_vision: bool,
    max_vision_patches: int,
    vision_pos_emb_ij: bool = False,
) -> dict[str, object]:
    """Constant methods baked into the .pte and read back by the runners.

    ``use_kv_cache`` / ``use_sdpa_with_kv_cache`` / ``enable_dynamic_shape`` /
    ``get_vocab_size`` are the standard ExecuTorch LLM metadata keys read by
    ``llm::get_llm_metadata``; the rest are muse_glimmer-specific.
    """
    constant_methods: dict[str, object] = {
        "get_max_seq_len": target_config.max_seq_len,
        "get_vocab_size": target_config.vocab_size,
        "get_max_prefill_chunk": max_prefill,
        "get_activation_dtype": common.activation_dtype_tag(activation_dtype),
        "get_mutable_buffer_metadata": mutable_buffer_metadata,
        "get_block_size": exported_block_size,
        "get_mask_token_id": draft_config.mask_token_id,
        "get_n_target_layers": draft_config.n_target_layers,
        SELECTOR_TOP_K_METHOD: draft_config.selector_top_k,
        "get_draft_sliding_window": (
            draft_config.sliding_window or 0
            if draft_config.sliding_window_pattern is not None
            and all(draft_config.sliding_window_pattern)
            else 0
        ),
        "use_kv_cache": True,
        "use_sdpa_with_kv_cache": False,
        "enable_dynamic_shape": True,
        "has_vision_encoder": has_vision,
    }
    if has_vision:
        constant_methods["get_vision_hidden_size"] = target_config.dim
        constant_methods["get_max_vision_patches"] = int(max_vision_patches)
        # Absent means the legacy xy position grid, so older exports keep it.
        if vision_pos_emb_ij:
            constant_methods["get_vision_pos_emb_ij"] = True
    return constant_methods


def _export_dflash_mlx(
    target_model,
    target_config,
    draft_model,
    draft_config,
    vision_model,
    pos_embed_table,
    output_dir: str,
    max_seq_len: int,
    activation_dtype: torch.dtype,
    max_vision_patches: int,
    use_offgraph_kv_cache: bool = False,
) -> None:
    """Export the MLX DFlash contract.

    Always ``embed_text`` + ``target_forward_from_embeddings`` + ``draft_forward``,
    with ``vision_encoder`` appended when a vision tower is present.
    """
    import executorch.backends.mlx.custom_kernel_ops.gguf.patterns  # noqa: F401
    import executorch.backends.mlx.patterns  # noqa: F401

    # Register block-scaled MLX target/draft checkpoint export ops.
    import executorch.extension.llm.export.mx  # noqa: F401
    import executorch.extension.llm.export.nvfp4  # noqa: F401
    from executorch.backends.mlx import MLXPartitioner
    from executorch.backends.mlx.passes import get_default_passes
    from executorch.examples.models.muse_glimmer.model.dflash_model import (
        MuseGlimmerWithDFlash,
    )
    from executorch.examples.models.muse_glimmer.model.model import (
        materialize_runtime_buffers,
    )
    from executorch.examples.models.muse_glimmer.source_transformations.mlx import (
        dflash_mlx_source_transformations,
        mlx_source_transformations_dflash_target,
    )
    from executorch.exir import (
        EdgeCompileConfig,
        ExecutorchBackendConfig,
        to_edge_transform_and_lower,
    )
    from executorch.exir.passes import MemoryPlanningPass
    from executorch.exir.passes.propagate_device_pass import PropagateDeviceConfig
    from torch.export import Dim, export

    max_prefill = min(512, target_config.max_seq_len) if use_offgraph_kv_cache else 512
    exported_block_size = draft_config.block_size
    if use_offgraph_kv_cache and not 2 <= exported_block_size <= max_prefill:
        raise ValueError(
            f"DFlash block must fit the target forward bound: block_size={exported_block_size}, "
            f"expected 2 <= block_size <= {max_prefill}"
        )

    torchao_target = common.has_torchao_8da4w_weights(target_model)
    if torchao_target:
        common.validate_torchao_export(
            "mlx", activation_dtype, use_offgraph_kv_cache=use_offgraph_kv_cache
        )
        common.transform_torchao_model_for_mlx(target_model)

    print("Applying target MLX source transforms (with hidden tapping)...")
    mlx_source_transformations_dflash_target(
        target_model,
        target_layer_ids=draft_config.target_layers,
        dtype=activation_dtype,
        max_write_len=max_prefill,
        use_offgraph_kv_cache=use_offgraph_kv_cache,
    )
    materialize_runtime_buffers(target_model, dtype=activation_dtype)

    print("Applying draft MLX source transforms...")
    draft_model = dflash_mlx_source_transformations(
        draft_model,
        max_context_length=max_seq_len,
        dtype=activation_dtype,
        sliding_window=draft_config.sliding_window,
        sliding_window_pattern=draft_config.sliding_window_pattern,
        max_write_len=max_prefill,
        use_offgraph_kv_cache=use_offgraph_kv_cache,
    )

    combined = MuseGlimmerWithDFlash(
        target_model, draft_model, target_config, draft_config
    )

    # The draft always needs matching activation and weight-scale dtypes.
    # Retain checkpoint metadata, FP32 norm gains and FP32 runtime constants
    # on a TorchAO target or one with FP32 norm gains, as in the solo exporter.
    if torchao_target or target_config.fp32_norm_gains:
        draft_model.to(activation_dtype)
    else:
        combined.to(activation_dtype)

    # -- Export the target contract --
    target_seq_dim = Dim("target_seq_len", min=1, max=max_prefill)
    target_tokens = torch.tensor([[0, 1]], dtype=torch.long)
    target_input_pos = torch.arange(target_tokens.size(1), dtype=torch.long)

    print("=" * 60)
    print("Exporting target_forward_from_embeddings...")
    print("=" * 60)
    with (
        common.BoundMethodForward(combined, combined.target_forward_from_embeddings),
        torch.no_grad(),
    ):
        target_from_embeddings_ep = export(
            combined,
            (
                torch.zeros(
                    (1, target_tokens.size(1), target_config.dim),
                    dtype=target_model.activation_dtype,
                ),
                target_input_pos,
            )
            + ((target_input_pos.clone(),) if use_offgraph_kv_cache else ()),
            dynamic_shapes=({1: target_seq_dim}, {0: target_seq_dim})
            + (
                ({0: Dim("selected_rows", min=1, max=max_prefill)},)
                if use_offgraph_kv_cache
                else ()
            ),
            strict=True,
        )

    embed_seq_dim = Dim("embed_seq_len", min=1, max=max_prefill)
    print("=" * 60)
    print("Exporting embed_text...")
    print("=" * 60)
    with common.BoundMethodForward(combined, combined.embed_text), torch.no_grad():
        embed_text_ep = export(
            combined,
            (target_tokens,),
            dynamic_shapes=({1: embed_seq_dim},),
            strict=True,
        )

    vision_ep = None
    vision_pos_emb_ij = vision_model is not None and vision_model.config.pos_emb_ij
    if vision_model is not None:
        print("=" * 60)
        vision_ep = common.export_vision_encoder(
            vision_model, pos_embed_table, max_vision_patches
        )
        print("=" * 60)

    # -- Export draft method --
    print("=" * 60)
    print("Exporting draft_forward...")
    print("=" * 60)
    n_target = draft_config.n_target_layers
    dim = draft_config.dim

    # Original DFlash varies the block length in [2, block_size]. DFlash2 keeps
    # the trained block and varies the proposal prefix after the draft layers.
    block_dim = (
        Dim.STATIC
        if draft_config.selector_top_k
        or (use_offgraph_kv_cache and exported_block_size == 2)
        else Dim("block_len", min=2, max=exported_block_size)
    )
    new_ctx_dim = Dim("new_ctx_len", min=1, max=max_prefill)

    # input_pos for draft: [ctx_start_pos] — cache write offset
    draft_input_pos = torch.tensor([0], dtype=torch.long)
    draft_extra, draft_shapes = (), None
    sample_queries = exported_block_size
    sample_owners, owner_dim = 1, Dim.STATIC
    if use_offgraph_kv_cache:
        max_owners = max_prefill // exported_block_size
        owner_dim = Dim("draft_owners", min=1, max=max_owners) if max_owners > 1 else 1
        sample_owners = min(2, max_owners)
        sample_queries *= sample_owners
        new_ctx_dim = Dim("new_ctx_len", min=0, max=max_prefill)
        draft_input_pos = torch.arange(2 + sample_queries, dtype=torch.long)
        draft_extra = (torch.arange(2 + sample_queries, dtype=torch.long),)
        draft_shapes = {0: Dim.AUTO}

    proposal_inputs, proposal_shapes = (), ()
    if draft_config.selector_top_k:
        proposal_inputs = (torch.arange(1, exported_block_size),)
        proposal_shapes = (
            (
                {0: Dim("draft_proposals", min=1, max=exported_block_size - 1)}
                if exported_block_size > 2
                else None
            ),
        )
    with common.BoundMethodForward(combined, combined.draft_forward), torch.no_grad():
        draft_ep = export(
            combined,
            (
                torch.zeros((sample_owners, exported_block_size), dtype=torch.long),
                torch.randn(1, 2, n_target * dim, dtype=activation_dtype),
                draft_input_pos,
            )
            + draft_extra
            + proposal_inputs,
            dynamic_shapes=(
                {0: owner_dim, 1: block_dim},
                {1: new_ctx_dim},
                draft_shapes,
            )
            + ((draft_shapes,) if use_offgraph_kv_cache else ())
            + proposal_shapes,
            strict=True,
        )

    mutable_buffer_metadata = common.mutable_buffer_metadata(combined)
    del combined, target_model, draft_model
    if vision_model is not None:
        del vision_model
    gc.collect()

    # -- Lower to ExecuTorch --
    print("=" * 60)
    print("Lowering to ExecuTorch with MLX backend...")
    print("=" * 60)
    methods = {
        (
            "forward_from_embeddings"
            if use_offgraph_kv_cache
            else "target_forward_from_embeddings"
        ): target_from_embeddings_ep,
        "embed_text": embed_text_ep,
        "draft_forward": draft_ep,
    }
    if vision_ep is not None:
        methods["vision_encoder"] = vision_ep
    partitioner = {name: [MLXPartitioner()] for name in methods}

    constant_methods = _dflash_constant_methods(
        target_config=target_config,
        draft_config=draft_config,
        max_prefill=max_prefill,
        activation_dtype=activation_dtype,
        mutable_buffer_metadata=mutable_buffer_metadata,
        exported_block_size=exported_block_size,
        has_vision=vision_ep is not None,
        max_vision_patches=max_vision_patches,
        vision_pos_emb_ij=vision_pos_emb_ij,
    )

    if use_offgraph_kv_cache:
        from executorch.examples.models.muse_glimmer.export.export_solo import (
            _solo_constant_methods,
        )
        from executorch.extension.llm.export.model_metadata import write_cache_geometry

        constant_methods.pop("get_mutable_buffer_metadata")
        constant_methods.update(
            _solo_constant_methods(
                config=target_config,
                max_prefill=max_prefill,
                activation_dtype=activation_dtype,
                mutable_buffer_metadata=None,
                has_vision=vision_ep is not None,
                max_vision_patches=max_vision_patches,
                use_offgraph_kv_cache=True,
                vision_pos_emb_ij=vision_pos_emb_ij,
            )
        )
        draft_geometry = write_cache_geometry(
            [draft_config.n_kv_heads] * draft_config.n_layers,
            [draft_config.head_dim] * draft_config.n_layers,
            [
                draft_config.sliding_window if sliding else 0
                for sliding in (
                    draft_config.sliding_window_pattern
                    or [False] * draft_config.n_layers
                )
            ],
        )
        constant_methods.update(
            {
                key.replace("get_", "get_draft_", 1): value
                for key, value in draft_geometry.items()
            }
        )

    et_prog = to_edge_transform_and_lower(
        methods,
        transform_passes=get_default_passes(
            allow_lossy_rms_norm_weight_casts=not (
                torchao_target or target_config.fp32_norm_gains
            )
        ),
        partitioner=partitioner,
        compile_config=EdgeCompileConfig(
            _check_ir_validity=False,
            _skip_dim_order=True,
        ),
        constant_methods=constant_methods,
    )

    del target_from_embeddings_ep, embed_text_ep, draft_ep, vision_ep
    gc.collect()

    et_program = et_prog.to_executorch(
        config=ExecutorchBackendConfig(
            extract_delegate_segments=True,
            do_quant_fusion_and_const_prop=False,
            memory_planning_pass=MemoryPlanningPass(
                alloc_graph_input=False,
                share_mutable_buffers=_share_graph_mutable_buffers("mlx"),
            ),
            emit_mutable_buffer_names=True,
            propagate_device_config=PropagateDeviceConfig(),
        ),
    )

    del et_prog
    gc.collect()

    common.save_pte(et_program, output_dir, pos_embed_table)
    print(f"Done. Methods: {', '.join(methods)}")


def _export_dflash_cuda(
    target_model,
    target_config,
    draft_model,
    draft_config,
    vision_model,
    pos_embed_table,
    output_dir: str,
    max_seq_len: int,
    activation_dtype: torch.dtype,
    max_vision_patches: int,
    min_glibc_version: str | None = None,
) -> None:
    """Export the CUDA DFlash contract.

    Text and vision share the embeddings-based target methods. Vision adds
    ``vision_encoder`` without changing the text contract.
    """
    # Register CUDA quantized tensor linear dispatch before torch.export.
    import executorch.backends.cuda.quantize_op_dispatch  # noqa: F401
    import torch._inductor.config as inductor_config
    from executorch.backends.cuda.cuda_backend import CudaBackend
    from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
    from executorch.examples.models.gemma4_31b.cuda_packers import (
        convert_quantized_tensors_for_cuda,
    )
    from executorch.examples.models.muse_glimmer.model.dflash_model import (
        MuseGlimmerWithDFlash,
    )
    from executorch.examples.models.muse_glimmer.source_transformations.cuda import (
        add_dflash_hidden_tapping,
        cuda_source_transformations,
        dflash_cuda_source_transformations,
        materialize_dflash_runtime_buffers,
    )
    from executorch.exir import (
        EdgeCompileConfig,
        ExecutorchBackendConfig,
        to_edge_transform_and_lower,
    )
    from executorch.exir.backend.compile_spec_schema import CompileSpec
    from executorch.exir.passes import MemoryPlanningPass
    from torch.export import Dim, export

    max_prefill = 512
    has_vision = vision_model is not None
    vision_pos_emb_ij = has_vision and vision_model.config.pos_emb_ij

    print("Applying target CUDA source transforms (with hidden tapping)...")
    cuda_source_transformations(target_model)
    add_dflash_hidden_tapping(target_model, draft_config.target_layers)

    print("Applying draft CUDA source transforms...")
    dflash_cuda_source_transformations(draft_model)

    print("Converting draft quantized tensors for CUDA...")
    convert_quantized_tensors_for_cuda(draft_model)
    materialize_dflash_runtime_buffers(draft_model, dtype=activation_dtype)

    combined = MuseGlimmerWithDFlash(
        target_model, draft_model, target_config, draft_config
    )
    max_target_prefill = min(
        target_config.max_seq_len - 1, target_model._sliding_window * 2
    )
    target_model.set_max_prefill_chunk(max_target_prefill)

    # See _export_dflash_mlx: normalize params/buffers/scales to one dtype
    # before export so no mixed-precision promotion leaks into the graph.
    combined.to(activation_dtype)

    # -- Export the target contract --
    exported_block_size = min(draft_config.block_size, 16)
    target_max_len = exported_block_size
    target_seq_dim = Dim("target_seq_len", min=1, max=target_max_len)
    target_tokens = torch.arange(target_max_len, dtype=torch.long).unsqueeze(0)
    target_input_pos = torch.arange(target_tokens.size(1), dtype=torch.long)
    print("=" * 60)
    print("Exporting target_forward_from_embeddings...")
    print("=" * 60)
    with (
        common.BoundMethodForward(combined, combined.target_forward_from_embeddings),
        torch.no_grad(),
    ):
        target_from_embeddings_ep = export(
            combined,
            (
                torch.zeros(
                    (1, target_tokens.size(1), target_config.dim),
                    dtype=target_model.activation_dtype,
                ),
                target_input_pos,
            ),
            dynamic_shapes=({1: target_seq_dim}, {0: target_seq_dim}),
            strict=True,
        )

    # ``embed_text`` serves both the fixed-width verifier path and the
    # variable-width prefill path, so its input needs the same upper bound as
    # ``target_prefill_from_embeddings``.
    embed_max_len = _embed_text_max_len("cuda", target_max_len, max_target_prefill)
    embed_seq_dim = Dim("embed_seq_len", min=1, max=embed_max_len)
    print("=" * 60)
    print("Exporting embed_text...")
    print("=" * 60)
    with common.BoundMethodForward(combined, combined.embed_text), torch.no_grad():
        embed_text_ep = export(
            combined,
            (target_tokens,),
            dynamic_shapes=({1: embed_seq_dim},),
            strict=True,
        )

    vision_ep = None
    if has_vision:
        print("=" * 60)
        vision_ep = common.export_vision_encoder(
            vision_model, pos_embed_table, max_vision_patches
        )
        print("=" * 60)

    # -- Export the prefill contract --
    min_prefill = exported_block_size + 1
    target_prefill_dim = Dim(
        "target_prefill_seq_len", min=min_prefill, max=max_target_prefill
    )
    print("=" * 60)
    print(
        f"Exporting target_prefill_from_embeddings (T in [{min_prefill}, {max_target_prefill}])..."
    )
    print("=" * 60)
    with (
        common.BoundMethodForward(combined, combined.target_prefill_from_embeddings),
        torch.no_grad(),
    ):
        target_prefill_from_embeddings_ep = export(
            combined,
            (
                torch.zeros(
                    (1, max_target_prefill, target_config.dim),
                    dtype=activation_dtype,
                ),
                torch.arange(max_target_prefill, dtype=torch.long),
            ),
            dynamic_shapes=({1: target_prefill_dim}, {0: target_prefill_dim}),
            strict=True,
        )

    # -- Export draft methods --
    print("=" * 60)
    print("Exporting draft_forward...")
    print("=" * 60)
    n_target = draft_config.n_target_layers
    dim = draft_config.dim
    new_ctx_max = exported_block_size

    block_dim = Dim("block_len", min=2, max=exported_block_size)
    draft_input_pos = torch.tensor([0], dtype=torch.long)

    with common.BoundMethodForward(combined, combined.draft_forward), torch.no_grad():
        # Keep every input byte size fixed for CUDA Graph replay. The
        # valid-length scalar preserves cache/attention semantics when the
        # previous speculative step committed fewer positions than the input width.
        draft_ep = export(
            combined,
            (
                torch.tensor([[0] * exported_block_size], dtype=torch.long),
                torch.randn(1, new_ctx_max, n_target * dim, dtype=activation_dtype),
                draft_input_pos,
                torch.tensor([2], dtype=torch.long),
            ),
            dynamic_shapes=({1: block_dim}, None, None, None),
            strict=True,
        )

    max_draft_prefill = _max_draft_prefill_len(draft_config, max_target_prefill)
    draft_prefill_dim = Dim(
        "draft_prefill_seq_len", min=min_prefill, max=max_draft_prefill
    )
    print("=" * 60)
    print(f"Exporting draft_prefill (T in [{min_prefill}, {max_draft_prefill}])...")
    print("=" * 60)
    with common.BoundMethodForward(combined, combined.draft_prefill), torch.no_grad():
        draft_prefill_ep = export(
            combined,
            (
                torch.tensor([[0] * exported_block_size], dtype=torch.long),
                torch.randn(
                    1,
                    max_draft_prefill,
                    n_target * dim,
                    dtype=activation_dtype,
                ),
                draft_input_pos,
            ),
            dynamic_shapes=(
                {1: block_dim},
                {1: draft_prefill_dim},
                None,
            ),
            strict=True,
        )

    print("=" * 60)
    print("Exporting DFlash sampling methods...")
    print("=" * 60)
    sampler_methods = _export_cuda_sampler_methods(
        max_draft_tokens=exported_block_size - 1,
        vocab_size=target_config.vocab_size,
    )

    mutable_buffer_metadata = common.mutable_buffer_metadata(combined)
    del combined, target_model, draft_model
    if vision_model is not None:
        del vision_model
    gc.collect()

    # -- Lower to ExecuTorch --
    print("=" * 60)
    print("Lowering to ExecuTorch with CUDA backend...")
    print("=" * 60)
    inductor_config.coordinate_descent_tuning = False
    inductor_config.aot_inductor.compile_wrapper_opt_level = "O0"
    inductor_config.aot_inductor.precompile_headers = False
    if hasattr(inductor_config, "cpp_cache_precompile_headers"):
        inductor_config.cpp_cache_precompile_headers = False

    def cuda_partitioner(method: str) -> CudaPartitioner:
        return CudaPartitioner(
            [
                CudaBackend.generate_method_name_compile_spec(method),
                CompileSpec("low_memory_mode", b"ON"),
                *common.min_glibc_version_specs(min_glibc_version),
            ]
        )

    methods = {
        "target_forward_from_embeddings": target_from_embeddings_ep,
        "target_prefill_from_embeddings": target_prefill_from_embeddings_ep,
        "embed_text": embed_text_ep,
        "draft_forward": draft_ep,
        "draft_prefill": draft_prefill_ep,
        **sampler_methods,
    }
    if vision_ep is not None:
        methods["vision_encoder"] = vision_ep
    partitioner = {name: [cuda_partitioner(name)] for name in methods}

    constant_methods = _dflash_constant_methods(
        target_config=target_config,
        draft_config=draft_config,
        max_prefill=max_prefill,
        activation_dtype=activation_dtype,
        mutable_buffer_metadata=mutable_buffer_metadata,
        exported_block_size=exported_block_size,
        has_vision=has_vision,
        max_vision_patches=max_vision_patches,
        vision_pos_emb_ij=vision_pos_emb_ij,
    )
    constant_methods.update(
        {
            "get_min_target_prefill_chunk": min_prefill,
            "get_max_target_prefill_chunk": max_target_prefill,
            "get_min_draft_prefill_chunk": min_prefill,
            "get_max_draft_prefill_chunk": max_draft_prefill,
        }
    )

    et_prog = to_edge_transform_and_lower(
        methods,
        transform_passes=None,
        partitioner=partitioner,
        compile_config=EdgeCompileConfig(
            _check_ir_validity=False,
            _skip_dim_order=True,
        ),
        constant_methods=constant_methods,
    )

    del (
        target_prefill_from_embeddings_ep,
        target_from_embeddings_ep,
        embed_text_ep,
        draft_ep,
        draft_prefill_ep,
        sampler_methods,
        vision_ep,
    )
    gc.collect()

    et_program = et_prog.to_executorch(
        config=ExecutorchBackendConfig(
            extract_delegate_segments=True,
            do_quant_fusion_and_const_prop=True,
            memory_planning_pass=MemoryPlanningPass(
                alloc_graph_input=False,
                share_mutable_buffers=_share_graph_mutable_buffers("cuda"),
            ),
            emit_mutable_buffer_names=True,
            propagate_device_config=_cuda_propagate_device_config(),
        ),
    )

    del et_prog
    gc.collect()

    common.save_pte(et_program, output_dir, pos_embed_table)
    print(f"Done. Methods: {', '.join(methods)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export DFlash (target + draft) to ExecuTorch CUDA or MLX."
    )
    target_src = parser.add_mutually_exclusive_group(required=True)
    target_src.add_argument(
        "--target-gguf",
        default=None,
        help="Path to target GGUF (e.g. Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf).",
    )
    target_src.add_argument(
        "--target-mlx",
        default=None,
        help="Path to target MLX affine-quantized safetensors dir "
        "(e.g. an mlx_lm.convert output dir).",
    )
    target_src.add_argument(
        "--target-torchao",
        metavar="DIR",
        help="8da4w or NVFP4 target directory written by _quantize_ptq.py, or by "
        "loaders/convert_hf_checkpoint.py from the official INT4 checkpoint "
        "(model.pt and params.json). Requires BF16 activations and --use-offgraph-kv-cache; "
        "NVFP4 also requires --backend cuda and --kv-layout sequence.",
    )
    draft_src = parser.add_mutually_exclusive_group(required=True)
    draft_src.add_argument(
        "--draft-gguf",
        default=None,
        help="Path to draft DFlash GGUF (e.g. dflash-Muse-Glimmer-30B-Q4_K_M.gguf).",
    )
    draft_src.add_argument(
        "--draft-mlx",
        default=None,
        help="Path to an MLX affine-quantized DFlash draft dir "
        "(e.g. dflash-3l_wind2048-mlx-q5). Already quantized.",
    )
    draft_src.add_argument(
        "--draft-modelopt",
        metavar="DIR",
        default=None,
        help="CUDA: a ModelOpt W4A16_NVFP4 DFlash2 draft directory (config.json "
        "and model.safetensors). Its NVFP4 linears take BF16 activations.",
    )
    parser.add_argument(
        "--backend",
        default="mlx",
        choices=["cuda", "mlx"],
        help="ExecuTorch backend. Defaults to MLX.",
    )
    parser.add_argument(
        "--output-dir",
        default="./dflash_exports_mlx",
        help="Output directory for model.pte / model.ptd.",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=131072,
        help="Target context/KV cache size for CUDA and legacy MLX export. "
        "Ignored for MLX off-graph export, which uses the checkpoint's native "
        "context limit.",
    )
    parser.add_argument(
        "--mmproj",
        default=None,
        help="Optional Muse Glimmer vision mmproj GGUF; adds vision_encoder "
        "(NVFP4 targets need --backend cuda --use-offgraph-kv-cache "
        "--kv-layout sequence).",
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
        help="Maximum patch count accepted by the exported vision encoder.",
    )
    parser.add_argument(
        "--activation-dtype",
        default=None,
        choices=list(common.ACTIVATION_DTYPES),
        help="Activation / KV-cache / unquantized-weight dtype. Defaults to "
        "bfloat16 for TorchAO targets or CUDA, float16 for other MLX targets.",
    )
    parser.add_argument("--use-offgraph-kv-cache", action="store_true")
    parser.add_argument("--max-step-tokens", type=int, default=4096)
    parser.add_argument("--max-cells", type=int, default=65536)
    parser.add_argument("--draft-max-cells", type=int, default=None)
    parser.add_argument("--max-draft-owners", type=int, default=4)
    from executorch.examples.models.muse_glimmer.export.export_solo import (
        add_kv_layout_arguments,
        add_nvfp4_attn_act_argument,
        validate_nvfp4_attn_act_args,
    )

    add_kv_layout_arguments(parser)
    parser.add_argument(
        "--kv-cache-dtype",
        choices=common.KV_CACHE_DTYPES,
        default="bf16",
        help="Target KV cache format of the full-attention layers, as in "
        "export_solo.py (CUDA with --use-offgraph-kv-cache --kv-layout "
        "sequence, also for nvfp4). The draft keeps BF16.",
    )
    add_nvfp4_attn_act_argument(parser)
    parser.add_argument("--forward-sizes", default="1,2,4,8,16,32,64")
    parser.add_argument(
        "--helion-attention",
        action="store_true",
        help="CUDA with --use-offgraph-kv-cache --kv-layout sequence: also export "
        "the target's prefill method with its attention on Helion's SM120 "
        "BF16-KV attention plan, as export_solo.py --helion-attention does",
    )
    parser.add_argument(
        "--helion-q4-gemm",
        action="store_true",
        help="With --target-torchao: also run that prefill method's int4 x int8 "
        "prefill GEMMs on Helion's kernels, as export_solo.py --helion-q4-gemm "
        "does; implies --helion-attention",
    )
    parser.add_argument(
        "--helion-capability",
        type=lambda value: tuple(int(part) for part in value.split(".")),
        help="With --helion-attention: the compute capability (MAJOR.MINOR, such as "
        "12.0) that prefill method's Helion kernels are for, as export_solo.py "
        "--helion-capability does. On an export GPU of another capability the "
        "method compiles the default kernels, so exports on two GPUs merge into one "
        ".pte (backends/cuda/merge_ptes.py).",
    )
    common.add_min_glibc_version_argument(parser)
    common.add_torchao_helion_argument(parser, "--target-torchao")
    args = parser.parse_args()
    logging.basicConfig()
    logging.getLogger("executorch.backends.cuda.cuda_backend").setLevel(logging.INFO)

    try:
        validate_dflash_export_options(args.backend, args.use_offgraph_kv_cache)
        common.check_min_glibc_version(args.backend, args.min_glibc_version)
    except ValueError as error:
        parser.error(str(error))
    if args.draft_modelopt and not (
        args.backend == "cuda" and args.use_offgraph_kv_cache
    ):
        parser.error(
            "--draft-modelopt requires --backend cuda --use-offgraph-kv-cache."
        )
    validate_nvfp4_attn_act_args(parser, args)
    activation_dtype = common.activation_dtype_for_cli(
        parser,
        args,
        torchao_flag="--target-torchao" if args.target_torchao else None,
        nvfp4=bool(args.target_torchao)
        and common.is_nvfp4_torchao_checkpoint(args.target_torchao),
        dflash=True,
    )
    common.validate_kv_cache_dtype_cli(parser, args, dflash=True)
    if (
        args.backend == "mlx"
        and args.use_offgraph_kv_cache
        and args.max_seq_len != parser.get_default("max_seq_len")
    ):
        warnings.warn(
            f"--max-seq-len={args.max_seq_len} is ignored for MLX off-graph export; "
            "using the checkpoint's native context limit.",
            stacklevel=2,
        )
    common.load_torchao_helion_kernels(parser, args, args.target_torchao)
    if args.backend == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is required for the cuda backend.")
    if args.backend == "cuda" and (args.target_mlx or args.draft_mlx):
        parser.error("MLX checkpoint directories are only supported by --backend mlx.")
    if args.backend == "cuda" and activation_dtype != torch.bfloat16:
        parser.error("The CUDA DFlash path currently requires bfloat16 activations.")

    export_dflash(
        target_gguf=args.target_gguf,
        target_mlx=args.target_mlx,
        target_torchao=args.target_torchao,
        draft_gguf=args.draft_gguf,
        draft_mlx=args.draft_mlx,
        draft_modelopt=args.draft_modelopt,
        output_dir=args.output_dir,
        max_seq_len=args.max_seq_len,
        activation_dtype=activation_dtype,
        backend=args.backend,
        mmproj=args.mmproj,
        vision_pos_emb_ij=args.vision_pos_emb_ij,
        vision_video=args.vision_video,
        max_vision_patches=args.max_vision_patches,
        use_offgraph_kv_cache=args.use_offgraph_kv_cache,
        max_step_tokens=args.max_step_tokens,
        max_cells=args.max_cells,
        draft_max_cells=args.draft_max_cells,
        max_draft_owners=args.max_draft_owners,
        forward_sizes=[int(n) for n in args.forward_sizes.split(",") if n],
        kv_layout=args.kv_layout,
        max_kv_seqs=args.max_kv_seqs,
        kv_cache_dtype=args.kv_cache_dtype,
        helion_attention=args.helion_attention or args.helion_q4_gemm,
        helion_q4_gemm=args.helion_q4_gemm,
        helion_capability=args.helion_capability,
        nvfp4_attn_act=args.nvfp4_attn_act,
        min_glibc_version=args.min_glibc_version,
    )


if __name__ == "__main__":
    main()
