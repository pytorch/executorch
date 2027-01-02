# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Exports the tiny packed target + DFlash draft that cuda_dflash_native_test loads.

    python examples/models/muse-glimmer/tests/export_cuda_dflash_tiny.py --output-dir DIR
    ET_MUSE_DFLASH_TINY_DIR=DIR ctest -R muse_glimmer_cuda_dflash

The original fixture has vocabulary 256, 128 tapped hidden columns, a 16-token
block, 32-token steps, and four owners. With `--dflash2`, export a quantized
GGUF with the full vocabulary, the same model on the sequence KV layout under
`sequence/`, the same draft over a packed 8da4w target with BF16,
q4_gs32_zpf16 and NVFP4 target caches under `8da4w/`, a controlled model under
`controlled/` for testing per-owner acceptance, and one under `coupled/` whose
draft nearly matches the target for testing coupled acceptance. The cell and
sequence fixtures' `no_gumbel/` renames methods away so the program exposes
the method set exported before the Gumbel samplers: `dflash_verify_argmax`
and, for DFlash2, `dflash2_sample_argmax`. Their `no_argmax/` exposes the
Gumbel samplers without `dflash_verify_argmax`, as exported in between. Use
`--dflash2 controlled` to export just `controlled/` and `coupled/`. Pass
`--kv-layout sequence` to generate artifacts with eight declared owners for
runtime column-resize tests. With `--dflash2` it leaves out `sequence/` and
`8da4w/`, which the default layout already exports. `--nvfp4-target` exports only the quantized-GGUF
fixture, with an NVFP4 target, in the sequence layout, and marks it with an
`nvfp4_target` file; `--kv-cache-dtype` sets its target cache.
"""

import argparse
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from executorch.examples.models.muse_glimmer.export import export_dflash
from executorch.examples.models.muse_glimmer.export.common import KV_CACHE_DTYPES
from executorch.examples.models.muse_glimmer.export.export_dflash import (
    cuda_owner_verifier_programs,
)
from executorch.examples.models.muse_glimmer.export.export_solo import (
    export_cuda_batching,
)
from executorch.examples.models.muse_glimmer.model.dflash_model import (
    DFlashConfig,
    DFlashDraftModel,
)
from executorch.examples.models.muse_glimmer.model.model import MuseGlimmerModel
from executorch.examples.models.muse_glimmer.tests.nvfp4_dflash_fixture import (
    nvfp4_target_kv_layout,
    nvfp4_tiny_target,
)
from executorch.examples.models.muse_glimmer.tests.test_pipeline import TINY_CONFIG

LEGACY_DFLASH2_SAMPLER = "dflash2_sample_argmax"


SEQUENCE_MAX_KV_SEQS = 8
# cuda_dflash_native_test.cpp's kNVFP4TargetMarker.
NVFP4_TARGET_MARKER = "nvfp4_target"


def export(output_dir: Path, kv_layout: str) -> None:
    torch.manual_seed(123)
    config = replace(TINY_CONFIG, dim=64, n_layers=2, head_dim=16, max_seq_len=128)
    target = MuseGlimmerModel(config).to(torch.bfloat16).eval()
    target.activation_dtype = torch.bfloat16
    draft_config = DFlashConfig(
        dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        ffn_dim=128,
        vocab_size=config.vocab_size,
        target_layers=[0, 1],
        block_size=16,
        mask_token_id=255,
        max_seq_len=128,
    )
    if kv_layout == "sequence":
        # Include the draft block beyond the target's last context position.
        draft_config = replace(
            draft_config, max_seq_len=config.max_seq_len + draft_config.block_size
        )
    draft = DFlashDraftModel(
        draft_config,
        max_context_length=draft_config.max_seq_len if kv_layout == "sequence" else 32,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    owners = 4
    export_cuda_batching(
        target,
        target.config,
        str(output_dir),
        max_step_tokens=32,
        max_cells=512,
        forward_sizes=(1, 2, 4, 8, 16),
        dflash_draft=draft.to(torch.bfloat16).eval(),
        max_draft_owners=owners,
        kv_layout=kv_layout,
        max_kv_seqs=SEQUENCE_MAX_KV_SEQS,
    )
    split_legacy_methods(output_dir)
    print(f"Wrote {output_dir}/model.pte and aoti_cuda_blob.ptd")


class LegacyDFlash2ArgmaxSampler(torch.nn.Module):
    def forward(self, candidate_ids, scores):
        return torch.ops.triton.dflash2_sample_argmax(candidate_ids, scores)


def programs_with_legacy_sampler(
    vocab_size: int, max_owners: int, block: int, selector_top_k: int
) -> dict[str, torch.export.ExportedProgram]:
    """``cuda_owner_verifier_programs`` plus the greedy DFlash2 sampler that
    artifacts exported before the Gumbel ones carry."""
    from executorch.examples.models.muse_glimmer.source_transformations import (  # noqa: F401
        cuda,
    )
    from torch.export import Dim, export

    programs = cuda_owner_verifier_programs(
        vocab_size, max_owners, block, selector_top_k
    )
    owners = (
        Dim("verify_owners", min=1, max=max_owners) if max_owners > 1 else Dim.STATIC
    )
    shape = {0: owners, 1: Dim("sample_proposals", min=1, max=block - 1)}
    ids = torch.zeros(max_owners, block - 1, selector_top_k, dtype=torch.long)
    programs[LEGACY_DFLASH2_SAMPLER] = export(
        LegacyDFlash2ArgmaxSampler(),
        (ids, torch.zeros(*ids.shape, selector_top_k)),
        dynamic_shapes=(shape, shape),
        strict=True,
    )
    return programs


def split_legacy_methods(output_dir: Path) -> None:
    """Writes the new and the older method sets from one export.

    The runtime looks methods up by name, so renaming a method hides it while
    keeping the delegate data consistent. ``no_gumbel/`` and ``no_argmax/`` are
    therefore this export with the newer methods renamed away, not artifacts
    exported before them: they test the runtime's method selection, and their
    ``dflash_verify_argmax`` and ``dflash2_sample_argmax`` run the current
    implementations.
    """
    from executorch.examples.models.muse_glimmer.export.export_dflash import (
        DFLASH2_SAMPLE_METHOD,
        TARGET_SAMPLE_METHOD,
        VERIFY_ARGMAX_METHOD,
        VERIFY_GUMBEL_METHOD,
    )
    from executorch.exir._serialize._program import (
        deserialize_pte_binary,
        serialize_pte_binary,
    )

    exported = (output_dir / "model.pte").read_bytes()
    for directory, hidden in (
        (output_dir, (LEGACY_DFLASH2_SAMPLER,)),
        (
            output_dir / "no_gumbel",
            (TARGET_SAMPLE_METHOD, DFLASH2_SAMPLE_METHOD, VERIFY_GUMBEL_METHOD),
        ),
        (output_dir / "no_argmax", (LEGACY_DFLASH2_SAMPLER, VERIFY_ARGMAX_METHOD)),
    ):
        directory.mkdir(exist_ok=True)
        pte = deserialize_pte_binary(exported)
        for plan in pte.program.execution_plan:
            if plan.name in hidden:
                plan.name = f"unused_{plan.name}"
        (directory / "model.pte").write_bytes(
            bytes(serialize_pte_binary(pte, extract_delegate_segments=True))
        )
        if directory != output_dir:
            data = directory / "aoti_cuda_blob.ptd"
            data.unlink(missing_ok=True)
            data.symlink_to(Path("..") / "aoti_cuda_blob.ptd")


def export_dflash2(
    output_dir: Path,
    kv_layout: str = "cell",
    nvfp4: bool = False,
    kv_cache_dtype: str = "bf16",
) -> None:
    """Export the quantized GGUF fixture through the CUDA batching exporter."""
    from executorch.examples.models.muse_glimmer.loaders.dflash_loader import (
        load_dflash_gguf,
    )
    from executorch.examples.models.muse_glimmer.tests.generate_dflash_gguf_fixture import (
        write_dflash_gguf,
    )

    torch.manual_seed(73)
    checkpoint = output_dir / "draft.gguf"
    # The loader preserves the GGUF's declared context. A sequence column
    # must be longer than the widest packed step (32 + 2*16).
    draft_context = 65 if kv_layout == "sequence" else 64
    write_dflash_gguf(checkpoint, context_length=draft_context)
    draft, dc = load_dflash_gguf(
        str(checkpoint), backend="cuda", max_seq_len=draft_context
    )
    config = replace(
        TINY_CONFIG,
        dim=dc.dim,
        n_layers=2,
        n_heads=4,
        n_kv_heads=1,
        head_dim=128,
        ffn_dim_multiplier=1.0,
        vocab_size=dc.vocab_size,
        global_attn_cfg="[16,0]",
        max_seq_len=48,
    )
    if nvfp4:
        target, config = nvfp4_tiny_target(config)
        # cuda_dflash_native_test allows its near-tie tolerance only here.
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / NVFP4_TARGET_MARKER).touch()
    else:
        target = MuseGlimmerModel(config).to(torch.bfloat16).eval()
        target.activation_dtype = torch.bfloat16
    with patch.object(
        export_dflash, "cuda_owner_verifier_programs", programs_with_legacy_sampler
    ):
        program = export_cuda_batching(
            target,
            config,
            str(output_dir),
            max_step_tokens=32,
            max_cells=512,
            forward_sizes=(1, 4),
            dflash_draft=draft,
            max_draft_owners=2,
            kv_layout=kv_layout,
            max_kv_seqs=SEQUENCE_MAX_KV_SEQS,
            kv_cache_dtype=kv_cache_dtype,
        )
    # The patch only reaches export_cuda_batching's call-time import.
    if LEGACY_DFLASH2_SAMPLER not in program.methods:
        raise RuntimeError(f"the fixture lost {LEGACY_DFLASH2_SAMPLER}")
    split_legacy_methods(output_dir)


def export_8da4w_dflash2(output_dir: Path) -> None:
    """Export the GGUF draft over a random 8da4w target, one fixture per
    target KV cache format, on the sequence layout the quantized formats
    need."""
    from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
        load_torchao_model,
    )
    from executorch.examples.models.muse_glimmer.loaders.dflash_loader import (
        load_dflash_gguf,
        read_dflash_gguf_config,
    )
    from executorch.examples.models.muse_glimmer.tests.generate_dflash_gguf_fixture import (
        write_dflash_gguf,
    )
    from executorch.examples.models.muse_glimmer.tests.torchao_8da4w_fixture import (
        write_8da4w_checkpoint,
    )

    # A sequence's columns hold its whole context, at least a cache's initial
    # 512 rows.
    max_seq_len = 512
    torch.manual_seed(73)
    output_dir.mkdir(parents=True, exist_ok=True)
    draft_gguf = output_dir / "draft.gguf"
    write_dflash_gguf(draft_gguf, context_length=max_seq_len + 16)
    dc = read_dflash_gguf_config(str(draft_gguf))
    config = replace(
        TINY_CONFIG,
        dim=dc.dim,
        n_layers=2,
        n_heads=4,
        n_kv_heads=1,
        head_dim=128,
        ffn_dim_multiplier=1.0,
        vocab_size=dc.vocab_size,
        global_attn_cfg="[16,0]",
        max_seq_len=max_seq_len,
    )
    with tempfile.TemporaryDirectory() as checkpoint:
        write_8da4w_checkpoint(checkpoint, config)
        for kv_cache_dtype in KV_CACHE_DTYPES:
            # Export packs and transforms both models in place.
            draft, _ = load_dflash_gguf(
                str(draft_gguf), backend="cuda", max_seq_len=max_seq_len + 16
            )
            target, _ = load_torchao_model(
                checkpoint, max_seq_len=max_seq_len, defer_runtime_buffers=True
            )
            target.activation_dtype = torch.bfloat16
            export_cuda_batching(
                target,
                config,
                str(output_dir / kv_cache_dtype),
                max_step_tokens=32,
                max_cells=512,
                forward_sizes=(1, 4),
                dflash_draft=draft,
                max_draft_owners=2,
                kv_layout="sequence",
                max_kv_seqs=2,
                kv_cache_dtype=kv_cache_dtype,
            )


def export_controlled_dflash2(
    output_dir: Path, kv_layout: str = "cell", coupled: bool = False
) -> None:
    """Export distinct acceptance lengths for sessions anchored at tokens 7 and 8.

    With ``coupled``, the target's distribution ignores the prompt and the
    draft's nearly matches it, so coupled proposals are mostly all accepted.
    """
    from executorch.examples.models.muse_glimmer.tests.dflash_controlled_fixture import (
        initialize_controlled_weights,
        RejectByAnchor,
    )

    config = replace(
        TINY_CONFIG,
        dim=32,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        head_dim=16,
        vocab_size=200096,
        max_seq_len=48,
        global_attn_cfg="[4,0]",
        output_multiplier=1.0,
        output_soft_cap_temp=64.0,
    )
    draft_context = config.max_seq_len + (4 if kv_layout == "sequence" else 0)
    dc = DFlashConfig(
        dim=config.dim,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        head_dim=16,
        ffn_dim=32,
        vocab_size=config.vocab_size,
        block_size=4,
        target_layers=[0],
        max_seq_len=draft_context,
        mask_token_id=0,
        sliding_window=3,
        sliding_window_pattern=[True, False],
        conv_kernel_size=2,
        conv_group_size=8,
        selector_top_k=3,
        selector_rank=4,
    )
    target = MuseGlimmerModel(config).eval()
    target.activation_dtype = torch.bfloat16
    draft = DFlashDraftModel(dc, max_context_length=draft_context).eval()
    initialize_controlled_weights(target, draft, owner_sensitive=not coupled)
    if not coupled:
        with torch.no_grad():
            # Anchor 9 selects a non-finite predecessor row. Anchors 7 and 8 stay
            # healthy.
            target.embed_tokens.weight[9, 2] = 2
            draft.candidate_selector.predecessor_codebook.weight[9, 0] = float("nan")
        draft.candidate_selector = RejectByAnchor(draft.candidate_selector)
    output_dir.mkdir(parents=True, exist_ok=True)
    export_cuda_batching(
        target.to(torch.bfloat16),
        config,
        str(output_dir),
        max_step_tokens=32,
        max_cells=512,
        forward_sizes=(1, 4),
        dflash_draft=draft.to(torch.bfloat16),
        max_draft_owners=4 if coupled else 2,
        kv_layout=kv_layout,
        max_kv_seqs=SEQUENCE_MAX_KV_SEQS,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--dflash2",
        nargs="?",
        const="all",
        choices=("all", "controlled"),
        help="Export every DFlash2 fixture (default for this flag), or only "
        "controlled/ and coupled/",
    )
    parser.add_argument(
        "--kv-layout",
        choices=("cell", "sequence"),
        default=None,
        help="Default: sequence with --nvfp4-target, which requires it, else cell.",
    )
    parser.add_argument("--nvfp4-target", action="store_true")
    parser.add_argument(
        "--kv-cache-dtype",
        choices=KV_CACHE_DTYPES,
        default="bf16",
        help="The --nvfp4-target fixture's target KV cache.",
    )
    args = parser.parse_args()
    if args.kv_cache_dtype != "bf16" and not args.nvfp4_target:
        parser.error("--kv-cache-dtype applies to --nvfp4-target")
    kv_layout = args.kv_layout or "cell"
    if args.nvfp4_target:
        try:
            kv_layout = nvfp4_target_kv_layout(args.kv_layout)
        except ValueError as error:
            parser.error(str(error))
        export_dflash2(
            args.output_dir,
            kv_layout,
            nvfp4=True,
            kv_cache_dtype=args.kv_cache_dtype,
        )
    elif args.dflash2:
        if args.dflash2 == "all":
            export_dflash2(args.output_dir, kv_layout)
            # These do not depend on --kv-layout: a sequence export would only
            # repeat them, the first one as its own main fixture.
            if kv_layout == "cell":
                export_dflash2(args.output_dir / "sequence", kv_layout="sequence")
                export_8da4w_dflash2(args.output_dir / "8da4w")
        export_controlled_dflash2(args.output_dir / "controlled", kv_layout)
        export_controlled_dflash2(args.output_dir / "coupled", kv_layout, coupled=True)
    else:
        export(args.output_dir, kv_layout)


if __name__ == "__main__":
    main()
