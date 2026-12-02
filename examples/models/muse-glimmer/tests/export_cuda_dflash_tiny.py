# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Exports the tiny packed target + DFlash draft that cuda_dflash_native_test loads.

    python examples/models/muse-glimmer/tests/export_cuda_dflash_tiny.py --output-dir DIR
    ET_MUSE_DFLASH_TINY_DIR=DIR ctest -R muse_glimmer_cuda_dflash

For the sequence-layout continuation case, also export a second fixture:

    python examples/models/muse-glimmer/tests/export_cuda_dflash_tiny.py --output-dir SEQ_DIR --kv-layout sequence
    ET_MUSE_DFLASH_TINY_DIR=DIR ET_MUSE_DFLASH_SEQUENCE_TINY_DIR=SEQ_DIR ctest -R muse_glimmer_cuda_dflash

For the DFlash2 cases on the sequence layout, export the DFlash2 fixtures with
`--kv-layout sequence` too:

    python examples/models/muse-glimmer/tests/export_cuda_dflash_tiny.py --output-dir SEQ2_DIR --dflash2 --kv-layout sequence
    ET_MUSE_DFLASH_TINY_DIR=DIR ET_MUSE_DFLASH2_SEQUENCE_TINY_DIR=SEQ2_DIR ctest -R muse_glimmer_cuda_dflash

The native suite requires the cell fixture variable for setup, including when
running only the sequence-layout case.

The original fixture has vocabulary 256, 128 tapped hidden columns, a 16-token
block, 32-token steps, and four owners. With `--dflash2`, export a quantized
GGUF with the full vocabulary and a controlled model under `controlled/`
for testing per-owner acceptance. Use `--dflash2 controlled` to export just
the latter fixture. `--kv-layout` applies to every fixture; `paged` is the
sequence layout with `--paged-kv`, for the target and the draft. A paged export
of the original fixture also writes `wide/`: the same architecture with wider
KV heads and 1024 positions, so that its page pools span several mapping
granules and grow (and release idle pages) in place.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import torch
from executorch.examples.models.muse_glimmer.export.export_solo import (
    export_cuda_batching,
)
from executorch.examples.models.muse_glimmer.model.dflash_model import (
    DFlashConfig,
    DFlashDraftModel,
)
from executorch.examples.models.muse_glimmer.model.model import MuseGlimmerModel
from executorch.examples.models.muse_glimmer.tests.test_pipeline import TINY_CONFIG


# With --kv-layout sequence, eight sequences: five sessions widen the caches to
# nine columns, so one survivor falls below the 25% column occupancy at which
# idle compaction runs.
SEQUENCE_MAX_KV_SEQS = 8


def export(output_dir: Path, kv_layout: str = "cell") -> None:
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
    draft = DFlashDraftModel(draft_config, max_context_length=32)
    output_dir.mkdir(parents=True, exist_ok=True)
    export_cuda_batching(
        target,
        target.config,
        str(output_dir),
        max_step_tokens=32,
        max_cells=512,
        forward_sizes=(1, 2, 4, 8, 16),
        dflash_draft=draft.to(torch.bfloat16).eval(),
        max_draft_owners=4,
        kv_layout=_layout(kv_layout),
        paged_kv=kv_layout == "paged",
        max_kv_seqs=SEQUENCE_MAX_KV_SEQS,
    )
    print(f"Wrote {output_dir}/model.pte and aoti_cuda_blob.ptd")
    if kv_layout == "paged":
        export_wide(output_dir / "wide")


def export_wide(output_dir: Path) -> None:
    """The original fixture, paged, with 2 KiB KV rows (8 heads of 128) and
    1024 positions: each layer's declared pool is many 2 MiB mapping granules,
    so the pools grow in place and idle release can unmap them."""
    torch.manual_seed(123)
    config = replace(
        TINY_CONFIG,
        dim=64,
        n_layers=2,
        n_heads=8,
        n_kv_heads=8,
        head_dim=128,
        max_seq_len=1024,
    )
    target = MuseGlimmerModel(config).to(torch.bfloat16).eval()
    target.activation_dtype = torch.bfloat16
    draft_config = DFlashConfig(
        dim=64,
        n_layers=2,
        n_heads=8,
        n_kv_heads=8,
        head_dim=128,
        ffn_dim=128,
        vocab_size=config.vocab_size,
        target_layers=[0, 1],
        block_size=16,
        mask_token_id=255,
        max_seq_len=1024,
    )
    draft = DFlashDraftModel(draft_config, max_context_length=32)
    output_dir.mkdir(parents=True, exist_ok=True)
    export_cuda_batching(
        target,
        target.config,
        str(output_dir),
        max_step_tokens=32,
        max_cells=512,
        forward_sizes=(1, 2, 4, 8, 16),
        dflash_draft=draft.to(torch.bfloat16).eval(),
        max_draft_owners=4,
        kv_layout="sequence",
        paged_kv=True,
        max_kv_seqs=SEQUENCE_MAX_KV_SEQS,
    )
    print(f"Wrote {output_dir}/model.pte and aoti_cuda_blob.ptd")


# Both DFlash2 fixtures: steps, draft owners and the target's context.
DFLASH2_MAX_STEP_TOKENS = 32
DFLASH2_MAX_DRAFT_OWNERS = 2
DFLASH2_TARGET_CONTEXT = 48


def _layout(kv_layout: str) -> str:
    """The export's kv_layout: ``paged`` is the sequence layout with paged_kv."""
    return "sequence" if kv_layout == "paged" else kv_layout


def dflash2_draft_context(kv_layout: str, block: int, cell_context: int) -> int:
    """The draft context: on the sequence layout each draft history column
    holds a whole session plus its drafted block, and must exceed the widest
    packed draft step."""
    if _layout(kv_layout) == "cell":
        return cell_context
    widest_step = DFLASH2_MAX_STEP_TOKENS + DFLASH2_MAX_DRAFT_OWNERS * block
    return max(DFLASH2_TARGET_CONTEXT + block, widest_step + 1)


def export_dflash2(output_dir: Path, kv_layout: str = "cell") -> None:
    """Export the quantized GGUF fixture through the CUDA batching exporter."""
    from executorch.examples.models.muse_glimmer.loaders.dflash_loader import (
        load_dflash_gguf,
    )
    from executorch.examples.models.muse_glimmer.tests.generate_dflash_gguf_fixture import (
        write_dflash_gguf,
    )

    torch.manual_seed(73)
    checkpoint = output_dir / "draft.gguf"
    context = dflash2_draft_context(kv_layout, block=16, cell_context=64)
    write_dflash_gguf(checkpoint, context_length=context)
    draft, dc = load_dflash_gguf(str(checkpoint), backend="cuda", max_seq_len=context)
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
        max_seq_len=DFLASH2_TARGET_CONTEXT,
    )
    target = MuseGlimmerModel(config).to(torch.bfloat16).eval()
    target.activation_dtype = torch.bfloat16
    export_cuda_batching(
        target,
        config,
        str(output_dir),
        max_step_tokens=DFLASH2_MAX_STEP_TOKENS,
        max_cells=512,
        forward_sizes=(1, 4),
        dflash_draft=draft,
        max_draft_owners=DFLASH2_MAX_DRAFT_OWNERS,
        kv_layout=_layout(kv_layout),
        paged_kv=kv_layout == "paged",
        max_kv_seqs=SEQUENCE_MAX_KV_SEQS,
    )


def export_controlled_dflash2(output_dir: Path, kv_layout: str = "cell") -> None:
    """Export distinct acceptance lengths for sessions anchored at tokens 7 and 8."""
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
        max_seq_len=DFLASH2_TARGET_CONTEXT,
        global_attn_cfg="[4,0]",
        output_multiplier=1.0,
        output_soft_cap_temp=64.0,
    )
    draft_context = dflash2_draft_context(
        kv_layout, block=4, cell_context=config.max_seq_len
    )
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
    initialize_controlled_weights(target, draft, owner_sensitive=True)
    with torch.no_grad():
        # Anchor 9 selects a non-finite predecessor row. Anchors 7 and 8 stay healthy.
        target.embed_tokens.weight[9, 2] = 2
        draft.candidate_selector.predecessor_codebook.weight[9, 0] = float("nan")
    draft.candidate_selector = RejectByAnchor(draft.candidate_selector)
    output_dir.mkdir(parents=True, exist_ok=True)
    export_cuda_batching(
        target.to(torch.bfloat16),
        config,
        str(output_dir),
        max_step_tokens=DFLASH2_MAX_STEP_TOKENS,
        max_cells=512,
        forward_sizes=(1, 4),
        dflash_draft=draft.to(torch.bfloat16),
        max_draft_owners=DFLASH2_MAX_DRAFT_OWNERS,
        kv_layout=_layout(kv_layout),
        paged_kv=kv_layout == "paged",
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
        help="Export both DFlash2 fixtures (default for this flag), or only controlled/",
    )
    parser.add_argument(
        "--kv-layout", choices=("cell", "sequence", "paged"), default="cell"
    )
    args = parser.parse_args()
    if args.dflash2:
        if args.dflash2 == "all":
            export_dflash2(args.output_dir, args.kv_layout)
        export_controlled_dflash2(args.output_dir / "controlled", args.kv_layout)
    else:
        export(args.output_dir, args.kv_layout)


if __name__ == "__main__":
    main()
