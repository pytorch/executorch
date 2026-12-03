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
GGUF with the full vocabulary (static target forwards of 1 and 4 tokens) and a
controlled model under `controlled/` for testing per-owner acceptance. Under
`pairtree/`, both are exported again with `draft_forward_pairtree` and a wider
shape for trees: static forwards of 1, 4 and 32 tokens, 40-token steps and
1024 cells (the controlled one in `pairtree/controlled/`, without its NaN
row). `pairtree/controlled_refused/` is the controlled fixture with
`draft_forward_pairtree` in its own shape plus an 8-token forward, NaN row
included, whose candidate logits are overstated so that PairTree DFlash2
refuses every finite table too. `pairtree/four/` and `pairtree/four_controlled/` are the two wide
PairTree exports again with four draft owners per round, a 64-token static
forward and a 96-token context. Use `--dflash2 controlled` or
`--dflash2 pairtree` to export just one of these.

`pairtree/plain/` and `pairtree/controlled_plain/` are the two wide PairTree
exports without `draft_forward_pairtree`. Each pair is exported in one
process, so it also shares the in-process autotune picks (Triton configs and
split-K launch parameters); the exporter checks that every common method is
the same compiled library, and Serial DFlash2 must then produce bit-identical
results on both.
"""

import argparse
import unittest.mock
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


def export(output_dir: Path) -> None:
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
    )
    print(f"Wrote {output_dir}/model.pte and aoti_cuda_blob.ptd")


def export_dflash2(
    output_dir: Path,
    pairtree: bool = False,
    wide: bool | None = None,
    owners: int = 2,
) -> None:
    """Export the quantized GGUF fixture through the CUDA batching exporter.

    ``pairtree`` adds draft_forward_pairtree and nothing else. A ``wide``
    export, the default with ``pairtree``, has a 32-token static forward for
    two sessions' trees of up to 15 nodes and a cell pool for 16 sessions of
    48 tokens; with four draft ``owners``, a 64-token one for four and a
    96-token context.
    """
    wide = pairtree if wide is None else wide
    from executorch.examples.models.muse_glimmer.loaders.dflash_loader import (
        load_dflash_gguf,
    )
    from executorch.examples.models.muse_glimmer.tests.generate_dflash_gguf_fixture import (
        write_dflash_gguf,
    )

    torch.manual_seed(73)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "draft.gguf"
    write_dflash_gguf(checkpoint)
    draft, dc = load_dflash_gguf(
        str(checkpoint), backend="cuda", max_seq_len=96 if owners > 2 else 64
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
        max_seq_len=96 if owners > 2 else 48,
    )
    target = MuseGlimmerModel(config).to(torch.bfloat16).eval()
    target.activation_dtype = torch.bfloat16
    export_cuda_batching(
        target,
        config,
        str(output_dir),
        # A step must be wider than the widest static forward.
        max_step_tokens=(72 if owners > 2 else 40) if wide else 32,
        max_cells=1024 if wide else 512,
        forward_sizes=(
            ((1, 4, 32, 64) if owners > 2 else (1, 4, 32)) if wide else (1, 4)
        ),
        dflash_draft=draft,
        max_draft_owners=owners,
        dflash_pairtree=pairtree,
    )


def export_controlled_dflash2(
    output_dir: Path,
    pairtree: bool = False,
    wide: bool | None = None,
    refuse_trees: bool = False,
    owners: int = 2,
) -> None:
    """Export distinct acceptance lengths for sessions anchored at tokens 7 and 8.

    A ``wide`` export, the default with ``pairtree``, has a 32-token static
    forward, room for 16 sessions, and only finite scores: PairTree DFlash2
    refuses a table with a non-finite score in any row, not only in the
    walked ones. ``pairtree`` adds draft_forward_pairtree and nothing else.
    With four draft ``owners``, a wide export adds a 64-token static
    forward and has a 96-token context. ``refuse_trees`` raises the
    candidates' logits above the full vocabulary's logsumexp, so PairTree
    DFlash2 refuses every table, and adds an 8-token static forward, so a
    greedy session's tree and a sampled session's chain share a round; Serial
    DFlash2 runs on the same, shifted, candidates.
    """
    wide = pairtree if wide is None else wide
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
        max_seq_len=96 if owners > 2 else 48,
        global_attn_cfg="[4,0]",
        output_multiplier=1.0,
        output_soft_cap_temp=64.0,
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
        max_seq_len=config.max_seq_len,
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
    draft = DFlashDraftModel(dc, max_context_length=config.max_seq_len).eval()
    initialize_controlled_weights(target, draft, owner_sensitive=True)
    with torch.no_grad():
        # Anchor 9 selects a non-finite predecessor row. Anchors 7 and 8 stay healthy.
        target.embed_tokens.weight[9, 2] = 2
        if not wide:
            draft.candidate_selector.predecessor_codebook.weight[9, 0] = float("nan")
    draft.candidate_selector = RejectByAnchor(draft.candidate_selector)
    output_dir.mkdir(parents=True, exist_ok=True)
    from executorch.examples.models.muse_glimmer.source_transformations import (
        cuda as cuda_transformations,
    )

    top_candidates = cuda_transformations.dflash2_top_candidates

    def overstated_top_candidates(logits, k):
        values, ids = top_candidates(logits, k)
        return values + 30.0, ids

    with unittest.mock.patch.object(
        cuda_transformations,
        "dflash2_top_candidates",
        overstated_top_candidates if refuse_trees else top_candidates,
    ):
        export_cuda_batching(
            target.to(torch.bfloat16),
            config,
            str(output_dir),
            # A step must be wider than the widest static forward.
            max_step_tokens=(72 if owners > 2 else 40) if wide else 32,
            max_cells=1024 if wide else 512,
            forward_sizes=(
                ((1, 4, 32, 64) if owners > 2 else (1, 4, 32))
                if wide
                else ((1, 4, 8) if refuse_trees else (1, 4))
            ),
            dflash_draft=draft.to(torch.bfloat16),
            max_draft_owners=owners,
            dflash_pairtree=pairtree,
        )


def compiled_libraries(pte: Path) -> dict[str, list[str]]:
    """Each CUDA method's compiled libraries, by their content-hash keys."""
    from executorch.backends.cuda.cuda_weight_collector import decode_cuda_aoti_metadata
    from executorch.exir._serialize._program import deserialize_pte_binary

    program = deserialize_pte_binary(pte.read_bytes()).program
    return {
        plan.name: [
            variant.so_blob_key
            for delegate in plan.delegates
            for variant in decode_cuda_aoti_metadata(
                bytes(program.backend_delegate_data[delegate.processed.index].data)
            ).variants
        ]
        for plan in program.execution_plan
        if plan.delegates
    }


def check_pinned(plain: Path, pairtree: Path) -> None:
    """Raise unless `pairtree` adds only draft_forward_pairtree to `plain`.

    Serial DFlash2 is bit-identical on the two only when every common method
    is the same compiled library, which two export processes need not pick.
    """
    from executorch.examples.models.muse_glimmer.export.export_dflash import (
        DFLASH2_PAIRTREE_METHOD,
    )

    expected = compiled_libraries(plain / "model.pte")
    actual = compiled_libraries(pairtree / "model.pte")
    differ = sorted(
        name
        for name in set(expected) | set(actual)
        if name != DFLASH2_PAIRTREE_METHOD and expected.get(name) != actual.get(name)
    )
    if differ or DFLASH2_PAIRTREE_METHOD not in actual:
        raise RuntimeError(
            f"pair not pinned: {plain} and {pairtree} differ in {differ}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--dflash2",
        nargs="?",
        const="all",
        choices=("all", "controlled", "pairtree"),
        help="Export every DFlash2 fixture (default for this flag), or only "
        "controlled/ or pairtree/",
    )
    args = parser.parse_args()
    if args.dflash2:
        if args.dflash2 == "all":
            export_dflash2(args.output_dir)
        if args.dflash2 in ("all", "controlled"):
            export_controlled_dflash2(args.output_dir / "controlled")
        if args.dflash2 in ("all", "pairtree"):
            output_dir = args.output_dir / "pairtree"
            export_dflash2(output_dir, pairtree=True)
            export_dflash2(output_dir / "plain", wide=True)
            export_controlled_dflash2(output_dir / "controlled", pairtree=True)
            export_controlled_dflash2(output_dir / "controlled_plain", wide=True)
            export_controlled_dflash2(
                output_dir / "controlled_refused",
                pairtree=True,
                wide=False,
                refuse_trees=True,
            )
            check_pinned(output_dir / "plain", output_dir)
            check_pinned(output_dir / "controlled_plain", output_dir / "controlled")
            # Four draft owners per round: several sampled chains per round.
            export_dflash2(output_dir / "four", pairtree=True, owners=4)
            export_controlled_dflash2(
                output_dir / "four_controlled", pairtree=True, owners=4
            )
    else:
        export(args.output_dir)


if __name__ == "__main__":
    main()
