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
GGUF with the full vocabulary and a controlled model under `controlled/`
for testing per-owner acceptance. Each non-controlled fixture's `no_gumbel/`
holds the same program with the method set exported before the Gumbel
samplers: `dflash_verify_argmax` and, for DFlash2, `dflash2_sample_argmax`.
Use `--dflash2 controlled` to export just the latter fixture.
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
from executorch.examples.models.muse_glimmer.model.dflash_token_sampler import (
    verify_owners_greedy,
)
from executorch.examples.models.muse_glimmer.model.model import MuseGlimmerModel
from executorch.examples.models.muse_glimmer.tests.test_pipeline import TINY_CONFIG

LEGACY_ARGMAX_VERIFIER = "dflash_verify_argmax"
LEGACY_DFLASH2_SAMPLER = "dflash2_sample_argmax"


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
        extra_samplers=legacy_samplers(
            config.vocab_size, owners, draft_config.block_size
        ),
    )
    split_legacy_methods(output_dir)
    print(f"Wrote {output_dir}/model.pte and aoti_cuda_blob.ptd")


class LegacyArgmaxVerifier(torch.nn.Module):
    def forward(self, target_logits, candidates):
        return verify_owners_greedy(target_logits, candidates)


class LegacyDFlash2ArgmaxSampler(torch.nn.Module):
    def forward(self, candidate_ids, scores):
        return torch.ops.triton.dflash2_sample_argmax(candidate_ids, scores)


def legacy_samplers(
    vocab_size: int, max_owners: int, block: int, selector_top_k: int = 0
) -> dict[str, torch.export.ExportedProgram]:
    """The greedy samplers that artifacts exported before the Gumbel ones carry."""
    from torch.export import Dim, export

    owners = (
        Dim("verify_owners", min=1, max=max_owners) if max_owners > 1 else Dim.STATIC
    )
    width = Dim("verify_width", min=3, max=block)
    methods = {
        LEGACY_ARGMAX_VERIFIER: export(
            LegacyArgmaxVerifier(),
            (
                torch.zeros(max_owners, block, vocab_size),
                torch.zeros(max_owners, block, dtype=torch.long),
            ),
            dynamic_shapes=({0: owners, 1: width}, {0: owners, 1: width}),
            strict=True,
        )
    }
    if selector_top_k:
        from executorch.examples.models.muse_glimmer.source_transformations import (  # noqa: F401
            cuda,
        )

        shape = {0: owners, 1: Dim("sample_proposals", min=1, max=block - 1)}
        ids = torch.zeros(max_owners, block - 1, selector_top_k, dtype=torch.long)
        methods[LEGACY_DFLASH2_SAMPLER] = export(
            LegacyDFlash2ArgmaxSampler(),
            (ids, torch.zeros(*ids.shape, selector_top_k)),
            dynamic_shapes=(shape, shape),
            strict=True,
        )
    return methods


def split_legacy_methods(output_dir: Path) -> None:
    """Writes the new and the old method sets from one export.

    The runtime looks methods up by name, so renaming a method hides it while
    keeping the delegate data consistent.
    """
    from executorch.examples.models.muse_glimmer.export.export_dflash import (
        DFLASH2_SAMPLE_METHOD,
        TARGET_SAMPLE_METHOD,
        VERIFY_GUMBEL_METHOD,
    )
    from executorch.exir._serialize._program import (
        deserialize_pte_binary,
        serialize_pte_binary,
    )

    exported = (output_dir / "model.pte").read_bytes()
    legacy = output_dir / "no_gumbel"
    legacy.mkdir(exist_ok=True)
    for directory, hidden in (
        (output_dir, (LEGACY_ARGMAX_VERIFIER, LEGACY_DFLASH2_SAMPLER)),
        (legacy, (TARGET_SAMPLE_METHOD, DFLASH2_SAMPLE_METHOD, VERIFY_GUMBEL_METHOD)),
    ):
        pte = deserialize_pte_binary(exported)
        for plan in pte.program.execution_plan:
            if plan.name in hidden:
                plan.name = f"unused_{plan.name}"
        (directory / "model.pte").write_bytes(
            bytes(serialize_pte_binary(pte, extract_delegate_segments=True))
        )
    data = legacy / "aoti_cuda_blob.ptd"
    data.unlink(missing_ok=True)
    data.symlink_to(Path("..") / "aoti_cuda_blob.ptd")


def export_dflash2(output_dir: Path) -> None:
    """Export the quantized GGUF fixture through the CUDA batching exporter."""
    from executorch.examples.models.muse_glimmer.loaders.dflash_loader import (
        load_dflash_gguf,
    )
    from executorch.examples.models.muse_glimmer.tests.generate_dflash_gguf_fixture import (
        write_dflash_gguf,
    )

    torch.manual_seed(73)
    checkpoint = output_dir / "draft.gguf"
    write_dflash_gguf(checkpoint)
    draft, dc = load_dflash_gguf(str(checkpoint), backend="cuda", max_seq_len=64)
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
    target = MuseGlimmerModel(config).to(torch.bfloat16).eval()
    target.activation_dtype = torch.bfloat16
    owners = 2
    export_cuda_batching(
        target,
        config,
        str(output_dir),
        max_step_tokens=32,
        max_cells=512,
        forward_sizes=(1, 4),
        dflash_draft=draft,
        max_draft_owners=owners,
        extra_samplers=legacy_samplers(
            dc.vocab_size, owners, dc.block_size, dc.selector_top_k
        ),
    )
    split_legacy_methods(output_dir)


def export_controlled_dflash2(output_dir: Path) -> None:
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
        max_seq_len=48,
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
        max_draft_owners=2,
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
    args = parser.parse_args()
    if args.dflash2:
        if args.dflash2 == "all":
            export_dflash2(args.output_dir)
        export_controlled_dflash2(args.output_dir / "controlled")
    else:
        export(args.output_dir)


if __name__ == "__main__":
    main()
