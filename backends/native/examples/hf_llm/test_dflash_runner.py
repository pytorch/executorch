# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch

from executorch.backends.native.examples.hf_llm.dflash_testing import (
    annotate_head_base,
    export_head_base,
    write_dflash_v1_gguf,
)
from executorch.backends.native.examples.hf_llm.export_dflash import (
    BLOCK_SIZE_KEY,
    DFlashDraftMethod,
    draft_metadata,
    export_draft,
    golden_samples,
    load_draft_method,
    save_draft,
    SELECTOR_TOP_K_KEY,
)
from executorch.exir.native import write_samples


class _ShortScoresDraft(DFlashDraftMethod):
    """A draft whose scores cover only its first proposal row."""

    def forward(
        self,
        draft_tokens: torch.Tensor,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        kv_order: torch.Tensor,
        proposal_rows: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ids, scores = super().forward(
            draft_tokens, target_hidden, positions, kv_order, proposal_rows
        )
        return ids, scores[:, :1]


class DFlashRunnerTest(unittest.TestCase):
    """Runs a DFlash draft package, exported from a synthetic DFlash GGUF,
    through the C++ runner on the ggml CPU engine."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._dir = tempfile.TemporaryDirectory()
        root = Path(cls._dir.name)
        write_dflash_v1_gguf(root / "draft.gguf")
        base = str(root / "base.ptn")
        package, names = export_head_base(base, root / "target.gguf")
        annotate_head_base(package, base, names)
        cls.base = base
        # A base of another vocabulary, whose tensors the draft cannot import.
        cls.other_base = str(root / "other_base.ptn")
        package, names = export_head_base(
            cls.other_base, root / "other.gguf", vocab=1024
        )
        annotate_head_base(package, cls.other_base, names)
        method, _ = load_draft_method(str(root / "draft.gguf"), base)
        program = export_draft(method, max_context=32, max_owners=4)
        metadata = draft_metadata(method.draft.config, 32)
        cls.draft = str(root / "draft.ptn")
        save_draft(method, program, metadata, cls.draft)
        golden = golden_samples(method, [[(0, 24)], [(0, 3), (0, 21)], [(0, 1)]])
        write_samples(cls.draft, "golden", golden)
        # The same draft, its metadata claiming a selector's 16 candidates, or
        # another block than its graph's.
        cls.contradicted = str(root / "contradicted.ptn")
        save_draft(
            method, program, metadata | {SELECTOR_TOP_K_KEY: 16}, cls.contradicted
        )
        cls.blocks = {}
        for block in (8, 2**32 + 16):
            cls.blocks[block] = str(root / f"block_{block}.ptn")
            save_draft(
                method, program, metadata | {BLOCK_SIZE_KEY: block}, cls.blocks[block]
            )
            write_samples(cls.blocks[block], "golden", golden)
        # A draft whose scores output is shorter than its candidates.
        short = _ShortScoresDraft(method.draft, method.embed, method.head).eval()
        cls.short_scores = str(root / "short_scores.ptn")
        save_draft(
            short,
            export_draft(short, max_context=32, max_owners=4),
            metadata,
            cls.short_scores,
        )
        write_samples(cls.short_scores, "golden", golden_samples(short, [[(0, 4)]]))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._dir.cleanup()

    def _run(self, *flags: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                os.environ["RUN_DFLASH"],
                f"--draft={self.draft}",
                f"--target={self.base}",
                *flags,
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )

    def test_refuses_candidates_its_metadata_contradicts(self) -> None:
        # draft_forward returns one candidate a row, not the 16 the metadata
        # claims, so the runner refuses the package.
        result = subprocess.run(
            [
                os.environ["RUN_DFLASH"],
                f"--draft={self.contradicted}",
                f"--target={self.base}",
                "--verify_draft_samples=golden",
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("1 candidates a row; its metadata says 16", result.stderr)

    def test_refuses_a_block_its_graph_contradicts(self) -> None:
        # The block the cache serves is the one draft_forward takes, read
        # once from the metadata, which cannot wrap past an int.
        for block, message in (
            (8, "a block of 8 rows; draft_forward takes 16"),
            (2**32 + 16, "invalid dflash.block_size"),
        ):
            result = subprocess.run(
                [
                    os.environ["RUN_DFLASH"],
                    f"--draft={self.blocks[block]}",
                    f"--target={self.base}",
                    "--verify_draft_samples=golden",
                ],
                capture_output=True,
                text=True,
                timeout=600,
            )
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn(message, result.stderr)

    def test_refuses_outputs_shorter_than_the_call(self) -> None:
        # Scores for one of 15 proposal rows are refused, not read past.
        result = subprocess.run(
            [
                os.environ["RUN_DFLASH"],
                f"--draft={self.short_scores}",
                f"--target={self.base}",
                "--verify_draft_samples=golden",
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("15 candidates and 1 scores for 1 owners' 15 rows", result.stderr)

    def test_draft_matches_eager_at_eager_level_numerics(self) -> None:
        # With weights dequantized to F32 and attention over F32 keys and
        # values, the engine ranks every candidate as eager does, for one
        # owner, two owners and a single context row.
        result = self._run(
            "--verify_draft_samples=golden",
            "--dequantize_weight_only_for_testing",
            "--f32_attention_kv_for_testing",
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.count(": ok"), 3, result.stdout)

    def test_refuses_a_draft_without_its_base(self) -> None:
        # The draft imports its token embeddings and output head: without the
        # base it imports them from, the runner refuses it by name.
        result = subprocess.run(
            [
                os.environ["RUN_DFLASH"],
                f"--draft={self.draft}",
                "--verify_draft_samples=golden",
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn(
            "imported from base 'token_embd.weight', no base supplied", result.stderr
        )

    def test_refuses_another_base_variant(self) -> None:
        # A base whose tensors differ in metadata from the draft's bindings,
        # here in their vocabulary, is refused by name before anything loads.
        result = self._run(f"--target={self.other_base}")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn(
            "imported from base 'token_embd.weight', the base constant's dtype, "
            "sizes or quantization differ",
            result.stderr,
        )
