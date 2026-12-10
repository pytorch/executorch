# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import math
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch

from executorch.backends.native.examples.hf_llm.annotations import (
    llm_annotations,
    LLM_VERSION,
)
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
    MASK_TOKEN_ID_KEY,
    MAX_CONTEXT_KEY,
    save_draft,
    SELECTOR_TOP_K_KEY,
    TARGET_TAPS_KEY,
)
from executorch.backends.native.examples.hf_llm.export_hf_llm import OffGraphLastTokenLM
from executorch.examples.models.muse_glimmer.tests.generate_dflash_gguf_fixture import (
    write_dflash_gguf,
)
from executorch.exir.native import to_native, write_samples
from executorch.extension.llm.cache.hf_attention import register_offgraph_attention
from executorch.extension.llm.cache.update_and_attend import update_and_attend
from executorch.extension.llm.export.model_metadata import (
    write_cache_geometry,
    write_logits_to_keep_mode,
    write_max_context_len,
    write_vocab_size,
)
from torch import nn
from torch.export import Dim
from torchao.quantization import IntxWeightOnlyConfig, quantize_
from torchao.quantization.granularity import PerGroup
from transformers import AutoModelForCausalLM, LlamaConfig

# The synthetic draft's target layers, hidden size and vocabulary.
_TAPS = (0, 1)
_DIM = 256
_VOCAB = 202048
_MAX_TOKENS = 31


# On a GPU, whose default numerics are not exact, greedy speculative decoding
# may part from the target alone only at a step whose top two logits are this
# close.
_NEAR_TIE = 0.5

# On a GPU, the most the DFlash2 golden samples' scores may leave their
# tolerance by: above the 0.23 measured.
_GPU_SCORE_EXCESS = 0.5


def _on_gpu() -> bool:
    return os.environ.get("DFLASH_DEVICE", "cpu") == "gpu"


def _runner(*flags: str) -> list[str]:
    device = "gpu" if _on_gpu() else "cpu"
    return [os.environ["RUN_DFLASH"], f"--device={device}", *flags]


def _row(lines: list[str], label: str) -> list[str]:
    return next(row for row in lines if row.startswith(label)).split()[1:]


def export_target(path: str) -> None:
    """A random two-layer Llama of the draft's width and vocabulary, exported
    as any base model is, with its llm annotations."""
    register_offgraph_attention("offgraph")
    torch.manual_seed(3)
    config = LlamaConfig(
        vocab_size=_VOCAB,
        hidden_size=_DIM,
        intermediate_size=512,
        num_hidden_layers=len(_TAPS),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=256,
        tie_word_embeddings=True,
    )
    model = AutoModelForCausalLM.from_config(
        config, attn_implementation="offgraph", dtype=torch.float32
    ).eval()
    wrapper = OffGraphLastTokenLM(model, 128, selected=True).eval()
    seq = torch.export.Dim("seq", min=1, max=_MAX_TOKENS)
    rows = torch.export.Dim("rows", min=1, max=_MAX_TOKENS)
    with torch.no_grad():
        program = torch.export.export(
            wrapper,
            (
                torch.zeros((1, 6), dtype=torch.long),
                torch.arange(6),
                torch.tensor([0, 5]),
            ),
            dynamic_shapes={
                "input_ids": {1: seq},
                "cache_position": {0: seq},
                "logits_to_keep": {0: rows},
            },
        )
    package = to_native(program, metadata=wrapper.metadata())
    package.save(path, annotations=llm_annotations(wrapper, model, package))


# A counting target and a draft that proposes what it predicts but for one row,
# so that every speculative step accepts a known number of proposals.
_TOY_VOCAB = 512
_TOY_WIDTH = 64
_TOY_BLOCK = 8
_TOY_TOP_K = 4
_TOY_MISS = 2


def _toy_geometry() -> dict[str, object]:
    geometry = write_cache_geometry([1], [_TOY_WIDTH], [0])
    return {
        name: value.tolist() if isinstance(value, torch.Tensor) else value
        for name, value in geometry.items()
    } | write_max_context_len(256)


def _attend_nothing(
    q: torch.Tensor, kv: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """Runs the off-graph cache over one head of `kv` [1, rows, W] and returns
    a zero that depends on it, so that the cache is part of the method."""
    heads = kv.view(1, kv.shape[1], 1, _TOY_WIDTH).transpose(1, 2)
    queries = q.view(1, q.shape[1], 1, _TOY_WIDTH).transpose(1, 2)
    y = update_and_attend(
        queries, heads, heads, positions, 0, _TOY_WIDTH**-0.5, torch.float32
    )
    return y.sum() * 0.0


class _CountingTarget(nn.Module):
    """Predicts token t + 1 after token t; a draft taps its token
    embeddings."""

    def __init__(self) -> None:
        super().__init__()
        logits = torch.full((_TOY_VOCAB, _TOY_VOCAB), -10.0)
        logits[torch.arange(_TOY_VOCAB - 1), torch.arange(1, _TOY_VOCAB)] = 10.0
        self.register_buffer("next_logits", logits)
        self.embed = nn.Embedding(_TOY_VOCAB, _TOY_WIDTH)

    def forward(
        self,
        input_ids: torch.Tensor,
        cache_position: torch.Tensor,
        logits_to_keep: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.embed(input_ids)
        zero = _attend_nothing(hidden, hidden, cache_position[:, None])
        logits = nn.functional.embedding(input_ids, self.next_logits)
        return logits[:, logits_to_keep] + zero


class _PooledTapTarget(_CountingTarget):
    """The counting target tapping, as blk.0.inp, the mean of its embeddings
    over the call's tokens: one row a call."""

    def forward(
        self,
        input_ids: torch.Tensor,
        cache_position: torch.Tensor,
        logits_to_keep: torch.Tensor,
    ) -> torch.Tensor:
        logits = super().forward(input_ids, cache_position, logits_to_keep)
        return logits + self.embed(input_ids).mean(1, keepdim=True).sum() * 0.0


def _export_pooled_tap_target(path: str) -> None:
    seq = Dim("seq", min=1, max=_MAX_TOKENS)
    rows = Dim("rows", min=1, max=_MAX_TOKENS)
    with torch.no_grad():
        program = torch.export.export(
            _PooledTapTarget().eval(),
            (
                torch.zeros((1, 6), dtype=torch.long),
                torch.arange(6),
                torch.tensor([0, 5]),
            ),
            dynamic_shapes=({1: seq}, {0: seq}, {0: rows}),
            strict=True,
        )
    package = to_native(
        program, metadata=_toy_geometry() | write_logits_to_keep_mode("selected")
    )
    (method,) = package.program.methods
    # The tap is the mean that the method's last sum reduces.
    tap = [
        node.inputs[0].arg.value.name
        for node in method.graph.nodes
        if node.target == "torch.ops.aten.sum.dim_IntList"
    ][-1]
    names = {"token_embd.weight": "forward/embed.weight", "blk.0.inp": tap}
    package.save(
        path,
        annotations={"llm": {"version": LLM_VERSION, "methods": {"forward": names}}},
    )


class _SpareTableTarget(_CountingTarget):
    """The counting target with a second table of its embeddings' shape, in
    int4 with a scale per group, whose rows it gathers to no effect."""

    def __init__(self) -> None:
        super().__init__()
        self.spare = nn.Embedding(_TOY_VOCAB, _TOY_WIDTH)
        quantize_(
            self,
            IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=PerGroup(32)),
            filter_fn=lambda module, fqn: fqn == "spare",
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        cache_position: torch.Tensor,
        logits_to_keep: torch.Tensor,
    ) -> torch.Tensor:
        logits = super().forward(input_ids, cache_position, logits_to_keep)
        return logits + self.spare(input_ids).sum() * 0.0


class _CountingDraft(nn.Module):
    """Proposes anchor + 1, anchor + 2, ... as each row's best candidate,
    except at row _TOY_MISS, which proposes a token the target rejects."""

    def __init__(self) -> None:
        super().__init__()
        offsets = torch.arange(1, _TOY_BLOCK)
        offsets[_TOY_MISS] += 100
        self.register_buffer("offsets", offsets)
        self.register_buffer("spread", torch.arange(_TOY_TOP_K) * 7)
        # The walk takes the highest score: candidate 0 after any predecessor.
        self.register_buffer("scores", -torch.arange(_TOY_TOP_K, dtype=torch.float))
        self.embed = nn.Embedding(_TOY_VOCAB, _TOY_WIDTH)

    def forward(
        self,
        draft_tokens: torch.Tensor,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        kv_order: torch.Tensor,
        proposal_rows: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        owners, block = draft_tokens.shape
        rows = target_hidden.shape[1] + owners * block
        torch._check(positions.shape[0] == rows)
        torch._check(kv_order.shape[0] == rows)
        blocks = self.embed(draft_tokens).reshape(1, owners * block, _TOY_WIDTH)
        kv = torch.cat([target_hidden, blocks], dim=1)
        kv = kv.reshape(rows, _TOY_WIDTH)[kv_order][None]
        zero = _attend_nothing(blocks, kv, positions[kv_order][:, None])
        proposals = proposal_rows.shape[0]
        ids = draft_tokens[:, :1] + self.offsets[:proposals]
        candidates = ids[:, :, None] + self.spread
        scores = self.scores.expand(owners, proposals, _TOY_TOP_K, _TOY_TOP_K)
        return candidates, scores + zero


def _export_counting_draft(draft: nn.Module, path: str, imports: bool = True) -> None:
    draft_rows = 3 + 2 * _TOY_BLOCK
    with torch.no_grad():
        program = torch.export.export(
            draft,
            (
                torch.zeros((2, _TOY_BLOCK), dtype=torch.long),
                torch.zeros((1, 3, _TOY_WIDTH)),
                torch.arange(draft_rows),
                torch.arange(draft_rows),
                torch.arange(1, _TOY_BLOCK),
            ),
            dynamic_shapes=(
                {0: Dim("draft_owners", min=1, max=4)},
                {1: Dim("draft_context", min=1, max=32)},
                {0: Dim.AUTO},
                {0: Dim.AUTO},
                {0: Dim("draft_proposals", min=1, max=_TOY_BLOCK - 1)},
            ),
            strict=True,
        )
    names = {"token_embd.weight": "draft_forward/embed.weight"}
    to_native(
        {"draft_forward": program},
        metadata=_toy_geometry()
        | write_vocab_size(_TOY_VOCAB)
        | {
            BLOCK_SIZE_KEY: _TOY_BLOCK,
            MASK_TOKEN_ID_KEY: _TOY_VOCAB - 1,
            TARGET_TAPS_KEY: ["blk.0.inp"],
            SELECTOR_TOP_K_KEY: _TOY_TOP_K,
            MAX_CONTEXT_KEY: 32,
        },
    ).save(
        path,
        annotations=(
            {"llm": {"version": LLM_VERSION, "methods": {"draft_forward": names}}}
            if imports
            else None
        ),
        imports=({key: name for name, key in names.items()} if imports else None),
    )


def export_counting_drafts(root: Path) -> None:
    """Exports to `root` the counting target, whose llm annotations name its
    token embeddings and their output, blk.0.inp, and a counting draft that
    imports the target's embeddings; the target without annotations and with
    only its last row's logits, which pair with no draft; the target taking
    at most 7 tokens a call; the target annotated with an int4 table as its
    embeddings, which the draft cannot import; and a draft that stores its
    own copy of the embeddings instead."""
    torch.manual_seed(5)
    counting_target = _CountingTarget().eval()
    spare_target = _SpareTableTarget().eval()
    spare_target.load_state_dict(counting_target.state_dict(), strict=False)
    programs = {}
    for module, max_tokens in (
        (counting_target, _MAX_TOKENS),
        (counting_target, 7),
        (spare_target, _MAX_TOKENS),
    ):
        seq = Dim("seq", min=1, max=max_tokens)
        rows = Dim("rows", min=1, max=max_tokens)
        with torch.no_grad():
            programs[module, max_tokens] = torch.export.export(
                module,
                (
                    torch.zeros((1, 6), dtype=torch.long),
                    torch.arange(6),
                    torch.tensor([0, 5]),
                ),
                dynamic_shapes=({1: seq}, {0: seq}, {0: rows}),
                strict=True,
            )
    for name, module, max_tokens, embeddings, logits_to_keep, annotate in (
        (
            "counting_target",
            counting_target,
            _MAX_TOKENS,
            "embed.weight",
            "selected",
            True,
        ),
        (
            "counting_target_plain",
            counting_target,
            _MAX_TOKENS,
            "embed.weight",
            "selected",
            False,
        ),
        (
            "counting_target_last",
            counting_target,
            _MAX_TOKENS,
            "embed.weight",
            "last",
            True,
        ),
        (
            "counting_target_narrow",
            counting_target,
            7,
            "embed.weight",
            "selected",
            True,
        ),
        (
            "counting_target_spare",
            spare_target,
            _MAX_TOKENS,
            "spare.parametrizations.weight.original0",
            "selected",
            True,
        ),
    ):
        package = to_native(
            programs[module, max_tokens],
            metadata=_toy_geometry() | write_logits_to_keep_mode(logits_to_keep),
        )
        (method,) = package.program.methods
        tap = next(
            node.outputs[0].name
            for node in method.graph.nodes
            if node.target == "torch.ops.aten.embedding.default"
            and node.inputs[0].arg.value.name.startswith("p_embed")
        )
        names = {"token_embd.weight": f"forward/{embeddings}", "blk.0.inp": tap}
        package.save(
            str(root / f"{name}.ptn"),
            annotations=(
                {"llm": {"version": LLM_VERSION, "methods": {"forward": names}}}
                if annotate
                else None
            ),
        )
    draft = _CountingDraft().eval()
    draft.embed.weight = counting_target.embed.weight
    _export_counting_draft(draft, str(root / "counting_draft.ptn"))
    _export_counting_draft(draft, str(root / "counting_draft_plain.ptn"), False)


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
    """Runs DFlash and DFlash2 draft packages, exported from synthetic GGUFs,
    and a counting toy, through the C++ runner on the ggml engine of the test
    target: the CPU, or a GPU where DFLASH_DEVICE says so."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._dir = tempfile.TemporaryDirectory()
        root = Path(cls._dir.name)
        write_dflash_v1_gguf(root / "draft.gguf")
        # The draft is exported for the base target, whose embeddings it
        # imports; the target's head is tied to them.
        cls.target = str(root / "target.ptn")
        export_target(cls.target)
        cls.base = cls.target
        # A base of another vocabulary, whose tensors the draft cannot import.
        cls.other_base = str(root / "other_base.ptn")
        package, names = export_head_base(
            cls.other_base, root / "other.gguf", vocab=1024
        )
        annotate_head_base(package, cls.other_base, names)
        method, _ = load_draft_method(str(root / "draft.gguf"), cls.target)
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
        # The same draft with metadata out of range, or claiming more context
        # rows a call than draft_forward takes.
        cls.bad_metadata = {}
        for key, value in (
            (BLOCK_SIZE_KEY, 2048),
            (SELECTOR_TOP_K_KEY, 2**20),
            (MAX_CONTEXT_KEY, 128),
        ):
            cls.bad_metadata[key] = str(root / f"bad_{len(cls.bad_metadata)}.ptn")
            save_draft(method, program, metadata | {key: value}, cls.bad_metadata[key])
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
        # A DFlash2 draft for the same target, with its candidate selector.
        write_dflash_gguf(root / "draft2.gguf")
        method, _ = load_draft_method(str(root / "draft2.gguf"), cls.target)
        cls.draft2 = str(root / "draft2.ptn")
        save_draft(
            method,
            export_draft(method, max_context=32, max_owners=4),
            draft_metadata(method.draft.config, 32),
            cls.draft2,
        )
        write_samples(
            cls.draft2,
            "golden",
            golden_samples(method, [[(0, 24)], [(0, 3), (0, 21)], [(0, 1)]]),
        )
        export_counting_drafts(root)
        cls.counting_target = str(root / "counting_target.ptn")
        cls.counting_draft = str(root / "counting_draft.ptn")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._dir.cleanup()

    def _run(
        self, *flags: str, draft: str | None = None
    ) -> subprocess.CompletedProcess:
        return subprocess.run(
            _runner(f"--draft={draft or self.draft}", f"--target={self.base}", *flags),
            capture_output=True,
            text=True,
            timeout=600,
        )

    def test_refuses_candidates_its_metadata_contradicts(self) -> None:
        # draft_forward returns one candidate a row, not the 16 the metadata
        # claims, so the runner refuses the package.
        result = subprocess.run(
            _runner(
                f"--draft={self.contradicted}",
                f"--target={self.base}",
                "--verify_draft_samples=golden",
            ),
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

    def test_refuses_metadata_out_of_range_at_load(self) -> None:
        for key, message in (
            (BLOCK_SIZE_KEY, f"{BLOCK_SIZE_KEY} must be 2 to 1024"),
            (SELECTOR_TOP_K_KEY, f"{SELECTOR_TOP_K_KEY} must be 1 to 256"),
            (MAX_CONTEXT_KEY, "takes 128 context rows a call; draft_forward takes 32"),
        ):
            with self.subTest(key=key):
                result = self._run(
                    "--verify_draft_samples=golden", draft=self.bad_metadata[key]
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

    def _assert_golden(
        self, result: subprocess.CompletedProcess, exact: bool = True
    ) -> None:
        if exact or not _on_gpu():
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(result.stdout.count(": ok"), 3, result.stdout)
            return
        # The DFlash2 draft is not exact on a GPU even so (CUDA multiplies F32
        # matrices in TF32; the ROCm cause is not yet known): report how far
        # the candidates agree, failing below a loose floor or on a score that
        # is not finite.
        self.assertIn(result.returncode, (0, 1), result.stderr)
        samples = re.findall(
            r"draft sample \d+: .*?\(([\d.]+)% of eager candidates kept.*?"
            r"over tolerance (\S+) of scores up to (\S+):",
            result.stdout,
        )
        self.assertEqual(len(samples), 3, result.stdout)
        for kept, excess, scale in samples:
            self.assertGreaterEqual(float(kept), 95.0, result.stdout)
            self.assertTrue(math.isfinite(float(scale)), result.stdout)
            self.assertLessEqual(float(excess), _GPU_SCORE_EXCESS, result.stdout)
        print(
            "DFlash2 golden samples on a GPU: "
            + ", ".join(
                f"{kept}% of eager candidates kept, scores {excess} over tolerance"
                for kept, excess, _ in samples
            )
        )

    def test_draft_matches_eager_at_eager_level_numerics(self) -> None:
        # With weights dequantized to F32 and attention over F32 keys and
        # values, the engine ranks every candidate as eager does, for one
        # owner, two owners and a single context row, for either draft: the
        # DFlash draft exactly on GPUs too.
        for draft in (self.draft, self.draft2):
            result = self._run(
                "--verify_draft_samples=golden",
                "--dequantize_weight_only_for_testing",
                "--f32_attention_kv_for_testing",
                draft=draft,
            )
            self._assert_golden(result, exact=draft == self.draft)

    def _decode(self, *flags: str, draft: str | None = None) -> list[str]:
        result = subprocess.run(
            _runner(
                f"--draft={draft or self.draft}",
                "--max_seq_length=128",
                "--max_new_tokens=20",
                *flags,
            ),
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout.splitlines()

    def _tokens(
        self, *flags: str, dflash2: bool = False
    ) -> tuple[list[int], list[str]]:
        lines = self._decode(
            f"--target={self.target}",
            "--require_shared_constants",
            "--print_margins",
            *flags,
            draft=self.draft2 if dflash2 else self.draft,
        )
        return [int(t) for t in _row(lines, "tokens:")], lines

    def _assert_target_tokens(
        self, lines: list[str], target_lines: list[str], what: str
    ) -> None:
        # The target's own tokens: exactly on the CPU; on a GPU, up to a step
        # where both the run and the target alone have a near-tie.
        got, want = _row(lines, "tokens:"), _row(target_lines, "tokens:")
        if not _on_gpu() or got == want:
            self.assertEqual(got, want, what)
            return
        self.assertEqual(len(got), len(want), what)
        part = next(i for i, (a, b) in enumerate(zip(got, want)) if a != b)
        margin = max(
            float(_row(lines, "margins:")[part]),
            float(_row(target_lines, "margins:")[part]),
        )
        self.assertLess(margin, _NEAR_TIE, f"{what}: parts at token {part}")
        print(f"{what}: parts at token {part}, a near-tie of margin {margin:.4f}")

    def test_greedy_speculative_decoding_matches_the_target_alone(self) -> None:
        # A prompt longer than the draft's 32 context rows a call, then
        # verify steps whose rejections rewind the target: greedy speculative
        # decoding over the base target's tapped layer inputs produces the
        # target's own tokens, with the taps on the device or through the host.
        # The draft's embeddings and tied head are the target's, byte for
        # byte, and use its storage.
        prompt = "--prompt_tokens=" + ",".join(str(7 * i + 3) for i in range(40))
        want, target_lines = self._tokens(prompt, "--target_only")
        self.assertEqual(len(want), 20)
        for handoff, line in (
            ("auto", "handoff:   taps in a rows buffer on the engine's device"),
            ("host", "handoff:   taps copied through host memory"),
        ):
            for proposals in ("15", "3"):
                _, lines = self._tokens(
                    prompt, f"--draft_proposals={proposals}", f"--tap_handoff={handoff}"
                )
                self._assert_target_tokens(
                    lines, target_lines, f"{handoff} {proposals}"
                )
                self.assertTrue(any(row.startswith(line) for row in lines), lines)
                self.assertIn(
                    "shared:    2 of 2 candidate draft constants use the target's",
                    lines,
                )

    def test_drafts_swap_over_one_unchanged_target(self) -> None:
        # The same target package, untouched, decodes as it does alone with
        # the DFlash draft and then the DFlash2 draft, each sharing the
        # target's embeddings and tied head.
        with open(self.target, "rb") as file:
            before = hashlib.sha256(file.read()).hexdigest()
        prompt = "--prompt_tokens=" + ",".join(str(7 * i + 3) for i in range(40))
        _, target_lines = self._tokens(prompt, "--target_only")
        for dflash2, top_k in ((False, 1), (True, 16)):
            for proposals in ("15", "3"):
                _, lines = self._tokens(
                    prompt, f"--draft_proposals={proposals}", dflash2=dflash2
                )
                self._assert_target_tokens(
                    lines, target_lines, f"dflash2={dflash2} {proposals}"
                )
                self.assertTrue(any(f"top-k {top_k}," in row for row in lines), lines)
                self.assertIn(
                    "shared:    2 of 2 candidate draft constants use the target's",
                    lines,
                )
        with open(self.target, "rb") as file:
            self.assertEqual(hashlib.sha256(file.read()).hexdigest(), before)

    def _count(self, draft: str, *flags: str, target: str | None = None) -> list[str]:
        return self._decode(
            f"--target={target or self.counting_target}",
            "--prompt_tokens=5,6,7",
            *flags,
            draft=draft,
        )

    def test_speculative_decoding_keeps_the_accepted_proposals(self) -> None:
        # The counting draft's first _TOY_MISS proposals are what the counting
        # target predicts, so each step keeps them and the target's next token:
        # fewer when fewer are proposed; 0, the default, proposes the most. Its
        # embeddings are the target's, and use the target's storage.
        for proposals, accepted in (
            ("7", _TOY_MISS),
            ("2", 2),
            ("1", 1),
            ("0", _TOY_MISS),
        ):
            lines = self._count(self.counting_draft, f"--draft_proposals={proposals}")
            self.assertIn(
                "shared:    1 of 1 candidate draft constants use the target's", lines
            )
            tokens = next(row for row in lines if row.startswith("tokens:"))
            self.assertEqual(
                [int(t) for t in tokens.split()[1:]], list(range(8, 28)), proposals
            )
            stats = next(row for row in lines if row.startswith("dflash:"))
            self.assertIn(f"{accepted:.2f} draft tokens accepted per step", stats)

    def test_target_goes_on_alone_once_the_draft_cache_is_full(self) -> None:
        # Each step holds 3 context rows and a block of 8 in a draft cache of
        # 24 cells: after 5 steps the next does not fit, and the target makes
        # the last 4 tokens alone, each call counted.
        lines = self._count(self.counting_draft, "--draft_kv_capacity=24")
        self.assertEqual([int(t) for t in _row(lines, "tokens:")], list(range(8, 28)))
        decode = next(row for row in lines if row.startswith("decode:"))
        self.assertIn("19 tokens", decode)
        self.assertIn("over 9 target calls", decode)
        alone = next(row for row in lines if row.startswith("alone:"))
        self.assertIn("4 target calls without a draft step", alone)

    def test_a_prompt_the_draft_cache_cannot_hold_decodes_alone(self) -> None:
        # A 40-token prompt prefills in chunks of 31; feeding the first to a
        # draft cache of 24 cells, 31 context rows and a block of 8, does not
        # fit: the target decodes alone.
        lines = self._decode(
            f"--target={self.counting_target}",
            "--prompt_tokens=" + ",".join(str(t) for t in range(5, 45)),
            "--draft_kv_capacity=24",
            draft=self.counting_draft,
        )
        self.assertEqual([int(t) for t in _row(lines, "tokens:")], list(range(45, 65)))
        alone = next(row for row in lines if row.startswith("alone:"))
        self.assertIn("19 target calls without a draft step", alone)

    def test_a_prompt_past_the_draft_cache_decodes_as_the_target_alone(self) -> None:
        # A 100-token prompt fits the target's 128 positions but not a draft
        # cache of 64 cells: prefill stops feeding the draft once a chunk does
        # not fit, and the run decodes the target's own tokens.
        prompt = "--prompt_tokens=" + ",".join(str(7 * i + 3) for i in range(100))
        _, target_lines = self._tokens(prompt, "--target_only")
        _, lines = self._tokens(prompt, "--draft_kv_capacity=64")
        self._assert_target_tokens(lines, target_lines, "draft_kv_capacity=64")

    def test_refuses_a_verify_wider_than_the_target_writes(self) -> None:
        # A verify writes 1 + N rows in one call of the target, whose widest
        # call of 7 sizes its cache's write window: 7 proposals are refused
        # before the prompt runs, and 6 decode as the target alone.
        target = str(Path(self.counting_target).parent / "counting_target_narrow.ptn")
        result = subprocess.run(
            _runner(
                f"--draft={self.counting_draft}",
                f"--target={target}",
                "--prompt_tokens=5,6,7",
                "--draft_proposals=7",
            ),
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("7 proposals need target calls of 8 tokens", result.stderr)
        self.assertFalse(
            any(row.startswith("tokens:") for row in result.stdout.splitlines())
        )
        lines = self._count(self.counting_draft, "--draft_proposals=6", target=target)
        self.assertEqual([int(t) for t in _row(lines, "tokens:")], list(range(8, 28)))

    def test_refuses_flags_out_of_range(self) -> None:
        # No token for --max_new_tokens=0; a negative count or proposal
        # number, a cache dtype or a token ID out of form is refused by name.
        lines = self._count(self.counting_draft, "--max_new_tokens=0")
        self.assertEqual(_row(lines, "tokens:"), [])
        for flag, error in (
            ("--max_new_tokens=-1", "--max_new_tokens must not be negative"),
            ("--draft_proposals=-1", "--draft_proposals must be 0 to"),
            ("--draft_kv_dtype=bf16", "--draft_kv_dtype must be auto"),
            ("--target_kv_dtype=bf16", "--target_kv_dtype must be auto"),
            ("--eos_ids= 9", "invalid token ID:  9"),
            ("--prompt_tokens=+5,6,7", "invalid token ID: +5"),
        ):
            result = subprocess.run(
                _runner(
                    f"--draft={self.counting_draft}",
                    f"--target={self.counting_target}",
                    "--prompt_tokens=5,6,7",
                    flag,
                ),
                capture_output=True,
                text=True,
                timeout=600,
            )
            self.assertNotEqual(result.returncode, 0, flag + result.stdout)
            self.assertIn(error, result.stderr, flag)

    def test_refuses_a_target_it_cannot_pair_with(self) -> None:
        # A target without llm annotations, or one that returns only its last
        # row's logits, pairs with no draft, and still decodes alone.
        root = Path(self.counting_target).parent
        for name, error in (
            ("counting_target_plain", "the package has no annotations.json"),
            ("counting_target_last", "it returns no selected logits"),
        ):
            target = str(root / f"{name}.ptn")
            result = subprocess.run(
                _runner(
                    f"--draft={self.counting_draft}",
                    f"--target={target}",
                    "--prompt_tokens=5,6,7",
                ),
                capture_output=True,
                text=True,
                timeout=600,
            )
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn("the target pairs with no draft: ", result.stderr)
            self.assertIn(error, result.stderr)
            lines = self._count(self.counting_draft, "--target_only", target=target)
            self.assertEqual(
                [int(t) for t in _row(lines, "tokens:")], list(range(8, 28)), name
            )

    def _fail(self, *flags: str) -> str:
        result = subprocess.run(
            _runner(*flags), capture_output=True, text=True, timeout=600
        )
        self.assertNotEqual(result.returncode, 0, result.stdout)
        return result.stderr

    def test_refuses_a_tap_without_one_row_per_token(self) -> None:
        # A tap of one row for a call of 3 tokens is refused after the call,
        # whether its rows go to a rows buffer or through host memory.
        target = str(Path(self.counting_target).parent / "pooled_tap_target.ptn")
        _export_pooled_tap_target(target)
        for handoff in ("auto", "host"):
            stderr = self._fail(
                f"--draft={self.counting_draft}",
                f"--target={target}",
                "--prompt_tokens=5,6,7",
                f"--tap_handoff={handoff}",
            )
            self.assertIn(
                "the target's tap 0 returned [1, 1, 64] for a call of 3 tokens",
                stderr,
                handoff,
            )

    def test_refuses_a_target_whose_import_differs(self) -> None:
        # The target annotates an int4 table as its token embeddings: the
        # draft, which imports F32 embeddings by that name, is refused by
        # name before anything loads.
        target = str(Path(self.counting_target).parent / "counting_target_spare.ptn")
        error = self._fail(
            f"--draft={self.counting_draft}",
            f"--target={target}",
            "--prompt_tokens=5,6,7",
        )
        self.assertIn(
            "imported from base 'token_embd.weight', the base constant's dtype, "
            "sizes or quantization differ",
            error,
        )

    def test_shares_only_constants_the_draft_imports(self) -> None:
        # A draft that stores its own embeddings, or a run that loads the
        # imported ones again from the target's package, shares nothing and
        # decodes the same; requiring sharing of a draft that imports nothing
        # fails.
        plain = str(Path(self.counting_draft).parent / "counting_draft_plain.ptn")
        for draft, flags in (
            (plain, ()),
            (self.counting_draft, ("--noshare_target_constants",)),
        ):
            lines = self._count(draft, "--draft_proposals=7", *flags)
            self.assertIn(
                "shared:    0 of 0 candidate draft constants use the target's", lines
            )
            self.assertEqual(
                [int(t) for t in _row(lines, "tokens:")], list(range(8, 28))
            )
        error = self._fail(
            f"--draft={plain}",
            f"--target={self.counting_target}",
            "--require_shared_constants",
            "--prompt_tokens=5,6,7",
        )
        self.assertIn("the draft imports no constant to share with the target", error)

    def test_refuses_a_draft_without_its_base(self) -> None:
        # The draft imports its token embeddings and output head: without the
        # base it imports them from, the runner refuses it by name.
        result = subprocess.run(
            _runner(f"--draft={self.draft}", "--verify_draft_samples=golden"),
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
        result = self._run(
            f"--target={self.other_base}", "--verify_draft_samples=golden"
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn(
            "imported from base 'token_embd.weight', the base constant's dtype, "
            "sizes or quantization differ",
            result.stderr,
        )
