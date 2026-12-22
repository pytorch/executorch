# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fixtures for the DFlash and DFlash2 export and runner tests."""

from pathlib import Path

import numpy as np
import torch
from executorch.backends.native.examples.hf_llm.annotations import (
    llm_annotations,
    LLM_VERSION,
)
from executorch.backends.native.examples.hf_llm.export_dflash import (
    BLOCK_SIZE_KEY,
    MASK_TOKEN_ID_KEY,
    MAX_CONTEXT_KEY,
    SELECTOR_TOP_K_KEY,
    TARGET_TAPS_KEY,
)
from executorch.backends.native.examples.hf_llm.export_hf_llm import (
    _strict_annotations,
    export_embeddings_methods,
    golden_samples,
    OffGraphLastTokenLM,
)
from executorch.examples.models.muse_glimmer.model.dflash_model import (
    DFlashConfig,
    DFlashDraftModel,
)
from executorch.exir.native import NativeProgramManager, to_native
from executorch.extension.llm.cache.hf_attention import register_offgraph_attention
from executorch.extension.llm.cache.update_and_attend import update_and_attend
from executorch.extension.llm.export.load import assign_one, iter_checkpoint
from executorch.extension.llm.export.model_metadata import (
    VOCAB_SIZE_METHOD,
    write_cache_geometry,
    write_logits_to_keep_mode,
    write_max_context_len,
    write_vocab_size,
)
from gguf import GGMLQuantizationType, GGUFWriter
from torch import nn
from torch.export import Dim
from torchao.quantization import IntxWeightOnlyConfig, quantize_
from torchao.quantization.granularity import PerGroup
from transformers import AutoModelForCausalLM, LlamaConfig

_VOCAB = 202048
_DIM = 256
_MASK_TOKEN_ID = 201818
# The target layers the synthetic drafts tap, and the most tokens a target
# call takes.
_TAPS = (0, 1)
MAX_TOKENS = 31


def write_target_head_gguf(path: Path, vocab: int = _VOCAB) -> None:
    """A target GGUF holding only the token embeddings and output head of
    `vocab` rows the reduced-width draft fixture shares, as Q4_K blocks of
    centered weights."""
    writer = GGUFWriter(str(path), "muse-glimmer")
    rng = np.random.default_rng(11)
    for name, scale in (("token_embd.weight", 0.02), ("output.weight", 0.01)):
        raw = rng.integers(0, 256, size=(vocab * _DIM // 256, 144), dtype=np.uint8)
        raw[:, :2] = np.frombuffer(np.array(scale, dtype="<f2").tobytes(), np.uint8)
        raw[:, 2:4] = np.frombuffer(
            np.array(7.5 * scale, dtype="<f2").tobytes(), np.uint8
        )
        raw[:, 4:12] = 8
        raw[:, 12:16] = 0x88
        writer.add_tensor(
            name, raw.reshape(vocab, -1), raw_dtype=GGMLQuantizationType.Q4_K
        )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


class _HeadBase(nn.Module):
    """The token embeddings and output head, over one off-graph cache layer:
    the embeddings are layer 0's input, and the head's input layer 1's."""

    def __init__(self, vocab: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, _DIM)
        self.head = nn.Linear(_DIM, vocab, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        cache_position: torch.Tensor,
        logits_to_keep: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.embed(input_ids)
        heads = hidden[..., :64].unsqueeze(1)
        attended = update_and_attend(
            heads, heads, heads, cache_position[:, None], 0, 0.125, torch.float32
        )
        # Zeroed: the cache op stays in the graph without changing the logits.
        return self.head(hidden + attended.sum() * 0.0)[:, logits_to_keep]


class _RowsNamedHeadBase(_HeadBase):
    """_HeadBase whose token input is named inputs_embeds, the name of a
    method that reads rows."""

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        cache_position: torch.Tensor,
        logits_to_keep: torch.Tensor,
    ) -> torch.Tensor:
        return super().forward(inputs_embeds, cache_position, logits_to_keep)


def export_head_base(
    path: str,
    gguf_path: Path,
    methods: tuple[str, ...] = ("forward",),
    logits_to_keep: str = "selected",
    vocab: int = _VOCAB,
    rows_named: tuple[str, ...] = (),
) -> tuple[NativeProgramManager, dict[str, dict[str, str]]]:
    """A base .ptn, without annotations, whose only weights are
    write_target_head_gguf's token embeddings and output head of `vocab`
    rows, stored as their Q4_K blocks, with `methods` alike, those in
    `rows_named` naming their token input inputs_embeds; returns the package
    and each method's llm names (annotate_head_base writes them)."""
    write_target_head_gguf(gguf_path, vocab)
    names = {"token_embd.weight": "embed.weight", "output.weight": "head.weight"}
    modules = {m: _RowsNamedHeadBase if m in rows_named else _HeadBase for m in methods}
    programs = {}
    for module in dict.fromkeys(modules.values()):
        with torch.device("meta"):
            base = module(vocab)
        for name, value in iter_checkpoint(
            str(gguf_path), key_map=names.get, dtype=torch.float32
        ):
            assign_one(base, name, value)
        with torch.no_grad():
            programs[module] = torch.export.export(
                base.eval(),
                (
                    torch.zeros((1, 3), dtype=torch.long),
                    torch.arange(3),
                    torch.tensor([2]),
                ),
            )
    geometry = write_cache_geometry([1], [64], [0])
    package = to_native(
        {method: programs[module] for method, module in modules.items()},
        metadata={
            name: value.tolist() if isinstance(value, torch.Tensor) else value
            for name, value in geometry.items()
        }
        | write_max_context_len(256)
        | write_logits_to_keep_mode(logits_to_keep),
    )
    package.save(path)
    llm = {}
    for method in package.program.methods:
        nodes = method.graph.nodes
        embedded = next(
            node.outputs[0].name
            for node in nodes
            if node.target == "torch.ops.aten.embedding.default"
        )
        added = next(
            node.outputs[0].name
            for node in nodes
            if node.target == "torch.ops.aten.add.Tensor"
            and node.inputs[0].arg.value.name == embedded
        )
        # A GGUF weight is a parametrized module weight, stored under its
        # parametrization's name.
        llm[method.name] = {
            name: f"{method.name}/{local.split('.')[0]}"
            ".parametrizations.weight.original0"
            for name, local in names.items()
        } | {"blk.0.inp": embedded, "blk.1.inp": added}
    return package, llm


def annotate_head_base(
    package: NativeProgramManager, path: str, names: dict[str, dict[str, str]]
) -> None:
    """Saves the base `package` to `path` with `names`, each method's llm
    names, as its annotations."""
    package.save(path, annotations={"llm": {"version": LLM_VERSION, "methods": names}})


def write_dflash_v1_gguf(
    path: Path,
    mask_token_id: int = _MASK_TOKEN_ID,
    target_layers: tuple[int, ...] = _TAPS,
) -> None:
    """A DFlash draft GGUF, without DFlash2's selector or convolutions, at the
    width of the target fixtures: two layers of random F32 weights, tapping
    `target_layers` (layers 0 and 1 by default)."""
    lengths = {
        "embedding_length": _DIM,
        "block_count": 2,
        "attention.head_count": 4,
        "attention.head_count_kv": 2,
        "attention.key_length": 64,
        "feed_forward_length": 512,
        "block_size": 16,
        "context_length": 64,
    }
    config = DFlashConfig.from_gguf_metadata(
        {"dflash." + key: value for key, value in lengths.items()}
        | {
            "dflash.target_layers": list(target_layers),
            "tokenizer.ggml.mask_token_id": mask_token_id,
        }
    )
    torch.manual_seed(17)
    weights = {}
    for name, parameter in DFlashDraftModel(config).named_parameters():
        weights[name] = (
            1 + 0.02 * torch.randn(parameter.shape)
            if parameter.dim() == 1
            else 0.05 * torch.randn(parameter.shape)
        )
    names = {
        "fc.weight": "fc.weight",
        "enc.output_norm.weight": "hidden_norm.weight",
        "output_norm.weight": "norm.weight",
    }
    for layer in range(2):
        for gguf, module in (
            ("attn_q", "self_attn.q_proj"),
            ("attn_k", "self_attn.k_proj"),
            ("attn_v", "self_attn.v_proj"),
            ("attn_output", "self_attn.o_proj"),
            ("attn_q_norm", "self_attn.q_norm"),
            ("attn_k_norm", "self_attn.k_norm"),
            ("attn_norm", "input_layernorm"),
            ("ffn_norm", "post_attention_layernorm"),
            ("ffn_gate", "mlp.gate_proj"),
            ("ffn_up", "mlp.up_proj"),
            ("ffn_down", "mlp.down_proj"),
        ):
            names[f"blk.{layer}.{gguf}.weight"] = f"layers.{layer}.{module}.weight"
    writer = GGUFWriter(str(path), "dflash")
    for key, value in lengths.items():
        writer.add_uint32("dflash." + key, value)
    writer.add_array("dflash.target_layers", list(target_layers))
    writer.add_uint32("tokenizer.ggml.mask_token_id", mask_token_id)
    for name, parameter in names.items():
        writer.add_tensor(name, weights[parameter].numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def export_target(
    path: str,
    selected: bool = True,
    layers: int = 2,
    embeddings_methods: bool = False,
) -> None:
    """A random Llama of `layers` layers (two by default) at the draft's width
    and vocabulary, exported as any base model is, with its llm annotations;
    returning the logits of the rows a third input selects, or else of its
    last token alone. With `embeddings_methods`, it also has token_embedding
    and text_decoder."""
    register_offgraph_attention("offgraph")
    torch.manual_seed(3)
    config = LlamaConfig(
        vocab_size=_VOCAB,
        hidden_size=_DIM,
        intermediate_size=512,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=256,
        tie_word_embeddings=True,
    )
    model = AutoModelForCausalLM.from_config(
        config, attn_implementation="offgraph", dtype=torch.float32
    ).eval()
    wrapper = OffGraphLastTokenLM(model, 128, selected=selected).eval()
    seq = torch.export.Dim("seq", min=1, max=MAX_TOKENS)
    rows = torch.export.Dim("rows", min=1, max=MAX_TOKENS)
    args = (torch.zeros((1, 6), dtype=torch.long), torch.arange(6))
    dynamic_shapes = {"input_ids": {1: seq}, "cache_position": {0: seq}}
    if selected:
        args += (torch.tensor([0, 5]),)
        dynamic_shapes["logits_to_keep"] = {0: rows}
    with torch.no_grad():
        program = torch.export.export(wrapper, args, dynamic_shapes=dynamic_shapes)
    if not embeddings_methods:
        package = to_native(program, metadata=wrapper.metadata())
        package.save(path, annotations=llm_annotations(wrapper, model, package))
        return
    programs = {"forward": program} | export_embeddings_methods(wrapper, MAX_TOKENS + 1)
    package = to_native(programs, metadata=wrapper.metadata())
    samples = golden_samples(wrapper, [[1, 8, 15, 22]], 1, embeddings_methods=True)
    package.save(
        path,
        annotations=_strict_annotations(wrapper, model, package, samples, False),
    )


# A counting target and a draft that proposes what it predicts but for one row,
# so that every speculative step accepts a known number of proposals.
_TOY_VOCAB = 512
_TOY_WIDTH = 64
_TOY_BLOCK = 8
_TOY_TOP_K = 4
TOY_MISS = 2


def toy_geometry() -> dict[str, object]:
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


class CountingTarget(nn.Module):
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


class _SpareTableTarget(CountingTarget):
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


class _PooledTapTarget(CountingTarget):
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


def export_pooled_tap_target(path: str) -> None:
    """Exports the counting target whose blk.0.inp has one row a call."""
    seq = Dim("seq", min=1, max=MAX_TOKENS)
    rows = Dim("rows", min=1, max=MAX_TOKENS)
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
        program, metadata=toy_geometry() | write_logits_to_keep_mode("selected")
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


class _CountingDraft(nn.Module):
    """Proposes anchor + 1, anchor + 2, ... as each row's best candidate,
    except at row TOY_MISS, which proposes a token the target rejects."""

    def __init__(self) -> None:
        super().__init__()
        offsets = torch.arange(1, _TOY_BLOCK)
        offsets[TOY_MISS] += 100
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


def _export_counting_draft(
    draft: nn.Module,
    path: str,
    imports: bool = True,
    metadata: dict[str, object] | None = None,
) -> None:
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
    # `metadata` overrides these; a None value drops the key.
    merged = (
        toy_geometry()
        | write_vocab_size(_TOY_VOCAB)
        | {
            BLOCK_SIZE_KEY: _TOY_BLOCK,
            MASK_TOKEN_ID_KEY: _TOY_VOCAB - 1,
            TARGET_TAPS_KEY: ["blk.0.inp"],
            SELECTOR_TOP_K_KEY: _TOY_TOP_K,
            MAX_CONTEXT_KEY: 32,
        }
        | (metadata or {})
    )
    to_native(
        {"draft_forward": program},
        metadata={name: value for name, value in merged.items() if value is not None},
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
    counting_target = CountingTarget().eval()
    spare_target = _SpareTableTarget().eval()
    spare_target.load_state_dict(counting_target.state_dict(), strict=False)
    programs = {}
    for module, max_tokens in (
        (counting_target, MAX_TOKENS),
        (counting_target, 7),
        (spare_target, MAX_TOKENS),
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
            MAX_TOKENS,
            "embed.weight",
            "selected",
            True,
        ),
        (
            "counting_target_plain",
            counting_target,
            MAX_TOKENS,
            "embed.weight",
            "selected",
            False,
        ),
        (
            "counting_target_last",
            counting_target,
            MAX_TOKENS,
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
            MAX_TOKENS,
            "spare.parametrizations.weight.original0",
            "selected",
            True,
        ),
    ):
        package = to_native(
            programs[module, max_tokens],
            metadata=toy_geometry() | write_logits_to_keep_mode(logits_to_keep),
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


def export_mispaired_counting_drafts(root: Path) -> None:
    """Exports to `root` counting drafts whose metadata no counting target
    pairs with: another vocabulary or none recorded, a mask token outside it,
    and a block other than draft_forward's."""
    draft = _CountingDraft().eval()
    for name, metadata in (
        ("counting_draft_vocab", write_vocab_size(2 * _TOY_VOCAB)),
        ("counting_draft_novocab", {VOCAB_SIZE_METHOD: None}),
        ("counting_draft_mask", {MASK_TOKEN_ID_KEY: _TOY_VOCAB + 88}),
        ("counting_draft_block", {BLOCK_SIZE_KEY: _TOY_BLOCK // 2}),
    ):
        _export_counting_draft(draft, str(root / f"{name}.ptn"), metadata=metadata)
