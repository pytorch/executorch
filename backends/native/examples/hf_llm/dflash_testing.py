# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fixtures for the DFlash and DFlash2 export and runner tests."""

from pathlib import Path

import numpy as np
import torch
from executorch.backends.native.examples.hf_llm.annotations import LLM_VERSION
from executorch.examples.models.muse_glimmer.model.dflash_model import (
    DFlashConfig,
    DFlashDraftModel,
)
from executorch.exir.native import NativeProgramManager, to_native
from executorch.extension.llm.cache.update_and_attend import update_and_attend
from executorch.extension.llm.export.load import assign_one, iter_checkpoint
from executorch.extension.llm.export.model_metadata import (
    write_cache_geometry,
    write_logits_to_keep_mode,
    write_max_context_len,
)
from gguf import GGMLQuantizationType, GGUFWriter
from torch import nn

_VOCAB = 202048
_DIM = 256
_MASK_TOKEN_ID = 201818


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


def export_head_base(
    path: str,
    gguf_path: Path,
    methods: tuple[str, ...] = ("forward",),
    logits_to_keep: str = "selected",
    vocab: int = _VOCAB,
) -> tuple[NativeProgramManager, dict[str, dict[str, str]]]:
    """A base .ptn, without annotations, whose only weights are
    write_target_head_gguf's token embeddings and output head of `vocab`
    rows, stored as their Q4_K blocks, with `methods` alike; returns the
    package and each method's llm names (annotate_head_base writes them)."""
    write_target_head_gguf(gguf_path, vocab)
    with torch.device("meta"):
        base = _HeadBase(vocab)
    names = {"token_embd.weight": "embed.weight", "output.weight": "head.weight"}
    for name, value in iter_checkpoint(
        str(gguf_path), key_map=names.get, dtype=torch.float32
    ):
        assign_one(base, name, value)
    with torch.no_grad():
        program = torch.export.export(
            base.eval(),
            (torch.zeros((1, 3), dtype=torch.long), torch.arange(3), torch.tensor([2])),
        )
    geometry = write_cache_geometry([1], [64], [0])
    package = to_native(
        {method: program for method in methods},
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


def write_dflash_v1_gguf(path: Path, mask_token_id: int = _MASK_TOKEN_ID) -> None:
    """A DFlash draft GGUF, without DFlash2's selector or convolutions, at the
    width of the target fixtures: two layers of random F32 weights, tapping
    target layers 0 and 1."""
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
            "dflash.target_layers": [0, 1],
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
    writer.add_array("dflash.target_layers", [0, 1])
    writer.add_uint32("tokenizer.ggml.mask_token_id", mask_token_id)
    for name, parameter in names.items():
        writer.add_tensor(name, weights[parameter].numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
