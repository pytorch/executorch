# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export a DFlash or DFlash2 draft GGUF to a .ptn that runs beside its target's.

The package's ``draft_forward`` takes a block per owner, ``[anchor, mask, ...]``
of the trained block size, embeds it with the target's token embeddings, and
runs the draft layers over the draft's own off-graph KV cache, which holds the
projected hidden states the target tapped at the base values the metadata's
``dflash.target_taps`` names (``blk.{i}.inp``, the input of decoder layer i). It
returns the top-k candidates of the block's first N proposal rows under the
target's output head, with the candidate selector's transition scores, as the
MLX draft does. A DFlash draft has no selector: its one candidate a row is the
head's most likely token, with a score of zero.

    draft_tokens   [owners, block]           Long
    target_hidden  [1, context, taps * dim]  new context rows, owner by owner
    positions      [context + owners * block] the rows' positions: the context
                                              rows, then every block's rows
    kv_order       [context + owners * block] the order K/V rows enter the
                                              cache: each owner's context rows,
                                              then its block
    proposal_rows  [N]                        only its length is read
    -> candidate_ids [owners, N, top_k] Long, scores [owners, N, top_k, top_k]

The cache is a cell cache whose geometry the metadata carries, with a DFlash
block of ``dflash.block_size``: a runner declares each step's rows in
``kv_order`` order and rewinds every owner's block after the call.

The draft shares its target's token embeddings and output head. The package
binds both with the metadata the base .ptn it is exported for gives them, but
imports their bytes from that base rather than storing them (metadata.json's
``import.<data key>``, by the base's llm names), so a runtime loads them once:
one draft package per base package. The base's llm annotations name both
tensors and the values the draft taps, in each method that advances the base's
off-graph cache, and the base returns selected logits; the draft's own
annotations name its bindings of them. Only plain float or GGUF-packed base
tensors are imported; an AffineGroup (8da4w) base is refused.
"""

import argparse
import dataclasses
import json
import logging
import struct
import zipfile
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from executorch.backends.native.custom_ops import rope_op
from executorch.backends.native.examples.hf_llm.annotations import LLM_VERSION
from executorch.backends.native.examples.hf_llm.source_metadata import (
    gguf_source_metadata,
)
from executorch.backends.native.serialization.graph_serialize import deserialize_program
from executorch.backends.native.serialization.schema import (
    Dim as SizeBound,
    Method,
    OpKind,
    Output,
    OutputValueKind,
    PackedQuant,
    ScalarType,
    TensorMeta,
)

# TODO: The DFlash draft model, its candidate selector and the GGUF draft
# loader come from the Muse Glimmer example. Move them into a model-agnostic
# DFlash module that example also uses, test this exporter on another base's
# DFlash draft, and accept safetensors drafts as well as GGUF.
from executorch.examples.models.muse_glimmer.loaders.dflash_loader import (
    load_dflash_gguf,
)
from executorch.examples.models.muse_glimmer.model.dflash2 import (
    CandidateSelector,
    DFlashGroupedConv,
)
from executorch.examples.models.muse_glimmer.model.dflash_model import (
    DFlashConfig,
    DFlashDecoderLayer,
    DFlashDraftModel,
)
from executorch.exir._serialize._ptn import (
    ALIASES_ENTRY,
    PTG_ENTRY,
    read_imports,
    SAFETENSORS_ENTRY,
)
from executorch.exir.native import (
    accepts_annotations_version,
    Call,
    read_annotations,
    read_metadata,
    Sample,
    SampleSet,
    to_native,
    write_samples,
)
from executorch.extension.llm.cache.reference_cache import (
    CacheConfig,
    CellReferenceCache,
    LayerPolicy,
)
from executorch.extension.llm.cache.update_and_attend import REGISTRY, update_and_attend
from executorch.extension.llm.export.gguf import ExportableGGUFTensor
from executorch.extension.llm.export.load import assign_one
from executorch.extension.llm.export.model_metadata import (
    LOGITS_TO_KEEP_MODE_METHOD,
    LOGITS_TO_KEEP_MODES,
    write_cache_geometry,
    write_max_context_len,
    write_vocab_size,
)
from huggingface_hub import ModelInfo
from torch.export import Dim, export, ExportedProgram

# The draft package's metadata, by name.
BLOCK_SIZE_KEY = "dflash.block_size"
SELECTOR_TOP_K_KEY = "dflash.selector_top_k"
MASK_TOKEN_ID_KEY = "tokenizer.ggml.mask_token_id"
TARGET_TAPS_KEY = "dflash.target_taps"
# The most new context rows a draft_forward call takes.
MAX_CONTEXT_KEY = "dflash.max_context_rows"

# The base's tensors the draft reads, by their names in the base's llm
# vocabulary, and the draft's names for them.
_BASE_TENSORS = {"token_embd.weight": "embed.weight", "output.weight": "head.weight"}

_DRAFT_METHOD = "draft_forward"
_UPDATE_AND_ATTEND = "torch.ops.kvcache.update_and_attend.default"
# The graph inputs of a method that reads token ids, and of one that reads the
# rows they embed to.
_TOKENS_INPUT = "input_ids"
_ROWS_INPUT = "inputs_embeds"
_OWNER_METHOD = "forward"

# A zip member's local header: its signature, its size, and where it keeps the
# lengths of the name and extra field that follow it.
_LOCAL_HEADER_SIGNATURE = b"PK\x03\x04"
_LOCAL_HEADER_BYTES = 30
_LOCAL_HEADER_LENGTHS = slice(26, 30)
# The little-endian length that starts a safetensors file.
_SAFETENSORS_LENGTH_BYTES = 8

_SAFETENSORS_DTYPES = {
    "U8": torch.uint8,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
}


class _TargetHead(nn.Module):
    def __init__(self, vocab_size: int, dim: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)


def _constant_metas(ptg: bytes) -> dict[str, TensorMeta]:
    return {
        ref.data_key: ref.meta
        for method in deserialize_program(ptg).methods
        for ref in method.constants or []
    }


def _computed_outputs(method: Method) -> dict[str, list[Output]]:
    """The outputs of `method`'s nodes other than its placeholders, by name."""
    outputs: dict[str, list[Output]] = {}
    for node in method.graph.nodes:
        if node.op_kind != OpKind.PLACEHOLDER:
            for output in node.outputs or []:
                outputs.setdefault(output.name, []).append(output)
    return outputs


def _call_tokens(
    method: Method, metas: dict[str, TensorMeta], where: str
) -> int | None:
    """The most tokens one call of `method` takes, from the row bound of its
    token ids [1, tokens] or rows [1, tokens, width], found by name, or None
    when their sizes leave it unbounded; a method with neither is refused."""
    inputs = method.graph.inputs or []
    named = [name for name in (_TOKENS_INPUT, _ROWS_INPUT) if name in inputs]
    if not named:
        raise ValueError(
            f"{where} takes neither {_TOKENS_INPUT} nor {_ROWS_INPUT}, only "
            f"{inputs}"
        )
    sizes = metas[named[0]].sizes if named[0] in metas else []
    return sizes[1].max if len(sizes) > 1 else None


def _hidden_rows_width(sizes: list[SizeBound], tokens: int | None, named: str) -> int:
    """The width of a tap of `sizes`, once they are checked to be hidden rows
    [1, rows, width] whose row bound holds a row for each of `tokens`; bounds
    that rows of the calls' sizes can meet are checked at the call."""
    if (
        len(sizes) != 3
        or (sizes[0].min, sizes[0].max) != (1, 1)
        or sizes[2].min != sizes[2].max
    ):
        raise ValueError(f"{named}, which is not hidden rows [1, rows, width]")
    if tokens is not None and sizes[1].max < tokens:
        raise ValueError(
            f"{named}, which holds at most {sizes[1].max} rows a call; its calls "
            f"take up to {tokens} tokens"
        )
    return sizes[2].max


def _method_pairing(
    names: dict[str, str], method: Method, taps: list[str], width: int, where: str
) -> tuple[dict[str, str], list[tuple[ScalarType, int]]]:
    """The data keys of the base's tensors in `method`, and each tap's dtype
    and width, once `names`, the method's llm names, are checked to bind each
    tensor to an immutable weight and each of `taps` to its own tensor that
    one node computes, as a runner taps it: hidden rows [1, rows, width_i]
    whose widths add up to `width`, the draft's context row, and whose row
    bound holds a row for each token of the method's widest call. A method
    other than forward that reads rows instead of token ids binds no token
    embeddings; forward owns the tensors the draft imports."""
    constants = {ref.data_key: ref for ref in method.constants or []}
    inputs = set(method.graph.inputs or [])
    reads_rows = (
        method.name != _OWNER_METHOD
        and _ROWS_INPUT in inputs
        and _TOKENS_INPUT not in inputs
    )
    keys = {}
    for name in _BASE_TENSORS:
        if reads_rows and name == "token_embd.weight" and name not in names:
            continue
        ref = constants.get(names[name]) if name in names else None
        if ref is None or ref.mutated:
            raise ValueError(f"{where} binds no immutable weight as {name}")
        keys[name] = ref.data_key
    weights = set(constants) | {ref.name for ref in constants.values()}
    computed = _computed_outputs(method)
    metas = {value.name: value.meta for value in method.graph.tensor_values or []}
    tokens = _call_tokens(method, metas, where)
    tapped = Counter(names.get(tap) for tap in taps)
    tapped_width = 0
    signature = []
    for tap in taps:
        value = names.get(tap)
        if value is None:
            raise ValueError(f"{where} names no value {tap}")
        if tapped[value] > 1:
            raise ValueError(f"{where} names {value} as more than one tap")
        if value in weights:
            raise ValueError(f"{where} names the weight {value} as {tap}")
        if value in inputs:
            raise ValueError(f"{where} names the graph input {value} as {tap}")
        outputs = computed.get(value, [])
        if len(outputs) != 1:
            raise ValueError(f"{where} names {value} as {tap}, not one node's output")
        if outputs[0].kind != OutputValueKind.TENSOR:
            raise ValueError(f"{where} names {value} as {tap}, which is no tensor")
        sizes = metas[value].sizes if value in metas else []
        tap_width = _hidden_rows_width(sizes, tokens, f"{where} names {value} as {tap}")
        tapped_width += tap_width
        signature.append((metas[value].dtype, tap_width))
    if tapped_width != width:
        raise ValueError(
            f"{where} taps {tapped_width} values a token; the draft reads {width}"
        )
    return keys, signature


def _same_tensor(path: str, key: str, other_path: str, other_key: str) -> bool:
    data, meta = _read_package_tensor(path, key)
    other_data, other_meta = _read_package_tensor(other_path, other_key)
    return meta == other_meta and torch.equal(data.flatten(), other_data.flatten())


def base_pairing(base_ptn: str, taps: list[str], width: int) -> dict[str, str]:
    """The base's data keys of the tensors the draft imports, by their llm
    names, once the base is checked to return selected logits and its llm
    annotations to name those tensors, alike, and `taps`, together `width`
    values a token, in every method that advances its off-graph cache."""
    llm = read_annotations(base_ptn).get("llm")
    if (
        not isinstance(llm, dict)
        or not accepts_annotations_version(llm.get("version"), LLM_VERSION)
        or not isinstance(llm.get("methods"), dict)
    ):
        raise ValueError(f"{base_ptn} has no llm {LLM_VERSION} annotations")
    mode = read_metadata(base_ptn).get(LOGITS_TO_KEEP_MODE_METHOD)
    if mode != LOGITS_TO_KEEP_MODES["selected"]:
        raise ValueError(f"{base_ptn} does not return selected logits")
    with zipfile.ZipFile(base_ptn) as package:
        program = deserialize_program(package.read(PTG_ENTRY))
    methods = [
        method
        for method in program.methods
        if any(node.target == _UPDATE_AND_ATTEND for node in method.graph.nodes)
    ]
    if not methods:
        raise ValueError(f"{base_ptn} attends no off-graph cache")
    # forward owns the tensors the draft imports.
    methods.sort(key=lambda method: method.name != _OWNER_METHOD)
    if methods[0].name != _OWNER_METHOD:
        raise ValueError(f"{base_ptn} advances its cache in no {_OWNER_METHOD}")
    pairings = [
        _method_pairing(
            llm["methods"].get(method.name) or {},
            method,
            taps,
            width,
            f"{base_ptn} {method.name}",
        )
        for method in methods
    ]
    owner, signature = pairings[0]
    for method, (keys, tapped) in zip(methods[1:], pairings[1:]):
        if tapped != signature:
            raise ValueError(
                f"{base_ptn} {method.name} taps another dtype or width than "
                f"{methods[0].name}"
            )
        for name, key in keys.items():
            first = owner[name]
            if key != first and not _same_tensor(base_ptn, key, base_ptn, first):
                raise ValueError(f"{base_ptn} {method.name} binds another {name}")
    return owner


def _read_package_tensor(path: str, key: str) -> tuple[torch.Tensor, TensorMeta]:
    """One constant of the package at `path`: its stored bytes, read alone
    from the stored safetensors member, and its graph metadata."""
    with zipfile.ZipFile(path) as package:
        info = package.getinfo(SAFETENSORS_ENTRY)
        names = set(package.namelist())
        aliases = (
            json.loads(package.read(ALIASES_ENTRY)) if ALIASES_ENTRY in names else {}
        )
        meta = _constant_metas(package.read(PTG_ENTRY)).get(key)
    if meta is None:
        raise ValueError(f"{path} has no constant {key!r}")
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{path} stores its constants compressed")
    member = f"{path}'s {SAFETENSORS_ENTRY}"
    with open(path, "rb") as file:
        file.seek(info.header_offset)
        local = file.read(_LOCAL_HEADER_BYTES)
        if len(local) != _LOCAL_HEADER_BYTES or not local.startswith(
            _LOCAL_HEADER_SIGNATURE
        ):
            raise ValueError(f"{member} has no local zip header")
        name_length, extra_length = struct.unpack("<HH", local[_LOCAL_HEADER_LENGTHS])
        start = info.header_offset + _LOCAL_HEADER_BYTES + name_length + extra_length
        file.seek(start)
        prefix = file.read(_SAFETENSORS_LENGTH_BYTES)
        if len(prefix) != _SAFETENSORS_LENGTH_BYTES:
            raise ValueError(f"{member} ends before its header length")
        (header_length,) = struct.unpack("<Q", prefix)
        payload = info.file_size - _SAFETENSORS_LENGTH_BYTES - header_length
        if payload < 0:
            raise ValueError(f"{member}'s header runs past the member")
        header = json.loads(file.read(header_length))
        entry = header.get(aliases.get(key, key))
        if not isinstance(entry, dict):
            raise ValueError(f"{member} has no entry for {key!r}")
        begin, end = entry["data_offsets"]
        if not 0 <= begin <= end <= payload:
            raise ValueError(f"{member}'s {key!r} lies outside the member")
        file.seek(start + _SAFETENSORS_LENGTH_BYTES + header_length + begin)
        data = bytearray(file.read(end - begin))
    tensor = torch.frombuffer(data, dtype=_SAFETENSORS_DTYPES[entry["dtype"]])
    return tensor.reshape(entry["shape"]), meta


def _describe(meta: TensorMeta) -> str:
    scheme = meta.quant.scheme if meta.quant is not None else None
    encoding = (
        "plain"
        if scheme is None
        else (
            scheme.codec if isinstance(scheme, PackedQuant) else type(scheme).__name__
        )
    )
    return f"{meta.dtype.name} {[dim.min for dim in meta.sizes]} {encoding}"


def _as_weight(name: str, stored: torch.Tensor, meta: TensorMeta) -> torch.Tensor:
    """A module weight that exports to `stored` with `meta`, the base's `name`:
    the GGUF blocks of a packed constant, or the plain float tensor. Refuses
    any other, which a draft cannot import."""
    sizes = [dim.min for dim in meta.sizes]
    scheme = meta.quant.scheme if meta.quant is not None else None
    if (scheme is None and stored.dtype.is_floating_point) or (
        isinstance(scheme, PackedQuant) and scheme.codec.startswith("gguf:")
    ):
        if scheme is None:
            return stored.reshape(sizes)
        return ExportableGGUFTensor(
            stored.reshape(sizes[0], -1), scheme.codec[len("gguf:") :], torch.float32
        )
    raise ValueError(
        f"the base's {name} is {_describe(meta)}; a draft imports only a plain "
        "float or GGUF-packed tensor, not AffineGroup (8da4w) weights"
    )


def load_base_head(
    base_ptn: str, base_keys: dict[str, str], config: DFlashConfig
) -> _TargetHead:
    """The base's token embeddings and output head, as the base stores them
    under `base_keys`, their data keys by llm name, over the base's
    vocabulary: the size of its token embeddings' first dim."""
    tensors = {
        name: _read_package_tensor(base_ptn, base_keys[name]) for name in _BASE_TENSORS
    }
    vocab_size = tensors["token_embd.weight"][1].sizes[0].min
    with torch.device("meta"):
        module = _TargetHead(vocab_size, config.dim)
    for name, local in _BASE_TENSORS.items():
        stored, meta = tensors[name]
        if tuple(dim.min for dim in meta.sizes) != (vocab_size, config.dim):
            raise ValueError(
                f"base {name} is {[d.min for d in meta.sizes]}, the draft "
                f"needs {[vocab_size, config.dim]}"
            )
        assign_one(module, local, _as_weight(name, stored, meta))
    return module.eval()


def _conv_prepare(
    conv: DFlashGroupedConv, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """DFlashGroupedConv.prepare over [owners, block, dim] in tensors of at
    most four dims, which every engine takes: a side's coefficients are
    [owners, block, taps, groups]."""
    width = conv.taps * conv.num_groups
    projected = conv.kernel_projection(x)
    sides = [
        projected[..., side * width : (side + 1) * width].unflatten(
            -1, (conv.taps, conv.num_groups)
        )
        for side in (0, 1)
    ]
    return _convolve(conv, x, sides[0], 0), sides[1]


def _convolve(
    conv: DFlashGroupedConv, x: torch.Tensor, delta: torch.Tensor, side: int
) -> torch.Tensor:
    """DFlashGroupedConv._convolve, one tap at a time: each tap shifts the
    block's rows by its index within each owner's block."""
    blocks = x.float().unflatten(-1, (conv.num_groups, conv.group_size))
    base = (
        conv.base_kernel[side].float().view(conv.taps, conv.num_groups, conv.group_size)
    )
    output = (base[0] + delta[:, :, 0, :, None].float()) * blocks
    for tap in range(1, conv.taps):
        shifted = F.pad(blocks, (0, 0, 0, 0, tap, 0))[:, : x.shape[1]]
        output = output + (base[tap] + delta[:, :, tap, :, None].float()) * shifted
    return output.flatten(-2).to(x.dtype)


def _feed_forward(layer: DFlashDecoderLayer, x: torch.Tensor) -> torch.Tensor:
    h = layer.post_attention_layernorm(x)
    if layer.mlp_conv is None:
        return layer.mlp(h)
    h, coefficients = _conv_prepare(layer.mlp_conv, h)
    return _convolve(layer.mlp_conv, layer.mlp(h), coefficients, 1)


def _select(
    selector: CandidateSelector,
    candidate_ids: torch.Tensor,
    unary: torch.Tensor,
    hidden: torch.Tensor,
    anchors: torch.Tensor,
) -> torch.Tensor:
    """CandidateSelector.forward, gathering codebook rows by the candidates and
    anchors themselves rather than by a concatenation of the two, so that an
    engine can bound every gather by its source, and shifting the gathered
    rows without an empty slice when one row proposes."""
    successors = selector.successor_codebook(candidate_ids)
    anchor = selector.predecessor_codebook(anchors)[:, None, None]
    predecessors = torch.cat(
        (
            anchor.expand(-1, 1, selector.top_k, -1),
            selector.predecessor_codebook(candidate_ids),
        ),
        dim=1,
    )[:, : candidate_ids.shape[1]]
    projected = selector.hidden_projection(hidden)
    pair_scores = (predecessors * projected[:, :, None]) @ successors.transpose(-1, -2)
    return unary.float()[:, :, None] + pair_scores.float()


class DFlashDraftMethod(nn.Module):
    """The draft method of the module docstring, over a loaded draft."""

    def __init__(
        self, draft: DFlashDraftModel, embed: nn.Embedding, head: nn.Linear
    ) -> None:
        super().__init__()
        config = draft.config
        # Context K/V live in the off-graph cache, not in these buffers.
        for layer in draft.layers:
            if hasattr(layer.self_attn, "kv_cache"):
                del layer.self_attn.kv_cache
        self.draft = draft
        self.embed = embed
        self.head = head
        head_dim = config.head_dim
        self.register_buffer(
            "inv_freq",
            1.0
            / config.rope_theta
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim),
            persistent=False,
        )

    def forward(
        self,
        draft_tokens: torch.Tensor,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        kv_order: torch.Tensor,
        proposal_rows: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        config = self.draft.config
        owners, block = draft_tokens.shape
        context = target_hidden.shape[1]
        torch._check(block == config.block_size)
        torch._check(positions.shape[0] == context + owners * block)
        torch._check(kv_order.shape[0] == positions.shape[0])

        x = self.embed(draft_tokens)
        if config.input_embedding_scale != 1.0:
            x = x * config.input_embedding_scale
        ctx = self.draft.hidden_norm(self.draft.fc(target_hidden))
        cache_positions = positions[kv_order][:, None]
        for layer_id, layer in enumerate(self.draft.layers):
            h = layer.input_layernorm(x)
            conv = layer.attention_conv
            if conv is not None:
                h, coefficients = _conv_prepare(conv, h)
            h = self._attend(
                layer_id,
                layer.self_attn,
                h.reshape(1, owners * block, -1),
                ctx,
                positions[None],
                self.inv_freq,
                kv_order,
                cache_positions,
            )
            h = h.reshape(owners, block, -1)
            if conv is not None:
                h = _convolve(conv, h, coefficients, 1)
            x = x + h
            x = x + _feed_forward(layer, x)

        hidden = self.draft.norm(x)[:, 1 : 1 + proposal_rows.shape[0]]
        if self.draft.candidate_selector is None:
            best, candidate_ids = torch.topk(self.head(hidden), 1, dim=-1)
            # Zero scores computed from the logits, with no new fill op.
            best = best.float()
            return candidate_ids, (best - best)[..., None]
        logits = self.head(hidden) * config.output_multiplier
        softcap = config.final_logit_softcapping
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        unary, candidate_ids = torch.topk(logits, config.selector_top_k, dim=-1)
        return candidate_ids, _select(
            self.draft.candidate_selector,
            candidate_ids,
            unary,
            hidden,
            draft_tokens[:, 0],
        )

    @staticmethod
    def _attend(
        layer_id: int,
        attn: nn.Module,
        x: torch.Tensor,
        ctx: torch.Tensor,
        positions: torch.Tensor,
        inv_freq: torch.Tensor,
        kv_order: torch.Tensor,
        cache_positions: torch.Tensor,
    ) -> torch.Tensor:
        width = x.shape[1]
        context = ctx.shape[1]
        heads, kv_heads, head_dim = attn.n_heads, attn.n_kv_heads, attn.head_dim
        k = torch.cat([attn.k_proj(ctx), attn.k_proj(x)], dim=1)
        v = torch.cat([attn.v_proj(ctx), attn.v_proj(x)], dim=1)
        rows = context + width
        k = attn.k_norm(k.view(1, rows, kv_heads, head_dim))
        # Draft tensors rotate NeoX-style: half-split rather than interleaved.
        k = rope_op(k.transpose(1, 2), positions, inv_freq).transpose(1, 2)
        k = k.reshape(rows, kv_heads, head_dim)[kv_order][None].transpose(1, 2)
        v = v.view(rows, kv_heads, head_dim)[kv_order][None]
        q = attn.q_norm(attn.q_proj(x).view(1, width, heads, head_dim))
        q = rope_op(q.transpose(1, 2), positions[:, context:], inv_freq)
        y = update_and_attend(
            q, k, v.transpose(1, 2), cache_positions, layer_id, attn.attn_scale, q.dtype
        )
        return attn.o_proj(y.transpose(1, 2).reshape(1, width, -1))


def draft_windows(config: DFlashConfig) -> list[int]:
    pattern = config.sliding_window_pattern or [False] * config.n_layers
    return [config.sliding_window if sliding else 0 for sliding in pattern]


def draft_taps(config: DFlashConfig) -> list[str]:
    """The base values the draft taps, by llm name, in context-row order."""
    return [f"blk.{layer}.inp" for layer in config.target_layers]


def draft_metadata(config: DFlashConfig, max_context: int) -> dict[str, object]:
    """What a runner reads: the draft cache's geometry and DFlash's facts."""
    n = config.n_layers
    geometry = write_cache_geometry(
        [config.n_kv_heads] * n, [config.head_dim] * n, draft_windows(config)
    )
    return (
        {
            name: value.tolist() if isinstance(value, torch.Tensor) else value
            for name, value in geometry.items()
        }
        | write_max_context_len(config.max_seq_len)
        | write_vocab_size(config.vocab_size)
        | {
            BLOCK_SIZE_KEY: config.block_size,
            MASK_TOKEN_ID_KEY: config.mask_token_id,
            TARGET_TAPS_KEY: draft_taps(config),
            MAX_CONTEXT_KEY: max_context,
        }
        | ({SELECTOR_TOP_K_KEY: config.selector_top_k} if config.selector_top_k else {})
    )


def draft_call(
    config: DFlashConfig,
    owners: list[tuple[int, int]],
    proposals: int,
    generator: torch.Generator,
) -> tuple[list[torch.Tensor], list[int]]:
    """Inputs of one draft call over owners 0, 1, ... with (start, context
    rows) each, random hidden states and anchors, and the sequence of each K/V
    row in the order the cache takes them."""
    block = config.block_size
    context = sum(rows for _, rows in owners)
    tokens = torch.full((len(owners), block), config.mask_token_id)
    tokens[:, 0] = torch.randint(
        0, config.vocab_size, (len(owners),), generator=generator
    )
    hidden = torch.randn(
        1, context, config.n_target_layers * config.dim, generator=generator
    )
    positions = [p for start, rows in owners for p in range(start, start + rows)]
    positions += [
        p for start, rows in owners for p in range(start + rows, start + rows + block)
    ]
    kv_order, seq_ids, offset = [], [], 0
    for owner, (_, rows) in enumerate(owners):
        kv_order += range(offset, offset + rows)
        kv_order += range(context + owner * block, context + (owner + 1) * block)
        seq_ids += [owner] * (rows + block)
        offset += rows
    inputs = [
        tokens,
        hidden,
        torch.tensor(positions),
        torch.tensor(kv_order),
        torch.arange(1, 1 + proposals),
    ]
    return inputs, seq_ids


def reference_cache(config: DFlashConfig, capacity: int) -> CellReferenceCache:
    """An eager cell cache of the draft's geometry, for draft calls run eagerly."""
    return CellReferenceCache(
        CacheConfig(
            n_layers=config.n_layers,
            n_kv_heads=config.n_kv_heads,
            head_dim=config.head_dim,
            capacity=capacity,
            layers=[
                LayerPolicy.ring(w) if w else LayerPolicy.flat()
                for w in draft_windows(config)
            ],
            dflash_block_size=config.block_size,
        )
    )


def golden_samples(
    method: DFlashDraftMethod, calls: list[list[tuple[int, int]]], seed: int = 0
) -> SampleSet:
    """One sample per entry of `calls`: a draft call from an empty cache over
    its owners' (start, context rows), positions from start, every block row
    after the first proposing, with its eager outputs."""
    config = method.draft.config
    generator = torch.Generator().manual_seed(seed)
    key = f"export_dflash/{id(method)}"
    samples = []
    for owners in calls:
        cache = reference_cache(
            config, sum(r for _, r in owners) + config.block_size * len(owners)
        )
        inputs, seq_ids = draft_call(config, owners, config.block_size - 1, generator)
        REGISTRY.install(key, cache)
        try:
            cache.declare_step(seq_ids)
            with torch.no_grad(), REGISTRY.active(key):
                outputs = list(method(*inputs))
        finally:
            REGISTRY.uninstall(key)
        samples.append(Sample([Call("draft_forward", inputs, outputs)]))
    return SampleSet(samples, source="eager/cpu", tol=[1e-3, 1e-3])


def export_draft(
    method: DFlashDraftMethod, max_context: int, max_owners: int
) -> ExportedProgram:
    """``draft_forward`` for up to `max_owners` blocks and `max_context` new
    context rows a call."""
    config = method.draft.config
    block = config.block_size
    if block < 2:
        raise ValueError("a DFlash block holds an anchor and a proposal")
    if max_context < 1 or max_owners < 1:
        raise ValueError(
            f"max_context ({max_context}) and max_owners ({max_owners}) must be "
            "at least 1"
        )
    if max_owners == 1 and max_context > 1:
        raise ValueError("one owner exports only with one context row a call")
    # A bound of one is a static dim.
    owners = (
        Dim("draft_owners", min=1, max=max_owners) if max_owners > 1 else Dim.STATIC
    )
    context = (
        Dim("draft_context", min=1, max=max_context) if max_context > 1 else Dim.STATIC
    )
    sample_owners = min(2, max_owners)
    sample_context = min(3, max_context)
    rows = sample_context + sample_owners * block
    with torch.no_grad():
        return export(
            method,
            (
                torch.zeros((sample_owners, block), dtype=torch.long),
                torch.zeros((1, sample_context, config.n_target_layers * config.dim)),
                torch.arange(rows, dtype=torch.long),
                torch.arange(rows, dtype=torch.long),
                torch.arange(1, block),
            ),
            dynamic_shapes=(
                {0: owners},
                {1: context},
                {0: Dim.AUTO},
                {0: Dim.AUTO},
                (
                    {0: Dim("draft_proposals", min=1, max=block - 1)}
                    if block > 2
                    else None
                ),
            ),
            strict=True,
        )


def load_draft_method(
    draft_gguf: str, base_ptn: str
) -> tuple[DFlashDraftMethod, dict[str, str]]:
    """The draft of `draft_gguf` over the tensors it imports from `base_ptn`,
    and their data keys in the base (base_pairing)."""
    draft, config = load_dflash_gguf(draft_gguf, activation_dtype=torch.float32)
    base_keys = base_pairing(
        base_ptn, draft_taps(config), config.n_target_layers * config.dim
    )
    head = load_base_head(base_ptn, base_keys, config)
    # A draft GGUF records no vocabulary; the draft's is its base's.
    vocab_size = head.embed.num_embeddings
    selector = draft.candidate_selector
    if selector is not None and (
        selector.successor_codebook.num_embeddings != vocab_size
    ):
        raise ValueError(
            "the draft's candidate selector covers "
            f"{selector.successor_codebook.num_embeddings} tokens, its base "
            f"{vocab_size}"
        )
    if not 0 <= config.mask_token_id < vocab_size:
        raise ValueError(
            f"the draft's mask token {config.mask_token_id} is outside the "
            f"base's vocabulary of {vocab_size}"
        )
    draft.config = dataclasses.replace(config, vocab_size=vocab_size)
    return DFlashDraftMethod(draft, head.embed, head.head).eval(), base_keys


def save_draft(
    method: DFlashDraftMethod,
    program: ExportedProgram,
    metadata: dict[str, object],
    path: str,
) -> None:
    """Saves `program` as the draft package at `path`, importing the base's
    tensors under the data keys its lowered program binds for them, which its
    llm annotations name too."""
    package = to_native({_DRAFT_METHOD: program}, metadata=metadata)
    paths = {id(module): name for name, module in method.named_modules()}
    (lowered,) = package.program.methods
    keys = {ref.data_key for ref in lowered.constants or []}
    names = {}
    for name, module in (
        ("token_embd.weight", method.embed),
        ("output.weight", method.head),
    ):
        prefix = f"{_DRAFT_METHOD}/{paths[id(module)]}."
        found = [
            prefix + weight
            for weight in ("weight", "parametrizations.weight.original0")
            if prefix + weight in keys
        ]
        if len(found) != 1:
            raise ValueError(f"the draft program binds no single {name}")
        names[name] = found[0]
    llm: dict[str, object] = {
        "version": LLM_VERSION,
        "methods": {_DRAFT_METHOD: names},
    }
    imports = {key: name for name, key in names.items()}
    package.save(path, annotations={"llm": llm}, imports=imports)


def check_imports(draft_ptn: str, base_ptn: str, base_keys: dict[str, str]) -> None:
    """Checks that the saved draft imports each of the base's tensors at
    `base_keys`, by llm name, binding it with the base's dtype, sizes and
    quantization."""
    with zipfile.ZipFile(draft_ptn) as package:
        draft_metas = _constant_metas(package.read(PTG_ENTRY))
    with zipfile.ZipFile(base_ptn) as package:
        base_metas = _constant_metas(package.read(PTG_ENTRY))
    imports = read_imports(draft_ptn)
    for name, key in base_keys.items():
        draft_keys = [k for k, imported in imports.items() if imported == name]
        if len(draft_keys) != 1:
            raise ValueError(f"the draft imports no single {name}")
        draft, base = draft_metas[draft_keys[0]], base_metas[key]
        if draft != base:
            raise ValueError(
                f"the draft binds {name} as {_describe(draft)}; the base "
                f"stores it as {_describe(base)}"
            )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--draft_gguf", required=True, help="DFlash or DFlash2 draft GGUF"
    )
    parser.add_argument(
        "--target_ptn",
        required=True,
        help="the base .ptn the draft runs beside, whose token embeddings and "
        "output head the package imports",
    )
    parser.add_argument("--output", required=True, help=".ptn to write")
    parser.add_argument(
        "--max_context",
        type=int,
        default=512,
        help="most new context rows one call takes, e.g. a prefill chunk",
    )
    parser.add_argument("--max_owners", type=int, default=4)
    parser.add_argument(
        "--samples",
        action="store_true",
        help="write golden samples: draft calls of one and two owners, from "
        "an empty cache, with their eager outputs",
    )
    return parser.parse_args()


def main(
    *, gguf_published: ModelInfo | None = None, gguf_endpoint: str | None = None
) -> None:
    """Export; programmatic callers may supply previously fetched HF file info
    for the draft GGUF's provenance."""
    args = _parse_args()
    logging.basicConfig(level=logging.INFO)
    # A two-owner sample gives 3 context rows to its first owner.
    if args.samples and args.max_context < 3:
        raise ValueError("--samples needs --max_context of at least 3")
    method, base_keys = load_draft_method(args.draft_gguf, args.target_ptn)
    metadata = draft_metadata(method.draft.config, args.max_context)
    metadata |= gguf_source_metadata(
        args.draft_gguf, published=gguf_published, endpoint=gguf_endpoint
    )
    program = export_draft(method, args.max_context, args.max_owners)
    save_draft(method, program, metadata, args.output)
    check_imports(args.output, args.target_ptn, base_keys)
    print(f"saved {args.output}")
    if args.samples:
        context = min(args.max_context, 24)
        calls = [[(0, context)], [(0, 3), (0, context - 3)]]
        write_samples(args.output, "golden", golden_samples(method, calls))
        print(f"wrote {len(calls)} golden samples")


if __name__ == "__main__":
    main()
