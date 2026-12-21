# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export a supported Hugging Face decoder-only LM through the native backend.

Builds the model with ``AutoModelForCausalLM`` from a Hugging Face model
directory (or only its config, with random weights), wraps it with the cache
adapter from ``transformers.integrations.executorch``, and exports the
``(input_ids [1, T], cache_position [T])`` signature. A model with
linear-attention layers exports a static one-token ``forward`` instead, its
recurrent states held as buffers, and a ``prefill`` for longer calls (below).
Reports which operators the native partitioner leaves behind. ``--gguf`` takes the weights from a GGUF
file of an architecture ``gguf_hf`` supports instead, keeping its quantized blocks
packed in the PTN; with ``--dequantize_gguf`` they become the float32 weights
eager computes from them instead. ``--offgraph_cache`` exports attention as
``kvcache::update_and_attend`` with no KV cache in the graph; the runner owns the
cache. ``--samples`` appends a ``golden`` sample set:
eager logits for a prefill and a few greedy decode steps per prompt.
A linear-attention model's Gated DeltaNet rules export as
``native::gated_delta_rule``, or with ``--gdn_op aten`` as transformers' ATen
ops. With the native op it also exports ``prefill``, taking 2 to
``--prefill_tokens`` prompt tokens per call and sharing ``forward``'s states.
The package's ``annotations.json`` gives the ``llm`` names a runtime feature
resolves, such as each decoder layer's input, as transformers defines them.
"""

import argparse
import contextlib
import functools
import inspect
import logging
import re
import sys
import weakref
from collections.abc import Callable, Iterator

import torch
import torch.nn as nn
from executorch.backends.native.custom_ops import gated_delta_rule_op
from executorch.backends.native.examples.hf_llm.annotations import (
    _decoder_layers,
    annotation_problems,
    checked_annotations,
    llm_annotations,
)
from executorch.backends.native.examples.hf_llm.gguf_hf import (
    check_config_tensors,
    gguf_architecture,
    gguf_context_length,
    gguf_to_hf,
)
from executorch.backends.native.examples.hf_llm.hf_utils import (
    PositionedStaticLayer,
    report_lowering,
)
from executorch.backends.native.examples.hf_llm.source_metadata import (
    config_json_digest,
    gguf_source_metadata,
    resolve_hf_source,
)
from executorch.exir.native import (
    Call,
    NativeProgramManager,
    Sample,
    SampleSet,
    to_native,
    write_samples,
)
from executorch.extension.llm.cache.hf_attention import register_offgraph_attention
from executorch.extension.llm.cache.reference_cache import (
    CacheConfig,
    LayerPolicy,
    SequenceReferenceCache,
)
from executorch.extension.llm.cache.update_and_attend import REGISTRY
from executorch.extension.llm.export.gguf import ExportableGGUFTensor, iter_gguf
from executorch.extension.llm.export.load import assign_one, iter_checkpoint, RawIter
from executorch.extension.llm.export.model_metadata import (
    write_cache_geometry,
    write_logits_to_keep_mode,
    write_max_context_len,
)
from executorch.extension.llm.export.quant.convert import Convert
from executorch.extension.llm.export.text_lm import TEXT_ONLY
from huggingface_hub import ModelInfo
from torch.export import Dim, export, ExportedProgram
from torch.utils.hooks import RemovableHandle
from torchao.quantization import (
    Int8DynamicActivationIntxWeightConfig,
    IntxWeightOnlyConfig,
    quantize_,
)
from torchao.quantization.granularity import PerGroup
from torchao.utils import TorchAOBaseTensor
from transformers import (
    AttentionInterface,
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    PretrainedConfig,
    PreTrainedModel,
)
from transformers.cache_utils import (
    LinearAttentionCacheLayerMixin,
    LinearAttentionLayer,
    StaticCache,
    StaticLayer,
    StaticSlidingWindowLayer,
)
from transformers.configuration_utils import get_head_shapes
from transformers.integrations.executorch import TorchExportableModuleForDecoderOnlyLM
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import (
    and_masks,
    AttentionMaskInterface,
    causal_mask_function,
    chunked_overlay,
    sliding_window_overlay,
)


logger: logging.Logger = logging.getLogger(__name__)

_OFFGRAPH_ATTENTION = "offgraph"
# A decoder layer's module path, e.g. "model.layers.3" or "model.layers.3.self_attn".
_LAYER_PATH = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


@contextlib.contextmanager
def _parameters_on_meta() -> Iterator[None]:
    """Create parameters on the meta device and buffers as usual, so computed
    buffers such as RoPE frequencies keep their values. Weights are assigned
    later. What accelerate's ``init_empty_weights`` did, which transformers no
    longer re-exports."""
    register = nn.Module.register_parameter

    def register_on_meta(module, name, param):
        register(module, name, param)
        if param is not None:
            module._parameters[name] = nn.Parameter(
                param.to("meta"), requires_grad=param.requires_grad
            )

    nn.Module.register_parameter = register_on_meta
    try:
        yield
    finally:
        nn.Module.register_parameter = register


# Per-layer config lists, kept for the layers --layers keeps.
_PER_LAYER = ("layer_types", "layer_rope_theta")


def _load(
    path: str,
    layers: int,
    random_weights: bool,
    empty_weights: bool,
    offgraph_cache: bool = False,
    revision: str | None = None,
) -> nn.Module:
    config = AutoConfig.from_pretrained(path, revision=revision)
    text_config = config.get_text_config()
    if layers:
        text_config.num_hidden_layers = layers
        for name in _PER_LAYER:
            if getattr(text_config, name, None):
                setattr(text_config, name, getattr(text_config, name)[:layers])
    auto_class, text_only = TEXT_ONLY.get(
        config.model_type, (AutoModelForCausalLM, None)
    )
    if text_only and not offgraph_cache:
        raise ValueError(f"{config.model_type} exports only with --offgraph_cache")
    if offgraph_cache:
        register_offgraph_attention(_OFFGRAPH_ATTENTION)
    attn = _OFFGRAPH_ATTENTION if offgraph_cache else "sdpa"
    # batched_mm experts gather each token's expert weights and multiply them
    # in core ATen ops; the default grouped_mm does not export.
    kwargs = {
        "dtype": torch.float32,
        "attn_implementation": attn,
        "experts_implementation": "batched_mm",
    }
    # Without the checkpoint's own weights, a multimodal config builds only its
    # text decoder, unless a text-only module takes the whole model.
    build_config = config if text_only else text_config
    if empty_weights:
        with _parameters_on_meta():
            model = auto_class.from_config(build_config, **kwargs)
    elif random_weights:
        model = auto_class.from_config(build_config, **kwargs)
    else:
        model = auto_class.from_pretrained(
            path, config=config, revision=revision, **kwargs
        )
    if text_only:
        model = text_only(model)
    model.generation_config.use_cache = True
    model.generation_config.cache_implementation = "static"
    return model.eval()


def load_gguf(
    model: nn.Module,
    path: str,
    architecture: str | None = None,
    raw_iter: RawIter | None = None,
    truncated: bool = False,
    dequantize: bool = False,
) -> None:
    """Replace every parameter with a GGUF file's weights; quantized ones stay
    ``ExportableGGUFTensor`` so the PTN carries the GGUF blocks. ``architecture``
    defaults to the file's ``general.architecture``. ``truncated`` loads a model
    built with fewer layers from the file's first blocks.

    ``dequantize`` replaces each quantized weight, after the same mapping and
    conversions, with the float32 tensor eager dequantizes it to, so the model
    computes what the quantized one computes in eager and exports without packed
    blocks.

    A GGUF tensor that loads into several parameters (a tied lm_head) is
    converted once, and every one of them is bound to the same parameter, so
    export emits one constant for all its consumers, quantized or not.

    ``ExportableGGUFTensor``'s ``aten.embedding`` drops ``padding_idx``, which
    only affects gradients, so the dequantized twin clears it on each embedding
    whose weight it dequantized; both then export the same ``aten.embedding``."""
    permutations: dict[str, torch.Tensor] = {}
    architecture = architecture or gguf_architecture(path)
    key_map, convert = gguf_to_hf(
        model, architecture, truncated, input_permutations=permutations
    )
    dequantized: set[str] = set()
    if dequantize:
        convert = _dequantizing(convert, dequantized)
    read = raw_iter or iter_gguf
    shapes = {n: p.shape for n, p in model.named_parameters(remove_duplicate=False)}
    expected = set(shapes)
    # A GGUF may also hold persistent buffers, e.g. Gemma 4's per-layer output
    # scales; those it lacks keep their initial values.
    state = model.state_dict()
    for name, buffer in model.named_buffers():
        if name in state:
            shapes.setdefault(name, buffer.shape)
    loaded = set()
    # id(value) -> (value, its first FQN); holding value keeps the id unique.
    bound: dict[int, tuple[torch.Tensor, str]] = {}
    for fqn, value in iter_checkpoint(
        path,
        key_map=key_map,
        convert=convert,
        tie_map={"model.embed_tokens.weight": ("lm_head.weight", False)},
        dtype=torch.float32,
        raw_iter=lambda p: check_config_tensors(model, architecture, read(p)),
    ):
        if fqn not in shapes:
            raise ValueError(f"GGUF tensor maps to unknown parameter {fqn!r}")
        want = tuple(shapes[fqn])
        if fqn in ("model.embed_tokens.weight", "lm_head.weight"):
            # llama.cpp can trim the vocabulary to the tokenizer's size.
            want = (value.shape[0], *want[1:])
        if tuple(value.shape) != want:
            raise ValueError(f"{fqn}: GGUF shape {tuple(value.shape)} != model {want}")
        if id(value) in bound:
            module, _, attr = fqn.rpartition(".")
            setattr(
                model.get_submodule(module),
                attr,
                model.get_parameter(bound[id(value)][1]),
            )
        else:
            assign_one(model, fqn, value)
            bound[id(value)] = (value, fqn)
        loaded.add(fqn)
    if not expected <= loaded:
        raise ValueError(f"GGUF is missing {sorted(expected - loaded)}")
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Embedding) and f"{name}.weight" in dequantized:
            module.padding_idx = None
    _register_input_permutations(model, permutations)


# The hooks _register_input_permutations installed on each model.
_INPUT_PERMUTATION_HANDLES: weakref.WeakKeyDictionary[
    nn.Module, list[RemovableHandle]
] = weakref.WeakKeyDictionary()


def _register_input_permutations(
    model: nn.Module, permutations: dict[str, torch.Tensor]
) -> None:
    """Reorder the input of each weight's module in `permutations`, replacing
    the reorderings an earlier load registered."""
    for handle in _INPUT_PERMUTATION_HANDLES.pop(model, []):
        handle.remove()
    _INPUT_PERMUTATION_HANDLES[model] = [
        model.get_submodule(fqn.rpartition(".")[0]).register_forward_pre_hook(
            _PermuteInput(permutation)
        )
        for fqn, permutation in permutations.items()
    ]


class _PermuteInput:
    """A forward pre-hook computing ``x[..., permutation]`` for a module whose
    GGUF weight keeps its blocks in the stored column order. Only swaps of
    two axes of the last dim are supported: they export as a view and a
    transpose, which every engine supports, rather than a gather."""

    def __init__(self, permutation: torch.Tensor) -> None:
        n = permutation.numel()
        indices = torch.arange(n)
        for outer in (d for d in range(2, n + 1) if n % d == 0):
            for inner in (d for d in range(2, n // outer + 1) if n // outer % d == 0):
                axes = (outer, inner, n // outer // inner)
                if torch.equal(
                    indices.view(axes).transpose(0, 1).flatten(), permutation
                ):
                    self.axes = axes
                    return
        raise NotImplementedError(
            "a packed GGUF weight's input reordering swaps no two axes"
        )

    def __call__(
        self, module: nn.Module, args: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        x, *rest = args
        return (x.unflatten(-1, self.axes).transpose(-3, -2).flatten(-3), *rest)


def _dequantizing(convert: Convert, dequantized: set[str]) -> Convert:
    """`convert`, then dequantizes GGUF weights, adding their FQNs to
    `dequantized`."""

    def convert_and_dequantize(fqn: str, value: torch.Tensor) -> torch.Tensor:
        value = convert(fqn, value)
        if isinstance(value, ExportableGGUFTensor):
            dequantized.add(fqn)
            return value.dequantize(torch.float32)
        return value

    return convert_and_dequantize


_EXPORT_ATTENTION = "native_export"
# Attention arguments `_attention` implements besides query, key, value, the
# mask and its own `softcap`: both paths apply the scale, and the mask, always
# materialized, carries causality and the sliding window, so `is_causal` changes
# nothing. `dropout` passes only when zero.
_IMPLEMENTED_ATTENTION_ARGS = frozenset({"scaling", "is_causal", "sliding_window"})
# Model-level flags transformers forwards to every attention call; they select
# outputs, not the attention itself. Packed-sequence arguments (`cu_seq_lens_*`,
# `max_length_*`, `seq_idx`) are not here: export runs one sequence and leaves
# them None.
_INERT_ATTENTION_ARGS = frozenset(
    {
        "position_ids",
        "use_cache",
        "output_attentions",
        "output_hidden_states",
        "output_router_logits",
        "num_items_in_batch",
        "deterministic",
        # transformers 5 forwards it to every attention; the mask encodes it.
        "cache_position",
    }
)


def _check_attention_args(module: nn.Module, kwargs: dict) -> None:
    """Raise for an attention argument export would drop: SDPA ignores what it
    does not know, e.g. attention sinks, and the PTN would then differ from
    eager."""
    for name, value in kwargs.items():
        if value is None or name in _INERT_ATTENTION_ARGS:
            continue
        if name in _IMPLEMENTED_ATTENTION_ARGS:
            continue
        if name == "dropout" and not value:
            continue
        raise NotImplementedError(
            f"{type(module).__name__} (layer {getattr(module, 'layer_idx', '?')}) "
            f"passes {name}={_describe(value)} to attention, which export does "
            "not implement"
        )


def _describe(value: object) -> str:
    if isinstance(value, torch.Tensor):
        return f"<tensor {tuple(value.shape)}>"
    return repr(value)


def _softcapped_attention(
    query, key, value, attention_mask, softcap, scaling=None, **kwargs
):
    """Transformers' eager attention, which caps the attention logits; SDPA
    cannot. Each KV head's group of query heads attends as one batch row, the
    pairing ``repeat_kv`` makes, so every tensor stays 4-D."""
    batch, heads, tokens, head_dim = query.shape
    kv_heads, num_keys = key.shape[1], key.shape[2]
    if scaling is None:
        scaling = head_dim**-0.5
    grouped = query.reshape(batch, kv_heads, heads // kv_heads * tokens, head_dim)
    scores = torch.matmul(grouped, key.to(query.dtype).transpose(2, 3)) * scaling
    scores = scores.reshape(batch, heads, tokens, num_keys)
    scores = torch.tanh(scores / softcap) * softcap
    if attention_mask is not None:
        # The boolean mask as eager's additive one: 0 where attended, the
        # dtype's minimum elsewhere.
        low = torch.finfo(scores.dtype).min
        scores = scores + (attention_mask.to(scores.dtype) * -low + low)
    weights = nn.functional.softmax(scores, dim=-1, dtype=torch.float32)
    weights = weights.to(query.dtype)
    output = torch.matmul(
        weights.reshape(batch, kv_heads, -1, num_keys), value.to(query.dtype)
    )
    return (
        output.reshape(batch, heads, tokens, -1).transpose(1, 2).contiguous(),
        weights,
    )


def _attention(module, query, key, value, attention_mask, softcap=None, **kwargs):
    _check_attention_args(module, kwargs)
    if softcap is not None:
        return _softcapped_attention(
            query, key, value, attention_mask, softcap, **kwargs
        )
    if key.dtype == query.dtype:
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, **kwargs
        )
    # TEMPORARY: an FP16 KV cache for an FP32 model. Remove this once PTN moves
    # to ExecuTorch's off-graph KV cache (extension/llm/cache), where the KV
    # dtype is runtime cache configuration rather than part of the graph.
    output, weights = sdpa_attention_forward(
        module, query.to(key.dtype), key, value, attention_mask, **kwargs
    )
    return output.to(query.dtype), weights


# Mask arguments transformers passes that `_layer_mask` reads (`config`,
# `device`) or can ignore: it rebuilds the causal, sliding-window or chunked mask
# transformers builds from `mask_function`, as a boolean mask SDPA takes as is.
_KNOWN_MASK_ARGS = frozenset(
    {"config", "device", "dtype", "mask_function", "allow_is_causal_skip", "use_vmap"}
)


def _check_mask_args(kwargs: dict) -> None:
    """Raise for a mask `_layer_mask` would not reproduce: transformers passes
    ``use_vmap=True`` when a model composes its own overlay onto the mask, e.g.
    Gemma 3's bidirectional attention, and ``allow_is_bidirectional_skip`` only
    for a bidirectional mask; refuse any other argument it does not know."""
    if kwargs.get("use_vmap"):
        raise NotImplementedError(
            "export does not implement a model's own attention mask overlay"
        )
    for name, value in kwargs.items():
        if value is not None and name not in _KNOWN_MASK_ARGS:
            raise NotImplementedError(
                f"export does not implement the attention mask argument {name}"
            )


def _code(function: object) -> object:
    # Every function one def statement creates shares that def's code object, so
    # code identity tells which factory built a closure.
    return getattr(function, "__code__", None)


def _closure(function: object) -> dict[str, object]:
    """The values a nested function closes over, by name."""
    cells = function.__closure__ or ()
    return {
        name: cell.cell_contents
        for name, cell in zip(function.__code__.co_freevars, cells)
    }


def _local_overlay(mask_function: object) -> tuple[str, int | None]:
    """What ``mask_function`` adds to causality: ``("causal", None)``,
    ``("sliding", window)`` or ``("chunked", size)``, the masks transformers
    builds from its factories. Raise for any other function, e.g. one composed
    with packed sequences, bidirectional blocks or a bidirectional mask, which
    `_layer_mask` would drop. A chunked mask's left padding is zero: export
    takes no padding mask."""
    if mask_function is causal_mask_function:
        return "causal", None
    if _code(mask_function) is _code(and_masks(causal_mask_function)):
        parts = _closure(mask_function)["mask_functions"]
        if len(parts) == 2 and parts[1] is causal_mask_function:
            overlay = _code(parts[0])
            if overlay is _code(sliding_window_overlay(0)):
                return "sliding", _closure(parts[0])["sliding_window"]
            if overlay is _code(chunked_overlay(0, torch.zeros(1))):
                return "chunked", _closure(parts[0])["chunk_size"]
    raise NotImplementedError(
        f"export does not implement the attention mask function {mask_function!r}"
    )


def _layer_mask(
    batch_size: int,
    cache_position: torch.Tensor | None = None,
    kv_length: int = 0,
    kv_offset: int = 0,
    attention_mask: torch.Tensor | None = None,
    local_size: int | None = None,
    q_length: int | None = None,
    q_offset: int | torch.Tensor = 0,
    **kwargs,
) -> torch.Tensor:
    """One layer's mask, always materialized from comparisons. transformers 4's
    ``sdpa_mask_without_vmap`` applies the config's sliding window or chunks to
    every layer; transformers 5's ``sdpa_mask`` drops masks that SDPA's
    ``is_causal`` could stand in for and builds windows from a scalar ``full``.
    transformers 5 passes ``q_length`` and ``q_offset`` instead of
    ``cache_position``. Only sliding-window and chunked masks pass a
    ``local_size``."""
    _check_mask_args(kwargs)
    if attention_mask is not None:
        raise ValueError("export takes no padding mask")
    kind, size = _local_overlay(kwargs.get("mask_function", causal_mask_function))
    if size != local_size:
        raise NotImplementedError(
            f"the mask function's local size {size} is not local_size {local_size}"
        )
    if cache_position is None:
        cache_position = torch.arange(q_length, device=kwargs.get("device")) + q_offset
    kv_arange = torch.arange(kv_length, device=cache_position.device)
    kv_arange += kv_offset
    positions = cache_position.view(-1, 1)
    mask = kv_arange <= positions
    if kind == "sliding":
        mask *= (positions - size) < kv_arange
    elif kind == "chunked":
        mask *= (kv_arange // size) == (positions // size)
    return mask[None, None, :, :].expand(batch_size, -1, -1, -1)


# transformers' Gated DeltaNet layers call these module-level rules.
_GDN_RULES = ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule")


def _native_gdn_rule(
    rule,
    query,
    key,
    value,
    g,
    beta,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    **kwargs,
):
    """`rule`, one of transformers' gated delta rules, as native::gated_delta_rule
    when key and value heads are equally wide. Only the op reads the state it
    returns, which is value-major."""
    if key.shape[-1] != value.shape[-1] or kwargs.get("cu_seqlens") is not None:
        return rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            **kwargs,
        )
    if initial_state is None:
        batch, _, heads, dim = key.shape
        initial_state = key.new_zeros((batch, heads, dim, dim), dtype=torch.float32)
    out, state = gated_delta_rule_op(
        query, key, value, g, beta, initial_state, use_qk_l2norm_in_kernel
    )
    return out, state if output_final_state else None


@contextlib.contextmanager
def native_gdn_rules(model: nn.Module) -> Iterator[None]:
    """Within it, `model`'s transformers Gated DeltaNet layers run their
    chunked and recurrent rules as native::gated_delta_rule: one op per layer
    and call, a decode step or a prompt chunk."""
    modules = {sys.modules[type(m).__module__] for m in model.modules()}
    rules = [
        (module, name, getattr(module, name))
        for module in modules
        if all(hasattr(module, r) for r in _GDN_RULES)
        for name in _GDN_RULES
    ]
    for module, name, rule in rules:
        setattr(module, name, functools.partial(_native_gdn_rule, rule))
    try:
        yield
    finally:
        for module, name, rule in rules:
            setattr(module, name, rule)


class LastTokenLM(nn.Module):
    """Use the Transformers ExecuTorch cache wrapper and return last-position logits."""

    def __init__(
        self,
        model: PreTrainedModel,
        max_cache_len: int,
        kv_cache_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        # transformers' export wrapper turns sliding-window layers into plain
        # StaticLayers and the rewrite below keeps only keys and values, so
        # refuse static layers that keep more, e.g. an indexer's keys or a
        # linear attention's, before either runs.
        layers = StaticCache(config=model.config, max_cache_len=max_cache_len).layers
        for layer in layers:
            if (
                isinstance(layer, StaticLayer)
                and type(layer) not in (StaticLayer, StaticSlidingWindowLayer)
            ) or (
                isinstance(layer, LinearAttentionCacheLayerMixin)
                and type(layer) is not LinearAttentionLayer
            ):
                raise NotImplementedError(
                    f"export does not support {type(layer).__name__} cache layers"
                )
        # Linear-attention layers keep recurrent states, not keys and values,
        # which transformers' export wrapper cannot hold. Their models export
        # static one-token calls: the chunked path their prompts take in eager
        # does not export with a dynamic token count.
        self.recurrent = any(type(layer) is LinearAttentionLayer for layer in layers)
        self.tokens_per_call = 1 if self.recurrent else None
        # TODO(PTN): attention exports as masked, non-causal GQA aten.sdpa over
        # the whole static cache; engines must pattern-match it back to causal
        # SDPA.
        if self.recurrent:
            self.cached = _RecurrentCacheModule(model, max_cache_len)
        else:
            self.cached = TorchExportableModuleForDecoderOnlyLM(
                model, batch_size=1, max_cache_len=max_cache_len
            ).model
        self.cache = (
            self.cached.static_cache
            if hasattr(self.cached, "static_cache")
            else self.cached.cache
        )
        self._write_cache_at_input_positions(
            max_cache_len, kv_cache_dtype, kv_cache_dtype != model.dtype
        )
        self._use_export_attention(model)
        if self.recurrent:
            self._register_recurrent_states()

    def _register_recurrent_states(self) -> None:
        """transformers creates linear-attention states in the model's own
        forward: one eager call creates them, and they become buffers every
        call reads and writes. They start at zero, so the PTN stores no
        values for them."""
        with torch.no_grad():
            self(
                torch.zeros((1, 1), dtype=torch.long), torch.zeros(1, dtype=torch.long)
            )
        for i, layer in enumerate(self.cache.layers):
            if not isinstance(layer, LinearAttentionLayer):
                continue
            for s in range(layer.number_of_states):
                if layer.is_conv_states_initialized[s]:
                    self.cached.register_buffer(
                        f"conv_state_{i}_{s}", layer.conv_states[s], persistent=False
                    )
                if layer.is_recurrent_states_initialized[s]:
                    self.cached.register_buffer(
                        f"recurrent_state_{i}_{s}",
                        layer.recurrent_states[s],
                        persistent=False,
                    )
        self.cache.reset()

    def _continue_or_reset_recurrent_states(self, cache_position: torch.Tensor) -> None:
        """A call continues the recurrent states, except one at position 0,
        which starts a sequence: the graph multiplies them by 0 there, so the
        runtime needs no reset call. That clears finite states only: a NaN or
        infinity left by an earlier sequence survives (0 * NaN is NaN) and
        persists until the program is reloaded."""
        keep = cache_position[:1] != 0
        for layer in self.cache.layers:
            if not isinstance(layer, LinearAttentionLayer):
                continue
            for s in range(layer.number_of_states):
                # Traced as a constant: the graph always takes transformers'
                # path that reads the states.
                layer.has_previous_state[s] = layer.is_conv_states_initialized[s]
                if layer.is_conv_states_initialized[s]:
                    state = layer.conv_states[s]
                    state.mul_(keep.to(state.dtype))
                if layer.is_recurrent_states_initialized[s]:
                    state = layer.recurrent_states[s]
                    state.mul_(keep.to(state.dtype))

    def _write_cache_at_input_positions(
        self, max_cache_len: int, dtype: torch.dtype, change_dtype: bool
    ) -> None:
        # Sliding-window and chunked layers keep every position too: their
        # attention mask, not a rolling buffer, limits what they attend.
        for i, old in enumerate(self.cache.layers):
            if not isinstance(old, StaticLayer):
                if change_dtype:
                    raise ValueError(
                        f"cannot change the KV dtype of {type(old).__name__}"
                    )
                continue
            layer = PositionedStaticLayer.replacing(old, dtype, max_cache_len)
            self.cache.layers[i] = layer
            self.cached.register_buffer(f"key_cache_{i}", layer.keys, persistent=False)
            self.cached.register_buffer(
                f"value_cache_{i}", layer.values, persistent=False
            )

    def _use_export_attention(self, model: PreTrainedModel) -> None:
        # Whatever attention the model was configured with: transformers keeps
        # registrations process-wide, so every wrapper registers the same
        # functions, and `_attention` takes the boolean mask `_layer_mask` builds.
        AttentionInterface.register(_EXPORT_ATTENTION, _attention)
        AttentionMaskInterface.register(_EXPORT_ATTENTION, _layer_mask)
        model.config._attn_implementation = _EXPORT_ATTENTION

    def forward(
        self, input_ids: torch.Tensor, cache_position: torch.Tensor
    ) -> torch.Tensor:
        # transformers 5 takes positions from the cache's length, not cache_position.
        for layer in self.cache.layers:
            layer.cumulative_length = cache_position[:1].clone()
            if isinstance(layer, PositionedStaticLayer):
                layer.positions = cache_position
        if self.recurrent:
            self._continue_or_reset_recurrent_states(cache_position)
        return self.cached.model(
            input_ids=input_ids,
            cache_position=cache_position,
            attention_mask=None,
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=1,
        ).logits

    def call_inputs(
        self, input_ids: torch.Tensor, positions: torch.Tensor
    ) -> list[torch.Tensor]:
        return [input_ids, positions]

    def reset_cache(self) -> None:
        self.cache.reset()

    def cache_scope(self) -> contextlib.AbstractContextManager:
        return contextlib.nullcontext()


def _cache_windows(config) -> list[int]:
    """Per layer, the sliding window HF attends over, or 0 for full attention.

    Without layer_types (e.g. Mistral), HF windows every layer when
    sliding_window is set.
    """
    window = getattr(config, "sliding_window", None)
    layer_types = getattr(config, "layer_types", None)
    if not layer_types:
        return [window or 0] * config.num_hidden_layers
    unsupported = set(layer_types) - {"full_attention", "sliding_attention"}
    if unsupported:
        raise ValueError(
            f"--offgraph_cache does not support {sorted(unsupported)} layers "
            f"({config.model_type})"
        )
    if "sliding_attention" in layer_types and not window:
        raise ValueError(f"{config.model_type} has sliding layers but no window")
    return [window if t == "sliding_attention" else 0 for t in layer_types]


class OffGraphLastTokenLM(nn.Module):
    """Last-position logits with the KV cache outside the graph, or with
    ``selected`` the logits of the token indices a third input names, which a
    batched forward over several sequences needs.

    Each attention layer emits ``kvcache::update_and_attend`` over this step's
    K/V; the cache, not the graph, applies a sliding layer's window, so the
    runner learns the windows from ``metadata()``. Eager calls (golden
    samples) run inside ``cache_scope()``, which makes a reference cache of
    ``capacity`` positions the active one.
    """

    # Off-graph caches export full and sliding attention only, never a static
    # token count.
    tokens_per_call = 0

    def __init__(
        self,
        model: nn.Module,
        capacity: int,
        selected: bool = False,
        max_context_len: int | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.selected = selected
        config = model.config.get_text_config()
        self._windows = _cache_windows(config)
        if any(isinstance(shape, list) for shape in get_head_shapes(config)):
            raise NotImplementedError(
                f"--offgraph_cache: {config.model_type} sets head_dim or the "
                "KV head count per layer, and off-graph caches take one for "
                "every layer"
            )
        self._head_dim = (
            getattr(config, "head_dim", None)
            or config.hidden_size // config.num_attention_heads
        )
        self._kv_heads = config.num_key_value_heads
        # The longest context the model supports: the caller's, else
        # config.json's, else the reference cache's.
        configured = getattr(config, "max_position_embeddings", None)
        if max_context_len and configured and max_context_len != configured:
            logger.info(
                "declaring a %d-token context; config.json's "
                "max_position_embeddings is %d",
                max_context_len,
                configured,
            )
        self._max_context_len = max_context_len or configured or capacity
        self._reference = SequenceReferenceCache(
            CacheConfig(
                n_layers=config.num_hidden_layers,
                n_kv_heads=self._kv_heads,
                head_dim=self._head_dim,
                capacity=capacity,
                layers=[
                    LayerPolicy.ring(w) if w else LayerPolicy.flat()
                    for w in self._windows
                ],
            )
        )
        self._key = f"export_hf_llm/{id(self)}"

    def metadata(self) -> dict[str, int | list[int]]:
        """The cache geometry and the model's context length, under the names
        LLM runners read them by."""
        n = len(self._windows)
        geometry = write_cache_geometry(
            [self._kv_heads] * n, [self._head_dim] * n, self._windows
        )
        return (
            {
                name: value.tolist() if isinstance(value, torch.Tensor) else value
                for name, value in geometry.items()
            }
            | write_max_context_len(self._max_context_len)
            | write_logits_to_keep_mode("selected" if self.selected else "last")
        )

    def call_inputs(
        self, input_ids: torch.Tensor, positions: torch.Tensor
    ) -> list[torch.Tensor]:
        """A call's inputs, selecting the last token's logits."""
        last = torch.tensor([input_ids.shape[1] - 1], dtype=torch.long)
        return [input_ids, positions, last] if self.selected else [input_ids, positions]

    def forward(
        self,
        input_ids: torch.Tensor,
        cache_position: torch.Tensor,
        logits_to_keep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(
            input_ids=input_ids,
            cache_position=cache_position,
            # The model would derive positions from its (absent) cache's length.
            position_ids=cache_position.unsqueeze(0),
            use_cache=False,
            past_key_values=None,
            logits_to_keep=logits_to_keep if self.selected else 1,
        ).logits

    def token_embedding(self, input_ids: torch.Tensor) -> torch.Tensor:
        """The rows the decoder reads for `input_ids`: the model's whole
        embedding path, any scale or norm of its embedding module included."""
        return self.model.get_input_embeddings()(input_ids)

    def text_decoder(
        self,
        inputs_embeds: torch.Tensor,
        cache_position: torch.Tensor,
        logits_to_keep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            position_ids=cache_position.unsqueeze(0),
            use_cache=False,
            past_key_values=None,
            logits_to_keep=logits_to_keep if self.selected else 1,
        ).logits

    def reset_cache(self) -> None:
        self._reference.reset()

    @contextlib.contextmanager
    def cache_scope(self) -> Iterator[None]:
        REGISTRY.install(self._key, self._reference)
        try:
            with REGISTRY.active(self._key):
                yield
        finally:
            REGISTRY.uninstall(self._key)


class _RecurrentCacheModule(nn.Module):
    """A model and its transformers StaticCache, for caches with
    linear-attention layers, which TorchExportableModuleForDecoderOnlyLM
    cannot hold: it registers every layer's keys and values."""

    def __init__(self, model: PreTrainedModel, max_cache_len: int) -> None:
        super().__init__()
        self.model = model
        self.cache = StaticCache(config=model.config, max_cache_len=max_cache_len)
        num_heads, head_dim = get_head_shapes(model.config.get_text_config())
        self.cache.early_initialization(
            1, num_heads, head_dim, model.dtype, model.device
        )


# TEMPORARY: use torchao-based 8da4w quantization until PTN export has its own
# quantization flow.
def _quantize_8da4w(
    model: PreTrainedModel, group_size: int, embedding_group_size: int
) -> None:
    quantize_(
        model,
        IntxWeightOnlyConfig(
            weight_dtype=torch.int4,
            granularity=PerGroup(embedding_group_size),
            intx_choose_qparams_algorithm="hqq_scale_only",
        ),
        filter_fn=lambda m, _: isinstance(m, nn.Embedding),
    )
    quantize_(
        model,
        Int8DynamicActivationIntxWeightConfig(
            weight_dtype=torch.int4,
            weight_granularity=PerGroup(group_size),
            intx_choose_qparams_algorithm="hqq_scale_only",
        ),
        filter_fn=lambda m, _: isinstance(m, nn.Linear)
        and m.in_features % group_size == 0,
    )


_PROMPTS = (
    "The capital of France is",
    "Once upon a time, in a small village by the sea, there lived a",
    "def fibonacci(n):",
    "The three primary colors are red,",
    "Water boils at a temperature of",
)
_DECODE_STEPS = 4
# Advisory (atol, rtol) for engine logits against eager ones. Engines quantize
# activations their own way, not torchao's, so quantized weights get a looser bound.
_FLOAT_TOL = (1e-3, 1e-3)
_QUANTIZED_TOL = (2.0, 5e-2)


def _sample_prompts(
    model: str,
    count: int,
    max_seq_length: int,
    cache_len: int,
    revision: str | None = None,
) -> list[list[int]]:
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    prompts = [tokenizer.encode(p) for p in _PROMPTS[:count]]
    longest = max(map(len, prompts))
    if longest > max_seq_length - 1 or longest + _DECODE_STEPS > cache_len:
        raise ValueError("a sample prompt and its decode steps do not fit")
    return prompts


def prefill_calls(length: int, max_tokens: int) -> list[int]:
    """The call sizes that feed `length` prompt tokens: calls of `max_tokens`,
    then the rest in one call; without a prefill method, one token per call."""
    if max_tokens < 2:
        return [1] * length
    full, rest = divmod(length, max_tokens)
    return [max_tokens] * full + ([rest] if rest else [])


def call_method(tokens: int) -> str:
    """The method of a linear-attention package that takes `tokens` tokens."""
    return "forward" if tokens == 1 else "prefill"


def export_prefill(
    wrapper: LastTokenLM, max_tokens: int, strict: bool = True
) -> ExportedProgram:
    """A linear-attention wrapper's ``prefill``: 2 to `max_tokens` tokens per
    call, reading and writing the states ``forward`` does. Needs the Gated
    DeltaNet rules on native::gated_delta_rule, which takes any token count;
    transformers' chunked rule loops over a count of chunks."""
    tokens = Dim("prefill_tokens", min=2, max=max_tokens)
    example = min(max_tokens, 8)
    with torch.no_grad():
        return export(
            wrapper,
            (torch.zeros((1, example), dtype=torch.long), torch.arange(example)),
            dynamic_shapes={"input_ids": {1: tokens}, "cache_position": {0: tokens}},
            strict=strict,
        )


@contextlib.contextmanager
def _as_forward(wrapper: nn.Module, method: str) -> Iterator[nn.Module]:
    """`wrapper` with `method` as its forward, so an export of it keeps the
    module names `forward`'s export has."""
    wrapper.forward = getattr(wrapper, method)
    try:
        yield wrapper
    finally:
        del wrapper.forward


def takes_inputs_embeds(model: nn.Module) -> bool:
    """Whether `model`'s text decoder takes rows in place of token ids, so
    ``token_embedding`` and ``text_decoder`` can be exported from it."""
    return "inputs_embeds" in inspect.signature(model.forward).parameters


def is_multimodal(config: PretrainedConfig) -> bool:
    """Whether `config`, the checkpoint's own, has a vision tower. Read it from
    the config the loader starts from: a model built from a multimodal config's
    text config has lost its vision section."""
    return isinstance(getattr(config, "vision_config", None), PretrainedConfig)


def export_embeddings_methods(
    wrapper: OffGraphLastTokenLM, max_seq_length: int, strict: bool = True
) -> dict[str, ExportedProgram]:
    """``token_embedding``, token ids to the rows the decoder reads, and
    ``text_decoder``, those rows to logits over the off-graph cache
    ``forward`` advances, with ``forward``'s dynamic token count."""
    seq = Dim("seq", min=1, max=max_seq_length - 1)
    ids = torch.zeros((1, 6), dtype=torch.long)
    with torch.no_grad():
        rows = wrapper.token_embedding(ids)
        with _as_forward(wrapper, "token_embedding") as module:
            embedding = export(
                module, (ids,), dynamic_shapes={"input_ids": {1: seq}}, strict=strict
            )
        with _as_forward(wrapper, "text_decoder") as module:
            decoder = export(
                module,
                (torch.zeros_like(rows), torch.arange(6), torch.tensor([0, 5])),
                dynamic_shapes={
                    "inputs_embeds": {1: seq},
                    "cache_position": {0: seq},
                    "logits_to_keep": {0: Dim("rows", min=1, max=max_seq_length - 1)},
                },
                strict=strict,
            )
    return {"token_embedding": embedding, "text_decoder": decoder}


def check_cache_layer_ids(programs: dict[str, ExportedProgram], layers: int) -> None:
    """Each decoder method writes the off-graph cache of layers 0..layers-1
    once each, every call's layer_id the index of the decoder layer whose
    module made it, so methods sharing one cache find each layer's rows; equal
    shapes would hide two swapped layers. token_embedding writes none."""
    for name, program in programs.items():
        seen = []
        for node in program.graph.nodes:
            if node.op != "call_function" or "update_and_attend" not in str(
                node.target
            ):
                continue
            stack = [path for path, _ in node.meta.get("nn_module_stack", {}).values()]
            found = [m for path in stack if (m := _LAYER_PATH.search(path))]
            layer = node.args[4] if len(node.args) > 4 else node.kwargs.get("layer_id")
            if (
                not isinstance(layer, int)
                or isinstance(layer, bool)
                or not found
                or int(found[-1].group(1)) != layer
            ):
                raise ValueError(
                    f"{name}: off-graph cache call {node.name} has layer_id "
                    f"{layer}, but runs in {stack[-1] if stack else 'no module'}"
                )
            seen.append(layer)
        want = [] if name == "token_embedding" else list(range(layers))
        if sorted(seen) != want:
            raise ValueError(
                f"{name} writes off-graph cache layers {sorted(seen)}, not "
                f"{want or 'none'}"
            )


def _embeddings_sample(wrapper: OffGraphLastTokenLM, ids: list[int]) -> Sample:
    """`ids` from an empty cache through ``token_embedding`` and then
    ``text_decoder``, the path a prompt with media rows takes."""
    wrapper.reset_cache()
    input_ids = torch.tensor([ids], dtype=torch.long)
    positions = torch.arange(len(ids), dtype=torch.long)
    rows = wrapper.token_embedding(input_ids)
    keep = wrapper.call_inputs(input_ids, positions)[2:]
    logits = wrapper.text_decoder(rows, positions, *keep)
    return Sample(
        [
            Call("token_embedding", [input_ids], [rows]),
            Call("text_decoder", [rows, positions, *keep], [logits]),
        ]
    )


def golden_samples(
    wrapper: LastTokenLM | OffGraphLastTokenLM,
    prompts: list[list[int]],
    decode_steps: int,
    prefill_tokens: int = 0,
    embeddings_methods: bool = False,
) -> SampleSet:
    """Per tokenized prompt, from an empty cache: the prompt in one call, or,
    for a linear-attention wrapper, in `prefill_calls` on their methods; then
    `decode_steps` calls each fed the previous call's eager argmax."""
    if not all(prompts):
        raise ValueError("golden_samples: every prompt needs at least one token")
    quantized = any(isinstance(p, TorchAOBaseTensor) for p in wrapper.parameters())
    samples = []
    with torch.no_grad(), wrapper.cache_scope():
        for ids in prompts:
            wrapper.reset_cache()
            sizes = (
                prefill_calls(len(ids), prefill_tokens)
                if wrapper.tokens_per_call
                else [len(ids)]
            )
            calls, start = [], 0
            for size in sizes:
                input_ids = torch.tensor([ids[start : start + size]], dtype=torch.long)
                positions = torch.arange(start, start + size, dtype=torch.long)
                inputs = wrapper.call_inputs(input_ids, positions)
                logits = wrapper(*inputs)
                method = call_method(size) if wrapper.tokens_per_call else "forward"
                calls.append(Call(method, inputs, [logits]))
                start += size
            for _ in range(decode_steps):
                input_ids = logits[:, -1].argmax(dim=-1, keepdim=True)
                positions = positions[-1:] + 1
                inputs = wrapper.call_inputs(input_ids, positions)
                logits = wrapper(*inputs)
                calls.append(Call("forward", inputs, [logits]))
            samples.append(Sample(calls))
            if embeddings_methods:
                samples.append(_embeddings_sample(wrapper, ids))
    wrapper.reset_cache()
    tol = _QUANTIZED_TOL if quantized else _FLOAT_TOL
    return SampleSet(samples, source="eager/cpu", tol=tol)


def _parse_args() -> argparse.Namespace:  # noqa: C901
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", required=True, help="Hugging Face model directory or hub ID."
    )
    parser.add_argument(
        "--random_weights",
        action="store_true",
        help="Use only the model's config, with random weights.",
    )
    parser.add_argument(
        "--layers",
        type=int,
        default=0,
        help="Keep only the first N layers; with --gguf, load their weights.",
    )
    parser.add_argument("--max_seq_length", type=int, default=128)
    parser.add_argument("--max_context_length", type=int, default=0)
    parser.add_argument("--output", default="")
    parser.add_argument("--non_strict", action="store_true")
    parser.add_argument("--quantize", choices=["none", "8da4w"], default="none")
    parser.add_argument("--group_size", type=int, default=128)
    parser.add_argument("--embedding_group_size", type=int, default=32)
    parser.add_argument(
        "--gguf",
        default="",
        help="GGUF file with the model's weights; --model supplies the config.",
    )
    parser.add_argument(
        "--dequantize_gguf",
        action="store_true",
        help="With --gguf, export each quantized weight as the float32 tensor "
        "eager dequantizes it to: a plain-float twin of the quantized export, "
        "with the same mapping, and the same graph once the quantized one's "
        "dequantize_gguf nodes are removed.",
    )
    parser.add_argument("--kv_cache_dtype", choices=["fp32", "fp16"], default="fp32")
    parser.add_argument(
        "--offgraph_cache",
        action="store_true",
        help="Export attention as kvcache::update_and_attend with no KV cache in "
        "the graph; the runner owns the cache and sets its capacity and dtype.",
    )
    parser.add_argument(
        "--context_length",
        type=int,
        default=0,
        help="With --offgraph_cache, the longest context the package declares "
        "(get_max_context_len). Default: the GGUF's <architecture>."
        "context_length with --gguf, else config.json's "
        "max_position_embeddings.",
    )
    parser.add_argument(
        "--gdn_op",
        choices=["native", "aten"],
        default="native",
        help="How Gated DeltaNet rules export: as native::gated_delta_rule, "
        "which the ggml engine runs, or as transformers' ATen ops, which the "
        "ggml engine does not run.",
    )
    parser.add_argument(
        "--prefill_tokens",
        type=int,
        default=None,
        help="For a linear-attention model on the native Gated DeltaNet op, the "
        "most prompt tokens a call of its prefill method takes (default 512, at "
        "most max_seq_length - 1); 0 exports forward alone.",
    )
    parser.add_argument(
        "--logits_to_keep",
        choices=["last", "selected"],
        default="last",
        help="With --offgraph_cache: 'selected' adds a third int64[K] input of "
        "token indices whose logits to return, for a batching runtime that "
        "puts several sequences in one forward.",
    )
    parser.add_argument(
        "--embeddings_methods",
        choices=["auto", "on", "off"],
        default="auto",
        help="Also export token_embedding and text_decoder, the methods a "
        "runtime splicing media rows into a prompt runs. auto: when the model's "
        "config is multimodal and its text decoder takes inputs_embeds; on: for "
        "any model whose text decoder takes inputs_embeds, refusing one that "
        "does not. Needs --offgraph_cache and --logits_to_keep selected. With "
        "these methods the llm names are checked against transformers even "
        "without --samples, and a name the check does not confirm fails the "
        "export.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=0,
        help=f"Append eager logits for the first N of {len(_PROMPTS)} built-in "
        f"prompts, each a prefill and {_DECODE_STEPS} decode calls, as forward's "
        "'golden' sample set, and check the llm names against transformers on "
        "them, leaving out, with an error, any the check does not confirm (with "
        "the embeddings methods such a name fails the export instead); needs "
        "--output and a tokenizer in --model.",
    )
    args = parser.parse_args()
    if not 0 <= args.samples <= len(_PROMPTS) or (args.samples and not args.output):
        parser.error(f"--samples takes 0 to {len(_PROMPTS)} and needs --output")
    if args.dequantize_gguf and not args.gguf:
        parser.error("--dequantize_gguf needs --gguf")
    if args.gguf and (args.random_weights or args.quantize != "none"):
        parser.error(
            "--gguf loads every weight; it excludes --random_weights and --quantize"
        )
    if args.logits_to_keep == "selected" and not args.offgraph_cache:
        parser.error("--logits_to_keep selected needs --offgraph_cache")
    if args.offgraph_cache and (
        args.max_context_length or args.kv_cache_dtype != "fp32"
    ):
        parser.error(
            "--offgraph_cache leaves the KV cache to the runner; it excludes "
            "--max_context_length and --kv_cache_dtype"
        )
    if args.context_length < 0 or (args.context_length and not args.offgraph_cache):
        parser.error("--context_length takes a positive count and --offgraph_cache")
    if args.max_seq_length < 7:
        parser.error(
            "--max_seq_length must be at least 7: the example prompt has 6 tokens"
        )
    cache_len = args.max_context_length or args.max_seq_length
    if cache_len < args.max_seq_length - 1:
        parser.error("the context must hold a full prompt of max_seq_length - 1 tokens")
    if args.prefill_tokens is None:
        args.prefill_tokens = (
            min(512, args.max_seq_length - 1) if args.gdn_op == "native" else 0
        )
    elif args.prefill_tokens and not 1 < args.prefill_tokens < args.max_seq_length:
        parser.error("--prefill_tokens must be 0 or in [2, max_seq_length - 1]")
    elif args.prefill_tokens and args.gdn_op != "native":
        parser.error(
            "--prefill_tokens needs --gdn_op native: transformers' chunked rule "
            "exports for a fixed token count only"
        )
    elif args.prefill_tokens and args.offgraph_cache:
        parser.error(
            "--prefill_tokens exports linear attention's prefill method, which "
            "--offgraph_cache does not export"
        )
    return args


def _wants_embeddings_methods(
    args: argparse.Namespace,
    model: nn.Module,
    source_config: Callable[[], PretrainedConfig],
) -> bool:
    """Whether to export token_embedding and text_decoder: requested, or, for
    auto, a model whose checkpoint config is multimodal. `source_config` reads
    that config, only once the methods could be exported."""
    if args.embeddings_methods == "off":
        return False
    exportable = args.offgraph_cache and args.logits_to_keep == "selected"
    if args.embeddings_methods == "on":
        if not takes_inputs_embeds(model):
            raise ValueError(
                "--embeddings_methods on: the model's text decoder takes no "
                "inputs_embeds"
            )
        if not exportable:
            raise ValueError(
                "--embeddings_methods on needs --offgraph_cache and "
                "--logits_to_keep selected"
            )
        return True
    if not takes_inputs_embeds(model):
        if is_multimodal(model.config):
            logger.warning(
                "not exporting token_embedding and text_decoder: %s's text "
                "decoder takes no inputs_embeds",
                model.config.model_type,
            )
        return False
    if not exportable:
        if is_multimodal(model.config):
            logger.warning(
                "not exporting token_embedding and text_decoder: they need "
                "--offgraph_cache and --logits_to_keep selected"
            )
        return False
    return is_multimodal(source_config())


def _builtin_prompt(model: nn.Module) -> list[int]:
    """Token ids for checking llm names when no sample prompts are given."""
    vocab = model.config.get_text_config().vocab_size
    return [(7 * k + 1) % vocab for k in range(6)]


def _strict_annotations(
    wrapper: nn.Module,
    model: nn.Module,
    package: NativeProgramManager,
    samples: SampleSet,
    quantized_activations: bool,
) -> dict[str, dict[str, object]]:
    """The llm names of a package with the embeddings methods, every one of
    them confirmed against transformers. Runtimes pair drafts and media rows by
    these names, so a name that is missing or wrong fails the export."""
    annotations = llm_annotations(wrapper, model, package)
    problems = annotation_problems(
        wrapper,
        model,
        package,
        annotations,
        samples.samples,
        quantized_activations=quantized_activations,
    )
    if problems:
        raise ValueError(
            "llm names failed the check against transformers: "
            + "; ".join(
                f"{method}: {name} ({why})"
                for method, found in problems.items()
                for name, why in found.items()
            )
        )
    methods = annotations["llm"]["methods"]
    layers = len(_decoder_layers(model))
    taps = [f"blk.{n}.inp" for n in range(1, layers)]
    required = {
        "forward": ["token_embd.weight", "output.weight", "result_output", "blk.0.inp"]
        + taps,
        "text_decoder": ["output.weight", "result_output"] + taps,
        "token_embedding": ["token_embd.weight"],
    }
    for method, names in required.items():
        missing = [name for name in names if name not in methods.get(method, {})]
        if missing:
            raise ValueError(f"{method} has no {', '.join(missing)}")
    # A draft reads a tap from either decoder method, so both give it alike.
    metas = {
        method.name: {
            value.name: value.meta for value in method.graph.tensor_values or []
        }
        for method in package.program.methods
    }

    def shape(method: str, name: str) -> tuple[object, list[tuple[int, int]]]:
        meta = metas[method][methods[method][name]]
        return meta.dtype, [(dim.min, dim.max) for dim in meta.sizes]

    for name in taps:
        if shape("forward", name) != shape("text_decoder", name):
            raise ValueError(
                f"{name}: forward gives {shape('forward', name)}, text_decoder "
                f"{shape('text_decoder', name)}"
            )
    # Every method the package provides is declared, its names or none.
    for method in package.program.methods:
        methods.setdefault(method.name, {})
    return annotations


def _annotations(
    wrapper: nn.Module,
    model: nn.Module,
    package: NativeProgramManager,
    samples: SampleSet | None,
    quantized_activations: bool,
) -> dict[str, dict[str, object]] | None:
    """The llm names to save with `package`, checked against transformers on
    `samples` when there are any, or None if finding or checking them fails:
    the names are optional, so the package is then saved without them."""
    try:
        annotations = llm_annotations(wrapper, model, package)
        if samples is not None:
            annotations = checked_annotations(
                wrapper,
                model,
                package,
                annotations,
                samples.samples,
                quantized_activations=quantized_activations,
            )
        return annotations
    except Exception:
        logger.exception("llm: saving without annotations.json")
        return None


def main(  # noqa: C901
    *, gguf_published: ModelInfo | None = None, gguf_endpoint: str | None = None
) -> None:
    """Export; programmatic callers may supply previously fetched HF file info."""
    args = _parse_args()
    revision, provenance = resolve_hf_source(args.model)
    cache_len = args.max_context_length or args.max_seq_length
    prompts = (
        _sample_prompts(
            args.model, args.samples, args.max_seq_length, cache_len, revision=revision
        )
        if args.samples
        else []
    )
    logging.basicConfig(level=logging.INFO)
    torch.manual_seed(0)

    model = _load(
        args.model,
        args.layers,
        args.random_weights,
        empty_weights=bool(args.gguf),
        offgraph_cache=args.offgraph_cache,
        revision=revision,
    )
    # Before the GGUF loads: a refused request fails in seconds.
    embeddings_methods = _wants_embeddings_methods(
        args,
        model,
        lambda: AutoConfig.from_pretrained(args.model, revision=revision),
    )
    provenance |= config_json_digest(
        args.model, provenance.get("general.source.revision")
    )
    if args.gguf:
        load_gguf(
            model,
            args.gguf,
            truncated=bool(args.layers),
            dequantize=args.dequantize_gguf,
        )
        if args.output:
            provenance.update(
                gguf_source_metadata(
                    args.gguf, published=gguf_published, endpoint=gguf_endpoint
                )
            )
    if args.quantize == "8da4w":
        _quantize_8da4w(model, args.group_size, args.embedding_group_size)
    rules = (
        native_gdn_rules(model) if args.gdn_op == "native" else contextlib.nullcontext()
    )
    with rules:
        if args.offgraph_cache:
            context_length = args.context_length or (
                gguf_context_length(args.gguf) if args.gguf else None
            )
            if context_length:
                logger.info(
                    "context length %s, from %s",
                    context_length,
                    "--context_length" if args.context_length else "the GGUF",
                )
            wrapper = OffGraphLastTokenLM(
                model,
                cache_len,
                selected=args.logits_to_keep == "selected",
                max_context_len=context_length,
            ).eval()
        else:
            kv_cache_dtype = (
                torch.float16 if args.kv_cache_dtype == "fp16" else torch.float32
            )
            wrapper = LastTokenLM(model, cache_len, kv_cache_dtype).eval()

        if wrapper.tokens_per_call:
            tokens = wrapper.tokens_per_call
            print(f"linear-attention model: exporting a static {tokens}-token forward")
            input_ids = torch.zeros((1, tokens), dtype=torch.long)
            dynamic_shapes = None
        else:
            input_ids = torch.zeros((1, 6), dtype=torch.long)
            seq = Dim("seq", min=1, max=args.max_seq_length - 1)
            dynamic_shapes = {"input_ids": {1: seq}, "cache_position": {0: seq}}
        cache_position = torch.arange(input_ids.shape[1], dtype=torch.long)
        inputs = wrapper.call_inputs(input_ids, cache_position)
        if len(inputs) == 3:
            # Trace two rows: export specializes a size of 1.
            inputs[2] = torch.tensor([0, input_ids.shape[1] - 1])
            dynamic_shapes["logits_to_keep"] = {
                0: Dim("rows", min=1, max=args.max_seq_length - 1)
            }
        with torch.no_grad():
            ep = export(
                wrapper,
                tuple(inputs),
                dynamic_shapes=dynamic_shapes,
                strict=not args.non_strict,
            )
        programs = {"forward": ep}
        if embeddings_methods:
            print("exporting token_embedding and text_decoder")
            programs |= export_embeddings_methods(
                wrapper, args.max_seq_length, not args.non_strict
            )
            check_cache_layer_ids(programs, len(_decoder_layers(model)))
        prefill_tokens = args.prefill_tokens if wrapper.tokens_per_call else 0
        if prefill_tokens:
            print(f"exporting prefill for 2 to {prefill_tokens} tokens per call")
            programs["prefill"] = export_prefill(
                wrapper, prefill_tokens, not args.non_strict
            )
        # Before the report: its re-trace shares export's ShapeEnv, so a dim it made
        # static would look static to to_native, which then would not report it.
        metadata = (wrapper.metadata() if args.offgraph_cache else {}) | provenance
        if args.output:
            package = to_native(
                programs if len(programs) > 1 else ep, metadata=metadata or None
            )
        else:
            package = None
        for name, program in programs.items():
            report_lowering(program, name)

        samples = (
            golden_samples(
                wrapper,
                prompts,
                _DECODE_STEPS,
                prefill_tokens,
                embeddings_methods=embeddings_methods,
            )
            if prompts
            else None
        )
        # Every method's llm names are checked against transformers, so an
        # embeddings export without --samples checks them on a built-in prompt
        # it does not save.
        checked = samples
        if embeddings_methods and checked is None:
            checked = golden_samples(
                wrapper,
                [_builtin_prompt(model)],
                1,
                embeddings_methods=True,
            )
        if package is not None:
            annotations = (
                _strict_annotations(
                    wrapper, model, package, checked, args.quantize == "8da4w"
                )
                if embeddings_methods
                else _annotations(
                    wrapper, model, package, samples, args.quantize == "8da4w"
                )
            )
            package.save(args.output, annotations=annotations)
            print(f"saved {args.output}")
        if samples is not None:
            write_samples(args.output, "golden", samples)
            print(f"wrote {len(prompts)} golden samples")


if __name__ == "__main__":
    main()
