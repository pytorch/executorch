# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export the toy decoder the CudaExecutor GPU test runs.

Writes artifacts with ``model.pte`` and ``aoti_cuda_blob.ptd`` -- a two-layer
decoder (one full-history layer, one sliding-window layer) exported as the
static ``forward_{N}`` methods and the dynamic ``forward_others`` CudaExecutor
drives. All use the cell layout except ``sequence`` and ``nvfp4`` (the
batched-sequence layout):

- ``dense/``: forward_{1,2,4,8}, and forward_others over [8, 32] tokens;
- ``sparse/``: forward_{1,4}, and forward_others over [4, 32] tokens selecting
  at least five rows, as a model whose kernels switch at a small width must,
  publishing that bound. Steps of 2..3 tokens pad across the gap to 4.
- ``sequence/``: forward_{1,4} and forward_others in the batched-sequence
  layout, for testing a runtime limit smaller than the exported context.
- ``device_sampling/``: dense's methods with their logits kept on the device,
  plus the ``sample`` and ``sample_argmax`` device samplers
  (extension/llm/batching/sampler.py).
- ``mg_widths/``: Muse Glimmer's method set: forward_{1,2,4,...,64}, and
  forward_others from 64 tokens selecting at least five rows, over longer
  prompts, so steps of every width up to 65 can be formed.
- ``nvfp4/``: forward_{1,4} and forward_others over [4, 32] tokens over four
  sequence columns (get_offgraph_kv_max_seqs), with NVFP4 K/V storage on the
  full-history layer (the sliding-window one stores BF16), which the program
  publishes (get_offgraph_kv_formats), at head dim 32, the least NVFP4 packs.
  Its eager continuation passes that layer's K/V through NVFP4, as the cache
  stores them.
- ``embeddings_host/``, ``embeddings_device/`` and
  ``embeddings_device_sampling/``: sparse's methods plus ``embed_text`` and a
  dynamic ``forward_from_embeddings`` over [5, 32] rows, taking host inputs,
  device inputs, and device inputs with device logits and samplers.
- ``embeddings_refused/``: ``embeddings_device``'s program rewritten into ones
  CudaExecutor::create() refuses (see ``REFUSED``), plus an unchanged rewrite
  it accepts; they use ``embeddings_device``'s data file.
- ``taps_host/`` and ``taps_device/``: ``forward_1``, ``forward_4``,
  ``forward_others`` and ``forward_from_embeddings``, taking host and device
  embeddings, every forward also returning each token's last hidden state as
  taps, the second output a drafter reads.
- ``taps_refused/``: ``taps_device``'s program rewritten into ones
  CudaExecutor::create() refuses (see ``TAPS_REFUSED``), plus an unchanged
  rewrite it accepts; they use ``taps_device``'s data file.

Each has ``expected.txt``: one ``prompt;continuation`` line per prompt, the
greedy continuation computed eagerly with the neutral reference cache.

The residual stream carries each token's embedding at a large scale and the
LM head maps it to a fixed successor, while attention adds a smaller term. The
greedy argmax therefore keeps a wide margin over bf16 noise, so the exported
program must reproduce the eager tokens exactly, yet attention still feeds
every logit.

    python -m executorch.backends.cuda.batching.test.export_toy_decoder --output-dir DIR
"""

import argparse
import json
import os

import torch
import torch.nn as nn

VOCAB = 32
DIM = 64
N_HEADS = 4
N_KV_HEADS = 2
HEAD_DIM = 16
WINDOWS = (0, 4)  # layer 0 keeps its whole history, layer 1 a window of 4
MAX_CONTEXT = 64
MAX_STEP = 32  # forward_others' widest step: longer batches slice
MAX_CELLS = 256
EMBED_SCALE = 4.0

PROMPTS = ([3], [5, 9, 1], [7, 2, 2, 8, 4, 6, 1], list(range(1, 21)))
NEW_TOKENS = 6


class ToyDecoder(nn.Module):
    def __init__(self, head_dim: int = HEAD_DIM) -> None:
        super().__init__()
        self.head_dim = head_dim
        # Applied to the K and V of the full-history layers before the cache,
        # for an eager reference of a cache quantizing them.
        self.kv_roundtrip = None
        generator = torch.Generator().manual_seed(0)
        self.embed = nn.Embedding(VOCAB, DIM)
        self.q = nn.ModuleList()
        self.k = nn.ModuleList()
        self.v = nn.ModuleList()
        self.o = nn.ModuleList()
        for _ in WINDOWS:
            self.q.append(nn.Linear(DIM, N_HEADS * head_dim, bias=False))
            self.k.append(nn.Linear(DIM, N_KV_HEADS * head_dim, bias=False))
            self.v.append(nn.Linear(DIM, N_KV_HEADS * head_dim, bias=False))
            self.o.append(nn.Linear(N_HEADS * head_dim, DIM, bias=False))
        self.head = nn.Linear(DIM, VOCAB, bias=False)
        with torch.no_grad():
            self.embed.weight.zero_()
            self.embed.weight[:, :VOCAB] = EMBED_SCALE * torch.eye(VOCAB)
            for linear in (*self.q, *self.k, *self.v):
                linear.weight.normal_(0.0, 0.3, generator=generator)
            for linear in self.o:
                linear.weight.normal_(0.0, 0.05, generator=generator)
            successor = torch.randperm(VOCAB, generator=generator)
            self.head.weight.zero_()
            self.head.weight[successor, torch.arange(VOCAB)] = 1.0

    def forward(self, tokens, input_pos, logits_to_keep):
        return self.from_embeddings(self.embed(tokens), input_pos, logits_to_keep)

    def from_embeddings(self, x, input_pos, logits_to_keep):
        return self.head(self.hidden(x, input_pos)[:, logits_to_keep, :])[0].float()

    def hidden(self, x, input_pos):
        length = x.shape[1]
        position = input_pos.reshape(-1, 1)
        for layer in range(len(WINDOWS)):
            d = self.head_dim
            q = self.q[layer](x).view(1, length, N_HEADS, d).transpose(1, 2)
            k = self.k[layer](x).view(1, length, N_KV_HEADS, d).transpose(1, 2)
            v = self.v[layer](x).view(1, length, N_KV_HEADS, d).transpose(1, 2)
            if self.kv_roundtrip is not None and WINDOWS[layer] == 0:
                k, v = self.kv_roundtrip(k), self.kv_roundtrip(v)
            y = torch.ops.kvcache.update_and_attend(
                q, k, v, position, layer, d**-0.5, q.dtype
            )
            x = x + self.o[layer](y.transpose(1, 2).reshape(1, length, -1))
        return x


class TappedForward(nn.Module):
    """A forward that also returns every token's last hidden state as taps."""

    def __init__(self, model: ToyDecoder, embedded: bool) -> None:
        super().__init__()
        self.model = model
        self.embedded = embedded

    def forward(self, x, input_pos, logits_to_keep):
        hidden = self.model.hidden(
            x if self.embedded else self.model.embed(x), input_pos
        )
        return self.model.head(hidden[:, logits_to_keep, :])[0].float(), hidden


class EmbedText(nn.Module):
    def __init__(self, model: ToyDecoder) -> None:
        super().__init__()
        self.model = model

    def forward(self, tokens):
        return self.model.embed(tokens)


class ForwardFromEmbeddings(nn.Module):
    def __init__(self, model: ToyDecoder) -> None:
        super().__init__()
        self.model = model

    def forward(self, x, input_pos, logits_to_keep):
        return self.model.from_embeddings(x, input_pos, logits_to_keep)


def _layer_kv_dtypes(kv_dtype: str) -> list[str]:
    """``kv_dtype`` on the full-history layers, BF16 on the windowed ones."""
    return [kv_dtype if w == 0 else "bf16" for w in WINDOWS]


def _manifest(max_step: int, max_cells: int, kv_dtype: str, max_seqs: int) -> str:
    """The cell layout over ``max_cells``, or with ``max_seqs`` the
    batched-sequence layout: that many columns of MAX_CONTEXT positions."""
    from executorch.backends.cuda.passes.lower_offgraph_kv import (
        batched_sequence_max_segments,
    )

    layout = {"layout": "cell", "maximum_capacity": max_cells, "max_cells": max_cells}
    if max_seqs:
        layout = {
            "layout": "batched-sequence",
            "maximum_capacity": MAX_CONTEXT,
            "max_seqs": max_seqs,
            "max_segments": batched_sequence_max_segments(max_seqs),
        }
    return json.dumps(
        {
            "version": 1,
            **layout,
            "max_write": max_step,
            "layers": [
                {
                    "layer_id": i,
                    "policy": "ring" if w else "flat",
                    "window": w,
                    "kv_dtype": layer_dtype,
                }
                for i, (w, layer_dtype) in enumerate(
                    zip(WINDOWS, _layer_kv_dtypes(kv_dtype))
                )
            ],
        }
    )


def _nvfp4_roundtrip(t: torch.Tensor) -> torch.Tensor:
    """BHSD K or V as NVFP4 storage holds it."""
    from executorch.backends.cuda.triton.kernels.nvfp4_kv import (
        nvfp4_kv_dequantize_reference,
        nvfp4_kv_quantize_reference,
    )

    return nvfp4_kv_dequantize_reference(*nvfp4_kv_quantize_reference(t)).to(t)


def _greedy(model: ToyDecoder, prompt, new_tokens: int = NEW_TOKENS) -> list:
    from executorch.extension.llm.cache.reference_cache import (
        CacheConfig,
        LayerPolicy,
        SequenceReferenceCache,
    )
    from executorch.extension.llm.cache.update_and_attend import REGISTRY

    cache = SequenceReferenceCache(
        CacheConfig(
            n_layers=len(WINDOWS),
            n_kv_heads=N_KV_HEADS,
            head_dim=model.head_dim,
            capacity=MAX_CONTEXT,
            layers=tuple(
                LayerPolicy.ring(w) if w else LayerPolicy.flat() for w in WINDOWS
            ),
        )
    )
    key = "toy-decoder-greedy"
    REGISTRY.install(key, cache)
    try:
        with REGISTRY.active(key), torch.no_grad():
            generated = []
            tokens = list(prompt)
            start = 0
            for _ in range(new_tokens):
                step = torch.tensor([tokens[start:]])
                logits = model(
                    step,
                    torch.arange(start, len(tokens)),
                    torch.tensor([step.shape[1] - 1]),
                )
                start = len(tokens)
                token = int(logits[0].argmax())
                generated.append(token)
                tokens.append(token)
            return generated
    finally:
        REGISTRY.uninstall(key)


ARTIFACTS = {
    "dense": {"static": (1, 2, 4, 8), "min_rows": 1},
    "sparse": {"static": (1, 4), "min_rows": 5},
    "sequence": {"static": (1, 4), "min_rows": 1, "max_seqs": 4},
    "device_sampling": {"static": (1, 2, 4, 8), "min_rows": 1, "device_sampling": True},
    # Each prompt plus its continuation fits MAX_CONTEXT; together they hold
    # far more than the widest static step.
    "mg_widths": {
        "static": (1, 2, 4, 8, 16, 32, 64),
        "min_rows": 5,
        "max_step": 96,
        "max_cells": 1024,
        "new_tokens": 12,
        "prompts": tuple(
            [(7 * i + 3 * j) % VOCAB for j in range(n)]
            for i, n in enumerate((1, 3, 7, 12, 20, 28, 40, 50))
        ),
    },
    "nvfp4": {
        "static": (1, 4),
        "min_rows": 1,
        "kv_dtype": "nvfp4",
        "head_dim": 32,
        "max_seqs": 4,
    },
    "embeddings_host": {"static": (1, 2, 4, 8), "min_rows": 5, "embeddings": "host"},
    "embeddings_device": {
        "static": (1, 2, 4, 8),
        "min_rows": 5,
        "embeddings": "device",
    },
    "embeddings_device_sampling": {
        "static": (1, 2, 4, 8),
        "min_rows": 5,
        "embeddings": "device",
        "device_sampling": True,
    },
    "taps_host": {"static": (1, 4), "min_rows": 5, "embeddings": "host", "taps": True},
    "taps_device": {
        "static": (1, 4),
        "min_rows": 5,
        "embeddings": "device",
        "taps": True,
    },
}


def export(
    output_dir: str,
    static_widths,
    min_rows: int,
    device_sampling: bool = False,
    max_step: int = MAX_STEP,
    max_cells: int = MAX_CELLS,
    prompts=PROMPTS,
    new_tokens: int = NEW_TOKENS,
    kv_dtype: str = "bf16",
    head_dim: int = HEAD_DIM,
    max_seqs: int = 0,
    embeddings: str | None = None,
    taps: bool = False,
) -> None:
    import torch._inductor.config as inductor_config
    from executorch.backends.cuda.cuda_backend import CudaBackend
    from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
    from executorch.backends.cuda.passes.lower_offgraph_kv import (
        OFFGRAPH_KV_COMPILE_SPEC,
        OFFGRAPH_KV_STEP_WIDTH_COMPILE_SPEC,
    )
    from executorch.exir import (
        EdgeCompileConfig,
        ExecutorchBackendConfig,
        to_edge_transform_and_lower,
    )
    from executorch.exir.backend.compile_spec_schema import CompileSpec
    from executorch.exir.passes import MemoryPlanningPass
    from executorch.exir.passes.propagate_device_config import PropagateDeviceConfig
    from executorch.extension.llm.batching.sampler import (
        BatchArgmax,
        BatchSampler,
        NUM_PARAMS,
    )
    from executorch.extension.llm.export.model_metadata import (
        write_cache_geometry,
        write_logits_to_keep_mode,
        write_max_context_len,
        write_max_seq_len,
        write_offgraph_kv_formats,
        write_vocab_size,
    )
    from torch.export import Dim

    inductor_config.aot_inductor.precompile_headers = False
    torch.manual_seed(0)
    model = ToyDecoder(head_dim).eval()
    if kv_dtype == "nvfp4":
        model.kv_roundtrip = _nvfp4_roundtrip
    expected = [_greedy(model, prompt, new_tokens) for prompt in prompts]
    model.kv_roundtrip = None

    model = model.to(dtype=torch.bfloat16)
    long = {"dtype": torch.long}

    def inputs(width: int):
        return (
            torch.zeros(1, width, **long),
            torch.arange(width, **long),
            torch.zeros(width, **long),
        )

    widest_static = max(static_widths)
    width = Dim("width", min=widest_static, max=max_step)
    rows = Dim("rows", min=min_rows, max=max_step)
    programs = {}
    token_forward = TappedForward(model, embedded=False) if taps else model
    with torch.no_grad():
        for n in static_widths:
            programs[f"forward_{n}"] = torch.export.export(
                token_forward, inputs(n), strict=True
            )
        programs["forward_others"] = torch.export.export(
            token_forward,
            inputs(max_step),
            dynamic_shapes=({1: width}, {0: width}, {0: rows}),
            strict=True,
        )
        if embeddings:
            embedded = Dim("embedded", min=min_rows, max=max_step)
            programs["forward_from_embeddings"] = torch.export.export(
                (
                    TappedForward(model, embedded=True)
                    if taps
                    else ForwardFromEmbeddings(model)
                ),
                (
                    torch.zeros(1, max_step, DIM, dtype=torch.bfloat16),
                    torch.arange(max_step, **long),
                    torch.zeros(max_step, **long),
                ),
                dynamic_shapes=({1: embedded}, {0: embedded}, {0: rows}),
                strict=True,
            )
    forward_methods = list(programs)
    if embeddings:
        with torch.no_grad():
            programs["embed_text"] = torch.export.export(
                EmbedText(model),
                (torch.zeros(1, max_step, **long),),
                dynamic_shapes=({1: Dim("embed_width", min=1, max=max_step)},),
                strict=True,
            )
    if device_sampling:
        sample_rows = Dim("sample_rows", min=1, max=8)
        logits = torch.zeros(8, VOCAB)
        programs["sample"] = torch.export.export(
            BatchSampler(),
            (logits, torch.zeros(8, NUM_PARAMS), torch.zeros(8, 2, **long)),
            dynamic_shapes=({0: sample_rows}, {0: sample_rows}, {0: sample_rows}),
            strict=True,
        )
        programs["sample_argmax"] = torch.export.export(
            BatchArgmax(), (logits,), dynamic_shapes=({0: sample_rows},), strict=True
        )

    def partitioner(name: str) -> CudaPartitioner:
        if name not in forward_methods:
            return CudaPartitioner(
                [CudaBackend.generate_method_name_compile_spec(name)]
            )
        return CudaPartitioner(
            [
                CudaBackend.generate_method_name_compile_spec(name),
                CompileSpec("low_memory_mode", b"ON"),
                CompileSpec(
                    OFFGRAPH_KV_COMPILE_SPEC,
                    _manifest(max_step, max_cells, kv_dtype, max_seqs).encode(),
                ),
                CompileSpec(OFFGRAPH_KV_STEP_WIDTH_COMPILE_SPEC, b"1:0"),
            ]
        )

    constant_methods = {
        **write_max_context_len(MAX_CONTEXT),
        **write_max_seq_len(max_step),
        **write_vocab_size(VOCAB),
        **write_logits_to_keep_mode("selected"),
        **write_cache_geometry(
            [N_KV_HEADS] * len(WINDOWS), [head_dim] * len(WINDOWS), list(WINDOWS)
        ),
        **write_offgraph_kv_formats(_layer_kv_dtypes(kv_dtype)),
    }
    if max_seqs:
        constant_methods["get_offgraph_kv_max_seqs"] = max_seqs
    else:
        constant_methods["get_offgraph_kv_max_cells"] = max_cells
    if min_rows > 1:
        constant_methods["get_min_prefill_chunk"] = min_rows
    # With device sampling the forwards' logits stay on the device, planned in
    # device memory, and the samplers take them there.
    device_embeddings = embeddings == "device"
    device = {
        name: PropagateDeviceConfig(
            skip_d2h_for_method_outputs=(device_sampling and name in forward_methods)
            or (device_embeddings and name == "embed_text"),
            skip_h2d_for_method_inputs=(
                device_sampling and name in ("sample", "sample_argmax")
            )
            or (device_embeddings and name == "forward_from_embeddings"),
        )
        for name in programs
    }
    program = to_edge_transform_and_lower(
        programs,
        partitioner={name: [partitioner(name)] for name in programs},
        compile_config=EdgeCompileConfig(
            _check_ir_validity=False, _skip_dim_order=True
        ),
        constant_methods=constant_methods,
    ).to_executorch(
        config=ExecutorchBackendConfig(
            extract_delegate_segments=True,
            memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False),
            propagate_device_config=device,
        )
    )

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "model.pte"), "wb") as f:
        program.write_to_file(f)
    program.write_tensor_data_to_file(output_dir)
    with open(os.path.join(output_dir, "expected.txt"), "w") as f:
        for prompt, continuation in zip(prompts, expected):
            f.write(
                " ".join(map(str, prompt))
                + ";"
                + " ".join(map(str, continuation))
                + "\n"
            )
    print(f"Wrote {output_dir}/model.pte, aoti_cuda_blob.ptd, expected.txt")


# Rewrites of embeddings_device's program, each breaking one of the placements
# CudaExecutor::create() checks for a device-input forward_from_embeddings.
REFUSED = (
    "host_and_device_inputs",
    "planned_input",
    "inputs_on_two_devices",
    "no_embed_text",
    "embed_text_float_rows",
    "embed_text_host_rows",
    "embed_text_device_tokens",
    "embed_text_narrow_tokens",
    "embed_text_wrong_hidden",
    "embed_text_rows_on_another_device",
)
# Rewrites of taps_device's program whose forwards disagree on their outputs,
# or all return taps execute_raw cannot read.
TAPS_REFUSED = (
    "embeddings_untapped",
    "embeddings_narrow_taps",
    "embeddings_float_taps",
    "embeddings_taps_elsewhere",
    "embeddings_logits_elsewhere",
    "embeddings_half_logits",
    "forward_narrow_taps",
    "long_taps",
    "rank2_taps",
)


def _tensor(plan, index: int, output: bool = False):
    return plan.values[(plan.outputs if output else plan.inputs)[index]].val


def _break_device_inputs(name: str, plans) -> None:
    from executorch.exir.schema import (
        AllocationDetails,
        DeviceType,
        ExtraTensorInfo,
        ScalarType,
    )

    forward = plans["forward_from_embeddings"]
    embed = plans["embed_text"]
    if name == "host_and_device_inputs":
        _tensor(forward, 1).extra_tensor_info.device_type = DeviceType.CPU
    elif name == "planned_input":
        _tensor(forward, 2).allocation_info = AllocationDetails(
            memory_id=1, memory_offset_low=0, memory_offset_high=0
        )
    elif name == "inputs_on_two_devices":
        _tensor(forward, 1).extra_tensor_info.device_index = 1
    elif name == "no_embed_text":
        embed.name = "embed_text_renamed"
    elif name == "embed_text_float_rows":
        _tensor(embed, 0, output=True).scalar_type = ScalarType.FLOAT
    elif name == "embed_text_host_rows":
        _tensor(embed, 0, output=True).extra_tensor_info.device_type = DeviceType.CPU
    elif name == "embed_text_device_tokens":
        _tensor(embed, 0).extra_tensor_info = ExtraTensorInfo(
            device_type=DeviceType.CUDA
        )
    elif name == "embed_text_narrow_tokens":
        _tensor(embed, 0).sizes[1] = _tensor(forward, 0).sizes[1] - 1
    elif name == "embed_text_wrong_hidden":
        _tensor(embed, 0, output=True).sizes[2] //= 2
    elif name == "embed_text_rows_on_another_device":
        _tensor(embed, 0, output=True).extra_tensor_info.device_index = 1


def _move_elsewhere(value) -> None:
    from executorch.exir.schema import DeviceType, ExtraTensorInfo

    info = value.extra_tensor_info or ExtraTensorInfo()
    info.device_type = (
        DeviceType.CPU if info.device_type == DeviceType.CUDA else DeviceType.CUDA
    )
    value.extra_tensor_info = info


def _break_taps(name: str, plans) -> None:
    from executorch.exir.schema import ScalarType

    forward = plans["forward_from_embeddings"]
    if name == "embeddings_untapped":
        forward.outputs.pop()
    elif name == "embeddings_narrow_taps":
        _tensor(forward, 1, output=True).sizes[-1] //= 2
    elif name == "embeddings_float_taps":
        _tensor(forward, 1, output=True).scalar_type = ScalarType.FLOAT
    elif name == "embeddings_taps_elsewhere":
        _move_elsewhere(_tensor(forward, 1, output=True))
    elif name == "embeddings_logits_elsewhere":
        _move_elsewhere(_tensor(forward, 0, output=True))
    elif name == "embeddings_half_logits":
        _tensor(forward, 0, output=True).scalar_type = ScalarType.HALF
    elif name == "forward_narrow_taps":
        _tensor(plans["forward_4"], 1, output=True).sizes[-1] //= 2
    elif name in ("long_taps", "rank2_taps"):
        for plan_name, plan in plans.items():
            if not plan_name.startswith("forward"):
                continue
            taps = _tensor(plan, 1, output=True)
            if name == "long_taps":
                taps.scalar_type = ScalarType.LONG
            else:
                taps.sizes = taps.sizes[1:]
                taps.dim_order = [0, 1]


def write_refused(output_dir: str) -> None:
    from executorch.exir._serialize._program import (
        deserialize_pte_binary,
        serialize_pte_binary,
    )

    for source_name, refused_name, names, rewrite in (
        ("embeddings_device", "embeddings_refused", REFUSED, _break_device_inputs),
        ("taps_device", "taps_refused", TAPS_REFUSED, _break_taps),
    ):
        with open(os.path.join(output_dir, source_name, "model.pte"), "rb") as f:
            source = f.read()
        os.makedirs(os.path.join(output_dir, refused_name), exist_ok=True)
        for name in ("unchanged",) + names:
            pte = deserialize_pte_binary(source)
            rewrite(name, {plan.name: plan for plan in pte.program.execution_plan})
            with open(os.path.join(output_dir, refused_name, f"{name}.pte"), "wb") as f:
                f.write(
                    bytes(serialize_pte_binary(pte, extract_delegate_segments=True))
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    output_dir = parser.parse_args().output_dir
    for name, artifact in ARTIFACTS.items():
        export(
            os.path.join(output_dir, name),
            artifact["static"],
            artifact["min_rows"],
            artifact.get("device_sampling", False),
            artifact.get("max_step", MAX_STEP),
            artifact.get("max_cells", MAX_CELLS),
            artifact.get("prompts", PROMPTS),
            artifact.get("new_tokens", NEW_TOKENS),
            artifact.get("kv_dtype", "bf16"),
            artifact.get("head_dim", HEAD_DIM),
            artifact.get("max_seqs", 0),
            embeddings=artifact.get("embeddings"),
            taps=artifact.get("taps", False),
        )
    write_refused(output_dir)


if __name__ == "__main__":
    main()
