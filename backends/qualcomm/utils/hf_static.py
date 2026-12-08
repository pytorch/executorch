# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Lower the ``hf_static`` contract to QNN: float caches (version 1), or the
NPU cache layout of version 2 (quantized caches stored as HTP's unsigned
16-bit type, keys [1, H, D, L]) for quantized programs."""

import argparse
import functools
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, TYPE_CHECKING

import torch
from executorch.backends.qualcomm.partition.qnn_partitioner import QnnPartitioner
from executorch.backends.qualcomm.utils.constants import (
    QCOM_QUANT_ATTRS,
    QCOM_QUANTIZED_IO,
)
from executorch.exir import (
    EdgeCompileConfig,
    ExecutorchBackendConfig,
    to_edge_transform_and_lower,
)
from executorch.exir.passes import MemoryPlanningPass
from executorch.extension.llm.export.hf_static import (
    CPU_META,
    DECODE_METHOD,
    flat_call,
    HfStaticLayout,
    inplace_input_writes,
    IO_CONTRACT,
    IO_CONTRACT_VERSION,
    PREFILL_METHOD,
    sliding_windows,
    specialize,
    tag_cache_mutations,
    to_hf_static,
)
from executorch.extension.llm.export.model_metadata import (
    write_max_context_len,
    write_max_seq_len,
)
from executorch.extension.llm.io_contracts.hf_static import HfStaticDriver
from torch.export import ExportedProgram

if TYPE_CHECKING:
    from executorch.backends.qualcomm.quantizer.llm_quant_recipe import LLMQuantRecipe

try:
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
except ImportError:
    convert_pt2e = prepare_pt2e = None

try:
    from transformers import GenerationConfig
    from transformers.exporters import DynamoConfig, DynamoExporter
except ImportError:
    DynamoExporter = None


DEFAULT_CALIBRATION_PROMPTS = (
    "Once upon a time",
    "The capital of France is",
    "In a shocking finding, scientists discovered",
    "The history of the Roman Empire began when",
    "To make a good cup of coffee, you need",
    "The stock market fell sharply on Monday after",
    "Photosynthesis is the process by which plants",
    "def fibonacci(n):",
)
_SEQ_MSE_STEPS = 32
_R3_WEIGHT = "_qnn_r3"
_PER_TENSOR_QDQ = (
    torch.ops.quantized_decomposed.quantize_per_tensor.default,
    torch.ops.quantized_decomposed.dequantize_per_tensor.default,
)


def seq_mse(
    module: torch.fx.GraphModule,
    num_candidates: int,
    run: Callable[[], None],
    steps: Optional[Dict[str, float]] = None,
) -> None:
    """SeqMSE over every forward ``run`` makes: QNN's SeqMSE searches on each
    forward it sees and keeps the last result, so with one token per step the
    inputs are gathered first and searched once.

    ``steps`` maps each weight to its chosen scale step: filled when empty,
    applied without searching otherwise, so graphs sharing weights (a prompt
    and a decode step) quantize them identically."""
    from executorch.backends.qualcomm._passes.seq_mse import (
        InsertSeqMse,
        RemoveSeqMse,
        SeqMseModule,
    )

    # The rewritten program holds its weights as constants, not parameters.
    module.get_parameter = lambda target: functools.reduce(
        getattr, target.split("."), module
    )
    try:
        InsertSeqMse(num_candidates)(module)
    finally:
        del module.get_parameter
    # Each search, keyed by its weight (conv -> weight observer -> weight).
    searches = {
        node.args[1].args[1].args[0].target: getattr(module, node.target)
        for node in module.graph.nodes
        if node.op == "call_module"
        and isinstance(getattr(module, node.target), SeqMseModule)
    }
    # The Hadamard matrix's entries are all +-1/sqrt(d): any smaller scale
    # would clip it.
    searches.pop(_R3_WEIGHT, None)
    if steps:
        for weight, m in searches.items():
            m.best_candidate_step = steps.get(weight, 1.0)
    else:
        seen = {weight: ([], []) for weight in searches}
        for weight, m in searches.items():
            m.forward = lambda x, y, io=seen[weight]: (
                len(io[0]) < _SEQ_MSE_STEPS
                and (io[0].append(x.detach()), io[1].append(y.detach()))
            )
        run()
        for weight, m in searches.items():
            inputs, outputs = seen[weight]
            if inputs:
                m.best_candidate_step = m._find_best_candidate(
                    torch.cat(inputs), torch.cat(outputs)
                )
            if steps is not None:
                steps[weight] = m.best_candidate_step
    RemoveSeqMse()(module)


def _encoding_key(
    node: torch.fx.Node, output_index: Dict[torch.fx.Node, int], inputs: Set[str]
):
    """Where a quantize/dequantize node's encoding comes from, comparable across
    graphs of one model: a graph input by name, a graph output by position,
    anything else by the op and module that produce the value. Constants
    (numbered per graph) are left alone."""
    producer = node.args[0]
    while producer.op == "call_function" and producer.target in _PER_TENSOR_QDQ:
        producer = producer.args[0]
    if producer.op == "placeholder" and producer.name in inputs:
        return ("input", producer.name)
    if producer.op == "placeholder":
        # A constant's encoding follows from its value, the same in every graph.
        return ("constant", producer.name)
    users = [node]
    while users:
        user = users.pop()
        if user in output_index:
            return ("output", output_index[user])
        users.extend(
            u
            for u in user.users
            if u.op == "call_function" and u.target in _PER_TENSOR_QDQ
        )
    stack = producer.meta.get("nn_module_stack") or {}
    path = list(stack.values())[-1][0] if stack else ""
    return (str(producer.target), path)


def share_encodings(
    source: ExportedProgram, target: ExportedProgram, io_only: bool = False
) -> int:
    """Copy the per-tensor activation encodings of ``source`` onto ``target``,
    two quantized graphs of the same model that differ in step length (a decode
    step and a prompt step). Values are matched by where their encoding comes
    from (graph input name, graph output position, or producing op and module,
    in order of appearance); the graph inputs and outputs, which the runtime
    exchanges between the two graphs, must all match. Returns the number of
    encodings copied. With ``io_only``, only the graph inputs' and outputs'
    (graphs whose insides differ, e.g. in their attention form)."""

    def keyed(program):
        out = next(n for n in program.graph.nodes if n.op == "output")
        output_index = {
            arg: i
            for i, arg in enumerate(out.args[0])
            if isinstance(arg, torch.fx.Node)
        }
        inputs = set(program.graph_signature.user_inputs)
        groups: Dict[Any, List[torch.fx.Node]] = {}
        for n in program.graph.nodes:
            if n.op == "call_function" and n.target in _PER_TENSOR_QDQ:
                groups.setdefault(
                    (_encoding_key(n, output_index, inputs), n.target), []
                ).append(n)
        return groups

    src, dst = keyed(source), keyed(target)
    copied = 0
    for key, nodes in dst.items():
        if io_only and key[0][0] not in ("input", "output"):
            continue
        peers = src.get(key)
        if peers is not None and len({tuple(p.args[1:]) for p in peers}) == 1:
            # One encoding however many nodes carry it (e.g. a dequantize per
            # user of a graph input).
            peers = peers[:1] * len(nodes)
        if peers is None or len(peers) != len(nodes):
            if key[0][0] in ("input", "output"):
                raise RuntimeError(
                    f"Cannot share the encoding of graph I/O {key[0]}: no matching node."
                )
            continue
        for a, b in zip(peers, nodes):
            b.args = (b.args[0], *a.args[1:])
            copied += 1
    target.graph_module.recompile()
    return copied


def _cpu_nodes(program, keep_qdq=False):
    """Read explicit rewrite tags, including producers used only by CPU nodes.
    With ``keep_qdq``, quantize/dequantize nodes stay on HTP: quantized cache
    rows leave the delegate in the cache's encoding."""
    if isinstance(program, ExportedProgram):
        tag_cache_mutations(program)
    cpu = {n for n in program.graph.nodes if n.meta.get("custom", {}).get(CPU_META)}
    for node in reversed(list(program.graph.nodes)):
        if keep_qdq and getattr(node.target, "_op", node.target) in _PER_TENSOR_QDQ:
            continue
        if keep_qdq and QCOM_QUANTIZED_IO in node.meta and node not in cpu:
            continue
        if (
            keep_qdq
            and QCOM_QUANT_ATTRS in node.meta
            and "_to_copy" in str(node.target)
        ):
            continue
        if node.users and all(user in cpu for user in node.users):
            cpu.add(node)
    return [n.name for n in program.graph.nodes if n in cpu]


class HfStaticPartitioner(QnnPartitioner):
    """Keep tagged cache writes, masks and counter arithmetic outside QNN."""

    def transform_passes(self, exported_program: ExportedProgram):
        from executorch.backends.qualcomm.utils.hf_static_quant_io import (
            _write_requantizations,
        )

        self.skip_node_id_set |= set(_cpu_nodes(exported_program, self.keep_qdq))
        return super().transform_passes(exported_program) + [_write_requantizations]

    keep_qdq = False

    def partition(self, edge_program: ExportedProgram):
        self.skip_node_id_set |= set(_cpu_nodes(edge_program, self.keep_qdq))
        return super().partition(edge_program)


class QuantizedCacheHfStaticPartitioner(HfStaticPartitioner):
    """Keeps the quantize/dequantize of quantized cache rows on HTP."""

    keep_qdq = True


def _quantize(
    programs,
    lengths,
    layout,
    quantizer,
    tokenizer,
    prompts,
    seq_mse_candidates=0,
    new_tokens=None,
):
    """Quantize model compute with float caches and shared weight encodings."""
    if prepare_pt2e is None:
        raise ImportError("hf_static quantization requires torchao PT2E.")
    prepared = {m: prepare_pt2e(p.module(), quantizer) for m, p in programs.items()}
    steps = {m: flat_call(programs[m], prepared[m]) for m in programs}
    decode = HfStaticDriver({1: steps[DECODE_METHOD]}, layout)
    for prompt in prompts:
        ids = tokenizer(prompt)["input_ids"]
        if len(ids) >= layout.max_seq_len:
            raise ValueError(
                f"Calibration prompt of {len(ids)} tokens doesn't fit the cache."
            )
        budget = layout.max_seq_len - len(ids) - 1
        sequence = decode.generate(ids, min(budget, new_tokens or budget))
        if PREFILL_METHOD in prepared:
            chunk = lengths[PREFILL_METHOD]
            prefill = HfStaticDriver(
                {chunk: steps[PREFILL_METHOD], 1: steps[DECODE_METHOD]}, layout
            )
            prefill.run(sequence)
    if seq_mse_candidates:
        first = tokenizer(prompts[0])["input_ids"]
        scales = {}

        def run_decode():
            budget = layout.max_seq_len - len(first) - 1
            decode.generate(first, min(budget, new_tokens or budget))

        seq_mse(prepared[DECODE_METHOD], seq_mse_candidates, run_decode, scales)
        if PREFILL_METHOD in prepared:
            seq_mse(prepared[PREFILL_METHOD], seq_mse_candidates, lambda: None, scales)
    quantized = {}
    for method, program in programs.items():
        args, kwargs = program.example_inputs
        with torch.fx.traceback.preserve_node_meta():
            quantized[method] = torch.export.export(
                convert_pt2e(prepared[method], fold_quantize=True),
                args,
                kwargs,
                strict=False,
            )
        quantized[method].graph_module.meta.update(program.graph_module.meta)
    for method in quantized:
        if method != DECODE_METHOD:
            share_encodings(quantized[DECODE_METHOD], quantized[method], io_only=True)
    return quantized


def _attention_form(attention: str, query_len: int, quantized: bool) -> str:
    """Auto uses split for decode, per-head (sha) for quantized prefill and
    concat (split per head by mha2sha) for float prefill."""
    if attention != "auto":
        return attention
    if query_len == 1:
        return "split"
    return "sha" if quantized else "concat"


def _lower(
    hf_graph,
    lengths,
    max_seq_len,
    attention,
    masked_softmax,
    quantizer,
    tokenizer,
    calibration_prompts,
    soc_model,
    partitioner_options,
    metadata,
    seq_mse_candidates=0,
    *,
    config,
    cache_io="float",
    key_layout="hf",
    sliding="window",
    calibration_new_tokens=None,
):
    forms = {
        m: _attention_form(attention, q, quantizer is not None)
        for m, q in lengths.items()
    }
    programs = {
        m: to_hf_static(
            specialize(hf_graph, q, max_seq_len, config=config, sliding=sliding),
            masked_softmax,
            forms[m],
            key_layout,
            # HTP gathers a quantized embedding table ~300x faster by int32
            # than by int64 ids cast inside the graph (SmolLM2: 344 against
            # 272 decode tok/s).
            int32_token_ids=quantizer is not None,
        )
        for m, q in lengths.items()
    }
    layout = HfStaticLayout.of(programs[DECODE_METHOD])
    if layout.dtype not in (torch.float16, torch.float32):
        raise ValueError("hf_static caches require float16 or float32.")
    if quantizer is not None:
        programs = _quantize(
            programs,
            lengths,
            layout,
            quantizer,
            tokenizer,
            calibration_prompts,
            seq_mse_candidates,
            calibration_new_tokens,
        )
    options = dict(partitioner_options)
    cache_metadata = {"get_cache_dtype": str(layout.dtype).removeprefix("torch.")}
    encodings = None
    if cache_io == "quantized":
        from executorch.backends.qualcomm.utils import hf_static_quant_io as qio

        if quantizer is None:
            raise ValueError("Quantized cache I/O requires a quantizer.")
        encodings = qio._unsigned_storage(programs, qio._cache_quant_io(programs))
        dtypes = {
            name: qio.QUANT_RANGES[(qmin, qmax)]
            for name, (_, _, qmin, qmax) in encodings.items()
        }
        options.setdefault(
            "passes_job",
            qio._quant_io_passes(qio._quant_io_dtype_fn(dtypes, logits=True)),
        )
        caches = [n for n in layout.input_names if n in encodings]
        cache_metadata = {
            "get_cache_dtype": str(dtypes[caches[0]]).removeprefix("torch."),
            "get_cache_scales": [float(encodings[n][0]) for n in caches],
            "get_cache_zero_points": [int(encodings[n][1]) for n in caches],
            "get_cache_quant_mins": [int(encodings[n][2]) for n in caches],
            "get_cache_quant_maxs": [int(encodings[n][3]) for n in caches],
        }
        # The logits leave HTP in their 16-bit encoding; the runner dequantizes
        # the one row it samples.
        scale, zero, qmin, qmax = qio.logits_encoding(programs[DECODE_METHOD])
        if (qmin, qmax) != (0, 65535):
            raise ValueError("Quantized logits require an unsigned 16-bit encoding.")
        cache_metadata.update(
            get_logits_scale=float(scale), get_logits_zero_point=int(zero)
        )
    options.setdefault("use_fp16", quantizer is None)
    options.setdefault("shared_buffer", True)
    options.setdefault("convert_linear_to_conv2d", True)
    options.setdefault("use_weight_sharing", len(programs) > 1)
    if "concat" in forms.values():
        options.setdefault("use_mha2sha", True)
    partitioner_cls = (
        QuantizedCacheHfStaticPartitioner
        if cache_io == "quantized"
        else HfStaticPartitioner
    )
    partitioners = {
        m: [partitioner_cls.from_options(soc_model=soc_model, **options)]
        for m in programs
    }
    constant_methods = {
        **metadata,
        "get_io_contract": IO_CONTRACT,
        "get_io_contract_version": 1,
        **write_max_context_len(max_seq_len),
        **write_max_seq_len(max(lengths.values())),
        "get_n_layers": layout.n_layers,
        "use_kv_cache": True,
        **cache_metadata,
    }
    if (key_layout, cache_io) != ("hf", "float"):
        constant_methods.update(
            get_io_contract_version=IO_CONTRACT_VERSION, get_key_layout=key_layout
        )
    edge = to_edge_transform_and_lower(
        programs,
        partitioner=partitioners,
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
        constant_methods={k: v for k, v in constant_methods.items() if v is not None},
    )
    if encodings is not None:
        qio._check_cache_writes(edge, encodings)
    return edge, programs, layout


@torch.no_grad()
def export_hf_static(  # noqa: C901
    model: torch.nn.Module,
    tokenizer: Any,
    soc_model: str,
    *,
    max_seq_len: int = 128,
    prefill_len: Optional[int] = 32,
    quantizer: Any = None,
    quantize: bool = False,
    recipe: Optional["LLMQuantRecipe"] = None,
    calibration_prompts: Optional[Sequence[str]] = None,
    masked_softmax: Optional[bool] = None,
    attention: Optional[str] = None,
    seq_mse_candidates: int = 0,
    cache_io: str = "auto",
    key_layout: str = "auto",
    sliding: str = "auto",
    calibration_new_tokens: Optional[int] = None,
    **partitioner_options: Any,
):
    """Export QNN compute with caller-owned caches and fixed prefill/decode.

    Pass a ``recipe`` to quantize with caller-selected settings, or set
    ``quantize=True`` for the default 16a8w recipe. Alternatively pass a
    configured ``quantizer``; it cannot be combined with either option. Set
    ``masked_softmax`` and ``seq_mse_candidates`` explicitly when needed; the
    quantization recipe only describes which graph operations to quantize.

    ``cache_io``: ``float`` caches (contract version 1, the default without a
    quantizer) or ``quantized`` caches (version 2, the default with one), each
    stored as unsigned 16-bit with the encoding attention reads, so HTP reads it
    without converting it. ``key_layout``: ``hf`` [1, H, L, D] or ``transposed``
    [1, H, D, L] keys (the default with quantized caches). ``sliding``:
    window-sized caches for sliding layers (``window``, HF's key layout only)
    or context-length caches with the window masked (``full``, the default:
    no per-step shift; Gemma3-1B fp16 decodes 27.4 instead of 22.5 tok/s). ``calibration_new_tokens`` caps the tokens generated
    from each calibration prompt (by default up to the context).

    ``auto`` attention uses split for decode, per-head attention for quantized
    prefill and concat for float prefill. With window-sized caches prefill must fit every window. The
    registered runner pads prompt chunks and falls back to decode for a
    near-context tail.
    """
    calibration_prompts = calibration_prompts or DEFAULT_CALIBRATION_PROMPTS
    if (
        not isinstance(max_seq_len, int)
        or isinstance(max_seq_len, bool)
        or max_seq_len <= 0
    ):
        raise ValueError("max_seq_len must be a positive integer.")
    if prefill_len is not None and (
        not isinstance(prefill_len, int)
        or isinstance(prefill_len, bool)
        or not 1 < prefill_len <= max_seq_len
    ):
        raise ValueError(
            "prefill_len must be None or an integer between 2 and max_seq_len."
        )
    if recipe is not None or quantize:
        if quantizer is not None:
            raise ValueError("Pass a quantizer or a recipe, not both.")
        from executorch.backends.qualcomm.export_utils import (
            get_backend_type,
            make_quantizer,
        )
        from executorch.backends.qualcomm.quantizer.llm_quant_recipe import (
            DefaultQuantRecipe,
        )

        if recipe is None:
            recipe = DefaultQuantRecipe()
        quantizer = make_quantizer(backend=get_backend_type("htp"), soc_model=soc_model)
        quantizer.set_recipe(recipe.recipe)
        quantizer.set_convert_linear_to_conv2d(True)
    if calibration_new_tokens is not None and (
        not isinstance(calibration_new_tokens, int)
        or isinstance(calibration_new_tokens, bool)
        or calibration_new_tokens <= 0
    ):
        raise ValueError("calibration_new_tokens must be a positive integer.")
    if cache_io == "auto":
        cache_io = "float" if quantizer is None else "quantized"
    if cache_io not in ("float", "quantized") or (
        cache_io == "quantized" and quantizer is None
    ):
        raise ValueError("cache_io must be float, or quantized with a quantizer.")
    if key_layout == "auto":
        key_layout = "hf" if cache_io == "float" else "transposed"
    if sliding == "auto":
        sliding = "full"
    windows = sliding_windows(model.config)
    minimum = min([max_seq_len, *[w for w in windows if w is not None]])
    if sliding == "window" and prefill_len is not None and prefill_len > minimum:
        raise ValueError(
            f"prefill_len ({prefill_len}) exceeds the smallest sliding cache length ({minimum})."
        )
    attention = attention or "auto"
    if attention not in ("split", "concat", "sha", "auto"):
        raise ValueError(f"Unknown attention form {attention!r}.")
    masked_softmax = quantizer is not None if masked_softmax is None else masked_softmax
    if DynamoExporter is None:
        raise ImportError("hf_static export requires transformers.exporters.")
    if minimum < 3:
        raise ValueError(
            "HF static capture requires context and cache windows of at least 3 tokens."
        )
    sample = tokenizer(calibration_prompts[0], return_tensors="pt")["input_ids"][
        :, : min(8, minimum - 2)
    ]
    artifacts = DynamoExporter().export_for_generation(
        model.eval(),
        {"input_ids": sample, "attention_mask": torch.ones_like(sample)},
        DynamoConfig(dynamic=True),
        generation_config=GenerationConfig(
            do_sample=False, cache_implementation="static", max_cache_len=max_seq_len
        ),
        multi_token_decode=True,
    )
    lengths = {DECODE_METHOD: 1}
    if prefill_len is not None:
        lengths[PREFILL_METHOD] = prefill_len
    config = model.generation_config
    eos = config.eos_token_id
    metadata = {
        "get_vocab_size": model.config.vocab_size,
        "get_bos_id": config.bos_token_id,
        "get_eos_ids": eos if isinstance(eos, list) or eos is None else [eos],
    }
    edge, _, layout = _lower(
        artifacts.components["decode"].program,
        lengths,
        max_seq_len,
        attention,
        masked_softmax,
        quantizer,
        tokenizer,
        calibration_prompts,
        soc_model,
        partitioner_options,
        metadata,
        seq_mse_candidates,
        config=model.config,
        cache_io=cache_io,
        key_layout=key_layout,
        sliding=sliding,
        calibration_new_tokens=calibration_new_tokens,
    )
    for method in edge.methods:
        written = inplace_input_writes(edge.exported_program(method))
        if written != 3 * layout.n_layers:
            raise RuntimeError(
                f"{method}: {written} of {3 * layout.n_layers} cache inputs are "
                "written in place; the rest would be full-cache CPU copies."
            )
    from executorch.backends.qualcomm._passes.build_quant_io import BuildQuantIo

    return edge.to_executorch(
        ExecutorchBackendConfig(
            passes=[BuildQuantIo()] if cache_io == "quantized" else [],
            memory_planning_pass=MemoryPlanningPass(
                alloc_graph_input=False, alloc_graph_output=False
            ),
        )
    )


def main() -> None:
    from executorch.backends.qualcomm.quantizer.llm_quant_recipe import (
        DefaultQuantRecipe,
        Gemma3_1B_HFQuantRecipe,
        Granite_3_3_2B_Instruct_HFQuantRecipe,
        Llama3_2_1B_HFQuantRecipe,
        Qwen2_5_0_5B_HFQuantRecipe,
        Qwen2_5_1_5B_HFQuantRecipe,
        Qwen3_0_6B_HFQuantRecipe,
        Smollm2_HFQuantRecipe,
    )

    recipe_classes = {
        cls.__name__: cls
        for cls in (
            DefaultQuantRecipe,
            Gemma3_1B_HFQuantRecipe,
            Granite_3_3_2B_Instruct_HFQuantRecipe,
            Llama3_2_1B_HFQuantRecipe,
            Qwen2_5_0_5B_HFQuantRecipe,
            Qwen2_5_1_5B_HFQuantRecipe,
            Qwen3_0_6B_HFQuantRecipe,
            Smollm2_HFQuantRecipe,
        )
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Hugging Face model id or path")
    parser.add_argument("--soc_model", default="SM8750")
    parser.add_argument("--output", required=True, help="Path of the .pte")
    parser.add_argument("--max_seq_len", type=int, default=128)
    parser.add_argument(
        "--hybrid", action="store_true", help="Add a fixed prefill method"
    )
    parser.add_argument("--prefill_len", type=int, default=32)
    parser.add_argument(
        "--recipe",
        choices=recipe_classes,
        help="Quantize with the specified Qualcomm recipe class",
    )
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Quantize model computation (and, unless --float_caches, the caches)",
    )
    parser.add_argument(
        "--float_caches",
        action="store_true",
        help="Keep float caches (contract version 1) when quantizing",
    )
    parser.add_argument(
        "--calibration_new_tokens",
        type=int,
        default=None,
        help="Maximum generated tokens per calibration prompt, including SeqMSE (default: fill context)",
    )
    args = parser.parse_args()
    recipe = recipe_classes[args.recipe]() if args.recipe else None

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    program = export_hf_static(
        model,
        tokenizer,
        args.soc_model,
        max_seq_len=args.max_seq_len,
        prefill_len=args.prefill_len if args.hybrid else None,
        quantize=args.quantize,
        recipe=recipe,
        masked_softmax=recipe.hf_masked_softmax if recipe else None,
        seq_mse_candidates=recipe.hf_seq_mse_candidates if recipe else 0,
        cache_io="float" if args.float_caches else "auto",
        calibration_new_tokens=args.calibration_new_tokens,
    )
    with open(args.output, "wb") as f:
        program.write_to_file(f)


if __name__ == "__main__":
    main()
