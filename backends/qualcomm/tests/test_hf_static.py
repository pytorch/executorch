# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Lowering Hugging Face's static-cache ABI must keep both the ABI and the
model.

Tiny random decoders are exported the way Hugging Face's exporter does it (one
decode graph with a symbolic query length, the caches as inputs written in
place), specialized to a prompt chunk and a single token, rewritten, and driven
the way HF's generator drives the ABI. Greedy tokens must equal the model's
own, the inputs and outputs must be HF's, and in ExecuTorch the step must write
into the caller's cache buffers.
"""

import builtins
import importlib.util
import itertools
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.utils._pytree as pytree

try:
    from transformers import (
        Gemma3ForCausalLM,
        Gemma3TextConfig,
        GenerationConfig,
        LlamaConfig,
        LlamaForCausalLM,
        Qwen3Config,
        Qwen3ForCausalLM,
    )
    from transformers.exporters import DynamoConfig, DynamoExporter
except ImportError:  # transformers without the exporters
    DynamoExporter = None

from executorch.backends.qualcomm.utils import hf_static
from executorch.extension.llm.export.hf_static import CACHE_PREFIXES
from executorch.extension.llm.io_contracts.hf_static import HfStaticDriver

L = 32  # context length
N = 4  # prompt chunk
PROMPT = [5, 17, 42, 9, 77, 3, 64]  # two chunks, the second padded
NEW_TOKENS = 8
_SMALL = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 128,
    "max_position_embeddings": L,
}


def _llama():
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(**_SMALL)).eval()


def _qwen3():
    torch.manual_seed(0)
    return Qwen3ForCausalLM(Qwen3Config(head_dim=16, **_SMALL)).eval()


def _gemma3():
    torch.manual_seed(0)
    # A window at least the context: HF's ABI has no wrap-around for sliding
    # layers (their cache_position comes from a counter baked at 0).
    return Gemma3ForCausalLM(
        Gemma3TextConfig(head_dim=16, sliding_window=L, **_SMALL)
    ).eval()


def _cache_ops(plan):
    """In-place writes on the plan's inputs, and CPU ops that read or write a
    whole cache (index_put/copy out variants, or copy_ off the inputs)."""
    ops = [f"{o.name}.{o.overload}" if o.overload else o.name for o in plan.operators]
    inputs = set(plan.inputs)

    def numel(value):
        sizes = getattr(plan.values[value].val, "sizes", None)
        return 0 if sizes is None else torch.Size(sizes).numel()

    cache = max(numel(v) for v in inputs if numel(v) > 0)
    in_place, full_copies = 0, []
    for chain in plan.chains:
        for instruction in chain.instructions:
            args = instruction.instr_args
            if not hasattr(args, "op_index"):
                continue
            op = ops[args.op_index]
            if op in ("aten::index_put_", "aten::copy_") and args.args[0] in inputs:
                in_place += 1
            elif op in ("aten::index_put.out", "aten::copy.out", "aten::copy_") and any(
                numel(a) == cache for a in args.args
            ):
                full_copies.append(op)
    return in_place, full_copies


@unittest.skipIf(DynamoExporter is None, "needs transformers.exporters")
class TestHfStatic(unittest.TestCase):
    make_model = staticmethod(_llama)

    def setUp(self):
        torch.set_grad_enabled(False)
        self.model = self.make_model()
        self._export_hf_graph()

    def _export_hf_graph(self):
        sample = torch.arange(4).reshape(1, 4) + 3
        self.hf_graph = (
            DynamoExporter()
            .export_for_generation(
                self.model,
                {"input_ids": sample, "attention_mask": torch.ones_like(sample)},
                DynamoConfig(dynamic=True),
                generation_config=GenerationConfig(
                    do_sample=False, cache_implementation="static", max_cache_len=L
                ),
                multi_token_decode=True,
            )
            .components["decode"]
            .program
        )

    def _programs(self, **options):
        return {
            q: hf_static.to_hf_static(
                hf_static.specialize(self.hf_graph, q, L, config=self.model.config),
                **options,
            )
            for q in (1, N)
        }

    def _expected(self):
        return self.model.generate(
            torch.tensor([PROMPT]), max_new_tokens=NEW_TOKENS, do_sample=False
        )[0].tolist()

    def _generate(self, steps, layout, in_place=False):
        driver = HfStaticDriver(steps, layout, in_place=in_place)
        return driver.generate(PROMPT, NEW_TOKENS), driver

    def test_auto_attention_in_lowered_graphs(self):
        for quantized in (False, True):
            with self.subTest(quantized=quantized), patch.object(
                hf_static, "_quantize", side_effect=lambda programs, *args: programs
            ), patch.object(
                hf_static.HfStaticPartitioner, "from_options", return_value=None
            ), patch.object(
                hf_static, "to_edge_transform_and_lower", return_value=None
            ):
                _, programs, _ = hf_static._lower(
                    self.hf_graph,
                    {"decode": 1, "prefill": N},
                    L,
                    "auto",
                    quantized,
                    object() if quantized else None,
                    None,
                    ["prompt"],
                    "SM8750",
                    {},
                    {},
                    config=self.model.config,
                )
                for method, program in programs.items():
                    matmuls = [
                        n
                        for n in program.graph.nodes
                        if n.target == torch.ops.aten.matmul.default
                    ]
                    # decode: split (4 per layer); prefill: per-head when
                    # quantized (2 per query head), concat otherwise (2).
                    heads = self.model.config.num_attention_heads
                    expected = (
                        4 if method == "decode" else 2 * heads if quantized else 2
                    )
                    self.assertEqual(
                        len(matmuls), expected * self.model.config.num_hidden_layers
                    )

    def test_exports_distinct_context_and_step_sizes(self):
        for lengths in ({"decode": 1}, {"decode": 1, "prefill": N}):
            with self.subTest(lengths=lengths), patch.object(
                hf_static.HfStaticPartitioner, "from_options", return_value=None
            ), patch.object(hf_static, "to_edge_transform_and_lower") as lower:
                hf_static._lower(
                    self.hf_graph,
                    lengths,
                    L,
                    "auto",
                    False,
                    None,
                    None,
                    ["prompt"],
                    "SM8750",
                    {},
                    {},
                    config=self.model.config,
                )
                metadata = lower.call_args.kwargs["constant_methods"]
                self.assertEqual(metadata["get_max_context_len"], L)
                self.assertEqual(metadata["get_max_seq_len"], max(lengths.values()))

    def test_abi_is_hf(self):
        programs = self._programs()
        for q, program in programs.items():
            reference = hf_static.specialize(
                self.hf_graph, q, L, config=self.model.config
            )
            self.assertEqual(
                [
                    s.arg.name
                    for s in program.graph_signature.input_specs
                    if s.kind.name == "USER_INPUT"
                ],
                [
                    s.arg.name
                    for s in reference.graph_signature.input_specs
                    if s.kind.name == "USER_INPUT"
                ],
            )
            for got, want in zip(
                pytree.tree_leaves(program.example_inputs),
                pytree.tree_leaves(reference.example_inputs),
            ):
                self.assertEqual((got.shape, got.dtype), (want.shape, want.dtype))
            self.assertFalse(
                any("scaled_dot_product" in str(n.target) for n in program.graph.nodes)
            )

    def test_steps_match_hf_graph(self):
        # Same inputs through the rewritten program and HF's own graph: a padded
        # prompt chunk, then decode steps. Same logits (real rows), caches and
        # counters, element by element.
        programs = self._programs()
        references = {
            q: hf_static.specialize(self.hf_graph, q, L, config=self.model.config)
            for q in programs
        }
        layout = hf_static.HfStaticLayout.of(programs[1])
        ours = HfStaticDriver(
            {q: hf_static.flat_call(p) for q, p in programs.items()}, layout
        )
        theirs = HfStaticDriver(
            {q: hf_static.flat_call(p) for q, p in references.items()}, layout
        )
        steps = [(PROMPT[:N], 0, N), (PROMPT[N:], N, N)]
        steps += [([t], len(PROMPT) + i, 1) for i, t in enumerate([1, 2, 3])]
        for tokens, start, q in steps:
            torch.testing.assert_close(
                ours.forward(tokens, start, q), theirs.forward(tokens, start, q)
            )
            for a, b in zip(ours.state, theirs.state):
                if a.dim() == 0:
                    torch.testing.assert_close(a, b)
                else:
                    # Padding slots are not valid cache state under this contract.
                    filled = start + len(tokens)
                    torch.testing.assert_close(a[:, :, :filled], b[:, :, :filled])

    def test_greedy_matches_model(self):
        programs = self._programs()
        layout = hf_static.HfStaticLayout.of(programs[1])
        tokens, _ = self._generate(
            {q: hf_static.flat_call(p) for q, p in programs.items()}, layout
        )
        self.assertEqual(tokens, self._expected())

    def test_greedy_matches_model_masked_softmax(self):
        programs = self._programs(masked_softmax=True)
        layout = hf_static.HfStaticLayout.of(programs[1])
        tokens, _ = self._generate(
            {q: hf_static.flat_call(p) for q, p in programs.items()}, layout
        )
        self.assertEqual(tokens, self._expected())

    def test_greedy_matches_model_attention_forms(self):
        for attention, masked_softmax in itertools.product(
            ("split", "concat"), (False, True)
        ):
            programs = self._programs(
                attention=attention, masked_softmax=masked_softmax
            )
            layout = hf_static.HfStaticLayout.of(programs[1])
            tokens, _ = self._generate(
                {q: hf_static.flat_call(p) for q, p in programs.items()}, layout
            )
            self.assertEqual(tokens, self._expected())

    def test_executorch_writes_inputs_in_place(self):
        from executorch.exir import EdgeCompileConfig, ExecutorchBackendConfig, to_edge
        from executorch.exir.passes import MemoryPlanningPass

        programs = self._programs()
        edge = to_edge(
            {f"q{q}": p for q, p in programs.items()},
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )
        layout = hf_static.HfStaticLayout.of(programs[1])
        et = edge.to_executorch(
            ExecutorchBackendConfig(
                run_reinplace_pass=True,
                memory_planning_pass=MemoryPlanningPass(
                    alloc_graph_input=False, alloc_graph_output=False
                ),
            )
        )
        # Each cache write and counter update is an in-place kernel on the
        # method's own input value, so it lands in the buffer the caller binds.
        for plan in et.executorch_program.execution_plan:
            ops = [o.name for o in plan.operators]
            inputs = set(plan.inputs)
            writes = [
                (ops[i.instr_args.op_index], i.instr_args.args[0])
                for chain in plan.chains
                for i in chain.instructions
                if hasattr(i.instr_args, "op_index")
                and ops[i.instr_args.op_index] in ("aten::index_put_", "aten::copy_")
            ]
            windows = hf_static.sliding_windows(self.model.config)
            self.assertEqual(
                len(writes),
                3 * layout.n_layers + 2 * sum(w is not None for w in windows),
            )
            self.assertTrue(all(value in inputs for _, value in writes))

    def test_qnn_partitions(self):
        try:
            from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
        except ImportError:
            self.skipTest("needs ExecuTorch")
        try:
            partitioner = hf_static.HfStaticPartitioner.from_options(
                soc_model="SM8750", use_fp16=True, shared_buffer=True
            )
        except Exception as error:  # QNN SDK not set up
            self.skipTest(f"needs the QNN SDK: {error}")
        program = self._programs()[N]
        edge = to_edge_transform_and_lower(
            program,
            partitioner=[partitioner],
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )
        calls = [
            n
            for n in edge.exported_program().graph.nodes
            if n.op == "call_function" and "getitem" not in str(n.target)
        ]
        delegates = [n for n in calls if "executorch_call_delegate" in str(n.target)]
        self.assertEqual(len(delegates), 1)
        on_cpu = {str(n.target) for n in calls if n not in delegates}
        self.assertTrue(any("index_put" in t for t in on_cpu))
        self.assertTrue(any("logical_and" in t for t in on_cpu))

    def test_export_hf_static(self):
        try:
            hf_static.HfStaticPartitioner.from_options(
                soc_model="SM8750", use_fp16=True
            )
        except Exception as error:  # QNN SDK not set up
            self.skipTest(f"needs the QNN SDK: {error}")

        class Tokenizer:
            def __call__(self, text, return_tensors=None):
                return {"input_ids": torch.tensor([PROMPT])}

        # Parameters require grad, as from_pretrained loads them.
        with torch.enable_grad():
            program = hf_static.export_hf_static(
                self.make_model(), Tokenizer(), "SM8750", max_seq_len=L, prefill_len=N
            )
        plans = {p.name: p for p in program.executorch_program.execution_plan}
        self.assertLessEqual(
            {hf_static.PREFILL_METHOD, hf_static.DECODE_METHOD, "get_io_contract"},
            set(plans),
        )
        # Every cache and counter is written in place on the caller's buffer;
        # no CPU op copies a whole cache.
        # Sliding layers take context-length caches by default: one write each.
        windows = hf_static.sliding_windows(self.model.config)
        writes = 3 * len(windows)
        for method in (hf_static.PREFILL_METHOD, hf_static.DECODE_METHOD):
            self.assertEqual(_cache_ops(plans[method]), (writes, []))

    def test_export_refuses_cache_writes_not_in_place(self):
        try:
            hf_static.HfStaticPartitioner.from_options(
                soc_model="SM8750", use_fp16=True
            )
        except Exception as error:  # QNN SDK not set up
            self.skipTest(f"needs the QNN SDK: {error}")

        class Tokenizer:
            def __call__(self, text, return_tensors=None):
                return {"input_ids": torch.tensor([PROMPT])}

        with patch.object(hf_static, "inplace_input_writes", return_value=0):
            with self.assertRaisesRegex(RuntimeError, "full-cache CPU copies"):
                hf_static.export_hf_static(
                    self.make_model(),
                    Tokenizer(),
                    "SM8750",
                    max_seq_len=L,
                    prefill_len=N,
                )

    def _quantizer(self, custom_annotations=()):
        try:
            from executorch.backends.qualcomm.export_utils import (
                get_backend_type,
                make_quantizer,
            )
            from executorch.backends.qualcomm.quantizer.quantizer import QuantDtype
            from torchao.quantization.pt2e import MinMaxObserver
        except Exception as error:  # QNN SDK not set up
            self.skipTest(f"needs the QNN quantizer: {error}")
        # Min/max activation observers, as the LLM recipes use.
        return make_quantizer(
            quant_dtype=QuantDtype.use_16a8w,
            act_observer=MinMaxObserver,
            custom_annotations=custom_annotations,
            backend=get_backend_type("htp"),
            soc_model="SM8750",
        )

    def _quantize(self, programs, seq_mse_candidates=0, quantizer=None):
        class Tokenizer:
            def __call__(self, text):
                return {"input_ids": list(PROMPT)}

        programs = {
            hf_static.DECODE_METHOD: programs[1],
            hf_static.PREFILL_METHOD: programs[N],
        }
        lengths = {hf_static.DECODE_METHOD: 1, hf_static.PREFILL_METHOD: N}
        layout = hf_static.HfStaticLayout.of(programs[hf_static.DECODE_METHOD])
        quantized = hf_static._quantize(
            programs,
            lengths,
            layout,
            quantizer or self._quantizer(),
            Tokenizer(),
            ["hello world"],
            seq_mse_candidates,
        )
        return programs, quantized, layout

    @staticmethod
    def _steps(programs):
        return {
            1: hf_static.flat_call(programs[hf_static.DECODE_METHOD]),
            N: hf_static.flat_call(programs[hf_static.PREFILL_METHOD]),
        }

    def _quantized_fidelity(self, programs, seq_mse_candidates=0):
        """Cosine similarity of the quantized programs' logits to the float
        ones, over a prompt chunk and two decode steps."""
        programs, quantized, layout = self._quantize(programs, seq_mse_candidates)
        drivers = [
            HfStaticDriver(self._steps(p), layout) for p in (programs, quantized)
        ]
        fidelity = []
        for tokens, start, q in [(PROMPT[:N], 0, N), ([1], N, 1), ([2], N + 1, 1)]:
            ref, got = (d.forward(tokens, start, q) for d in drivers)
            fidelity.append(
                torch.nn.functional.cosine_similarity(ref, got, dim=0).item()
            )
        return fidelity

    def test_quantized_export_uses_the_npu_cache_layout(self):
        class Tokenizer:
            def __call__(self, text, return_tensors=None):
                ids = [PROMPT[:N]]
                return {"input_ids": torch.tensor(ids) if return_tensors else ids[0]}

        quantizer = self._quantizer()
        quantizer.set_convert_linear_to_conv2d(True)
        with torch.enable_grad():
            program = hf_static.export_hf_static(
                self.make_model(),
                Tokenizer(),
                "SM8750",
                max_seq_len=L,
                prefill_len=N,
                quantizer=quantizer,
                calibration_new_tokens=4,
            )
        plans = {p.name: p for p in program.executorch_program.execution_plan}

        def constant(name):
            value = plans[name].values[plans[name].outputs[0]].val
            return getattr(value, "int_val", getattr(value, "string_val", None))

        self.assertEqual(constant("get_io_contract_version"), 2)
        self.assertEqual(constant("get_key_layout"), "transposed")
        self.assertEqual(constant("get_cache_dtype"), "uint16")
        windows = hf_static.sliding_windows(self.model.config)
        for method in (hf_static.PREFILL_METHOD, hf_static.DECODE_METHOD):
            plan = plans[method]
            caches = [
                plan.values[i].val
                for i in plan.inputs
                if getattr(plan.values[i].val, "sizes", None) is not None
                and len(plan.values[i].val.sizes) == 4
                and plan.values[i].val.scalar_type == 27  # UInt16
            ]
            self.assertEqual(len(caches), 2 * len(windows))
            for keys, values in zip(caches[0::2], caches[1::2]):
                self.assertEqual(keys.sizes[2:], values.sizes[:1:-1])
                self.assertEqual(values.sizes[2], L)
            # Every cache and counter is written in place, no full-cache copy.
            self.assertEqual(_cache_ops(plan), (3 * len(windows), []))
            logits = plan.values[plan.outputs[3 * len(windows)]].val
            self.assertEqual(logits.scalar_type, 27)  # UInt16
            # The int64 token ids are converted to int32 on CPU for the gather.
            ops = [o.name for o in plan.operators]
            casts = [
                i.instr_args
                for c in plan.chains
                for i in c.instructions
                if hasattr(i.instr_args, "op_index")
                and ops[i.instr_args.op_index] == "aten::_to_copy"
                and i.instr_args.args[0] == plan.inputs[0]
            ]
            self.assertEqual(len(casts), 1)
            self.assertEqual(plan.values[casts[0].args[-1]].val.scalar_type, 3)
        self.assertGreater(
            plans["get_logits_scale"]
            .values[plans["get_logits_scale"].outputs[0]]
            .val.double_val,
            0,
        )

    def test_kv_8bit_annotation_keeps_float_cache_inputs(self):
        try:
            from executorch.backends.qualcomm.export_utils import (
                get_backend_type,
                make_quantizer,
            )
            from executorch.backends.qualcomm.quantizer.custom_annotation import (
                annotate_kv_8bit,
            )
            from executorch.backends.qualcomm.quantizer.quantizer import QuantDtype
        except Exception as error:  # QNN SDK not set up
            self.skipTest(f"needs the QNN quantizer: {error}")
        from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

        quantizer = make_quantizer(
            quant_dtype=QuantDtype.use_16a8w,
            custom_annotations=(annotate_kv_8bit,),
            backend=get_backend_type("htp"),
            soc_model="SM8750",
        )
        for program in self._programs(masked_softmax=True).values():
            prepared = prepare_pt2e(program.module(), quantizer)
            args, kwargs = program.example_inputs
            prepared(*args, **kwargs)
            graph = convert_pt2e(prepared).graph
            caches = [
                n
                for n in graph.nodes
                if n.op == "placeholder"
                and n.name.startswith(CACHE_PREFIXES)
                and n.meta["val"].dim() == 4
            ]
            self.assertTrue(caches)
            for cache in caches:
                self.assertEqual(cache.meta["val"].dtype, torch.float32)
                self.assertIn(
                    torch.uint8,
                    {u.args[-1] for u in cache.users if "quantize" in str(u.target)},
                    cache.name,
                )

    def test_quantized_tracks_hf_graph_quantized(self):
        # The rewrite costs no accuracy under quantization: on average over the
        # steps, as close to float as HF's own graph quantized the same way.
        hf = self._quantized_fidelity(
            {
                q: hf_static.specialize(self.hf_graph, q, L, config=self.model.config)
                for q in (1, N)
            }
        )
        ours = self._quantized_fidelity(self._programs(masked_softmax=True))
        self.assertGreater(sum(ours) / len(ours), sum(hf) / len(hf) - 0.01)

    def test_quantize_with_seq_mse(self):
        fidelity = self._quantized_fidelity(self._programs(masked_softmax=True), 4)
        self.assertGreater(min(fidelity), 0.9)


@unittest.skipIf(DynamoExporter is None, "needs transformers.exporters")
class TestHfStaticSlidingWindow(unittest.TestCase):
    """Gemma3 with a sliding window shorter than the context: generation past
    the window, prompt chunks that roll it (the last one padded)."""

    WINDOW = 6
    PROMPT = [5, 17, 42, 9, 77, 3, 64, 33, 21, 8, 99]  # three chunks
    NEW_TOKENS = 20

    def setUp(self):
        torch.set_grad_enabled(False)
        torch.manual_seed(0)
        config = dict(_SMALL, num_hidden_layers=6)  # five sliding layers, one full
        self.model = Gemma3ForCausalLM(
            Gemma3TextConfig(head_dim=16, sliding_window=self.WINDOW, **config)
        ).eval()
        sample = torch.arange(4).reshape(1, 4) + 3
        self.hf_graph = (
            DynamoExporter()
            .export_for_generation(
                self.model,
                {"input_ids": sample, "attention_mask": torch.ones_like(sample)},
                DynamoConfig(dynamic=True),
                generation_config=GenerationConfig(
                    do_sample=False, cache_implementation="static", max_cache_len=L
                ),
                multi_token_decode=True,
            )
            .components["decode"]
            .program
        )

    def _programs(self, **options):
        return {
            q: hf_static.to_hf_static(
                hf_static.specialize(self.hf_graph, q, L, config=self.model.config),
                **options,
            )
            for q in (1, N)
        }

    def _assert_greedy_matches_model(self, programs, steps=None, in_place=False):
        layout = hf_static.HfStaticLayout.of(programs[1])
        steps = steps or {q: hf_static.flat_call(p) for q, p in programs.items()}
        tokens = HfStaticDriver(steps, layout, in_place).generate(
            self.PROMPT, self.NEW_TOKENS
        )
        expected = self.model.generate(
            torch.tensor([self.PROMPT]),
            max_new_tokens=self.NEW_TOKENS,
            do_sample=False,
        )[0].tolist()
        # HF stops at the end-of-sequence token; past the window either way.
        self.assertGreater(len(expected), len(self.PROMPT) + 2)
        self.assertGreater(len(expected), self.WINDOW)
        self.assertEqual(tokens[: len(expected)], expected)

    def test_window_caches_keep_hf_shapes(self):
        reference = hf_static.specialize(self.hf_graph, 1, L, config=self.model.config)
        program = self._programs()[1]
        for got, want in zip(
            pytree.tree_leaves(program.example_inputs),
            pytree.tree_leaves(reference.example_inputs),
        ):
            self.assertEqual((got.shape, got.dtype), (want.shape, want.dtype))
        layout = hf_static.HfStaticLayout.of(program)
        self.assertEqual(sorted({s[2] for s in layout.cache_shapes}), [self.WINDOW, L])

    def test_window_greedy_matches_model(self):
        for attention, masked_softmax in itertools.product(
            ("split", "concat"), (False, True)
        ):
            with self.subTest(attention=attention, masked_softmax=masked_softmax):
                self._assert_greedy_matches_model(
                    self._programs(attention=attention, masked_softmax=masked_softmax)
                )

    def test_window_writes_in_place_in_executorch(self):
        # The shift and token-row writes are in-place kernels on the method's own
        # cache inputs; run through ExecuTorch with the caller keeping its
        # buffers, generation still matches HF.
        from executorch.exir import EdgeCompileConfig, ExecutorchBackendConfig, to_edge
        from executorch.exir.passes import MemoryPlanningPass

        try:
            from executorch.extension.pybindings.portable_lib import (
                _load_for_executorch_from_buffer,
            )
        except ImportError:
            self.skipTest("needs ExecuTorch's runtime")
        programs = self._programs(masked_softmax=True)
        layout = hf_static.HfStaticLayout.of(programs[1])
        edge = to_edge(
            {f"q{q}": p for q, p in programs.items()},
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )
        et = edge.to_executorch(
            ExecutorchBackendConfig(
                run_reinplace_pass=True,
                memory_planning_pass=MemoryPlanningPass(
                    alloc_graph_input=False, alloc_graph_output=False
                ),
            )
        )
        module = _load_for_executorch_from_buffer(et.buffer)
        mutated = 3 * layout.n_layers

        def step(q):
            def run(*inputs):
                # The mutated inputs come back first, then the logits.
                outputs = module.run_method(f"q{q}", inputs)
                return [outputs[mutated], *outputs[:mutated]]

            return run

        self._assert_greedy_matches_model(
            programs, {q: step(q) for q in programs}, in_place=True
        )


class TestHfStaticQwen3(TestHfStatic):
    make_model = staticmethod(_qwen3)

    def test_qk_norm_after_head_transpose(self):
        for query_len, program in self._programs().items():
            means = [
                n
                for n in program.graph.nodes
                if n.target == torch.ops.aten.mean.dim and n.meta["val"].dim() == 4
            ]
            self.assertEqual(len(means), 4)
            for mean in means:
                _, heads, steps, _ = mean.meta["val"].shape
                self.assertIn(heads, (2, 4))
                self.assertEqual(steps, query_len)


class TestHfStaticGemma3(TestHfStatic):
    make_model = staticmethod(_gemma3)


class TestHfStaticCpuTags(unittest.TestCase):
    def test_import_without_exporters_or_pt2e(self):
        original_import = builtins.__import__

        def import_without_export(name, *args, **kwargs):
            if name in (
                "transformers.exporters",
                "torchao.quantization.pt2e.quantize_pt2e",
            ):
                raise ImportError("dependency deliberately unavailable")
            return original_import(name, *args, **kwargs)

        spec = importlib.util.spec_from_file_location(
            "hf_static_without_export", hf_static.__file__
        )
        module = importlib.util.module_from_spec(spec)
        with patch("builtins.__import__", side_effect=import_without_export):
            spec.loader.exec_module(module)
        self.assertIsNone(module.DynamoExporter)
        self.assertIsNone(module.prepare_pt2e)

    def test_export_prefill_window_guard_precedes_tracing(self):
        model = SimpleNamespace(
            config=SimpleNamespace(num_hidden_layers=2, sliding_window=6)
        )
        with self.assertRaisesRegex(
            ValueError, "prefill_len.*smallest sliding cache.*6"
        ):
            hf_static.export_hf_static(
                model, None, "SM8750", max_seq_len=32, prefill_len=8, sliding="window"
            )

    def test_calibration_budget_is_positive(self):
        for budget in (0, -1, True, 1.5):
            with self.subTest(budget=budget), self.assertRaisesRegex(
                ValueError, "calibration_new_tokens must be a positive integer"
            ):
                hf_static.export_hf_static(
                    None, None, "SM8750", calibration_new_tokens=budget
                )

    def test_seq_mse_respects_calibration_budget(self):
        program = SimpleNamespace(
            module=lambda: Mock(),
            example_inputs=((), {}),
            graph_module=SimpleNamespace(meta={}),
        )
        for budget in (None, 7):
            quantized = SimpleNamespace(graph_module=SimpleNamespace(meta={}))
            with self.subTest(budget=budget), patch.object(
                hf_static, "prepare_pt2e", return_value=Mock()
            ), patch.object(hf_static, "convert_pt2e"), patch.object(
                hf_static, "flat_call"
            ), patch.object(
                hf_static, "HfStaticDriver"
            ) as driver, patch.object(
                hf_static,
                "seq_mse",
                side_effect=lambda module, candidates, run, steps: run(),
            ), patch(
                "torch.export.export", return_value=quantized
            ):
                hf_static._quantize(
                    {"decode": program},
                    {"decode": 1},
                    SimpleNamespace(max_seq_len=32),
                    object(),
                    lambda text: {"input_ids": PROMPT},
                    ["prompt"],
                    seq_mse_candidates=4,
                    new_tokens=budget,
                )
                expected = budget or 32 - len(PROMPT) - 1
                self.assertEqual(
                    [c.args for c in driver.return_value.generate.call_args_list],
                    [(PROMPT, expected)] * 2,
                )

    def test_cpu_selection_uses_tags_not_dtype_size_or_name(self):
        graph = torch.fx.Graph()
        tokens = graph.placeholder("input_ids")
        tokens.meta["val"] = torch.zeros(1, 4, dtype=torch.int64)
        untagged = graph.call_function(
            torch.ops.aten._to_copy.default, (tokens,), {"dtype": torch.int64}
        )
        untagged.meta["val"] = torch.zeros(4, dtype=torch.int64)
        tagged = graph.call_function(torch.ops.aten.sin.default, (tokens,))
        tagged.meta = {"val": torch.zeros(128), "custom": {hf_static.CPU_META: True}}
        graph.output((untagged, tagged))
        names = hf_static._cpu_nodes(SimpleNamespace(graph=graph))
        self.assertIn(tagged.name, names)
        self.assertNotIn(untagged.name, names)


class TestHfStaticCli(unittest.TestCase):
    def test_cli_forwards_decode_and_quantized_prefill_options(self):
        for quantized, float_caches in ((False, False), (True, False), (True, True)):
            with self.subTest(
                quantized=quantized, float_caches=float_caches
            ), tempfile.NamedTemporaryFile() as output:
                argv = ["hf_static", "--model", "local-model", "--output", output.name]
                if quantized:
                    argv += [
                        "--quantize",
                        "--hybrid",
                        "--prefill_len",
                        "4",
                        "--calibration_new_tokens",
                        "32",
                    ]
                if float_caches:
                    argv += ["--float_caches"]
                model, tokenizer = Mock(), Mock()
                with patch("sys.argv", argv), patch(
                    "transformers.AutoTokenizer.from_pretrained", return_value=tokenizer
                ), patch(
                    "transformers.AutoModelForCausalLM.from_pretrained",
                    return_value=model,
                ), patch.object(
                    hf_static, "export_hf_static"
                ) as export:
                    hf_static.main()
                options = {
                    "max_seq_len": 128,
                    "prefill_len": 4 if quantized else None,
                    "quantize": quantized,
                    "recipe": None,
                    "masked_softmax": None,
                    "seq_mse_candidates": 0,
                    "cache_io": "float" if float_caches else "auto",
                    "calibration_new_tokens": 32 if quantized else None,
                }
                export.assert_called_once_with(model, tokenizer, "SM8750", **options)
                export.return_value.write_to_file.assert_called_once()


class TestLinearConversionScopes(unittest.TestCase):
    def test_shared_layout_preserves_parent_quantizer_scopes(self):
        from executorch.backends.qualcomm._passes.convert_linear_to_conv2d import (
            ConvertLinearToConv2d,
        )
        from executorch.backends.qualcomm.utils.constants import QCOM_CONVERTED_LINEAR

        class Projections(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q = torch.nn.Linear(8, 8)
                self.k = torch.nn.Linear(8, 8)

            def forward(self, x):
                return self.q(x) + self.k(x)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = Projections()
                self.b = Projections()

            def forward(self, x):
                return self.a(x) + self.b(x)

        for shape in ((2, 8), (1, 2, 8), (1, 2, 3, 8)):
            with self.subTest(shape=shape):
                model = Model().eval()
                inputs = (torch.randn(shape),)
                gm = torch.export.export(model, inputs).module()
                linears = [
                    n
                    for n in gm.graph.nodes
                    if n.target == torch.ops.aten.linear.default
                ]
                parents = {
                    n.name: dict(list(n.meta["nn_module_stack"].items())[:-1])
                    for n in linears
                }
                ConvertLinearToConv2d()(gm)
                torch.testing.assert_close(gm(*inputs), model(*inputs))
                convs = [
                    n
                    for n in gm.graph.nodes
                    if n.target == torch.ops.aten.conv2d.default
                ]
                self.assertEqual(len(convs), 4)
                self.assertIs(convs[0].args[0], convs[1].args[0])
                self.assertIs(convs[2].args[0], convs[3].args[0])
                self.assertIsNot(convs[0].args[0], convs[2].args[0])
                for conv in convs:
                    self.assertEqual(
                        conv.args[0].meta["nn_module_stack"],
                        parents[conv.meta[QCOM_CONVERTED_LINEAR]],
                    )


if __name__ == "__main__":
    unittest.main()
