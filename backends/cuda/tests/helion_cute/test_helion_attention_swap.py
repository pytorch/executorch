# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The Helion attention emitter of the off-graph KV cache's batched-sequence lowering.

A global and a sliding-window layer at the plan's head geometry (32 q / 2 kv
heads, D 128) over one sequence's column, exported for a dynamic prefill step
of up to 512 tokens, lowered by ``LowerOffGraphKVPass`` with a
``HelionPrefillAttention``. In ``ON`` mode the emitter gives each
attention call a ``torch.cond``, the runtime-length Helion call of the SM120
BF16-KV attention plan from its route's first row up and ``sdpa_varlen``
below, and the program, once ``LowerHelionPass`` exported the launches,
matches the one lowered without the emitter over steps on both sides of that
edge. Without the emitter, or with one that keeps every call on
``sdpa_varlen``, the lowered graph is the same. A static step's calls (a
decode width, or any other) keep ``sdpa_varlen``, and so do calls the plan
does not compute as ``sdpa_varlen`` does; a program's own Triton kernels keep
their side-table entries across the emitter's capture. With q4_gs32_zpf16 or
NVFP4 storage the global layer's call in a program of one sequence runs over
``triton::kv_scratch``'s BF16 decode of its history; in a program of several
sequences a global layer's NVFP4 storage runs on the plan's NVFP4 mode. A pool
past the scratch limit keeps ``sdpa_varlen``, decided at export. A call the
emitter keeps for any reason but the plan's design (a ``seq_info`` of five
fields, as an upstream layout change would give) is reported per layer with
the check it failed, and raises in the strict mode; so does a kernel source
that reads ``seq_info``'s fields elsewhere than ``seq_info.py`` puts them.
``HelionAttentionEmitterTest`` checks the decisions, the modes and the
refusals on CPU (no capture); ``HelionAttentionEmitterGraphTest`` emits on CPU,
the capture stood in for; ``HelionAttentionSwapTest`` captures, emits and runs
on an SM120 GPU.
"""

import ast
import contextlib
import importlib
import importlib.util
import json
import multiprocessing
import os
import re
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from executorch.backends.cuda.cuda_backend import CudaBackend
from executorch.backends.cuda.helion import helion_attention_swap
from executorch.backends.cuda.helion.helion_attention_swap import (
    FinishHelionPrefillAttentionPass,
    HelionPrefillAttention,
)
from executorch.backends.cuda.passes.lower_helion import (
    ALIGNED_OPERANDS_META,
    DISJOINT_OPERANDS_META,
    HELION_HOP_NAMES,
    LowerHelionPass,
    M_RANGES_META,
)
from executorch.backends.cuda.passes.lower_offgraph_kv import (
    batched_sequence_max_segments,
    LowerOffGraphKVPass,
    OFFGRAPH_KV_COMPILE_SPEC,
    OFFGRAPH_KV_FQN_PREFIX,
    OFFGRAPH_KV_SEQ_COLS_FQN,
    OFFGRAPH_KV_SEQ_INFO_FQN,
    parse_offgraph_kv_manifest,
)
from executorch.backends.cuda.triton.kernels import nvfp4_kv, sdpa_varlen
from executorch.backends.cuda.triton.kernels.quant_kv import (
    q4_gs32_zpf16_kv_quantize_reference,
)
from executorch.exir import EdgeCompileConfig, to_edge
from executorch.exir.backend.compile_spec_schema import CompileSpec
from executorch.extension.llm.cache.update_and_attend import REGISTRY  # noqa: F401
from torch._export.verifier import _verify_exported_program_signature

N_Q_HEADS = 32
N_KV_HEADS = 2
HEAD_DIM = 128
SCALE = 0.0883883476
WIDTH = 256
CAPACITY = 1024
WINDOW = 64
# The dynamic step's widest length, and the history its program holds.
DYNAMIC_WIDTH = 512
DYNAMIC_CAPACITY = 2048
# Rows of sdpa_varlen's BF16 scratch at the plan's kv heads (131072), and a pool
# declared for a 1M-token context.
SCRATCH_ROWS = sdpa_varlen.max_scratch_rows(N_KV_HEADS, HEAD_DIM)
LARGE_CAPACITY = 1 << 20
SDPA_VARLEN = "triton.sdpa_varlen.default"
_missing_helion_plan = helion_attention_swap.missing_helion_plan
_plan_capability = helion_attention_swap.plan_capability


class _FlatAndRing(torch.nn.Module):
    def forward(self, q, k, v, position):
        flat = torch.ops.kvcache.update_and_attend(
            q, k, v, position, 0, SCALE, torch.bfloat16
        )
        ring = torch.ops.kvcache.update_and_attend(
            q, k, v, position, 1, SCALE, torch.bfloat16
        )
        return flat, ring


class _Chained(torch.nn.Module):
    """The global layer's attention output is the sliding layer's query: one
    swapped call's output is the next one's operand."""

    def forward(self, q, k, v, position):
        flat = torch.ops.kvcache.update_and_attend(
            q, k, v, position, 0, SCALE, torch.bfloat16
        )
        return torch.ops.kvcache.update_and_attend(
            flat, k, v, position, 1, SCALE, torch.bfloat16
        )


@triton.jit
def _add_one_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    tl.store(out_ptr + offsets, tl.load(x_ptr + offsets, mask=mask) + 1, mask=mask)


class _FlatAndRingThenTriton(_FlatAndRing):
    """The two layers, then a user Triton kernel (a ``triton_kernel_wrapper``
    node of the program) on the global layer's output."""

    def forward(self, q, k, v, position):
        flat, ring = super().forward(q, k, v, position)
        out = torch.empty_like(flat)
        n = flat.numel()
        torch.library.wrap_triton(_add_one_kernel)[(triton.cdiv(n, 1024),)](
            flat, out, n, BLOCK=1024
        )
        return out, ring


class _NoAttention(torch.nn.Module):
    def forward(self, x):
        return x * 2


def _manifest_dict(max_seqs: int = 1, width: int = WIDTH, **overrides) -> dict:
    manifest = {
        "version": 1,
        "layout": "batched-sequence",
        "maximum_capacity": CAPACITY,
        "max_write": width,
        "max_seqs": max_seqs,
        "max_segments": 2 * max_seqs,
        "layers": [
            {"layer_id": 0, "policy": "flat"},
            {"layer_id": 1, "policy": "ring", "window": WINDOW},
        ],
    }
    manifest.update(overrides)
    return manifest


def _manifest(max_seqs: int = 1, width: int = WIDTH, **overrides) -> dict:
    return parse_offgraph_kv_manifest(
        json.dumps(_manifest_dict(max_seqs, width, **overrides)).encode()
    )


def _inputs(start: int, length: int, device: str = "cuda"):
    q = torch.randn(1, N_Q_HEADS, length, HEAD_DIM, device=device, dtype=torch.bfloat16)
    k = torch.randn(
        1, N_KV_HEADS, length, HEAD_DIM, device=device, dtype=torch.bfloat16
    )
    v = torch.randn_like(k)
    return q, k, v, torch.arange(start, start + length, device=device)


def _importer(modules: dict, imported: list | None = None):
    """An ``importlib.import_module`` that returns ``modules[name]``, recording
    each name in ``imported``, and raises ``ModuleNotFoundError`` for a module
    it lacks, as a Helion without that module does."""

    def import_module(name):
        if imported is not None:
            imported.append(name)
        if name not in modules:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return modules[name]

    return import_module


def _edge(
    width: int = WIDTH,
    dynamic: bool | str = False,
    module: type[torch.nn.Module] = _FlatAndRing,
    transposed_query: bool = False,
    device: str = "cuda",
):
    q, k, v, position = _inputs(0, width, device)
    if transposed_query:
        # [1, H_q, T, D] laid out as [1, T, H_q, D]
        q = q.transpose(1, 2).contiguous().transpose(1, 2)
    dynamic_shapes = None
    if dynamic:
        t = torch.export.Dim("t", min=2, max=width)
        if dynamic == "derived":
            t = 2 * torch.export.Dim("half_t", min=1, max=width // 2)
        dynamic_shapes = ({2: t}, {2: t}, {2: t}, {0: t})
    program = torch.export.export(
        module(),
        (q, k, v, position.reshape(-1, 1)),
        dynamic_shapes=dynamic_shapes,
        strict=False,
    )
    return to_edge(
        program, compile_config=EdgeCompileConfig(_check_ir_validity=False)
    ).exported_program()


def _lowered(
    width: int = WIDTH,
    dynamic: bool | str = False,
    module: type[torch.nn.Module] = _FlatAndRing,
    transposed_query: bool = False,
    device: str = "cuda",
    attention=None,
    **manifest,
):
    """The program lowered by ``LowerOffGraphKVPass`` with the emitter
    ``attention`` (None: ``sdpa_varlen``)."""
    edge = _edge(width, dynamic, module, transposed_query, device)
    return LowerOffGraphKVPass(_manifest(width=width, **manifest), attention)(edge)


def _emitted(strict: bool = False, finish: bool = True, **kwargs):
    """``(attention, program)``: the program lowered with a fresh ``ON``
    emitter, finished (``FinishHelionPrefillAttentionPass``) unless not
    ``finish``."""
    attention = HelionPrefillAttention(strict=strict)
    program = _lowered(attention=attention, **kwargs)
    if finish:
        FinishHelionPrefillAttentionPass(attention)(program)
    return attention, program


def _lowered_nvfp4(**kwargs):
    """``_lowered`` of a program with NVFP4 storage on CPU: the NVFP4 store's
    lowering asks the CUDA device's arch for its kernel variant, which a CPU
    run answers as an SM120's (the variant does not change the attention)."""
    with patch.object(nvfp4_kv, "cuda_arch", return_value=120):
        return _lowered(**kwargs)


def _emitted_nvfp4(**kwargs):
    with patch.object(nvfp4_kv, "cuda_arch", return_value=120):
        return _emitted(**kwargs)


def _swaps(attention) -> list:
    return [d.swap for d in attention.decisions if d.swap is not None]


def _kept(attention) -> list:
    return [d.kept for d in attention.decisions if d.kept is not None]


def _captured_stub(kernel, fakes, t_bounds=None) -> torch.fx.GraphModule:
    """What ``capture_helion_call`` records, without a GPU: placeholders like
    ``fakes`` and one Helion call on them, the kernel index 0 (its fake output
    the query's, from its output spec)."""
    from helion._compiler._dynamo.higher_order_ops import helion_kernel_wrapper_mutation

    graph = torch.fx.Graph()
    names = ("q", "k_cache", "v_cache", "seq_info")
    if len(fakes) > len(names):
        names = ("q", "k", "v", *helion_attention_swap._VARLEN_VECTORS)
    placeholders = [graph.placeholder(n) for n in names]
    for placeholder, fake in zip(placeholders, fakes):
        placeholder.meta["val"] = fake
    query = fakes[0]
    spec = {
        "leaf_specs": [
            {
                "type": "tensor",
                "shape": list(query.shape),
                "stride": list(query.stride()),
                "dtype": query.dtype,
                "device": "cpu",
            }
        ]
    }
    call = graph.call_function(
        helion_kernel_wrapper_mutation,
        (),
        {
            "kernel_idx": 0,
            "constant_args": {},
            "tensor_args": dict(zip(names, placeholders)),
            "output_spec": spec,
        },
    )
    graph.output((call,))
    return torch.fx.GraphModule(torch.nn.Module(), graph)


# seq_info carries more than the plan's fields (the runtime's physical columns)
WIDER_SEQ_INFO = (
    helion_attention_swap.SEQ_INFO_WIDTH > helion_attention_swap._PLAN_INFO_WIDTH
)


def _runtime_info(rows: list[list[int]], columns: int = 2) -> torch.Tensor:
    """The seq_info the runtime writes for these rows: with seq_info's columns
    field (the cache's physical columns: a program of one sequence's two) when
    the table has one."""
    if WIDER_SEQ_INFO:
        rows = [[*row, columns] for row in rows]
    return torch.tensor(rows, device="cuda", dtype=torch.int32)


def _code(program) -> str:
    """The program's code with each Triton kernel's side-table indices
    replaced by the kernel's name and its constant arguments: each lowering
    adds its own entries for the same kernels."""
    from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table

    def kernel(match):
        return f"kernel_idx = {kernel_side_table.get_kernel(int(match.group(1))).fn.__name__}"

    def constants(match):
        return f"constant_args_idx = {sorted(kernel_side_table.get_constant_args(int(match.group(1))).items())!r}"

    code = re.sub(r"kernel_idx = (\d+)", kernel, program.graph_module.code)
    return re.sub(r"constant_args_idx = (\d+)", constants, code)


def _target_name(node) -> str:
    op = getattr(node.target, "_op", None)
    return str(op if isinstance(op, torch._ops.OpOverload) else node.target)


def _targets(program) -> list[str]:
    return [
        _target_name(n)
        for m in program.graph_module.modules()
        if isinstance(m, torch.fx.GraphModule)
        for n in m.graph.nodes
        if n.op == "call_function"
    ]


def _root_targets(program) -> list[str]:
    return [
        _target_name(n)
        for n in program.graph_module.graph.nodes
        if n.op == "call_function"
    ]


def _conds(program) -> list:
    return [
        n
        for n in program.graph_module.graph.nodes
        if n.target is torch.ops.higher_order.cond
    ]


def _branch_targets(program, cond, branch: int) -> list[str]:
    module = getattr(program.graph_module, cond.args[1 + branch].target)
    return [_target_name(n) for n in module.graph.nodes if n.op == "call_function"]


def _bind_runtime(program) -> dict[str, torch.Tensor]:
    """Back the program's runtime-owned buffers with zeros, as the runtime
    cache does."""
    runtime = {}
    for name, value in list(program.constants.items()):
        if name.startswith(OFFGRAPH_KV_FQN_PREFIX):
            runtime[name] = torch.zeros(value.shape, device="cuda", dtype=value.dtype)
            program.constants[name] = runtime[name]
    return runtime


def _relative_error(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.float() - ref.float()).norm() / ref.float().norm()).item()


def _cond_operands_pinned(test: unittest.TestCase, program) -> int:
    """Check that every torch.cond operand in ``program``'s root graph is
    pinned to its layout (``inductor_force_stride_order``, its strides those
    of the branches' placeholders); return how many conds there are."""
    conds = _conds(program)
    for node in conds:
        branches = [getattr(program.graph_module, b.target) for b in node.args[1:3]]
        for index, operand in enumerate(node.args[3]):
            fake = operand.meta["val"]
            if not isinstance(fake, torch.Tensor):
                continue
            test.assertIs(
                operand.target,
                torch.ops.prims.inductor_force_stride_order.default,
                (node.name, index),
            )
            for branch in branches:
                placeholder = [n for n in branch.graph.nodes if n.op == "placeholder"][
                    index
                ]
                test.assertEqual(
                    [str(s) for s in fake.stride()],
                    [str(s) for s in placeholder.meta["val"].stride()],
                    (node.name, index),
                )
    return len(conds)


def _aoti_cond_check(result_path: str) -> None:
    """Splice a traced torch.cond into a program the way the off-graph KV
    lowering splices its decomposition (``LowerOffGraphKVPass._inline``, under
    the inputs' fake mode), its operand a NoPE-style query, with and without
    the emitter's pin (``helion_attention_swap._pinned``); compile it with
    AOTInductor (CPU), run it on a step of each branch and save the outputs,
    eager's, and whether the cond's operand is pinned to ``result_path``. Runs
    in a fresh process (``CondOperandLayoutTest``)."""
    from torch._inductor import aoti_compile_and_package, aoti_load_package

    heads, dim = 4, 16

    class Query(torch.nn.Module):
        def forward(self, x):
            normed = torch.nn.functional.rms_norm(x, (dim,))
            return torch.ops.aten.transpose_copy.int(normed, 0, 1)

    def cond(query):
        operand = helion_attention_swap._pinned(query)
        return torch.ops.higher_order.cond(
            query.shape[1] >= 4,
            lambda q: (q.reshape(-1) * 2,),
            lambda q: (q.reshape(-1) * 3,),
            (operand,),
        )[0]

    torch.manual_seed(0)
    # 8 steps take the first branch (x 2), 2 steps the second (x 3)
    inputs = [torch.randn(n, heads, dim, dtype=torch.float32) for n in (8, 2)]
    results = {}
    for pin in (True, False):
        program = torch.export.export(
            Query(),
            (inputs[0],),
            dynamic_shapes=({0: torch.export.Dim("t", min=2, max=64)},),
            strict=False,
        )
        graph = program.graph_module.graph
        output = graph.output_node()
        query = output.args[0][0]
        unpinned = patch.object(helion_attention_swap, "_pinned", lambda x: x)
        with contextlib.nullcontext() if pin else unpinned:
            out = LowerOffGraphKVPass._inline(
                graph, cond, (query.meta["val"],), (query,), output, True
            )
        output.args = ((out,),)
        program.graph_signature.replace_all_uses(query.name, out.name)
        graph.eliminate_dead_code()
        program.graph_module.recompile()
        pinned = [
            operand.target is torch.ops.prims.inductor_force_stride_order.default
            for node in graph.nodes
            if node.target is torch.ops.higher_order.cond
            for operand in node.args[3]
        ]
        with tempfile.TemporaryDirectory() as directory:
            package = aoti_compile_and_package(
                program, package_path=os.path.join(directory, "cond.pt2")
            )
            runner = aoti_load_package(package)
            actual = []
            for x in inputs:
                result = runner(x)
                actual.append(
                    result[0] if isinstance(result, (list, tuple)) else result
                )
        results[pin] = {"actual": actual, "pinned": pinned}
    expected = [Query()(x).reshape(-1) * f for x, f in zip(inputs, (2, 3))]
    torch.save({"results": results, "expected": expected}, result_path)


class _GivenPlan(unittest.TestCase):
    """The export GPU an SM120 part and Helion's plan and C export there."""

    def setUp(self) -> None:
        for name, value in (
            ("plan_capability", lambda: (12, 0)),
            ("missing_helion_plan", lambda segmented=False, capability=(12, 0): None),
            ("require_cute_export", lambda *args, **kwargs: None),
        ):
            patcher = patch.object(helion_attention_swap, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)


class HelionAttentionEmitterTest(_GivenPlan):
    """The emitter's decisions, the modes and its refusals, on programs lowered
    on CPU: nothing here captures or runs a Helion call (a call that would take
    the plan is kept by a refusal, or the test stops before the capture)."""

    def test_symbolic_window_is_reported_not_raised(self) -> None:
        # a window that is a graph value: the check reports it before anything
        # compares it
        results = []

        def emitter(call, q, k, v, seq_info):
            arguments = helion_attention_swap._arguments(call, q, k, v, seq_info)
            arguments["window"] = q
            results.append(helion_attention_swap.eligibility(arguments))
            return helion_attention_swap.sdpa_varlen_attention(call, q, k, v, seq_info)

        _lowered(width=DYNAMIC_WIDTH, dynamic=True, device="cpu", attention=emitter)
        self.assertEqual(
            results,
            [helion_attention_swap.Ineligible("a symbolic window, ring or scale")] * 2,
        )

    def test_a_kv_layout_sdpa_varlen_refuses_is_reported(self) -> None:
        # the plan reads a row at seq_info's physical columns times the column
        # stride, as sdpa_varlen does: padded rows are reported, not swapped
        results = []

        def emitter(call, q, k, v, seq_info):
            arguments = helion_attention_swap._arguments(call, q, k, v, seq_info)
            rows, columns, heads, width = k.shape
            for name in ("key", "value"):
                arguments[name] = torch.empty_strided(
                    (rows, columns, heads, width),
                    ((columns + 1) * heads * width, heads * width, width, 1),
                    dtype=k.dtype,
                    device=k.device,
                )
            results.append(helion_attention_swap.eligibility(arguments))
            return helion_attention_swap.sdpa_varlen_attention(call, q, k, v, seq_info)

        _lowered(width=DYNAMIC_WIDTH, dynamic=True, device="cpu", attention=emitter)
        self.assertEqual(
            results,
            [
                helion_attention_swap.Ineligible(
                    "a K and V layout sdpa_varlen refuses: runtime-pitch KV needs "
                    "packed rows without padding"
                )
            ]
            * 2,
        )

    def test_off_builds_no_emitter(self) -> None:
        mode = helion_attention_swap.COMPILE_SPEC_KEY
        manifest = CompileSpec(
            OFFGRAPH_KV_COMPILE_SPEC,
            json.dumps(_manifest_dict(width=DYNAMIC_WIDTH)).encode(),
        )
        for value, emits in ((b"OFF", False), (b"ON", True)):
            passes = CudaBackend.get_custom_passes([manifest, CompileSpec(mode, value)])
            (lowering,) = [p for p in passes if isinstance(p, LowerOffGraphKVPass)]
            finish = [
                p for p in passes if isinstance(p, FinishHelionPrefillAttentionPass)
            ]
            attention = lowering._prefill_attention
            self.assertEqual(attention is not None, emits, value)
            if emits:
                # its finish pass, after the lowering, holds the same emitter
                (finish_pass,) = finish
                self.assertIs(finish_pass.attention, attention)
                self.assertGreater(passes.index(finish_pass), passes.index(lowering))
            else:
                self.assertFalse(finish)
        self.assertIsNone(
            HelionPrefillAttention.from_compile_specs([CompileSpec(mode, b"OFF")])
        )

    def test_an_emitter_that_keeps_sdpa_varlen_lowers_the_same_graph(self) -> None:
        # Without an emitter the lowering is the one before the hook; with one
        # that keeps every call (the export GPU not an SM120 part), traced under
        # the inputs' fake mode, the graph is the same, the quantized stores'
        # functionalized decompositions included.
        nvfp4 = [
            {"layer_id": 0, "policy": "flat", "kv_dtype": "nvfp4"},
            {"layer_id": 1, "policy": "ring", "window": WINDOW},
        ]
        for manifest in (
            {},
            {"max_seqs": 2},
            {"kv_dtype": "q4_gs32_zpf16"},
            {"layers": nvfp4},
            {"layers": nvfp4, "max_seqs": 2, "max_segments": 4},
        ):
            with self.subTest(**{k: str(v) for k, v in manifest.items()}), patch.object(
                helion_attention_swap, "plan_capability", return_value=None
            ):
                programs = []
                for attention in (None, HelionPrefillAttention()):
                    torch.manual_seed(0)
                    programs.append(
                        _lowered_nvfp4(
                            width=DYNAMIC_WIDTH,
                            dynamic=True,
                            device="cpu",
                            attention=attention,
                            **manifest,
                        )
                    )
                without, kept = programs
                self.assertEqual(_code(kept), _code(without))
                self.assertEqual(list(kept.constants), list(without.constants))
                self.assertEqual(
                    kept.graph_signature.input_specs,
                    without.graph_signature.input_specs,
                )

    def test_modes_and_strict_come_from_the_compile_specs(self) -> None:
        mode, strict = (
            helion_attention_swap.COMPILE_SPEC_KEY,
            helion_attention_swap.STRICT_COMPILE_SPEC_KEY,
        )
        with patch.dict(
            os.environ,
            {
                "EXECUTORCH_CUDA_HELION_ATTENTION_MODE": "on",
                helion_attention_swap.STRICT_ENVIRONMENT_VARIABLE: "1",
            },
        ):
            # only the spec sets the mode (the former environment variable
            # does nothing); the strict mode takes the environment without
            # its spec
            self.assertEqual(
                helion_attention_swap.kernel_mode([CompileSpec(mode, b"on")]), "ON"
            )
            self.assertEqual(helion_attention_swap.kernel_mode([]), "OFF")
            self.assertFalse(
                helion_attention_swap.strict_mode([CompileSpec(strict, b"0")])
            )
            self.assertTrue(helion_attention_swap.strict_mode([]))
            manifest = CompileSpec(
                OFFGRAPH_KV_COMPILE_SPEC,
                json.dumps(_manifest_dict(width=DYNAMIC_WIDTH)).encode(),
            )
            self.assertIsNone(HelionPrefillAttention.from_compile_specs([manifest]))
            attention = HelionPrefillAttention.from_compile_specs(
                [manifest, CompileSpec(mode, b"ON")], "linux"
            )
            self.assertEqual(
                (attention.strict, attention.target_platform), (True, "linux")
            )
        with patch.dict(os.environ, clear=True):
            self.assertEqual(helion_attention_swap.kernel_mode([]), "OFF")
            self.assertFalse(helion_attention_swap.strict_mode([]))
            self.assertTrue(
                helion_attention_swap.strict_mode([CompileSpec(strict, b"1")])
            )
            self.assertFalse(
                helion_attention_swap.strict_mode([CompileSpec(strict, b"OFF")])
            )
            self.assertTrue(
                helion_attention_swap.strict_mode([CompileSpec(strict, b"on")])
            )
        with patch.dict(
            os.environ, {helion_attention_swap.STRICT_ENVIRONMENT_VARIABLE: "false"}
        ), self.assertRaisesRegex(ValueError, "Expected ON or OFF"):
            helion_attention_swap.strict_mode([])
        # ON or OFF: the static mode is gone, and its successor's old value
        # too, with no alias
        self.assertEqual(helion_attention_swap.MODES, ("OFF", "ON"))
        for value in (b"DYNAMIC", b"STATIC"):  # old mode
            with self.assertRaisesRegex(ValueError, "Expected one of OFF, ON"):
                helion_attention_swap.kernel_mode([CompileSpec(mode, value)])

    def test_the_mode_is_read_only_with_the_off_graph_kv_cache(self) -> None:
        manifest = CompileSpec(
            OFFGRAPH_KV_COMPILE_SPEC,
            json.dumps(_manifest_dict(width=DYNAMIC_WIDTH)).encode(),
        )
        mode = helion_attention_swap.COMPILE_SPEC_KEY
        # A program without the off-graph KV cache gets no emitter and no
        # finish pass, whatever its specs say, an invalid value included.
        for value in (b"ON", b"", b"DYNAMIC"):
            with self.subTest(value=value):
                specs = [CompileSpec(mode, value)]
                self.assertIsNone(HelionPrefillAttention.from_compile_specs(specs))
                passes = CudaBackend.get_custom_passes(specs)
                self.assertFalse(
                    [
                        p
                        for p in passes
                        if isinstance(p, FinishHelionPrefillAttentionPass)
                    ]
                )
        # With it, an empty value is OFF and an invalid one names OFF and ON.
        for value, emits in ((b"", False), (b" off ", False), (b"on", True)):
            with self.subTest(value=value):
                attention = HelionPrefillAttention.from_compile_specs(
                    [manifest, CompileSpec(mode, value)]
                )
                self.assertEqual(attention is not None, emits)
        with self.assertRaisesRegex(ValueError, "Expected one of OFF, ON"):
            HelionPrefillAttention.from_compile_specs(
                [manifest, CompileSpec(mode, b"DYNAMIC")]
            )

    def test_the_swap_needs_a_supported_gpu_and_a_linux_target(self) -> None:
        before = _lowered(width=DYNAMIC_WIDTH, dynamic=True, device="cpu")
        for device, platform, reason in (
            (None, None, "the export GPU is not one the plan runs on"),
            ((12, 0), "windows", "the target is Windows"),
        ):
            with self.subTest(platform=platform), patch.object(
                helion_attention_swap, "plan_capability", return_value=device
            ):
                attention = HelionPrefillAttention(target_platform=platform)
                program = _lowered(
                    width=DYNAMIC_WIDTH,
                    dynamic=True,
                    device="cpu",
                    attention=attention,
                )
                with self.assertLogs(helion_attention_swap.logger, "INFO") as logs:
                    FinishHelionPrefillAttentionPass(attention)(program)
                self.assertIn(f"{reason}", logs.output[0])
                self.assertIn("every call keeps sdpa_varlen", logs.output[0])
                self.assertFalse(attention.counts)
                self.assertEqual(_code(program), _code(before))
                strict = HelionPrefillAttention(strict=True, target_platform=platform)
                program = _lowered(
                    width=DYNAMIC_WIDTH, dynamic=True, device="cpu", attention=strict
                )
                with self.assertRaisesRegex(RuntimeError, reason):
                    FinishHelionPrefillAttentionPass(strict)(program)
        # SM120 is compute capability 12.0 (not 12.1, a GB10); SM89 is 8.9
        for capability, served in (
            ((12, 0), True),
            ((12, 1), False),
            ((10, 0), True),
            ((10, 3), True),
            ((8, 9), True),
            ((8, 0), False),
        ):
            with patch.object(
                torch.cuda, "is_available", return_value=True
            ), patch.object(
                torch.cuda, "get_device_capability", return_value=capability
            ), patch.object(
                torch.version, "hip", None
            ):
                self.assertEqual(
                    _plan_capability(),
                    capability if served else None,
                    capability,
                )
                # ROCm reports gfx10 GPUs as 10.x and gfx12 ones as 12.x.
                with patch.object(torch.version, "hip", "6.2"):
                    self.assertIsNone(_plan_capability(), capability)

    def test_the_swap_keeps_sdpa_varlen_without_helion_s_plan(self) -> None:
        missing = None  # no module by either name
        no_dsl = ModuleNotFoundError("No module named 'cutlass'", name="cutlass")
        plan = types.SimpleNamespace()
        runtime_length = types.SimpleNamespace(_runtime_length_holds=None)
        for found, reason in (
            (missing, "this Helion is too old"),
            (no_dsl, "which fails to import: No module named 'cutlass'"),
            (plan, "takes the query length at run time"),
            (runtime_length, None),
        ):

            def import_module(name, found=found):
                if found is None:
                    raise ModuleNotFoundError(name=name)
                if isinstance(found, Exception):
                    raise found
                return found

            with patch.object(
                helion_attention_swap.importlib, "import_module", import_module
            ):
                result = _missing_helion_plan()
            if reason is None:
                self.assertIsNone(result, found)
            else:
                self.assertIn(reason, result)
        # the emitter checks before it captures anything, and keeps sdpa_varlen
        # (or raises at the finish, strict)
        before = _lowered(width=DYNAMIC_WIDTH, dynamic=True, device="cpu")
        with patch.object(
            helion_attention_swap, "plan_capability", return_value=(12, 0)
        ), patch.object(
            helion_attention_swap, "missing_helion_plan", return_value=None
        ) as plan_check, patch.object(
            helion_attention_swap,
            "require_cute_export",
            side_effect=RuntimeError("Helion's C export"),
        ) as export_check:
            attention, program = _emitted(
                finish=False, width=DYNAMIC_WIDTH, dynamic=True, device="cpu"
            )
            with self.assertLogs(helion_attention_swap.logger, "WARNING") as logs:
                FinishHelionPrefillAttentionPass(attention)(program)
            self.assertIn(
                "the swaps need Helion's C export; every call keeps sdpa_varlen",
                logs.output[0],
            )
            plan_check.assert_called_once_with(False, (12, 0))
            export_check.assert_called_once_with("The Helion attention swap")
            self.assertEqual(_code(program), _code(before))
            with self.assertRaisesRegex(RuntimeError, "Helion's C export"):
                _emitted(strict=True, width=DYNAMIC_WIDTH, dynamic=True, device="cpu")
        # without the plan, the C export is not checked
        with patch.object(
            helion_attention_swap, "plan_capability", return_value=(12, 0)
        ), patch.object(
            helion_attention_swap, "missing_helion_plan", return_value="the plan"
        ), patch.object(
            helion_attention_swap, "require_cute_export"
        ) as export_check, self.assertLogs(
            helion_attention_swap.logger, "WARNING"
        ) as logs:
            _emitted(width=DYNAMIC_WIDTH, dynamic=True, device="cpu")
        self.assertIn("the swaps need the plan", logs.output[0])
        export_check.assert_not_called()

    def test_plan_devices_by_compute_capability(self) -> None:
        # the plan module names the GPUs it serves (SM120 where it names none)
        plain = types.SimpleNamespace(_runtime_length_holds=None)
        both = types.SimpleNamespace(
            _runtime_length_holds=None, PLAN_CAPABILITIES=((12, 0), (8, 9))
        )
        for module, capability, reason in (
            (plain, (12, 0), None),
            (plain, (8, 9), "compute capability 8.9"),
            (both, (8, 9), None),
            (both, (10, 0), "compute capability 10.0"),
            (both, (10, 3), "compute capability 10.3"),
        ):
            with patch.object(
                helion_attention_swap.importlib,
                "import_module",
                lambda name, module=module: module,
            ):
                result = _missing_helion_plan(capability=capability)
            if reason is None:
                self.assertIsNone(result, capability)
            else:
                self.assertIn(reason, result)
        # The whole swap on a Helion without the export GPU's plan (1.6.5 on SM100
        # and SM103): sdpa_varlen stays, with a warning, or the strict mode fails.
        kwargs = {"width": DYNAMIC_WIDTH, "dynamic": True, "device": "cpu"}
        before = _code(_lowered(**kwargs))
        for capability in ((10, 0), (10, 3)):
            reason = f"compute capability {capability[0]}.{capability[1]}"
            with patch.multiple(
                helion_attention_swap,
                plan_capability=lambda capability=capability: capability,
                missing_helion_plan=_missing_helion_plan,
                _import_first=lambda names: both,
            ):
                with self.assertLogs(helion_attention_swap.logger, "WARNING") as logs:
                    _, program = _emitted(**kwargs)
                self.assertIn(reason, logs.output[0])
                self.assertEqual(_code(program), before)
                with self.assertRaisesRegex(RuntimeError, reason):
                    _emitted(strict=True, **kwargs)
        # SM89's packed storage: test_sm89_serves_the_scratch and
        # test_sm89_keeps_sdpa_varlen_for_the_nvfp4_mode

    def test_kept_calls_are_reported_per_layer(self) -> None:  # noqa: C901
        cell_buffer = LowerOffGraphKVPass._cell_buffer

        def seq_info_shape(declared, declared_dtype=None):
            def cell(self, exported_program, name, shape, dtype, device):
                # an upstream layout change of the seq_info table
                if name == OFFGRAPH_KV_SEQ_INFO_FQN:
                    shape = declared(shape)
                    dtype = declared_dtype or dtype
                return cell_buffer(self, exported_program, name, shape, dtype, device)

            return cell

        width = helion_attention_swap.SEQ_INFO_WIDTH
        wider = seq_info_shape(lambda shape: (shape[0], width + 1))
        with patch.object(LowerOffGraphKVPass, "_cell_buffer", wider):
            attention, program = _emitted(
                finish=False, width=DYNAMIC_WIDTH, dynamic=True, device="cpu"
            )
        self.assertFalse(_swaps(attention))
        kept = _kept(attention)
        self.assertEqual(len(kept), 2)
        for reason in kept:
            self.assertFalse(reason.by_design)
            self.assertIn(
                f"seq_info is torch.int32 [2, {width + 1}], not Int32[S, {width}]",
                reason.reason,
            )
        with self.assertLogs(helion_attention_swap.logger, "WARNING") as logs:
            FinishHelionPrefillAttentionPass(attention)(program)
        output = "\n".join(logs.output)
        # per layer, then the summary of the calls kept for another reason
        for layer in (0, 1):
            self.assertIn(f"layer {layer}: sdpa_varlen: seq_info is", output)
        self.assertIn(
            "2 attention calls keep sdpa_varlen for a reason other than the plan's "
            "design (0 are on the plan)",
            output,
        )
        with patch.object(LowerOffGraphKVPass, "_cell_buffer", wider):
            with self.assertRaisesRegex(
                RuntimeError, rf"seq_info is torch.int32 \[2, {width + 1}\]"
            ):
                _emitted(strict=True, width=DYNAMIC_WIDTH, dynamic=True, device="cpu")
        # every malformed seq_info of a one-sequence program is a layout change,
        # whichever check catches it (never a by-design skip)
        for declared, dtype in (
            ((1, width), None),
            ((3, width), None),
            ((4, 2), None),
            ((8,), None),
            ((2, width), torch.int64),
        ):
            with self.subTest(shape=declared, dtype=dtype), patch.object(
                LowerOffGraphKVPass,
                "_cell_buffer",
                seq_info_shape(lambda shape, d=declared: d, dtype),
            ):
                try:
                    attention, _ = _emitted(
                        finish=False, width=DYNAMIC_WIDTH, dynamic=True, device="cpu"
                    )
                except (RuntimeError, IndexError, ValueError):
                    # the lowering itself cannot read such a table
                    continue
                kept = _kept(attention)
                self.assertEqual(len(kept), 2)
                for reason in kept:
                    self.assertFalse(reason.by_design, reason.reason)
                    self.assertIn("its layout changed", reason.reason)
        # so is a dynamic step whose length is an expression in the program's
        # size, or whose query is not contiguous
        for kwargs in (
            {"dynamic": "derived"},
            {"dynamic": True, "transposed_query": True},
        ):
            attention, _ = _emitted(
                finish=False, width=DYNAMIC_WIDTH, device="cpu", **kwargs
            )
            self.assertEqual([k.by_design for k in _kept(attention)], [False, False])
        # calls the plan is not meant for are by design: a decode-width step, any
        # other static step, a dynamic step that never reaches its route's rows
        for kwargs, reason in (
            ({"width": 64}, "a decode-width step of 64 rows"),
            ({"width": 256}, "a static step of 256 rows"),
            ({"width": 128, "dynamic": True}, "a dynamic step of at most 128 rows"),
        ):
            attention = HelionPrefillAttention(strict=True)
            program = _lowered(device="cpu", attention=attention, **kwargs)
            self.assertTrue(all(k.by_design for k in _kept(attention)), reason)
            self.assertTrue(all(reason in k.reason for k in _kept(attention)))
            # kept by design: no error in the strict mode
            FinishHelionPrefillAttentionPass(attention)(program)
        # by design whatever the step's length: a 65-row static step and a short
        # dynamic step in programs of two sequences, a 260-row static step over
        # a q4 pool, and a dynamic step over q4 pools in a program of two
        # sequences (its sliding layer's ring and its global layer)
        for kwargs in (
            {"width": 65, "max_seqs": 2},
            {"width": 128, "dynamic": True, "max_seqs": 2},
            {"width": 260, "kv_dtype": "q4_gs32_zpf16"},
            {
                "width": DYNAMIC_WIDTH,
                "dynamic": True,
                "kv_dtype": "q4_gs32_zpf16",
                "max_seqs": 2,
                "maximum_capacity": DYNAMIC_CAPACITY,
            },
        ):
            attention, _ = _emitted(finish=False, device="cpu", **kwargs)
            kept = _kept(attention)
            self.assertEqual(len(kept), 2, kwargs)
            self.assertTrue(all(k.by_design for k in kept), [k.reason for k in kept])

    @unittest.skipUnless(importlib.util.find_spec("helion"), "needs Helion")
    def test_kernel_source_reads_seq_info_where_seq_info_py_puts_it(self) -> None:
        # a kernel source that reads kv_end elsewhere than seq_info.py puts it,
        # or two fields from each other's positions: the lowering raises
        from executorch.backends.cuda.helion.kernels import bf16_kv_attention

        source = bf16_kv_attention.bf16_kv_prefill_attention_module_source
        for max_seqs, edit, message in (
            (
                1,
                lambda text: text.replace("seq_info[0, 3]", "seq_info[0, 4]"),
                r"kv_end \(kv_len\) from seq_info\[0, 4\], not seq_info\[0, 3\]",
            ),
            (
                1,
                lambda text: text.replace(
                    "q_len = seq_info[0, 1]", "q_len = seq_info[0, 9]"
                )
                .replace("col = seq_info[0, 2]", "col = seq_info[0, 1]")
                .replace("q_len = seq_info[0, 9]", "q_len = seq_info[0, 2]"),
                r"q_len \(q_len\) from seq_info\[0, 2\], not seq_info\[0, 1\]; "
                r"col \(col\) from seq_info\[0, 1\], not seq_info\[0, 2\]",
            ),
        ):
            with patch.object(
                bf16_kv_attention,
                "bf16_kv_prefill_attention_module_source",
                lambda window, scale, edit=edit: edit(source(window, scale)),
            ), self.assertRaisesRegex(RuntimeError, message):
                _emitted(
                    width=DYNAMIC_WIDTH, dynamic=True, max_seqs=max_seqs, device="cpu"
                )

    @unittest.skipUnless(importlib.util.find_spec("helion"), "needs Helion")
    def test_varlen_source_reads_its_arguments_where_the_swap_passes_them(
        self,
    ) -> None:
        # A program of several sequences takes the varlen source, which must
        # take its position arguments in the order the swap passes seq_info's
        # columns (_VARLEN_VECTORS), read each once at its segment (the row
        # stride at 0) and address a key at row base + slot * stride: a source
        # that reorders them, reads one elsewhere or addresses its keys
        # otherwise is refused.
        from executorch.backends.cuda.helion.kernels import bf16_kv_attention

        source = bf16_kv_attention.bf16_kv_varlen_prefill_attention_module_source
        for edit, message in (
            (
                lambda text: text.replace(
                    "    kv_len: torch.Tensor,\n    kv_base: torch.Tensor,\n",
                    "    kv_base: torch.Tensor,\n    kv_len: torch.Tensor,\n",
                ),
                r"takes \(q, k, v, q_start, q_len, kv_base, kv_len, kv_stride\), "
                r"not \(q, k, v, q_start, q_len, kv_len, kv_base, kv_stride\)",
            ),
            (
                lambda text: text.replace(
                    "stride = kv_stride[0]", "stride = kv_stride[1]"
                ),
                r"reads kv_stride at kv_stride\[1\], not kv_stride\[0\]",
            ),
            (
                lambda text: text.replace("rows_q = q_len[seg]", "rows_q = q_len[0]"),
                r"reads q_len at q_len\[0\], not q_len\[seg\]",
            ),
            (
                lambda text: text.replace(
                    "row = base + slot * stride", "row = slot * stride + base"
                ),
                r"addresses its keys elsewhere than at row base \+ slot \* stride",
            ),
        ):
            with patch.object(
                bf16_kv_attention,
                "bf16_kv_varlen_prefill_attention_module_source",
                lambda window, ring, scale, edit=edit: edit(
                    source(window, ring, scale)
                ),
            ), self.assertRaisesRegex(RuntimeError, message):
                _emitted(width=DYNAMIC_WIDTH, dynamic=True, max_seqs=2, device="cpu")

    @unittest.skipUnless(importlib.util.find_spec("helion"), "needs Helion")
    def test_varlen_source_is_helions(self) -> None:
        # the copy of the varlen spelling is Helion's, formatting aside, at a
        # sliding layer's window and ring and at a global layer's none
        bf16 = importlib.import_module("helion._testing.bf16_kv_attention")
        if not hasattr(bf16, "bf16_kv_varlen_prefill_attention"):
            self.skipTest("needs Helion's varlen spelling")
        from executorch.backends.cuda.helion.kernels import bf16_kv_attention

        for window, ring in ((WINDOW, 4 * WINDOW), (0, 0)):
            ours = bf16_kv_attention.bf16_kv_varlen_prefill_attention_module_source(
                window, ring, SCALE
            )
            theirs = bf16.bf16_kv_prefill_attention_module_source(
                window, SCALE, bf16.bf16_kv_varlen_prefill_attention, ring=ring
            )
            self.assertEqual(ast.dump(ast.parse(ours)), ast.dump(ast.parse(theirs)))

    def test_several_sequences_need_the_varlen_spelling(self) -> None:
        # A Helion whose plan lacks the varlen spelling, or names its position
        # arguments in another order than the swap passes them, serves programs
        # of one sequence only.
        plan_module = types.SimpleNamespace(_runtime_length_holds=None)
        modules = {helion_attention_swap._PLAN_MODULES[-1]: plan_module}
        with patch.object(
            helion_attention_swap.importlib, "import_module", _importer(modules)
        ):
            self.assertIsNone(_missing_helion_plan())
            self.assertIn(
                "several sequences per step",
                _missing_helion_plan(True),
            )
            plan_module._VARLEN_VECTORS = (
                "q_start",
                "q_len",
                "kv_base",
                "kv_len",
                "kv_stride",
            )
            self.assertIn(
                "several sequences per step",
                _missing_helion_plan(True),
            )
            plan_module._VARLEN_VECTORS = helion_attention_swap._VARLEN_VECTORS
            self.assertIsNone(_missing_helion_plan(True))

    def test_a_helion_without_the_varlen_spelling_keeps_sdpa_varlen(self) -> None:
        # A program of two sequences on a Helion without the varlen spelling
        # keeps sdpa_varlen with a warning (non-strict), its graph unchanged, or
        # fails with the emitter's own error (strict).
        plan_module = types.SimpleNamespace(_runtime_length_holds=None)
        with patch.object(
            helion_attention_swap, "_import_first", return_value=plan_module
        ), patch.object(
            helion_attention_swap, "missing_helion_plan", _missing_helion_plan
        ):
            self.assertIn(
                "several sequences per step",
                _missing_helion_plan(segmented=True),
            )
            before = _lowered(
                width=DYNAMIC_WIDTH, dynamic=True, max_seqs=2, device="cpu"
            )
            with patch.object(
                helion_attention_swap, "missing_helion_plan", _missing_helion_plan
            ), patch.object(helion_attention_swap, "require_cute_export"):
                with self.assertLogs(helion_attention_swap.logger, "WARNING") as logs:
                    _, program = _emitted(
                        width=DYNAMIC_WIDTH, dynamic=True, max_seqs=2, device="cpu"
                    )
                self.assertIn("this Helion is too old", logs.output[0])
                self.assertEqual(_code(program), _code(before))
                with self.assertRaisesRegex(RuntimeError, "the strict mode is on"):
                    _emitted(
                        strict=True,
                        width=DYNAMIC_WIDTH,
                        dynamic=True,
                        max_seqs=2,
                        device="cpu",
                    )

    def test_plan_probe_takes_the_new_module_name_first(self) -> None:
        # Helion renames the plan's modules (no aliases):
        # bf16_kv_attention_sm120 -> bf16_kv_attention. The probe takes the new
        # name, else the SM120 one.
        new_plan, old_plan = helion_attention_swap._PLAN_MODULES
        self.assertEqual(new_plan, "helion._compiler.cute.bf16_kv_attention")
        self.assertEqual(old_plan, "helion._compiler.cute.bf16_kv_attention_sm120")
        plan = types.SimpleNamespace(
            _runtime_length_holds=None,
            _VARLEN_VECTORS=helion_attention_swap._VARLEN_VECTORS,
        )
        for names, found in (
            ((new_plan,), True),  # a Helion with the new names
            ((old_plan,), True),  # a Helion before it
            ((), False),
        ):
            modules = {name: plan for name in names}
            imported = []
            with patch.object(
                helion_attention_swap.importlib,
                "import_module",
                _importer(modules, imported),
            ):
                result = _missing_helion_plan(True)
            self.assertEqual(result is None, found, (names, result))
            # the new name first; the SM120 one only when the new one is absent
            self.assertEqual(imported[0], new_plan)
            self.assertEqual(old_plan in imported, new_plan not in names)
        # both names: the new module serves
        modules = {
            new_plan: plan,
            old_plan: types.SimpleNamespace(),
        }
        with patch.object(
            helion_attention_swap.importlib, "import_module", _importer(modules)
        ):
            self.assertIsNone(_missing_helion_plan(True))

    def test_nvfp4_plan_probe_takes_the_new_module_name_first(self) -> None:
        # Helion renames the NVFP4 mode's module and probe (no
        # aliases): nvfp4_pool_attention_sm120 -> nvfp4_pool_attention,
        # plan_nvfp4_pool_attention_sm120 -> plan_nvfp4_pool_attention.
        (new_nvfp4, new_probe), (old_nvfp4, old_probe) = (
            helion_attention_swap._NVFP4_PLANS
        )
        self.assertEqual(
            (new_nvfp4, new_probe),
            ("helion._compiler.cute.nvfp4_pool_attention", "plan_nvfp4_pool_attention"),
        )
        self.assertEqual(
            (old_nvfp4, old_probe),
            (
                "helion._compiler.cute.nvfp4_pool_attention_sm120",
                "plan_nvfp4_pool_attention_sm120",
            ),
        )
        for modules, found in (
            ({new_nvfp4: types.SimpleNamespace(**{new_probe: None})}, True),
            ({old_nvfp4: types.SimpleNamespace(**{old_probe: None})}, True),
            # a module without its own name's probe is not the NVFP4 mode
            ({new_nvfp4: types.SimpleNamespace(**{old_probe: None})}, False),
            ({}, False),
        ):
            with patch.object(
                helion_attention_swap.importlib, "import_module", _importer(modules)
            ):
                result = helion_attention_swap.missing_nvfp4_plan()
            self.assertEqual(result is None, found, (list(modules), result))
            if not found:
                self.assertIn("this Helion is too old", result)
        no_dsl = ModuleNotFoundError("No module named 'cutlass'", name="cutlass")

        def broken(name):
            raise no_dsl

        with patch.object(helion_attention_swap.importlib, "import_module", broken):
            self.assertIn(
                "fails to import: No module named 'cutlass'",
                helion_attention_swap.missing_nvfp4_plan(),
            )

    @unittest.skipUnless(importlib.util.find_spec("helion"), "needs Helion")
    def test_sm100_schedule_is_cached_per_architecture(self) -> None:
        for capability, packed, keys in (
            ((10, 0), False, 48),
            ((10, 0), True, 32),
            ((10, 3), False, 48),
            ((10, 3), True, 32),
        ):
            with patch.object(
                helion_attention_swap, "plan_capability", return_value=capability
            ):
                kernel, ranges = helion_attention_swap.dynamic_attention_kernel(
                    0, SCALE, 5, 4096, segmented=True, nvfp4=packed
                )
            self.assertEqual(ranges, ((5, None),))
            config = kernel.configs[0].config
            self.assertEqual(config["cute_bf16_kv_attn_bn"], keys)
            self.assertEqual(config["cute_bf16_kv_attn_ctas"], 3)
            with patch.object(
                helion_attention_swap, "plan_capability", return_value=(12, 0)
            ):
                other, _ = helion_attention_swap.dynamic_attention_kernel(
                    0, SCALE, 5, 4096, segmented=True, nvfp4=packed
                )
            self.assertIsNot(kernel, other)

    @unittest.skipUnless(importlib.util.find_spec("helion"), "needs Helion")
    @patch.object(helion_attention_swap, "plan_capability", return_value=(12, 0))
    def test_kernel_configs_by_range_of_t(self, _capability) -> None:
        # One config per range of T_RANGE_CONFIGS that meets the program's
        # bounds, the first range starting at its lowest T.
        kernel, ranges = helion_attention_swap.dynamic_attention_kernel(
            WINDOW, SCALE, 5, 4096
        )
        self.assertEqual(ranges, ((5, 1023), (1024, None)))
        self.assertEqual(
            [c.config["cute_bf16_kv_attn_bn"] for c in kernel.configs], [48, 16]
        )
        kernel, ranges = helion_attention_swap.dynamic_attention_kernel(
            0, SCALE, 1100, 4096
        )
        self.assertEqual(ranges, ((1100, None),))
        self.assertEqual(
            [c.config["cute_bf16_kv_attn_rev"] for c in kernel.configs], [True]
        )


class ScratchChoiceTest(unittest.TestCase):
    """The emitter's whole-pool scratch for a global layer's q4 pool, on CPU
    (meta tensors)."""

    def test_q4_global_scratch_holds_the_pool_up_to_its_limit(self) -> None:
        def pool(rows):
            return torch.empty(
                (rows, 1, N_KV_HEADS, 80), dtype=torch.uint8, device="meta"
            )

        refusal = helion_attention_swap._whole_pool_refusal
        # within sdpa_varlen's rows, a 1M-row pool (1 GiB of K + V) and a 2M-row
        # pool (2 GiB) within the limit
        for rows in (1000, SCRATCH_ROWS, LARGE_CAPACITY, 2 * LARGE_CAPACITY):
            self.assertIsNone(refusal(pool(rows)), rows)
        # past it: a 4M-token export's pool keeps sdpa_varlen
        self.assertEqual(
            refusal(pool(4 * LARGE_CAPACITY)),
            "needs 4096 MiB of BF16 scratch, past the 2048 MiB the swap allocates",
        )
        # a pool within sdpa_varlen's own rows keeps its whole scratch, even past
        # a lower limit (64 MiB over 32)
        with patch.object(helion_attention_swap, "SCRATCH_MAX_BYTES", 32 << 20):
            self.assertIsNone(refusal(pool(SCRATCH_ROWS // 2)))
            self.assertIsNotNone(refusal(pool(SCRATCH_ROWS + 1)))


class CondOperandLayoutTest(unittest.TestCase):
    """The emitter's torch.cond operands keep the layout its branches were
    lowered for, through AOTInductor (CPU, no GPU needed). Inductor lowers a
    branch for its operands' fakes but realizes an operand in its producer's
    preferred layout: here a query normed over D and transposed with
    ``transpose_copy`` (contiguous fake, as in an edge program's NoPE layer),
    which a fused norm kernel writes in ``[T, H, D]`` order. The cond is traced
    and spliced as the off-graph KV lowering splices its decomposition; without
    the emitter's pin (``_pinned``) the branch reads the query as ``[H, T,
    D]``."""

    def test_pinned_cond_operand_matches_eager_through_aoti(self) -> None:
        # In a fresh process: LibTorch's AOTInductor runtime and the
        # aoti_torch_* symbols other tests load into this one (the ExecuTorch
        # CUDA shims, the shim tests' stubs) would collide.
        with tempfile.TemporaryDirectory() as directory:
            result_path = os.path.join(directory, "result.pt")
            process = multiprocessing.get_context("spawn").Process(
                target=_aoti_cond_check, args=(result_path,)
            )
            process.start()
            process.join()
            self.assertEqual(process.exitcode, 0, "the AOTInductor check failed")
            result = torch.load(result_path, weights_only=False)
        pinned, unpinned = result["results"][True], result["results"][False]
        self.assertEqual((pinned["pinned"], unpinned["pinned"]), ([True], [False]))
        for actual, expected in zip(pinned["actual"], result["expected"]):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        # the control: without the pin the branches read the operand in another
        # order, so the match above is the pin's
        self.assertFalse(
            all(
                torch.allclose(actual, expected, rtol=1e-5, atol=1e-5)
                for actual, expected in zip(unpinned["actual"], result["expected"])
            ),
            "the unpinned cond matches eager too: this toolchain realizes the "
            "operand in the branches' layout, so the test no longer checks the pin",
        )


@unittest.skipUnless(importlib.util.find_spec("helion"), "needs Helion")
class HelionAttentionEmitterGraphTest(_GivenPlan):
    """What the emitter traces into the lowered graph, on CPU: the capture, the
    one step that needs a GPU, is stood in for (``_captured_stub``)."""

    def setUp(self) -> None:
        super().setUp()
        patcher = patch.object(
            helion_attention_swap, "capture_helion_call", _captured_stub
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _first_rows(self, program) -> list:
        """Each root torch.cond's predicate, ``T >= min_query``: the rows."""
        rows = []
        for cond in _conds(program):
            predicate = cond.args[0]
            self.assertIn("ge", str(predicate.target))
            rows.append(predicate.args[1])
        return sorted(rows)

    def test_routes_set_each_layer_kinds_cond(self) -> None:
        # ROUTES: the torch.cond's first row per layer kind
        attention, program = _emitted(
            width=DYNAMIC_WIDTH,
            dynamic=True,
            maximum_capacity=DYNAMIC_CAPACITY,
            device="cpu",
        )
        sliding, global_ = (
            helion_attention_swap.ROUTES[k] for k in ("sliding", "global")
        )
        self.assertEqual(
            self._first_rows(program), sorted([sliding.min_query, global_.min_query])
        )
        self.assertEqual(
            [(d.layer_id, d.swap.kind) for d in attention.decisions],
            [(0, "global"), (1, "sliding")],
        )
        # steps that never reach the global route's rows keep its layer by
        # design (the sliding layer takes the plan): the strict mode passes
        attention, _ = _emitted(
            strict=True,
            width=global_.min_query - 8,
            dynamic=True,
            maximum_capacity=DYNAMIC_CAPACITY,
            device="cpu",
        )
        self.assertEqual([s.kind for s in _swaps(attention)], ["sliding"])
        (kept,) = _kept(attention)
        self.assertTrue(kept.by_design)
        self.assertIn(f"never the {global_.min_query}", kept.reason)

    def test_segmented_global_calls_split_at_their_routes_rows(self) -> None:
        # ROUTES' short_segment_rows: in a program of several sequences a global
        # layer's Helion branch keeps sdpa_varlen for its segments of fewer
        # rows (the branch's lt on q_len); a sliding layer's has no split
        attention, program = _emitted(
            width=DYNAMIC_WIDTH,
            dynamic=True,
            max_seqs=2,
            maximum_capacity=DYNAMIC_CAPACITY,
            device="cpu",
        )
        self.assertEqual([s.segmented for s in _swaps(attention)], [True, True])
        splits = {}
        for cond in _conds(program):
            branch = getattr(program.graph_module, cond.args[1].target)
            splits[cond.args[0].args[1]] = [
                n.args[1]
                for n in branch.graph.nodes
                if n.target is torch.ops.aten.lt.Scalar
            ]
            # the split's sdpa_varlen sits beside the Helion call
            calls = _branch_targets(program, cond, 0)
            self.assertEqual(
                calls.count(SDPA_VARLEN), 1 if splits[cond.args[0].args[1]] else 0
            )
        sliding, global_ = (
            helion_attention_swap.ROUTES[k] for k in ("sliding", "global")
        )
        self.assertEqual(
            splits,
            {sliding.min_query: [], global_.min_query: [global_.short_segment_rows]},
        )

    def test_programs_of_several_sequences_take_the_varlen_spelling(self) -> None:
        # BF16 storage in a program of two or 16 sequences: both calls on the
        # plan, with the source's varlen spelling; one sequence keeps the
        # one-segment spelling
        for max_seqs, segmented in ((1, False), (2, True), (16, True)):
            attention, _ = _emitted(
                strict=True,
                width=DYNAMIC_WIDTH,
                dynamic=True,
                max_seqs=max_seqs,
                device="cpu",
            )
            self.assertEqual(
                [s.segmented for s in _swaps(attention)], [segmented] * 2, max_seqs
            )
            self.assertFalse(_kept(attention))

    def test_programs_of_several_sequences_pass_views_of_the_storage_and_seq_info(
        self,
    ) -> None:
        # the varlen spelling's arguments are views, with no copy: K and V as
        # flat rows of the storage, seq_info's columns at seq_info.py's
        # positions and the columns field of its first row (the cache's
        # physical columns) as the row stride, all of the torch.cond's own
        # operands
        attention, program = _emitted(
            width=DYNAMIC_WIDTH,
            dynamic=True,
            max_seqs=2,
            maximum_capacity=DYNAMIC_CAPACITY,
            device="cpu",
        )
        self.assertEqual([s.segmented for s in _swaps(attention)], [True, True])
        self.assertEqual(_cond_operands_pinned(self, program), 2)
        positions = [p for _, p in helion_attention_swap._VARLEN_FIELDS]
        self.assertEqual(
            positions,
            [
                helion_attention_swap.SEQ_INFO_Q_START,
                helion_attention_swap.SEQ_INFO_Q_LEN,
                helion_attention_swap.SEQ_INFO_KV_END,
                helion_attention_swap.SEQ_INFO_COL,
            ],
        )
        columns = helion_attention_swap.SEQ_INFO_COLUMNS
        for cond in _conds(program):
            branch = getattr(program.graph_module, cond.args[1].target)
            _, k, v, table, *_ = [
                n for n in branch.graph.nodes if n.op == "placeholder"
            ]
            (call,) = [
                n for n in branch.graph.nodes if str(n.target) in HELION_HOP_NAMES
            ]
            tensors = call.kwargs["tensor_args"]
            self.assertEqual(
                tuple(tensors), ("q", "k", "v", *helion_attention_swap._VARLEN_VECTORS)
            )
            _, kf, vf, *fields, stride = tensors.values()
            for flat, storage in ((kf, k), (vf, v)):
                self.assertEqual(_target_name(flat), "aten.view.default")
                self.assertIs(flat.args[0], storage)
            for field, position in zip(fields, positions):
                if field.args[0] is not table:
                    # the global layer's q_len: its short segments' 0
                    self.assertEqual(position, helion_attention_swap.SEQ_INFO_Q_LEN)
                    self.assertEqual(_target_name(field), "aten.where.self")
                    continue
                self.assertEqual(_target_name(field), "aten.select.int")
                self.assertEqual(field.args, (table, 1, position))
            self.assertEqual(_target_name(stride), "aten.slice.Tensor")
            row = stride.args[0]
            self.assertEqual(_target_name(row), "aten.select.int")
            self.assertEqual(row.args, (table, 0, 0))
            self.assertEqual(stride.args[1:], (0, columns, columns + 1))
            # the query's copy, K and V start their allocations; K and V are
            # the storage, which the call reads only
            names = list(tensors.values())
            self.assertEqual(
                call.meta[ALIGNED_OPERANDS_META], {n.name for n in names[:3]}
            )
            self.assertEqual(
                call.meta[DISJOINT_OPERANDS_META], {n.name for n in names[1:3]}
            )

    def test_chained_calls_are_swapped(self) -> None:
        # the second call's query is the first one's output: its torch.cond's
        # query is the first torch.cond's output
        attention, program = _emitted(
            device="cpu",
            width=DYNAMIC_WIDTH,
            dynamic=True,
            module=_Chained,
            maximum_capacity=DYNAMIC_CAPACITY,
        )
        program.graph_module.graph.lint()
        self.assertEqual(dict(attention.counts), {"global": 1, "sliding": 1})
        self.assertNotIn(SDPA_VARLEN, _root_targets(program))
        self.assertEqual(_cond_operands_pinned(self, program), 2)
        first, second = _conds(program)
        query = second.args[3][0].args[0]
        while query.op == "call_function" and query.target is not first.target:
            if query is first or (query.args and query.args[0] is first):
                break
            query = query.args[0]
        self.assertTrue(query is first or query.args[0] is first)

    def test_swapped_outputs_keep_the_signature_valid(self) -> None:
        # the model returns both layers' attention outputs: the program's output
        # specs name the torch.conds' outputs, and the program validates
        attention, program = _emitted(device="cpu", width=DYNAMIC_WIDTH, dynamic=True)
        self.assertEqual(sum(attention.counts.values()), 2)
        names = {n.name for n in program.graph_module.graph.nodes}
        for spec in program.graph_signature.output_specs:
            self.assertIn(spec.arg.name, names)
        _verify_exported_program_signature(program)

    def test_strict_mode_passes_a_method_without_attention(self) -> None:
        # a method with no attention the off-graph KV cache lowers (a vision
        # encoder, embeddings) has no call to refuse, in the strict mode too
        program = to_edge(
            torch.export.export(_NoAttention(), (torch.randn(4, 8),)),
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        ).exported_program()
        for strict in (True, False):
            FinishHelionPrefillAttentionPass(HelionPrefillAttention(strict=strict))(
                program
            )

    def test_static_steps_keep_sdpa_varlen(self) -> None:
        for name, width in (
            ("a decode-sized static step", 64),
            ("a static step below 256 rows", 128),
            ("a static step of 256 rows", 256),
        ):
            # kept by design: no error in the strict mode
            attention, program = _emitted(strict=True, width=width, device="cpu")
            self.assertFalse(attention.counts, name)
            self.assertEqual(_root_targets(program).count(SDPA_VARLEN), 2, name)
            self.assertFalse(_conds(program), name)

    def test_dynamic_prefill_calls_are_swapped(self) -> None:
        attention, program = _emitted(device="cpu", width=DYNAMIC_WIDTH, dynamic=True)
        self.assertGreater(_cond_operands_pinned(self, program), 0)
        self.assertEqual(dict(attention.counts), {"global": 1, "sliding": 1})
        self.assertNotIn(SDPA_VARLEN, _root_targets(program))
        # one copy of the plan's seq_info fields for the forward's calls when
        # seq_info carries more (the runtime's columns), none otherwise
        self.assertEqual(
            _root_targets(program).count("aten.index_select.default"),
            1 if WIDER_SEQ_INFO else 0,
        )
        conds = _conds(program)
        self.assertEqual(len(conds), 2)
        for cond in conds:
            helion_branch = getattr(program.graph_module, cond.args[1].target)
            calls = [
                n
                for n in helion_branch.graph.nodes
                if str(n.target) in HELION_HOP_NAMES
            ]
            self.assertEqual(len(calls), 1)
            # the query's copy and the two storage views start their allocations
            self.assertEqual(len(calls[0].meta[ALIGNED_OPERANDS_META]), 3)
            # K and V, the storage views, are disjoint: no other operand lies
            # in their rows (the query's copy is not named)
            tensors = calls[0].kwargs["tensor_args"]
            names = list(tensors)
            self.assertEqual(
                calls[0].meta[DISJOINT_OPERANDS_META],
                frozenset(tensors[name].name for name in names[1:3]),
            )
            self.assertNotIn(
                tensors[names[0]].name, calls[0].meta[DISJOINT_OPERANDS_META]
            )
            # T in [2, 512]: one range, at the config of T <= 1023
            self.assertEqual(calls[0].meta[M_RANGES_META], ((2, None),))
            self.assertIn(SDPA_VARLEN, _branch_targets(program, cond, 1))
        # a dynamic step that never reaches 256 tokens keeps sdpa_varlen, and
        # so do one whose length is an expression in the program's size and one
        # whose query is not contiguous (the branches would return different
        # layouts)
        for name, kwargs in (
            ("up to 128 tokens", {"width": 128, "dynamic": True}),
            ("T = 2 * s", {"width": DYNAMIC_WIDTH, "dynamic": "derived"}),
            (
                "a query that is not contiguous",
                {"width": DYNAMIC_WIDTH, "dynamic": True, "transposed_query": True},
            ),
        ):
            attention, program = _emitted(device="cpu", **kwargs)
            self.assertFalse(attention.counts, name)
            self.assertEqual(_root_targets(program).count(SDPA_VARLEN), 2, name)

    def test_q4_global_calls_are_swapped(self) -> None:
        # the sliding layer's q4 ring keeps sdpa_varlen, by design: the strict
        # mode passes
        attention, program = _emitted(
            strict=True,
            device="cpu",
            width=DYNAMIC_WIDTH,
            dynamic=True,
            kv_dtype="q4_gs32_zpf16",
        )
        (kept,) = _kept(attention)
        self.assertTrue(kept.by_design)
        self.assertIn("a sliding layer's q4_gs32_zpf16 ring", kept.reason)
        self.assertEqual(dict(attention.counts), {"global_q4": 1})
        (cond,) = _conds(program)
        helion_branch = _branch_targets(program, cond, 0)
        self.assertEqual(helion_branch.count("triton.kv_scratch.default"), 1)
        # the decode runs in the Helion branch only
        self.assertNotIn("triton.kv_scratch.default", _root_targets(program))

    def test_nvfp4_global_calls_are_swapped(self) -> None:
        # a global layer's NVFP4 storage in a program of one sequence runs on the
        # plan over the BF16 scratch kv_scratch decodes, in the Helion branch
        # only; the sliding layer's NVFP4 ring keeps sdpa_varlen, by design
        attention, program = _emitted_nvfp4(
            strict=True,
            device="cpu",
            width=DYNAMIC_WIDTH,
            dynamic=True,
            kv_dtype="nvfp4",
        )
        (kept,) = _kept(attention)
        self.assertTrue(kept.by_design)
        self.assertIn("a sliding layer's nvfp4 ring", kept.reason)
        self.assertEqual(dict(attention.counts), {"global_nvfp4": 1})
        (cond,) = _conds(program)
        branch = getattr(program.graph_module, cond.args[1].target)
        (decode,) = [
            n
            for n in branch.graph.nodes
            if n.op == "call_function"
            and _target_name(n) == "triton.kv_scratch.default"
        ]
        # the scratch decodes the NVFP4 rows (kv_format 3)
        self.assertIn(3, list(decode.args) + list(decode.kwargs.values()))
        self.assertNotIn("triton.kv_scratch.default", _root_targets(program))

    def test_nvfp4_global_with_bf16_sliding_layers_are_swapped(self) -> None:
        # the NVFP4 export's layout: the global layer stores NVFP4, the sliding
        # layer a BF16 ring; both take the plan in a program of one sequence
        attention, program = _emitted_nvfp4(
            strict=True,
            device="cpu",
            width=DYNAMIC_WIDTH,
            dynamic=True,
            layers=[
                {"layer_id": 0, "policy": "flat", "kv_dtype": "nvfp4"},
                {"layer_id": 1, "policy": "ring", "window": WINDOW},
            ],
        )
        self.assertFalse(_kept(attention))
        self.assertEqual(dict(attention.counts), {"global_nvfp4": 1, "sliding": 1})
        self.assertNotIn(SDPA_VARLEN, _root_targets(program))

    def _nvfp4_two_sequences(self, **kwargs):
        return _emitted_nvfp4(
            device="cpu",
            width=DYNAMIC_WIDTH,
            dynamic=True,
            max_seqs=2,
            max_segments=4,
            layers=[
                {"layer_id": 0, "policy": "flat", "kv_dtype": "nvfp4"},
                {"layer_id": 1, "policy": "ring", "window": WINDOW},
            ],
            **kwargs,
        )

    def test_sm89_serves_the_scratch(self) -> None:
        # on SM89 a global layer's q4_gs32_zpf16 storage takes the plan over the
        # BF16 scratch (_SCRATCH_DEVICES)
        with patch.object(
            helion_attention_swap, "plan_capability", return_value=(8, 9)
        ):
            # steps of up to 1024 rows reach an SM89 global layer's 513
            attention, _ = _emitted(
                width=1024,
                dynamic=True,
                kv_dtype="q4_gs32_zpf16",
                maximum_capacity=4096,
                device="cpu",
            )
        self.assertIn("global_q4", attention.counts)

    def test_sm89_keeps_sdpa_varlen_for_the_nvfp4_mode(self) -> None:
        # on SM89 a multi-sequence global layer's NVFP4 storage keeps
        # sdpa_varlen, by design: the plan's NVFP4 mode decodes with an sm_100
        # instruction (_PACKED_DEVICES)
        with patch.object(
            helion_attention_swap, "plan_capability", return_value=(8, 9)
        ), patch.object(helion_attention_swap, "missing_nvfp4_plan", return_value=None):
            attention, _ = self._nvfp4_two_sequences(strict=True)
        (kept,) = [k for k in _kept(attention) if "packed" in k.reason]
        self.assertTrue(kept.by_design)
        self.assertIn("packed storage on compute capability 8.9", kept.reason)
        self.assertFalse([s for s in _swaps(attention) if s.nvfp4])

    def test_sm89_takes_its_own_routes(self) -> None:
        # an SM89 export GPU routes a sliding layer from 257 rows and a global
        # layer from 513 (ROUTES_SM89), the NVFP4 mode as elsewhere; another
        # GPU takes ROUTES
        swap = helion_attention_swap
        for device, sliding, global_ in (
            ((8, 9), swap.ROUTES_SM89["sliding"], swap.ROUTES_SM89["global"]),
            ((12, 0), swap.ROUTES["sliding"], swap.ROUTES["global"]),
            (None, swap.ROUTES["sliding"], swap.ROUTES["global"]),
        ):
            with self.subTest(device=device), patch.object(
                swap, "plan_capability", return_value=device
            ):
                self.assertEqual(swap.route(2048), sliding)
                self.assertEqual(swap.route(0), global_)
                self.assertEqual(swap.route(0, True), swap.ROUTES["global_nvfp4"])
        self.assertEqual(
            (
                swap.ROUTES_SM89["sliding"].min_query,
                swap.ROUTES_SM89["global"].min_query,
            ),
            (257, 513),
        )
        # the conds of an SM89 program read those rows (steps of up to 1024 rows
        # reach both)
        with patch.object(swap, "plan_capability", return_value=(8, 9)):
            _, program = _emitted(
                width=1024, dynamic=True, maximum_capacity=4096, device="cpu"
            )
        self.assertEqual(self._first_rows(program), [257, 513])

    def test_nvfp4_global_layer_of_several_sequences_reads_its_storage(self) -> None:
        # in a program of two sequences the global layer's NVFP4 storage runs on
        # the plan's NVFP4 mode, which reads the packed storage itself (no
        # kv_scratch; its route has no short-segment fallback)
        with patch.object(
            helion_attention_swap, "missing_nvfp4_plan", return_value=None
        ):
            attention, program = self._nvfp4_two_sequences(strict=True)
        self.assertFalse(_kept(attention))
        (one,) = [s for s in _swaps(attention) if s.nvfp4]
        self.assertEqual(one.kind, "global_nvfp4_fused")
        self.assertTrue(one.segmented)
        self.assertEqual(one.short_segment_rows, 0)
        self.assertEqual(one.route, helion_attention_swap.ROUTES["global_nvfp4"])
        for cond in _conds(program):
            if cond.args[0].args[
                1
            ] == one.route.min_query and "triton.kv_scratch.default" in _branch_targets(
                program, cond, 0
            ):
                self.fail("the NVFP4 mode decodes no scratch")
            # the store's functionalized trace spells the branch's views as
            # copies, which the finish pass spells as views again
            branch = getattr(program.graph_module, cond.args[1].target)
            for call in branch.graph.nodes:
                if str(call.target) not in HELION_HOP_NAMES:
                    continue
                _, *viewed = call.kwargs["tensor_args"].values()
                for node in viewed:
                    while node.op != "placeholder":
                        self.assertIn(
                            _target_name(node),
                            (
                                "aten.view.default",
                                "aten.select.int",
                                "aten.slice.Tensor",
                            ),
                        )
                        node = node.args[0]

    def test_nvfp4_global_layer_of_several_sequences_without_the_mode(self) -> None:
        # a Helion without the NVFP4 mode: the call keeps sdpa_varlen, reported as
        # a call the emitter should have put on the plan (strict: an error)
        with patch.object(
            helion_attention_swap, "missing_nvfp4_plan", return_value="the NVFP4 plan"
        ) as plan:
            attention, _ = self._nvfp4_two_sequences(finish=False)
            # the probe checks the export GPU's capability, not a default
            plan.assert_called_with(attention.environment()[0])
            (kept,) = _kept(attention)
            self.assertFalse(kept.by_design)
            self.assertIn(
                "a global layer's NVFP4 storage in a program of several sequences "
                "needs the NVFP4 plan",
                kept.reason,
            )
            with self.assertRaises(RuntimeError):
                self._nvfp4_two_sequences(strict=True)

    def test_nvfp4_global_layer_off_the_packed_devices_is_kept_by_design(self) -> None:
        # an export GPU the plan runs on but its packed paths do not (a
        # stand-in 8.9): the call keeps sdpa_varlen by design, so the strict
        # mode passes, and the NVFP4 mode is not probed
        with patch.object(
            helion_attention_swap, "_PLAN_DEVICES", ((12, 0), (8, 9))
        ), patch.object(
            helion_attention_swap, "plan_capability", return_value=(8, 9)
        ), patch.object(
            helion_attention_swap, "missing_nvfp4_plan"
        ) as plan:
            attention, _ = self._nvfp4_two_sequences(strict=True)
        plan.assert_not_called()
        kept = [k for k in _kept(attention) if "packed storage" in k.reason]
        self.assertTrue(kept)
        self.assertTrue(all(k.by_design for k in kept))

    def test_offset_nvfp4_storage_off_the_packed_devices_is_kept_by_design(
        self,
    ) -> None:
        # off the packed devices the call keeps sdpa_varlen by design before
        # any other check of its NVFP4 storage: storage views that do not start
        # at their allocation (from their second row) too, so the strict mode
        # passes
        decide = HelionPrefillAttention.decide

        def from_the_second_row(attention, call, q, k, v, seq_info):
            if call.kv_dtype == "nvfp4":
                k, v = k[1:], v[1:]
            return decide(attention, call, q, k, v, seq_info)

        with patch.object(
            helion_attention_swap, "_PLAN_DEVICES", ((12, 0), (8, 9))
        ), patch.object(
            helion_attention_swap, "plan_capability", return_value=(8, 9)
        ), patch.object(
            HelionPrefillAttention, "decide", from_the_second_row
        ):
            attention, _ = self._nvfp4_two_sequences(strict=True)
        kept = _kept(attention)
        self.assertTrue([k for k in kept if "packed storage" in k.reason])
        self.assertTrue(all(k.by_design for k in kept), kept)

    def test_packed_global_pool_past_the_scratch_limit_keeps_sdpa_varlen(self) -> None:
        # a pool whose whole-pool scratch would pass the limit (here 128 MiB,
        # for a 1M-row pool's 1 GiB) keeps sdpa_varlen, decided at export: by
        # design, so the strict mode passes, and no scratch is ever allocated
        for kv_dtype, emitted in (
            ("q4_gs32_zpf16", _emitted),
            ("nvfp4", _emitted_nvfp4),
        ):
            with patch.object(
                helion_attention_swap, "SCRATCH_MAX_BYTES", 1 << 27
            ), self.assertLogs(helion_attention_swap.logger, "INFO") as logs:
                attention, program = emitted(
                    device="cpu",
                    width=DYNAMIC_WIDTH,
                    dynamic=True,
                    kv_dtype=kv_dtype,
                    maximum_capacity=LARGE_CAPACITY,
                )
            self.assertFalse(_swaps(attention))
            self.assertTrue(all(k.by_design for k in _kept(attention)))
            self.assertIn(
                f"a {kv_dtype} pool of {LARGE_CAPACITY} rows whose scratch needs "
                "1024 MiB of BF16 scratch, past the 128 MiB the swap allocates",
                "\n".join(logs.output),
            )
            self.assertEqual(_root_targets(program).count(SDPA_VARLEN), 2)
            self.assertNotIn("triton.kv_scratch.default", _targets(program))


def _native_skip() -> str | None:
    """Why the native tests skip here, or None. Every supported Helion has
    SM120's plans, so there the tests run, and fail on one that lost them."""
    capability = _plan_capability()
    if (
        capability not in ((10, 0), (10, 3), (12, 0))
        or importlib.util.find_spec("helion") is None
    ):
        return "needs an SM100, SM103 or SM120 GPU and Helion"
    if capability == (12, 0):
        return None
    return _missing_helion_plan(
        segmented=True, capability=capability
    ) or helion_attention_swap.missing_nvfp4_plan(capability)


@unittest.skipIf(_native_skip() is not None, f"{_native_skip()}")
class HelionAttentionSwapTest(unittest.TestCase):
    def test_chained_calls_match_sdpa_varlen(self) -> None:
        # The second call's query is the first swapped call's output: once
        # LowerHelionPass exported the launches, the swapped program matches the
        # unswapped one.
        self._check_dynamic_steps(module=_Chained)

    def test_scratch_rows_past_the_history_are_never_read(self) -> None:
        # kv_scratch leaves the scratch's rows past the history unwritten: the
        # plan's output is the same whatever they hold
        torch.manual_seed(5)
        rows, t, history = 1024, WIDTH, 600
        q = torch.randn(N_Q_HEADS, t, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        k, v = (
            torch.randn(
                rows, 1, N_KV_HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16
            )
            for _ in range(2)
        )
        seq_info = torch.tensor(
            [[0, t, 0, history], [0, 0, 0, 0]], device="cuda", dtype=torch.int32
        )
        kernel, _ = helion_attention_swap.dynamic_attention_kernel(0, SCALE, 2, t)
        clean = kernel(q, k, v, seq_info)
        for x in (k, v):
            x[history:] = float("nan")
        self.assertTrue(torch.equal(kernel(q, k, v, seq_info), clean))

    def test_capture_keeps_the_program_kernel_side_table(self) -> None:
        """The capture's nested strict export resets Dynamo; every kernel and
        constant-arguments index the program's triton_kernel_wrapper nodes name
        still resolves to the same entry after the swap."""
        from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table

        edge = _edge(width=DYNAMIC_WIDTH, dynamic=True, module=_FlatAndRingThenTriton)
        wrappers = [
            n
            for n in edge.graph_module.graph.nodes
            if "triton_kernel_wrapper" in str(n.target)
        ]
        self.assertTrue(wrappers)
        kernels = {
            n.kwargs["kernel_idx"]: kernel_side_table.get_kernel(n.kwargs["kernel_idx"])
            for n in wrappers
        }
        constant_args = {
            n.kwargs["constant_args_idx"]: kernel_side_table.get_constant_args(
                n.kwargs["constant_args_idx"]
            )
            for n in wrappers
        }
        # a fresh emitter, so the capture and its nested strict export run
        swap = HelionPrefillAttention()
        program = LowerOffGraphKVPass(
            _manifest(width=DYNAMIC_WIDTH, maximum_capacity=DYNAMIC_CAPACITY), swap
        )(edge)
        FinishHelionPrefillAttentionPass(swap)(program)
        self.assertEqual(dict(swap.counts), {"global": 1, "sliding": 1})
        for idx, kernel in kernels.items():
            self.assertIs(kernel_side_table.get_kernel(idx), kernel)
        for idx, args in constant_args.items():
            self.assertEqual(kernel_side_table.get_constant_args(idx), args)

    def test_q4_global_large_pool_scratch_holds_the_pool(self) -> None:
        # a 1M-row pool's BF16 scratch (1 GiB) fits the default limit: the
        # T >= 256 branch decodes the whole pool, with no torch.cond on the
        # history (and no read of it)
        torch.cuda.empty_cache()
        reserved = torch.cuda.memory_reserved()
        with self.assertLogs(helion_attention_swap.logger, "INFO") as logs:
            swap, program = _emitted(
                width=DYNAMIC_WIDTH,
                dynamic=True,
                kv_dtype="q4_gs32_zpf16",
                maximum_capacity=LARGE_CAPACITY,
            )
        # the capture's examples (the whole-pool K and V scratch, 1 GiB) go
        # back to the device, not into the caching allocator's reserve
        self.assertLess(torch.cuda.memory_reserved(), reserved + (256 << 20))
        self.assertIn(
            f"1 global packed-KV calls: q4_gs32_zpf16: a BF16 scratch of {LARGE_CAPACITY} rows (1024 MiB "
            f"of K + V) holds the pool of {LARGE_CAPACITY} rows",
            "\n".join(logs.output),
        )
        self.assertEqual(dict(swap.counts), {"global_q4": 1})
        root = program.graph_module
        (cond,) = _conds(program)
        helion_branch = getattr(root, cond.args[1].target)
        self.assertFalse(
            [
                n
                for n in helion_branch.graph.nodes
                if n.target is torch.ops.higher_order.cond
            ]
        )
        (decode,) = [
            n
            for n in helion_branch.graph.nodes
            if n.target is torch.ops.triton.kv_scratch.default
        ]
        self.assertEqual(decode.args[6], LARGE_CAPACITY)
        self.assertEqual(
            tuple(decode.meta["val"][0].shape),
            (LARGE_CAPACITY, 1, N_KV_HEADS, HEAD_DIM),
        )

    def _check_dynamic_steps(self, **manifest) -> None:
        torch.manual_seed(7)
        reference = _lowered(
            width=DYNAMIC_WIDTH,
            dynamic=True,
            maximum_capacity=DYNAMIC_CAPACITY,
            **manifest,
        )
        swap, swapped = _emitted(
            width=DYNAMIC_WIDTH,
            dynamic=True,
            maximum_capacity=DYNAMIC_CAPACITY,
            **manifest,
        )
        self.assertTrue(swap.counts)
        LowerHelionPass()(swapped)
        modules = [
            m
            for m in swapped.graph_module.modules()
            if isinstance(m, torch.fx.GraphModule)
        ]
        self.assertFalse(
            any(
                str(n.target) in HELION_HOP_NAMES
                for m in modules
                for n in m.graph.nodes
            )
        )
        runtimes = [_bind_runtime(p) for p in (reference, swapped)]
        modules = [p.module() for p in (reference, swapped)]
        # One sequence (column 0): steps on both sides of the 256-token edge,
        # the sliding layer's ring wrapping.
        start = 0
        for tokens in (300, 100, DYNAMIC_WIDTH, 255, 256):
            q, k, v, position = _inputs(start, tokens)
            seq_cols = torch.tensor(
                [0] * tokens + [1] * (DYNAMIC_WIDTH - tokens), device="cuda"
            )
            seq_info = _runtime_info([[0, tokens, 0, start + tokens], [0, 0, 0, 0]])
            outs = []
            for runtime, module in zip(runtimes, modules):
                runtime[OFFGRAPH_KV_SEQ_COLS_FQN].copy_(seq_cols)
                runtime[OFFGRAPH_KV_SEQ_INFO_FQN].copy_(seq_info)
                outs.append(module(q, k, v, position.reshape(-1, 1)))
            pairs = [[o] if isinstance(o, torch.Tensor) else list(o) for o in outs]
            for ref, out in zip(*pairs):
                self.assertEqual(out.shape, ref.shape)
                self.assertTrue(out.isfinite().all(), (start, tokens))
                self.assertLess(_relative_error(out, ref), 1e-2, (start, tokens))
            start += tokens

    def test_dynamic_lowered_cute_launch_matches_sdpa_varlen(self) -> None:
        # The runtime-length Helion call runs once LowerHelionPass exported its
        # launches (its captured output spec holds the program's runtime size).
        self._check_dynamic_steps()

    def test_launch_takes_read_only_storage_whose_spans_overlap(self) -> None:
        # The runtime backs a layer's off-graph KV storage only as far as it has
        # written, so the global layer's K and V can be views into one
        # allocation whose declared spans overlap (V starts inside K's span)
        # while the rows a step reads do not. The plan only reads them: its
        # exported launch takes them as they are, and computes what it
        # computes over separate copies.
        torch.manual_seed(13)
        _, program = _emitted(
            width=DYNAMIC_WIDTH, dynamic=True, maximum_capacity=DYNAMIC_CAPACITY
        )
        LowerHelionPass()(program)
        launches = [
            n
            for m in program.graph_module.modules()
            if isinstance(m, torch.fx.GraphModule)
            for n in m.graph.nodes
            if "helion_cute" in str(n.target)
        ]
        # the global layer's: the storage of the most rows (the ring holds its
        # window and a step)
        launch = max(launches, key=lambda n: n.args[1].meta["val"].shape[0])
        # the launch's K and V: the plan's [rows * columns, H, D] views of the storage
        slots, heads, dim = launch.args[1].meta["val"].shape
        columns = slots // DYNAMIC_CAPACITY
        tokens, history = 300, 600
        backed = (slots // 2) * heads * dim
        block = torch.randn(
            backed + slots * heads * dim, device="cuda", dtype=torch.bfloat16
        )
        k = block[: slots * heads * dim].view(slots, heads, dim)
        v = block[backed:].view(slots, heads, dim)
        self.assertLess((history + tokens) * columns * heads * dim, backed)
        # the query and the output as the launch takes them: [H_kv, 16, T, D] views
        q = torch.randn(
            N_Q_HEADS, tokens, HEAD_DIM, device="cuda", dtype=torch.bfloat16
        ).view(heads, N_Q_HEADS // heads, tokens, HEAD_DIM)
        seq_info = torch.tensor(
            [[0, tokens, 0, history + tokens], [0, 0, 0, 0]],
            device="cuda",
            dtype=torch.int32,
        )
        outs = []
        for kv in ((k, v), (k.clone(), v.clone())):
            out = torch.empty_like(q)
            launch.target(q, *kv, seq_info, out)
            outs.append(out)
        torch.cuda.synchronize()
        self.assertTrue(outs[0].isfinite().all())
        self.assertTrue(torch.equal(outs[0], outs[1]))

    def test_launch_writes_an_output_inside_the_storage_span_past_its_rows(
        self,
    ) -> None:
        # The runtime backs a layer's off-graph KV storage only as far as it
        # has written, so the allocator can place a step's output past K's
        # backed rows, inside its declared span. The swap names K and V
        # disjoint (DISJOINT_OPERANDS_META): the exported launch leaves them
        # out of its overlap checks, and the plan reads no row past the
        # history, so the output equals the same call's over separate tensors.
        torch.manual_seed(17)
        _, program = _emitted(
            width=DYNAMIC_WIDTH, dynamic=True, maximum_capacity=DYNAMIC_CAPACITY
        )
        LowerHelionPass()(program)
        launches = [
            n
            for m in program.graph_module.modules()
            if isinstance(m, torch.fx.GraphModule)
            for n in m.graph.nodes
            if "helion_cute" in str(n.target)
        ]
        launch = max(launches, key=lambda n: n.args[1].meta["val"].shape[0])
        slots, heads, dim = launch.args[1].meta["val"].shape
        columns = slots // DYNAMIC_CAPACITY
        tokens, history = 64, 600
        span = slots * heads * dim
        start = (slots // 2) * heads * dim
        q = torch.randn(
            N_Q_HEADS, tokens, HEAD_DIM, device="cuda", dtype=torch.bfloat16
        ).view(heads, N_Q_HEADS // heads, tokens, HEAD_DIM)
        self.assertLessEqual((history + tokens) * columns * heads * dim, start)
        self.assertLessEqual(start + q.numel(), span)
        k_storage = torch.randn(span, device="cuda", dtype=torch.bfloat16)
        k = k_storage.view(slots, heads, dim)
        v = torch.randn(slots, heads, dim, device="cuda", dtype=torch.bfloat16)
        seq_info = torch.tensor(
            [[0, tokens, 0, history + tokens], [0, 0, 0, 0]],
            device="cuda",
            dtype=torch.int32,
        )
        expected = torch.empty_like(q)
        launch.target(q, k.clone(), v, seq_info, expected)
        # the output inside K's declared span, past the rows the step reads
        out = k_storage[start : start + q.numel()].view_as(q)
        launch.target(q, k, v, seq_info, out)
        torch.cuda.synchronize()
        self.assertTrue(expected.isfinite().all())
        self.assertTrue(torch.equal(out, expected))

    def test_q4_global_history_past_sdpa_varlens_scratch_takes_the_plan(
        self,
    ) -> None:
        # the scratch holds the pool: a history past sdpa_varlen's 131072 rows
        # runs on the plan, within its rounding of sdpa_varlen's output
        torch.manual_seed(11)
        capacity = SCRATCH_ROWS + 2 * DYNAMIC_WIDTH
        kwargs = {
            "width": DYNAMIC_WIDTH,
            "dynamic": True,
            "kv_dtype": "q4_gs32_zpf16",
            "maximum_capacity": capacity,
        }
        reference = _lowered(**kwargs)
        _, swapped = _emitted(**kwargs)
        programs = [reference, swapped]
        LowerHelionPass()(swapped)
        # the Helion call, inside the torch.cond, is lowered
        self.assertFalse(
            any(
                str(n.target) in HELION_HOP_NAMES
                for m in swapped.graph_module.modules()
                if isinstance(m, torch.fx.GraphModule)
                for n in m.graph.nodes
            )
        )
        runtimes = [_bind_runtime(p) for p in programs]
        # The same random history in both programs' global storage.
        for name in (
            f"{OFFGRAPH_KV_FQN_PREFIX}layer_0_k",
            f"{OFFGRAPH_KV_FQN_PREFIX}layer_0_v",
        ):
            storage = runtimes[0][name]
            x = torch.randn(
                *storage.shape[:-1], HEAD_DIM, device="cuda", dtype=torch.bfloat16
            )
            packed = q4_gs32_zpf16_kv_quantize_reference(x)
            for runtime in runtimes:
                runtime[name].copy_(packed)
        modules = [p.module() for p in programs]
        # (start, tokens): a history ending within sdpa_varlen's scratch rows
        # and one past them take the Helion call; a step below 256 tokens
        # sdpa_varlen
        for start, tokens, helion in (
            (SCRATCH_ROWS - DYNAMIC_WIDTH - 100, DYNAMIC_WIDTH, True),
            (SCRATCH_ROWS - 200, DYNAMIC_WIDTH, True),
            (SCRATCH_ROWS + 400, 300, True),
            (SCRATCH_ROWS - 100, 100, False),
        ):
            q, k, v, position = _inputs(start, tokens)
            seq_cols = torch.tensor(
                [0] * tokens + [1] * (DYNAMIC_WIDTH - tokens), device="cuda"
            )
            seq_info = _runtime_info([[0, tokens, 0, start + tokens], [0, 0, 0, 0]])
            outs = []
            for runtime, module in zip(runtimes, modules):
                runtime[OFFGRAPH_KV_SEQ_COLS_FQN].copy_(seq_cols)
                runtime[OFFGRAPH_KV_SEQ_INFO_FQN].copy_(seq_info)
                outs.append(module(q, k, v, position.reshape(-1, 1)))
            (ref_flat, ref_ring), (flat, ring) = outs
            self.assertTrue(torch.equal(ring, ref_ring), (start, tokens))
            self.assertTrue(flat.isfinite().all(), (start, tokens))
            if helion:
                self.assertLess(_relative_error(flat, ref_flat), 1e-2, (start, tokens))
                # the plan ran: its rounding differs from sdpa_varlen's
                self.assertFalse(torch.equal(flat, ref_flat), (start, tokens))
            else:
                self.assertTrue(torch.equal(flat, ref_flat), (start, tokens))

    def test_q4_global_lowered_cute_launch_matches_sdpa_varlen(self) -> None:
        self._check_dynamic_steps(kv_dtype="q4_gs32_zpf16")

    def test_nvfp4_global_lowered_cute_launch_matches_sdpa_varlen(self) -> None:
        # the global layer's NVFP4 history through kv_scratch, the sliding
        # layer's BF16 ring (the NVFP4 export's layout)
        self._check_dynamic_steps(
            layers=[
                {"layer_id": 0, "policy": "flat", "kv_dtype": "nvfp4"},
                {"layer_id": 1, "policy": "ring", "window": WINDOW},
            ]
        )

    # Packed steps of 16 sequences (columns 0-15; column 16 is the scratch column
    # the padding rows write), each ``(tokens, [(sequence, rows), ...])`` in
    # packed order: long prompt chunks first and last, decode rows and short
    # blocks at a nonzero q_start, both sides of the global layers' 16/17-row
    # split, steps that end in padding and one that does not, and steps past
    # each layer kind's first row (ROUTES: the sliding layer's 192, the global
    # layer's 256) and below them.
    _PACKED_STEPS = (
        (512, [(0, 300), (1, 200)]),
        (500, [(0, 240), (1, 1), (2, 16), (3, 17), (4, 200)]),
        (512, [(5, 300), (1, 1), (2, 1), (3, 16), (4, 17), (6, 150)]),
        (512, [(1, 1), (6, 480), (0, 1), (2, 15), (3, 15)]),
        (300, [(7, 100), (2, 16), (5, 140)]),
        (220, [(8, 190), (1, 1), (9, 2)]),
        (120, [(1, 50), (3, 1)]),
    )

    def _check_packed_steps(
        self, kv_dtype: str | None = None, pitch: int | None = None
    ) -> list:
        """Each step of ``_PACKED_STEPS`` through the swapped and lowered program
        and the original one: every segment's rows, compared segment by
        segment, and the padding rows zero, in each layer's output; returns the
        swapped program's outputs, step by step. ``pitch``: the cache's
        physical columns under the declared ones (the runtime grows and
        compacts a program of several sequences' columns), in seq_info's
        columns field and as the padding rows' scratch column, the storage's
        rows past them poison (NaN, or 0xFF bytes) that a read there shows."""
        torch.manual_seed(7)
        sequences = 16
        columns = sequences + 1
        pitch = columns if pitch is None else pitch
        manifest = {"max_seqs": sequences, "maximum_capacity": DYNAMIC_CAPACITY}
        if kv_dtype is not None:
            manifest["kv_dtype"] = kv_dtype
        reference = _lowered(width=DYNAMIC_WIDTH, dynamic=True, **manifest)
        swap, swapped = _emitted(
            strict=True, width=DYNAMIC_WIDTH, dynamic=True, **manifest
        )
        # over NVFP4 storage the sliding layer's ring keeps sdpa_varlen
        self.assertEqual(
            dict(swap.counts),
            ({"global_nvfp4_fused": 1} if kv_dtype else {"global": 1, "sliding": 1}),
        )
        LowerHelionPass()(swapped)
        runtimes = [_bind_runtime(p) for p in (reference, swapped)]
        for runtime in runtimes:
            for name, buffer in runtime.items():
                if pitch == columns or name in (
                    OFFGRAPH_KV_SEQ_COLS_FQN,
                    OFFGRAPH_KV_SEQ_INFO_FQN,
                ):
                    continue
                flat = buffer.view(-1)
                self.assertEqual(flat.numel() % columns, 0, name)
                flat[flat.numel() // columns * pitch :] = (
                    float("nan") if buffer.is_floating_point() else 0xFF
                )
        modules = [p.module() for p in (reference, swapped)]
        table_rows = batched_sequence_max_segments(sequences)
        # seq_info's columns field: the physical columns (the row stride)
        extra = [pitch] if WIDER_SEQ_INFO else []
        history = [0] * sequences
        outputs = []
        for tokens, segments in self._PACKED_STEPS:
            q, k, v, _ = _inputs(0, tokens)
            positions, cols, info, spans = [], [], [], []
            q_start = 0
            for col, n in segments:
                positions += range(history[col], history[col] + n)
                cols += [col] * n
                info.append([q_start, n, col, history[col] + n, *extra])
                spans.append((col, q_start, n))
                q_start += n
            rows = q_start
            self.assertLessEqual(rows, tokens)
            positions += [0] * (tokens - rows)
            cols += [pitch - 1] * (tokens - rows)
            info += [[0, 0, 0, 0, *extra]] * (table_rows - len(info))
            position = torch.tensor(positions, device="cuda")
            seq_cols = torch.tensor(cols, device="cuda")
            seq_info = torch.tensor(info, device="cuda", dtype=torch.int32)
            outs = []
            for runtime, module in zip(runtimes, modules):
                runtime[OFFGRAPH_KV_SEQ_COLS_FQN][: len(cols)].copy_(seq_cols)
                runtime[OFFGRAPH_KV_SEQ_INFO_FQN].copy_(seq_info)
                outs.append(module(q, k, v, position.reshape(-1, 1)))
            for layer, (ref, out) in enumerate(zip(*outs)):
                self.assertEqual(out.shape, ref.shape)
                self.assertTrue(out.isfinite().all())
                for col, first, n in spans:
                    what = (tokens, layer, col, first, n, history[col])
                    self.assertLess(
                        _relative_error(
                            out[:, :, first : first + n], ref[:, :, first : first + n]
                        ),
                        1e-2,
                        what,
                    )
                self.assertTrue((out[:, :, rows:] == 0).all(), (tokens, layer))
            outputs.append(outs[1])
            for col, n in segments:
                history[col] += n
        return outputs

    def test_packed_dynamic_steps_match_sdpa_varlen(self) -> None:
        self._check_packed_steps()

    def test_packed_nvfp4_steps_match_sdpa_varlen(self) -> None:
        # a global layer's NVFP4 storage read by the plan's NVFP4 mode
        self._check_packed_steps(kv_dtype="nvfp4")

    def test_packed_steps_at_a_physical_pitch_under_the_declared_columns(
        self,
    ) -> None:
        # The runtime grows and compacts a program of several sequences'
        # columns: 11 physical columns (the owners' 0-9 and the scratch's 10)
        # under the 17 declared, in seq_info's columns field, the storage's rows
        # past them poison. The swapped program reads K and V at the physical
        # pitch: segment by segment as sdpa_varlen at that pitch, and bit for
        # bit as at the declared one, over BF16 and NVFP4 storage.
        for kv_dtype in (None, "nvfp4"):
            declared = self._check_packed_steps(kv_dtype)
            narrow = self._check_packed_steps(kv_dtype, pitch=11)
            for step, (a, b) in enumerate(zip(declared, narrow)):
                for layer, (x, y) in enumerate(zip(a, b)):
                    self.assertTrue(torch.equal(x, y), (kv_dtype, step, layer))


if __name__ == "__main__":
    unittest.main()
