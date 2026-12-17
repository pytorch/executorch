# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""helion_q4_zpf16_a8_kernel_mode: q4_zpf16_a8 prefill linears exported through
Helion's CuTe kernels and LowerHelionPass run within a BF16 rounding of the
default export. Calls with a dynamic M swap too at group size 256 when M is
bounded and every tensor stays within 32-bit indexing at its largest value;
group size 32, an unbounded M and an M past 32-bit indexing keep ExecuTorch's
Triton ops."""

import contextlib
import multiprocessing
import operator
import subprocess
import tempfile
import unittest
import unittest.mock
from collections import Counter
from pathlib import Path

import torch
import triton
import triton.language as tl
from executorch.backends.cuda.cuda_backend import CudaBackend
from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
from executorch.backends.cuda.q4_zpf16_a8_linear import (
    q4_zpf16_a8_gated_linear,
    q4_zpf16_a8_linear,
)
from executorch.backends.cuda.tests.q4_zpf16_test_utils import random_q4_zpf16_weight
from executorch.backends.cuda.triton.kernels.int8_act_quant import int8_act_quant
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_prefill_gemm import (
    q4_zpf16_a8_gemm_prefill,
)
from executorch.backends.cuda.triton.kernels.q4_zpf16_a8_quantized_gemm import (
    pack_q4_zpf16_linear,
)
from executorch.exir import EdgeCompileConfig, to_edge, to_edge_transform_and_lower
from executorch.exir.backend.compile_spec_schema import CompileSpec

try:
    import helion  # noqa: F401
except ImportError as error:
    raise unittest.SkipTest(f"Helion is not installed: {error}") from error

from executorch.backends.cuda.helion import q4_zpf16_a8_swap  # noqa: E402
from executorch.backends.cuda.helion.kernels import q4_zpf16_a8  # noqa: E402
from executorch.backends.cuda.passes import helion_cute  # noqa: E402
from executorch.backends.cuda.passes.lower_helion import (  # noqa: E402
    ALIGNED_OPERANDS_META,
    HELION_HOP_NAMES,
    LowerHelionPass,
    M_RANGES_META,
)

K = 1280
HIDDEN = 512
F = 136
# Gate/up ranges of two configs, alternating: four ranges over M in [65, 512].
_ALTERNATING = (
    (128, q4_zpf16_a8._TILE_64x128),
    (256, q4_zpf16_a8._TILE_128x64),
    (384, q4_zpf16_a8._TILE_64x128),
    (None, q4_zpf16_a8._TILE_128x64),
)


class _Linears(torch.nn.Module):
    """A q4_zpf16_a8 linear (K -> HIDDEN), then a gated one (HIDDEN -> F)."""

    def __init__(self, group_size: int) -> None:
        super().__init__()
        for name, n, k, seed in (
            ("first", HIDDEN, K, 0),
            ("gate_up", 2 * F, HIDDEN, 1),
        ):
            qdata, scale, offset = random_q4_zpf16_weight(
                n, k, seed=seed, group_size=group_size
            )
            self.register_buffer(f"{name}_qdata", pack_q4_zpf16_linear(qdata))
            self.register_buffer(f"{name}_scale", scale)
            self.register_buffer(f"{name}_offset", offset)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = q4_zpf16_a8_linear(x, self.first_qdata, self.first_scale, self.first_offset)
        return q4_zpf16_a8_gated_linear(
            y, self.gate_up_qdata, self.gate_up_scale, self.gate_up_offset
        )


@triton.jit
def _add_one(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    tl.store(y_ptr + offsets, tl.load(x_ptr + offsets, mask=mask) + 1, mask=mask)


class _PrefillOut(_Linears):
    """The first linear's prefill op on ``x`` [M, K], its output the program's
    output as it is."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return q4_zpf16_a8_gemm_prefill(
            *int8_act_quant(x, 256),
            self.first_qdata,
            self.first_scale,
            self.first_offset,
        )


class _LinearInCond(_Linears):
    """The first linear inside both branches of a ``torch.cond``."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        def linear(x: torch.Tensor) -> torch.Tensor:
            return q4_zpf16_a8_linear(
                x, self.first_qdata, self.first_scale, self.first_offset
            )

        return torch.cond(x.sum() > 0, linear, linear, (x,))


class _LinearsThenTriton(_Linears):
    """``_Linears``, then a user Triton kernel: its triton_kernel_wrapper node
    indexes Dynamo's kernel side table from the program's own export on."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = super().forward(x)
        out = torch.empty_like(y)
        n = y.numel()
        torch.library.wrap_triton(_add_one)[(triton.cdiv(n, 1024),)](
            y, out, n, BLOCK=1024
        )
        return out


def _lower(model, x, mode, dynamic):
    shapes = ({0: torch.export.Dim("m", min=65, max=512)},) if dynamic else None
    with torch.no_grad():
        program = torch.export.export(model, (x,), dynamic_shapes=shapes, strict=True)
    specs = [CudaBackend.generate_method_name_compile_spec("forward")]
    if mode is not None:
        specs.append(CompileSpec(q4_zpf16_a8_swap.COMPILE_SPEC_KEY, mode.encode()))
    return to_edge_transform_and_lower(
        program,
        partitioner=[CudaPartitioner(specs)],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    ).to_executorch()


def _run(program, inputs):
    """The program's outputs at ``inputs`` in the ExecuTorch runtime; None in
    fbcode, where running a CUDA program is skipped (its Python runtime has no
    CUDA backend)."""
    from executorch.export.utils import is_fbcode

    if is_fbcode():
        return None
    from executorch.runtime import Runtime

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "model.pte").write_bytes(program.buffer)
        program.write_tensor_data_to_file(directory)
        method = (
            Runtime.get()
            .load_program(root / "model.pte", data_path=root / "aoti_cuda_blob.ptd")
            .load_method("forward")
        )
        return [method.execute([x.cpu()])[0].clone() for x in inputs]


def _dynamic_launch_objects():
    """The compiled launch objects in the archive of each dynamic-M launch this
    process exported, by the launch's prefix."""
    objects = {}
    for prefix, exported in helion_cute._STATE.exported.items():
        archive = exported.library_directory / f"lib{exported.library}.a"
        names = subprocess.run(
            ["ar", "t", str(archive)], check=True, capture_output=True, text=True
        ).stdout.split()
        launches = [n for n in names if n.startswith(f"{prefix}_r")]
        if launches:
            objects[prefix] = launches
    return objects


# SM89 configs for the test model's weights: the linear's Helion kernel up to
# M = 128 (two ranges), the gate/up's up to M = 96 (one range).
_SM89_TABLES = {
    (False, HIDDEN, K): (
        (96, q4_zpf16_a8._sm89([32, 128], 4, 2)),
        (None, q4_zpf16_a8._sm89([64, 128], 4, 2)),
    ),
    (True, F, HIDDEN): ((None, q4_zpf16_a8._sm89([64, 64], 4, 2)),),
}
_SM89_MAX_M = {(False, HIDDEN, K): 128, (True, F, HIDDEN): 96}


def _lower_and_run(
    group_size,
    mode,
    dynamic,
    rows,
    result_path,
    user_triton=False,
    alternate=False,
    sm89_tables=False,
):
    """Lower one program (``mode``) and run it at ``rows``; saves the swap
    counts, the dynamic-M launches' objects, the eager outputs and the
    program's outputs to ``result_path``. With ``user_triton`` the model ends
    in a user Triton kernel; with ``alternate`` the gate/up takes
    ``_ALTERNATING``'s ranges; with ``sm89_tables`` the SM89 tables cover the
    model's weights (``_SM89_TABLES``)."""
    torch.manual_seed(0)
    model = (_LinearsThenTriton if user_triton else _Linears)(group_size).cuda()
    inputs = [torch.randn(m, K, device="cuda", dtype=torch.bfloat16) for m in rows]
    before = q4_zpf16_a8_swap.SWAP_COUNTS.copy()
    with contextlib.ExitStack() as stack:
        if alternate:
            stack.enter_context(
                unittest.mock.patch.dict(
                    q4_zpf16_a8._DEFAULT_M_RANGES, {True: _ALTERNATING}
                )
            )
        if sm89_tables:
            stack.enter_context(
                unittest.mock.patch.dict(q4_zpf16_a8.M_RANGE_CONFIGS_SM89, _SM89_TABLES)
            )
            stack.enter_context(
                unittest.mock.patch.dict(q4_zpf16_a8.SM89_MAX_M, _SM89_MAX_M)
            )
        program = _lower(model, inputs[0], mode, dynamic)
    counts = dict(q4_zpf16_a8_swap.SWAP_COUNTS - before)
    with torch.no_grad():
        eager = [model(x).cpu() for x in inputs]
    outputs = _run(program, inputs)
    torch.save(
        {
            "counts": counts,
            "objects": _dynamic_launch_objects(),
            "eager": eager,
            "outputs": outputs,
        },
        result_path,
    )


def _isolated(
    group_size,
    mode,
    dynamic,
    rows,
    user_triton=False,
    alternate=False,
    sm89_tables=False,
):
    """``_lower_and_run`` in a fresh process: the CUDA backend can lower a
    broken q4_zpf16_a8 program after others in the same process (three default
    programs at group sizes 256, 32 and 256: the third returns NaN, also when
    run on its own), with or without the swap."""
    with tempfile.TemporaryDirectory() as directory:
        result_path = Path(directory) / "result.pt"
        process = multiprocessing.get_context("spawn").Process(
            target=_lower_and_run,
            args=(
                group_size,
                mode,
                dynamic,
                rows,
                str(result_path),
                user_triton,
                alternate,
                sm89_tables,
            ),
        )
        process.start()
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(
                f"isolated lowering failed with exit code {process.exitcode}"
            )
        return torch.load(result_path, weights_only=True)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
    "needs an SM120 GPU, where the CuTe kernels' configs were tuned and tested",
)
class HelionQ4Zpf16A8SwapTest(unittest.TestCase):
    def check(self, group_size, dynamic, rows, user_triton=False):
        swapped = _isolated(group_size, "ON", dynamic, rows, user_triton)
        default = _isolated(group_size, None, dynamic, rows, user_triton)
        counts = Counter(swapped["counts"])
        self.assertEqual(default["counts"], {})
        if swapped["outputs"] is None:
            return counts
        for got, want, expected in zip(
            swapped["outputs"], default["outputs"], default["eager"]
        ):
            self.assertTrue(torch.equal(want, expected))
            if counts:
                # The CuTe kernels round differently from the Triton ops: a
                # rounding of the first linear's BF16 output can move one of
                # the second linear's activation codes by one.
                scale = float(want.float().abs().max())
                torch.testing.assert_close(
                    got.float(), want.float(), rtol=2**-6, atol=scale * 2**-6
                )
            else:
                self.assertTrue(torch.equal(got, want))
        return counts

    def test_static_m(self):
        for group_size in (32, 256):
            with self.subTest(group_size=group_size):
                counts = self.check(group_size, False, [200])
                self.assertEqual(
                    dict(counts),
                    {"q4_zpf16_a8_gemm_prefill": 1, "q4_zpf16_a8_gate_up_prefill": 1},
                )

    def test_marks_the_quantizer_outputs_aligned(self):
        """Each swapped call names the activation quantizer's three outputs, which
        start at their allocation, in its ALIGNED_OPERANDS_META."""
        torch.manual_seed(0)
        model = _Linears(256).cuda()
        x = torch.randn(200, K, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            program = torch.export.export(model, (x,), strict=True)
        # The CUDA backend runs the swap on the edge program.
        program = to_edge(
            program, compile_config=EdgeCompileConfig(_check_ir_validity=False)
        ).exported_program()
        q4_zpf16_a8_swap.ReplaceQ4Zpf16A8PrefillWithHelionPass()(program)
        nodes = {n.name: n for n in program.graph_module.graph.nodes}
        calls = [n for n in nodes.values() if str(n.target) in HELION_HOP_NAMES]
        self.assertEqual(len(calls), 2)
        for call in calls:
            aligned = call.meta[ALIGNED_OPERANDS_META]
            self.assertEqual(len(aligned), 3)
            sources = {
                q4_zpf16_a8_swap._target_name(nodes[name].args[0]) for name in aligned
            }
            self.assertEqual(sources, {"triton.int8_act_quant.default"})

    def _edge_program(self, model, x, shapes=None):
        with torch.no_grad():
            program = torch.export.export(
                model, (x,), dynamic_shapes=shapes, strict=True
            )
        # The CUDA backend runs the swap on the edge program.
        return to_edge(
            program, compile_config=EdgeCompileConfig(_check_ir_validity=False)
        ).exported_program()

    def test_swapped_output_keeps_the_signature_valid(self):
        """The program's output is the prefill op's: after the swap, at a static
        and at a dynamic M, the output is the Helion call's, the output spec
        names it and the program validates."""
        torch.manual_seed(0)
        model = _PrefillOut(256).cuda()
        x = torch.randn(200, K, device="cuda", dtype=torch.bfloat16)
        for shapes in (None, ({0: torch.export.Dim("m", min=65, max=512)},)):
            with self.subTest(dynamic=shapes is not None):
                program = self._edge_program(model, x, shapes)
                swap = q4_zpf16_a8_swap.ReplaceQ4Zpf16A8PrefillWithHelionPass()
                swap(program)
                self.assertEqual(dict(swap.counts), {"q4_zpf16_a8_gemm_prefill": 1})
                (output,) = program.graph_module.graph.output_node().args[0]
                self.assertIn(str(output.args[0].target), HELION_HOP_NAMES)
                (spec,) = program.graph_signature.output_specs
                self.assertEqual(spec.arg.name, output.name)
                program.validate()

    def test_calls_in_cond_branches_keep_the_triton_ops(self):
        """The swap serves the program's root graph: a call inside a
        torch.cond branch keeps its Triton op."""
        torch.manual_seed(0)
        model = _LinearInCond(256).cuda()
        x = torch.randn(200, K, device="cuda", dtype=torch.bfloat16)
        program = self._edge_program(model, x)
        swap = q4_zpf16_a8_swap.ReplaceQ4Zpf16A8PrefillWithHelionPass()
        swap(program)
        self.assertEqual(dict(swap.counts), {})
        targets = [
            q4_zpf16_a8_swap._target_name(n)
            for module in program.graph_module.modules()
            if isinstance(module, torch.fx.GraphModule)
            for n in module.graph.nodes
            if n.op == "call_function"
        ]
        self.assertEqual(targets.count("triton.q4_zpf16_a8_gemm_prefill.default"), 2)

    def test_static_kernel_examples_and_cache_key(self):
        """A static call's kernel is built once per autotune effort; to autotune,
        on random finite examples drawn from a generator of their own."""
        from executorch.backends.cuda.helion.kernels import q4_zpf16_a8

        torch.manual_seed(0)
        program = self._edge_program(
            _Linears(256).cuda(),
            torch.randn(200, K, device="cuda", dtype=torch.bfloat16),
        )
        node = next(
            n
            for n in program.graph_module.graph.nodes
            if n.op == "call_function"
            and q4_zpf16_a8_swap._target_name(n) == q4_zpf16_a8_swap._LINEAR
        )
        fakes = tuple(a.meta["val"] for a in node.args[:6])
        built = []

        def make_kernel(gated, examples):
            built.append(examples)
            return object()

        variable = q4_zpf16_a8.CUTE_AUTOTUNE_ENVIRONMENT_VARIABLE
        state = torch.cuda.get_rng_state()
        with unittest.mock.patch.object(
            q4_zpf16_a8, "make_kernel", make_kernel
        ), unittest.mock.patch.dict(q4_zpf16_a8_swap._KERNELS, clear=True):
            for effort in ("none", "quick", "none"):
                with unittest.mock.patch.dict("os.environ", {variable: effort}):
                    q4_zpf16_a8_swap._kernel_for(q4_zpf16_a8_swap._LINEAR, fakes)
        self.assertEqual(len(built), 2)
        self.assertTrue(torch.equal(torch.cuda.get_rng_state(), state))
        for example in built[1]:
            self.assertTrue(bool(torch.isfinite(example.float()).all()))
            self.assertTrue(bool(example.ne(0).any()))
        # One generator for all six: the scale and the offset, of one shape and
        # dtype, get values of their own.
        scale, offset = built[1][4], built[1][5]
        self.assertEqual((scale.shape, scale.dtype), (offset.shape, offset.dtype))
        self.assertFalse(torch.equal(scale, offset))

    def test_dynamic_m(self):
        # One export at a dynamic M in [65, 512], run at sizes in every
        # range the export keeps (the linear's 65 to 256 and above 256, the
        # gate/up's one) and at their ends: one dispatching launch per linear.
        counts = self.check(256, True, [300, 65, 100, 256, 257, 512, 77])
        self.assertEqual(
            dict(counts),
            {"q4_zpf16_a8_gemm_prefill": 1, "q4_zpf16_a8_gate_up_prefill": 1},
        )

    def test_dynamic_m_ranges_of_one_config_share_a_launch(self):
        # The gate/up's four ranges of two configs compile two launches, as
        # the linear's two ranges of two configs do; run at both ends of every
        # range.
        rows = [65, 128, 129, 256, 257, 384, 385, 512]
        swapped = _isolated(256, "ON", True, rows, alternate=True)
        default = _isolated(256, None, True, rows)
        self.assertEqual(
            sorted(len(objects) for objects in swapped["objects"].values()), [2, 2]
        )
        if swapped["outputs"] is None:
            return
        for got, want in zip(swapped["outputs"], default["outputs"]):
            scale = float(want.float().abs().max())
            torch.testing.assert_close(
                got.float(), want.float(), rtol=2**-6, atol=scale * 2**-6
            )

    def test_dynamic_m_ranges_on_the_swapped_calls(self):
        """A dynamic-M call's Helion kernel has one config per M range meeting
        the program's bounds, named in its M_RANGES_META."""
        torch.manual_seed(0)
        model = _Linears(256).cuda()
        x = torch.randn(200, K, device="cuda", dtype=torch.bfloat16)
        rows = torch.export.Dim("m", min=65, max=512)
        with torch.no_grad():
            program = torch.export.export(
                model, (x,), dynamic_shapes=({0: rows},), strict=True
            )
        program = to_edge(
            program, compile_config=EdgeCompileConfig(_check_ir_validity=False)
        ).exported_program()
        q4_zpf16_a8_swap.ReplaceQ4Zpf16A8PrefillWithHelionPass()(program)
        calls = [
            n
            for n in program.graph_module.graph.nodes
            if str(n.target) in HELION_HOP_NAMES
        ]
        self.assertEqual(len(calls), 2)
        # The test's weights take the default ranges, those meeting [65, 512]:
        # the linear's two up to 256 and above; the gate/up's one up to 1024.
        self.assertEqual(
            {call.meta[M_RANGES_META] for call in calls},
            {((65, 256), (257, None)), ((2, 1024),)},
        )

    def test_dynamic_m_small_groups_keep_the_triton_ops(self):
        # Group size 32 takes Helion's default lowering, which has no
        # dynamic-M kernel here.
        counts = self.check(32, True, [300, 100])
        self.assertEqual(dict(counts), {})

    def test_dynamic_m_unbounded_or_past_int32_keeps_the_triton_ops(self):
        """A dynamic M without an upper bound, or one at whose largest value a
        call would index past 32 bits, keeps ExecuTorch's Triton ops (the
        lowering needs a bounded M within the kernels' int32 indexing)."""
        torch.manual_seed(0)
        model = _Linears(256).cuda()
        x = torch.randn(200, K, device="cuda", dtype=torch.bfloat16)
        for rows, expected in (
            (torch.export.Dim("m", min=65), {}),
            # The first linear's [M, K] codes pass 2**31 elements; the gated
            # one's tensors (K = HIDDEN) do not.
            (
                torch.export.Dim("m", min=65, max=2**31 // K + 1),
                {"q4_zpf16_a8_gate_up_prefill": 1},
            ),
        ):
            with self.subTest(max=rows.max):
                with torch.no_grad():
                    program = torch.export.export(
                        model, (x,), dynamic_shapes=({0: rows},), strict=True
                    )
                program = to_edge(
                    program,
                    compile_config=EdgeCompileConfig(_check_ir_validity=False),
                ).exported_program()
                swap = q4_zpf16_a8_swap.ReplaceQ4Zpf16A8PrefillWithHelionPass()
                swap(program)
                self.assertEqual(dict(swap.counts), expected)

    def _swap_counts(self, rows):
        torch.manual_seed(0)
        model = _Linears(256).cuda()
        x = torch.randn(200, K, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            program = torch.export.export(
                model, (x,), dynamic_shapes=({0: rows},), strict=True
            )
        program = to_edge(
            program, compile_config=EdgeCompileConfig(_check_ir_validity=False)
        ).exported_program()
        swap = q4_zpf16_a8_swap.ReplaceQ4Zpf16A8PrefillWithHelionPass()
        swap(program)
        return dict(swap.counts)

    def test_dynamic_m_below_two_keeps_the_triton_ops(self):
        """A program whose own range admits M = 1 (the shape env's bound on a
        size symbol starts at 2) keeps ExecuTorch's Triton ops: the dynamic-M
        launches serve M >= 2."""
        self.assertEqual(self._swap_counts(torch.export.Dim("m", min=1, max=512)), {})
        self.assertNotEqual(
            self._swap_counts(torch.export.Dim("m", min=2, max=512)), {}
        )

    def test_lowering_checks_the_declared_m_range(self):
        """LowerHelionPass checks a dynamic-M CuTe launch against the
        program's own declared range, not only the shape env's bound on the
        size symbol, which starts at 2 even for a dimension declared with
        min=1. The swap keeps such calls on Triton itself; with that guard
        lifted (a swap that lacks it), the lowering refuses the call at
        min=1, whose launches start at M = 2, and lowers it at min=2."""
        torch.manual_seed(0)
        model = _Linears(256).cuda()
        x = torch.randn(200, K, device="cuda", dtype=torch.bfloat16)
        for low in (1, 2):
            with self.subTest(low=low):
                program = self._edge_program(
                    model, x, ({0: torch.export.Dim("m", min=low, max=512)},)
                )
                swap = q4_zpf16_a8_swap.ReplaceQ4Zpf16A8PrefillWithHelionPass()
                with unittest.mock.patch.object(
                    q4_zpf16_a8_swap, "DYNAMIC_MIN_SIZE", 1
                ):
                    swap(program)
                self.assertEqual(
                    dict(swap.counts),
                    {"q4_zpf16_a8_gemm_prefill": 1, "q4_zpf16_a8_gate_up_prefill": 1},
                )
                (constraint,) = program.range_constraints.values()
                self.assertEqual(int(constraint.lower), low)
                if low == 1:
                    with self.assertRaisesRegex(NotImplementedError, "declares M >= 1"):
                        LowerHelionPass()(program)
                    continue
                LowerHelionPass()(program)
                targets = [str(n.target) for n in program.graph_module.graph.nodes]
                self.assertFalse(any(t in HELION_HOP_NAMES for t in targets))
                self.assertTrue(any("helion_cute" in t for t in targets))

    def test_other_gpus_keep_the_triton_ops(self):
        with unittest.mock.patch.object(
            q4_zpf16_a8_swap, "_export_arch", return_value=None
        ):
            self.assertEqual(
                self._swap_counts(torch.export.Dim("m", min=65, max=512)), {}
            )

    def test_beside_user_triton_kernels(self):
        """The swap captures each call through a nested strict export, which
        resets Dynamo's side tables: a program whose own Triton kernel (a
        triton_kernel_wrapper node) indexes them still compiles through AOTI
        and runs, with static and with dynamic M."""
        for dynamic, rows in ((False, [200]), (True, [300, 65])):
            with self.subTest(dynamic=dynamic):
                counts = self.check(256, dynamic, rows, user_triton=True)
                self.assertEqual(
                    dict(counts),
                    {"q4_zpf16_a8_gemm_prefill": 1, "q4_zpf16_a8_gate_up_prefill": 1},
                )

    def test_capture_keeps_the_program_kernel_side_table(self):
        """The swap pass leaves every kernel index the program's
        triton_kernel_wrapper nodes name in Dynamo's side table."""
        from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table

        torch.manual_seed(0)
        model = _LinearsThenTriton(256).cuda()
        x = torch.randn(200, K, device="cuda", dtype=torch.bfloat16)
        rows = torch.export.Dim("m", min=65, max=512)
        with torch.no_grad():
            program = torch.export.export(
                model, (x,), dynamic_shapes=({0: rows},), strict=True
            )
        program = to_edge(
            program, compile_config=EdgeCompileConfig(_check_ir_validity=False)
        ).exported_program()
        wrappers = [
            n
            for n in program.graph_module.graph.nodes
            if "triton_kernel_wrapper" in str(n.target)
        ]
        self.assertTrue(wrappers)
        kernels = {
            n.kwargs["kernel_idx"]: kernel_side_table.get_kernel(n.kwargs["kernel_idx"])
            for n in wrappers
        }
        swap = q4_zpf16_a8_swap.ReplaceQ4Zpf16A8PrefillWithHelionPass()
        swap(program)
        self.assertEqual(sum(swap.counts.values()), 2)
        for idx, kernel in kernels.items():
            self.assertIs(kernel_side_table.get_kernel(idx), kernel)

    def test_mode_from_compile_spec_and_environment(self):
        spec = CompileSpec(q4_zpf16_a8_swap.COMPILE_SPEC_KEY, b"on")
        self.assertEqual(q4_zpf16_a8_swap.kernel_mode([spec]), "ON")
        off = CompileSpec(q4_zpf16_a8_swap.COMPILE_SPEC_KEY, b"off")
        with unittest.mock.patch.dict(
            "os.environ", {q4_zpf16_a8_swap.ENVIRONMENT_VARIABLE: "on"}
        ):
            self.assertEqual(q4_zpf16_a8_swap.kernel_mode([]), "ON")
            self.assertEqual(q4_zpf16_a8_swap.kernel_mode([off]), "OFF")
        with unittest.mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(q4_zpf16_a8_swap.kernel_mode([]), "OFF")
        with self.assertRaises(ValueError):
            q4_zpf16_a8_swap.kernel_mode(
                [CompileSpec(q4_zpf16_a8_swap.COMPILE_SPEC_KEY, b"static")]
            )
        with unittest.mock.patch.dict("os.environ", {}, clear=True):
            passes = CudaBackend.get_custom_passes([spec])
            names = [type(p).__name__ for p in passes]
            self.assertEqual(
                names[-2:], ["ReplaceQ4Zpf16A8PrefillWithHelionPass", "LowerHelionPass"]
            )
            names = [type(p).__name__ for p in CudaBackend.get_custom_passes([])]
        self.assertNotIn("ReplaceQ4Zpf16A8PrefillWithHelionPass", names)


class SmallMSpliceTest(unittest.TestCase):
    """``splice_small_m_helion_call``'s graph, on CPU: the captured Helion call
    is stood in for by the original op, so the test needs no GPU."""

    def test_cond_on_m_with_pinned_operands(self):
        class Linear(torch.nn.Module):
            def forward(self, x, w):
                return torch.mm(x, w)

        x, w = torch.randn(80, 16), torch.randn(16, 8)
        program = torch.export.export(
            Linear(),
            (x, w),
            dynamic_shapes=({0: torch.export.Dim("m", min=2, max=512)}, None),
        )
        root = program.graph_module
        (mm,) = [n for n in root.graph.nodes if n.target is torch.ops.aten.mm.default]

        def stand_in(graph, node, captured, operands, aligned, m_ranges):
            return node

        with unittest.mock.patch.object(
            q4_zpf16_a8_swap, "splice_helion_call", stand_in
        ):
            q4_zpf16_a8_swap.splice_small_m_helion_call(
                root,
                mm,
                None,
                tuple(mm.args),
                frozenset(),
                ((2, None),),
                128,
                program.graph_signature,
            )
        root.graph.lint()
        root.recompile()
        (cond,) = [
            n for n in root.graph.nodes if n.target is torch.ops.higher_order.cond
        ]
        predicate = cond.args[0]
        self.assertIs(predicate.target, operator.le)
        self.assertEqual(predicate.args[1], 128)
        self.assertEqual(
            [o.target for o in cond.args[3]],
            [torch.ops.prims.inductor_force_stride_order.default] * 2,
        )
        for m in (80, 200):
            x = torch.randn(m, 16)
            (got,) = root(x, w)
            torch.testing.assert_close(got, x @ w)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 9),
    "needs an SM89 GPU, where the small-M configs were tuned and tested",
)
class HelionQ4Zpf16A8SwapSm89Test(unittest.TestCase):
    def test_small_m_on_helion_larger_m_on_the_triton_ops(self):
        # One export at a dynamic M in [65, 512]: each call becomes a torch.cond
        # on M, Helion's flat-K kernel up to the weight's SM89_MAX_M and the
        # Triton op above it; run at both sides of both cutoffs.
        rows = [65, 77, 96, 97, 128, 129, 300, 512]
        swapped = _isolated(256, "ON", True, rows, sm89_tables=True)
        default = _isolated(256, None, True, rows)
        self.assertEqual(
            swapped["counts"],
            {"q4_zpf16_a8_gemm_prefill": 1, "q4_zpf16_a8_gate_up_prefill": 1},
        )
        # the linear's two configs and the gate/up's one: three launches
        self.assertEqual(
            sorted(len(objects) for objects in swapped["objects"].values()), [1, 2]
        )
        if swapped["outputs"] is None:
            return
        for m, got, want in zip(rows, swapped["outputs"], default["outputs"]):
            scale = float(want.float().abs().max())
            torch.testing.assert_close(
                got.float(), want.float(), rtol=2**-6, atol=scale * 2**-6, msg=str(m)
            )
            if m > 128:
                # both calls on their Triton ops
                self.assertTrue(torch.equal(got, want), m)

    def test_static_m_keeps_the_triton_ops(self):
        self.assertEqual(
            _isolated(256, "ON", False, [77], sm89_tables=True)["counts"], {}
        )

    def test_weights_without_sm89_configs_keep_the_triton_ops(self):
        self.assertEqual(_isolated(256, "ON", True, [77])["counts"], {})
