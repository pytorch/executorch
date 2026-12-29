# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Runs the Helion lowering tests for kernels on Helion's CuTe backend."""

import importlib.util
import threading
import unittest
from unittest import mock

import executorch.backends.cuda.tests.test_lower_helion as helion_tests
import torch
from executorch.backends.cuda.cuda_backend import CudaBackend
from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
from executorch.backends.cuda.passes import helion_cute, lower_helion
from executorch.backends.cuda.passes.lower_helion import LowerHelionPass
from executorch.exir import to_edge_transform_and_lower

if (
    importlib.util.find_spec("helion") is None
    or importlib.util.find_spec("cutlass") is None
):
    raise unittest.SkipTest("Helion's CuTe backend is not installed")

# Outside any guard on purpose: a moved private module must fail, not skip.
from helion._compiler.cute.cutedsl_compat import check_cute_backend_requirements
from helion.exc import CuteBackendUnavailable


def _cute_unavailable_reason() -> str | None:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return "an NVIDIA GPU is required"
    if torch.cuda.get_device_capability() < (10, 0):
        return "Helion's CuTe backend targets Blackwell (SM100) GPUs"
    try:
        check_cute_backend_requirements()
    except CuteBackendUnavailable as error:
        # The Buck wheel pin can lag Helion's minimum supported version.
        reason = str(error).split("\n", 1)[0]
        if not reason.startswith(
            "The 'cute' backend cannot run in this environment: "
            "the installed CuTe DSL is too old ("
        ):
            raise
        return reason
    return None


_UNAVAILABLE_REASON = _cute_unavailable_reason()


def _divide(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    result = torch.empty_like(x)
    for tile in helion_tests.hl.tile(x.numel()):
        result[tile] = x[tile] / y[tile]
    return result


def _nibble_rows(
    codes: torch.Tensor, qdata: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """An int8 x int4 linear (Helion's ``helion._testing.cute_int8_kernels.
    nibble_linear_fixed_layout``) whose only runtime size is M: every other
    size and every stride specialized, so Helion's register-MMA lowering takes
    M at run time."""
    m = codes.size(0)
    k = helion_tests.hl.specialize(codes.size(1))
    n = helion_tests.hl.specialize(qdata.size(0))
    helion_tests.hl.specialize(qdata.size(1))
    helion_tests.hl.specialize(scale.size(0))
    helion_tests.hl.specialize(scale.size(1))
    helion_tests.hl.specialize(codes.stride(0))
    helion_tests.hl.specialize(codes.stride(1))
    helion_tests.hl.specialize(qdata.stride(0))
    helion_tests.hl.specialize(qdata.stride(1))
    helion_tests.hl.specialize(scale.stride(0))
    helion_tests.hl.specialize(scale.stride(1))
    blocks = k // 256
    codes_v = codes.view(m, blocks, 2, 128)
    qdata_v = qdata.view(n, blocks, 128)
    out = torch.empty([m, n], dtype=torch.float32, device=codes.device)
    for tile_m, tile_n in helion_tests.hl.tile([m, n]):
        acc = helion_tests.hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for b in helion_tests.hl.grid(blocks):
            dot = helion_tests.hl.zeros([tile_m, tile_n], dtype=torch.int32)
            for tile_j in helion_tests.hl.tile(128, block_size=128):
                packed = qdata_v[tile_n, b, tile_j]
                lo = ((packed & 15).to(torch.int32) * 16 - 128).to(torch.int8)
                hi = ((packed >> 4).to(torch.int32) * 16 - 128).to(torch.int8)
                dot = helion_tests.hl.dot(codes_v[tile_m, b, 0, tile_j], lo.T, acc=dot)
                dot = helion_tests.hl.dot(codes_v[tile_m, b, 1, tile_j], hi.T, acc=dot)
            group = scale[tile_n, b].to(torch.float32)
            acc = acc + dot.to(torch.float32) * group[None, :]
        out[tile_m, tile_n] = acc
    return out


@unittest.skipIf(_UNAVAILABLE_REASON is not None, _UNAVAILABLE_REASON or "")
class LowerHelionCuteTest(helion_tests.LowerHelionTest):
    BACKEND = "cute"
    LAUNCH_MARKER = "helion_cute"

    @unittest.skip("Helion's CuTe attention needs its own flash-attention config")
    def test_attention_export_and_cpp_runtime(self) -> None:
        pass

    def test_mixed_triton_and_cute_export_and_cpp_runtime(self) -> None:
        helion = helion_tests.helion
        triton_kernel = helion.kernel(
            backend="triton",
            config=helion.Config(block_sizes=[256]),
            static_shapes=True,
        )(helion_tests._add)
        cute_kernel = self._kernel(
            helion_tests._add, helion.Config(block_sizes=[256]), static_shapes=True
        )
        x = torch.randn(2, 257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                first = triton_kernel(x[0], x[1])
                return cute_kernel(first, x[1])

        self._export_and_run(Model(), x, x[0] + 2 * x[1])

    def test_exported_division_is_the_launcher_s(self) -> None:
        """An exported kernel divides as Helion's launcher compiles it, bit for
        bit: an fp32 ``/`` as div.full.f32 by default (Triton's ``/``) and as
        div.rn.f32 (eager's) with ``cute_exact_division``, on quotients where
        the two differ."""
        helion = helion_tests.helion
        generator = torch.Generator("cuda").manual_seed(0)
        inputs = torch.rand(2, 65536, device="cuda", generator=generator) + 1
        x, y = inputs[0], inputs[1]
        jit = {}
        for exact in (False, True):
            kernel = helion.kernel(
                backend="cute",
                config=helion.Config(block_sizes=[256]),
                static_shapes=True,
                cute_exact_division=exact,
            )(_divide)
            jit[exact] = kernel(x, y)

            class Model(torch.nn.Module):
                def forward(self, inputs):
                    return kernel(inputs[0], inputs[1])  # noqa: B023

            with self.subTest(cute_exact_division=exact):
                self._export_and_run(Model(), inputs, jit[exact], rtol=0, atol=0)
        self.assertTrue(torch.equal(jit[True], x / y))
        self.assertFalse(torch.equal(jit[False], jit[True]))

    def test_aligned_intermediate_view_export_and_cpp_runtime(self) -> None:
        kernel = self._kernel(
            helion_tests._add,
            helion_tests.helion.Config(block_sizes=[256]),
            static_shapes=True,
        )
        x = torch.randn(261, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                view = x.sin()[4:]
                return kernel(view, view)

        with mock.patch.object(
            helion_cute, "export_cute_call", wraps=helion_cute.export_cute_call
        ) as export_call:
            self._export_and_run(Model(), x, x.sin()[4:] * 2)
        # the aligned arguments
        self.assertEqual(export_call.call_args.args[4], frozenset({0, 1}))

    def test_chained_calls_share_one_launch(self) -> None:
        # Before lowering, the first call's result has no proven storage.
        # Both calls must use the weaker alignment and share one launch.
        kernel = self._kernel(
            helion_tests._add,
            helion_tests.helion.Config(block_sizes=[256]),
            static_shapes=True,
        )
        x = torch.randn(257, device="cuda")
        w = torch.randn(257, device="cuda")

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("w", w)

            def forward(self, x):
                return kernel(kernel(x, self.w), self.w)

        program = torch.export.export(Model(), (x,), strict=True)
        with mock.patch.object(
            helion_cute, "export_cute_call", wraps=helion_cute.export_cute_call
        ) as export_call:
            LowerHelionPass()(program)
        self.assertEqual(
            [call.args[4] for call in export_call.call_args_list],
            [frozenset({1}), frozenset({1})],
        )
        self.assertEqual(len(helion_cute._STATE.program_launches()), 1)
        self._export_and_run(Model(), x, x + w * 2)

    def test_two_distinct_cute_launches_export_and_cpp_runtime(self) -> None:
        add = self._kernel(
            helion_tests._add,
            helion_tests.helion.Config(block_sizes=[256]),
            static_shapes=True,
        )
        scale = self._kernel(
            helion_tests._increment_and_double,
            helion_tests.helion.Config(block_sizes=[256]),
            static_shapes=True,
        )
        x = torch.randn(2, 257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                working = x[1].clone()
                return add(x[0], scale(working))

        self._export_and_run(Model(), x, x[0] + (x[1] + 1) * 2)

    def test_two_methods_use_distinct_cute_launches(self) -> None:
        add = self._kernel(
            helion_tests._add,
            helion_tests.helion.Config(block_sizes=[256]),
            static_shapes=True,
        )
        double = self._kernel(
            helion_tests._increment_and_double,
            helion_tests.helion.Config(block_sizes=[256]),
            static_shapes=True,
        )
        x = torch.randn(257, device="cuda")

        class Add(torch.nn.Module):
            def forward(self, x):
                return add(x, x)

        class Double(torch.nn.Module):
            def forward(self, x):
                return double(x.clone())

        models = {"forward": Add(), "second": Double()}
        linked: set[tuple[str, ...]] = set()
        program_link_options = helion_cute.program_link_options

        def record_links():
            directories, libraries = program_link_options()
            if libraries:
                linked.add(tuple(libraries))
            return directories, libraries

        with mock.patch.object(
            helion_cute, "program_link_options", side_effect=record_links
        ):
            program = to_edge_transform_and_lower(
                {
                    name: torch.export.export(model, (x,), strict=True)
                    for name, model in models.items()
                },
                partitioner={
                    name: [
                        CudaPartitioner(
                            [CudaBackend.generate_method_name_compile_spec(name)]
                        )
                    ]
                    for name in models
                },
            ).to_executorch()

        self.assertEqual(len(linked), 2)
        for libraries in linked:
            self.assertEqual(len(libraries), 2)
            self.assertEqual(libraries[-1], helion_cute._RUNTIME_LIBRARY)
        for name, expected in {"forward": x * 2, "second": (x + 1) * 2}.items():
            for (output,) in helion_tests._run_twice(program, x, method_name=name):
                torch.testing.assert_close(torch.from_numpy(output), expected.cpu())

    def test_one_kernel_two_layouts_export_and_cpp_runtime(self) -> None:
        # One kernel called with two argument layouts exports two
        # launches of that kernel into one program.
        add = self._kernel(
            helion_tests._add,
            helion_tests.helion.Config(block_sizes=[256]),
            static_shapes=True,
        )
        x = torch.randn(2, 512, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                return add(x[0, :257], x[1, :257]), add(x[0], x[1])

        program = torch.export.export(Model(), (x,), strict=True)
        LowerHelionPass()(program)
        self.assertEqual(len(helion_cute._STATE.program_launches()), 2)
        self._export_and_run(Model(), x, (x[0, :257] + x[1, :257], x[0] + x[1]))

    def test_view_buffer_export_and_cpp_runtime(self) -> None:
        # A buffer that is a view at an offset that is not 16-byte aligned
        # is compiled for element alignment and still runs correctly.
        kernel = self._kernel(
            helion_tests._add,
            helion_tests.helion.Config(block_sizes=[256]),
            static_shapes=True,
        )
        x = torch.randn(257, device="cuda")
        storage = torch.randn(259, device="cuda")

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("w", storage[1:258])

            def forward(self, x):
                return kernel(x, self.w)

        self._export_and_run(Model(), x, x + storage[1:258])

    def test_rejects_dynamic_shapes(self) -> None:
        # A kernel defined with static_shapes=True is compiled for one set of
        # sizes; only a static_shapes=False kernel can serve a runtime size.
        from torch.export import Dim

        kernel = self._kernel(
            helion_tests._add,
            helion_tests.helion.Config(block_sizes=[256]),
            static_shapes=True,
        )
        x = torch.randn(64, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                return kernel(x, x)

        program = torch.export.export(
            Model(),
            (x,),
            dynamic_shapes={"x": {0: Dim("m", min=1, max=256)}},
            strict=True,
        )
        with self.assertRaisesRegex(
            NotImplementedError, "needs a kernel defined with static_shapes=False"
        ):
            LowerHelionPass()(program)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
        "Helion's register-MMA lowering takes a runtime M on SM120",
    )
    def test_lowering_checks_the_declared_m_range(self) -> None:
        """A root-graph dynamic-M CuTe launch is checked against the program's
        own declared range, not only the shape env's bound on the size symbol,
        which starts at 2 even for a dimension declared with min=1: the lowering
        refuses the call at min=1, whose launches start at M = 2 (Helion
        specializes sizes 0 and 1), and lowers it at min=2."""
        from torch.export import Dim

        helion = helion_tests.helion
        codes = torch.randint(-8, 9, (200, 1024), dtype=torch.int8, device="cuda")
        qdata = torch.randint(0, 256, (384, 512), dtype=torch.uint8, device="cuda")
        scale = torch.full((384, 4), 2.0**-6, dtype=torch.float16, device="cuda")
        # Helion's own runtime-M config for this kernel (its
        # test_one_compiled_kernel_runs_every_runtime_m)
        kernel = helion.kernel(
            _nibble_rows,
            backend="cute",
            static_shapes=False,
            configs=[
                helion.Config(
                    block_sizes=[64, 128],
                    cute_mma_dag="warp",
                    cute_mma_dag_warps=4,
                    cute_mma_dag_stages=2,
                    cute_mma_dag_loads="tma",
                )
            ],
        )

        class Model(torch.nn.Module):
            def forward(self, codes, qdata, scale):
                return kernel(codes, qdata, scale)

        for low in (1, 2):
            with self.subTest(low=low):
                program = torch.export.export(
                    Model(),
                    (codes, qdata, scale),
                    dynamic_shapes={
                        "codes": {0: Dim("m", min=low, max=512)},
                        "qdata": None,
                        "scale": None,
                    },
                    strict=True,
                )
                # As a pass that places such a call does, name its operands
                # aligned: the graph inference proves nothing for an operand of
                # a dynamic size, and the kernel's tensor-map loads need 16 bytes.
                (call,) = [
                    n
                    for n in program.graph_module.graph.nodes
                    if str(n.target) in lower_helion.HELION_HOP_NAMES
                ]
                call.meta[lower_helion.ALIGNED_OPERANDS_META] = frozenset(
                    n.name
                    for n in program.graph_module.graph.nodes
                    if n.op == "placeholder"
                )
                (constraint,) = program.range_constraints.values()
                self.assertEqual(int(constraint.lower), low)
                if low == 1:
                    with self.assertRaisesRegex(NotImplementedError, "declares M >= 1"):
                        LowerHelionPass()(program)
                    continue
                LowerHelionPass()(program)
                targets = [str(n.target) for n in program.graph_module.graph.nodes]
                self.assertFalse(
                    any(t in lower_helion.HELION_HOP_NAMES for t in targets), targets
                )
                self.assertTrue(any("helion_cute" in t for t in targets), targets)

    def test_lowering_checks_the_declared_m_range_in_a_cond_branch(self) -> None:
        # An unrelated flag leaves M=1 reachable. Use a fixed-size output so
        # Dynamo need not embed M in a nested Helion HOP's output_spec.
        kernel = self._kernel(
            helion_tests._scaled_tile_index,
            helion_tests.helion.Config(block_sizes=[128]),
            static_shapes=False,
        )

        class Model(torch.nn.Module):
            def forward(self, flag, x, y):
                return torch.cond(
                    flag, lambda x, y: kernel(x, y), lambda x, y: y.neg(), (x, y)
                )

        program = torch.export.export(
            Model(),
            (
                torch.tensor(True, device="cuda"),
                torch.rand(8, device="cuda"),
                torch.rand(128, device="cuda"),
            ),
            dynamic_shapes=(None, {0: torch.export.Dim("m", min=1, max=16)}, None),
            strict=True,
        )
        (branch,) = [
            module
            for module in program.graph_module.modules()
            if isinstance(module, torch.fx.GraphModule)
            and any(
                str(n.target) in lower_helion.HELION_HOP_NAMES
                for n in module.graph.nodes
            )
        ]
        self.assertIsNot(branch, program.graph_module)
        with self.assertRaisesRegex(NotImplementedError, "declares M >= 1"):
            LowerHelionPass()(program)

    def test_rejects_windows_target(self) -> None:
        kernel = self._kernel(
            helion_tests._add,
            helion_tests.helion.Config(block_sizes=[256]),
            static_shapes=True,
        )
        x = torch.randn(257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                return kernel(x, x)

        program = torch.export.export(Model(), (x,), strict=True)
        with self.assertRaisesRegex(NotImplementedError, "Linux-only"):
            LowerHelionPass(target_platform="windows")(program)

    def test_eager_launch_rejects_unaligned_input(self) -> None:
        kernel = self._kernel(
            helion_tests._add,
            helion_tests.helion.Config(block_sizes=[256]),
            static_shapes=True,
        )
        x = torch.randn(257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                return kernel(x, x)

        program = torch.export.export(Model(), (x,), strict=True)
        LowerHelionPass()(program)
        storage = torch.randn(258, device="cuda")
        # Helion's export checks the call as its C launcher does
        with self.assertRaisesRegex(ValueError, "does not have the"):
            program.module()(storage[1:])

    def test_reexport_after_archive_deleted(self) -> None:
        kernel = self._kernel(
            helion_tests._add,
            helion_tests.helion.Config(block_sizes=[256]),
            static_shapes=True,
        )
        # A size no other test uses, so the launch exports here first.
        x = torch.randn(259, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                return kernel(x, x)

        with helion_cute._STATE.lock:
            before = set(helion_cute._STATE.exported)
        program = torch.export.export(Model(), (x,), strict=True)
        LowerHelionPass()(program)
        with helion_cute._STATE.lock:
            new = set(helion_cute._STATE.exported) - before
        self.assertEqual(len(new), 1)
        exported = helion_cute._STATE.exported[new.pop()]
        archive = exported.library_directory / f"lib{exported.library}.a"
        archive.unlink()
        program = torch.export.export(Model(), (x,), strict=True)
        LowerHelionPass()(program)
        rebuilt = (
            helion_cute._STATE.exported[exported.library].library_directory
            / f"lib{exported.library}.a"
        )
        self.assertTrue(rebuilt.is_file())
        torch.testing.assert_close(program.module()(x), x * 2)

    def test_export_visible_process_wide_links_per_program(self) -> None:
        # The hand-off contract other threads rely on: the exported op
        # and its shim declaration are process-wide, visible from any
        # thread's link context, while the fallback-kernel entry and the
        # archives link only into the program that recorded the launch.
        # (Concurrent full lowerings
        # still race inside torch's own global registrations, before any of
        # this state is read.)
        kernel = self._kernel(
            helion_tests._add,
            helion_tests.helion.Config(block_sizes=[256]),
            static_shapes=True,
        )
        x = torch.randn(257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                return kernel(x, x)

        program = torch.export.export(Model(), (x,), strict=True)
        LowerHelionPass()(program)
        launches = list(helion_cute._STATE.program_launches().values())
        self.assertEqual(len(launches), 1)
        (exported,) = launches
        seen = []

        def observe() -> None:
            # No link context on this thread yet: if Inductor's config were
            # process-wide, the main thread's patch would be visible here.
            outside = torch._inductor.config.aot_inductor.custom_ops_to_c_shims.get(
                exported.op
            )
            with helion_cute.link_exported_launches():
                shims = torch._inductor.config.aot_inductor.custom_ops_to_c_shims
                seen.append(
                    (
                        outside,
                        shims.get(exported.op),
                        helion_cute.program_link_options(),
                    )
                )

        with helion_cute.link_exported_launches():
            fallbacks = helion_cute.exported_fallback_kernels()
            thread = threading.Thread(target=observe)
            thread.start()
            thread.join(timeout=60)
        self.assertFalse(thread.is_alive())
        ((outside_shim, shim, options),) = seen
        self.assertIsNone(outside_shim)
        self.assertIn(f"helion_cute::{exported.library}", fallbacks)
        self.assertEqual(shim, [exported.shim_declaration])
        # Archives are per program: another thread links none of them
        # unless its own program recorded the launch.
        self.assertEqual(options, ([], []))

    def test_prelowered_program_still_links_and_runs(self) -> None:
        # Lowering once by hand leaves helion_cute ops and no Helion calls;
        # the backend's own pass run must still link their archives.
        kernel = self._kernel(
            helion_tests._add,
            helion_tests.helion.Config(block_sizes=[256]),
            static_shapes=True,
        )
        x = torch.randn(257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                return kernel(x, x)

        program = torch.export.export(Model(), (x,), strict=True)
        LowerHelionPass()(program)
        edge = to_edge_transform_and_lower(
            program,
            partitioner=[
                CudaPartitioner(
                    [CudaBackend.generate_method_name_compile_spec("forward")]
                )
            ],
        )
        first, _second = helion_tests._run_twice(edge.to_executorch(), x)
        torch.testing.assert_close(torch.as_tensor(first[0], device="cuda"), x * 2)
        # The flag that keeps this program out of the PTX fallback set.
        self.assertTrue(helion_cute.last_program_had_launches())
