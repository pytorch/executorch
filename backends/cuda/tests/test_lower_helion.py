# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
import operator
import os
import subprocess
import sys
import tempfile
import threading
import types
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import sympy
import torch
import triton
import triton.language as tl
from executorch.backends.aoti import aoti_backend
from executorch.backends.cuda import cuda_backend
from executorch.backends.cuda.cuda_backend import CudaBackend
from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
from executorch.backends.cuda.passes import helion_cute, lower_helion
from executorch.backends.cuda.passes.lower_helion import LowerHelionPass
from executorch.exir import EdgeCompileConfig, to_edge, to_edge_transform_and_lower
from executorch.exir.backend.compile_spec_schema import CompileSpec
from executorch.exir.dialects._ops import ops
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx import Graph, GraphModule
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.node import map_arg
from triton.runtime.jit import JITFunction

try:
    import helion
    import helion.language as hl
except ImportError as error:
    # Helion is an optional dependency of the CUDA backend.
    raise unittest.SkipTest(f"Helion is not installed: {error}") from error

# Outside the guard on purpose: Helion being present but its private capture
# modules having moved must fail this test, not skip the whole file.
from helion._compiler._dynamo.higher_order_ops import (
    helion_kernel_side_table,
    helion_kernel_wrapper_functional,
)
from helion.runtime.kernel import BoundKernel


def _run_twice(
    program,
    inputs: torch.Tensor,
    second_inputs: torch.Tensor | None = None,
    *,
    method_name: str = "forward",
) -> list[list[np.ndarray]]:
    """Run a method twice; each run returns all of the method's outputs.

    The second run uses `second_inputs` when given (for dynamic shapes),
    otherwise it repeats `inputs`, which also catches state leaking
    between runs for stateful models.
    """
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "model.pte").write_bytes(program.buffer)
        program.write_tensor_data_to_file(directory)
        runner = os.environ.get("RUN_CUDA_PROGRAM")
        if runner is None:
            # The pip package's Python runtime includes the CUDA backend.
            from executorch.runtime import Runtime

            method = (
                Runtime.get()
                .load_program(root / "model.pte", data_path=root / "aoti_cuda_blob.ptd")
                .load_method(method_name)
            )
            runs = [inputs, second_inputs if second_inputs is not None else inputs]
            return [
                [output.cpu().numpy() for output in method.execute([run.cpu()])]
                for run in runs
            ]
        # In Buck, LibTorch and the CUDA shims define the same aoti_torch_*
        # symbols, so the program runs in a LibTorch-free process.
        second = second_inputs if second_inputs is not None else inputs
        np.save(root / "input.npy", inputs.cpu().numpy())
        np.save(root / "input2.npy", second.cpu().numpy())
        subprocess.run([runner, directory, method_name], check=True, timeout=120)

        def load_outputs(prefix: str) -> list[np.ndarray]:
            outputs = [np.load(root / f"{prefix}.npy")]
            index = 1
            while (root / f"{prefix}_{index}.npy").exists():
                outputs.append(np.load(root / f"{prefix}_{index}.npy"))
                index += 1
            return outputs

        return [load_outputs("output"), load_outputs("output2")]


def _add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    result = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        result[tile] = x[tile] + y[tile]
    return result


def _increment(x: torch.Tensor) -> None:
    for tile in hl.tile(x.numel()):
        x[tile] = x[tile] + 1


def _increment_and_double(x: torch.Tensor) -> torch.Tensor:
    result = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        x[tile] = x[tile] + 1
        result[tile] = x[tile] * 2
    return result


def _increment_and_return(x: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.numel()):
        x[tile] = x[tile] + 1
    return x


def _fill_from(cache: torch.Tensor, x: torch.Tensor) -> None:
    for tile_m, tile_n in hl.tile([x.size(0), x.size(1)]):
        cache[tile_m, tile_n] = x[tile_m, tile_n] + 1


def _add_specialized_m(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    result = torch.empty_like(x)
    m = hl.specialize(x.size(0))
    for tile in hl.tile(m):
        result[tile] = x[tile] + y[tile]
    return result


def _add_2d(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    result = torch.empty_like(x)
    for tile_m, tile_n in hl.tile([x.size(0), x.size(1)]):
        result[tile_m, tile_n] = x[tile_m, tile_n] + y[tile_m, tile_n]
    return result


def _scaled_tile_index(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    result = torch.empty_like(y)
    for tile in hl.tile(y.size(0)):
        index = 3 * tile.index
        result[tile] = hl.load(x, [index], extra_mask=index < x.size(0))
    return result


def _shifted_tile_index(x: torch.Tensor) -> torch.Tensor:
    result = torch.empty_like(x)
    for tile in hl.tile(129, x.size(0) + 129):
        index = tile.index - 129
        valid = index < x.size(0)
        values = hl.load(x, [index], extra_mask=valid)
        hl.store(result, [index], values, extra_mask=valid)
    return result


def _increment_2d(x: torch.Tensor) -> None:
    for tile_m, tile_n in hl.tile([x.size(0), x.size(1)]):
        x[tile_m, tile_n] = x[tile_m, tile_n] + 1


def _add3(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    result = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        result[tile] = x[tile] + y[tile] + z[tile]
    return result


def _scale(x: torch.Tensor, scale: float) -> torch.Tensor:
    result = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        result[tile] = x[tile] * scale
    return result


def _two_outputs(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    first = torch.empty_like(x)
    second = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        first[tile] = x[tile] + 1
        second[tile] = x[tile] * 2
    return first, second


def _attention(q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor):
    """Flash attention with an online softmax, after Helion's attention example."""
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = 1.0 / math.sqrt(head_dim) * 1.44269504  # log2(e)
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        q = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(n_dim):
            k = k_view[tile_b, tile_n, :]
            qk = torch.bmm(q * qk_scale, k.transpose(1, 2), torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp2(qk - m_ij[:, :, None])
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + torch.sum(p, -1)
            v = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc * alpha[:, :, None], p.to(v.dtype), v)
            m_i = m_ij
        out[tile_b, tile_m, :] = (acc / l_i[:, :, None]).to(out.dtype)
    return out.view(q_in.size())


def _depthwise_conv1d(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Valid depthwise 1-D convolution: x [C, T + K - 1], weight [C, K]."""
    channels = x.size(0)
    width = hl.specialize(weight.size(1))
    length = x.size(1) - width + 1
    out = torch.empty([channels, length], dtype=x.dtype, device=x.device)
    for tile_c, tile_t in hl.tile([channels, length]):
        acc = hl.zeros([tile_c, tile_t], dtype=torch.float32)
        for k in hl.static_range(width):
            window = hl.load(x, [tile_c, tile_t.index + k])
            acc = acc + window.to(torch.float32) * weight[tile_c, k][:, None]
        out[tile_c, tile_t] = acc.to(out.dtype)
    return out


class HelionLaunchContractTest(unittest.TestCase):
    def test_accepts_ordinary_launch(self) -> None:
        source = "def add(x):\n    _launcher(k, (1,), x, num_warps=4, num_stages=1, launch_cooperative_grid=False)\n"
        self.assertIsNone(lower_helion._check_single_launch_site(source, "add"))

    def test_rejects_unsupported_launch_options(self) -> None:
        for option in (
            "launch_cooperative_grid=True",
            "num_ctas=2",
            "launch_pdl=True",
            "_persistent_state_specs=states",
            "_minimum_resident_programs=4",
            "**options",
        ):
            with self.subTest(option=option):
                with self.assertRaisesRegex(NotImplementedError, "launch option"):
                    lower_helion._check_single_launch_site(
                        f"def add(x):\n    _launcher(k, (1,), x, {option})\n", "add"
                    )

    def test_index_range_bounds_offsets(self) -> None:
        # The bound measures both the largest element offset and the
        # element count of the tensors a launch indexes.
        def kernel_with(index_dtype):
            return SimpleNamespace(
                settings=SimpleNamespace(backend="triton", index_dtype=index_dtype)
            )

        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        with FakeTensorMode(shape_env=shape_env):

            def bounded_sym(compiler_max):
                sym = shape_env.create_unbacked_symint()
                shape_env.constrain_symbol_range(
                    sym.node.expr, compiler_min=1, compiler_max=compiler_max
                )
                return sym

            bounded = torch.empty(bounded_sym(256), 64, device="cuda")
            unbounded = torch.empty(
                shape_env.create_unbacked_symint(), 64, device="cuda"
            )
            strided = torch.empty_strided(
                (bounded_sym(256), 2), (2**24, 1), device="cuda"
            )
            edge = torch.empty_strided((bounded_sym(128), 2), (2**24, 1), device="cuda")
            past_edge = torch.empty_strided(
                (bounded_sym(129), 2), (2**24, 1), device="cuda"
            )
            many = torch.empty(bounded_sym(2**25), 64, device="cuda")
            for tensors in ([strided], [past_edge], [many]):
                with self.subTest(tensors=[tuple(t.shape) for t in tensors]):
                    with self.assertRaisesRegex(NotImplementedError, r"2\*\*31 - 1"):
                        lower_helion._check_index_range(kernel_with(None), tensors)
            for tensors in ([unbounded], [bounded, unbounded]):
                with self.subTest(tensors=[tuple(t.shape) for t in tensors]):
                    with self.assertRaisesRegex(NotImplementedError, "unbounded"):
                        lower_helion._check_index_range(kernel_with(None), tensors)
            lower_helion._check_index_range(kernel_with(None), [bounded, edge])
            lower_helion._check_index_range(
                kernel_with(torch.int64), [strided, past_edge, many]
            )
            with self.assertRaisesRegex(NotImplementedError, "unbounded"):
                lower_helion._check_index_range(kernel_with(torch.int64), [unbounded])

    def test_index_range_rejects_unproven_index_expression(self) -> None:
        @triton.jit
        def device_kernel(x, result):
            data_dependent = tl.load(x)
            tl.store(result + data_dependent, 1)

        with self.assertRaisesRegex(
            NotImplementedError, "unsupported indexing expression"
        ):
            lower_helion._check_triton_index_arithmetic(
                device_kernel, (1,), (torch.empty(1), torch.empty(1)), {}
            )

    def test_index_arithmetic_accepts_short_triton_ranges(self) -> None:
        @triton.jit
        def flattened_inner_tile(x, n):
            for block in tl.range(tl.cdiv(n, 128), num_stages=2):
                index = block * 128 + tl.arange(0, 128)
                tl.store(x + index, 1, index < n)

        @triton.jit
        def nonzero_start(x, n):
            for index in tl.range(1, n):
                tl.store(x + index, 1)

        for kernel in (flattened_inner_tile, nonzero_start):
            with self.subTest(kernel=kernel.__name__):
                lower_helion._check_triton_index_arithmetic(
                    kernel, (1,), (torch.empty(257), 257), {}
                )

    def test_index_arithmetic_rejects_non_signed_index_paths(self) -> None:
        @triton.jit
        def signed_index(x, n):
            index = (tl.zeros((1,), tl.int32) + tl.full((1,), n - 1, tl.int32)).to(
                tl.int32
            )
            tl.store(x + index, 1)

        @triton.jit
        def float_index(x, n):
            index = (tl.zeros((1,), tl.float32) + tl.full((1,), n - 1, tl.int32)).to(
                tl.int32
            )
            tl.store(x + index, 1)

        @triton.jit
        def narrow_index(x, n):
            index = tl.arange(0, 128).to(tl.int16).to(tl.int32)
            tl.store(x + index, 1, index < n)

        @triton.jit
        def unsigned_arg(x, n: tl.uint32):
            tl.store(x + (n - 1), 1)

        n = 16777220
        self.assertEqual(int(torch.tensor(n - 1, dtype=torch.float32)), n)
        args = (torch.empty(n, device="meta"), n)
        lower_helion._check_triton_index_arithmetic(signed_index, (1,), args, {})
        for kernel, dtype in (
            (float_index, "float32"),
            (narrow_index, "int16"),
            (unsigned_arg, "uint32"),
        ):
            with (
                self.subTest(dtype=dtype),
                self.assertRaisesRegex(NotImplementedError, dtype),
            ):
                lower_helion._check_triton_index_arithmetic(kernel, (1,), args, {})

    def test_index_arithmetic_accepts_generated_dynamic_pid_ceildiv(self) -> None:
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        _BLOCK_SIZE_0 = tl.constexpr(16)

        @triton.jit
        def flattened_grid(x, x_size_0):
            # The dynamic-M Helion grid uses this result as a divisor.
            num_blocks_0 = x_size_0 // _BLOCK_SIZE_0 + (x_size_0 % _BLOCK_SIZE_0 != 0)
            pid_0 = tl.program_id(0) % num_blocks_0
            pid_1 = tl.program_id(0) // num_blocks_0
            indices_0 = (pid_0 * _BLOCK_SIZE_0 + tl.arange(0, _BLOCK_SIZE_0)).to(
                tl.int32
            )
            tl.store(x + (indices_0 * 256 + pid_1 * 64), 1, indices_0 < x_size_0)

        x = torch.empty(64)
        env = ShapeEnv()
        mode = FakeTensorMode(shape_env=env, static_shapes=False)
        x_size_0 = mode.from_tensor(x).shape[0]
        env.constrain_symbol_range(x_size_0.node.expr, compiler_min=2, compiler_max=256)
        self.assertIsNone(
            lower_helion._check_triton_index_arithmetic(
                flattened_grid, (64,), (x, x_size_0), {}
            )
        )

    def test_index_arithmetic_rejects_unproven_pid_ceildiv(self) -> None:
        block = tl.constexpr(16)
        zero_block = tl.constexpr(0)
        other_block = tl.constexpr(32)

        @triton.jit
        def ceildiv(x, n):
            tl.store(x + (n // block + (n % block != 0)), 1)

        @triton.jit
        def unsigned_extent(x, n: tl.uint32):
            tl.store(x + (n // block + (n % block != 0)), 1)

        @triton.jit
        def float_extent(x, n: tl.float32):
            tl.store(x + (n // block + (n % block != 0)), 1)

        @triton.jit
        def zero_divisor(x, n):
            tl.store(x + (n // zero_block + (n % zero_block != 0)), 1)

        @triton.jit
        def mismatched_divisor(x, n):
            tl.store(x + (n // block + (n % other_block != 0)), 1)

        @triton.jit
        def cast_remainder_operand(x, n):
            tl.store(x + (n // block + (n.to(tl.int16) % block != 0)), 1)

        @triton.jit
        def pointer_alias(x, other):
            n = other
            tl.store(x + (n // block + (n % block != 0)), 1)

        @triton.jit
        def block_argument(x, n, block: tl.constexpr):
            tl.store(x + (n // block + (n % block != 0)), 1)

        x = torch.empty(1)
        for kernel, args, diagnostic in (
            (ceildiv, (-1,), "nonnegative extent"),
            (ceildiv, (2**31,), "exceeds signed int32"),
            (unsigned_extent, (1,), "uint32"),
            (float_extent, (1,), "float32"),
            (zero_divisor, (1,), "positive divisor"),
            (mismatched_divisor, (1,), "unsupported indexing expression"),
            (cast_remainder_operand, (1,), "unsupported indexing expression"),
            (pointer_alias, (x,), "unassigned integer launch argument"),
            (block_argument, (1, 16), "integer constexpr capture"),
        ):
            with (
                self.subTest(kernel=kernel.__name__, args=args),
                self.assertRaisesRegex(NotImplementedError, diagnostic),
            ):
                lower_helion._check_triton_index_arithmetic(
                    kernel, (1,), (x, *args), {}
                )

    def test_new_shape_guard_on_exported_size_is_rejected(self) -> None:
        # int() on a backed size records an equality guard and replaces
        # the symbol; the check must use the symbols recorded before.
        from torch.export import Dim

        class Model(torch.nn.Module):
            def forward(self, x, y):
                return x + 1, y + 1

        program = torch.export.export(
            Model(),
            (torch.randn(64), torch.randn(32)),
            dynamic_shapes={
                "x": {0: Dim("m", min=1, max=256)},
                "y": {0: Dim("n", min=1, max=256)},
            },
            strict=True,
        )
        placeholders = [
            n for n in program.graph_module.graph.nodes if n.op == "placeholder"
        ]
        fake_x, fake_y = (n.meta["val"] for n in placeholders[:2])
        snapshot = lower_helion._record_shape_guards((fake_x,))
        int(fake_y.shape[0])
        lower_helion._check_no_new_shape_guards(snapshot)
        int(fake_x.shape[0])
        with self.assertRaisesRegex(NotImplementedError, "assumes"):
            lower_helion._check_no_new_shape_guards(snapshot)

    def test_changed_symbol_range_without_guard_is_rejected(self) -> None:
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        size = shape_env.create_unbacked_symint()
        with FakeTensorMode(shape_env=shape_env):
            fake = torch.empty(size)
        snapshot = lower_helion._record_shape_guards((fake,))
        shape_env.constrain_symbol_range(
            size.node.expr, compiler_min=2, compiler_max=64
        )
        self.assertEqual(len(shape_env.guards), snapshot[0].guard_count)
        self.assertEqual(
            shape_env.num_deferred_runtime_asserts, snapshot[0].deferred_assert_count
        )
        with self.assertRaisesRegex(NotImplementedError, "changed the range"):
            lower_helion._check_no_new_shape_guards(snapshot)

    def test_deferred_runtime_assert_without_guard_is_rejected(self) -> None:
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        size = shape_env.create_unbacked_symint()
        with FakeTensorMode(shape_env=shape_env):
            fake = torch.empty(size)
        snapshot = lower_helion._record_shape_guards((fake,))
        torch._check(size % 2 == 0)
        self.assertEqual(len(shape_env.guards), snapshot[0].guard_count)
        with self.assertRaisesRegex(NotImplementedError, "deferred runtime assert"):
            lower_helion._check_no_new_shape_guards(snapshot)

    def test_rejects_missing_or_multiple_launches(self) -> None:
        for body in ("return x", "_launcher(k, (1,), x)\n    _launcher(k, (1,), x)"):
            with self.subTest(body=body):
                with self.assertRaisesRegex(
                    NotImplementedError, "single Triton launch"
                ):
                    lower_helion._check_single_launch_site(
                        f"def add(x):\n    {body}\n", "add"
                    )
        with self.assertRaisesRegex(ValueError, "entrypoint"):
            lower_helion._check_single_launch_site(
                "def other(x):\n    return x\n", "add"
            )

    def test_binds_helion_jit_helpers_to_global_names(self) -> None:
        source = (
            "from helion.runtime.triton import helpers as helion_triton_helpers\n"
            "def f(x):\n"
            "    return helion_triton_helpers.max_propagate_nan(x, 0)\n"
        )
        bound = lower_helion._bind_helion_jit_helpers(source)
        self.assertIn(
            "max_propagate_nan = helion_triton_helpers.max_propagate_nan", bound
        )
        self.assertIn("return max_propagate_nan(x, 0)", bound)

    def test_rejects_old_helion_version(self) -> None:
        requirement = "Helion 1.6.5 or newer; found Helion 1.5.2"
        with mock.patch.object(
            lower_helion.importlib.metadata,
            "version",
            return_value="1.5.2",
        ):
            with self.assertRaisesRegex(RuntimeError, requirement):
                lower_helion._check_helion_version()
            # The check is wired into capture-module loading, not only a
            # standalone helper nobody calls.
            lower_helion._helion_capture_modules.cache_clear()
            try:
                with self.assertRaisesRegex(RuntimeError, requirement):
                    lower_helion._helion_capture_modules()
            finally:
                lower_helion._helion_capture_modules.cache_clear()

    def test_helion_version_by_its_whole_version(self) -> None:
        # Only the published minimum is accepted without a warning.
        for version, outcome in (
            ("1.6.5", None),
            ("1.6.5.dev99+g02864129c", "refused"),
            ("1.6.5.dev99", "refused"),
            ("1.6.5rc1", "refused"),
            ("1.6.4", "refused"),
            ("1.6.3", "refused"),
            ("1.5.2", "refused"),
            ("not a version", "refused"),
            ("1.6.5+g0123abcde", "warns"),
            ("1.6.6.dev3+g0123abcde", "warns"),
            ("1.6.6", "warns"),
            ("1.7.0", "warns"),
        ):
            with self.subTest(version=version), mock.patch.object(
                lower_helion.importlib.metadata, "version", return_value=version
            ), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                if outcome == "refused":
                    with self.assertRaisesRegex(RuntimeError, "or newer; found Helion"):
                        lower_helion._check_helion_version()
                else:
                    lower_helion._check_helion_version()
                newer = [
                    w
                    for w in caught
                    if "newer than the tested version" in str(w.message)
                ]
                self.assertEqual(bool(newer), outcome == "warns")

    def test_the_cuda_ci_installs_the_minimum(self) -> None:
        workflow = (
            Path(__file__).resolve().parents[3] / ".github" / "workflows" / "cuda.yml"
        )
        if not workflow.exists():
            self.skipTest(
                "no .github/workflows/cuda.yml beside the tests (an internal build)"
            )
        self.assertIn(
            f'pip install --no-deps "helion=={lower_helion._MIN_HELION_VERSION}"',
            workflow.read_text(),
        )

    def test_rejects_placeholder_mutation(self) -> None:
        graph = Graph()
        x, y = graph.placeholder("x"), graph.placeholder("y")
        copied = graph.call_function(torch.ops.aten.copy_.default, (x, y))
        graph.output((copied,))
        traced = torch.fx.GraphModule({}, graph)
        with self.assertRaisesRegex(NotImplementedError, "write to an input"):
            lower_helion._check_no_placeholder_mutation(traced, "add")

    def test_rejects_helper_name_clash(self) -> None:
        source = (
            "from helion.runtime.triton import helpers as helion_triton_helpers\n"
            "max_propagate_nan = 0\n"
            "def f(x):\n"
            "    return helion_triton_helpers.max_propagate_nan(x, 0)\n"
        )
        with self.assertRaisesRegex(NotImplementedError, "clashes"):
            lower_helion._bind_helion_jit_helpers(source)

    def test_rejects_non_getitem_output_use(self) -> None:
        graph = Graph()
        hop, other = graph.placeholder("hop"), graph.placeholder("other")
        graph.call_function(torch.ops.aten.add.Tensor, (hop, other))
        with self.assertRaisesRegex(NotImplementedError, "accessed by getitem"):
            lower_helion._reroute_hop_outputs(graph, hop, (other,), None)

    def _captured(self, **overrides) -> lower_helion._CapturedHelionCall:
        kernel = SimpleNamespace(
            settings=SimpleNamespace(backend="triton", static_shapes=True),
            configs=[{}],
            signature=SimpleNamespace(parameters={}),
        )
        fields = {
            "kernel": kernel,
            "is_functional": False,
            "tensor_args": {},
            "has_constant_args": False,
            "tensors_to_clone": (),
            "tensor_output_count": 0,
            "aliases_inputs": False,
            "mutates_inputs": False,
            "output_spec": {},
        }
        fields.update(overrides)
        return lower_helion._CapturedHelionCall(**fields)

    def test_rejects_container_argument(self) -> None:
        captured = self._captured(tensor_args={"xs": [None]})
        captured.kernel.signature.parameters = {"xs": None}
        with self.assertRaisesRegex(NotImplementedError, "tensor-only arguments"):
            lower_helion._parse_helion_call(captured)

    def test_rejects_aliased_outputs(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, "aliased outputs"):
            lower_helion._parse_helion_call(self._captured(aliases_inputs=True))

    def test_rejects_unfunctionalized_mutation(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, "functionalized"):
            lower_helion._parse_helion_call(self._captured(mutates_inputs=True))

    def test_rejects_host_tensor_descriptors(self) -> None:
        captured = self._captured()
        captured.kernel.configs = [{"host_tensor_descriptors": True}]
        call = lower_helion._HelionCall(captured, [], (), ())
        with self.assertRaisesRegex(NotImplementedError, "host tensor descriptors"):
            lower_helion._render_triton_entrypoint(call)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_lowering_annotates_specialized_dynamic_size(self) -> None:
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        # Bypass Dynamo to exercise the binding diagnostic on a symbolic size.
        kernel = helion.kernel(
            backend="triton",
            config=helion.Config(block_sizes=[256]),
            static_shapes=False,
        )(_add_specialized_m)
        mode = FakeTensorMode(shape_env=ShapeEnv(), static_shapes=False)
        x = mode.from_tensor(torch.empty(64, device="cuda"))
        call = lower_helion._HelionCall(self._captured(kernel=kernel), [], (), (x, x))
        with self.assertRaises(TypeError) as caught:
            lower_helion._render_triton_entrypoint(call)
        self.assertTrue(
            any(
                "hl.specialize" in note
                for note in getattr(caught.exception, "__notes__", [])
            )
        )

    def test_capture_keeps_the_triton_side_table(self) -> None:
        # Dynamo's reset inside a capture leaves the process-wide Triton side
        # table as it is: entries from before and from during the capture keep
        # their indices, no index is reused, and the table's own reset is
        # back afterwards (also after a nested capture).
        from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table

        before, during, nested = object(), object(), object()
        first = kernel_side_table.add_kernel(before)
        with lower_helion.keep_triton_side_tables():
            torch._dynamo.reset()
            second = kernel_side_table.add_kernel(during)
            with lower_helion.keep_triton_side_tables():
                torch._dynamo.reset()
                third = kernel_side_table.add_kernel(nested)
            torch._dynamo.reset()
        self.assertEqual(len({first, second, third}), 3)
        self.assertIs(kernel_side_table.get_kernel(first), before)
        self.assertIs(kernel_side_table.get_kernel(second), during)
        self.assertIs(kernel_side_table.get_kernel(third), nested)
        self.assertNotIn("reset_table", vars(kernel_side_table))

    def test_capture_keeps_every_dynamo_side_table(self) -> None:
        # Dynamo's reset also empties the Inductor-code table (and CuTeDSL's
        # when loaded); a capture keeps them too.
        from torch._higher_order_ops.wrap import inductor_code_side_table

        class Code:
            # The table holds its entries weakly, by the callable's own idx.
            idx = -12345

        code = Code()
        with lower_helion.keep_triton_side_tables():
            index = inductor_code_side_table.add_callable(code)
            for table in lower_helion._dynamo_side_tables():
                self.assertIs(table.reset_table, lower_helion._keep_side_table)
            torch._dynamo.reset()
        self.assertIs(inductor_code_side_table.get_callable(index), code)
        for table in lower_helion._dynamo_side_tables():
            self.assertNotIn("reset_table", vars(table))

    def test_capture_keeps_entries_other_threads_add(self) -> None:
        # Another thread's trace after Dynamo's reset inside a capture, while
        # the capture is still open, and its replay or compile after the
        # capture ends, find their kernel at the index they were given (a
        # save and restore of the table around the capture would drop it).
        from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table

        kernel, indices = object(), []
        inside, added = threading.Event(), threading.Event()

        def capture() -> None:
            with lower_helion.keep_triton_side_tables():
                torch._dynamo.reset()
                inside.set()
                self.assertTrue(added.wait(10))

        def trace() -> None:
            self.assertTrue(inside.wait(10))
            indices.append(kernel_side_table.add_kernel(kernel))
            added.set()

        threads = [threading.Thread(target=capture), threading.Thread(target=trace)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        self.assertIs(kernel_side_table.get_kernel(indices[0]), kernel)

    def test_captures_on_two_threads_take_turns(self) -> None:
        # The no-op reset stays installed until the last of two overlapping
        # captures ends: the second waits for the first.
        from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table

        order = []
        inside, release = threading.Event(), threading.Event()

        def first() -> None:
            with lower_helion.keep_triton_side_tables():
                inside.set()
                release.wait(10)
                order.append("first")

        def second() -> None:
            with lower_helion.keep_triton_side_tables():
                order.append("second")

        one = threading.Thread(target=first)
        one.start()
        self.assertTrue(inside.wait(10))
        two = threading.Thread(target=second)
        two.start()
        two.join(0.5)
        self.assertTrue(two.is_alive())
        release.set()
        one.join(10)
        two.join(10)
        self.assertEqual(order, ["first", "second"])
        self.assertNotIn("reset_table", vars(kernel_side_table))

    def test_rejects_unsupported_backend(self) -> None:
        kernel = SimpleNamespace(
            settings=SimpleNamespace(backend="pallas", static_shapes=True)
        )
        captured = lower_helion._CapturedHelionCall(
            kernel=kernel,
            is_functional=False,
            tensor_args={},
            has_constant_args=False,
            tensors_to_clone=(),
            tensor_output_count=1,
            aliases_inputs=False,
            mutates_inputs=False,
            output_spec={},
        )
        with self.assertRaisesRegex(
            NotImplementedError,
            "only the Triton and CuTe backends; this kernel uses 'pallas'",
        ):
            lower_helion._parse_helion_call(captured)

    def test_cuda_backend_runs_helion_lowering_last(self) -> None:
        passes = CudaBackend.get_custom_passes([])
        self.assertIsInstance(passes[-1], LowerHelionPass)
        windows = CudaBackend.get_custom_passes([CompileSpec("platform", b"windows")])
        self.assertEqual(windows[-1].target_platform, "windows")

    def test_ordinary_graph_does_not_import_helion(self) -> None:
        class Model(torch.nn.Module):
            def forward(self, x):
                return x + 1

        program = torch.export.export(Model(), (torch.ones(4),), strict=True)
        original = program.graph_module.code
        # An earlier test in this process may have cached the Helion modules;
        # clear the cache so consulting Helion here would re-import it.
        lower_helion._helion_capture_modules.cache_clear()
        with mock.patch.object(
            lower_helion.importlib,
            "import_module",
            side_effect=AssertionError("unexpected Helion import"),
        ):
            LowerHelionPass()(program)
        self.assertEqual(program.graph_module.code, original)


class HelionCuteContractTest(unittest.TestCase):
    """GPU-free tests of the CuTe export helpers OSS CI can run anywhere."""

    def test_kernels_of_one_text_over_different_globals_export_apart(self) -> None:
        # Two modules define one kernel text, `return operation(x)`, binding
        # `operation` to torch.sin and to torch.cos: each exports once, to a
        # host function and op of its own (Helion's exporter and the archive
        # build stood in for; the host function runs the kernel's own function)
        source = "def kernel(x):\n    return operation(x)\n"
        kernels = []
        for operation in (torch.sin, torch.cos):
            module = types.ModuleType(f"kernel_over_{operation.__name__}")
            module.operation = operation
            exec(source, module.__dict__)
            kernels.append(
                SimpleNamespace(
                    name="kernel",
                    fn=module.kernel,
                    configs=[{}],
                    kernel_source=lambda: source,
                    settings=SimpleNamespace(to_dict=lambda: {"backend": "cute"}),
                )
            )
        exports = []

        def export_cute_kernel_to_c(
            kernel, args, configs, workdir, prefix, input_alignment, assume_disjoint=()
        ):
            exports.append(prefix)
            host = lambda x, **launcher: kernel.fn(x)  # noqa: E731
            return SimpleNamespace(
                prefix=prefix,
                launches=[SimpleNamespace(host_function=host)],
                tensors=(),
                launch=None,
            )

        def build_archive(export, workdir):
            directory = Path(tempfile.mkdtemp())
            (directory / f"lib{export.prefix}.a").touch()
            return directory, ""

        x = torch.ones(4)
        cute = SimpleNamespace(export_cute_kernel_to_c=export_cute_kernel_to_c)
        with mock.patch.object(
            helion_cute, "cute_export", return_value=cute
        ), mock.patch.object(helion_cute, "_check_export"), mock.patch.object(
            helion_cute, "_build_archive", side_effect=build_archive
        ), mock.patch.object(
            helion_cute, "_mutable_tensors", return_value=[]
        ), mock.patch.object(
            helion_cute,
            "_register_op",
            side_effect=lambda prefix, mutable, launch: SimpleNamespace(prefix=prefix),
        ), mock.patch.object(
            helion_cute, "record_program_launch"
        ), mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(12, 0)
        ), mock.patch.dict(
            helion_cute._STATE.exported
        ):
            sin, cos, sin_again = (
                helion_cute.export_cute_call(k, (x,), None, frozenset(), frozenset())
                for k in (*kernels, kernels[0])
            )
        self.assertEqual(len(exports), 2)
        self.assertNotEqual(*exports)
        self.assertIsNot(sin[1], cos[1])
        self.assertIs(sin_again[1], sin[1])
        self.assertAlmostEqual(float(sin[2](torch.tensor(1.0))), 0.84147, places=5)
        self.assertAlmostEqual(float(cos[2](torch.tensor(1.0))), 0.54030, places=5)

    def test_examples_are_checked_against_free_memory_before_allocating(self) -> None:
        # a 16-sequence BF16 pool of 1M rows (17 columns, 2 kv heads of 128):
        # 8.5 GiB each for K and V, which the C export's examples back whole
        with FakeTensorMode():
            pool = torch.empty(
                1 << 20, 17, 2, 128, dtype=torch.bfloat16, device="cuda:0"
            )
        needed = helion_cute.example_bytes((pool, pool))
        self.assertEqual(needed, 17 << 30)
        with mock.patch.object(helion_cute, "free_device_bytes", return_value=32 << 30):
            self.assertIsNone(helion_cute.example_memory_refusal(needed, pool.device))
        with mock.patch.object(helion_cute, "free_device_bytes", return_value=None):
            self.assertIsNone(helion_cute.example_memory_refusal(needed, pool.device))
        kernel = SimpleNamespace(
            name="whole_pool",
            fn=lambda k, v: None,
            configs=[{}],
            kernel_source=lambda: "whole_pool",
            settings=SimpleNamespace(to_dict=dict),
        )
        with mock.patch.object(
            helion_cute, "free_device_bytes", return_value=16 << 30
        ), mock.patch.object(
            helion_cute, "_example", side_effect=AssertionError("allocated")
        ), mock.patch.object(
            helion_cute, "cute_export", return_value=SimpleNamespace()
        ), mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(12, 0)
        ):
            self.assertEqual(
                helion_cute.example_memory_refusal(needed, pool.device),
                "17408 MiB of example operands, more than the 16384 MiB free on "
                "the export GPU less 1024 MiB of headroom",
            )
            # the C export refuses before it allocates one example
            with self.assertRaisesRegex(
                RuntimeError,
                "'whole_pool' would allocate 17408 MiB of example operands",
            ):
                helion_cute.export_cute_call(
                    kernel, (pool, pool), None, frozenset(), frozenset()
                )

    def test_cond_branches_see_the_declared_range_their_predicates_let_through(
        self,
    ) -> None:
        # A call in a torch.cond branch runs at every declared size the
        # predicates on its way let through: behind a flag, the whole declared
        # range (min=1 included, which export's shape environment starts at
        # 2); behind M >= 4 or M <= 8, that side of it
        from torch.export import Dim

        class Branches(torch.nn.Module):
            def forward(self, flag, x):
                def sin(x):
                    return x.sin()

                def cos(x):
                    return x.cos()

                m = x.shape[0]
                return (
                    torch.cond(flag, sin, cos, (x,))
                    + torch.cond(m >= 4, sin, cos, (x,))
                    + torch.cond(m <= 8, sin, cos, (x,))
                )

        program = torch.export.export(
            Branches(),
            (torch.tensor(True), torch.ones(6)),
            dynamic_shapes={"flag": None, "x": {0: Dim("m", min=1, max=16)}},
        )
        (symbol,) = program.range_constraints
        paths = lower_helion._cond_branch_paths(program.graph_module)
        conds = [
            n
            for n in program.graph_module.graph.nodes
            if n.target is torch.ops.higher_order.cond
        ]
        seen = []
        for cond in conds:
            for branch in cond.args[1:3]:
                module = program.graph_module.get_submodule(branch.target)
                declared = lower_helion._branch_ranges(
                    program.range_constraints, paths[id(module)]
                )[symbol]
                seen.append((int(declared.lower), int(declared.upper)))
        self.assertEqual(seen, [(1, 16), (1, 16), (4, 16), (1, 3), (1, 8), (9, 16)])
        # a constant on the left reads the same; an expression in M proves nothing
        m = sympy.Symbol("m", integer=True, positive=True)
        self.assertEqual(
            lower_helion._predicate_range(sympy.Le(192, m, evaluate=False), True),
            lower_helion._predicate_range(sympy.Ge(m, 192), True),
        )
        self.assertIsNone(lower_helion._predicate_range(sympy.Ge(2 * m, 192), True))
        self.assertIsNone(lower_helion._predicate_range(None, True))

    def test_disjoint_arguments_take_helion_s_assume_disjoint(self) -> None:
        # read-only arguments named disjoint leave the launch's overlap checks
        # through Helion's assume_disjoint; none without them; a Helion whose
        # export lacks it is too old
        def export_cute_kernel_to_c(
            kernel, args, configs, workdir, prefix, input_alignment, assume_disjoint=()
        ):
            pass

        def old_export_cute_kernel_to_c(
            kernel, args, configs, workdir, prefix, input_alignment
        ):
            pass

        new = types.SimpleNamespace(export_cute_kernel_to_c=export_cute_kernel_to_c)
        old = types.SimpleNamespace(export_cute_kernel_to_c=old_export_cute_kernel_to_c)
        self.assertEqual(
            helion_cute._assume_disjoint(new, frozenset({2, 1}), frozenset({4})),
            {"assume_disjoint": [1, 2]},
        )
        self.assertEqual(
            helion_cute._assume_disjoint(old, frozenset(), frozenset()), {}
        )
        with self.assertRaisesRegex(RuntimeError, "this Helion is too old"):
            helion_cute._assume_disjoint(old, frozenset({1}), frozenset())
        with self.assertRaisesRegex(ValueError, "are written"):
            helion_cute._assume_disjoint(new, frozenset({1, 4}), frozenset({4}))

    def test_cute_alignment_requires_known_storage_and_concrete_offset(self) -> None:
        aten = torch.ops.aten
        graph = Graph()
        x = graph.placeholder("x")
        unknown_root = graph.placeholder("unknown_root")
        allocation = graph.call_function(ops.edge.aten.sin.default, (x,))
        zero = graph.call_function(aten.slice.Tensor, (allocation, 0, 0, 32))
        aligned = graph.call_function(aten.slice.Tensor, (allocation, 0, 4, 36))
        misaligned = graph.call_function(aten.slice.Tensor, (allocation, 0, 1, 33))
        split = graph.call_function(aten.split.Tensor, (allocation, 4))
        piece = graph.call_function(operator.getitem, (split, 1))
        cast = graph.call_function(aten.view.dtype, (aligned, torch.int32))
        opaque = graph.call_function(operator.pos, (x,))
        opaque_view = graph.call_function(aten.slice.Tensor, (opaque, 0, 0, 32))
        unknown_view = graph.call_function(aten.slice.Tensor, (unknown_root, 0, 0, 32))
        graph.output(
            (zero, aligned, misaligned, piece, cast, opaque_view, unknown_view)
        )
        module = GraphModule(torch.nn.Module(), graph)

        with FakeTensorMode():
            x.meta["val"] = torch.empty(40, device="cuda:0")
            unknown_root.meta["val"] = torch.empty_like(x.meta["val"])
            for node in graph.nodes:
                if node is opaque:
                    node.meta["val"] = torch.empty_like(x.meta["val"])
                elif node.op == "call_function":
                    value = node.target(*map_arg(node.args, lambda n: n.meta["val"]))
                    # A view restored from a copy can keep a fake for the copy.
                    node.meta["val"] = (
                        value.clone() if node in (zero, aligned) else value
                    )

        stale, _ = lower_helion._refresh_view_fakes(module)
        self.assertFalse(stale)
        self.assertEqual(aligned.meta["val"].storage_offset(), 4)
        self.assertEqual(
            lower_helion._cute_operand_facts(module, {x}, stale).aligned,
            {x, allocation, zero, aligned, piece},
        )

    def test_cute_alignment_groups_implementation_and_stable_strides(self) -> None:
        def make_function(value):
            def same_name(x):
                return x + value

            return same_name

        fn = make_function(1)
        other_fn = make_function(2)
        graph = Graph()
        stable = graph.placeholder("stable")
        weak_same_layout = graph.placeholder("weak_same_layout")
        weak_other_layout = graph.placeholder("weak_other_layout")
        unstable = graph.placeholder("unstable")
        stable.meta["val"] = torch.empty_strided((4, 1), (1, 10))
        weak_same_layout.meta["val"] = torch.empty_strided((4, 1), (1, 1))
        weak_other_layout.meta["val"] = torch.empty_strided((4, 1), (2, 1))
        unstable.meta["val"] = torch.empty_strided((4, 1), (3, 1))
        captures = {}
        for name, operand, host in (
            ("original", stable, fn),
            ("clone", weak_same_layout, fn),
            ("other_layout", weak_other_layout, fn),
            ("unstable", unstable, fn),
            ("same_name", weak_same_layout, other_fn),
        ):
            call = graph.call_function(operator.pos, (operand,))
            call.name = name
            captures[call] = lower_helion._CapturedHelionCall(
                kernel=SimpleNamespace(
                    name=host.__name__,
                    fn=host,
                    configs=[{}],
                    signature=SimpleNamespace(parameters={"x": None}),
                    settings=SimpleNamespace(backend="cute", static_shapes=True),
                ),
                is_functional=False,
                tensor_args={"x": operand},
                has_constant_args=False,
                tensors_to_clone=(),
                tensor_output_count=1,
                aliases_inputs=False,
                mutates_inputs=False,
                output_spec={},
            )
        original, clone, other_layout, unstable_call, same_name = captures
        facts = lower_helion._CuteOperandFacts(
            {stable}, {stable, weak_same_layout, weak_other_layout}
        )

        def group(*calls):
            return lower_helion._weakest_aligned_arguments(list(calls), lambda: facts)

        with mock.patch.object(
            lower_helion, "_read_captured_call", side_effect=captures.__getitem__
        ):
            self.assertEqual(
                group(original, other_layout, same_name),
                {
                    original: frozenset({0}),
                    other_layout: frozenset(),
                    same_name: frozenset(),
                },
            )
            self.assertEqual(
                group(original, clone), {original: frozenset(), clone: frozenset()}
            )
            self.assertEqual(
                group(original, other_layout, unstable_call),
                {
                    original: frozenset(),
                    other_layout: frozenset(),
                    unstable_call: frozenset(),
                },
            )

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux link options")
    def test_cute_links_rescan_only_inductors_static_cudart(self) -> None:
        from torch._inductor import cpp_builder

        baseline = ([], [], [], [], ["/toolkit"], ["cuda"], [])
        for extra, expected in (
            (["-Wl,-Bstatic -lcudart_static -Wl,-Bdynamic"], [":libcudart_static.a"]),
            ([], []),
        ):
            original = (*baseline[:-1], extra)
            with (
                mock.patch.object(
                    cpp_builder, "get_cpp_torch_device_options", return_value=original
                ),
                mock.patch.object(
                    helion_cute,
                    "program_link_options",
                    return_value=(["/cute"], ["launch", "runtime"]),
                ),
                torch._inductor.config.patch(
                    {"aot_inductor.cross_target_platform": None}
                ),
                cuda_backend._link_helion_cute_libraries(),
            ):
                options = cpp_builder.get_cpp_torch_device_options(
                    "cuda", aot_mode=True
                )
                self.assertEqual(
                    options[4:],
                    (
                        ["/toolkit", "/cute"],
                        ["cuda", "launch", "runtime", *expected],
                        extra,
                    ),
                )

    def test_link_exported_launches_clears_and_remembers(self) -> None:
        helion_cute.begin_program()
        helion_cute._STATE.program_launches()["p"] = helion_cute._ExportedLaunch(
            op=torch.ops.aten.add.Tensor,
            shim_declaration="AOTITorchError aoti_torch_cuda_p();",
            library="p",
            library_directory=Path("/tmp"),
        )
        with helion_cute.link_exported_launches():
            self.assertIn("p", helion_cute._STATE.program_launches())
        self.assertEqual(helion_cute._STATE.program_launches(), {})
        self.assertTrue(helion_cute.last_program_had_launches())
        helion_cute.begin_program()
        self.assertFalse(helion_cute.last_program_had_launches())

    def test_multiple_launches_recorded_for_linking(self) -> None:
        def fake_launch(library: str, directory: Path) -> helion_cute._ExportedLaunch:
            (directory / f"lib{library}.a").touch()
            return helion_cute._ExportedLaunch(
                op=torch.ops.aten.add.Tensor,
                shim_declaration="",
                library=library,
                library_directory=directory,
            )

        self.addCleanup(helion_cute.begin_program)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dir_a, dir_b = root / "a", root / "b"
            dir_a.mkdir()
            dir_b.mkdir()
            helion_cute.record_program_launch(fake_launch("launch_a", dir_a))
            helion_cute.begin_program()
            self.assertEqual(helion_cute.current_program_launches(), [])
            helion_cute.record_program_launch(fake_launch("launch_a", dir_a))
            helion_cute.record_program_launch(fake_launch("launch_b", dir_b))
            self.assertEqual(
                {e.library for e in helion_cute.current_program_launches()},
                {"launch_a", "launch_b"},
            )
            with mock.patch.object(
                helion_cute,
                "_runtime_archive_directory",
                return_value=root / "runtime",
            ):
                directories, libraries = helion_cute.program_link_options()
            self.assertEqual(
                libraries,
                ["launch_a", "launch_b", helion_cute._RUNTIME_LIBRARY],
            )
            self.assertEqual(libraries.count(helion_cute._RUNTIME_LIBRARY), 1)
            self.assertEqual(
                directories, [str(dir_a), str(dir_b), str(root / "runtime")]
            )

    def test_fallback_kernels_cover_program_launches(self) -> None:
        fake = helion_cute._ExportedLaunch(
            op=torch.ops.aten.add.Tensor,
            shim_declaration="AOTITorchError aoti_torch_cuda_q();",
            library="q_probe",
            library_directory=Path("/tmp"),
        )
        helion_cute.begin_program()
        try:
            self.assertNotIn(
                "helion_cute::q_probe", helion_cute.exported_fallback_kernels()
            )
            helion_cute._STATE.program_launches()["q_probe"] = fake
            self.assertIn(
                "helion_cute::q_probe", helion_cute.exported_fallback_kernels()
            )
        finally:
            helion_cute.begin_program()

    def test_shim_passes_each_tensor_to_the_launcher(self) -> None:
        # Link the rendered shim with a stub of Helion's checked launcher and
        # stub AOTI accessors, and call it: it passes each AtenTensorHandle's
        # pointer, dtype, rank, sizes and strides, in order, and the stream, and
        # returns the launcher's status.
        import ctypes

        from torch._inductor.cpp_builder import get_cpp_compiler
        from torch.utils.cpp_extension import CUDA_HOME

        if CUDA_HOME is None:
            self.skipTest("no CUDA toolkit to build the rendered shim")
        shim = helion_cute._SHIM_TEMPLATE.format(
            prefix="helion_cute_x",
            shim="aoti_torch_cuda_helion_cute_x",
            parameters="AtenTensorHandle t0, AtenTensorHandle t1",
            count=2,
            handles="t0, t1",
        )
        launcher = (
            "#pragma once\n#include <cstddef>\n#include <cstdint>\n"
            "#include <cstdio>\n#include <cuda_runtime.h>\n"
            "struct helion_cute_tensor { void* data; int32_t dtype;"
            " int64_t rank; const int64_t* sizes; const int64_t* strides; };\n"
            'extern "C" int32_t helion_cute_x_launch(const helion_cute_tensor*,'
            " int32_t, cudaStream_t, char*, size_t);\n"
        )
        stub = (
            '#include "helion_cute_x_launch.h"\n'
            "#include <cstring>\n"
            'extern "C" {\n'
            "int64_t seen[2][5]; int32_t seen_count = 0; int32_t status = 0;\n"
            "int32_t helion_cute_x_launch(const helion_cute_tensor* t, int32_t n,"
            " cudaStream_t, char* error, size_t size) {\n"
            "  seen_count = n;\n"
            "  for (int i = 0; i < n; ++i) {\n"
            "    seen[i][0] = reinterpret_cast<int64_t>(t[i].data);\n"
            "    seen[i][1] = t[i].dtype; seen[i][2] = t[i].rank;\n"
            "    seen[i][3] = t[i].sizes[0]; seen[i][4] = t[i].strides[0];\n"
            "  }\n"
            '  if (status != 0) snprintf(error, size, "refused");\n'
            "  return status;\n"
            "}\n"
            "struct FakeTensor { void* ptr; int32_t dtype; int64_t rank;"
            " int64_t sizes[4]; int64_t strides[4]; };\n"
            "int32_t aoti_torch_get_data_ptr(FakeTensor* t, void** out)"
            " { *out = t->ptr; return 0; }\n"
            "int32_t aoti_torch_get_dtype(FakeTensor* t, int32_t* out)"
            " { *out = t->dtype; return 0; }\n"
            "int32_t aoti_torch_get_dim(FakeTensor* t, int64_t* out)"
            " { *out = t->rank; return 0; }\n"
            "int32_t aoti_torch_get_sizes(FakeTensor* t, int64_t** out)"
            " { *out = t->sizes; return 0; }\n"
            "int32_t aoti_torch_get_strides(FakeTensor* t, int64_t** out)"
            " { *out = t->strides; return 0; }\n"
            "int32_t aoti_torch_get_device_index(FakeTensor*, int32_t* out)"
            " { *out = 0; return 0; }\n"
            "int32_t aoti_torch_get_current_cuda_stream(int32_t, void** out)"
            " { *out = nullptr; return 0; }\n"
            "}\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "helion_cute_x_launch.h").write_text(launcher)
            (root / "shim.cpp").write_text(shim)
            (root / "stub.cpp").write_text(stub)
            library = root / "libshim.so"
            subprocess.run(
                [
                    get_cpp_compiler(),
                    "-shared",
                    "-fPIC",
                    "-O2",
                    "-std=c++17",
                    f"-I{root}",
                    f"-I{CUDA_HOME}/include",
                    str(root / "shim.cpp"),
                    str(root / "stub.cpp"),
                    # The test process already exports the real aoti_torch_*
                    # symbols; bind the shim to its stubs.
                    "-Wl,-Bsymbolic",
                    "-o",
                    str(library),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            lib = ctypes.CDLL(str(library))
            launch = lib.aoti_torch_cuda_helion_cute_x
            launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            launch.restype = ctypes.c_int32

            class Fake(ctypes.Structure):
                _fields_ = [
                    ("ptr", ctypes.c_void_p),
                    ("dtype", ctypes.c_int32),
                    ("rank", ctypes.c_int64),
                    ("sizes", ctypes.c_int64 * 4),
                    ("strides", ctypes.c_int64 * 4),
                ]

            first = Fake(4096, 15, 2, (8, 64, 0, 0), (64, 1, 0, 0))
            second = Fake(8192, 1, 1, (5, 0, 0, 0), (1, 0, 0, 0))
            self.assertEqual(launch(ctypes.byref(first), ctypes.byref(second), None), 0)
            seen = (ctypes.c_int64 * 10).in_dll(lib, "seen")
            self.assertEqual(ctypes.c_int32.in_dll(lib, "seen_count").value, 2)
            self.assertEqual(list(seen), [4096, 15, 2, 8, 64, 8192, 1, 1, 5, 1])
            ctypes.c_int32.in_dll(lib, "status").value = -1
            self.assertEqual(
                launch(ctypes.byref(first), ctypes.byref(second), None), -1
            )

    def test_register_op_supports_more_than_26_arguments(self) -> None:
        op = helion_cute._register_op(
            "many_args_probe", [i == 29 for i in range(30)], lambda tensors: None
        )
        self.assertEqual(len(op._schema.arguments), 30)
        self.assertIn("a29!", str(op._schema))


class _NamedTarget:
    """A call_function target whose name is a Helion call's, for graphs
    built without tracing a kernel."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.__name__ = name

    def __call__(self, *args: object) -> None:
        raise AssertionError("not run")

    def __str__(self) -> str:
        return self.name


class LoweringScheduleTest(unittest.TestCase):
    """The order LowerHelionPass lowers a program's Helion calls in."""

    def _program(
        self, feed: bool
    ) -> tuple[torch.fx.GraphModule, dict[str, torch.fx.Node]]:
        # root: call h1, a cond whose true branch calls ht, then call h2 on
        # the cond's output (feed) or on the input; the false branch has no
        # call.
        hop = _NamedTarget(lower_helion.HELION_HOP_NAMES[0])
        nodes: dict[str, torch.fx.Node] = {}
        true_graph = Graph()
        v = true_graph.placeholder("v")
        nodes["ht"] = true_graph.call_function(hop, (v,))
        true_graph.output((nodes["ht"],))
        false_graph = Graph()
        w = false_graph.placeholder("w")
        false_graph.output((w,))
        graph = Graph()
        x = graph.placeholder("x")
        nodes["h1"] = graph.call_function(hop, (x,))
        branches = (graph.get_attr("true_graph_0"), graph.get_attr("false_graph_0"))
        nodes["cond"] = graph.call_function(
            torch.ops.higher_order.cond, (True, *branches, (nodes["h1"],))
        )
        out = graph.call_function(operator.getitem, (nodes["cond"], 0))
        nodes["h2"] = graph.call_function(hop, (out if feed else x,))
        graph.output((nodes["h2"], out))
        holder = torch.nn.Module()
        holder.true_graph_0 = torch.fx.GraphModule(torch.nn.Module(), true_graph)
        holder.false_graph_0 = torch.fx.GraphModule(torch.nn.Module(), false_graph)
        return torch.fx.GraphModule(holder, graph), nodes

    def _schedule(self, feed: bool, reasons_of: dict[str, str]) -> list[str]:
        root, nodes = self._program(feed)
        names = {node: name for name, node in nodes.items()}
        modules = [m for m in root.modules() if isinstance(m, torch.fx.GraphModule)]
        reasons = {nodes[name]: reason for name, reason in reasons_of.items()}
        return [
            f"{step} {names[node]}"
            for step, _, node in lower_helion._lowering_schedule(modules, reasons)
        ]

    def test_schedule_keeps_the_module_order_without_a_cond_to_resolve(
        self,
    ) -> None:
        # Every module's calls in turn, root first, as the pass lowered them
        # before: without a cond stale for its branch calls, and with one
        # whose output reaches no Helion call.
        before = ["lower h1", "lower h2", "lower ht"]
        self.assertEqual(self._schedule(True, {}), before)
        self.assertEqual(self._schedule(False, {}), before)
        self.assertEqual(self._schedule(False, {"cond": "cond"}), before)

    def test_schedule_lowers_branch_calls_before_the_calls_they_feed(
        self,
    ) -> None:
        self.assertEqual(
            self._schedule(True, {"cond": "cond"}),
            ["lower h1", "lower ht", "resolve cond", "lower h2"],
        )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class LowerHelionTest(unittest.TestCase):
    """End-to-end and pass tests, run for each Helion backend the pass lowers."""

    BACKEND = "triton"
    # Names the node the pass leaves for a kernel launch of BACKEND.
    LAUNCH_MARKER = "triton_kernel_wrapper"

    def setUp(self) -> None:
        # Independent AOTI exports can reuse Triton kernel names with different
        # signatures. Do not reuse their cached launch parameters across tests.
        torch._inductor.utils.clear_caches()
        # Tests that run the pass without compiling would otherwise leak
        # recorded CuTe launches into later fallback-kernel assertions.
        self.addCleanup(helion_cute.begin_program)

    def _kernel(self, fn, config, static_shapes=True, index_dtype=None):
        return helion.kernel(
            backend=self.BACKEND,
            config=config,
            static_shapes=static_shapes,
            index_dtype=index_dtype,
        )(fn)

    def _has_hop(self, program) -> bool:
        return any(
            str(node.target) in lower_helion.HELION_HOP_NAMES
            for module in program.graph_module.modules()
            if isinstance(module, torch.fx.GraphModule)
            for node in module.graph.nodes
        )

    def _has_launch(self, graph) -> bool:
        # A launch that writes its arguments may be functionalized into a node
        # whose first argument is the launch op.
        return any(
            self.LAUNCH_MARKER in str(n.target)
            or (n.args and self.LAUNCH_MARKER in str(n.args[0]))
            for n in graph.nodes
        )

    def _export_and_run(
        self,
        model,
        inputs,
        expected,
        expected_second=None,
        rtol=1e-5,
        atol=1e-6,
        dynamic_shapes=None,
        second_inputs=None,
    ):
        exported = torch.export.export(
            model, (inputs,), dynamic_shapes=dynamic_shapes, strict=True
        )
        self.assertTrue(
            any(
                "helion_kernel_wrapper" in str(n.target)
                for module in exported.graph_module.modules()
                if isinstance(module, torch.fx.GraphModule)
                for n in module.graph.nodes
            )
        )
        with mock.patch.object(
            lower_helion,
            "_trace_helion_call",
            wraps=lower_helion._trace_helion_call,
        ) as trace:
            edge = to_edge_transform_and_lower(
                exported,
                partitioner=[
                    CudaPartitioner(
                        [CudaBackend.generate_method_name_compile_spec("forward")]
                    )
                ],
            )
        self.assertGreater(
            trace.call_count, 0, "conversion must run inside CUDA preprocessing"
        )
        self.assertIn(
            "executorch_call_delegate", edge.exported_program().graph_module.code
        )
        first, second = _run_twice(edge.to_executorch(), inputs, second_inputs)
        second_expected = expected if expected_second is None else expected_second
        for actual_outputs, values in ((first, expected), (second, second_expected)):
            expected_outputs = (
                values if isinstance(values, (tuple, list)) else (values,)
            )
            self.assertEqual(len(actual_outputs), len(expected_outputs))
            for actual, value in zip(actual_outputs, expected_outputs):
                np.testing.assert_allclose(
                    actual.astype(np.float32),
                    value.float().cpu().numpy(),
                    rtol=rtol,
                    atol=atol,
                )

    def test_attention_export_and_cpp_runtime(self) -> None:
        kernel = self._kernel(
            _attention,
            helion.Config(block_sizes=[1, 64, 32], num_warps=4, num_stages=2),
            static_shapes=True,
        )
        qkv = torch.randn(3, 2, 4, 256, 64, device="cuda", dtype=torch.float16)

        class Model(torch.nn.Module):
            def forward(self, qkv):
                return kernel(qkv[0], qkv[1], qkv[2])

        expected = torch.nn.functional.scaled_dot_product_attention(
            qkv[0].float(), qkv[1].float(), qkv[2].float()
        )
        self._export_and_run(Model(), qkv, expected, rtol=2e-2, atol=2e-2)

    def test_depthwise_conv1d_with_weight_export_and_cpp_runtime(self) -> None:
        kernel = self._kernel(
            _depthwise_conv1d, helion.Config(block_sizes=[16, 64]), static_shapes=True
        )
        x = torch.randn(64, 515, device="cuda")

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                weight = torch.randn(64, 4, device="cuda")
                self.weight = torch.nn.Parameter(weight, requires_grad=False)

            def forward(self, x):
                return kernel(x, self.weight)

        model = Model()
        expected = torch.nn.functional.conv1d(
            x[None], model.weight[:, None, :], groups=64
        )[0]
        self._export_and_run(model, x, expected, rtol=1e-4, atol=1e-4)

    def test_native_model_export_and_cpp_runtime(self) -> None:
        kernel = self._kernel(
            _add, helion.Config(block_sizes=[256]), static_shapes=True
        )
        inputs = torch.randn(2, 257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                return kernel(x[0], x[1]) * 2

        self._export_and_run(Model(), inputs, (inputs[0] + inputs[1]) * 2)
        torch.testing.assert_close(Model()(inputs), (inputs[0] + inputs[1]) * 2)

    def test_split_view_reads_after_pass(self) -> None:
        # The pieces of a restored split must be specialized on their
        # real row stride. This runs the pass directly, because split
        # cannot be preserved through to_edge at all.
        kernel = self._kernel(
            _add_2d, helion.Config(block_sizes=[16, 64]), static_shapes=True
        )
        x = torch.randn(64, 256, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                y = x * 1
                gate, up = y.split(128, dim=1)
                return kernel(gate, up)

        program = torch.export.export(Model(), (x,), strict=True)
        # Simulate the stale fakes ReplaceViewCopyWithViewPass leaves:
        # without the refresh this test reads the wrong elements.
        for node in program.graph_module.graph.nodes:
            if node.op == "call_function" and "split" in str(node.target):
                node.meta["val"] = [piece.contiguous() for piece in node.meta["val"]]
            if node.op == "call_function" and node.target is operator.getitem:
                node.meta["val"] = node.meta["val"].contiguous()
        LowerHelionPass()(program)
        torch.testing.assert_close(program.module()(x), x[:, :128] + x[:, 128:])

    def test_downstream_of_view_reads_after_pass(self) -> None:
        # An op computed from a restored view inherits the stale layout
        # too; the refresh must propagate through it.
        kernel = self._kernel(
            _add_2d, helion.Config(block_sizes=[16, 64]), static_shapes=True
        )
        x = torch.randn(256, 64, device="cuda").t()

        class Model(torch.nn.Module):
            def forward(self, x):
                y = x * 1
                return kernel(y[:, :128].clone(), y[:, 128:].clone())

        program = torch.export.export(Model(), (x,), strict=True)
        # Corrupt only the slices and the clones computed from them, the
        # state the view-copy rewrite leaves behind; everything else
        # keeps its real (transposed) layout.
        for node in program.graph_module.graph.nodes:
            if node.op != "call_function" or "val" not in node.meta:
                continue
            target = str(node.target)
            if "slice" in target or "clone" in target:
                node.meta["val"] = node.meta["val"].contiguous()
        LowerHelionPass()(program)
        torch.testing.assert_close(program.module()(x), x[:, :128] + x[:, 128:])

    def test_nested_cond_on_view_operand_export_and_cpp_runtime(self) -> None:
        # A cond nested in a cond branch, on a restored slice operand:
        # the fake refresh must reach the inner branch placeholders.
        kernel = self._kernel(
            _add_2d, helion.Config(block_sizes=[16, 64]), static_shapes=True
        )
        x = torch.rand(64, 256, device="cuda") + 0.5

        class Model(torch.nn.Module):
            def forward(self, x):
                y = x * 1
                return torch.cond(
                    x.sum() > 0,
                    lambda v: torch.cond(
                        v.sum() > 0, lambda v: kernel(v, v), lambda v: v.neg(), (v,)
                    ),
                    lambda v: v.neg(),
                    (y[:, :128],),
                )

        self._export_and_run(Model(), x, x[:, :128] * 2)

    def test_cond_output_reads_after_pass(self) -> None:
        # The Helion call reads a cond output: the refreshed branch
        # layouts must reach the cond's getitem users, or the kernel is
        # specialized on contiguous strides. The stale state is the one
        # the view-copy rewrite leaves behind, reproduced here by
        # corrupting the fakes computed from the transposed slice.
        kernel = self._kernel(
            _add_2d, helion.Config(block_sizes=[16, 64]), static_shapes=True
        )
        x = (torch.rand(256, 64, device="cuda") + 0.5).t()

        class Model(torch.nn.Module):
            def forward(self, x):
                y = x * 1
                chosen = torch.cond(
                    x.sum() > 0,
                    lambda v: v + 1,
                    lambda v: v * 3,
                    (y[:, :128],),
                )
                return kernel(chosen, chosen)

        program = torch.export.export(Model(), (x,), strict=True)
        for module in program.graph_module.modules():
            if not isinstance(module, torch.fx.GraphModule):
                continue
            for node in module.graph.nodes:
                if node.op != "call_function" or "val" not in node.meta:
                    continue
                value = node.meta["val"]
                values = value if isinstance(value, (list, tuple)) else [value]
                if any(
                    isinstance(v, torch.Tensor) and tuple(v.shape) == (64, 128)
                    for v in values
                ):
                    node.meta["val"] = (
                        [
                            v.contiguous() if isinstance(v, torch.Tensor) else v
                            for v in values
                        ]
                        if isinstance(value, (list, tuple))
                        else value.contiguous()
                    )
        LowerHelionPass()(program)
        torch.testing.assert_close(program.module()(x), (x[:, :128] + 1) * 2)

    def test_chained_calls_on_transposed_read_after_pass(self) -> None:
        # A second Helion call reads a slice of the first call's output:
        # after splicing the first replacement, the slice fake must be
        # refreshed from it, not kept from the layout recorded for the
        # first call.
        kernel = helion.kernel(
            backend="triton",
            config=helion.Config(block_sizes=[16, 64]),
            static_shapes=True,
        )(_add_2d)
        x = (torch.rand(256, 64, device="cuda") + 0.5).t()

        class Model(torch.nn.Module):
            def forward(self, x):
                y = x * 1
                a = kernel(y[:, :128], y[:, :128])
                return kernel(a[:, :64], a[:, :64])

        program = torch.export.export(Model(), (x,), strict=True)
        for module in program.graph_module.modules():
            if not isinstance(module, torch.fx.GraphModule):
                continue
            for node in module.graph.nodes:
                if node.op != "call_function" or "val" not in node.meta:
                    continue
                value = node.meta["val"]
                values = value if isinstance(value, (list, tuple)) else [value]
                if any(
                    isinstance(v, torch.Tensor)
                    and tuple(v.shape) in {(64, 128), (64, 64)}
                    for v in values
                ):
                    node.meta["val"] = (
                        [
                            v.contiguous() if isinstance(v, torch.Tensor) else v
                            for v in values
                        ]
                        if isinstance(value, (list, tuple))
                        else value.contiguous()
                    )
        LowerHelionPass()(program)
        torch.testing.assert_close(program.module()(x), x[:, :64] * 4)

    def test_chained_conds_read_after_pass(self) -> None:
        # A cond whose operand is another cond's output must seed its
        # branches from the refreshed getitem fake, which only the
        # graph-order walk sees.
        kernel = self._kernel(
            _add_2d, helion.Config(block_sizes=[16, 64]), static_shapes=True
        )
        x = (torch.rand(256, 64, device="cuda") + 0.5).t()

        class Model(torch.nn.Module):
            def forward(self, x):
                y = x * 1
                a = torch.cond(
                    x.sum() > 0,
                    lambda v: v * 2,
                    lambda v: v * 3,
                    (y[:, :128],),
                )
                return torch.cond(
                    x.sum() > 0,
                    lambda v: kernel(v[:, :64], v[:, :64]),
                    lambda v: kernel(v.neg()[:, :64], v.neg()[:, :64]),
                    (a,),
                )

        program = torch.export.export(Model(), (x,), strict=True)
        for module in program.graph_module.modules():
            if not isinstance(module, torch.fx.GraphModule):
                continue
            for node in module.graph.nodes:
                if node.op != "call_function" or "val" not in node.meta:
                    continue
                value = node.meta["val"]
                values = value if isinstance(value, (list, tuple)) else [value]
                if any(
                    isinstance(v, torch.Tensor)
                    and tuple(v.shape) in {(64, 128), (64, 64)}
                    for v in values
                ):
                    node.meta["val"] = (
                        [
                            v.contiguous() if isinstance(v, torch.Tensor) else v
                            for v in values
                        ]
                        if isinstance(value, (list, tuple))
                        else value.contiguous()
                    )
        model = Model()
        expected = model(x)
        LowerHelionPass()(program)
        torch.testing.assert_close(program.module()(x), expected)
        torch.testing.assert_close(program.module()(-x), model(-x))

    def test_kernel_reading_cond_output_of_branch_kernels(self) -> None:
        # A cond whose branches call Helion produces its real output
        # layout only when those calls are lowered: the walk lowers them
        # when it reaches the cond, so the parent call reading the cond
        # output is specialized on that layout.
        kernel = self._kernel(
            _add_2d, helion.Config(block_sizes=[16, 64]), static_shapes=True
        )
        x = (torch.rand(256, 64, device="cuda") + 0.5).t()

        class Model(torch.nn.Module):
            def forward(self, x):
                y = x * 1
                a = torch.cond(
                    x.sum() > 0,
                    lambda v: kernel(v, v),
                    lambda v: kernel(v.neg(), v.neg()),
                    (y[:, :128],),
                )
                return kernel(a[:, :64], a[:, :64])

        model = Model()
        program = torch.export.export(model, (x,), strict=True)
        LowerHelionPass()(program)
        self.assertFalse(self._has_hop(program))
        torch.testing.assert_close(program.module()(x), model(x))
        torch.testing.assert_close(program.module()(-x), model(-x))

    def test_chained_conds_of_branch_kernels(self) -> None:
        # The second cond's operands are computed from the first cond's
        # output: its branch calls are specialized on their real layouts once
        # the first cond is resolved, and so is the call after both.
        kernel = self._kernel(
            _add_2d, helion.Config(block_sizes=[16, 64]), static_shapes=True
        )
        x = torch.rand(64, 256, device="cuda") + 0.5

        class Model(torch.nn.Module):
            def forward(self, x):
                y = x * 1
                a = torch.cond(
                    x.sum() > 0,
                    lambda v: kernel(v, v),
                    lambda v: kernel(v.neg(), v.neg()),
                    (y[:, :128],),
                )
                # two operands computed from a
                b = torch.cond(
                    x.sum() > 0,
                    lambda u, w: kernel(u, w),
                    lambda u, w: kernel(w, u),
                    (a + 1, a * 2),
                )
                return kernel(b[:, :64], b[:, :64])

        model = Model()
        program = torch.export.export(model, (x,), strict=True)
        LowerHelionPass()(program)
        self.assertFalse(self._has_hop(program))
        torch.testing.assert_close(program.module()(x), model(x))
        torch.testing.assert_close(program.module()(-x), model(-x))

    def test_cond_on_a_kernel_reading_a_cond_output(self) -> None:
        # A Helion call reads the first cond's output and the second cond
        # reads the call's: lowering the call marks the second cond stale
        # again, still for its branch calls, so it is still resolved.
        kernel = self._kernel(
            _add_2d, helion.Config(block_sizes=[16, 64]), static_shapes=True
        )
        x = (torch.rand(256, 64, device="cuda") + 0.5).t()

        class Model(torch.nn.Module):
            def forward(self, x):
                y = x * 1
                a = torch.cond(
                    x.sum() > 0,
                    lambda v: kernel(v, v),
                    lambda v: kernel(v.neg(), v.neg()),
                    (y[:, :128],),
                )
                b = kernel(a, a)
                c = torch.cond(
                    x.sum() > 0,
                    lambda v: kernel(v, v),
                    lambda v: kernel(v.neg(), v.neg()),
                    (b,),
                )
                return kernel(c[:, :64], c[:, :64])

        model = Model()
        program = torch.export.export(model, (x,), strict=True)
        LowerHelionPass()(program)
        self.assertFalse(self._has_hop(program))
        torch.testing.assert_close(program.module()(x), model(x))
        torch.testing.assert_close(program.module()(-x), model(-x))

    def test_nested_cond_of_branch_kernels_feeding_a_kernel(self) -> None:
        # Helion runs only in the inner cond's branches; the outer cond's
        # output, which a root call reads, is resolved after the inner one.
        # (Row-major operands: the outer branches' outputs share a layout
        # as recorded and as lowered.)
        kernel = self._kernel(
            _add_2d, helion.Config(block_sizes=[16, 64]), static_shapes=True
        )
        x = torch.rand(64, 256, device="cuda") + 0.5

        class Model(torch.nn.Module):
            def forward(self, x):
                y = x * 1

                def outer_true(v):
                    return torch.cond(
                        v.sum() > 0,
                        lambda u: kernel(u, u),
                        lambda u: kernel(u.neg(), u.neg()),
                        (v,),
                    )

                a = torch.cond(x.sum() > 0, outer_true, lambda v: v * 3, (y[:, :128],))
                return kernel(a[:, :64], a[:, :64])

        model = Model()
        program = torch.export.export(model, (x,), strict=True)
        LowerHelionPass()(program)
        self.assertFalse(self._has_hop(program))
        torch.testing.assert_close(program.module()(x), model(x))
        torch.testing.assert_close(program.module()(-x), model(-x))

    def test_cond_of_branch_kernels_feeding_a_kernel_export_and_cpp_runtime(
        self,
    ) -> None:
        # Through to_edge and the view-copy rewrite: the views computed
        # from the resolved cond carry the copies' fakes until they are
        # replayed.
        kernel = self._kernel(
            _add_2d, helion.Config(block_sizes=[16, 64]), static_shapes=True
        )
        x = torch.rand(64, 256, device="cuda") + 0.5

        class Model(torch.nn.Module):
            def forward(self, x):
                y = x * 1
                a = torch.cond(
                    x.sum() > 0,
                    lambda v: kernel(v, v),
                    lambda v: kernel(v.neg(), v.neg()),
                    (y[:, :128],),
                )
                return kernel(a[:, 32:96], a[:, 32:96])

        self._export_and_run(Model(), x, x[:, 32:96] * 4)

    def test_data_dependent_downstream_reads_after_pass(self) -> None:
        # A data-dependent op downstream of a restored view is replayed
        # by the refresh; the fresh unbacked size it mints must not
        # leak into the program's shape environment.
        kernel = self._kernel(
            _add_2d, helion.Config(block_sizes=[16, 64]), static_shapes=True
        )
        x = torch.randn(64, 256, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                y = x * 1
                z = y[:, :128]
                return kernel(z, z), z[z > 0]

        program = torch.export.export(Model(), (x,), strict=True)
        for node in program.graph_module.graph.nodes:
            if node.op == "call_function" and "slice" in str(node.target):
                node.meta["val"] = node.meta["val"].t().contiguous().t()
        LowerHelionPass()(program)
        expected = Model()(x)
        actual = program.module()(x)
        torch.testing.assert_close(actual[0], expected[0])
        torch.testing.assert_close(actual[1], expected[1])

    def test_rejects_helion_call_in_cond_on_stale_operand(self) -> None:
        # Staleness crosses the cond boundary through its placeholders:
        # a Helion call in a branch on a stale operand is rejected.
        kernel = self._kernel(
            _add_2d, helion.Config(block_sizes=[16, 64]), static_shapes=True
        )
        x = torch.randn(256, 64, device="cuda").t()

        class Model(torch.nn.Module):
            def forward(self, x):
                y = x * 1

                def cond_fn(i, acc):
                    return i < 2

                def body_fn(i, acc):
                    return i + 1, acc + 0

                _, out = torch.while_loop(cond_fn, body_fn, (0, y[:, :128]))
                return torch.cond(
                    x.sum() > 0,
                    lambda v: kernel(v, v),
                    lambda v: kernel(v.neg(), v.neg()),
                    (out,),
                )

        program = torch.export.export(Model(), (x,), strict=True)
        for node in program.graph_module.graph.nodes:
            if node.op == "call_function" and "slice" in str(node.target):
                node.meta["val"] = node.meta["val"].contiguous()
        with self.assertRaisesRegex(
            NotImplementedError, "cannot recompute the layout of an argument"
        ):
            LowerHelionPass()(program)

    def test_rejects_helion_call_on_while_loop_output(self) -> None:
        # A while_loop output's layout cannot be recomputed by
        # replaying it, so a Helion call on it is rejected instead of
        # being specialized on the stale fake. The stale state is the
        # one the view-copy rewrite leaves behind, reproduced here by
        # corrupting the slice fake the loop carries.
        kernel = self._kernel(
            _add_2d, helion.Config(block_sizes=[16, 64]), static_shapes=True
        )
        x = torch.randn(256, 64, device="cuda").t()

        class Model(torch.nn.Module):
            def forward(self, x):
                y = x * 1

                def cond_fn(i, acc):
                    return i < 2

                def body_fn(i, acc):
                    return i + 1, acc + 0

                _, out = torch.while_loop(cond_fn, body_fn, (0, y[:, :128]))
                return kernel(out, out)

        program = torch.export.export(Model(), (x,), strict=True)
        for node in program.graph_module.graph.nodes:
            if node.op == "call_function" and "slice" in str(node.target):
                node.meta["val"] = node.meta["val"].contiguous()
        with self.assertRaisesRegex(
            NotImplementedError, "cannot recompute the layout of an argument"
        ):
            LowerHelionPass()(program)

    def test_rejects_helion_call_in_while_loop(self) -> None:
        kernel = self._kernel(
            _add, helion.Config(block_sizes=[256]), static_shapes=True
        )
        x = torch.randn(257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                def cond_fn(i, acc):
                    return i < 2

                def body_fn(i, acc):
                    return i + 1, kernel(acc, acc)

                _, out = torch.while_loop(cond_fn, body_fn, (0, x))
                return out

        program = torch.export.export(Model(), (x,), strict=True)
        with self.assertRaisesRegex(
            NotImplementedError, "nested control flow other than torch.cond"
        ):
            LowerHelionPass()(program)

    def test_refresh_replay_failure_rejects_helion_call(self) -> None:
        kernel = self._kernel(
            _add_2d, helion.Config(block_sizes=[16, 64]), static_shapes=True
        )
        x = torch.randn(64, 256, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                y = x * 1
                gate, up = y.split(128, dim=1)
                return kernel(gate, up)

        program = torch.export.export(Model(), (x,), strict=True)
        for node in program.graph_module.graph.nodes:
            if node.op == "call_function" and "split" in str(node.target):
                # Corrupt the split input's fake so replaying the split
                # on it fails; the split and its pieces are stale, and
                # the Helion call reading them is rejected.
                source = node.args[0]
                source.meta["val"] = source.meta["val"].reshape(-1)
        with self.assertRaisesRegex(
            NotImplementedError, "cannot recompute the layout of an argument"
        ):
            LowerHelionPass()(program)

    def test_strided_view_reads_export_and_cpp_runtime(self) -> None:
        # Read-only strided views must be specialized on their real
        # strides, not the contiguous fakes the view-copy rewrite leaves
        # behind.
        kernel = self._kernel(
            _add, helion.Config(block_sizes=[256]), static_shapes=True
        )
        x = torch.randn(514, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                y = x * 1
                return kernel(y[::2], y[1::2])

        self._export_and_run(Model(), x, x[::2] + x[1::2])

    def test_multiple_calls_export_and_cpp_runtime(self) -> None:
        kernel = self._kernel(
            _add, helion.Config(block_sizes=[256]), static_shapes=True
        )
        inputs = torch.randn(2, 257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                first = kernel(x[0], x[1])
                return kernel(first, x[1])

        self._export_and_run(Model(), inputs, inputs[0] + 2 * inputs[1])

    def test_multiple_outputs_export_and_cpp_runtime(self) -> None:
        kernel = self._kernel(
            _two_outputs, helion.Config(block_sizes=[256]), static_shapes=True
        )
        x = torch.randn(257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                first, second = kernel(x)
                # Subtraction, not addition, so swapped outputs fail.
                return first - second

        self._export_and_run(Model(), x, (x + 1) - x * 2)

    @unittest.skipIf(
        # Only the internal Buck run sets RUN_CUDA_PROGRAM; its SM80
        # workers take an unsupported TLX matmul path. Other SM80 runners
        # still exercise this case.
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (8, 0)
        and os.environ.get("RUN_CUDA_PROGRAM") is not None,
        "the matmul consumer takes an unsupported TLX path on internal SM80",
    )
    def test_padded_intermediate_export_and_cpp_runtime(self) -> None:
        # The Helion kernel receives the 2-D intermediate itself, whose row
        # is unaligned, and a matmul consumes it too: if Inductor pads its
        # strides after the pass specialized the kernel to the exported
        # strides, the result is silently wrong, so this must keep
        # matching eager.
        kernel = self._kernel(
            _add_2d, helion.Config(block_sizes=[32, 256]), static_shapes=True
        )
        x = torch.randn(64, 1500, device="cuda")

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                weight = torch.randn(1500, 8, device="cuda")
                self.weight = torch.nn.Parameter(weight, requires_grad=False)

            def forward(self, x):
                y = x * 2
                return kernel(y, y), y @ self.weight

        model = Model()
        y = x * 2
        self._export_and_run(model, x, (y * 2, y @ model.weight), rtol=1e-3, atol=1e-3)

    def test_export_after_a_capture_keeps_kernel_indices(self) -> None:
        # In one process, a program traced before a capture and one traced
        # after it: each Triton wrapper names its own kernel (no index is
        # reused across the two exports), and both replay. The capture's strict
        # export resets Dynamo, which reaches the no-op reset, on a PyTorch
        # without pytorch/pytorch#209701; with it there is no reset to keep, and
        # the indices hold either way.
        import triton
        import triton.language as tl
        from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table
        from torch.library import wrap_triton

        @triton.jit
        def add_one(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
            offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offsets < n
            values = tl.load(x_ptr + offsets, mask=mask)
            tl.store(out_ptr + offsets, values + 1, mask=mask)

        @triton.jit
        def times_two(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
            offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offsets < n
            values = tl.load(x_ptr + offsets, mask=mask)
            tl.store(out_ptr + offsets, values * 2, mask=mask)

        def module(kernel):
            class Model(torch.nn.Module):
                def forward(self, x):
                    out = torch.empty_like(x)
                    grid = (triton.cdiv(x.numel(), 128),)
                    wrap_triton(kernel)[grid](x, out, x.numel(), BLOCK=128)
                    return out

            return Model()

        def kernels(program):
            return [
                kernel_side_table.get_kernel(node.kwargs["kernel_idx"])
                for node in program.graph.nodes
                if node.op == "call_function" and "kernel_idx" in node.kwargs
            ]

        x = torch.randn(300, device="cuda")
        first = torch.export.export(module(add_one), (x,))
        with lower_helion.keep_triton_side_tables():
            linear = torch.nn.Linear(4, 4, device="cuda")
            torch.export.export(
                linear, (torch.randn(2, 4, device="cuda"),), strict=True
            )
        second = torch.export.export(module(times_two), (x,))
        self.assertEqual(kernels(first), [add_one])
        self.assertEqual(kernels(second), [times_two])
        torch.testing.assert_close(first.module()(x), x + 1)
        torch.testing.assert_close(second.module()(x), x * 2)

    def test_two_kernels_export_and_cpp_runtime(self) -> None:
        add = self._kernel(_add, helion.Config(block_sizes=[256]), static_shapes=True)
        add3 = self._kernel(_add3, helion.Config(block_sizes=[256]), static_shapes=True)
        x = torch.randn(2, 257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                summed = add(x[0], x[1])
                return add3(summed, x[0], x[1])

        self._export_and_run(Model(), x, 2 * (x[0] + x[1]))

    def test_mutation_and_new_output_export_and_cpp_runtime(self) -> None:
        kernel = self._kernel(
            _increment_and_double, helion.Config(block_sizes=[256]), static_shapes=True
        )
        x = torch.randn(257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                working = x.clone()
                doubled = kernel(working)
                # Distinct coefficients, so swapping the kernel's new
                # output with its mutated clone changes the result.
                return doubled * 10 + working

        self._export_and_run(Model(), x, (x + 1) * 21)

    def test_clone_of_view_mutation_export_and_cpp_runtime(self) -> None:
        # One launch writing a clone of a view, on both backends: the copy
        # made for the write must read the view's elements, not the start
        # of its storage.
        kernel = self._kernel(
            _increment_and_double, helion.Config(block_sizes=[256]), static_shapes=True
        )
        x = torch.randn(2, 257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                working = x[1].clone()
                return kernel(working) + x[0]

        self._export_and_run(Model(), x, (x[1] + 1) * 2 + x[0])

    def test_direct_view_mutation_export_and_cpp_runtime(self) -> None:
        # A contiguous view written by the kernel: the copy made for the
        # write gathers through the view, so it reads row 1, not row 0.
        scale = self._kernel(
            _increment_and_double,
            helion.Config(block_sizes=[256]),
            static_shapes=True,
        )
        x = torch.randn(2, 257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                y = x * 1
                return scale(y[1]) + y[0] + y[1]

        self._export_and_run(Model(), x, (x[1] + 1) * 3 + x[0])

    def test_clone_and_copy_back_export_and_cpp_runtime(self) -> None:
        # Cloning a view, calling the kernel on the clone, then copying
        # it back also works, and the write reaches the original tensor.
        scale = self._kernel(
            _increment_and_double,
            helion.Config(block_sizes=[256]),
            static_shapes=True,
        )
        x = torch.randn(2, 257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                y = x * 1
                w = y[1].clone()
                out = scale(w)
                y[1].copy_(w)
                return out + y[0] + y[1]

        self._export_and_run(Model(), x, (x[1] + 1) * 3 + x[0])

    def test_rejects_strided_view_mutation(self) -> None:
        # A written view with gaps cannot be copied for the write without
        # changing its strides, so export rejects it.
        scale = self._kernel(
            _increment_and_double,
            helion.Config(block_sizes=[256]),
            static_shapes=True,
        )
        x = torch.randn(514, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                y = x * 1
                return scale(y[1::2])

        program = torch.export.export(Model(), (x,), strict=True)
        with self.assertRaisesRegex(
            NotImplementedError, "mutation clones that change strides"
        ):
            to_edge_transform_and_lower(
                program,
                partitioner=[
                    CudaPartitioner(
                        [CudaBackend.generate_method_name_compile_spec("forward")]
                    )
                ],
            )

    def test_offset_transposed_view_mutation_export_and_cpp_runtime(self) -> None:
        # A dense transposed view at a nonzero storage offset: the copy
        # made for the write must read from the offset, not the start
        # of the storage.
        kernel = self._kernel(
            _increment_2d, helion.Config(block_sizes=[16, 64]), static_shapes=True
        )
        x = torch.randn(3, 64, 256, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                buf = x * 1
                kernel(buf[1].t())
                return buf

        expected = x.clone()
        expected[1] += 1
        self._export_and_run(Model(), x, expected)

    def test_transposed_view_mutation_export_and_cpp_runtime(self) -> None:

        # A dense but non-contiguous written view: the copy made for the
        # write must preserve its layout and read its elements.
        kernel = self._kernel(
            _increment_2d,
            helion.Config(block_sizes=[16, 64]),
            static_shapes=True,
        )
        x = torch.randn(128, 64, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                y = (x * 1).t()
                kernel(y)
                return y + y

        self._export_and_run(Model(), x, (x.t() + 1) * 2)

    def test_distinct_kernels_in_cond_branches_export_and_cpp_runtime(
        self,
    ) -> None:
        add = self._kernel(_add, helion.Config(block_sizes=[256]), static_shapes=True)
        add3 = self._kernel(_add3, helion.Config(block_sizes=[256]), static_shapes=True)
        x = torch.rand(257, device="cuda") + 0.5

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.cond(
                    x.sum() > 0,
                    lambda x: add(x, x),
                    lambda x: add3(x, x, x),
                    (x,),
                )

        self._export_and_run(Model(), x, x * 2)
        self._export_and_run(Model(), -x, -3 * x)

    def test_functional_mutation_export_and_cpp_runtime(self) -> None:
        kernel = self._kernel(
            _increment, helion.Config(block_sizes=[256]), static_shapes=True
        )
        x = torch.randn(257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                result = x.clone()
                kernel(result)
                return result

        self._export_and_run(Model(), x, x + 1)

    def test_buffer_mutation_export_and_cpp_runtime(self) -> None:
        kernel = self._kernel(
            _increment, helion.Config(block_sizes=[256]), static_shapes=True
        )
        x = torch.randn(257, device="cuda")

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("state", torch.zeros(257, device="cuda"))

            def forward(self, x):
                kernel(self.state)
                return self.state + x

        self._export_and_run(Model(), x, x + 1, expected_second=x + 2)

    def test_cond_on_padded_intermediate_export_and_cpp_runtime(self) -> None:
        self._test_cond_on_padded_intermediate(use_view=False)

    def test_cond_on_view_of_padded_intermediate_export_and_cpp_runtime(self) -> None:
        # The slice shares the producer's row stride and starts at offset one.
        self._test_cond_on_padded_intermediate(use_view=True)

    def _test_cond_on_padded_intermediate(self, *, use_view: bool) -> None:
        kernel = helion.kernel(
            config=helion.Config(block_sizes=[32, 256]), static_shapes=True
        )(_add_2d)
        x = torch.rand(64, 1500, device="cuda") + 0.5

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.randn(1500, 8, device="cuda"), requires_grad=False
                )

            def forward(self, x):
                y = x * 2
                operand = y[:, 1:] if use_view else y
                result = torch.cond(
                    x.sum() > 0, lambda v: kernel(v, v), lambda v: v.neg(), (operand,)
                )
                return result, y @ self.weight

        model = Model()
        y = x * 2
        operand = y[:, 1:] if use_view else y
        config = torch._inductor.config
        options = {"comprehensive_padding": True}
        if hasattr(config.triton, "tlx_mode"):
            options["triton.tlx_mode"] = None
        with config.patch(options):
            self._export_and_run(
                model, x, (operand * 2, y @ model.weight), rtol=1e-3, atol=1e-3
            )

    def test_cond_on_view_operand_export_and_cpp_runtime(self) -> None:
        # The cond operand is a restored slice view; the branch kernel
        # must be specialized on its real row stride.
        kernel = self._kernel(
            _add_2d, helion.Config(block_sizes=[16, 64]), static_shapes=True
        )
        x = torch.rand(64, 256, device="cuda") + 0.5

        class Model(torch.nn.Module):
            def forward(self, x):
                y = x * 1
                return torch.cond(
                    x.sum() > 0,
                    lambda v: kernel(v, v),
                    lambda v: v.neg(),
                    (y[:, :128],),
                )

        self._export_and_run(Model(), x, x[:, :128] * 2)

    def test_cond_branch_export_and_cpp_runtime(self) -> None:
        kernel = self._kernel(
            _add, helion.Config(block_sizes=[256]), static_shapes=True
        )
        x = torch.rand(257, device="cuda") + 0.5

        class Model(torch.nn.Module):
            def forward(self, x):
                # No constant in the other branch: the CUDA backend's other
                # cond tests use the same shape, and a tensor constant inside
                # a branch trips an unrelated AOTI retrace error.
                return torch.cond(
                    x.sum() > 0, lambda x: kernel(x, x), lambda x: x.neg(), (x,)
                )

        self._export_and_run(Model(), x, x * 2)

    def test_conv1d_and_helion_export_and_cpp_runtime(self) -> None:
        # nn.Conv1d is in the CUDA backend's decomposition table, so the AOTI
        # backend retraces the program with run_decompositions after this
        # pass; the spliced launch must survive that retrace.
        kernel = self._kernel(
            _add, helion.Config(block_sizes=[256]), static_shapes=True
        )
        x = torch.randn(1, 4, 257, device="cuda")

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv1d(4, 4, kernel_size=3, padding=1)

            def forward(self, x):
                y = self.conv(x)
                flat = y.reshape(-1)
                return kernel(flat, flat).view_as(y)

        model = Model().cuda()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        # Measured routing can replace the conv with a Triton template,
        # leaving no decomposition-table op. run_decompositions retraces
        # the whole program even then, so force the backend's check on
        # instead of depending on which conv measures faster here.
        expected = model.conv(x) * 2
        with mock.patch.object(
            aoti_backend,
            "contains_any_call_fn_target_op",
            return_value=True,
        ) as contains:
            # Loose tolerances: the compiled conv accumulates differently
            # from eager.
            self._export_and_run(model, x, expected, rtol=1e-2, atol=1e-2)
        self.assertTrue(contains.called)

    def test_user_input_mutation_export_and_cpp_runtime(self) -> None:
        kernel = self._kernel(
            _increment, helion.Config(block_sizes=[256]), static_shapes=True
        )
        x = torch.randn(257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                kernel(x)
                return x * 2

        # Outputs are the written-back mutated input, then the model output.
        self._export_and_run(Model(), x, (x + 1, (x + 1) * 2))

    def test_rejects_scalar_argument(self) -> None:
        kernel = self._kernel(
            _scale, helion.Config(block_sizes=[256]), static_shapes=True
        )
        x = torch.randn(257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                return kernel(x, 2.5)

        program = torch.export.export(Model(), (x,), strict=True)
        with self.assertRaisesRegex(
            NotImplementedError, "tensor-only arguments"
        ) as raised:
            LowerHelionPass()(program)
        self.assertTrue(any("_scale" in note for note in raised.exception.__notes__))

    def test_rejects_real_kernel_output_aliasing_input(self) -> None:
        kernel = self._kernel(
            _increment_and_return, helion.Config(block_sizes=[256]), static_shapes=True
        )
        x = torch.randn(257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                return kernel(x.clone())

        program = torch.export.export(Model(), (x,), strict=True)
        with self.assertRaisesRegex(
            NotImplementedError, "does not yet support aliased outputs"
        ) as raised:
            to_edge_transform_and_lower(
                program,
                partitioner=[
                    CudaPartitioner(
                        [CudaBackend.generate_method_name_compile_spec("forward")]
                    )
                ],
            )
        notes = []
        error = raised.exception
        while error is not None:
            notes.extend(getattr(error, "__notes__", []))
            error = error.__cause__ or error.__context__
        self.assertTrue(any("_increment_and_return" in note for note in notes))

    def test_rejects_capture_missing_private_field(self) -> None:
        kernel = self._kernel(
            _increment, helion.Config(block_sizes=[256]), static_shapes=True
        )
        graph = Graph()
        value = graph.placeholder("x")
        with FakeTensorMode():
            value.meta["val"] = torch.empty((257,), device="cuda")
        node = graph.call_function(
            helion_kernel_wrapper_functional,
            kwargs={
                "kernel_idx": helion_kernel_side_table.add_kernel(kernel),
                "constant_args": {},
                "tensor_args": {"x": value},
                "output_spec": {
                    "mutated_inputs": ["x"],
                },
                "tensors_to_clone": ["x"],
            },
        )
        with self.assertRaisesRegex(RuntimeError, "lacks the expected field"):
            lower_helion._trace_helion_call(node)

    def test_user_input_mutation_updates_signature(self) -> None:
        kernel = self._kernel(
            _increment, helion.Config(block_sizes=[256]), static_shapes=True
        )
        x = torch.randn(257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                kernel(x)
                return x * 2

        # The CUDA backend sees the functionalized Edge program.
        exported = torch.export.export(Model(), (x.clone(),), strict=True)
        program = to_edge(
            exported, compile_config=EdgeCompileConfig(_check_ir_validity=False)
        ).exported_program()
        LowerHelionPass()(program)
        self.assertFalse(
            any("helion_kernel_wrapper" in str(n.target) for n in program.graph.nodes)
        )
        names = {n.name for n in program.graph.nodes}
        self.assertTrue(
            all(spec.arg.name in names for spec in program.graph_signature.output_specs)
        )
        actual = x.clone()
        torch.testing.assert_close(program.module()(actual), (x + 1) * 2)
        torch.testing.assert_close(actual, x + 1)

    def test_call_inside_cond_branch(self) -> None:
        kernel = self._kernel(
            _add, helion.Config(block_sizes=[256]), static_shapes=True
        )
        x = torch.randn(257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.cond(
                    x.sum() > 0, lambda x: kernel(x, x), lambda x: x - 1, (x,)
                )

        program = torch.export.export(Model(), (x,), strict=True)
        LowerHelionPass()(program)
        program.validate()
        for module in program.graph_module.modules():
            self.assertFalse(
                any(
                    "helion_kernel_wrapper" in str(n.target) for n in module.graph.nodes
                )
            )
        for value in (x.abs(), -x.abs()):
            expected = value * 2 if value.sum() > 0 else value - 1
            torch.testing.assert_close(program.module()(value), expected)

    def test_cond_branch_sliced_operand_export_and_cpp_runtime(self) -> None:
        # The cond operand is a view one element into its storage. Inside the
        # branch it is a placeholder, but it is not a program input, so a
        # CuTe kernel must not be compiled as if it were fully aligned: the
        # exported program has to run, not fail its alignment check per call.
        kernel = self._kernel(
            _add, helion.Config(block_sizes=[256]), static_shapes=True
        )
        x = torch.rand(257, device="cuda") + 0.5

        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.cond(
                    x.sum() > 0,
                    lambda v: kernel(v, v),
                    lambda v: v.neg(),
                    (x[1:],),
                )

        self._export_and_run(Model(), x, x[1:] * 2)

    def test_rejects_layout_change_of_exported_output(self) -> None:
        graph = Graph()
        original, replacement = graph.placeholder("original"), graph.placeholder(
            "replacement"
        )
        with FakeTensorMode():
            original.meta["val"] = torch.empty((4, 8), device="cuda")
            replacement.meta["val"] = torch.empty((8, 4), device="cuda").t()
        # A stride-only difference is accepted: the replacement was
        # traced from refreshed arguments, and downstream fakes are
        # refreshed from it after splicing.
        lower_helion._check_same_tensor_layout(original, replacement)
        with FakeTensorMode():
            replacement.meta["val"] = torch.empty((8, 4), device="cuda")
        with self.assertRaisesRegex(NotImplementedError, "recorded for the call as"):
            lower_helion._check_same_tensor_layout(original, replacement)

    def test_rejects_outputs_aliasing_inputs(self) -> None:
        traced = make_fx(lambda x: x[1:], tracing_mode="fake")(
            torch.randn(8, device="cuda")
        )
        with self.assertRaisesRegex(NotImplementedError, "alias inputs"):
            lower_helion._check_outputs_do_not_alias_inputs(traced)

    def test_rejects_capture_without_semantic_fingerprint(self) -> None:
        kernel = self._kernel(
            _add, helion.Config(block_sizes=[256]), static_shapes=True
        )
        x = torch.randn(257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                return kernel(x, x)

        program = torch.export.export(Model(), (x,), strict=True)
        for node in program.graph.nodes:
            if "helion_kernel_wrapper" in str(node.target):
                spec = {
                    k: v
                    for k, v in node.kwargs["output_spec"].items()
                    if k != "_host_semantic_fingerprint"
                }
                node.kwargs = {**node.kwargs, "output_spec": spec}
        with self.assertRaisesRegex(RuntimeError, "host-semantic fingerprints"):
            LowerHelionPass()(program)

    def test_pass_does_not_tune_or_launch(self) -> None:
        kernel = self._kernel(
            _add, helion.Config(block_sizes=[256]), static_shapes=True
        )
        x = torch.randn(257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                return kernel(x, x)

        program = torch.export.export(Model(), (x,), strict=True)
        for node in program.graph.nodes:
            if "helion_kernel_wrapper" in str(node.target):
                node.meta["stack_trace"] = "probe-stack-trace"
        with (
            mock.patch.object(
                BoundKernel, "autotune", side_effect=AssertionError("unexpected tuning")
            ),
            mock.patch.object(
                BoundKernel,
                "__call__",
                side_effect=AssertionError("unexpected Helion launch"),
            ),
            mock.patch.object(
                JITFunction, "run", side_effect=AssertionError("unexpected launch")
            ),
            mock.patch.object(
                helion_cute, "export_cute_call", wraps=helion_cute.export_cute_call
            ) as export_call,
        ):
            LowerHelionPass()(program)
        # A CuTe launch never goes through JITFunction.run; Helion's export
        # records the launch instead of making it, which is what proves the
        # pass did not launch it either.
        self.assertEqual(export_call.call_count, 1 if self.BACKEND == "cute" else 0)
        program.validate()
        self.assertTrue(self._has_launch(program.graph))
        launches = [
            n
            for n in program.graph.nodes
            if self.LAUNCH_MARKER in str(n.target)
            or (n.args and self.LAUNCH_MARKER in str(n.args[0]))
        ]
        self.assertTrue(launches)
        self.assertEqual(
            [n.meta.get("stack_trace") for n in launches],
            ["probe-stack-trace"] * len(launches),
        )
        if self.BACKEND == "cute":
            launch = next(
                n for n in program.graph.nodes if self.LAUNCH_MARKER in str(n.target)
            )
            self.assertIn(torch.Tag.needs_exact_strides, launch.target.tags)
        self.assertFalse(
            any("helion_kernel_wrapper" in str(n.target) for n in program.graph.nodes)
        )
        torch.testing.assert_close(program.module()(x), x * 2)

    def test_dynamic_kernel_static_export(self) -> None:
        # A kernel defined with static_shapes=False also lowers when the
        # exported shapes happen to be static. CuTe kernels are compiled
        # for one set of sizes, so the CuTe backend keeps requiring
        # static_shapes=True.
        kernel = self._kernel(
            _add, helion.Config(block_sizes=[256]), static_shapes=False
        )
        x = torch.randn(257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                return kernel(x, x)

        program = torch.export.export(Model(), (x,), strict=True)
        if self.BACKEND != "triton":
            with self.assertRaisesRegex(NotImplementedError, "static_shapes=True"):
                LowerHelionPass()(program)
            return
        LowerHelionPass()(program)
        self.assertTrue(self._has_launch(program.graph))
        self.assertFalse(
            any("helion_kernel_wrapper" in str(n.target) for n in program.graph.nodes)
        )
        torch.testing.assert_close(program.module()(x), x * 2)

    def test_dynamic_m_export_and_cpp_runtime(self) -> None:
        # Prefill-style dynamic sequence length: one .pte, several
        # values of M, checked against eager in the C++ runtime.
        if self.BACKEND != "triton":
            self.skipTest("dynamic shapes are supported on the Triton backend only")
        from torch.export import Dim

        kernel = self._kernel(
            _add_2d, helion.Config(block_sizes=[16, 64]), static_shapes=False
        )
        x = torch.randn(64, 256, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                return kernel(x, x)

        dynamic = {"x": {0: Dim("m", min=1, max=256)}}
        largest = torch.randn(256, 256, device="cuda")
        self._export_and_run(
            Model(),
            x,
            x * 2,
            expected_second=largest * 2,
            dynamic_shapes=dynamic,
            second_inputs=largest,
        )
        smallest = torch.randn(1, 256, device="cuda")
        self._export_and_run(
            Model(),
            x,
            x * 2,
            expected_second=smallest * 2,
            dynamic_shapes=dynamic,
            second_inputs=smallest,
        )

    def test_attention_dynamic_m_export_and_cpp_runtime(self) -> None:
        # _attention specializes only the static head_dim, so a dynamic
        # sequence length lowers.
        if self.BACKEND != "triton":
            self.skipTest("dynamic shapes are supported on the Triton backend only")
        from torch.export import Dim

        kernel = self._kernel(
            _attention,
            helion.Config(block_sizes=[1, 64, 32], num_warps=4, num_stages=2),
            static_shapes=False,
        )
        qkv = torch.randn(3, 2, 4, 256, 64, device="cuda", dtype=torch.float16)

        class Model(torch.nn.Module):
            def forward(self, qkv):
                return kernel(qkv[0], qkv[1], qkv[2])

        def expected(tensor):
            return torch.nn.functional.scaled_dot_product_attention(
                tensor[0].float(), tensor[1].float(), tensor[2].float()
            )

        larger = torch.randn(3, 2, 4, 300, 64, device="cuda", dtype=torch.float16)
        self._export_and_run(
            Model(),
            qkv,
            expected(qkv),
            expected_second=expected(larger),
            rtol=2e-2,
            atol=2e-2,
            dynamic_shapes={"qkv": {3: Dim("m", min=1, max=512)}},
            second_inputs=larger,
        )

    def test_dynamic_inner_dim_export_and_cpp_runtime(self) -> None:
        if self.BACKEND != "triton":
            self.skipTest("dynamic shapes are supported on the Triton backend only")
        from torch.export import Dim

        kernel = self._kernel(
            _add_2d, helion.Config(block_sizes=[16, 64]), static_shapes=False
        )
        x = torch.randn(64, 256, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                return kernel(x, x)

        other = torch.randn(64, 499, device="cuda")
        self._export_and_run(
            Model(),
            x,
            x * 2,
            expected_second=other * 2,
            dynamic_shapes={"x": {1: Dim("n", min=1, max=512)}},
            second_inputs=other,
        )

    def test_dynamic_read_static_write_export_and_cpp_runtime(self) -> None:
        # Prefill writes a statically shaped KV cache from dynamic-M
        # inputs: only written arguments must stay static.
        if self.BACKEND != "triton":
            self.skipTest("dynamic shapes are supported on the Triton backend only")
        from torch.export import Dim

        kernel = self._kernel(
            _fill_from, helion.Config(block_sizes=[16, 64]), static_shapes=False
        )
        x = torch.randn(64, 64, device="cuda")

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("cache", torch.zeros(256, 64, device="cuda"))

            def forward(self, x):
                kernel(self.cache, x)
                return self.cache

        def filled(rows, total=256):
            return torch.cat(
                [rows, torch.zeros(total - rows.shape[0], 64, device="cuda")]
            )

        other = torch.randn(100, 64, device="cuda")
        self._export_and_run(
            Model(),
            x,
            filled(x + 1),
            expected_second=filled(other + 1),
            dynamic_shapes={"x": {0: Dim("m", min=1, max=256)}},
            second_inputs=other,
        )

    def test_rejects_dynamic_written_argument(self) -> None:
        if self.BACKEND != "triton":
            self.skipTest("dynamic shapes are supported on the Triton backend only")
        from torch.export import Dim

        kernel = self._kernel(
            _increment_2d, helion.Config(block_sizes=[16, 64]), static_shapes=False
        )
        x = torch.randn(64, 64, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                y = x * 1
                kernel(y)
                return y

        program = torch.export.export(
            Model(),
            (x,),
            dynamic_shapes={"x": {0: Dim("m", min=1, max=256)}},
            strict=True,
        )
        with self.assertRaisesRegex(
            NotImplementedError, "dynamic shapes for written arguments"
        ):
            to_edge_transform_and_lower(
                program,
                partitioner=[
                    CudaPartitioner(
                        [CudaBackend.generate_method_name_compile_spec("forward")]
                    )
                ],
            )

    def test_guard_added_after_trace_is_rejected_before_splicing(self) -> None:
        if self.BACKEND != "triton":
            self.skipTest("dynamic shapes are supported on the Triton backend only")
        from torch.export import Dim

        kernel = self._kernel(
            _add, helion.Config(block_sizes=[256]), static_shapes=False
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
        real_trace = lower_helion._trace_helion_call

        def trace_then_guard(node, *args, **kwargs):
            result = real_trace(node, *args, **kwargs)
            captured = lower_helion._read_captured_call(node)
            fake = next(iter(captured.tensor_args.values())).meta["val"]
            int(fake.shape[0])
            return result

        with (
            mock.patch.object(
                lower_helion, "_trace_helion_call", side_effect=trace_then_guard
            ),
            mock.patch.object(lower_helion, "_splice_traced_graph") as splice,
        ):
            with self.assertRaisesRegex(NotImplementedError, "assumes"):
                LowerHelionPass()(program)
        splice.assert_not_called()

    def test_downstream_refresh_assumptions_stop_before_second_kernel(self) -> None:
        if self.BACKEND != "triton":
            self.skipTest("dynamic shapes are supported on the Triton backend only")
        from torch.export import Dim

        kernel = self._kernel(
            _add, helion.Config(block_sizes=[256]), static_shapes=False
        )

        class Model(torch.nn.Module):
            def forward(self, x, y):
                return kernel(x, x) + 1, kernel(y, y)

        for change, diagnostic in (
            ("guard", "assumes"),
            ("range", "changed the range"),
        ):
            with self.subTest(change=change):
                program = torch.export.export(
                    Model(),
                    (torch.randn(64, device="cuda"), torch.randn(32, device="cuda")),
                    dynamic_shapes={
                        "x": {0: Dim("m", min=2, max=256)},
                        "y": {0: Dim("n", min=2, max=256)},
                    },
                    strict=True,
                )
                size = (
                    next(n for n in program.graph.nodes if n.name == "y")
                    .meta["val"]
                    .shape[0]
                )
                env = size.node.shape_env
                real_refresh = lower_helion._refresh_view_fakes

                def refresh_then_specialize(
                    *args,
                    real_refresh=real_refresh,
                    change=change,
                    size=size,
                    env=env,
                    **kwargs,
                ):
                    result = real_refresh(*args, **kwargs)
                    if kwargs.get("seeds"):
                        if change == "guard":
                            int(size)
                        else:
                            env.constrain_symbol_range(
                                size.node.expr, compiler_min=2, compiler_max=64
                            )
                    return result

                with (
                    mock.patch.object(
                        lower_helion,
                        "_refresh_view_fakes",
                        side_effect=refresh_then_specialize,
                    ),
                    mock.patch.object(
                        lower_helion,
                        "_trace_helion_call",
                        wraps=lower_helion._trace_helion_call,
                    ) as trace,
                    self.assertRaisesRegex(
                        NotImplementedError,
                        f"Downstream fake layout replay {diagnostic}",
                    ) as failed,
                ):
                    LowerHelionPass()(program)
                trace.assert_called_once()
                self.assertFalse(getattr(failed.exception, "__notes__", ()))

    def test_generated_scaled_index_near_int32_boundary(self) -> None:
        n_max = (2**31 - 1) // 3 + 1 - 86
        # The old widest-block margin fits, but the indirectly scaled tail does not.
        self.assertLess(3 * (n_max - 1) + 1 + 255, 2**31)
        self.assertGreaterEqual(3 * (math.ceil(n_max / 256) * 256 - 1), 2**31)
        self._check_generated_int32_boundary(_scaled_tile_index, n_max, scaled=True)

    def test_generated_shifted_index_near_int32_boundary(self) -> None:
        n_max = 2**31 - 130
        # The origin + lane wraps before the user index subtracts the origin.
        self.assertEqual(129 + math.ceil(n_max / 128) * 128 - 1, 2**31)
        self._check_generated_int32_boundary(_shifted_tile_index, n_max, scaled=False)

    def _check_generated_int32_boundary(self, fn, n_max, *, scaled) -> None:
        if self.BACKEND != "triton":
            self.skipTest("dynamic shapes are supported on the Triton backend only")
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        def make_launch_recorder(launches):
            def capture_launch(device, grid, *args, **kwargs):
                launches.append((device, grid, args, kwargs))

            return capture_launch

        block_size = 256 if scaled else 128
        for bound in (n_max - block_size, n_max):
            with self.subTest(bound=bound):
                env = ShapeEnv()
                mode = FakeTensorMode(shape_env=env, static_shapes=False)
                size = mode.from_tensor(torch.empty(257)).shape[0]
                env.constrain_symbol_range(
                    size.node.expr, compiler_min=2, compiler_max=bound
                )
                with mode:
                    x = torch.empty(3 * size - 2 if scaled else size, device="cuda")
                    args = (x, torch.empty(size, device="cuda")) if scaled else (x,)
                config = helion.Config(block_sizes=[block_size])
                kernel = self._kernel(fn, config, static_shapes=False)
                source = kernel.bind(args).to_code(config)
                lower_helion._check_index_range(kernel, list(args))
                entry = getattr(lower_helion.PyCodeCache.load(source), kernel.name)
                launches = []
                capture_launch = make_launch_recorder(launches)

                with mode:
                    entry(*args, _launcher=capture_launch)
                self.assertEqual(len(launches), 1)
                if bound < n_max:
                    lower_helion._check_triton_index_arithmetic(*launches[0])
                else:
                    with self.assertRaisesRegex(
                        NotImplementedError, "exceeds signed int32"
                    ):
                        lower_helion._check_triton_index_arithmetic(*launches[0])

    def test_index_range_check_receives_launch_operands(self) -> None:
        if self.BACKEND != "triton":
            self.skipTest("dynamic shapes are supported on the Triton backend only")
        from torch.export import Dim

        kernel = self._kernel(
            _add_2d,
            helion.Config(block_sizes=[16, 64], flatten_loops=[True]),
            static_shapes=False,
        )
        x = torch.randn(64, 256, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                return kernel(x, x)

        program = torch.export.export(
            Model(),
            (x,),
            dynamic_shapes={"x": {0: Dim("m", min=1, max=256)}},
            strict=True,
        )
        with mock.patch.object(
            lower_helion,
            "_check_index_range",
            wraps=lower_helion._check_index_range,
        ) as check:
            LowerHelionPass()(program)
        self.assertTrue(check.called)
        for call in check.call_args_list:
            tensors = call.args[1]
            self.assertTrue(tensors)
            self.assertTrue(
                any(
                    not isinstance(size, int)
                    for tensor in tensors
                    for size in tensor.shape
                )
            )

    def test_dynamic_int64_kernel_lowers_and_runs(self) -> None:
        if self.BACKEND != "triton":
            self.skipTest("dynamic shapes are supported on the Triton backend only")
        from torch.export import Dim

        kernel = self._kernel(
            _add_2d,
            helion.Config(block_sizes=[16, 64]),
            static_shapes=False,
            index_dtype=torch.int64,
        )
        x = torch.randn(64, 256, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                return kernel(x, x)

        program = torch.export.export(
            Model(),
            (x,),
            dynamic_shapes={"x": {0: Dim("m", min=1, max=256)}},
            strict=True,
        )
        LowerHelionPass()(program)
        torch.testing.assert_close(program.module()(x), x * 2)
        larger = torch.randn(256, 256, device="cuda")
        torch.testing.assert_close(program.module()(larger), larger * 2)

    def test_rejects_specialized_dynamic_size(self) -> None:
        if self.BACKEND != "triton":
            self.skipTest("dynamic shapes are supported on the Triton backend only")
        from torch._dynamo.exc import UserError
        from torch.export import Dim

        kernel = self._kernel(
            _add_specialized_m, helion.Config(block_sizes=[256]), static_shapes=False
        )
        x = torch.randn(64, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                return kernel(x, x)

        # Helion 1.6.5 propagates hl.specialize to Dynamo during strict export.
        with self.assertRaisesRegex(
            UserError, r"marked m as dynamic.*specialized.*constant \(64\)"
        ):
            torch.export.export(
                Model(),
                (x,),
                dynamic_shapes={"x": {0: Dim("m", min=1, max=256)}},
                strict=True,
            )

    def test_rejects_dynamic_shapes_for_static_kernel(self) -> None:
        if self.BACKEND != "triton":
            self.skipTest("dynamic shapes are supported on the Triton backend only")
        from torch.export import Dim

        kernel = self._kernel(
            _add, helion.Config(block_sizes=[256]), static_shapes=True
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
        with self.assertRaisesRegex(NotImplementedError, "static_shapes=False"):
            LowerHelionPass()(program)

    def test_rejects_mutation_clone_layout_change(self) -> None:
        kernel = self._kernel(
            _increment, helion.Config(block_sizes=[256]), static_shapes=True
        )
        graph = Graph()
        value = graph.placeholder("x")
        with FakeTensorMode():
            value.meta["val"] = torch.empty_strided((257,), (2,), device="cuda")
        node = graph.call_function(
            helion_kernel_wrapper_functional,
            kwargs={
                "kernel_idx": helion_kernel_side_table.add_kernel(kernel),
                "constant_args": {},
                "tensor_args": {"x": value},
                "output_spec": {
                    "leaf_specs": [],
                    "direct_aliases": {},
                    "mutated_inputs": ["x"],
                },
                "tensors_to_clone": ["x"],
            },
        )
        with self.assertRaisesRegex(
            NotImplementedError,
            "mutation clones that change strides",
        ):
            lower_helion._trace_helion_call(node)

    def test_rejects_changed_capture_semantics(self) -> None:
        kernel = self._kernel(
            _add, helion.Config(block_sizes=[256]), static_shapes=True
        )
        x = torch.randn(257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                return kernel(x, x)

        program = torch.export.export(Model(), (x,), strict=True)
        for node in program.graph.nodes:
            if "helion_kernel_wrapper" in str(node.target):
                spec = dict(node.kwargs["output_spec"])
                spec["_host_semantic_fingerprint"] = "different capture"
                node.kwargs = {**node.kwargs, "output_spec": spec}
        with self.assertRaisesRegex(RuntimeError, "different host semantics"):
            LowerHelionPass()(program)

    def test_rejects_config_list(self) -> None:
        kernel = helion.kernel(
            backend=self.BACKEND,
            configs=[
                helion.Config(block_sizes=[128]),
                helion.Config(block_sizes=[256]),
            ],
            static_shapes=True,
        )(_add)
        x = torch.randn(257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                return kernel(x, x)

        program = torch.export.export(Model(), (x,), strict=True)
        with self.assertRaisesRegex(ValueError, "Select one Helion config offline"):
            LowerHelionPass()(program)

    def test_rejects_unselected_config(self) -> None:
        kernel = helion.kernel(backend=self.BACKEND, static_shapes=True)(_add)
        x = torch.randn(257, device="cuda")

        class Model(torch.nn.Module):
            def forward(self, x):
                return kernel(x, x)

        program = torch.export.export(Model(), (x,), strict=True)
        with self.assertRaisesRegex(ValueError, "Select one Helion config offline"):
            LowerHelionPass()(program)
