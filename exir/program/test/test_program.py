# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

import copy
import os
import tempfile
import unittest
from typing import Any, Dict
from unittest.mock import patch

import torch
from executorch.exir import (
    capture,
    EdgeCompileConfig,
    ExecutorchBackendConfig,
    ExecutorchProgram,
)
from executorch.exir._serialize._cord import Cord, FileBackedData
from executorch.exir.backend.test.op_partitioner_demo import (
    AddMulPartitionerDemo,
    AllNodesPartitionerDemo,
    NonDecompTestPartitioner,
)
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.error import ExportError, InternalError
from executorch.exir.lowered_backend_module import get_lowered_submodules
from executorch.exir.pass_base import ExportPass
from executorch.exir.passes import MemoryPlanningPass
from executorch.exir.program._program import (
    _transform,
    EdgeProgramManager,
    ExecutorchProgramManager,
    to_edge,
    to_edge_transform_and_lower,
)
from executorch.exir.tracer import _default_decomposition_table
from executorch.exir.verification.verifier import EXIREdgeDialectVerifier

from executorch.extension.export_util.utils import save_pte_program
from executorch.extension.pybindings.portable_lib import (
    _load_for_executorch_from_buffer,
)
from torch._export.verifier import SpecViolationError, Verifier
from torch._higher_order_ops import map as torch_map
from torch.export import Dim, export, ExportedProgram
from torch.export._trace import _export
from torch.fx.passes.infra.pass_manager import PassManager

from torch.library import impl, Library
from torch.nn import functional as F


class TestLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(32, 16, bias=True)

    def forward(self, x):
        return self.linear(x)

    @classmethod
    def _get_random_inputs(cls):
        x = torch.rand(8, 32)
        return (x,)


class TestSDPA(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, query, key, value):
        return torch.ops.aten.scaled_dot_product_attention.default(query, key, value)

    @classmethod
    def _get_random_inputs(cls):
        d_k = 64
        batch = 16
        seq_len = 10
        query = torch.rand(batch, seq_len, d_k)
        key = torch.rand(batch, seq_len, d_k)
        value = torch.rand(batch, seq_len, d_k)
        return (query, key, value)


class TestLinearSDPACombined(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(32, 16, bias=True)

    def forward(self, x, query, key, value):
        x = self.linear(x)
        return (
            x,
            torch.ops.aten.scaled_dot_product_attention.default(query, key, value),
        )

    @classmethod
    def _get_random_inputs(cls):
        return TestLinear._get_random_inputs() + TestSDPA._get_random_inputs()


class TestUpsample(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return x

    @classmethod
    def _get_random_inputs(cls):
        x = torch.randn(1, 1, 8, 8)
        return (x,)


class TestLSTM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = torch.nn.LSTM(input_size=8, hidden_size=16, batch_first=True)

    def forward(self, x):
        return self.lstm(x)

    @classmethod
    def _get_random_inputs(cls):
        return (torch.rand(1, 10, 8),)


class WrapperModule(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


lib = Library("exir_program_test_op", "DEF")

# Fake a operator for testing.
# This operator takes two tensors as input and returns the first one.
lib.define("foo(Tensor self, Tensor other) -> Tensor")


@impl(lib, "foo", "CPU")
def foo(a, b):
    # do nothing and return a.
    return a + b


@impl(lib, "foo", "Meta")
def foo_meta(a, b):
    # do nothing and return a.
    return torch.empty_like(a)


def get_exported_programs() -> Dict[str, ExportedProgram]:
    class Forward(torch.nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            z = torch.mul(x, y)
            return torch.add(z, x)

    forward = Forward()

    class Foo(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.add(x, torch.ones(1))

    foo = Foo()

    programs = {}
    programs["forward"] = export(
        forward,
        args=(
            torch.ones(1),
            torch.zeros(1),
        ),
        strict=True,
    ).run_decompositions()
    programs["foo"] = export(foo, (torch.ones(1),), strict=True).run_decompositions()
    return programs


def get_config_methods() -> Dict[str, Any]:
    def bam():
        return 3

    def bar():
        return "bar"

    return {"bam": bam(), "bar": bar()}


class AddToMulPassEdge(ExportPass):
    def call_operator(self, op, args, kwargs, meta):
        if op == exir_ops.edge.aten.add.Tensor:
            return super().call_operator(
                exir_ops.edge.aten.mul.Tensor, args, kwargs, meta
            )
        else:
            return super().call_operator(op, args, kwargs, meta)


class TestProgramManagers(unittest.TestCase):
    def test_edge_manager_basic_api(self):
        edge_manager: EdgeProgramManager = to_edge(
            get_exported_programs(), get_config_methods()
        )

        # test basic apis
        self.assertEqual(edge_manager.methods, {"forward", "foo"})
        self.assertEqual(edge_manager.config_methods, {"bam", "bar"})

        # test dialect is correct
        try:
            EXIREdgeDialectVerifier()(
                edge_manager.exported_program("forward").graph_module
            )
            EXIREdgeDialectVerifier()(edge_manager.exported_program("foo").graph_module)
        except ExportError as e:
            self.assertTrue(False, msg="Graph not in edge dialect : " + e.msg)

    def test_executorch_manager_basic_api(self):
        executorch_manager: ExecutorchProgramManager = to_edge(
            get_exported_programs(), get_config_methods()
        ).to_executorch()

        # test basic apis
        self.assertEqual(executorch_manager.methods, {"forward", "foo"})
        self.assertEqual(executorch_manager.config_methods, {"bam", "bar"})

        # test that the emitted output is correct
        self.assertEqual(
            len(executorch_manager._emitter_output.program.execution_plan), 4
        )

        # test that the buffer is correct
        executorch_module = _load_for_executorch_from_buffer(executorch_manager.buffer)
        self.assertEqual(
            executorch_module.run_method("forward", (torch.ones(1), torch.zeros(1)))[0],
            torch.ones(1),
        )
        self.assertEqual(
            executorch_module.run_method("foo", (torch.ones(1),))[0],
            torch.ones(1) + torch.ones(1),
        )
        self.assertEqual(
            executorch_module.run_method("bar", ())[0],
            "bar",
        )
        self.assertEqual(
            executorch_module.run_method("bam", ())[0],
            3,
        )

    def test_executorch_manager_multi_config(self):
        def get_executorch_memory_planning_passes() -> Dict[str, MemoryPlanningPass]:
            return {
                "forward": MemoryPlanningPass(
                    alloc_graph_input=True,
                    alloc_graph_output=False,
                ),
                "foo": MemoryPlanningPass(
                    alloc_graph_input=False,
                    alloc_graph_output=True,
                ),
            }

        executorch_manager: ExecutorchProgramManager = to_edge(
            get_exported_programs(), get_config_methods()
        ).to_executorch(
            ExecutorchBackendConfig(
                memory_planning_pass=get_executorch_memory_planning_passes()
            )
        )

        method = executorch_manager._emitter_output.program.execution_plan[0]
        if method.name == "forward":
            for input_val in method.inputs:
                evalue = method.values[input_val]
                self.assertEqual(evalue.val.allocation_info, None)
            for output_val in method.outputs:
                evalue = method.values[output_val]
                self.assertNotEqual(evalue.val.allocation_info, None)
            for input_val in method.inputs:
                evalue = method.values[input_val]
                self.assertEqual(evalue.val.allocation_info, None)
            for output_val in method.outputs:
                evalue = method.values[output_val]
                self.assertNotEqual(evalue.val.allocation_info, None)

    def test_no_getattr(self):
        class Mul(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x * 3.14

        mul = Mul()
        ep = to_edge(
            torch.export.export(mul, (torch.ones(1),), strict=True)
        ).exported_program()
        for node in ep.graph.nodes:
            self.assertNotEqual(node.op, "get_attr")

    def test_while(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)
                self.dec = torch.nn.Buffer(torch.tensor(1))

            def forward(self, iter, x):
                def cond_fn(it, x):
                    return it - self.dec > 0

                def body_fn(it, x):
                    return it - 1, self.linear(x)

                return torch._higher_order_ops.while_loop(cond_fn, body_fn, (iter, x))

        # Instantiate and export
        inp = (torch.tensor(3), torch.randn(2, 2))
        exported = export(M(), inp)
        ep = to_edge(exported)
        # TODO(jakeszwe)
        with self.assertRaisesRegex(
            InternalError, "Unsupported control flow operator: while_loop"
        ):
            ep.to_executorch()

    def test_constraint_present_after_dce(self):
        import executorch.exir as exir

        class M(torch.nn.Module):
            def forward(self, x, y):
                z = y.item()
                torch._check(z > 0)
                torch._check(z < 4)
                return x[z : z + y.shape[0]]

        ep = torch.export.export(M(), (torch.randn(10), torch.tensor([3])), strict=True)

        edge_manager = to_edge(
            ep, compile_config=exir.EdgeCompileConfig(_check_ir_validity=False)
        )
        edge_manager.to_executorch()

    def test_check_tensor_all(self):
        class M(torch.nn.Module):
            def forward(self, x):
                torch._check_tensor_all(x.abs() < 1e9)
                return x * 2

        to_edge(export(M(), (torch.randn(4),))).to_executorch()

    def test_sort(self):
        class Sort(torch.nn.Module):
            def forward(self, x):
                values, indices = torch.sort(x, descending=True, stable=True)
                return torch.sort(x).values, values, indices

        model = Sort()
        x = torch.tensor([[2.0, 1.0], [0.0, -1.0]]).repeat(1, 16)
        program = to_edge(export(model, (x,))).to_executorch()
        stable_sorts = program.exported_program().graph.find_nodes(
            op="call_function", target=torch.ops.aten.sort.values_stable
        )
        self.assertEqual(len(stable_sorts), 1)
        self.assertIs(stable_sorts[0].kwargs["stable"], True)
        module = _load_for_executorch_from_buffer(program.buffer)
        torch.testing.assert_close(tuple(module.forward((x,))), model(x))

    def test_embedding_bag_frozen_weight(self):
        model = torch.nn.EmbeddingBag(10, 3, mode="sum").requires_grad_(False)
        inputs = (torch.tensor([1, 2, 4, 5, 4, 3]), torch.tensor([0, 2, 4]))
        executorch_module = _load_for_executorch_from_buffer(
            to_edge(export(model, inputs)).to_executorch().buffer
        )
        self.assertTrue(
            torch.allclose(
                executorch_module.run_method("forward", inputs)[0], model(*inputs)
            )
        )

    def test_embedding_bag_int32_offsets(self):
        # Export allocates the auxiliary outputs with the offsets dtype.
        inputs = (
            torch.tensor([1, 2, 4, 5, 4, 3]),
            torch.tensor([0, 2, 4], dtype=torch.int32),
        )
        for mode in ("sum", "mean", "max"):
            with self.subTest(mode=mode):
                model = torch.nn.EmbeddingBag(10, 3, mode=mode)
                executorch_module = _load_for_executorch_from_buffer(
                    to_edge(export(model, inputs)).to_executorch().buffer
                )
                self.assertTrue(
                    torch.allclose(
                        executorch_module.run_method("forward", inputs)[0],
                        model(*inputs),
                    )
                )

    def test_antialiased_resize(self):
        class Resize(torch.nn.Module):
            def forward(self, x):
                return (
                    F.interpolate(x, size=(24, 18), mode="bicubic", antialias=True),
                    F.interpolate(
                        x, scale_factor=(1.75, 0.45), mode="bicubic", antialias=True
                    ),
                    F.interpolate(
                        x,
                        scale_factor=(0.4, 1.3),
                        mode="bicubic",
                        align_corners=True,
                        antialias=True,
                    ),
                )

        generator = torch.Generator().manual_seed(0)

        def image(h, w, dtype, memory_format=torch.contiguous_format):
            if dtype == torch.uint8:
                t = torch.randint(
                    0, 256, (1, 3, h, w), dtype=dtype, generator=generator
                )
            else:
                t = torch.randn(1, 3, h, w, generator=generator)
            return t.to(memory_format=memory_format)

        dims = {"x": {2: Dim("h", min=8, max=64), 3: Dim("w", min=8, max=64)}}
        sizes = [(24, 32), (64, 64)]
        cases = []
        for dtype in (torch.float32, torch.uint8):
            cases.append((None, [image(24, 32, dtype)]))
            for f in (torch.contiguous_format, torch.channels_last):
                cases.append((dims, [image(h, w, dtype, f) for h, w in sizes]))
        for dynamic_shapes, inputs in cases:
            edge = to_edge(
                export(Resize(), (inputs[0],), dynamic_shapes=dynamic_shapes)
            )
            # The op stays whole and runs on its portable kernel.
            self.assertEqual(
                self._count_nodes(
                    edge.exported_program().graph_module,
                    [exir_ops.edge.aten._upsample_bicubic2d_aa.default],
                ),
                3,
            )
            program = _load_for_executorch_from_buffer(edge.to_executorch().buffer)
            for t in inputs:
                with self.subTest(
                    dtype=t.dtype,
                    dynamic=dynamic_shapes is not None,
                    shape=t.shape,
                    channels_last=t.is_contiguous(memory_format=torch.channels_last),
                ):
                    # uint8 follows ATen's fixed-point path exactly.
                    tol = 0 if t.dtype == torch.uint8 else 1e-5
                    for actual, expected in zip(program.forward((t,)), Resize()(t)):
                        torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)

    def test_float_sym_max_min_rejected(self):
        # The runtime's sym_max and sym_min kernels only take ints.
        def model(sym_op):
            class M(torch.nn.Module):
                def forward(self, x, y):
                    return x + sym_op(y.item(), 2)

            return M()

        for sym_op in (torch.sym_max, torch.sym_min):
            to_edge(export(model(sym_op), (torch.ones(1), torch.tensor(3))))
            with self.assertRaisesRegex(SpecViolationError, "only supports int"):
                to_edge(export(model(sym_op), (torch.ones(1), torch.tensor(1.25))))

        class Cond(torch.nn.Module):
            def forward(self, pred, x, y):
                return torch.cond(
                    pred,
                    lambda x, y: x + torch.sym_max(y.item(), 2),
                    lambda x, y: x - y,
                    (x, y),
                )

        with self.assertRaisesRegex(SpecViolationError, "only supports int"):
            to_edge(
                export(Cond(), (torch.tensor(True), torch.ones(1), torch.tensor(1.25)))
            )

    def test_as_strided_of_nonzero(self):
        x = torch.arange(6.0).view(2, 3)

        def lower(f, to=to_edge):
            ep = export(WrapperModule(f), (x,), strict=True)
            return to(ep, compile_config=EdgeCompileConfig(_check_ir_validity=False))

        def read(x):
            return torch.as_strided_copy(x, (2,), (1,))

        def two(x):
            return torch.nonzero(x).narrow(0, 0, 2)

        def branch(x):
            return torch.cond(
                x.sum() > 0,
                lambda n, x: (x[:, 1:].t() + 1, n + 1),
                lambda n, x: (x[:, 1:].t() + 2, x[:, 1:].t().long()),
                (two(x), x),
            )

        for f in (
            lambda x: read(x.expand(torch.nonzero(x).shape[0], 2, 3)),
            lambda x: read(x[torch.nonzero(x)[:, 0]]),
            lambda x: read(torch.nonzero(x[0])),
            lambda x: read(torch.nonzero(x).contiguous()),
            lambda x: read(torch.gather(x, 1, two(x))),
            lambda x: read(torch.linalg.svd(two(x).float())[1]),
            lambda x: branch(x)[0].fill_diagonal_(9),
            lambda x: torch_map(lambda v, n: read(v) + n.sum(), x, two(x)),
            lambda x: ((p := two(x).float()) @ p.t()).fill_diagonal_(0),
            lambda x: torch.cdist(p := x[two(x)[:, 0]], p).fill_diagonal_(9),
        ):
            with self.subTest(line=f.__code__.co_firstlineno):
                module = lower(f).exported_program().module()
                torch.testing.assert_close(module(x), f(x))

        for f in (
            lambda x: (torch.nonzero(x) + 1)[:, 0].as_strided((2,), (1,)),
            lambda x: two(x).split(1, 1)[0].as_strided_scatter(two(x)[0], (2,), (1,)),
            lambda x: read(torch.select_copy(torch.nonzero(x), 1, 0)),
            lambda x: x.flatten()[two(x)].fill_diagonal_(3),
            lambda x: read(branch(x)[1]),
            lambda x: torch_map(read, two(x)),
        ):
            for to in (to_edge, to_edge_transform_and_lower):
                with self.subTest(line=f.__code__.co_firstlineno, to=to.__name__):
                    with self.assertRaisesRegex(
                        RuntimeError, "(?s)Use indexing instead.*test_program.py"
                    ):
                        lower(f, to)

        with self.assertRaisesRegex(RuntimeError, "comes from torch.nonzero"):
            capture(lambda x: read(torch.nonzero(x)), (x,)).to_edge()

    def test_data_dependent(self):
        with torch.library._scoped_library("mylib", "FRAGMENT") as lib:
            torch.library.define(
                "mylib::foo1",
                "(Tensor a, Tensor b) -> Tensor",
                tags=torch.Tag.pt2_compliant_tag,
                lib=lib,
            )

            @torch.library.impl("mylib::foo1", "cpu", lib=lib)
            def foo_impl(a, b):
                return a + b

            @torch.library.register_fake("mylib::foo1", lib=lib)
            def mylib_foo_default_fake(*args, **kwargs):
                ctx = torch.library.get_ctx()
                fake_shape = ctx.new_dynamic_size()
                return torch.empty(fake_shape, dtype=torch.float32, device="cpu")

            class M(torch.nn.Module):
                def forward(self, a, b, c):
                    res = torch.ops.mylib.foo1(a, b)

                    c_item = c.item()
                    torch._check_is_size(c_item)
                    torch._check(c_item < res.shape[0])
                    return res[:c_item]

            inp = (torch.randn(10), torch.randn(10), torch.tensor(3))

            ep = export(M(), inp, strict=True)
            edge = to_edge(ep)
            self.assertTrue(
                torch.allclose(
                    edge.exported_program().module()(*inp),
                    M()(*inp),
                )
            )

    def test_edge_manager_transform(self):
        edge_manager: EdgeProgramManager = to_edge(
            get_exported_programs(), get_config_methods()
        )

        original_res = edge_manager.exported_program("forward").module()(
            torch.ones(1), torch.ones(1)
        )

        # perform transformation
        transformed_edge = edge_manager.transform(
            [
                AddToMulPassEdge(),
            ]
        )

        # still have all our methods
        self.assertEqual(len(transformed_edge.methods), 2)
        self.assertEqual(len(transformed_edge.config_methods), 2)

        # transformation was applied
        self.assertEqual(
            transformed_edge.exported_program("forward").module()(
                torch.ones(1), torch.ones(1)
            ),
            torch.ones(1),  # x * y * x
        )

        # original unchanged
        self.assertEqual(
            edge_manager.exported_program("forward").module()(
                torch.ones(1), torch.ones(1)
            ),
            original_res,  # x * y + x
        )

    def test_issue_3659(self):
        class Mul(torch.nn.Module):
            def __init__(self):
                super(Mul, self).__init__()

            def forward(self, x: torch.Tensor, y: torch.Tensor):
                return torch.matmul(x, y)

            def get_eager_model(self) -> torch.nn.Module:
                return self

            def get_example_inputs(self):
                return (torch.randn(1, 3, 10), torch.randn(1, 10, 3))

            def get_dynamic_shapes(self):
                dim1_x = Dim("Dot_dim1_x", min=2, max=100)
                dim2_x = Dim("Dot_dim2_x", min=2, max=100)
                return {"x": {1: dim1_x, 2: dim2_x}, "y": {1: dim2_x, 2: dim1_x}}

        model = Mul()
        ep = torch.export.export(
            model,
            model.get_example_inputs(),
            dynamic_shapes=model.get_dynamic_shapes(),
            strict=True,
        )

        to_edge(
            ep,
            compile_config=EdgeCompileConfig(
                _check_ir_validity=True,
            ),
        )

    def test_transform_dict_api(self):
        edge_manager = to_edge(get_exported_programs(), get_config_methods())

        transformed_edge = edge_manager.transform(
            {
                "forward": [
                    AddToMulPassEdge(),
                ]
            }
        )

        self.assertEqual(
            transformed_edge.exported_program("forward").module()(
                torch.ones(1), torch.ones(1)
            ),
            torch.ones(1),  # x * y * x
        )

        self.assertEqual(
            transformed_edge.exported_program("foo").module()(
                torch.ones(1),
            ),
            torch.ones(1) + 1,  # x + 1
        )

    def test_transform_pass_manager_api(self):
        edge_manager = to_edge(get_exported_programs(), get_config_methods())

        pm = PassManager()
        pm.add_pass(AddToMulPassEdge())

        transformed_edge = edge_manager.transform(pm)

        x = torch.ones(1) * 2
        y = torch.ones(1) * 3

        # x * y + x -> x * y * x
        self.assertEqual(
            transformed_edge.exported_program("forward").module()(x, y), x * y * x
        )

        # x + 1 -> x * 1
        self.assertEqual(
            transformed_edge.exported_program("foo").module()(
                x,
            ),
            x * 1,
        )

    def test_edge_to_backend_replaces_subgraph(self):
        edge_manager: EdgeProgramManager = to_edge(
            get_exported_programs(), get_config_methods()
        )
        delegate_manager: EdgeProgramManager = edge_manager.to_backend(
            AddMulPartitionerDemo()
        )

        forward_program = delegate_manager.exported_program("forward")
        self.assertEqual(
            forward_program.module()(torch.ones(1), torch.ones(1)),
            torch.ones(1) + 1,  # x * y + x
        )

        add_nodes = [
            node
            for node in forward_program.graph_module.graph.nodes
            if node.op == "call_function"
            and node.target == exir_ops.edge.aten.add.Tensor
        ]
        self.assertEqual(len(add_nodes), 0)

        foo_program = delegate_manager.exported_program("foo")
        add_nodes = [
            node
            for node in foo_program.graph_module.graph.nodes
            if node.op == "call_function"
            and node.target == exir_ops.edge.aten.add.Tensor
        ]
        self.assertEqual(len(add_nodes), 0)

        lowered_submods = get_lowered_submodules(foo_program.graph_module)
        self.assertEqual(len(lowered_submods), 1)

        # original unchanged
        lowered_submods = get_lowered_submodules(
            edge_manager.exported_program("forward").graph_module
        )
        self.assertEqual(len(lowered_submods), 0)

        # two delegate blobs for forward and foo
        self.assertEqual(
            len(
                delegate_manager.to_executorch(ExecutorchBackendConfig())
                ._emitter_output.program.execution_plan[0]
                .delegates
            ),
            1,
        )
        self.assertEqual(
            len(
                delegate_manager.to_executorch(ExecutorchBackendConfig())
                ._emitter_output.program.execution_plan[1]
                .delegates
            ),
            1,
        )

    def test_edge_to_backend_selective(self):
        edge_manager: EdgeProgramManager = to_edge(
            get_exported_programs(), get_config_methods()
        )
        delegate_manager: EdgeProgramManager = edge_manager.to_backend(
            {"forward": AddMulPartitionerDemo()}
        )

        forward_program = delegate_manager.exported_program("forward")
        self.assertEqual(
            forward_program.module()(torch.ones(1), torch.ones(1)),
            torch.ones(1) + 1,  # x * y + x
        )

        add_nodes = [
            node
            for node in forward_program.graph_module.graph.nodes
            if node.op == "call_function"
            and node.target == exir_ops.edge.aten.add.Tensor
        ]
        self.assertEqual(len(add_nodes), 0)

        # foo unchanged
        lowered_submods = get_lowered_submodules(
            delegate_manager.exported_program("foo").graph_module
        )
        self.assertEqual(len(lowered_submods), 0)

        # original unchanged
        lowered_submods = get_lowered_submodules(
            edge_manager.exported_program("forward").graph_module
        )
        self.assertEqual(len(lowered_submods), 0)

        # one delegate blob for forward
        self.assertEqual(
            len(
                delegate_manager.to_executorch(
                    ExecutorchBackendConfig(
                        extract_delegate_segments=False,
                    )
                )
                ._emitter_output.program.execution_plan[0]  # foo
                .delegates
            ),
            0,
        )
        self.assertEqual(
            len(
                delegate_manager.to_executorch(
                    ExecutorchBackendConfig(
                        extract_delegate_segments=False,
                    )
                )
                ._emitter_output.program.execution_plan[1]  # forward
                .delegates
            ),
            1,
        )

    def test_edge_manager_dialect(self):
        edge_manager: EdgeProgramManager = to_edge(
            get_exported_programs(), get_config_methods()
        )
        self.assertTrue(edge_manager.exported_program().dialect == "EDGE")

    def _test_edge_dialect_verifier(
        self, callable, validate_ir=True, exception_list=None
    ):
        from executorch.exir import EdgeCompileConfig

        edge_compile_config = EdgeCompileConfig(
            _check_ir_validity=validate_ir,
            _core_aten_ops_exception_list=exception_list,
        )
        # pre-autograd export. eventually this will become torch.export
        one = torch.ones(1, dtype=torch.float)
        two = torch.ones(1, dtype=torch.int32)
        inputs = (
            one,
            two,
        )
        if not isinstance(callable, torch.nn.Module):
            callable = WrapperModule(callable)

        exported_foo = export(callable, inputs, strict=True)
        _ = to_edge(exported_foo, compile_config=edge_compile_config)

    def test_edge_dialect_custom_op(self):
        # We shouldn't error out if there's a custom op in the graph.
        def _use_foo_add(a: torch.Tensor, b: torch.Tensor):
            return torch.ops.exir_program_test_op.foo(a, b)

        from torch._export.verifier import SpecViolationError

        try:
            # This should not raise error
            self._test_edge_dialect_verifier(_use_foo_add)
            self._test_edge_dialect_verifier(_use_foo_add, False)
        except SpecViolationError:
            self.fail("Should not error out on custom op")

    def get_num_nondecomposed_ops(self, ep, partitioner):
        # count the number of aten ops that the partitioner can delegate
        # we do this by running run_decompositions() with the preserved ops given
        # to us by the partitioner. Then we count the number of preserved aten ops
        # which pass the filter_ops fn given by the partitioner
        reference_ep = copy.deepcopy(ep)
        aten_ops_not_decomposed, filter_ops = partitioner.ops_to_not_decompose(ep)
        table = _default_decomposition_table()
        for op in aten_ops_not_decomposed:
            table.pop(op, None)
        reference_decomp_ep = reference_ep.run_decompositions(decomp_table=table)
        num_non_decomposed_aten_ops = 0
        for node in reference_decomp_ep.graph.nodes:
            if (
                node.op == "call_function"
                and node.target in aten_ops_not_decomposed
                and (filter_ops(node) if filter_ops else True)
            ):
                num_non_decomposed_aten_ops += 1
        return num_non_decomposed_aten_ops

    def _test_model_with_non_decomp_partitioner(self, model: torch.nn.Module):
        # This is the pre-dispatch export that we will be switching to primarily
        # in the near future. The input to to_edge_transform_and_lower needs to
        # be a graph generated by this pre dispatch export.
        # pyre-fixme[29]: `Union[torch._tensor.Tensor,
        #  torch.nn.modules.module.Module]` is not a function.
        ep = _export(model, model._get_random_inputs(), pre_dispatch=True)
        non_decomp_partitioner = NonDecompTestPartitioner()

        num_non_decomposed_aten_ops = self.get_num_nondecomposed_ops(
            ep, non_decomp_partitioner
        )

        # run to_edge_trasnform_and_lower
        edge = to_edge_transform_and_lower(
            ep,
            compile_config=EdgeCompileConfig(),
            partitioner=[NonDecompTestPartitioner()],
        )
        # Check that non_decomposed_edge_ops are all consumed by the delegate
        non_decomposed_edge_ops = (
            non_decomp_partitioner.supported_non_decomposed_edge_ops
        )
        for node in edge.exported_program().graph.nodes:
            if node.op == "call_function":
                self.assertTrue(node.target not in non_decomposed_edge_ops)

        # check that the number of call_delegate_nodes is equal to the number of
        # non_decomposed_aten_ops we found above
        num_call_delegates = 0
        for node in edge.exported_program().graph_module.graph.nodes:
            # There should only be a single call_function node in the graph
            # and that should be a call_delegate node.
            if (
                node.op == "call_function"
                and node.target == torch.ops.higher_order.executorch_call_delegate
            ):
                num_call_delegates += 1

        self.assertEqual(num_call_delegates, num_non_decomposed_aten_ops)

    def test_to_edge_transform_and_lower(self):
        self._test_model_with_non_decomp_partitioner(TestLinear())

        self._test_model_with_non_decomp_partitioner(TestSDPA())

        self._test_model_with_non_decomp_partitioner(TestLinearSDPACombined())

        self._test_model_with_non_decomp_partitioner(TestUpsample())

        self._test_model_with_non_decomp_partitioner(TestLSTM())

    def test_to_edge_transform_and_lower_complex_rotary_embedding(self):
        class Rope(torch.nn.Module):
            def __init__(self, precision):
                super().__init__()
                self.precision = precision
                angles = torch.outer(torch.arange(16.0), torch.rand(4)).to(precision)
                self.register_buffer(
                    "freqs", torch.polar(torch.ones_like(angles), angles)
                )

            def forward(self, x, shift, gain):
                # Export asserts the dtype of a tensor that .to() reads.
                freqs = self.freqs.to(x.device)[: x.shape[1]]
                pairs = torch.view_as_complex(
                    x.to(self.precision).unflatten(-1, (-1, 2))
                )
                # Factors with no dims keep the precision of their product.
                # Each product casts its inputs, so only a last product shows
                # a wrong dtype: the outputs end with a complex factor, and a
                # real one on either side.
                turn = torch.polar(gain, gain)
                spin = turn * shift
                rotated = (
                    pairs * 0.5 * freqs * shift.to(freqs.dtype) * gain * spin * turn
                )
                # Views of the pair keep the dims of the complex tensor.
                rotated = rotated.transpose(0, 1).reshape(x.shape[1], -1)
                return (
                    torch.view_as_real(rotated).flatten(-2),
                    torch.view_as_real(spin * gain),
                    torch.view_as_real(gain * spin),
                )

        shift, gain = torch.randn(4), torch.tensor(0.5).double()
        length = Dim("length", min=2, max=16)
        for precision in (torch.float32, torch.float64):
            with self.subTest(precision=precision):
                model = Rope(precision)
                exported = export(
                    model,
                    (torch.randn(2, 8, 8), shift, gain),
                    dynamic_shapes=({1: length}, None, None),
                )
                edge = to_edge_transform_and_lower(exported)
                program = _load_for_executorch_from_buffer(edge.to_executorch().buffer)
                for x in (torch.randn(2, 8, 8), torch.randn(2, 5, 8)):
                    torch.testing.assert_close(
                        tuple(program.forward((x, shift, gain))),
                        model(x, shift, gain),
                    )

    def test_to_edge_transform_and_lower_keeps_complex_tensors_of_its_input(self):
        class Rope(torch.nn.Module):
            def __init__(self):
                super().__init__()
                angles = torch.outer(torch.arange(8.0), torch.rand(4))
                freqs = torch.polar(torch.ones_like(angles), angles)
                # The pass writes both to the constants and to the state of
                # the program it lowers.
                self.register_buffer("freqs", freqs, persistent=False)
                self.phase = torch.polar(torch.ones(4), torch.rand(4))
                self.register_buffer("turn", torch.polar(torch.ones(4), torch.rand(4)))

            def forward(self, x):
                pairs = torch.view_as_complex(x.unflatten(-1, (-1, 2)))
                rotated = pairs * self.freqs * self.phase * self.turn
                return torch.view_as_real(rotated).flatten(-2)

        model = Rope()
        x = torch.randn(2, 8, 8)
        exported = export(model, (x,))

        def tensors():
            return [*exported.constants.values(), *exported.state_dict.values()]

        self.assertEqual(len(tensors()), 3)
        to_edge_transform_and_lower(exported)
        self.assertTrue(all(t.is_complex() for t in tensors()))
        torch.testing.assert_close(exported.module()(x), model(x))

    def test_to_edge_transform_and_lower_keeps_complex_kernels(self):
        class Spectrum(torch.nn.Module):
            def forward(self, x):
                return torch.view_as_real(torch.fft.rfft(x))

        # A program with complex ops that the pass cannot rewrite but the
        # portable kernels support still lowers.
        x = torch.randn(2, 16)
        edge = to_edge_transform_and_lower(export(Spectrum(), (x,)))
        program = _load_for_executorch_from_buffer(edge.to_executorch().buffer)
        torch.testing.assert_close(program.forward((x,))[0], Spectrum()(x))

    def test_to_edge_transform_and_lower_with_exception(self):
        class TestLinear(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(32, 16, bias=True)
                self.linear_no_bias = torch.nn.Linear(32, 16, bias=False)

            def forward(self, x):
                return (self.linear(x), self.linear_no_bias(x))

            @classmethod
            def _get_random_inputs(cls):
                x = torch.rand(8, 32)
                return (x,)

        model = TestLinear()
        ep = _export(model, model._get_random_inputs(), pre_dispatch=True)
        edge = to_edge_transform_and_lower(
            ep,
            compile_config=EdgeCompileConfig(),
            partitioner=[NonDecompTestPartitioner()],
        )

        # There should be 1 call_delegate node and 1 node for aten.mm.default for the
        # linear that doesn't have a bias which was decomposed as the partitioner
        # said this node wasn't supported.
        self.assertEqual(
            self._count_nodes(
                edge.exported_program().graph_module,
                [torch.ops.higher_order.executorch_call_delegate],
            ),
            1,
        )
        self.assertEqual(
            self._count_nodes(
                edge.exported_program().graph_module,
                [exir_ops.edge.aten.mm.default],
            ),
            1,
        )

    def test_edge_dialect_non_core_aten_ops(self):
        class LinalgRank(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.linalg.matrix_rank(x)

        from torch._export.verifier import SpecViolationError

        input = torch.ones((9, 9, 9), dtype=torch.float)
        ep = torch.export.export(LinalgRank(), (input,), strict=True)

        # aten::linalg_norm is not a core op, so it should error out
        with self.assertRaises(SpecViolationError):
            _ = to_edge(ep, compile_config=EdgeCompileConfig(_check_ir_validity=True))

        # with exception list, it should not error out
        try:
            # This should not raise error
            _ = to_edge(
                ep,
                compile_config=EdgeCompileConfig(
                    _check_ir_validity=True,
                    _core_aten_ops_exception_list=[torch.ops.aten._linalg_svd.default],
                ),
            )
        except SpecViolationError:
            self.fail("Should not error out on linalg_vector_norm op")

    def test_edge_dialect_masked_select(self):
        class MaskedSelectModel(torch.nn.Module):
            def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
                return torch.masked_select(x, mask)

        inputs = (
            torch.tensor([1.0, -1.0, 2.0, -3.0]),
            torch.tensor([True, False, True, False]),
        )
        ep = export(MaskedSelectModel(), inputs, strict=True)
        edge = to_edge(ep, compile_config=EdgeCompileConfig(_check_ir_validity=True))
        self.assertEqual(
            self._count_nodes(
                edge.exported_program().graph_module,
                [exir_ops.edge.aten.masked_select.default],
            ),
            1,
        )
        program = _load_for_executorch_from_buffer(edge.to_executorch().buffer)
        torch.testing.assert_close(
            program.forward(inputs)[0], MaskedSelectModel()(*inputs)
        )

        for mask in (
            torch.tensor([True, True, True, True]),
            torch.tensor([False, False, False, False]),
        ):
            test_inputs = (inputs[0], mask)
            torch.testing.assert_close(
                program.forward(test_inputs)[0], MaskedSelectModel()(*test_inputs)
            )

    def test_edge_dialect_masked_select_broadcast(self):
        class MaskedSelectModel(torch.nn.Module):
            def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
                return torch.masked_select(x, mask)

        cases = (
            (
                torch.tensor([1.0, 2.0, 3.0]),
                torch.tensor([[True, False, True], [False, True, False]]),
                torch.ones((2, 3), dtype=torch.bool),
            ),
            (
                torch.tensor([[1.0], [2.0]]),
                torch.tensor([[True, False, True]]),
                torch.ones((1, 3), dtype=torch.bool),
            ),
        )
        for x, mask_export, mask_all_true in cases:
            ep = export(MaskedSelectModel(), (x, mask_export), strict=True)
            edge = to_edge(
                ep, compile_config=EdgeCompileConfig(_check_ir_validity=True)
            )
            program = _load_for_executorch_from_buffer(edge.to_executorch().buffer)
            torch.testing.assert_close(
                program.forward((x, mask_all_true))[0],
                MaskedSelectModel()(x, mask_all_true),
            )

    def test_edge_dialect_masked_select_small_inputs(self):
        class MaskedSelectModel(torch.nn.Module):
            def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
                return torch.masked_select(x, mask)

        cases = (
            (
                torch.tensor([1.0]),
                torch.tensor([True]),
                torch.tensor([True]),
            ),
            (
                torch.tensor([1.0, 2.0]),
                torch.tensor([True, False]),
                torch.tensor([True, True]),
            ),
        )
        for x, mask_export, mask_all_true in cases:
            ep = export(MaskedSelectModel(), (x, mask_export), strict=True)
            edge = to_edge(
                ep, compile_config=EdgeCompileConfig(_check_ir_validity=True)
            )
            program = _load_for_executorch_from_buffer(edge.to_executorch().buffer)
            for test_mask in (mask_export, mask_all_true):
                torch.testing.assert_close(
                    program.forward((x, test_mask))[0], MaskedSelectModel()(x, test_mask)
                )

    @staticmethod
    def _count_nodes(graph_module, targets):
        """Count nodes in graph_module whose target matches any in targets."""
        count = 0
        for node in graph_module.graph.nodes:
            if node.op == "call_function" and node.target in targets:
                count += 1
        return count

    def _test_to_edge_with_preserved_ops(
        self, program, preserved_ops, expected_preserved_ops
    ):
        edge = to_edge(
            program, compile_config=EdgeCompileConfig(preserve_ops=preserved_ops)
        )

        aten_ops_non_decomposed = self._count_nodes(
            program.graph_module,
            preserved_ops,
        )

        edge_ops_non_decomposed = self._count_nodes(
            edge.exported_program().graph_module,
            expected_preserved_ops,
        )

        self.assertEqual(aten_ops_non_decomposed, edge_ops_non_decomposed)

    def test_to_edge_with_single_preserved_op(self):
        model = TestLinear()
        program = torch.export.export(model, model._get_random_inputs(), strict=True)

        ops_not_to_decompose = [
            torch.ops.aten.linear.default,
        ]
        expected_non_decomposed_edge_ops = [
            exir_ops.edge.aten.linear.default,
        ]

        self._test_to_edge_with_preserved_ops(
            program, ops_not_to_decompose, expected_non_decomposed_edge_ops
        )

    def test_to_edge_leaves_the_preserve_ops_list_unchanged(self):
        model = TestLinear()
        program = torch.export.export(model, model._get_random_inputs(), strict=True)
        preserve_ops = [torch.ops.aten.linear.default]

        for _ in range(2):
            to_edge(
                program, compile_config=EdgeCompileConfig(preserve_ops=preserve_ops)
            )

        self.assertEqual(preserve_ops, [torch.ops.aten.linear.default])

    def test_edge_program_manager_leaves_the_exception_list_unchanged(self):
        model = TestLinear()
        program = torch.export.export(model, model._get_random_inputs(), strict=True)
        edge_program = to_edge(program).exported_program()
        exception_list = [torch.ops.aten._linalg_svd.default]

        EdgeProgramManager(
            edge_program,
            compile_config=EdgeCompileConfig(
                _core_aten_ops_exception_list=[
                    torch.ops.aten.linalg_vector_norm.default
                ]
            ),
            core_aten_ops_exception_list=exception_list,
        )

        self.assertEqual(exception_list, [torch.ops.aten._linalg_svd.default])

    def test_to_edge_with_partial_ops_preserved(self):
        model = TestLinearSDPACombined()
        program = torch.export.export(model, model._get_random_inputs(), strict=True)

        ops_not_to_decompose = [
            torch.ops.aten.linear.default,
        ]
        expected_non_decomposed_edge_ops = [
            exir_ops.edge.aten.linear.default,
        ]

        self._test_to_edge_with_preserved_ops(
            program, ops_not_to_decompose, expected_non_decomposed_edge_ops
        )

    def test_to_edge_with_multiple_ops_preserved(self):
        model = TestLinearSDPACombined()
        program = torch.export.export(model, model._get_random_inputs(), strict=True)

        ops_not_to_decompose = [
            torch.ops.aten.linear.default,
            torch.ops.aten.scaled_dot_product_attention.default,
        ]
        expected_non_decomposed_edge_ops = [
            exir_ops.edge.aten.linear.default,
            exir_ops.edge.aten.scaled_dot_product_attention.default,
        ]

        self._test_to_edge_with_preserved_ops(
            program, ops_not_to_decompose, expected_non_decomposed_edge_ops
        )

    def test_to_edge_with_preserved_ops_not_in_model(self):
        model = TestSDPA()
        program = torch.export.export(model, model._get_random_inputs(), strict=True)

        ops_not_to_decompose = [
            torch.ops.aten.linear.default,
        ]
        expected_non_decomposed_edge_ops = [
            exir_ops.edge.aten.linear.default,
        ]

        self._test_to_edge_with_preserved_ops(
            program, ops_not_to_decompose, expected_non_decomposed_edge_ops
        )

    def test_to_edge_transform_and_lower_with_preserve_ops_no_partitioner(self):
        """Test that preserve_ops works with to_edge_transform_and_lower when
        no partitioner is provided. This ensures ops like aten.linear.default
        are not decomposed to addmm even without a partitioner."""
        model = TestLinear()
        program = torch.export.export(model, model._get_random_inputs(), strict=True)

        preserved_ops = [torch.ops.aten.linear.default]
        expected_edge_ops = [exir_ops.edge.aten.linear.default]

        # Verify ops exist in the original program before the API call
        ops_before = self._count_nodes(program.graph_module, preserved_ops)
        self.assertEqual(ops_before, 1)

        edge = to_edge_transform_and_lower(
            program,
            compile_config=EdgeCompileConfig(
                preserve_ops=preserved_ops,
            ),
        )

        # Verify preserved ops survive after the API call (as edge dialect ops)
        ops_after = self._count_nodes(
            edge.exported_program().graph_module, expected_edge_ops
        )
        self.assertEqual(ops_before, ops_after)

        # Verify linear was NOT decomposed to addmm
        addmm_count = self._count_nodes(
            edge.exported_program().graph_module,
            [exir_ops.edge.aten.addmm.default],
        )
        self.assertEqual(addmm_count, 0)

    def test_to_edge_promotes_mixed_dtype_tensor_lists(self):
        class Cat(torch.nn.Module):
            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                return torch.cat([x, y, x])

        class Stack(torch.nn.Module):
            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                return torch.stack([x, y, x])

        class CatWithEmpty(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                empty = torch.empty(0, 3, dtype=torch.float64)
                return torch.cat([empty, x])

        bf16 = torch.randn(2, 3, dtype=torch.bfloat16)
        f32 = torch.randn(2, 3)
        i32 = torch.randint(-9, 9, (2, 3), dtype=torch.int32)
        cat = exir_ops.edge.aten.cat.default
        stack = exir_ops.edge.aten.stack.default
        cast = exir_ops.edge.dim_order_ops._to_dim_order_copy.default
        # Without preserving it, stack would decompose into cat.
        config = EdgeCompileConfig(preserve_ops=[torch.ops.aten.stack.default])
        for module, op, inputs, dtype in (
            # The repeated bfloat16 input is cast once.
            (Cat(), cat, (bf16, f32), torch.float32),
            (Stack(), stack, (bf16, f32), torch.float32),
            # Only an input after the first one has another dtype.
            (Cat(), cat, (f32, i32), torch.float32),
            # An earlier pass drops the empty float64 input, which still decides
            # the output dtype.
            (CatWithEmpty(), cat, (bf16,), torch.float64),
        ):
            with self.subTest(
                module=type(module).__name__, dtypes=[t.dtype for t in inputs]
            ):
                edge = to_edge(
                    export(module, inputs, strict=True), compile_config=config
                )
                graph_module = edge.exported_program().graph_module
                node = next(n for n in graph_module.graph.nodes if n.target == op)
                self.assertEqual({t.meta["val"].dtype for t in node.args[0]}, {dtype})
                self.assertEqual(self._count_nodes(graph_module, [cast]), 1)
                torch.testing.assert_close(
                    edge.exported_program().module()(*inputs), module(*inputs)
                )

    def test_to_edge_mixed_dtype_native_layer_norm(self):
        class LayerNorm(torch.nn.Module):
            def forward(self, x, weight, bias):
                out, mean, rstd = torch.native_layer_norm(x, [2], weight, bias, 1e-5)
                return out, mean, rstd, mean * rstd, torch.cat([mean, rstd])

        model = LayerNorm()
        weight = torch.tensor([1.0003, 0.9997])
        bias = torch.tensor([1.0002, -1.0002])
        for dtype, w, b in (
            (torch.bfloat16, weight, bias),
            (torch.float16, weight, None),
            (torch.bfloat16, None, bias),
            (torch.bfloat16, None, None),
        ):
            with self.subTest(dtype=dtype, weight=w, bias=b):
                x = torch.tensor([[-0.25, 1.5], [2.5, -3.0]], dtype=dtype)
                inputs = (x, w, b)
                edge = to_edge(export(model, inputs))
                program = _load_for_executorch_from_buffer(edge.to_executorch().buffer)
                torch.testing.assert_close(
                    tuple(program.forward(inputs)), model(*inputs)
                )

    def test_to_edge_transform_and_lower_layer_norm(self):
        cast = exir_ops.edge.dim_order_ops._to_dim_order_copy.default
        for dtype in (torch.bfloat16, torch.float16):
            for affine_dtype in (torch.float32, dtype):
                with self.subTest(dtype=dtype, affine_dtype=affine_dtype):
                    model = torch.nn.LayerNorm(3, dtype=affine_dtype)
                    with torch.no_grad():
                        model.weight.copy_(torch.tensor([0.75, -1.25, 1.125]))
                        model.bias.copy_(torch.tensor([0.125, 1.5, -0.125]))
                    x = torch.tensor([[0.5, -0.5, 1.25]], dtype=dtype)
                    edge = to_edge_transform_and_lower(
                        export(model, (x,)), partitioner=[AddMulPartitionerDemo()]
                    )
                    graph = edge.exported_program().graph
                    (norm,) = graph.find_nodes(
                        op="call_function",
                        target=exir_ops.edge.aten.native_layer_norm.default,
                    )
                    self.assertEqual(norm.args[0].meta["val"].dtype, affine_dtype)
                    self.assertEqual(
                        [
                            n.kwargs["dtype"]
                            for n in graph.find_nodes(op="call_function", target=cast)
                        ],
                        [torch.float32, dtype] if affine_dtype != dtype else [],
                    )
                    program = _load_for_executorch_from_buffer(
                        edge.to_executorch().buffer
                    )
                    torch.testing.assert_close(program.forward((x,))[0], model(x))

    def test_partitioner_preserves_native_layer_norm(self):
        native = torch.ops.aten.native_layer_norm.default
        # The table's keys also determine whether partitioners retrace an already-core graph.
        self.assertNotIn(native, _default_decomposition_table())
        model = torch.nn.LayerNorm(3)
        x = torch.tensor([[0.5, -0.5, 1.25]], dtype=torch.bfloat16)
        ep = export(model, (x,)).run_decompositions()
        partitioner = AllNodesPartitionerDemo()
        with patch.object(
            partitioner, "ops_to_not_decompose", return_value=([native], None)
        ):
            edge = to_edge_transform_and_lower(ep, partitioner=[partitioner])
        ((_, delegate, _),) = get_lowered_submodules(
            edge.exported_program().graph_module
        )
        (norm,) = delegate.original_module.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.native_layer_norm.default
        )
        self.assertEqual(norm.args[0].meta["val"].dtype, torch.float32)
        program = _load_for_executorch_from_buffer(delegate.processed_bytes)
        torch.testing.assert_close(program.forward((x,))[0], model(x))

    def test_save_fails(self):
        model = TestLinear()
        program = torch.export.export(model, model._get_random_inputs(), strict=True)
        edge = to_edge(program)
        et = edge.to_executorch()
        with self.assertRaises(ValueError):
            _ = et.save("/tmp/test_save.pt")

    def test_save_raises_when_the_write_fails(self):
        model = TestLinear()
        et = to_edge(
            torch.export.export(model, model._get_random_inputs(), strict=True)
        ).to_executorch()
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(Cord, "write_to_file", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    et.save(os.path.join(directory, "model.pte"))

    def test_save_pte_program_still_writes_a_legacy_program(self):
        model = TestLinear()
        # The deprecated ExecutorchProgram, which has no save.
        legacy = capture(model, model._get_random_inputs()).to_edge().to_executorch()
        with tempfile.TemporaryDirectory() as directory:
            path = save_pte_program(legacy, "model", directory)
            with open(path, "rb") as f:
                self.assertEqual(legacy.buffer, f.read())
            with patch.object(
                ExecutorchProgram, "write_to_file", side_effect=OSError("disk full")
            ), self.assertRaises(OSError):
                save_pte_program(legacy, "model", directory)

    def test_save_pte_program_writes_the_data_files_and_raises_on_failure(self):
        model = TestLinear()
        et = to_edge(
            torch.export.export(model, model._get_random_inputs(), strict=True)
        ).to_executorch(ExecutorchBackendConfig(external_constants=True))
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.pte")
            # An old file at the path must be replaced, not appended to.
            with open(path, "wb") as f:
                f.write(b"old")
            self.assertEqual(path, save_pte_program(et, path, directory))
            self.assertEqual(
                set(et.tensor_data_filenames),
                set(os.listdir(directory)) - {"model.pte"},
            )
            written = {}
            for name in os.listdir(directory):
                with open(os.path.join(directory, name), "rb") as f:
                    written[name] = f.read()
            self.assertEqual(
                {
                    "model.pte": et.buffer,
                    **{
                        f"{name}.ptd": bytes(cord)
                        for name, cord in et._tensor_data.items()
                    },
                },
                written,
            )
            failures = {
                "pte": (ExecutorchProgramManager, "save"),
                "ptd": (ExecutorchProgramManager, "write_tensor_data_to_file"),
            }
            for name, (owner, method) in failures.items():
                with self.subTest(write=name), patch.object(
                    owner, method, side_effect=OSError("disk full")
                ):
                    with self.assertRaises(OSError):
                        save_pte_program(et, path, directory)

    def test_save_raises_before_it_writes_if_data_changed(self):
        model = TestLinear()
        et = to_edge(
            torch.export.export(model, model._get_random_inputs(), strict=True)
        ).to_executorch()
        with tempfile.TemporaryDirectory() as directory:
            names = ("in_pte", "in_ptd", "in_ptd_first")
            paths = [os.path.join(directory, n) for n in names]
            # Old times, so a later write changes them, and one per file, so a check that
            # mixes up the files fails. Even seconds after 1980 hold on FAT too.
            times = [1_000_000_000, 1_000_000_002, 1_000_000_004]

            def write_unchanged(i: int) -> None:
                with open(paths[i], "wb") as f:
                    f.write(b"FileBacked")
                os.utime(paths[i], (times[i], times[i]))

            for i in range(len(paths)):
                write_unchanged(i)
            et._tensor_data["first"] = Cord(b"First")
            # Two buffers, so a check of only the first one in a Cord fails.
            et._tensor_data["weights"] = Cord(FileBackedData(paths[2]))
            et._tensor_data["weights"].append(FileBackedData(paths[1]))
            pte = os.path.join(directory, "model.pte")
            save_pte_program(et, pte, directory)
            with open(os.path.join(directory, "weights.ptd"), "rb") as f:
                self.assertEqual(b"FileBacked" * 2, f.read())
            outputs = [pte] + [
                os.path.join(directory, n) for n in ("first.ptd", "weights.ptd")
            ]

            def write_old_outputs() -> None:
                for output in outputs:
                    with open(output, "wb") as f:
                        f.write(b"old")

            def check_old_outputs() -> None:
                for output in outputs:
                    with open(output, "rb") as f:
                        self.assertEqual(b"old", f.read(), output)

            os.truncate(paths[1], 4)
            write_old_outputs()
            with self.assertRaisesRegex(RuntimeError, "has 4 bytes"):
                et.write_tensor_data_to_file(directory)
            # Cut short, so it fails to load, unlike the old .ptd next to a new .pte.
            with open(outputs[2], "rb") as f:
                self.assertEqual(b"FileBacked", f.read())
            write_unchanged(1)
            # Until the last case, file-backed data is only in a .ptd, as with CUDA. The
            # last case fails if save_pte_program writes the .ptd files first.
            for name, i in (("second", 1), ("first", 2), (".pte", 0)):
                if i == 0:
                    et._pte_data.append(FileBackedData(paths[0]))
                os.truncate(paths[i], 4)
                write_old_outputs()
                with self.subTest(changed=name):
                    with self.assertRaisesRegex(RuntimeError, "has 4 bytes"):
                        save_pte_program(et, pte, directory)
                    check_old_outputs()
                write_unchanged(i)
            os.rename(paths[1], paths[1] + "~")
            with self.assertRaises(FileNotFoundError):
                save_pte_program(et, pte, directory)
            check_old_outputs()
            # A new inode number alone, as FAT and FUSE mounts can give after a remount.
            write_unchanged(1)
            save_pte_program(et, pte, directory)
            with open(pte, "rb") as f:
                self.assertTrue(f.read().endswith(b"FileBacked"))
            write_old_outputs()
            # An older copy of the same size put back.
            with open(paths[1], "r+b") as f:
                f.write(b"Rewritten!")
            os.utime(paths[1], (times[0], times[0]))
            with self.assertRaisesRegex(RuntimeError, "in_ptd changed"):
                save_pte_program(et, pte, directory)
            check_old_outputs()

    def test_tensor_data_filenames_preserve_existing_suffix(self):
        model = TestLinear()
        et = to_edge(
            torch.export.export(model, model._get_random_inputs(), strict=True)
        ).to_executorch(
            ExecutorchBackendConfig(external_constants=lambda _: "weights.ptd")
        )
        self.assertEqual(("weights.ptd",), et.tensor_data_filenames)
        with tempfile.TemporaryDirectory() as directory:
            et.write_tensor_data_to_file(directory)
            self.assertEqual(["weights.ptd"], os.listdir(directory))

    def test__transform_override_verifiers(self):
        """Test that _transform can override verifiers in the exported program."""

        class MyVerifier(Verifier):
            dialect: str = "MY_DIALECT"

            def __init__(self):
                super().__init__()

        model = TestLinear()
        program = torch.export.export(model, model._get_random_inputs(), strict=True)
        self.assertFalse(issubclass(program.verifiers[0], MyVerifier))

        # Apply transformation with custom verifier
        transformed = _transform(
            program, AddToMulPassEdge(), override_verifiers=[MyVerifier]
        )
        self.assertTrue(issubclass(transformed.verifiers[0], MyVerifier))
        self.assertFalse(issubclass(program.verifiers[0], MyVerifier))

    def test_to_edge_decomposes_bernoulli_p(self):
        class BernoulliP(torch.nn.Module):
            def __init__(self, p: float):
                super().__init__()
                self.p = p

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x * torch.bernoulli(x, p=self.p)

        dtypes = (
            torch.float32,
            torch.float16,
            torch.bfloat16,
            torch.float64,
            torch.int64,
            torch.bool,
        )
        for p in (0.0, 0.5, 1.0):
            for dtype in dtypes:
                with self.subTest(p=p, dtype=dtype):
                    x = (
                        torch.ones(2, 4, dtype=dtype)
                        if dtype in (torch.int64, torch.bool)
                        else torch.rand(2, 4).to(dtype) + 0.5
                    )
                    ep = export(BernoulliP(p), (x,), strict=True)
                    edge = to_edge(ep)
                    self.assertEqual(
                        self._count_nodes(
                            edge.exported_program().graph_module,
                            [
                                torch.ops.aten.bernoulli.p,
                                exir_ops.edge.aten.bernoulli.p,
                            ],
                        ),
                        0,
                    )
                    self.assertEqual(
                        self._count_nodes(
                            edge.exported_program().graph_module,
                            [exir_ops.edge.aten.rand.default],
                        ),
                        0 if p == 1.0 else 1,
                    )
                    et = edge.to_executorch()
                    executorch_module = _load_for_executorch_from_buffer(et.buffer)
                    (output,) = executorch_module.run_method("forward", (x,))
                    if p == 0.0:
                        torch.testing.assert_close(output, torch.zeros_like(x))
                    elif p == 1.0:
                        torch.testing.assert_close(output, x)
                    else:
                        self.assertTrue(torch.all((output == 0) | (output == x)))

        # Verify dynamic shapes and to_edge_transform_and_lower.
        x = torch.rand(2, 4)
        for p in (0.0, 1.0):
            with self.subTest(dynamic_p=p):
                ep = export(
                    BernoulliP(p),
                    (x,),
                    dynamic_shapes=({0: Dim("batch", min=1, max=4)},),
                    strict=True,
                )
                edge_lowered = to_edge_transform_and_lower(ep)
                self.assertEqual(
                    self._count_nodes(
                        edge_lowered.exported_program().graph_module,
                        [torch.ops.aten.bernoulli.p, exir_ops.edge.aten.bernoulli.p],
                    ),
                    0,
                )
                self.assertEqual(
                    self._count_nodes(
                        edge_lowered.exported_program().graph_module,
                        [exir_ops.edge.aten.rand.default],
                    ),
                    0 if p == 1.0 else 1,
                )
                et_lowered = edge_lowered.to_executorch()
                lowered_module = _load_for_executorch_from_buffer(et_lowered.buffer)
                for batch in (1, 4):
                    inp = torch.rand(batch, 4) + 0.5
                    (output,) = lowered_module.run_method("forward", (inp,))
                    expected = torch.zeros_like(inp) if p == 0.0 else inp
                    torch.testing.assert_close(output, expected)

        # Preserve op when a generator is supplied.
        decomp = _default_decomposition_table()[torch.ops.aten.bernoulli.p]
        self.assertIs(decomp(x, 0.5, generator=torch.Generator()), NotImplemented)
        self.assertIs(decomp(x, 1.0, generator=torch.Generator()), NotImplemented)

        # Out-of-range or NaN p should raise RuntimeError.
        for bad_p in (-0.1, 1.5, float("nan")):
            with self.subTest(bad_p=bad_p):
                bad_ep = export(BernoulliP(bad_p), (x,), strict=True)
                with self.assertRaises(RuntimeError):
                    to_edge(bad_ep)
