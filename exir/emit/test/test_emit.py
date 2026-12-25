# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

import itertools
import math
import tempfile
import typing
import unittest
import weakref
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import List, Optional, Tuple
from unittest.mock import patch

import executorch.exir as exir
import executorch.exir.schema as schema
import executorch.exir.tests.models as models
import pytest
import torch
from executorch.exir import (
    EdgeCompileConfig,
    ExecutorchBackendConfig,
    ExecutorchProgramManager,
    to_edge,
)
from executorch.exir._serialize._cord import Cord
from executorch.exir._serialize._named_data_store import NamedDataStore
from executorch.exir._serialize._program import deserialize_pte_binary
from executorch.exir.backend.backend_api import to_backend
from executorch.exir.backend.backend_details import BackendDetails, PreprocessResult
from executorch.exir.backend.test.demos.rpc.executor_backend_partitioner import (
    ExecutorBackendPartitioner,
)
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.emit import emit_program  # noqa
from executorch.exir.error import ExportError, InternalError
from executorch.exir.passes import convert_constant_dim_order_pass, MemoryPlanningPass
from executorch.exir.passes.constant_prop_pass import constant_prop_pass
from executorch.exir.passes.init_mutable_pass import InitializedMutableBufferPass
from executorch.exir.passes.sym_shape_eval_pass import ConstraintBasedSymShapeEvalPass
from executorch.exir.print_program import pretty_print, print_program  # noqa
from executorch.exir.schema import (
    Bool,
    DelegateCall,
    Double,
    EValue,
    ExecutionPlan,
    Int,
    IntList,
    JumpFalseCall,
    KernelCall,
    KernelTypes,
    MoveCall,
    Null,
    OptionalTensorList,
    Program,
    String,
    Tensor,
)
from executorch.exir.tests.common import register_additional_test_aten_ops
from executorch.exir.tests.models import Mul
from executorch.extension.flat_tensor.serialize.serialize import FlatTensorSerializer
from executorch.extension.pybindings.portable_lib import (
    _load_for_executorch_from_buffer,
)
from executorch.runtime import Program as RuntimeProgram, Runtime
from torch import nn
from torch._higher_order_ops import cond as torch_cond, map as torch_map
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.export import Dim, export
from torch.export.experimental import _export_forward_backward


class WrapperModule(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


@contextmanager
def patch_forward(obj: torch.nn.Module, new_method):
    """Helper method to make it easier to cleanly torch.export() a method on a
    module that is not `forward`.

    TODO(suo): upstream this to torch.export.wrapper.
    """
    # Save the original method
    original_method = obj.forward

    # Patch the method
    obj.forward = new_method.__get__(obj, obj.__class__)

    try:
        yield
    finally:
        # Restore the original method
        obj.forward = original_method


class TestEmit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        register_additional_test_aten_ops()

    def setUp(self) -> None:
        self.compile_config = EdgeCompileConfig(_check_ir_validity=False)

    def check_tensor_buffer_loc(
        self,
        value_index: int,
        values: List[EValue],
        exp_buffer_idx: int,
        exp_mem_id: Optional[int],
        exp_mem_offset: Optional[int],
    ) -> None:
        value = typing.cast(schema.Tensor, values[value_index].val)
        self.assertIsInstance(value, schema.Tensor)

        self.assertEqual(value.data_buffer_idx, exp_buffer_idx)

        if not value.allocation_info:
            self.assertIsNone(exp_mem_id)
            self.assertIsNone(exp_mem_offset)
        else:
            self.assertEqual(value.allocation_info.memory_id, exp_mem_id)
            assert value.allocation_info
            self.assertEqual(value.allocation_info.memory_offset, exp_mem_offset)

    def count_node(self, graph_module: torch.fx.GraphModule, opname: str) -> int:
        return [
            node.target._overloadpacket._qualified_op_name
            for node in graph_module.graph.nodes
            if node.op == "call_function"
        ].count(opname)

    def run_dce(self, graph_module: torch.fx.GraphModule) -> None:
        for submodule in graph_module.modules():
            self.assertIsInstance(submodule, torch.fx.GraphModule)
            typing.cast(torch.fx.GraphModule, submodule).graph.eliminate_dead_code()

    def check_value_types(self, values: List[EValue]) -> None:
        for value in values:
            self.assertTrue(type(value.val) in KernelTypes.__args__)

    def count_move_instructions(self, program: Program) -> int:
        instructions = program.execution_plan[0].chains[0].instructions
        assert instructions is not None
        res = 0
        for instr in instructions:
            if isinstance(instr.instr_args, MoveCall):
                res += 1
        return res

    def test_basic_api(self) -> None:
        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                return x * y + x

        f = Foo()

        program = (
            to_edge(export(f, (torch.ones(3, 2), torch.zeros(3, 2)), strict=True))
            .to_executorch()
            .executorch_program
        )
        exec_plan = program.execution_plan[0]
        ops = exec_plan.operators
        for op in ops:
            self.assertEqual(op.overload, "out")

        self.assertEqual(ops[0].name, "aten::mul")
        self.assertEqual(ops[1].name, "aten::add")

        self.assertEqual(len(exec_plan.inputs), 2)
        self.assertEqual(len(exec_plan.outputs), 1)

        self.assertEqual(exec_plan.inputs[0], 0)
        self.assertEqual(exec_plan.outputs[0], 3)

    def test_basic_end_to_end(self) -> None:
        f = models.BasicSinMax()
        program = (
            to_edge(export(f, f.get_random_inputs(), strict=True))
            .to_executorch()
            .executorch_program
        )
        exec_plan = program.execution_plan[0]
        ops = exec_plan.operators
        for op in ops:
            self.assertIn(op.overload, {"out", "unary_out"})

        self.assertEqual(ops[0].name, "aten::sin")

        self.assertEqual(len(exec_plan.inputs), 1)
        self.assertEqual(len(exec_plan.outputs), 1)

        self.assertEqual(exec_plan.inputs[0], 0)
        self.assertEqual(exec_plan.outputs[0], 1)

    @pytest.mark.skip(reason="Test not working on OSS")
    def test_nested_return(self) -> None:
        class Foo(torch.nn.Module):
            def forward(
                self, x: torch.Tensor
            ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
                return (
                    torch.tensor(1),
                    torch.tensor(2),
                    [torch.sin(x).max(), torch.cos(x).max()],
                )

        f = Foo()

        x = (torch.randn(100),)
        program = to_edge(export(f, x, strict=True)).to_executorch().executorch_program
        exec_plan = program.execution_plan[0]
        self.assertEqual(len(exec_plan.outputs), 4)
        self.assertEqual(len(exec_plan.inputs), 1)

        self.assertEqual(
            program.execution_plan[0].container_meta_type.encoded_out_str,
            "T3#1#1#2($,$,L2#1#1($,$))",
        )

        self.assertEqual(
            program.execution_plan[0].container_meta_type.encoded_inp_str,
            "T2#1#0(T1#1($),D0())",
        )

    def test_constant_output(self):
        class M(torch.nn.Module):
            def forward(self, x):
                return [((1, 3, 1.2), True, [x + x, x * x], None)]

        ep = torch.export.export(M(), (torch.ones(2, 3),), strict=True)
        res = ep.module()(torch.ones(2, 3))
        self.assertEqual(res[0][0], (1, 3, 1.2))
        program = to_edge(ep).to_executorch().executorch_program
        outputs = program.execution_plan[0].outputs
        self.assertEqual(len(outputs), 7)
        self.assertEqual(program.execution_plan[0].values[outputs[0]].val.int_val, 1)
        self.assertEqual(program.execution_plan[0].values[outputs[1]].val.int_val, 3)
        self.assertEqual(
            program.execution_plan[0].values[outputs[2]].val.double_val, 1.2
        )
        self.assertEqual(
            program.execution_plan[0].values[outputs[3]].val.bool_val, True
        )
        self.assertIsInstance(program.execution_plan[0].values[outputs[6]].val, Null)

    def test_initialized_mutable_buffer(self):
        """Test that mutable buffers can hold meaningful initialized state."""

        class TestModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                # Mutable buffer with non-empty initial state.
                self.register_buffer("cache_pos", torch.arange(0, 10))

            def forward(self, x):
                self.cache_pos.add_(1)
                return self.cache_pos

        m = TestModule()
        example_inputs = (torch.ones(10),)
        ep = torch.export.export(m, example_inputs, strict=True)
        edge = to_edge(
            ep,
            compile_config=EdgeCompileConfig(
                _check_ir_validity=False,
            ),
        )

        # Save a copy of the edge program since to_executorch is
        # stateful to some degree.
        edge_copy = deepcopy(edge)
        et_config = ExecutorchBackendConfig(
            passes=[InitializedMutableBufferPass(["cache_pos"])],
        )
        et_program_init_pass = edge.to_executorch(config=et_config)
        et_program_regular = edge_copy.to_executorch()

        runtime = Runtime.get()
        program_init_pass = runtime.load_program(et_program_init_pass.buffer)
        method_init_pass = program_init_pass.load_method("forward")

        program_regular = runtime.load_program(et_program_regular.buffer)
        method_regular = program_regular.load_method("forward")

        # Test that the mutable buffer is initialized.
        torch.allclose(
            method_init_pass.execute((example_inputs))[0], torch.arange(1, 11)
        )
        # Test that the mutable buffer is uninitialized and starts with default zeros,
        # we test equality with torch.ones because of the mutation += 1 in the model forward.
        torch.allclose(
            method_regular.execute((example_inputs))[0],
            torch.ones(10, dtype=torch.int64),
        )

        # An empty buffer has no initial data, so the program has no mutable
        # segment, and loading the method must not look for one.
        class EmptyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("cache_pos", torch.zeros(0, 2))

            def forward(self, x):
                self.cache_pos.add_(x)
                return self.cache_pos + 1

        x = torch.zeros(0, 2)
        et_program_empty = to_edge(
            torch.export.export(EmptyModule(), (x,), strict=True)
        ).to_executorch(config=et_config)
        method_empty = runtime.load_program(et_program_empty.buffer).load_method(
            "forward"
        )
        self.assertEqual(method_empty.execute((x,))[0].shape, (0, 2))

    def test_int_list_input(self):
        class M(torch.nn.Module):
            def forward(self, x, y, z):
                return x + y, x + x, x + y + z

        ep = torch.export.export(M(), (torch.ones(2, 3), 2, True), strict=True)
        ep.module()(torch.ones(2, 3), 2, True)
        program = to_edge(ep).to_executorch().executorch_program
        inputs = program.execution_plan[0].inputs
        self.assertEqual(len(inputs), 3)
        self.assertEqual(program.execution_plan[0].values[inputs[1]].val.int_val, 2)
        self.assertEqual(program.execution_plan[0].values[inputs[2]].val.bool_val, True)

    def test_inplace_ops(self) -> None:
        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                y = torch.sin(x)
                z = y.view(100)
                torch.relu_(z)
                return z.max()

        f = Foo()

        inputs = (torch.ones((10, 10)),)
        edge = to_edge(export(f, inputs, strict=True))

        removed_ops = ["aten::relu_", "aten::view"]
        expected_ops = [
            "aten::sin",
            "aten::relu",
            "aten::max",
        ]

        def expected_view_ops(config):
            if config.remove_view_copy:
                return []
            else:
                return ["aten::view_copy"]

        for opname in removed_ops:
            self.assertEqual(
                self.count_node(edge.exported_program().graph_module, opname), 0
            )
        for opname in expected_ops:
            self.assertTrue(
                self.count_node(edge.exported_program().graph_module, opname) >= 1
            )

        for remove_view_copy in [True, False]:
            config = exir.ExecutorchBackendConfig(remove_view_copy=remove_view_copy)
            edge_copy = deepcopy(edge)
            program = edge_copy.to_executorch(config=config).executorch_program
            for opname in removed_ops:
                self.assertTrue(
                    all(op.name != opname for op in program.execution_plan[0].operators)
                )
            for opname in expected_ops + expected_view_ops(config):
                self.assertTrue(
                    any(op.name == opname for op in program.execution_plan[0].operators)
                )
            self.assertTrue(
                len(program.execution_plan[0].operators)
                == len(expected_ops + expected_view_ops(config))
            )

    def test_operators_unique(self) -> None:
        class OpRepeatedModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.a = torch.ones(2, 2)
                self.b = 2 * torch.ones(2, 2)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for _ in range(10):
                    z = self.a * x
                    y = z + self.b
                return y

        model = OpRepeatedModule()

        inputs = (torch.ones(2, 2),)

        program = (
            to_edge(export(model, inputs, strict=True))
            .to_executorch()
            .executorch_program
        )

        self.assertEqual(len(program.execution_plan[0].operators), 2)

    def test_list_type(self) -> None:
        """Tests that the types of lists are correctly found"""

        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.permute(x, (2, 0, 1))

        f = Foo()

        program = (
            to_edge(export(f, (torch.randn(2, 3, 5),), strict=True))
            .to_executorch()
            .executorch_program
        )
        exir.print_program.pretty_print(program)

        deboxed_int_list = []
        for item in program.execution_plan[0].values[5].val.items:
            deboxed_int_list.append(program.execution_plan[0].values[item].val.int_val)

        self.assertEqual(IntList(deboxed_int_list), IntList([2, 0, 1]))

    def test_kwargs1(self) -> None:
        """Tests that the kwargs are placed in the order specified by
        native_functions.yaml
        """

        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                batch1 = torch.randn(10, 3, 4)
                batch2 = torch.randn(10, 4, 5)
                return torch.addbmm(x, batch1, batch2, alpha=2, beta=3)

        f = Foo()

        program = (
            to_edge(export(f, (torch.randn(3, 5),), strict=True))
            .to_executorch()
            .executorch_program
        )
        plan = program.execution_plan[0]
        call = plan.chains[0].instructions[-1].instr_args
        self.assertEqual(plan.operators[call.op_index].name, "aten::addbmm")
        self.assertEqual(plan.values[call.args[3]].val, Int(3))
        self.assertEqual(plan.values[call.args[4]].val, Int(2))

    def test_kwargs2(self) -> None:
        """Tests that the kwargs are placed in the order specified by
        native_functions.yaml
        """

        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                values = torch.randn(3, 2)
                return torch.searchsorted(x, values, side="right", right=True)

        f = Foo()

        x, _ = torch.sort(torch.randn(3, 4))
        program = (
            to_edge(export(f, (x,), strict=True)).to_executorch().executorch_program
        )
        # The value for right should appear before side
        self.assertEqual(program.execution_plan[0].values[6].val, Bool(False))
        self.assertEqual(program.execution_plan[0].values[7].val, Bool(True))
        self.assertEqual(program.execution_plan[0].values[8].val, String("right"))
        self.assertEqual(program.execution_plan[0].values[9].val, Null())

    def _assertCallLength(self, program: Program, idx: int, expected_len: int) -> None:
        instr_args = program.execution_plan[0].chains[0].instructions[idx].instr_args

        if isinstance(instr_args, KernelCall) or isinstance(instr_args, DelegateCall):
            self.assertEqual(len(instr_args.args), expected_len)
        else:
            self.assertTrue(False)

    def test_out(self) -> None:
        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                z = y.clone()
                return torch.mul(x, y, out=z)

        f = Foo()

        program = (
            to_edge(export(f, (torch.ones(3), torch.ones(3)), strict=True))
            .to_executorch()
            .executorch_program
        )

        self.assertEqual(len(program.execution_plan[0].chains[0].instructions), 1)
        self._assertCallLength(program, 0, 4)

    def test_model_out(self) -> None:
        class Module_out(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.a = 3 * torch.ones(2, 2, dtype=torch.int32)
                self.b = 2 * torch.ones(2, 2, dtype=torch.int32)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                z = x.clone()
                torch.mul(self.a, x, out=z)
                y = x.clone()
                torch.add(z, self.b, alpha=2, out=y)
                return y

        model_out = Module_out()

        inputs = (torch.ones(2, 2, dtype=torch.int32),)

        # Trace to FX Graph.
        program = (
            to_edge(export(model_out, inputs, strict=True))
            .to_executorch()
            .executorch_program
        )

        self.assertEqual(len(program.execution_plan[0].chains[0].instructions), 2)
        self._assertCallLength(program, 0, 4)
        self._assertCallLength(program, 1, 5)

    def test_stacktrace(self) -> None:
        def f(x: torch.Tensor) -> torch.Tensor:
            return torch.mul(x, torch.randn(3, 2))

        def g(x: torch.Tensor) -> torch.Tensor:
            return torch.sin(f(x))

        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.add(g(x), torch.randn(3, 2))

        h = Foo()

        x = (torch.randn(3, 2),)
        exec_prog = to_edge(export(h, x, strict=True)).to_executorch(
            exir.ExecutorchBackendConfig(emit_stacktrace=True)
        )
        program = exec_prog.executorch_program

        # Check the mul operator's stack trace contains f -> g -> h
        self.assertTrue(
            "return torch.mul(x, torch.randn(3, 2))"
            in program.execution_plan[0].chains[0].stacktrace[1].items[-1].context
        )
        self.assertEqual(
            program.execution_plan[0].chains[0].stacktrace[1].items[-1].name, "f"
        )
        self.assertEqual(
            program.execution_plan[0].chains[0].stacktrace[1].items[-2].name, "g"
        )
        self.assertEqual(
            program.execution_plan[0].chains[0].stacktrace[1].items[-3].name, "forward"
        )

        # Check the sin operator's stack trace contains g -> h
        self.assertEqual(
            program.execution_plan[0].chains[0].stacktrace[2].items[-1].name, "g"
        )
        self.assertEqual(
            program.execution_plan[0].chains[0].stacktrace[2].items[-2].name, "forward"
        )

    def test_stacktrace_off(self) -> None:
        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.mul(x, torch.randn(3, 2))

        f = Foo()

        class Goo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.sin(f(x))

        g = Goo()

        class Hoo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.add(g(x), torch.randn(3, 2))

        h = Hoo()

        x = (torch.randn(3, 2),)
        program = to_edge(export(h, x, strict=True)).to_executorch().executorch_program

        # Check the stacktrace is None since we did not specify to get the stacktrace
        self.assertTrue(program.execution_plan[0].chains[0].stacktrace is None)

    def test_positional_argument_default_value(self) -> None:
        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
                z = torch.ones(6, 2)
                return torch.ops.aten.cat.out((x, n), out=z)

        f = Foo()

        x = torch.randn(3, 2)
        program = (
            to_edge(export(f, (x, x), strict=True))
            # .to_edge(self.compile_config)  # TODO(larryliu): fix cat
            .to_executorch().executorch_program
        )

        self.assertEqual(len(program.execution_plan[0].chains[0].instructions), 1)
        self._assertCallLength(program, 0, 4)

    @pytest.mark.skip(reason="Test not working on OSS")
    def test_emit_multiple_out(self) -> None:
        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                return torch.topk(x, 5)

        f = Foo()

        x = (torch.randn(10),)
        program = to_edge(export(f, x, strict=True)).to_executorch().executorch_program
        self._assertCallLength(program, 0, 8)

    def test_emit_layout(self) -> None:
        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.ones_like(x)

        f = Foo()

        x = (torch.randn(3, 2),)
        program = to_edge(export(f, x, strict=True)).to_executorch().executorch_program

        vals = program.execution_plan[0].values
        for val in vals:
            v = val.val
            if isinstance(v, Tensor):
                self.assertEqual(v.layout, 0)

    def test_optional_tensor_list(self) -> None:
        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                a = torch.nonzero(x)
                torch._constrain_as_size(a.shape[0], min=1)
                b = torch.ops.aten.index.Tensor(x, [a])
                return b

        f = Foo()
        x = (torch.triu(torch.ones(2, 2)),)
        program = (
            to_edge(
                export(f, x, strict=True),
                compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
            )
            .to_executorch()
            .executorch_program
        )
        self.assertTrue(
            isinstance(program.execution_plan[0].values[3].val, OptionalTensorList)
        )
        self._assertCallLength(program, 0, 3)
        self._assertCallLength(program, 1, 4)

    def test_optional_float_list(self) -> None:
        class M(torch.nn.Module):
            def forward(self, x):
                return torch.nn.functional.interpolate(x, scale_factor=2)

        x = (torch.randn(1, 1, 2, 2, 2),)
        program = (
            to_edge(export(M(), x, strict=True)).to_executorch().executorch_program
        )
        self.assertIsInstance(
            program.execution_plan[0].values[-1].val, schema.OptionalTensorList
        )

    def test_emit_cond(self) -> None:
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, pred, x):
                def true_fn(y: torch.Tensor) -> torch.Tensor:
                    y = y + y
                    y = torch.mm(y, y)
                    return y

                def false_fn(y: torch.Tensor) -> torch.Tensor:
                    return torch.mm(y, y)

                ret = torch_cond(pred, true_fn, false_fn, [x])
                return ret

        module = to_edge(
            export(M(), (torch.tensor(True), torch.ones(2, 2)), strict=True)
        )
        program = module.to_executorch().executorch_program

        num_mm = 0
        num_add = 0
        num_other = 0
        for inst in program.execution_plan[0].chains[0].instructions:
            if not isinstance(inst.instr_args, KernelCall):
                continue

            op = program.execution_plan[0].operators[inst.instr_args.op_index].name

            if "mm" in op:
                num_mm += 1
            elif "add" in op:
                num_add += 1
            else:
                num_other += 1

        self.assertEqual(num_mm, 2)
        self.assertEqual(num_add, 1)
        self.assertEqual(num_other, 0)

    def test_emit_map(self) -> None:
        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                def map_fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                    return x + y

                return torch_map(map_fn, x, y)

        f = Foo()

        inputs = (torch.ones(4, 4), torch.ones(4))
        module = to_edge(
            export(f, inputs, strict=True),
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )
        program = module.to_executorch().executorch_program

        op_table = program.execution_plan[0].operators
        # The first two operators at the beginning of a map program should be sym_size
        # and select_copy, which is what we verify here. The first operator is to generate
        # the number of iterations and the second operator is to slice the input tensor to
        # generate the tensor on which this iteration will operate on.
        self.assertEqual(
            op_table[
                program.execution_plan[0].chains[0].instructions[0].instr_args.op_index
            ].name,
            "aten::sym_size",
        )
        self.assertEqual(
            op_table[
                program.execution_plan[0].chains[0].instructions[1].instr_args.op_index
            ].name,
            "aten::select_copy",
        )

        # The last three instructions in the map sub-program are:
        # - Calling the custom op to append the output of this iteration to the accumulator tensor
        # - Increment the iteration count.
        # - Then checking if we've completed all the iterations.
        # We check here that both of these have been generated.
        self.assertEqual(
            op_table[
                program.execution_plan[0].chains[0].instructions[-5].instr_args.op_index
            ].name,
            "executorch_prim::et_copy_index",
        )
        self.assertEqual(
            op_table[
                program.execution_plan[0].chains[0].instructions[-4].instr_args.op_index
            ].name,
            "executorch_prim::add",
        )
        self.assertEqual(
            op_table[
                program.execution_plan[0].chains[0].instructions[-3].instr_args.op_index
            ].name,
            "executorch_prim::eq",
        )
        # The last two instructions in the overall program check if we should jump back to the
        # beginning of the loop and then resets the iteration counter if we fall through.
        self.assertTrue(
            isinstance(
                program.execution_plan[0].chains[0].instructions[-2].instr_args,
                JumpFalseCall,
            )
        )
        self.assertEqual(
            op_table[
                program.execution_plan[0].chains[0].instructions[-1].instr_args.op_index
            ].name,
            "executorch_prim::sub",
        )

    def test_load_emit_map(self) -> None:
        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                def map_fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                    return x + y

                return torch_map(map_fn, x, y)

        f = Foo()

        inputs = (torch.ones(4, 4), torch.ones(4))
        module = to_edge(
            export(f, inputs, strict=True),
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )
        _load_for_executorch_from_buffer(module.to_executorch().buffer)

    def test_run_emit_map(self) -> None:
        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                def map_fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                    return x + y

                return torch_map(map_fn, x, y)

        f = Foo()

        inputs = (torch.ones(4, 4), torch.ones(4))
        module = to_edge(
            export(f, inputs, strict=True),
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )
        buffer = module.to_executorch().buffer
        loaded_model = _load_for_executorch_from_buffer(buffer)
        outputs = loaded_model(inputs)[0]
        torch.allclose(outputs, f(*inputs))

    def test_emit_scan_basic(self) -> None:
        """Test basic scan emission: verifies instruction structure for cumulative sum."""
        from torch._higher_order_ops.scan import scan

        class ScanCumSum(torch.nn.Module):
            def forward(self, xs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                def combine_fn(carry, x):
                    new_carry = carry + x
                    return new_carry, new_carry.clone()

                init = torch.zeros_like(xs[0])
                return scan(combine_fn, init, xs)

        f = ScanCumSum()
        # Use contiguous tensor to avoid stride=0 issue
        inputs = (torch.arange(15).float().reshape(5, 3),)

        module = to_edge(
            export(f, inputs, strict=True),
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )
        program = module.to_executorch().executorch_program

        op_table = program.execution_plan[0].operators
        instructions = program.execution_plan[0].chains[0].instructions

        # Collect all operator names in the program
        op_names = [op.name for op in op_table]

        # Verify the key operators are present for scan:
        # 1. sym_size - to get scan length
        self.assertIn(
            "aten::sym_size", op_names, "Should have sym_size for scan length"
        )

        # 2. copy_ - for carry initialization and carry updates
        self.assertIn("aten::copy_", op_names, "Should have copy_ for carry handling")

        # 3. select_copy - to slice xs
        self.assertIn(
            "aten::select_copy", op_names, "Should have select_copy for xs slicing"
        )

        # 4. et_copy_index - to accumulate y outputs
        self.assertIn(
            "executorch_prim::et_copy_index",
            op_names,
            "Should have et_copy_index for y accumulation",
        )

        # 5. Loop control: add, eq for iteration control
        self.assertIn(
            "executorch_prim::add", op_names, "Should have add for iter increment"
        )
        self.assertIn(
            "executorch_prim::eq", op_names, "Should have eq for completion check"
        )

        # 6. sub - to reset iter_idx for re-runs
        self.assertIn(
            "executorch_prim::sub", op_names, "Should have sub to reset iterator"
        )

        # 7. Should have JumpFalseCall for loop back
        jump_false_found = False
        for instr in instructions:
            if isinstance(instr.instr_args, JumpFalseCall):
                jump_false_found = True
                break
        self.assertTrue(jump_false_found, "Should have JumpFalseCall for loop control")

        # 8. Verify we have the body operations (add from combine_fn)
        self.assertIn("aten::add", op_names, "Should have add from combine_fn body")

    def test_run_emit_scan_cumsum(self) -> None:
        """Test scan execution correctness: cumulative sum."""
        from torch._higher_order_ops.scan import scan

        class ScanCumSum(torch.nn.Module):
            def forward(self, xs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                def combine_fn(carry, x):
                    new_carry = carry + x
                    return new_carry, new_carry.clone()

                init = torch.zeros_like(xs[0])
                return scan(combine_fn, init, xs)

        f = ScanCumSum()
        # Use contiguous tensor to avoid stride=0 issue
        inputs = (torch.arange(15).float().reshape(5, 3),)

        module = to_edge(
            export(f, inputs, strict=True),
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )
        et = module.to_executorch()
        et.dump_executorch_program(False)
        buffer = et.buffer
        loaded_model = _load_for_executorch_from_buffer(buffer)

        # Run through executorch
        et_outputs = loaded_model(inputs)

        # Run through eager PyTorch
        eager_outputs = f(*inputs)

        # Compare final carry
        self.assertTrue(
            torch.allclose(et_outputs[0], eager_outputs[0]),
            f"Final carry mismatch: {et_outputs[0]} vs {eager_outputs[0]}",
        )

        # Compare stacked outputs
        self.assertTrue(
            torch.allclose(et_outputs[1], eager_outputs[1]),
            f"Stacked outputs mismatch: {et_outputs[1]} vs {eager_outputs[1]}",
        )

    def test_emit_scan_add_mul(self) -> None:
        """Test scan with add operation in combine_fn."""
        from torch._higher_order_ops.scan import scan

        class ScanAddMul(torch.nn.Module):
            def forward(
                self, xs: torch.Tensor, y: torch.Tensor
            ) -> Tuple[torch.Tensor, torch.Tensor]:
                def combine_fn(carry, x):
                    # Multiply carry by 2 and add x
                    new_carry = carry * 2 + x
                    return new_carry, new_carry.clone()

                init = torch.zeros_like(xs[0])
                return scan(combine_fn, init, xs)

        f = ScanAddMul()
        inputs = (torch.ones(4, 3), torch.ones(3))

        module = to_edge(
            export(f, inputs, strict=True),
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )
        program = module.to_executorch().executorch_program

        # Verify we have the expected operators
        op_names = [op.name for op in program.execution_plan[0].operators]

        # Should have mul and add operations from the combine_fn body
        self.assertIn("aten::mul", op_names)
        self.assertIn("aten::add", op_names)

        # Should have scan control flow operators
        self.assertIn("aten::sym_size", op_names)
        self.assertIn("aten::select_copy", op_names)
        self.assertIn("executorch_prim::et_copy_index", op_names)

    def test_emit_scan_gru(self) -> None:
        """Test scan with a simple GRU-like computation."""
        from torch._higher_order_ops.scan import scan

        class SimpleGRU(torch.nn.Module):
            """Simple single-layer unidirectional GRU using scan."""

            def __init__(self, input_size: int, hidden_size: int):
                super().__init__()
                self.input_size = input_size
                self.hidden_size = hidden_size

                # GRU gates: reset, update, new
                self.weight_ih = torch.nn.Parameter(
                    torch.randn(3 * hidden_size, input_size), requires_grad=False
                )
                self.weight_hh = torch.nn.Parameter(
                    torch.randn(3 * hidden_size, hidden_size), requires_grad=False
                )
                self.bias_ih = torch.nn.Parameter(
                    torch.randn(3 * hidden_size), requires_grad=False
                )
                self.bias_hh = torch.nn.Parameter(
                    torch.randn(3 * hidden_size), requires_grad=False
                )

            def forward(
                self, x: torch.Tensor, h0: torch.Tensor
            ) -> Tuple[torch.Tensor, torch.Tensor]:
                """
                Args:
                    x: Input tensor of shape [seq_len, batch, input_size]
                    h0: Initial hidden state of shape [batch, hidden_size]
                Returns:
                    output: Output tensor of shape [seq_len, batch, hidden_size]
                    h_n: Final hidden state of shape [batch, hidden_size]
                """
                weight_ih = self.weight_ih
                weight_hh = self.weight_hh
                bias_ih = self.bias_ih
                bias_hh = self.bias_hh

                def gru_cell(
                    h: torch.Tensor, x_t: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
                    # Compute gates
                    gates_ih = torch.nn.functional.linear(x_t, weight_ih, bias_ih)
                    gates_hh = torch.nn.functional.linear(h, weight_hh, bias_hh)

                    # Split into reset, update, new gates
                    r_ih, z_ih, n_ih = gates_ih.chunk(3, dim=-1)
                    r_hh, z_hh, n_hh = gates_hh.chunk(3, dim=-1)

                    r = torch.sigmoid(r_ih + r_hh)
                    z = torch.sigmoid(z_ih + z_hh)
                    n = torch.tanh(n_ih + r * n_hh)

                    h_new = (1 - z) * n + z * h
                    return h_new, h_new.clone()

                final_h, outputs = scan(gru_cell, h0, x)
                return outputs, final_h

        # Create model and inputs
        input_size = 4
        hidden_size = 8
        seq_len = 5
        batch_size = 2

        model = SimpleGRU(input_size, hidden_size)
        x = torch.randn(seq_len, batch_size, input_size)
        h0 = torch.randn(batch_size, hidden_size)
        inputs = (x, h0)

        # Run through eager PyTorch
        eager_outputs = model(*inputs)

        # Export and convert to edge
        module = to_edge(
            export(model, inputs, strict=True),
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )
        et = module.to_executorch()
        program = et.executorch_program

        # Verify the program has expected operators
        op_names = [op.name for op in program.execution_plan[0].operators]

        # Should have scan control flow operators
        self.assertIn("aten::sym_size", op_names)
        self.assertIn("aten::select_copy", op_names)
        self.assertIn("executorch_prim::et_copy_index", op_names)

        # Verify we can load the program
        buffer = et.buffer
        loaded_model = _load_for_executorch_from_buffer(buffer)

        # Run through executorch
        et_outputs = loaded_model(inputs)

        # Compare outputs (with tolerance for floating point)
        self.assertTrue(
            torch.allclose(et_outputs[0], eager_outputs[0], atol=1e-5),
            f"Output mismatch: {et_outputs[0]} vs {eager_outputs[0]}",
        )
        self.assertTrue(
            torch.allclose(et_outputs[1], eager_outputs[1], atol=1e-5),
            f"Final hidden state mismatch: {et_outputs[1]} vs {eager_outputs[1]}",
        )

    def test_run_emit_scan_dynamic_shape(self) -> None:
        """Test scan execution with dynamic sequence length."""
        from torch._higher_order_ops.scan import scan

        class ScanCumSum(torch.nn.Module):
            def forward(self, xs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                def combine_fn(carry, x):
                    new_carry = carry + x
                    return new_carry, new_carry.clone()

                init = torch.zeros_like(xs[0])
                return scan(combine_fn, init, xs)

        f = ScanCumSum()

        upper_bound_inputs = (torch.arange(24).float().reshape(8, 3),)

        seq_dim = Dim("seq", max=8)
        dynamic_shapes = {"xs": {0: seq_dim}}

        module = to_edge(
            export(f, upper_bound_inputs, dynamic_shapes=dynamic_shapes, strict=True),
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )
        et = module.to_executorch(
            config=exir.ExecutorchBackendConfig(
                sym_shape_eval_pass=ConstraintBasedSymShapeEvalPass(),
            )
        )
        et.dump_executorch_program(True)
        buffer = et.buffer
        loaded_model = _load_for_executorch_from_buffer(buffer)

        test_cases = [
            (torch.arange(15).float().reshape(5, 3),),  # seq_len=5
            (torch.arange(9).float().reshape(3, 3),),  # seq_len=3
            (torch.arange(21).float().reshape(7, 3),),  # seq_len=7
        ]

        for test_inputs in test_cases:
            et_outputs = loaded_model(test_inputs)
            eager_outputs = f(*test_inputs)

            self.assertTrue(
                torch.allclose(et_outputs[0], eager_outputs[0]),
                f"Final carry mismatch for shape {test_inputs[0].shape}: {et_outputs[0]} vs {eager_outputs[0]}",
            )
            self.assertTrue(
                torch.allclose(et_outputs[1], eager_outputs[1]),
                f"Stacked outputs mismatch for shape {test_inputs[0].shape}: {et_outputs[1]} vs {eager_outputs[1]}",
            )

    def test_dim_order(self) -> None:
        class SimpleLinear(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(5, 5)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.nn.functional.relu(self.linear(x))

        model = SimpleLinear()
        inputs = (torch.ones(10, 5),)
        program = (
            to_edge(
                export(model, inputs, strict=True),
                compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
            )
            .to_executorch()
            .executorch_program
        )

        addmm_found = False
        for inst in program.execution_plan[0].chains[0].instructions:
            kernel = inst.instr_args
            if isinstance(kernel, KernelCall):
                op_id = kernel.op_index
                op = program.execution_plan[0].operators[op_id]
                if op.name == "aten::addmm":
                    addmm_found = True
                    args = kernel.args
                    bias_id = args[0]
                    act_id = args[1]
                    weight_id = args[2]
                    bias_dim_order = [0]
                    act_dim_order = [0, 1]
                    weight_dim_order = [0, 1]
                    bias_tensor = typing.cast(
                        schema.Tensor, program.execution_plan[0].values[bias_id].val
                    )
                    act_tensor = typing.cast(
                        schema.Tensor, program.execution_plan[0].values[act_id].val
                    )
                    weight_tensor = typing.cast(
                        schema.Tensor, program.execution_plan[0].values[weight_id].val
                    )
                    self.assertTrue(bias_tensor.dim_order == bias_dim_order)
                    self.assertTrue(act_tensor.dim_order == act_dim_order)
                    self.assertTrue(weight_tensor.dim_order == weight_dim_order)
        self.assertTrue(addmm_found)

    def test_non_const_buffer_sizes(self) -> None:
        class Add(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                b = 3 + 1
                return x + torch.tensor(b)

        f = Add()

        edge_program_manager = to_edge(export(f, (torch.ones(3, 2),), strict=True))
        edge_program_manager._edge_programs["forward"] = constant_prop_pass(
            edge_program_manager.exported_program()
        )
        non_const_buffer_size_with_const_prop_pass = (
            edge_program_manager.to_executorch()
            .executorch_program.execution_plan[0]
            .non_const_buffer_sizes
        )

        edge_program_manager = to_edge(export(f, (torch.ones(3, 2),), strict=True))
        non_const_buffer_size_without_const_prop_pass = (
            edge_program_manager.to_executorch()
            .executorch_program.execution_plan[0]
            .non_const_buffer_sizes
        )
        self.assertTrue(
            non_const_buffer_size_with_const_prop_pass[1]
            < non_const_buffer_size_without_const_prop_pass[1]
        )

    # cant compare plans directly with __eq__ because of the plan names, and data_buffer_idx in tensor values
    def _compare_execution_plans(
        self, plan_single: ExecutionPlan, plan_merged: ExecutionPlan
    ) -> None:
        self.assertEqual(
            plan_single.container_meta_type,
            plan_merged.container_meta_type,
        )
        self.assertEqual(
            plan_single.inputs,
            plan_merged.inputs,
        )
        self.assertEqual(
            plan_single.outputs,
            plan_merged.outputs,
        )
        self.assertEqual(
            plan_single.chains,
            plan_merged.chains,
        )
        self.assertEqual(
            plan_single.operators,
            plan_merged.operators,
        )
        self.assertEqual(
            plan_single.non_const_buffer_sizes,
            plan_merged.non_const_buffer_sizes,
        )
        self.assertEqual(
            len(plan_single.values),
            len(plan_merged.values),
        )
        for i in range(0, len(plan_single.values)):
            single_val = plan_single.values[i].val
            merged_val = plan_merged.values[i].val
            if isinstance(single_val, Tensor):
                # constant buffer index might be different as the constant buffer is shared between plans
                self.assertTrue(isinstance(merged_val, Tensor))
                self.assertEqual(single_val.storage_offset, merged_val.storage_offset)
                self.assertEqual(single_val.scalar_type, merged_val.scalar_type)
                self.assertEqual(single_val.sizes, merged_val.sizes)
                self.assertEqual(single_val.dim_order, merged_val.dim_order)
                self.assertEqual(single_val.requires_grad, merged_val.requires_grad)
                self.assertEqual(single_val.layout, merged_val.layout)
                self.assertEqual(single_val.allocation_info, merged_val.allocation_info)
                self.assertEqual(single_val.shape_dynamism, merged_val.shape_dynamism)
            else:
                self.assertEqual(single_val, merged_val)

    def test_emit_memory_format_valid(self) -> None:
        class SimpleLinear(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                contiguous = x.to(
                    dtype=torch.float32, memory_format=torch.contiguous_format
                )
                preserve = x.to(
                    dtype=torch.float32, memory_format=torch.preserve_format
                )
                return contiguous + preserve

        # Should succeed at exporting model with legal memory format (contiguous, preserve)
        model = SimpleLinear()
        inputs = (torch.ones(10, 5),)
        try:
            to_edge(
                export(model, inputs, strict=True),
                compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
            ).to_executorch()
        except:
            self.fail("Failed to export model with legal memory format")

    def test_emit_memory_format_invalid(self) -> None:
        class SimpleLinear(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.to(dtype=torch.float32, memory_format=torch.channels_last)

        # Failure expected when exporting model with illegal memory format (channels_last) when not using dim_order
        model = SimpleLinear()
        inputs = (torch.ones(10, 5, 2, 1),)
        with self.assertRaises(InternalError):
            to_edge(
                export(model, inputs, strict=True),
                compile_config=exir.EdgeCompileConfig(
                    _check_ir_validity=False, _skip_dim_order=True
                ),
            ).to_executorch()

        # Success if you use dim_order
        to_edge(
            export(model, inputs, strict=True),
            compile_config=exir.EdgeCompileConfig(
                _check_ir_validity=False, _skip_dim_order=False
            ),
        ).to_executorch()

    def test_emit_multiple_entry_points(self) -> None:
        class SimpleLinear(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(5, 5)
                self.linear2 = torch.nn.Linear(5, 5)

            def forward_relu(self, x: torch.Tensor) -> torch.Tensor:
                return torch.nn.functional.relu(self.linear(x))

            def forward_sigmoid(self, x: torch.Tensor) -> torch.Tensor:
                return torch.nn.functional.sigmoid(self.linear2(x))

        model = SimpleLinear()
        inputs = (torch.ones(10, 5),)
        with patch_forward(model, model.forward_relu):
            program_relu = to_edge(
                export(model, inputs, strict=True),
                compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
            ).to_executorch()
        with patch_forward(model, model.forward_sigmoid):
            program_sigmoid = to_edge(
                export(model, inputs, strict=True),
                compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
            ).to_executorch()
        exir_input = {
            "forward_relu": program_relu.exported_program(),
            "forward_sigmoid": program_sigmoid.exported_program(),
        }
        merged_program = emit_program(exir_input, False).program
        self.assertEqual(len(merged_program.execution_plan), 2)

        self.assertEqual(
            merged_program.execution_plan[0].name,
            "forward_relu",
        )
        self.assertEqual(
            merged_program.execution_plan[1].name,
            "forward_sigmoid",
        )
        # reserved spot, weight, bias
        self.assertEqual(
            len(program_sigmoid._emitter_output.program.constant_buffer),
            3,
        )
        self.assertEqual(
            len(program_relu._emitter_output.program.constant_buffer),
            3,
        )
        # sum of the entry points minus 1 because we only have one reserved spot still
        self.assertEqual(
            len(merged_program.constant_buffer),
            len(program_sigmoid._emitter_output.program.constant_buffer)
            + len(program_relu._emitter_output.program.constant_buffer)
            - 1,
        )

        self._compare_execution_plans(
            merged_program.execution_plan[0],
            program_relu._emitter_output.program.execution_plan[0],
        )
        self._compare_execution_plans(
            merged_program.execution_plan[1],
            program_sigmoid._emitter_output.program.execution_plan[0],
        )

    def test_emit_weight_deduplication(self) -> None:
        class SimpleLinear(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(5, 5)

            def forward_relu(self, x: torch.Tensor) -> torch.Tensor:
                return torch.nn.functional.relu(self.linear(x))

            def forward_sigmoid(self, x: torch.Tensor) -> torch.Tensor:
                return torch.nn.functional.sigmoid(self.linear(x))

        model = SimpleLinear()
        inputs = (torch.ones(10, 5),)
        with patch_forward(model, model.forward_relu):
            program_relu = to_edge(export(model, inputs, strict=True)).to_executorch()
        with patch_forward(model, model.forward_sigmoid):
            program_sigmoid = to_edge(
                export(model, inputs, strict=True)
            ).to_executorch()
        exir_input = {
            "forward_relu": program_relu.exported_program(),
            "forward_sigmoid": program_sigmoid.exported_program(),
        }
        merged_program = emit_program(exir_input, False).program
        self.assertEqual(len(merged_program.execution_plan), 2)

        # reserved spot, weight, bias
        self.assertEqual(
            len(program_sigmoid._emitter_output.program.constant_buffer),
            3,
        )
        self.assertEqual(
            len(program_relu._emitter_output.program.constant_buffer),
            3,
        )
        # weights are shared between entry points so the merged one should deduplicate everything
        self.assertEqual(len(merged_program.constant_buffer), 3)

        self._compare_execution_plans(
            merged_program.execution_plan[0],
            program_relu._emitter_output.program.execution_plan[0],
        )
        self._compare_execution_plans(
            merged_program.execution_plan[1],
            program_sigmoid._emitter_output.program.execution_plan[0],
        )

    def test_emit_execution_plans_sorted(self) -> None:
        class Simple(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def a(self, x: torch.Tensor) -> torch.Tensor:
                return x

            def b(self, x: torch.Tensor) -> torch.Tensor:
                return x

            def c(self, x: torch.Tensor) -> torch.Tensor:
                return x

        model = Simple()
        inputs = (torch.ones(10, 5),)

        def make_program(
            fn,
            inputs,
        ) -> "ExecutorchProgramManager":
            return to_edge(
                export(WrapperModule(fn), inputs, strict=True)
            ).to_executorch()

        program_a = make_program(model.a, inputs)
        program_b = make_program(model.b, inputs)
        program_c = make_program(model.c, inputs)

        exir_input = {
            "b": program_b.exported_program(),
            "c": program_c.exported_program(),
            "a": program_a.exported_program(),
        }
        merged_program = emit_program(exir_input, False).program
        self.assertEqual(len(merged_program.execution_plan), 3)
        self.assertEqual(merged_program.execution_plan[0].name, "a")
        self.assertEqual(merged_program.execution_plan[1].name, "b")
        self.assertEqual(merged_program.execution_plan[2].name, "c")

        # Create a second program equivalent to the first, but the input is in a different order.
        # python dicts are instertion ordered
        exir_input2 = {
            "a": program_b.exported_program(),
            "b": program_c.exported_program(),
            "c": program_a.exported_program(),
        }
        merged_program2 = emit_program(exir_input2, False).program
        self.assertEqual(
            merged_program2.execution_plan[0], merged_program.execution_plan[0]
        )
        self.assertEqual(
            merged_program2.execution_plan[1], merged_program.execution_plan[1]
        )
        self.assertEqual(
            merged_program2.execution_plan[2], merged_program.execution_plan[2]
        )

    def test_upper_bound_memory_planning_respect_input_constraints(self) -> None:
        class Foo(torch.nn.Module):
            def forward(self, k: torch.Tensor) -> torch.Tensor:
                k = torch.cat((k, torch.ones(1, 4)))
                return k

        func = Foo()

        k = torch.rand(2, 4)
        dim0_k = Dim("dim0_k", max=3)
        dynamic_shapes = {"k": {0: dim0_k}}
        captured = export(func, (k,), dynamic_shapes=dynamic_shapes, strict=True)
        edge = to_edge(captured)
        from executorch.exir.passes import MemoryPlanningPass

        config = exir.ExecutorchBackendConfig(
            sym_shape_eval_pass=ConstraintBasedSymShapeEvalPass(),
            memory_planning_pass=MemoryPlanningPass(
                # allow_lifetime_and_storage_overlap: bool = False,
                alloc_graph_input=True,
                alloc_graph_output=False,
            ),
        )

        exe_prog = edge.to_executorch(config)
        program = exe_prog._emitter_output.program
        exir.print_program.pretty_print(exe_prog._emitter_output.program.execution_plan)
        execution_plan = program.execution_plan[0]
        self.check_tensor_buffer_loc(0, execution_plan.values, 0, 1, 0)
        self.check_tensor_buffer_loc(1, execution_plan.values, 0, 1, 48)

    def test_emit_prims(self) -> None:
        tensor_output = torch.rand(1, 4)
        tensor_list_output = [torch.rand(1, 4), torch.rand(1, 4)]

        class Simple(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(5, 5)
                self.x: int = 3
                self.y = 2

            def get_ints(self) -> Tuple[int]:
                return (self.x, self.y)

            def get_str(self) -> str:
                return "foo"

            def get_tensor(self) -> torch.Tensor:
                return tensor_output

            def get_tensor_list(self) -> List[torch.Tensor]:
                return tensor_list_output

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.nn.functional.sigmoid(self.linear(x))

        model = Simple()
        inputs = (torch.ones(10, 5),)
        program = to_edge(export(model, inputs, strict=True)).to_executorch()
        exir_input = {
            "forward": program.exported_program(),
        }
        getters = {}
        getters["get_ints"] = model.get_ints()
        getters["get_str"] = model.get_str()
        getters["get_tensor"] = model.get_tensor()
        getters["get_tensor_list"] = model.get_tensor_list()

        merged_program = emit_program(exir_input, False, getters).program

        self.assertEqual(len(merged_program.execution_plan), 5)

        self.assertEqual(
            merged_program.execution_plan[0].name,
            "forward",
        )
        self.assertEqual(
            merged_program.execution_plan[1].name,
            "get_ints",
        )
        self.assertEqual(
            merged_program.execution_plan[2].name,
            "get_str",
        )
        self.assertEqual(
            merged_program.execution_plan[3].name,
            "get_tensor",
        )
        self.assertEqual(
            merged_program.execution_plan[4].name,
            "get_tensor_list",
        )

        # no instructions in a getter
        self.assertEqual(
            len(merged_program.execution_plan[1].chains[0].instructions),
            0,
        )
        # 2 outputs for the flattened tuple
        self.assertEqual(
            len(merged_program.execution_plan[1].outputs),
            2,
        )
        # outputs are 0 and 1 in the values table
        self.assertEqual(
            merged_program.execution_plan[1].outputs,
            [0, 1],
        )
        # value 0 is 3
        self.assertEqual(
            # pyre-ignore
            merged_program.execution_plan[1].values[0].val.int_val,
            3,
        )
        self.assertEqual(
            # pyre-ignore
            merged_program.execution_plan[1].values[1].val.int_val,
            2,
        )
        self.assertEqual(
            len(merged_program.execution_plan[2].outputs),
            1,
        )
        self.assertEqual(
            # pyre-ignore
            merged_program.execution_plan[2].values[0].val.string_val,
            "foo",
        )
        self.assertEqual(len(merged_program.execution_plan[3].outputs), 1)
        self.assertEqual(len(merged_program.execution_plan[4].outputs), 2)

        merged_program = to_edge(
            export(model, inputs, strict=True), constant_methods=getters
        ).to_executorch()
        executorch_module = _load_for_executorch_from_buffer(merged_program.buffer)
        torch.allclose(executorch_module.run_method("get_tensor", [])[0], tensor_output)
        model_output = executorch_module.run_method("get_tensor_list", [])
        for i in range(len(tensor_list_output)):
            torch.allclose(model_output[i], tensor_list_output[i])

    def test_emit_debug_handle_map(self) -> None:
        mul_model = Mul()
        program_mul = to_edge(
            export(mul_model, mul_model.get_random_inputs(), strict=True)
        ).to_executorch()
        # this triggers the actual emission of the graph
        program_mul._emitter_output.program
        self.assertIsNotNone(program_mul.debug_handle_map)

    def test_final_graph_module_update_debug_handle(self) -> None:
        class SimpleAddMul(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                a = x + 1
                return a * 2

        mul_model = SimpleAddMul()
        program_mul = to_edge(
            export(mul_model, (torch.ones(2, 2),), strict=True)
        ).to_executorch()

        # this triggers the actual emission of the graph
        program = program_mul._emitter_output.program
        node = None
        program.execution_plan[0].chains[0].instructions[0].instr_args.op_index

        # Find the multiplication node in the graph that was emitted.
        for node in program_mul.exported_program().graph.nodes:
            if (
                node.target == torch.ops.aten.mul.out
                or node.target == torch.ops.aten.mul.Scalar_out
            ):
                break
        self.assertIsNotNone(node)

        idx = 0
        # Find the multiplication instruction in the program that was emitted.
        for idx in range(len(program.execution_plan[0].chains[0].instructions)):
            instruction = program.execution_plan[0].chains[0].instructions[idx]
            op_index = instruction.instr_args.op_index
            if "mul" in program.execution_plan[0].operators[op_index].name:
                break

        # The instruction id of the multiplication instruction and the debug handle of the
        # multiplication node in the graph module (which was updated in the emitter to be
        # the same as the instruction id) must be the same.
        self.assertEqual(
            idx,
            node.meta.get("debug_handle"),
        )

    def test_delegate_with_input_list(self) -> None:
        class BackendWithCompilerExample(BackendDetails):
            @staticmethod
            def preprocess(
                edge_program,
                compile_specs,
            ) -> bytes:
                return PreprocessResult(
                    processed_bytes=bytes(str("test"), encoding="utf8"),
                    debug_handle_map=None,
                )

        class TestModel(nn.Module):
            def __init__(self):
                super(TestModel, self).__init__()

            def forward(self, x):
                return torch.cat(x)

        inputs = ([torch.ones(2, 2), torch.ones(2, 2)],)
        model = TestModel()
        edgeir_m = to_edge(export(model, inputs, strict=True))
        lowered_module = to_backend(
            "BackendWithCompilerExample", edgeir_m.exported_program(), []
        )

        class CompositeModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lowered_module = lowered_module

            def forward(self, list_a):
                return self.lowered_module(list_a)

        composite_model = CompositeModule()
        exec_prog = to_edge(
            export(composite_model, inputs, strict=True),
        ).to_executorch()
        exec_prog.buffer

    def test_delegate_with_input_tuple(self) -> None:
        class BackendWithCompilerExample(BackendDetails):
            @staticmethod
            def preprocess(
                edge_program,
                compile_specs,
            ) -> bytes:
                return PreprocessResult(
                    processed_bytes=bytes(str("test"), encoding="utf8"),
                    debug_handle_map=None,
                )

        class AddMulModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, input):  # a, x, b):
                y = torch.mm(input[0], input[1])
                z = torch.add(y, input[2])
                return z

        model_inputs = ((torch.ones(2, 2), 2 * torch.ones(2, 2), 3 * torch.ones(2, 2)),)
        model = AddMulModule()
        edgeir_m = to_edge(export(model, model_inputs, strict=True))
        lowered_module = to_backend(
            "BackendWithCompilerExample", edgeir_m.exported_program(), []
        )

        class CompositeModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lowered_module = lowered_module

            def forward(self, list_a):
                return self.lowered_module(list_a)

        composite_model = CompositeModule()
        exec_prog = to_edge(
            export(composite_model, model_inputs, strict=True),
        ).to_executorch()
        exec_prog.buffer

    def test_delegate_mapping(self) -> None:
        debug_handle_map = {1: [1, 2]}

        class BackendWithCompilerExample(BackendDetails):
            @staticmethod
            def preprocess(
                edge_program,
                compile_specs,
            ) -> bytes:
                return PreprocessResult(
                    processed_bytes=bytes(str("test"), encoding="utf8"),
                    debug_handle_map=debug_handle_map,
                )

        class TestModel(nn.Module):
            def __init__(self):
                super(TestModel, self).__init__()

            def forward(self, x, y):
                return torch.add(x, y)

        inputs = (torch.ones(2, 2), torch.ones(2, 2))
        model = TestModel()
        edgeir_m = to_edge(export(model, inputs, strict=True))
        lowered_module = to_backend(
            "BackendWithCompilerExample", edgeir_m.exported_program(), []
        )

        class CompositeModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lowered_module = lowered_module

            def forward(self, x, y):
                return self.lowered_module(x, y)

        composite_model = CompositeModule()
        exec_prog = to_edge(
            export(composite_model, inputs, strict=True),
        ).to_executorch()
        # Reading the program triggers the call to emit_program underneath which
        # we need to be done for our test to succeed.
        exec_prog._emitter_output.program
        self.assertIsNotNone(exec_prog.delegate_map)
        self.assertIsNotNone(exec_prog.delegate_map.get("forward"))
        self.assertIsNotNone(exec_prog.delegate_map.get("forward").get(0))
        self.assertEqual(
            exec_prog.delegate_map.get("forward").get(0).get("name"),
            "BackendWithCompilerExample",
        )
        self.assertTrue(
            len(exec_prog.delegate_map.get("forward").get(0).get("delegate_map")) != 0
        )

    def test_emit_weight_view(self) -> None:
        class ModWithWeightViews(nn.Module):
            def __init__(self):
                super(ModWithWeightViews, self).__init__()
                self.W = torch.nn.Parameter(torch.randn(2))
                self.W1 = self.W[:1]
                self.W2 = self.W[1:]

            def forward(self, x):
                return self.W1 + self.W2 + x

        model = ModWithWeightViews()
        # each weight is a view of the same storage
        self.assertEqual(model.W1.nbytes, 4)
        self.assertEqual(model.W1.untyped_storage().nbytes(), 8)
        self.assertEqual(model.W2.nbytes, 4)
        self.assertEqual(model.W2.untyped_storage().nbytes(), 8)
        program = to_edge(export(model, (torch.ones(1),), strict=True)).to_executorch()

        program = program._emitter_output.program
        # each emitted weight is not a view
        self.assertEqual(len(program.constant_buffer[1].storage), 4)
        self.assertEqual(len(program.constant_buffer[2].storage), 4)

    def test_emit_non_cpu_constant_raises(self) -> None:
        # Like CUDA storage, "meta" storage is not host-readable, but needs no
        # accelerator. Unguarded, it already fails with a wrapped "NULL pointer
        # access" InternalError, so match on the device name.
        model = torch.nn.Linear(4, 3).to("meta")
        edge = to_edge(export(model, (torch.ones(2, 4, device="meta"),), strict=True))
        with self.assertRaisesRegex(InternalError, "on device 'meta'"):
            edge.to_executorch()

    def test_non_persistent_buffer(self) -> None:
        class NonPersistentBuffer(nn.Module):
            def __init__(self):
                super(NonPersistentBuffer, self).__init__()
                self.register_buffer("buf", torch.tensor([1]), persistent=False)

            def forward(self, x):
                return x + self.buf

        model = NonPersistentBuffer()
        program = to_edge(export(model, (torch.ones(1),), strict=True)).to_executorch()
        program = program._emitter_output.program
        # confirm that the buffer was emitted
        self.assertEqual(len(program.constant_buffer), 2)
        self.assertEqual(len(program.constant_buffer[1].storage), 8)

    def test_emit_lifted_tensor_constant(self) -> None:
        class LiftedTensorConstants(nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x = x * torch.tensor([[4, 3], [1, 2], [5, 6]], dtype=torch.float)
                return x

        model = LiftedTensorConstants()
        # Specify that we want to move non-lifted constants to external file
        et_cfg = ExecutorchBackendConfig(external_constants=True)
        program = to_edge(
            export(model, (torch.ones(3, 2),), strict=True)
        ).to_executorch(et_cfg)
        program = program._emitter_output.program
        exec_plan = program.execution_plan[0]
        # There should only be 1 input to this model.
        self.assertEqual(len(exec_plan.inputs), 1)
        self.assertEqual(len(program.constant_buffer), 2)
        self.assertEqual(len(program.constant_buffer[1].storage), 24)

    def test_emit_lifted_constant(self) -> None:
        class LiftedConstants(nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x = x + 1
                return x

        model = LiftedConstants()
        # Specify that we want to move non-lifted constants to external file
        et_cfg = ExecutorchBackendConfig(external_constants=True)
        program = to_edge(
            export(model, (torch.ones(3, 2),), strict=True)
        ).to_executorch(et_cfg)

        program = program._emitter_output.program
        exec_plan = program.execution_plan[0]
        # There should only be 1 input to this model.
        self.assertEqual(len(exec_plan.inputs), 1)
        self.assertEqual(len(program.constant_buffer), 2)
        self.assertEqual(len(program.constant_buffer[1].storage), 8)

    def test_mutable_buffers(self) -> None:
        def count_copies(gm: torch.fx.GraphModule) -> int:
            return sum(
                (
                    node.target == torch.ops.aten.copy_
                    or node.target == exir_ops.edge.aten.copy_.default
                )
                for node in gm.graph.nodes
            )

        class MutableStateModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("state", torch.zeros(1))

            def forward(self, x):
                y = x + self.state
                self.state.add_(1)
                return y

        model = to_edge(export(MutableStateModule(), (torch.zeros(1),), strict=True))
        model = model.to_executorch()
        self.assertTrue(
            model.executorch_program.execution_plan[0].values[0].val.allocation_info
            is not None
        )
        executorch_module = _load_for_executorch_from_buffer(model.buffer)
        self.assertEqual(executorch_module(torch.zeros(1))[0], torch.zeros(1))
        self.assertEqual(executorch_module(torch.zeros(1))[0], torch.zeros(1) + 1)

    def test_mutable_buffers_without_memplanned_inputs(self) -> None:
        def count_copies(gm: torch.fx.GraphModule) -> int:
            return sum(
                (
                    node.target == torch.ops.aten.copy_
                    or node.target == exir_ops.edge.aten.copy_.default
                )
                for node in gm.graph.nodes
            )

        class MutableStateModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("state", torch.zeros(1))

            def forward(self, x):
                y = x + self.state
                self.state.add_(1)
                return y

        model = to_edge(export(MutableStateModule(), (torch.zeros(1),), strict=True))
        model = model.to_executorch(
            config=ExecutorchBackendConfig(
                memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False),
                sym_shape_eval_pass=ConstraintBasedSymShapeEvalPass(),
            )
        )
        model.dump_executorch_program(True)
        self.assertTrue(
            model.executorch_program.execution_plan[0].values[0].val.allocation_info
            is not None
        )
        executorch_module = _load_for_executorch_from_buffer(model.buffer)
        self.assertEqual(executorch_module(torch.zeros(1))[0], torch.zeros(1))
        self.assertEqual(executorch_module(torch.zeros(1))[0], torch.zeros(1) + 1)

    def test_infinity_in_model(self) -> None:
        class InfinityMaskModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.mask = torch.tensor([[1, 0], [0, 1]], dtype=torch.float32)

            def forward(self, x):
                masked_weights = x.masked_fill(self.mask == 0, float("-inf"))
                return masked_weights

        model = to_edge(export(InfinityMaskModel(), (torch.randn(2, 2),), strict=True))

        # Confirm that we can serialize the model with infinity in it.
        model = model.to_executorch()

        # Assert that the infinity is stored as a string "-inf".
        values = model.executorch_program.execution_plan[0].values
        self.assertEqual(values[5].val, Double(double_val=float("-inf")))

        # Confirm that we can also deserialize the model with infinity in it.
        deserialize = deserialize_pte_binary(model.buffer)
        self.assertEqual(
            deserialize.program.execution_plan,
            model.executorch_program.execution_plan,
        )

    def test_mutate_input_tensor(self) -> None:
        class MutateInputTensorModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x.add_(1)

        model = to_edge(
            export(MutateInputTensorModule(), (torch.zeros(1),), strict=True)
        ).to_executorch(
            config=ExecutorchBackendConfig(
                memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False)
            )
        )
        executorch_model = _load_for_executorch_from_buffer(model.buffer)
        input = torch.zeros(1)
        executorch_model(input)
        self.assertEqual(input, torch.ones(1))

    def test_constant_tagged_tensors(self) -> None:
        class LinearModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(5, 5)

            def forward(self, x):
                return self.linear(x)

        model = to_edge(
            export(LinearModule(), (torch.ones(5, 5),), strict=True)
        ).to_executorch(
            config=ExecutorchBackendConfig(
                external_constants=True,
            )
        )
        emitter_output = model._emitter_output
        # Check that constant_buffer is empty besides the non-constant placeholder 0.
        self.assertEqual(len(emitter_output.program.constant_buffer), 1)
        # Check that constant weights are in the external constant buffer.
        self.assertEqual(len(emitter_output.external_constant_buffer), 2)
        # Setting external_constants=True, saves all constants to the key
        # '_default_external_constant'.
        external_map = emitter_output.external_constant_map[
            "_default_external_constant"
        ]
        self.assertEqual(len(external_map), 2)
        self.assertEqual(external_map["linear.weight"], 0)
        self.assertEqual(external_map["linear.bias"], 1)

    def test_constant_tagged_tensors_custom(self) -> None:
        class LinearModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(5, 5)

            def forward(self, x):
                return self.linear(x)

        model = to_edge(
            export(LinearModule(), (torch.ones(5, 5),), strict=True)
        ).to_executorch(
            config=ExecutorchBackendConfig(
                external_constants=lambda x: (
                    "linear_weight" if "weight" in x.name else None
                ),
            )
        )
        emitter_output = model._emitter_output
        # constant_buffer contains placeholder and linear bias.
        self.assertEqual(len(emitter_output.program.constant_buffer), 2)
        # external constant buffer contains linear weight.
        self.assertEqual(len(emitter_output.external_constant_buffer), 1)
        # The lambda saves all constants to the key 'linear_weight'.
        external_map = emitter_output.external_constant_map["linear_weight"]
        self.assertEqual(len(external_map), 1)
        self.assertEqual(external_map["linear.weight"], 0)

    def _check_external_attribute_keys(self, values, expected_keys) -> None:
        class TensorAttributes(nn.Module):
            def __init__(self, value):
                super().__init__()
                self.a = torch.full((2,), value)
                self.b = torch.tensor([1.0, 2.0])

            def forward(self, x):
                return x * self.a + self.b

        inputs = (torch.tensor([2.0, 3.0]),)
        models = {name: TensorAttributes(value) for name, value in values.items()}
        program = to_edge(
            {name: export(model, inputs, strict=True) for name, model in models.items()}
        ).to_executorch(ExecutorchBackendConfig(external_constants=True))
        self.assertEqual(
            set(
                program._emitter_output.external_constant_map[
                    "_default_external_constant"
                ]
            ),
            expected_keys,
        )
        with tempfile.TemporaryDirectory() as directory:
            program.write_tensor_data_to_file(directory)
            runtime = Runtime.get().load_program(
                program.buffer,
                data_path=Path(directory) / "_default_external_constant.ptd",
            )
            try:
                for name, model in models.items():
                    torch.testing.assert_close(
                        runtime.load_method(name).execute(inputs)[0],
                        model(*inputs),
                        rtol=0,
                        atol=0,
                    )
            finally:
                del runtime

    def test_external_attribute_keys_single_method(self) -> None:
        self._check_external_attribute_keys({"forward": 3.0}, {"a", "b"})

    def test_external_attribute_keys_shared_methods(self) -> None:
        self._check_external_attribute_keys({"decode": 3.0, "prefill": 3.0}, {"a", "b"})

    def test_external_attribute_keys_only_conflicts_are_qualified(self) -> None:
        self._check_external_attribute_keys(
            {"decode": 3.0, "prefill": 4.0}, {"decode/a", "prefill/a", "b"}
        )

    def _check_external_constants_across_methods(self, prefill_value: float) -> None:
        class FoldedWeights(nn.Module):
            def __init__(self, value):
                super().__init__()
                self.register_buffer("weight", torch.full((2,), value))
                self.register_buffer("shared", torch.tensor([3.0, 5.0]))

            def forward(self, x):
                return x * self.shared + self.weight * 2

        inputs = (torch.tensor([2.0, 3.0]),)
        models = {"decode": FoldedWeights(1.0), "prefill": FoldedWeights(prefill_value)}
        methods = {
            name: constant_prop_pass(export(model, inputs, strict=True))
            for name, model in models.items()
        }
        program = to_edge(methods).to_executorch(
            ExecutorchBackendConfig(external_constants=True)
        )
        emitter_output = program._emitter_output
        external_map = emitter_output.external_constant_map[
            "_default_external_constant"
        ]
        constant_names = (
            {"_prop_tensor_constant0"}
            if prefill_value == 1.0
            else {"decode/_prop_tensor_constant0", "prefill/_prop_tensor_constant0"}
        )
        self.assertEqual(set(external_map), {"shared"} | constant_names)
        self.assertEqual(
            len(emitter_output.external_constant_buffer),
            2 if prefill_value == 1.0 else 3,
        )
        self.assertEqual(
            len({external_map[name] for name in constant_names}), len(constant_names)
        )
        with tempfile.TemporaryDirectory() as directory:
            program.write_tensor_data_to_file(directory)
            runtime = Runtime.get().load_program(
                program.buffer,
                data_path=Path(directory) / "_default_external_constant.ptd",
            )
            method = None
            try:
                for name, model in models.items():
                    method = runtime.load_method(name)
                    self.assertIsNotNone(method)
                    torch.testing.assert_close(
                        method.execute(inputs)[0], model(*inputs), rtol=0, atol=0
                    )
            finally:
                del method, runtime

    def test_external_constants_across_methods(self) -> None:
        self._check_external_constants_across_methods(2.0)

    def test_external_constants_shared_data_across_methods(self) -> None:
        self._check_external_constants_across_methods(1.0)

    def _export_external_buffer_methods(
        self, first: torch.Tensor, second: torch.Tensor, external_constants=True
    ) -> ExecutorchProgramManager:
        class Weights(nn.Module):
            def __init__(self, weight):
                super().__init__()
                self.register_buffer("weight", weight)

            def forward(self, x):
                return x + self.weight

        methods = {
            name: export(Weights(weight), (torch.zeros_like(weight),), strict=True)
            for name, weight in (("decode", first), ("prefill", second))
        }
        return to_edge(methods).to_executorch(
            ExecutorchBackendConfig(external_constants=external_constants)
        )

    def test_external_constants_reject_conflicting_data(self) -> None:
        with self.assertRaisesRegex(
            ExportError, "'weight' differs between methods 'decode' and 'prefill'"
        ):
            self._export_external_buffer_methods(torch.zeros(2), torch.ones(2))

    def test_external_constants_reject_conflicting_data_across_tags(self) -> None:
        with self.assertRaisesRegex(
            ExportError, "'weight' differs between methods 'decode' and 'prefill'"
        ):
            self._export_external_buffer_methods(
                torch.zeros(2),
                torch.ones(3),
                external_constants=lambda node: f"weights_{node.meta['spec'].nbytes()}",
            )

    def test_external_constants_reject_conflicting_layouts(self) -> None:
        cases = (
            (torch.zeros(2), torch.zeros(2, dtype=torch.int32)),
            (torch.zeros(2), torch.zeros(1, 2)),
            (
                torch.zeros(1, 2, 2, 2),
                torch.zeros(1, 2, 2, 2).contiguous(memory_format=torch.channels_last),
            ),
        )
        for first, second in cases:
            with self.subTest(dtype=second.dtype, shape=second.shape):
                self.assertEqual(
                    bytes(first.untyped_storage()), bytes(second.untyped_storage())
                )
                with self.assertRaisesRegex(
                    ExportError,
                    "'weight' differs between methods 'decode' and 'prefill'",
                ):
                    self._export_external_buffer_methods(first, second)

    def test_external_constant_names_do_not_alias_model_buffers(self) -> None:
        class FoldedWeights(nn.Module):
            def __init__(self, value, weight):
                super().__init__()
                self.register_buffer("weight", torch.full((2,), weight))
                self.register_buffer(
                    "decode/_prop_tensor_constant0", torch.full((2,), value)
                )

            def forward(self, x):
                return (
                    x * self._buffers["decode/_prop_tensor_constant0"] + self.weight * 2
                )

        inputs = (torch.tensor([2.0, 3.0]),)
        for value in (2.0, 7.0):
            with self.subTest(value=value):
                models = {
                    "decode": FoldedWeights(value, 1.0),
                    "prefill": FoldedWeights(value, 2.0),
                }
                program = to_edge(
                    {
                        name: constant_prop_pass(export(model, inputs, strict=True))
                        for name, model in models.items()
                    }
                ).to_executorch(ExecutorchBackendConfig(external_constants=True))
                external_map = program._emitter_output.external_constant_map[
                    "_default_external_constant"
                ]
                self.assertEqual(
                    set(external_map),
                    {
                        "decode/_prop_tensor_constant0",
                        "decode/_prop_tensor_constant0.1",
                        "prefill/_prop_tensor_constant0",
                    },
                )
                with tempfile.TemporaryDirectory() as directory:
                    program.write_tensor_data_to_file(directory)
                    runtime = Runtime.get().load_program(
                        program.buffer,
                        data_path=Path(directory) / "_default_external_constant.ptd",
                    )
                    try:
                        for name, model in models.items():
                            torch.testing.assert_close(
                                runtime.load_method(name).execute(inputs)[0],
                                model(*inputs),
                                rtol=0,
                                atol=0,
                            )
                    finally:
                        del runtime

    def test_external_data_released_before_directory_cleanup(self) -> None:
        live_objects = weakref.WeakSet()
        load_program = Runtime.load_program
        load_method = RuntimeProgram.load_method
        temporary_directory = tempfile.TemporaryDirectory

        def track_program(runtime, *args, **kwargs):
            loaded = load_program(runtime, *args, **kwargs)
            live_objects.add(loaded)
            return loaded

        def track_method(program, *args, **kwargs):
            loaded = load_method(program, *args, **kwargs)
            if loaded is not None:
                live_objects.add(loaded)
            return loaded

        test_case = self

        class CheckedTemporaryDirectory(temporary_directory):
            def cleanup(self):
                if (Path(self.name) / "_default_external_constant.ptd").is_file():
                    test_case.assertFalse(
                        live_objects,
                        "External programs and methods must be released before PTD cleanup",
                    )
                super().cleanup()

        with (
            patch.object(Runtime, "load_program", track_program),
            patch.object(RuntimeProgram, "load_method", track_method),
            patch.object(tempfile, "TemporaryDirectory", CheckedTemporaryDirectory),
        ):
            for test in (
                self.test_external_attribute_keys_single_method,
                self.test_external_attribute_keys_shared_methods,
                self.test_external_attribute_keys_only_conflicts_are_qualified,
                self.test_external_constants_across_methods,
                self.test_external_constants_shared_data_across_methods,
                self.test_external_constant_names_do_not_alias_model_buffers,
            ):
                with self.subTest(test=test.__name__):
                    test()
        self.assertFalse(live_objects)

    def test_external_constant_names_survive_reemission(self) -> None:
        class FoldedWeights(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("weight", torch.ones(2))

            def forward(self, x):
                return x + self.weight * 2

        program = to_edge(
            constant_prop_pass(export(FoldedWeights(), (torch.zeros(2),), strict=True))
        ).to_executorch(ExecutorchBackendConfig(external_constants=True))
        method = program.exported_program()
        output = emit_program(
            {"decode": method, "prefill": method},
            reserved_external_names={
                "_prop_tensor_constant0",
                "decode/_prop_tensor_constant0",
            },
        )

        def external_names(emitter_output):
            return {
                plan.name: [
                    value.val.extra_tensor_info.fully_qualified_name
                    for value in plan.values
                    if isinstance(value.val, Tensor)
                    and value.val.extra_tensor_info is not None
                    and (
                        value.val.extra_tensor_info.location
                        == schema.TensorDataLocation.EXTERNAL
                    )
                ]
                for plan in emitter_output.program.execution_plan
            }

        expected = {
            "decode": ["decode/_prop_tensor_constant0.1"],
            "prefill": ["prefill/_prop_tensor_constant0"],
        }
        self.assertEqual(external_names(output), expected)
        self.assertEqual(
            set(output.external_constant_map["_default_external_constant"]),
            {name for names in expected.values() for name in names},
        )
        emit_program(method)
        self.assertEqual(external_names(output), expected)
        self.assertEqual(
            external_names(program._emitter_output),
            {"forward": ["_prop_tensor_constant0"]},
        )

    def test_external_constants_reserve_delegate_keys_end_to_end(self) -> None:
        class NamedConstantsBackend(BackendDetails):
            @staticmethod
            def preprocess(edge_program, compile_specs):
                store = NamedDataStore()
                for key, value in (
                    ("_prop_tensor_constant0", 7.0),
                    ("forward/_prop_tensor_constant0", 9.0),
                ):
                    store.add_named_data(
                        key,
                        torch.full((2,), value),
                        external_tag="_default_external_constant",
                    )
                return PreprocessResult(
                    processed_bytes=b"test",
                    data_store_output=store.get_named_data_store_output(),
                )

        class Sin(nn.Module):
            def forward(self, x):
                return torch.sin(x)

        inputs = (torch.zeros(2),)
        lowered = to_backend(
            NamedConstantsBackend.__name__,
            to_edge(export(Sin(), inputs, strict=True)).exported_program(),
            [],
        )

        class Composite(nn.Module):
            def __init__(self):
                super().__init__()
                self.delegate = lowered
                self.register_buffer("weight", torch.ones(2))

            def forward(self, x):
                return self.delegate(x) + self.weight * 2

        program = to_edge(
            constant_prop_pass(export(Composite(), inputs, strict=True))
        ).to_executorch(ExecutorchBackendConfig(external_constants=True))
        expected = {
            "_prop_tensor_constant0": torch.full((2,), 7.0),
            "forward/_prop_tensor_constant0": torch.full((2,), 9.0),
            "forward/_prop_tensor_constant0.1": torch.full((2,), 2.0),
        }
        with tempfile.TemporaryDirectory() as directory:
            program.write_tensor_data_to_file(directory)
            payload = FlatTensorSerializer().deserialize(
                Cord((Path(directory) / "_default_external_constant.ptd").read_bytes())
            )
        self.assertEqual(set(payload.named_data), set(expected))
        for key, tensor in expected.items():
            entry = payload.named_data[key]
            self.assertEqual(
                payload.buffers[entry.buffer_index], bytes(tensor.untyped_storage())
            )

    def _export_external_tensor_methods(self, first, second):
        class TensorAttribute(nn.Module):
            def __init__(self, tensor):
                super().__init__()
                self.weight = tensor

            def forward(self, x):
                return x + self.weight

        methods = {
            name: export(
                TensorAttribute(tensor), (torch.zeros_like(tensor),), strict=True
            )
            for name, tensor in (("decode", first), ("prefill", second))
        }
        return to_edge(methods).to_executorch(
            ExecutorchBackendConfig(external_constants=True)
        )

    def test_external_tensor_constants_equal_bytes_different_layouts(self) -> None:
        cases = (
            (torch.zeros(2), torch.zeros(2, dtype=torch.int32)),
            (torch.zeros(2), torch.zeros(1, 2)),
            (
                torch.zeros(1, 2, 2, 2),
                torch.zeros(1, 2, 2, 2).contiguous(memory_format=torch.channels_last),
            ),
        )
        for first, second in cases:
            with self.subTest(dtype=second.dtype, shape=second.shape):
                program = self._export_external_tensor_methods(first, second)
                output = program._emitter_output
                self.assertEqual(
                    set(output.external_constant_map["_default_external_constant"]),
                    {"decode/weight", "prefill/weight"},
                )
                self.assertEqual(len(output.external_constant_buffer), 1)
                with tempfile.TemporaryDirectory() as directory:
                    program.write_tensor_data_to_file(directory)
                    runtime = Runtime.get().load_program(
                        program.buffer,
                        data_path=Path(directory) / "_default_external_constant.ptd",
                    )
                    for name, tensor in (("decode", first), ("prefill", second)):
                        torch.testing.assert_close(
                            runtime.load_method(name).execute(
                                (torch.zeros_like(tensor),)
                            )[0],
                            tensor,
                            rtol=0,
                            atol=0,
                        )
                    # Windows cannot remove the PTD while the runtime holds it open.
                    del runtime

    def test_external_tensor_constants_compare_raw_bits(self) -> None:
        nan = torch.tensor([float("nan")])
        shared = self._export_external_tensor_methods(nan, nan.clone())._emitter_output
        self.assertEqual(
            set(shared.external_constant_map["_default_external_constant"]), {"weight"}
        )
        signed_zero = self._export_external_tensor_methods(
            torch.tensor([0.0]), torch.tensor([-0.0])
        )._emitter_output
        self.assertEqual(
            set(signed_zero.external_constant_map["_default_external_constant"]),
            {"decode/weight", "prefill/weight"},
        )
        self.assertEqual(len(signed_zero.external_constant_buffer), 2)

    def test_external_tensor_constants_meta_storage_is_rejected(self) -> None:
        program = self._export_external_tensor_methods(torch.ones(2), torch.ones(2))
        mode = FakeTensorMode()
        for name in ("decode", "prefill"):
            fake = mode.from_tensor(torch.ones(2))
            self.assertEqual(fake.device.type, "cpu")
            self.assertEqual(fake.untyped_storage().device.type, "meta")
            program.exported_program(name).constants["weight"] = fake
        with self.assertRaisesRegex(InternalError, "storage is on device 'meta'"):
            emit_program(
                {name: program.exported_program(name) for name in ("decode", "prefill")}
            )

    def test_external_constants_inline_configuration(self) -> None:
        for external_constants in (False, lambda node: None):
            with self.subTest(external_constants=external_constants):
                program = self._export_external_buffer_methods(
                    torch.zeros(2), torch.ones(2), external_constants
                )
                self.assertEqual(program._emitter_output.external_constant_map, {})
                runtime = Runtime.get().load_program(program.buffer)
                for name, expected in (
                    ("decode", torch.zeros(2)),
                    ("prefill", torch.ones(2)),
                ):
                    torch.testing.assert_close(
                        runtime.load_method(name).execute((torch.zeros(2),))[0],
                        expected,
                        rtol=0,
                        atol=0,
                    )

    def test_constant_tagged_tensor_dedup(self) -> None:
        class ConstantModule(nn.Module):
            def __init__(self):
                super().__init__()
                constant = torch.tensor([1.0, 2.0, 3.0])

                # Register the same value with two different names as persistent buffers
                self.register_buffer("c0", constant.clone(), persistent=True)
                self.register_buffer("c1", constant.clone(), persistent=True)

            def forward(self, x):
                return x + self.c0 + self.c1

        model = to_edge(
            export(ConstantModule(), (torch.ones(1, 3),), strict=True)
        ).to_executorch(
            config=ExecutorchBackendConfig(
                external_constants=True,
            )
        )
        emitter_output = model._emitter_output
        # constant_buffer is empty besides the non-constant placeholder 0.
        self.assertEqual(len(emitter_output.program.constant_buffer), 1)
        # only one item in the external constant buffer.
        self.assertEqual(len(emitter_output.external_constant_buffer), 1)
        # Setting external_constants=True, saves all constants to the key
        # '_default_external_constant'.
        external_map = emitter_output.external_constant_map[
            "_default_external_constant"
        ]
        self.assertEqual(len(external_map), 2)
        self.assertEqual(external_map["c0"], 0)
        self.assertEqual(external_map["c1"], 0)

    def test_constant_tagged_tensor_dedup_2(self) -> None:
        class ConstantModule(nn.Module):
            def __init__(self):
                super().__init__()
                constant0_4 = torch.tensor([1.0, 2.0, 3.0])
                constant4_5 = torch.tensor([2.0, 3.0, 4.0])

                # Register the same value with two different names as persistent buffers
                self.register_buffer("c0", constant0_4.clone(), persistent=True)
                self.register_buffer("c1", constant0_4.clone(), persistent=True)
                self.register_buffer("c2", constant0_4.clone(), persistent=True)
                self.register_buffer("c3", constant0_4.clone(), persistent=True)
                self.register_buffer("c4", constant4_5.clone(), persistent=True)
                self.register_buffer("c5", constant4_5.clone(), persistent=True)

            def forward(self, x):
                return x + self.c0 + self.c1 + self.c2 + self.c3 + self.c4 + self.c5

        model = to_edge(
            export(ConstantModule(), (torch.ones(1, 3),), strict=True)
        ).to_executorch(
            config=ExecutorchBackendConfig(
                external_constants=True,
            )
        )
        emitter_output = model._emitter_output
        # constant_buffer is empty besides the non-constant placeholder 0.
        self.assertEqual(len(emitter_output.program.constant_buffer), 1)
        # Two items in the external constant buffer.
        self.assertEqual(len(emitter_output.external_constant_buffer), 2)
        # Setting external_constants=True, saves all constants to the key
        # '_default_external_constant'.
        external_map = emitter_output.external_constant_map[
            "_default_external_constant"
        ]
        self.assertEqual(len(external_map), 6)
        self.assertEqual(external_map["c0"], 0)
        self.assertEqual(external_map["c1"], 0)
        self.assertEqual(external_map["c2"], 0)
        self.assertEqual(external_map["c3"], 0)
        self.assertEqual(external_map["c4"], 1)
        self.assertEqual(external_map["c5"], 1)

    def test_delegate_deduplicate(self) -> None:
        class SharedModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

            def forward(self, x):
                return self.linear(x)

        class Module1(torch.nn.Module):
            def __init__(self, shared_module):
                super().__init__()
                self.shared_module = shared_module

            def forward(self, x):
                return self.shared_module(x)

        class Module2(torch.nn.Module):
            def __init__(self, shared_module):
                super().__init__()
                self.shared_module = shared_module

            def forward(self, x):
                return self.shared_module(x)

        shared_module = SharedModule()
        module_1 = Module1(shared_module)
        module_2 = Module2(shared_module)
        example_inputs = (torch.randn(2, 2),)
        module_1(*example_inputs)
        module_2(*example_inputs)

        ep1 = export(module_1, example_inputs, strict=True)
        ep2 = export(module_2, example_inputs, strict=True)

        edge_program_manager = exir.to_edge(
            {"forward1": ep1, "forward2": ep2},
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )

        edge_program_manager = edge_program_manager.to_backend(
            ExecutorBackendPartitioner()
        ).to_executorch()

        # ExecutorBackend.preprocess() generates a full nested PTE for each
        # delegate subgraph. Device-aware memory planning may produce
        # slightly different buffer layouts across successive calls, so the
        # blobs are no longer guaranteed to be byte-identical.  We therefore
        # only assert that no more than 2 entries exist (one per method).
        self.assertLessEqual(
            len(edge_program_manager.executorch_program.backend_delegate_data), 2
        )

    def test_delegate_deduplicate_with_different_compile_specs(self) -> None:
        class LowerableSubModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.sin(x)

        lowered = LowerableSubModel()
        example_input = (torch.ones(1),)

        lowered_edge = to_edge(export(lowered, example_input))

        from executorch.exir.backend.compile_spec_schema import CompileSpec

        compile_specs1 = [CompileSpec("config", b"fast")]
        compile_specs2 = [CompileSpec("config", b"small")]
        lowered_module1 = to_backend(
            "BackendWithCompilerDemo", lowered_edge.exported_program(), compile_specs1
        )
        lowered_module2 = to_backend(
            "BackendWithCompilerDemo", lowered_edge.exported_program(), compile_specs2
        )

        class CompositeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lowerable1 = lowered_module1
                self.lowerable2 = lowered_module2

            def forward(self, x):
                a = self.lowerable1(x)
                b = self.lowerable2(a)
                return a, b

        composite_model = CompositeModel()
        model_inputs = (torch.ones(1),)
        edge_prog = to_edge(export(composite_model, model_inputs)).to_executorch()

        exported_program = edge_prog.exported_program()
        program = emit_program({"method1": exported_program}, False).program
        self.assertEqual(len(program.execution_plan), 1)

        plan = program.execution_plan[0]
        # Two delegates that point to the same blob.
        self.assertEqual(len(plan.delegates), 2)
        self.assertEqual(plan.delegates[0].processed.index, 0)
        self.assertEqual(plan.delegates[1].processed.index, 0)
        # Compile specs are different.
        self.assertEqual(plan.delegates[0].compile_specs, compile_specs1)
        self.assertEqual(plan.delegates[1].compile_specs, compile_specs2)
        # Only one delegate blob in the backend_delegate_data.
        self.assertEqual(len(program.backend_delegate_data), 1)

    def test_constant_tagged_mutable_tensors(self) -> None:
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(2, 2)

            def forward(self, x):
                return self.linear(x)

        # On device training requires the loss to be embedded in the model (and be the first output).
        # We wrap the original model here and add the loss calculation. This will be the model we export.
        class TrainingNet(nn.Module):
            def __init__(self, net):
                super().__init__()
                self.net = net
                self.loss = nn.CrossEntropyLoss()

            def forward(self, input, label):
                pred = self.net(input)
                return self.loss(pred, label), pred.detach().argmax(dim=1)

        net = TrainingNet(Net())

        # Captures the forward graph. The graph will look similar to the model definition now.
        ep = export(
            net, (torch.randn(1, 2), torch.ones(1, dtype=torch.int64)), strict=True
        )
        # Captures the backward graph. The exported_program now contains the joint forward and backward graph.
        ep = _export_forward_backward(ep)
        # Lower the graph to edge dialect.
        ep = to_edge(ep)
        # Lower the graph to executorch.
        ep = ep.to_executorch(
            config=ExecutorchBackendConfig(external_mutable_weights=True)
        )

        emitter_output = ep._emitter_output
        # Check that constant_buffer is empty besides the non-constant placeholder 0.
        self.assertEqual(len(emitter_output.program.constant_buffer), 1)
        # Check that constant weights are in the external constant buffer.
        self.assertEqual(len(emitter_output.external_constant_buffer), 2)
        # Setting external_mutable_weights=True, saves all constants with an associated gradient to the key
        # '_default_external_constant'.
        external_map = emitter_output.external_constant_map[
            "_default_external_constant"
        ]
        self.assertEqual(external_map["net.linear.weight"], 0)
        self.assertEqual(external_map["net.linear.bias"], 1)

    def test_emit_mutable_buffer_names(self) -> None:
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(2, 2)
                self.register_buffer("buffer", torch.zeros(1, 2))

            def forward(self, x):
                self.buffer.add_(1)
                return self.linear(x) + self.buffer

        net = Net()

        ep = export(net, (torch.randn(1, 2),), strict=True)
        # Lower the graph to edge dialect.
        ep = to_edge(ep)
        # Lower the graph to executorch.
        ep = ep.to_executorch(
            config=ExecutorchBackendConfig(
                emit_mutable_buffer_names=True,
                memory_planning_pass=MemoryPlanningPass(alloc_mutable_buffers=False),
            )
        )
        for val in ep.executorch_program.execution_plan[0].values:
            if isinstance(val, Tensor) and val.extra_tensor_info:
                self.assertEqual(val.extra_tensor_info.fully_qualified_name, "buffer")
                self.assertEqual(val.allocation_info, None)

    def test_emit_mutable_buffer_names_fails(self) -> None:
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(2, 2)
                self.register_buffer("buffer", torch.zeros(1, 2))

            def forward(self, x):
                self.buffer.add_(1)
                return self.linear(x) + self.buffer

        net = Net()

        ep = export(net, (torch.randn(1, 2),), strict=True)
        # Lower the graph to edge dialect.
        ep = to_edge(ep)
        # Lower the graph to executorch.
        # Must emit mutable buffer names if we don't allocate mutable buffers
        with self.assertRaises(InternalError):
            ep.to_executorch(
                config=ExecutorchBackendConfig(
                    emit_mutable_buffer_names=False,
                    memory_planning_pass=MemoryPlanningPass(
                        alloc_mutable_buffers=False
                    ),
                )
            )

    def test_emit_sym_min_max(self) -> None:
        class SymMaxModel(nn.Module):
            def __init__(self, test_min=False):
                super().__init__()
                self.test_min = test_min

            def forward(self, x):
                # Get size of 0th dimension - this creates sym_size op
                batch_size = x.shape[0]
                # Compute max of batch_size and 10 - this should create sym_max op
                if self.test_min:
                    out_size = min(batch_size, 10)
                else:
                    out_size = max(batch_size, 10)
                # Create a 1D tensor of zeros with the computed size
                result = torch.zeros(out_size, dtype=x.dtype, device=x.device)
                return result

        for validate_min in [True, False]:
            model = SymMaxModel(test_min=validate_min)
            test_inputs = [
                torch.randn(5, 3),  # should output zeros(10) for max zeros(5) for min
                torch.randn(15, 3),  # should output zeros(15) for max zeros(10) for min
                torch.randn(10, 3),  # should output zeros(10) for max zeros(10) for min
            ]
            model.eval()
            reference_outputs = []
            with torch.no_grad():
                for _, inp in enumerate(test_inputs):
                    output = model(inp)
                    reference_outputs.append(output)

            batch_dim = Dim("batch", min=1, max=20)
            dynamic_shapes = {"x": {0: batch_dim}}  # 0th dimension is dynamic
            exported_program = torch.export.export(
                model, (test_inputs[0],), dynamic_shapes=dynamic_shapes
            )
            edge_program = to_edge(
                exported_program,
                compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
            )
            et_program = edge_program.to_executorch()
            program_buffer = et_program.buffer
            et_module = _load_for_executorch_from_buffer(program_buffer)
            for _, (inp, expected) in enumerate(zip(test_inputs, reference_outputs)):
                # Execute with ExecuTorch
                et_output = et_module.forward([inp])
                et_result = et_output[0]  # Get first output
                # Compare results
                self.assertTrue(expected.shape == et_result.shape)
                self.assertTrue(torch.allclose(expected, et_result))

    def test_emit_sym_not(self) -> None:
        class SymNotModel(nn.Module):
            def forward(self, x):
                n = x.shape[0]
                flag = n > 5
                neg = torch.sym_not(flag)
                val = torch.sym_float(neg)
                return x + val

        model = SymNotModel()
        model.eval()
        test_inputs = [
            torch.randn(3, 4),  # n<=5: sym_not(False)=True, float(True)=1.0
            torch.randn(8, 4),  # n>5: sym_not(True)=False, float(False)=0.0
        ]
        reference_outputs = []
        with torch.no_grad():
            for inp in test_inputs:
                reference_outputs.append(model(inp))

        batch_dim = Dim("batch", min=1, max=20)
        dynamic_shapes = {"x": {0: batch_dim}}
        exported_program = torch.export.export(
            model, (test_inputs[0],), dynamic_shapes=dynamic_shapes
        )
        sym_not_nodes = [
            n
            for n in exported_program.graph.nodes
            if n.op == "call_function" and n.target is torch.sym_not
        ]
        self.assertGreater(
            len(sym_not_nodes), 0, "sym_not should appear in exported graph"
        )

        edge_program = to_edge(
            exported_program,
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )
        et_program = edge_program.to_executorch()
        program_buffer = et_program.buffer
        et_module = _load_for_executorch_from_buffer(program_buffer)
        for inp, expected in zip(test_inputs, reference_outputs):
            et_output = et_module.forward([inp])
            et_result = et_output[0]
            self.assertTrue(expected.shape == et_result.shape)
            self.assertTrue(torch.allclose(expected, et_result))

    def test_emit_sym_int(self) -> None:
        class SymIntModel(nn.Module):
            def forward(self, x):
                n = x.shape[0]
                f = torch.sym_float(n)
                i = torch.sym_int(f)
                return torch.zeros(i, dtype=x.dtype, device=x.device)

        model = SymIntModel()
        model.eval()
        test_inputs = [
            torch.randn(3, 4),
            torch.randn(8, 4),
        ]
        reference_outputs = []
        with torch.no_grad():
            for inp in test_inputs:
                reference_outputs.append(model(inp))

        batch_dim = Dim("batch", min=1, max=20)
        dynamic_shapes = {"x": {0: batch_dim}}
        exported_program = torch.export.export(
            model, (test_inputs[0],), dynamic_shapes=dynamic_shapes
        )

        edge_program = to_edge(
            exported_program,
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )
        et_program = edge_program.to_executorch()
        program_buffer = et_program.buffer
        et_module = _load_for_executorch_from_buffer(program_buffer)
        for inp, expected in zip(test_inputs, reference_outputs):
            et_output = et_module.forward([inp])
            et_result = et_output[0]
            self.assertTrue(expected.shape == et_result.shape)
            self.assertTrue(torch.allclose(expected, et_result))

    def test_emit_sym_ite(self) -> None:
        class SymIteModel(nn.Module):
            def forward(self, x):
                n = x.shape[0]
                m = x.shape[1]
                cond = n > 5
                val = torch.sym_ite(cond, n, m)
                return torch.zeros(val, dtype=x.dtype, device=x.device)

        model = SymIteModel()
        model.eval()
        test_inputs = [
            torch.randn(3, 6),  # n<=5: ite(False,3,6)=6
            torch.randn(8, 4),  # n>5: ite(True,8,4)=8
        ]
        reference_outputs = []
        with torch.no_grad():
            for inp in test_inputs:
                reference_outputs.append(model(inp))

        batch_dim = Dim("batch", min=1, max=20)
        feat_dim = Dim("feat", min=1, max=20)
        dynamic_shapes = {"x": {0: batch_dim, 1: feat_dim}}
        exported_program = torch.export.export(
            model, (test_inputs[0],), dynamic_shapes=dynamic_shapes
        )

        edge_program = to_edge(exported_program)
        et_program = edge_program.to_executorch()
        program_buffer = et_program.buffer
        et_module = _load_for_executorch_from_buffer(program_buffer)
        for inp, expected in zip(test_inputs, reference_outputs):
            et_output = et_module.forward([inp])
            et_result = et_output[0]
            self.assertTrue(expected.shape == et_result.shape)
            self.assertTrue(torch.allclose(expected, et_result))

    def test_emit_sym_floor(self) -> None:
        class SymFloorModel(nn.Module):
            def forward(self, x):
                return x[: math.floor(x.shape[0] / 3)]

        class SymFloorNegModel(nn.Module):
            def forward(self, x):
                return torch.zeros(
                    -math.floor(-x.shape[0] / 3), x.shape[1], dtype=x.dtype
                )

        batch_dim = Dim("batch", min=6, max=20)
        test_inputs = [torch.randn(n, 4) for n in (6, 8, 9, 10, 11, 13, 20)]
        for label, model in [
            ("positive", SymFloorModel()),
            ("negative", SymFloorNegModel()),
        ]:
            with self.subTest(case=label):
                model.eval()
                with torch.no_grad():
                    reference_outputs = [model(inp) for inp in test_inputs]

                exported_program = torch.export.export(
                    model,
                    (test_inputs[1],),
                    dynamic_shapes={"x": {0: batch_dim}},
                )
                et_program = to_edge(exported_program).to_executorch()
                op_names = [
                    op.name
                    for op in et_program.executorch_program.execution_plan[0].operators
                ]
                self.assertIn("executorch_prim::floor", op_names)

                et_module = _load_for_executorch_from_buffer(et_program.buffer)
                for inp, expected in zip(test_inputs, reference_outputs):
                    et_result = et_module.forward([inp])[0]
                    self.assertEqual(expected.shape, et_result.shape)
                    self.assertTrue(torch.allclose(expected, et_result))

    def test_emit_sym_pow(self) -> None:
        """Verify symbolic pow emission and dynamic runtime execution."""

        class SymPowModel(nn.Module):
            def forward(self, x):
                return x + (x.shape[0] ** 2)

        class SymPowShapeModel(nn.Module):
            def forward(self, x):
                return x.new_zeros(x.shape[0] ** 2)

        class SymPowVariableExpModel(nn.Module):
            def forward(self, x):
                return x + (2 ** x.shape[0])

        class SymPowNegExpModel(nn.Module):
            def forward(self, x):
                return x + (x.shape[0] ** -1)

        batch_dim = Dim("batch", min=1, max=6)
        test_inputs = [torch.randn(n, 4) for n in (4, 3, 1, 5)]
        for label, model in [
            ("const_exp", SymPowModel()),
            ("shape_exp", SymPowShapeModel()),
            ("sym_exp", SymPowVariableExpModel()),
            ("neg_exp", SymPowNegExpModel()),
        ]:
            with self.subTest(case=label):
                model.eval()
                with torch.no_grad():
                    reference_outputs = [model(inp) for inp in test_inputs]
                exported_program = torch.export.export(
                    model,
                    (test_inputs[0],),
                    dynamic_shapes={"x": {0: batch_dim}},
                )
                et_program = to_edge(exported_program).to_executorch()
                op_names = [
                    op.name
                    for op in et_program.executorch_program.execution_plan[0].operators
                ]
                self.assertIn("executorch_prim::pow", op_names)

                et_module = _load_for_executorch_from_buffer(et_program.buffer)
                for inp, expected in zip(test_inputs, reference_outputs):
                    et_result = et_module.forward([inp])[0]
                    self.assertEqual(expected.shape, et_result.shape)
                    self.assertTrue(torch.allclose(expected, et_result))

        # Verify (x.shape[0] - 3) ** -1 fails cleanly at length 3 rather than
        # returning inf.
        class SymPowZeroNegModel(nn.Module):
            def forward(self, x):
                return x + ((x.shape[0] - 3) ** -1)

        neg_model = SymPowZeroNegModel().eval()
        zero_neg_dim = Dim("batch", min=3, max=8)
        exported_zero_neg = torch.export.export(
            neg_model,
            (torch.randn(5, 4),),
            dynamic_shapes={"x": {0: zero_neg_dim}},
        )
        et_zero_neg = to_edge(exported_zero_neg).to_executorch()
        zero_neg_ops = [
            op.name for op in et_zero_neg.executorch_program.execution_plan[0].operators
        ]
        self.assertIn("executorch_prim::pow", zero_neg_ops)
        et_zero_neg_module = _load_for_executorch_from_buffer(et_zero_neg.buffer)
        ok_inp = torch.randn(5, 4)
        self.assertTrue(
            torch.allclose(neg_model(ok_inp), et_zero_neg_module.forward([ok_inp])[0])
        )
        with self.assertRaisesRegex(RuntimeError, "Failed to execute"):
            et_zero_neg_module.forward([torch.randn(3, 4)])

    def test_emit_channels_last_constant(self) -> None:
        """Test that channels-last constant tensors are emitted correctly.

        The dim_order and storage data must be consistent - if storage is in
        channels-last physical layout, dim_order should reflect that, and vice versa.
        """
        import struct

        class ChannelsLastConstant(nn.Module):
            def __init__(self):
                super().__init__()
                # Create a constant tensor with channels-last memory format
                self.constant = (
                    torch.arange(2 * 3 * 4)
                    .reshape(1, 2, 3, 4)
                    .to(torch.float32)
                    .to(memory_format=torch.channels_last)
                )

            def forward(self):
                return self.constant

        model = ChannelsLastConstant()
        eager_out = model()

        program = to_edge(export(model, (), strict=True)).to_executorch()
        # Run the model and verify output matches eager.
        et_module = _load_for_executorch_from_buffer(program.buffer)
        self.assertTrue(torch.allclose(eager_out, et_module()[0]))

        # Verify the dim_order is channels-last.
        exec_plan = program.executorch_program.execution_plan[0]
        output_idx = exec_plan.outputs[0]
        tensor_val = exec_plan.values[output_idx].val
        self.assertIsInstance(tensor_val, Tensor)
        self.assertEqual(list(tensor_val.dim_order), [0, 2, 3, 1])

        # Verify storage is in channels-last (NHWC) physical layout.
        storage_bytes = program.executorch_program.constant_buffer[
            tensor_val.data_buffer_idx
        ].storage
        num_floats = len(storage_bytes) // 4
        storage_values = list(struct.unpack(f"{num_floats}f", storage_bytes))
        expected_nhwc_storage = [
            0,
            12,
            1,
            13,
            2,
            14,
            3,
            15,
            4,
            16,
            5,
            17,
            6,
            18,
            7,
            19,
            8,
            20,
            9,
            21,
            10,
            22,
            11,
            23,
        ]
        self.assertEqual([int(v) for v in storage_values], expected_nhwc_storage)

    def test_emit_custom_dimorder(self) -> None:
        """Test that non-contiguous constant tensors are made contiguous during emit."""
        import struct

        class TransposedConstant(nn.Module):
            def __init__(self):
                super().__init__()
                # Original: shape (2, 16), strides (16, 1), contiguous
                # After transpose: shape (16, 2), strides (1, 16), non-contiguous
                self.constant = torch.arange(32).reshape(2, 16).float().transpose(1, 0)

            def forward(self):
                return self.constant

        model = TransposedConstant()
        eager_out = model()

        # Verify the tensor is not contiguous.
        self.assertFalse(model.constant.is_contiguous())

        program = to_edge(export(model, (), strict=True)).to_executorch()
        # Run the model and verify output matches eager.
        et_module = _load_for_executorch_from_buffer(program.buffer)
        self.assertTrue(torch.allclose(eager_out, et_module()[0]))

        # Check that tensor is now contiguous.
        exec_plan = program.executorch_program.execution_plan[0]
        output_idx = exec_plan.outputs[0]
        tensor_val = exec_plan.values[output_idx].val
        self.assertIsInstance(tensor_val, Tensor)
        self.assertEqual(list(tensor_val.dim_order), [0, 1])

        # Verify storage is contiguous in physical memory.
        storage_bytes = program.executorch_program.constant_buffer[
            tensor_val.data_buffer_idx
        ].storage
        num_floats = len(storage_bytes) // 4
        storage_values = list(struct.unpack(f"{num_floats}f", storage_bytes))

        # The transposed tensor has shape (16, 2), so contiguous storage
        # iterates row by row: [0, 16, 1, 17, 2, 18, ...].
        expected_storage = []
        for i in range(16):
            for j in range(2):
                expected_storage.append(j * 16 + i)
        self.assertEqual([int(v) for v in storage_values], expected_storage)

    def test_constant_prop_pass_folds_without_a_zero_stride(self) -> None:
        class ScaleByBuffer(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("scale", torch.tensor(2.0))

            def forward(self, x):
                # expand(1) of a 0-d tensor has stride (0,), yet PyTorch calls
                # it contiguous.
                return x * self.scale.expand(1)

        class AddStridedWeight(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("weight", torch.randn(48))

            def forward(self, x):
                # Channels-last but for a zero stride on the size-1 batch dim.
                # The folded constant is contiguous, like the input it is added
                # to, so portable add sees one dim order.
                return x + self.weight.as_strided((1, 3, 4, 4), (0, 1, 12, 3))

        for model, x, stride in (
            (ScaleByBuffer(), torch.randn(4), (1,)),
            (AddStridedWeight(), torch.randn(1, 3, 4, 4), (48, 16, 4, 1)),
        ):
            exported = constant_prop_pass(export(model, (x,), strict=True))
            self.assertEqual(
                [t.stride() for t in exported.constants.values()], [stride]
            )

    def test_constant_prop_pass_folds_attention_without_dropout(self) -> None:
        class ConstantAttention(nn.Module):
            def __init__(self, dropout_p, is_causal, heads):
                super().__init__()
                self.tokens = nn.Parameter(torch.randn(1, 4, 8))
                self.dropout_p = dropout_p
                self.is_causal = is_causal
                self.heads = heads

            def forward(self, x):
                # Split into heads, as in multi-head attention.
                t = self.tokens.view(1, 4, self.heads, -1).transpose(1, 2)
                attention = nn.functional.scaled_dot_product_attention(
                    t, t, t, dropout_p=self.dropout_p, is_causal=self.is_causal
                )
                # These views fail if folding makes the tensor in front of the
                # transpose contiguous.
                merged = (t + attention + x).transpose(1, 2).view(1, 4, 8)
                batch = attention.expand(2, 3, 1, -1, -1, -1).transpose(0, 1)
                batch = batch.view(6, *attention.shape)
                # As a constant, this would be channels-last, which does not match x.
                feature_map = attention.permute(0, 3, 2, 1)
                feature_map = feature_map + x.view(feature_map.shape)
                return attention, merged, batch, feature_map

        aten = torch.ops.aten.scaled_dot_product_attention.default
        edge = exir_ops.edge.aten.scaled_dot_product_attention.default
        # torch.export leaves a dropout of 0 out of the call unless is_causal is set.
        for dropout_p, (is_causal, heads), target in itertools.product(
            (0.0, 0.5), ((False, 1), (True, 2)), (aten, edge)
        ):
            with self.subTest(dropout_p=dropout_p, heads=heads, target=target):
                model = ConstantAttention(dropout_p, is_causal, heads)
                x = torch.randn(1, heads, 4, 8 // heads)
                ep = export(model, (x,), strict=True)
                if target is edge:
                    config = EdgeCompileConfig(preserve_ops=[aten])
                    manager = to_edge(ep, compile_config=config)
                    ep = manager.exported_program()
                    ep = constant_prop_pass(ep, _skip_dim_order=False)
                    expand = exir_ops.edge.aten.expand_copy.default
                else:
                    ep = constant_prop_pass(ep)
                    manager = to_edge(ep)
                    expand = torch.ops.aten.expand.default
                targets = [node.target for node in ep.graph.nodes]
                self.assertEqual(targets.count(target), 1 if dropout_p else 0)
                # What is computed from the attention is folded with it.
                self.assertEqual(targets.count(expand), 1 if dropout_p else 0)
                if target is aten:
                    # Before to_edge, the feature map is channels-last and stays.
                    self.assertEqual(targets.count(torch.ops.aten.permute.default), 1)
                if not dropout_p:
                    program = _load_for_executorch_from_buffer(
                        manager.to_executorch().buffer
                    )
                    for actual, expected in zip(program.forward((x,)), model(x)):
                        self.assertTrue(torch.allclose(actual, expected))

    def test_constant_prop_pass_keeps_buffer_reads_of_attention(self) -> None:
        class Decoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.query = nn.Parameter(torch.randn(1, 2, 4, 8))
                self.register_buffer("cache", torch.zeros(1, 2, 4, 8))

            def forward(self, x):
                attention = nn.functional.scaled_dot_product_attention
                text = attention(self.query, self.query, self.query)
                read_by_attention = attention(self.query, self.cache, self.cache)
                return x + read_by_attention, x + self.cache * text

            def fill_cache(self, x):
                self.cache.copy_(x)
                return x + 1

        model, x = Decoder(), torch.randn(1, 2, 4, 8)
        # This program alone does not show that another method writes the cache.
        programs = {"forward": constant_prop_pass(export(model, (x,), strict=True))}
        # Only the attention that reads the cache is left.
        target = torch.ops.aten.scaled_dot_product_attention.default
        graph = programs["forward"].graph
        remaining = graph.find_nodes(op="call_function", target=target)
        self.assertEqual(len(remaining), 1)
        with patch_forward(model, model.fill_cache):
            programs["fill_cache"] = export(model, (x,), strict=True)
        planning = MemoryPlanningPass(share_mutable_buffers=True)
        config = ExecutorchBackendConfig(memory_planning_pass=planning)
        buffer = to_edge(programs).to_executorch(config).buffer
        runtime = Runtime.get().load_program(buffer)
        forward, fill_cache = map(runtime.load_method, ("forward", "fill_cache"))
        fill_cache.execute((x,))
        model.fill_cache(x)
        for actual, expected in zip(forward.execute((x,)), model(x)):
            self.assertTrue(torch.allclose(actual, expected, atol=1e-5))

    def test_emit_user_constants_with_zero_stride(self) -> None:
        def zero_stride(value):
            # expand(1) of a 0-d tensor has stride (0,), yet PyTorch calls it
            # contiguous.
            return torch.tensor(value).expand(1)

        class AddConstants(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(zero_stride(1.0), requires_grad=False)
                self.register_buffer("bias", zero_stride(2.0))
                self.register_buffer("offset", zero_stride(3.0), persistent=False)
                self.shift = zero_stride(4.0)
                # Channels-last, with a zero stride on the size-1 batch dim.
                self.register_buffer(
                    "image",
                    torch.randn(1, 3, 4, 4).as_strided((1, 3, 4, 4), (0, 1, 12, 3)),
                )

            def forward(self, x):
                constants = self.weight + self.bias + self.offset + self.shift
                return x + constants + self.image.contiguous()

        model = AddConstants()
        x = torch.randn(4)
        with self.assertNoLogs(convert_constant_dim_order_pass.logger):
            edge = to_edge(
                export(model, (x,), strict=True),
                constant_methods={"get_scale": zero_stride(5.0)},
            )
        stored_image = edge.exported_program().state_dict["image"]
        self.assertEqual(stored_image.stride(), (48, 1, 12, 3))
        program = edge.to_executorch()

        et_module = _load_for_executorch_from_buffer(program.buffer)
        self.assertTrue(torch.allclose(model(x), et_module((x,))[0]))
        self.assertEqual(et_module.run_method("get_scale", [])[0].tolist(), [5.0])

    def test_emit_user_input_with_zero_stride(self) -> None:
        class Double(nn.Module):
            def forward(self, x):
                return x * 2

        # A zero stride on a size-1 dim, as in an expanded example input. PyTorch
        # still calls it contiguous.
        x = torch.randn(1, 4).as_strided((1, 4), (0, 1))
        program = to_edge(export(Double(), (x,), strict=True)).to_executorch()

        et_module = _load_for_executorch_from_buffer(program.buffer)
        self.assertTrue(torch.allclose(x * 2, et_module((x,))[0]))

    def test_emit_constants_with_size_one_dims(self) -> None:
        def channels_last(*sizes):
            return torch.randn(*sizes).to(memory_format=torch.channels_last)

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                # PyTorch ignores the stride of a size-1 dim, so it calls
                # queries and offset contiguous and frame channels-last, but
                # their strides give other dim orders. image already has a
                # supported one.
                self.queries = nn.Parameter(torch.randn(1, 8, 4).transpose(0, 1))
                self.offset = torch.randn(1, 8, 8).transpose(0, 1)
                self.register_buffer("image", channels_last(2, 1, 4, 4))
                self.register_buffer(
                    "frame", torch.randn(48).as_strided((1, 3, 4, 4), (5, 1, 12, 3))
                )

            def forward(self, keys, x, y):
                return (
                    torch.bmm(self.queries, keys) + self.offset,
                    x + self.image,
                    y + self.frame,
                )

        model = Model()
        inputs = (
            torch.randn(8, 4, 8),
            channels_last(2, 1, 4, 4),
            channels_last(1, 3, 4, 4),
        )
        program = to_edge(export(model, inputs, strict=True)).to_executorch()

        et_module = _load_for_executorch_from_buffer(program.buffer)
        for expected, actual in zip(model(*inputs), et_module(inputs)):
            self.assertTrue(torch.allclose(expected, actual))

    def test_emit_device_info_propagated_to_serialized_tensor(self) -> None:
        """Verify that device info from PropagateDevicePass flows through
        the emitter into ExtraTensorInfo.device_type on serialized tensors."""
        from executorch.exir.backend.test.device_util import DeviceAwarePartitioner

        class Model(torch.nn.Module):
            def forward(self, a, b):
                return torch.add(a, b)

        model = Model()
        inputs = (torch.randn(2, 2), torch.randn(2, 2))

        edge = to_edge(
            export(model, inputs),
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )
        lowered = edge.to_backend(DeviceAwarePartitioner())
        et_prog = lowered.to_executorch()
        program = et_prog._emitter_output.program

        plan = program.execution_plan[0]
        self.assertGreater(len(plan.delegates), 0)

        tensor_values = [v.val for v in plan.values if isinstance(v.val, Tensor)]
        cuda_tensors = [
            t
            for t in tensor_values
            if t.extra_tensor_info is not None
            and t.extra_tensor_info.device_type == schema.DeviceType.CUDA
        ]
        # add(a, b) has 2 delegate inputs + 1 delegate output = 3 CUDA tensors
        self.assertEqual(
            len(cuda_tensors),
            3,
            f"Expected exactly 3 CUDA tensors (2 inputs + 1 output for delegated add), got {len(cuda_tensors)}",
        )
        # Verify device_index is also correctly serialized (cuda:0 → index 0)
        for t in cuda_tensors:
            self.assertEqual(
                t.extra_tensor_info.device_index,
                0,
                "CUDA tensor device_index should be 0 for cuda:0",
            )

    def test_emit_cpu_tensors_no_extra_device_info(self) -> None:
        """When all tensors are on CPU (default), ExtraTensorInfo should NOT be
        created solely for device info — it should remain None for activation tensors.
        """

        class Model(torch.nn.Module):
            def forward(self, a, b):
                return torch.add(a, b)

        model = Model()
        inputs = (torch.randn(2, 2), torch.randn(2, 2))

        edge = to_edge(
            export(model, inputs),
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )
        et_prog = edge.to_executorch()
        program = et_prog._emitter_output.program

        plan = program.execution_plan[0]
        tensor_values = [v.val for v in plan.values if isinstance(v.val, Tensor)]
        non_cpu_tensors = [
            t
            for t in tensor_values
            if t.extra_tensor_info is not None
            and t.extra_tensor_info.device_type is not None
        ]
        self.assertEqual(
            len(non_cpu_tensors),
            0,
            "No tensor should have extra device info when model runs entirely on CPU",
        )

    def test_emit_non_const_buffer_device_populated_for_device_tensors(self) -> None:
        """Verify that non_const_buffer_device is emitted into ExecutionPlan when
        device-aware memory planning is enabled and non-CPU tensors are present."""
        from executorch.exir.backend.test.device_util import DeviceAwarePartitioner

        class Model(torch.nn.Module):
            def forward(self, a, b):
                return torch.add(a, b)

        model = Model()
        inputs = (torch.randn(2, 2), torch.randn(2, 2))

        edge = to_edge(
            export(model, inputs),
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )
        lowered = edge.to_backend(DeviceAwarePartitioner())
        et_prog = lowered.to_executorch(
            config=ExecutorchBackendConfig(enable_non_cpu_memory_planning=True),
        )
        program = et_prog._emitter_output.program

        plan = program.execution_plan[0]
        self.assertIsNotNone(
            plan.non_const_buffer_device,
            "non_const_buffer_device should be set when device tensors are present "
            "and enable_non_cpu_memory_planning is True",
        )
        self.assertGreater(len(plan.non_const_buffer_device), 0)
        for entry in plan.non_const_buffer_device:
            self.assertEqual(entry.device_type, schema.DeviceType.CUDA)
            self.assertEqual(entry.device_index, 0)

    def test_emit_non_const_buffer_device_none_for_cpu_only(self) -> None:
        """When all tensors are on CPU, non_const_buffer_device should be None
        even with enable_non_cpu_memory_planning=True."""

        class Model(torch.nn.Module):
            def forward(self, a, b):
                return torch.add(a, b)

        model = Model()
        inputs = (torch.randn(2, 2), torch.randn(2, 2))

        edge = to_edge(
            export(model, inputs),
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )
        et_prog = edge.to_executorch(
            config=ExecutorchBackendConfig(enable_non_cpu_memory_planning=True),
        )
        program = et_prog._emitter_output.program

        plan = program.execution_plan[0]
        self.assertIsNone(
            plan.non_const_buffer_device,
            "non_const_buffer_device should be None for CPU-only programs",
        )

    def test_emit_non_const_buffer_device_none_when_flag_disabled(self) -> None:
        """Even with device tensors, non_const_buffer_device should be None when
        enable_non_cpu_memory_planning is explicitly disabled."""
        from executorch.exir.backend.test.device_util import DeviceAwarePartitioner

        class Model(torch.nn.Module):
            def forward(self, a, b):
                return torch.add(a, b)

        model = Model()
        inputs = (torch.randn(2, 2), torch.randn(2, 2))

        edge = to_edge(
            export(model, inputs),
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )
        lowered = edge.to_backend(DeviceAwarePartitioner())
        et_prog = lowered.to_executorch(
            config=ExecutorchBackendConfig(enable_non_cpu_memory_planning=False),
        )
        program = et_prog._emitter_output.program

        plan = program.execution_plan[0]
        self.assertIsNone(
            plan.non_const_buffer_device,
            "non_const_buffer_device should be None when "
            "enable_non_cpu_memory_planning is False",
        )
