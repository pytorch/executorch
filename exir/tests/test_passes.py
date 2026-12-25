# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
import copy
import itertools
import os
import tempfile
import unittest
from typing import Callable, List, Optional, Tuple

import executorch.exir as exir

# Import passes
import executorch.exir.memory_planning  # noqa
import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    get_symmetric_quantization_config,
    XNNPACKQuantizer,
)
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer_utils import (
    QuantizationConfig,
)
from executorch.backends.xnnpack.utils.configs import (
    get_xnnpack_executorch_backend_config,
)

from executorch.exir import (
    EdgeCompileConfig,
    EdgeProgramManager,
    ExecutorchBackendConfig,
    memory,
    to_edge,
    to_edge_transform_and_lower,
)
from executorch.exir.backend.test.op_partitioner_demo import AddMulPartitionerDemo
from executorch.exir.dialects._ops import bind_pattern_to_op, ops, ops as exir_ops
from executorch.exir.dialects.edge._ops import EdgeOpOverload
from executorch.exir.emit import emit_program
from executorch.exir.error import InternalError
from executorch.exir.graph_module import get_control_flow_submodules
from executorch.exir.pass_base import ExportPass, PassResult
from executorch.exir.passes import (
    convert_constant_dim_order_pass,
    dead_code_elimination_pass,
    DebugPass,
    HintBasedSymShapeEvalPass,
    MemoryPlanningPass,
    propagate_dynamic_shape,
    RemoveNoopPass,
    ReplaceSymSizeOpPass,
    ToOutVarPass,
)
from executorch.exir.passes.constant_prop_pass import constant_prop_pass
from executorch.exir.passes.cse_pass import CSEPass
from executorch.exir.passes.debug_handle_generator_pass import (
    DebugHandleGeneratorPass,
    generate_missing_debug_handles,
)
from executorch.exir.passes.fold_redundant_qdq_pass import (
    FoldRedundantDequantizeQuantizePass,
)
from executorch.exir.passes.insert_write_back_for_buffers_pass import (
    insert_write_back_for_buffers_pass,
)

from executorch.exir.passes.memory_format_ops_pass import DimOrderOpsRevertPass
from executorch.exir.passes.normalize_view_copy_base_pass import (
    NormalizeViewCopyBasePass,
)
from executorch.exir.passes.remove_graph_asserts_pass import RemoveGraphAssertsPass
from executorch.exir.passes.remove_mixed_type_operators import RemoveMixedTypeOperators
from executorch.exir.passes.replace_edge_with_backend_pass import EdgeToBackendOpsPass
from executorch.exir.passes.replace_view_copy_with_view_pass import (
    ReplaceViewCopyWithViewPass,
)
from executorch.exir.passes.scalar_to_tensor_pass import ScalarToTensorPass
from executorch.exir.passes.spec_prop_pass import SpecPropPass
from executorch.exir.passes.sym_shape_eval_pass import ConstraintBasedSymShapeEvalPass
from executorch.exir.passes.sym_to_tensor_pass import SymToTensorPass
from executorch.exir.program._program import lift_constant_tensor_pass
from executorch.exir.schema import TensorShapeDynamism
from executorch.exir.sym_util import eval_upper_bound
from executorch.exir.tensor import TensorSpec
from executorch.exir.tests.common import register_additional_test_aten_ops
from executorch.exir.tests.control_flow_models import FTCondDeadCode, FTMapBasic
from executorch.exir.tests.models import FeedForwardBlock, MLP, Mul
from executorch.extension.pybindings.portable_lib import (  # @manual
    _load_for_executorch_from_buffer,
)
from functorch.experimental import control_flow

from torch import nn
from torch._prims_common import ELEMENTWISE_TYPE_PROMOTION_KIND

# Import passes
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.export import export
from torch.export.graph_signature import InputKind, InputSpec, TensorArgument
from torch.fx import GraphModule, subgraph_rewriter
from torch.fx.experimental.proxy_tensor import make_fx
from torch.library import impl, Library
from torch.testing import FileCheck
from torch.utils import _pytree as pytree

from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
from torchao.quantization.pt2e.quantizer import QuantizationSpec


# pyre-ignore
def collect_ops(gm: torch.fx.GraphModule):
    """
    Collect all targets for call_function nodes from the graph module recursively.
    """
    ops = set()
    for subgm in gm.modules():
        if not isinstance(subgm, torch.fx.GraphModule):
            continue
        for node in subgm.graph.nodes:
            if node.op == "call_function":
                ops.add(node.target)
    return ops


lib = Library("DO_NOT_USE_TEST_ONLY", "DEF")

lib.define("foo(Tensor self) -> (Tensor, Tensor)")
lib.define("add_relu(Tensor self, Tensor other) -> Tensor")
lib.define("unbacked(Tensor self) -> Tensor")


@impl(lib, "foo", "CompositeExplicitAutograd")
def foo(a: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    return a + 1, None


lib.define(
    "foo.out(Tensor self, *, Tensor(a!) out1, Tensor(b!) out2) -> (Tensor(a!), Tensor(b!))"
)


@impl(lib, "foo.out", "CompositeExplicitAutograd")
def foo_out(
    a: torch.Tensor, out1: torch.Tensor, out2: torch.Tensor
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    return a + 1, None


@impl(lib, "unbacked", "CPU")
def unbacked(a: torch.Tensor) -> torch.Tensor:
    return a[: a[0]]


@torch.library.register_fake(f"{lib.ns}::unbacked")
def meta_unbacked(x):
    ctx = torch._custom_ops.get_ctx()
    out_size = ctx.create_unbacked_symint()
    return x.new_empty(out_size)


lib.define("unbacked.out(Tensor self, *, Tensor(a!) out) -> Tensor(a!)")


@impl(lib, "unbacked.out", "CPU")
def unbacked_out(
    x: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    return out.copy_(x[: x[0]])


# Writes its input in place once to_executorch removes auto_functionalized.
lib.define("scale_in_place(Tensor(a!) self) -> Tensor")
lib.define("scale_in_place.out(Tensor(a!) self, *, Tensor(b!) out) -> Tensor(b!)")


@impl(lib, "scale_in_place", "CompositeExplicitAutograd")
def scale_in_place(a: torch.Tensor) -> torch.Tensor:
    return a.mul_(2).clone()


@impl(lib, "scale_in_place.out", "CompositeExplicitAutograd")
def scale_in_place_out(a: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    return out.copy_(a.mul_(2))


def simple_promote_dtype(
    dtype: torch.dtype, promotion_kind: ELEMENTWISE_TYPE_PROMOTION_KIND
) -> torch.dtype:
    if promotion_kind == ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT:
        return dtype
    if promotion_kind == ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT:
        return dtype if dtype.is_floating_point else torch.float
    else:
        raise Exception(f"Unsupported promotion kind {promotion_kind}")


def count_nodes_with_target_asserting_arguments_have_dtype(
    self, module, target, arg_dtype
) -> int:
    count = 0
    for node in module.graph.nodes:
        if node.op == "call_function" and node.target == target:
            count += 1
            for arg in node.args:
                self.assertEqual(arg.meta["val"].dtype, arg_dtype)
    return count


class TestPasses(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        register_additional_test_aten_ops()

    def test_remove_mixed_type_operators(self) -> None:
        def make_module(fwd: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]):
            class Module(torch.nn.Module):
                def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                    return fwd(x, y)

            return Module

        Add = make_module(lambda x, y: (x + y) + x)
        Sub = make_module(lambda x, y: (x - y) - x)
        Mult = make_module(lambda x, y: x * y)
        Minimum = make_module(torch.minimum)
        DivWithoutMode = make_module(torch.div)
        DivWithNoneMode = make_module(lambda x, y: torch.div(x, y, rounding_mode=None))
        DivWithTruncMode = make_module(
            lambda x, y: torch.div(x, y, rounding_mode="trunc")
        )
        DivWithFloorMode = make_module(
            lambda x, y: torch.div(x, y, rounding_mode="floor")
        )

        for module, op, expected_count, promotion_kind in (
            (
                Add,
                exir_ops.edge.aten.add.Tensor,
                2,
                ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
            ),
            (
                Sub,
                exir_ops.edge.aten.sub.Tensor,
                2,
                ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
            ),
            (
                Mult,
                exir_ops.edge.aten.mul.Tensor,
                1,
                ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
            ),
            (
                Minimum,
                exir_ops.edge.aten.minimum.default,
                1,
                ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
            ),
            (
                DivWithoutMode,
                exir_ops.edge.aten.div.Tensor,
                1,
                ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT,
            ),
            (
                DivWithNoneMode,
                exir_ops.edge.aten.div.Tensor_mode,
                1,
                ELEMENTWISE_TYPE_PROMOTION_KIND.INT_TO_FLOAT,
            ),
            (
                DivWithTruncMode,
                exir_ops.edge.aten.div.Tensor_mode,
                1,
                ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
            ),
            (
                DivWithFloorMode,
                exir_ops.edge.aten.div.Tensor_mode,
                1,
                ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
            ),
        ):
            for second_arg_dtype in (torch.int64, torch.float, torch.double):
                int_tensor = torch.tensor([[1, 2, 3]], dtype=torch.int64)
                float_tensor = torch.tensor([[1.0, 2.0, 3.0]], dtype=second_arg_dtype)
                edge_prog = to_edge(
                    export(module(), (int_tensor, float_tensor), strict=True)
                )

                new_prog = edge_prog.transform([RemoveMixedTypeOperators()])
                new_graph_module = new_prog.exported_program().graph_module
                self.assertIsNotNone(new_graph_module)

                promoted_type = simple_promote_dtype(second_arg_dtype, promotion_kind)
                count = count_nodes_with_target_asserting_arguments_have_dtype(
                    self, new_graph_module, op, promoted_type
                )
                self.assertEqual(count, expected_count)

    def test_remove_noop_pass(self) -> None:
        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.to(dtype=torch.float32)

        foo = Foo()

        # Turn off functionalization so that we can get the actual to.dtype op
        edge_prog = to_edge(
            export(foo, (torch.ones(1, dtype=torch.float32),), strict=True)
        )
        edge_prog = edge_prog.transform([RemoveNoopPass()])
        self.assertIsNotNone(edge_prog.exported_program().graph_module)
        new_graph_module = edge_prog.exported_program().graph_module
        for node in new_graph_module.graph.nodes:
            if node.op == "call_function":
                self.assertNotEqual(node.target, torch.ops.aten.to.dtype)

    def test_redundant_copy_removal(self) -> None:
        class IndexUpdate(torch.nn.Module):
            def forward(self, x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
                x.index_copy_(0, index, torch.ones(1, x.shape[1]))
                return x + 1

        class CopyOfAnotherUpdate(torch.nn.Module):
            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                y.copy_(x.index_put((torch.tensor([1]),), torch.ones(x.shape[1])))
                return y + 1

        class PlainCopy(torch.nn.Module):
            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                x.copy_(y)
                return x + 1

        class CastingCopy(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                y = torch.empty(x.shape, dtype=torch.float64)
                y.copy_(x)
                return y + 1

        def count(
            module: torch.nn.Module, inputs: tuple, op: str, dynamic_shapes=None
        ) -> int:
            # Functionalization turns copy_ into copy, which RemoveNoopPass sees
            # while to_edge_transform_and_lower decomposes.
            gm = (
                to_edge_transform_and_lower(
                    export(module, inputs, dynamic_shapes=dynamic_shapes, strict=True)
                )
                .exported_program()
                .graph_module
            )
            return sum(
                n.op == "call_function" and n.name.startswith(op)
                for n in gm.graph.nodes
            )

        x = torch.randn(3, 4)
        index = torch.tensor([1])
        self.assertEqual(count(IndexUpdate(), (x, index), "aten_copy_default"), 0)
        rows = torch.export.Dim("rows", min=2)
        self.assertEqual(
            count(
                IndexUpdate(),
                (x, index),
                "aten_copy_default",
                dynamic_shapes={"x": {0: rows}, "index": None},
            ),
            0,
        )
        # Only the copy of an index update back into its own input is known to be
        # a no-op: the copy into y and its write-back both stay.
        self.assertEqual(
            count(CopyOfAnotherUpdate(), (x, x.clone()), "aten_copy_default"), 2
        )
        self.assertEqual(count(PlainCopy(), (x, x.clone()), "aten_copy_default"), 2)
        self.assertEqual(count(CastingCopy(), (x,), "aten_copy_default"), 1)

    def test_redundant_slice_copy_removal(self) -> None:
        class FooWithNoSlice(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x[:, :, :]

        foo_with_no_slice = FooWithNoSlice()

        class FooWithOneSlice(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x[:1, :, :]

        foo_with_one_slice = FooWithOneSlice()

        class FooWithAllSlices(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x[:1, :2, 2:4]

        foo_with_all_slices = FooWithAllSlices()

        # Turn off functionalization so that we can get the actual to.dtype op
        x = torch.ones((3, 8, 8))
        prog = to_edge(export(foo_with_no_slice, (x,), strict=True))
        prog = prog.transform([RemoveNoopPass()])
        new_graph_module = prog.exported_program().graph_module
        FileCheck().check_count(
            "executorch_exir_dialects_edge__ops_aten_slice_copy_Tensor", 0, exactly=True
        ).run(new_graph_module.code)

        prog = to_edge(export(foo_with_one_slice, (x,), strict=True))
        prog = prog.transform([RemoveNoopPass()])
        new_graph_module = prog.exported_program().graph_module
        FileCheck().check_count(
            "executorch_exir_dialects_edge__ops_aten_slice_copy_Tensor", 1, exactly=True
        ).run(new_graph_module.code)

        prog = to_edge(export(foo_with_all_slices, (x,), strict=True))
        prog = prog.transform([RemoveNoopPass()])
        new_graph_module = prog.exported_program().graph_module
        FileCheck().check_count(
            "executorch_exir_dialects_edge__ops_aten_slice_copy_Tensor", 3, exactly=True
        ).run(new_graph_module.code)

    def test_compile_to_edge(self) -> None:
        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x * 2

        f = Foo()

        x = (torch.randn(2, 3),)

        to_edge(export(f, x, strict=True)).exported_program().graph_module
        # TODO(angelayi): Add a utility function that verifies a model is in
        # the edge dialect

    def test_to_out_variant_none_output(self) -> None:
        class CompositeModel(torch.nn.Module):
            def __init__(self, _weight):
                super().__init__()
                self.weight = _weight
                self.lstm = torch.nn.LSTM(
                    input_size=32,
                    hidden_size=32,
                    num_layers=1,
                )

            def forward(self, x_raw, h, c):
                output, (hn, cn) = self.lstm(x_raw, (h, c))
                return output

        # Prepare input and trace it
        input_x = torch.ones([1, 32])
        input_h = torch.ones([1, 32])
        input_c = torch.ones([1, 32])
        inputs = (input_x, input_h, input_c)

        composite_m = CompositeModel(3)

        edge_prog = to_edge(
            export(composite_m, inputs, strict=True),
            # torch._ops.aten.t.default
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )

        new_prog = edge_prog.transform([SpecPropPass()])

        new_gm_res = ToOutVarPass()(new_prog.exported_program().graph_module)
        self.assertIsNotNone(new_gm_res)
        new_gm = new_gm_res.graph_module
        for node in new_gm.graph.nodes:
            if node.op == "call_function" and node.target in [
                torch.ops.DO_NOT_USE_TEST_ONLY.foo.out,
                torch.ops.my_awesome_3rdparty_ns.awesome_op.out,
            ]:
                self.assertEqual(len(node.kwargs), 2)
                out1_node = node.kwargs["out1"]
                self.assertEqual(out1_node.op, "call_function")
                self.assertIs(out1_node.target, memory.alloc)
                self.assertIs(node.kwargs["out2"], None)

        new_gm_res = MemoryPlanningPass()(new_gm)
        self.assertIsNotNone(new_gm_res)
        new_gm = new_gm_res.graph_module
        new_prog.exported_program().graph_module.graph = new_gm.graph
        emit_program(new_prog.exported_program())

    def test_to_out_variant_singleon_tensor_list(self) -> None:
        class MyModel(nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.split(x, 10)

            def get_random_inputs(self):
                return (torch.randn(10),)

        model = MyModel()
        inputs = model.get_random_inputs()
        prog = to_edge(
            export(model, inputs, strict=True),
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )  # TODO(larryliu): fix split_copy
        new_gm_res = ToOutVarPass()(prog.exported_program().graph_module)
        self.assertIsNotNone(new_gm_res)
        new_gm = new_gm_res.graph_module

        for nd in new_gm.graph.nodes:
            if nd.target is exir_ops.edge.aten.split_copy.Tensor_out:
                break

        val = nd.meta["val"]

        # We must return a spec which is a list of a signle TensorSpec item.
        # Returning the TensorSpec item directly cause future getitem op fails.
        self.assertTrue(isinstance(val, (tuple, list)))
        self.assertEqual(1, len(val))

    def test_to_out_variant_multiple_out(self) -> None:
        class MyModel(nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.topk(x, 5)

            def get_random_inputs(self):
                return (torch.randn(10),)

        model = MyModel()
        inputs = model.get_random_inputs()
        prog = to_edge(
            export(model, inputs, strict=True),
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )  # TODO(larryliu): fix topk
        new_gm_res = ToOutVarPass()(prog.exported_program().graph_module)
        self.assertIsNotNone(new_gm_res)
        new_gm = new_gm_res.graph_module

        for nd in new_gm.graph.nodes:
            if nd.target is torch.ops.aten.topk.values:
                break

        val = nd.meta["val"]

        # We must return a spec which is a list of a signle TensorSpec item.
        # Returning the TensorSpec item directly cause future getitem op fails.
        self.assertTrue(isinstance(val, (tuple, list)))
        self.assertEqual(2, len(val))

    def test_to_out_variant_to_copy(self) -> None:
        class Module(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return x.to(torch.int32)

        model = Module()

        inputs = torch.tensor(1.0, dtype=torch.float)
        model_res = model(inputs)

        edge_dialect = to_edge(export(model, (inputs,), strict=True))
        edge_res = edge_dialect.exported_program().module()(inputs)
        self.assertTrue(torch.allclose(model_res, edge_res))

    def test_export_pass(self) -> None:
        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
                y = torch.cat([x, x])
                return torch.ops.aten.tensor_split.sections(y, 2)

        f = Foo()

        class NullPass(ExportPass):
            pass

        prog = to_edge(
            export(f, (torch.ones(3, 2),), strict=True),
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )  # TODO(larryliu): fix cat
        new_prog = prog.transform([NullPass()])
        new_nodes = new_prog.exported_program().graph_module.graph.nodes
        for node in new_nodes:
            if node.op != "call_function":
                continue
            self.assertTrue(hasattr(node, "stack_trace"))
            self.assertIsNotNone(node.stack_trace)

        old_nodes = prog.exported_program().graph_module.graph.nodes
        self.assertEqual(len(new_nodes), len(old_nodes))
        for new_node, old_node in zip(new_nodes, old_nodes):
            self.assertEqual(new_node.op, old_node.op)
            self.assertEqual(new_node.target, old_node.target)

    def test_export_pass_pt2(self) -> None:
        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
                y = torch.cat([x, x])
                return torch.ops.aten.tensor_split.sections(y, 2)

        f = Foo()

        class NullPass(ExportPass):
            pass

        prog = to_edge(
            export(f, (torch.ones(3, 2),), strict=True),
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )
        new_prog = prog.transform([NullPass()])
        new_nodes = new_prog.exported_program().graph_module.graph.nodes
        for node in new_nodes:
            if node.op != "call_function":
                continue
            self.assertTrue(hasattr(node, "stack_trace"))
            self.assertIsNotNone(node.stack_trace)

        old_nodes = prog.exported_program().graph_module.graph.nodes
        self.assertEqual(len(new_nodes), len(old_nodes))
        for new_node, old_node in zip(new_nodes, old_nodes):
            self.assertEqual(new_node.op, old_node.op)
            self.assertEqual(new_node.target, old_node.target)

    def test_export_pass_preserves_graph_module_meta(self) -> None:
        """ExportPass should preserve GraphModule-level meta through re-tracing."""

        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + 1

        class NullPass(ExportPass):
            pass

        prog = to_edge(
            export(Foo(), (torch.ones(3, 2),), strict=True),
        )
        # Set custom metadata on the graph module before the pass.
        prog.exported_program().graph_module.meta["custom"] = {
            "test_key": "test_value",
            "nested": {"a": 1},
        }

        new_prog = prog.transform([NullPass()])
        new_meta = new_prog.exported_program().graph_module.meta

        self.assertIn("custom", new_meta)
        self.assertEqual(new_meta["custom"]["test_key"], "test_value")
        self.assertEqual(new_meta["custom"]["nested"]["a"], 1)

    def test_export_scalar_to_tensor_pass(self) -> None:
        # Build a graph with a scalar argument where schema expects tensor
        graph = torch.fx.Graph()
        test_input = torch.randn(
            1,
        )
        with FakeTensorMode() as fake_mode:
            fake_input = fake_mode.from_tensor(test_input)
            x = graph.placeholder("x")
            x.meta["val"] = fake_input

        # Pass 3.14 as scalar - this should be converted to tensor by the pass
        mul_node = graph.call_function(
            torch.ops.aten.mul.Tensor,
            args=(x, 3.14),
        )
        graph.output(mul_node)

        gm = torch.fx.GraphModule(torch.nn.Module(), graph)
        original_output = gm(test_input)

        result = ScalarToTensorPass()(gm)
        new_gm = result.graph_module
        self.assertTrue(result.modified)
        # All scalars should be tensors by this point, so running a second time should not modify
        self.assertFalse(ScalarToTensorPass()(new_gm).modified)

        # All scalars should be converted into nodes
        for node in new_gm.graph.nodes:
            if node.op == "call_function":
                for arg in node.args:
                    self.assertTrue(isinstance(arg, torch.fx.Node))

        new_output = new_gm(test_input)
        self.assertTrue(torch.equal(original_output, new_output))

    def test_scalar_to_tensor_pass_keeps_float64_scalars(self) -> None:
        class ScalarOps(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return (x * 0.1 + 0.3) / 0.7

        x = torch.tensor([1.0, 3.0, -7.0, 123456.789], dtype=torch.float64)
        edge = to_edge(export(ScalarOps(), (x,), strict=True))
        edge = edge.transform([ScalarToTensorPass(), RemoveMixedTypeOperators()])

        self.assertTrue(
            torch.equal(edge.exported_program().module()(x), ScalarOps()(x))
        )

    def test_remove_mixed_types_symfloats(self) -> None:
        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.nn.functional.interpolate(
                    x,
                    size=(x.shape[2] * 2, x.shape[3] * 3),
                    mode="bilinear",
                    align_corners=False,
                    antialias=False,
                )

        f = Foo()

        example_inputs = (torch.randn(2, 3, 4, 5),)

        gm = to_edge(export(f, example_inputs, strict=True))
        new_gm = gm.transform(
            [ReplaceSymSizeOpPass(), ScalarToTensorPass(), RemoveMixedTypeOperators()]
        )
        self.assertIsNotNone(new_gm.exported_program().graph_module)

        self.assertTrue(
            torch.allclose(
                gm.exported_program().module()(*example_inputs),
                new_gm.exported_program().module()(*example_inputs),
            )
        )

    def test_spec_prop_pass(self) -> None:
        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + x

        f = Foo()

        gm = (
            to_edge(export(f, (torch.ones(3, 2),), strict=True))
            .exported_program()
            .graph_module
        )
        new_gm = SpecPropPass()(gm)
        self.assertIsNotNone(new_gm)
        new_nodes = new_gm.graph_module.graph.nodes
        counter = 0
        for node in new_nodes:
            if node.op != "output":
                continue
            counter += 1
            self.assertIs(node.meta["spec"][0], node.args[0][0].meta["spec"])

        self.assertEqual(counter, 1)

    def test_spec_prop_pass_tuple_output(self) -> None:
        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor]:
                return (x + x,)

        f = Foo()

        gm = (
            to_edge(export(f, (torch.ones(3, 2),), strict=True))
            .exported_program()
            .graph_module
        )
        new_gm = SpecPropPass()(gm)
        self.assertIsNotNone(new_gm)
        new_nodes = new_gm.graph_module.graph.nodes
        counter = 0
        for node in new_nodes:
            if node.op != "output":
                continue
            counter += 1
            self.assertIs(node.meta["spec"][0], node.args[0][0].meta["spec"])

        self.assertEqual(counter, 1)

    def test_spec_prop_pass_unbacked_symint(self) -> None:
        # Verify that the spec prop pass picks up on guards for
        # unbacked symints.
        class Unbacked(torch.nn.Module):
            def forward(self, x):
                output = torch.ops.DO_NOT_USE_TEST_ONLY.unbacked(x)
                torch._constrain_as_size(output.shape[0], max=10)
                return output

        model = Unbacked()
        gm = (
            to_edge(export(model, (torch.LongTensor([5, 4, 3, 2, 1, 0, 1, 2]),)))
            .exported_program()
            .graph_module
        )
        new_gm = SpecPropPass()(gm)
        self.assertIsNotNone(new_gm)

        # Check the spec for the custom op node. It should have a max size of 10.
        op_node = next(
            n
            for n in new_gm.graph_module.graph.nodes
            if n.target == exir_ops.edge.DO_NOT_USE_TEST_ONLY.unbacked.default
        )
        self.assertIsNotNone(op_node)

        spec: TensorSpec = op_node.meta["spec"]
        self.assertEqual(len(spec.shape), 1)  # Should be rank 1
        upper_bound = eval_upper_bound(spec.shape[0])
        self.assertEqual(upper_bound, 10)  # Should be a concrete value

    def test_spec_prop_pass_cond(self) -> None:
        class ModelWithCond(torch.nn.Module):
            def true_fn(self, val):
                return val * 2

            def false_fn(self, val):
                return val + 1

            def forward(self, x):
                return torch.cond(x[0] > 0, self.true_fn, self.false_fn, [x])

        model = ModelWithCond()
        inputs = (torch.ones(10),)
        dynamic_shapes = {"x": {0: torch.export.Dim("x", min=1, max=20)}}

        # Run the spec prop pass and sanity check the spec on the cond.
        edge_program = to_edge(export(model, inputs, dynamic_shapes=dynamic_shapes))
        gm = edge_program.exported_program().graph_module
        new_gm = SpecPropPass()(gm)
        self.assertIsNotNone(new_gm)

        # Check the spec for the cond node. It should have a max size of 20 (matching the dynamic shape upper bound).
        cond_node = next(
            n
            for n in new_gm.graph_module.graph.nodes
            if hasattr(n.target, "name") and n.target.name() == "cond"
        )
        self.assertIsNotNone(cond_node)

        # Spec for the cond node should be a single-element tuple
        spec: tuple[TensorSpec] = cond_node.meta["spec"]
        self.assertTrue(isinstance(spec, tuple))
        self.assertEqual(len(spec), 1)

        self.assertEqual(len(spec[0].shape), 1)  # Should be rank 1
        upper_bound = eval_upper_bound(spec[0].shape[0])
        self.assertEqual(upper_bound, 20)  # Should match dynamic shape bound

    def test_spec_prop_pass_while(self) -> None:
        class ModelWithWhile(torch.nn.Module):
            def forward(self, i):
                def loop_cond(i, acc):
                    return i[0] > 0

                def loop_body(i, acc):
                    return i - 1, acc + i

                _, acc = torch._higher_order_ops.while_loop(
                    loop_cond, loop_body, (i, torch.zeros(10))
                )
                return acc

        model = ModelWithWhile()
        inputs = (torch.Tensor([5]),)

        # Run the spec prop pass and sanity check the spec on the while.
        edge_program = to_edge(export(model, inputs))
        gm = edge_program.exported_program().graph_module
        new_gm = SpecPropPass()(gm)
        self.assertIsNotNone(new_gm)

        # Check the spec for the while node. It should have a max size of 10 (matching the torch.zeros(10) in the model).
        while_node = next(
            n
            for n in new_gm.graph_module.graph.nodes
            if hasattr(n.target, "name") and n.target.name() == "while_loop"
        )
        self.assertIsNotNone(while_node)

        # Spec for the while node should be a two-element tuple
        spec: tuple[TensorSpec] = while_node.meta["spec"]
        self.assertTrue(isinstance(spec, tuple))
        self.assertEqual(len(spec), 2)

        self.assertEqual(len(spec[1].shape), 1)  # Should be rank 1
        upper_bound = eval_upper_bound(spec[1].shape[0])
        self.assertEqual(upper_bound, 10)

    def test_spec_prop_pass_scan(self) -> None:
        from torch._higher_order_ops.scan import scan

        class ModelWithScan(torch.nn.Module):
            def forward(self, xs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                def combine_fn(carry, x):
                    new_carry = carry + x
                    return new_carry, new_carry.clone()

                init = torch.zeros_like(xs[0])
                return scan(combine_fn, init, xs)

        model = ModelWithScan()
        inputs = (torch.arange(15).float().reshape(5, 3),)

        # Run the spec prop pass and sanity check the spec on the scan.
        edge_program = to_edge(
            export(model, inputs, strict=True),
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )
        gm = edge_program.exported_program().graph_module
        new_gm = SpecPropPass()(gm)
        self.assertIsNotNone(new_gm)

        # Check the spec for the scan node.
        scan_node = next(
            n
            for n in new_gm.graph_module.graph.nodes
            if hasattr(n.target, "name") and n.target.name() == "scan"
        )
        self.assertIsNotNone(scan_node)

        # Spec for the scan node should be a two-element tuple (carry, stacked_outputs)
        spec: Tuple[TensorSpec, TensorSpec] = scan_node.meta["spec"]
        self.assertTrue(isinstance(spec, tuple))
        self.assertEqual(len(spec), 2)

        # Carry should have shape [3] (same as xs[0])
        self.assertEqual(list(spec[0].shape), [3])
        # Stacked outputs should have shape [5, 3] (same as xs)
        self.assertEqual(list(spec[1].shape), [5, 3])

    def test_spec_prop_pass_scan_dynamic_shape(self) -> None:
        from torch._higher_order_ops.scan import scan

        class ModelWithScan(torch.nn.Module):
            def forward(self, xs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                def combine_fn(carry, x):
                    new_carry = carry + x
                    return new_carry, new_carry.clone()

                init = torch.zeros_like(xs[0])
                return scan(combine_fn, init, xs)

        model = ModelWithScan()
        inputs = (torch.arange(15).float().reshape(5, 3),)
        dynamic_shapes = {"xs": {0: torch.export.Dim("seq_len", min=1, max=20)}}

        # First verify that export preserves symbolic shapes
        exported = export(model, inputs, dynamic_shapes=dynamic_shapes, strict=True)
        scan_node_after_export = next(
            n
            for n in exported.graph.nodes
            if hasattr(n.target, "name") and n.target.name() == "scan"
        )
        val_after_export = scan_node_after_export.meta.get("val")
        self.assertIsNotNone(val_after_export)
        # After export, the stacked output should have a symbolic first dimension
        self.assertIsInstance(val_after_export[1].shape[0], torch.SymInt)

        # Run the spec prop pass and sanity check the spec on the scan.
        edge_program = to_edge(
            exported,
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )
        gm = edge_program.exported_program().graph_module
        new_gm = SpecPropPass()(gm)
        self.assertIsNotNone(new_gm)

        # Check the spec for the scan node.
        scan_node = next(
            n
            for n in new_gm.graph_module.graph.nodes
            if hasattr(n.target, "name") and n.target.name() == "scan"
        )
        self.assertIsNotNone(scan_node)

        # Spec for the scan node should be a two-element tuple (carry, stacked_outputs)
        spec: Tuple[TensorSpec, TensorSpec] = scan_node.meta["spec"]
        self.assertTrue(isinstance(spec, tuple))
        self.assertEqual(len(spec), 2)

        # Carry should have static shape [3]
        self.assertEqual(list(spec[0].shape), [3])
        self.assertEqual(spec[0].shape_dynamism, TensorShapeDynamism.STATIC)

        # Stacked outputs should have dynamic first dimension with upper bound 20
        self.assertEqual(len(spec[1].shape), 2)
        upper_bound = eval_upper_bound(spec[1].shape[0])
        self.assertEqual(upper_bound, 20)
        self.assertEqual(spec[1].shape_dynamism, TensorShapeDynamism.DYNAMIC_BOUND)
        self.assertEqual(spec[1].shape[1], 3)  # Second dim is static

    def test_eval_upper_bound_int_oo_falls_back_to_hint(self) -> None:
        """When bound_sympy returns int_oo (no finite upper bound from
        constraints), eval_upper_bound should fall back to the trace hint
        for backed symbols rather than returning int_oo."""

        class SimpleModel(torch.nn.Module):
            def forward(self, x):
                return x + 1

        m = SimpleModel()
        dim0 = torch.export.Dim("batch", min=1)
        ep = export(
            m,
            (torch.randn(4, 8),),
            dynamic_shapes={"x": {0: dim0}},
        )
        edge = to_edge(ep)

        gm = edge.exported_program().graph_module
        x_node = next(
            n for n in gm.graph.nodes if n.op == "placeholder" and n.name == "x"
        )
        sym_dim = x_node.meta["val"].shape[0]
        self.assertIsInstance(sym_dim, torch.SymInt)

        try:
            from torch.utils._sympy.numbers import int_oo
        except ImportError:
            self.skipTest("int_oo not available in this torch version")
        from torch.utils._sympy.value_ranges import bound_sympy

        raw_upper = bound_sympy(
            sym_dim.node.expr, sym_dim.node.shape_env.var_to_range
        ).upper
        self.assertIs(raw_upper, int_oo)

        self.assertEqual(eval_upper_bound(sym_dim), 4)

        et = edge.to_executorch()
        self.assertIsNotNone(et)

    def test_unbacked_upper_bound(self) -> None:
        """A size with no upper bound that depends on data-dependent values
        (u0 // u1) can only be memory planned when
        ConstraintBasedSymShapeEvalPass(unbacked_upper_bound=...) gives one, and
        that bound applies to the size itself, not to the symbols in it."""

        class M(torch.nn.Module):
            def forward(self, x, total, block):
                n, d = total.item(), block.item()
                torch._check(n >= 0)
                torch._check(d >= 1)
                return torch.zeros(n // d, x.shape[-1]) + x[:1]

        inputs = (torch.randn(4, 8), torch.tensor(12), torch.tensor(4))

        # Without the option, there is still no upper bound to plan with.
        with self.assertRaisesRegex(RuntimeError, "finite upper bound"):
            to_edge(export(M(), inputs)).to_executorch()

        def lower(model, inputs, bound=1024):
            return to_edge(export(model, inputs)).to_executorch(
                ExecutorchBackendConfig(
                    sym_shape_eval_pass=ConstraintBasedSymShapeEvalPass(
                        unbacked_upper_bound=bound
                    )
                )
            )

        et = lower(M(), inputs)
        output_spec = (
            next(n for n in et.exported_program().graph.nodes if n.op == "output")
            .args[0][0]
            .meta["spec"]
        )
        self.assertEqual(list(output_spec.shape), [1024, 8])

        program = _load_for_executorch_from_buffer(et.buffer)
        for total, block in ((12, 4), (40, 3), (0, 5), (1024, 1)):
            args = (torch.randn(4, 8), torch.tensor(total), torch.tensor(block))
            expected = M()(*args)
            actual = program.forward(args)[0]
            self.assertEqual(actual.shape, expected.shape)
            self.assertTrue(torch.allclose(actual, expected))
        # One row past the bound fails at runtime instead of overflowing.
        with self.assertRaises(RuntimeError):
            program.forward((torch.randn(4, 8), torch.tensor(1025), torch.tensor(1)))

        # A divisor only checked to be >= 0 still has no interval bound.
        class NonNegativeDivisor(torch.nn.Module):
            def forward(self, total, block):
                n, d = total.item(), block.item()
                torch._check(n >= 0)
                torch._check(d >= 0)
                return torch.zeros(n // d)

        et = lower(NonNegativeDivisor(), (torch.tensor(12), torch.tensor(4)))
        self.assertIsNotNone(et.buffer)

        # Sizes that already have a bound keep it, and a product of unbacked
        # sizes is bounded as a whole, not per factor.
        class Others(torch.nn.Module):
            def forward(self, a, b):
                n, m = a.item(), b.item()
                torch._check(n >= 0)
                torch._check(m >= 0)
                return torch.zeros(torch.sym_min(n, 4096)), torch.zeros(n * m)

        et = lower(Others(), (torch.tensor(3), torch.tensor(5)))
        outputs = next(
            n for n in et.exported_program().graph.nodes if n.op == "output"
        ).args[0]
        self.assertEqual(
            [list(o.meta["spec"].shape) for o in outputs], [[4096], [1024]]
        )

        # A size whose lower bound is above the bound is an error, not a
        # silently fixed size.
        class LargeMinimum(torch.nn.Module):
            def forward(self, a):
                n = a.item()
                torch._check(n >= 2048)
                return torch.zeros(n)

        with self.assertRaisesRegex(ValueError, "unbacked_upper_bound"):
            lower(LargeMinimum(), (torch.tensor(4096),))

    def test_compile_fix_broken_ops(self) -> None:
        class ExportableLoop(nn.Module):
            def __init__(self, hidden_size, out_channels):
                super().__init__()
                self.hidden_size = hidden_size
                self.B = nn.Parameter(torch.randn(hidden_size, 1))  # (H, in_channels)
                self.C = nn.Parameter(
                    torch.randn(out_channels, hidden_size)
                )  # (C_out, H)
                A = torch.randn(2, hidden_size)
                self.A_real = nn.Parameter(A[0].clone())
                self.A_imag = nn.Parameter(A[1].clone())

            def update_state(self, h, x_t):
                # h: [B, 2, H], x_t: [B, H]
                hr, hi = h[:, 0, :], h[:, 1, :]  # [B, H]
                hrn = hr * self.A_real - hi * self.A_imag + x_t  # [B, H]
                hin = hi * self.A_real + hr * self.A_imag  # [B, H]
                hn = torch.stack([hrn, hin], dim=1)  # [B, 2, H]
                return hn, hrn

            def forward(self, u):
                # u: [B, 1, T]
                x = torch.matmul(self.B, u)  # (B, H, T)
                B, H, T = x.shape

                h = torch.zeros(B, 2, H, device=x.device, dtype=x.dtype)  # [B, 2, H]
                h_accum = torch.zeros(
                    B, H, T, device=x.device, dtype=x.dtype
                )  # [B, H, T]
                i = torch.tensor(0, device=x.device, dtype=torch.int64)
                one = torch.tensor(1, device=x.device, dtype=torch.int64)

                def cond(i, h, h_accum):
                    return i < T

                def body(i, h, h_accum):
                    x_t = x.index_select(-1, i.unsqueeze(0)).squeeze(
                        -1
                    )  # ✅ safe for export
                    h, hr = self.update_state(h, x_t)  # h: [B, 2, H], hr: [B, H]
                    h_accum = h_accum.index_copy(
                        -1, i.unsqueeze(0), hr.unsqueeze(-1)
                    )  # [B, H, T]
                    i_next = i + one
                    return i_next, h, h_accum

                _, h, h_accum = torch._higher_order_ops.while_loop(
                    cond, body, (i, h, h_accum)
                )
                y = torch.matmul(self.C, h_accum).transpose(0, 1)  # (B, C_out, T)
                return y

        # Instantiate and export
        model = ExportableLoop(hidden_size=128, out_channels=10)
        inp = torch.randn(1, 1, 32)  # (B, in_channels=1, T=32)
        ep = export(model, (inp,))
        prog = to_edge(
            ep,
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )
        gm = prog.exported_program().graph_module
        count_after = 0
        for node in gm.graph.nodes:
            if (
                node.target == torch.ops.aten.squeeze.dims
                or node.target == torch.ops.aten.select.int
            ):
                count_after += 1
        self.assertEqual(count_after, 0)
        self.assertTrue(
            torch.allclose(prog.exported_program().module()(inp), model(inp))
        )

    def test_remove_invalid_ops_filters_aliased_list_returns(self) -> None:
        """Verify _remove_invalid_ops_for_not_decompose filters ops that return
        aliased tensor lists (e.g. split, chunk) even when torchgen's
        aliased_return_names() fails to detect them. Regression test for
        https://github.com/pytorch/executorch/issues/11723
        """
        from executorch.exir.program._program import (
            _remove_invalid_ops_for_not_decompose,
        )

        # These ops return Tensor(a)[] — a list of aliased views.
        # torchgen's aliased_return_names() misses the alias annotation on
        # list returns, so the fallback check on op._schema.returns is needed.
        aliased_list_ops = [
            torch.ops.aten.split.Tensor,
            torch.ops.aten.chunk.default,
            torch.ops.aten.tensor_split.sections,
            torch.ops.aten.split_with_sizes.default,
        ]
        for op in aliased_list_ops:
            result = _remove_invalid_ops_for_not_decompose([op])
            self.assertNotIn(
                op,
                result,
                f"{op} should be filtered out because it returns aliased tensors",
            )

        # Non-aliased ops should be preserved.
        preserved_ops = [torch.ops.aten.linear.default]
        for op in preserved_ops:
            result = _remove_invalid_ops_for_not_decompose([op])
            self.assertIn(
                op,
                result,
                f"{op} should be preserved because it has no aliased returns",
            )

    def test_convert_symb_ops(self) -> None:
        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.add(x, x.shape[0] - 1)

        f = Foo()

        # Mark the 0th dimension of X as dynamic with a max value of 3.
        dim_x = torch.export.Dim("dim_x", max=3)

        prog = to_edge(
            export(
                f, (torch.ones(3, 2),), dynamic_shapes={"x": {0: dim_x}}, strict=True
            ),
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )
        new_prog = prog.transform([EdgeToBackendOpsPass()])
        self.assertIsNotNone(new_prog.exported_program().graph_module)
        converted_gm = new_prog.exported_program().graph_module

        FileCheck().check("torch.ops.aten.sym_size.int").check(
            "executorch_exir_dialects_backend__ops_executorch_prim_sub_Scalar"
        ).check_not("operator.sub").run(converted_gm.code)

    def test_alloc_node_spec(self) -> None:
        """
        Make sure every memory.alloc node including those in sub graph modules
        have a TensorSpec.
        """
        eager_model = FTMapBasic()
        inputs = eager_model.get_random_inputs()
        prog = to_edge(
            export(eager_model, inputs, strict=True),
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )
        passes = [
            SpecPropPass(),
            HintBasedSymShapeEvalPass(),
        ]
        new_prog = prog.transform(passes)

        new_gm_res = ToOutVarPass()(new_prog.exported_program().graph_module)
        self.assertIsNotNone(new_gm_res)
        new_gm = new_gm_res.graph_module

        new_gm_res = MemoryPlanningPass()(new_gm)
        self.assertIsNotNone(new_gm_res)
        new_gm = new_gm_res.graph_module

        alloc_nodes = []
        for subgm in new_gm.modules():
            if isinstance(subgm, torch.fx.GraphModule):
                for node in subgm.graph.nodes:
                    if node.target == memory.alloc:
                        alloc_nodes.append(node)
        self.assertTrue(len(alloc_nodes) > 0)
        for node in alloc_nodes:
            self.assertTrue(isinstance(node.meta.get("spec", None), TensorSpec))

    def test_to_out_var_dynamic_alloc_uses_concrete_upper_bounds(self) -> None:
        class DynamicRelu(nn.Module):
            def forward(self, x):
                return torch.relu(x)

        eager_model = DynamicRelu()
        inputs = (torch.randn(2, 4, 8, 3),)
        dynamic_shapes = {
            "x": {
                0: torch.export.Dim("batch", min=0, max=2),
                2: torch.export.Dim("height", min=0, max=8),
                3: torch.export.Dim("width", min=0, max=8),
            }
        }
        prog = to_edge(
            export(
                eager_model,
                inputs,
                dynamic_shapes=dynamic_shapes,
                strict=True,
            ),
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )
        new_prog = prog.transform(
            [
                SpecPropPass(),
                ConstraintBasedSymShapeEvalPass(),
            ]
        )

        new_gm_res = ToOutVarPass()(new_prog.exported_program().graph_module)
        self.assertIsNotNone(new_gm_res)
        new_gm = new_gm_res.graph_module

        alloc_nodes = []
        for node in new_gm.graph.nodes:
            if node.target == memory.alloc:
                alloc_nodes.append(node)

        self.assertTrue(len(alloc_nodes) > 0)
        for node in alloc_nodes:
            alloc_spec = node.args[0]
            self.assertIsInstance(alloc_spec, tuple)
            shape, _dtype = alloc_spec
            for dim in shape:
                self.assertIsInstance(dim, int)

    def test_debug_pass_file_log(self) -> None:
        eager_model = Mul()
        inputs = eager_model.get_random_inputs()

        # the debug pass works with a graph generated with make_fx directly
        gm = make_fx(eager_model)(*inputs)

        try:
            fd, path = tempfile.mkstemp()

            print(f"Write DebugPass output to {path}")
            DebugPass(log_filename=path)(gm)
            with open(path) as f:
                file_cont = f.read()
            self.assertTrue("torch.ops.aten.mul" in file_cont)
        finally:
            os.close(fd)
            os.unlink(path)

    def test_dce_recursive(self) -> None:
        eager_model = FTCondDeadCode()
        inputs = eager_model.get_random_inputs()
        gm = export(eager_model, inputs, strict=True).graph_module

        dead_code_elimination_pass(gm)
        gm.print_readable()
        self.assertFalse(torch.ops.aten.sub.Tensor in collect_ops(gm))

    def test_propagate_dynamic_shape(self) -> None:
        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                y = x
                for _ in range(2):
                    y = y + x
                return y

        f = Foo()

        prog = to_edge(
            export(f, (torch.rand(5),), strict=True),
            # missing dispatch key
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        ).transform(propagate_dynamic_shape())
        gm = prog.exported_program().graph_module
        nspec = 0
        for n in gm.graph.nodes:
            for spec in pytree.tree_flatten(n.meta["spec"])[0]:
                self.assertTrue(all(isinstance(x, int) for x in spec.shape))
                nspec += 1

        self.assertTrue(nspec > 0)

    def test_losing_symbolic_info(self) -> None:
        """
        Guard against an issue that after calling ConvertSymbolicOpsPass(),
        future ExportPass will encounter symbolic information loss.
        """

        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.add(x, x.shape[0] - 1)

        f = Foo()

        dim_x = torch.export.Dim("dim_x", max=3)
        prog = to_edge(
            export(
                f, (torch.ones(3, 2),), dynamic_shapes={"x": {0: dim_x}}, strict=True
            ),
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )

        new_prog = prog.transform([EdgeToBackendOpsPass()])
        gm = new_prog.exported_program().graph_module
        gm.print_readable()
        *_, ones, out = gm.graph.nodes
        print(f"Before ExportPass: {ones.format_node()}")
        self.assertTrue(isinstance(ones.meta["val"].shape[0], torch.SymInt))
        self.assertTrue(len(ones.meta["val"].shape[0].node.expr.free_symbols) > 0)

        new_prog = new_prog.transform([ExportPass()])
        gm = new_prog.exported_program().graph_module
        gm.print_readable()
        *_, ones, out = gm.graph.nodes
        print(f"After ExportPass: {ones.format_node()}")
        self.assertTrue(isinstance(ones.meta["val"].shape[0], torch.SymInt))
        self.assertTrue(len(ones.meta["val"].shape[0].node.expr.free_symbols) > 0)

    def test_to_edge_with_edge_ops(self) -> None:
        x = torch.randn([2, 3, 4, 5])

        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + x

        f = Foo()

        gm = to_edge(export(f, (x,), strict=True)).exported_program().graph_module
        for node in gm.graph.nodes:
            if node.op == "call_function":
                self.assertEqual(type(node.target), EdgeOpOverload)

    # TODO(T143084047)
    @unittest.expectedFailure
    def test_backend_fused_op_retraceable(self) -> None:
        """This test makes sure the backend op is still retraceable, with the pattern being registered as kernel."""

        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                z = x + y
                return torch.ops.aten.relu.default(z)

        f = Foo()

        gm = export(
            f,
            (
                torch.randn(2, 2),
                torch.randn(2, 2),
            ),
            strict=True,
        )
        # should look like:
        # graph():
        #     %ph_0 : [#users=1] = placeholder[target=ph_0]
        #     %ph_1 : [#users=1] = placeholder[target=ph_1]
        #     %add_tensor : [#users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%ph_0, %ph_1), kwargs = {})
        #     %relu_default : [#users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_tensor,), kwargs = {})
        #     return [relu_default]
        FileCheck().check("torch.ops.aten.add.Tensor").check(
            "torch.ops.aten.relu.default"
        ).run(gm.graph_module.code)

        class AddReluFusionPass(ExportPass):
            def call(self, graph_module: GraphModule) -> PassResult:
                # decorator registers this pattern as a CompositeExplicitAutograd kernel, since there's no kernel registered before.
                @bind_pattern_to_op(lib, "add_relu")
                def pattern(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                    z = torch.ops.aten.add.Tensor(x, y)
                    out = torch.ops.aten.relu.default(z)
                    return out

                def replacement(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                    return ops.backend.DO_NOT_USE_TEST_ONLY.add_relu.default(x, y)

                subgraph_rewriter.replace_pattern(graph_module, pattern, replacement)
                return PassResult(graph_module, True)

        # TODO: larryliu this pass needs to be in to_executorch()
        class OpReplacePass(ExportPass):
            def call_operator(self, op, args, kwargs, meta):
                if op == torch.ops.DO_NOT_USE_TEST_ONLY.add_relu.default:
                    return super().call_operator(
                        ops.backend.DO_NOT_USE_TEST_ONLY.add_relu.default,
                        args,
                        kwargs,
                        meta,
                    )
                return super().call_operator(op, args, kwargs, meta)

        gm_lowered = to_edge(
            gm,
            compile_config=EdgeCompileConfig(
                _check_ir_validity=False,
            ),
        ).transform([AddReluFusionPass(), OpReplacePass()])

        FileCheck().check(
            "executorch_exir_dialects_backend__ops_DO_NOT_USE_TEST_ONLY_add_relu_default"
        ).run(gm_lowered.exported_program().graph_module.code)
        # lowered module:
        # def forward(self, ph_0, ph_1):
        #     do_not_use_test_only_add_relu_default = executorch_exir_dialects_backend__ops_DO_NOT_USE_TEST_ONLY_add_relu_default(ph_0, ph_1);  ph_0 = ph_1 = None
        #     return [do_not_use_test_only_add_relu_default]

        # Retrace:
        # If not backend op retrace will error out because no CPU/CompositeExplicitAutograd kernel registered.
        gm_retraced = to_edge(
            export(
                gm_lowered.exported_program().module(),
                (
                    torch.randn(2, 2),
                    torch.randn(2, 2),
                ),
                strict=True,
            )
        )
        # Retrace-able, the graph "promote" back to ATen dialect, showing up add and relu, which is expected.
        FileCheck().check("torch.ops.aten.add.Tensor").check(
            "torch.ops.aten.relu.default"
        ).run(gm_retraced.exported_program().graph_module.code)

    def test_debug_handle_generator_pass(self) -> None:
        eager_model = MLP(2, output_size=4)
        inputs = eager_model.get_random_inputs()

        graph_module = (
            to_edge(export(eager_model, inputs, strict=True))
            .exported_program()
            .graph_module
        )

        # Every node except input and output should have debug handle
        for node in graph_module.graph.nodes:
            if node.op != "placeholder" and node.op != "output":
                self.assertIn("debug_handle", node.meta)
        ScalarToTensorPass()(graph_module)

        for node in graph_module.graph.nodes:
            if node.op != "placeholder" and node.op != "output":
                self.assertIn("debug_handle", node.meta)

    def test_debug_handle_generator_pass_generate_same_debug_handle_on_ops_sharing_same_source(
        self,
    ) -> None:
        eager_model = FeedForwardBlock(256, 512)
        inputs = (torch.randn(12, 256),)

        graph_module = (
            to_edge(export(eager_model, inputs, strict=True))
            .exported_program()
            .graph_module
        )

        same_source_nodes = {
            "aten_native_layer_norm_default": (
                "aten_native_layer_norm_default",
                "getitem",
            ),
            "getitem": ("aten_native_layer_norm_default", "getitem"),
            "aten_permute_copy_default": (
                "aten_permute_copy_default",
                "aten_addmm_default",
            ),
            "aten_addmm_default": ("aten_permute_copy_default", "aten_addmm_default"),
            "aten_native_dropout_default": ("aten_native_dropout_default", "getitem_1"),
            "getitem_1": ("aten_native_dropout_default", "getitem_1"),
            "aten_relu_default": ("aten_relu_default",),
            "aten_permute_copy_default_1": (
                "aten_permute_copy_default_1",
                "aten_addmm_default_1",
            ),
            "aten_addmm_default_1": (
                "aten_permute_copy_default_1",
                "aten_addmm_default_1",
            ),
            "aten_native_dropout_default_1": (
                "aten_native_dropout_default_1",
                "getitem_2",
            ),
            "getitem_2": ("aten_native_dropout_default_1", "getitem_2"),
        }

        node_name_to_debug_handle = {}

        # Node having same source should have same debug handle
        for node in graph_module.graph.nodes:
            if node.op != "placeholder" and node.op != "output":
                self.assertIn("debug_handle", node.meta)
                if node.name in node_name_to_debug_handle:
                    for node_name_with_same_debug_handle in same_source_nodes[
                        node.name
                    ]:
                        self.assertEqual(
                            node_name_to_debug_handle[node_name_with_same_debug_handle],
                            node.meta["debug_handle"],
                        )
                else:
                    for node_name_with_same_debug_handle in same_source_nodes[
                        node.name
                    ]:
                        node_name_to_debug_handle[node_name_with_same_debug_handle] = (
                            node.meta["debug_handle"]
                        )

    def test_generate_missing_debug_handles(self) -> None:
        eager_model = MLP(2, output_size=4)
        inputs = eager_model.get_random_inputs()

        ep = to_edge(export(eager_model, inputs, strict=True)).exported_program()

        # get the first non-placeholder node
        first_non_placeholder_node = [
            n for n in ep.graph.nodes if n.op != "placeholder"
        ][0]

        first_non_placeholder_node.meta.pop("debug_handle")
        self.assertTrue(first_non_placeholder_node.meta.get("debug_handle") is None)
        generate_missing_debug_handles(ep)
        self.assertTrue(first_non_placeholder_node.meta.get("debug_handle") is not None)

    def test_debug_handle_generator_pass_with_control_flow(self) -> None:
        def true_nested(y: torch.Tensor) -> torch.Tensor:
            y = y + y
            y = torch.mm(y, y)
            return y

        def false_nested(y: torch.Tensor) -> torch.Tensor:
            return torch.mm(y, y)

        def true_fn(x: torch.Tensor, pred2: torch.Tensor) -> torch.Tensor:
            z = control_flow.cond(pred2, true_nested, false_nested, [x])
            return x + z

        def false_fn(x: torch.Tensor, _) -> torch.Tensor:
            return x.cos()

        def map_fn(
            x: torch.Tensor, pred1: torch.Tensor, pred2: torch.Tensor, y: torch.Tensor
        ) -> torch.Tensor:
            x = x.cos()
            y = control_flow.cond(pred1, true_fn, false_fn, [y, pred2])
            x = x + y
            return x.sin()

        class Foo(torch.nn.Module):
            def forward(
                self,
                xs: torch.Tensor,
                pred1: torch.Tensor,
                pred2: torch.Tensor,
                y: torch.Tensor,
            ) -> torch.Tensor:
                y = torch.mm(y, y)
                return control_flow.map(map_fn, xs, pred1, pred2, y)

        f = Foo()

        inputs = (
            torch.ones(2, 2),
            torch.tensor([False]),
            torch.tensor([False]),
            torch.ones(2, 2),
        )

        ep = to_edge(export(f, inputs, strict=True)).exported_program()
        graph_module = ep.graph_module

        def check_debug_handle_metadata(graph_module: torch.fx.GraphModule) -> None:
            queue = [graph_module]
            while queue:
                current_graph_module = queue.pop(0)
                for node in current_graph_module.graph.nodes:
                    if node.op != "placeholder" and node.op != "output":
                        self.assertIn("debug_handle", node.meta)
                control_flow_submodules = [
                    submodule
                    for _, submodule, _ in get_control_flow_submodules(
                        current_graph_module
                    )
                ]
                queue.extend(control_flow_submodules)

        DebugHandleGeneratorPass()(graph_module)
        check_debug_handle_metadata(graph_module)

        # Check debug handle still preserved after ScalarToTensorPass
        ScalarToTensorPass()(graph_module)
        check_debug_handle_metadata(graph_module)

    def test_symint_conversion(self) -> None:
        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.add(x, x.shape[0] - 1)

        f = Foo()

        dim_x = torch.export.Dim("dim_x", max=3)
        prog = to_edge(
            export(
                f, (torch.ones(3, 2),), dynamic_shapes={"x": {0: dim_x}}, strict=True
            ),
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )
        prog = prog.transform([SymToTensorPass()])

        FileCheck().check("torch.ops.aten.scalar_tensor.default").run(
            prog.exported_program().graph_module.code
        )
        self.assertTrue(
            torch.allclose(
                f(torch.ones(3, 2)), prog.exported_program().module()(torch.ones(3, 2))
            )
        )
        self.assertTrue(
            torch.allclose(
                f(torch.zeros(3, 2)),
                prog.exported_program().module()(torch.zeros(3, 2)),
            )
        )

    def test_remove_assert_pass(self) -> None:
        class Foo(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                assert x.shape[0] == 5
                return x * x

        f = Foo()

        gm = to_edge(
            export(f, (torch.randn(5),), strict=True),
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )
        new_gm = gm.transform([RemoveGraphAssertsPass()])
        num_asserts = [
            node
            for node in new_gm.exported_program().graph.nodes
            if node.op == "call_function"
            and node.target == torch.ops.aten._assert_async.msg
        ]
        self.assertEqual(len(num_asserts), 0)

    def test_arange(self) -> None:
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.ones(2)

            def forward(self, x):
                return torch.arange(start=0, end=2) + x

        _ = to_edge(export(M(), (torch.randn(2),), strict=True)).to_executorch()

    def test_replace_slice(self) -> None:
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.ones(10)

            def forward(self, x):
                return self.a[:2] + x

        gm = (
            to_edge(export(M(), (torch.randn(2),), strict=True))
            .exported_program()
            .graph_module
        )
        FileCheck().check(
            "executorch_exir_dialects_edge__ops_aten_slice_copy_Tensor"
        ).run(gm.code)

    def test_constant_prop_for_output(self) -> None:
        class Add(torch.nn.Module):
            def forward(self) -> torch.Tensor:
                return torch.add(torch.tensor(3), torch.tensor(5))

        add = Add()

        edge = to_edge(
            export(add, (), strict=True),
            compile_config=EdgeCompileConfig(_skip_dim_order=False),
        )
        # Check there is a lifted tensor followed by a to_copy node
        FileCheck().check("c_lifted_tensor_0").check("c_lifted_tensor_1").run(
            edge.exported_program().graph_module.code
        )

        edge._edge_programs["forward"] = constant_prop_pass(
            edge.exported_program("forward"), _skip_dim_order=False
        )

        # Check (c_lifted_tensor_*) nodes are all replaced by _prop_tensor_constant.
        FileCheck().check_not("c_lifted_tensor_").check("_prop_tensor_constant").run(
            edge.exported_program().graph_module.code
        )
        # Validate that the program successfully passes validation to executorch:
        edge.exported_program()._validate()
        edge.to_executorch()

    def test_constant_prop_for_output_clones_in_program_dialect(self) -> None:
        class M(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                return x * 2, torch.arange(4, dtype=torch.float32) + 1

        exported = export(M(), (torch.ones(4),), strict=True)
        for ep in (exported.run_decompositions({}), exported):
            with self.subTest(dialect=ep.dialect):
                ep = constant_prop_pass(ep)
                [_, folded] = ep.graph.output_node().args[0]
                self.assertEqual(folded.target, torch.ops.aten.clone.default)
                ep._validate()
                edge = to_edge(
                    ep, compile_config=EdgeCompileConfig(_skip_dim_order=False)
                )
                [_, folded] = edge.exported_program().graph.output_node().args[0]
                self.assertEqual(
                    folded.target, exir_ops.edge.dim_order_ops._clone_dim_order.default
                )

        with self.subTest(dialect="EDGE"):
            edge = to_edge(
                export(M(), (torch.ones(4),), strict=True),
                compile_config=EdgeCompileConfig(_skip_dim_order=True),
            )
            ep = constant_prop_pass(edge.exported_program())
            [_, folded] = ep.graph.output_node().args[0]
            self.assertEqual(folded.target, exir_ops.edge.aten.clone.default)

    def test_constant_prop_preserves_memory_alloc(self) -> None:
        class Add(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + 1

        for custom_skip_targets in (None, set()):
            with self.subTest(custom_skip_targets=custom_skip_targets):
                edge = to_edge(
                    export(Add(), (torch.ones(1),), strict=True),
                    compile_config=EdgeCompileConfig(_skip_dim_order=False),
                )
                exported_program = edge.exported_program()
                [add] = exported_program.graph.find_nodes(
                    op="call_function", target=exir_ops.edge.aten.add.Tensor
                )
                with exported_program.graph.inserting_before(add):
                    alloc = exported_program.graph.call_function(
                        memory.alloc, args=(((1,), torch.float32),)
                    )
                alloc.meta["val"] = torch.empty(1, dtype=torch.float32, device="meta")
                add.args = (add.args[0], alloc)
                exported_program.graph_module.recompile()

                new_ep = constant_prop_pass(
                    exported_program, custom_skip_targets=custom_skip_targets
                )

                self.assertEqual(
                    new_ep.graph.find_nodes(op="call_function", target=memory.alloc),
                    [alloc],
                )
                self.assertNotIn(alloc.name, new_ep.constants)
                FileCheck().check("executorch_exir_memory_alloc").check_not(
                    "_prop_tensor_constant"
                ).run(new_ep.graph_module.code)

    def test_constant_prop_pass_for_add(self) -> None:
        class Add(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + 3

        add = Add()

        edge = to_edge(
            export(add, (torch.ones(1),), strict=True),
            compile_config=EdgeCompileConfig(_skip_dim_order=False),
        )
        edge = edge.transform([ScalarToTensorPass(), RemoveMixedTypeOperators()])
        exported_program = lift_constant_tensor_pass(edge.exported_program())

        # Check there is a lifted tensor followed by a to_copy node
        FileCheck().check("_lifted_tensor_constant0").check(
            "executorch_exir_dialects_edge__ops_dim_order_ops__to_dim_order_copy_default"
        ).run(exported_program.graph_module.code)

        new_ep = constant_prop_pass(exported_program)

        # Check (_lifted_tensor_constant + to_copy) node is replaced by prop tensor
        FileCheck().check_not("_lifted_tensor_constant").check(
            "_prop_tensor_constant0"
        ).check_not(
            "executorch_exir_dialects_edge__ops_dim_order_ops__to_dim_order_copy_default"
        ).run(
            new_ep.graph_module.code
        )

    def test_constant_prop_pass_avoids_state_dict_name_collision(self) -> None:
        class Add(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + 3

        edge = to_edge(
            export(Add(), (torch.ones(1),), strict=True),
            compile_config=EdgeCompileConfig(_skip_dim_order=False),
        )
        edge = edge.transform([ScalarToTensorPass(), RemoveMixedTypeOperators()])
        exported_program = lift_constant_tensor_pass(edge.exported_program())

        # A program re-entering this pass can already carry a
        # `_prop_tensor_constant*` in state_dict from an earlier run.
        # Emission resolves placeholders against state_dict before
        # constants, so reusing the name lets the stale entry shadow the
        # propagated tensor and the two disagree on size.
        stale = torch.zeros(12)
        exported_program.state_dict["_prop_tensor_constant0"] = stale

        new_ep = constant_prop_pass(exported_program)

        for name in new_ep.constants:
            self.assertNotIn(name, new_ep.state_dict)
        self.assertIs(new_ep.state_dict["_prop_tensor_constant0"], stale)

    def test_pass_no_user_inputs(self) -> None:
        class NoUserInputs(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("a", torch.ones(1))

            def forward(self) -> torch.Tensor:
                return 3 + self.a

        mod = NoUserInputs()
        exported_program = export(mod, (), strict=True)
        edge = to_edge(
            exported_program,
            compile_config=EdgeCompileConfig(_skip_dim_order=False),
        )
        ep = edge.exported_program()
        # because there is no user input, the lifted constant should be the first input.
        FileCheck().check("_lifted_tensor_constant1").check(
            "b_a"  # followed by the buffer input.
        ).run(ep.graph_module.code)

        # the graph signature should also be the same:
        self.assertEqual(
            ep.graph_signature.input_specs[0].arg.name, "_lifted_tensor_constant1"
        )
        self.assertEqual(ep.graph_signature.input_specs[1].arg.name, "b_a")

        # Validate that the program successfully passes validation to executorch:
        edge.to_executorch()

    def test_constant_prop_pass_for_parameter(self) -> None:
        def count_additions(gm: torch.fx.GraphModule) -> int:
            return sum(
                (node.target == torch.ops.aten.add.Tensor) for node in gm.graph.nodes
            )

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Parameter(torch.ones(1, 2, 3))

            def forward(self, x):
                b = self.a + self.a
                c = torch.cat([self.a, b])
                return (c + c) + x

        aten = export(M(), (torch.zeros(2, 2, 3),), strict=True)
        self.assertEqual(count_additions(aten.graph_module), 3)
        new_ep = constant_prop_pass(aten)
        self.assertEqual(count_additions(new_ep.graph_module), 1)

    def test_constant_prop_pass_graph_signature(self) -> None:
        def count_additions(gm: torch.fx.GraphModule) -> int:
            return sum(
                (node.target == torch.ops.aten.add.Tensor) for node in gm.graph.nodes
            )

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Parameter(torch.ones(1, 2, 3))

            def forward(self, x):
                b = self.a + self.a
                c = torch.cat([self.a, b])
                return (c + c) + x

        aten = export(M(), (torch.zeros(2, 2, 3),), strict=True)
        # Input signature will have two entries:
        # (1) parameter `a` and (2) user input `x`.
        self.assertEqual(len(aten.graph_signature.input_specs), 2)
        new_ep = constant_prop_pass(aten)
        # Check that there are exactly two propagated tensors - (1) propagated
        # constant and (2) user input.
        self.assertEqual(
            new_ep.graph_signature.input_specs,
            [
                InputSpec(
                    kind=InputKind.CONSTANT_TENSOR,
                    arg=TensorArgument(name="_prop_tensor_constant0"),
                    target="_prop_tensor_constant0",
                    persistent=True,
                ),
                # User input graph signature.
                aten.graph_signature.input_specs[-1],
            ],
        )

    def test_constant_prop_pass_after_delegation(self) -> None:
        class M(torch.nn.Module):
            def __init__(self, dim=32):
                super().__init__()
                self.linear = torch.nn.Linear(dim, dim)

            def forward(self, query, key, value):
                query = self.linear(query)
                key = self.linear(key)
                value = self.linear(value)
                return torch.nn.functional.scaled_dot_product_attention(
                    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=True
                )

        query = torch.randn(32, 32, 32, 32)
        key = torch.randn(32, 32, 32, 32)
        value = torch.randn(32, 32, 32, 32)

        # Capture the model
        m = torch.export.export(M(32), (query, key, value), strict=True).module()

        # 8w16a quantization
        from torchao.quantization.pt2e import MinMaxObserver, PerChannelMinMaxObserver

        activation_qspec = QuantizationSpec(
            dtype=torch.int16,
            quant_min=-32768,
            quant_max=32767,
            qscheme=torch.per_tensor_affine,
            is_dynamic=False,
            observer_or_fake_quant_ctr=MinMaxObserver,
        )
        weight_qspec = QuantizationSpec(
            dtype=torch.int8,
            quant_min=-128,
            quant_max=127,
            qscheme=torch.per_channel_symmetric,
            ch_axis=0,
            is_dynamic=False,
            observer_or_fake_quant_ctr=PerChannelMinMaxObserver,
        )
        custom_qconfig = QuantizationConfig(
            input_activation=activation_qspec,
            output_activation=activation_qspec,
            weight=weight_qspec,
            bias=None,
            is_qat=False,
        )
        quantizer = XNNPACKQuantizer()
        quantizer.set_global(custom_qconfig)
        m = prepare_pt2e(m, quantizer)  # pyre-fixme[6]
        m = convert_pt2e(m)

        # export, perform constant propagation to make weights const
        aten_prog = export(m, (query, key, value), strict=True)
        aten_prog = constant_prop_pass(aten_prog)

        # lower to edge dialect
        edge_prog = to_edge(
            aten_prog,
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )
        edge_prog = edge_prog.to_backend(XnnpackPartitioner())

        # Perform constant propagation on the decomposed ops from sdpa
        aten_prog = constant_prop_pass(edge_prog.exported_program())
        # There should be at least one const due to spda op
        self.assertGreaterEqual(len(aten_prog.constants), 1)

    def test_constant_prop_pass_for_parameter_slice(self) -> None:
        def count_slice(gm: torch.fx.GraphModule) -> int:
            return sum(
                (node.target == torch.ops.aten.slice_copy.Tensor)
                for node in gm.graph.nodes
            )

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Parameter(torch.ones(3, 2, 2))

            def forward(self, x):
                # Create slice of shape (1, 2, 2)
                slice_tensor = torch.slice_copy(self.a, dim=0, start=0, end=1)
                return torch.cat([x, slice_tensor])

        aten = export(M(), (torch.zeros(2, 2, 2),), strict=True)
        self.assertIn("a", aten.state_dict)
        self.assertEqual(count_slice(aten.graph_module), 1)

        new_ep = constant_prop_pass(aten)
        # Check there is a propagated tensor.
        FileCheck().check("_prop_tensor_constant0").run(aten.graph_module.code)
        self.assertIn("_prop_tensor_constant0", new_ep.constants)
        self.assertNotIn("a", new_ep.state_dict)
        # No more slice copy.
        self.assertEqual(count_slice(new_ep.graph_module), 0)

    def test_constant_prop_pass_for_memory_format_slice_scatter(self) -> None:
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.bias = torch.nn.Parameter(torch.arange(9, dtype=torch.float32))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                zeros = torch.full_like(
                    self.bias[3:6],
                    0,
                    memory_format=torch.preserve_format,
                )
                return x + torch.slice_scatter(
                    self.bias,
                    zeros,
                    dim=0,
                    start=3,
                    end=6,
                )

        model = M().eval()
        inputs = (torch.randn(9),)
        expected = model(*inputs)
        edge = to_edge(
            export(model, inputs, strict=True),
            compile_config=EdgeCompileConfig(_skip_dim_order=True),
        )
        exported_program = edge.exported_program()
        original_ops = collect_ops(exported_program.graph_module)
        self.assertIn(exir_ops.edge.aten.full_like.default, original_ops)
        self.assertIn(exir_ops.edge.aten.slice_scatter.default, original_ops)

        new_ep = constant_prop_pass(exported_program)

        propagated_ops = collect_ops(new_ep.graph_module)
        self.assertNotIn(exir_ops.edge.aten.full_like.default, propagated_ops)
        self.assertNotIn(exir_ops.edge.aten.slice_scatter.default, propagated_ops)
        torch.testing.assert_close(new_ep.module()(*inputs), expected)

    def test_constant_prop_pass_preserves_memory_format(self) -> None:
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                value = torch.randn(2, 3, 4, 5).to(memory_format=torch.channels_last)
                self.value = torch.nn.Parameter(value)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.value.clone(memory_format=torch.preserve_format)

        model = M().eval()
        inputs = (torch.randn(2, 3, 4, 5),)
        expected = model(*inputs)
        edge = to_edge(
            export(model, inputs, strict=True),
            compile_config=EdgeCompileConfig(_skip_dim_order=True),
        )
        exported_program = edge.exported_program()
        self.assertIn(
            exir_ops.edge.aten.clone.default,
            collect_ops(exported_program.graph_module),
        )

        new_ep = constant_prop_pass(exported_program)

        self.assertNotIn(
            exir_ops.edge.aten.clone.default,
            collect_ops(new_ep.graph_module),
        )
        folded_constants = [
            value
            for name, value in new_ep.constants.items()
            if name.startswith("_prop_tensor_constant")
            and value.shape == model.value.shape
        ]
        self.assertEqual(len(folded_constants), 1)
        self.assertTrue(
            folded_constants[0].is_contiguous(memory_format=torch.channels_last)
        )
        torch.testing.assert_close(new_ep.module()(*inputs), expected)

    def test_constant_prop_pass_no_propagate(self) -> None:
        def count_placeholder(gm: torch.fx.GraphModule) -> int:
            return sum((node.op == "placeholder") for node in gm.graph.nodes)

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Parameter(torch.ones(3, 2, 4))

            def forward(self, x, y):
                # y is unused.
                return x + self.a

        aten = export(M(), (torch.zeros(3, 2, 4), torch.zeros(3, 2, 4)), strict=True)
        self.assertIn("a", aten.state_dict)
        self.assertEqual(count_placeholder(aten.graph_module), 3)

        new_ep = constant_prop_pass(aten)
        # Check there is no propagated tensor.
        FileCheck().check("p_a").check("x").check("y").run(aten.graph_module.code)
        self.assertNotIn("_prop_tensor_constant0", new_ep.constants)
        self.assertIn("a", new_ep.state_dict)
        self.assertEqual(count_placeholder(new_ep.graph_module), 3)

    def test_constant_prop_pass_for_control_flow(self) -> None:
        class Module(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(3, 3)
                self.w = torch.randn(3, 3)

            def t(self, val):
                return val + 1

            def f(self, val):
                return val - 1

            def true_fn(self, val):
                return self.linear(val) + self.t(val)

            def false_fn(self, val):
                return self.linear(val) - self.f(val)

            def forward(self, pred, x):
                out = torch.nn.functional.linear(
                    x, self.w.to(torch.float16).to(torch.float32)
                )
                return torch.cond(pred, self.true_fn, self.false_fn, [out])

        mod = Module()
        x = torch.randn([3, 3])
        pred = torch.tensor(x[0][0].item() < 0)
        edge = to_edge(
            export(mod, (pred, x), strict=True),
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )
        expected_out = edge.exported_program().module()(pred, x)

        warn_log = (
            "constant_prop_pass does not constant propagate in control flow modules"
        )
        with self.assertLogs(level="WARNING") as log:
            program = constant_prop_pass(edge.exported_program())
            self.assertIn(warn_log, log.output[0])

        out = program.module()(pred, x)
        self.assertTrue(torch.allclose(expected_out, out))

        # dtype casts in parent module are const propagated
        FileCheck().check(
            "executorch_exir_dialects_edge__ops_aten_mm_default(x, _prop_tensor_constant"
        ).run(program.graph_module.code)

    def test_constant_prop_pass_quant_primitives(self) -> None:
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w_int = torch.ones(3, 3, dtype=torch.int8)
                self.w_scale = 3.0
                self.w_zero_point = 3

            def forward(self, x):
                w_dq = torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                    self.w_int, self.w_scale, self.w_zero_point, -127, 128, torch.int8
                )
                return torch.nn.functional.linear(x, w_dq)

        mod = M()
        x = torch.randn([3])
        mod(x)
        edge = to_edge(
            export(mod, (x,), strict=True),
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )
        constant_prop_pass(edge.exported_program())
        FileCheck().check(
            "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default"
        ).run(edge.exported_program().graph_module.code)

    def test_mutable_buffers(self) -> None:
        def count_copies(gm: torch.fx.GraphModule) -> int:
            return sum(
                (node.target == torch.ops.aten.copy_.default) for node in gm.graph.nodes
            )

        class MutableStateModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("state", torch.zeros(1))
                self.register_buffer("direct_copy_from_input", torch.zeros(1))

            def forward(self, x):
                y = x + self.state
                self.state.add_(1)
                self.direct_copy_from_input.copy_(x)
                return y

        model = to_edge(export(MutableStateModule(), (torch.zeros(1),), strict=True))
        self.assertEqual(count_copies(model.exported_program().graph_module), 0)
        # Before
        # graph():
        #     %b_state : [num_users=2] = placeholder[target=b_state]
        #     %b_direct_copy_from_input : [num_users=0] = placeholder[target=b_direct_copy_from_input]
        #     %_lifted_tensor_constant2 : [num_users=1] = placeholder[target=_lifted_tensor_constant2]
        #     %x : [num_users=2] = placeholder[target=x]
        #     %aten_add_tensor : [num_users=1] = call_function[target=executorch.exir.dialects.edge._ops.aten.add.Tensor](args = (%x, %b_state), kwargs = {})
        #     %dim_order_ops__to_dim_order_copy_default : [num_users=1] = call_function[target=executorch.exir.dialects.edge._ops.dim_order_ops._to_dim_order_copy.default](args = (%_lifted_tensor_constant2,), kwargs = {dtype: torch.float32, dim_order: []})
        #     %aten_add_tensor_1 : [num_users=1] = call_function[target=executorch.exir.dialects.edge._ops.aten.add.Tensor](args = (%b_state, %dim_order_ops__to_dim_order_copy_default), kwargs = {})
        #     return (aten_add_tensor_1, x, aten_add_tensor)
        gm, _ = insert_write_back_for_buffers_pass(model.exported_program())

        # After
        # graph():
        #     %b_state : [num_users=3] = placeholder[target=b_state]
        #     %b_direct_copy_from_input : [num_users=1] = placeholder[target=b_direct_copy_from_input]
        #     %_lifted_tensor_constant2 : [num_users=1] = placeholder[target=_lifted_tensor_constant2]
        #     %x : [num_users=2] = placeholder[target=x]
        #     %copy__default_1 : [num_users=1] = call_function[target=torch.ops.aten.copy_.default](args = (%b_direct_copy_from_input, %x), kwargs = {})
        #     %aten_add_tensor : [num_users=1] = call_function[target=executorch.exir.dialects.edge._ops.aten.add.Tensor](args = (%x, %b_state), kwargs = {})
        #     %dim_order_ops__to_dim_order_copy_default : [num_users=1] = call_function[target=executorch.exir.dialects.edge._ops.dim_order_ops._to_dim_order_copy.default](args = (%_lifted_tensor_constant2,), kwargs = {dtype: torch.float32, dim_order: []})
        #     %aten_add_tensor_1 : [num_users=1] = call_function[target=executorch.exir.dialects.edge._ops.aten.add.Tensor](args = (%b_state, %dim_order_ops__to_dim_order_copy_default), kwargs = {})
        #     %copy__default : [num_users=1] = call_function[target=torch.ops.aten.copy_.default](args = (%b_state, %aten_add_tensor_1), kwargs = {})
        #     return (copy__default, copy__default_1, aten_add_tensor)
        self.assertEqual(count_copies(gm), 2)

    def test_mutable_buffers_write_back_requires_the_same_destination(self) -> None:
        class CopyBuffers(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("a", torch.zeros(4))
                self.register_buffer("b", torch.ones(4))
                self.register_buffer("state", torch.zeros(4))
                self.register_buffer("own", torch.zeros(4))

            def forward(self, x):
                self.a.copy_(self.b)
                self.state.copy_(x)
                self.own.add_(x)
                return self.a + self.state + self.own

        ep = to_edge(
            export(CopyBuffers(), (torch.ones(4),), strict=True)
        ).exported_program()
        nodes = {node.name: node for node in ep.graph.nodes}
        buffers = {
            name: nodes[node_name]
            for node_name, name in ep.graph_signature.inputs_to_buffers.items()
        }
        mutations = {
            name: nodes[node_name]
            for node_name, name in ep.graph_signature.buffers_to_mutate.items()
        }
        (x,) = (nodes[name] for name in ep.graph_signature.user_inputs)
        self.assertIs(mutations["a"], buffers["b"])
        self.assertIs(mutations["state"], x)
        own_update = mutations["own"]
        self.assertIs(own_update.args[0], buffers["own"])
        # Model the already-in-place form that the write-back pass accepts.
        own_update.target = torch.ops.aten.add_.Tensor

        gm, signature = insert_write_back_for_buffers_pass(ep)
        copies = [
            node.args
            for node in gm.graph.nodes
            if node.target == torch.ops.aten.copy_.default
        ]
        self.assertCountEqual(
            copies, [(buffers["a"], buffers["b"]), (buffers["state"], x)]
        )
        self.assertEqual(signature.buffers_to_mutate[own_update.name], "own")

    def test_mutable_buffers_write_back_is_inserted_early(self) -> None:
        class EarlyMutationModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("state", torch.zeros(1))

            def forward(self, x):
                # The buffer's new value is computed at the very start, so its
                # write-back can happen immediately, letting the memory
                # planner reuse the space during the rest of the graph.
                self.state.add_(1)
                y = x + 1
                y = y + 1
                y = y + 1
                return y

        model = to_edge(export(EarlyMutationModule(), (torch.zeros(1),), strict=True))
        gm, _ = insert_write_back_for_buffers_pass(model.exported_program())

        node_order = {node: i for i, node in enumerate(gm.graph.nodes)}
        copies = [
            node
            for node in gm.graph.nodes
            if node.target == torch.ops.aten.copy_.default
        ]
        self.assertEqual(len(copies), 1)
        copy = copies[0]
        # The copy_ comes right after the value it writes back, not at the end
        # of the graph: every user computation (the adds on x) is after it.
        self.assertEqual(node_order[copy], node_order[copy.args[1]] + 1)
        output_node = gm.graph.output_node()
        user_return = output_node.args[0][1]
        self.assertLess(node_order[copy], node_order[user_return])

    def test_mutable_buffers_write_back_after_old_value_reads(self) -> None:
        class ReadOldValueModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("state", torch.zeros(1))

            def forward(self, x):
                # The buffer's new value is computed before the old value is
                # read, so the write-back must not simply follow the value it
                # writes: it must wait for the read of the old value.
                new_state = x * 2
                old_plus = self.state + x
                self.state.copy_(new_state)
                return old_plus

        model = to_edge(export(ReadOldValueModule(), (torch.zeros(1),), strict=True))
        gm, _ = insert_write_back_for_buffers_pass(model.exported_program())

        node_order = {node: i for i, node in enumerate(gm.graph.nodes)}
        copies = [
            node
            for node in gm.graph.nodes
            if node.target == torch.ops.aten.copy_.default
        ]
        self.assertEqual(len(copies), 1)
        copy = copies[0]
        buffer_placeholder = copy.args[0]
        self.assertEqual(buffer_placeholder.op, "placeholder")
        # Every read of the buffer's old value stays before the write-back.
        for user in buffer_placeholder.users:
            if user is not copy and user.op != "output":
                self.assertLess(node_order[user], node_order[copy])

    def test_mutable_buffers_write_back_after_view_reads(self) -> None:
        class ViewReadModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("state", torch.zeros(4))

            def forward(self, x):
                # The buffer's old value is read through a view. view_copy is
                # a copy here, but ReplaceViewCopyWithViewPass later turns it
                # into a true alias, so the write-back must still come after
                # the read.
                new_state = x * 2
                old_through_view = self.state.view(2, 2).sum()
                self.state.copy_(new_state)
                return old_through_view

        model = to_edge(export(ViewReadModule(), (torch.zeros(4),), strict=True))
        gm, _ = insert_write_back_for_buffers_pass(model.exported_program())

        node_order = {node: i for i, node in enumerate(gm.graph.nodes)}
        copies = [
            node
            for node in gm.graph.nodes
            if node.target == torch.ops.aten.copy_.default
        ]
        self.assertEqual(len(copies), 1)
        copy = copies[0]
        views = [node for node in gm.graph.nodes if "view_copy" in str(node.target)]
        self.assertTrue(len(views) >= 1)
        # Every reader through the view stays before the write-back.
        for view in views:
            for user in view.users:
                if user is not copy and user.op != "output":
                    self.assertLess(node_order[user], node_order[copy])

    def test_mutable_buffers_write_back_aliased_fallback(self) -> None:
        class AliasedWriteBacksModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("a", torch.zeros(4))
                self.register_buffer("b", torch.zeros(2, 2))

            def forward(self, x):
                # b's new value is a view of a, and a is mutated as well, so
                # the two write-backs are not independent: after the view
                # rewrite the value written into b aliases the buffer the
                # other copy_ mutates. The pass must fall back to inserting
                # both copies at the end of the graph in their original
                # order.
                self.b.copy_(self.a.view(2, 2))
                self.a.add_(x)
                return x + 1

        model = to_edge(
            export(AliasedWriteBacksModule(), (torch.zeros(4),), strict=True)
        )
        gm, _ = insert_write_back_for_buffers_pass(model.exported_program())

        node_order = {node: i for i, node in enumerate(gm.graph.nodes)}
        copies = [
            node
            for node in gm.graph.nodes
            if node.target == torch.ops.aten.copy_.default
        ]
        self.assertEqual(len(copies), 2)
        # Both copies sit at the end of the graph, after all other compute.
        last_compute = max(
            node_order[node]
            for node in gm.graph.nodes
            if node.op == "call_function" and node not in copies
        )
        for copy_node in copies:
            self.assertGreater(node_order[copy_node], last_compute)
        # The copies keep their original (output-spec) order.
        output_args = gm.graph.output_node().args[0]
        self.assertEqual([output_args[0], output_args[1]], copies)

    def test_mutable_buffers_write_back_after_storage_sharing_reads(self) -> None:
        class StorageSharingReadModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("state", torch.zeros(4))

            def forward(self, x):
                # maximum's schema says its output aliases nothing, but a
                # _share_alloc_with_arg_idx annotation (the mark reinplace_pass
                # leaves on an annotation-only rewrite) makes the memory
                # planner place that output on the buffer's storage. The
                # write-back must then wait for the read of that output, not
                # just for the reads the schema can see.
                shared = torch.maximum(self.state, x)
                self.state.add_(x)
                return shared.sum() + x

        model = to_edge(
            export(StorageSharingReadModule(), (torch.zeros(4),), strict=True)
        )
        ep = model.exported_program()
        shared = [
            node
            for node in ep.graph.nodes
            if node.op == "call_function" and "maximum" in str(node.target)
        ]
        self.assertEqual(len(shared), 1)
        self.assertEqual(shared[0].args[0].op, "placeholder")
        shared[0].meta["_share_alloc_with_arg_idx"] = 0
        gm, _ = insert_write_back_for_buffers_pass(ep)

        node_order = {node: i for i, node in enumerate(gm.graph.nodes)}
        copies = [
            node
            for node in gm.graph.nodes
            if node.target == torch.ops.aten.copy_.default
        ]
        self.assertEqual(len(copies), 1)
        copy = copies[0]
        # Every reader of the storage-sharing output stays before the
        # write-back.
        readers = [
            user for user in shared[0].users if user is not copy and user.op != "output"
        ]
        self.assertTrue(readers)
        for user in readers:
            self.assertLess(node_order[user], node_order[copy])

    def test_mutable_buffers_write_back_no_inputs(self) -> None:
        class NoInputModule(torch.nn.Module):
            def forward(self):
                return torch.ones(3) * 2

        model = to_edge(export(NoInputModule(), (), strict=True))
        gm, _ = insert_write_back_for_buffers_pass(model.exported_program())

        # A graph with no placeholders has nothing to write back; the pass
        # must complete cleanly rather than assume an input exists.
        self.assertEqual(sum(node.op == "placeholder" for node in gm.graph.nodes), 0)

    def test_remove_quantized_op_noop_pass(self) -> None:
        class TestAddSliceNoop(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x = x + x
                x = x + x[:]
                return x

        class TestAddSliceNotNoop(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x = x + x
                x = x + x[:1]
                return x

        def count_dq_nodes(gm: torch.fx.GraphModule) -> int:
            return sum(
                (
                    node.target
                    in (
                        torch.ops.quantized_decomposed.dequantize_per_tensor.default,
                        exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
                    )
                )
                for node in gm.graph.nodes
            )

        def count_q_nodes(gm: torch.fx.GraphModule) -> int:
            return sum(
                (
                    node.target
                    in (
                        torch.ops.quantized_decomposed.quantize_per_tensor.default,
                        exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
                    )
                )
                for node in gm.graph.nodes
            )

        def quantize_model(
            m_eager: torch.nn.Module, example_inputs: Tuple[torch.Tensor]
        ) -> Tuple[EdgeProgramManager, int, int]:
            # program capture
            m = torch.export.export(m_eager, example_inputs, strict=True).module()

            quantizer = XNNPACKQuantizer()
            quantization_config = get_symmetric_quantization_config()
            quantizer.set_global(quantization_config)
            m = prepare_pt2e(m, quantizer)  # pyre-fixme[6]
            m = convert_pt2e(m, fold_quantize=True)
            ep = torch.export.export(m, example_inputs, strict=True)
            dq_nodes_pre = count_dq_nodes(ep.graph_module)
            q_nodes_pre = count_q_nodes(ep.graph_module)
            edge = to_edge(
                ep, compile_config=EdgeCompileConfig(_check_ir_validity=False)
            )
            return edge, dq_nodes_pre, q_nodes_pre

        example_inputs = (torch.randn(9, 8),)
        model = TestAddSliceNoop()
        m_eager = model.eval()
        edge, dq_nodes_pre, q_nodes_pre = quantize_model(m_eager, example_inputs)

        dq_nodes_post = count_dq_nodes(edge.exported_program().graph_module)
        q_nodes_post = count_q_nodes(edge.exported_program().graph_module)
        # One dq and one q node around the slice copy should have been removed.
        self.assertEqual(dq_nodes_pre - dq_nodes_post, 1)
        self.assertEqual(q_nodes_pre - q_nodes_post, 1)

        # Check that the slice_copy is removed by the RemoveNoopPass.
        for node in edge.exported_program().graph_module.graph.nodes:
            self.assertFalse("slice" in str(node.target))

        model = TestAddSliceNotNoop()
        m_eager = model.eval()
        edge, dq_nodes_pre, q_nodes_pre = quantize_model(m_eager, example_inputs)

        dq_nodes_post = count_dq_nodes(edge.exported_program().graph_module)
        q_nodes_post = count_q_nodes(edge.exported_program().graph_module)
        # One dq and one q node around the slice copy should have been removed.
        self.assertEqual(dq_nodes_pre, dq_nodes_post)
        self.assertEqual(q_nodes_pre, q_nodes_post)

        # Check that the slice_copy is not removed by the RemoveNoopPass.
        self.assertTrue(
            any(
                "slice" in str(node.target)
                for node in edge.exported_program().graph_module.graph.nodes
            )
        )

    def test_fold_redundant_dq_q_pass(self) -> None:
        graph = torch.fx.Graph()
        quantized_input = graph.placeholder("quantized_input")
        qparams = (0.25, 3, -128, 127, torch.int8)
        dequantize = graph.call_function(
            torch.ops.quantized_decomposed.dequantize_per_tensor.default,
            args=(quantized_input, *qparams),
        )
        quantize = graph.call_function(
            torch.ops.quantized_decomposed.quantize_per_tensor.default,
            args=(dequantize, *qparams),
        )
        graph.output(quantize)
        graph_module = torch.fx.GraphModule(torch.nn.Module(), graph)
        inputs = torch.arange(-128, 128, dtype=torch.int8)
        expected = graph_module(inputs)

        result = FoldRedundantDequantizeQuantizePass()(graph_module)

        self.assertTrue(result.modified)
        remaining_nodes = list(result.graph_module.graph.nodes)
        self.assertEqual(
            [node.op for node in remaining_nodes], ["placeholder", "output"]
        )
        self.assertEqual(remaining_nodes[-1].args, (quantized_input,))
        torch.testing.assert_close(result.graph_module(inputs), expected)
        self.assertFalse(FoldRedundantDequantizeQuantizePass()(graph_module).modified)

    def test_to_edge_quantized_dropout(self) -> None:
        class QuantizedDropout(torch.nn.Module):
            def __init__(self, dtype, per_channel):
                super().__init__()
                self.dtype = dtype
                self.per_channel = per_channel
                self.qmin = torch.iinfo(dtype).min
                self.qmax = torch.iinfo(dtype).max
                self.register_buffer("scales", torch.tensor([0.125, 0.25]))
                self.register_buffer("zero_points", torch.tensor([3, 3]))

            def forward(self, x):
                if self.per_channel:
                    q = torch.ops.quantized_decomposed.quantize_per_channel.default
                    dq = torch.ops.quantized_decomposed.dequantize_per_channel.default
                    params = (
                        self.scales,
                        self.zero_points,
                        0,
                        self.qmin,
                        self.qmax,
                        self.dtype,
                    )
                else:
                    q = torch.ops.quantized_decomposed.quantize_per_tensor.default
                    dq = torch.ops.quantized_decomposed.dequantize_per_tensor.default
                    params = (0.25, 3, self.qmin, self.qmax, self.dtype)
                x = dq(q(x, *params), *params)
                x = torch.nn.functional.dropout(x, p=0.5, training=False)
                return dq(q(x, *params), *params)

        inputs = (torch.randn(2, 16),)
        for lower, dtype, per_channel in itertools.product(
            (to_edge, to_edge_transform_and_lower),
            (torch.int8, torch.uint8, torch.int16, torch.int32),
            (False, True),
        ):
            with self.subTest(
                lower=lower.__name__, dtype=dtype, per_channel=per_channel
            ):
                model = QuantizedDropout(dtype, per_channel)
                ep = export(model, inputs, strict=True)
                self.assertTrue(
                    any(
                        n.target == torch.ops.aten.dropout.default
                        for n in ep.graph.nodes
                    )
                )
                edge = lower(ep).exported_program()
                targets = [str(n.target) for n in edge.graph.nodes]
                self.assertEqual(sum(".quantize_per_" in t for t in targets), 1)
                self.assertEqual(sum(".dequantize_per_" in t for t in targets), 1)
                self.assertFalse(any("dropout" in t for t in targets))
                torch.testing.assert_close(
                    edge.module()(*inputs), model(*inputs), rtol=0, atol=0
                )

    def test_dq_q_no_op_pass(self) -> None:
        class TestDqQ(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                dq = torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                    x, 1.0, 0, -128, 127, torch.int8
                )
                q = torch.ops.quantized_decomposed.quantize_per_tensor.default(
                    dq, 1.0, 0, -128, 127, torch.int8
                )
                return q

        model = TestDqQ()
        m_eager = model.eval()
        inputs = (torch.randint(-128, 128, (9, 8), dtype=torch.int8),)
        ep = torch.export.export(m_eager, inputs, strict=True)
        edge = to_edge(ep)
        self.assertFalse(
            any(
                "dequantize" in str(node.target)
                for node in edge.exported_program().graph_module.graph.nodes
            )
        )
        self.assertFalse(
            any(
                "quantize" in str(node.target)
                for node in edge.exported_program().graph_module.graph.nodes
            )
        )
        torch.testing.assert_close(
            edge.exported_program().module()(*inputs), m_eager(*inputs)
        )

    def test_dq_q_different_qparams(self) -> None:
        class TestDqQDifferentQParam(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                dq = torch.ops.quantized_decomposed.dequantize_per_tensor.default(
                    x, 1.0, 0, -128, 127, torch.int8
                )
                slice_copy_output = torch.ops.aten.slice_copy.Tensor(dq, 0, 0)
                q = torch.ops.quantized_decomposed.quantize_per_tensor.default(
                    slice_copy_output, 1.0, 0, -127, 127, torch.int8
                )
                return q

        model = TestDqQDifferentQParam()
        m_eager = model.eval()
        inputs = (torch.randint(-128, 128, (9, 8), dtype=torch.int8),)
        ep = torch.export.export(m_eager, inputs, strict=True)
        edge = to_edge(ep)
        print(edge.exported_program().graph_module.graph)
        # Check that the dq and q nodes are not touched by the RemoveNoopPass.
        self.assertTrue(
            any(
                "dequantize" in str(node.target)
                for node in edge.exported_program().graph_module.graph.nodes
            )
        )
        self.assertTrue(
            any(
                "quantize" in str(node.target)
                for node in edge.exported_program().graph_module.graph.nodes
            )
        )
        self.assertFalse(
            any(
                "slice" in str(node.target)
                for node in edge.exported_program().graph_module.graph.nodes
            )
        )

    def test_normalize_view_copy_base_pass(self) -> None:
        class ViewChain(torch.nn.Module):
            def forward(self, x):
                x = torch.ops.aten.view_copy.default(x, [30, 1])
                x = torch.ops.aten.view_copy.default(x, [5, 6])
                x = torch.ops.aten.view_copy.default(x, [2, 15])
                x = torch.ops.aten.view_copy.default(x, [3, -1])
                return x

        def is_view_copy(node: torch.fx.Node) -> bool:
            return (
                node.op == "call_function"
                and node.target == torch.ops.aten.view_copy.default
            )

        gm = export(ViewChain(), (torch.ones(30),), strict=True).graph_module

        # Check before transformation
        n_view_copy_before = 0
        n_view_copy_bases_before = 0
        for node in gm.graph.nodes:
            if is_view_copy(node):
                n_view_copy_before += 1
                base = node.args[0]
                if is_view_copy(base):
                    n_view_copy_bases_before += 1

        self.assertEqual(n_view_copy_before, 4)
        self.assertEqual(n_view_copy_bases_before, 3)

        # Do transformation
        p = NormalizeViewCopyBasePass()
        gm_res = p(gm)
        assert gm_res is not None
        gm = gm_res.graph_module

        # Check after transformation
        n_view_copy_after = 0
        n_view_copy_bases_after = 0
        for node in gm.graph.nodes:
            if is_view_copy(node):
                n_view_copy_after += 1
                base = node.args[0]
                if is_view_copy(base):
                    n_view_copy_bases_after += 1

        self.assertEqual(n_view_copy_after, 4)
        self.assertEqual(n_view_copy_bases_after, 0)

    def test_replace_view_copy_with_view_pass(self) -> None:  # noqa: C901
        # Helper functions
        def is_view_copy(node: torch.fx.Node) -> bool:
            return (
                node.op == "call_function"
                and node.target == torch.ops.aten.view_copy.default
            )

        def is_memory_view(node: torch.fx.Node) -> bool:
            return node.op == "call_function" and node.target == memory.view

        # Test example set up
        class TestViewCopies(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.parameter = torch.nn.Parameter(torch.ones(1))

            def forward(self, x):
                o1 = torch.ops.aten.view_copy.default(x, [1])
                o2 = torch.ops.aten.view_copy.default(self.parameter, [1])
                # view_copys at the end of a function are not replaced, so add
                # a computation before the end of the graph.
                return torch.ops.aten.add.Tensor(o1, o2)

        ep = torch.export.export(TestViewCopies(), args=(torch.ones(1),), strict=True)
        for node in ep.graph.nodes:
            if node.op == "placeholder":
                node.meta["spec"] = TensorSpec.from_tensor(torch.empty(1))
                node.meta["spec"].shape_dynamism = TensorShapeDynamism.STATIC

        # Run tests
        gm = ep.graph_module

        # Check before transformation
        FileCheck().check_count(
            "torch.ops.aten.view_copy.default", 2, exactly=True
        ).run(gm.code)
        FileCheck().check_count("executorch_exir_memory_view", 0, exactly=True).run(
            gm.code
        )

        # Do transformation
        p = ReplaceViewCopyWithViewPass()
        gm_res = p(gm)
        assert gm_res is not None
        gm = gm_res.graph_module

        # Check after transformation
        FileCheck().check_count(
            "torch.ops.aten.view_copy.default", 0, exactly=True
        ).run(gm.code)
        FileCheck().check_count("executorch_exir_memory_view", 2, exactly=True).run(
            gm.code
        )

    def test_constant_prop_pass_for_mutable_buffers(self) -> None:
        def count_adds(gm: torch.fx.GraphModule) -> int:
            return len(
                gm.graph.find_nodes(
                    op="call_function", target=exir_ops.edge.aten.add.Tensor
                )
            )

        class MutableStateModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("state", torch.zeros(1))

            def forward(self, x):
                x = x + self.state
                # Add 1 (constant) to state.
                self.state.add_(1)
                return x

        edge_manager = to_edge(
            export(MutableStateModule(), (torch.zeros(1),), strict=True)
        )
        self.assertEqual(count_adds(edge_manager.exported_program().graph_module), 2)
        edge_manager._edge_programs["forward"] = constant_prop_pass(
            edge_manager._edge_programs["forward"]
        )
        self.assertEqual(count_adds(edge_manager.exported_program().graph_module), 2)

    def test_constant_prop_pass_for_no_grad(self) -> None:
        class LSTM(torch.nn.Module):
            def __init__(self, input_size, hidden_size, num_layers):
                super(LSTM, self).__init__()
                self.hidden_size = hidden_size
                self.num_layers = num_layers
                self.lstm = torch.nn.LSTM(
                    input_size, hidden_size, num_layers, batch_first=True
                )

            def forward(self, text_tokens):
                # input: (seq_len, batch, input_size)
                lstm_out, (new_hidden_state, new_cell_state) = self.lstm(
                    input=text_tokens, hx=None
                )
                return lstm_out

        lstm = LSTM(input_size=200, hidden_size=203, num_layers=2)
        example_input = (torch.rand(2, 10, 200),)

        aten = torch.export.export(lstm, example_input, strict=False)
        _EDGE_COMPILE_CONFIG = exir.EdgeCompileConfig(
            _check_ir_validity=True,
            _skip_dim_order=True,  # TODO(T189114319): Reuse dim order op after solving the ios oss issue
        )

        edge_manager: EdgeProgramManager = to_edge(
            aten,
            compile_config=_EDGE_COMPILE_CONFIG,
        )
        new_ep = constant_prop_pass(edge_manager._edge_programs["forward"])
        _ = copy.deepcopy(new_ep.module_call_graph)

    def test_dim_order_revert_pass(self) -> None:
        aten_op_str = "torch.ops.aten._to_copy.default"
        edge_aten_op_str = "executorch_exir_dialects_edge__ops_aten__to_copy_default"
        edge_dim_order_op_str = "executorch_exir_dialects_edge__ops_dim_order_ops__to_dim_order_copy_default"

        class Module(torch.nn.Module):
            """
            A simple module that has a single to op that converts to channels last and then back to contiguous.
            Assuming contiguous input.
            """

            def __init__(self):
                super().__init__()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.to(memory_format=torch.channels_last).to(
                    memory_format=torch.contiguous_format
                ) + x.to(memory_format=torch.channels_last).to(
                    memory_format=torch.contiguous_format
                )

            @staticmethod
            def to_copy_count():
                return 4

        def _do_checks(
            test_str: str, allowed: str, allowed_count: int, not_allowed_list: List[str]
        ) -> None:
            for not_allowed in not_allowed_list:
                FileCheck().check_count(allowed, allowed_count, exactly=True).check_not(
                    not_allowed
                ).run(test_str)

        m = Module()
        n = m.to_copy_count()
        input = torch.randn([2, 3, 4, 5]).to(memory_format=torch.contiguous_format)

        # 1. vanilla export, no edge ops
        ep = export(m, (input,), strict=True).run_decompositions({})
        _do_checks(
            ep.graph_module.code,
            aten_op_str,
            n,
            [edge_aten_op_str, edge_dim_order_op_str],
        )

        # 2a. to edge without dim orders, we should see edge aten ops but not dim order ops
        edge_prog = to_edge(
            ep, compile_config=exir.EdgeCompileConfig(_skip_dim_order=True)
        )._edge_programs["forward"]
        _do_checks(
            edge_prog.graph_module.code,
            edge_aten_op_str,
            n,
            [aten_op_str, edge_dim_order_op_str],
        )

        # 3a. expect no change after the pass, we should see edge aten ops but not dim order ops
        new_res = DimOrderOpsRevertPass()(edge_prog.graph_module)
        self.assertIsNotNone(new_res)
        _do_checks(
            new_res.graph_module.code,
            edge_aten_op_str,
            n,
            [aten_op_str, edge_dim_order_op_str],
        )

        # 2b. let's try with dim order enabled, we should see edge dim order ops but not edge aten ops
        edge_prog_dim_order = to_edge(
            ep, compile_config=exir.EdgeCompileConfig(_skip_dim_order=False)
        )._edge_programs["forward"]
        _do_checks(
            edge_prog_dim_order.graph_module.code,
            edge_dim_order_op_str,
            n,
            [aten_op_str, edge_aten_op_str],
        )

        # 3b. expect edge aten ops after the pass, we should see not see the edge dim order ops
        new_res_dim_order = DimOrderOpsRevertPass()(edge_prog_dim_order.graph_module)
        self.assertIsNotNone(new_res_dim_order)
        _do_checks(
            new_res_dim_order.graph_module.code,
            edge_aten_op_str,
            n,
            [aten_op_str, edge_dim_order_op_str],
        )

        output_no_dim_order = new_res.graph_module(input)
        output_no_dim_order_revert = new_res_dim_order.graph_module(input)
        self.assertTrue(
            torch.allclose(output_no_dim_order[0], output_no_dim_order_revert[0])
        )

    def test_constant_prop_pass_none(self) -> None:
        """
        This checks that None arguments are treated as constants in constant_prop_pass.
        """

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.cst = torch.ones(3, 3, 3, dtype=torch.int8)
                self.w = torch.ones(3, 3, 3, dtype=torch.int8)

            def forward(self, x):
                # Note: using e.g aten.linear would not work as None is not in the graph
                a = torch.ops.aten.convolution.default(
                    self.cst, self.w, None, [1], [0], [1], False, [0], 1
                )
                return a + x

        mod = M()
        x = torch.randn([3, 3, 3])
        mod(x)
        edge = to_edge(
            export(mod, (x,), strict=True),
            compile_config=exir.EdgeCompileConfig(_check_ir_validity=False),
        )
        # 2 constants: self.w and self.cst
        self.assertEqual(2, len(edge.exported_program().constants))
        pass_result = constant_prop_pass(edge.exported_program())
        # 1 constant: a (= self.w @ self.cst)
        self.assertEqual(1, len(pass_result.constants))

    def test_constant_prop_pass_skips_nondeterministic_ops(self) -> None:
        """
        Ops that draw from the RNG take no tensor inputs, so they look constant
        to the pass. They have to stay in the graph: folding one would freeze a
        single random draw into the program.
        """

        class RandomAdd(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + torch.rand(4)

        x = torch.zeros(4)
        edge = to_edge(export(RandomAdd(), (x,), strict=True))
        new_ep = constant_prop_pass(edge.exported_program())

        rand_nodes = [
            node
            for node in new_ep.graph.nodes
            if node.target == exir_ops.edge.aten.rand.default
        ]
        self.assertEqual(len(rand_nodes), 1)
        self.assertEqual(len(new_ep.constants), 0)
        module = new_ep.module()
        self.assertFalse(torch.equal(module(x), module(x)))

    def test_constant_prop_pass_keeps_tensor_written_in_place(self) -> None:
        """
        torch.export keeps in-place ops. A tensor or buffer that one writes,
        directly, through a view, as an out= argument, in a list or inside a
        no_grad or autocast block, has to stay a runtime tensor, or the folded
        value is wrong and decomposing can fail.
        """

        class WrittenInPlace(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                for name in "bcdef":
                    self.register_buffer(name, torch.zeros(6))

            def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                t = torch.zeros(2, 6)
                rows = t.unbind(0)
                rows[0].add_(x)
                out = torch.zeros(6)
                torch.mul(x, 2, out=out)
                listed = torch.zeros(6)
                torch._foreach_add_([listed], [x])
                self.b[1:3].copy_(x[:2])
                no_grad = torch.zeros(6)
                with torch.no_grad():
                    no_grad[1:3] = x[:2]
                    self.c[1:3].copy_(x[:2])
                autocast = torch.zeros(6)
                with torch.autocast("cpu", enabled=False):
                    autocast[2:4] = x[:2]
                nested = torch.zeros(6)
                with torch.no_grad():
                    with torch.autocast("cpu", enabled=False):
                        nested[1:3] = x[:2]
                torch.atleast_2d(self.d)[0].add_(x)
                torch.meshgrid(self.e, x[:1], indexing="ij")[0][:, 0].add_(x)
                torch.broadcast_tensors(self.f, x.view(1, 6))[0][0].add_(x)
                written = rows[0] + rows[1] + out + listed + no_grad + autocast + nested
                buffers = self.b + self.c + self.d + self.e + self.f
                return written + buffers * 2, self.b

        x = torch.randn(6)
        ep = constant_prop_pass(export(WrittenInPlace(), (x,), strict=False))
        self.assertEqual(len(ep.constants), 0)
        torch.testing.assert_close(ep.module()(x), WrittenInPlace()(x))

        # A saved and loaded program no longer shares storage between views.
        class WrittenThroughSlice(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("b", torch.zeros(4))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                self.b[:2].copy_(x)
                return self.b * 2

        x = torch.randn(2)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "written.pt2")
            torch.export.save(export(WrittenThroughSlice(), (x,), strict=False), path)
            ep = constant_prop_pass(torch.export.load(path))
        torch.testing.assert_close(ep.module()(x), WrittenThroughSlice()(x))

    def test_constant_prop_pass_detaches_folded_parameters(self) -> None:
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.randn(4, 4))

            def forward(self, x):
                # `to` with the same dtype returns the parameter itself.
                return x + self.w.t() + self.w.to(torch.float32)

        m = M()
        x = torch.randn(4, 4)
        new_ep = constant_prop_pass(export(m, (x,), strict=True))

        targets = [node.target for node in new_ep.graph.nodes]
        self.assertNotIn(torch.ops.aten.t.default, targets)
        self.assertNotIn(torch.ops.aten.to.dtype, targets)
        self.assertTrue(torch.allclose(new_ep.module()(x), m(x)))
        copy.deepcopy(to_edge(new_ep).exported_program())

    def test_constant_prop_pass_keeps_scalar_read_at_runtime(self) -> None:
        """
        A non-tensor value cannot become a constant placeholder. When a node
        outside the fold or the program output reads one, it stays in the
        graph, while the tensors computed from it still fold. A non-tensor
        value read only by folded nodes folds away.
        """

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("n", torch.tensor(1))
                self.register_buffer("s", torch.tensor(2.0))
                self.register_buffer("k", torch.tensor(3))
                self.w = torch.nn.Parameter(torch.randn(4, 3))

            def forward(self, x):
                n = (self.n * 2).item() + 1
                torch._check(n >= 1)
                torch._check(n <= x.shape[0])
                # The first reader of `n` is folded, a later one is not.
                w = (self.w * self.s.item())[:n]
                return x[:n] * w, self.k.item()

        m = M()
        x = torch.randn(4, 3)
        new_ep = constant_prop_pass(export(m, (x,), strict=True))

        targets = [node.target for node in new_ep.graph.nodes]
        self.assertEqual(targets.count(torch.ops.aten.item.default), 2)
        self.assertIn(torch.ops.aten._assert_scalar.default, targets)
        self.assertEqual(targets.count(torch.ops.aten.mul.Tensor), 1)
        self.assertEqual(targets.count(torch.ops.aten.slice.Tensor), 1)
        self.assertNotIn("s", new_ep.state_dict)
        out, k = new_ep.module()(x)
        expected_out, expected_k = m(x)
        self.assertTrue(torch.allclose(out, expected_out))
        self.assertEqual(k, expected_k)
        to_edge(new_ep).to_executorch()

    def test_constant_prop_pass_zero_stride_tensors(self) -> None:
        """
        Test that constant propagation correctly handles tensors with zero strides
        by converting them to contiguous tensors. Zero-stride tensors can be created
        by operations like expand() and are not supported by ExecuTorch.
        """

        class ZeroStrideModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.const_param = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0]))

            def forward(self, x):
                unsqueezed = self.const_param.unsqueeze(
                    1
                )  # Shape: (3, 1), strides: (1, 1)
                # expand creates zero-stride tensor
                expanded = unsqueezed.expand(3, 5)  # Shape: (3, 5), strides: (1, 0)

                # Use the expanded tensor with the input to prevent elimination
                result = x + expanded.sum()
                return result

        model = ZeroStrideModel()
        x = torch.randn(3, 5)
        exported = torch.export.export(model, (x,))

        # Before constant prop: verify we have the parameter
        self.assertIn("const_param", exported.state_dict)

        const_prop_result = constant_prop_pass(exported)
        lowered = to_edge_transform_and_lower(
            const_prop_result,
            partitioner=[XnnpackPartitioner()],
        )

        # Should go through
        lowered.to_executorch(get_xnnpack_executorch_backend_config([SpecPropPass()]))
        self.assertGreater(len(const_prop_result.constants), 0)

        # Find the propagated constant tensor
        prop_tensor = None
        for constant_name, constant_tensor in const_prop_result.constants.items():
            if constant_name.startswith("_prop_tensor_constant"):
                prop_tensor = constant_tensor
                break

        # Verify the propagated tensor exists and has no zero strides
        self.assertIsNotNone(prop_tensor)
        self.assertNotIn(
            0,
            prop_tensor.stride(),
            f"Propagated tensor still has zero stride: {prop_tensor.stride()}",
        )

        # Verify the tensor is contiguous
        self.assertTrue(
            prop_tensor.is_contiguous(),
            f"Propagated tensor is not contiguous: {prop_tensor.stride()}",
        )

    def _operator_names(self, et) -> List[str]:
        return [
            op.name
            for plan in et.executorch_program.execution_plan
            for op in plan.operators
        ]

    def _constant_bytes(self, et) -> int:
        return sum(
            len(buffer.storage) for buffer in et.executorch_program.constant_buffer
        )

    def test_fold_constant_transposes_is_off_by_default(self) -> None:
        model = MLP(n_layer=2).eval()
        exported = export(model, model.get_random_inputs(), strict=True)

        default = to_edge(exported).to_executorch()
        unfolded = to_edge(exported).to_executorch(
            ExecutorchBackendConfig(fold_constant_transposes=False)
        )

        self.assertIn("aten::permute_copy", self._operator_names(default))
        self.assertEqual(default.buffer, unfolded.buffer)

    def test_fold_constant_transposes_folds_linear_weight(self) -> None:
        model = MLP(n_layer=2).eval()
        exported = export(model, model.get_random_inputs(), strict=True)

        folded = to_edge(exported).to_executorch(
            ExecutorchBackendConfig(fold_constant_transposes=True)
        )
        self.assertNotIn("aten::permute_copy", self._operator_names(folded))

        unfolded = to_edge(exported).to_executorch(
            ExecutorchBackendConfig(fold_constant_transposes=False)
        )
        self.assertIn("aten::permute_copy", self._operator_names(unfolded))
        self.assertLessEqual(
            self._constant_bytes(folded), self._constant_bytes(unfolded)
        )
        # The folded program does not keep the replaced weights alive.
        program = folded.exported_program()
        used = {spec.target for spec in program.graph_signature.input_specs}
        self.assertLessEqual(set(program.state_dict) | set(program.constants), used)
        inputs = model.get_random_inputs()
        expected = _load_for_executorch_from_buffer(unfolded.buffer).forward(inputs)
        actual = _load_for_executorch_from_buffer(folded.buffer).forward(inputs)
        self.assertTrue(torch.equal(actual[0], expected[0]))

    def test_fold_constant_transposes_folds_t_copy_and_transpose_copy(self) -> None:
        class Transposes(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Parameter(torch.randn(4, 3))
                self.b = torch.nn.Parameter(torch.randn(4, 3))

            def forward(self, x):
                return (
                    x + torch.ops.aten.t_copy.default(self.a),
                    x + torch.ops.aten.transpose_copy.int(self.b, 0, 1),
                )

        exported = export(Transposes().eval(), (torch.randn(3, 4),), strict=True)
        # Without this, both ops are decomposed to permute_copy.
        compile_config = EdgeCompileConfig(
            preserve_ops=[
                torch.ops.aten.t_copy.default,
                torch.ops.aten.transpose_copy.int,
            ]
        )

        unfolded = to_edge(exported, compile_config=compile_config).to_executorch(
            ExecutorchBackendConfig(fold_constant_transposes=False)
        )
        folded = to_edge(exported, compile_config=compile_config).to_executorch(
            ExecutorchBackendConfig(fold_constant_transposes=True)
        )

        self.assertIn("aten::t_copy", self._operator_names(unfolded))
        self.assertIn("aten::transpose_copy", self._operator_names(unfolded))
        self.assertNotIn("aten::t_copy", self._operator_names(folded))
        self.assertNotIn("aten::transpose_copy", self._operator_names(folded))
        inputs = (torch.randn(3, 4),)
        expected = _load_for_executorch_from_buffer(unfolded.buffer).forward(inputs)
        actual = _load_for_executorch_from_buffer(folded.buffer).forward(inputs)
        for a, e in zip(actual, expected):
            self.assertTrue(torch.equal(a, e))

    def test_fold_constant_transposes_folds_shared_weight_once(self) -> None:
        class Project(torch.nn.Module):
            def __init__(self, weight):
                super().__init__()
                self.weight = weight

            def forward(self, x):
                return torch.nn.functional.linear(x, self.weight)

        weight = torch.nn.Parameter(torch.randn(8, 4))
        programs = {
            "a": export(Project(weight), (torch.randn(1, 4),), strict=True),
            "b": export(Project(weight), (torch.randn(2, 4),), strict=True),
        }

        unfolded = to_edge(programs).to_executorch(
            ExecutorchBackendConfig(fold_constant_transposes=False)
        )
        folded = to_edge(programs).to_executorch(
            ExecutorchBackendConfig(fold_constant_transposes=True)
        )

        self.assertNotIn("aten::permute_copy", self._operator_names(folded))
        self.assertEqual(self._constant_bytes(folded), self._constant_bytes(unfolded))
        (a,) = folded.exported_program("a").constants.values()
        (b,) = folded.exported_program("b").constants.values()
        self.assertIs(a, b)

    def test_fold_constant_transposes_keeps_weight_used_elsewhere(self) -> None:
        class TiedWeights(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(100, 16)

            def forward(self, hidden, tokens):
                logits = torch.nn.functional.linear(hidden, self.embedding.weight)
                return logits, self.embedding(tokens)

        model = TiedWeights().eval()
        inputs = (torch.randn(1, 16), torch.randint(0, 100, (1, 4)))
        exported = export(model, inputs, strict=True)

        unfolded = to_edge(exported).to_executorch(
            ExecutorchBackendConfig(fold_constant_transposes=False)
        )
        folded = to_edge(exported).to_executorch(
            ExecutorchBackendConfig(fold_constant_transposes=True)
        )

        self.assertIn("aten::permute_copy", self._operator_names(folded))
        self.assertEqual(folded.buffer, unfolded.buffer)

    def test_fold_constant_transposes_keeps_weight_another_method_reads(
        self,
    ) -> None:
        class Project(torch.nn.Module):
            def __init__(self, weight):
                super().__init__()
                self.weight = weight

            def forward(self, x):
                return torch.nn.functional.linear(x, self.weight)

        class Lookup(torch.nn.Module):
            def __init__(self, weight):
                super().__init__()
                self.weight = weight

            def forward(self, tokens):
                return torch.nn.functional.embedding(tokens, self.weight)

        weight = torch.nn.Parameter(torch.randn(100, 16))
        programs = {
            "project": export(Project(weight), (torch.randn(1, 16),), strict=True),
            "lookup": export(
                Lookup(weight), (torch.randint(0, 100, (1, 4)),), strict=True
            ),
        }

        unfolded = to_edge(programs).to_executorch(
            ExecutorchBackendConfig(fold_constant_transposes=False)
        )
        folded = to_edge(programs).to_executorch(
            ExecutorchBackendConfig(fold_constant_transposes=True)
        )

        self.assertIn("aten::permute_copy", self._operator_names(folded))
        self.assertEqual(folded.buffer, unfolded.buffer)

    def test_fold_constant_transposes_keeps_external_constants(self) -> None:
        model = MLP(n_layer=1).eval()
        exported = export(model, model.get_random_inputs(), strict=True)

        et = to_edge(exported).to_executorch(
            ExecutorchBackendConfig(
                external_constants=True, fold_constant_transposes=True
            )
        )

        self.assertIn("aten::permute_copy", self._operator_names(et))

    def test_fold_constant_transposes_folds_lifted_constant(self) -> None:
        class Project(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.randn(4, 3)

            def forward(self, x):
                return x @ self.weight.t()

        exported = export(Project(), (torch.randn(2, 3),), strict=True)

        unfolded = to_edge(exported).to_executorch(
            ExecutorchBackendConfig(fold_constant_transposes=False)
        )
        folded = to_edge(exported).to_executorch(
            ExecutorchBackendConfig(fold_constant_transposes=True)
        )

        self.assertIn("aten::permute_copy", self._operator_names(unfolded))
        self.assertNotIn("aten::permute_copy", self._operator_names(folded))

    def test_fold_constant_transposes_keeps_weight_with_same_bytes(self) -> None:
        class SameBytes(torch.nn.Module):
            def __init__(self):
                super().__init__()
                values = torch.randn(4, 4)
                self.weight = torch.nn.Parameter(values.clone())
                self.other = torch.nn.Parameter(values)

            def forward(self, x):
                return torch.nn.functional.linear(x, self.weight) + self.other.sum()

        exported = export(SameBytes().eval(), (torch.randn(1, 4),), strict=True)

        unfolded = to_edge(exported).to_executorch(
            ExecutorchBackendConfig(fold_constant_transposes=False)
        )
        folded = to_edge(exported).to_executorch(
            ExecutorchBackendConfig(fold_constant_transposes=True)
        )

        self.assertEqual(folded.buffer, unfolded.buffer)

    def test_fold_constant_transposes_keeps_weight_transposed_two_ways(
        self,
    ) -> None:
        class Permute(torch.nn.Module):
            def __init__(self, weight, dims):
                super().__init__()
                self.weight = weight
                self.dims = dims

            def forward(self, x):
                return x + self.weight.permute(self.dims)

        weight = torch.nn.Parameter(torch.randn(2, 3, 4))
        programs = {
            "a": export(Permute(weight, (1, 0, 2)), (torch.randn(3, 2, 4),)),
            "b": export(Permute(weight, (2, 1, 0)), (torch.randn(4, 3, 2),)),
        }

        unfolded = to_edge(programs).to_executorch(
            ExecutorchBackendConfig(fold_constant_transposes=False)
        )
        folded = to_edge(programs).to_executorch(
            ExecutorchBackendConfig(fold_constant_transposes=True)
        )

        self.assertEqual(folded.buffer, unfolded.buffer)

    def test_fold_constant_transposes_updates_edge_manager_for_every_method(
        self,
    ) -> None:
        class Project(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(3, 4)
                # A lifted tensor constant, so the constants dict is not empty.
                self.weight = torch.randn(4, 3)

            def forward(self, x):
                return self.linear(x) + x @ self.weight.t()

        class Add(torch.nn.Module):
            def forward(self, x):
                return x + x

        edge = to_edge(
            {
                "project": export(Project().eval(), (torch.randn(2, 3),), strict=True),
                "add": export(Add(), (torch.randn(2, 3),), strict=True),
            }
        )
        original = edge.exported_program("project")
        state_dict = set(original.state_dict)
        # The transformed manager shares the constants dict with edge.
        constants = set(
            edge.transform([ExportPass()]).exported_program("project").constants
        )

        et = edge.to_executorch(ExecutorchBackendConfig(fold_constant_transposes=True))

        self.assertNotIn("aten::permute_copy", self._operator_names(et))
        for method in ("project", "add"):
            self.assertIs(edge.exported_program(method), et.exported_program(method))
        # The fold changes a copy, so what original shares is left consistent.
        self.assertEqual(set(original.constants), constants)
        self.assertEqual(set(original.state_dict), state_dict)
        # The copy shares the weights it keeps instead of copying them.
        self.assertIs(
            et.exported_program("project").state_dict["linear.bias"],
            original.state_dict["linear.bias"],
        )
        self.assertLessEqual(
            {spec.arg.name for spec in original.graph_signature.input_specs},
            {node.name for node in original.graph.find_nodes(op="placeholder")},
        )

    def test_fold_constant_transposes_with_non_leaf_example_input(self) -> None:
        # A tensor that requires grad and is not a leaf cannot be deep-copied.
        x = torch.randn(2, 3, requires_grad=True) * 2
        edge = to_edge(export(torch.nn.Linear(3, 4).eval(), (x,), strict=True))

        et = edge.to_executorch(ExecutorchBackendConfig(fold_constant_transposes=True))

        self.assertNotIn("aten::permute_copy", self._operator_names(et))

    def test_fold_constant_transposes_keeps_weight_a_constant_method_returns(
        self,
    ) -> None:
        model = torch.nn.Linear(16, 8).eval()
        exported = export(model, (torch.randn(1, 16),), strict=True)
        constant_methods = {"weight": model.weight.detach()}

        unfolded = to_edge(exported, constant_methods=constant_methods).to_executorch(
            ExecutorchBackendConfig(fold_constant_transposes=False)
        )
        folded = to_edge(exported, constant_methods=constant_methods).to_executorch(
            ExecutorchBackendConfig(fold_constant_transposes=True)
        )

        self.assertIn("aten::permute_copy", self._operator_names(folded))
        self.assertEqual(folded.buffer, unfolded.buffer)

    def test_fold_constant_transposes_keeps_buffer(self) -> None:
        class AddTransposedBuffer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("weight", torch.randn(4, 3))

            def forward(self, x):
                return x + self.weight.t()

        exported = export(AddTransposedBuffer(), (torch.randn(3, 4),), strict=True)

        et = to_edge(exported).to_executorch(
            ExecutorchBackendConfig(fold_constant_transposes=True)
        )

        self.assertIn("aten::permute_copy", self._operator_names(et))

    def test_fold_constant_transposes_keeps_non_cpu_weight(self) -> None:
        # Two weights of one size would make the fold compare their bytes,
        # which it cannot read on this device. The emitter reports it instead.
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
        model = model.to("meta")
        edge = to_edge(export(model, (torch.ones(2, 4, device="meta"),), strict=True))

        with self.assertRaisesRegex(InternalError, "on device 'meta'"):
            edge.to_executorch(ExecutorchBackendConfig(fold_constant_transposes=True))

    def test_fold_constant_transposes_ignores_non_cpu_constant_it_keeps(
        self,
    ) -> None:
        class AddWeight(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(4, 4, device="meta"))

            def forward(self, x):
                return x + self.weight

        # Each meta tensor has the size of the weight that folds.
        fold = export(torch.nn.Linear(4, 4, bias=False), (torch.randn(1, 4),))
        add = export(AddWeight(), (torch.ones(4, 4, device="meta"),))
        for programs, constant_methods in (
            ({"fold": fold, "add": add}, None),
            ({"fold": fold}, {"weight": torch.randn(4, 4, device="meta")}),
        ):
            edge = to_edge(programs, constant_methods=constant_methods)
            with self.assertRaisesRegex(InternalError, "on device 'meta'"):
                edge.to_executorch(
                    ExecutorchBackendConfig(fold_constant_transposes=True)
                )

    def test_fold_constant_transposes_keeps_transpose_written_in_place(
        self,
    ) -> None:
        class ScaleTransposed(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(4, 3))

            def forward(self, x):
                transposed = torch.t_copy(self.weight)
                torch.ops.DO_NOT_USE_TEST_ONLY.scale_in_place(transposed)
                return x @ transposed

        exported = export(ScaleTransposed().eval(), (torch.randn(2, 3),))
        # Without this, t_copy is decomposed to a permute_copy and a clone, and
        # the op writes the clone.
        compile_config = EdgeCompileConfig(preserve_ops=[torch.ops.aten.t_copy.default])

        unfolded = to_edge(exported, compile_config=compile_config).to_executorch(
            ExecutorchBackendConfig(fold_constant_transposes=False)
        )
        folded = to_edge(exported, compile_config=compile_config).to_executorch(
            ExecutorchBackendConfig(fold_constant_transposes=True)
        )

        self.assertEqual(folded.buffer, unfolded.buffer)

    def test_fold_constant_transposes_keeps_returned_transpose(self) -> None:
        class ReturnTransposed(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(4, 3))

            def forward(self, x):
                return x + 1, self.weight.t()

        exported = export(ReturnTransposed().eval(), (torch.randn(2),), strict=True)

        et = to_edge(exported).to_executorch(
            ExecutorchBackendConfig(fold_constant_transposes=True)
        )

        self.assertIn("aten::permute_copy", self._operator_names(et))

    def test_fold_constant_transposes_keeps_delegate_input(self) -> None:
        class AddTransposed(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(4, 3))

            def forward(self, x):
                return x + self.weight.t()

        exported = export(AddTransposed().eval(), (torch.randn(3, 4),), strict=True)

        et = to_edge_transform_and_lower(
            exported, partitioner=[AddMulPartitionerDemo()]
        ).to_executorch(ExecutorchBackendConfig(fold_constant_transposes=True))

        self.assertIn("aten::permute_copy", self._operator_names(et))

    def test_fold_constant_transposes_folds_next_to_delegate(self) -> None:
        class PartlyDelegated(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.delegated = torch.nn.Linear(4, 4)
                # XNNPACK does not take float64, so this layer stays portable.
                self.portable = torch.nn.Linear(4, 2).double()

            def forward(self, x):
                return self.portable(self.delegated(x).double())

        exported = export(PartlyDelegated().eval(), (torch.randn(1, 4),), strict=True)

        unfolded = to_edge_transform_and_lower(
            exported, partitioner=[XnnpackPartitioner()]
        ).to_executorch(ExecutorchBackendConfig(fold_constant_transposes=False))
        folded = to_edge_transform_and_lower(
            exported, partitioner=[XnnpackPartitioner()]
        ).to_executorch(ExecutorchBackendConfig(fold_constant_transposes=True))

        self.assertEqual(len(folded.executorch_program.execution_plan[0].delegates), 1)
        self.assertIn("aten::permute_copy", self._operator_names(unfolded))
        self.assertNotIn("aten::permute_copy", self._operator_names(folded))
        inputs = (torch.randn(1, 4),)
        expected = _load_for_executorch_from_buffer(unfolded.buffer).forward(inputs)
        actual = _load_for_executorch_from_buffer(folded.buffer).forward(inputs)
        self.assertTrue(torch.equal(actual[0], expected[0]))

    def test_fold_constant_transposes_cannot_be_undone_on_the_same_manager(
        self,
    ) -> None:
        model = torch.nn.Linear(4, 4).eval().requires_grad_(False)
        edge = to_edge(export(model, (torch.randn(1, 4),), strict=True))
        edge.to_executorch(ExecutorchBackendConfig(fold_constant_transposes=True))

        for config in (
            ExecutorchBackendConfig(fold_constant_transposes=False),
            ExecutorchBackendConfig(
                external_constants=True, fold_constant_transposes=True
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "folded weight transposes"):
                edge.to_executorch(config)
        # A manager that folded nothing can still change these settings.
        edge = to_edge(export(Mul(), Mul().get_random_inputs(), strict=True))
        edge.to_executorch(ExecutorchBackendConfig(fold_constant_transposes=True))
        edge.to_executorch(ExecutorchBackendConfig(external_constants=True))

    class AddConstant(torch.nn.Module):
        def __init__(self, constant: torch.Tensor, use_buffer: bool = False):
            super().__init__()
            if use_buffer:
                self.register_buffer("constant", constant)
            else:
                self.constant = constant

        def forward(self, x):
            return x + self.constant

    def test_convert_constant_dim_order_noop(self):
        """
        Verify that the convert_constant_dim_order_pass does not modify
        constant tensors in contiguous or channels last format.
        """

        memory_formats = [
            torch.contiguous_format,
            torch.channels_last,
        ]

        use_buffer_options = [False, True]

        for memory_format, use_buffer in itertools.product(
            memory_formats, use_buffer_options
        ):
            constant = torch.randn(2, 3, 4, 5).to(memory_format=memory_format)
            model = self.AddConstant(constant, use_buffer=use_buffer)
            inputs = (torch.randn(2, 3, 4, 5).to(memory_format=memory_format),)

            ep = torch.export.export(model, inputs)
            modified_ep = (
                convert_constant_dim_order_pass.convert_constant_dim_order_pass(
                    copy.deepcopy(ep)
                )
            )

            # Check the outputs - they should match in both data and dim order.
            original_outputs = ep.module()(*inputs)
            modified_outputs = modified_ep.module()(*inputs)

            torch.testing.assert_close(
                original_outputs, modified_outputs, check_stride=True
            )

            # Verify that the constant/buffer tensor is not modified. The interface for
            # constants and buffers is just different enough to make it hard to unify the
            # below logic.
            if use_buffer:
                original_buffers = dict(ep.named_buffers())
                modified_buffers = dict(modified_ep.named_buffers())

                self.assertEqual(len(original_buffers), 1)
                self.assertEqual(len(modified_buffers), 1)

                buffer_key = next(iter(original_buffers.keys()))
                original_buffer = original_buffers[buffer_key]
                modified_buffer = modified_buffers[buffer_key]

                torch.testing.assert_close(
                    original_buffer, modified_buffer, check_stride=True
                )
            else:
                self.assertEqual(len(ep.constants), 1)
                self.assertEqual(len(modified_ep.constants), 1)

                const_key = next(iter(ep.constants.keys()))
                original_const = ep.constants[const_key]
                modified_const = modified_ep.constants[const_key]

                torch.testing.assert_close(
                    original_const, modified_const, check_stride=True
                )

    def test_convert_constant_dim_order_to_contiguous(self):
        """
        Verify that the convert_constant_dim_order_pass converts constant/buffer
        tensors with dim orders / memory formats outside the allowed list
        (contiguous and channels_last) to contiguous.
        """

        # Test cases using transpose/permute to create non-contiguous tensors.
        # Each case is (base_shape, permutation, description) where we create a
        # contiguous tensor of base_shape and then permute/transpose it.
        test_cases = [
            # Rank 2 - transposed matrix (non-contiguous strides)
            ((5, 4), (1, 0), "2D transposed"),
            # Rank 3 - permuted dimensions
            ((4, 3, 2), (2, 0, 1), "3D permuted"),
            # Rank 3 - another permutation
            ((2, 4, 3), (1, 2, 0), "3D permuted v2"),
            # Rank 4 - permuted (not contiguous, not channels_last)
            ((5, 4, 3, 2), (3, 1, 0, 2), "4D permuted"),
            # Rank 5 - permuted
            ((6, 5, 4, 3, 2), (4, 2, 0, 3, 1), "5D permuted"),
        ]

        use_buffer_options = [False, True]

        for (base_shape, permutation, description), use_buffer in itertools.product(
            test_cases, use_buffer_options
        ):
            with self.subTest(description=description, use_buffer=use_buffer):
                # Create a contiguous tensor and permute it to make it non-contiguous
                base_tensor = torch.randn(base_shape)
                constant = base_tensor.permute(permutation)

                # Sanity check the tensor construction
                self.assertFalse(
                    constant.is_contiguous(),
                    "Test setup error: tensor should be non-contiguous",
                )

                model = self.AddConstant(constant, use_buffer=use_buffer)
                inputs = (torch.randn(constant.shape),)

                ep = torch.export.export(model, inputs)
                modified_ep = (
                    convert_constant_dim_order_pass.convert_constant_dim_order_pass(
                        copy.deepcopy(ep)
                    )
                )

                # Check the outputs - they should match in data.
                original_outputs = ep.module()(*inputs)
                modified_outputs = modified_ep.module()(*inputs)
                torch.testing.assert_close(original_outputs, modified_outputs)

                # Verify that the constant/buffer tensor is now contiguous.
                if use_buffer:
                    modified_buffers = dict(modified_ep.named_buffers())
                    self.assertEqual(len(modified_buffers), 1)

                    buffer_key = next(iter(modified_buffers.keys()))
                    modified_buffer = modified_buffers[buffer_key]

                    self.assertTrue(
                        modified_buffer.is_contiguous(),
                        f"Buffer should be contiguous after pass, got strides {modified_buffer.stride()}",
                    )
                else:
                    self.assertEqual(len(modified_ep.constants), 1)

                    const_key = next(iter(modified_ep.constants.keys()))
                    modified_const = modified_ep.constants[const_key]

                    self.assertTrue(
                        modified_const.is_contiguous(),
                        f"Constant should be contiguous after pass, got strides {modified_const.stride()}",
                    )

    def test_convert_constant_dim_order_parameter(self):
        """
        Verify that the convert_constant_dim_order_pass converts a parameter
        outside the allowed dim orders to contiguous, keeps it a parameter, and
        leaves a channels-last parameter as it is.
        """

        class AddParameter(torch.nn.Module):
            def __init__(self, weight: torch.Tensor):
                super().__init__()
                self.weight = torch.nn.Parameter(weight)

            def forward(self, x):
                return x + self.weight

        weights = {
            "transposed": (torch.randn(5, 4).t(), True),
            "channels_last": (
                torch.randn(2, 3, 4, 5).to(memory_format=torch.channels_last),
                False,
            ),
        }
        for description, (weight, converted) in weights.items():
            with self.subTest(description=description):
                inputs = (torch.randn(weight.shape),)
                ep = torch.export.export(AddParameter(weight), inputs)
                logs = (
                    self.assertLogs(convert_constant_dim_order_pass.logger, "WARNING")
                    if converted
                    else self.assertNoLogs(convert_constant_dim_order_pass.logger)
                )
                with logs as captured:
                    modified_ep = (
                        convert_constant_dim_order_pass.convert_constant_dim_order_pass(
                            copy.deepcopy(ep)
                        )
                    )
                if converted:
                    self.assertIn(
                        "Parameter 'weight' has strides (1, 4)", captured.output[0]
                    )

                torch.testing.assert_close(
                    ep.module()(*inputs), modified_ep.module()(*inputs)
                )
                param = modified_ep.state_dict["weight"]
                self.assertIsInstance(param, torch.nn.Parameter)
                self.assertEqual(param.is_contiguous(), converted)
                placeholder = next(
                    n for n in modified_ep.graph.nodes if n.name == "p_weight"
                )
                self.assertEqual(placeholder.meta["val"].stride(), param.stride())

    def test_to_edge_makes_transposed_parameter_contiguous(self):
        """
        Verify that to_edge stores a transposed parameter contiguous with and
        without _skip_dim_order, so a partitioner sees the stored layout.
        """

        class AddParameter(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(5, 4).t())

            def forward(self, x):
                return self.weight + x

        model = AddParameter()
        inputs = (torch.randn(4, 5),)
        for skip_dim_order in (False, True):
            with self.subTest(skip_dim_order=skip_dim_order):
                with self.assertLogs(
                    convert_constant_dim_order_pass.logger, "WARNING"
                ) as captured:
                    ep = to_edge(
                        torch.export.export(model, inputs),
                        compile_config=EdgeCompileConfig(
                            _skip_dim_order=skip_dim_order
                        ),
                    ).exported_program()
                # Only one run of the pass converts: the first, or with
                # _skip_dim_order the only one.
                self.assertEqual(len(captured.output), 1)
                self.assertIn("Parameter 'weight'", captured.output[0])
                self.assertTrue(ep.state_dict["weight"].is_contiguous())
                placeholder = next(n for n in ep.graph.nodes if n.name == "p_weight")
                self.assertTrue(placeholder.meta["val"].is_contiguous())
                torch.testing.assert_close(ep.module()(*inputs), model(*inputs))

    def test_convert_constant_dim_order_missing_placeholder(self):
        """
        Verify that the convert_constant_dim_order_pass names the placeholder it
        cannot find for a lifted tensor it converts.
        """

        class AddParameter(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(5, 4).t())

            def forward(self, x):
                return x + self.weight

        ep = torch.export.export(AddParameter(), (torch.randn(4, 5),))
        spec = next(s for s in ep.graph_signature.input_specs if s.target == "weight")
        spec.arg = TensorArgument(name="missing")
        with self.assertRaisesRegex(RuntimeError, "Missing placeholder for missing"):
            convert_constant_dim_order_pass.convert_constant_dim_order_pass(ep)


class TestMemoryFormatOpsPassPreserveFormat(unittest.TestCase):
    """
    Tests for MemoryFormatOpsPass preserve_format semantics.
    """

    def test_clone_no_kwarg_preserves_channels_last_dim_order(self) -> None:
        """
        Verify that clone() on a channels-last input with no memory_format kwarg
        produces a _clone_dim_order node with channels-last dim_order (0,2,3,1).
        """

        class ConvClone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 16, kernel_size=3, padding=1)

            def forward(self, x):
                return self.conv(x).clone()

        model = ConvClone().to(memory_format=torch.channels_last)
        x = torch.randn(1, 3, 8, 8).to(memory_format=torch.channels_last)

        # Run the model and verify that the output tensor preserves channels-last
        # layout when no memory_format kwarg is provided.
        with torch.no_grad():
            y = model(x)
        self.assertTrue(
            y.is_contiguous(memory_format=torch.channels_last),
            f"clone() without memory_format kwarg should preserve channels-last layout, got strides {y.stride()}",
        )

        ep = torch.export.export(model, (x,))
        edge = to_edge(ep, compile_config=EdgeCompileConfig(_skip_dim_order=False))

        # Find the _clone_dim_order node and check its dim_order
        found_clone = False
        for node in edge.exported_program().graph_module.graph.nodes:
            if node.op == "call_function" and "_clone_dim_order" in str(node.target):
                found_clone = True
                spec = node.meta.get("val")
                self.assertIsNotNone(spec, "Clone node should have meta['val']")
                dim_order = tuple(spec.dim_order())
                self.assertEqual(
                    dim_order,
                    (0, 2, 3, 1),
                    f"Clone should preserve channels-last dim_order, got {dim_order}",
                )
                break

        self.assertTrue(found_clone, "Should find a _clone_dim_order node in the graph")

    def test_clone_non_contiguous_constant_is_normalized(self) -> None:
        """
        Verify that clone() normalizes a lifted constant with a dim order
        that torch.memory_format cannot represent.
        """

        class CloneConstantModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.anchors = torch.arange(10).reshape(5, 2).T.unsqueeze(0).float()

            def forward(self, x):
                return self.anchors.clone() + x

        model = CloneConstantModel()
        self.assertEqual(tuple(model.anchors.dim_order()), (2, 0, 1))
        inputs = (torch.randn(1, 2, 5),)
        ep = torch.export.export(model, inputs)

        # lifted constant          Edge constant         clone rewrite
        # [2, 0, 1] --normalize--> [0, 1, 2] ----------> [0, 1, 2]
        edge = to_edge(ep, compile_config=EdgeCompileConfig(_skip_dim_order=False))
        edge_program = edge.exported_program()

        anchors = edge_program.constants["anchors"]
        self.assertTrue(anchors.is_contiguous())

        # Find the clone rewrite and verify its normalized dim order.
        clone_nodes = [
            node
            for node in edge_program.graph_module.graph.nodes
            if node.op == "call_function" and "_clone_dim_order" in str(node.target)
        ]
        self.assertEqual(len(clone_nodes), 1)
        self.assertEqual(tuple(clone_nodes[0].meta["val"].dim_order()), (0, 1, 2))

    def test_clone_contiguous_format_kwarg_stays_contiguous(self) -> None:
        """
        Regression guard: explicit contiguous_format should produce contiguous dim_order.

        Note: When clone(memory_format=contiguous_format) is called on a channels-last
        input, this is a layout-transforming operation. After export, this typically
        lowers to _to_dim_order_copy (not _clone_dim_order) because it changes the
        memory layout. We check for both node types to be robust.
        """

        class CloneContiguousModel(torch.nn.Module):
            def forward(self, x):
                return x.clone(memory_format=torch.contiguous_format)

        model = CloneContiguousModel()
        x = torch.randn(1, 3, 8, 8).to(memory_format=torch.channels_last)

        # Run the model and verify that the explicit contiguous_format kwarg
        # produces a contiguous output layout (not channels-last).
        with torch.no_grad():
            y = model(x)
        self.assertTrue(
            y.is_contiguous(),
            f"clone(memory_format=contiguous_format) should produce contiguous layout, got strides {y.stride()}",
        )
        self.assertFalse(
            y.is_contiguous(memory_format=torch.channels_last),
            "clone(memory_format=contiguous_format) should not preserve channels-last layout",
        )

        ep = torch.export.export(model, (x,))
        edge = to_edge(ep, compile_config=EdgeCompileConfig(_skip_dim_order=False))

        # Find the dim_order copy node and check its dim_order.
        # This may be _to_dim_order_copy (layout transform) or _clone_dim_order.
        found_copy = False
        for node in edge.exported_program().graph_module.graph.nodes:
            if node.op == "call_function" and (
                "_clone_dim_order" in str(node.target)
                or "_to_dim_order_copy" in str(node.target)
            ):
                found_copy = True
                spec = node.meta.get("val")
                self.assertIsNotNone(spec, "Copy node should have meta['val']")
                dim_order = tuple(spec.dim_order())
                self.assertEqual(
                    dim_order,
                    (0, 1, 2, 3),
                    f"Explicit contiguous clone should have contiguous dim_order, got {dim_order}",
                )
                break

        self.assertTrue(
            found_copy, "Should find a _clone_dim_order or _to_dim_order_copy node"
        )

    def test_to_copy_no_kwarg_preserves_channels_last_dim_order(self) -> None:
        """
        Verify that tensor.to(dtype=...) with no memory_format kwarg preserves
        the input's dim_order (preserve_format semantics).

        This tests the _to_copy.default path in MemoryFormatOpsPass.
        """

        class ToCopyModel(torch.nn.Module):
            def forward(self, x):
                # .to(dtype=...) with no memory_format → preserve_format semantics
                return x.to(dtype=torch.float32)

        model = ToCopyModel()
        x = torch.randn(1, 3, 8, 8, dtype=torch.float16).to(
            memory_format=torch.channels_last
        )

        # Run the model and verify that tensor.to(dtype=...) with no memory_format
        # kwarg preserves channels-last layout on the output tensor.
        with torch.no_grad():
            y = model(x)
        self.assertTrue(
            y.is_contiguous(memory_format=torch.channels_last),
            f"to(dtype=...) without memory_format kwarg should preserve channels-last layout, got strides {y.stride()}",
        )

        ep = torch.export.export(model, (x,))
        edge = to_edge(ep, compile_config=EdgeCompileConfig(_skip_dim_order=False))

        # Find the _to_dim_order_copy node and verify it preserves channels-last
        found_copy = False
        for node in edge.exported_program().graph_module.graph.nodes:
            if node.op == "call_function" and "_to_dim_order_copy" in str(node.target):
                found_copy = True
                spec = node.meta.get("val")
                self.assertIsNotNone(spec, "Copy node should have meta['val']")
                dim_order = tuple(spec.dim_order())
                self.assertEqual(
                    dim_order,
                    (0, 2, 3, 1),
                    f"to(dtype=...) should preserve channels-last dim_order, got {dim_order}",
                )
                break

        self.assertTrue(found_copy, "Should find a _to_dim_order_copy node")

    def test_to_copy_non_contiguous_buffer_is_normalized(self) -> None:
        """
        Verify that folded anchor layouts are normalized for both buffer
        storage modes without mutating the source ExportedProgram.
        """

        class ToCopyBufferModel(torch.nn.Module):
            def __init__(self, persistent: bool) -> None:
                super().__init__()
                # Reproduce a folded detection-anchor layout that
                # torch.memory_format cannot represent.
                anchors = torch.arange(10).reshape(5, 2).T.unsqueeze(0).float()
                self.register_buffer("anchors", anchors, persistent=persistent)

            def forward(self, x):
                return self.anchors.to(dtype=x.dtype) + x

        # Test both persistent=True and False
        #                  storage
        # persistent=True  state_dict --\
        #                                +--> to_edge --> Edge [0, 1, 2]
        # persistent=False constants ---/          |
        #                                          `--> source [2, 0, 1]
        for persistent in (True, False):
            with self.subTest(persistent=persistent):
                model = ToCopyBufferModel(persistent)
                self.assertEqual(tuple(model.anchors.dim_order()), (2, 0, 1))
                inputs = (torch.randn(1, 2, 5, dtype=torch.float16),)
                ep = torch.export.export(model, inputs)
                source_anchors = dict(ep.named_buffers())["anchors"]

                edge = to_edge(
                    ep, compile_config=EdgeCompileConfig(_skip_dim_order=False)
                )
                edge_program = edge.exported_program()

                # Lowering operates on a derived program. The caller-owned buffer
                # must keep both its identity and unsupported source layout.
                source_anchors_after = dict(ep.named_buffers())["anchors"]
                self.assertIs(source_anchors_after, source_anchors)
                self.assertEqual(tuple(source_anchors_after.dim_order()), (2, 0, 1))

                # Both storage modes must produce the same normalized Edge buffer.
                anchors = dict(edge_program.named_buffers())["anchors"]
                self.assertTrue(anchors.is_contiguous())

                # The preserve-format copy must use the normalized Edge layout.
                copy_nodes = [
                    node
                    for node in edge_program.graph_module.graph.nodes
                    if node.op == "call_function"
                    and "_to_dim_order_copy" in str(node.target)
                ]
                self.assertEqual(len(copy_nodes), 1)
                self.assertEqual(
                    tuple(copy_nodes[0].meta["val"].dim_order()), (0, 1, 2)
                )


class TestCSEPass(unittest.TestCase):
    """Tests for Common Subexpression Elimination pass."""

    @staticmethod
    def _to_edge_gm(module, example_inputs):
        ep = torch.export.export(module, example_inputs, strict=False)
        edge = to_edge(ep)
        return edge.exported_program().graph_module

    @staticmethod
    def _count_ops(gm, target):
        return sum(
            1 for n in gm.graph.nodes if n.op == "call_function" and n.target == target
        )

    def test_duplicate_unary_ops_deduplicated(self):
        """Two identical neg(x) ops should be merged into one."""

        class M(torch.nn.Module):
            def forward(self, x):
                a = torch.neg(x)
                b = torch.neg(x)
                return a + b

        gm = self._to_edge_gm(M(), (torch.randn(4, 4),))
        target = exir_ops.edge.aten.neg.default
        before = self._count_ops(gm, target)

        if before < 2:
            self.skipTest("Export already deduplicated neg ops")

        result = CSEPass()(gm)

        self.assertTrue(result.modified)
        self.assertEqual(self._count_ops(result.graph_module, target), 1)

    def test_different_ops_not_merged(self):
        """neg(x) and abs(x) should not be merged."""

        class M(torch.nn.Module):
            def forward(self, x):
                return torch.neg(x) + torch.abs(x)

        gm = self._to_edge_gm(M(), (torch.randn(4, 4),))
        result = CSEPass()(gm)
        self.assertFalse(result.modified)

    def test_same_op_different_inputs_not_merged(self):
        """neg(x) and neg(y) should not be merged."""

        class M(torch.nn.Module):
            def forward(self, x, y):
                return torch.neg(x) + torch.neg(y)

        gm = self._to_edge_gm(M(), (torch.randn(4, 4), torch.randn(4, 4)))
        result = CSEPass()(gm)
        self.assertFalse(result.modified)

    def test_noop_when_no_duplicates(self):
        class M(torch.nn.Module):
            def forward(self, x):
                return x + 1

        gm = self._to_edge_gm(M(), (torch.randn(4, 4),))
        result = CSEPass()(gm)
        self.assertFalse(result.modified)

    def test_duplicate_chains_deduplicated(self):
        """Duplicate multi-op chains should be merged via structural hashing."""

        class M(torch.nn.Module):
            def forward(self, x):
                a = torch.neg(torch.abs(x))
                b = torch.neg(torch.abs(x))
                return a + b

        gm = self._to_edge_gm(M(), (torch.randn(4, 4),))
        neg_target = exir_ops.edge.aten.neg.default
        abs_target = exir_ops.edge.aten.abs.default

        if self._count_ops(gm, neg_target) < 2:
            self.skipTest("Export already deduplicated chains")

        result = CSEPass()(gm)

        self.assertTrue(result.modified)
        self.assertEqual(self._count_ops(result.graph_module, neg_target), 1)
        self.assertEqual(self._count_ops(result.graph_module, abs_target), 1)
