# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import io
import json
import math
import operator
import os
import tempfile
import unittest
from contextlib import contextmanager
from typing import Dict, Iterator, Tuple, Type, TypeVar

import executorch.exir as exir

import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
    XnnpackFloatingPointPartitioner,
)
from executorch.exir import to_edge
from executorch.exir._serialize._cord import FileBackedData
from executorch.exir.backend.backend_api import CompileSpec, to_backend
from executorch.exir.backend.test.backend_with_compiler_demo import (
    BackendWithCompilerDemo,
)
from executorch.exir.backend.test.backend_with_named_data_map import (
    BackendWithNDMPartitioner,
)

from executorch.exir.backend.test.op_partitioner_demo import AddMulPartitionerDemo
from executorch.exir.lowered_backend_module import get_lowered_submodules
from executorch.exir.program._program import (
    EdgeProgramManager,
    to_edge_transform_and_lower,
)
from executorch.exir.serde.export_serialize import (
    _CURRENT_DESERIALIZER,
    _reconstruct_fake_tensor,
    canonicalize,
    deserialize_torch_artifact,
    GraphModuleDeserializer,
    serialize_torch_artifact,
    SerializedArtifact,
    SerializeError,
)
from executorch.exir.serde.schema import (
    Argument,
    Graph,
    NamedArgument,
    Node,
    SymBool,
    SymBoolArgument,
    SymExpr,
    SymExprHint,
    SymFloat,
    SymFloatArgument,
    SymInt,
    SymIntArgument,
)
from executorch.exir.serde.serialize import (
    deserialize,
    ExportedProgramSerializer,
    serialize,
)
from executorch.exir.sym_util import eval_shape_upper_bound
from executorch.exir.tensor import TensorSpec
from torch import nn
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.export import Dim, export
from torch.export.exported_program import ExportedProgram as TorchExportedProgram
from torch.export.graph_signature import InputKind
from torch.fx.experimental import symbolic_shapes
from torch.utils import _pytree as pytree
from torch.utils._sympy.value_ranges import ValueRanges


_T = TypeVar("_T")


# Tests for serializing to json and back
class TestSerde(unittest.TestCase):
    def check_ep(
        self,
        ep1: TorchExportedProgram,
        ep2: TorchExportedProgram,
        inputs: Tuple[exir.Value, ...],
        compare_closeness: bool = False,
    ) -> None:
        """
        Checks if two graphs are equivalent
        """
        orig_outputs = ep1.module()(*inputs)
        loaded_outputs = ep2.module()(*inputs)

        flat_orig_outputs, _ = pytree.tree_flatten(orig_outputs)
        flat_loaded_outputs, _ = pytree.tree_flatten(loaded_outputs)

        for orig, loaded in zip(flat_orig_outputs, flat_loaded_outputs, strict=True):
            self.assertTrue(torch.allclose(orig, loaded))

        if compare_closeness:
            self.assertEqual(len(ep1.graph.nodes), len(ep2.graph.nodes))
            for node_a, node_b in zip(ep1.graph.nodes, ep2.graph.nodes):
                self.assertEqual(node_a.target, node_b.target)
                self.assertEqual(node_a.name, node_b.name)
                self.assertEqual(node_a.type, node_b.type)
                self.assertEqual(node_a.op, node_b.op)
                if node_a.op != "call_function":
                    continue

                self.assertEqual(
                    node_a.meta.get("debug_handle"), node_b.meta.get("debug_handle")
                )
                from_node_a = node_a.meta.get("from_node")
                from_node_b = node_b.meta.get("from_node")

                if from_node_a is None:
                    self.assertIsNone(from_node_b)
                else:
                    self.assertIsNotNone(from_node_b)
                    for node_source_a, node_source_b in zip(from_node_a, from_node_b):
                        self.assertEqual(
                            node_source_a.to_dict(), node_source_b.to_dict()
                        )

    # pyre-ignore
    def check_serde(self, m, inputs, check_executorch=True) -> None:
        aten = export(m, inputs, strict=True)
        aten_new = deserialize(serialize(aten))
        self.check_ep(aten, aten_new, inputs, compare_closeness=True)

        edge = to_edge(aten)
        edge_new = deserialize(serialize(edge.exported_program()))
        self.check_ep(edge.exported_program(), edge_new, inputs, compare_closeness=True)

        buffer = io.BytesIO()
        exir.save(edge.exported_program(), buffer)
        buffer.seek(0)
        loaded_ep = exir.load(buffer)
        self.check_ep(edge.exported_program(), loaded_ep, inputs)

        executorch = edge.to_executorch().exported_program()
        executorch_new = deserialize(serialize(executorch))
        if check_executorch:
            with torch.no_grad():
                self.check_ep(executorch, executorch_new, inputs)

                buffer = io.BytesIO()
                exir.save(executorch, buffer)
                buffer.seek(0)
                loaded_ep = exir.load(buffer)
                self.check_ep(executorch, loaded_ep, inputs)

    def test_basic(self) -> None:
        class MyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x = x + x
                x = x * x
                x = x / x
                return x, x.clone()

        inputs = (torch.ones([512], requires_grad=True),)
        self.check_serde(MyModule(), inputs)

    def test_to_out_variant_singleon_tensor_list(self) -> None:
        class MyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.split(x, 10)

            def get_random_inputs(self):
                return (torch.randn(10),)

        model = MyModel()
        inputs = model.get_random_inputs()
        # We set check_executorch to false for this test because this triggers
        # an edge case where calling .module() on the executorch exported program
        # will cause an unlift pass to be run on the graph and dead code elimination
        # will be subsequently run, which essentially causes the split_copy op to be
        # removed.
        self.check_serde(model, inputs, check_executorch=False)

    def test_to_out_variant_multiple_out(self) -> None:
        class MyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                values, indices = torch.topk(x, 5)
                return (values, indices)

            def get_random_inputs(self):
                return (torch.randn(10),)

        model = MyModel()
        inputs = model.get_random_inputs()
        self.check_serde(model, inputs)

    def test_delegate(self) -> None:
        class SinModule(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return torch.sin(x)

        sin_module = SinModule()
        model_inputs = (torch.ones(1),)
        edgeir_m = to_edge(export(sin_module, model_inputs, strict=True))
        max_value = model_inputs[0].shape[0]
        compile_specs = [CompileSpec("max_value", bytes([max_value]))]
        lowered_sin_module = to_backend(
            BackendWithCompilerDemo.__name__, edgeir_m.exported_program(), compile_specs
        )

        class CompositeModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lowered_linear_sin = lowered_sin_module

            def forward(self, x):
                return self.lowered_linear_sin(x)

        composite_model = CompositeModule()
        model_inputs = (torch.ones(1),)

        composite_model(*model_inputs)

        edge = to_edge(export(composite_model, model_inputs, strict=True))
        edge_new = deserialize(serialize(edge.exported_program()))
        self.check_ep(edge.exported_program(), edge_new, model_inputs)

    def test_model_with_weights(self) -> None:
        class LinearAdd(nn.Module):
            def __init__(self, M: int, N: int):
                super().__init__()
                self.M = M
                self.N = N
                self.linear = torch.nn.Linear(M, N)

            def forward(self, x, y):
                x = self.linear(x)
                y = self.linear(y)
                return torch.add(x, y)

            @classmethod
            def _get_random_inputs(cls):
                return (torch.rand(128, 20), torch.rand(128, 20))

        linear_add = LinearAdd(20, 30)
        model_inputs = LinearAdd._get_random_inputs()

        self.check_serde(linear_add, model_inputs)

    def test_delegate_partitioner(self) -> None:
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, a, x, b):
                y = torch.mm(a, x)
                z = y + b
                a = z - a
                y = torch.mm(a, x)
                z = y + b
                return z

        m = Model()
        inputs = (torch.randn(2, 2), torch.randn(2, 2), torch.randn(2, 2))

        ep = to_edge(export(m, inputs, strict=True))
        edge = ep.to_backend(AddMulPartitionerDemo())
        edge_new = deserialize(serialize(edge.exported_program()))
        self.check_ep(edge.exported_program(), edge_new, inputs)

    def test_delegate_with_file_backed_named_data(self) -> None:
        class Model(nn.Module):
            def forward(self, x):
                return (x + x) - x

        edge = to_edge(export(Model(), (torch.randn(1, 2),), strict=True)).to_backend(
            BackendWithNDMPartitioner()
        )
        graph_module = edge.exported_program().graph_module
        (_, lowered, _) = get_lowered_submodules(graph_module)[0]
        output = lowered.named_data_store_output
        assert output is not None
        payload = bytes(range(256))
        output.buffers[1] = payload
        other = output.buffers[0]
        expected = serialize(edge.exported_program()).exported_program
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "data.bin")
            with open(path, "wb") as f:
                f.write(payload)
            data = FileBackedData.move_from(path)
            output.buffers[1] = data

            serialized = serialize(edge.exported_program()).exported_program
            self.assertEqual(serialized, expected)
            buffer = io.BytesIO()
            exir.save(edge.exported_program(), buffer)
            self.assertIs(lowered.named_data_store_output, output)
            self.assertIs(output.buffers[1], data)
            self.assertEqual(data.to_bytes(), payload)

        buffer.seek(0)
        loaded = exir.load(buffer)
        (_, loaded_lowered, _) = get_lowered_submodules(loaded.graph_module)[0]
        loaded_output = loaded_lowered.named_data_store_output
        assert loaded_output is not None
        self.assertEqual(loaded_output.buffers, [other, payload])

    def test_delegate_xnnpack(self) -> None:
        class SimpleConv1DModel(nn.Module):
            def __init__(self):
                super(SimpleConv1DModel, self).__init__()
                self.conv1 = nn.Conv1d(
                    in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1
                )

            def forward(self, x):
                x = self.conv1(x)
                return x

        x = torch.randn(64, 1, 100)
        model = SimpleConv1DModel()
        ep = torch.export.export(model, (x,))
        edge_orig = to_edge_transform_and_lower(
            ep, partitioner=[XnnpackFloatingPointPartitioner()]
        )

        with tempfile.NamedTemporaryFile() as f:
            exir.save(edge_orig.exported_program(), f)
            edge_deserialized = EdgeProgramManager(exir.load(f))
            self.assertTrue(
                edge_orig.to_executorch().buffer
                == edge_deserialized.to_executorch().buffer
            )

    def test_meta_stack_trace_module_hierarchy(self) -> None:
        class Model(nn.Module):
            def __init__(self):
                super(Model, self).__init__()
                self.conv_layer = nn.Conv2d(
                    in_channels=1, out_channels=64, kernel_size=3, padding=1
                )

            def forward(self, x):
                return self.conv_layer(x)

        m = Model()
        inputs = (torch.randn(1, 1, 32, 32),)

        metadata = ()
        edge = to_edge(export(m, inputs, strict=True))
        for node in edge.exported_program().graph_module.graph.nodes:
            if "convolution" in str(node.target):
                metadata = (
                    node.meta.get("stack_trace"),
                    node.meta.get("nn_module_stack"),
                )

        metadata_serde = ()
        edge_new = deserialize(serialize(edge.exported_program()))
        for node in edge_new.graph_module.graph.nodes:
            if "convolution" in str(node.target):
                metadata_serde = (
                    node.meta.get("stack_trace"),
                    node.meta.get("nn_module_stack"),
                )
        self.assertTrue(len(metadata) != 0 and len(metadata_serde) != 0)
        self.assertTrue(
            all(val is not None for val in metadata)
            and all(val is not None for val in metadata_serde)
        )
        self.assertEqual(metadata[0], metadata_serde[0])
        self.assertEqual(list(metadata[1].keys()), list(metadata_serde[1].keys()))

    def test_meta_debug_handle_and_from_node(self) -> None:
        class Model(nn.Module):
            def __init__(self):
                super(Model, self).__init__()
                self.conv_layer = nn.Conv2d(
                    in_channels=1, out_channels=64, kernel_size=3, padding=1
                )

            def forward(self, x):
                return self.conv_layer(x)

        m = Model()
        inputs = (torch.randn(1, 1, 32, 32),)

        edge = to_edge(export(m, inputs, strict=True))
        edge_new = deserialize(serialize(edge.exported_program()))
        for node, node_new in zip(
            edge.exported_program().graph_module.graph.nodes,
            edge_new.graph_module.graph.nodes,
        ):
            if node.op not in {"placeholder", "output"}:
                self.assertIsNotNone(node.meta.get("debug_handle"))
                self.assertIsNotNone(node.meta.get("from_node"))
                self.assertEqual(
                    node.meta.get("debug_handle"), node_new.meta.get("debug_handle")
                )
                self.assertEqual(
                    len(node.meta.get("from_node")), len(node_new.meta.get("from_node"))
                )
                for node_source, node_source_new in zip(
                    node.meta.get("from_node"), node_new.meta.get("from_node")
                ):
                    self.assertEqual(node_source.to_dict(), node_source_new.to_dict())

    def test_meta_custom(self) -> None:
        class Model(nn.Module):
            def forward(self, x, y):
                return torch.relu(x + y)

        inputs = (torch.randn(2, 4), torch.randn(2, 4))
        edge = to_edge(export(Model(), inputs, strict=True))
        program = edge.exported_program()
        annotated = [n for n in program.graph.nodes if n.op == "call_function"]
        for i, node in enumerate(annotated):
            node.meta["custom"] = {"ranges": {"out": [-1.5, 2.0]}, "index": i}

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "program.pt2")
            exir.save(program, path)
            loaded = exir.load(path)

        loaded_nodes = {n.name: n for n in loaded.graph.nodes}
        for node in annotated:
            self.assertEqual(
                loaded_nodes[node.name].meta.get("custom"), node.meta["custom"]
            )

    def test_meta_custom_not_json_serializable_raises(self) -> None:
        class Model(nn.Module):
            def forward(self, x):
                return torch.relu(x)

        edge = to_edge(export(Model(), (torch.randn(2, 4),), strict=True))
        program = edge.exported_program()
        (relu,) = [n for n in program.graph.nodes if n.op == "call_function"]
        relu.meta["custom"] = {"value": object()}

        with self.assertRaisesRegex(SerializeError, relu.name) as raised:
            exir.save(program, io.BytesIO())
        self.assertIsInstance(raised.exception.__cause__, TypeError)

    def test_meta_custom_empty(self) -> None:
        class Model(nn.Module):
            def forward(self, x):
                return torch.relu(x)

        program = to_edge(
            export(Model(), (torch.randn(2, 4),), strict=True)
        ).exported_program()
        (relu,) = [n for n in program.graph.nodes if n.op == "call_function"]
        for custom in ({}, [], None, False, 0, ""):
            with self.subTest(custom=custom):
                relu.meta["custom"] = custom
                buffer = io.BytesIO()
                exir.save(program, buffer)
                buffer.seek(0)
                loaded = exir.load(buffer)
                loaded_relu = next(n for n in loaded.graph.nodes if n.name == relu.name)
                self.assertIn("custom", loaded_relu.meta)
                self.assertEqual(loaded_relu.meta["custom"], custom)

    def test_meta_custom_json_conversions(self) -> None:
        class Model(nn.Module):
            def forward(self, x):
                return torch.relu(x)

        class CustomDict(dict):
            pass

        program = to_edge(
            export(Model(), (torch.randn(2, 4),), strict=True)
        ).exported_program()
        (relu,) = [n for n in program.graph.nodes if n.op == "call_function"]
        relu.meta["custom"] = CustomDict({"pads": (1, 1), "keys": {0: "a"}})
        buffer = io.BytesIO()
        exir.save(program, buffer)
        buffer.seek(0)
        loaded = exir.load(buffer)
        loaded_relu = next(n for n in loaded.graph.nodes if n.name == relu.name)
        custom = loaded_relu.meta["custom"]
        self.assertIs(type(custom), dict)
        self.assertEqual(custom, {"pads": [1, 1], "keys": {"0": "a"}})

    def test_meta_custom_multiple_outputs(self) -> None:
        class Model(nn.Module):
            def forward(self, x):
                values, indices = torch.max(x, dim=1)
                return values, indices

        inputs = (torch.randn(2, 4),)
        for dialect in ("aten", "edge"):
            with self.subTest(dialect=dialect):
                program = export(Model(), inputs, strict=True)
                self.assertIs(program.call_spec.out_spec.type, tuple)
                if dialect == "edge":
                    program = to_edge(program).exported_program()
                (producer,) = [
                    n
                    for n in program.graph.nodes
                    if n.op == "call_function" and n.target is not operator.getitem
                ]
                custom = {"ranges": {"out": [-1.5, 2.0]}}
                producer.meta["custom"] = custom
                buffer = io.BytesIO()
                exir.save(program, buffer)
                buffer.seek(0)
                loaded = exir.load(buffer)
                loaded_producer = next(
                    n for n in loaded.graph.nodes if n.name == producer.name
                )
                outputs = list(loaded_producer.users)
                self.assertEqual(len(outputs), 2)
                for output in outputs:
                    self.assertIs(output.target, operator.getitem)
                    self.assertEqual(output.meta["custom"], custom)
                outputs[0].meta["custom"]["ranges"]["out"][0] = 10.0
                self.assertEqual(outputs[1].meta["custom"], custom)
                self.assertEqual(loaded_producer.meta["custom"], custom)
                self.check_ep(program, loaded, inputs)

    def test_meta_custom_delegate(self) -> None:
        class Model(nn.Module):
            def forward(self, x):
                return (x + x) - x

        edge = to_edge(export(Model(), (torch.randn(1, 2),), strict=True))
        program = edge.to_backend(BackendWithNDMPartitioner()).exported_program()
        (_, lowered, delegate_node) = get_lowered_submodules(program.graph_module)[0]
        delegate_node.meta["custom"] = {"delegate": True}
        original_nodes = [
            n for n in lowered.original_module.graph.nodes if n.op == "call_function"
        ]
        self.assertTrue(original_nodes)
        for i, node in enumerate(original_nodes):
            node.meta["custom"] = {"index": i}
        buffer = io.BytesIO()
        exir.save(program, buffer)
        buffer.seek(0)
        loaded = exir.load(buffer)
        (_, loaded_lowered, loaded_delegate) = get_lowered_submodules(
            loaded.graph_module
        )[0]
        self.assertEqual(loaded_delegate.meta["custom"], {"delegate": True})
        loaded_nodes = {n.name: n for n in loaded_lowered.original_module.graph.nodes}
        for node in original_nodes:
            self.assertEqual(
                loaded_nodes[node.name].meta["custom"], node.meta["custom"]
            )

    def test_meta_custom_alloc(self) -> None:
        class Model(nn.Module):
            def forward(self, x):
                return torch.relu(x)

        edge = to_edge(export(Model(), (torch.randn(2, 4),), strict=True))
        program = edge.to_executorch().exported_program()
        allocs = [n for n in program.graph.nodes if n.target is exir.memory.alloc]
        self.assertTrue(allocs)
        for node in allocs:
            node.meta["custom"] = {"allocation": True}
        buffer = io.BytesIO()
        exir.save(program, buffer)
        buffer.seek(0)
        loaded = exir.load(buffer)
        loaded_allocs = [n for n in loaded.graph.nodes if n.target is exir.memory.alloc]
        self.assertEqual(len(loaded_allocs), len(allocs))
        for node in loaded_allocs:
            self.assertEqual(node.meta["custom"], {"allocation": True})

    def test_memory_ops(self) -> None:
        class MemoryOpsModule(nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                x = exir.memory.view(x, (10, 10))
                return x + y

        inputs = (
            torch.randn(100),
            torch.randn(10, 10),
        )
        self.check_serde(MemoryOpsModule(), inputs)

    def test_sym_floor_round_trip(self) -> None:
        class SymFloorAdd(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + math.floor(x.shape[0])

        class SymFloorShape(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.zeros(math.floor(x.shape[0]), x.shape[1], dtype=x.dtype)

        batch_dim = Dim("batch", min=2, max=10)
        example_input = torch.randn(4, 3)
        for model in (SymFloorAdd(), SymFloorShape()):
            aten = export(
                model,
                (example_input,),
                dynamic_shapes={"x": {0: batch_dim}},
            )
            aten_new = deserialize(serialize(aten))
            edge = to_edge(aten)
            edge_new = deserialize(serialize(edge.exported_program()))
            for orig_ep, loaded_ep in (
                (aten, aten_new),
                (edge.exported_program(), edge_new),
            ):
                self.check_ep(
                    orig_ep, loaded_ep, (example_input,), compare_closeness=True
                )
                self.check_ep(orig_ep, loaded_ep, (torch.randn(7, 3),))
                floor_nodes = [
                    n
                    for n in loaded_ep.graph.nodes
                    if n.op == "call_function" and n.target is math.floor
                ]
                self.assertEqual(len(floor_nodes), 1)

    def test_sym_float_truediv_round_trip(self) -> None:
        class SymFloorDivSlice(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x[: math.floor(x.shape[0] / 3)]

        class SymFloatExpressions(nn.Module):
            def forward(
                self, x: torch.Tensor
            ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                a = x + math.floor(x.shape[0] / 3.0)
                b = x + math.floor(-x.shape[0] / 3)
                c = x + (x.shape[0] / 3)
                return a, b, c

        batch_dim = Dim("batch", min=6, max=20)
        example_input = torch.randn(8, 4)

        slice_aten = export(
            SymFloorDivSlice(),
            (example_input,),
            dynamic_shapes={"x": {0: batch_dim}},
        )
        slice_edge = to_edge(slice_aten)

        # Verify canonicalize handles SymFloat values and arguments.
        serialized_slice = (
            ExportedProgramSerializer().serialize(slice_aten).exported_program
        )
        canonicalized = canonicalize(serialized_slice)
        self.assertEqual(len(canonicalized.graph_module.graph.sym_float_values), 1)

        slice_aten_loaded = deserialize(serialize(slice_aten))
        slice_edge_loaded = deserialize(serialize(slice_edge.exported_program()))
        buffer = io.BytesIO()
        exir.save(slice_edge.exported_program(), buffer)
        buffer.seek(0)
        slice_edge_from_zip = exir.load(buffer)

        for orig_ep, loaded_ep in (
            (slice_aten, slice_aten_loaded),
            (slice_edge.exported_program(), slice_edge_loaded),
            (slice_edge.exported_program(), slice_edge_from_zip),
        ):
            self.check_ep(
                orig_ep,
                loaded_ep,
                (example_input,),
                compare_closeness=True,
            )
            out8 = loaded_ep.module()(example_input)
            self.assertEqual(out8.shape, (2, 4))
            self.assertTrue(torch.equal(out8, example_input[:2]))
            for n in (6, 9, 14, 20):
                self.check_ep(orig_ep, loaded_ep, (torch.randn(n, 4),))
            truediv_nodes = [
                node
                for node in loaded_ep.graph.nodes
                if node.op == "call_function" and node.target is operator.truediv
            ]
            self.assertEqual(len(truediv_nodes), 1)
            self.assertIsInstance(truediv_nodes[0].meta["val"], torch.SymFloat)

        # Lowered ExecuTorch program (executorch_prim.truediv.Scalar -> SymFloat)
        # also round-trips cleanly. Lower after serializing slice_edge since
        # to_executorch() mutates the edge program in place.
        slice_et = slice_edge.to_executorch().exported_program()
        slice_et_loaded = deserialize(serialize(slice_et))
        prim_truediv_nodes = [
            node
            for node in slice_et_loaded.graph.nodes
            if node.op == "call_function"
            and "executorch_prim.truediv" in str(node.target)
        ]
        self.assertEqual(len(prim_truediv_nodes), 1)
        self.assertIsInstance(prim_truediv_nodes[0].meta["val"], torch.SymFloat)

        # Float denominator (ToFloat + FloatTrueDiv), unary negation,
        # and direct SymFloat consumer.
        expr_aten = export(
            SymFloatExpressions(),
            (example_input,),
            dynamic_shapes={"x": {0: batch_dim}},
        )
        expr_edge = to_edge(expr_aten)
        for orig_ep in (expr_aten, expr_edge.exported_program()):
            loaded_ep = deserialize(serialize(orig_ep))
            self.check_ep(orig_ep, loaded_ep, (example_input,), compare_closeness=True)
            for n in (6, 11, 20):
                self.check_ep(orig_ep, loaded_ep, (torch.randn(n, 4),))

    def test_deserialize_sym_float_bare_symbol_preserves_hint_and_assumptions(
        self,
    ) -> None:
        graph = Graph(
            inputs=[
                Argument.create(as_sym_float=SymFloatArgument.create(as_name="f0"))
            ],
            outputs=[Argument.create(as_sym_int=SymIntArgument.create(as_name="fl"))],
            nodes=[
                Node(
                    name="fl",
                    target="math.floor",
                    inputs=[
                        NamedArgument(
                            name="x",
                            arg=Argument.create(
                                as_sym_float=SymFloatArgument.create(as_name="f0")
                            ),
                        )
                    ],
                    outputs=[
                        Argument.create(as_sym_int=SymIntArgument.create(as_name="fl"))
                    ],
                    metadata={},
                )
            ],
            tensor_values={},
            sym_int_values={
                "fl": SymInt.create(
                    as_expr=SymExpr(
                        expr_str="FloorToInt(f0)",
                        hint=SymExprHint.create(as_int=2),
                    )
                )
            },
            sym_float_values={
                "f0": SymFloat.create(
                    as_expr=SymExpr(
                        expr_str="f0",
                        hint=SymExprHint.create(as_float=2.5),
                    )
                ),
                "f_inf": SymFloat.create(
                    as_expr=SymExpr(
                        expr_str="f_inf",
                        hint=SymExprHint.create(as_float=float("inf")),
                    )
                ),
                "f_nan": SymFloat.create(
                    as_expr=SymExpr(
                        expr_str="f_nan",
                        hint=SymExprHint.create(as_float=float("nan")),
                    )
                ),
            },
            sym_bool_values={},
        )
        deserializer = GraphModuleDeserializer()
        deserializer.shape_env = symbolic_shapes.ShapeEnv(assume_static_by_default=True)
        deserializer.symbol_name_to_symbol = {}
        deserializer.symbol_name_to_range = {}
        deserializer.deserialize_graph(graph)

        f0_meta = deserializer.serialized_name_to_meta["f0"]
        fl_meta = deserializer.serialized_name_to_meta["fl"]
        f_inf_meta = deserializer.serialized_name_to_meta["f_inf"]
        f_nan_meta = deserializer.serialized_name_to_meta["f_nan"]
        assert isinstance(f0_meta, torch.SymFloat)
        assert isinstance(fl_meta, torch.SymInt)
        assert isinstance(f_inf_meta, torch.SymFloat)
        assert isinstance(f_nan_meta, torch.SymFloat)

        f0_sym = f0_meta.node.expr
        self.assertTrue(f0_sym.is_real)
        self.assertIsNone(f0_sym.is_integer)
        self.assertEqual(f0_meta.node.hint, 2.5)
        self.assertEqual(math.floor(f0_meta).node.hint, 2)
        self.assertEqual((f0_meta + 1.5).node.hint, 4.0)
        self.assertEqual(str(fl_meta.node.expr), "FloorToInt(f0)")
        f_inf_hint = f_inf_meta.node.hint
        f_nan_hint = f_nan_meta.node.hint
        assert isinstance(f_inf_hint, float)
        assert isinstance(f_nan_hint, float)
        self.assertTrue(math.isinf(f_inf_hint))
        self.assertTrue(math.isnan(f_nan_hint))

    def _get_output_fake_tensors(
        self, ep: TorchExportedProgram
    ) -> Tuple[FakeTensor, ...]:
        output_node = next(iter(ep.graph.find_nodes(op="output")))
        assert isinstance(output_node, torch.fx.Node)
        output_args = output_node.args[0]
        assert isinstance(output_args, tuple)
        result = []
        for out_node in output_args:
            assert isinstance(out_node, torch.fx.Node)
            val = out_node.meta["val"]
            assert isinstance(val, FakeTensor)
            result.append(val)
        return tuple(result)

    def test_sym_float_literal_precision_and_bounds_round_trip(self) -> None:
        class SymFloorThird(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.zeros(math.floor(x.shape[0] * (1 / 3)), 2)

        orig_ep = to_edge(
            export(
                SymFloorThird(),
                (torch.randn(9, 4),),
                dynamic_shapes={"x": {0: Dim("b", min=6, max=30)}},
            )
        ).exported_program()
        loaded_ep = deserialize(serialize(orig_ep))

        for orig_node, loaded_node in zip(
            orig_ep.graph.nodes, loaded_ep.graph.nodes, strict=True
        ):
            orig_val = orig_node.meta.get("val")
            loaded_val = loaded_node.meta.get("val")
            if isinstance(orig_val, (torch.SymInt, torch.SymFloat, torch.SymBool)):
                self.assertIsInstance(loaded_val, type(orig_val))
                self.assertEqual(loaded_val.node.expr, orig_val.node.expr)

        (orig_out,) = self._get_output_fake_tensors(orig_ep)
        (loaded_out,) = self._get_output_fake_tensors(loaded_ep)
        orig_dim0 = orig_out.shape[0]
        loaded_dim0 = loaded_out.shape[0]
        assert isinstance(orig_dim0, torch.SymInt)
        assert isinstance(loaded_dim0, torch.SymInt)
        loaded_shape_env = loaded_dim0.node.shape_env
        assert loaded_shape_env is not None
        self.assertEqual(loaded_dim0.node.expr, orig_dim0.node.expr)
        self.assertEqual(
            loaded_shape_env.bound_sympy(loaded_dim0.node.expr),
            ValueRanges(2, 10),
        )
        self.assertEqual(
            loaded_shape_env.evaluate_expr(loaded_dim0.node.expr),
            3,
        )
        self.assertEqual(
            eval_shape_upper_bound(TensorSpec.from_tensor(loaded_out).shape),
            [10, 2],
        )
        self.assertEqual(loaded_ep.range_constraints, orig_ep.range_constraints)
        for n in (6, 9, 12, 15, 30):
            self.check_ep(orig_ep, loaded_ep, (torch.randn(n, 4),))

        # Two distinct float literals that format identically under str()
        # ("0.333333333333333*ToFloat(s...)") must remain distinct after serde.
        class DistinctNearThirds(nn.Module):
            def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                a = torch.zeros(math.floor(x.shape[0] * (1 / 3)), 2)
                b = torch.zeros(math.floor(x.shape[0] * 0.333333333333333), 2)
                return a, b

        pair_ep = to_edge(
            export(
                DistinctNearThirds(),
                (torch.randn(9, 4),),
                dynamic_shapes={"x": {0: Dim("b", min=9, max=30)}},
            )
        ).exported_program()
        pair_loaded = deserialize(serialize(pair_ep))
        out_a, out_b = self._get_output_fake_tensors(pair_loaded)
        dim_a, dim_b = out_a.shape[0], out_b.shape[0]
        assert isinstance(dim_a, torch.SymInt)
        assert isinstance(dim_b, torch.SymInt)
        pair_shape_env = dim_a.node.shape_env
        assert pair_shape_env is not None
        self.assertNotEqual(dim_a.node.expr, dim_b.node.expr)
        self.assertEqual(
            pair_shape_env.bound_sympy(dim_a.node.expr), ValueRanges(3, 10)
        )
        self.assertEqual(pair_shape_env.bound_sympy(dim_b.node.expr), ValueRanges(2, 9))

    def test_sym_bool_and_sympy_functions_srepr_round_trip(self) -> None:
        class SymBoolAndOps(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                n = x.shape[0]
                cond = (n * (1 / 3)) >= 3.0
                chosen = torch.sym_ite(cond, 4, 2)
                bounded = torch.sym_min(torch.sym_max(n, 8), 20)
                return x + chosen + bounded + (n // 3) + (n % 3) + math.floor(n / 3)

        orig_ep = to_edge(
            export(
                SymBoolAndOps(),
                (torch.randn(9, 4),),
                dynamic_shapes={"x": {0: Dim("b", min=6, max=30)}},
            )
        ).exported_program()
        loaded_ep = deserialize(serialize(orig_ep))

        sym_bool_count = 0
        for orig_node, loaded_node in zip(
            orig_ep.graph.nodes, loaded_ep.graph.nodes, strict=True
        ):
            orig_val = orig_node.meta.get("val")
            loaded_val = loaded_node.meta.get("val")
            if isinstance(orig_val, (torch.SymInt, torch.SymFloat, torch.SymBool)):
                self.assertIsInstance(loaded_val, type(orig_val))
                self.assertEqual(loaded_val.node.expr, orig_val.node.expr)
            if isinstance(orig_val, torch.SymInt) and isinstance(
                loaded_val, torch.SymInt
            ):
                orig_se = orig_val.node.shape_env
                loaded_se = loaded_val.node.shape_env
                assert orig_se is not None
                assert loaded_se is not None
                self.assertEqual(
                    loaded_se.bound_sympy(loaded_val.node.expr),
                    orig_se.bound_sympy(orig_val.node.expr),
                )
            if isinstance(loaded_val, torch.SymBool):
                sym_bool_count += 1
                bool_se = loaded_val.node.shape_env
                assert bool_se is not None
                self.assertTrue(bool_se.evaluate_expr(loaded_val.node.expr))

        self.assertGreaterEqual(sym_bool_count, 1)
        for n in (6, 9, 15, 25, 30):
            self.check_ep(orig_ep, loaded_ep, (torch.randn(n, 4),))

    def _find_sym_val(self, ep: TorchExportedProgram, sym_type: Type[_T]) -> _T:
        for node in ep.graph.nodes:
            val = node.meta.get("val")
            if isinstance(val, sym_type):
                return val
        self.fail(f"No {sym_type.__name__} value found in graph")

    def _get_loaded_fake_mode(self, ep: TorchExportedProgram) -> FakeTensorMode:
        for node in ep.graph.nodes:
            if node.op == "placeholder":
                val = node.meta.get("val")
                if isinstance(val, FakeTensor):
                    return val.fake_mode
        self.fail("No FakeTensor placeholder found in graph")

    def test_derived_dim_range_constraints_round_trip(self) -> None:
        class AddSelf(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + x

        b = Dim("b", min=3, max=8)
        for derived_dim, valid_rows, invalid_rows, expected_vr in (
            (2 * b, (6, 16), (4, 18), ValueRanges(6, 16)),
            (b + 1, (4, 9), (3, 10), ValueRanges(4, 9)),
        ):
            aten_ep = export(
                AddSelf(),
                (torch.randn(valid_rows[0], 4),),
                dynamic_shapes={"x": {0: derived_dim}},
            )
            edge_ep = to_edge(aten_ep).exported_program()
            for orig_ep in (aten_ep, edge_ep):
                loaded_ep = deserialize(serialize(orig_ep))
                self.assertEqual(loaded_ep.range_constraints, orig_ep.range_constraints)
                self.assertIn(expected_vr, loaded_ep.range_constraints.values())
                for n in valid_rows:
                    self.check_ep(orig_ep, loaded_ep, (torch.randn(n, 4),))
                for n in invalid_rows:
                    bad = (torch.randn(n, 4),)
                    with self.assertRaises((AssertionError, RuntimeError)):
                        orig_ep.module()(*bad)
                    with self.assertRaises((AssertionError, RuntimeError)):
                        loaded_ep.module()(*bad)

        # Sum-of-dims derived placeholder shape (s_a + s_b) also preserves its
        # compound range constraint across serde.
        class CatAdd(nn.Module):
            def forward(
                self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
            ) -> torch.Tensor:
                return torch.cat([x, y], dim=0) + z

        cat_ep = export(
            CatAdd(),
            (torch.randn(3, 2), torch.randn(4, 2), torch.randn(7, 2)),
            dynamic_shapes={
                "x": {0: Dim.AUTO},
                "y": {0: Dim.AUTO},
                "z": {0: Dim.AUTO},
            },
        )
        cat_loaded = deserialize(serialize(cat_ep))
        self.assertEqual(cat_loaded.range_constraints, cat_ep.range_constraints)
        self.check_ep(
            cat_ep,
            cat_loaded,
            (torch.randn(5, 2), torch.randn(6, 2), torch.randn(11, 2)),
        )

    def test_unbacked_sym_float_bounds_and_counter_round_trip(self) -> None:
        class UnbackedFloatAdd(nn.Module):
            def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
                return x + s.item()

        class UnbackedFloatFloor(nn.Module):
            def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
                f = s.item()
                return x + f + math.floor(f)

        aten_ep = export(UnbackedFloatAdd(), (torch.randn(4), torch.tensor(2.75)))
        edge_ep = to_edge(
            export(UnbackedFloatFloor(), (torch.randn(4), torch.tensor(2.75)))
        ).exported_program()

        for orig_ep in (aten_ep, edge_ep):
            loaded_ep = deserialize(serialize(orig_ep))
            for orig_node, loaded_node in zip(
                orig_ep.graph.nodes, loaded_ep.graph.nodes, strict=True
            ):
                orig_val = orig_node.meta.get("val")
                loaded_val = loaded_node.meta.get("val")
                if isinstance(orig_val, (torch.SymInt, torch.SymFloat)):
                    self.assertIsInstance(loaded_val, type(orig_val))
                    self.assertEqual(loaded_val.node.expr, orig_val.node.expr)
            orig_f = self._find_sym_val(orig_ep, torch.SymFloat)
            loaded_f = self._find_sym_val(loaded_ep, torch.SymFloat)
            assert isinstance(orig_f, torch.SymFloat)
            assert isinstance(loaded_f, torch.SymFloat)
            self.assertEqual(loaded_f.node.expr, orig_f.node.expr)

            loaded_se = loaded_f.node.shape_env
            assert loaded_se is not None
            self.assertEqual(
                loaded_se.bound_sympy(loaded_f.node.expr), ValueRanges.unknown()
            )
            self.assertEqual(
                loaded_se.bound_sympy(loaded_f.node.expr < 0),
                ValueRanges(False, True),
            )
            self.assertEqual(
                loaded_ep.range_constraints[loaded_f.node.expr],
                ValueRanges.unknown(),
            )

            # A fresh .item() under the loaded fake_mode must get a distinct
            # symbol and must not fold equal to the restored unbacked float.
            fake_mode = self._get_loaded_fake_mode(loaded_ep)
            with fake_mode:
                fresh_f = torch.empty(()).item()
            assert isinstance(fresh_f, torch.SymFloat)
            self.assertNotEqual(fresh_f.node.expr, loaded_f.node.expr)
            with self.assertRaises(symbolic_shapes.GuardOnDataDependentSymNode):
                bool(loaded_f == fresh_f)

            for scalar in (2.75, -1.25):
                self.check_ep(
                    orig_ep,
                    loaded_ep,
                    (torch.randn(4), torch.tensor(scalar)),
                )

    def test_unbacked_sym_int_bounds_and_counter_round_trip(self) -> None:
        class UnbackedIntAdd(nn.Module):
            def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
                return x + s.item()

        int_ep = export(
            UnbackedIntAdd(), (torch.randn(4), torch.tensor(3, dtype=torch.int64))
        )
        int_loaded = deserialize(serialize(int_ep))
        loaded_u = self._find_sym_val(int_loaded, torch.SymInt)
        assert isinstance(loaded_u, torch.SymInt)
        loaded_se = loaded_u.node.shape_env
        assert loaded_se is not None
        self.assertEqual(
            loaded_se.bound_sympy(loaded_u.node.expr < 0),
            ValueRanges(False, True),
        )
        fake_mode = self._get_loaded_fake_mode(int_loaded)
        with fake_mode:
            fresh_u = torch.empty((), dtype=torch.int64).item()
        assert isinstance(fresh_u, torch.SymInt)
        self.assertNotEqual(fresh_u.node.expr, loaded_u.node.expr)
        with self.assertRaises(symbolic_shapes.GuardOnDataDependentSymNode):
            bool(loaded_u == fresh_u)

        class NonzeroShape(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.nonzero()

        nz_ep = export(NonzeroShape(), (torch.tensor([1, 0, 2, 0]),))
        nz_loaded = deserialize(serialize(nz_ep))
        (nz_out,) = self._get_output_fake_tensors(nz_loaded)
        nz_dim0 = nz_out.shape[0]
        assert isinstance(nz_dim0, torch.SymInt)
        nz_se = nz_dim0.node.shape_env
        assert nz_se is not None
        self.assertEqual(nz_se.bound_sympy(nz_dim0.node.expr), ValueRanges(0, 4))

    def test_static_model_omits_empty_sym_float_values_and_canonicalize_args(
        self,
    ) -> None:
        def contains_key(obj: object, target_key: str) -> bool:
            if isinstance(obj, dict):
                return target_key in obj or any(
                    contains_key(v, target_key) for v in obj.values()
                )
            if isinstance(obj, list):
                return any(contains_key(x, target_key) for x in obj)
            return False

        class StaticRelu(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.relu()

        class StaticCond(nn.Module):
            def forward(self, pred: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
                return torch.cond(pred, lambda t: t + 1, lambda t: t - 1, (x,))

        relu_ep = to_edge(export(StaticRelu(), (torch.randn(4),))).exported_program()
        relu_artifact = serialize(relu_ep)
        relu_json = json.loads(relu_artifact.exported_program.decode("utf-8"))
        self.assertFalse(contains_key(relu_json, "sym_float_values"))
        self.check_ep(relu_ep, deserialize(relu_artifact), (torch.randn(4),))

        buf = io.BytesIO()
        exir.save(relu_ep, buf)
        buf.seek(0)
        self.check_ep(relu_ep, exir.load(buf), (torch.randn(4),))

        cond_ep = export(StaticCond(), (torch.tensor(True), torch.randn(4)))
        cond_json = json.loads(serialize(cond_ep).exported_program.decode("utf-8"))
        self.assertFalse(contains_key(cond_json, "sym_float_values"))

        class SymFloatSlice(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x[: math.floor(x.shape[0] / 3)]

        sf_ep = export(
            SymFloatSlice(),
            (torch.randn(8, 4),),
            dynamic_shapes={"x": {0: Dim("b", min=6, max=20)}},
        )
        sf_json = json.loads(serialize(sf_ep).exported_program.decode("utf-8"))
        self.assertTrue(contains_key(sf_json, "sym_float_values"))

        # Concrete SymFloatArgument / SymBoolArgument values must not crash
        # canonicalize() under _UnionTag.__eq__.
        serialized_relu = (
            ExportedProgramSerializer().serialize(relu_ep).exported_program
        )
        serialized_relu.graph_module.graph.nodes[0].inputs.extend(
            [
                NamedArgument(
                    name="concrete_sym_float",
                    arg=Argument.create(
                        as_sym_float=SymFloatArgument.create(as_float=2.5)
                    ),
                ),
                NamedArgument(
                    name="concrete_sym_bool",
                    arg=Argument.create(
                        as_sym_bool=SymBoolArgument.create(as_bool=True)
                    ),
                ),
            ]
        )
        canonicalized = canonicalize(serialized_relu)
        self.assertEqual(len(canonicalized.graph_module.graph.sym_float_values), 0)

    def test_sym_float_unbacked_and_legacy_str_deserialization(self) -> None:
        # Legacy 5.6 str()-formatted SymExprs and mixed srepr assumptions still
        # deserialize cleanly with canonicalized symbols and range constraints.
        graph = Graph(
            inputs=[],
            outputs=[],
            nodes=[],
            tensor_values={},
            sym_int_values={
                "s77": SymInt.create(
                    as_expr=SymExpr(
                        expr_str="s77",
                        hint=SymExprHint.create(as_int=9),
                    )
                ),
                "fd": SymInt.create(
                    as_expr=SymExpr(
                        expr_str="(s77//3)",
                        hint=SymExprHint.create(as_int=3),
                    )
                ),
                "fl": SymInt.create(
                    as_expr=SymExpr(
                        expr_str="FloorToInt(IntTrueDiv(s77, 3))",
                        hint=SymExprHint.create(as_int=3),
                    )
                ),
                "fl_f0": SymInt.create(
                    as_expr=SymExpr(
                        expr_str="FloorToInt(f0)",
                        hint=SymExprHint.create(as_int=2),
                    )
                ),
                "fl_zuf9": SymInt.create(
                    as_expr=SymExpr(expr_str="FloorToInt(Symbol('zuf9'))")
                ),
                "s0_pos": SymInt.create(
                    as_expr=SymExpr(
                        expr_str="Symbol('s0', positive=True, integer=True)",
                        hint=SymExprHint.create(as_int=6),
                    )
                ),
                "s0_plain": SymInt.create(
                    as_expr=SymExpr(
                        expr_str="Symbol('s0')",
                        hint=SymExprHint.create(as_int=6),
                    )
                ),
            },
            sym_float_values={
                "f0": SymFloat.create(
                    as_expr=SymExpr(
                        expr_str="f0",
                        hint=SymExprHint.create(as_float=2.5),
                    )
                ),
            },
            sym_bool_values={
                "gt": SymBool.create(as_expr=SymExpr(expr_str="s77 > 2")),
                "legacy_true": SymBool.create(as_expr=SymExpr(expr_str="True")),
                "legacy_false": SymBool.create(as_expr=SymExpr(expr_str="False")),
            },
        )
        deserializer = GraphModuleDeserializer()
        deserializer.shape_env = symbolic_shapes.ShapeEnv(assume_static_by_default=True)
        deserializer.symbol_name_to_symbol = {}
        deserializer.symbol_name_to_range = {
            "s77": ValueRanges(6, 30),
            "s0": ValueRanges(2, 10),
        }
        deserializer.deserialize_graph(graph)

        s77_meta = deserializer.serialized_name_to_meta["s77"]
        gt_meta = deserializer.serialized_name_to_meta["gt"]
        fl_zuf9_meta = deserializer.serialized_name_to_meta["fl_zuf9"]
        s0_pos_meta = deserializer.serialized_name_to_meta["s0_pos"]
        s0_plain_meta = deserializer.serialized_name_to_meta["s0_plain"]
        assert isinstance(s77_meta, torch.SymInt)
        assert isinstance(gt_meta, torch.SymBool)
        assert isinstance(fl_zuf9_meta, torch.SymInt)
        assert isinstance(s0_pos_meta, torch.SymInt)
        assert isinstance(s0_plain_meta, torch.SymInt)
        self.assertTrue(s77_meta.node.expr.is_integer)
        self.assertEqual(
            deserializer.shape_env.bound_sympy(s77_meta.node.expr),
            ValueRanges(6, 30),
        )
        self.assertTrue(deserializer.shape_env.evaluate_expr(gt_meta.node.expr))
        self.assertTrue(deserializer.serialized_name_to_meta["legacy_true"])
        self.assertFalse(deserializer.serialized_name_to_meta["legacy_false"])
        (zuf9_sym,) = fl_zuf9_meta.node.expr.free_symbols
        self.assertIsNone(zuf9_sym.is_integer)
        self.assertEqual(s0_pos_meta.node.expr, s0_plain_meta.node.expr)
        self.assertTrue(s0_plain_meta.node.expr.is_positive)

    def test_deserialize_legacy_schema_without_sym_float_values(self) -> None:
        class LegacySymFloor(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + math.floor(x.shape[0])

        inputs = (torch.randn(4, 3),)
        program = to_edge(
            export(
                LegacySymFloor(),
                inputs,
                dynamic_shapes={"x": {0: Dim("batch", min=2, max=10)}},
            )
        ).exported_program()
        artifact = serialize(program)
        payload = json.loads(artifact.exported_program.decode("utf-8"))
        payload["schema_version"] = {"major": 5, "minor": 6}
        payload["graph_module"]["graph"].pop("sym_float_values", None)
        legacy_artifact = SerializedArtifact(
            json.dumps(payload).encode("utf-8"),
            artifact.state_dict,
            artifact.constants,
            artifact.example_inputs,
        )
        loaded = deserialize(legacy_artifact)
        self.check_ep(program, loaded, inputs, compare_closeness=True)
        self.check_ep(program, loaded, (torch.randn(7, 3),))


class TestFakeTensorArtifacts(unittest.TestCase):
    """`state_dict` / `constants` entries may be FakeTensors.

    `_reduce_fake_tensor` writes one as its `TensorMeta` -- shape and dtype, no
    storage -- so a caller can record a program's structure without its weight
    values. The tests above only ever serialize real tensors.
    """

    @contextmanager
    def _deserializer_on_the_stack(self) -> Iterator[None]:
        """Push what `_reconstruct_fake_tensor` reads.

        It rebuilds tensors through the current deserializer's fake mode, which
        only `deserialize()` puts on this stack. These tests round-trip the
        artifact alone, so they push it themselves.
        """
        deserializer = GraphModuleDeserializer()
        deserializer.fake_tensor_mode = FakeTensorMode()
        _CURRENT_DESERIALIZER.append(deserializer)
        try:
            yield
        finally:
            _CURRENT_DESERIALIZER.pop()

    def _round_trip(self, artifact: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        with self._deserializer_on_the_stack():
            return deserialize_torch_artifact(serialize_torch_artifact(artifact))

    def test_reading_leaves_a_callers_own_allowlist_entry_alone(self) -> None:
        """Reading must not revoke an allowance the caller set up itself.

        `safe_globals` subtracts on exit with no refcount, so entering it
        unconditionally removes a registration made with `add_safe_globals`.
        """
        previous = torch.serialization.get_safe_globals()
        torch.serialization.add_safe_globals([_reconstruct_fake_tensor])
        try:
            self._round_trip({"w": FakeTensorMode().from_tensor(torch.randn(2))})
            self.assertIn(
                _reconstruct_fake_tensor,
                torch.serialization.get_safe_globals(),
                "the caller's own registration must survive the load",
            )
        finally:
            torch.serialization.clear_safe_globals()
            torch.serialization.add_safe_globals(previous)

    def test_fake_tensor_artifact_round_trips(self) -> None:
        """The read path must accept what the write path produces.

        `weights_only=True` refuses any global that is not allowlisted,
        `_reconstruct_fake_tensor` included.
        """
        fake_mode = FakeTensorMode()
        artifact = {"w": fake_mode.from_tensor(torch.randn(4, 8))}
        self.assertIsInstance(artifact["w"], FakeTensor, "precondition")

        restored = self._round_trip(artifact)

        self.assertEqual({"w"}, set(restored))
        self.assertIsInstance(restored["w"], FakeTensor)
        self.assertEqual(torch.Size([4, 8]), restored["w"].shape)
        self.assertEqual(torch.float32, restored["w"].dtype)

    def test_integer_parameter_survives_deserialization(self) -> None:
        """A parameter of integer dtype must round-trip.

        Quantized weights are ones. Rebuilding with `nn.Parameter`'s default of
        `requires_grad=True` raises `only Tensors of floating point dtype can
        require gradients`.
        """
        fake_mode = FakeTensorMode()
        codes = torch.nn.Parameter(
            torch.randint(0, 255, (4, 8), dtype=torch.uint8), requires_grad=False
        )
        artifact = {"codes": fake_mode.from_tensor(codes)}
        self.assertIsInstance(artifact["codes"], torch.nn.Parameter, "precondition")

        restored = self._round_trip(artifact)

        self.assertIsInstance(restored["codes"], FakeTensor)
        self.assertIsInstance(restored["codes"], torch.nn.Parameter)
        self.assertEqual(torch.uint8, restored["codes"].dtype)
        self.assertFalse(restored["codes"].requires_grad)

    def test_requires_grad_is_derived_from_the_dtype(self) -> None:
        """`requires_grad` is rebuilt, not recovered -- pinned so it stays known.

        The reducer records only *that* an entry was a parameter, so a float one
        that had `requires_grad=False` comes back True.
        """
        fake_mode = FakeTensorMode()
        artifact = {
            "float_param": fake_mode.from_tensor(
                torch.nn.Parameter(torch.randn(4), requires_grad=False)
            ),
            "int_param": fake_mode.from_tensor(
                torch.nn.Parameter(
                    torch.zeros(4, dtype=torch.int64), requires_grad=False
                )
            ),
        }

        restored = self._round_trip(artifact)

        self.assertTrue(restored["float_param"].requires_grad, "derived, not kept")
        self.assertFalse(restored["int_param"].requires_grad, "cannot be anything else")

    def test_program_with_a_fake_state_dict_round_trips(self) -> None:
        """The whole program, not just the artifact -- the shape callers use.

        Only this reaches `_verify_exported_program_signature`, which requires
        every `InputKind.PARAMETER` entry to still be an `nn.Parameter`.
        """

        class Quantized(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.codes = nn.Parameter(
                    torch.randint(0, 255, (4, 4), dtype=torch.uint8),
                    requires_grad=False,
                )
                self.scales = nn.Parameter(torch.rand(4, 4), requires_grad=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.codes.to(torch.float32) * self.scales

        program = to_edge(
            export(Quantized(), (torch.randn(4, 4),), strict=True)
        ).exported_program()
        self.assertIn(
            InputKind.PARAMETER,
            [spec.kind for spec in program.graph_signature.input_specs],
            "the model must have parameters for this to test anything",
        )

        fake_mode = FakeTensorMode()
        program._state_dict = {
            name: fake_mode.from_tensor(tensor, static_shapes=True)
            for name, tensor in program.state_dict.items()
        }

        restored = deserialize(serialize(program))

        self.assertEqual(set(program.state_dict), set(restored.state_dict))
        for name, tensor in restored.state_dict.items():
            self.assertIsInstance(tensor, FakeTensor, f"{name} should stay fake")
            self.assertIsInstance(tensor, nn.Parameter, f"{name} stays a Parameter")
        self.assertEqual(torch.uint8, restored.state_dict["codes"].dtype)
