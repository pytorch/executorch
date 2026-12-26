# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import unittest
from itertools import product
from unittest.mock import patch

import torch
import torch.nn as nn
from executorch.exir import EdgeCompileConfig, memory, to_edge
from executorch.exir.capture._config import ExecutorchBackendConfig
from executorch.exir.dialects._ops import ops
from executorch.exir.passes import MemoryPlanningPass, ToOutVarPass
from executorch.exir.passes.normalize_view_copy_base_pass import (
    NormalizeViewCopyBasePass,
)
from executorch.exir.passes.reinplace import reinplace_pass
from executorch.exir.passes.replace_view_copy_with_view_pass import (
    ReplaceViewCopyWithViewPass,
)
from executorch.exir.passes.spec_prop_pass import SpecPropPass

from executorch.extension.pybindings.portable_lib import (  # @manual
    _load_for_executorch_from_buffer,
)
from torch.fx.passes.infra.pass_base import PassResult


class TestModel1(nn.Module):
    __test__ = False

    def __init__(self):
        super().__init__()
        self.parameter = nn.Parameter(torch.rand(5, 6))
        self.parameter.requires_grad = False
        self.parameter2 = nn.Parameter(torch.rand(30))
        self.parameter2.requires_grad = False

    def forward(self, x):
        v1 = self.parameter.view(
            6, 5
        )  # removed, lifetime of parameter will be extended
        v2 = x.view(6, 5)  # not removed
        v3 = torch.ops.aten.mul.Tensor(v1, v2).view(
            30
        )  # removed, lifetime of mul.Tensor will be extended
        v4 = torch.ops.aten.mul.Tensor(v3, self.parameter2)
        v5 = v4.view(6, 5)  # not removed, output of the graph
        v6 = v4.view(2, 15)  # not removed, output of the graph
        return v5, v6

    def get_example_inputs(self):
        return (torch.rand(5, 6),)


class TestRemoveViewCopy(unittest.TestCase):
    def _run_view_and_reinplace_passes(
        self, model: nn.Module, example_inputs: tuple
    ) -> torch.fx.GraphModule:
        ep = to_edge(
            torch.export.export(model.eval(), example_inputs, strict=True)
        ).exported_program()
        reinplace_pass(ep)
        graph_module = SpecPropPass()(ep.graph_module).graph_module
        NormalizeViewCopyBasePass()(graph_module)
        ReplaceViewCopyWithViewPass()(graph_module)
        return graph_module

    def _check_in_place_program(self, model: nn.Module, *calls, **config) -> None:
        program = to_edge(
            torch.export.export(model, calls[0], strict=True)
        ).to_executorch(ExecutorchBackendConfig(run_reinplace_pass=True, **config))
        runtime = _load_for_executorch_from_buffer(program.buffer)
        for inputs in calls:
            actual = tuple(runtime.run_method("forward", inputs))
            torch.testing.assert_close(actual, tuple(model(*inputs)))

    def test_flatten_layout_runtime(self) -> None:
        class Flatten(nn.Module):
            def __init__(self, internal_channels_last):
                super().__init__()
                self.internal_channels_last = internal_channels_last

            def forward(self, x):
                if self.internal_channels_last:
                    x = x.clone(memory_format=torch.channels_last)
                return x.flatten(2).transpose(1, 2)

        for layout, skip_dim_order, remove_view_copy in product(
            ("contiguous", "channels_last", "singleton", "internal"),
            (False, True),
            (False, True),
        ):
            # Explicit layout conversions require dim-order operators.
            if layout == "internal" and skip_dim_order:
                continue
            with self.subTest(
                layout=layout,
                skip_dim_order=skip_dim_order,
                remove_view_copy=remove_view_copy,
            ):
                channels = 1 if layout == "singleton" else 3
                x = torch.arange(16 * channels, dtype=torch.float32).reshape(
                    2, channels, 2, 4
                )
                if layout in ("channels_last", "singleton"):
                    x = x.contiguous(memory_format=torch.channels_last)
                model = Flatten(layout == "internal").eval()
                edge = to_edge(
                    torch.export.export(model, (x,), strict=True),
                    compile_config=EdgeCompileConfig(_skip_dim_order=skip_dim_order),
                )
                program = edge.to_executorch(
                    config=ExecutorchBackendConfig(remove_view_copy=remove_view_copy)
                )
                targets = [
                    node.target for node in program.exported_program().graph.nodes
                ]
                uses_view = remove_view_copy and layout in ("contiguous", "singleton")
                self.assertEqual(memory.view in targets, uses_view)
                self.assertEqual(torch.ops.aten.view_copy.out in targets, not uses_view)
                if skip_dim_order and layout != "internal":
                    self.assertFalse(any("dim_order" in str(t) for t in targets))
                    self.assertNotIn(torch.ops.aten._to_copy.out, targets)
                runtime = _load_for_executorch_from_buffer(program.buffer)
                actual = runtime.run_method("forward", (x,))[0]
                torch.testing.assert_close(actual, model(x), rtol=0, atol=0)

    def test_view_replacement_preserves_input_layout(self) -> None:
        class Flatten(nn.Module):
            def forward(self, x):
                return x.flatten(2).transpose(1, 2)

        for channels in (1, 3):
            for channels_last in (False, True):
                with self.subTest(channels=channels, channels_last=channels_last):
                    x = torch.arange(8 * channels, dtype=torch.float32).reshape(
                        1, channels, 2, 4
                    )
                    if channels_last:
                        x = x.contiguous(memory_format=torch.channels_last)
                    graph = self._run_view_and_reinplace_passes(Flatten(), (x,))
                    targets = [node.target for node in graph.graph.nodes]
                    if channels_last and channels > 1:
                        self.assertNotIn(memory.view, targets)
                        self.assertIn(ops.edge.aten.view_copy.default, targets)
                    else:
                        self.assertIn(memory.view, targets)

    def test_disable(self) -> None:
        model = TestModel1()
        model.eval()
        example_inputs = model.get_example_inputs()
        ep = torch.export.export(model, example_inputs, strict=True)
        etpm = to_edge(ep).to_executorch(
            config=ExecutorchBackendConfig(
                remove_view_copy=False,
                memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False),
            ),
        )

        for node in etpm.exported_program().graph_module.graph.nodes:
            assert node.target != memory.view

    def test_output_matches(self) -> None:
        model = TestModel1()
        model.eval()
        example_inputs = model.get_example_inputs()
        ep = torch.export.export(model, example_inputs, strict=True)

        epm_remove = to_edge(ep)
        epm_no_remove = copy.deepcopy(
            epm_remove
        )  # to_executorch modifies the edge_program, so we make a copy

        # Run pass with no removal
        etpm_remove = epm_remove.to_executorch(
            config=ExecutorchBackendConfig(
                remove_view_copy=True,
                memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False),
            ),
        )

        # Run pass with removal
        etpm_no_remove = epm_no_remove.to_executorch(
            config=ExecutorchBackendConfig(
                remove_view_copy=True,
                memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False),
            ),
        )

        out_remove_v5, out_remove_v6 = etpm_remove.exported_program().module()(
            *example_inputs
        )
        out_no_remove_v5, out_no_remove_v6 = etpm_no_remove.exported_program().module()(
            *example_inputs
        )

        self.assertTrue(torch.allclose(out_remove_v5, out_no_remove_v5))
        self.assertTrue(torch.allclose(out_remove_v6, out_no_remove_v6))

    def test_spec(self) -> None:
        model = TestModel1()
        model.eval()
        example_inputs = model.get_example_inputs()
        ep = torch.export.export(model, example_inputs, strict=True)

        etpm = to_edge(ep).to_executorch(
            config=ExecutorchBackendConfig(
                remove_view_copy=True,
                memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False),
            ),
        )

        # etpm.exported_program().graph.print_tabular()

        # idx  opcode         name                      target                              args                                                kwargs
        # ---  -------------  ------------------------  ----------------------------------  --------------------------------------------------  ----------------
        # 0    placeholder    p_parameter               p_parameter                         ()                                                  {}
        # 1    placeholder    p_parameter2              p_parameter2                        ()                                                  {}
        # 2    placeholder    x                         x                                   ()                                                  {}
        # 3    call_function  aten_view_copy_default    <function view at 0x7fe57bea6d40>   (p_parameter, [6, 5])                               {}
        # 4    call_function  aten_view_copy_default_1  <function view at 0x7fe57bea6d40>   (x, [6, 5])                                         {}
        # 5    call_function  alloc                     <function alloc at 0x7fe57bea6c20>  (((6, 5), torch.float32),)                          {}
        # 6    call_function  aten_mul_tensor           aten.mul.out                        (aten_view_copy_default, aten_view_copy_default_1)  {'out': alloc}
        # 7    call_function  aten_view_copy_default_2  <function view at 0x7fe57bea6d40>   (aten_mul_tensor, [30])                             {}
        # 8    call_function  alloc_1                   <function alloc at 0x7fe57bea6c20>  (((30,), torch.float32),)                           {}
        # 9    call_function  aten_mul_tensor_1         aten.mul.out                        (aten_view_copy_default_2, p_parameter2)            {'out': alloc_1}
        # 10   call_function  alloc_2                   <function alloc at 0x7fe57bea6c20>  (((6, 5), torch.float32),)                          {}
        # 11   call_function  aten_view_copy_default_3  aten.view_copy.out                  (aten_mul_tensor_1, [6, 5])                         {'out': alloc_2}
        # 12   output         output_1                  output                              ((aten_view_copy_default_3,),)                      {}

        for node in etpm.exported_program().graph.nodes:
            if node.name == "p_parameter":
                # p_parameter's lifetime is extended through aten_view_copy_default (memory.view) to idx 6
                self.assertEqual(node.meta["spec"].lifetime, [0, 6])
            elif node.name == "aten_view_copy_default":
                # aten_view_copy_default is a memory.view of p_parameter.
                # p_parameter is a constant with storage, so we check that the view's storage matches the base

                # assert base is p_parameter
                self.assertEqual(node.args[0].name, "p_parameter")

                # assert base is const with storage
                self.assertTrue(node.args[0].meta["spec"].const)
                self.assertTrue(node.args[0].meta["spec"].storage is not None)
                self.assertTrue(node.args[0].meta["spec"].mem_id is None)
                self.assertTrue(node.args[0].meta["spec"].mem_offset is None)

                # assert self is const with storage
                self.assertTrue(node.meta["spec"].const)
                self.assertTrue(node.meta["spec"].storage is not None)
                self.assertTrue(node.meta["spec"].mem_id is None)
                self.assertTrue(node.meta["spec"].mem_offset is None)

                # assert storage matches
                self.assertEqual(
                    node.meta["spec"].storage, node.args[0].meta["spec"].storage
                )

                # assert lifetime matches
                self.assertEqual(
                    node.meta["spec"].lifetime, node.args[0].meta["spec"].lifetime
                )
            elif node.name == "aten_mul_tensor":
                # aten_mul_tensor's lifetime is extended through aten_view_copy_default_2 (memory.view) to idx 9
                self.assertEqual(node.meta["spec"].lifetime, [5, 9])
            elif node.name == "aten_view_copy_default_2":
                # aten_view_copy_default_2 is a memory.view of aten_mul_tensor

                # assert base is aten_mul_tensor
                self.assertEqual(node.args[0].name, "aten_mul_tensor")

                # assert base and self are not const, do not have storage,
                # but do have mem_id and mem_offset
                self.assertFalse(node.args[0].meta["spec"].const)
                self.assertTrue(node.args[0].meta["spec"].storage is None)
                self.assertTrue(node.args[0].meta["spec"].mem_id is not None)
                self.assertTrue(node.args[0].meta["spec"].mem_offset is not None)

                self.assertFalse(node.meta["spec"].const)
                self.assertTrue(node.meta["spec"].storage is None)
                self.assertTrue(node.meta["spec"].mem_id is not None)
                self.assertTrue(node.meta["spec"].mem_offset is not None)

                # assert self and base mem_id, mem_offset, and lifetime matches
                self.assertEqual(
                    node.meta["spec"].mem_id, node.args[0].meta["spec"].mem_id
                )
                self.assertEqual(
                    node.meta["spec"].mem_offset, node.args[0].meta["spec"].mem_offset
                )
                self.assertEqual(
                    node.meta["spec"].lifetime, node.args[0].meta["spec"].lifetime
                )

        # Test evalues in execution plan
        plan = etpm.executorch_program.execution_plan[0]
        self.assertEqual(plan.operators[0].name, "executorch_prim::et_view")
        self.assertEqual(plan.operators[1].name, "aten::mul")
        self.assertEqual(plan.operators[2].name, "aten::view_copy")

        instructions = plan.chains[0].instructions
        self.assertEqual(len(instructions), 5)

        self.assertEqual(instructions[0].instr_args.op_index, 0)  # view @ idx2
        self.assertEqual(instructions[1].instr_args.op_index, 1)  # aten:mul @ idx6
        self.assertEqual(instructions[2].instr_args.op_index, 1)  # aten:mul @ idx9
        self.assertEqual(
            instructions[3].instr_args.op_index, 2
        )  # aten:view_copy @ idx11
        self.assertEqual(
            instructions[4].instr_args.op_index, 2
        )  # aten:view_copy @ idx11

    def test_elide_static_views_does_not_remove_dynamic_views(self) -> None:
        class TestModel(nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                x = x + x
                x = x.view(-1, 1)
                return 2 * x

        model = TestModel()
        model.eval()
        example_inputs = (torch.rand(5, 6),)
        dynamic_shapes = {"x": {0: torch.export.Dim("dim0", min=1, max=10)}}
        ep = torch.export.export(
            model, example_inputs, strict=True, dynamic_shapes=dynamic_shapes
        )
        etpm = to_edge(ep).to_executorch(
            config=ExecutorchBackendConfig(
                remove_view_copy=True,
                memory_planning_pass=MemoryPlanningPass(alloc_graph_input=True),
            ),
        )
        plan = etpm.executorch_program.execution_plan[0]
        op_names = [op.name for op in plan.operators]
        self.assertTrue("executorch_prim::et_view" in op_names)

    def test_mutated_view_with_live_base_is_not_replaced(self) -> None:
        class TestModel(nn.Module):
            def forward(self, x, indices, values):
                base = torch.relu(x)
                viewed = base.view(4, 3)
                changed = torch.ops.aten.index_put.default(viewed, [indices], values)
                return base, changed

        inputs = (
            torch.arange(12, dtype=torch.float32).reshape(4, 3),
            torch.tensor([0]),
            torch.tensor([[100.0, 101.0, 102.0]]),
        )
        expected = TestModel()(*copy.deepcopy(inputs))
        graph_module = self._run_view_and_reinplace_passes(TestModel(), inputs)
        actual = graph_module(*copy.deepcopy(inputs))

        self.assertFalse(any(n.target == memory.view for n in graph_module.graph.nodes))
        self.assertTrue(torch.equal(expected[0], actual[0]))
        self.assertTrue(torch.equal(expected[1], actual[1]))

    def test_mutated_view_with_dead_base_is_replaced(self) -> None:
        class TestModel(nn.Module):
            def forward(self, x, indices, values):
                base = torch.relu(x)
                viewed = base.view(4, 3)
                return torch.ops.aten.index_put.default(viewed, [indices], values)

        inputs = (
            torch.arange(12, dtype=torch.float32).reshape(4, 3),
            torch.tensor([0]),
            torch.tensor([[100.0, 101.0, 102.0]]),
        )
        expected = TestModel()(*copy.deepcopy(inputs))
        graph_module = self._run_view_and_reinplace_passes(TestModel(), inputs)
        actual = graph_module(*copy.deepcopy(inputs))

        self.assertTrue(any(n.target == memory.view for n in graph_module.graph.nodes))
        self.assertTrue(torch.equal(expected, actual[0]))

    def test_existing_view_aliases_survive_memory_planning(self) -> None:
        class TestModel(nn.Module):
            def forward(self, x, indices, values):
                base = torch.relu(x)
                viewed = base.view(4, 3)
                return torch.ops.aten.index_put.default(viewed, [indices], values)

        inputs = (
            torch.arange(12, dtype=torch.float32).reshape(4, 3),
            torch.tensor([0]),
            torch.tensor([[100.0, 101.0, 102.0]]),
        )
        ep = to_edge(
            torch.export.export(TestModel().eval(), inputs, strict=True)
        ).exported_program()
        reinplace_pass(ep)
        graph_module = SpecPropPass()(ep.graph_module).graph_module
        inplace_node = next(
            node
            for node in graph_module.graph.nodes
            if node.target == ops.edge.aten.index_put_.default
        )
        view_node = inplace_node.args[0]

        # Model a pipeline that has already propagated in-place aliases.
        inplace_node.meta["spec"] = view_node.meta["spec"]
        graph_module.graph.output_node().meta["spec"] = (view_node.meta["spec"],)

        NormalizeViewCopyBasePass()(graph_module)
        ReplaceViewCopyWithViewPass()(graph_module)
        self.assertIs(view_node.target, memory.view)
        ToOutVarPass()(graph_module)
        MemoryPlanningPass()(graph_module)

        self.assertIs(inplace_node.args[0], view_node)
        self.assertIs(inplace_node.meta["spec"], view_node.meta["spec"])
        self.assertIs(
            graph_module.graph.output_node().meta["spec"][0], view_node.meta["spec"]
        )

    def test_every_order_of_views_and_writes(self) -> None:
        class TestModel(nn.Module):
            def forward(self, x, rows):
                first = product([0], range(2), range(2))
                second = product(range(2), range(3), range(3))
                outputs = []
                for steps in product(first, second):
                    tensors = [torch.relu(x)]
                    for base, written, read in steps:
                        tensors.append(tensors[base].view(4, 3))
                        values = x if read == written else tensors[read]
                        tensors[written] = tensors[written].index_put((rows,), values)
                    outputs.append(tensors[written])
                return [output + 1 for output in outputs]

        inputs = (torch.rand(4, 3), torch.tensor([1, 2, 3, 0]))
        self._check_in_place_program(TestModel(), inputs)

    def test_view_behind_a_removed_clone(self) -> None:
        class TestModel(nn.Module):
            def forward(self, x, values):
                y = torch.relu(x)
                view = y.view(3, 4)
                old = view.clone()
                new = view.index_put((torch.tensor([1]),), values)
                last = y.index_put((torch.tensor([3]),), values[:, :3])
                # After both writes, y still has the first 6 old values. view does not.
                return new + 1, last + 1, old.view(2, 6)[0] + 1

        def remove_clones(graph_module):
            clone = ops.edge.dim_order_ops._clone_dim_order.default
            for node in graph_module.graph.find_nodes(op="call_function", target=clone):
                node.replace_all_uses_with(node.args[0])
            return PassResult(graph_module, True)

        inputs = (torch.rand(4, 3), torch.full((1, 4), 100.0))
        self._check_in_place_program(TestModel(), inputs, passes=[remove_clones])

    def test_written_view_of_a_buffer(self) -> None:
        class TestModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("table", torch.arange(12.0))

            def forward(self, row, values):
                return (self.table.view(4, 3).index_put((row,), values),)

        # The first call must not change what the second call reads.
        calls = [(torch.tensor([row]), torch.full((1, 3), 100.0)) for row in (1, 2)]
        self._check_in_place_program(TestModel(), *calls)

    def test_ops_that_write_over_their_input(self) -> None:
        class TestModel(nn.Module):
            def forward(self, x, rows, values):
                y = torch.relu(x).view(4, 3)
                changed = y.index_put((rows,), values)
                z = torch.sigmoid(x)
                # The second view could write over the first one, but not over z.
                view = z.view(4, 3).view(4, 3)
                total = z + z.view(1, 12)
                softmax = torch.softmax(view, -1) + 1
                return changed + 1, torch.softmax(y, -1) + 1, softmax, total, z + 1

        inputs = (torch.rand(12), torch.tensor([1]), torch.full((1, 3), 100.0))
        aten = ops.edge.aten
        self._check_in_place_program(
            TestModel(),
            inputs,
            reinplace_extra_ops=frozenset(
                {aten._softmax.default, aten.view_copy.default}
            ),
        )

    def test_direct_base_of_a_view_stays_a_copy(self) -> None:
        class TestModel(nn.Module):
            def forward(self, x):
                return torch.relu(x).view(3, 4).view(12) + 1

        ep = to_edge(
            torch.export.export(TestModel(), (torch.rand(4, 3),), strict=True)
        ).exported_program()
        graph_module = SpecPropPass()(ep.graph_module).graph_module
        ReplaceViewCopyWithViewPass()(graph_module)
        targets = [node.target for node in graph_module.graph.nodes]
        self.assertEqual(targets.count(memory.view), 1)

    def test_reads_graph_nodes_a_fixed_number_of_times(self) -> None:
        def count_reads(num_views: int) -> int:
            class TestModel(nn.Module):
                def forward(self, x):
                    for _ in range(num_views):
                        x = (x + 1).view(x.shape[1], x.shape[0])
                    return x + 1

            ep = to_edge(
                torch.export.export(TestModel(), (torch.rand(4, 3),), strict=True)
            ).exported_program()
            graph_module = SpecPropPass()(ep.graph_module).graph_module
            reads = []
            nodes = torch.fx.Graph.nodes.fget
            counted = property(lambda graph: reads.append(graph) or nodes(graph))
            with patch.object(torch.fx.Graph, "nodes", counted):
                ReplaceViewCopyWithViewPass()(graph_module)
            return len(reads)

        self.assertEqual(count_reads(2), count_reads(8))

    def test_base_mutation_after_last_view_read_allows_replacement(self) -> None:
        class TestModel(nn.Module):
            def forward(self, x, indices, values):
                base = torch.relu(x)
                viewed = base.view(4, 3)
                observed = viewed.clone()
                changed = torch.ops.aten.index_put.default(base, [indices], values)
                return observed, changed

        inputs = (
            torch.arange(12, dtype=torch.float32).reshape(4, 3),
            torch.tensor([0]),
            torch.tensor([[100.0, 101.0, 102.0]]),
        )
        expected = TestModel()(*copy.deepcopy(inputs))
        graph_module = self._run_view_and_reinplace_passes(TestModel(), inputs)
        actual = graph_module(*copy.deepcopy(inputs))

        self.assertTrue(any(n.target == memory.view for n in graph_module.graph.nodes))
        self.assertTrue(torch.equal(expected[0], actual[0]))
        self.assertTrue(torch.equal(expected[1], actual[1]))

    def test_base_mutation_before_view_read_prevents_replacement(self) -> None:
        class TestModel(nn.Module):
            def forward(self, x, indices, values):
                base = torch.relu(x)
                viewed = base.view(4, 3)
                changed = torch.ops.aten.index_put.default(base, [indices], values)
                observed = viewed.clone()
                return changed, observed

        inputs = (
            torch.arange(12, dtype=torch.float32).reshape(4, 3),
            torch.tensor([0]),
            torch.tensor([[100.0, 101.0, 102.0]]),
        )
        expected = TestModel()(*copy.deepcopy(inputs))
        graph_module = self._run_view_and_reinplace_passes(TestModel(), inputs)
        actual = graph_module(*copy.deepcopy(inputs))

        self.assertFalse(any(n.target == memory.view for n in graph_module.graph.nodes))
        self.assertTrue(torch.equal(expected[0], actual[0]))
        self.assertTrue(torch.equal(expected[1], actual[1]))
