# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import itertools
import operator
import unittest
from typing import Any, Callable, cast, Dict, List, Optional, Set, Tuple, Type, Union

import executorch.exir as exir

try:
    import executorch.kernels.portable  # noqa: F401
except ModuleNotFoundError:
    import logging

    logging.warning(
        "Failed to load portable_custom_ops_aot_lib. This is expected only if running in BUCK "
        "where the library is loaded via preload_deps in the TARGETS file."
    )
    del logging

import torch
from executorch.exir import (
    EdgeCompileConfig,
    ExecutorchBackendConfig,
    ExecutorchProgramManager,
    memory,
    schema,
    to_edge,
)
from executorch.exir.backend.partitioner import Partitioner
from executorch.exir.backend.test.device_util import (
    _copy_across_device_boundary,
    BuffersOnDevicePlanningPass,
    CpuOnlyPartitioner,
    DeviceAwarePartitioner,
)
from executorch.exir.capture._capture import patch_forward
from executorch.exir.delegate import executorch_call_delegate
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.error import InternalError
from executorch.exir.inplace_aliasing import is_inplace_node
from executorch.exir.memory_planning import (
    _do_user_inputs_exist,
    _extend_storage_base_lifetimes,
    _reserve_memory_for_views,
    apply_algo,
    collect_specs_from_nodes,
    filter_nodes,
    get_node_tensor_specs,
    greedy,
    MemoryAlgoResult,
    MemoryPlanningAlgorithmSuite,
    naive,
    Verifier,
)
from executorch.exir.pass_base import ExportPass, PassResult
from executorch.exir.pass_manager import PassManager
from executorch.exir.passes import (  # noqa
    MemoryPlanningPass,
    SpecPropPass,
    ToOutVarPass,
)
from executorch.exir.passes.init_mutable_pass import InitializedMutableBufferPass
from executorch.exir.passes.propagate_device_config import PropagateDeviceConfig
from executorch.exir.passes.reinplace import DEFAULT_INPLACEABLE_OPS, reinplace_pass
from executorch.exir.passes.replace_view_copy_with_view_pass import _ViewSpec
from executorch.exir.passes.sym_shape_eval_pass import ConstraintBasedSymShapeEvalPass
from executorch.exir.schema import (
    DeviceType,
    ExecutionPlan,
    NonConstBufferDevice,
    Program,
)
from executorch.exir.sym_util import EnumerationBudget, eval_upper_bound
from executorch.exir.tensor import TensorSpec
from executorch.extension.pybindings.portable_lib import (  # @manual=//executorch/extension/pybindings:portable_lib
    _load_for_executorch_from_buffer,
)
from functorch.experimental.control_flow import map as torch_map
from parameterized import parameterized
from torch import nn
from torch._dynamo.source import ConstantSource
from torch.ao.quantization import (  # @manual=//caffe2:torch
    float_qparams_weight_only_qconfig,
)
from torch.ao.quantization.backend_config.executorch import (
    get_executorch_backend_config,
)
from torch.ao.quantization.observer import (
    default_dynamic_quant_observer,
    default_per_channel_weight_observer,
)
from torch.ao.quantization.qconfig_mapping import QConfig, QConfigMapping
from torch.ao.quantization.quantize_fx import (
    _convert_to_reference_decomposed_fx,
    prepare_fx,
)
from torch.export import export, ExportedProgram
from torch.export.experimental import _export_forward_backward
from torch.export.exported_program import ExportGraphSignature
from torch.fx import Graph, GraphModule, Node
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv
from torch.nn import functional as F
from torch.utils import _pytree as pytree
from torch.utils._sympy.numbers import int_oo
from torch.utils._sympy.value_ranges import bound_sympy


def swap_modules(
    module: torch.nn.Module,
    condition: Callable[[torch.nn.Module], bool],
    convert_func: Callable[[torch.nn.Module], torch.nn.Module],
) -> None:
    reassign = {}
    for name, mod in module.named_children():
        swap_modules(mod, condition, convert_func)
        if condition(mod):
            out = convert_func(mod)
            reassign[name] = out
    for key, value in reassign.items():
        module._modules[key] = value


class ToyModelForMemPlanning(torch.nn.Module):
    def __init__(self) -> None:
        super(ToyModelForMemPlanning, self).__init__()

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        o = a
        for _ in range(10):
            o = o * a
            o = o + b
        return o

    def get_random_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(10), torch.randn(10))


class MultiEntryPointStatefulModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("state", torch.zeros(2, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.state.add_(x).view(-1) * 2

    def set_state(self, state: torch.Tensor) -> None:
        self.state.copy_(state)

    def get_state(self) -> torch.Tensor:
        return self.state

    def get_example_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.ones(1),)


class ModelWithDifferentTensorSizes(torch.nn.Module):
    def __init__(self) -> None:
        super(ModelWithDifferentTensorSizes, self).__init__()
        self.linears = torch.nn.ModuleList()
        for x in [2, 4, 8, 16, 32, 64, 128]:
            self.linears.append(torch.nn.Linear(x, x * 2))

    def forward(self, i: torch.Tensor) -> torch.Tensor:
        o1 = i
        for linear in self.linears:
            o1 = linear(o1)
        o2 = i
        for linear in self.linears:
            o2 = linear(o2)
        return o1 + o2

    def get_random_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(2),)


class LinearsWithDifferentSizeAndViewOps(torch.nn.Module):
    def __init__(self) -> None:
        super(LinearsWithDifferentSizeAndViewOps, self).__init__()
        self.linears = torch.nn.ModuleList()
        for x in [8, 16, 32, 64]:
            self.linears.append(torch.nn.Linear(x, x * 2))

    def forward(self, i: torch.Tensor) -> torch.Tensor:
        o1 = i
        for linear in self.linears:
            o1 = linear(o1)
        o1 = o1.view(-1, 64, 2)
        o1 = o1 + 1
        o2 = i
        for linear in self.linears:
            o2 = linear(o2)
        return o1.view(-1, 128) + o2

    def get_random_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(3, 8),)


class ModuleReturnTwo(nn.Module):
    def __init__(self) -> None:
        super(ModuleReturnTwo, self).__init__()
        self.linear1 = nn.Linear(8, 8)
        self.linear2 = nn.Linear(8, 8)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        o1 = self.linear1(x)
        o2 = self.linear2(x)
        return o1, o2

    def get_random_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(8),)


class ModuleListArg(nn.Module):
    r"""
    The module split a tensor and concat the parts again. The cat op will receive
    a list of tensors as argument. We want to make sure we can handle lifetime
    of tensors embedded inside a list arg correctly.
    """

    def __init__(self) -> None:
        super(ModuleListArg, self).__init__()

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        s0, s1 = torch.tensor_split(a, 2)
        s = torch.cat([s0, s1], 0)
        return s

    def get_random_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(8),)

    @staticmethod
    def extra_check(
        testcase: unittest.TestCase, graph_module: torch.fx.GraphModule
    ) -> None:
        """
        Make sure the getitem nodes live as long as when the cat node starts alive
        since the cat node should have a list argument containing all the getitem nodes.
        """
        getitem_specs = []
        cat_specs = []
        for node in graph_module.graph.nodes:
            if node.target == torch.ops.aten.cat.out:
                cat_specs.append(node.meta["spec"])
            elif node.target == torch.ops.aten.slice_copy.Tensor_out:
                getitem_specs.append(node.meta["spec"])

        testcase.assertEqual(1, len(cat_specs))
        testcase.assertEqual(2, len(getitem_specs))
        for getitem_spec in getitem_specs:
            testcase.assertTrue(getitem_spec.lifetime[1] >= cat_specs[0].lifetime[0])


class CustomPoolMemoryPlanningPass(MemoryPlanningPass):
    def call(self, graph_module: GraphModule) -> PassResult:
        for subgm in graph_module.modules():
            if not isinstance(subgm, GraphModule):
                continue
            for node in subgm.graph.nodes:
                # mem_id = 1 placeholder and outputs of mul
                # mem_id = 3 for outputs of add
                # parent class will copy spec will to alloc nodes
                if node.op == "placeholder":
                    node.meta["spec"].mem_id = 1
                    continue

                if node.op != "call_function":
                    continue

                if node.target == torch.ops.aten.add.out:
                    node.meta["spec"].mem_id = 3
                elif node.target == torch.ops.aten.mul.out:
                    node.meta["spec"].mem_id = 1

        return super().run(graph_module)

    def run(
        self,
        graph_module: torch.fx.GraphModule,
        graph_signature: Optional[ExportGraphSignature] = None,
    ) -> PassResult:
        return self.call(graph_module)


class MultiplePoolsToyModel(torch.nn.Module):
    def forward(self, a: torch.Tensor) -> torch.Tensor:
        # a: mem_id = 1, offset = 0
        # b: mem_id = 3, offset = 0
        # c: mem_id = 1, offset = 4
        # d: mem_id = 3, offset = 4
        # greedy:
        # e: mem_id = 1, offset = 0
        # naive:
        # e: mem_id = 1, offset = 8
        b = a + a
        c = a * b
        d = c + b
        e = c * d
        return e


def maketest(
    module_cls: Type[torch.nn.Module],
    criteria: Optional[List[Tuple[Callable[..., MemoryAlgoResult], bool]]] = None,
    extra_check: Optional[Callable[..., None]] = None,
    use_functionalization: bool = True,
    alloc_graph_input: bool = True,
    alloc_graph_output: bool = True,
    alloc_mutable_buffer: bool = True,
    has_unused_graph_input: bool = False,
) -> Callable[..., None]:
    # parameterized.expand is not compatible with maketest. I'll just loop thru
    # the test setups in the wrapper.
    def wrapper(self: "TestMemoryPlanning") -> None:
        nonlocal criteria
        if not criteria:
            criteria = [
                # naive algorithm does not reuse tensor storages
                (naive, False),
                # greedy algorithm should reuse tensor storages in the testing model
                (greedy, True),
            ]

        for algo, expect_reuse in criteria:
            print(
                f"algo {getattr(algo, '__name__', repr(algo))}, expect_reuse {expect_reuse}"
            )
            eager_module = module_cls().eval()
            # pyre-fixme[29]: `Union[nn.modules.module.Module,
            #  torch._tensor.Tensor]` is not a function.
            inputs = eager_module.get_random_inputs()
            graph_module = (
                to_edge(export(eager_module, inputs, strict=True))
                .exported_program()
                .graph_module
            )
            mem_algo = MemoryPlanningAlgorithmSuite(algo_list=[algo])
            graph_module = PassManager(
                passes=[
                    SpecPropPass(),
                    ToOutVarPass(),
                    MemoryPlanningPass(
                        mem_algo,
                        alloc_graph_input=alloc_graph_input,
                        alloc_graph_output=alloc_graph_output,
                    ),
                ],
            )(graph_module).graph_module

            self.verify_reuse(
                graph_module,
                expect_reuse,
                alloc_graph_input,
                alloc_graph_output,
                alloc_mutable_buffer,
            )
            self.verify_graph_input_output(
                graph_module,
                alloc_graph_input,
                alloc_graph_output,
                alloc_mutable_buffer,
            )

            self.verify_overlap_placeholders(has_unused_graph_input, graph_module)

            # print(f"Final code: {graph_module.code}")
            # print(f"Final graph: {graph_module.graph}")

            if extra_check:
                extra_check(self, graph_module)

    return wrapper


class TestMemoryPlanningUserInputs(unittest.TestCase):
    """
    Ensure that MemoryPlanning Verifer only assumes a model
    has a user input if it has at least one tensor input.
    """

    def test_tensor_only_inputs(self) -> None:
        class TensorModel(torch.nn.Module):
            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                return x + y

        model = TensorModel()
        inputs = (torch.randn(2), torch.randn(2))
        ep = export(model, inputs, strict=True)
        result = _do_user_inputs_exist(graph_signature=ep.graph_signature)
        self.assertTrue(result)

    def test_mixed_inputs(self) -> None:
        class MixedModel(torch.nn.Module):
            def forward(self, x: torch.Tensor, y: int) -> torch.Tensor:
                return x * y

        model = MixedModel()
        inputs = (torch.randn(2), 3)
        ep = export(model, inputs, strict=True)
        result = _do_user_inputs_exist(graph_signature=ep.graph_signature)
        self.assertTrue(result)

    def test_primitive_only_inputs(self) -> None:
        class PrimModel(torch.nn.Module):
            def forward(self, x: int, y: float) -> float:
                return x * y

        model = PrimModel()
        inputs = (2, 3.0)
        ep = export(model, inputs, strict=True)
        result = _do_user_inputs_exist(graph_signature=ep.graph_signature)
        self.assertFalse(result)

    def test_no_inputs(self) -> None:
        class NoInputModel(torch.nn.Module):
            def forward(self) -> torch.Tensor:
                return torch.tensor(1.0)

        model = NoInputModel()
        ep = export(model, (), strict=True)
        result = _do_user_inputs_exist(graph_signature=ep.graph_signature)
        self.assertFalse(result)


class TestMemoryPlanning(unittest.TestCase):
    def verify_reuse(
        self,
        graph_module: torch.fx.GraphModule,
        expect_reuse: bool,
        alloc_graph_input: bool,
        alloc_graph_output: bool,
        alloc_mutable_buffer: bool,
    ) -> None:
        r"""
        Do sanity check and verify tensor storage reuse.

        There should NOT be any tensor storage overlapping between tensors that have
        overlapping lifetime.

        expect_reuse is True if we expect the algorithm reuse tensor storages
        for at least a pair of tensors in the current testing setup.
        """
        # this method throws if 2 tensors overlap both lifetime and storage.
        num_reuse_pairs = Verifier(
            graph_module,
            alloc_graph_input=alloc_graph_input,
            alloc_graph_output=alloc_graph_output,
            alloc_mutable_buffers=alloc_mutable_buffer,
        ).verify_storage_reuse()

        print(f"num_reuse_pairs is {num_reuse_pairs}")
        if expect_reuse:
            self.assertTrue(num_reuse_pairs > 0)
        else:
            self.assertTrue(num_reuse_pairs == 0)

    def verify_graph_input_output(
        self,
        graph_module: torch.fx.GraphModule,
        alloc_graph_input: bool,
        alloc_graph_output: bool,
        alloc_mutable_buffers: bool,
    ) -> None:
        Verifier(
            graph_module, alloc_graph_input, alloc_graph_output, alloc_mutable_buffers
        ).verify_graph_input_output()

    def verify_overlap_placeholders(
        self, has_unused_graph_input: bool, graph_module: GraphModule
    ) -> None:
        """
        If every placholder node is used somewhere, then each pair should have
        overlapped lifetime.
        """
        if has_unused_graph_input:
            return

        ph_list = []
        for nd in graph_module.graph.nodes:
            if nd.op == "placeholder":
                ph_list.append(nd)

        # since all placeholders are used somewhere. Their lifetime should
        # overlap.
        for i in range(len(ph_list)):
            for j in range(i + 1, len(ph_list)):
                ph_lhs = ph_list[i]
                ph_rhs = ph_list[j]
                self.assertTrue(
                    Verifier.lifetime_overlap(ph_lhs.meta["spec"], ph_rhs.meta["spec"])
                )

    test_basic: Callable[..., None] = maketest(ToyModelForMemPlanning)
    # TODO(zhxchen17) re-enable this.
    # test_while: Callable[..., None] = maketest(
    #     ModuleWhile,
    #     criteria=[
    #         ("naive", False),
    #         ("greedy", False),
    #     ],
    # )
    test_different_tensor_sizes: Callable[..., None] = maketest(
        ModelWithDifferentTensorSizes
    )

    test_return_two: Callable[..., None] = maketest(
        ModuleReturnTwo,
        criteria=[
            (naive, False),
            (greedy, True),
        ],
    )

    test_linear_with_view: Callable[..., None] = maketest(
        LinearsWithDifferentSizeAndViewOps,
        criteria=[
            (greedy, True),
        ],
    )

    # greedy algorithm will reuse memory if we let the algorithm allocate
    # memory for both graph input and output.
    test_list_arg: Callable[..., None] = maketest(
        ModuleListArg,
        criteria=[
            (naive, False),
            (greedy, True),
        ],
        extra_check=ModuleListArg.extra_check,
    )

    def test_graph_input_output(self) -> None:
        for (
            alloc_graph_input,
            alloc_graph_output,
            alloc_mutable_buffers,
        ) in itertools.product([True, False], [True, False], [True, False]):
            test = maketest(
                ModelWithDifferentTensorSizes,
                alloc_graph_input=alloc_graph_input,
                alloc_graph_output=alloc_graph_output,
                alloc_mutable_buffer=alloc_mutable_buffers,
            )
            test(self)


class TestVerifier(unittest.TestCase):
    def test_overlap(self) -> None:
        # first enclose second
        self.assertTrue(Verifier.has_overlap([1, 10], [2, 3]))
        # second enclose first
        self.assertTrue(Verifier.has_overlap([2, 3], [1, 10]))
        # first on the left side
        self.assertTrue(Verifier.has_overlap([1, 4], [2, 5]))
        # first on the right side
        self.assertTrue(Verifier.has_overlap([2, 5], [1, 4]))

        # non overlap. first on the left side
        self.assertFalse(Verifier.has_overlap([1, 2], [5, 6]))
        # non overlap. first on the right side
        self.assertFalse(Verifier.has_overlap([5, 6], [1, 2]))


class TestMisc(unittest.TestCase):
    def test_filter_nodes(self) -> None:
        g = Graph()
        nd_pool = [
            Node(g, f"n{idx}", "placeholder", f"n{idx}", (), {}) for idx in range(10)
        ]
        actual_list = list(
            filter_nodes(
                [
                    nd_pool[0],
                    (nd_pool[1], nd_pool[2]),
                    None,
                    [nd_pool[3]],
                    {"first": nd_pool[4]},
                ]
            )
        )
        expected_list = nd_pool[:5]
        self.assertEqual(len(actual_list), len(expected_list))
        for act, exp in zip(actual_list, expected_list):
            self.assertEqual(id(act), id(exp))

    def quantize(self, eager_model: nn.Module) -> nn.Module:
        quantized_model = eager_model
        linear_qconfig_mapping = QConfigMapping().set_object_type(
            F.linear,
            QConfig(
                activation=default_dynamic_quant_observer,
                weight=default_per_channel_weight_observer,
            ),
        )
        embedding_qconfig_mapping = QConfigMapping().set_object_type(
            F.embedding,
            float_qparams_weight_only_qconfig,
        )
        # quantize module
        swap_modules(
            quantized_model,
            lambda mod: isinstance(mod, torch.nn.Linear),
            lambda mod: _convert_to_reference_decomposed_fx(
                prepare_fx(
                    mod,
                    linear_qconfig_mapping,
                    (torch.rand(1, mod.in_features),),
                    backend_config=get_executorch_backend_config(),
                ),
                backend_config=get_executorch_backend_config(),
            ),
        )
        swap_modules(
            quantized_model,
            lambda mod: isinstance(mod, torch.nn.Embedding),
            lambda mod: _convert_to_reference_decomposed_fx(
                prepare_fx(
                    mod,
                    embedding_qconfig_mapping,
                    (torch.ones(1, 1),),
                    backend_config=get_executorch_backend_config(),
                ),
                backend_config=get_executorch_backend_config(),
            ),
        )
        return quantized_model

    @parameterized.expand(
        [
            (
                naive,
                [(1, 0), (3, 0), (1, 4), (3, 4), (1, 8)],
                [0, 12, 0, 8],
            ),
            (
                greedy,
                [(1, 0), (3, 0), (1, 4), (3, 4), (1, 0)],
                [0, 8, 0, 8],
            ),
        ]
    )
    def test_multiple_pools(
        self,
        algo: Callable[..., MemoryAlgoResult],
        expected_allocs: List[Tuple[int, int]],
        expected_bufsizes: List[int],
    ) -> None:
        edge_program = to_edge(
            export(MultiplePoolsToyModel(), (torch.ones(1),), strict=True)
        )

        mem_algo = MemoryPlanningAlgorithmSuite(algo_list=[algo])
        edge_program.to_executorch(
            exir.ExecutorchBackendConfig(
                memory_planning_pass=CustomPoolMemoryPlanningPass(
                    memory_planning_algo=mem_algo,
                    alignment=1,
                ),
            )
        )
        graph_module = edge_program.exported_program().graph_module

        verifier = Verifier(
            graph_module,
            alloc_graph_input=True,
            alloc_graph_output=True,
            alloc_mutable_buffers=True,
        )
        verifier.verify_storage_reuse()
        verifier.verify_graph_input_output()

        idx = 0
        reference_output = {}
        actual_output = {}
        for node in graph_module.graph.nodes:
            if node.op == "placeholder" or (
                node.op == "call_function"
                and node.target in (torch.ops.aten.add.out, torch.ops.aten.mul.out)
            ):
                mem_id, mem_offset = expected_allocs[idx]
                actual_mem_id, actual_mem_offset = (
                    node.meta["spec"].mem_id,
                    node.meta["spec"].mem_offset,
                )
                if (mem_id, mem_offset) not in reference_output:
                    reference_output[(mem_id, mem_offset)] = 1
                    actual_output[(actual_mem_id, actual_mem_offset)] = 1
                else:
                    reference_output[(mem_id, mem_offset)] += 1
                    actual_output[(actual_mem_id, actual_mem_offset)] += 1
                idx += 1
        self.assertEqual(reference_output, actual_output)
        self.assertEqual(graph_module.meta["non_const_buffer_sizes"], expected_bufsizes)

    @parameterized.expand(itertools.product([greedy, naive], [False, True]))
    def test_mutable_buffer_allocation_with_unallocated_io(
        self, algo: Callable[..., MemoryAlgoResult], alloc_mutable_buffers: bool
    ) -> None:
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("cache", torch.ones(4))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                self.cache.add_(x)
                return self.cache + 1

        program = to_edge(export(Model(), (torch.ones(4),), strict=True)).to_executorch(
            ExecutorchBackendConfig(
                emit_mutable_buffer_names=not alloc_mutable_buffers,
                memory_planning_pass=MemoryPlanningPass(
                    memory_planning_algo=MemoryPlanningAlgorithmSuite(algo_list=[algo]),
                    alloc_graph_input=False,
                    alloc_graph_output=False,
                    alloc_mutable_buffers=alloc_mutable_buffers,
                ),
            )
        )
        nodes = list(program.exported_program().graph.nodes)
        cache = next(node for node in nodes if node.target == "b_cache")
        copy = next(
            node for node in nodes if node.target == torch.ops.aten.copy_.default
        )
        self.assertIs(copy.meta["spec"], cache.meta["spec"])
        self.assertEqual(cache.meta["spec"].mem_id is not None, alloc_mutable_buffers)
        self.assertEqual(
            cache.meta["spec"].mem_offset is not None, alloc_mutable_buffers
        )
        plan = program.executorch_program.execution_plan[0]
        for value_id in (*plan.inputs, *plan.outputs):
            self.assertIsNone(plan.values[value_id].val.allocation_info)

    def test_mutation_not_double_allocated(self) -> None:
        class Simple(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("constant", torch.ones(5, 5))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                self.constant.add_(1)
                return x - self.constant

        model = Simple()
        inputs = (torch.ones(5, 5),)

        et = to_edge(export(model, inputs, strict=True)).to_executorch()

        # The mutable buffer (5x5 float32 = 100 bytes) should not be
        # double allocated. After the upstream emit dedup
        # (`_emit_spec` reusing value_id when two FX nodes share a
        # TensorSpec via `alias_inplace_result_specs`),
        # the `copy_` writeback's "out" arg uses the SAME value_id as
        # its "self" arg (the buffer), rather than creating a separate
        # Value at the same (mem_id, offset).
        execution_plan = et.executorch_program.execution_plan[0]
        values = execution_plan.values

        # Find the `copy_` writeback instruction.
        copy_instructions = []
        for chain in execution_plan.chains:
            for ins in chain.instructions:
                inner = ins.instr_args
                if hasattr(inner, "op_index"):
                    op = execution_plan.operators[inner.op_index]
                    if op.name == "aten::copy_":
                        copy_instructions.append(inner)
        self.assertEqual(
            len(copy_instructions),
            1,
            "Expected exactly one copy_ writeback for the buffer mutation",
        )

        # For an in-place copy_(self, src, ..., out), self (arg 0) and
        # out (the emitted synthetic last arg) must share a value_id
        # per the `(a!)` schema annotation. Emit's spec2id_dict
        # dedup enforces this.
        copy_args = list(copy_instructions[0].args)
        self.assertEqual(
            copy_args[0],
            copy_args[-1],
            f"copy_'s out arg should reference the same value_id as its "
            f"self arg (buffer) via emit dedup. args={copy_args}",
        )

        # Additionally verify no distinct second Value at the buffer's
        # (mem_id, offset): after dedup, the buffer occupies its slot alone.
        buffer_value_id = copy_args[0]
        buffer_val = values[buffer_value_id].val
        self.assertTrue(
            hasattr(buffer_val, "allocation_info") and buffer_val.allocation_info,
            "Buffer value should have allocation_info",
        )
        buffer_alloc = buffer_val.allocation_info
        duplicates_at_buffer_slot = [
            i
            for i, val in enumerate(values)
            if i != buffer_value_id
            and hasattr(val.val, "allocation_info")
            and val.val.allocation_info
            and val.val.allocation_info.memory_id == buffer_alloc.memory_id
            and val.val.allocation_info.memory_offset == buffer_alloc.memory_offset
        ]
        self.assertEqual(
            duplicates_at_buffer_slot,
            [],
            f"Expected no other Values at the buffer's allocation "
            f"(mem_id={buffer_alloc.memory_id}, "
            f"offset={buffer_alloc.memory_offset}); emit dedup should "
            f"collapse placeholder + writeback into one value_id. "
            f"Found duplicates at indices: {duplicates_at_buffer_slot}",
        )

    def test_mutable_buffers_infinite_lifespan(self) -> None:
        class Simple(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("state", torch.zeros(1))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                self.state.index_put_(
                    [
                        torch.tensor([0]),
                    ],
                    x,
                )
                y = x + self.state
                z = x * y
                return z

        model = Simple()
        inputs = (torch.ones(1),)

        et = to_edge(export(model, inputs, strict=True)).to_executorch(
            ExecutorchBackendConfig(
                emit_mutable_buffer_names=True, run_reinplace_pass=True
            )
        )

        serialized_state = et.executorch_program.execution_plan[0].values[0].val
        self.assertEqual(
            serialized_state.extra_tensor_info.fully_qualified_name, "state"
        )
        memory_base = serialized_state.allocation_info.memory_offset_low
        memory_size = memory_base + 4  # 4 bytes for a single float
        for value in et.executorch_program.execution_plan[0].values[1:]:
            val = value.val
            if hasattr(val, "allocation_info") and val.allocation_info is not None:
                not_overlapping = (
                    val.allocation_info.memory_offset_low < memory_base
                    or val.allocation_info.memory_offset_low >= memory_size
                )
                self.assertTrue(not_overlapping)

    def test_custom_inplace_op_memory_aliasing(self) -> None:
        """Memory planning correctly handles in-place ops registered via
        the ``ops_to_inplace`` extension API (i.e. outside
        ``DEFAULT_INPLACEABLE_OPS``).

        Uses the HF-static-cache pattern: ``index_copy_`` updates two
        mutable buffers (``keys``, ``values``). We:
          1. Preserve ``index_copy`` through edge lowering.
          2. Manually call ``reinplace_pass`` with a custom set that
             includes ``index_copy`` (the in-place form is
             auto-derived).
          3. Lower with ``run_reinplace_pass=False`` (the pass already
             ran).

        Then assert that no other planned tensor's allocation overlaps
        either buffer's storage region. This pins the schema-driven
        ``alias_inplace_result_specs`` path for non-default ops: the
        ``index_copy_`` result spec must be aliased to the buffer's
        spec, otherwise the planner would carve out a separate
        allocation that could land inside the buffer's slot.
        """
        max_batch_size, num_heads, max_cache_len, head_dim = 1, 2, 4, 8

        class HFStyleStaticCache(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "keys",
                    torch.zeros((max_batch_size, num_heads, max_cache_len, head_dim)),
                )
                self.register_buffer(
                    "values",
                    torch.zeros((max_batch_size, num_heads, max_cache_len, head_dim)),
                )

            def forward(
                self,
                key_states: torch.Tensor,
                value_states: torch.Tensor,
                cache_position: torch.Tensor,
            ) -> Tuple[torch.Tensor, torch.Tensor]:
                self.keys.index_copy_(2, cache_position, key_states)
                self.values.index_copy_(2, cache_position, value_states)
                return self.keys, self.values

        model = HFStyleStaticCache()
        key_states = torch.full((max_batch_size, num_heads, 1, head_dim), 1.0)
        value_states = torch.full((max_batch_size, num_heads, 1, head_dim), 2.0)
        cache_position = torch.tensor([1])

        exported_program = export(
            model, (key_states, value_states, cache_position), strict=True
        )

        edge = to_edge(
            exported_program,
            compile_config=EdgeCompileConfig(
                _check_ir_validity=False,
                preserve_ops=[torch.ops.aten.index_copy.default],
            ),
        )

        # Manually run reinplace_pass with a custom set that
        # includes the (non-default) index_copy edge op. The in-place
        # form is auto-derived by name + schema match.
        custom_set = DEFAULT_INPLACEABLE_OPS | {
            exir_ops.edge.aten.index_copy.default,
        }
        edge_program = reinplace_pass(
            edge.exported_program(), ops_to_inplace=custom_set
        )
        # Sanity: both updates are now in-place.
        inplace_nodes = [
            n
            for n in edge_program.graph.nodes
            if n.op == "call_function" and "index_copy_" in str(n.target)
        ]
        self.assertEqual(
            len(inplace_nodes),
            2,
            "Both buffer updates should be reinplaced before lowering",
        )

        # Lower with run_reinplace_pass=False — the pass already ran
        # with our custom set above. Memory planning should now
        # correctly alias the index_copy_ result spec onto the buffer
        # placeholder spec via alias_inplace_result_specs.
        et = edge.to_executorch(
            ExecutorchBackendConfig(
                emit_mutable_buffer_names=True,
                run_reinplace_pass=False,
            )
        )

        execution_plan = et.executorch_program.execution_plan[0]
        values = execution_plan.values

        # Collect the keys / values buffer Values by FQN.
        buffer_value_ids: dict[str, int] = {}
        for i, value in enumerate(values):
            val = value.val
            extra = getattr(val, "extra_tensor_info", None)
            fqn = getattr(extra, "fully_qualified_name", None) if extra else None
            if fqn in ("keys", "values"):
                buffer_value_ids[fqn] = i

        self.assertEqual(
            set(buffer_value_ids.keys()),
            {"keys", "values"},
            "Both keys and values buffers should appear in the program "
            "with their FQN",
        )

        # For each buffer, verify no other planned Value's allocation
        # overlaps the buffer's memory region.
        for fqn, vid in buffer_value_ids.items():
            buf_alloc = values[vid].val.allocation_info
            self.assertIsNotNone(buf_alloc, f"Buffer {fqn} should have allocation_info")
            buf_base = buf_alloc.memory_offset_low
            # 4 bytes per float32 element.
            num_elements = max_batch_size * num_heads * max_cache_len * head_dim
            buf_end = buf_base + num_elements * 4

            for j, other in enumerate(values):
                if j == vid:
                    continue
                other_alloc = getattr(other.val, "allocation_info", None)
                if other_alloc is None:
                    continue
                if other_alloc.memory_id != buf_alloc.memory_id:
                    continue
                offset = other_alloc.memory_offset_low
                overlaps = buf_base <= offset < buf_end
                self.assertFalse(
                    overlaps,
                    f"Value {j} (alloc offset={offset}) overlaps the "
                    f"{fqn} buffer's region [{buf_base}, {buf_end}) — "
                    "the in-place index_copy_ result spec was not "
                    "correctly aliased to the buffer spec",
                )

    def test_constants_not_memory_planned(self) -> None:
        class Simple(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(5, 5)
                self.register_buffer("constant", torch.ones(5, 5))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.nn.functional.sigmoid(self.linear(x) + self.constant + 1)

        def count_planned_inputs(
            nodes: List[Node],
            graph_signature: Any,  # pyre-ignore
        ) -> Tuple[int, int]:
            num_mem_planned_placeholders = 0
            num_placeholders = 0
            for node in nodes:
                if node.op == "placeholder":
                    num_placeholders += 1
                    specs = get_node_tensor_specs(node)
                    self.assertGreaterEqual(len(specs), 1)
                    for spec in specs:
                        if spec.mem_id is not None:
                            num_mem_planned_placeholders += 1
            return num_placeholders, num_mem_planned_placeholders

        model = Simple()
        inputs = (torch.randn(5, 5),)

        ep_no_input_planning = to_edge(
            export(model, inputs, strict=True)
        ).to_executorch(
            config=ExecutorchBackendConfig(
                memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False),
                sym_shape_eval_pass=ConstraintBasedSymShapeEvalPass(),
            )
        )

        num_placeholders, num_planned_placeholders = count_planned_inputs(
            ep_no_input_planning.exported_program().graph_module.graph.nodes,
            ep_no_input_planning.exported_program().graph_signature,
        )
        self.assertEqual(
            num_planned_placeholders,
            0,
        )  # one unplanned user input and 4 constants that shouldnt be planned
        self.assertEqual(
            num_placeholders,
            5,  # x, self.constant, linear weight, linear bias, '1' scalar promoted to tensor
        )

        ep_input_planning = to_edge(export(model, inputs, strict=True)).to_executorch(
            config=ExecutorchBackendConfig(
                memory_planning_pass=MemoryPlanningPass(alloc_graph_input=True),
                sym_shape_eval_pass=ConstraintBasedSymShapeEvalPass(),
            )
        )

        num_placeholders, num_planned_placeholders = count_planned_inputs(
            ep_input_planning.exported_program().graph_module.graph.nodes,
            ep_input_planning.exported_program().graph_signature,
        )
        self.assertEqual(
            num_planned_placeholders,
            1,
        )  # one planned user input and 4 constants that shouldnt be planned
        self.assertEqual(
            num_placeholders,
            5,
        )

    def test_placeholder_lifetime(self) -> None:
        class TestModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(5, 5)

            def forward(self, a, b, x):
                a = a + b
                b = a + b
                y = self.linear(x)
                return a, b, y

        model = TestModel()
        example_inputs = (torch.rand(1, 6, 2), torch.rand(1, 6, 2), torch.randn(5, 5))
        exported_model = torch.export.export(model, example_inputs, strict=True)
        edge = to_edge(exported_model)

        class TestPass(ExportPass):
            def call(self, graph_module: torch.fx.GraphModule) -> PassResult:
                permute_dims = [1, 0, 2]
                for node in graph_module.graph.nodes:
                    if node.op == "placeholder" and str(node) == "a":
                        inverse_dims = [
                            permute_dims.index(x) for x in range(len(permute_dims))
                        ]

                        with graph_module.graph.inserting_after(node):
                            permute = graph_module.graph.call_function(
                                exir_ops.edge.aten.permute_copy.default,
                                args=(node, inverse_dims),
                            )
                            permute.meta = node.meta.copy()
                            node.meta["val"] = node.meta["val"].permute(permute_dims)
                            node.replace_all_uses_with(
                                permute, lambda x, permute=permute: x is not permute
                            )
                            break
                return PassResult(graph_module, True)

        edge = edge.transform([TestPass()])
        et = edge.to_executorch()
        et_program = et.executorch_program
        inputs = et_program.execution_plan[0].inputs
        self.assertNotEqual(
            et_program.execution_plan[0]
            .values[inputs[0]]
            .val.allocation_info.memory_offset_low,
            et_program.execution_plan[0]
            .values[inputs[1]]
            .val.allocation_info.memory_offset_low,
        )

        constants = 0
        for node in et.exported_program().graph_module.graph.nodes:
            if node.op == "placeholder" and node.meta.get("spec"):
                meta_spec = node.meta["spec"]
                if meta_spec.const is True:
                    constants += 1
                    self.assertIsNone(node.meta["spec"].mem_offset)
                    self.assertIsNone(node.meta["spec"].mem_id)
        self.assertEqual(constants, 2)

    def test_none_output(self) -> None:
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Conv2d(6, 6, 5)
                self.linear = nn.Linear(6, 2)

            def forward(self, x):
                return self.linear(self.conv1(x).flatten(1))

        class TrainingNet(nn.Module):
            def __init__(self, net):
                super().__init__()
                self.net = net
                self.loss = nn.CrossEntropyLoss()

            def forward(self, input, label):
                pred = self.net(input)
                return self.loss(pred, label)

        net = TrainingNet(Net())
        inputs = (torch.randn(1, 6, 5, 5), torch.ones(1, dtype=torch.int64))

        ep = export(net, inputs, strict=True)
        ep = _export_forward_backward(ep)
        ep = to_edge(ep)
        ep = ep.to_executorch()

        ep.dump_executorch_program(True)

        # 149 just so happens to be the index of the user_grad output arg of
        # convolution_backward.out. This is fairly fragile.
        # Check that the None output is not memory planned.
        # TODO(masnesral): restore after https://github.com/pytorch/pytorch/pull/144765
        # self.assertEqual(len(ep.executorch_program.execution_plan[0].values), 151)
        # self.assertEqual(
        #     ep.executorch_program.execution_plan[0]
        #     .values[149]
        #     .val.data_buffer_idx,  # pyright: ignore
        #     0,
        # )
        # self.assertEqual(
        #     ep.executorch_program.execution_plan[0]
        #     .values[149]
        #     .val.allocation_info,  # pyright: ignore
        #     None,
        # )


def _get_specs(gm: torch.fx.GraphModule) -> set[TensorSpec]:
    return set(
        filter(
            None,
            pytree.tree_flatten(
                pytree.tree_map_only(
                    torch.fx.Node,
                    lambda n: n.meta.get("spec", None),
                    list(gm.graph.nodes),
                )
            )[0],
        )
    )


class MapModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # Use actual torch.map function for memory planning testing
        def add_fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return a + b

        # Use torch.map to apply function over first dimension
        # pyre-ignore[6]: For 3rd argument expected `TypeVarTuple` but got `Tensor`.
        map_output = torch_map(add_fn, x, y)

        return map_output + y

    def get_random_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(5, 3), torch.randn(3))


class MultiMapModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.map_model = MapModel()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # Use actual torch.map function for memory planning testing
        def add_fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return a + b

        # pyre-ignore[6]: For 3rd argument expected `TypeVarTuple` but got `Tensor`.
        x = torch_map(add_fn, x, y)
        # pyre-ignore[6]: For 3rd argument expected `TypeVarTuple` but got `Tensor`.
        x = torch_map(add_fn, x, y)
        # pyre-ignore[6]: For 3rd argument expected `TypeVarTuple` but got `Tensor`.
        x = torch_map(add_fn, x, y)
        return x

    def get_random_inputs(self) -> tuple[torch.Tensor, ...]:
        return self.map_model.get_random_inputs()


class SharedBuffers(torch.nn.Module):
    """forward, overwrite and update_* change state, bump changes offset, and
    the others only read."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("state", torch.zeros(2))
        self.register_buffer("offset", torch.ones(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.state.add_(x)
        return x * 2

    def read(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.state

    def read_scaled(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.state * 2

    def bump(self, x: torch.Tensor) -> torch.Tensor:
        self.offset.add_(x)
        return x * 2

    def read_offset(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.offset

    def overwrite(self, x: torch.Tensor) -> torch.Tensor:
        self.state.copy_(x)
        return x * 2

    def read_view(self, x: torch.Tensor) -> torch.Tensor:
        return torch.add(x.view(1, 2), self.state.view(1, 2))

    def read_twice(self, x: torch.Tensor) -> torch.Tensor:
        return torch.add(x.view(1, 2), self.state.view(1, 2)) * self.state

    def read_and_double(self, x: torch.Tensor) -> torch.Tensor:
        return torch.add(self.state, x) * 2

    def get_state(self, x: torch.Tensor) -> torch.Tensor:
        return self.state

    def get_view(self, x: torch.Tensor) -> torch.Tensor:
        return self.state.view(2, 1)

    def read_view_of_view(self, x: torch.Tensor) -> torch.Tensor:
        return self.state.view(1, 2).view(2) * 2

    def update_and_read(self, x: torch.Tensor) -> torch.Tensor:
        self.state.add_(x)
        return self.state * 2

    def update_and_read_view(self, x: torch.Tensor) -> torch.Tensor:
        self.state.add_(x)
        return self.state.view(1, 2) * 2

    def update_and_cat(self, x: torch.Tensor) -> torch.Tensor:
        self.state.add_(x)
        return torch.cat([self.state])

    def update_and_add(self, x: torch.Tensor) -> torch.Tensor:
        self.state.add_(x)
        return x + x

    def update_in_cond(self, x: torch.Tensor) -> torch.Tensor:
        self.state.add_(x)
        return torch.cond(x.sum() > 0, lambda v: v * v, lambda v: v + v, (x,))

    def update_and_read_offset(self, x: torch.Tensor) -> torch.Tensor:
        self.state.add_(x)
        return torch.add(x, self.offset) * 2


def export_methods(model: torch.nn.Module, *names: str) -> Dict[str, ExportedProgram]:
    methods = {}
    for name in names:
        with patch_forward(model, getattr(model, name)):
            methods[name] = export(model, (torch.ones(2),))
    return methods


def skip_copy(graph: Graph, copy: Node, source: Node) -> None:
    staging = copy.kwargs["out"]
    copy.replace_all_uses_with(source)
    graph.erase_node(copy)
    graph.erase_node(staging)


def unstage(graph_module: GraphModule) -> None:
    """Hands a delegate the state, or a view of it, as Torch-TensorRT does,
    instead of a staging copy."""
    for node in list(
        graph_module.graph.find_nodes(
            op="call_function", target=torch.ops.et_copy._h2d_copy.out
        )
    ):
        source = node.args[0]
        while source.target == memory.view:
            source = source.args[0]
        if source.target == "b_state":
            skip_copy(graph_module.graph, node, node.args[0])


class EditedStateOnDevicePlanningPass(BuffersOnDevicePlanningPass):
    """Plans state in cuda:0 memory after edits change the graph. Methods that
    only read it can get no copies, or keep it on the host."""

    def __init__(
        self,
        *edits: Callable[[GraphModule], None],
        readers: str = "copies",
        **kwargs: Any,
    ) -> None:
        super().__init__({"state"}, share_mutable_buffers=True, **kwargs)
        self.edits = edits
        self.readers = readers
        self.copies: bool = self.insert_copies

    def run(
        self,
        graph_module: torch.fx.GraphModule,
        graph_signature: Optional[ExportGraphSignature] = None,
    ) -> PassResult:
        assert graph_signature is not None
        writes = bool(graph_signature.buffers_to_mutate)
        self.insert_copies = self.copies and (writes or self.readers == "copies")
        self.buffer_fqns = {"state"} if writes or self.readers != "host" else set()
        for edit in self.edits:
            edit(graph_module)
        return super().run(graph_module, graph_signature)


class InPlaceDelegatePlanningPass(MemoryPlanningPass):
    """Has the delegate read the state itself and return it updated in place,
    without copies, as Torch-TensorRT does. Its result holds the state in a
    list, alone, or, in a method that only reads it, as a view."""

    def __init__(
        self, result: str = "list", edit: Optional[Callable[[Graph], None]] = None
    ) -> None:
        super().__init__(share_mutable_buffers=True)
        self.result = result
        self.edit = edit

    def run(
        self,
        graph_module: torch.fx.GraphModule,
        graph_signature: Optional[ExportGraphSignature] = None,
    ) -> PassResult:
        assert graph_signature is not None
        graph = graph_module.graph
        if self.edit is not None:
            self.edit(graph)
        (state,) = graph.find_nodes(op="placeholder", target="b_state")
        spec = state.meta["spec"]
        spec.device = DeviceType.CUDA
        # The delegate's other results stay results of their own.
        (result,) = [
            (
                node.args[1].args[0]
                if node.args[1].target == torch.ops.et_copy._d2h_copy.out
                else node.args[1]
            )
            for node in graph.find_nodes(
                op="call_function", target=torch.ops.aten.copy_.default
            )
            if node.args[0] is state
        ] or graph.find_nodes(op="call_function", target=operator.getitem)
        call = result.args[0]
        if self.result == "single":
            call.meta["spec"] = spec
            call.meta["val"] = result.meta["val"]
            result.replace_all_uses_with(call)
            graph.erase_node(result)
            result = call
        else:
            alias = (
                _ViewSpec(spec, list(spec.shape))
                if self.result == "view" and not graph_signature.buffers_to_mutate
                else spec
            )
            specs = list(call.meta["spec"])
            specs[result.args[1]] = alias
            call.meta["spec"] = specs
            result.meta["spec"] = alias
        for node in list(graph.nodes):
            if node.target in (
                torch.ops.et_copy._h2d_copy.out,
                torch.ops.et_copy._d2h_copy.out,
            ) and node.args[0] in (state, result):
                skip_copy(graph, node, node.args[0])
            # Hands a changed input the state itself.
            elif node.target == torch.ops.aten.copy.out:
                skip_copy(graph, node, node.args[1])
            elif node.target == torch.ops.aten.copy_.default:
                node.replace_all_uses_with(node.args[1])
                graph.erase_node(node)
        return super().run(graph_module, graph_signature)


def memory_ids(plan: ExecutionPlan) -> Set[int]:
    return {
        value.val.allocation_info.memory_id
        for value in plan.values
        if isinstance(value.val, schema.Tensor)
        and value.val.allocation_info is not None
    }


def cuda(*buffers: int, device_index: int = 0) -> List[NonConstBufferDevice]:
    return [
        NonConstBufferDevice(
            buffer_idx=buffer, device_type=DeviceType.CUDA, device_index=device_index
        )
        for buffer in buffers
    ]


class TestMap(unittest.TestCase):

    def test_map(self) -> None:
        """Test memory planning for torch.map operations."""

        eager_module = MapModel().eval()
        inputs = eager_module.get_random_inputs()

        # Export and convert to edge
        graph_module = (
            to_edge(export(eager_module, inputs, strict=True))
            .exported_program()
            .graph_module
        )

        # Apply memory planning.
        mem_algo = MemoryPlanningAlgorithmSuite(algo_list=[naive])
        graph_module = PassManager(
            passes=[
                SpecPropPass(),
                ToOutVarPass(),
            ],
        )(graph_module).graph_module
        mem_planning_pass = MemoryPlanningPass(
            mem_algo,
            alloc_graph_input=True,
            alloc_graph_output=True,
            alloc_mutable_buffers=True,
        )
        graph_module = mem_planning_pass.run(graph_module).graph_module

        # Verify memory planning results
        verifier = Verifier(
            graph_module,
            alloc_graph_input=True,
            alloc_graph_output=True,
            alloc_mutable_buffers=True,
        )
        verifier.verify_graph_input_output()
        verifier.verify_storage_reuse(allow_lifetime_and_storage_overlap=False)

        map_nodes = graph_module.graph.find_nodes(
            op="call_function", target=torch.ops.higher_order.map_impl
        )
        assert len(map_nodes) == 1
        map_fn_node = map_nodes[0].args[0]
        self.assertEqual(map_fn_node.op, "get_attr")
        map_fn = getattr(graph_module, map_fn_node.target)

        map_lifetime = map_nodes[0].meta.get("spec", None)[0].lifetime[0]

        # Check that there is no storage overlap between nodes of the outer program and submodule of map.
        for outer_spec in _get_specs(graph_module):
            for inner_spec in _get_specs(map_fn):
                self.assertFalse(
                    verifier.has_overlap(
                        outer_spec.lifetime, [map_lifetime, map_lifetime]
                    )
                    and (verifier.storage_overlap(outer_spec, inner_spec)),
                    f"Outer spec {outer_spec.shape=} {outer_spec.dtype=} {outer_spec.lifetime=} and inner spec {inner_spec} have storage overlap",
                )

    def test_multi_map(self) -> None:
        """Test memory planning for torch.map operations."""

        eager_module = MultiMapModel().eval()
        inputs = eager_module.get_random_inputs()

        # Export and convert to edge
        graph_module = (
            to_edge(export(eager_module, inputs, strict=True))
            .exported_program()
            .graph_module
        )

        # Apply memory planning.
        mem_algo = MemoryPlanningAlgorithmSuite(algo_list=[naive])
        graph_module = PassManager(
            passes=[
                SpecPropPass(),
                ToOutVarPass(),
            ],
        )(graph_module).graph_module
        mem_planning_pass = MemoryPlanningPass(
            mem_algo,
            alloc_graph_input=True,
            alloc_graph_output=True,
            alloc_mutable_buffers=True,
        )
        graph_module = mem_planning_pass.run(graph_module).graph_module

        # Verify memory planning results
        verifier = Verifier(
            graph_module,
            alloc_graph_input=True,
            alloc_graph_output=True,
            alloc_mutable_buffers=True,
        )
        verifier.verify_graph_input_output()
        verifier.verify_storage_reuse(allow_lifetime_and_storage_overlap=False)

        # Check that bufsizes are [0, 320]:
        # 1. 48 (3 * 16 bytes) for map body,
        # 2. 64 * 4 (4 * 16 bytes) input0/map outputs, and
        # 3. 16 bytes for input1.
        self.assertEqual(graph_module.meta["non_const_buffer_sizes"], [0, 320])
        for map_node in graph_module.graph.find_nodes(
            op="call_function", target=torch.ops.higher_order.map_impl
        ):
            map_fn_node = map_node.args[0]
            self.assertEqual(map_fn_node.op, "get_attr")
            map_fn = getattr(graph_module, map_fn_node.target)
            self.assertEqual(map_fn.meta["non_const_buffer_sizes"], [0, 48])

        # Check there is no lifetime and storage overlap between nodes of the outer program and submodule of map.
        for map_node in graph_module.graph.find_nodes(
            op="call_function", target=torch.ops.higher_order.map_impl
        ):
            map_fn_node = map_node.args[0]
            self.assertEqual(map_fn_node.op, "get_attr")
            map_fn = getattr(graph_module, map_fn_node.target)
            map_lifetime = map_node.meta.get("spec", None)[0].lifetime[0]
            outer_specs_with_overlap = set(
                filter(
                    lambda spec: verifier.has_overlap(
                        spec.lifetime, [map_lifetime, map_lifetime]
                    ),
                    _get_specs(graph_module),
                )
            )

            # Check that there is no storage overlap between nodes of the outer program and submodule of map.
            for inner_spec in _get_specs(map_fn):
                for outer_spec in outer_specs_with_overlap:
                    self.assertFalse(
                        verifier.storage_overlap(outer_spec, inner_spec),
                        f"Outer spec {outer_spec.shape=} {outer_spec.dtype=} {outer_spec.lifetime=} and inner spec {inner_spec} have storage overlap",
                    )

    def test_multi_state_plan(self) -> None:
        eager_module = MultiEntryPointStatefulModel().eval()
        forward = export(eager_module, eager_module.get_example_inputs())
        with patch_forward(eager_module, eager_module.get_state):
            get_state = export(eager_module, ())
        with patch_forward(eager_module, eager_module.set_state):
            set_state = export(eager_module, (torch.zeros(1),))
        edge = to_edge(
            {"forward": forward, "set_state": set_state, "get_state": get_state}
        )
        et = edge.to_executorch(
            ExecutorchBackendConfig(
                memory_planning_pass=MemoryPlanningPass(share_mutable_buffers=True),
                emit_mutable_buffer_names=True,
            )
        )
        et_prog = et.executorch_program
        count = 0
        for plan in et_prog.execution_plan:
            for value in plan.values:
                if (
                    hasattr(value.val, "allocation_info")
                    and value.val.allocation_info is not None
                    and value.val.allocation_info.memory_id == 2
                ):
                    count += 1
                    self.assertEqual(value.val.allocation_info.memory_offset_low, 0)
                    self.assertTrue(value.val.extra_tensor_info is not None)
                    self.assertEqual(
                        value.val.extra_tensor_info.fully_qualified_name, "state"
                    )
        self.assertEqual(count, 3)

    def _plan_shared(
        self,
        planning_pass: Union[MemoryPlanningPass, Dict[str, MemoryPlanningPass]],
        *methods: str,
        partitioner: Union[None, Partitioner, Dict[str, Partitioner]] = None,
        **config: Any,
    ) -> Program:
        edge = to_edge(export_methods(SharedBuffers(), *methods))
        if partitioner is not None:
            edge = edge.to_backend(partitioner)
        return edge.to_executorch(
            ExecutorchBackendConfig(memory_planning_pass=planning_pass, **config)
        ).executorch_program

    def test_sharing_pass_plans_after_a_failed_export(self) -> None:
        class FailOnSecondMethod(MemoryPlanningPass):
            def __init__(self) -> None:
                super().__init__(share_mutable_buffers=True)
                self.methods = 0

            def run(
                self,
                graph_module: GraphModule,
                graph_signature: Optional[ExportGraphSignature] = None,
            ) -> PassResult:
                self.methods += 1
                if self.methods == 2:
                    raise RuntimeError("second method refused")
                return super().run(graph_module, graph_signature)

        planning_pass = FailOnSecondMethod()
        # The next program never uses offset, so a leftover would add to its arena.
        with self.assertRaisesRegex(RuntimeError, "second method refused"):
            self._plan_shared(planning_pass, "bump", "read_offset")
        self.assertEqual(
            self._plan_shared(planning_pass, "forward", "read"),
            self._plan_shared(
                MemoryPlanningPass(share_mutable_buffers=True), "forward", "read"
            ),
        )

    def test_sharing_pass_plans_each_program_once(self) -> None:
        class CountingPass(MemoryPlanningPass):
            def __init__(self) -> None:
                super().__init__(share_mutable_buffers=True)
                self.cross_method_steps = 0

            def run_multimethod(self) -> None:
                self.cross_method_steps += 1
                super().run_multimethod()

        expected = self._plan_shared(
            MemoryPlanningPass(share_mutable_buffers=True), "forward", "read"
        )
        planning_pass = CountingPass()
        for passes in (
            planning_pass,
            planning_pass,
            {"forward": planning_pass, "read": planning_pass},
        ):
            self.assertEqual(self._plan_shared(passes, "forward", "read"), expected)
        self.assertEqual(planning_pass.cross_method_steps, 3)

    def test_constant_propagation_keeps_buffers_other_methods_change(self) -> None:
        def lower(passes: Any, method: str) -> ExecutorchProgramManager:
            edge = to_edge(export_methods(SharedBuffers(), "forward", method))
            return edge.to_executorch(
                ExecutorchBackendConfig(
                    memory_planning_pass=passes, do_quant_fusion_and_const_prop=True
                )
            )

        def read_scaled_plan(passes: Any) -> exir.schema.ExecutionPlan:
            program = lower(passes, "read_scaled").executorch_program
            (plan,) = [p for p in program.execution_plan if p.name == "read_scaled"]
            return plan

        # Without sharing, read_scaled has its own copy of the state, which
        # nothing changes, so it still folds state * 2.
        for passes in (
            MemoryPlanningPass(),
            {"forward": MemoryPlanningPass(), "read_scaled": MemoryPlanningPass()},
        ):
            plan = read_scaled_plan(passes)
            self.assertEqual([op.name for op in plan.operators], ["aten::add"])

        # With sharing, forward changes the state that read_scaled reads.
        sharing_pass = MemoryPlanningPass(share_mutable_buffers=True)
        for passes in (
            sharing_pass,
            {"forward": sharing_pass, "read_scaled": sharing_pass},
        ):
            plan = read_scaled_plan(passes)
            self.assertEqual(
                sorted(op.name for op in plan.operators), ["aten::add", "aten::mul"]
            )
            self.assertIn(
                2,
                {
                    value.val.allocation_info.memory_id
                    for value in plan.values
                    if isinstance(value.val, exir.schema.Tensor)
                    and value.val.allocation_info is not None
                },
            )

        # read_offset never uses the state, so constant propagation still
        # removes it there.
        for passes in (
            MemoryPlanningPass(share_mutable_buffers=True),
            {
                "forward": MemoryPlanningPass(share_mutable_buffers=True),
                "read_offset": MemoryPlanningPass(),
            },
        ):
            program = lower(passes, "read_offset").exported_program("read_offset")
            self.assertNotIn("state", program.graph_signature.buffers)

    def test_custom_kv_cache_shared_buffers(self) -> None:
        from executorch.examples.models.llama.source_transformation.custom_kv_cache import (
            CustomKVCache,
        )
        from executorch.extension.llm.custom_ops import custom_ops  # noqa: F401

        class KVCacheModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.kv_cache = CustomKVCache(
                    max_batch_size=1,
                    max_context_length=8,
                    n_heads=2,
                    head_dim=4,
                )

            def forward(
                self,
                input_pos: torch.Tensor,
                k_val: torch.Tensor,
                v_val: torch.Tensor,
            ) -> torch.Tensor:
                k_out, v_out = self.kv_cache.update(input_pos, k_val, v_val)
                return (k_out + v_out).sum(dim=-1)

            def reset(self, k_zeros: torch.Tensor, v_zeros: torch.Tensor) -> None:
                self.kv_cache.k_cache.copy_(k_zeros)
                self.kv_cache.v_cache.copy_(v_zeros)

        model = KVCacheModel().eval()
        cache_shape = (1, 8, 2, 4)  # [B, S, H, D]

        forward_ep = export(
            model,
            (torch.tensor([0]), torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4)),
        )
        with patch_forward(model, model.reset):
            reset_ep = export(
                model, (torch.zeros(cache_shape), torch.zeros(cache_shape))
            )

        edge = to_edge({"forward": forward_ep, "reset": reset_ep})
        et = edge.to_executorch(
            ExecutorchBackendConfig(
                memory_planning_pass=MemoryPlanningPass(
                    share_mutable_buffers=True,
                ),
                emit_mutable_buffer_names=True,
            )
        )
        et_prog = et.executorch_program

        self.assertEqual(len(et_prog.execution_plan[0].non_const_buffer_sizes), 3)
        self.assertEqual(len(et_prog.execution_plan[1].non_const_buffer_sizes), 3)

        # Verify that mem_id=2 has the same buffer size in both execution plans.
        self.assertEqual(
            et_prog.execution_plan[0].non_const_buffer_sizes[2],
            512,  # 2 * (1*8*2*4) = 128 * 4 bytes = 512 bytes
        )
        self.assertEqual(
            et_prog.execution_plan[1].non_const_buffer_sizes[2],
            512,  # 2 * (1*8*2*4) = 128 * 4 bytes = 512 bytes
        )

        for plan in et_prog.execution_plan:
            k_cache = [
                v
                for v in plan.values
                if hasattr(v.val, "extra_tensor_info")
                and v.val.extra_tensor_info is not None
                and v.val.extra_tensor_info.fully_qualified_name == "kv_cache.k_cache"
            ]
            self.assertEqual(len(k_cache), 1)
            self.assertEqual(k_cache[0].val.allocation_info.memory_id, 2)
            self.assertEqual(k_cache[0].val.allocation_info.memory_offset_low, 0)
            self.assertEqual(k_cache[0].val.allocation_info.memory_offset_high, 0)
            v_cache = [
                v
                for v in plan.values
                if hasattr(v.val, "extra_tensor_info")
                and v.val.extra_tensor_info is not None
                and v.val.extra_tensor_info.fully_qualified_name == "kv_cache.v_cache"
            ]
            self.assertEqual(len(v_cache), 1)
            self.assertEqual(v_cache[0].val.allocation_info.memory_id, 2)
            self.assertEqual(v_cache[0].val.allocation_info.memory_offset_low, 256)
            self.assertEqual(v_cache[0].val.allocation_info.memory_offset_high, 0)

    def test_methods_sharing_buffers_need_one_planning_pass(self) -> None:
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("state", torch.zeros(2))
                self.register_buffer("offset", torch.ones(2))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                self.state.add_(x)
                return x * 2

            def read(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.state

            def helper(self, x: torch.Tensor) -> torch.Tensor:
                return x + x

            def read_offset(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.offset

            def bump(self, x: torch.Tensor) -> torch.Tensor:
                self.offset.add_(x)
                return x * 2

        def plan(passes: Any, *methods: Callable[[torch.Tensor], torch.Tensor]) -> None:
            programs = {}
            for method in methods:
                with patch_forward(model, method):
                    programs[method.__name__] = export(model, (torch.ones(2),))
            to_edge(programs).to_executorch(
                ExecutorchBackendConfig(memory_planning_pass=passes)
            )

        model = Model()
        for passes, methods, error in (
            (
                {
                    "forward": MemoryPlanningPass(share_mutable_buffers=True),
                    "read": MemoryPlanningPass(share_mutable_buffers=True),
                },
                (model.forward, model.read),
                "one MemoryPlanningPass",
            ),
            # read would never see the shared state.
            (
                {"forward": MemoryPlanningPass(share_mutable_buffers=True)},
                (model.forward, model.read),
                r"Method read changes or uses mutable buffers \['state'\]",
            ),
            # read_offset would never see what bump writes.
            (
                {
                    "read_offset": MemoryPlanningPass(share_mutable_buffers=True),
                    "bump": MemoryPlanningPass(),
                },
                (model.read_offset, model.bump),
                r"Method bump changes or uses mutable buffers \['offset'\]",
            ),
        ):
            with self.assertRaisesRegex(ValueError, error):
                plan(passes, *methods)

        # One instance for every method, as the errors ask. Export keeps every
        # buffer as an input of every method, but helper uses none of them.
        planning_pass = MemoryPlanningPass(share_mutable_buffers=True)
        plan(
            {"forward": planning_pass, "read": planning_pass},
            model.forward,
            model.read,
        )
        plan(
            {
                "forward": MemoryPlanningPass(share_mutable_buffers=True),
                "helper": MemoryPlanningPass(),
            },
            model.forward,
            model.helper,
        )

    def test_shared_mutable_buffers_must_match_between_methods(self) -> None:
        class State(torch.nn.Module):
            def __init__(
                self,
                value: float = 0.0,
                shape: Tuple[int, ...] = (2,),
            ) -> None:
                super().__init__()
                self.register_buffer("state", torch.full(shape, value))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                self.state.add_(1)
                return x * 2

            def helper(self, x: torch.Tensor) -> torch.Tensor:
                return x * 3

        def plan(
            prefill: State,
            decode: State,
            helper: bool = False,
            init: Tuple[str, ...] = ("prefill", "decode"),
        ) -> None:
            methods = {"prefill": export(prefill, (torch.ones(1),))}
            with patch_forward(decode, decode.helper if helper else decode.forward):
                methods["decode"] = export(decode, (torch.ones(1),))
            to_edge(methods).transform(
                {name: [InitializedMutableBufferPass(["state"])] for name in init}
            ).to_executorch(
                ExecutorchBackendConfig(
                    memory_planning_pass=MemoryPlanningPass(share_mutable_buffers=True)
                )
            )

        plan(State(float("nan")), State(float("nan")))
        # Only methods that store initial data are compared.
        plan(State(), State(2.0), init=("prefill",))
        for prefill, decode, helper, error in (
            (
                State(),
                State(shape=(4,)),
                False,
                r"state: methods give it different shapes, dtypes or dim orders: "
                r"torch.float32 \[2\] dim order \[0\], torch.float32 \[4\]",
            ),
            (State(), State().half(), False, r"torch.float16 \[2\]"),
            (
                State(shape=(1, 2, 2, 2)),
                State(shape=(1, 2, 2, 2)).to(memory_format=torch.channels_last),
                False,
                r"dim order \[0, 1, 2, 3\], .* dim order \[0, 2, 3, 1\]",
            ),
            (
                State(),
                State(2.0),
                False,
                "methods prefill and decode store different initial",
            ),
            # Bytes, not values, are compared.
            (State(), State(-0.0), False, "different initial data"),
            # A method that only has the state as an input still shares it.
            (State(), State(shape=(4,)), True, "different shapes"),
            # Export keeps the state as an input of a method that never uses
            # it, and that method would load its own initial data into it.
            (State(), State(2.0), True, "different initial data"),
        ):
            with self.assertRaisesRegex(ValueError, error):
                plan(prefill, decode, helper)

    def _refused(
        self, error: str, plan: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> None:
        with self.assertRaisesRegex(ValueError, error):
            plan(*args, **kwargs)

    def test_shared_mutable_buffer_on_device(self) -> None:
        # Older runtimes already share host state, so it needs no newer version.
        program = self._plan_shared(
            MemoryPlanningPass(share_mutable_buffers=True), "forward", "read"
        )
        self.assertEqual(program.version, 0)

        program = self._plan_shared(
            BuffersOnDevicePlanningPass(
                {"state"}, device_index=1, share_mutable_buffers=True
            ),
            "forward",
            "read",
        )
        # Older runtimes would give each method its own copy of the state.
        self.assertEqual(program.version, 1)
        for plan in program.execution_plan:
            self.assertIn(2, memory_ids(plan))
            self.assertEqual(plan.non_const_buffer_sizes[2], 16)
            self.assertEqual(plan.non_const_buffer_device, cuda(2, device_index=1))

        # The delegated add plans its output in a cuda:0 arena of forward's own.
        # The shared arena takes mem_id 2 in every method, so that one moves up.
        program = self._plan_shared(
            EditedStateOnDevicePlanningPass(unstage),
            "forward",
            "read",
            partitioner={"forward": DeviceAwarePartitioner("cuda:0")},
        )
        plans = {plan.name: plan for plan in program.execution_plan}
        self.assertEqual(plans["forward"].non_const_buffer_device, cuda(2, 3))
        self.assertIn(3, memory_ids(plans["forward"]))
        self.assertEqual(len(plans["read"].non_const_buffer_sizes), 3)

        # A method without the state keeps its own device arenas past an empty
        # host arena 2, so a runtime that gives every method one arena 2 never
        # finds other data there.
        class Helper(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + x

        for partitioner, sizes, devices in (
            (None, [0, 32, 0], None),
            ({"helper": DeviceAwarePartitioner("cuda:0")}, [0, 16, 0, 32], cuda(3)),
        ):
            methods = export_methods(SharedBuffers(), "forward")
            methods["helper"] = export(Helper(), (torch.ones(2),))
            edge = to_edge(
                methods, compile_config=EdgeCompileConfig(_check_ir_validity=False)
            )
            if partitioner is not None:
                edge = edge.to_backend(partitioner)
            program = edge.to_executorch(
                ExecutorchBackendConfig(
                    memory_planning_pass=BuffersOnDevicePlanningPass(
                        {"state"}, share_mutable_buffers=True
                    )
                )
            ).executorch_program
            plans = {plan.name: plan for plan in program.execution_plan}
            self.assertEqual(plans["helper"].non_const_buffer_sizes, sizes)
            self.assertEqual(plans["helper"].non_const_buffer_device, devices)

    def test_host_use_of_a_shared_device_buffer_is_refused(self) -> None:
        # A host op may read a view of the state through a copy.
        self._plan_shared(
            BuffersOnDevicePlanningPass({"state"}, share_mutable_buffers=True),
            "overwrite",
            "read_view",
        )
        memory = "buffer state in cuda:0 memory: "
        self._refused(
            f"{memory}.* uses it on the host",
            self._plan_shared,
            BuffersOnDevicePlanningPass(
                {"state"}, insert_copies=False, share_mutable_buffers=True
            ),
            "forward",
        )
        # Returning the state would hand the caller device memory, and
        # returning a view of it copies it on the host.
        for reader, culprit in (
            ("get_state", r"output \(output\) returns it"),
            ("get_view", "aten_view"),
            ("read_view_of_view", "aten_mul"),
        ):
            self._refused(
                memory + culprit,
                self._plan_shared,
                EditedStateOnDevicePlanningPass(readers="no copies"),
                "overwrite",
                reader,
            )

    def test_copies_of_a_shared_device_buffer_are_checked(self) -> None:
        def cross_device(graph_module: GraphModule) -> None:
            (state,) = graph_module.graph.find_nodes(op="placeholder", target="b_state")
            _copy_across_device_boundary(graph_module, state)

        def keyword_copies(graph_module: GraphModule) -> None:
            for node in graph_module.graph.nodes:
                if node.target in (
                    torch.ops.et_copy._h2d_copy.out,
                    torch.ops.et_copy._d2h_copy.out,
                ):
                    node.kwargs = {**node.kwargs, "self": node.args[0]}
                    node.args = ()

        def write_back_from_device(graph_module: GraphModule) -> None:
            graph = graph_module.graph
            for node in graph.find_nodes(
                op="call_function", target=torch.ops.aten.copy_.default
            ):
                with graph.inserting_before(node):
                    write = graph.call_function(
                        torch.ops.et_copy._d2h_copy.out,
                        (node.args[1],),
                        {"out": node.args[0]},
                    )
                write.meta = node.meta.copy()
                node.replace_all_uses_with(write)
                graph.erase_node(node)

        # As PropagateDevicePass gives the copies it inserts.
        def own_write_back_spec(graph_module: GraphModule) -> None:
            for copy in graph_module.graph.find_nodes(
                op="call_function", target=torch.ops.et_copy._h2d_copy.out
            ):
                copy.meta["spec"] = TensorSpec.from_tensor(copy.meta["val"])

        def copy_to_itself(
            copy: torch._ops.OpOverload,
        ) -> Callable[[GraphModule], None]:
            def edit(graph_module: GraphModule) -> None:
                graph = graph_module.graph
                (state,) = graph.find_nodes(op="placeholder", target="b_state")
                with graph.inserting_before(graph.output_node()):
                    node = graph.call_function(copy, (state,), {"out": state})
                node.meta = state.meta.copy()

            return edit

        # A copy may name its source by keyword.
        self._plan_shared(
            EditedStateOnDevicePlanningPass(
                cross_device, keyword_copies, insert_copies=False
            ),
            "overwrite",
            "read_view",
        )
        for edits, error in (
            ((write_back_from_device,), r"\(et_copy._d2h_copy.out\)"),
            (
                (cross_device, copy_to_itself(torch.ops.et_copy._d2h_copy.out)),
                r"\(et_copy._d2h_copy.out\)",
            ),
            (
                (cross_device, copy_to_itself(torch.ops.et_copy._h2d_copy.out)),
                r"\(et_copy._h2d_copy.out\)",
            ),
            # Views made before planning would still point at the old spec.
            (
                (cross_device, own_write_back_spec),
                "_h2d_copy_out writes it with a TensorSpec of its own",
            ),
        ):
            self._refused(
                error,
                self._plan_shared,
                EditedStateOnDevicePlanningPass(*edits, insert_copies=False),
                "overwrite",
            )

    def test_a_delegate_reads_a_shared_device_buffer_on_its_device(self) -> None:
        def delegated(
            target: str,
            methods: Tuple[str, ...],
            *edits: Callable[[GraphModule], None],
            **kwargs: Any,
        ) -> Program:
            return self._plan_shared(
                EditedStateOnDevicePlanningPass(
                    *edits, alloc_graph_input=False, **kwargs
                ),
                "forward",
                *methods,
                partitioner={name: DeviceAwarePartitioner(target) for name in methods},
                propagate_device_config=PropagateDeviceConfig(
                    skip_h2d_for_method_inputs=True,
                    skip_d2h_for_method_outputs=True,
                ),
            )

        memory = "buffer state in cuda:0 memory: "
        # read hands the state to its delegate without a copy.
        program = delegated("cuda:0", ("read", "read_view"), unstage)
        plans = {plan.name: plan for plan in program.execution_plan}
        self.assertIn(2, memory_ids(plans["read"]))
        # It plans nothing on the host, so its own device arena is at mem_id 1.
        self.assertEqual(plans["read"].non_const_buffer_device, cuda(1, 2))
        self.assertFalse(any("_h2d_copy" in op.name for op in plans["read"].operators))
        # A view only aliases the state, so read_view hands that view to its
        # delegate. A staging copy of it would be refused like the one below.
        self.assertIn(
            "executorch_prim::et_view", [op.name for op in plans["read_view"].operators]
        )
        self.assertIn(2, memory_ids(plans["read_view"]))
        self._refused(
            f"{memory}.*executorch_call_delegate",
            delegated,
            "cuda:1",
            ("read", "read_view"),
            unstage,
        )
        # A staging copy would read the state as host memory.
        self._refused(
            rf"{memory}.*\(et_copy._h2d_copy.out\)",
            delegated,
            "cuda:0",
            ("read", "read_view"),
        )
        # Every use counts, not only the view the delegate reads.
        self._refused(
            f"{memory}aten_mul",
            delegated,
            "cuda:0",
            ("read_twice",),
            unstage,
            readers="no copies",
        )

    def test_delegate_updates_a_shared_device_buffer_in_place(self) -> None:
        def in_place(
            *methods: str,
            result: str = "list",
            edit: Optional[Callable[[Graph], None]] = None,
            partitioner: Optional[Partitioner] = None,
            outputs_on_device: bool = False,
        ) -> None:
            self._plan_shared(
                InPlaceDelegatePlanningPass(result, edit),
                *methods,
                partitioner=partitioner or DeviceAwarePartitioner("cuda:0"),
                propagate_device_config=PropagateDeviceConfig(
                    skip_d2h_for_method_outputs=outputs_on_device
                ),
            )

        def read_the_size(graph: Graph) -> None:
            (state,) = graph.find_nodes(op="placeholder", target="b_state")
            with graph.inserting_after(state):
                size = graph.call_function(torch.ops.aten.sym_size.int, (state, 0))
                numel = graph.call_function(torch.ops.aten.sym_numel.default, (state,))
            size.meta["val"] = numel.meta["val"] = 2

        def cat_takes_the_result(graph: Graph) -> None:
            (call,) = graph.find_nodes(
                op="call_function", target=executorch_call_delegate
            )
            (cat,) = graph.find_nodes(op="call_function", target=torch.ops.aten.cat.out)
            cat.args = (call, *cat.args[1:])

        memory = "buffer state in cuda:0 memory: "
        # Its size is in host memory.
        in_place("forward", edit=read_the_size)
        in_place("forward", result="single")
        for result in ("list", "single"):
            # The delegate's result is the state, so the host must not read it.
            self._refused(
                f"{memory}aten_mul", in_place, "update_and_read", result=result
            )
            # The planning pass gives the result the spec of the state after
            # export made the view, so the view would be planned elsewhere.
            self._refused(
                r"memory: aten_view_copy_default \(view\) is a view planned",
                in_place,
                "update_and_read_view",
                result=result,
            )
        # The delegate also returns its sum, which the method returns in device
        # memory. Only the result that is the state holds it.
        in_place("update_and_add", outputs_on_device=True)
        # Nor read the list that holds it.
        self._refused(
            r"memory: aten_cat_default \(aten.cat.out\) uses it on the host",
            in_place,
            "update_and_cat",
            edit=cat_takes_the_result,
        )
        self._refused(
            f"{memory}aten_mul", in_place, "forward", "read_and_double", result="view"
        )
        # The state stays in place, so its result does not show a delegate's
        # own device.
        for partitioner, reason in (
            (CpuOnlyPartitioner(), "a delegate without a target_device"),
            (DeviceAwarePartitioner("cuda:1"), "a delegate on cuda:1"),
        ):
            self._refused(
                rf"{memory}executorch_call_delegate \(executorch_call_delegate\) is {reason}",
                in_place,
                "forward",
                partitioner=partitioner,
            )

    def test_shared_mutable_buffer_on_two_devices_is_refused(self) -> None:
        self._refused(
            "on more than one device, found cpu:0, cuda:0",
            self._plan_shared,
            BuffersOnDevicePlanningPass({"state"}, share_mutable_buffers=True),
            "forward",
            "bump",
        )
        self._refused(
            "buffer state: methods place it on cpu:0, cuda:0",
            self._plan_shared,
            EditedStateOnDevicePlanningPass(readers="host"),
            "forward",
            "read",
        )
        # Without device planning every buffer is planned in host memory.
        program = self._plan_shared(
            EditedStateOnDevicePlanningPass(readers="host"),
            "forward",
            "read",
            enable_non_cpu_memory_planning=False,
        )
        for plan in program.execution_plan:
            self.assertIn(2, memory_ids(plan))
            self.assertFalse(plan.non_const_buffer_device)

    def test_shared_buffers_check_control_flow_pools(self) -> None:
        class ChangeBranchMul(MemoryPlanningPass):
            """Plans the mul of a branch in arena 2, or on cuda:0, where planning
            control flow, which is not device aware, leaves it in arena 1."""

            def __init__(self, on_device: bool) -> None:
                super().__init__(share_mutable_buffers=True)
                self.on_device = on_device

            def run(
                self,
                graph_module: torch.fx.GraphModule,
                graph_signature: Optional[ExportGraphSignature] = None,
            ) -> PassResult:
                for submodule in graph_module.modules():
                    if submodule is graph_module or not isinstance(
                        submodule, GraphModule
                    ):
                        continue
                    for node in submodule.graph.find_nodes(
                        op="call_function", target=torch.ops.aten.mul.out
                    ):
                        if self.on_device:
                            node.meta["spec"].device = DeviceType.CUDA
                        else:
                            node.meta["spec"].mem_id = 2
                return super().run(graph_module, graph_signature)

        for on_device in (False, True):
            self._refused(
                "default mem_id of 1",
                self._plan_shared,
                ChangeBranchMul(on_device),
                "update_in_cond",
            )

    def test_shared_buffers_move_view_written_through_out_once(self) -> None:
        class OutIntoViewOnDevice(BuffersOnDevicePlanningPass):
            """Plans relu on cuda:0 and writes index_put into its view through out."""

            def run(
                self,
                graph_module: torch.fx.GraphModule,
                graph_signature: Optional[ExportGraphSignature] = None,
            ) -> PassResult:
                for node in graph_module.graph.nodes:
                    if node.target == torch.ops.aten.relu.out:
                        node.meta["spec"].device = DeviceType.CUDA
                    elif node.target == exir_ops.edge.aten.index_put_.default:
                        node.target = torch.ops.aten.index_put.out
                        node.kwargs = {**node.kwargs, "out": node.args[0]}
                return super().run(graph_module, graph_signature)

        class StateAndIndexPut(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("state", torch.zeros(1))

            def forward(
                self, x: torch.Tensor, indices: torch.Tensor, values: torch.Tensor
            ) -> torch.Tensor:
                self.state.add_(1)
                viewed = torch.relu(x).view(4, 3)
                return torch.index_put(viewed, [indices], values).sum(dim=0)

        inputs = (torch.arange(12.0), torch.tensor([0]), torch.ones(1, 3))
        (plan,) = (
            to_edge({"forward": export(StateAndIndexPut(), inputs)})
            .to_executorch(
                ExecutorchBackendConfig(
                    memory_planning_pass=OutIntoViewOnDevice(
                        {"state"}, share_mutable_buffers=True
                    ),
                    remove_view_copy=True,
                    run_reinplace_pass=True,
                )
            )
            .executorch_program.execution_plan
        )
        self.assertEqual(plan.non_const_buffer_device, cuda(2, 3))
        self.assertEqual(memory_ids(plan), {1, 2, 3})

    def test_device_arena_of_another_pass_in_memory_id_2_is_refused(self) -> None:
        class Helper(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + x

        methods = export_methods(SharedBuffers(), "forward")
        methods["helper"] = export(Helper(), (torch.ones(2),))
        edge = to_edge(
            methods, compile_config=EdgeCompileConfig(_check_ir_validity=False)
        ).to_backend({"helper": DeviceAwarePartitioner("cuda:0")})
        # Planned without sharing, the helper puts its device arena at memory id
        # 2, where every method finds the shared state.
        with self.assertRaisesRegex(
            ValueError, "Method helper plans 32 bytes of its own in memory id 2"
        ):
            edge.to_executorch(
                ExecutorchBackendConfig(
                    memory_planning_pass={
                        "forward": MemoryPlanningPass(share_mutable_buffers=True),
                        "helper": MemoryPlanningPass(),
                    }
                )
            )

    def test_shared_buffers_with_a_constant_kept_on_device(self) -> None:
        def plan(*methods: str) -> Program:
            return self._plan_shared(
                MemoryPlanningPass(share_mutable_buffers=True),
                *methods,
                partitioner=DeviceAwarePartitioner("cuda:0"),
                propagate_device_config=PropagateDeviceConfig(
                    skip_h2d_for_constants=True
                ),
            )

        # offset never changes, so it stays in device memory of its own, which a
        # runtime gives update_and_read_offset with its own copy of the state.
        self._refused(
            "Cannot share mutable buffers in host memory when a method also "
            "plans memory on cuda:0",
            plan,
            "update_and_read_offset",
            "forward",
        )
        # read keeps the state on the device, where update_and_read_offset
        # cannot share it, whichever of them is planned first.
        for methods in (
            ("update_and_read_offset", "read"),
            ("read", "update_and_read_offset"),
        ):
            self._refused(
                "buffer state is already planned .* skip_h2d_for_constants",
                plan,
                *methods,
            )


class TestDeviceAwareMemoryPlanning(unittest.TestCase):
    """Tests for per-device memory planning (separate buffers per device type)."""

    def _prepare_model(
        self,
    ) -> Tuple[GraphModule, ExportGraphSignature]:
        """Prepare ToyModelForMemPlanning through SpecPropPass + ToOutVarPass."""
        model = ToyModelForMemPlanning()
        inputs = model.get_random_inputs()
        edge = to_edge(export(model, inputs, strict=True))
        gm = edge.exported_program().graph_module
        gs = edge.exported_program().graph_signature
        gm = PassManager(passes=[SpecPropPass(), ToOutVarPass()])(gm).graph_module
        return gm, gs

    def _get_planned_specs(
        self,
        gm: GraphModule,
        gs: ExportGraphSignature,
    ) -> list[TensorSpec]:
        """Get the unique set of specs that apply_algo would plan."""
        return list(
            collect_specs_from_nodes(
                gm.graph.nodes,
                gs,
                do_assertion=False,
                ignore_graph_input=False,
                ignore_graph_output=False,
                ignore_mutable_buffers=False,
            )
        )

    def test_cpu_only_unchanged(self) -> None:
        """CPU-only specs produce bufsizes = [0, X] with no device metadata."""
        gm, gs = self._prepare_model()

        algo = MemoryPlanningAlgorithmSuite(algo_list=[greedy])
        bufsizes = apply_algo(algo, gm, 16, gs, enable_non_cpu_memory_planning=True)

        # The CUDA spec is the only tensor in its buffer
        self.assertEqual(bufsizes[0], 0)  # constants
        self.assertGreater(bufsizes[1], 0)  # CPU activations
        self.assertNotIn("non_const_buffer_device", gm.meta)

    def test_custom_pool_with_device_planning_raises(self) -> None:
        """Pre-assigned mem_ids + enable_non_cpu_memory_planning raises."""
        gm, gs = self._prepare_model()
        specs = self._get_planned_specs(gm, gs)

        # Pre-assign a custom mem_id AND set a non-CPU device
        specs[0].mem_id = 3
        specs[-1].device = DeviceType.CUDA

        algo = MemoryPlanningAlgorithmSuite(algo_list=[greedy])
        with self.assertRaises(NotImplementedError):
            apply_algo(algo, gm, 16, gs, enable_non_cpu_memory_planning=True)

    def test_all_cuda_no_wasted_slots(self) -> None:
        """CUDA-only specs produce [0, X] with CUDA at buffer index 1."""
        gm, gs = self._prepare_model()
        specs = self._get_planned_specs(gm, gs)
        for spec in specs:
            spec.device = DeviceType.CUDA

        algo = MemoryPlanningAlgorithmSuite(algo_list=[greedy])
        bufsizes = apply_algo(algo, gm, 16, gs, enable_non_cpu_memory_planning=True)

        # [0, cuda_size] — no wasted CPU buffer slot
        self.assertEqual(len(bufsizes), 2)
        self.assertEqual(bufsizes[0], 0)
        self.assertGreater(bufsizes[1], 0)
        # Device mapping should only contain non-CPU entries
        self.assertIn("non_const_buffer_device", gm.meta)
        device_map = gm.meta["non_const_buffer_device"]
        self.assertEqual(len(device_map), 1)
        self.assertEqual(device_map[0].buffer_idx, 1)
        self.assertEqual(device_map[0].device_type, DeviceType.CUDA)
        self.assertEqual(device_map[0].device_index, 0)

    def test_mixed_cpu_cuda_separate_buffers(self) -> None:
        """CPU specs at mem_id=1, CUDA specs at mem_id=2, separate sizes."""
        gm, gs = self._prepare_model()
        specs = self._get_planned_specs(gm, gs)

        # Set second half of specs to CUDA
        mid = len(specs) // 2
        self.assertGreater(mid, 0)
        cpu_specs = specs[:mid]
        cuda_specs = specs[mid:]
        for spec in cuda_specs:
            spec.device = DeviceType.CUDA

        algo = MemoryPlanningAlgorithmSuite(algo_list=[greedy])
        bufsizes = apply_algo(algo, gm, 16, gs, enable_non_cpu_memory_planning=True)

        # [constants, cpu_activations, cuda_activations]
        self.assertEqual(len(bufsizes), 3)
        self.assertEqual(bufsizes[0], 0)
        self.assertGreater(bufsizes[1], 0)
        self.assertGreater(bufsizes[2], 0)

        # CPU specs should have mem_id=1, CUDA specs should have mem_id=2
        for spec in cpu_specs:
            self.assertEqual(
                spec.mem_id, 1, f"CPU spec has wrong mem_id: {spec.mem_id}"
            )
        for spec in cuda_specs:
            self.assertEqual(
                spec.mem_id, 2, f"CUDA spec has wrong mem_id: {spec.mem_id}"
            )

    def test_mem_offset_correct_after_remap(self) -> None:
        """After remapping, mem_offset is relative to its own buffer."""
        gm, gs = self._prepare_model()
        specs = self._get_planned_specs(gm, gs)

        # Set the last spec to CUDA (sole CUDA tensor)
        cuda_spec = specs[-1]
        cuda_spec.device = DeviceType.CUDA

        algo = MemoryPlanningAlgorithmSuite(algo_list=[greedy])
        bufsizes = apply_algo(algo, gm, 16, gs, enable_non_cpu_memory_planning=True)

        # The CUDA spec is the only tensor in its buffer, so offset should be 0
        self.assertEqual(cuda_spec.mem_offset, 0)
        # The CUDA buffer should fit exactly this tensor
        cuda_mem_id = cuda_spec.mem_id
        self.assertIsNotNone(cuda_mem_id)
        assert cuda_mem_id is not None
        self.assertGreaterEqual(bufsizes[cuda_mem_id], cuda_spec.allocated_memory)

    def test_no_cross_device_memory_sharing(self) -> None:
        """Specs on different devices never share buffers, regardless of lifetime."""
        gm, gs = self._prepare_model()
        specs = self._get_planned_specs(gm, gs)
        self.assertGreaterEqual(len(specs), 2)

        # Assign alternating specs to CUDA to ensure some pairs have
        # non-overlapping lifetimes (which greedy would normally share).
        for i, spec in enumerate(specs):
            if i % 2 == 0:
                spec.device = DeviceType.CUDA

        algo = MemoryPlanningAlgorithmSuite(algo_list=[greedy])
        apply_algo(algo, gm, 16, gs, enable_non_cpu_memory_planning=True)

        # Verify CPU and CUDA specs have disjoint mem_ids
        cpu_mem_ids: set[int] = set()
        cuda_mem_ids: set[int] = set()
        for i, spec in enumerate(specs):
            if spec.mem_id is not None:
                if i % 2 == 0:
                    cuda_mem_ids.add(spec.mem_id)
                else:
                    cpu_mem_ids.add(spec.mem_id)

        self.assertTrue(
            cpu_mem_ids.isdisjoint(cuda_mem_ids),
            f"CPU {cpu_mem_ids} and CUDA {cuda_mem_ids} should not share buffers",
        )

    def test_different_device_indices_separate_buffers(self) -> None:
        """CUDA:0 and CUDA:1 specs get separate buffers."""
        gm, gs = self._prepare_model()
        specs = self._get_planned_specs(gm, gs)
        self.assertGreaterEqual(len(specs), 3)

        # specs[0] → CUDA:0, specs[1] → CUDA:1, rest → CPU
        specs[0].device = DeviceType.CUDA
        specs[0].device_index = 0
        specs[1].device = DeviceType.CUDA
        specs[1].device_index = 1

        algo = MemoryPlanningAlgorithmSuite(algo_list=[greedy])
        bufsizes = apply_algo(algo, gm, 16, gs, enable_non_cpu_memory_planning=True)

        # [constants, cpu, cuda:0, cuda:1]
        self.assertEqual(len(bufsizes), 4)

        # CUDA:0 and CUDA:1 should have different mem_ids
        self.assertNotEqual(specs[0].mem_id, specs[1].mem_id)
        # Both should differ from the CPU spec
        self.assertNotEqual(specs[0].mem_id, specs[2].mem_id)
        self.assertNotEqual(specs[1].mem_id, specs[2].mem_id)

        # Device mapping should only contain non-CPU entries with correct indices
        device_map = gm.meta["non_const_buffer_device"]
        for entry in device_map:
            self.assertEqual(entry.device_type, DeviceType.CUDA)
        cuda_indices = sorted(e.device_index for e in device_map)
        self.assertEqual(cuda_indices, [0, 1])

    def test_device_index_propagated(self) -> None:
        """NonConstBufferDevice entries carry the actual device_index, not 0."""
        gm, gs = self._prepare_model()
        specs = self._get_planned_specs(gm, gs)

        # Set the first spec to CUDA device index 3
        specs[0].device = DeviceType.CUDA
        specs[0].device_index = 3

        algo = MemoryPlanningAlgorithmSuite(algo_list=[greedy])
        apply_algo(algo, gm, 16, gs, enable_non_cpu_memory_planning=True)

        device_map = gm.meta["non_const_buffer_device"]
        self.assertEqual(len(device_map), 1)
        self.assertEqual(device_map[0].device_type, DeviceType.CUDA)
        self.assertEqual(device_map[0].device_index, 3)

    def test_disabled_falls_back_to_cpu(self) -> None:
        """With enable_non_cpu_memory_planning=False (default), CUDA specs are
        planned into CPU memory — no device-specific buffers are created."""
        gm, gs = self._prepare_model()
        specs = self._get_planned_specs(gm, gs)
        for spec in specs:
            spec.device = DeviceType.CUDA

        algo = MemoryPlanningAlgorithmSuite(algo_list=[greedy])
        # Default: enable_non_cpu_memory_planning=False
        bufsizes = apply_algo(algo, gm, 16, gs)

        # All specs planned into a single CPU pool — same as CPU-only
        self.assertEqual(len(bufsizes), 2)
        self.assertEqual(bufsizes[0], 0)
        self.assertGreater(bufsizes[1], 0)
        self.assertNotIn("non_const_buffer_device", gm.meta)


class TestStorageBaseMemoryPlanning(unittest.TestCase):
    def _empty_graph_module(self) -> GraphModule:
        graph = Graph()
        graph.output(())
        return GraphModule({}, graph)

    def _make_storage_backed_specs(self) -> Tuple[TensorSpec, TensorSpec]:
        base = TensorSpec.from_tensor(torch.empty(10))
        child = TensorSpec.from_tensor(torch.empty(2))

        base.lifetime = [0, 1]
        child.lifetime = [0, 1]
        base.mem_id = 1
        child.mem_id = 1
        child.storage_base = base
        child.storage_base_offset = 16
        return base, child

    def test_greedy_places_storage_backed_spec_inside_base_object(self) -> None:
        base, child = self._make_storage_backed_specs()

        algo = MemoryPlanningAlgorithmSuite(algo_list=[greedy])
        algo(
            16,
            {base, child},
            self._empty_graph_module(),
            cast(ExportGraphSignature, None),
            0,
        )

        self.assertEqual(child.mem_id, base.mem_id)
        self.assertEqual(child.mem_obj_id, base.mem_obj_id)
        base_mem_offset = base.mem_offset
        self.assertIsNotNone(base_mem_offset)
        assert base_mem_offset is not None
        self.assertEqual(child.mem_offset, base_mem_offset + 16)

    def test_greedy_result_contains_storage_backed_full_plan(self) -> None:
        base, child = self._make_storage_backed_specs()
        base.realign(1)
        child.realign(1)

        result = greedy(
            1,
            {base, child},
            self._empty_graph_module(),
            cast(ExportGraphSignature, None),
            0,
        )

        base_result = result.spec_dict[base]
        child_result = result.spec_dict[child]
        self.assertEqual(child_result.mem_id, base_result.mem_id)
        self.assertEqual(child_result.mem_obj_id, base_result.mem_obj_id)
        self.assertEqual(child_result.mem_offset, base_result.mem_offset + 16)

    def test_greedy_resolves_chained_storage_base(self) -> None:
        # Build a storage chain where `base` owns the allocation, `child`
        # aliases `base`, and `grandchild` aliases `child`.
        base = TensorSpec.from_tensor(torch.empty(16, dtype=torch.uint8))
        child = TensorSpec.from_tensor(torch.empty(6, dtype=torch.uint8))
        grandchild = TensorSpec.from_tensor(torch.empty(2, dtype=torch.uint8))
        for spec in (base, child, grandchild):
            spec.lifetime = [0, 1]
            spec.mem_id = 1
        child.storage_base = base
        child.storage_base_offset = 8
        grandchild.storage_base = child
        grandchild.storage_base_offset = 4

        # Greedy should resolve the chain in dependency order and assign all
        # three specs to the same memory object.
        algo = MemoryPlanningAlgorithmSuite(algo_list=[greedy])
        algo(
            1,
            {base, child, grandchild},
            self._empty_graph_module(),
            cast(ExportGraphSignature, None),
            0,
        )

        self.assertEqual(child.mem_id, base.mem_id)
        self.assertEqual(grandchild.mem_id, base.mem_id)
        self.assertEqual(child.mem_obj_id, base.mem_obj_id)
        self.assertEqual(grandchild.mem_obj_id, base.mem_obj_id)
        base_mem_offset = base.mem_offset
        self.assertIsNotNone(base_mem_offset)
        assert base_mem_offset is not None
        # Offsets are accumulated through the chain: child is +8 from base,
        # grandchild is +4 from child, so grandchild is +12 from base.
        self.assertEqual(child.mem_offset, base_mem_offset + 8)
        self.assertEqual(grandchild.mem_offset, base_mem_offset + 12)

    def test_greedy_reserves_storage_base_lifetime_before_reuse(self) -> None:
        base = TensorSpec.from_tensor(torch.empty(16, dtype=torch.uint8))
        child = TensorSpec.from_tensor(torch.empty(8, dtype=torch.uint8))
        other = TensorSpec.from_tensor(torch.empty(12, dtype=torch.uint8))
        for spec in (base, child, other):
            spec.mem_id = 1
        base.lifetime = [0, 1]
        child.lifetime = [4, 5]
        other.lifetime = [4, 5]
        child.storage_base = base
        child.storage_base_offset = 8

        _extend_storage_base_lifetimes({base, child, other})

        algo = MemoryPlanningAlgorithmSuite(algo_list=[greedy])
        algo(
            1,
            {base, child, other},
            self._empty_graph_module(),
            cast(ExportGraphSignature, None),
            0,
        )

        self.assertEqual(base.lifetime, [0, 5])
        self.assertEqual(child.mem_id, base.mem_id)
        self.assertEqual(child.mem_obj_id, base.mem_obj_id)
        self.assertNotEqual(other.mem_obj_id, base.mem_obj_id)

    def test_set_alloc_node_spec_uses_shared_alloc_offset(self) -> None:
        base = TensorSpec.from_tensor(torch.empty(10))
        child = TensorSpec.from_tensor(torch.empty(2))

        graph = Graph()
        input_node = graph.placeholder("input")
        input_node.meta["spec"] = base
        other_node = graph.placeholder("other")
        other_node.meta["spec"] = base
        out_node = graph.placeholder("out")
        add_node = graph.call_function(
            torch.ops.aten.add.out,
            args=(input_node, other_node),
            kwargs={"out": out_node},
        )
        add_node.meta["spec"] = child
        add_node.meta["_share_alloc_with_arg_idx"] = 0
        add_node.meta["_shared_alloc_offset"] = 16
        graph.output(add_node)
        graph_module = GraphModule({}, graph)

        MemoryPlanningPass()._set_alloc_node_spec(graph_module)

        self.assertIs(child.storage_base, base)
        self.assertEqual(child.storage_base_offset, 16)

    def test_verifier_allows_storage_base_overlap(self) -> None:
        base, child = self._make_storage_backed_specs()

        algo = MemoryPlanningAlgorithmSuite(algo_list=[greedy])
        algo(
            1,
            {base, child},
            self._empty_graph_module(),
            cast(ExportGraphSignature, None),
            0,
        )

        graph = Graph()
        base_node = graph.placeholder("base")
        base_node.meta["spec"] = base
        child_node = graph.placeholder("child")
        child_node.meta["spec"] = child
        graph.output((base_node, child_node))
        graph_module = GraphModule({}, graph)

        verifier = Verifier(
            graph_module,
            alloc_graph_input=True,
            alloc_graph_output=True,
            alloc_mutable_buffers=True,
        )
        verifier.verify_storage_reuse()

    def test_verifier_allows_chained_storage_base_overlap(self) -> None:
        outer = TensorSpec.from_tensor(torch.empty(10))
        base = TensorSpec.from_tensor(torch.empty(6))
        child = TensorSpec.from_tensor(torch.empty(2))
        for spec in (outer, base, child):
            spec.lifetime = [0, 1]
            spec.mem_id = 1
        base.storage_base = outer
        base.storage_base_offset = 8
        child.storage_base = base
        child.storage_base_offset = 4

        algo = MemoryPlanningAlgorithmSuite(algo_list=[greedy])
        algo(
            1,
            {outer, base, child},
            self._empty_graph_module(),
            cast(ExportGraphSignature, None),
            0,
        )

        graph = Graph()
        outer_node = graph.placeholder("outer")
        outer_node.meta["spec"] = outer
        base_node = graph.placeholder("base")
        base_node.meta["spec"] = base
        child_node = graph.placeholder("child")
        child_node.meta["spec"] = child
        graph.output((outer_node, base_node, child_node))
        graph_module = GraphModule({}, graph)

        verifier = Verifier(
            graph_module,
            alloc_graph_input=True,
            alloc_graph_output=True,
            alloc_mutable_buffers=True,
        )
        verifier.verify_storage_reuse()


class TestInPlaceElemWise(unittest.TestCase):
    @parameterized.expand(itertools.product([greedy, naive], [False, True]))
    def test_inplace_result_lifetime(
        self, algo: Callable[..., MemoryAlgoResult], return_cache: bool
    ) -> None:
        class Model(torch.nn.Module):
            def forward(self, x, indices, values):
                cache = torch.zeros_like(x).index_put((indices,), values)
                scratch = x + 10
                result = cache + scratch
                return (result, cache) if return_cache else result

        inputs = (
            torch.arange(8, dtype=torch.float32),
            torch.tensor([0, 3]),
            torch.tensor([9.0, 17.0]),
        )
        program = to_edge(export(Model(), inputs, strict=True)).to_executorch(
            ExecutorchBackendConfig(
                run_reinplace_pass=True,
                memory_planning_pass=MemoryPlanningPass(
                    memory_planning_algo=MemoryPlanningAlgorithmSuite(algo_list=[algo])
                ),
            )
        )
        nodes = list(program.exported_program().graph.nodes)
        inplace_node = next(node for node in nodes if is_inplace_node(node))
        cache_spec = inplace_node.meta["spec"]
        self.assertIs(cache_spec, inplace_node.args[0].meta["spec"])
        last_use = max(nodes.index(user) for user in inplace_node.users)
        self.assertEqual(cache_spec.lifetime[1], last_use)
        if return_cache:
            self.assertIs(nodes[-1].meta["spec"][1], cache_spec)

        scratch, result = [
            node for node in nodes if node.target == torch.ops.aten.add.out
        ]
        self.assertGreaterEqual(cache_spec.lifetime[1], nodes.index(result))
        self.assertFalse(Verifier.storage_overlap(cache_spec, scratch.meta["spec"]))

    def test_unaliased_inplace_result_fails_planning(self) -> None:
        class UnaliasingPlanner(MemoryPlanningPass):
            def run(self, graph_module, graph_signature=None):
                for node in graph_module.graph.nodes:
                    if is_inplace_node(node):
                        node.meta["spec"] = TensorSpec.from_tensor(node.meta["val"])
                return super().run(graph_module, graph_signature)

        class Model(torch.nn.Module):
            def forward(self, x, indices, values):
                return torch.zeros_like(x).index_put((indices,), values) + x

        inputs = (
            torch.arange(8, dtype=torch.float32),
            torch.tensor([0, 3]),
            torch.tensor([9.0, 17.0]),
        )
        edge = to_edge(export(Model(), inputs, strict=True))
        with self.assertRaisesRegex(InternalError, "does not share the TensorSpec"):
            edge.to_executorch(
                ExecutorchBackendConfig(
                    run_reinplace_pass=True,
                    memory_planning_pass=UnaliasingPlanner(),
                )
            )

    def _run_inplace_pipeline(
        self,
        model: torch.nn.Module,
        inputs: Tuple[torch.Tensor, ...],
        eligible_ops: set,  # pyre-ignore[2]
        algo: Callable[..., MemoryAlgoResult] = greedy,
    ) -> torch.fx.GraphModule:
        edge = to_edge(export(model.eval(), inputs, strict=True))
        ep = edge.exported_program()
        reinplace_pass(ep, ops_to_inplace=eligible_ops)
        graph_module = ep.graph_module
        mem_algo = MemoryPlanningAlgorithmSuite(algo_list=[algo])
        return PassManager(
            passes=[
                SpecPropPass(),
                ToOutVarPass(),
                MemoryPlanningPass(
                    memory_planning_algo=mem_algo,
                    alignment=1,
                ),
            ],
        )(graph_module).graph_module

    def test_basic_inplace_sharing(self) -> None:
        class Model(torch.nn.Module):
            def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                c = a + b
                d = c * b
                return d

        gm = self._run_inplace_pipeline(
            Model(),
            (torch.randn(10), torch.randn(10)),
            {exir_ops.edge.aten.mul.Tensor},
        )

        add_spec = None
        inplace_node_found = False
        for node in gm.graph.nodes:
            if node.op != "call_function":
                continue
            if node.target == torch.ops.aten.add.out:
                add_spec = node.meta["spec"]
            if is_inplace_node(node):
                inplace_node_found = True
                self.assertIs(node.meta["spec"], add_spec)

        self.assertIsNotNone(add_spec)
        self.assertTrue(inplace_node_found)

    def test_verifier_allows_inplace_overlap(self) -> None:
        class Model(torch.nn.Module):
            def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                c = a + b
                d = c * b
                return d

        gm = self._run_inplace_pipeline(
            Model(),
            (torch.randn(10), torch.randn(10)),
            {exir_ops.edge.aten.mul.Tensor},
        )

        verifier = Verifier(
            gm,
            alloc_graph_input=True,
            alloc_graph_output=True,
            alloc_mutable_buffers=True,
        )
        verifier.verify_storage_reuse()

    def test_verifier_allows_chained_inplace_overlap(self) -> None:
        class Model(torch.nn.Module):
            def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                c = a + b
                d = c * b
                e = d * b
                return e

        gm = self._run_inplace_pipeline(
            Model(),
            (torch.randn(10), torch.randn(10)),
            {exir_ops.edge.aten.mul.Tensor},
        )

        inplace_nodes = [
            node
            for node in gm.graph.nodes
            if node.op == "call_function" and is_inplace_node(node)
        ]
        self.assertEqual(len(inplace_nodes), 2)

        verifier = Verifier(
            gm,
            alloc_graph_input=True,
            alloc_graph_output=True,
            alloc_mutable_buffers=True,
        )
        verifier.verify_storage_reuse()

    def test_multi_user_blocks_inplace(self) -> None:
        class Model(torch.nn.Module):
            def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                c = a + b
                d = c * b
                e = c + d
                return e

        gm = self._run_inplace_pipeline(
            Model(),
            (torch.randn(10), torch.randn(10)),
            {exir_ops.edge.aten.mul.Tensor},
        )

        has_mul_out = any(
            node.target == torch.ops.aten.mul.out
            for node in gm.graph.nodes
            if node.op == "call_function"
        )
        self.assertTrue(has_mul_out)

    def test_no_inplace_when_ops_not_eligible(self) -> None:
        class Model(torch.nn.Module):
            def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                c = a + b
                d = c * b
                return d

        gm = self._run_inplace_pipeline(
            Model(),
            (torch.randn(10), torch.randn(10)),
            set(),
        )

        has_inplace = any(
            is_inplace_node(node)
            for node in gm.graph.nodes
            if node.op == "call_function"
        )
        self.assertFalse(has_inplace)


class TestTensorlessGraphOutput(unittest.TestCase):
    def test_verifier_accepts_output_carrying_no_tensors(self) -> None:
        """An output node is allowed to carry no tensors at all.

        A delegated subgraph whose only results are symints is shaped like
        this, and there is nothing for the planner to allocate. The verifier
        used to skip such a node without recording that it had seen an output,
        then assert `graph_output_allocated not set` on a graph that was in
        fact fully planned.
        """
        graph = Graph()
        sym = graph.placeholder("sym")
        graph.output((sym,))
        graph_module = GraphModule({}, graph)

        verifier = Verifier(
            graph_module,
            alloc_graph_input=True,
            alloc_graph_output=True,
            alloc_mutable_buffers=True,
        )
        verifier.verify_graph_input_output()


def _ranged_symint(
    shape_env: ShapeEnv, name: str, hint: int, low: int, high: int
) -> torch.SymInt:
    symbol = shape_env.create_symbol(
        hint, ConstantSource(name), dynamic_dim=DimDynamic.DYNAMIC
    )
    shape_env.constrain_symbol_range(symbol, compiler_min=low, compiler_max=high)
    symint = shape_env.create_symintnode(symbol, hint=hint)
    assert isinstance(symint, torch.SymInt)
    return symint


def _window(s: torch.SymInt) -> torch.SymInt:
    # Padding to a multiple of 8 and splitting into windows, as shifted-window
    # attention does. The result is always 8.
    padded = 4 * s + (8 - (4 * s) % 8) % 8
    return padded // (padded // 8)


class TestDynamicShapeUpperBound(unittest.TestCase):
    def test_enumerates_small_ranges(self) -> None:
        """Interval arithmetic bounds the window size far above 8, so memory
        planning sized window attention buffers thousands of times too big."""
        shape_env = ShapeEnv()
        h = _ranged_symint(shape_env, "h", 4, 2, 16)
        w = _ranged_symint(shape_env, "w", 5, 2, 16)

        for size, exact in ((_window(h), 8), (_window(h) * _window(w), 64)):
            self.assertGreater(
                bound_sympy(size.node.expr, shape_env.var_to_range).upper, exact
            )
            self.assertEqual(eval_upper_bound(size, EnumerationBudget(1024)), exact)

    def test_enumerates_ranges_that_fit_under_the_cap(self) -> None:
        """Two symbols in [8, 32] have 625 combinations, so trying values far
        below their minimums would push them past the cap of 1024."""
        shape_env = ShapeEnv()
        h = _ranged_symint(shape_env, "h", 8, 8, 32)
        w = _ranged_symint(shape_env, "w", 9, 8, 32)

        size = _window(h) * _window(w)
        self.assertGreater(
            bound_sympy(size.node.expr, shape_env.var_to_range).upper, 64
        )
        self.assertEqual(eval_upper_bound(size, EnumerationBudget(1024)), 64)

    def test_covers_values_below_the_shape_env_minimum(self) -> None:
        """The ShapeEnv holds a declared minimum of 0 or 1 as 2, but the program
        still runs at 0 and 1."""
        shape_env = ShapeEnv()
        s = _ranged_symint(shape_env, "s", 4, 2, 16)

        for size, largest in (
            # Largest at 1 (32), above every value in [2, 16] (at most 21).
            (((s + 7) // 8) * (64 // (s + 1)), 32),
            # Largest at 0, and within the interval bound of 70.
            (64 // (s + 1) + 7 * (s % 8), 64),
        ):
            self.assertEqual(eval_upper_bound(size, EnumerationBudget(1024)), largest)

    def test_enumerates_when_interval_bound_is_unbounded(self) -> None:
        """Interval arithmetic gives no bound for a window over a range that starts
        below the window size, so the size was planned by its trace value."""
        shape_env = ShapeEnv()
        h = _ranged_symint(shape_env, "h", 4, 2, 16)
        w = _ranged_symint(shape_env, "w", 5, 2, 16)
        padded = w + (7 - w % 7) % 7
        # The window size is always 7, and h % 9 is largest at h = 8.
        size = (h % 9) * (padded // (padded // 7))

        self.assertIs(bound_sympy(size.node.expr, shape_env.var_to_range).upper, int_oo)
        self.assertEqual(eval_upper_bound(size), 4 * 7)
        # The trace value is too small, so this does not depend on the budget.
        self.assertEqual(eval_upper_bound(size, EnumerationBudget(0)), 8 * 7)
        # Largest at h = 0, below the ShapeEnv minimum.
        size = (64 // (h + 1)) * (padded // (padded // 7))
        self.assertEqual(eval_upper_bound(size, EnumerationBudget(0)), 64 * 7)
        # Not an integer at h = 0 and 1, so it is tried again from the minimum.
        size = 2 ** ((h - 2) // 4) * (padded // (padded // 7))
        self.assertEqual(eval_upper_bound(size, EnumerationBudget(0)), 8 * 7)
        # Values 2 below the minimum would make 33 * 33 combinations, over the cap,
        # but 1 below still fits and reaches the largest value, at a = 1.
        a = _ranged_symint(shape_env, "a", 4, 2, 32)
        b = _ranged_symint(shape_env, "b", 5, 2, 32)
        padded = b + (7 - b % 7) % 7
        size = (64 // a) * (padded // (padded // 7))
        self.assertEqual(eval_upper_bound(size, EnumerationBudget(0)), 64 * 7)

    def test_memory_planning_bounds_size_with_no_interval_bound(self) -> None:
        class WindowsTimesWidth(torch.nn.Module):
            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                h = x.shape[0]
                padded = h + (7 - h % 7) % 7
                return x.new_ones(padded // (padded // 7) * y.shape[0])

        model = WindowsTimesWidth()
        program = to_edge(
            export(
                model,
                (torch.randn(12, 4), torch.randn(3, 4)),
                dynamic_shapes=(
                    {0: torch.export.Dim("h", min=1, max=32)},
                    {0: torch.export.Dim("w", min=1, max=32)},
                ),
            )
        ).to_executorch()

        # The trace value is 7 * 3, but the largest inputs need 7 * 32. Starting 2
        # below the minimum would make 33 * 33 combinations, over the cap.
        runtime = _load_for_executorch_from_buffer(program.buffer)
        for x, y in (
            (torch.randn(12, 4), torch.randn(3, 4)),
            (torch.randn(32, 4), torch.randn(32, 4)),
        ):
            torch.testing.assert_close(runtime.forward([x, y])[0], model(x, y))

    def test_tightens_truncated_division_when_integer_enumerable(self) -> None:
        shape_env = ShapeEnv()
        s = _ranged_symint(shape_env, "s", 4, 2, 16)
        size = torch.sym_int(s / 3) + _window(s + 1)
        # Enumeration starts at 0. Older Torch returns a SymPy Float there.
        at_zero = size.node.expr.subs(s.node.expr, 0)
        expected = 13 if at_zero.is_Integer else 80
        self.assertEqual(eval_upper_bound(size, EnumerationBudget(1024)), expected)

    def test_keeps_interval_bound(self) -> None:
        shape_env = ShapeEnv()
        large = _ranged_symint(shape_env, "large", 4, 2, 2000)
        s = _ranged_symint(shape_env, "s", 4, 2, 16)
        unbacked = shape_env.create_unbacked_symint()
        torch._check(unbacked >= 0)
        torch._check(unbacked <= 16)
        unbounded = shape_env.create_unbacked_symint()
        torch._check(unbounded >= 0)

        for size in (
            # More values than one size may try, though within the budget.
            _window(large),
            # No // or %. Interval arithmetic overshoots here too, but it is close
            # for most such sizes, so they are not enumerated.
            s * (16 - s),
            # No upper bound to try up to. Interval arithmetic gives 49, while the
            # largest value is 12.
            (unbounded % 8) * (7 - unbounded % 8),
            # A negative power at s = 0 and s = 1.
            _window(s) + 2 ** ((s - 2) // 4),
            # A division by zero in the branch not taken at unbacked = 0.
            torch.sym_min(torch.sym_ite(unbacked > 0, s // unbacked, 2 * s), 64),
            # Largest at 1 (40), above the interval bound (30), which wins.
            (s % 2 + 1) * (60 // (s + 2)),
        ):
            self.assertEqual(
                eval_upper_bound(size, EnumerationBudget(64 * 1024)),
                int(bound_sympy(size.node.expr, shape_env.var_to_range).upper),
            )

    def test_budget_limits_combinations_across_sizes(self) -> None:
        shape_env = ShapeEnv()
        h = _ranged_symint(shape_env, "h", 4, 2, 16)
        w = _ranged_symint(shape_env, "w", 5, 2, 16)
        t = _ranged_symint(shape_env, "t", 4, 2, 10)
        budget = EnumerationBudget(300)

        # 17 x 17 = 289 combinations fit, and the same size again costs nothing,
        # which leaves exactly enough for the 11 combinations of the next size.
        for _ in range(2):
            self.assertEqual(eval_upper_bound(_window(h) * _window(w), budget), 64)
        self.assertEqual(eval_upper_bound(_window(t), budget), 8)
        # 17 more do not fit, so this size keeps the interval bound.
        size = _window(h)
        self.assertEqual(
            eval_upper_bound(size, budget),
            int(bound_sympy(size.node.expr, shape_env.var_to_range).upper),
        )

    def test_budget_charges_combinations_evaluated(self) -> None:
        shape_env = ShapeEnv()
        large = _ranged_symint(shape_env, "large", 4, 2, 1000)
        h = _ranged_symint(shape_env, "h", 4, 2, 16)
        budget = EnumerationBudget(1001)

        # 1001 combinations fit, but the first one reaches the interval bound, so
        # only it is charged and the next size still fits.
        self.assertEqual(eval_upper_bound(large // 2, budget), 500)
        self.assertEqual(eval_upper_bound(_window(h), budget), 8)

    def test_one_budget_covers_the_whole_pass(self) -> None:
        shape_env = ShapeEnv()
        h = _ranged_symint(shape_env, "h", 4, 2, 16)
        w = _ranged_symint(shape_env, "w", 5, 2, 16)
        sym_shape_eval_pass = ConstraintBasedSymShapeEvalPass(enumeration_budget=17)

        # 17 combinations fit the first size only, even though the second one is
        # in a submodule. The second run starts with the other size, which fits
        # only because every run gets a new budget.
        for first, second in ((h, w), (w, h)):
            graph_modules = []
            specs = []
            for symbol in (first, second):
                graph = torch.fx.Graph()
                spec = TensorSpec(torch.float32, torch.Size([_window(symbol)]))
                graph.placeholder("x").meta["spec"] = spec
                graph.output(None)
                graph_modules.append(torch.fx.GraphModule(torch.nn.Module(), graph))
                specs.append(spec)
            graph_modules[0].add_module("submodule", graph_modules[1])
            sym_shape_eval_pass(graph_modules[0])
            interval = bound_sympy(_window(second).node.expr, shape_env.var_to_range)
            self.assertEqual(specs[0].shape, [8])
            self.assertEqual(specs[1].shape, [int(interval.upper)])

    def test_memory_planning_uses_exact_window_size(self) -> None:
        class Windows(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = x.shape[1]
                x = torch.nn.functional.pad(x, (0, 0, 0, (8 - h % 8) % 8))
                return x.view(x.shape[0], x.shape[1] // 8, -1, x.shape[2]) * 2

        model = Windows()
        h = torch.export.Dim("h", min=1, max=16) * 4

        def plan(enumeration_budget: int) -> Tuple[ExecutorchProgramManager, int, int]:
            program = to_edge(
                export(model, (torch.randn(1, 20, 4),), dynamic_shapes=({1: h},))
            ).to_executorch(
                ExecutorchBackendConfig(
                    sym_shape_eval_pass=ConstraintBasedSymShapeEvalPass(
                        enumeration_budget=enumeration_budget
                    )
                )
            )
            graph = program.exported_program().graph_module.graph
            result = graph.output_node().args[0][0]
            size = result.meta["val"].shape[2]
            interval = bound_sympy(size.node.expr, size.node.shape_env.var_to_range)
            return program, result.meta["spec"].shape[2], int(interval.upper)

        program, planned, interval = plan(64 * 1024)
        self.assertGreater(interval, 8)
        self.assertEqual(planned, 8)
        # 4 is below the minimum the ShapeEnv keeps for the symbol.
        runtime = _load_for_executorch_from_buffer(program.buffer)
        for size in (4, 64):
            x = torch.randn(1, size, 4)
            torch.testing.assert_close(runtime.forward([x])[0], model(x))

        # A budget of 0 keeps the interval bound.
        _, planned, interval = plan(0)
        self.assertEqual(planned, interval)


class TestViewPlanning(unittest.TestCase):
    def _assert_loads(
        self,
        model: torch.nn.Module,
        example: Tuple[torch.Tensor, ...],
        dynamic_shapes: Tuple[Dict[int, Any], ...],
        config: ExecutorchBackendConfig,
        inputs: List[Tuple[torch.Tensor, ...]],
    ) -> List[torch.fx.Node]:
        program = to_edge(
            export(model, example, dynamic_shapes=dynamic_shapes)
        ).to_executorch(config)

        views = [
            node
            for node in program.exported_program().graph_module.graph.nodes
            if node.op == "call_function" and node.target == memory.view
        ]
        # Each dim of the first view is bounded on its own, so it is planned larger
        # than the tensor it points into, which must make room for every view.
        base = views[0].args[0].meta["spec"]
        self.assertGreater(views[0].meta["spec"].nbytes(), base.nbytes())
        for view in views:
            self.assertGreaterEqual(base.allocated_memory, view.meta["spec"].nbytes())

        runtime = _load_for_executorch_from_buffer(program.buffer)
        for args in inputs:
            torch.testing.assert_close(
                runtime.forward(list(args))[0], model(*args), rtol=1e-4, atol=1e-4
            )
        return views

    def test_view_planned_larger_than_base_loads(self) -> None:
        class PadThenSplit(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = x.shape[1]
                x = torch.nn.functional.pad(x, (0, 0, 0, (8 - h % 8) % 8))
                # These run in place, so their results live in the product's memory.
                x = torch.softmax(torch.softmax(x * 2, -1), -1)
                windows = x.view(x.shape[0], x.shape[1] // 8, -1, x.shape[2])
                return windows.sum(-1) + x.view(-1).sum()

        h = torch.export.Dim("h", min=1, max=16) * 4
        # With interval bounds, the windows view's window dim is bounded by 71.
        views = self._assert_loads(
            PadThenSplit(),
            (torch.randn(1, 20, 4),),
            ({1: h},),
            ExecutorchBackendConfig(
                reinplace_extra_ops=frozenset({exir_ops.edge.aten._softmax.default}),
                sym_shape_eval_pass=ConstraintBasedSymShapeEvalPass(
                    enumeration_budget=0
                ),
            ),
            [(torch.randn(1, 4, 4),), (torch.randn(1, 64, 4),)],
        )
        self.assertEqual(len(views), 2)
        self.assertIsNotNone(views[0].args[0].meta["spec"].storage_base)

    def test_view_over_enumeration_cap_loads(self) -> None:
        class SplitThenMerge(torch.nn.Module):
            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                h = x.shape[0]
                padded = h + (8 - h % 8) % 8
                windows = x.new_ones(padded // (padded // 8), y.shape[0], 4)
                return windows.view(-1, 4).sum(0)

        h = torch.export.Dim("h", min=1, max=32)
        w = torch.export.Dim("w", min=1, max=32)
        # The base's window dim is enumerated to 8, but the view's merged dim has
        # too many combinations and keeps the interval bound.
        self._assert_loads(
            SplitThenMerge(),
            (torch.randn(20, 4), torch.randn(12, 4)),
            ({0: 4 * h}, {0: 4 * w}),
            ExecutorchBackendConfig(),
            [
                (torch.randn(4, 4), torch.randn(4, 4)),
                (torch.randn(128, 4), torch.randn(128, 4)),
            ],
        )

    def test_reserves_room_up_the_storage_chain(self) -> None:
        root = TensorSpec.from_tensor(torch.empty(48, dtype=torch.uint8))
        storage = TensorSpec.from_tensor(torch.empty(32, dtype=torch.uint8))
        storage.storage_base = root
        storage.storage_base_offset = 16
        base = TensorSpec.from_tensor(torch.empty(16, dtype=torch.uint8))
        base.storage_base = storage
        base.storage_base_offset = 16
        view = _ViewSpec(base, [16])
        view.shape = [64]

        graph = Graph()
        node = graph.call_function(memory.view, (graph.placeholder("base"), [64]))
        node.meta["spec"] = view
        graph.output(())
        _reserve_memory_for_views(GraphModule({}, graph))

        self.assertEqual(base.allocated_memory, 64)
        self.assertEqual(storage.allocated_memory, 16 + 64)
        self.assertEqual(root.allocated_memory, 16 + 16 + 64)
