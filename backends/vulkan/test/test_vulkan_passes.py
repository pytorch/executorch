import dataclasses
import operator
import unittest
from itertools import product
from operator import getitem
from typing import List, Optional, Tuple

import executorch.backends.vulkan.patterns as vk_patterns
import torch

from executorch.backends.vulkan._passes.conv1d_as_conv2d import Conv1dAsConv2dPass
from executorch.backends.vulkan._passes.fuse_patterns import FusePatternsPass
from executorch.backends.vulkan._passes.remove_redundant_ops import (
    FoldForceFp16CastsPass,
    RemoveRedundantOpsTransform,
)
from executorch.backends.vulkan._passes.replace_instance_norm import (
    ReplaceInstanceNormPass,
)
from executorch.backends.vulkan.op_registry import (
    can_rewrite_batch_norm_as_group_norm,
    unwrap_identity_repeat,
)
from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner
from executorch.backends.vulkan.patterns.conv2d_with_epilogue import activation_of
from executorch.backends.vulkan.patterns.swiglu import find_swiglu_pattern
from executorch.backends.vulkan.serialization.vulkan_graph_schema import VkDataType
from executorch.backends.vulkan.serialization.vulkan_graph_serialize import (
    extract_vk_flatbuffer,
    flatbuffer_to_vk_graph,
)
from executorch.backends.vulkan.utils import get_constant_nodes

from executorch.exir import (
    EdgeCompileConfig,
    EdgeProgramManager,
    to_edge,
    to_edge_transform_and_lower,
)

from executorch.exir.backend.canonical_partitioners.config_partitioner import (
    format_target_name,
)
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.passes import SpecPropPass

from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
from torchao.quantization.pt2e.quantizer import Quantizer

###################
## Common Models ##
###################


class SingleLinearModule(torch.nn.Module):
    def __init__(self, K=256, N=128):
        super().__init__()
        self.K = K
        self.N = N
        self.linear = torch.nn.Linear(K, N, bias=False)

    def forward(self, x):
        return self.linear(x)

    def get_sample_inputs(self):
        sample_inputs = (torch.rand(size=(32, self.K), dtype=torch.float32),)
        return sample_inputs


class DynamicQparamsLinearModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("weights", torch.full((8, 16), 0x99, dtype=torch.uint8))
        self.register_buffer("sums", torch.full((1, 8), 32, dtype=torch.int32))
        self.register_buffer("scales", torch.ones((1, 8)))

    def forward(self, x):
        scales, zeros = torch.ops.torchao.choose_qparams_affine.default(
            x,
            "ASYMMETRIC",
            [1, 32],
            torch.int8,
            -128,
            127,
            1e-5,
            torch.float32,
            torch.int8,
        )
        return torch.ops.et_vk.linear_dq8ca_q4gsw.default(
            x,
            scales,
            zeros,
            self.weights,
            self.sums,
            self.scales,
            32,
        )


###########
## Tests ##
###########


def quantize_and_lower_module(
    model: torch.nn.Module,
    sample_inputs: Tuple[torch.Tensor],
    quantizer: Quantizer,
    dynamic_shapes=None,
) -> EdgeProgramManager:
    edge_compile_config = EdgeCompileConfig(
        _skip_dim_order=False,  # TODO(T182928844): Delegate dim order op to backend.
        _check_ir_validity=False,
    )

    program = torch.export.export(
        model, sample_inputs, dynamic_shapes=dynamic_shapes, strict=True
    ).module()

    program = prepare_pt2e(program, quantizer)  # pyre-ignore
    # Calibrate
    program(*sample_inputs)

    program = convert_pt2e(program)

    program = torch.export.export(program, sample_inputs, dynamic_shapes=dynamic_shapes)

    edge_program = to_edge(
        program,
        compile_config=edge_compile_config,
    )

    return edge_program


def get_target_canonical_name(node: torch.fx.Node) -> Optional[str]:
    if node.op != "call_function":
        return None
    node_name = format_target_name(node.target.__name__)  # pyre-ignore
    return node_name


def op_node_count(graph_module: torch.fx.GraphModule, canonical_op_name: str) -> int:
    count = 0
    for node in graph_module.graph.nodes:
        canonical_name = get_target_canonical_name(node)
        if canonical_name is not None and canonical_name == canonical_op_name:
            count += 1
    return count


def cast_count(graph_module: torch.fx.GraphModule) -> int:
    return op_node_count(graph_module, "_to_copy.default") + op_node_count(
        graph_module, "_to_dim_order_copy.default"
    )


class TestSwiGLUFusion(unittest.TestCase):
    def _fuse(self, model, inputs, dynamic_shapes=None):
        program = torch.export.export(model, inputs, dynamic_shapes=dynamic_shapes)
        edge = to_edge(
            program, compile_config=EdgeCompileConfig(_check_ir_validity=False)
        )
        ep = edge.exported_program()
        matches = [
            match
            for node in ep.graph_module.graph.nodes
            if (match := find_swiglu_pattern(node)) is not None
        ]
        for match in matches:
            self.assertTrue(set(match.input_nodes).isdisjoint(match.all_nodes))
        fuse_pass = FusePatternsPass()
        fuse_pass._exported_program = ep
        result = fuse_pass(ep.graph_module)
        result.graph_module.graph.lint()
        return result.graph_module

    def test_operand_order_and_broadcast(self):
        class Model(torch.nn.Module):
            def __init__(self, reverse_inner, reverse_outer):
                super().__init__()
                self.reverse_inner = reverse_inner
                self.reverse_outer = reverse_outer

            def forward(self, gate, up):
                sigmoid = torch.sigmoid(gate)
                silu = sigmoid * gate if self.reverse_inner else gate * sigmoid
                return up * silu if self.reverse_outer else silu * up

        for reverse_inner, reverse_outer, dtype, broadcast in product(
            (False, True), (False, True), (torch.float16, torch.float32), (False, True)
        ):
            with self.subTest(
                inner=reverse_inner,
                outer=reverse_outer,
                dtype=dtype,
                broadcast=broadcast,
            ):

                inputs = (
                    torch.randn(2, 7, 13, dtype=dtype),
                    torch.randn(13 if broadcast else (2, 7, 13), dtype=dtype),
                )
                model = Model(reverse_inner, reverse_outer)
                gm = self._fuse(model, inputs)
                self.assertEqual(op_node_count(gm, "swiglu.default"), 1)
                self.assertEqual(op_node_count(gm, "sigmoid.default"), 0)
                self.assertEqual(op_node_count(gm, "mul.Tensor"), 0)
                torch.testing.assert_close(
                    gm(*inputs)[0], model(*inputs), rtol=0, atol=0
                )

    def test_silu_and_dynamic_projection_order(self):
        class Model(torch.nn.Module):
            def forward(self, x, gate_weight, up_weight):
                gate = torch.nn.functional.linear(x, gate_weight)
                silu = torch.nn.functional.silu(gate)
                up = torch.nn.functional.linear(x, up_weight)
                return silu * up

        model = Model()
        inputs = (torch.randn(3, 16), torch.randn(13, 16), torch.randn(13, 16))
        gm = self._fuse(
            model, inputs, ({0: torch.export.Dim("tokens", min=1, max=255)}, None, None)
        )
        self.assertEqual(op_node_count(gm, "swiglu.default"), 1)
        for tokens in (1, 7, 255, 1):
            args = (torch.randn(tokens, 16), *inputs[1:])
            torch.testing.assert_close(gm(*args)[0], model(*args))

    def test_shared_intermediates_are_not_fused(self):
        class Model(torch.nn.Module):
            def __init__(self, shared_sigmoid):
                super().__init__()
                self.shared_sigmoid = shared_sigmoid

            def forward(self, gate, up):
                sigmoid = torch.sigmoid(gate)
                silu = gate * sigmoid
                return silu * up, sigmoid if self.shared_sigmoid else silu

        for shared_sigmoid in (False, True):

            inputs = (torch.randn(2, 13), torch.randn(2, 13))
            model = Model(shared_sigmoid)
            gm = self._fuse(model, inputs)
            self.assertEqual(op_node_count(gm, "swiglu.default"), 0)
            torch.testing.assert_close(gm(*inputs), model(*inputs))

    def test_different_sigmoid_input_is_not_fused(self):
        class Model(torch.nn.Module):
            def forward(self, gate, up):
                return (gate * torch.sigmoid(up)) * up

        inputs = (torch.randn(2, 13), torch.randn(2, 13))
        self.assertEqual(
            op_node_count(self._fuse(Model(), inputs), "swiglu.default"), 0
        )

    def test_mixed_precision_is_not_fused(self):
        class Model(torch.nn.Module):
            def forward(self, gate, up):
                return (gate * torch.sigmoid(gate)) * up

        inputs = (torch.randn(2, 13, dtype=torch.float16), torch.randn(2, 13))
        self.assertEqual(
            op_node_count(self._fuse(Model(), inputs), "swiglu.default"), 0
        )


def run_conv1d_as_conv2d(
    model: torch.nn.Module,
    sample_inputs: Tuple[torch.Tensor],
    dynamic_shapes=None,
) -> torch.fx.GraphModule:
    """Exports `model` to edge and runs Conv1dAsConv2dPass over it."""
    program = torch.export.export(
        model, sample_inputs, dynamic_shapes=dynamic_shapes, strict=True
    )
    edge_program = to_edge(
        program,
        compile_config=EdgeCompileConfig(
            _skip_dim_order=False, _check_ir_validity=False
        ),
    )
    exported = edge_program.exported_program()

    conv_pass = Conv1dAsConv2dPass()
    conv_pass._exported_program = exported
    return conv_pass(exported.graph_module).graph_module


def export_to_edge(
    model: torch.nn.Module,
    sample_inputs: Tuple[torch.Tensor, ...],
    dynamic_shapes=None,
) -> torch.export.ExportedProgram:
    program = torch.export.export(
        model, sample_inputs, dynamic_shapes=dynamic_shapes, strict=True
    )
    return to_edge(
        program,
        compile_config=EdgeCompileConfig(
            _skip_dim_order=False, _check_ir_validity=False
        ),
    ).exported_program()


def batch_norm_no_stats_nodes(
    graph_module: torch.fx.GraphModule,
) -> List[torch.fx.Node]:
    return [
        node
        for node in graph_module.graph.nodes
        if node.target == exir_ops.edge.aten._native_batch_norm_legit.no_stats
    ]


def lower_to_vulkan(
    model: torch.nn.Module,
    sample_inputs: Tuple[torch.Tensor, ...],
    **partitioner_kwargs,
) -> EdgeProgramManager:
    return to_edge_transform_and_lower(
        torch.export.export(model, sample_inputs, strict=True),
        compile_config=EdgeCompileConfig(_skip_dim_order=False),
        partitioner=[VulkanPartitioner(**partitioner_kwargs)],
    )


def vulkan_delegate_graphs(edge_program: EdgeProgramManager) -> List:
    """The serialized VkGraph of every Vulkan delegate in the program."""
    graph_module = edge_program.exported_program().graph_module
    return [
        flatbuffer_to_vk_graph(extract_vk_flatbuffer(module.processed_bytes))
        for _, module in graph_module.named_children()
        if hasattr(module, "processed_bytes")
    ]


def conv_input_ranks(graph_module: torch.fx.GraphModule) -> List[int]:
    """The rank of the input to every convolution in the graph."""
    ranks = []
    for node in graph_module.graph.nodes:
        if get_target_canonical_name(node) == "convolution.default":
            ranks.append(len(node.args[0].meta["val"].shape))
    return ranks


class TestFoldForceFp16Casts(unittest.TestCase):
    def _graph_and_cast(self, model, inputs):
        gm = SpecPropPass()(export_to_edge(model, inputs).graph_module).graph_module
        casts = [
            node
            for node in gm.graph.nodes
            if node.target
            in {
                exir_ops.edge.aten._to_copy.default,
                exir_ops.edge.dim_order_ops._to_dim_order_copy.default,
            }
        ]
        self.assertEqual(len(casts), 1)
        return gm, casts[0]

    def test_fp32_producer_returned_as_output_is_preserved(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                y = torch.relu(x)
                return y.half(), y

        gm, cast = self._graph_and_cast(Model(), (torch.randn(3),))
        producer = cast.args[0]
        result = FoldForceFp16CastsPass().call(gm)
        self.assertFalse(result.modified)
        self.assertIn(cast, gm.graph.nodes)
        self.assertEqual(producer.meta["spec"].scalar_type, torch.float32)

    def test_internal_fp32_to_fp16_cast_is_folded(self):
        # The producer runs as fp16 under force_fp16 either way, so retyping it
        # is safe even when it has other internal users.
        class Model(torch.nn.Module):
            def __init__(self, shared):
                super().__init__()
                self.shared = shared

            def forward(self, x):
                y = torch.relu(x)
                h = y.half()
                return (h + y.half(),) if self.shared else (h + h,)

        for shared in (False, True):
            with self.subTest(shared=shared):
                model = Model(shared)
                gm = SpecPropPass()(
                    export_to_edge(model, (torch.randn(3),)).graph_module
                ).graph_module
                result = FoldForceFp16CastsPass().call(gm)
                self.assertTrue(result.modified)
                self.assertEqual(cast_count(gm), 0)
                gm.graph.lint()

    def test_chained_casts_are_folded(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                y = torch.relu(x).half().float()
                return (y + y,)

        gm = SpecPropPass()(
            export_to_edge(Model(), (torch.randn(3),)).graph_module
        ).graph_module
        self.assertEqual(cast_count(gm), 2)
        FoldForceFp16CastsPass().call(gm)
        self.assertEqual(cast_count(gm), 0)
        gm.graph.lint()

    def test_exclusive_fp16_output_cast_is_folded(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return (torch.relu(x).half(),)

        gm, cast = self._graph_and_cast(Model(), (torch.randn(3),))
        producer = cast.args[0]
        result = FoldForceFp16CastsPass().call(gm)
        self.assertTrue(result.modified)
        self.assertNotIn(cast, gm.graph.nodes)
        self.assertEqual(producer.meta["spec"].scalar_type, torch.float16)
        output = next(node for node in gm.graph.nodes if node.op == "output")
        self.assertIs(output.args[0][0], producer)
        gm.graph.lint()

    def test_fp16_to_fp32_cast_is_folded(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return (torch.relu(x.float()),)

        gm, cast = self._graph_and_cast(Model(), (torch.randn(3).half(),))
        producer = cast.args[0]
        result = FoldForceFp16CastsPass().call(gm)
        self.assertTrue(result.modified)
        self.assertNotIn(cast, gm.graph.nodes)
        self.assertEqual(producer.meta["spec"].scalar_type, torch.float16)
        gm.graph.lint()

    def test_graph_io_casts_are_preserved(self):
        class Model(torch.nn.Module):
            def __init__(self, dtype):
                super().__init__()
                self.dtype = dtype

            def forward(self, x):
                return (x.to(self.dtype),)

        for in_dtype, out_dtype in (
            (torch.float16, torch.float32),
            (torch.float32, torch.float16),
        ):
            with self.subTest(in_dtype=in_dtype, out_dtype=out_dtype):
                gm, cast = self._graph_and_cast(
                    Model(out_dtype), (torch.randn(3).to(in_dtype),)
                )
                result = FoldForceFp16CastsPass().call(gm)
                self.assertFalse(result.modified)
                self.assertIn(cast, gm.graph.nodes)
                self.assertEqual(cast.args[0].meta["spec"].scalar_type, in_dtype)

    def test_fp16_to_fp32_output_cast_keeps_only_output_use(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                a = x.float()
                return a * 2.0, a

        gm, cast = self._graph_and_cast(Model(), (torch.randn(3).half(),))
        result = FoldForceFp16CastsPass().call(gm)
        self.assertTrue(result.modified)
        self.assertEqual([user.op for user in cast.users], ["output"])
        (mul,) = [
            node
            for node in gm.graph.nodes
            if node.target == exir_ops.edge.aten.mul.Tensor
        ]
        self.assertIs(mul.args[0], cast.args[0])
        gm.graph.lint()

    def test_force_fp16_lowering_keeps_io_staging_dtypes(self):
        # Staging dtypes are recorded at lowering time, so this does not depend
        # on the GPU's fp16 support.
        class HalfOfInput(torch.nn.Module):
            def forward(self, x):
                h = x.half()
                return (h + h,)

        class FloatOfInput(torch.nn.Module):
            def forward(self, x):
                a = x.float()
                return a * 2.0, a

        class ConvAndHalf(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(8, 8, 3, 1, 1)

            def forward(self, x):
                y = self.conv(x.float())
                return y, y.half()

        vk_dtype = {
            torch.float16: VkDataType.FLOAT16,
            torch.float32: VkDataType.FLOAT32,
        }
        for model, x in (
            (HalfOfInput(), torch.randn(1, 8, 6, 6)),
            (FloatOfInput(), torch.randn(1, 8, 6, 6).half()),
            (ConvAndHalf(), torch.randn(1, 8, 6, 6).half()),
        ):
            with self.subTest(type(model).__name__):
                model.eval()
                (graph,) = vulkan_delegate_graphs(
                    lower_to_vulkan(model, (x,), compile_options={"force_fp16": True})
                )
                self.assertEqual(
                    [
                        graph.values[i].value.staging_datatype
                        for i in graph.input_ids + graph.output_ids
                    ],
                    [vk_dtype[t.dtype] for t in (x, *model(x))],
                )

    def test_force_fp16_lowering_drops_casts(self):
        class HalfIO(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(8, 8, 3, 1, 1)

            def forward(self, x):
                return torch.relu(self.conv(x.float())).half()

        class HalfOfConstant(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("scale", torch.rand(1, 8, 1, 1))

            def forward(self, x):
                return x * self.scale.half()

        class Chained(torch.nn.Module):
            def forward(self, x):
                y = torch.relu(x).half().float()
                return y + y

        for model, x in (
            (HalfIO(), torch.randn(1, 8, 6, 6).half()),
            (HalfOfConstant(), torch.randn(1, 8, 6, 6).half()),
            (Chained(), torch.randn(1, 8, 6, 6)),
        ):
            with self.subTest(type(model).__name__):
                (graph,) = vulkan_delegate_graphs(
                    lower_to_vulkan(
                        model.eval(), (x,), compile_options={"force_fp16": True}
                    )
                )
                op_names = [op.name for op in graph.chain]
                self.assertFalse(
                    any("_to_copy" in n or "_to_dim_order_copy" in n for n in op_names),
                    op_names,
                )


class ResidualConvModule(torch.nn.Module):
    """conv(x) combined with a residual, as selected by `variant`."""

    def __init__(self, variant: str, activation=None):
        super().__init__()
        self.variant = variant
        self.activation = activation
        conv = torch.nn.ConvTranspose2d if variant == "transposed" else torch.nn.Conv2d
        self.conv = conv(16, 16, kernel_size=3, padding=1)
        self.scale = torch.nn.Parameter(torch.randn(1, 16, 1, 1))
        self.residual = torch.nn.Parameter(torch.randn(1, 16, 12, 12))

    def forward(self, x, other):
        y = self.conv(x)
        if self.variant == "scaled":
            out = y + x * self.scale
        elif self.variant == "input_scaled":
            out = y + x * other
        elif self.variant in ("swapped", "transposed"):
            out = x + y
        elif self.variant == "sub_swapped":
            out = x - y
        elif self.variant == "mul":
            out = x * y
        elif self.variant == "self":
            out = y + y
        elif self.variant == "param_residual":
            out = y + self.residual
        elif self.variant == "param_scaled":
            out = y + self.residual * self.scale
        elif self.variant == "broadcast":
            out = y + other
        elif self.variant == "shared":
            return y + x, y
        else:
            out = torch.sub(y, x, alpha=0.5)
        return out if self.activation is None else self.activation(out)


class TestConv2dEpilogueFusion(unittest.TestCase):
    def _lowered_ops(self, model, inputs, **partitioner_kwargs):
        graphs = vulkan_delegate_graphs(
            lower_to_vulkan(model.eval(), inputs, **partitioner_kwargs)
        )
        return [op.name for graph in graphs for op in graph.chain]

    def _op_names(self, model, other_sizes=(1, 16, 12, 12)):
        inputs = (torch.randn(1, 16, 12, 12), torch.randn(other_sizes))
        return self._lowered_ops(model, inputs)

    def _conv_activation_ops(self, activation, **partitioner_kwargs):
        model = torch.nn.Sequential(
            torch.nn.Conv2d(16, 16, kernel_size=3, padding=1), activation
        )
        inputs = (torch.randn(1, 16, 12, 12),)
        return self._lowered_ops(model, inputs, **partitioner_kwargs)

    def test_fused(self):
        for variant, activation, other_sizes in (
            ("scaled", None, (1, 16, 12, 12)),
            ("swapped", torch.nn.ReLU(), (1, 16, 12, 12)),
            ("sub", torch.nn.Hardtanh(-1.0, 2.0), (1, 16, 12, 12)),
            ("scaled", torch.nn.LeakyReLU(0.2), (1, 16, 12, 12)),
            ("transposed", torch.nn.ReLU(), (1, 16, 12, 12)),
            ("mul", torch.nn.ReLU(), (1, 16, 12, 12)),
        ):
            with self.subTest(variant=variant, activation=activation):
                ops = self._op_names(
                    ResidualConvModule(variant, activation), other_sizes
                )
                self.assertEqual(ops.count("et_vk.conv2d.with_epilogue"), 1)
                self.assertEqual(ops.count("aten.convolution.default"), 0)
                self.assertFalse(
                    any(
                        op.startswith(("aten.add", "aten.sub", "aten.mul"))
                        for op in ops
                    )
                )
                self.assertFalse(any("relu" in op or "hardtanh" in op for op in ops))

    def test_activation_fused_without_residual(self):
        for activation in (
            torch.nn.ReLU(),
            torch.nn.ReLU6(),
            torch.nn.Hardtanh(-1.0, 2.0),
            torch.nn.LeakyReLU(0.2),
        ):
            with self.subTest(activation=activation):
                ops = self._conv_activation_ops(activation)
                self.assertEqual(ops.count("et_vk.conv2d.with_epilogue"), 1)
                self.assertEqual(ops.count("aten.convolution.default"), 0)
                self.assertEqual(ops.count("et_vk.conv_with_clamp.default"), 0)
                self.assertFalse(any("relu" in op or "hardtanh" in op for op in ops))

    def test_conv1d_activation_uses_conv_with_clamp(self):
        model = torch.nn.Sequential(
            torch.nn.Conv1d(16, 16, kernel_size=3, padding=1, groups=16),
            torch.nn.ReLU(),
        )
        ops = self._lowered_ops(model, (torch.randn(1, 16, 12),))
        self.assertEqual(ops.count("et_vk.conv_with_clamp.default"), 1)
        self.assertEqual(ops.count("et_vk.conv2d.with_epilogue"), 0)

    def test_skip_fusion_patterns(self):
        options = {"skip_fusion_patterns": {"conv2d_with_epilogue"}}
        ops = self._conv_activation_ops(torch.nn.ReLU(), compile_options=options)
        self.assertEqual(ops.count("et_vk.conv_with_clamp.default"), 1)
        self.assertEqual(ops.count("et_vk.conv2d.with_epilogue"), 0)

    def test_skip_fusion_patterns_rejects_invalid_values(self):
        for value in ("conv2d_with_epilogue", {"no_such_pattern"}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                VulkanPartitioner(compile_options={"skip_fusion_patterns": value})

    def test_conv_exceeding_texture_limits_stays_unfused(self):
        model = torch.nn.Sequential(
            torch.nn.Conv2d(16, 16, kernel_size=1), torch.nn.ReLU()
        )
        ops = self._lowered_ops(model, (torch.randn(1, 16, 1, 16385),))
        self.assertEqual(ops.count("et_vk.conv2d.with_epilogue"), 0)
        self.assertEqual(ops.count("aten.convolution.default"), 0)

    def test_activation_parameters(self):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        bound = graph.placeholder("bound")
        for target, args, expected in (
            (exir_ops.edge.aten.hardtanh.default, (x, 0.0), ("clamp", 0.0, 1.0)),
            (
                exir_ops.edge.aten.clamp.default,
                (x, None, 6.0),
                ("clamp", float("-inf"), 6.0),
            ),
            (exir_ops.edge.aten.clamp.default, (x, bound), None),
        ):
            with self.subTest(target=target, args=args):
                node = graph.call_function(target, args)
                self.assertEqual(activation_of(node), expected)

    def test_quantized_conv_activation_uses_q8ta(self):
        from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
            get_symmetric_quantization_config,
            XNNPACKQuantizer,
        )

        model = torch.nn.Sequential(
            torch.nn.Conv2d(16, 16, kernel_size=3, padding=1), torch.nn.ReLU()
        )
        quantizer = XNNPACKQuantizer()
        quantizer.set_global(get_symmetric_quantization_config(is_per_channel=True))
        edge_program = quantize_and_lower_module(
            model.eval(), (torch.randn(1, 16, 12, 12),), quantizer
        )
        ep = edge_program.exported_program()
        # The conv and relu the quantized pattern replaces must not match again.
        self.assertEqual(
            vk_patterns.replace_all_fusable_subgraphs(ep, ep.graph_module), 1
        )
        self.assertEqual(op_node_count(ep.graph_module, "q8ta_conv2d.default"), 1)

    def test_constant_residual_fuses_scaled_residual(self):
        ops = self._op_names(ResidualConvModule("param_scaled"))
        self.assertEqual(ops.count("et_vk.conv2d.with_epilogue"), 1)
        self.assertEqual(ops.count("aten.mul.Tensor"), 1)
        self.assertEqual(ops.count("aten.add.Tensor"), 0)

    def test_skipped_replacement_is_not_counted(self):
        inputs = (torch.randn(1, 16, 12, 12), torch.randn(1, 16, 12, 12))
        ep = export_to_edge(ResidualConvModule("param_residual"), inputs)
        self.assertEqual(
            vk_patterns.replace_all_fusable_subgraphs(ep, ep.graph_module), 0
        )
        self.assertEqual(op_node_count(ep.graph_module, "convolution.default"), 1)

    def test_input_scale_stays_unfused(self):
        ops = self._op_names(ResidualConvModule("input_scaled"), (1, 16, 1, 1))
        self.assertEqual(ops.count("et_vk.conv2d.with_epilogue"), 1)
        self.assertEqual(ops.count("aten.mul.Tensor"), 1)

    def test_not_fused(self):
        for variant, other_sizes in (
            ("sub_swapped", (1, 16, 12, 12)),
            ("broadcast", (1, 16, 1, 1)),
            ("shared", (1, 16, 12, 12)),
            ("self", (1, 16, 12, 12)),
            ("param_residual", (1, 16, 12, 12)),
        ):
            with self.subTest(variant=variant):
                ops = self._op_names(ResidualConvModule(variant), other_sizes)
                self.assertEqual(ops.count("et_vk.conv2d.with_epilogue"), 0)
                self.assertEqual(ops.count("aten.convolution.default"), 1)


class TestVulkanPasses(unittest.TestCase):
    def test_embedding_q4gsw_reference_supports_per_row_scales(self):
        import executorch.backends.vulkan.custom_ops_lib  # noqa: F401

        vocab_size = 3
        embed_dim = 32
        unpacked = (
            torch.arange(vocab_size * embed_dim, dtype=torch.int8)
            .reshape(vocab_size, embed_dim)
            .remainder(16)
            .sub(8)
        )
        packed = ((unpacked[:, 1::2] + 8) << 4) | (unpacked[:, 0::2] + 8)
        packed = packed.to(torch.uint8)
        scales = torch.tensor([0.25, 0.5, 0.75], dtype=torch.float32)
        indices = torch.tensor([[2, 0], [1, 2]], dtype=torch.long)

        output = torch.ops.et_vk.embedding_q4gsw.default(
            packed, scales, embed_dim, indices, True
        )
        expected_weight = unpacked.float() * scales.unsqueeze(1)
        expected = torch.nn.functional.embedding(indices, expected_weight)

        self.assertEqual(tuple(output.shape), (2, 2, embed_dim))
        self.assertTrue(torch.equal(output, expected))

    def test_embedding_q4gsw_reference_supports_groupwise_scales(self):
        import executorch.backends.vulkan.custom_ops_lib  # noqa: F401

        vocab_size = 3
        embed_dim = 32
        group_size = 8
        unpacked = (
            torch.arange(vocab_size * embed_dim, dtype=torch.int8)
            .reshape(vocab_size, embed_dim)
            .remainder(16)
            .sub(8)
        )
        packed = ((unpacked[:, 1::2] + 8) << 4) | (unpacked[:, 0::2] + 8)
        packed = packed.to(torch.uint8)
        scales = torch.arange(1, 13, dtype=torch.float32).reshape(vocab_size, 4)
        indices = torch.tensor([2, 0, 1], dtype=torch.long)

        output = torch.ops.et_vk.embedding_q4gsw.default(
            packed, scales, group_size, indices, True
        )
        expected_weight = (
            unpacked.reshape(vocab_size, 4, group_size).float() * scales.unsqueeze(-1)
        ).reshape(vocab_size, embed_dim)
        expected = torch.nn.functional.embedding(indices, expected_weight)

        self.assertEqual(tuple(output.shape), (3, embed_dim))
        self.assertTrue(torch.equal(output, expected))

    def test_embedding_q4gsw_reference_rejects_invalid_scale_shape(self):
        import executorch.backends.vulkan.custom_ops_lib  # noqa: F401

        packed = torch.zeros((3, 16), dtype=torch.uint8)
        indices = torch.tensor([0], dtype=torch.long)

        with self.assertRaisesRegex(ValueError, "weight_scales"):
            torch.ops.et_vk.embedding_q4gsw.default(
                packed,
                torch.ones(4, dtype=torch.float32),
                8,
                indices,
                True,
            )

    def test_fuse_quantized_embedding_with_per_row_scales(self):
        import executorch.backends.vulkan.custom_ops_lib  # noqa: F401

        vocab_size = 64
        embed_dim = 128

        class PerRowQuantizedEmbedding(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "weight",
                    torch.zeros((vocab_size, embed_dim // 2), dtype=torch.uint8),
                )
                self.register_buffer(
                    "scales", torch.ones(vocab_size, dtype=torch.float32)
                )

            def forward(self, indices):
                return torch.ops.quantized_decomposed.embedding_4bit.dtype(
                    self.weight,
                    self.scales,
                    None,
                    -8,
                    7,
                    indices,
                    dtype=torch.float32,
                )

        model = PerRowQuantizedEmbedding()
        sample_inputs = (torch.tensor([[0, 1, 2]], dtype=torch.long),)
        program = torch.export.export(model, sample_inputs, strict=True)
        edge_program = to_edge(
            program,
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )
        ep = edge_program._edge_programs["forward"]
        fuse_pass = FusePatternsPass()
        fuse_pass._exported_program = ep

        result = fuse_pass.call(ep.graph_module)

        self.assertTrue(result.modified)
        self.assertEqual(op_node_count(ep.graph_module, "embedding_q4gsw.default"), 1)
        fused_node = next(
            node
            for node in ep.graph.nodes
            if get_target_canonical_name(node) == "embedding_q4gsw.default"
        )
        self.assertEqual(fused_node.args[2], embed_dim)
        self.assertEqual(tuple(fused_node.args[1].meta["val"].shape), (vocab_size,))

    def test_fuse_quantized_embedding_keeps_output_dtype(self):
        """embedding_q4gsw takes the model dtype as output_dtype, so both
        embedding fusions produce it directly, without a cast node, whatever
        the dtype of the scales.
        """
        import executorch.backends.vulkan.custom_ops_lib  # noqa: F401

        vocab_size = 64
        embed_dim = 128
        group_size = 32

        class Embedding4bit(torch.nn.Module):
            def __init__(self, model_dtype, scales_dtype):
                super().__init__()
                self.model_dtype = model_dtype
                self.register_buffer(
                    "weight",
                    torch.randint(
                        0, 256, (vocab_size, embed_dim // 2), dtype=torch.uint8
                    ),
                )
                self.register_buffer(
                    "scales", (torch.rand(vocab_size) * 0.1 + 0.01).to(scales_dtype)
                )

            def forward(self, indices):
                return torch.ops.quantized_decomposed.embedding_4bit.dtype(
                    self.weight,
                    self.scales,
                    None,
                    -8,
                    7,
                    indices,
                    dtype=self.model_dtype,
                )

        class TorchAOEmbedding(torch.nn.Module):
            def __init__(self, model_dtype, scales_dtype):
                super().__init__()
                self.model_dtype = model_dtype
                self.register_buffer(
                    "weight",
                    torch.randint(-8, 8, (vocab_size, embed_dim), dtype=torch.int8),
                )
                self.register_buffer(
                    "scales",
                    (torch.rand(vocab_size, embed_dim // group_size) * 0.1 + 0.01).to(
                        scales_dtype
                    ),
                )

            def forward(self, indices):
                weight = torch.ops.torchao.dequantize_affine(
                    self.weight,
                    [1, group_size],
                    self.scales,
                    None,
                    torch.int8,
                    -8,
                    7,
                    output_dtype=self.model_dtype,
                )
                return torch.nn.functional.embedding(indices, weight)

        sample_inputs = (torch.tensor([[0, 1, 2]], dtype=torch.long),)
        dtypes = (torch.float16, torch.float32)
        for module_cls, model_dtype, scales_dtype in product(
            (Embedding4bit, TorchAOEmbedding), dtypes, dtypes
        ):
            with self.subTest(
                pattern=module_cls.__name__,
                model_dtype=model_dtype,
                scales_dtype=scales_dtype,
            ):
                torch.manual_seed(0)
                program = torch.export.export(
                    module_cls(model_dtype, scales_dtype),
                    sample_inputs,
                    strict=True,
                )
                edge_program = to_edge(
                    program,
                    compile_config=EdgeCompileConfig(_check_ir_validity=False),
                )
                ep = edge_program._edge_programs["forward"]
                ref = ep.module()(*sample_inputs)
                fuse_pass = FusePatternsPass()
                fuse_pass._exported_program = ep

                fuse_pass.call(ep.graph_module)

                gm = ep.graph_module
                fused = [
                    n
                    for n in gm.graph.nodes
                    if get_target_canonical_name(n) == "embedding_q4gsw.default"
                ]
                self.assertEqual(len(fused), 1)
                self.assertEqual(fused[0].args[5], model_dtype)
                self.assertEqual(fused[0].meta["val"].dtype, model_dtype)
                self.assertEqual(op_node_count(gm, "_to_dim_order_copy.default"), 0)
                out = ep.module()(*sample_inputs)
                self.assertEqual(out.dtype, model_dtype)
                self.assertTrue(
                    torch.allclose(out.float(), ref.float(), atol=1e-3, rtol=1e-3)
                )

    def test_fuse_quantized_linear_keeps_bias_dtype(self):
        """The fused quantized linears pad the bias to a multiple of 4 but keep
        its stored dtype: the runtime converts it to the dtype the shader reads
        while prepacking. An fp32 bias that an fp16 model casts in forward is
        traced back to its fp32 placeholder, so it reaches the fused op as fp32.
        """
        import executorch.backends.vulkan.custom_ops_lib  # noqa: F401
        from executorch.backends.vulkan.patterns.quantized_linear import (
            get_param_tensor,
        )
        from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
            get_symmetric_quantization_config,
            XNNPACKQuantizer,
        )
        from torchao.quantization.granularity import PerGroup
        from torchao.quantization.quant_api import (
            Int8DynamicActivationIntxWeightConfig,
            IntxWeightOnlyConfig,
            quantize_,
        )
        from torchao.utils import unwrap_tensor_subclass

        in_features = 64

        class Fp32BiasLinear(torch.nn.Module):
            def __init__(self, out_features):
                super().__init__()
                self.linear = torch.nn.Linear(in_features, out_features)

            def forward(self, x):
                return torch.nn.functional.linear(
                    x, self.linear.weight, self.linear.bias.to(x.dtype)
                )

        def torchao_program(config, out_features):
            model = Fp32BiasLinear(out_features).eval().half()
            quantize_(model, config)
            model.linear.bias = torch.nn.Parameter(model.linear.bias.float())
            unwrap_tensor_subclass(model)
            sample_inputs = (torch.randn(6, in_features, dtype=torch.float16),)
            program = torch.export.export(model, sample_inputs, strict=True)
            edge_program = to_edge(
                program,
                compile_config=EdgeCompileConfig(_check_ir_validity=False),
            )
            return edge_program._edge_programs["forward"], sample_inputs

        def pt2e_program(output_quantized, out_features):
            model = torch.nn.Sequential(torch.nn.Linear(in_features, out_features))
            sample_inputs = (torch.randn(6, in_features),)
            config = get_symmetric_quantization_config(
                is_per_channel=True, is_dynamic=False
            )
            if not output_quantized:
                # Selects linear_q8ta_q8csw instead of q8ta_linear.
                config = dataclasses.replace(config, output_activation=None)
            quantizer = XNNPACKQuantizer()
            quantizer.set_global(config)
            edge_program = quantize_and_lower_module(
                model.eval(), sample_inputs, quantizer
            )
            return edge_program._edge_programs["forward"], sample_inputs

        q4gsw = IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=PerGroup(32))
        dq8ca = Int8DynamicActivationIntxWeightConfig(
            weight_dtype=torch.int4, weight_granularity=PerGroup(32)
        )
        # (op, out_features, make_program). linear_q4gsw only matches a multiple
        # of 4 output channels; the others pad the bias when it is not.
        cases = [
            ("linear_q4gsw", 32, lambda n: torchao_program(q4gsw, n)),
            ("linear_dq8ca_q4gsw", 32, lambda n: torchao_program(dq8ca, n)),
            ("linear_dq8ca_q4gsw", 30, lambda n: torchao_program(dq8ca, n)),
            ("linear_q8ta_q8csw", 32, lambda n: pt2e_program(False, n)),
            ("linear_q8ta_q8csw", 30, lambda n: pt2e_program(False, n)),
            ("q8ta_linear", 32, lambda n: pt2e_program(True, n)),
            ("q8ta_linear", 30, lambda n: pt2e_program(True, n)),
        ]
        for op_name, out_features, make_program in cases:
            with self.subTest(op=op_name, out_features=out_features):
                torch.manual_seed(0)
                ep, sample_inputs = make_program(out_features)
                ref = ep.module()(*sample_inputs)
                bias_dtype = torch.float32

                fuse_pass = FusePatternsPass()
                fuse_pass._exported_program = ep
                fuse_pass.call(ep.graph_module)

                fused = [
                    n
                    for n in ep.graph_module.graph.nodes
                    if get_target_canonical_name(n) == f"{op_name}.default"
                ]
                self.assertEqual(len(fused), 1)
                bias_idx = [a.name for a in fused[0].target._schema.arguments].index(
                    "bias"
                )
                bias_node = fused[0].args[bias_idx]
                bias = get_param_tensor(ep, bias_node)
                self.assertEqual(bias.dtype, bias_dtype)
                self.assertEqual(tuple(bias.shape), (32,))
                self.assertEqual(tuple(bias_node.meta["val"].shape), (32,))
                self.assertEqual(bias_node.meta["val"].dtype, bias_dtype)
                self.assertTrue(torch.all(bias[out_features:] == 0))

                if op_name == "linear_q8ta_q8csw":
                    # Its fusion passes the int8 quantized input as x, which
                    # the reference op does not dequantize.
                    continue
                out = ep.module()(*sample_inputs)
                self.assertEqual(out.dtype, ref.dtype)
                self.assertTrue(
                    torch.allclose(out.float(), ref.float(), atol=5e-2, rtol=5e-2)
                )

    def test_quantized_linear_ops_keep_fp16_activation_dtype(self):
        import executorch.backends.vulkan.custom_ops_lib  # noqa: F401

        torch.manual_seed(0)
        out_channels, in_channels, group_size = 8, 64, 32
        packed = torch.randint(
            0, 256, (out_channels, in_channels // 2), dtype=torch.uint8
        )
        q4_scales = torch.rand(in_channels // group_size, out_channels) * 0.1 + 0.01
        q8_weights = torch.randint(
            -127, 128, (out_channels, in_channels), dtype=torch.int8
        )
        q8_scales = torch.rand(out_channels) * 0.01 + 0.001
        bias = torch.randn(out_channels)
        x = torch.randn(3, in_channels)
        zero = torch.zeros(1)

        def calls(x, scales_dtype):
            q4 = q4_scales.to(scales_dtype)
            q8 = q8_scales.to(scales_dtype)
            b = bias.to(scales_dtype)
            return {
                "linear_q4gsw": lambda: torch.ops.et_vk.linear_q4gsw(
                    x, packed, q4, group_size, b
                ),
                "linear_dq8ca_q4gsw": lambda: torch.ops.et_vk.linear_dq8ca_q4gsw(
                    x, zero, zero, packed, zero, q4, group_size, b
                ),
                "linear_q8ta_q8csw": lambda: torch.ops.et_vk.linear_q8ta_q8csw(
                    x, 1.0, 0, q8_weights, zero, q8, b
                ),
            }

        refs = {name: call() for name, call in calls(x, torch.float32).items()}
        for scales_dtype in (torch.float16, torch.float32):
            for name, call in calls(x.half(), scales_dtype).items():
                with self.subTest(op=name, scales_dtype=scales_dtype):
                    out = call()
                    self.assertEqual(out.dtype, torch.float16)
                    self.assertTrue(
                        torch.allclose(out.float(), refs[name], atol=1e-2, rtol=1e-2)
                    )

    def test_conv1d_as_conv2d_rewrites_eligible_conv(self):
        # Output equality cannot show this: an unrewritten conv1d computes the
        # same numbers. What distinguishes the two is the rank the convolution
        # is asked to work at, so that is what is asserted.
        class Conv1dModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv1d(32, 128, kernel_size=3, padding=1)

            def forward(self, x):
                return self.conv(x)

        gm = run_conv1d_as_conv2d(Conv1dModule(), (torch.randn(1, 32, 64),))

        self.assertEqual(conv_input_ranks(gm), [4])
        # Two views: one lifting the input to 4-D, one lowering the output back.
        self.assertEqual(op_node_count(gm, "view_copy.default"), 2)

    def test_conv1d_as_conv2d_rejects_shared_weight(self):
        # The rewrite reshapes the weight in place. A second consumer would go
        # on reading a tensor that has silently become rank 4, so a shared
        # weight has to be left alone.
        class SharedWeightModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(128, 32, 3))

            def forward(self, x, y):
                return (
                    torch.nn.functional.conv1d(x, self.weight, padding=1),
                    torch.nn.functional.conv1d(y, self.weight, padding=1),
                )

        gm = run_conv1d_as_conv2d(
            SharedWeightModule(), (torch.randn(1, 32, 64), torch.randn(1, 32, 64))
        )

        self.assertEqual(conv_input_ranks(gm), [3, 3])
        self.assertEqual(op_node_count(gm, "view_copy.default"), 0)

    def test_conv1d_as_conv2d_rejects_symbolic_batch(self):
        # A batch free to vary at runtime is not a batch of 1, whatever value it
        # was traced with, and conv2d refuses batched input. The guard is on the
        # dimension being a plain integer rather than on its traced value, so
        # that a comparison never decides this from the hint alone.
        #
        # Traced at 2 because export specializes a size-1 dimension: the batch
        # has to be genuinely symbolic here for the graph to be the one the
        # guard exists for.
        class Conv1dModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv1d(32, 128, kernel_size=3, padding=1)

            def forward(self, x):
                return self.conv(x)

        gm = run_conv1d_as_conv2d(
            Conv1dModule(),
            (torch.randn(2, 32, 64),),
            dynamic_shapes={"x": {0: torch.export.Dim.AUTO}},
        )

        self.assertEqual(conv_input_ranks(gm), [3])
        self.assertEqual(op_node_count(gm, "view_copy.default"), 0)

    def test_conv1d_as_conv2d_rewrites_transposed_conv(self):
        # There is no transposed conv1d shader, so the rewrite is what makes
        # these delegable at all. Stride, padding and output_padding must carry
        # over to the width dim of the conv2d transposed.
        class ConvTranspose1dModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.ConvTranspose1d(
                    16, 8, kernel_size=10, stride=5, padding=3, output_padding=1
                )

            def forward(self, x):
                return self.conv(x)

        model = ConvTranspose1dModule().eval()
        sample_inputs = (torch.randn(1, 16, 20),)
        eager_ref = model(*sample_inputs)

        program = torch.export.export(model, sample_inputs, strict=True)
        exported = to_edge(
            program,
            compile_config=EdgeCompileConfig(
                _skip_dim_order=False, _check_ir_validity=False
            ),
        ).exported_program()
        conv_pass = Conv1dAsConv2dPass()
        conv_pass._exported_program = exported
        gm = conv_pass(exported.graph_module).graph_module

        self.assertEqual(conv_input_ranks(gm), [4])
        out = exported.module()(*sample_inputs)
        self.assertEqual(out.shape, eager_ref.shape)
        self.assertTrue(torch.allclose(out, eager_ref, atol=1e-5, rtol=1e-5))

    def test_transposed_conv1d_partitioning(self):
        # Delegated exactly when the rewrite applies; otherwise left on CPU, as
        # there is no 1-D shader to fall back to.
        from executorch.backends.vulkan.partitioner.vulkan_partitioner import (
            VulkanPartitioner,
        )
        from executorch.exir import to_edge_transform_and_lower

        def delegates(model, inputs, dynamic_shapes=None):
            program = torch.export.export(
                model.eval(), inputs, dynamic_shapes=dynamic_shapes, strict=True
            )
            edge = to_edge_transform_and_lower(
                program,
                partitioner=[VulkanPartitioner()],
                compile_config=EdgeCompileConfig(_check_ir_validity=False),
            )
            return sum(
                "executorch_call_delegate" in str(n.target)
                for n in edge.exported_program().graph.nodes
            )

        x = torch.randn(1, 16, 20)
        self.assertEqual(
            delegates(torch.nn.ConvTranspose1d(16, 8, 4, stride=2), (x,)), 1
        )
        self.assertEqual(
            delegates(torch.nn.ConvTranspose1d(16, 8, 4, stride=2, groups=2), (x,)), 0
        )
        self.assertEqual(
            delegates(
                torch.nn.ConvTranspose1d(16, 8, 4, stride=2),
                (torch.randn(2, 16, 20),),
                dynamic_shapes=({0: torch.export.Dim.AUTO},),
            ),
            0,
        )

    def test_fuse_torchao_quantized_embedding(self):
        """A torchao-dialect 4-bit weight-only quantized embedding
        (torchao.dequantize_affine -> aten.embedding) should fuse into a single
        et_vk.embedding_q4gsw.default node, with the dequant_affine and embedding
        nodes removed.
        """
        import executorch.backends.vulkan.custom_ops_lib  # noqa: registers et_vk ops
        from torchao.quantization.granularity import PerGroup
        from torchao.quantization.quant_api import IntxWeightOnlyConfig, quantize_
        from torchao.utils import unwrap_tensor_subclass

        vocab_size = 64
        embed_dim = 128
        group_size = 32

        class EmbModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = torch.nn.Embedding(vocab_size, embed_dim)

            def forward(self, x):
                return self.emb(x)

        model = EmbModule()
        quantize_(
            model,
            IntxWeightOnlyConfig(
                weight_dtype=torch.int4, granularity=PerGroup(group_size)
            ),
            filter_fn=lambda mod, fqn: isinstance(mod, torch.nn.Embedding),
        )
        unwrap_tensor_subclass(model)

        sample_inputs = (torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64),)
        # Eager reference output of the quantized embedding, before any fusion.
        eager_ref = model(*sample_inputs)

        program = torch.export.export(model, sample_inputs, strict=True)
        edge_program = to_edge(
            program,
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )

        ep = edge_program._edge_programs["forward"]
        fuse_pass = FusePatternsPass()
        fuse_pass._exported_program = ep
        result = fuse_pass.call(ep.graph_module)

        self.assertTrue(result.modified)

        gm = ep.graph_module

        self.assertEqual(op_node_count(gm, "embedding_q4gsw.default"), 1)
        self.assertEqual(op_node_count(gm, "dequantize_affine.default"), 0)
        self.assertEqual(op_node_count(gm, "embedding.default"), 0)

        # Verify the fused op carries the expected args:
        # (weight, scales, group_size, indices, is_linear_weight)
        fused_node = next(
            n
            for n in gm.graph.nodes
            if get_target_canonical_name(n) == "embedding_q4gsw.default"
        )
        self.assertEqual(fused_node.args[2], group_size)
        # The weight is always packed in the LINEAR-weight q4gsw layout so a tied
        # embedding/LM-head weight is supported, so is_linear_weight is True.
        self.assertTrue(fused_node.args[4])

        # The weight placeholder is repacked from unpacked int8 [vocab, embed_dim]
        # to linear-convention 4-bit packed uint8. embed_dim % 32 == 0 means
        # embed_dim / 2 is a multiple of 16, so the linear packing's mult-of-8
        # inner-dim padding is inert and the packed inner dim stays embed_dim / 2.
        weight_node = fused_node.args[0]
        self.assertEqual(weight_node.meta["val"].dtype, torch.uint8)
        self.assertEqual(
            tuple(weight_node.meta["val"].shape), (vocab_size, embed_dim // 2)
        )

        # Numerically verify the fused op (via its CompositeExplicitAutograd
        # reference impl) reproduces the eager quantized embedding output. This
        # exercises the repacked weight + scale layout end-to-end against an
        # independently-computed reference.
        from executorch.backends.transforms.utils import get_param_tensor

        packed_weight = get_param_tensor(ep, weight_node)
        scales_tensor = get_param_tensor(ep, fused_node.args[1])
        fused_out = torch.ops.et_vk.embedding_q4gsw.default(
            packed_weight,
            scales_tensor,
            group_size,
            sample_inputs[0],
            True,
        )
        self.assertTrue(torch.allclose(fused_out, eager_ref, atol=1e-3, rtol=1e-3))

    def test_fuse_aten_rms_norm(self):
        """F.rms_norm and nn.RMSNorm decompose to pow -> mean(dim=[ndim - 1]) ->
        add.Scalar -> rsqrt -> mul -> mul, which must fuse into et_vk.rms_norm
        like the hand-written x * rsqrt(mean(x * x, -1) + eps) * w form. In
        fp16 the decomposition casts x and the weight up and the product back
        down; the fused op takes the fp16 tensors and the constant weight.
        """
        import executorch.backends.vulkan.custom_ops_lib  # noqa: registers et_vk ops

        class FunctionalRmsNorm(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.rand(64) + 0.5)

            def forward(self, x):
                return torch.nn.functional.rms_norm(x, (64,), self.weight, 1e-6)

        for dtype, model_cls, shape in product(
            (torch.float32, torch.float16),
            (FunctionalRmsNorm, lambda: torch.nn.RMSNorm(64, eps=1e-6)),
            ((6, 64), (2, 6, 64)),
        ):
            model = model_cls().to(dtype).eval()
            with self.subTest(dtype=dtype, model=type(model).__name__, shape=shape):
                sample_inputs = (torch.randn(shape, dtype=dtype),)
                eager_ref = model(*sample_inputs)

                program = torch.export.export(model, sample_inputs, strict=True)
                edge_program = to_edge(
                    program,
                    compile_config=EdgeCompileConfig(_check_ir_validity=False),
                )
                ep = edge_program._edge_programs["forward"]
                fuse_pass = FusePatternsPass()
                fuse_pass._exported_program = ep
                result = fuse_pass.call(ep.graph_module)

                self.assertTrue(result.modified)
                gm = ep.graph_module
                self.assertEqual(op_node_count(gm, "rms_norm.default"), 1)
                self.assertEqual(op_node_count(gm, "mean.dim"), 0)
                self.assertEqual(op_node_count(gm, "rsqrt.default"), 0)
                self.assertEqual(cast_count(gm), 0)
                (rms_norm,) = [
                    n
                    for n in gm.graph.nodes
                    if get_target_canonical_name(n) == "rms_norm.default"
                ]
                self.assertEqual(rms_norm.args[0].op, "placeholder")
                self.assertIn(rms_norm.args[1], get_constant_nodes(ep))

                fused_out = ep.module()(*sample_inputs)
                self.assertEqual(fused_out.dtype, dtype)
                tol = 1e-5 if dtype == torch.float32 else 1e-3
                self.assertTrue(
                    torch.allclose(fused_out, eager_ref, atol=tol, rtol=tol)
                )

    def test_lower_aten_rms_norm(self):
        """nn.RMSNorm lowers to a single delegate running one et_vk.rms_norm
        whose weight is serialized as a constant, which the runtime requires.
        """
        hidden = 64

        class LlamaRmsNorm(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.rand(hidden) + 0.5)

            def forward(self, x):
                xf = x.float()
                norm = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
                return norm.type_as(x) * self.weight

        for dtype, model in product(
            (torch.float32, torch.float16),
            (torch.nn.RMSNorm(hidden, eps=1e-6), LlamaRmsNorm()),
        ):
            with self.subTest(dtype=dtype, model=type(model).__name__):
                x = torch.randn(2, 6, hidden, dtype=dtype)
                edge = lower_to_vulkan(model.to(dtype).eval(), (x,))
                self.assertEqual(
                    [
                        get_target_canonical_name(n)
                        for n in edge.exported_program().graph.nodes
                        if n.op == "call_function" and n.target is not getitem
                    ],
                    ["executorch_call_delegate"],
                )
                (graph,) = vulkan_delegate_graphs(edge)
                self.assertEqual(
                    [op.name for op in graph.chain], ["et_vk.rms_norm.default"]
                )
                weight = graph.values[graph.chain[0].args[1]].value
                self.assertGreaterEqual(weight.constant_id, 0)

    def test_rms_norm_with_non_constant_weight_is_not_fused(self):
        """et_vk.rms_norm prepacks its weight, so a weight that is computed or a
        graph input must stay unfused; fusing it aborted at delegate init in
        prepack_standard. The partition must not claim add.Scalar either, which
        has no Vulkan implementation outside the fused op.
        """
        hidden = 64
        rms_norm = torch.nn.functional.rms_norm

        class ComputedWeight(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.rand(hidden) * 0.1)

            def forward(self, x):
                return rms_norm(x, (hidden,), 1.0 + self.weight, 1e-6)

        class InputWeight(torch.nn.Module):
            def forward(self, x, weight):
                return rms_norm(x, (hidden,), weight, 1e-6)

        class ChainedWeightless(torch.nn.Module):
            def forward(self, x):
                return rms_norm(rms_norm(x, (hidden,)), (hidden,))

        for dtype, (model, extra_inputs) in product(
            (torch.float32, torch.float16),
            (
                (ComputedWeight(), ()),
                (InputWeight(), (torch.rand(hidden),)),
                (ChainedWeightless(), ()),
            ),
        ):
            with self.subTest(dtype=dtype, model=type(model).__name__):
                inputs = tuple(
                    t.to(dtype) for t in (torch.randn(2, 6, hidden), *extra_inputs)
                )
                edge = lower_to_vulkan(model.to(dtype).eval(), inputs)
                op_names = [
                    op.name
                    for graph in vulkan_delegate_graphs(edge)
                    for op in graph.chain
                ]
                self.assertNotIn("et_vk.rms_norm.default", op_names)
                self.assertNotIn("aten.add.Scalar", op_names)

    def test_rms_norm_with_scaled_eps_is_not_fused(self):
        """add computes self + alpha * other, so a non-unit alpha must not be
        dropped from eps.
        """

        class ScaledEps(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.rand(64) + 0.5)

            def forward(self, x):
                ms = torch.add(x.pow(2).mean(-1, keepdim=True), 1e-2, alpha=4)
                return x * torch.rsqrt(ms) * self.weight

        model = ScaledEps().eval()
        ep = to_edge(
            torch.export.export(model, (torch.randn(2, 6, 64),), strict=True),
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )._edge_programs["forward"]
        fuse_pass = FusePatternsPass()
        fuse_pass._exported_program = ep
        fuse_pass.call(ep.graph_module)
        self.assertEqual(op_node_count(ep.graph_module, "rms_norm.default"), 0)

    def test_fuse_8da4w_linear_keeps_following_reshape(self):
        """A reshape after a dynamically quantized linear that is not the view
        restoring a decomposed N-D linear's leading dims must stay in the graph:
        the fused et_vk.linear_dq8ca_q4gsw replaces the pattern's output node and
        produces input.shape[:-1] + [N], not the reshaped shape.
        """
        import executorch.backends.vulkan.custom_ops_lib  # noqa: registers et_vk ops
        from torchao.quantization.granularity import PerGroup
        from torchao.quantization.quant_api import (
            Int8DynamicActivationIntxWeightConfig,
            quantize_,
        )
        from torchao.utils import unwrap_tensor_subclass

        class LinearReshapeAdd(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(64, 32, bias=False)
                self.register_buffer("pos", torch.randn(3, 32))

            def forward(self, x):
                # [6, 64] -> [6, 32] -> [2, 3, 32], then broadcast over dim 0
                return self.linear(x).view(2, 3, 32) + self.pos

        model = LinearReshapeAdd().eval()
        quantize_(
            model,
            Int8DynamicActivationIntxWeightConfig(
                weight_dtype=torch.int4, weight_granularity=PerGroup(32)
            ),
        )
        unwrap_tensor_subclass(model)

        sample_inputs = (torch.randn(6, 64),)
        eager_ref = model(*sample_inputs)

        program = torch.export.export(model, sample_inputs, strict=True)
        edge_program = to_edge(
            program,
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )
        ep = edge_program._edge_programs["forward"]
        fuse_pass = FusePatternsPass()
        fuse_pass._exported_program = ep
        result = fuse_pass.call(ep.graph_module)

        self.assertTrue(result.modified)
        gm = ep.graph_module
        self.assertEqual(op_node_count(gm, "linear_dq8ca_q4gsw.default"), 1)
        # The reshape to [2, 3, 32] is still there, after the fused linear.
        self.assertEqual(op_node_count(gm, "view_copy.default"), 1)

        fused_out = ep.module()(*sample_inputs)
        self.assertEqual(tuple(fused_out.shape), (2, 3, 32))
        self.assertTrue(torch.allclose(fused_out, eager_ref, atol=1e-2, rtol=1e-2))

    def test_fuse_q4gsw_linear_keeps_preceding_reshape(self):
        """A reshape before a weight-only quantized linear that changes the last
        dim (merging attention heads) must stay in the graph: the fused
        et_vk.linear_q4gsw contracts its input's last dim, so skipping the view
        hands it [S, H, D] instead of [S, H * D].
        """
        import executorch.backends.vulkan.custom_ops_lib  # noqa: registers et_vk ops
        from torchao.quantization.granularity import PerGroup
        from torchao.quantization.quant_api import IntxWeightOnlyConfig, quantize_
        from torchao.utils import unwrap_tensor_subclass

        class MergeHeadsLinear(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(64, 32, bias=False)

            def forward(self, x):
                # [4, 6, 16] -> [6, 4, 16] -> [6, 64] -> [6, 32]
                return self.linear(x.transpose(0, 1).contiguous().view(-1, 64))

        model = MergeHeadsLinear().eval()
        quantize_(
            model,
            IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=PerGroup(32)),
        )
        unwrap_tensor_subclass(model)

        sample_inputs = (torch.randn(4, 6, 16),)
        eager_ref = model(*sample_inputs)

        program = torch.export.export(model, sample_inputs, strict=True)
        edge_program = to_edge(
            program,
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )
        ep = edge_program._edge_programs["forward"]
        fuse_pass = FusePatternsPass()
        fuse_pass._exported_program = ep
        result = fuse_pass.call(ep.graph_module)

        self.assertTrue(result.modified)
        gm = ep.graph_module
        self.assertEqual(op_node_count(gm, "linear_q4gsw.default"), 1)
        # The head-merging reshape to [6, 64] is still there, before the linear.
        self.assertEqual(op_node_count(gm, "view_copy.default"), 1)

        fused_out = ep.module()(*sample_inputs)
        self.assertEqual(tuple(fused_out.shape), (6, 32))
        self.assertTrue(torch.allclose(fused_out, eager_ref, atol=1e-3, rtol=1e-3))

    def test_fuse_q4gsw_linear_with_shared_weight(self):
        """A weight-only quantized linear called twice (one weight, two linears)
        must fuse both calls with the same group size: the weight is packed on
        the first match, so the second one cannot derive the group size from the
        packed tensor's shape.
        """
        import executorch.backends.vulkan.custom_ops_lib  # noqa: registers et_vk ops
        from torchao.quantization.granularity import PerGroup
        from torchao.quantization.quant_api import IntxWeightOnlyConfig, quantize_
        from torchao.utils import unwrap_tensor_subclass

        class TwiceLinear(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(64, 64, bias=False)

            def forward(self, x):
                return self.linear(torch.relu(self.linear(x)))

        model = TwiceLinear().eval()
        quantize_(
            model,
            IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=PerGroup(32)),
        )
        unwrap_tensor_subclass(model)

        sample_inputs = (torch.randn(3, 64),)
        eager_ref = model(*sample_inputs)

        program = torch.export.export(model, sample_inputs, strict=True)
        edge_program = to_edge(
            program,
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )
        ep = edge_program._edge_programs["forward"]
        fuse_pass = FusePatternsPass()
        fuse_pass._exported_program = ep
        result = fuse_pass.call(ep.graph_module)

        self.assertTrue(result.modified)
        gm = ep.graph_module
        fused = [
            n
            for n in gm.graph.nodes
            if get_target_canonical_name(n) == "linear_q4gsw.default"
        ]
        self.assertEqual(len(fused), 2)
        self.assertEqual(fused[0].args[1], fused[1].args[1])
        self.assertEqual([n.args[3] for n in fused], [32, 32])

        fused_out = ep.module()(*sample_inputs)
        self.assertTrue(torch.allclose(fused_out, eager_ref, atol=1e-3, rtol=1e-3))

    def test_rms_norm_fuses_only_a_shared_weight_vector(self):
        """The fused et_vk.rms_norm scales every row by one [D] weight, so a
        per-row weight ([rows, D]) must stay unfused."""

        class RmsNorm(torch.nn.Module):
            def __init__(self, weight_shape):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(weight_shape))

            def forward(self, x):
                rstd = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-6)
                return x * rstd * self.weight

        for weight_shape, input_shape, expected in (
            ((16,), (4, 16), 1),
            ((4, 16), (4, 16), 0),
            ((1,), (), 0),
        ):
            with self.subTest(weight_shape=weight_shape, input_shape=input_shape):
                model = RmsNorm(weight_shape).eval()
                sample_inputs = (torch.randn(input_shape),)
                eager_ref = model(*sample_inputs)
                ep = export_to_edge(model, sample_inputs)
                fuse_pass = FusePatternsPass()
                fuse_pass._exported_program = ep
                fuse_pass.call(ep.graph_module)
                self.assertEqual(
                    op_node_count(ep.graph_module, "rms_norm.default"), expected
                )
                if expected == 0:
                    torch.testing.assert_close(ep.module()(*sample_inputs), eager_ref)

    def test_torchao_quantized_embedding_rejects_bad_embed_dim(self):
        """A torchao 4-bit quantized embedding whose embed_dim is not a multiple
        of 32 must NOT fuse: the runtime shader asserts embed_dim % 32 == 0
        (VK_CHECK in EmbeddingQ4gsw.cpp), so the matcher's input-validation guard
        rejects it and the op falls back to CPU rather than producing an op the
        runtime would abort on. embed_dim=48 is divisible by group_size=16 (so the
        group-size, zero_point, and qmin/qmax guards all pass) but 48 % 32 != 0.
        """
        import executorch.backends.vulkan.custom_ops_lib  # noqa: registers et_vk ops
        from torchao.quantization.granularity import PerGroup
        from torchao.quantization.quant_api import IntxWeightOnlyConfig, quantize_
        from torchao.utils import unwrap_tensor_subclass

        vocab_size = 64
        embed_dim = 48  # not a multiple of 32
        group_size = 16

        class EmbModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = torch.nn.Embedding(vocab_size, embed_dim)

            def forward(self, x):
                return self.emb(x)

        model = EmbModule()
        quantize_(
            model,
            IntxWeightOnlyConfig(
                weight_dtype=torch.int4, granularity=PerGroup(group_size)
            ),
            filter_fn=lambda mod, fqn: isinstance(mod, torch.nn.Embedding),
        )
        unwrap_tensor_subclass(model)

        sample_inputs = (torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64),)

        program = torch.export.export(model, sample_inputs, strict=True)
        edge_program = to_edge(
            program,
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )

        ep = edge_program._edge_programs["forward"]
        fuse_pass = FusePatternsPass()
        fuse_pass._exported_program = ep
        fuse_pass.call(ep.graph_module)

        gm = ep.graph_module

        # The guard rejected the match: no fused op, and the original
        # aten.embedding lookup remains for the CPU fallback path.
        self.assertEqual(op_node_count(gm, "embedding_q4gsw.default"), 0)
        self.assertEqual(op_node_count(gm, "embedding.default"), 1)

    def test_fuse_torchao_quantized_embedding_shared_weight(self):
        """A single torchao-quantized embedding weight shared by multiple
        aten.embedding call sites (two dequantize_affine -> embedding chains over
        the same weight placeholder) must fuse into two et_vk.embedding_q4gsw
        nodes that reference the SAME repacked weight, and the weight must only be
        repacked once (regression test: repacking the shared state-dict entry
        twice would corrupt it, halving its width on the second pass).
        """
        import executorch.backends.vulkan.custom_ops_lib  # noqa: registers et_vk ops
        from executorch.backends.transforms.utils import get_param_tensor
        from torchao.quantization.granularity import PerGroup
        from torchao.quantization.quant_api import IntxWeightOnlyConfig, quantize_
        from torchao.utils import unwrap_tensor_subclass

        vocab_size = 64
        embed_dim = 128
        group_size = 32

        class TwoLookupEmbModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = torch.nn.Embedding(vocab_size, embed_dim)

            def forward(self, x, y):
                # Two lookups into the same embedding table.
                return self.emb(x) + self.emb(y)

        model = TwoLookupEmbModule()
        quantize_(
            model,
            IntxWeightOnlyConfig(
                weight_dtype=torch.int4, granularity=PerGroup(group_size)
            ),
            filter_fn=lambda mod, fqn: isinstance(mod, torch.nn.Embedding),
        )
        unwrap_tensor_subclass(model)

        sample_inputs = (
            torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64),
            torch.tensor([5, 6, 7, 8, 9], dtype=torch.int64),
        )
        eager_ref = model(*sample_inputs)

        program = torch.export.export(model, sample_inputs, strict=True)
        edge_program = to_edge(
            program,
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )

        ep = edge_program._edge_programs["forward"]
        fuse_pass = FusePatternsPass()
        fuse_pass._exported_program = ep
        result = fuse_pass.call(ep.graph_module)

        self.assertTrue(result.modified)

        gm = ep.graph_module

        # Both embedding call sites should fuse; neither dequant_affine nor
        # embedding nodes should remain.
        self.assertEqual(op_node_count(gm, "embedding_q4gsw.default"), 2)
        self.assertEqual(op_node_count(gm, "dequantize_affine.default"), 0)
        self.assertEqual(op_node_count(gm, "embedding.default"), 0)

        fused_nodes = [
            n
            for n in gm.graph.nodes
            if get_target_canonical_name(n) == "embedding_q4gsw.default"
        ]
        # Both fused nodes must reference the same (single) repacked weight.
        self.assertEqual(fused_nodes[0].args[0], fused_nodes[1].args[0])

        # Both fused nodes use the linear-weight q4gsw layout (is_linear_weight).
        self.assertTrue(fused_nodes[0].args[4])
        self.assertTrue(fused_nodes[1].args[4])

        # The shared weight must be repacked exactly once: linear-convention
        # 4-bit packed uint8. Since embed_dim % 32 == 0, embed_dim / 2 is a
        # multiple of 16 so the linear packing's inner-dim padding is inert and
        # the packed inner dim is embed_dim / 2. A double-pack would yield
        # [vocab, embed_dim / 4].
        weight_node = fused_nodes[0].args[0]
        packed_weight = get_param_tensor(ep, weight_node)
        self.assertEqual(packed_weight.dtype, torch.uint8)
        self.assertEqual(tuple(packed_weight.shape), (vocab_size, embed_dim // 2))

        # End-to-end numerical check against the eager reference.
        scales_tensor = get_param_tensor(ep, fused_nodes[0].args[1])
        emb_x = torch.ops.et_vk.embedding_q4gsw.default(
            packed_weight, scales_tensor, group_size, sample_inputs[0], True
        )
        emb_y = torch.ops.et_vk.embedding_q4gsw.default(
            packed_weight, scales_tensor, group_size, sample_inputs[1], True
        )
        self.assertTrue(torch.allclose(emb_x + emb_y, eager_ref, atol=1e-3, rtol=1e-3))

    def test_linear_q4gsw_reference_with_padded_scales_and_bias(self):
        """make_linear_q4gsw_op pads the weight scales and the bias to a multiple
        of 4 output channels, but not the packed weights. The reference
        implementation must still return the unpadded output.
        """
        import executorch.backends.vulkan.custom_ops_lib  # noqa: registers et_vk ops
        import torch.nn.functional as F
        from executorch.backends.vulkan.patterns.weight_packing_utils import (
            pack_4bit_weight_tensor,
        )

        torch.manual_seed(0)
        out_channels, in_channels, group_size = 6, 64, 32
        weight = torch.randint(-8, 8, (out_channels, in_channels), dtype=torch.int8)
        scales = torch.rand(out_channels, in_channels // group_size) + 0.5
        bias = torch.randn(out_channels)
        x = torch.randn(2, in_channels)
        dq_weight = weight.float() * scales.repeat_interleave(group_size, dim=1)
        expected = F.linear(x, dq_weight, bias)

        out = torch.ops.et_vk.linear_q4gsw.default(
            x,
            pack_4bit_weight_tensor(weight),
            F.pad(scales.t(), (0, 2)),
            group_size,
            F.pad(bias, (0, 2)),
        )
        self.assertEqual(out.shape, expected.shape)
        self.assertTrue(torch.allclose(out, expected, atol=1e-4, rtol=1e-4))

    def test_choose_qparams_linear_consumer_gate(self):
        from executorch.backends.vulkan.patterns.quantized_linear import (
            mark_choose_qparams_for_linear,
        )

        for alternate_use in (
            "none",
            "scale_output",
            "zero_output",
            "quantize",
            "other_input",
            "wrong_slot",
            "tuple_output",
        ):
            with self.subTest(alternate_use=alternate_use):
                graph = torch.fx.Graph()
                x = graph.placeholder("x")
                other = graph.placeholder("other")
                weights = graph.placeholder("weights")
                sums = graph.placeholder("sums")
                weight_scales = graph.placeholder("weight_scales")
                choose = graph.call_function(
                    exir_ops.edge.torchao.choose_qparams_affine.default,
                    (x, "ASYMMETRIC", [1, 32], torch.int8),
                )
                scales = graph.call_function(operator.getitem, (choose, 0))
                zeros = graph.call_function(operator.getitem, (choose, 1))
                linear = graph.call_function(
                    exir_ops.edge.et_vk.linear_dq8ca_q4gsw.default,
                    (x, scales, zeros, weights, sums, weight_scales, 32, None),
                )
                outputs = [linear]
                if alternate_use == "scale_output":
                    outputs.append(scales)
                elif alternate_use == "zero_output":
                    outputs.append(zeros)
                elif alternate_use == "quantize":
                    outputs.append(
                        graph.call_function(
                            exir_ops.edge.torchao.quantize_affine.default,
                            (x, [1, 32], scales, zeros, torch.int8, -128, 127),
                        )
                    )
                elif alternate_use == "other_input":
                    outputs.append(
                        graph.call_function(
                            exir_ops.edge.et_vk.linear_dq8ca_q4gsw.default,
                            (
                                other,
                                scales,
                                zeros,
                                weights,
                                sums,
                                weight_scales,
                                32,
                                None,
                            ),
                        )
                    )
                elif alternate_use == "wrong_slot":
                    outputs.append(
                        graph.call_function(
                            exir_ops.edge.et_vk.linear_dq8ca_q4gsw.default,
                            (x, zeros, scales, weights, sums, weight_scales, 32, None),
                        )
                    )
                elif alternate_use == "tuple_output":
                    outputs.append(choose)
                graph.output(tuple(outputs))
                gm = torch.fx.GraphModule({}, graph)
                self.assertEqual(
                    mark_choose_qparams_for_linear(gm), int(alternate_use == "none")
                )
                self.assertEqual(
                    choose.target,
                    (
                        exir_ops.edge.et_vk.choose_qparams_affine_for_linear.default
                        if alternate_use == "none"
                        else exir_ops.edge.torchao.choose_qparams_affine.default
                    ),
                )

    def test_choose_qparams_linear_shared_consumers(self):
        from executorch.backends.vulkan.patterns.quantized_linear import (
            mark_choose_qparams_for_linear,
        )

        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        weights = graph.placeholder("weights")
        sums = graph.placeholder("sums")
        weight_scales = graph.placeholder("weight_scales")
        choose = graph.call_function(
            exir_ops.edge.torchao.choose_qparams_affine.default,
            (x, "ASYMMETRIC", [1, 32], torch.int8),
        )
        scales = graph.call_function(operator.getitem, (choose, 0))
        zeros = graph.call_function(operator.getitem, (choose, 1))
        outputs = tuple(
            graph.call_function(
                exir_ops.edge.et_vk.linear_dq8ca_q4gsw.default,
                (x, scales, zeros, weights, sums, weight_scales, 32, None),
            )
            for _ in range(2)
        )
        graph.output(outputs)
        gm = torch.fx.GraphModule({}, graph)
        self.assertEqual(mark_choose_qparams_for_linear(gm), 1)
        self.assertEqual(mark_choose_qparams_for_linear(gm), 0)
        graph.lint()

    def test_choose_qparams_linear_pass_dynamic_export(self):
        model = DynamicQparamsLinearModule()
        program = torch.export.export(
            model,
            (torch.randn(4, 32),),
            dynamic_shapes=({0: torch.export.Dim("rows", min=1, max=8)},),
        )
        ep = to_edge(
            program, compile_config=EdgeCompileConfig(_check_ir_validity=False)
        ).exported_program()
        fuse_pass = FusePatternsPass(skip_decode_activation_qparams=True)
        fuse_pass._exported_program = ep
        result = fuse_pass.call(ep.graph_module)
        self.assertTrue(result.modified)
        self.assertEqual(
            op_node_count(
                result.graph_module, "choose_qparams_affine_for_linear.default"
            ),
            1,
        )
        self.assertEqual(
            op_node_count(result.graph_module, "choose_qparams_affine.default"), 0
        )
        for rows in (8, 1, 4, 1, 8):
            x = torch.randn(rows, 32)
            torch.testing.assert_close(ep.module()(x), model(x))

    def test_choose_qparams_linear_default_pass_preserves_operator(self):
        program = torch.export.export(
            DynamicQparamsLinearModule(), (torch.randn(1, 32),)
        )
        ep = to_edge(
            program, compile_config=EdgeCompileConfig(_check_ir_validity=False)
        ).exported_program()
        fuse_pass = FusePatternsPass()
        fuse_pass._exported_program = ep
        result = fuse_pass.call(ep.graph_module)
        self.assertFalse(result.modified)
        self.assertEqual(
            op_node_count(result.graph_module, "choose_qparams_affine.default"), 1
        )
        self.assertEqual(
            op_node_count(
                result.graph_module, "choose_qparams_affine_for_linear.default"
            ),
            0,
        )

    def test_choose_qparams_linear_preprocess_requires_opt_in(self):
        from executorch.backends.vulkan.vulkan_preprocess import VulkanBackend
        from executorch.exir.backend.backend_details import CompileSpec

        for rows, enabled in product((1, 4), (None, False, True)):
            with self.subTest(rows=rows, enabled=enabled):
                program = torch.export.export(
                    DynamicQparamsLinearModule(), (torch.randn(rows, 32),)
                )
                ep = to_edge(
                    program,
                    compile_config=EdgeCompileConfig(_check_ir_validity=False),
                ).exported_program()
                compile_specs = (
                    []
                    if enabled is None
                    else [
                        CompileSpec(
                            "skip_decode_activation_qparams",
                            int(enabled).to_bytes(1, byteorder="little"),
                        )
                    ]
                )
                result = VulkanBackend.preprocess(ep, compile_specs)
                vk_graph = flatbuffer_to_vk_graph(
                    extract_vk_flatbuffer(result.processed_bytes)
                )
                operator_names = [call.name for call in vk_graph.chain]
                expected_choose = (
                    "et_vk.choose_qparams_affine_for_linear.default"
                    if enabled
                    else "torchao.choose_qparams_affine.default"
                )
                self.assertIn(expected_choose, operator_names)
                self.assertEqual(
                    "et_vk.choose_qparams_affine_for_linear.default" in operator_names,
                    bool(enabled),
                )
                self.assertIn("et_vk.linear_dq8ca_q4gsw.default", operator_names)

    def test_choose_qparams_linear_reference_dynamic_rows(self):
        for rows in (8, 1, 4, 1, 8):
            with self.subTest(rows=rows):
                x = torch.arange(rows * 32, dtype=torch.float32).reshape(rows, 32) / 16
                args = (
                    x,
                    "ASYMMETRIC",
                    [1, 32],
                    torch.int8,
                    -128,
                    127,
                    1e-5,
                    torch.float32,
                    torch.int8,
                )
                expected = torch.ops.torchao.choose_qparams_affine.default(*args)
                actual = torch.ops.et_vk.choose_qparams_affine_for_linear.default(*args)
                self.assertEqual(tuple(actual[0].shape), (rows,))
                for output, reference in zip(actual, expected):
                    torch.testing.assert_close(output, reference)
                self.assertEqual(actual[1].dtype, torch.int8)

    def test_register_param_mutation(self):
        """utils.register_param_mutation is a storage-keyed idempotency guard:
        the first call for a param returns True (proceed and record the tag), a
        repeat with the same tag returns False (skip), and a call with a
        conflicting tag raises.
        """
        import executorch.backends.vulkan.utils as vk_utils

        model = SingleLinearModule()
        program = torch.export.export(model, model.get_sample_inputs(), strict=True)
        edge_program = to_edge(
            program, compile_config=EdgeCompileConfig(_check_ir_validity=False)
        )
        ep = edge_program._edge_programs["forward"]
        gm = ep.graph_module

        # Grab the linear weight parameter placeholder. The fused linear node
        # consumes it as a constant tensor arg.
        weight_node = next(
            n
            for n in gm.graph.nodes
            if n.op == "placeholder" and vk_utils.is_param(ep, n)
        )

        # First call for this param: records the tag, returns True (proceed).
        self.assertTrue(vk_utils.register_param_mutation(ep, weight_node, "fmt_a"))
        # Repeat with the same tag: already mutated this way, returns False (skip).
        self.assertFalse(vk_utils.register_param_mutation(ep, weight_node, "fmt_a"))
        self.assertFalse(vk_utils.register_param_mutation(ep, weight_node, "fmt_a"))
        # Conflicting tag on the same param: an incompatible re-mutation, raises.
        with self.assertRaises(RuntimeError):
            vk_utils.register_param_mutation(ep, weight_node, "fmt_b")

    def test_fuse_rotary_emb(self):
        """Test conversion of rotary embedding pattern to et_vk.apply_rotary_emb custom op."""

        class RotaryEmbeddingModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(
                self,
                xq: torch.Tensor,
                xk: torch.Tensor,
                freqs_cos: torch.Tensor,
                freqs_sin: torch.Tensor,
            ):
                # This implementation matches the apply_rotary_emb function in rope.py
                # Split into real and imaginary parts
                xq_r, xq_i = xq.float().reshape(xq.shape[:-1] + (-1, 2)).unbind(-1)
                xk_r, xk_i = xk.float().reshape(xk.shape[:-1] + (-1, 2)).unbind(-1)

                # Reshape frequencies for broadcasting
                freqs_cos = self._reshape_for_broadcast(freqs_cos, xq_r)
                freqs_sin = self._reshape_for_broadcast(freqs_sin, xq_r)

                # Apply rotary embedding
                xq_out_r = xq_r * freqs_cos - xq_i * freqs_sin
                xq_out_i = xq_r * freqs_sin + xq_i * freqs_cos
                xk_out_r = xk_r * freqs_cos - xk_i * freqs_sin
                xk_out_i = xk_r * freqs_sin + xk_i * freqs_cos

                # Recombine real and imaginary parts
                xq_out = torch.stack([xq_out_r, xq_out_i], dim=-1).flatten(3)
                xk_out = torch.stack([xk_out_r, xk_out_i], dim=-1).flatten(3)

                return xq_out.type_as(xq), xk_out.type_as(xk)

            def _reshape_for_broadcast(self, freqs_cis: torch.Tensor, x: torch.Tensor):
                """Helper function to reshape frequencies for broadcasting"""
                ndim = x.ndim
                freqs_cis_ndim = freqs_cis.ndim
                if freqs_cis_ndim == 3:
                    # freqs_cis: (seq_len, n_heads, head_dim // 2)
                    shape = [
                        d if (i == ndim - 3 or i == ndim - 2 or i == ndim - 1) else 1
                        for i, d in enumerate(x.shape)
                    ]
                else:
                    # freqs_cis: (seq_len, head_dim // 2)
                    shape = [
                        d if i == 1 or i == ndim - 1 else 1
                        for i, d in enumerate(x.shape)
                    ]
                return freqs_cis.view(shape)

        # Create sample inputs based on the test file
        batch_size = 1
        seq_len = 5
        n_heads = 32
        n_kv_heads = 8
        head_dim = 2048

        xq = torch.randn(batch_size, seq_len, n_heads, head_dim, dtype=torch.float)
        xk = torch.randn(batch_size, seq_len, n_kv_heads, head_dim, dtype=torch.float)
        freqs_cos = torch.randn(seq_len, head_dim // 2, dtype=torch.float)
        freqs_sin = torch.randn(seq_len, head_dim // 2, dtype=torch.float)

        sample_inputs = (xq, xk, freqs_cos, freqs_sin)

        model = RotaryEmbeddingModel()

        # Export the model
        edge_compile_config = EdgeCompileConfig(
            _skip_dim_order=False,
            _check_ir_validity=False,
        )

        program = torch.export.export(model, sample_inputs, strict=True)

        edge_manager = to_edge(
            program,
            compile_config=edge_compile_config,
        )

        # Apply the rotary embedding pass
        ep = edge_manager._edge_programs["forward"]
        rotary_pass = FusePatternsPass()
        rotary_pass._exported_program = ep
        result = rotary_pass.call(ep.graph_module)

        # Verify that the pass was successful
        self.assertTrue(result.modified)

        # Check that the custom op was created
        gm = ep.graph_module
        custom_op_count = 0
        for node in gm.graph.nodes:
            if (
                node.op == "call_function"
                and hasattr(node.target, "__name__")
                and "apply_rotary_emb" in str(node.target)
            ):
                custom_op_count += 1

        # We expect at least one custom op to be created
        self.assertGreater(custom_op_count, 0)

    def test_quantized_linear_matches_only_runnable_linears(self):
        """The quantized linear pattern matches only linears that have a Vulkan
        custom op: 4-bit weights, with output channels in multiples of 4 for the
        weight-only op. Other matches would be delegated without a kernel.
        """
        from executorch.backends.vulkan.patterns.quantized_linear import (
            find_quantized_linear_patterns,
            linear_anchor_nodes,
        )
        from torchao.quantization.granularity import PerAxis, PerGroup
        from torchao.quantization.quant_api import (
            Int8DynamicActivationIntxWeightConfig,
            IntxWeightOnlyConfig,
            quantize_,
        )
        from torchao.utils import unwrap_tensor_subclass

        def matches(config, out_channels: int) -> List[bool]:
            model = torch.nn.Sequential(torch.nn.Linear(64, out_channels))
            quantize_(model, config)
            unwrap_tensor_subclass(model)
            program = torch.export.export(model, (torch.randn(2, 64),), strict=True)
            ep = to_edge(
                program, compile_config=EdgeCompileConfig(_check_ir_validity=False)
            ).exported_program()
            return [
                find_quantized_linear_patterns(n) is not None
                for n in ep.graph.nodes
                if n.target in linear_anchor_nodes
            ]

        w4 = IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=PerGroup(32))
        da8w4 = Int8DynamicActivationIntxWeightConfig(
            weight_dtype=torch.int4, weight_granularity=PerGroup(32)
        )
        w8 = IntxWeightOnlyConfig(weight_dtype=torch.int8, granularity=PerAxis(0))
        self.assertEqual(matches(w4, 8), [True])
        self.assertEqual(matches(w4, 6), [False])
        self.assertEqual(matches(da8w4, 6), [True])
        self.assertEqual(matches(w8, 8), [False])

    def test_partitioner_skips_quant_ops_without_runtime_kernel(self):
        """The Vulkan runtime implements torchao.dequantize_affine only inside
        fused patterns. An 8-bit weight-only linear has no fused pattern, so its
        dequantize_affine must stay outside of the Vulkan delegate.
        """
        from executorch.backends.vulkan.partitioner.vulkan_partitioner import (
            VulkanPartitioner,
        )
        from executorch.exir import to_edge_transform_and_lower
        from torchao.quantization.granularity import PerAxis
        from torchao.quantization.quant_api import IntxWeightOnlyConfig, quantize_
        from torchao.utils import unwrap_tensor_subclass

        model = torch.nn.Sequential(torch.nn.Linear(64, 64))
        quantize_(
            model,
            IntxWeightOnlyConfig(weight_dtype=torch.int8, granularity=PerAxis(0)),
        )
        unwrap_tensor_subclass(model)
        sample_inputs = (torch.randn(2, 64),)
        edge_program = to_edge_transform_and_lower(
            torch.export.export(model, sample_inputs, strict=True),
            partitioner=[VulkanPartitioner()],
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )
        gm = edge_program.exported_program().graph_module
        self.assertEqual(op_node_count(gm, "dequantize_affine.default"), 1)

    def test_fuse_q8ta_linear(self):
        """Test that sequential quantized linears fuse into q8ta_linear when output quantization is present."""
        from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
            get_symmetric_quantization_config,
            XNNPACKQuantizer,
        )

        class TwoLinearModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(128, 64, bias=False)
                self.linear2 = torch.nn.Linear(64, 32, bias=False)

            def forward(self, x):
                return self.linear2(self.linear1(x))

        model = TwoLinearModule()
        sample_inputs = (torch.randn(4, 128),)

        quantizer = XNNPACKQuantizer()
        operator_config = get_symmetric_quantization_config(
            is_per_channel=True,
            is_dynamic=False,
        )
        quantizer.set_global(operator_config)

        edge_program = quantize_and_lower_module(model, sample_inputs, quantizer)

        ep = edge_program._edge_programs["forward"]
        fuse_pass = FusePatternsPass()
        fuse_pass._exported_program = ep
        result = fuse_pass.call(ep.graph_module)

        self.assertTrue(result.modified)

        gm = ep.graph_module

        # The first linear should fuse to q8ta_linear (has output quantization
        # from the second linear's input quantize node)
        q8ta_linear_count = op_node_count(gm, "q8ta_linear.default")
        self.assertGreaterEqual(
            q8ta_linear_count,
            1,
            "Expected at least one q8ta_linear op from output-quantized linear fusion",
        )

    def test_fuse_q8ta_linear_gemv(self):
        """Test that batch-1 quantized linear fuses into q8ta_linear_gemv."""
        from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
            get_symmetric_quantization_config,
            XNNPACKQuantizer,
        )

        class TwoLinearModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(128, 64, bias=False)
                self.linear2 = torch.nn.Linear(64, 32, bias=False)

            def forward(self, x):
                return self.linear2(self.linear1(x))

        model = TwoLinearModule()
        # Batch size 1 to trigger gemv variant
        sample_inputs = (torch.randn(1, 128),)

        quantizer = XNNPACKQuantizer()
        operator_config = get_symmetric_quantization_config(
            is_per_channel=True,
            is_dynamic=False,
        )
        quantizer.set_global(operator_config)

        edge_program = quantize_and_lower_module(model, sample_inputs, quantizer)

        ep = edge_program._edge_programs["forward"]
        fuse_pass = FusePatternsPass()
        fuse_pass._exported_program = ep
        result = fuse_pass.call(ep.graph_module)

        self.assertTrue(result.modified)

        gm = ep.graph_module

        # With batch size 1, the first linear should fuse to q8ta_linear_gemv
        q8ta_linear_gemv_count = op_node_count(gm, "q8ta_linear_gemv.default")
        self.assertGreaterEqual(
            q8ta_linear_gemv_count,
            1,
            "Expected at least one q8ta_linear_gemv op for batch-1 linear fusion",
        )

    def test_fuse_three_chained_q8ta_linears(self):
        """Test that 3 consecutive quantized linears fuse into q8ta_linear ops with
        correct quant params at each layer boundary.

        Each linear's input scale/zp (args[1], args[2]) must equal its predecessor's
        output scale/zp (args[6], args[7]). This is a regression test for a bug where
        topological pattern replacement caused later linears to read scale/zp from the
        wrong arg position of the already-replaced q8ta_linear node, producing wildly
        incorrect quantization parameters (outputs saturating to -128/127).
        """
        from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
            get_symmetric_quantization_config,
            XNNPACKQuantizer,
        )

        class ThreeLinearModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(256, 128, bias=False)
                self.linear2 = torch.nn.Linear(128, 64, bias=False)
                self.linear3 = torch.nn.Linear(64, 32, bias=False)

            def forward(self, x):
                return self.linear3(self.linear2(self.linear1(x)))

        model = ThreeLinearModule()
        # Batch size 4 to select q8ta_linear (not the gemv variant)
        sample_inputs = (torch.randn(4, 256),)

        quantizer = XNNPACKQuantizer()
        operator_config = get_symmetric_quantization_config(
            is_per_channel=True,
            is_dynamic=False,
        )
        quantizer.set_global(operator_config)

        edge_program = quantize_and_lower_module(model, sample_inputs, quantizer)

        ep = edge_program._edge_programs["forward"]
        fuse_pass = FusePatternsPass()
        fuse_pass._exported_program = ep
        result = fuse_pass.call(ep.graph_module)

        self.assertTrue(result.modified)

        gm = ep.graph_module

        q8ta_nodes = [
            node
            for node in gm.graph.nodes
            if get_target_canonical_name(node) == "q8ta_linear.default"
        ]
        self.assertGreaterEqual(
            len(q8ta_nodes),
            2,
            "Expected at least 2 q8ta_linear ops from 3 chained quantized linears",
        )

        # For each consecutive q8ta_linear pair, the boundary scale/zp must be
        # consistent: linear_i.output_scale == linear_{i+1}.input_scale.
        # Before the fix, linear_{i+1}.input_scale was incorrectly read from the
        # replaced q8ta_linear node's input args instead of the dq node's args.
        for i in range(len(q8ta_nodes) - 1):
            self.assertEqual(
                q8ta_nodes[i].args[6],
                q8ta_nodes[i + 1].args[1],
                f"q8ta_linear[{i}].output_scale should equal q8ta_linear[{i + 1}].input_scale",
            )
            self.assertEqual(
                q8ta_nodes[i].args[7],
                q8ta_nodes[i + 1].args[2],
                f"q8ta_linear[{i}].output_zero_point should equal q8ta_linear[{i + 1}].input_zero_point",
            )

    def test_fuse_q8ta_linear_gemv_non_aligned_oc(self):
        """Test that quantized linear with non-aligned output channels (not multiple of 4) fuses correctly."""
        from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
            get_symmetric_quantization_config,
            XNNPACKQuantizer,
        )

        class TwoLinearModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                # Use non-aligned output channels (9 is not a multiple of 4)
                self.linear1 = torch.nn.Linear(128, 9, bias=False)
                self.linear2 = torch.nn.Linear(9, 4, bias=False)

            def forward(self, x):
                return self.linear2(self.linear1(x))

        model = TwoLinearModule()
        sample_inputs = (torch.randn(1, 128),)

        quantizer = XNNPACKQuantizer()
        operator_config = get_symmetric_quantization_config(
            is_per_channel=True,
            is_dynamic=False,
        )
        quantizer.set_global(operator_config)

        edge_program = quantize_and_lower_module(model, sample_inputs, quantizer)

        ep = edge_program._edge_programs["forward"]
        fuse_pass = FusePatternsPass()
        fuse_pass._exported_program = ep
        result = fuse_pass.call(ep.graph_module)

        self.assertTrue(result.modified)

        gm = ep.graph_module

        # The first linear (OC=9, not multiple of 4) should still fuse
        q8ta_linear_gemv_count = op_node_count(gm, "q8ta_linear_gemv.default")
        self.assertGreaterEqual(
            q8ta_linear_gemv_count,
            1,
            "Expected non-aligned OC linear to fuse into q8ta_linear_gemv",
        )

    def test_fuse_quantized_pixel_shuffle(self):
        """An un-decomposed pixel_shuffle wrapped in dequantize/quantize_per_tensor
        ops should fuse into a single et_vk.q8ta_pixel_shuffle.default node, and
        none of the original quant/dequant nodes should remain.

        The matcher relies on the partitioner's `ops_to_not_decompose()` hook
        keeping `aten.pixel_shuffle.default` intact through edge lowering. We
        replicate that behaviour here via `EdgeCompileConfig.preserve_ops` so
        the test exercises the same graph shape that the partitioner produces
        end-to-end.
        """

        class PixelShuffleModule(torch.nn.Module):
            def forward(self, x):
                x_dq = torch.ops.quantized_decomposed.dequantize_per_tensor(
                    x, 0.1, 0, -128, 127, torch.int8
                )
                y = torch.nn.functional.pixel_shuffle(x_dq, 2)
                return torch.ops.quantized_decomposed.quantize_per_tensor(
                    y, 0.05, 1, -128, 127, torch.int8
                )

        # Use a non-square H/W and a W that is not a multiple of 4 so the
        # geometry checks exercise the same shapes the model uses.
        x = torch.randint(-128, 127, (1, 96, 16, 9), dtype=torch.int8)
        program = torch.export.export(PixelShuffleModule(), (x,), strict=True)
        edge_program = to_edge(
            program,
            compile_config=EdgeCompileConfig(
                _check_ir_validity=False,
                preserve_ops=[torch.ops.aten.pixel_shuffle.default],
            ),
        )

        ep = edge_program._edge_programs["forward"]
        fuse_pass = FusePatternsPass()
        fuse_pass._exported_program = ep
        result = fuse_pass.call(ep.graph_module)

        self.assertTrue(result.modified)

        gm = ep.graph_module
        self.assertEqual(op_node_count(gm, "q8ta_pixel_shuffle.default"), 1)
        self.assertEqual(op_node_count(gm, "view_copy.default"), 0)
        self.assertEqual(op_node_count(gm, "permute_copy.default"), 0)
        self.assertEqual(op_node_count(gm, "pixel_shuffle.default"), 0)
        self.assertEqual(op_node_count(gm, "dequantize_per_tensor.default"), 0)
        self.assertEqual(op_node_count(gm, "quantize_per_tensor.default"), 0)

        # Verify the fused op carries the correct args.
        fused_node = next(
            n
            for n in gm.graph.nodes
            if get_target_canonical_name(n) == "q8ta_pixel_shuffle.default"
        )
        # args = (input, input_scale, input_zp, inv_output_scale, output_zp, r)
        self.assertEqual(fused_node.args[1], 0.1)
        self.assertEqual(fused_node.args[2], 0)
        # 1.0 / 0.05 == 20.0
        self.assertEqual(fused_node.args[3], 20.0)
        self.assertEqual(fused_node.args[4], 1)
        self.assertEqual(fused_node.args[5], 2)

    def test_fuse_quantized_pixel_shuffle_relu(self):
        """A relu between pixel_shuffle and quantize fuses into
        et_vk.q8ta_pixel_shuffle.with_activation with activation "relu"."""

        class PixelShuffleReluModule(torch.nn.Module):
            def forward(self, x):
                x_dq = torch.ops.quantized_decomposed.dequantize_per_tensor(
                    x, 0.1, 3, -128, 127, torch.int8
                )
                y = torch.relu(torch.nn.functional.pixel_shuffle(x_dq, 2))
                return torch.ops.quantized_decomposed.quantize_per_tensor(
                    y, 0.05, -20, -128, 127, torch.int8
                )

        model = PixelShuffleReluModule()
        x = torch.randint(-128, 127, (1, 96, 16, 9), dtype=torch.int8)
        expected = model(x)
        program = torch.export.export(model, (x,), strict=True)
        edge_program = to_edge(
            program,
            compile_config=EdgeCompileConfig(
                _check_ir_validity=False,
                preserve_ops=[torch.ops.aten.pixel_shuffle.default],
            ),
        )

        ep = edge_program._edge_programs["forward"]
        fuse_pass = FusePatternsPass()
        fuse_pass._exported_program = ep
        result = fuse_pass.call(ep.graph_module)

        self.assertTrue(result.modified)

        gm = ep.graph_module
        self.assertEqual(op_node_count(gm, "q8ta_pixel_shuffle.with_activation"), 1)
        self.assertEqual(op_node_count(gm, "q8ta_pixel_shuffle.default"), 0)
        self.assertEqual(op_node_count(gm, "pixel_shuffle.default"), 0)
        self.assertEqual(op_node_count(gm, "relu.default"), 0)
        self.assertEqual(op_node_count(gm, "dequantize_per_tensor.default"), 0)
        self.assertEqual(op_node_count(gm, "quantize_per_tensor.default"), 0)

        fused_node = next(
            n
            for n in gm.graph.nodes
            if get_target_canonical_name(n) == "q8ta_pixel_shuffle.with_activation"
        )
        # args = (input, input_scale, input_zp, inv_output_scale, output_zp, r,
        #         activation)
        self.assertEqual(fused_node.args[3], 20.0)
        self.assertEqual(fused_node.args[4], -20)
        self.assertEqual(fused_node.args[6], "relu")
        self.assertTrue(torch.equal(gm(x)[0], expected))

    def test_quantized_pixel_shuffle_pattern_rejects_non_match(self):
        """A `dq -> relu -> q` chain (no pixel_shuffle in between) must NOT be
        fused. The new matcher only triggers when a single
        `aten.pixel_shuffle.default` node sits between the dequant/quant pair.
        """

        class NonPixelShuffleModule(torch.nn.Module):
            def forward(self, x):
                x_dq = torch.ops.quantized_decomposed.dequantize_per_tensor(
                    x, 0.1, 0, -128, 127, torch.int8
                )
                y = torch.nn.functional.relu(x_dq)
                return torch.ops.quantized_decomposed.quantize_per_tensor(
                    y, 0.1, 0, -128, 127, torch.int8
                )

        x = torch.randint(-128, 127, (1, 96, 16, 9), dtype=torch.int8)
        program = torch.export.export(NonPixelShuffleModule(), (x,), strict=True)
        edge_program = to_edge(
            program,
            compile_config=EdgeCompileConfig(
                _check_ir_validity=False,
                preserve_ops=[torch.ops.aten.pixel_shuffle.default],
            ),
        )

        ep = edge_program._edge_programs["forward"]
        fuse_pass = FusePatternsPass()
        fuse_pass._exported_program = ep
        fuse_pass.call(ep.graph_module)

        gm = ep.graph_module
        self.assertEqual(op_node_count(gm, "q8ta_pixel_shuffle.default"), 0)

    def test_remove_same_shape_view_copy(self):
        """A view onto the shape it already has is dropped."""

        class SameShapeViewModule(torch.nn.Module):
            def forward(self, x):
                # Two views that cancel out. FuseViewCopyTransform collapses the
                # chain into a single view back to the original shape, which is
                # what leaves a redundant node behind in a real graph.
                return (x.view(4, 24).view(2, 48) + 1.0).view(2, 48)

        model = SameShapeViewModule()
        inputs = (torch.rand(size=(2, 48), dtype=torch.float32),)
        program = torch.export.export(model, inputs)
        edge_program = to_edge(
            program, compile_config=EdgeCompileConfig(_check_ir_validity=False)
        )
        ep = edge_program._edge_programs["forward"]

        before = op_node_count(ep.graph_module, "view_copy.default")
        self.assertGreater(before, 0)

        RemoveRedundantOpsTransform().call(ep.graph_module)
        gm = ep.graph_module
        self.assertLess(op_node_count(gm, "view_copy.default"), before)

        # Every view that survived changes the shape.
        for node in gm.graph.nodes:
            if get_target_canonical_name(node) == "view_copy.default":
                self.assertNotEqual(
                    node.args[0].meta["val"].shape, node.meta["val"].shape
                )

        self.assertTrue(torch.allclose(ep.module()(*inputs), model(*inputs)))

    def test_rank_changing_view_copy_is_kept(self):
        """A view that changes the shape must survive.

        Its consumers read their argument's shape, so removing it makes them see
        the wrong rank even when both shapes occupy the same image extents.
        """

        class RankChangeModule(torch.nn.Module):
            def forward(self, x):
                return x.view(1, 2, 48) + 1.0

        model = RankChangeModule()
        inputs = (torch.rand(size=(2, 48), dtype=torch.float32),)
        program = torch.export.export(model, inputs)
        edge_program = to_edge(
            program, compile_config=EdgeCompileConfig(_check_ir_validity=False)
        )
        ep = edge_program._edge_programs["forward"]

        before = op_node_count(ep.graph_module, "view_copy.default")
        RemoveRedundantOpsTransform().call(ep.graph_module)
        self.assertEqual(op_node_count(ep.graph_module, "view_copy.default"), before)

    def test_unwrap_identity_repeat(self):
        """Only a repeat whose every factor is 1 is looked through."""

        class RepeatModule(torch.nn.Module):
            def __init__(self, repeats):
                super().__init__()
                self.repeats = repeats

            def forward(self, x):
                return x.repeat(*self.repeats) + 1.0

        # [1] keeps the shape, [2] doubles it, and [1, 1] raises [8] to [1, 8].
        for repeats, unwraps in (([1], True), ([2], False), ([1, 1], False)):
            with self.subTest(repeats=repeats):
                ep = export_to_edge(RepeatModule(repeats), (torch.rand(8),))
                (repeat,) = [
                    node
                    for node in ep.graph_module.graph.nodes
                    if node.target == exir_ops.edge.aten.repeat.default
                ]
                expected = repeat.args[0] if unwraps else repeat
                self.assertIs(unwrap_identity_repeat(repeat), expected)

        # RemoveRedundantOpsTransform must keep identity repeats: if the repeat is
        # delegated on its own, dropping it would make a constant the delegate's
        # output, which nothing on the GPU writes.
        ep = export_to_edge(RepeatModule([1]), (torch.rand(8),))
        RemoveRedundantOpsTransform().call(ep.graph_module)
        self.assertEqual(op_node_count(ep.graph_module, "repeat.default"), 1)

    def test_can_rewrite_batch_norm_as_group_norm(self):  # noqa: C901
        class InstanceNormModule(torch.nn.Module):
            def __init__(self, affine=True):
                super().__init__()
                self.norm = torch.nn.InstanceNorm2d(8, affine=affine)

            def forward(self, x):
                return self.norm(x)

        class InputAffineModule(torch.nn.Module):
            def forward(self, x, weight, bias):
                return torch.nn.functional.instance_norm(x, weight=weight, bias=bias)

        class ComputedWeightModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(8))
                self.bias = torch.nn.Parameter(torch.randn(8))

            def forward(self, x):
                return torch.nn.functional.instance_norm(
                    x, weight=self.weight * 2, bias=self.bias
                )

        class BatchNormModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(8))
                self.bias = torch.nn.Parameter(torch.randn(8))

            def forward(self, x):
                return torch.nn.functional.batch_norm(
                    x, None, None, self.weight, self.bias, training=True
                )

        class SavedStatsModule(BatchNormModule):
            def forward(self, x):
                out, mean, _ = torch.ops.aten._native_batch_norm_legit.no_stats(
                    x, self.weight, self.bias, True, 0.1, 1e-5
                )
                return out, mean

        class BufferAffineModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("weight", torch.randn(8))
                self.register_buffer("bias", torch.randn(8))

            def forward(self, x):
                return torch.nn.functional.instance_norm(
                    x, weight=self.weight, bias=self.bias
                )

        class MutatedBufferAffineModule(BufferAffineModule):
            # The norm reads the buffer before the update, so it consumes the
            # buffer placeholder itself, whose data changes between calls.
            def forward(self, x):
                out = super().forward(x)
                self.weight.add_(1.0)
                return out

        x1 = torch.randn(1, 8, 5, 6)
        x2 = torch.randn(2, 8, 5, 6)
        affine = (torch.randn(8), torch.randn(8))
        cases = [
            ("instance_norm", InstanceNormModule(), (x1,), True),
            # F.instance_norm folds the batch into the channels, so the batch
            # norm input has a batch of 1 either way. The batch shows up as a
            # repeat of the affine args, which group norm cannot prepack.
            ("instance_norm_batch_2", InstanceNormModule(), (x2,), False),
            ("no_affine", InstanceNormModule(affine=False), (x1,), False),
            ("input_affine", InputAffineModule(), (x1, *affine), False),
            ("computed_weight", ComputedWeightModule(), (x1,), False),
            ("buffer_affine", BufferAffineModule(), (x1,), True),
            ("mutated_buffer_affine", MutatedBufferAffineModule(), (x1,), False),
            ("batch_norm_batch_1", BatchNormModule(), (x1,), True),
            ("batch_norm_batch_2", BatchNormModule(), (x2,), False),
            ("saved_stats", SavedStatsModule(), (x1,), False),
        ]
        # The pass hands group norm static channel and spatial sizes.
        dynamic_height = ({2: torch.export.Dim("height", min=2, max=64)},)
        cases.append(
            ("dynamic_height", InstanceNormModule(), (x1,), False, dynamic_height)
        )
        for name, model, inputs, expected, *dynamic_shapes in cases:
            with self.subTest(name):
                ep = export_to_edge(model, inputs, *dynamic_shapes)
                nodes = batch_norm_no_stats_nodes(ep.graph_module)
                self.assertEqual(len(nodes), 1)
                self.assertEqual(
                    can_rewrite_batch_norm_as_group_norm(
                        nodes[0], get_constant_nodes(ep)
                    ),
                    expected,
                )

    def test_replace_instance_norm(self):
        class InstanceNormModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = torch.nn.InstanceNorm2d(13, affine=True)
                torch.nn.init.normal_(self.norm.weight)
                torch.nn.init.normal_(self.norm.bias)

            def forward(self, x):
                return self.norm(x)

        model = InstanceNormModule().eval()
        inputs = (torch.randn(1, 13, 7, 9),)
        ep = export_to_edge(model, inputs)

        replace_pass = ReplaceInstanceNormPass()
        replace_pass._exported_program = ep
        gm = replace_pass(ep.graph_module).graph_module

        self.assertEqual(batch_norm_no_stats_nodes(gm), [])
        # The identity repeats of the affine args are looked through and dropped.
        self.assertEqual(op_node_count(gm, "repeat.default"), 0)
        group_norms = [
            node
            for node in gm.graph.nodes
            if node.target == exir_ops.edge.aten.native_group_norm.default
        ]
        self.assertEqual(len(group_norms), 1)
        group_norm = group_norms[0]
        # One group per channel.
        self.assertEqual(group_norm.args[6], 13)
        # The affine args are the parameters themselves, not repeats of them.
        for affine_arg in group_norm.args[1:3]:
            self.assertEqual(affine_arg.op, "placeholder")

        self.assertTrue(torch.allclose(ep.module()(*inputs), model(*inputs), atol=1e-5))

    def test_instance_norm_delegates_have_no_constant_outputs(self):
        """
        Whether or not the instance norm is delegated, no delegate may output a
        constant: nothing on the GPU writes it, so the CPU reads garbage.
        """

        class Conv1dInstanceNormModule(torch.nn.Module):
            # A rank-3 instance norm is not rewritten and stays on the CPU, while
            # the repeats of its affine args are delegated.
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv1d(8, 8, 3, padding=1)
                self.norm = torch.nn.InstanceNorm1d(8, affine=True)

            def forward(self, x):
                return torch.relu(self.norm(self.conv(x)))

        class ComputedWeightModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(8, 8, 3, padding=1)
                self.norm = torch.nn.InstanceNorm2d(8, affine=True)

            def forward(self, x):
                return torch.nn.functional.instance_norm(
                    self.conv(x), weight=self.norm.weight * 2, bias=self.norm.bias
                )

        class Conv2dInstanceNormModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(8, 8, 3, padding=1)
                self.norm = torch.nn.InstanceNorm2d(8, affine=True)

            def forward(self, x):
                return torch.relu(self.norm(self.conv(x)))

        cases = [
            ("instance_norm_1d", Conv1dInstanceNormModule(), (torch.randn(1, 8, 20),)),
            ("computed_weight", ComputedWeightModule(), (torch.randn(1, 8, 6, 6),)),
            ("rewritten", Conv2dInstanceNormModule(), (torch.randn(1, 8, 6, 6),)),
        ]
        for name, model, inputs in cases:
            with self.subTest(name):
                graphs = vulkan_delegate_graphs(lower_to_vulkan(model.eval(), inputs))
                self.assertGreater(len(graphs), 0)
                for graph in graphs:
                    constant_outputs = [
                        i
                        for i in graph.output_ids
                        if graph.values[i].value.constant_id >= 0
                    ]
                    self.assertEqual(constant_outputs, [])

    def test_instance_norm_with_repeat_not_delegated(self):
        """
        The affine args of a delegated instance norm must reach the delegate as
        constants. If the repeats feeding them are not in the norm's partition,
        the norm must stay on the CPU.
        """

        class Conv2dInstanceNormModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(8, 8, 3, padding=1)
                self.norm = torch.nn.InstanceNorm2d(8, affine=True)

            def forward(self, x):
                return torch.relu(self.norm(self.conv(x)))

        class SharedRepeatModule(torch.nn.Module):
            # The repeat is delegated, but with sin on the CPU the norm cannot
            # share its partition: a path leaves the partition through sin and
            # re-enters it at the norm.
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(8))
                self.bias = torch.nn.Parameter(torch.randn(8))

            def forward(self, x):
                w = self.weight.repeat(1)
                y = torch.sin(x + w.reshape(1, 8, 1, 1))
                return torch.nn.functional.batch_norm(
                    y, None, None, w, self.bias, training=True
                )

        repeat = exir_ops.edge.aten.repeat.default
        sin = exir_ops.edge.aten.sin.default
        cases = [
            # (name, model, operator_blocklist, norm stays on the CPU)
            ("blocklisted_repeat", Conv2dInstanceNormModule(), [repeat], True),
            ("shared_repeat", SharedRepeatModule(), [sin], True),
            ("shared_repeat_delegated", SharedRepeatModule(), [], False),
        ]
        for name, model, blocklist, norm_on_cpu in cases:
            with self.subTest(name):
                edge_program = lower_to_vulkan(
                    model.eval(),
                    (torch.randn(1, 8, 6, 6),),
                    operator_blocklist=blocklist,
                )
                self.assertEqual(
                    len(
                        batch_norm_no_stats_nodes(
                            edge_program.exported_program().graph_module
                        )
                    ),
                    1 if norm_on_cpu else 0,
                )
                graphs = vulkan_delegate_graphs(edge_program)
                self.assertGreater(len(graphs), 0)
                op_names = [op.name for graph in graphs for op in graph.chain]
                self.assertFalse(any("batch_norm" in op for op in op_names))
                self.assertEqual(
                    any("group_norm" in op for op in op_names), not norm_on_cpu
                )

    def test_replace_instance_norm_rejects_leftover_batch_norm(self):
        """A batch norm without stats that cannot be rewritten fails the export."""

        class InstanceNormModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = torch.nn.InstanceNorm2d(8)

            def forward(self, x):
                return self.norm(x)

        ep = export_to_edge(InstanceNormModule(), (torch.randn(1, 8, 5, 6),))
        replace_pass = ReplaceInstanceNormPass()
        replace_pass._exported_program = ep
        with self.assertRaises(RuntimeError):
            replace_pass.call(ep.graph_module)
