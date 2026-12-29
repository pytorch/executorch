# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import operator
from typing import cast, ClassVar, Dict, Protocol, Tuple

import executorch.backends.arm.tosa.dialect  # noqa: F401
import torch
from executorch.backends.arm._passes.fuse_constant_ops_pass import (
    ComputeConstantOpsAOTPass,
    FuseConstantArgsPass,
)
from executorch.backends.arm._passes.quant_args import QuantArgs
from executorch.backends.arm.test import common
from executorch.backends.arm.test.tester.arm_tester import ArmTester
from executorch.backends.arm.test.tester.test_pipeline import PassPipeline
from executorch.backends.arm.tosa.backend import TOSABackend
from executorch.backends.arm.tosa.mapping import (
    TOSA_CONTROL_FLOW_SOURCE_NODE_META,
    TosaSpecialDtype,
)
from executorch.backends.arm.tosa.specification import (
    TosaLoweringContext,
    TosaSpecification,
)
from executorch.backends.test.harness.stages import StageType
from executorch.backends.test.program_builder import ProgramBuilder
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.graph_module import get_cond_while_submodules
from torch.export.graph_signature import InputKind

input_t = Tuple[torch.Tensor]  # Input x
input_t2 = Tuple[torch.Tensor, torch.Tensor]


class ModuleWithFuseAttrs(Protocol):
    ops_before_pass: Dict[str, int]
    ops_after_pass: Dict[str, int]
    ops_not_after_pass: list[str]

    def get_inputs(self) -> input_t: ...


class FuseParameter(torch.nn.Module):
    ops_before_pass: ClassVar[Dict[str, int]] = {
        "executorch_exir_dialects_edge__ops_aten_full_default": 1,
        "executorch_exir_dialects_edge__ops_aten_view_copy_default": 2,
        "executorch_exir_dialects_edge__ops_aten_permute_copy_default": 1,
        "executorch_exir_dialects_edge__ops_aten_addmm_default": 1,
        "executorch_exir_dialects_edge__ops_aten_add_Tensor": 1,
    }
    ops_after_pass: ClassVar[Dict[str, int]] = {
        "executorch_exir_dialects_edge__ops_aten_add_Tensor": 1
    }
    ops_not_after_pass: ClassVar[list[str]] = [
        "executorch_exir_dialects_edge__ops_aten_full_default",
        "executorch_exir_dialects_edge__ops_aten_view_copy_default",
        "executorch_exir_dialects_edge__ops_aten_permute_copy_default",
        "executorch_exir_dialects_edge__ops_aten_addmm_default",
    ]

    def __init__(
        self,
        in_features: int = 1,
        out_features: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.fc = torch.nn.Linear(
            in_features=in_features,
            out_features=out_features,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.ones(1)) + x


class FuseBuffer(torch.nn.Module):
    ops_before_pass: ClassVar[Dict[str, int]] = {
        "executorch_exir_dialects_edge__ops_aten_add_Tensor": 1,
        "executorch_exir_dialects_edge__ops_aten_mul_Tensor": 1,
    }
    ops_after_pass: ClassVar[Dict[str, int]] = {
        "executorch_exir_dialects_edge__ops_aten_add_Tensor": 1,
        "executorch_exir_dialects_edge__ops_aten_mul_Tensor": 1,
    }
    ops_not_after_pass: ClassVar[list[str]] = [
        "executorch_exir_dialects_edge__ops_dim_order_ops__to_dim_order_copy_default"
    ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x + 1) * 2


class FuseLiftedTensor(torch.nn.Module):
    ops_before_pass: ClassVar[Dict[str, int]] = {
        "executorch_exir_dialects_edge__ops_aten_add_Tensor": 1,
    }
    ops_after_pass: ClassVar[Dict[str, int]] = {
        "executorch_exir_dialects_edge__ops_aten_add_Tensor": 1
    }
    ops_not_after_pass: ClassVar[list[str]] = [
        "executorch_exir_dialects_edge__ops_aten_select_copy_int"
    ]

    def __init__(
        self,
    ):
        super().__init__()
        self.lifted_tensor = torch.rand(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sliced = self.lifted_tensor[0]
        return operator.add(sliced, x)


class CatConst(torch.nn.Module):
    ops_before_pass: ClassVar[Dict[str, int]] = {
        "executorch_exir_dialects_edge__ops_aten_cat_default": 1,
    }
    ops_after_pass: ClassVar[Dict[str, int]] = {
        "executorch_exir_dialects_edge__ops_aten_cat_default": 1,
    }
    ops_not_after_pass: ClassVar[list[str]] = []

    def __init__(self):
        super().__init__()

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.cat((a, b), dim=0)


class QuantizedCatConstantBuffers(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "horizontal_ramp",
            torch.tensor(
                [
                    [
                        [
                            [-95, -32, 32, 95, 0],
                            [-95, -32, 32, 95, 0],
                            [-95, -32, 32, 95, 0],
                            [-95, -32, 32, 95, 0],
                        ]
                    ]
                ],
                dtype=torch.int8,
            ),
        )
        self.register_buffer(
            "vertical_ramp",
            torch.tensor(
                [
                    [
                        [
                            [-95, -95, -95, -95, -95],
                            [-32, -32, -32, -32, -32],
                            [32, 32, 32, 32, 32],
                            [95, 95, 95, 95, 95],
                        ]
                    ]
                ],
                dtype=torch.int8,
            ),
        )

    def forward(self) -> torch.Tensor:
        return torch.cat(
            (
                cast(torch.Tensor, self.horizontal_ramp),
                cast(torch.Tensor, self.vertical_ramp),
            ),
            dim=1,
        )


modules: Dict[str, ModuleWithFuseAttrs] = {
    "fuse_parameter": cast(ModuleWithFuseAttrs, FuseParameter()),
    "fuse_buffer": cast(ModuleWithFuseAttrs, FuseBuffer()),
    "fuse_const_tensor": cast(ModuleWithFuseAttrs, FuseLiftedTensor()),
}

cat_module: Dict[str, ModuleWithFuseAttrs] = {
    "fuse_cat": cast(ModuleWithFuseAttrs, CatConst()),
}


@common.parametrize("module", modules)
def test_fuse_constant_args_tosa_FP(module: ModuleWithFuseAttrs) -> None:
    pipeline = PassPipeline[input_t](
        module=cast(torch.nn.Module, module),
        test_data=(torch.rand(1),),
        quantize=False,
        ops_before_pass=module.ops_before_pass,
        ops_after_pass=module.ops_after_pass,
        ops_not_after_pass=module.ops_not_after_pass,
        passes_with_exported_program=[
            ComputeConstantOpsAOTPass,
            FuseConstantArgsPass,
        ],
    )
    pipeline.run()


@common.parametrize("module", modules)
def test_fuse_constant_args_tosa_INT(module: ModuleWithFuseAttrs) -> None:
    pipeline = PassPipeline[input_t](
        cast(torch.nn.Module, module),
        (torch.rand(10, 10),),
        quantize=True,
        ops_before_pass=module.ops_before_pass,
        ops_after_pass=module.ops_after_pass,
        passes_with_exported_program=[
            ComputeConstantOpsAOTPass,
            FuseConstantArgsPass,
        ],
    )
    pipeline.run()


@common.parametrize("module", cat_module)
def test_fuse_constant_args_tosa_INT_cat(module: ModuleWithFuseAttrs) -> None:
    pipeline = PassPipeline[input_t2](
        cast(torch.nn.Module, module),
        (torch.rand(3), torch.rand(2)),
        quantize=True,
        ops_before_pass=module.ops_before_pass,
        ops_after_pass=module.ops_after_pass,
        passes_with_exported_program=[
            ComputeConstantOpsAOTPass,
            FuseConstantArgsPass,
        ],
    )
    pipeline.run()


def test_fuse_constant_args_tosa_INT_cat_uses_top_level_arg_qparams() -> None:
    qargs = QuantArgs(
        scale=1.0 / 127.0,
        zp=0,
        qmin=-127,
        qmax=127,
        dtype=torch.int8,
    )
    module = QuantizedCatConstantBuffers()
    compile_spec = common.get_tosa_compile_spec(
        TosaSpecification.create_from_string("TOSA-1.0+FP")
    )
    tester = ArmTester(module, example_inputs=(), compile_spec=compile_spec)
    tester.export().to_edge()
    exported_program = tester.get_artifact(StageType.TO_EDGE).exported_program()

    cat_node = next(
        node
        for node in exported_program.graph_module.graph.nodes
        if node.op == "call_function"
    )
    cat_node.meta["input_qparams"] = {0: qargs}
    cat_node.meta["output_qparams"] = {0: qargs}

    pass_result = FuseConstantArgsPass(exported_program).call(
        exported_program.graph_module
    )

    assert list(exported_program.state_dict) == ["aten_cat_default_fused_const"]
    torch.testing.assert_close(
        exported_program.state_dict["aten_cat_default_fused_const"],
        torch.cat(
            (
                cast(torch.Tensor, module.horizontal_ramp),
                cast(torch.Tensor, module.vertical_ramp),
            ),
            dim=1,
        ),
    )
    assert [
        node.name
        for node in pass_result.graph_module.graph.nodes
        if node.op == "placeholder"
    ] == ["aten_cat_default_fused_const"]


@common.parametrize("dtype", {"widen": torch.float16, "narrow": torch.float32})
def test_fuse_constant_args_preserves_compact_weights(dtype: torch.dtype) -> None:
    builder = ProgramBuilder()
    target = torch.float32 if dtype == torch.float16 else torch.float16
    weight = builder.placeholder(
        "weight", torch.ones(4, dtype=dtype), input_kind=InputKind.CONSTANT_TENSOR
    )
    x = builder.placeholder("x", torch.ones(4, dtype=target))
    convert = exir_ops.edge.dim_order_ops._to_dim_order_copy.default
    converted = builder.call_operator(convert, (weight,), {"dtype": target})
    builder.output(
        [builder.call_operator(exir_ops.edge.aten.add.Tensor, (x, converted))]
    )

    program = builder.get_program()
    FuseConstantArgsPass(program)(program.graph_module)
    assert any(n.target == convert for n in program.graph.nodes) == (
        dtype == torch.float16
    )
    (stored,) = program.constants.values()
    assert isinstance(stored, torch.Tensor) and stored.dtype == torch.float16


def test_fuse_constant_args_fuses_chains_without_recompile() -> None:
    builder = ProgramBuilder()
    weight_data = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    x_data = torch.ones(2, 3)
    weight = builder.placeholder(
        "weight",
        weight_data,
        input_kind=InputKind.CONSTANT_TENSOR,
    )
    x = builder.placeholder("x", x_data)
    view = builder.call_operator(
        exir_ops.edge.aten.view_copy.default,
        (weight, [3, 2]),
    )
    permute = builder.call_operator(
        exir_ops.edge.aten.permute_copy.default,
        (view, [1, 0]),
    )
    const_add = builder.call_operator(
        exir_ops.edge.aten.add.Tensor,
        (permute, 2.0),
    )
    runtime_add = builder.call_operator(
        exir_ops.edge.aten.add.Tensor,
        (const_add, x),
    )
    builder.output([runtime_add])

    exported_program = builder.get_program()
    graph_module = exported_program.graph_module

    pass_result = FuseConstantArgsPass(exported_program)(graph_module)
    assert pass_result is not None

    call_targets = [
        node.target
        for node in pass_result.graph_module.graph.nodes
        if node.op == "call_function"
    ]
    assert exir_ops.edge.aten.view_copy.default not in call_targets
    assert exir_ops.edge.aten.permute_copy.default not in call_targets
    assert call_targets.count(exir_ops.edge.aten.add.Tensor) == 1

    graph_args = []
    for node in pass_result.graph_module.graph.nodes:
        if node.op != "placeholder":
            continue
        if node.name == "x":
            graph_args.append(x_data)
        elif node.name in exported_program.state_dict:
            graph_args.append(exported_program.state_dict[node.name])
        else:
            graph_args.append(cast(torch.Tensor, exported_program.constants[node.name]))

    actual = pass_result.graph_module(*graph_args)
    if isinstance(actual, (list, tuple)):
        actual = actual[0]
    expected = weight_data.view(3, 2).permute(1, 0) + 2.0 + x_data
    torch.testing.assert_close(actual, expected)


def test_fuse_constant_args_preserves_unused_control_flow_inputs() -> None:
    class CondWithCapturedBuffer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("buf", torch.ones(1, 1, 1, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            def true_branch(buf: torch.Tensor, arg: torch.Tensor) -> torch.Tensor:
                return arg + buf.view(1, 1, 1, 1)

            def false_branch(buf: torch.Tensor, arg: torch.Tensor) -> torch.Tensor:
                return arg * buf

            return torch.cond(x.sum() > 0, true_branch, false_branch, [self.buf, x])

    compile_spec = common.get_tosa_compile_spec(
        TosaSpecification.create_from_string("TOSA-1.0+FP+cf")
    )
    tester = ArmTester(
        CondWithCapturedBuffer(),
        example_inputs=(torch.randn(1, 1, 2, 2),),
        compile_spec=compile_spec,
    )
    tester.export().to_edge()
    exported_program = tester.get_artifact(StageType.TO_EDGE).exported_program()

    submodule_0 = exported_program.graph_module.get_submodule("submodule_0")
    _, _, cond_node = get_cond_while_submodules(exported_program.graph_module)[0]
    TOSABackend._regularize_submodule(submodule_0, cond_node)

    pass_result = FuseConstantArgsPass(exported_program).call(submodule_0)

    placeholders = [
        node
        for node in pass_result.graph_module.graph.nodes
        if node.op == "placeholder"
    ]
    assert [node.name for node in placeholders] == [
        "aten_view_copy_default_fused_const",
        "b_buf",
        "x",
    ]
    assert placeholders[1].meta["is_input"] is True
    cond_inputs = cast(list[torch.fx.Node], cond_node.args[-1])
    # Regularization must retain the exact parent operand, including when this
    # unused branch input is preserved for control-flow signature consistency.
    assert placeholders[1].meta[TOSA_CONTROL_FLOW_SOURCE_NODE_META] is cond_inputs[0]
    assert len(placeholders[1].users) == 0


def test_fuse_constant_args_keeps_mutable_buffer_reads() -> None:
    class SlidingWindow(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.state: torch.Tensor
            initial = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4)
            self.register_buffer("state", initial)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            window = torch.cat([self.state[:, 1:, :], x], dim=1)
            self.state.copy_(window)
            return window

    compile_spec = common.get_tosa_compile_spec(
        TosaSpecification.create_from_string("TOSA-1.0+FP")
    )
    tester = ArmTester(
        SlidingWindow(),
        example_inputs=(torch.ones(1, 1, 4),),
        compile_spec=compile_spec,
    )
    tester.export().to_edge()
    exported_program = tester.get_artifact(StageType.TO_EDGE).exported_program()
    (state_name,) = [
        name
        for name, target in exported_program.graph_signature.inputs_to_buffers.items()
        if target == "state"
    ]

    pass_result = FuseConstantArgsPass(exported_program).call(
        exported_program.graph_module
    )

    # The slice reads only the state, so it looks constant, but folding it would
    # freeze the initial value and orphan the state placeholder.
    graph = pass_result.graph_module.graph
    assert any(
        node.op == "call_function"
        and node.target == exir_ops.edge.aten.slice_copy.Tensor
        for node in graph.nodes
    )
    assert state_name in [node.name for node in graph.find_nodes(op="placeholder")]
    signature = exported_program.graph_signature
    assert signature.inputs_to_buffers[state_name] == "state"
    assert "state" in signature.buffers_to_mutate.values()


def test_fuse_constant_args_identifies_tosa_dialect_targets() -> None:
    class FakeTosaTarget:
        def __str__(self) -> str:
            return "executorch.exir.dialects.backend._ops.tosa.MAX_POOL2D.default"

    assert FuseConstantArgsPass._is_tosa_dialect_op(FakeTosaTarget())
    assert FuseConstantArgsPass._is_tosa_dialect_op(
        exir_ops.backend.tosa.GATHER.default
    )
    assert not FuseConstantArgsPass._is_tosa_dialect_op(torch.ops.aten.add.Tensor)
    assert FuseConstantArgsPass._has_real_tosa_dialect_impl(
        exir_ops.backend.tosa.GATHER.default
    )
    assert FuseConstantArgsPass._has_real_tosa_dialect_impl(
        exir_ops.backend.tosa.RESCALE.default
    )
    assert not FuseConstantArgsPass._has_real_tosa_dialect_impl(
        exir_ops.backend.tosa.TABLE.default
    )


def test_fuse_constant_args_identifies_symbolic_shape_args() -> None:
    graph = torch.fx.Graph()
    shape_node = graph.placeholder("shape")
    shape_node.meta[TosaSpecialDtype.meta_key()] = TosaSpecialDtype.SHAPE

    assert FuseConstantArgsPass._arg_contains_symbolic_shape((shape_node, [1, 2]))
    assert not FuseConstantArgsPass._arg_contains_symbolic_shape(
        ([1, 2], {"pad": (0, 0)})
    )


def test_fuse_constant_args_skips_tosa_ops_without_real_impl(caplog) -> None:
    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+INT")):
        builder = ProgramBuilder()
        input_tensor = builder.placeholder(
            "input_tensor",
            torch.tensor([-3, 2], dtype=torch.int8),
            input_kind=InputKind.CONSTANT_TENSOR,
        )
        table = builder.placeholder(
            "table",
            torch.arange(256, dtype=torch.int16).to(torch.int8),
            input_kind=InputKind.CONSTANT_TENSOR,
        )
        table_lookup = builder.call_operator(
            exir_ops.backend.tosa.TABLE.default,
            (input_tensor, table),
        )
        builder.output([table_lookup])

        exported_program = builder.get_program()
        graph_module = exported_program.graph_module

        with caplog.at_level("WARNING"):
            FuseConstantArgsPass(exported_program)(graph_module)

    warning_messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == "executorch.backends.arm._passes.fuse_constant_ops_pass"
    ]
    assert not any(
        "Failed to fuse constant op" in message and "TABLE" in message
        for message in warning_messages
    )
    assert (
        sum(
            node.op == "call_function"
            and node.target == exir_ops.backend.tosa.TABLE.default
            for node in graph_module.graph.nodes
        )
        == 1
    )


def test_fuse_constant_args_skips_tosa_rescale(caplog) -> None:
    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+INT")):
        builder = ProgramBuilder()
        input_tensor = builder.placeholder(
            "input_tensor",
            torch.tensor([1, 2], dtype=torch.int32),
            input_kind=InputKind.CONSTANT_TENSOR,
        )
        rescale = builder.call_operator(
            exir_ops.backend.tosa.RESCALE.default,
            (input_tensor, [1 << 30], [30], 0, 0),
            {"dtype": torch.int8},
        )
        builder.output([rescale])

        exported_program = builder.get_program()
        graph_module = exported_program.graph_module

        with caplog.at_level("WARNING"):
            FuseConstantArgsPass(exported_program)(graph_module)

    warning_messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == "executorch.backends.arm._passes.fuse_constant_ops_pass"
    ]
    assert not any(
        "Failed to fuse constant op" in message and "RESCALE" in message
        for message in warning_messages
    )
    assert (
        sum(
            node.op == "call_function"
            and node.target == exir_ops.backend.tosa.RESCALE.default
            for node in graph_module.graph.nodes
        )
        == 1
    )
