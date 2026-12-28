# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from executorch.backends.arm._passes.arm_pass_manager import ArmPassManager
from executorch.backends.arm.ao_ext import Matmul, MXFPOpConfig, to_mxfp
from executorch.backends.arm.ao_ext.mxfp import mxfp_dtype_to_str, MXFPDType
from executorch.backends.arm.ao_ext.ops import MXFPLinearOp
from executorch.backends.arm.ao_ext.ops.mxfp_linear_op import MXFPMatmulOp
from executorch.backends.arm.test.runner_utils import TosaReferenceModelDispatch
from executorch.backends.arm.tosa.compile_spec import TosaCompileSpec
from executorch.backends.arm.tosa.partitioner import TOSAPartitioner
from executorch.backends.arm.tosa.specification import TosaSpecification

from executorch.backends.arm.tosa.tosa_mx_tensor import TosaMxTensor, TosaMxType
from executorch.exir import EdgeCompileConfig, to_edge, to_edge_transform_and_lower
from executorch.exir.delegate import executorch_call_delegate
from executorch.exir.dialects._ops import ops as exir_ops

from torch.export import export
from torchao.prototype.mx_formats.config import ScaleCalculationMode
from torchao.prototype.mx_formats.mx_tensor import DTYPE_FP6_E2M3, DTYPE_FP6_E3M2

MXFP_DTYPES = {
    "f4e2m1": torch.float4_e2m1fn_x2,
    "fp6e2m3": DTYPE_FP6_E2M3,
    "fp6e3m2": DTYPE_FP6_E3M2,
    "f8e4m3": torch.float8_e4m3fn,
    "f8e5m2": torch.float8_e5m2,
}


@pytest.mark.parametrize("convolution", [False, True], ids=["linear", "conv2d"])
def test_mxfp_eager_and_export_agree_under_cpu_autocast(convolution):
    layer = torch.nn.Conv2d(32, 4, 1) if convolution else torch.nn.Linear(32, 4)
    inputs = (torch.randn((2, 32, 4, 4) if convolution else (2, 32)),)
    model = torch.nn.Sequential(layer).eval()
    to_mxfp(model, MXFPOpConfig())
    expected = model(*inputs)
    target = (
        torch.ops.tosa_mxfp.conv2d.default
        if convolution
        else torch.ops.tosa_mxfp.linear.default
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = model(*inputs)
        exported = export(model, inputs, strict=False)
    (source,) = exported.graph.find_nodes(op="call_function", target=target)
    assert source.meta["val"].dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class LinearModule(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(32, 8, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def _test_mxfp_linear_quantize_swaps_module(
    weight_dtype: MXFPDType,
    expected_weight_qdata_dtype: torch.dtype,
    expected_weight_qdata_shape: tuple[int, ...],
) -> None:
    model = LinearModule().eval()

    to_mxfp(
        model,
        MXFPOpConfig(weight_dtype=weight_dtype),
    )

    assert isinstance(model.linear, MXFPLinearOp)
    assert model.linear.weight_qdata.dtype == expected_weight_qdata_dtype
    assert model.linear.weight_dtype == mxfp_dtype_to_str(weight_dtype)
    assert model.linear.weight_scale.dtype == torch.float8_e8m0fnu
    assert tuple(model.linear.weight_qdata.shape) == expected_weight_qdata_shape
    assert tuple(model.linear.weight_scale.shape) == (1, 8, 1)


def test_mxfp8_e4m3_linear_quantize_swaps_module() -> None:
    _test_mxfp_linear_quantize_swaps_module(
        torch.float8_e4m3fn,
        torch.float8_e4m3fn,
        (1, 8, 32),
    )


def test_mxfp4_linear_quantize_swaps_module() -> None:
    _test_mxfp_linear_quantize_swaps_module(
        torch.float4_e2m1fn_x2,
        torch.uint8,
        (1, 8, 16),
    )


def test_mxfp6_e2m3_linear_quantize_swaps_module() -> None:
    _test_mxfp_linear_quantize_swaps_module(
        DTYPE_FP6_E2M3,
        torch.uint8,
        (1, 8, 32),
    )


def test_mxfp6_e3m2_linear_quantize_swaps_module() -> None:
    _test_mxfp_linear_quantize_swaps_module(
        DTYPE_FP6_E3M2,
        torch.uint8,
        (1, 8, 32),
    )


def test_mxfp_linear_quantize_filter_fn_selects_modules() -> None:
    class TwoLinearModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.selected = torch.nn.Linear(32, 8)
            self.skipped = torch.nn.Linear(32, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.selected(x) + self.skipped(x)

    def _is_selected_linear(module: torch.nn.Module, fqn: str) -> bool:
        return isinstance(module, torch.nn.Linear) and fqn == "selected"

    model = TwoLinearModule().eval()

    to_mxfp(
        model,
        MXFPOpConfig(weight_dtype=torch.float8_e4m3fn),
        filter_fn=_is_selected_linear,
    )

    assert isinstance(model.selected, MXFPLinearOp)
    assert isinstance(model.skipped, torch.nn.Linear)


def test_mxfp_linear_preserves_bfloat16_output_dtype() -> None:
    model = LinearModule().eval().to(torch.bfloat16)
    to_mxfp(
        model,
        MXFPOpConfig(weight_dtype=torch.float8_e4m3fn),
    )

    output = model(torch.randn(4, 32, dtype=torch.bfloat16))

    assert isinstance(model.linear, MXFPLinearOp)
    assert model.linear.output_dtype == torch.bfloat16
    assert output.dtype == torch.bfloat16


def test_mxfp_linear_op_output_dtype_constructor_arg() -> None:
    model = LinearModule().eval()
    config = MXFPOpConfig(weight_dtype=torch.float8_e4m3fn)
    to_mxfp(
        model,
        config,
    )
    assert isinstance(model.linear, MXFPLinearOp)

    fp32_linear = MXFPLinearOp(
        model.linear.weight_qdata,
        model.linear.weight_scale,
        model.linear.bias,
        config.weight_dtype,
        config.block_size,
    )
    bf16_linear = MXFPLinearOp(
        model.linear.weight_qdata,
        model.linear.weight_scale,
        model.linear.bias,
        config.weight_dtype,
        config.block_size,
        output_dtype=torch.bfloat16,
    )

    test_input = torch.randn(4, 32)

    assert fp32_linear.output_dtype == torch.float32
    assert fp32_linear(test_input).dtype == torch.float32
    assert bf16_linear.output_dtype == torch.bfloat16
    assert bf16_linear(test_input).dtype == torch.bfloat16


def _test_mxfp_linear_export_preserves_custom_op(config: MXFPOpConfig) -> None:
    model = LinearModule().eval()
    to_mxfp(model, config)

    exported = export(model, (torch.randn(4, 32),), strict=False)

    targets = [
        node.target
        for node in exported.graph_module.graph.nodes
        if node.op == "call_function"
    ]

    assert torch.ops.tosa_mxfp.linear.default in targets


def test_mxfp8_e4m3_linear_export_preserves_custom_op() -> None:
    _test_mxfp_linear_export_preserves_custom_op(
        MXFPOpConfig(weight_dtype=torch.float8_e4m3fn)
    )


def test_mxfp4_linear_export_preserves_custom_op() -> None:
    _test_mxfp_linear_export_preserves_custom_op(
        MXFPOpConfig(weight_dtype=torch.float4_e2m1fn_x2)
    )


def test_mxfp6_e2m3_linear_export_preserves_custom_op() -> None:
    _test_mxfp_linear_export_preserves_custom_op(
        MXFPOpConfig(weight_dtype=DTYPE_FP6_E2M3)
    )


def test_mxfp6_e3m2_linear_export_preserves_custom_op() -> None:
    _test_mxfp_linear_export_preserves_custom_op(
        MXFPOpConfig(weight_dtype=DTYPE_FP6_E3M2)
    )


def test_mxfp_linear_export_preserves_inferred_bfloat16_output_dtype() -> None:
    model = LinearModule().eval().to(torch.bfloat16)
    to_mxfp(
        model,
        MXFPOpConfig(weight_dtype=torch.float8_e4m3fn),
    )

    exported = export(model, (torch.randn(4, 32, dtype=torch.bfloat16),), strict=False)

    cast_nodes = [
        node
        for node in exported.graph_module.graph.nodes
        if node.op == "call_function" and node.target == torch.ops.aten.to.dtype
    ]

    assert len(cast_nodes) == 1
    assert cast_nodes[0].args[1] == torch.bfloat16
    assert cast_nodes[0].meta["val"].dtype == torch.bfloat16
    cast_input = cast_nodes[0].args[0]
    assert isinstance(cast_input, torch.fx.Node)
    assert cast_input.target == torch.ops.tosa_mxfp.linear.default


class _LayoutBeforeMXFP(torch.nn.Module):
    def __init__(self, operation, dtype):
        super().__init__()
        self.operation = operation
        self.linear = torch.nn.Linear(64, 8)
        to_mxfp(
            self,
            MXFPOpConfig(weight_dtype=dtype),
        )

    def forward(self, x):
        if self.operation == "reshape":
            x = x.reshape(-1, 64)
        elif self.operation == "transpose":
            x = x.transpose(0, 1)
        elif self.operation in ("slice", "misaligned-slice"):
            start = 32 if self.operation == "slice" else 16
            x = x[..., start : start + 64]
        elif self.operation == "overlapping-slices":
            return self.linear(x[:, :64]), self.linear(x[:, 32:96])
        elif self.operation == "chain":
            x = x[..., 32:64]
            x = torch.cat([x, x], dim=-1).reshape(-1, 64)
        elif self.operation == "partial-concat":
            x = torch.cat([x, x, x, x], dim=-1)
        elif self.operation == "concat":
            x = torch.cat([x, x], dim=-1)
        elif self.operation == "split-blocks":
            x = x.transpose(-2, -1)
        elif self.operation == "cast":
            x = x.to(torch.bfloat16).to(torch.float32)
        elif self.operation == "chain-fanout":
            y = x.transpose(0, 1).reshape(-1, 64)
            y = torch.cat([y, y], dim=0)
            return self.linear(y), y
        elif self.operation == "fanout":
            return self.linear(x.reshape(-1, 64)), x + 1
        return self.linear(x)


_TOSA = exir_ops.backend.tosa


@pytest.mark.parametrize("format_name", MXFP_DTYPES)
@pytest.mark.parametrize(
    "operation,shape,composite_ops",
    [
        ("reshape", (2, 3, 64), (_TOSA.RESHAPE.default,)),
        ("transpose", (2, 3, 64), (_TOSA.TRANSPOSE.default,)),
        ("slice", (2, 128), None),
        ("overlapping-slices", (2, 96), (_TOSA.SLICE.default,)),
        ("chain", (2, 3, 96), (_TOSA.CONCAT.default,)),
        ("concat", (2, 32), (_TOSA.CONCAT.default,)),
        ("split-blocks", (2, 64, 8), None),
        ("misaligned-slice", (2, 128), None),
        ("partial-concat", (2, 16), None),
        ("cast", (2, 64), None),
        (
            "chain-fanout",
            (2, 3, 64),
            (_TOSA.TRANSPOSE.default, _TOSA.RESHAPE.default, _TOSA.CONCAT.default),
        ),
        ("fanout", (2, 3, 64), (_TOSA.RESHAPE.default,)),
    ],
)
def test_layout_conversion_propagation_end_to_end(
    format_name, operation, shape, composite_ops
):
    model = _LayoutBeforeMXFP(operation, MXFP_DTYPES[format_name]).eval()
    input = torch.randn(shape)
    tensor_type = TosaMxType.from_payload_format(format_name)
    spec = TosaSpecification.create_from_string(
        f"TOSA-1.1+FP+mx_common+{tensor_type.format_extension}+matmul_t+bf16"
    )
    exported = torch.export.export(model, (input,), strict=False)
    edge = to_edge_transform_and_lower(
        exported,
        partitioner=[TOSAPartitioner(TosaCompileSpec(spec))],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    )
    targets = {n.target for n in edge.exported_program().graph.nodes}
    assert executorch_call_delegate in targets
    assert exir_ops.edge.tosa_mxfp.linear.default not in targets
    with TosaReferenceModelDispatch():
        actual = edge.exported_program().module()(input)
    expected = model(input)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    if operation == "chain-fanout":
        torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
    assert edge.to_executorch().buffer
    # Inspect a second lowering without encapsulating the backend graph.
    program = to_edge(
        torch.export.export(model, (input,), strict=False),
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    ).exported_program()
    graph = ArmPassManager(TosaCompileSpec(spec)).transform_to_backend_pipeline(
        program, program.graph_module
    )
    if composite_ops:
        composite = [
            n
            for n in graph.graph.nodes
            if n.target in composite_ops and isinstance(n.meta.get("val"), TosaMxTensor)
        ]
        assert {n.target for n in composite} == set(composite_ops)
        if operation == "overlapping-slices":
            assert len(composite) == 2
            assert composite[0].args[0] is composite[1].args[0]
            casts = [n for n in graph.graph.nodes if n.target == _TOSA.CAST.default]
            assert len(casts) == 1
            assert casts[0].meta["val"].numel() == input.numel()
        if operation == "chain":
            concat = composite[0]
            cast = concat.args[0][0]
            assert cast.target == _TOSA.CAST.default
            assert cast.args[0].target == _TOSA.SLICE.default
            assert any(
                user.target == _TOSA.RESHAPE.default
                and isinstance(user.meta["val"], TosaMxTensor)
                for user in concat.users
            )
    else:
        forbidden = {
            "split-blocks": exir_ops.backend.tosa.TRANSPOSE.default,
            "slice": exir_ops.backend.tosa.SLICE.default,
            "misaligned-slice": exir_ops.backend.tosa.SLICE.default,
            "partial-concat": exir_ops.backend.tosa.CONCAT.default,
        }
        if operation in forbidden:
            assert not any(
                n.target == forbidden[operation]
                and isinstance(n.meta.get("val"), TosaMxTensor)
                for n in graph.graph.nodes
            )
        if operation == "cast":
            float_casts = [
                n
                for n in graph.graph.nodes
                if n.target
                in (
                    exir_ops.backend.tosa.CAST.default,
                    exir_ops.edge.dim_order_ops._to_dim_order_copy.default,
                )
                and not isinstance(n.meta.get("val"), TosaMxTensor)
            ]
            assert len(float_casts) == 2
            assert any(
                n.target == exir_ops.backend.tosa.CAST.default
                and isinstance(n.meta.get("val"), TosaMxTensor)
                and n.args[0] in float_casts
                for n in graph.graph.nodes
            )


class _ResizeBeforeMXFP(torch.nn.Module):
    def __init__(self, mode, size, dtype):
        super().__init__()
        self.mode = mode
        self.size = size
        self.conv = torch.nn.Conv2d(64, 8, 1)
        to_mxfp(
            self,
            MXFPOpConfig(weight_dtype=dtype),
        )

    def forward(self, x):
        y = torch.nn.functional.interpolate(x, size=self.size, mode=self.mode)
        return self.conv(y), y


@pytest.mark.parametrize("format_name", MXFP_DTYPES)
@pytest.mark.parametrize(
    "mode,size",
    [
        ("nearest", (10, 14)),
        ("nearest", (2, 3)),
        ("nearest", (8, 11)),
        ("bilinear", (8, 11)),
    ],
)
def test_resize_conversion_propagation_end_to_end(format_name, mode, size):
    model = _ResizeBeforeMXFP(mode, size, MXFP_DTYPES[format_name]).eval()
    input = torch.randn(1, 64, 5, 7)
    tensor_type = TosaMxType.from_payload_format(format_name)
    spec = TosaSpecification.create_from_string(
        f"TOSA-1.1+FP+mx_common+{tensor_type.format_extension}"
    )
    edge = to_edge_transform_and_lower(
        torch.export.export(model, (input,), strict=False),
        partitioner=[TOSAPartitioner(TosaCompileSpec(spec))],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    )
    with TosaReferenceModelDispatch():
        actual = edge.exported_program().module()(input)
    torch.testing.assert_close(actual, model(input), rtol=1e-5, atol=1e-6)
    assert edge.to_executorch().buffer
    program = to_edge(
        torch.export.export(model, (input,), strict=False),
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    ).exported_program()
    graph = ArmPassManager(TosaCompileSpec(spec)).transform_to_backend_pipeline(
        program, program.graph_module
    )
    composite_resizes = [
        n
        for n in graph.graph.nodes
        if n.target == exir_ops.backend.tosa.RESIZE.default
        and isinstance(n.meta.get("val"), TosaMxTensor)
    ]
    shrinks = size[0] * size[1] < input.shape[-2] * input.shape[-1]
    assert bool(composite_resizes) == (mode == "nearest" and not shrinks)


class _SharedMXFPInput(torch.nn.Module):
    def __init__(self, fallback=False):
        super().__init__()
        self.a = torch.nn.Linear(64, 8)
        self.b = torch.nn.Linear(64, 8)
        self.fallback = fallback
        to_mxfp(
            self,
            MXFPOpConfig(weight_dtype=torch.float4_e2m1fn_x2),
            lambda _, name: name == "a",
        )
        to_mxfp(
            self,
            MXFPOpConfig(weight_dtype=torch.float8_e4m3fn),
            lambda _, name: name == "b",
        )

    def forward(self, x):
        if self.fallback:
            x = torch.lgamma(x.abs() + 1)
        x = x.reshape(-1, 64)
        return self.a(x), self.b(x), x


@pytest.mark.parametrize("fallback", [False, True])
def test_shared_input_different_formats_and_fallback(fallback):
    model = _SharedMXFPInput(fallback).eval()
    x = torch.randn(2, 3, 64)
    spec = TosaSpecification.create_from_string(
        "TOSA-1.1+FP+mx_common+mx_fp4e2m1fn+mx_fp8e4m3fn+matmul_t"
    )
    edge = to_edge_transform_and_lower(
        torch.export.export(model, (x,), strict=False),
        partitioner=[TOSAPartitioner(TosaCompileSpec(spec))],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    )
    if fallback:
        assert any(
            "lgamma" in str(n.target) for n in edge.exported_program().graph.nodes
        )
    with TosaReferenceModelDispatch():
        actual = edge.exported_program().module()(x)
    torch.testing.assert_close(actual, model(x), rtol=1e-5, atol=1e-6)
    assert edge.to_executorch().buffer


@pytest.mark.parametrize("format_name", MXFP_DTYPES)
@pytest.mark.parametrize("role", ["act-act", "act-weight", "weight-act"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_mxfp_matmul_eager_and_export(format_name, role, dtype):
    lhs = (torch.arange(384).reshape(2, 3, 64) % 5 - 2).to(dtype)
    rhs = (torch.arange(512).reshape(1, 64, 8) % 3 - 1).to(dtype)
    model = MXFPMatmulOp(
        MXFP_DTYPES[format_name],
        MXFP_DTYPES[format_name],
        lhs_weight=lhs if role == "weight-act" else None,
        rhs_weight=rhs if role == "act-weight" else None,
    ).eval()
    args = (
        None if role == "weight-act" else lhs,
        None if role == "act-weight" else rhs,
    )
    actual = model(*args)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, lhs.float() @ rhs.float(), rtol=0, atol=0)
    exported = export(model, args, strict=False)
    matmul = next(
        node
        for node in exported.graph.nodes
        if node.target == torch.ops.tosa_mxfp.matmul.default
    )
    assert matmul.kwargs["lhs_format"] == format_name
    assert matmul.kwargs["rhs_format"] == format_name
    assert (matmul.kwargs.get("lhs_scale") is not None) == (role == "weight-act")
    assert (matmul.kwargs.get("rhs_scale") is not None) == (role == "act-weight")


def test_mxfp_matmul_mixed_formats_use_reference_rounding():
    lhs = torch.zeros(1, 32)
    lhs[0, :2] = torch.tensor([6.5, 0.5])
    rhs = torch.ones(32, 1)
    model = MXFPMatmulOp(torch.float4_e2m1fn_x2, torch.float8_e5m2)
    expected = torch.tensor([[6.5]])
    torch.testing.assert_close(model(lhs, rhs), expected, rtol=0, atol=0)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.testing.assert_close(model(lhs, rhs), expected, rtol=0, atol=0)
    graph = export(model, (lhs, rhs), strict=False).graph
    matmul = next(
        n for n in graph.nodes if n.target == torch.ops.tosa_mxfp.matmul.default
    )
    assert matmul.kwargs["lhs_format"] == "f4e2m1"
    assert matmul.kwargs["rhs_format"] == "f8e5m2"


@pytest.mark.parametrize(
    "shapes",
    [
        ((64,), (64, 8)),
        ((3, 33), (33, 8)),
        ((3, 64), (32, 8)),
        ((2, 3, 64), (3, 64, 8)),
    ],
)
def test_mxfp_matmul_rejects_invalid_shapes(shapes):
    with pytest.raises((ValueError, RuntimeError)):
        MXFPMatmulOp()(*(torch.randn(shape) for shape in shapes))


def test_mxfp_matmul_rejects_legacy_activation_scaling():
    with pytest.raises(ValueError, match="TOSA-reference activation scaling"):
        MXFPMatmulOp(activation_scaling_policy="rceil")


def test_mxfp_matmul_stays_outside_tosa_delegates():
    model = MXFPMatmulOp().eval()
    args = (torch.randn(2, 64), torch.randn(64, 8))
    edge = to_edge_transform_and_lower(
        export(model, args, strict=False),
        partitioner=[
            TOSAPartitioner(
                TosaCompileSpec("TOSA-1.1+FP+mx_common+mx_fp8e4m3fn+matmul_t")
            )
        ],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    )
    targets = {node.target for node in edge.exported_program().graph.nodes}
    assert exir_ops.edge.tosa_mxfp.matmul.default in targets
    assert executorch_call_delegate not in targets


class _MatmulModuleFrontend(torch.nn.Module):
    def __init__(self, lhs, rhs, role):
        super().__init__()
        self.matmul = Matmul(
            lhs_weight=lhs if role in ("weight-act", "weight-weight") else None,
            rhs_weight=rhs if role in ("act-weight", "weight-weight") else None,
        )

    def forward(self, lhs, rhs):
        return self.matmul(lhs, rhs)


@pytest.mark.parametrize(
    "role", ["act-act", "act-weight", "weight-act", "weight-weight"]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_matmul_module_quantization(role, dtype):
    lhs = (torch.arange(192).reshape(3, 64) % 5 - 2).to(dtype)
    rhs = (torch.arange(512).reshape(64, 8) % 3 - 1).to(dtype)
    model = _MatmulModuleFrontend(lhs, rhs, role).eval()
    args = (
        None if role in ("weight-act", "weight-weight") else lhs,
        None if role in ("act-weight", "weight-weight") else rhs,
    )
    assert model(*args).dtype == dtype
    torch.testing.assert_close(model(*args), lhs @ rhs, rtol=0, atol=0)
    to_mxfp(model, MXFPOpConfig(weight_dtype=torch.float4_e2m1fn_x2))
    assert isinstance(model.matmul, MXFPMatmulOp)
    torch.testing.assert_close(
        model(*args), (lhs.float() @ rhs.float()).to(dtype), rtol=0, atol=0
    )
    graph = export(model, args, strict=False).graph
    matmul = next(
        n for n in graph.nodes if n.target == torch.ops.tosa_mxfp.matmul.default
    )
    assert matmul.kwargs["lhs_format"] == "f4e2m1"
    assert matmul.kwargs["rhs_format"] == "f4e2m1"


@pytest.mark.parametrize(
    "role", ["act-act", "act-weight", "weight-act", "weight-weight"]
)
def test_matmul_partial_quantization_preserves_bf16(role):
    lhs = torch.ones(2, 32, dtype=torch.bfloat16)
    rhs = torch.ones(32, 8, dtype=torch.bfloat16)
    model = torch.nn.Sequential(
        _MatmulModuleFrontend(lhs, rhs, role),
        torch.nn.Linear(8, 4, bias=False, dtype=torch.bfloat16),
    ).eval()
    args = (
        None if role in ("weight-act", "weight-weight") else lhs,
        None if role in ("act-weight", "weight-weight") else rhs,
    )
    expected = model[1](model[0](*args))
    to_mxfp(model, MXFPOpConfig(), filter_fn=lambda _, name: name == "0.matmul")
    assert isinstance(model[0].matmul, MXFPMatmulOp)
    assert isinstance(model[1], torch.nn.Linear)
    actual = model[1](model[0](*args))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    exported = export(model[0], args, strict=False).module()
    torch.testing.assert_close(model[1](exported(*args)), expected, rtol=0, atol=0)


def test_matmul_module_quantization_respects_formats_and_filter():
    from torchao.quantization import quantize_

    model = torch.nn.ModuleDict({"selected": Matmul(), "untouched": Matmul()})
    quantize_(
        model,
        MXFPOpConfig(lhs_dtype=torch.float4_e2m1fn_x2, rhs_dtype=torch.float8_e5m2),
        filter_fn=lambda _, name: name == "selected",
    )
    assert isinstance(model["untouched"], Matmul)
    lhs, rhs = torch.randn(3, 64), torch.randn(64, 8)
    torch.testing.assert_close(model["untouched"](lhs, rhs), lhs @ rhs)
    graph = export(model["selected"], (lhs, rhs), strict=False).graph
    matmul = next(
        n for n in graph.nodes if n.target == torch.ops.tosa_mxfp.matmul.default
    )
    assert matmul.kwargs["lhs_format"] == "f4e2m1"
    assert matmul.kwargs["rhs_format"] == "f8e5m2"


@pytest.mark.parametrize(
    "mode,scale_byte,payload_byte",
    [(ScaleCalculationMode.RCEIL, 128, 0x55), (ScaleCalculationMode.FLOOR, 127, 0x77)],
)
def test_matmul_module_weight_scaling(mode, scale_byte, payload_byte):
    weight = torch.nn.Parameter(torch.full((32, 1), 6.5))
    model = torch.nn.ModuleDict({"matmul": Matmul(rhs_weight=weight)})
    assert model["matmul"].rhs_weight is weight
    to_mxfp(
        model,
        MXFPOpConfig(weight_dtype=torch.float4_e2m1fn_x2, weight_scaling_mode=mode),
    )
    assert (model["matmul"].rhs_payload == payload_byte).all()
    assert (model["matmul"].rhs_scale.view(torch.uint8) == scale_byte).all()


class _MixedMatmulFrontend(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(64, 32)
        self.conv = torch.nn.Conv2d(32, 32, 1)
        self.matmul = Matmul()

    def forward(self, lhs, rhs, image):
        return self.linear(lhs) + self.matmul(lhs, rhs), self.conv(image)


def test_matmul_quantization_retains_linear_and_conv2d_handlers():
    model = _MixedMatmulFrontend().eval()
    to_mxfp(model, MXFPOpConfig(weight_dtype=torch.float4_e2m1fn_x2))
    args = (torch.randn(2, 64), torch.randn(64, 32), torch.randn(1, 32, 2, 2))
    targets = {n.target for n in export(model, args, strict=False).graph.nodes}
    assert {
        torch.ops.tosa_mxfp.linear.default,
        torch.ops.tosa_mxfp.conv2d.default,
        torch.ops.tosa_mxfp.matmul.default,
    } <= targets


@pytest.mark.parametrize("operand", ["lhs_dtype", "rhs_dtype"])
def test_matmul_quantization_rejects_invalid_formats(operand):
    with pytest.raises(ValueError, match="Unsupported matmul operand dtype"):
        MXFPOpConfig(**{operand: torch.float32})


@pytest.mark.parametrize("bf16_enabled", [False, True])
def test_mxfp_linear_bf16_input_requires_extension(bf16_enabled):
    model = torch.nn.Sequential(torch.nn.Linear(32, 8, bias=False)).eval()
    to_mxfp(model, MXFPOpConfig())
    x = torch.randn(2, 32, dtype=torch.bfloat16)
    spec = "TOSA-1.1+FP+mx_common+mx_fp8e4m3fn+matmul_t"
    if bf16_enabled:
        spec += "+bf16"
    edge = to_edge_transform_and_lower(
        export(model, (x,), strict=False),
        partitioner=[TOSAPartitioner(TosaCompileSpec(spec))],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    )
    targets = {n.target for n in edge.exported_program().graph.nodes}
    assert (executorch_call_delegate in targets) == bf16_enabled
    assert (exir_ops.edge.tosa_mxfp.linear.default in targets) != bf16_enabled
