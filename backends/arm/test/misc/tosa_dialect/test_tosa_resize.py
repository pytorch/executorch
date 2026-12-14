# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import executorch.backends.arm.tosa.dialect  # noqa: F401
import pytest
import sympy  # type: ignore
import torch

from executorch.backends.arm.tosa.dialect.lib import TosaValueError
from executorch.backends.arm.tosa.resize_utils import (
    is_exact_tosa_resize_boundary_downscale_case,
)
from executorch.backends.arm.tosa.specification import (
    TosaLoweringContext,
    TosaSpecification,
)
from executorch.exir.dialects._ops import ops as exir_ops
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv


def _make_symint(
    shape_env: ShapeEnv, symbol: str, hint: int, min: int = 1, max: int = 64
) -> torch.SymInt:
    symint = shape_env.create_symintnode(sympy.Symbol(symbol), hint=hint)
    assert isinstance(symint, torch.SymInt)
    shape_env.constrain_symbol_range(
        symint.node.expr, compiler_min=min, compiler_max=max
    )
    return symint


def _expr(sym: torch.SymInt) -> sympy.Expr:
    return sympy.sympify(getattr(sym.node, "expr", sym.node._expr))


@pytest.mark.parametrize("resize_mode", ("nearest", "bilinear"))
def test_resize_rejects_exact_one_sixteenth_downscale(resize_mode: str):
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.0+INT")
    ), FakeTensorMode() as mode:
        with pytest.raises(
            TosaValueError,
            match="RESIZE downscale must be strictly greater than 1/16",
        ):
            exir_ops.backend.tosa.RESIZE.default(
                mode.from_tensor(
                    torch.randint(0, 10, (1, 3, 256, 448), dtype=torch.int8)
                ),
                [2, 32, 2, 32],
                [15, 15],
                [-15, -15],
                resize_mode=resize_mode,
            )


def test_exact_boundary_resize_case_helper_only_matches_boundary_rule():
    spec = TosaSpecification.create_from_string("TOSA-1.0+INT")
    assert is_exact_tosa_resize_boundary_downscale_case(
        input_hw=(256, 448),
        output_hw=(16, 28),
        scale=[2, 32, 2, 32],
        offset=[15, 15],
        border=[-15, -15],
        tosa_spec=spec,
    )
    assert not is_exact_tosa_resize_boundary_downscale_case(
        input_hw=(20000, 448),
        output_hw=(16, 28),
        scale=[2, 32, 2, 32],
        offset=[15, 15],
        border=[-15, -15],
        tosa_spec=spec,
    )
    assert not is_exact_tosa_resize_boundary_downscale_case(
        input_hw=(256, 448),
        output_hw=(15, 28),
        scale=[2, 32, 2, 32],
        offset=[15, 15],
        border=[-15, -15],
        tosa_spec=spec,
    )


def test_resize_rejects_scale_numerator_over_tosa_limit():
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.0+INT")
    ), FakeTensorMode() as mode:
        with pytest.raises(
            TosaValueError,
            match="RESIZE scale numerator must be <= 2048",
        ):
            exir_ops.backend.tosa.RESIZE.default(
                mode.from_tensor(torch.randint(0, 10, (1, 3, 4, 2), dtype=torch.int8)),
                # 2049 violates scale_n <= 1 << 11, while 2049/2 still stays
                # within MAX_SCALE so this test isolates the numerator rule.
                [2049, 2, 4, 2],
                [0, 0],
                [0, 0],
                resize_mode="nearest",
            )


@pytest.mark.parametrize(
    "offset,border",
    (
        ([1, 0], [-1, 0]),
        ([0, 1], [0, -1]),
    ),
)
def test_resize_rejects_non_positive_output_dimensions(offset, border):
    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.0+INT")
    ), FakeTensorMode() as mode:
        with pytest.raises(
            TosaValueError,
            match="RESIZE output dimensions must be positive",
        ):
            exir_ops.backend.tosa.RESIZE.default(
                mode.from_tensor(torch.randint(0, 10, (1, 1, 1, 1), dtype=torch.int8)),
                [1, 1, 1, 1],
                offset,
                border,
                resize_mode="nearest",
            )


def test_resize_accepts_symbolic_scale_and_border_values():
    shape_env = ShapeEnv()
    scale_y_n = _make_symint(shape_env, "scale_y_n", hint=2, min=1, max=8)
    border_y = _make_symint(shape_env, "border_y", hint=1, min=0, max=8)

    with TosaLoweringContext(
        TosaSpecification.create_from_string("TOSA-1.1+FP+shape"), shape_env
    ), FakeTensorMode(shape_env=shape_env) as mode:
        x = mode.from_tensor(torch.empty(size=(1, 3, 4, 2), dtype=torch.float32))
        output = exir_ops.backend.tosa.RESIZE.default(
            x,
            [scale_y_n, 1, 4, 2],
            [0, 0],
            [border_y, 0],
            resize_mode="nearest",
        )

    assert output.dtype == torch.float32
    assert (output.shape[0], output.shape[-1]) == (1, 2)
    assert isinstance(output.shape[1], torch.SymInt)
    assert output.shape[2] == 7
    # The output height is computed as: (input_height - 1) * scale_y_n + border_y + 1.
    # As the hegiht is a symbolic expression, we check that the expression is correct by
    # comparing it to the expected expression.
    assert str(_expr(output.shape[1])) == "(((border_y + 2*scale_y_n)//1)) + 1"


@pytest.mark.parametrize(
    "format_name", ["f4e2m1", "fp6e2m3", "fp6e3m2", "f8e4m3", "f8e5m2"]
)
@pytest.mark.parametrize(
    "scale,offset,border,rows,cols",
    [
        pytest.param(
            [2, 1, 2, 1],
            [0, 0],
            [1, 1],
            [0, 1, 1, 2, 2, 2],
            [0, 1, 1, 2, 2, 3, 3, 3],
            id="upsample",
        ),
        pytest.param(
            [1, 2, 1, 2],
            [0, 0],
            [0, 0],
            [0, 2],
            [0, 2],
            id="downsample",
        ),
        pytest.param(
            [1, 2, 1, 2],
            [1, 1],
            [0, 0],
            [1],
            [1, 3],
            id="shifted-downsample",
        ),
        pytest.param(
            [1, 2, 1, 2],
            [-1, -1],
            [0, 0],
            [0, 1],
            [0, 1, 3],
            id="negative-offset",
        ),
        pytest.param(
            [2, 3, 2, 3],
            [1, 1],
            [1, 1],
            [1, 2],
            [1, 2, 3],
            id="fractional",
        ),
    ],
)
def test_composite_nearest_copies_paired_blocks(
    format_name, scale, offset, border, rows, cols
):
    from executorch.backends.arm.tosa.tosa_mx_tensor import TosaMxTensor, TosaMxType

    tensor_type = TosaMxType.from_payload_format(format_name)
    packing = 2 if format_name == "f4e2m1" else 1
    payload = (
        torch.arange(1 * 3 * 4 * 64 // packing)
        .to(torch.uint8)
        .reshape(1, 3, 4, 64 // packing)
    )
    scales = torch.arange(24).to(torch.uint8).reshape(1, 3, 4, 2)
    x = TosaMxTensor(
        payload.view(tensor_type.payload_dtype),
        scales.view(torch.float8_e8m0fnu),
        tensor_type,
    )
    spec = TosaSpecification.create_from_string(
        f"TOSA-1.1+FP+mx_common+{tensor_type.format_extension}"
    )
    with TosaLoweringContext(spec):
        output = exir_ops.backend.tosa.RESIZE.default(
            x, scale, offset, border, resize_mode="nearest"
        )
        with pytest.raises(ValueError, match="nearest"):
            exir_ops.backend.tosa.RESIZE.default(
                x, scale, offset, border, resize_mode="bilinear"
            )
    # Expected coordinates include upward ties and edge clamping.
    rows = torch.tensor(rows)
    cols = torch.tensor(cols)
    torch.testing.assert_close(
        output.payload.view(torch.uint8), payload[:, rows][:, :, cols], rtol=0, atol=0
    )
    torch.testing.assert_close(
        output.scales.view(torch.uint8), scales[:, rows][:, :, cols], rtol=0, atol=0
    )
    with FakeTensorMode() as mode, TosaLoweringContext(spec):
        fake_output = exir_ops.backend.tosa.RESIZE.default(
            mode.from_tensor(x), scale, offset, border, resize_mode="nearest"
        )
        assert isinstance(fake_output, TosaMxTensor)
        assert isinstance(fake_output.payload, FakeTensor)
        assert isinstance(fake_output.scales, FakeTensor)
        assert fake_output.shape == output.shape
        assert fake_output.mx_type == output.mx_type
        assert fake_output.payload.shape == output.payload.shape
        assert fake_output.scales.shape == output.scales.shape
