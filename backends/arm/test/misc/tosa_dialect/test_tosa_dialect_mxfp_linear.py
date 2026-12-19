# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from executorch.backends.arm.constants import MAX_RANK
from executorch.backends.arm.tosa.dialect.lib import TosaValueError
from executorch.backends.arm.tosa.specification import (
    TosaLoweringContext,
    TosaSpecification,
)
from executorch.backends.arm.tosa.tosa_mx_tensor import (
    MXFPValueType,
    TosaMxTensor,
    TosaMxType,
)
from executorch.exir.dialects._ops import ops as exir_ops
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode


_MX_SPEC = TosaSpecification.create_from_string(
    "TOSA-1.1+FP+mx_common+mx_fp4e2m1fn+mx_fp6e2m3fn+mx_fp6e3m2fn+mx_fp8e4m3fn+mx_fp8e5m2+matmul_t"
)


def _mx_operand(shape, value_type=MXFPValueType.FP4E2M1FN):
    return exir_ops.backend.tosa.CAST.default(
        torch.empty(shape), mx_format=TosaMxType(value_type).type_id
    )


@pytest.mark.parametrize("lhs_type", list(MXFPValueType))
@pytest.mark.parametrize("rhs_type", list(MXFPValueType))
@pytest.mark.parametrize(
    "lhs_is_weight,rhs_is_weight",
    [(False, False), (False, True), (True, False)],
    ids=["activation-activation", "activation-weight", "weight-activation"],
)
def test_mx_matmul_t_formats(lhs_type, rhs_type, lhs_is_weight, rhs_is_weight):
    class Model(torch.nn.Module):
        def __init__(self, lhs_weight, rhs_weight):
            super().__init__()
            self.register_buffer("lhs_weight", lhs_weight)
            self.register_buffer("rhs_weight", rhs_weight)

        def forward(self, a, b):
            a = a if self.lhs_weight is None else self.lhs_weight
            b = b if self.rhs_weight is None else self.rhs_weight
            return torch.ops.tosa.MATMUL_T.default(a, b)

    with TosaLoweringContext(_MX_SPEC), FakeTensorMode():
        a = _mx_operand((2, 4, 64), lhs_type)
        b = _mx_operand((1, 8, 64), rhs_type)
        model = Model(a if lhs_is_weight else None, b if rhs_is_weight else None)
        graph_module = torch.fx.symbolic_trace(model)
        matmul = next(
            node
            for node in graph_module.graph.nodes
            if node.target == torch.ops.tosa.MATMUL_T.default
        )
        assert matmul.args[0].op == ("get_attr" if lhs_is_weight else "placeholder")
        assert matmul.args[1].op == ("get_attr" if rhs_is_weight else "placeholder")
        output = graph_module(
            None if lhs_is_weight else a, None if rhs_is_weight else b
        )
    assert isinstance(output, FakeTensor)
    assert not isinstance(output, TosaMxTensor)
    assert output.dtype == torch.float32
    assert output.shape == (2, 4, 8)


@pytest.mark.parametrize(
    "a_shape,b_shape,output_shape",
    [
        ((4, 32), (8, 32), (4, 8)),
        ((4, 32), (2, 8, 32), (2, 4, 8)),
        ((2, 3, 4, 32), (1, 3, 8, 32), (2, 3, 4, 8)),
        ((3, 4, 32), (2, 3, 8, 32), (2, 3, 4, 8)),
        ((1,) * (MAX_RANK - 2) + (4, 32), (8, 32), (1,) * (MAX_RANK - 2) + (4, 8)),
    ],
)
def test_mx_matmul_t_broadcasting(a_shape, b_shape, output_shape):
    with TosaLoweringContext(_MX_SPEC), FakeTensorMode():
        output = exir_ops.backend.tosa.MATMUL_T.default(
            _mx_operand(a_shape), _mx_operand(b_shape)
        )
    assert output.shape == output_shape


@pytest.mark.parametrize(
    "a_shape,b_shape,error",
    [
        ((32,), (8, 32), "logical shapes"),
        ((4, 32), (32,), "logical shapes"),
        ((4, 32), (8, 64), "logical shapes"),
        ((2, 4, 32), (3, 8, 32), "batch dimensions"),
    ],
)
def test_mx_matmul_t_rejects_incompatible_shapes(a_shape, b_shape, error):
    with TosaLoweringContext(_MX_SPEC), FakeTensorMode():
        with pytest.raises(TosaValueError, match=error):
            exir_ops.backend.tosa.MATMUL_T.default(
                _mx_operand(a_shape), _mx_operand(b_shape)
            )


@pytest.mark.parametrize("plain_lhs", [False, True])
def test_mx_matmul_t_requires_two_mx_operands(plain_lhs):
    with TosaLoweringContext(_MX_SPEC), FakeTensorMode():
        a = torch.empty(4, 32) if plain_lhs else _mx_operand((4, 32))
        b = _mx_operand((8, 32)) if plain_lhs else torch.empty(8, 32)
        with pytest.raises(TosaValueError, match="TosaMxTensor operand"):
            exir_ops.backend.tosa.MATMUL_T.default(a, b)


@pytest.mark.parametrize(
    "spec_string,error",
    [
        ("TOSA-1.1+FP+mx_common+mx_fp4e2m1fn+mx_fp8e5m2", "matmul_t extension"),
        ("TOSA-1.1+FP+mx_common+mx_fp4e2m1fn+matmul_t", "does not support"),
        ("TOSA-1.0+FP", "does not support"),
    ],
)
def test_mx_matmul_t_requires_extensions(spec_string, error):
    with FakeTensorMode():
        with TosaLoweringContext(_MX_SPEC):
            a = _mx_operand((4, 32))
            b = _mx_operand((8, 32), MXFPValueType.FP8E5M2)
        with TosaLoweringContext(TosaSpecification.create_from_string(spec_string)):
            with pytest.raises(TosaValueError, match=error):
                exir_ops.backend.tosa.MATMUL_T.default(a, b)


def test_mx_matmul_t_rejects_real_execution():
    tensor_type = TosaMxType.from_payload_format("f4e2m1")
    a = TosaMxTensor(
        torch.empty(4, 16, dtype=torch.uint8),
        torch.empty(4, 1, dtype=torch.float8_e8m0fnu),
        tensor_type,
    )
    with TosaLoweringContext(_MX_SPEC):
        with pytest.raises(NotImplementedError, match="fake execution only"):
            exir_ops.backend.tosa.MATMUL_T.default(a, a)
