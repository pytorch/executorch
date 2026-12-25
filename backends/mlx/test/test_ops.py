#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Consolidated op tests for the MLX delegate.

This file contains all op tests organized by category. Each test class inherits
from OpTestCase and can be run via the run_all_tests.py script.

Usage:
    # Run all tests (with 4 parallel workers, cleanup after)
    python -m executorch.backends.mlx.test.run_all_tests -j4 --clean-after

    # Run specific test
    python -m executorch.backends.mlx.test.run_all_tests add

    # List available tests
    python -m executorch.backends.mlx.test.run_all_tests --list

See README.md in this directory for full documentation.
"""

from typing import Callable, Dict, List, Optional, Tuple

import executorch.exir as exir
import torch
import torch.nn as nn

# Import custom ops for RoPE and KV cache tests
from executorch.backends.mlx import (  # noqa: F401 - registers mlx ops  # noqa: F401 - registers mlx.rope
    custom_ops,
    ops,
)
from executorch.backends.mlx.builder.op_helpers import torch_dtype_to_scalar_type
from executorch.backends.mlx.llm.sampling import SamplingHead
from torch.export import Dim

from .test_utils import OpTestCase, register_test


class AddTensorModel(nn.Module):
    """Add two tensors, optionally with alpha."""

    def __init__(self, alpha: Optional[float] = None):
        super().__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.alpha is not None:
            return torch.add(x, y, alpha=self.alpha)
        return x + y


class AddScalarModel(nn.Module):
    """Add tensor and scalar."""

    def __init__(self, scalar: float = 1.0):
        super().__init__()
        self.scalar = scalar

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.scalar


@register_test
class AddTest(OpTestCase):
    """Test case for add op."""

    name = "add"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        shape: Tuple[int, ...] = (2, 16, 64),
        scalar: Optional[float] = None,
        alpha: Optional[float] = None,
    ):
        self.shape = shape
        self.scalar = scalar
        self.alpha = alpha

        if alpha is not None:
            self.name = "add_alpha"
        elif scalar is not None:
            self.name = "add_scalar"
        else:
            self.name = "add"

    @classmethod
    def get_test_configs(cls) -> List["AddTest"]:
        return [
            cls(),  # tensor + tensor
            cls(scalar=2.5),  # tensor + scalar
            cls(alpha=2.0),  # tensor + alpha * tensor
        ]

    def create_model(self) -> nn.Module:
        if self.scalar is not None:
            return AddScalarModel(self.scalar)
        else:
            return AddTensorModel(self.alpha)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.shape)
        if self.scalar is not None:
            return (x,)
        else:
            y = torch.randn(self.shape)
            return (x, y)


class ReinplaceChainModel(nn.Module):
    """Elementwise chain the reinplace pass converts to in-place ops.

    Mixes a pure unary op (exp), activations (sigmoid/relu/clamp/gelu), and
    binary ops (add/mul/sub) so the chain exercises the unary, activation, and
    binary in-place handlers. Every op after the first sigmoid consumes a
    single-use temp, so all become in-place (sigmoid_/add_/relu_/mul_/clamp_/
    exp_/gelu_/sub_) and run on one rolling buffer; the terminal neg writes the
    graph output. Inputs are kept NaN/Inf-free: sigmoid -> bounded, clamp to
    [-2, 2] before exp so exp stays in [e^-2, e^2].
    """

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        s = torch.sigmoid(x)  # reads input -> fresh temp
        s = s + y  # add_
        s = torch.relu(s)  # relu_ (activation)
        s = s * y  # mul_
        s = torch.clamp(s, -2.0, 2.0)  # clamp_ (activation), bounds exp below
        s = torch.exp(s)  # exp_ (pure unary)
        s = torch.nn.functional.gelu(s)  # gelu_ (activation)
        s = s - y  # sub_
        return torch.neg(s)  # terminal output (not in-place)


@register_test
class ReinplaceChainTest(OpTestCase):
    """On-device numeric check that reinplaced (out==in) ops are correct.

    Lowers with get_default_passes() so the MLXReinplacePass + in-place handlers
    (out == in buffer donation) run through the actual MLX runtime. The
    build-level aliasing is unit-tested in test_passes.py; only on-device
    execution catches a read-after-overwrite bug from buffer reuse.
    """

    name = "reinplace_chain"
    rtol = 1e-4
    atol = 1e-4

    def create_model(self) -> nn.Module:
        return ReinplaceChainModel()

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(2, 16, 64), torch.randn(2, 16, 64))

    def get_edge_compile_config(self) -> Optional[exir.EdgeCompileConfig]:
        # Reinplace introduces non-core-ATen in-place ops (add_, sigmoid_, ...),
        # so disable the strict edge verifier — matching the production export
        # path (which also runs get_default_passes with this config).
        return exir.EdgeCompileConfig(_check_ir_validity=False, _skip_dim_order=True)

    def get_transform_passes(self) -> Optional[list]:
        from executorch.backends.mlx.passes import get_default_passes

        return get_default_passes()


class SubModel(nn.Module):
    """Model that performs element-wise subtraction, optionally with alpha."""

    def __init__(self, alpha: Optional[float] = None):
        super().__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.alpha is not None:
            return torch.sub(x, y, alpha=self.alpha)
        return torch.sub(x, y)


@register_test
class SubTest(OpTestCase):
    name = "sub"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        shape: Tuple[int, ...] = (2, 3, 4),
        scalar_sub: bool = False,
        alpha: Optional[float] = None,
    ):
        self.shape = shape
        self.scalar_sub = scalar_sub
        self.alpha = alpha
        shape_str = "x".join(str(s) for s in shape)
        if alpha is not None:
            self.name = f"sub_{shape_str}_alpha"
        elif scalar_sub:
            self.name = f"sub_{shape_str}_scalar"
        else:
            self.name = f"sub_{shape_str}"

    @classmethod
    def get_test_configs(cls) -> List["SubTest"]:
        return [
            cls(shape=(2, 3, 4)),
            cls(shape=(10,)),
            cls(shape=(4, 8)),
            cls(shape=(2, 8, 16)),
            cls(shape=(1, 128, 128)),
            cls(shape=(2, 3, 4), scalar_sub=True),
            cls(shape=(2, 3, 4), alpha=2.0),
        ]

    def create_model(self) -> nn.Module:
        return SubModel(self.alpha)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.shape)
        if self.scalar_sub:
            y = torch.randn(())
        else:
            y = torch.randn(self.shape)
        return (x, y)


class MulTensorModel(nn.Module):
    """Multiply two tensors."""

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return x * y


class MulScalarModel(nn.Module):
    """Multiply tensor and scalar."""

    def __init__(self, scalar: float = 1.0):
        super().__init__()
        self.scalar = scalar

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scalar


@register_test
class MulTest(OpTestCase):
    """Test case for mul op."""

    name = "mul"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        shape: Tuple[int, ...] = (2, 16, 64),
        scalar: Optional[float] = None,
    ):
        self.shape = shape
        self.scalar = scalar

        if scalar is not None:
            self.name = "mul_scalar"
        else:
            self.name = "mul"

    @classmethod
    def get_test_configs(cls) -> List["MulTest"]:
        return [
            cls(),
            cls(scalar=2.5),
        ]

    def create_model(self) -> nn.Module:
        if self.scalar is not None:
            return MulScalarModel(self.scalar)
        else:
            return MulTensorModel()

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.shape)
        if self.scalar is not None:
            return (x,)
        else:
            y = torch.randn(self.shape)
            return (x, y)


class DivModel(nn.Module):
    """Model that performs element-wise division."""

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.div(x, y)


@register_test
class DivTest(OpTestCase):
    name = "div"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        shape: Tuple[int, ...] = (2, 3, 4),
        scalar_divisor: bool = False,
    ):
        self.shape = shape
        self.scalar_divisor = scalar_divisor
        shape_str = "x".join(str(s) for s in shape)
        if scalar_divisor:
            self.name = f"div_{shape_str}_scalar"
        else:
            self.name = f"div_{shape_str}"

    @classmethod
    def get_test_configs(cls) -> List["DivTest"]:
        return [
            cls(shape=(2, 3, 4)),
            cls(shape=(10,)),
            cls(shape=(4, 8)),
            cls(shape=(2, 8, 16)),
            cls(shape=(1, 128, 64)),
            cls(shape=(2, 3, 4), scalar_divisor=True),
        ]

    def create_model(self) -> nn.Module:
        return DivModel()

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.shape) + 2.0
        if self.scalar_divisor:
            y = torch.randn(()) + 2.0
        else:
            y = torch.randn(self.shape) + 2.0
        return (x, y)


class ClampModel(nn.Module):
    """Model that applies clamp with min and max."""

    def __init__(self, min_val: Optional[float], max_val: Optional[float]):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, min=self.min_val, max=self.max_val)


@register_test
class ClampTest(OpTestCase):
    """Test case for clamp op with various min/max combinations."""

    name = "clamp"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        shape: Tuple[int, ...] = (2, 3, 4),
        min_val: Optional[float] = None,
        max_val: Optional[float] = None,
        dtype: torch.dtype = torch.float32,
    ):
        self.shape = shape
        self.min_val = min_val
        self.max_val = max_val
        self.dtype = dtype

        # Build descriptive name
        parts = ["clamp"]
        if min_val is not None:
            parts.append(f"min{min_val}")
        if max_val is not None:
            parts.append(f"max{max_val}")
        if min_val is None and max_val is None:
            parts.append("none")
        shape_str = "x".join(str(s) for s in shape)
        parts.append(shape_str)
        if dtype != torch.float32:
            parts.append(str(dtype).replace("torch.", ""))
        self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["ClampTest"]:
        return [
            # Only min specified
            cls(shape=(2, 3, 4), min_val=-0.5, max_val=None),
            # Only max specified
            cls(shape=(2, 3, 4), min_val=None, max_val=0.5),
            # Both min and max specified
            cls(shape=(2, 3, 4), min_val=-0.5, max_val=0.5),
            # Different shapes
            cls(shape=(10,), min_val=-1.0, max_val=1.0),
            cls(shape=(4, 8), min_val=0.0, max_val=None),  # ReLU-like
            cls(shape=(2, 8, 16), min_val=-0.25, max_val=0.75),
            # Eager clamps an int tensor with fractional bounds in float32.
            cls(shape=(4, 8), min_val=-0.5, max_val=1.5, dtype=torch.int64),
        ]

    def create_model(self) -> nn.Module:
        return ClampModel(self.min_val, self.max_val)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        if not self.dtype.is_floating_point:
            return (torch.randint(-3, 4, self.shape, dtype=self.dtype),)
        # Create inputs with values that span beyond typical clamp range
        x = torch.randn(self.shape, dtype=self.dtype) * 2  # values roughly in [-4, 4]
        return (x,)


class HardtanhModel(nn.Module):
    """Model that applies hardtanh with custom bounds."""

    def __init__(self, min_val: float, max_val: float):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.hardtanh(
            x, min_val=self.min_val, max_val=self.max_val
        )


@register_test
class HardtanhTest(OpTestCase):
    """Test case for hardtanh op with various min/max bounds."""

    name = "hardtanh"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        shape: Tuple[int, ...] = (2, 3, 4),
        min_val: float = -1.0,
        max_val: float = 1.0,
    ):
        self.shape = shape
        self.min_val = min_val
        self.max_val = max_val

        shape_str = "x".join(str(s) for s in shape)
        self.name = f"hardtanh_min{min_val}_max{max_val}_{shape_str}"

    @classmethod
    def get_test_configs(cls) -> List["HardtanhTest"]:
        return [
            # Default bounds
            cls(shape=(2, 3, 4), min_val=-1.0, max_val=1.0),
            # ReLU6
            cls(shape=(4, 8), min_val=0.0, max_val=6.0),
            # Symmetric custom bounds
            cls(shape=(10,), min_val=-2.0, max_val=2.0),
            # Asymmetric custom bounds, higher rank
            cls(shape=(2, 8, 16), min_val=-0.25, max_val=0.75),
        ]

    def create_model(self) -> nn.Module:
        return HardtanhModel(self.min_val, self.max_val)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        # Values span well beyond the bounds so clamping is actually exercised
        x = torch.randn(self.shape) * 4
        return (x,)


class LeakyReLUModel(nn.Module):
    """Model that applies leaky_relu with an optional negative slope."""

    def __init__(self, negative_slope: Optional[float] = 0.01):
        super().__init__()
        self.negative_slope = negative_slope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.negative_slope is None:
            return torch.nn.functional.leaky_relu(x)
        return torch.nn.functional.leaky_relu(x, negative_slope=self.negative_slope)


@register_test
class LeakyReLUTest(OpTestCase):
    """Test case for leaky_relu activation with various negative slopes."""

    name = "leaky_relu"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        shape: Tuple[int, ...] = (2, 3, 4),
        negative_slope: Optional[float] = 0.01,
        dtype: torch.dtype = torch.float32,
    ):
        self.shape = shape
        self.negative_slope = negative_slope
        self.dtype = dtype
        shape_str = "x".join(str(s) for s in shape)
        slope_str = "default" if negative_slope is None else f"slope{negative_slope}"
        self.name = f"leaky_relu_{slope_str}_{shape_str}"
        if dtype != torch.float32:
            # Exact: like eager, this multiplies by a float32 slope and rounds once.
            self.name += "_" + str(dtype).replace("torch.", "")
            self.rtol = self.atol = 0.0
            # The boundary casts the output anyway, so pin the cast back.
            self.expected_node_counts = {"AsTypeNode": 1}

    @classmethod
    def get_test_configs(cls) -> List["LeakyReLUTest"]:
        return [
            cls(shape=(2, 3, 4), negative_slope=0.01),
            cls(shape=(2, 3, 4), negative_slope=None),
            cls(shape=(4, 8), negative_slope=0.1),
            cls(shape=(10,), negative_slope=0.2),
            cls(shape=(10,), negative_slope=1.5),
            cls(shape=(2, 8, 16), negative_slope=0.01),
            # 1e5 overflows float16, and 0.1 is not exact in bfloat16.
            cls(shape=(10,), negative_slope=100000.0, dtype=torch.float16),
            cls(shape=(10,), negative_slope=0.1, dtype=torch.bfloat16),
        ]

    def create_model(self) -> nn.Module:
        return LeakyReLUModel(self.negative_slope)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        numel = 1
        for size in self.shape:
            numel *= size
        x = torch.linspace(-4.0, 4.0, steps=numel).reshape(self.shape).to(self.dtype)
        return (x,)


class EluModel(nn.Module):
    def __init__(self, form: str, alpha: float, scale: float, input_scale: float):
        super().__init__()
        self.form = form
        self.alpha = alpha
        self.scale = scale
        self.input_scale = input_scale

    def forward(self, x: torch.Tensor):
        # nn.ELU and F.elu reach the handler as aten.elu with 2 arguments and
        # nn.SELU, once decomposed, with 3, so the handler fills in the rest.
        if self.form == "elu":
            return nn.ELU(self.alpha)(x)
        if self.form == "selu":
            return nn.SELU()(x)
        if self.form == "default":
            return torch.ops.aten.elu.default(x)
        y = torch.ops.aten.elu.default(x, self.alpha, self.scale, self.input_scale)
        if self.form == "signs":
            # allclose treats -0.0 and 0.0 as equal, but not -inf and inf.
            return y, y.reciprocal()
        return y


@register_test
class EluTest(OpTestCase):
    name = "elu"

    def __init__(
        self,
        form="aten",
        alpha=1.0,
        scale=1.0,
        input_scale=1.0,
        dtype=torch.float32,
        multiplies=0,
    ):
        self.form = form
        self.alpha = alpha
        self.scale = scale
        self.input_scale = input_scale
        self.dtype = dtype
        dtype_str = str(dtype).replace("torch.", "")
        if form == "selu":
            # SELU uses its own fixed alpha and scale, not the ones passed here.
            self.name = f"elu_selu_{dtype_str}"
        else:
            self.name = f"elu_{form}_a{alpha}_s{scale}_i{input_scale}_{dtype_str}"
        # Each multiply by 1 is skipped.
        self.expected_node_counts = {"MultiplyNode": multiplies}
        if dtype in (torch.float16, torch.bfloat16):
            self.expected_node_counts["AsTypeNode"] = 2
        if dtype == torch.bfloat16:
            # Exact: like eager, this computes in float32 and rounds once.
            self.rtol = self.atol = 0.0
        elif dtype == torch.float16:
            self.rtol = self.atol = 1e-3

    @classmethod
    def get_test_configs(cls) -> List["EluTest"]:
        return [
            cls(),
            cls(alpha=0.5, multiplies=1),
            cls(scale=2.0, multiplies=2),
            cls(alpha=2.0, scale=0.5, multiplies=1),
            cls(alpha=1.5, scale=1.0507, input_scale=0.8, multiplies=3),
            cls(input_scale=float("inf"), multiplies=1),
            cls(alpha=float("inf"), multiplies=1),
            cls(dtype=torch.bfloat16),
            # bfloat16 cannot hold scale or input_scale, so this checks that
            # they are rounded to float32.
            cls(
                alpha=1.5,
                scale=1.0507,
                input_scale=0.8,
                dtype=torch.bfloat16,
                multiplies=3,
            ),
            # Eager computes float16 in float32. Here alpha, an intermediate
            # exp and some results overflow float16.
            cls(alpha=100000.0, dtype=torch.float16, multiplies=1),
            cls(alpha=0.001, input_scale=-12.0, dtype=torch.float16, multiplies=2),
            # At -0.0 and 0.0, the negative branch would give the opposite sign here.
            cls(form="signs", alpha=0.001, input_scale=-12.0, multiplies=2),
            # Eager rounds scale to float32 1.0 before multiplying by alpha.
            cls(alpha=torch.finfo(torch.float32).max, scale=1.00000003, multiplies=1),
            cls(form="default"),
            cls(form="elu"),
            cls(form="elu", alpha=0.3, multiplies=1),
            cls(form="selu", multiplies=2),
            cls(form="selu", dtype=torch.bfloat16, multiplies=2),
        ]

    def create_model(self) -> nn.Module:
        return EluModel(self.form, self.alpha, self.scale, self.input_scale)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.linspace(-6.0, 6.0, steps=96)
        # Eager gives 0 at 0 even when input_scale is inf, so test zeros.
        x[47:49] = torch.tensor([-0.0, 0.0])
        if self.dtype == torch.bfloat16:
            # expm1 keeps this and exp(x) - 1 gives 0, so the exact check sees it.
            x[46] = -1e-8
        return (x.reshape(2, 3, 16).to(self.dtype),)


@register_test
class SiluRoundingTest(OpTestCase):
    name = "silu_rounding"
    expected_node_counts = {"SiluNode": 1}
    rtol = 0.0
    atol = 0.0

    def __init__(self, dtype: torch.dtype):
        self.dtype = dtype
        self.name = f"silu_{str(dtype).removeprefix('torch.')}_rounding"

    @classmethod
    def get_test_configs(cls) -> List["SiluRoundingTest"]:
        return [cls(torch.float16), cls(torch.bfloat16)]

    def create_model(self) -> nn.Module:
        return nn.SiLU()

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        # At -20 (FP16) and -88 (BF16), SiLU survives a sigmoid underflow.
        return (
            torch.tensor([-88.0, -20.0, -6.0, -4.0, -2.0, 0.5, 6.0], dtype=self.dtype),
        )


class GELUModel(nn.Module):
    """Simple model using GELU activation."""

    def __init__(self, approximate: str = "none"):
        super().__init__()
        self.gelu = nn.GELU(approximate=approximate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gelu(x)


@register_test
class GELUTest(OpTestCase):
    """Test case for GELU activation."""

    name = "gelu"

    def __init__(self, shape: Tuple[int, ...] = (2, 16, 64), approximate: str = "none"):
        self.shape = shape
        self.approximate = approximate
        self.name = f"gelu_{approximate}" if approximate != "none" else "gelu"

    @classmethod
    def get_test_configs(cls) -> List["GELUTest"]:
        return [
            cls(),
            cls(shape=(4, 32, 128)),
            cls(approximate="tanh"),
            cls(shape=(4, 32, 128), approximate="tanh"),
        ]

    def create_model(self) -> nn.Module:
        return GELUModel(approximate=self.approximate)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.shape)
        return (x,)


class SoftmaxModel(nn.Module):
    """Model that performs softmax along a specified dimension."""

    def __init__(self, dim: int = -1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.softmax(x, dim=self.dim)


@register_test
class SoftmaxTest(OpTestCase):
    """Test case for softmax op."""

    name = "softmax"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        shape: Tuple[int, ...] = (2, 3, 4),
        dim: int = -1,
    ):
        self.shape = shape
        self.dim = dim
        shape_str = "x".join(str(s) for s in shape)
        self.name = f"softmax_{shape_str}_dim{dim}"

    @classmethod
    def get_test_configs(cls) -> List["SoftmaxTest"]:
        return [
            cls(shape=(2, 3, 4), dim=-1),
            cls(shape=(2, 3, 4), dim=1),
            cls(shape=(4, 8), dim=-1),
            cls(shape=(2, 4, 8, 16), dim=-1),
        ]

    def create_model(self) -> nn.Module:
        return SoftmaxModel(dim=self.dim)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.shape)
        return (x,)


class LogSoftmaxModel(nn.Module):
    """Model that applies log_softmax."""

    def __init__(self, dim: int = -1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.log_softmax(x, dim=self.dim)


@register_test
class LogSoftmaxTest(OpTestCase):
    name = "log_softmax"
    rtol = 1e-5
    atol = 1e-5

    def __init__(self, shape: Tuple[int, ...] = (2, 3, 4), dim: int = -1):
        self.shape = shape
        self.dim = dim
        shape_str = "x".join(str(s) for s in shape)
        self.name = f"log_softmax_{shape_str}_dim{dim}"

    @classmethod
    def get_test_configs(cls) -> List["LogSoftmaxTest"]:
        return [
            cls(shape=(2, 3, 4), dim=-1),
            cls(shape=(10,), dim=0),
            cls(shape=(4, 8), dim=1),
            cls(shape=(2, 8, 16), dim=1),
            cls(shape=(1, 128, 512), dim=-1),
        ]

    def create_model(self) -> nn.Module:
        return LogSoftmaxModel(dim=self.dim)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.shape)
        return (x,)


class SqueezeModel(nn.Module):
    """Model that squeezes a tensor at specified dimensions."""

    def __init__(self, dims: Optional[Tuple[int, ...]] = None):
        super().__init__()
        self.dims = dims

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dims is None:
            return torch.squeeze(x)
        else:
            return torch.squeeze(x, dim=self.dims)


@register_test
class SqueezeTest(OpTestCase):
    """Test case for squeeze op."""

    name = "squeeze"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        shape: Tuple[int, ...] = (1, 3, 1, 4),
        dims: Optional[Tuple[int, ...]] = (0, 2),
    ):
        self.shape = shape
        self.dims = dims
        shape_str = "x".join(str(s) for s in shape)
        if dims is None:
            dims_str = "all"
        elif len(dims) == 0:
            dims_str = "empty"
        else:
            dims_str = "_".join(str(d) for d in dims)
        self.name = f"squeeze_{shape_str}_dims{dims_str}"

    @classmethod
    def get_test_configs(cls) -> List["SqueezeTest"]:
        return [
            cls(shape=(1, 3, 1, 4), dims=(0, 2)),
            cls(shape=(1, 5, 1, 1), dims=(0,)),
            cls(shape=(3, 1, 4), dims=(1,)),
            cls(shape=(1, 1, 8), dims=(0, 1)),
            cls(shape=(2, 1, 3, 1), dims=(1, 3)),
            # Squeeze all singleton dims (no dims specified)
            cls(shape=(1, 3, 1, 4), dims=None),
            # Dims include non-size-1 axes (should be no-op for those axes)
            cls(shape=(1, 1, 1, 8198), dims=(0, 1, 2, 3)),
        ]

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.shape)
        return (x,)

    def create_model(self) -> nn.Module:
        return SqueezeModel(self.dims)


class UnsqueezeModel(nn.Module):
    """Model that unsqueezes a tensor at a given dimension."""

    def __init__(self, dim: int = 0):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(self.dim)


@register_test
class UnsqueezeTest(OpTestCase):
    """Test case for unsqueeze op."""

    name = "unsqueeze"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        shape: Tuple[int, ...] = (2, 16, 64),
        dim: int = 0,
    ):
        self.shape = shape
        self.dim = dim
        self.name = f"unsqueeze_dim{dim}"

    @classmethod
    def get_test_configs(cls) -> List["UnsqueezeTest"]:
        return [
            cls(dim=0),
            cls(dim=1),
            cls(dim=-1),
        ]

    def create_model(self) -> nn.Module:
        return UnsqueezeModel(self.dim)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.shape)
        return (x,)


class PermuteModel(nn.Module):
    """Model that permutes tensor dimensions."""

    def __init__(self, dims: Tuple[int, ...] = (0, 2, 1, 3)):
        super().__init__()
        self.dims = dims

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(self.dims)


class TransposeModel(nn.Module):
    """Model that transposes two dimensions."""

    def __init__(self, dim0: int = 1, dim1: int = 2):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(self.dim0, self.dim1)


@register_test
class PermuteTest(OpTestCase):
    """Test case for permute and transpose ops."""

    name = "permute"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        shape: Tuple[int, ...] = (2, 8, 16, 64),
        variant: str = "permute",
        permute_dims: Tuple[int, ...] = (0, 2, 1, 3),
        transpose_dims: Tuple[int, int] = (1, 2),
    ):
        self.shape = shape
        self.variant = variant
        self.permute_dims = permute_dims
        self.transpose_dims = transpose_dims

        if variant == "transpose":
            self.name = "transpose"
        else:
            self.name = "permute"

    @classmethod
    def get_test_configs(cls) -> List["PermuteTest"]:
        return [
            cls(variant="permute", permute_dims=(0, 2, 1, 3)),
            cls(variant="transpose", transpose_dims=(1, 2)),
        ]

    def create_model(self) -> nn.Module:
        if self.variant == "transpose":
            return TransposeModel(self.transpose_dims[0], self.transpose_dims[1])
        else:
            return PermuteModel(self.permute_dims)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.shape)
        return (x,)


class NarrowModel(nn.Module):
    """Model that narrows a tensor along a dimension."""

    def __init__(self, dim: int, start: int, length: int):
        super().__init__()
        self.dim = dim
        self.start = start
        self.length = length

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.narrow(self.dim, self.start, self.length)


@register_test
class NarrowTest(OpTestCase):
    """Test case for tensor.narrow()."""

    name = "narrow"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        shape: Tuple[int, ...] = (4, 16, 8),
        dim: int = 1,
        start: int = 2,
        length: int = 8,
    ):
        self.shape = shape
        self.dim = dim
        self.start = start
        self.length = length
        self.name = f"narrow_dim{dim}_start{start}_len{length}"

    @classmethod
    def get_test_configs(cls) -> List["NarrowTest"]:
        return [
            cls(shape=(4, 16, 8), dim=1, start=2, length=8),
            cls(shape=(8, 8), dim=0, start=1, length=4),
            cls(shape=(2, 32, 4), dim=1, start=0, length=16),
        ]

    def create_model(self) -> nn.Module:
        return NarrowModel(self.dim, self.start, self.length)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.shape)
        return (x,)


class SelectModel(nn.Module):
    """Model that selects a single index along a dimension.

    torch.select(input, dim, index) returns input[..., index, ...] where
    the indexing happens at dimension `dim`. The selected dimension is removed.
    Maps to aten.select_copy.int -> MLX take(array, index, axis).
    """

    def __init__(self, dim: int, index: int):
        super().__init__()
        self.dim = dim
        self.index = index

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.select(x, self.dim, self.index)


@register_test
class SelectTest(OpTestCase):
    """Test case for torch.select (aten.select_copy.int -> TakeNode)."""

    name = "select"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        shape: Tuple[int, ...] = (4, 8, 16),
        dim: int = 1,
        index: int = 3,
    ):
        self.shape = shape
        self.dim = dim
        self.index = index
        self.name = f"select_dim{dim}_idx{index}"

    @classmethod
    def get_test_configs(cls) -> List["SelectTest"]:
        return [
            cls(shape=(4, 8, 16), dim=0, index=2),
            cls(shape=(4, 8, 16), dim=1, index=3),
            cls(shape=(4, 8, 16), dim=2, index=0),
            cls(shape=(4, 8, 16), dim=-1, index=5),
            cls(shape=(2, 3), dim=0, index=1),
        ]

    def create_model(self) -> nn.Module:
        return SelectModel(self.dim, self.index)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.shape)
        return (x,)


class SliceModel(nn.Module):
    """Model that slices a tensor along dimension 1."""

    def __init__(self, start: int, stop: int):
        super().__init__()
        self.start = start
        self.stop = stop

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, self.start : self.stop]


class SliceDim0Model(nn.Module):
    """Model that slices a tensor along dimension 0."""

    def __init__(self, start: int, stop: int):
        super().__init__()
        self.start = start
        self.stop = stop

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[self.start : self.stop]


@register_test
class SliceTest(OpTestCase):
    """Test case for tensor slicing."""

    name = "slice"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        shape: Tuple[int, ...] = (4, 16, 8),
        dim: int = 1,
        start: int = 2,
        stop: int = 10,
    ):
        self.shape = shape
        self.dim = dim
        self.start = start
        self.stop = stop
        self.name = f"slice_dim{dim}_{start}to{stop}"

    @classmethod
    def get_test_configs(cls) -> List["SliceTest"]:
        return [
            cls(shape=(4, 16, 8), dim=1, start=2, stop=10),
            cls(shape=(8, 8), dim=0, start=1, stop=5),
            cls(shape=(2, 32, 4), dim=1, start=0, stop=16),
        ]

    def create_model(self) -> nn.Module:
        if self.dim == 0:
            return SliceDim0Model(self.start, self.stop)
        return SliceModel(self.start, self.stop)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.shape)
        return (x,)


class RepeatModel(nn.Module):
    """Model that repeats a tensor along specified dimensions."""

    def __init__(self, repeats: Tuple[int, ...]):
        super().__init__()
        self.repeats = repeats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.repeat(*self.repeats)


@register_test
class RepeatTest(OpTestCase):
    """Test case for tensor.repeat()."""

    name = "repeat"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        input_shape: Tuple[int, ...] = (2, 3, 4),
        repeats: Tuple[int, ...] = (2, 1, 3),
    ):
        self.input_shape = input_shape
        self.repeats = repeats
        repeat_str = "x".join(str(r) for r in repeats)
        self.name = f"repeat_{repeat_str}"

    @classmethod
    def get_test_configs(cls) -> List["RepeatTest"]:
        return [
            cls(input_shape=(2, 3), repeats=(2, 3)),
            cls(input_shape=(2, 3, 4), repeats=(1, 2, 1)),
            cls(input_shape=(4, 4), repeats=(3, 3)),
        ]

    def create_model(self) -> nn.Module:
        return RepeatModel(self.repeats)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.input_shape)
        return (x,)


class RollModel(nn.Module):
    """Model that rolls a tensor along specified dimensions."""

    def __init__(self, shifts: Tuple[int, ...], dims: Tuple[int, ...]):
        super().__init__()
        self.shifts = shifts
        self.dims = dims

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.roll(x, shifts=self.shifts, dims=self.dims)


@register_test
class RollTest(OpTestCase):
    """Test case for torch.roll()."""

    name = "roll"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        input_shape: Tuple[int, ...] = (4, 5),
        shifts: Tuple[int, ...] = (1,),
        dims: Tuple[int, ...] = (0,),
    ):
        self.input_shape = input_shape
        self.shifts = shifts
        self.dims = dims
        shift_str = ",".join(str(s) for s in shifts)
        dim_str = ",".join(str(d) for d in dims)
        self.name = f"roll_shift({shift_str})_dim({dim_str})"

    @classmethod
    def get_test_configs(cls) -> List["RollTest"]:
        return [
            cls(input_shape=(8,), shifts=(2,), dims=(0,)),
            cls(input_shape=(4, 5), shifts=(1,), dims=(0,)),
            cls(input_shape=(4, 5), shifts=(-2,), dims=(1,)),
            cls(input_shape=(3, 4, 5), shifts=(3,), dims=(2,)),
            cls(input_shape=(3, 4, 5), shifts=(1, 2), dims=(0, 2)),
            cls(input_shape=(3, 4, 5), shifts=(-1, -2, -3), dims=(0, 1, 2)),
            cls(input_shape=(3, 4, 5), shifts=(2,), dims=(-1,)),
        ]

    def create_model(self) -> nn.Module:
        return RollModel(self.shifts, self.dims)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.input_shape)
        return (x,)


class CatNModel(nn.Module):
    """Model that concatenates N tensors along a dimension."""

    def __init__(self, dim: int = 0, n: int = 3):
        super().__init__()
        self.dim = dim
        self.n = n

    def forward(self, *tensors: torch.Tensor) -> torch.Tensor:
        return torch.cat(tensors[: self.n], dim=self.dim)


@register_test
class CatTest(OpTestCase):
    name = "cat"
    rtol = 1e-5
    atol = 1e-5

    def __init__(self, shapes: List[Tuple[int, ...]], dim: int = 0, tag: str = ""):
        self.shapes = shapes
        self.dim = dim
        self.name = f"cat_{tag}" if tag else "cat"

    @classmethod
    def get_test_configs(cls) -> List["CatTest"]:
        return [
            cls(shapes=[(2, 3), (4, 3), (1, 3)], dim=0, tag="2d_dim0"),
            cls(shapes=[(3, 2), (3, 4), (3, 1)], dim=1, tag="2d_dim1"),
            cls(shapes=[(2, 3, 4), (5, 3, 4), (3, 3, 4)], dim=0, tag="3d_dim0"),
            cls(shapes=[(3, 4), (2, 4)], dim=0, tag="two_tensors"),
            cls(shapes=[(3, 2, 4), (3, 5, 4), (3, 1, 4)], dim=-2, tag="neg_dim"),
        ]

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return tuple(torch.randn(s) for s in self.shapes)

    def create_model(self) -> nn.Module:
        return CatNModel(dim=self.dim, n=len(self.shapes))


class WhereModel(nn.Module):
    """Model that conditionally selects from x or y based on condition."""

    def forward(
        self, condition: torch.Tensor, x: torch.Tensor, y: torch.Tensor
    ) -> torch.Tensor:
        return torch.where(condition, x, y)


@register_test
class WhereTest(OpTestCase):
    """Test case for where op."""

    name = "where"
    rtol = 1e-5
    atol = 1e-5

    def __init__(self, shape: Tuple[int, ...] = (2, 3, 4)):
        self.shape = shape
        shape_str = "x".join(str(s) for s in shape)
        self.name = f"where_{shape_str}"

    @classmethod
    def get_test_configs(cls) -> List["WhereTest"]:
        return [
            cls(shape=(2, 3, 4)),
            cls(shape=(4, 8)),
            cls(shape=(2, 8, 16, 16)),
            cls(shape=(1, 1, 128, 128)),
        ]

    def create_model(self) -> nn.Module:
        return WhereModel()

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        condition = torch.rand(self.shape) > 0.5
        x = torch.randn(self.shape)
        y = torch.randn(self.shape)
        return (condition, x, y)


class PadModel(nn.Module):
    """Model that pads a tensor with a constant value."""

    def __init__(self, pad: Tuple[int, ...], value: float = 0.0):
        super().__init__()
        self.pad = pad
        self.value = value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.pad(x, self.pad, mode="constant", value=self.value)


@register_test
class PadTest(OpTestCase):
    name = "pad"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        shape: Tuple[int, ...] = (2, 3, 4),
        pad: Tuple[int, ...] = (1, 1, 1, 1),
        value: float = 0.0,
    ):
        self.shape = shape
        self.pad = pad
        self.value = value
        shape_str = "x".join(str(s) for s in shape)
        pad_str = "_".join(str(p) for p in pad)
        self.name = f"pad_{shape_str}_p{pad_str}_v{int(value)}"

    @classmethod
    def get_test_configs(cls) -> List["PadTest"]:
        return [
            cls(shape=(2, 3, 4), pad=(1, 1, 1, 1), value=0.0),
            cls(shape=(10,), pad=(2, 3), value=0.0),
            cls(shape=(4, 8), pad=(1, 2), value=0.0),
            cls(shape=(2, 8, 16), pad=(1, 1, 2, 2), value=0.0),
            cls(shape=(1, 3, 32, 32), pad=(1, 1, 1, 1), value=0.0),
            cls(shape=(2, 3, 4), pad=(1, 1, 1, 1), value=1.0),
        ]

    def create_model(self) -> nn.Module:
        return PadModel(self.pad, self.value)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.shape)
        return (x,)


class LinearModel(nn.Module):
    """Simple linear layer for testing."""

    def __init__(
        self, in_features: int = 64, out_features: int = 128, bias: bool = True
    ):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


@register_test
class LinearTest(OpTestCase):
    """Test case for nn.Linear."""

    name = "linear"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        in_features: int = 64,
        out_features: int = 128,
        batch_size: int = 2,
        seq_len: int = 16,
        bias: bool = True,
    ):
        self.in_features = in_features
        self.out_features = out_features
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.bias = bias

        if not bias:
            self.name = "linear_no_bias"
        else:
            self.name = "linear"

    @classmethod
    def get_test_configs(cls) -> List["LinearTest"]:
        return [
            cls(),
            cls(bias=False),
        ]

    def create_model(self) -> nn.Module:
        return LinearModel(self.in_features, self.out_features, bias=self.bias)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.batch_size, self.seq_len, self.in_features)
        return (x,)


class EmbeddingModel(nn.Module):
    """Simple embedding layer for testing."""

    def __init__(self, num_embeddings: int = 1000, embedding_dim: int = 64):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embedding(x)


@register_test
class EmbeddingTest(OpTestCase):
    """Test case for nn.Embedding."""

    name = "embedding"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        num_embeddings: int = 1000,
        embedding_dim: int = 64,
        batch_size: int = 2,
        seq_len: int = 16,
    ):
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.name = "embedding"

    @classmethod
    def get_test_configs(cls) -> List["EmbeddingTest"]:
        return [
            cls(),
            cls(num_embeddings=512, embedding_dim=128),
        ]

    def create_model(self) -> nn.Module:
        return EmbeddingModel(self.num_embeddings, self.embedding_dim)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randint(0, self.num_embeddings, (self.batch_size, self.seq_len))
        return (x,)


@register_test
class DynamicPoolTest(OpTestCase):
    name = "dynamic_pool"
    rtol = 1e-5
    atol = 1e-5

    def __init__(self, tag, pool, spatial, *, fast_path, spatial_mode="even"):
        self.name = f"dynamic_pool_{tag}"
        self.pool = pool
        self.spatial = spatial
        self.spatial_mode = spatial_mode
        self.expected_node_counts = {
            "ReshapeNode": int(fast_path),
            "AsStridedNode": int(not fast_path),
            "SymSizeNode": len(self.get_dynamic_shapes()["input"]),
        }

    @classmethod
    def get_test_configs(cls) -> List["DynamicPoolTest"]:
        return [
            cls("max2d_even", nn.MaxPool2d(2), (8, 10), fast_path=True),
            cls(
                "max2d_unconstrained",
                nn.MaxPool2d(2),
                (8, 10),
                fast_path=False,
                spatial_mode="any",
            ),
            cls("max2d_overlap", nn.MaxPool2d(3, 2, 1), (8, 10), fast_path=False),
            cls("avg2d_padded", nn.AvgPool2d(2, 2, 1), (8, 10), fast_path=True),
            # torch.export specializes the length of MaxPool1d.
            cls(
                "max1d_batch",
                nn.MaxPool1d(2),
                (8,),
                fast_path=True,
                spatial_mode="static",
            ),
            cls("avg1d", nn.AvgPool1d(3, 2, 1), (8,), fast_path=False),
            cls("avg3d", nn.AvgPool3d(2), (8, 10, 12), fast_path=True),
            cls("max3d", nn.MaxPool3d(3, 2, 1), (8, 10, 12), fast_path=False),
        ]

    def create_model(self) -> nn.Module:
        return self.pool

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(2, 3, *self.spatial),)

    def create_test_inputs(self) -> Tuple[torch.Tensor, ...]:
        step = {"static": 0, "even": 2, "any": 3}[self.spatial_mode]
        return (torch.randn(3, 3, *(size + step for size in self.spatial)),)

    def get_dynamic_shapes(self) -> Dict:
        dims = {0: Dim("batch", min=1, max=4)}
        if self.spatial_mode == "static":
            return {"input": dims}
        for axis in range(2, 2 + len(self.spatial)):
            name = f"size_{axis}"
            dims[axis] = (
                2 * Dim(name, min=3, max=8)
                if self.spatial_mode == "even"
                else Dim(name, min=6, max=16)
            )
        return {"input": dims}


class MaxPool1dModel(nn.Module):
    def __init__(self, kernel_size, stride=None, padding=0):
        super().__init__()
        self.pool = nn.MaxPool1d(kernel_size, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(x)


@register_test
class MaxPool1dTest(OpTestCase):
    name = "max_pool1d"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        kernel_size=2,
        stride=2,
        padding=0,
        in_channels: int = 8,
        seq_len: int = 32,
        batch_size: int = 1,
        tag: str = "",
    ):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.in_channels = in_channels
        self.seq_len = seq_len
        self.batch_size = batch_size

        if tag:
            self.name = f"max_pool1d_{tag}"
        else:
            parts = ["max_pool1d", f"k{kernel_size}", f"s{stride}"]
            if padding != 0:
                parts.append(f"p{padding}")
            self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["MaxPool1dTest"]:
        return [
            # Fast path: kernel == stride
            cls(kernel_size=2, stride=2),
            # General path: overlapping windows with padding
            cls(kernel_size=3, stride=2, padding=1),
            # Fast path: larger kernel
            cls(kernel_size=4, stride=4, seq_len=64),
            # stride=None (defaults to kernel_size)
            cls(kernel_size=4, stride=None, seq_len=64, tag="stride_none"),
            # Single channel
            cls(kernel_size=2, stride=2, in_channels=1, tag="c1"),
            # Global pooling: kernel == spatial size
            cls(kernel_size=32, stride=32, tag="global"),
            # Batch > 1
            cls(kernel_size=2, stride=2, batch_size=4, tag="batch4"),
            # Stride > kernel (gaps between windows)
            cls(kernel_size=2, stride=3, seq_len=32, tag="stride_gt_kernel"),
        ]

    def create_model(self) -> nn.Module:
        return MaxPool1dModel(self.kernel_size, self.stride, self.padding)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(self.batch_size, self.in_channels, self.seq_len),)


class MaxPool2dModel(nn.Module):
    def __init__(self, kernel_size, stride=None, padding=0):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(x)


@register_test
class MaxPool2dTest(OpTestCase):
    name = "max_pool2d"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        kernel_size=2,
        stride=2,
        padding=0,
        in_channels: int = 16,
        input_size: Tuple[int, int] = (32, 32),
        batch_size: int = 1,
        tag: str = "",
    ):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.in_channels = in_channels
        self.input_size = input_size
        self.batch_size = batch_size

        if tag:
            self.name = f"max_pool2d_{tag}"
        else:
            parts = ["max_pool2d", f"k{kernel_size}", f"s{stride}"]
            if padding != 0:
                parts.append(f"p{padding}")
            parts.append(f"{input_size[0]}x{input_size[1]}")
            self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["MaxPool2dTest"]:
        return [
            # Fast path: kernel == stride, evenly divisible
            cls(kernel_size=2, stride=2, input_size=(32, 32)),
            # General path: overlapping windows
            cls(kernel_size=3, stride=2, padding=1, input_size=(32, 32)),
            # Fast path: 4x4 pooling
            cls(kernel_size=4, stride=4, input_size=(64, 64)),
            # General path: stride != kernel, no padding
            cls(kernel_size=3, stride=1, input_size=(16, 16)),
            # Batch > 1
            cls(kernel_size=2, stride=2, input_size=(32, 32), batch_size=4),
            # stride=None (defaults to kernel_size)
            cls(kernel_size=2, stride=None, input_size=(32, 32), tag="stride_none"),
            # Single channel
            cls(kernel_size=2, stride=2, in_channels=1, input_size=(16, 16), tag="c1"),
            # Global pooling
            cls(kernel_size=8, stride=8, input_size=(8, 8), tag="global"),
            # Non-square kernel/stride
            cls(
                kernel_size=(2, 3),
                stride=(2, 3),
                input_size=(16, 18),
                tag="nonsquare_fast",
            ),
            cls(
                kernel_size=(3, 2),
                stride=(1, 2),
                padding=(1, 0),
                input_size=(16, 16),
                tag="nonsquare_general",
            ),
            # Stride > kernel (gaps between windows)
            cls(kernel_size=2, stride=3, input_size=(16, 16), tag="stride_gt_kernel"),
            # Non-square input with square kernel
            cls(kernel_size=2, stride=2, input_size=(16, 32), tag="nonsquare_input"),
        ]

    def create_model(self) -> nn.Module:
        return MaxPool2dModel(self.kernel_size, self.stride, self.padding)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (
            torch.randn(
                self.batch_size,
                self.in_channels,
                self.input_size[0],
                self.input_size[1],
            ),
        )


class MaxPool3dModel(nn.Module):
    def __init__(self, kernel_size, stride=None, padding=0):
        super().__init__()
        self.pool = nn.MaxPool3d(kernel_size, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(x)


@register_test
class MaxPool3dTest(OpTestCase):
    name = "max_pool3d"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        kernel_size=2,
        stride=2,
        padding=0,
        in_channels: int = 8,
        input_size: Tuple[int, int, int] = (8, 16, 16),
        batch_size: int = 1,
        tag: str = "",
    ):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.in_channels = in_channels
        self.input_size = input_size
        self.batch_size = batch_size

        if tag:
            self.name = f"max_pool3d_{tag}"
        else:
            parts = ["max_pool3d", f"k{kernel_size}", f"s{stride}"]
            if padding != 0:
                parts.append(f"p{padding}")
            self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["MaxPool3dTest"]:
        return [
            # Fast path: kernel == stride
            cls(kernel_size=2, stride=2),
            # General path: overlapping windows with padding
            cls(kernel_size=3, stride=2, padding=1),
            # Batch > 1
            cls(kernel_size=2, stride=2, batch_size=2, tag="batch2"),
            # Single channel
            cls(kernel_size=2, stride=2, in_channels=1, tag="c1"),
            # Non-cubic kernel/stride
            cls(
                kernel_size=(2, 2, 4),
                stride=(2, 2, 4),
                input_size=(8, 16, 16),
                tag="noncubic_fast",
            ),
            # Stride > kernel
            cls(
                kernel_size=2, stride=3, input_size=(8, 16, 16), tag="stride_gt_kernel"
            ),
            # stride=None (defaults to kernel_size)
            cls(kernel_size=2, stride=None, tag="stride_none"),
            # Global pooling: kernel == spatial
            cls(
                kernel_size=(8, 16, 16),
                stride=(8, 16, 16),
                input_size=(8, 16, 16),
                tag="global",
            ),
            # Non-cubic general path (stride != kernel)
            cls(
                kernel_size=(3, 2, 2),
                stride=(1, 2, 2),
                padding=(1, 0, 0),
                input_size=(8, 16, 16),
                tag="noncubic_general",
            ),
            # Non-cubic input with cubic kernel
            cls(kernel_size=2, stride=2, input_size=(4, 8, 16), tag="nonsquare_input"),
        ]

    def create_model(self) -> nn.Module:
        return MaxPool3dModel(self.kernel_size, self.stride, self.padding)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (
            torch.randn(
                self.batch_size,
                self.in_channels,
                *self.input_size,
            ),
        )


class AvgPool1dModel(nn.Module):
    def __init__(self, kernel_size, stride=None, padding=0):
        super().__init__()
        self.pool = nn.AvgPool1d(kernel_size, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(x)


@register_test
class AvgPool1dTest(OpTestCase):
    name = "avg_pool1d"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        kernel_size=2,
        stride=2,
        padding=0,
        in_channels: int = 8,
        seq_len: int = 32,
        batch_size: int = 1,
        tag: str = "",
    ):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.in_channels = in_channels
        self.seq_len = seq_len
        self.batch_size = batch_size

        if tag:
            self.name = f"avg_pool1d_{tag}"
        else:
            parts = ["avg_pool1d", f"k{kernel_size}", f"s{stride}"]
            if padding != 0:
                parts.append(f"p{padding}")
            self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["AvgPool1dTest"]:
        return [
            # Fast path: kernel == stride
            cls(kernel_size=2, stride=2),
            # General path: overlapping windows with padding
            cls(kernel_size=3, stride=2, padding=1),
            # Fast path: larger kernel
            cls(kernel_size=4, stride=4, seq_len=64),
            # stride=None (defaults to kernel_size)
            cls(kernel_size=4, stride=None, seq_len=64, tag="stride_none"),
            # Single channel
            cls(kernel_size=2, stride=2, in_channels=1, tag="c1"),
            # Global pooling
            cls(kernel_size=32, stride=32, tag="global"),
            # Batch > 1
            cls(kernel_size=2, stride=2, batch_size=4, tag="batch4"),
            # Stride > kernel (gaps between windows)
            cls(kernel_size=2, stride=3, seq_len=32, tag="stride_gt_kernel"),
        ]

    def create_model(self) -> nn.Module:
        return AvgPool1dModel(self.kernel_size, self.stride, self.padding)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(self.batch_size, self.in_channels, self.seq_len),)


class AvgPool2dModel(nn.Module):
    def __init__(self, kernel_size, stride=None, padding=0):
        super().__init__()
        self.pool = nn.AvgPool2d(kernel_size, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(x)


@register_test
class AvgPool2dTest(OpTestCase):
    name = "avg_pool2d"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        kernel_size=2,
        stride=2,
        padding=0,
        in_channels: int = 16,
        input_size: Tuple[int, int] = (32, 32),
        batch_size: int = 1,
        tag: str = "",
    ):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.in_channels = in_channels
        self.input_size = input_size
        self.batch_size = batch_size

        if tag:
            self.name = f"avg_pool2d_{tag}"
        else:
            parts = ["avg_pool2d", f"k{kernel_size}", f"s{stride}"]
            if padding != 0:
                parts.append(f"p{padding}")
            parts.append(f"{input_size[0]}x{input_size[1]}")
            self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["AvgPool2dTest"]:
        return [
            # Fast path: kernel == stride
            cls(kernel_size=2, stride=2, input_size=(32, 32)),
            # General path: overlapping windows
            cls(kernel_size=3, stride=2, padding=1, input_size=(32, 32)),
            # Fast path: 4x4 pooling
            cls(kernel_size=4, stride=4, input_size=(64, 64)),
            # General path: stride != kernel
            cls(kernel_size=3, stride=1, input_size=(16, 16)),
            # Batch > 1
            cls(kernel_size=2, stride=2, input_size=(32, 32), batch_size=4),
            # stride=None
            cls(kernel_size=2, stride=None, input_size=(32, 32), tag="stride_none"),
            # Single channel
            cls(kernel_size=2, stride=2, in_channels=1, input_size=(16, 16), tag="c1"),
            # Global pooling
            cls(kernel_size=8, stride=8, input_size=(8, 8), tag="global"),
            # Non-square kernel/stride
            cls(
                kernel_size=(2, 3),
                stride=(2, 3),
                input_size=(16, 18),
                tag="nonsquare_fast",
            ),
            cls(
                kernel_size=(3, 2),
                stride=(1, 2),
                padding=(1, 0),
                input_size=(16, 16),
                tag="nonsquare_general",
            ),
            # Stride > kernel (gaps between windows)
            cls(kernel_size=2, stride=3, input_size=(16, 16), tag="stride_gt_kernel"),
            # Non-square input with square kernel
            cls(kernel_size=2, stride=2, input_size=(16, 32), tag="nonsquare_input"),
        ]

    def create_model(self) -> nn.Module:
        return AvgPool2dModel(self.kernel_size, self.stride, self.padding)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (
            torch.randn(
                self.batch_size,
                self.in_channels,
                self.input_size[0],
                self.input_size[1],
            ),
        )


class AvgPool3dModel(nn.Module):
    def __init__(self, kernel_size, stride=None, padding=0):
        super().__init__()
        self.pool = nn.AvgPool3d(kernel_size, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(x)


@register_test
class AvgPool3dTest(OpTestCase):
    name = "avg_pool3d"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        kernel_size=2,
        stride=2,
        padding=0,
        in_channels: int = 8,
        input_size: Tuple[int, int, int] = (8, 16, 16),
        batch_size: int = 1,
        tag: str = "",
    ):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.in_channels = in_channels
        self.input_size = input_size
        self.batch_size = batch_size

        if tag:
            self.name = f"avg_pool3d_{tag}"
        else:
            parts = ["avg_pool3d", f"k{kernel_size}", f"s{stride}"]
            if padding != 0:
                parts.append(f"p{padding}")
            self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["AvgPool3dTest"]:
        return [
            # Fast path: kernel == stride
            cls(kernel_size=2, stride=2),
            # General path: overlapping windows with padding
            cls(kernel_size=3, stride=2, padding=1),
            # Batch > 1
            cls(kernel_size=2, stride=2, batch_size=2, tag="batch2"),
            # Single channel
            cls(kernel_size=2, stride=2, in_channels=1, tag="c1"),
            # Non-cubic kernel/stride
            cls(
                kernel_size=(2, 2, 4),
                stride=(2, 2, 4),
                input_size=(8, 16, 16),
                tag="noncubic_fast",
            ),
            # Stride > kernel
            cls(
                kernel_size=2, stride=3, input_size=(8, 16, 16), tag="stride_gt_kernel"
            ),
            # stride=None (defaults to kernel_size)
            cls(kernel_size=2, stride=None, tag="stride_none"),
            # Global pooling: kernel == spatial
            cls(
                kernel_size=(8, 16, 16),
                stride=(8, 16, 16),
                input_size=(8, 16, 16),
                tag="global",
            ),
            # Non-cubic general path (stride != kernel)
            cls(
                kernel_size=(3, 2, 2),
                stride=(1, 2, 2),
                padding=(1, 0, 0),
                input_size=(8, 16, 16),
                tag="noncubic_general",
            ),
            # Non-cubic input with cubic kernel
            cls(kernel_size=2, stride=2, input_size=(4, 8, 16), tag="nonsquare_input"),
        ]

    def create_model(self) -> nn.Module:
        return AvgPool3dModel(self.kernel_size, self.stride, self.padding)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (
            torch.randn(
                self.batch_size,
                self.in_channels,
                *self.input_size,
            ),
        )


class RMSNormModel(nn.Module):
    """Model using torch.nn.functional.rms_norm."""

    def __init__(self, hidden_dim: int = 64, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_dim))
        self.hidden_dim = hidden_dim
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.rms_norm(
            x, (self.hidden_dim,), self.weight, self.eps
        )


@register_test
class RMSNormTest(OpTestCase):
    """Test case for torch.nn.functional.rms_norm (aten.rms_norm)."""

    name = "aten_rms_norm"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        hidden_dim: int = 64,
        batch_size: int = 2,
        seq_len: int = 16,
        eps: float = 1e-5,
    ):
        self.hidden_dim = hidden_dim
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.eps = eps
        self.name = "aten_rms_norm"

    @classmethod
    def get_test_configs(cls) -> List["RMSNormTest"]:
        return [
            cls(),
            cls(hidden_dim=128, eps=1e-6),
        ]

    def create_model(self) -> nn.Module:
        return RMSNormModel(self.hidden_dim, self.eps)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.batch_size, self.seq_len, self.hidden_dim)
        return (x,)


class RopeModel(nn.Module):
    """Model that applies RoPE with dynamic position."""

    def __init__(
        self,
        dims: int = 64,
        traditional: bool = False,
        base: float = 500000.0,
        scale: float = 1.0,
    ):
        super().__init__()
        self.dims = dims
        self.traditional = traditional
        self.base = base
        self.scale = scale

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        pos_tensor: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = pos_tensor.item()
        q_rot = torch.ops.mlx.rope(
            q, self.dims, pos, self.traditional, self.base, self.scale, None
        )
        k_rot = torch.ops.mlx.rope(
            k, self.dims, pos, self.traditional, self.base, self.scale, None
        )
        return q_rot, k_rot


@register_test
class RopeTest(OpTestCase):
    """Test case for RoPE."""

    name = "rope"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        batch_size: int = 1,
        num_heads: int = 8,
        seq_len: int = 16,
        head_dim: int = 64,
        dims: Optional[int] = None,
        pos: int = 0,
        traditional: bool = False,
        base: float = 500000.0,
        scale: float = 1.0,
    ):
        self.batch_size = batch_size
        self.num_heads = num_heads
        self.seq_len = seq_len
        self.head_dim = head_dim
        self.dims = dims if dims is not None else head_dim
        self.pos = pos
        self.traditional = traditional
        self.base = base
        self.scale = scale
        self.name = "rope"

    @classmethod
    def get_test_configs(cls) -> List["RopeTest"]:
        configs = [
            cls(),
            cls(traditional=True),
            cls(head_dim=64, dims=32),
            cls(head_dim=64, dims=32, traditional=True),
        ]
        for cfg in configs:
            parts = ["rope"]
            if cfg.traditional:
                parts.append("traditional")
            if cfg.dims != cfg.head_dim:
                parts.append(f"dims{cfg.dims}")
            cfg.name = "_".join(parts)
        return configs

    def create_model(self) -> nn.Module:
        return RopeModel(
            dims=self.dims,
            traditional=self.traditional,
            base=self.base,
            scale=self.scale,
        )

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        q = torch.randn(self.batch_size, self.num_heads, self.seq_len, self.head_dim)
        k = torch.randn(self.batch_size, self.num_heads, self.seq_len, self.head_dim)
        pos_tensor = torch.tensor(self.pos, dtype=torch.int64)
        return (q, k, pos_tensor)


class RopeCustomFreqsModel(nn.Module):
    """Model that applies RoPE with custom 1D frequencies (partial rotary)."""

    def __init__(self, dims: int = 32, head_dim: int = 64):
        super().__init__()
        self.dims = dims
        self.head_dim = head_dim
        # Simulate proportional RoPE: compute freqs for rotary dims only
        inv_freq = 1.0 / (
            500000.0 ** (torch.arange(0, dims, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("freqs", 1.0 / inv_freq, persistent=False)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        pos_tensor: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = pos_tensor.item()
        q_rot = torch.ops.mlx.rope(q, self.dims, pos, False, 0.0, 1.0, self.freqs)
        k_rot = torch.ops.mlx.rope(k, self.dims, pos, False, 0.0, 1.0, self.freqs)
        return q_rot, k_rot


@register_test
class RopeCustomFreqsTest(OpTestCase):
    """Test RoPE with custom 1D frequencies (partial rotary, like Gemma 4)."""

    name = "rope_custom_freqs"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        batch_size: int = 1,
        num_heads: int = 8,
        seq_len: int = 4,
        head_dim: int = 64,
        dims: int = 32,
        pos: int = 0,
    ):
        self.batch_size = batch_size
        self.num_heads = num_heads
        self.seq_len = seq_len
        self.head_dim = head_dim
        self.dims = dims
        self.pos = pos
        self.name = "rope_custom_freqs"

    @classmethod
    def get_test_configs(cls) -> List["RopeCustomFreqsTest"]:
        configs = [
            cls(),
            cls(pos=10),
            cls(head_dim=128, dims=64),
        ]
        for cfg in configs:
            parts = ["rope_custom_freqs"]
            if cfg.pos > 0:
                parts.append(f"pos{cfg.pos}")
            if cfg.head_dim != 64:
                parts.append(f"hd{cfg.head_dim}")
            cfg.name = "_".join(parts)
        return configs

    def create_model(self) -> nn.Module:
        return RopeCustomFreqsModel(dims=self.dims, head_dim=self.head_dim)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        q = torch.randn(self.batch_size, self.num_heads, self.seq_len, self.head_dim)
        k = torch.randn(self.batch_size, self.num_heads, self.seq_len, self.head_dim)
        pos_tensor = torch.tensor(self.pos, dtype=torch.int64)
        return (q, k, pos_tensor)


from executorch.backends.mlx.llm.cache import KVCache


class KVCacheModel(nn.Module):
    """
    Test model wrapping KVCache from cache.py.

    This tests the ExecuTorch llama KVCache-compatible interface that uses
    the mlx::kv_cache_update op internally.
    """

    def __init__(
        self,
        max_batch_size: int,
        max_context_length: int,
        n_heads: int,
        head_dim: int,
        enable_dynamic_shape: bool = True,
    ):
        super().__init__()
        self.cache = KVCache(
            max_batch_size=max_batch_size,
            max_context_length=max_context_length,
            n_heads=n_heads,
            head_dim=head_dim,
            enable_dynamic_shape=enable_dynamic_shape,
        )

    def forward(
        self,
        input_pos: torch.Tensor,  # [S] position tensor
        k_val: torch.Tensor,  # [B, H, S, D]
        v_val: torch.Tensor,  # [B, H, S, D]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update cache and return full cache tensors."""
        k_cache, v_cache = self.cache.update(input_pos, k_val, v_val)
        return k_cache, v_cache


@register_test
class KVCacheTest(OpTestCase):
    """
    Test case for MLX KVCache with ExecuTorch llama KVCache interface.

    This verifies that KVCache:
    1. Accepts the ET llama KVCache update interface
    2. Correctly delegates to mlx::kv_cache_update custom op
    3. Produces correct outputs for both export and test inputs
    """

    name = "kv_cache"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        max_batch_size: int = 1,
        n_heads: int = 4,
        head_dim: int = 64,
        max_context_length: int = 128,
        seq_step: int = 8,
        enable_dynamic_shape: bool = True,
    ):
        self.max_batch_size = max_batch_size
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.max_context_length = max_context_length
        self.seq_step = seq_step
        self.enable_dynamic_shape = enable_dynamic_shape

    @classmethod
    def get_test_configs(cls) -> List["KVCacheTest"]:
        return [
            cls(),  # default config
            cls(n_heads=8, head_dim=32),  # different head config
            cls(enable_dynamic_shape=False),  # static shape mode
        ]

    def create_model(self) -> nn.Module:
        return KVCacheModel(
            max_batch_size=self.max_batch_size,
            max_context_length=self.max_context_length,
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            enable_dynamic_shape=self.enable_dynamic_shape,
        )

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        input_pos = torch.tensor([0], dtype=torch.int64)
        k_val = torch.randn(
            self.max_batch_size, self.n_heads, self.seq_step, self.head_dim
        )
        v_val = torch.randn(
            self.max_batch_size, self.n_heads, self.seq_step, self.head_dim
        )
        return (input_pos, k_val, v_val)

    def create_test_inputs(self) -> Tuple[torch.Tensor, ...]:
        # Note: KVCache.update() takes (input_pos, k_val, v_val) - position first
        # Test with different position and different seq_step
        test_seq_step = self.seq_step + 4
        input_pos = torch.tensor([16], dtype=torch.int64)
        k_val = torch.randn(
            self.max_batch_size, self.n_heads, test_seq_step, self.head_dim
        )
        v_val = torch.randn(
            self.max_batch_size, self.n_heads, test_seq_step, self.head_dim
        )
        return (input_pos, k_val, v_val)

    def get_dynamic_shapes(self) -> Optional[Dict[str, any]]:
        # seq_step (dim 2) is dynamic for k_val and v_val
        seq_dim = Dim("seq_step", min=1, max=self.max_context_length)
        return {
            "input_pos": None,
            "k_val": {2: seq_dim},
            "v_val": {2: seq_dim},
        }


class KVCacheIntModel(nn.Module):
    """
    Test model that passes int/SymInt (not tensor) to KVCache.update().

    This tests the "int route" where the caller extracts the start position
    from the tensor before calling update, which is the preferred pattern
    in multi-layer models to avoid redundant SymInt extraction.
    """

    def __init__(
        self,
        max_batch_size: int,
        max_context_length: int,
        n_heads: int,
        head_dim: int,
        enable_dynamic_shape: bool = True,
    ):
        super().__init__()
        self.cache = KVCache(
            max_batch_size=max_batch_size,
            max_context_length=max_context_length,
            n_heads=n_heads,
            head_dim=head_dim,
            enable_dynamic_shape=enable_dynamic_shape,
        )

    def forward(
        self,
        input_pos: torch.Tensor,  # [S] position tensor
        k_val: torch.Tensor,  # [B, H, S, D]
        v_val: torch.Tensor,  # [B, H, S, D]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract int from tensor, then pass to update (the int route)."""
        start_pos = input_pos[0].item()
        return self.cache.update(start_pos, k_val, v_val)


@register_test
class KVCacheIntTest(OpTestCase):
    """
    Test case for MLX KVCache with int/SymInt input_pos.

    This verifies the "int route" where the caller extracts the start position
    before calling update, matching the recommended pattern for multi-layer models.
    """

    name = "kv_cache_int"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        max_batch_size: int = 1,
        n_heads: int = 4,
        head_dim: int = 64,
        max_context_length: int = 128,
        seq_step: int = 8,
        enable_dynamic_shape: bool = True,
    ):
        self.max_batch_size = max_batch_size
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.max_context_length = max_context_length
        self.seq_step = seq_step
        self.enable_dynamic_shape = enable_dynamic_shape

    @classmethod
    def get_test_configs(cls) -> List["KVCacheIntTest"]:
        return [
            cls(),  # default config
            cls(n_heads=8, head_dim=32),  # different head config
        ]

    def create_model(self) -> nn.Module:
        return KVCacheIntModel(
            max_batch_size=self.max_batch_size,
            max_context_length=self.max_context_length,
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            enable_dynamic_shape=self.enable_dynamic_shape,
        )

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        input_pos = torch.tensor([0], dtype=torch.int64)
        k_val = torch.randn(
            self.max_batch_size, self.n_heads, self.seq_step, self.head_dim
        )
        v_val = torch.randn(
            self.max_batch_size, self.n_heads, self.seq_step, self.head_dim
        )
        return (input_pos, k_val, v_val)

    def create_test_inputs(self) -> Tuple[torch.Tensor, ...]:
        test_seq_step = self.seq_step + 4
        input_pos = torch.tensor([16], dtype=torch.int64)
        k_val = torch.randn(
            self.max_batch_size, self.n_heads, test_seq_step, self.head_dim
        )
        v_val = torch.randn(
            self.max_batch_size, self.n_heads, test_seq_step, self.head_dim
        )
        return (input_pos, k_val, v_val)

    def get_dynamic_shapes(self) -> Optional[Dict[str, any]]:
        seq_dim = Dim("seq_step", min=1, max=self.max_context_length)
        return {
            "input_pos": None,
            "k_val": {2: seq_dim},
            "v_val": {2: seq_dim},
        }


class KVCacheSliceModel(nn.Module):
    """
    Test model that updates KVCache then slices the result.

    This tests that operations on the returned cache work correctly,
    matching the pattern used in attention implementations.
    """

    def __init__(
        self,
        max_batch_size: int,
        max_context_length: int,
        n_heads: int,
        head_dim: int,
        enable_dynamic_shape: bool = True,
    ):
        super().__init__()
        self.max_context_length = max_context_length
        self.cache = KVCache(
            max_batch_size=max_batch_size,
            max_context_length=max_context_length,
            n_heads=n_heads,
            head_dim=head_dim,
            enable_dynamic_shape=enable_dynamic_shape,
        )

    def forward(
        self,
        input_pos: torch.Tensor,  # [S] position tensor
        k_val: torch.Tensor,  # [B, H, S, D]
        v_val: torch.Tensor,  # [B, H, S, D]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update cache and return sliced result."""
        start_pos = input_pos[0].item()
        seq_len = k_val.size(2)
        end_pos = start_pos + seq_len

        torch._check(start_pos >= 0)
        torch._check(end_pos <= self.max_context_length)
        torch._check(end_pos >= 0)

        k_cache, v_cache = self.cache.update(input_pos, k_val, v_val)

        k_valid = k_cache[:, :, :end_pos, :]
        v_valid = v_cache[:, :, :end_pos, :]
        return k_valid, v_valid


@register_test
class KVCacheSliceTest(OpTestCase):
    """
    Test case for MLX KVCache update followed by slicing.

    This verifies that:
    1. The ET llama KVCache-compatible interface works correctly
    2. Subsequent slice operations on the returned cache work correctly
    """

    name = "kv_cache_slice"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        max_batch_size: int = 1,
        n_heads: int = 4,
        head_dim: int = 64,
        max_context_length: int = 128,
        seq_step: int = 8,
        enable_dynamic_shape: bool = True,
    ):
        self.max_batch_size = max_batch_size
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.max_context_length = max_context_length
        self.seq_step = seq_step
        self.enable_dynamic_shape = enable_dynamic_shape

    @classmethod
    def get_test_configs(cls) -> List["KVCacheSliceTest"]:
        return [
            cls(),
            cls(n_heads=8, head_dim=32),
        ]

    def create_model(self) -> nn.Module:
        return KVCacheSliceModel(
            max_batch_size=self.max_batch_size,
            max_context_length=self.max_context_length,
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            enable_dynamic_shape=self.enable_dynamic_shape,
        )

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        input_pos = torch.tensor([0], dtype=torch.int64)
        k_val = torch.randn(
            self.max_batch_size, self.n_heads, self.seq_step, self.head_dim
        )
        v_val = torch.randn(
            self.max_batch_size, self.n_heads, self.seq_step, self.head_dim
        )
        return (input_pos, k_val, v_val)

    def create_test_inputs(self) -> Tuple[torch.Tensor, ...]:
        test_seq_step = self.seq_step + 4
        input_pos = torch.tensor([16], dtype=torch.int64)
        k_val = torch.randn(
            self.max_batch_size, self.n_heads, test_seq_step, self.head_dim
        )
        v_val = torch.randn(
            self.max_batch_size, self.n_heads, test_seq_step, self.head_dim
        )
        return (input_pos, k_val, v_val)

    def get_dynamic_shapes(self) -> Optional[Dict[str, any]]:
        seq_dim = Dim("seq_step", min=1, max=self.max_context_length)
        return {
            "input_pos": None,
            "k_val": {2: seq_dim},
            "v_val": {2: seq_dim},
        }


from executorch.backends.mlx.llm.turboquant_cache import TurboQuantKVCache


class TurboQuantKVCacheModel(nn.Module):
    """
    Test model wrapping TurboQuantKVCache.update().

    TurboQuantKVCache stores K/V in rotated 4-bit packed form. ``update``
    returns the four cache buffers (k_packed, k_norms, v_packed, v_norms)
    rather than uncompressed K/V.
    """

    def __init__(
        self,
        max_batch_size: int,
        max_context_length: int,
        n_heads: int,
        head_dim: int,
        enable_dynamic_shape: bool = True,
    ):
        super().__init__()
        self.cache = TurboQuantKVCache(
            max_batch_size=max_batch_size,
            max_context_length=max_context_length,
            n_heads=n_heads,
            head_dim=head_dim,
            enable_dynamic_shape=enable_dynamic_shape,
        )

    def forward(
        self,
        input_pos: torch.Tensor,
        k_val: torch.Tensor,
        v_val: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.cache.update(input_pos, k_val, v_val)


@register_test
class TurboQuantKVCacheTest(OpTestCase):
    """
    Test case for TurboQuantKVCache with tensor input_pos.

    Verifies eager-vs-MLX consistency for the compress + write path
    (``mlx::tq_norm``, ``mlx::tq4_compress``, ``mlx::kv_cache_update``).
    The packed cache is uint8 (byte-exact), norms are bf16 (loose tol).
    """

    name = "turboquant_kv_cache"
    # uint8 packed cache stays effectively exact under atol<1; bf16
    # norms need ~1e-1 absolute slack for the eager-vs-MLX bf16 path.
    rtol = 1e-5
    atol = 1e-1

    def __init__(
        self,
        n_heads: int = 4,
        head_dim: int = 64,
        max_context_length: int = 128,
        seq_step: int = 8,
        enable_dynamic_shape: bool = True,
    ):
        # TurboQuantKVCache requires batch=1.
        self.max_batch_size = 1
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.max_context_length = max_context_length
        self.seq_step = seq_step
        self.enable_dynamic_shape = enable_dynamic_shape

    @classmethod
    def get_test_configs(cls) -> List["TurboQuantKVCacheTest"]:
        return [
            cls(),  # default: head_dim=64 (smallest valid)
            cls(head_dim=128),
            cls(enable_dynamic_shape=False),
        ]

    def create_model(self) -> nn.Module:
        return TurboQuantKVCacheModel(
            max_batch_size=self.max_batch_size,
            max_context_length=self.max_context_length,
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            enable_dynamic_shape=self.enable_dynamic_shape,
        )

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        input_pos = torch.tensor([0], dtype=torch.int64)
        k_val = torch.randn(
            self.max_batch_size,
            self.n_heads,
            self.seq_step,
            self.head_dim,
            dtype=torch.bfloat16,
        )
        v_val = torch.randn(
            self.max_batch_size,
            self.n_heads,
            self.seq_step,
            self.head_dim,
            dtype=torch.bfloat16,
        )
        return (input_pos, k_val, v_val)

    def create_test_inputs(self) -> Tuple[torch.Tensor, ...]:
        # With static shape, test inputs must match the exported seq length.
        test_seq_step = (
            self.seq_step if not self.enable_dynamic_shape else self.seq_step + 4
        )
        input_pos = torch.tensor([16], dtype=torch.int64)
        k_val = torch.randn(
            self.max_batch_size,
            self.n_heads,
            test_seq_step,
            self.head_dim,
            dtype=torch.bfloat16,
        )
        v_val = torch.randn(
            self.max_batch_size,
            self.n_heads,
            test_seq_step,
            self.head_dim,
            dtype=torch.bfloat16,
        )
        return (input_pos, k_val, v_val)

    def get_dynamic_shapes(self) -> Optional[Dict[str, any]]:
        if not self.enable_dynamic_shape:
            return None
        seq_dim = Dim("seq_step", min=1, max=self.max_context_length)
        return {
            "input_pos": None,
            "k_val": {2: seq_dim},
            "v_val": {2: seq_dim},
        }


class TurboQuantKVCacheIntModel(nn.Module):
    """
    Test model that passes int/SymInt (not tensor) to
    ``TurboQuantKVCache.update`` — the multi-layer pattern.
    """

    def __init__(
        self,
        max_batch_size: int,
        max_context_length: int,
        n_heads: int,
        head_dim: int,
        enable_dynamic_shape: bool = True,
    ):
        super().__init__()
        self.cache = TurboQuantKVCache(
            max_batch_size=max_batch_size,
            max_context_length=max_context_length,
            n_heads=n_heads,
            head_dim=head_dim,
            enable_dynamic_shape=enable_dynamic_shape,
        )

    def forward(
        self,
        input_pos: torch.Tensor,
        k_val: torch.Tensor,
        v_val: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        start_pos = input_pos[0].item()
        return self.cache.update(start_pos, k_val, v_val)


@register_test
class TurboQuantKVCacheIntTest(OpTestCase):
    """Test case for TurboQuantKVCache with int/SymInt input_pos."""

    name = "turboquant_kv_cache_int"
    rtol = 1e-5
    atol = 1e-1

    def __init__(
        self,
        n_heads: int = 4,
        head_dim: int = 64,
        max_context_length: int = 128,
        seq_step: int = 8,
        enable_dynamic_shape: bool = True,
    ):
        self.max_batch_size = 1
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.max_context_length = max_context_length
        self.seq_step = seq_step
        self.enable_dynamic_shape = enable_dynamic_shape

    @classmethod
    def get_test_configs(cls) -> List["TurboQuantKVCacheIntTest"]:
        return [
            cls(),
            cls(head_dim=128),
        ]

    def create_model(self) -> nn.Module:
        return TurboQuantKVCacheIntModel(
            max_batch_size=self.max_batch_size,
            max_context_length=self.max_context_length,
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            enable_dynamic_shape=self.enable_dynamic_shape,
        )

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        input_pos = torch.tensor([0], dtype=torch.int64)
        k_val = torch.randn(
            self.max_batch_size,
            self.n_heads,
            self.seq_step,
            self.head_dim,
            dtype=torch.bfloat16,
        )
        v_val = torch.randn(
            self.max_batch_size,
            self.n_heads,
            self.seq_step,
            self.head_dim,
            dtype=torch.bfloat16,
        )
        return (input_pos, k_val, v_val)

    def create_test_inputs(self) -> Tuple[torch.Tensor, ...]:
        test_seq_step = self.seq_step + 4
        input_pos = torch.tensor([16], dtype=torch.int64)
        k_val = torch.randn(
            self.max_batch_size,
            self.n_heads,
            test_seq_step,
            self.head_dim,
            dtype=torch.bfloat16,
        )
        v_val = torch.randn(
            self.max_batch_size,
            self.n_heads,
            test_seq_step,
            self.head_dim,
            dtype=torch.bfloat16,
        )
        return (input_pos, k_val, v_val)

    def get_dynamic_shapes(self) -> Optional[Dict[str, any]]:
        if not self.enable_dynamic_shape:
            return None
        seq_dim = Dim("seq_step", min=1, max=self.max_context_length)
        return {
            "input_pos": None,
            "k_val": {2: seq_dim},
            "v_val": {2: seq_dim},
        }


class TurboQuantKVCacheSdpaModel(nn.Module):
    """
    Test model wrapping ``TurboQuantKVCache.update + .sdpa`` — the full
    prefill/decode flow (compress, dequant, attention in rotated space,
    un-rotate output).
    """

    def __init__(
        self,
        max_batch_size: int,
        max_context_length: int,
        n_heads: int,
        head_dim: int,
        enable_dynamic_shape: bool = True,
    ):
        super().__init__()
        self.max_context_length = max_context_length
        self.cache = TurboQuantKVCache(
            max_batch_size=max_batch_size,
            max_context_length=max_context_length,
            n_heads=n_heads,
            head_dim=head_dim,
            enable_dynamic_shape=enable_dynamic_shape,
        )

    def forward(
        self,
        input_pos: torch.Tensor,
        k_val: torch.Tensor,
        v_val: torch.Tensor,
        query: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        start_pos = input_pos[0].item()
        seq_len = k_val.size(2)
        torch._check(start_pos >= 0)
        torch._check(start_pos + seq_len <= self.max_context_length)

        k_packed, k_norms, v_packed, v_norms = self.cache.update(
            start_pos, k_val, v_val
        )
        out = self.cache.sdpa(query, start_pos)
        return out, k_packed, k_norms, v_packed, v_norms


@register_test
class TurboQuantKVCacheSdpaTest(OpTestCase):
    """
    Test case for ``TurboQuantKVCache.update`` + ``.sdpa``.

    Exercises the full forward path: compress + write through
    ``mlx::tq_norm`` / ``mlx::tq4_compress`` / ``mlx::kv_cache_update``,
    then dequantize and attend via ``mlx::tq_dequant`` /
    ``mlx::custom_sdpa`` with Q rotated in and output rotated back.
    Looser tolerance is needed because attention runs in bf16.
    """

    name = "turboquant_kv_cache_sdpa"
    rtol = 1e-5
    atol = 5e-2  # bf16 SDPA output

    def __init__(
        self,
        n_heads: int = 4,
        head_dim: int = 64,
        max_context_length: int = 128,
        seq_step: int = 8,
        enable_dynamic_shape: bool = True,
    ):
        self.max_batch_size = 1
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.max_context_length = max_context_length
        self.seq_step = seq_step
        self.enable_dynamic_shape = enable_dynamic_shape

    @classmethod
    def get_test_configs(cls) -> List["TurboQuantKVCacheSdpaTest"]:
        return [
            cls(),
            cls(head_dim=128),
        ]

    def create_model(self) -> nn.Module:
        return TurboQuantKVCacheSdpaModel(
            max_batch_size=self.max_batch_size,
            max_context_length=self.max_context_length,
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            enable_dynamic_shape=self.enable_dynamic_shape,
        )

    def _make_inputs(
        self, start: int, q_len: int, kv_len: int
    ) -> Tuple[torch.Tensor, ...]:
        input_pos = torch.tensor([start], dtype=torch.int64)
        k_val = torch.randn(
            self.max_batch_size,
            self.n_heads,
            kv_len,
            self.head_dim,
            dtype=torch.bfloat16,
        )
        v_val = torch.randn(
            self.max_batch_size,
            self.n_heads,
            kv_len,
            self.head_dim,
            dtype=torch.bfloat16,
        )
        query = torch.randn(
            self.max_batch_size,
            self.n_heads,
            q_len,
            self.head_dim,
            dtype=torch.bfloat16,
        )
        return (input_pos, k_val, v_val, query)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        # Prefill-style: start=0, q_len == kv_len.
        return self._make_inputs(start=0, q_len=self.seq_step, kv_len=self.seq_step)

    def create_test_inputs(self) -> Tuple[torch.Tensor, ...]:
        # Decode-style: write a single token into the existing cache.
        return self._make_inputs(start=16, q_len=1, kv_len=1)

    def get_dynamic_shapes(self) -> Optional[Dict[str, any]]:
        if not self.enable_dynamic_shape:
            return None
        seq_dim = Dim("seq_step", min=1, max=self.max_context_length)
        return {
            "input_pos": None,
            "k_val": {2: seq_dim},
            "v_val": {2: seq_dim},
            "query": {2: seq_dim},
        }


class RingBufferKVCacheModel(nn.Module):
    """
    Test model wrapping RingBufferKVCache from cache.py.

    Updates the ring buffer cache and returns the full cache contents.
    Uses kv_cache_update with ring_size > 0, which should emit
    ModIntNode + SubtractIntNode + two SliceUpdateNodes.
    """

    def __init__(
        self,
        max_batch_size: int,
        max_context_length: int,
        n_heads: int,
        head_dim: int,
        max_write_len: Optional[int] = None,
    ):
        super().__init__()
        from executorch.backends.mlx.llm.cache import RingBufferKVCache

        self.cache = RingBufferKVCache(
            max_batch_size=max_batch_size,
            max_context_length=max_context_length,
            n_heads=n_heads,
            head_dim=head_dim,
            max_write_len=max_write_len,
        )

    def forward(
        self,
        input_pos: torch.Tensor,
        k_val: torch.Tensor,
        v_val: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        start_pos = input_pos[0].item()
        torch._check(start_pos >= 0)

        k_cache, v_cache = self.cache.update(start_pos, k_val, v_val)
        return k_cache, v_cache


@register_test
class RingBufferKVCacheTest(OpTestCase):
    """
    Test case for RingBufferKVCache with ring_size > 0.

    Verifies that kv_cache_update with ring_size emits the ring buffer
    SliceUpdate pattern (ModInt + SubtractInt + 2x Slice + 2x SliceUpdate)
    and produces correct results.
    """

    name = "ring_buffer_kv_cache"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        max_batch_size: int = 1,
        n_heads: int = 4,
        head_dim: int = 64,
        max_context_length: int = 64,
        seq_step: int = 4,
        max_write_len: Optional[int] = None,
    ):
        self.max_batch_size = max_batch_size
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.max_context_length = max_context_length
        self.seq_step = seq_step
        self.max_write_len = max_write_len

    @classmethod
    def get_test_configs(cls) -> List["RingBufferKVCacheTest"]:
        return [
            cls(),
            cls(n_heads=8, head_dim=32, max_context_length=32, seq_step=2),
            # Reduced buffer (max_write_len < window) with a wrapping write:
            # window=8, max_write_len=4 -> buffer_size=11. The test write of 4
            # tokens at start_pos=8 wraps the ring (slots 8,9,10 then 0),
            # exercising the tighter buffer
            cls(
                n_heads=8,
                head_dim=32,
                max_context_length=8,
                seq_step=2,
                max_write_len=4,
            ),
        ]

    def create_model(self) -> nn.Module:
        return RingBufferKVCacheModel(
            max_batch_size=self.max_batch_size,
            max_context_length=self.max_context_length,
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            max_write_len=self.max_write_len,
        )

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        input_pos = torch.tensor([0], dtype=torch.int64)
        k_val = torch.randn(
            self.max_batch_size, self.n_heads, self.seq_step, self.head_dim
        )
        v_val = torch.randn(
            self.max_batch_size, self.n_heads, self.seq_step, self.head_dim
        )
        return (input_pos, k_val, v_val)

    def create_test_inputs(self) -> Tuple[torch.Tensor, ...]:
        test_seq_step = self.seq_step + 2
        input_pos = torch.tensor([8], dtype=torch.int64)
        k_val = torch.randn(
            self.max_batch_size, self.n_heads, test_seq_step, self.head_dim
        )
        v_val = torch.randn(
            self.max_batch_size, self.n_heads, test_seq_step, self.head_dim
        )
        return (input_pos, k_val, v_val)

    def get_dynamic_shapes(self) -> Optional[Dict[str, any]]:
        # A single write can't exceed max_write_len (defaults to the window).
        seq_max = (
            self.max_write_len
            if self.max_write_len is not None
            else self.max_context_length
        )
        seq_dim = Dim("seq_step", min=1, max=seq_max)
        return {
            "input_pos": None,
            "k_val": {2: seq_dim},
            "v_val": {2: seq_dim},
        }

    def get_expected_node_counts(self) -> Optional[Dict[str, int]]:
        return {
            "ItemIntNode": 1,
            "ModIntNode": 2,
            "SymSizeNode": 4,
            "SubtractIntNode": 4,
            "AddIntNode": 2,
            "SliceNode": 4,
            "SliceUpdateNode": 4,
            "IdCopyNode": 2,
        }


class MockModelConfig:
    """
    Mock HuggingFace model config for testing HFStaticCache.

    This simulates the config structure expected by HFStaticCache.
    """

    def __init__(
        self,
        num_hidden_layers: int = 2,
        num_attention_heads: int = 4,
        num_key_value_heads: int | None = None,
        hidden_size: int = 256,
        head_dim: int | None = None,
        max_position_embeddings: int = 128,
    ):
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads or num_attention_heads
        self.hidden_size = hidden_size
        self.head_dim = head_dim or (hidden_size // num_attention_heads)
        self.max_position_embeddings = max_position_embeddings

    def get_text_config(self, **kwargs):
        """Return self for HF StaticCache compatibility."""
        return self


class HFStaticCacheModel(nn.Module):
    """
    Test model wrapping HFStaticCache from cache.py.

    This tests the HuggingFace-compatible StaticCache interface.
    """

    def __init__(
        self,
        config: MockModelConfig,
        layer_idx: int = 0,
    ):
        super().__init__()
        from executorch.backends.mlx.llm.cache import HFStaticCache

        self.cache = HFStaticCache(config)
        self.layer_idx = layer_idx

        # Register buffers explicitly so torch.export treats them as mutable
        # buffers rather than constants. This mirrors what replace_hf_cache_with_mlx() does.
        for i, layer_cache in enumerate(self.cache.kv_cache):
            self.register_buffer(
                f"key_cache_{i}", layer_cache.k_cache, persistent=False
            )
            self.register_buffer(
                f"value_cache_{i}", layer_cache.v_cache, persistent=False
            )

    def forward(
        self,
        k_val: torch.Tensor,  # [B, H, S, D]
        v_val: torch.Tensor,  # [B, H, S, D]
        cache_position: torch.Tensor,  # 1D tensor with start position
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update cache using HuggingFace-style interface."""
        return self.cache.update(
            k_val,
            v_val,
            self.layer_idx,
            cache_kwargs={"cache_position": cache_position},
        )


@register_test
class HFStaticCacheTest(OpTestCase):
    """Test case for HFStaticCache with HuggingFace-compatible interface."""

    name = "hf_static_cache"
    rtol = 1e-5
    atol = 1e-5
    expected_node_counts = {
        "ItemIntNode": 1,
        "SymSizeNode": 2,
        "AddIntNode": 2,
        "SliceUpdateNode": 2,
        "IdCopyNode": 2,
    }

    def __init__(
        self,
        num_heads: int = 4,
        head_dim: int = 64,
        num_layers: int = 2,
        max_seq_len: int = 128,
        seq_step: int = 8,
        layer_idx: int = 0,
    ):
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.seq_step = seq_step
        self.layer_idx = layer_idx

    @classmethod
    def get_test_configs(cls) -> List["HFStaticCacheTest"]:
        return [
            cls(),  # default config, layer 0
            cls(num_heads=8, head_dim=32, layer_idx=1),  # different config, layer 1
        ]

    def create_model(self) -> nn.Module:
        config = MockModelConfig(
            num_hidden_layers=self.num_layers,
            num_attention_heads=self.num_heads,
            hidden_size=self.num_heads * self.head_dim,
            head_dim=self.head_dim,
            max_position_embeddings=self.max_seq_len,
        )
        return HFStaticCacheModel(config, layer_idx=self.layer_idx)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        # BHSD layout [B, H, S, D]
        k_val = torch.randn(1, self.num_heads, self.seq_step, self.head_dim)
        v_val = torch.randn(1, self.num_heads, self.seq_step, self.head_dim)
        cache_position = torch.tensor([0], dtype=torch.int64)  # 1D tensor
        return (k_val, v_val, cache_position)

    def create_test_inputs(self) -> Tuple[torch.Tensor, ...]:
        # Test with different position and different seq_step
        test_seq_step = self.seq_step + 4  # Different from export seq_step
        k_val = torch.randn(1, self.num_heads, test_seq_step, self.head_dim)
        v_val = torch.randn(1, self.num_heads, test_seq_step, self.head_dim)
        cache_position = torch.tensor([16], dtype=torch.int64)  # 1D tensor
        return (k_val, v_val, cache_position)

    def get_dynamic_shapes(self) -> Optional[Dict[str, any]]:
        # seq_step (dim 2) is dynamic for k_val and v_val
        seq_dim = Dim("seq_step", min=1, max=self.max_seq_len)
        return {
            "k_val": {2: seq_dim},
            "v_val": {2: seq_dim},
            "cache_position": None,
        }


class HFStaticCacheSliceModel(nn.Module):
    """
    Test model that updates HFStaticCache then slices the result.

    This tests that operations on the returned cache work correctly
    with the HuggingFace-compatible interface.
    """

    def __init__(
        self,
        config: MockModelConfig,
        layer_idx: int = 0,
    ):
        super().__init__()
        from executorch.backends.mlx.llm.cache import HFStaticCache

        self.max_seq_len = config.max_position_embeddings
        self.cache = HFStaticCache(config)
        self.layer_idx = layer_idx

        # Register buffers explicitly so torch.export treats them as mutable
        # buffers rather than constants. This mirrors what replace_hf_cache_with_mlx() does.
        for i, layer_cache in enumerate(self.cache.kv_cache):
            self.register_buffer(
                f"key_cache_{i}", layer_cache.k_cache, persistent=False
            )
            self.register_buffer(
                f"value_cache_{i}", layer_cache.v_cache, persistent=False
            )

    def forward(
        self,
        k_val: torch.Tensor,  # [B, H, S, D]
        v_val: torch.Tensor,  # [B, H, S, D]
        cache_position: torch.Tensor,  # 1D tensor with start position
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update cache and return sliced cache (only the valid portion)."""
        pos = cache_position[0].item()
        seq_len = k_val.size(2)
        end_pos = pos + seq_len

        # Add constraints for dynamic shapes
        torch._check(pos >= 0)
        torch._check(end_pos <= self.max_seq_len)
        torch._check(end_pos >= 0)

        # Update cache using HuggingFace-style interface
        k_cache, v_cache = self.cache.update(
            k_val,
            v_val,
            self.layer_idx,
            cache_kwargs={"cache_position": cache_position},
        )

        # Slice to get only the valid portion [0:end_pos]
        k_valid = k_cache[:, :, :end_pos, :]
        v_valid = v_cache[:, :, :end_pos, :]

        return k_valid, v_valid


@register_test
class HFStaticCacheSliceTest(OpTestCase):
    """
    Test case for HFStaticCache update followed by slicing.

    This verifies that:
    1. The HuggingFace-compatible interface works correctly
    2. Subsequent slice operations on the returned cache work correctly
    """

    name = "hf_static_cache_slice"
    rtol = 1e-5
    atol = 1e-5
    expected_node_counts = {
        "ItemIntNode": 2,
        "SymSizeNode": 3,
        "AddIntNode": 3,
        "SliceUpdateNode": 2,
        "IdCopyNode": 2,
        "SliceNode": 2,
    }

    def __init__(
        self,
        num_heads: int = 4,
        head_dim: int = 64,
        num_layers: int = 2,
        max_seq_len: int = 128,
        seq_step: int = 8,
        layer_idx: int = 0,
    ):
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.seq_step = seq_step
        self.layer_idx = layer_idx

    @classmethod
    def get_test_configs(cls) -> List["HFStaticCacheSliceTest"]:
        return [
            cls(),  # default config, layer 0
            cls(num_heads=8, head_dim=32, layer_idx=1),  # different config, layer 1
        ]

    def create_model(self) -> nn.Module:
        config = MockModelConfig(
            num_hidden_layers=self.num_layers,
            num_attention_heads=self.num_heads,
            hidden_size=self.num_heads * self.head_dim,
            head_dim=self.head_dim,
            max_position_embeddings=self.max_seq_len,
        )
        return HFStaticCacheSliceModel(config, layer_idx=self.layer_idx)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        # BHSD layout [B, H, S, D]
        k_val = torch.randn(1, self.num_heads, self.seq_step, self.head_dim)
        v_val = torch.randn(1, self.num_heads, self.seq_step, self.head_dim)
        cache_position = torch.tensor([0], dtype=torch.int64)  # 1D tensor
        return (k_val, v_val, cache_position)

    def create_test_inputs(self) -> Tuple[torch.Tensor, ...]:
        # Test with different position and different seq_step
        test_seq_step = self.seq_step + 4  # Different from export seq_step
        k_val = torch.randn(1, self.num_heads, test_seq_step, self.head_dim)
        v_val = torch.randn(1, self.num_heads, test_seq_step, self.head_dim)
        cache_position = torch.tensor([16], dtype=torch.int64)  # 1D tensor
        return (k_val, v_val, cache_position)

    def get_dynamic_shapes(self) -> Optional[Dict[str, any]]:
        # seq_step (dim 2) is dynamic for k_val and v_val
        seq_dim = Dim("seq_step", min=1, max=self.max_seq_len)
        return {
            "k_val": {2: seq_dim},
            "v_val": {2: seq_dim},
            "cache_position": None,
        }


class DynamicArangeModel(nn.Module):
    """Model that uses arange with dynamic start/stop from tensor.item()."""

    def __init__(self, length: int, vocab_size: int = 32):
        super().__init__()
        self.length = length
        self.embed = nn.Embedding(vocab_size, 16)

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        torch._check(pos.numel() == 1)
        pos_int = pos.item()
        torch._check(pos_int >= 0)
        positions = torch.arange(
            pos_int, pos_int + self.length, device=pos.device, dtype=torch.long
        )
        return self.embed(positions)


@register_test
class DynamicArangeTest(OpTestCase):
    """Test case for torch.arange() with dynamic start/stop."""

    name = "arange_dynamic"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        position: int = 4,
        length: int = 4,
        vocab_size: int = 32,
    ):
        self.position = position
        self.length = length
        self.vocab_size = vocab_size
        self.name = f"arange_dynamic_pos{position}_len{length}"

    @classmethod
    def get_test_configs(cls) -> List["DynamicArangeTest"]:
        return [
            cls(position=0, length=4),
            cls(position=4, length=4),
            cls(position=10, length=8),
        ]

    def create_model(self) -> nn.Module:
        return DynamicArangeModel(length=self.length, vocab_size=self.vocab_size)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        pos = torch.tensor([self.position], dtype=torch.long)
        return (pos,)


class LayerNormModel(nn.Module):
    """Simple model using LayerNorm."""

    def __init__(self, normalized_shape: int = 64, eps: float = 1e-5):
        super().__init__()
        self.layer_norm = nn.LayerNorm(normalized_shape, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer_norm(x)


@register_test
class LayerNormTest(OpTestCase):
    """Test case for nn.LayerNorm."""

    name = "layer_norm"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        normalized_shape: int = 64,
        batch_size: int = 2,
        seq_len: int = 16,
        eps: float = 1e-5,
    ):
        self.normalized_shape = normalized_shape
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.eps = eps
        self.name = "layer_norm"

    @classmethod
    def get_test_configs(cls) -> List["LayerNormTest"]:
        return [
            cls(),
            cls(normalized_shape=128, eps=1e-6),
        ]

    def create_model(self) -> nn.Module:
        return LayerNormModel(self.normalized_shape, self.eps)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.batch_size, self.seq_len, self.normalized_shape)
        return (x,)


class GroupNormModel(nn.Module):
    """Simple model using GroupNorm."""

    def __init__(
        self,
        num_groups: int = 8,
        num_channels: int = 32,
        eps: float = 1e-5,
        affine: bool = True,
    ):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups, num_channels, eps=eps, affine=affine)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.group_norm(x)


@register_test
class GroupNormTest(OpTestCase):
    """Test case for nn.GroupNorm (aten.native_group_norm)."""

    name = "group_norm"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        num_groups: int = 8,
        num_channels: int = 32,
        shape: Tuple[int, ...] = (2, 32, 8, 8),
        eps: float = 1e-5,
        affine: bool = True,
        dynamic_spatial: bool = False,
        suffix: str = "",
    ):
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.shape = shape
        self.eps = eps
        self.affine = affine
        self.dynamic_spatial = dynamic_spatial
        self.name = f"group_norm{suffix}"

    @classmethod
    def get_test_configs(cls) -> List["GroupNormTest"]:
        return [
            cls(),
            # affine=False exercises the no-weight/no-bias path
            cls(affine=False, suffix="_no_affine"),
            # one channel per group (instance norm) and one group (all channels)
            cls(num_groups=32, suffix="_per_channel_groups"),
            cls(num_groups=1, suffix="_single_group"),
            # non-square spatial extent, and a 3D (N, C, L) input
            cls(num_groups=4, num_channels=16, shape=(1, 16, 5, 7), suffix="_odd"),
            cls(num_groups=4, num_channels=12, shape=(2, 12, 7), suffix="_3d"),
            cls(shape=(1, 32, 8, 8), dynamic_spatial=True, suffix="_dynamic"),
        ]

    def create_model(self) -> nn.Module:
        return GroupNormModel(self.num_groups, self.num_channels, self.eps, self.affine)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(*self.shape),)

    def create_test_inputs(self) -> Tuple[torch.Tensor, ...]:
        if self.dynamic_spatial:
            return (torch.randn(self.shape[0], self.shape[1], 12, 16),)
        return self.create_inputs()

    def get_dynamic_shapes(self) -> Optional[Dict]:
        if self.dynamic_spatial:
            return {
                "x": {
                    2: Dim("height", min=4, max=32),
                    3: Dim("width", min=4, max=32),
                }
            }
        return None


class UpsampleNearest2dModel(nn.Module):
    """Nearest-neighbour resize, by scale factor or by explicit output size."""

    def __init__(
        self,
        scale_factor: Optional[Tuple[float, float]] = None,
        size: Optional[Tuple[int, int]] = None,
    ):
        super().__init__()
        self.scale_factor = scale_factor
        self.size = size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.interpolate(
            x, size=self.size, scale_factor=self.scale_factor, mode="nearest"
        )


@register_test
class UpsampleNearest2dTest(OpTestCase):
    """Test case for aten.upsample_nearest2d."""

    name = "upsample_nearest2d"
    rtol = 0
    atol = 0

    def __init__(
        self,
        shape: Tuple[int, ...] = (1, 3, 4, 4),
        scale_factor: Optional[Tuple[float, float]] = (2.0, 2.0),
        size: Optional[Tuple[int, int]] = None,
        dynamic_spatial: bool = False,
        suffix: str = "",
    ):
        self.shape = shape
        self.scale_factor = scale_factor
        self.size = size
        self.dynamic_spatial = dynamic_spatial
        self.name = f"upsample_nearest2d{suffix}"

    @classmethod
    def get_test_configs(cls) -> List["UpsampleNearest2dTest"]:
        return [
            cls(),
            cls(dynamic_spatial=True, suffix="_dynamic"),
            # different scale per axis
            cls(shape=(2, 5, 3, 7), scale_factor=(3.0, 2.0), suffix="_anisotropic"),
            # non-integer ratios, which a repeat-based lowering could not express
            cls(shape=(1, 3, 6, 6), scale_factor=(1.5, 2.5), suffix="_fractional"),
            cls(
                shape=(1, 2, 5, 5),
                scale_factor=None,
                size=(12, 12),
                suffix="_explicit_size",
            ),
            # output smaller than input
            cls(
                shape=(1, 4, 8, 8),
                scale_factor=None,
                size=(4, 4),
                suffix="_downsample",
            ),
        ]

    def create_model(self) -> nn.Module:
        return UpsampleNearest2dModel(self.scale_factor, self.size)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(*self.shape),)

    def create_test_inputs(self) -> Tuple[torch.Tensor, ...]:
        if self.dynamic_spatial:
            return (torch.randn(self.shape[0], self.shape[1], 6, 10),)
        return self.create_inputs()

    def get_dynamic_shapes(self) -> Optional[Dict]:
        if self.dynamic_spatial:
            return {
                "x": {
                    2: Dim("height", min=2, max=16),
                    3: Dim("width", min=2, max=16),
                }
            }
        return None


class Conv1dModel(nn.Module):
    """Simple model using Conv1d."""

    def __init__(
        self,
        in_channels: int = 16,
        out_channels: int = 32,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


@register_test
class Conv1dTest(OpTestCase):
    """Test case for nn.Conv1d."""

    name = "conv1d"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        in_channels: int = 16,
        out_channels: int = 32,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        bias: bool = True,
        batch_size: int = 2,
        seq_len: int = 64,
    ):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias = bias
        self.batch_size = batch_size
        self.seq_len = seq_len

        parts = ["conv1d"]
        if not bias:
            parts.append("no_bias")
        self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["Conv1dTest"]:
        return [
            cls(),
            cls(bias=False),
        ]

    def create_model(self) -> nn.Module:
        return Conv1dModel(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            self.stride,
            self.padding,
            self.bias,
        )

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.batch_size, self.in_channels, self.seq_len)
        return (x,)


class Conv2DModel(nn.Module):
    """Model that performs 2D convolution."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


@register_test
class Conv2DTest(OpTestCase):
    """Test case for conv2d op."""

    name = "conv2d"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 16,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 0,
        input_size: Tuple[int, int] = (32, 32),
        batch_size: int = 1,
        bias: bool = True,
    ):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.input_size = input_size
        self.batch_size = batch_size
        self.bias = bias

        parts = [
            "conv2d",
            f"in{in_channels}",
            f"out{out_channels}",
            f"k{kernel_size}",
        ]
        if stride != 1:
            parts.append(f"s{stride}")
        if padding != 0:
            parts.append(f"p{padding}")
        parts.append(f"{input_size[0]}x{input_size[1]}")
        if batch_size != 1:
            parts.append(f"b{batch_size}")
        if not bias:
            parts.append("nobias")
        self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["Conv2DTest"]:
        return [
            cls(
                in_channels=3,
                out_channels=16,
                kernel_size=3,
                padding=1,
                input_size=(32, 32),
            ),
            cls(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                stride=2,
                padding=1,
                input_size=(64, 64),
            ),
            cls(in_channels=64, out_channels=128, kernel_size=1, input_size=(16, 16)),
            # 5x5 conv
            cls(
                in_channels=3,
                out_channels=8,
                kernel_size=5,
                padding=2,
                input_size=(28, 28),
            ),
            # Batch size > 1
            cls(
                in_channels=3,
                out_channels=16,
                kernel_size=3,
                padding=1,
                input_size=(32, 32),
                batch_size=4,
            ),
            cls(
                in_channels=3,
                out_channels=16,
                kernel_size=3,
                padding=1,
                input_size=(32, 32),
                bias=False,
            ),
        ]

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(
            self.batch_size, self.in_channels, self.input_size[0], self.input_size[1]
        )
        return (x,)

    def create_model(self) -> nn.Module:
        return Conv2DModel(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            self.stride,
            self.padding,
            self.bias,
        )


class Conv3DModel(nn.Module):
    """Model that performs 3D convolution."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
    ):
        super().__init__()
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


@register_test
class Conv3DTest(OpTestCase):
    """Test case for conv3d op."""

    name = "conv3d"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 16,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 0,
        input_size: Tuple[int, int, int] = (8, 16, 16),
        batch_size: int = 1,
        bias: bool = True,
    ):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.input_size = input_size
        self.batch_size = batch_size
        self.bias = bias

        parts = [
            "conv3d",
            f"in{in_channels}",
            f"out{out_channels}",
            f"k{kernel_size}",
        ]
        if stride != 1:
            parts.append(f"s{stride}")
        if padding != 0:
            parts.append(f"p{padding}")
        parts.append(f"{input_size[0]}x{input_size[1]}x{input_size[2]}")
        if batch_size != 1:
            parts.append(f"b{batch_size}")
        if not bias:
            parts.append("nobias")
        self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["Conv3DTest"]:
        return [
            cls(
                in_channels=3,
                out_channels=16,
                kernel_size=3,
                padding=1,
                input_size=(8, 16, 16),
            ),
            cls(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                stride=2,
                padding=1,
                input_size=(8, 16, 16),
            ),
            cls(in_channels=64, out_channels=128, kernel_size=1, input_size=(4, 8, 8)),
            # Batch size > 1
            cls(
                in_channels=3,
                out_channels=16,
                kernel_size=3,
                padding=1,
                input_size=(8, 16, 16),
                batch_size=2,
            ),
            cls(
                in_channels=3,
                out_channels=16,
                kernel_size=3,
                padding=1,
                input_size=(8, 16, 16),
                bias=False,
            ),
        ]

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(
            self.batch_size,
            self.in_channels,
            self.input_size[0],
            self.input_size[1],
            self.input_size[2],
        )
        return (x,)

    def create_model(self) -> nn.Module:
        return Conv3DModel(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            self.stride,
            self.padding,
            self.bias,
        )


@register_test
class ConvStringPaddingTest(OpTestCase):
    """Test case for conv{1,2,3}d with padding="valid" or "same".

    These export as aten.conv*d.padding, which decomposes to aten.convolution
    (plus constant_pad_nd when "same" needs more padding on one side).
    """

    name = "conv_padding"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        ndim: int = 2,
        padding: str = "same",
        kernel_size=3,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        dtype: torch.dtype = torch.float32,
        in_channels: int = 4,
        out_channels: int = 8,
        input_size: int = 11,
    ):
        self.ndim = ndim
        self.padding = padding
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.groups = groups
        self.dtype = dtype
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.input_size = input_size
        if dtype == torch.bfloat16:
            self.rtol = 1e-2
            self.atol = 1e-2

        kernel = kernel_size if isinstance(kernel_size, tuple) else (kernel_size,)
        # "same" pads one side more when the total padding dilation * (k - 1) is odd.
        uneven = padding == "same" and any(dilation * (k - 1) % 2 for k in kernel)
        self.expected_node_counts = {f"Conv{ndim}DNode": 1, "PadNode": int(uneven)}

        parts = [
            f"conv{ndim}d",
            padding,
            "k" + "x".join(str(k) for k in kernel),
        ]
        if stride != 1:
            parts.append(f"s{stride}")
        if dilation != 1:
            parts.append(f"d{dilation}")
        if groups != 1:
            parts.append(f"g{groups}")
        if dtype != torch.float32:
            parts.append(str(dtype).split(".")[-1])
        self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["ConvStringPaddingTest"]:
        # Patch embedding: non-overlapping 16x16 patches.
        patches = {
            "padding": "valid",
            "kernel_size": 16,
            "stride": 16,
            "in_channels": 3,
            "out_channels": 16,
            "input_size": 64,
        }
        return [
            cls(**patches),
            cls(padding="valid", dilation=2, groups=2),
            cls(padding="same", kernel_size=3),
            cls(padding="same", kernel_size=4),
            cls(padding="same", kernel_size=(4, 3)),
            cls(padding="same", kernel_size=4, dilation=2),
            cls(padding="same", kernel_size=4, dilation=3),
            cls(ndim=1, padding="valid", kernel_size=5, stride=2),
            cls(ndim=1, padding="same", kernel_size=4),
            cls(ndim=3, padding="valid", input_size=6),
            cls(ndim=3, padding="same", kernel_size=2, input_size=6),
            cls(**patches, dtype=torch.bfloat16),
            cls(padding="same", kernel_size=4, dtype=torch.bfloat16),
        ]

    def create_model(self) -> nn.Module:
        conv = (nn.Conv1d, nn.Conv2d, nn.Conv3d)[self.ndim - 1]
        model = conv(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )
        return model.to(self.dtype)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        shape = (2, self.in_channels) + (self.input_size,) * self.ndim
        return (torch.randn(shape, dtype=self.dtype),)


class ConvTranspose1dModel(nn.Module):
    """Simple model using ConvTranspose1d."""

    def __init__(
        self,
        in_channels: int = 16,
        out_channels: int = 32,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 0,
        output_padding: int = 0,
        bias: bool = True,
        groups: int = 1,
    ):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=bias,
            groups=groups,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_transpose(x)


@register_test
class ConvTranspose1dTest(OpTestCase):
    """Test case for nn.ConvTranspose1d."""

    name = "conv_transpose1d"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        in_channels: int = 16,
        out_channels: int = 32,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 0,
        output_padding: int = 0,
        bias: bool = True,
        groups: int = 1,
        batch_size: int = 2,
        seq_len: int = 64,
    ):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias = bias
        self.groups = groups
        self.batch_size = batch_size
        self.seq_len = seq_len

        parts = ["conv_transpose1d"]
        if stride != 1:
            parts.append(f"s{stride}")
        if padding != 0:
            parts.append(f"p{padding}")
        if output_padding != 0:
            parts.append(f"op{output_padding}")
        if not bias:
            parts.append("no_bias")
        if groups != 1:
            parts.append(f"g{groups}")
        self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["ConvTranspose1dTest"]:
        return [
            cls(),
            cls(bias=False),
            cls(stride=2),
            cls(stride=2, output_padding=1),
            cls(padding=1),
            cls(in_channels=8, out_channels=8, groups=8),  # depthwise
            cls(in_channels=6, out_channels=6, groups=3),  # grouped
        ]

    def create_model(self) -> nn.Module:
        return ConvTranspose1dModel(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            self.stride,
            self.padding,
            self.output_padding,
            self.bias,
            self.groups,
        )

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.batch_size, self.in_channels, self.seq_len)
        return (x,)


class ConvTranspose2DModel(nn.Module):
    """Model that performs 2D transposed convolution."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        output_padding: int = 0,
        bias: bool = True,
        groups: int = 1,
    ):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=bias,
            groups=groups,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_transpose(x)


@register_test
class ConvTranspose2DTest(OpTestCase):
    """Test case for nn.ConvTranspose2d."""

    name = "conv_transpose2d"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 16,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 0,
        output_padding: int = 0,
        input_size: Tuple[int, int] = (32, 32),
        batch_size: int = 1,
        bias: bool = True,
        groups: int = 1,
    ):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.input_size = input_size
        self.batch_size = batch_size
        self.bias = bias
        self.groups = groups

        parts = [
            "conv_transpose2d",
            f"in{in_channels}",
            f"out{out_channels}",
            f"k{kernel_size}",
        ]
        if stride != 1:
            parts.append(f"s{stride}")
        if padding != 0:
            parts.append(f"p{padding}")
        if output_padding != 0:
            parts.append(f"op{output_padding}")
        parts.append(f"{input_size[0]}x{input_size[1]}")
        if not bias:
            parts.append("nobias")
        if groups != 1:
            parts.append(f"g{groups}")
        self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["ConvTranspose2DTest"]:
        return [
            cls(in_channels=3, out_channels=16, kernel_size=3, padding=1),
            cls(in_channels=16, out_channels=32, kernel_size=3, stride=2, padding=1),
            cls(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1,
            ),
            cls(in_channels=64, out_channels=128, kernel_size=1),
            cls(in_channels=3, out_channels=16, kernel_size=3, padding=1, bias=False),
            cls(
                in_channels=8, out_channels=8, kernel_size=3, padding=1, groups=8
            ),  # depthwise
            cls(
                in_channels=6, out_channels=6, kernel_size=3, padding=1, groups=3
            ),  # grouped
        ]

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(
            self.batch_size,
            self.in_channels,
            self.input_size[0],
            self.input_size[1],
        )
        return (x,)

    def create_model(self) -> nn.Module:
        return ConvTranspose2DModel(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            self.stride,
            self.padding,
            self.output_padding,
            self.bias,
            self.groups,
        )


class ConvTranspose3DModel(nn.Module):
    """Model that performs 3D transposed convolution."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        output_padding: int = 0,
        bias: bool = True,
    ):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_transpose(x)


@register_test
class ConvTranspose3DTest(OpTestCase):
    """Test case for nn.ConvTranspose3d."""

    name = "conv_transpose3d"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 16,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 0,
        output_padding: int = 0,
        input_size: Tuple[int, int, int] = (8, 16, 16),
        batch_size: int = 1,
        bias: bool = True,
    ):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.input_size = input_size
        self.batch_size = batch_size
        self.bias = bias

        parts = [
            "conv_transpose3d",
            f"in{in_channels}",
            f"out{out_channels}",
            f"k{kernel_size}",
        ]
        if stride != 1:
            parts.append(f"s{stride}")
        if padding != 0:
            parts.append(f"p{padding}")
        if output_padding != 0:
            parts.append(f"op{output_padding}")
        parts.append(f"{input_size[0]}x{input_size[1]}x{input_size[2]}")
        if not bias:
            parts.append("nobias")
        self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["ConvTranspose3DTest"]:
        return [
            cls(in_channels=3, out_channels=16, kernel_size=3, padding=1),
            cls(in_channels=16, out_channels=32, kernel_size=3, stride=2, padding=1),
            cls(in_channels=64, out_channels=128, kernel_size=1),
            cls(in_channels=3, out_channels=16, kernel_size=3, padding=1, bias=False),
        ]

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(
            self.batch_size,
            self.in_channels,
            self.input_size[0],
            self.input_size[1],
            self.input_size[2],
        )
        return (x,)

    def create_model(self) -> nn.Module:
        return ConvTranspose3DModel(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            self.stride,
            self.padding,
            self.output_padding,
            self.bias,
        )


class SliceScatterModel(nn.Module):
    """Model that performs slice_scatter."""

    def __init__(self, dim: int = 0, start: int = 0, end: int = 2, step: int = 1):
        super().__init__()
        self.dim = dim
        self.start = start
        self.end = end
        self.step = step

    def forward(self, x: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
        return x.slice_scatter(
            src, dim=self.dim, start=self.start, end=self.end, step=self.step
        )


@register_test
class SliceScatterTest(OpTestCase):
    """Test case for aten.slice_scatter."""

    name = "slice_scatter"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        input_shape: Tuple[int, ...] = (4, 8),
        dim: int = 0,
        start: int = 0,
        end: int = 2,
        step: int = 1,
    ):
        self.input_shape = input_shape
        self.dim = dim
        self.start = start
        self.end = end
        self.step = step

        parts = ["slice_scatter", f"d{dim}", f"s{start}", f"e{end}"]
        if step != 1:
            parts.append(f"step{step}")
        self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["SliceScatterTest"]:
        return [
            # Basic: replace first 2 rows
            cls(input_shape=(4, 8), dim=0, start=0, end=2),
            # Replace middle rows
            cls(input_shape=(4, 8), dim=0, start=1, end=3),
            # Along dim=1
            cls(input_shape=(4, 8), dim=1, start=2, end=6),
            # With step=2
            cls(input_shape=(4, 8), dim=0, start=0, end=4, step=2),
            # 3D tensor
            cls(input_shape=(2, 4, 8), dim=1, start=0, end=2),
        ]

    def create_model(self) -> nn.Module:
        return SliceScatterModel(
            dim=self.dim,
            start=self.start,
            end=self.end,
            step=self.step,
        )

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.input_shape)
        # Compute the src shape: same as x but with the slice size along dim
        src_shape = list(self.input_shape)
        slice_len = len(range(self.start, self.end, self.step))
        src_shape[self.dim] = slice_len
        src = torch.randn(src_shape)
        return (x, src)


class BmmModel(nn.Module):
    """Model that performs batch matrix multiplication."""

    def __init__(self, batch_size: int, n: int, m: int, p: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(batch_size, m, p))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.weight)


@register_test
class BmmTest(OpTestCase):
    """Test case for bmm (batch matrix multiplication)."""

    name = "bmm"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        batch_size: int = 4,
        n: int = 8,
        m: int = 16,
        p: int = 32,
    ):
        self.batch_size = batch_size
        self.n = n
        self.m = m
        self.p = p
        self.name = f"bmm_{batch_size}x{n}x{m}x{p}"

    @classmethod
    def get_test_configs(cls) -> List["BmmTest"]:
        return [
            cls(batch_size=4, n=8, m=16, p=32),
            cls(batch_size=2, n=64, m=64, p=32),
        ]

    def create_model(self) -> nn.Module:
        return BmmModel(self.batch_size, self.n, self.m, self.p)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.batch_size, self.n, self.m)
        return (x,)


class AddmmModel(nn.Module):
    """Model that performs addmm: bias + (mat1 @ mat2)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        alpha: float = 1.0,
        beta: float = 1.0,
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_features))
        else:
            self.bias = None
        self.alpha = alpha
        self.beta = beta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.bias is not None:
            return torch.addmm(
                self.bias, x, self.weight.t(), beta=self.beta, alpha=self.alpha
            )
        else:
            return torch.mm(x, self.weight.t())


@register_test
class AddmmTest(OpTestCase):
    """Test case for addmm."""

    name = "addmm"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        batch_size: int = 2,
        in_features: int = 64,
        out_features: int = 32,
        bias: bool = True,
        alpha: float = 1.0,
        beta: float = 1.0,
    ):
        self.batch_size = batch_size
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.alpha = alpha
        self.beta = beta

        # Build unique test name
        if not bias:
            name = f"addmm_{in_features}x{out_features}_no_bias"
        elif alpha != 1.0 or beta != 1.0:
            name = f"addmm_{in_features}x{out_features}_a{alpha}_b{beta}"
        else:
            name = f"addmm_{in_features}x{out_features}"
        self.name = name

    @classmethod
    def get_test_configs(cls) -> List["AddmmTest"]:
        return [
            cls(
                batch_size=2, in_features=64, out_features=32
            ),  # with bias, default alpha/beta
            cls(
                batch_size=2, in_features=64, out_features=32, bias=False
            ),  # without bias
            cls(batch_size=4, in_features=128, out_features=64),  # larger size
            cls(
                batch_size=2, in_features=64, out_features=32, alpha=2.0, beta=0.5
            ),  # custom alpha/beta
        ]

    def create_model(self) -> nn.Module:
        return AddmmModel(
            self.in_features,
            self.out_features,
            bias=self.bias,
            alpha=self.alpha,
            beta=self.beta,
        )

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.batch_size, self.in_features)
        return (x,)


class ExpandModel(nn.Module):
    """Model that expands a tensor to a larger shape."""

    def __init__(self, target_shape: Tuple[int, ...]):
        super().__init__()
        self.target_shape = target_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.expand(self.target_shape)


@register_test
class ExpandTest(OpTestCase):
    """Test case for expand (expand_copy) op."""

    name = "expand"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        input_shape: Tuple[int, ...] = (1, 3, 1),
        target_shape: Tuple[int, ...] = (2, 3, 4),
    ):
        self.input_shape = input_shape
        self.target_shape = target_shape

        input_str = "x".join(str(s) for s in input_shape)
        target_str = "x".join(str(s) for s in target_shape)
        self.name = f"expand_{input_str}_to_{target_str}"

    @classmethod
    def get_test_configs(cls) -> List["ExpandTest"]:
        return [
            cls(input_shape=(2, 3, 1), target_shape=(2, 3, 4)),
            cls(input_shape=(1, 3, 4), target_shape=(2, 3, 4)),
            cls(input_shape=(1, 1, 4), target_shape=(2, 3, 4)),
            cls(input_shape=(1, 1, 1), target_shape=(2, 3, 4)),
            cls(input_shape=(1, 8), target_shape=(4, 8)),
            cls(input_shape=(1, 1, 1, 64), target_shape=(2, 8, 16, 64)),
            # Expand with -1 (keep dimension unchanged from input)
            cls(input_shape=(93,), target_shape=(1, -1)),
            # Multiple -1 dimensions (keep all but first)
            cls(input_shape=(1, 1, 5, 8), target_shape=(1, -1, -1, -1)),
            # Multiple -1 with actual expansion on first dim
            cls(input_shape=(1, 3, 5, 8), target_shape=(2, -1, -1, -1)),
            # Two -1 dimensions at start
            cls(input_shape=(2, 3, 4), target_shape=(-1, -1, 4)),
        ]

    def create_model(self) -> nn.Module:
        return ExpandModel(self.target_shape)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.input_shape)
        return (x,)


class IndexModel(nn.Module):
    """Model that indexes a tensor using another tensor."""

    def __init__(self, dim: int = 0):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        return x[(slice(None),) * self.dim + (indices,)]


@register_test
class IndexTest(OpTestCase):
    """Test case for tensor indexing."""

    name = "index"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        table_shape: Tuple[int, ...] = (100,),
        index_shape: Tuple[int, ...] = (10,),
        dim: int = 0,
    ):
        self.table_shape = table_shape
        self.index_shape = index_shape
        self.dim = dim
        self.name = (
            f"index_{'x'.join(map(str, table_shape))}"
            f"_idx{'x'.join(map(str, index_shape))}{f'_dim{dim}' if dim else ''}"
        )

    @classmethod
    def get_test_configs(cls) -> List["IndexTest"]:
        return [
            cls(table_shape=(100,), index_shape=(10,)),
            cls(table_shape=(50,), index_shape=(5,)),
            # Each index picks a whole row, unlike gather on the same shapes.
            cls(table_shape=(5, 3), index_shape=(2, 3)),
            # One index tensor on a later axis, as in x[:, i].
            cls(table_shape=(3, 5), index_shape=(3, 2), dim=1),
        ]

    def create_model(self) -> nn.Module:
        return IndexModel(self.dim)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.table_shape)
        indices = torch.randint(0, self.table_shape[self.dim], self.index_shape)
        return (x, indices)


class AdvancedIndexModel(nn.Module):
    """Model that performs advanced (multi-index) tensor indexing.

    Implements x[i0, i1, ...] with multiple index tensors, which maps to
    aten.index.Tensor with multiple non-None indices.
    """

    def __init__(self, num_indexed_dims: int):
        super().__init__()
        self.num_indexed_dims = num_indexed_dims

    def forward(self, x: torch.Tensor, *indices: torch.Tensor) -> torch.Tensor:
        idx_list = list(indices)
        return x[tuple(idx_list)]


@register_test
class AdvancedIndexTest(OpTestCase):
    """Test case for multi-index tensor indexing (advanced/fancy indexing)."""

    name = "advanced_index"
    rtol = 1e-4
    atol = 1e-4
    expected_node_counts = {
        "GatherNode": 1,
        "ReshapeNode": 1,
        "TransposeNode": 0,
        "SymSizeNode": 0,
    }

    def __init__(
        self,
        input_shape: Tuple[int, ...] = (4, 5, 6),
        num_indexed_dims: int = 2,
        num_indices: int = 3,
    ):
        self.input_shape = input_shape
        self.num_indexed_dims = num_indexed_dims
        self.num_indices = num_indices
        self.name = (
            f"advanced_index_{'x'.join(str(s) for s in input_shape)}"
            f"_dims{num_indexed_dims}_idx{num_indices}"
        )

    @classmethod
    def get_test_configs(cls) -> List["AdvancedIndexTest"]:
        return [
            # 2D input, index both dims
            cls(input_shape=(8, 6), num_indexed_dims=2, num_indices=4),
            # 3D input, index all 3 dims
            cls(input_shape=(4, 5, 6), num_indexed_dims=3, num_indices=3),
            # 4D input, index all 4 dims (the original failing case)
            cls(input_shape=(2, 3, 4, 5), num_indexed_dims=4, num_indices=2),
            # 3D input, index 2 of 3 dims
            cls(input_shape=(4, 5, 6), num_indexed_dims=2, num_indices=5),
        ]

    def create_model(self) -> nn.Module:
        return AdvancedIndexModel(self.num_indexed_dims)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.input_shape)
        indices = []
        for dim in range(self.num_indexed_dims):
            idx = torch.randint(0, self.input_shape[dim], (self.num_indices,))
            indices.append(idx)
        return (x, *indices)


class DynamicAdvancedIndexModel(nn.Module):
    def __init__(self, has_leading_dim: bool):
        super().__init__()
        self.has_leading_dim = has_leading_dim

    def forward(self, x, rows, columns):
        if self.has_leading_dim:
            return x[:, rows, columns]
        return x[rows, columns]


@register_test
class DynamicAdvancedIndexTest(OpTestCase):
    """Broadcast index dimensions must remain dynamic through gather/reshape."""

    name = "dynamic_advanced_index"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        trailing_dim: bool = False,
        leading_dim: Optional[int] = None,
        test_rows: int = 4,
        test_columns: int = 5,
    ):
        self.trailing_dim = trailing_dim
        self.leading_dim = leading_dim
        self.expected_node_counts = {
            "GatherNode": 1,
            "ReshapeNode": 1,
            "TransposeNode": int(leading_dim is not None and leading_dim > 1),
            "SymSizeNode": 2,
        }
        self.test_rows = test_rows
        self.test_columns = test_columns
        self.name = (
            f"dynamic_advanced_index_tail{trailing_dim}_leading{leading_dim}"
            f"_runtime{test_rows}x{test_columns}"
        )

    @classmethod
    def get_test_configs(cls) -> List["DynamicAdvancedIndexTest"]:
        return [
            cls(
                trailing_dim=trailing,
                leading_dim=leading,
                test_rows=rows,
                test_columns=columns,
            )
            for trailing, leading in (
                (False, None),
                (True, None),
                (True, 1),
                (False, 2),
                (True, 2),
            )
            for rows, columns in ((4, 5), (3, 2))
        ]

    def create_model(self) -> nn.Module:
        return DynamicAdvancedIndexModel(self.leading_dim is not None)

    def _inputs(self, rows, columns):
        shape = (6, 7) + ((4,) if self.trailing_dim else ())
        if self.leading_dim is not None:
            shape = (self.leading_dim,) + shape
        return (
            torch.randn(shape),
            torch.arange(rows).reshape(-1, 1),
            torch.arange(columns).reshape(1, -1),
        )

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return self._inputs(2, 3)

    def create_test_inputs(self) -> Tuple[torch.Tensor, ...]:
        return self._inputs(self.test_rows, self.test_columns)

    def get_dynamic_shapes(self) -> Optional[Dict]:
        return {
            "x": None,
            "rows": {0: Dim("rows", min=2, max=4)},
            "columns": {1: Dim("columns", min=2, max=5)},
        }


class AdvancedIndexLayoutModel(nn.Module):
    def __init__(self, axes: Tuple[int, int]):
        super().__init__()
        self.axes = axes

    def forward(self, x, rows, columns):
        indices = [None] * x.ndim
        indices[self.axes[0]] = rows
        indices[self.axes[1]] = columns
        return torch.ops.aten.index.Tensor(x, indices)


@register_test
class AdvancedIndexLayoutTest(OpTestCase):
    """Preserve index ordering without transposing singleton or separated blocks."""

    name = "advanced_index_layout"

    def __init__(self, input_shape, axes, index_shape, expected_transposes):
        self.input_shape = input_shape
        self.axes = axes
        self.index_shape = index_shape
        self.name = f"advanced_index_layout_{input_shape}_{axes}_{index_shape}"
        self.expected_node_counts = {
            "GatherNode": 1,
            "ReshapeNode": 1,
            "TransposeNode": expected_transposes,
            "SymSizeNode": 0,
        }

    @classmethod
    def get_test_configs(cls) -> List["AdvancedIndexLayoutTest"]:
        return [
            cls((2, 6, 7), (1, 2), (2, 3), 1),
            cls((2, 3, 6, 7, 4), (2, 3), (2, 3), 1),
            cls((1, 1, 6, 7), (2, 3), (2, 3), 0),
            cls((2, 6, 7), (1, 2), (), 0),
            cls((2, 6, 7), (1, 2), (1, 1), 0),
            cls((2, 6, 4, 7, 3), (1, 3), (2, 3), 0),
        ]

    def create_model(self) -> nn.Module:
        return AdvancedIndexLayoutModel(self.axes)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (
            torch.randn(self.input_shape),
            torch.randint(self.input_shape[self.axes[0]], self.index_shape),
            torch.randint(self.input_shape[self.axes[1]], self.index_shape),
        )


class GatherModel(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        return torch.gather(x, self.dim, index)


@register_test
class GatherTest(OpTestCase):
    """aten.gather, including an index smaller than the input on another dim."""

    name = "gather"

    def __init__(
        self, shape, dim, index_shape, dtype=torch.float32, slices=0, dynamic=False
    ):
        self.shape = shape
        self.dim = dim
        self.index_shape = index_shape
        self.dtype = dtype
        self.dynamic = dynamic
        self.expected_node_counts = {"TakeAlongAxisNode": 1, "SliceNode": slices}
        self.name = (
            f"gather_{'x'.join(map(str, shape))}_dim{dim}"
            f"_idx{'x'.join(map(str, index_shape))}_{str(dtype).split('.')[-1]}"
            f"{'_dynamic' if dynamic else ''}"
        )

    @classmethod
    def get_test_configs(cls) -> List["GatherTest"]:
        return [
            cls((4, 8), 1, (4, 3)),
            cls((4, 8), 0, (2, 8)),
            cls((2, 3, 5), -1, (2, 3, 2), torch.bfloat16),
            cls((4, 8), 0, (2, 3), torch.int32, slices=1),
            cls((4, 5, 6), 1, (2, 3, 4), slices=2),
            cls((6, 8), 1, (1, 2), torch.int64, slices=1),
            # A dynamic input size is not known to match the index size.
            cls((6, 8), 1, (3, 2), slices=1, dynamic=True),
        ]

    def create_model(self) -> nn.Module:
        return GatherModel(self.dim)

    def _inputs(self, shape):
        x = (torch.randn(shape) * 100).to(self.dtype)
        index = torch.randint(0, shape[self.dim], self.index_shape)
        return (x, index)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return self._inputs(self.shape)

    def create_test_inputs(self) -> Tuple[torch.Tensor, ...]:
        if not self.dynamic:
            return self.create_inputs()
        return self._inputs((4, *self.shape[1:]))

    def get_dynamic_shapes(self) -> Optional[Dict]:
        if not self.dynamic:
            return None
        return {"x": {0: Dim("rows", min=3, max=8)}, "index": None}


class IndexPutModel(nn.Module):
    def __init__(self, axes: Tuple[int, ...], accumulate: bool):
        super().__init__()
        self.axes = axes
        self.accumulate = accumulate

    def forward(self, x, values, *indices):
        index_list = [None] * (max(self.axes) + 1)
        for axis, index in zip(self.axes, indices):
            index_list[axis] = index
        return torch.ops.aten.index_put.default(x, index_list, values, self.accumulate)


@register_test
class IndexPutTest(OpTestCase):
    """aten.index_put with tensor indices, plain and with accumulate.

    Plain index_put leaves the winner of a repeated position undefined, so
    plain configs index each position once. Accumulate configs repeat
    positions on purpose, since those must add up.
    """

    name = "index_put"

    def __init__(
        self,
        shape,
        indices,
        values_shape,
        accumulate=False,
        dtype=torch.float32,
        dynamic=False,
        nodes=None,
    ):
        self.shape = shape
        self.indices = indices
        self.values_shape = values_shape
        self.accumulate = accumulate
        self.dtype = dtype
        self.dynamic = dynamic
        self.expected_node_counts = {"ScatterNode": 1, **(nodes or {})}
        self.name = (
            f"index_put_{'x'.join(map(str, shape))}_axes"
            f"{''.join(map(str, indices))}_acc{int(accumulate)}"
            f"_{str(dtype).split('.')[-1]}{'_dynamic' if dynamic else ''}"
        )

    @classmethod
    def get_test_configs(cls) -> List["IndexPutTest"]:
        rows, cols = torch.tensor([[0], [2], [3]]), torch.tensor([[1, 4, 0, 5]])
        return [
            # The MoE dispatch: slots[expert, slot] = x[token].
            cls(
                (4, 6, 8),
                {0: torch.tensor([3, 0, 1, 3, 2]), 1: torch.tensor([0, 2, 5, 1, 4])},
                (5, 8),
                dtype=torch.bfloat16,
            ),
            # The MoE combine: out.index_add_(0, token, y), with repeats.
            cls(
                (6, 8),
                {0: torch.tensor([1, 4, 1, 0, 4, 1])},
                (6, 8),
                True,
                torch.float16,
            ),
            cls((6, 8), {0: torch.tensor([5, 0, 5, 2])}, (4, 8), True, torch.int32),
            # A scalar value and negative indices.
            cls(
                (4, 6),
                {0: torch.tensor([-1, 0, 2])},
                (),
                nodes={"BroadcastToNode": 1},
            ),
            cls((6,), {0: torch.tensor([4, 1])}, (2,), dtype=torch.bool),
            # A leading full slice: the index dims move to the front.
            cls(
                (2, 6, 8),
                {1: torch.tensor([3, 0, 3])},
                (3, 8),
                True,
                torch.bfloat16,
                nodes={"BroadcastToNode": 1, "TransposeNode": 1},
            ),
            cls(
                (2, 5, 6, 3),
                {1: torch.tensor([[0, 1], [2, 3]]), 2: torch.tensor([[5, 0], [1, 4]])},
                (2, 2, 2, 3),
                nodes={"TransposeNode": 1},
            ),
            # A 0-d index after a full slice adds no index dims to move.
            cls(
                (2, 6, 4),
                {1: torch.tensor(3)},
                (2, 4),
                nodes={"TransposeNode": 0},
            ),
            # Separated indexed axes put the index dims in front already.
            cls(
                (2, 4, 3, 5),
                {
                    1: torch.tensor([1, 3], dtype=torch.int32),
                    3: torch.tensor([4, 0], dtype=torch.int32),
                },
                (2, 2, 3),
                nodes={"TransposeNode": 0},
            ),
            # Broadcast indices, and values broadcast along the leading dim.
            cls(
                (5, 6, 2),
                {0: rows, 1: cols},
                (4, 2),
                nodes={"BroadcastToNode": 1},
            ),
            # Values broadcast along their own size-1 dim, as in x[i] = v[:, None].
            cls(
                (6, 8),
                {0: torch.tensor([5, 0, 2])},
                (3, 1),
                nodes={"BroadcastToNode": 1},
            ),
            cls(
                (8, 4),
                {0: torch.tensor([6, 1, 1, 3, 6])},
                (5, 4),
                True,
                dynamic=True,
                nodes={"BroadcastToNode": 0, "SymSizeNode": 0},
            ),
        ]

    def create_model(self) -> nn.Module:
        return IndexPutModel(tuple(self.indices), self.accumulate)

    def _inputs(self, indices):
        values_shape = self.values_shape
        if self.dynamic:
            n = next(iter(indices.values())).shape[0]
            values_shape = (n, *values_shape[1:])
        if self.dtype == torch.bool:
            # Every write flips a value, so a dropped write cannot match.
            x, values = torch.zeros(self.shape), torch.ones(values_shape)
        else:
            # Small integers add up exactly in any order, even in half precision.
            x = torch.randint(-8, 8, self.shape)
            values = torch.randint(-8, 8, values_shape)
        return (x.to(self.dtype), values.to(self.dtype), *indices.values())

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return self._inputs(self.indices)

    def create_test_inputs(self) -> Tuple[torch.Tensor, ...]:
        if not self.dynamic:
            return self.create_inputs()
        return self._inputs({0: torch.tensor([2, 7, 2])})

    def get_dynamic_shapes(self) -> Optional[Dict]:
        if not self.dynamic:
            return None
        n = Dim("n", min=2, max=16)
        return {"x": None, "values": {0: n}, "indices": ({0: n},)}


class IndexUpdateModel(nn.Module):
    """Model that performs index_copy on a mutable buffer.

    This triggers the INDEX_UPDATE pattern which matches aten.index_copy.default
    on a mutable buffer and lowers it to IndexUpdateNode.
    """

    def __init__(
        self,
        buffer_size: int = 128,
        feature_dim: int = 64,
        axis: int = 0,
    ):
        super().__init__()
        self.axis = axis
        if axis == 0:
            self.register_buffer("data", torch.zeros(buffer_size, feature_dim))
        else:
            # axis == 1
            self.register_buffer("data", torch.zeros(feature_dim, buffer_size))

    def forward(self, indices: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        """Update buffer at indices along axis using index_copy."""
        self.data.index_copy_(self.axis, indices, update)
        return self.data.clone()


@register_test
class IndexUpdateTest(OpTestCase):
    """Test case for index_update pattern (index_copy on mutable buffer).

    This tests the INDEX_UPDATE pattern handler which recognizes
    aten.index_copy.default on a mutable buffer and lowers it to IndexUpdateNode.
    The buffer is managed internally by the MLX backend.
    """

    name = "index_update"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        buffer_size: int = 128,
        feature_dim: int = 64,
        num_indices: int = 8,
        axis: int = 0,
    ):
        self.buffer_size = buffer_size
        self.feature_dim = feature_dim
        self.num_indices = num_indices
        self.axis = axis
        self.name = (
            f"index_update_axis{axis}_{buffer_size}x{feature_dim}_idx{num_indices}"
        )

    @classmethod
    def get_test_configs(cls) -> List["IndexUpdateTest"]:
        return [
            # Basic case: update along axis 0
            cls(buffer_size=128, feature_dim=64, num_indices=8, axis=0),
            # Smaller buffer
            cls(buffer_size=32, feature_dim=16, num_indices=4, axis=0),
            # Update along axis 1
            cls(buffer_size=64, feature_dim=32, num_indices=8, axis=1),
        ]

    def create_model(self) -> nn.Module:
        return IndexUpdateModel(
            buffer_size=self.buffer_size,
            feature_dim=self.feature_dim,
            axis=self.axis,
        )

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        # Create unique indices (no duplicates) for index_copy
        # PyTorch requires int64 (long) for indices
        indices = torch.randperm(self.buffer_size)[: self.num_indices].to(torch.int64)

        # Create update tensor with shape matching the indexed dimension
        if self.axis == 0:
            update = torch.randn(self.num_indices, self.feature_dim)
        else:
            update = torch.randn(self.feature_dim, self.num_indices)

        return (indices, update)


class SplitWithSizesModel(nn.Module):
    """Model that splits a tensor into chunks with specified sizes."""

    def __init__(self, sizes, dim=0):
        super().__init__()
        self.sizes = sizes
        self.dim = dim

    def forward(self, x):
        chunks = torch.ops.aten.split_with_sizes_copy.default(x, self.sizes, self.dim)
        return chunks[0]


class SplitWithSizesMultiOutputModel(nn.Module):
    """Model that splits with specified sizes and uses multiple outputs."""

    def __init__(self, sizes, dim=0):
        super().__init__()
        self.sizes = sizes
        self.dim = dim

    def forward(self, x):
        chunks = torch.ops.aten.split_with_sizes_copy.default(x, self.sizes, self.dim)
        return chunks[0] + chunks[-1]


class SplitUniformModel(nn.Module):
    """Model that splits a tensor into chunks of uniform size using torch.split."""

    def __init__(self, split_size, dim=0):
        super().__init__()
        self.split_size = split_size
        self.dim = dim

    def forward(self, x):
        chunks = torch.split(x, self.split_size, dim=self.dim)
        return chunks[0]


class SplitUniformMultiOutputModel(nn.Module):
    """Model that splits uniformly and uses multiple outputs."""

    def __init__(self, split_size, dim=0):
        super().__init__()
        self.split_size = split_size
        self.dim = dim

    def forward(self, x):
        chunks = torch.split(x, self.split_size, dim=self.dim)
        return torch.cat([chunks[0], chunks[-1]], dim=self.dim)


@register_test
class SplitTest(OpTestCase):
    name = "split"
    rtol = 1e-5
    atol = 1e-5

    def __init__(self, shape, model_cls, model_kwargs, tag=""):
        self.shape = shape
        self.model_cls = model_cls
        self.model_kwargs = model_kwargs
        self.name = f"split_{tag}" if tag else "split"

    @classmethod
    def get_test_configs(cls) -> List["SplitTest"]:
        return [
            # split_with_sizes_copy tests
            cls(
                shape=(9, 4),
                model_cls=SplitWithSizesModel,
                model_kwargs={"sizes": [2, 3, 4], "dim": 0},
                tag="sizes_dim0",
            ),
            cls(
                shape=(3, 10),
                model_cls=SplitWithSizesModel,
                model_kwargs={"sizes": [2, 3, 5], "dim": 1},
                tag="sizes_dim1",
            ),
            cls(
                shape=(2, 12, 4),
                model_cls=SplitWithSizesModel,
                model_kwargs={"sizes": [3, 4, 5], "dim": 1},
                tag="sizes_3d",
            ),
            cls(
                shape=(8, 4),
                model_cls=SplitWithSizesModel,
                model_kwargs={"sizes": [3, 5], "dim": 0},
                tag="sizes_two",
            ),
            cls(
                shape=(10, 3),
                model_cls=SplitWithSizesMultiOutputModel,
                model_kwargs={"sizes": [5, 5], "dim": 0},
                tag="sizes_multi",
            ),
            # torch.split (uniform) tests
            cls(
                shape=(10, 4),
                model_cls=SplitUniformModel,
                model_kwargs={"split_size": 3, "dim": 0},
                tag="uniform_dim0",
            ),
            cls(
                shape=(3, 7),
                model_cls=SplitUniformModel,
                model_kwargs={"split_size": 4, "dim": 1},
                tag="uniform_dim1",
            ),
            cls(
                shape=(11, 5),
                model_cls=SplitUniformMultiOutputModel,
                model_kwargs={"split_size": 3, "dim": 0},
                tag="uniform_multi",
            ),
        ]

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(self.shape),)

    def create_model(self) -> nn.Module:
        return self.model_cls(**self.model_kwargs)


class ArangeModel(nn.Module):
    """Model that creates a tensor using arange and multiplies with input."""

    def __init__(self, stop: int, use_dtype: bool = True):
        super().__init__()
        self.stop = stop
        self.use_dtype = use_dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_dtype:
            indices = torch.arange(self.stop, dtype=x.dtype, device=x.device)
        else:
            # No dtype - let MLX infer (defaults to int64 for integer inputs)
            indices = torch.arange(self.stop, device=x.device)
            indices = indices.to(x.dtype)  # Cast for multiplication
        return x * indices


@register_test
class ArangeTest(OpTestCase):
    """Test case for torch.arange()."""

    name = "arange"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        stop: int = 10,
        dtype: torch.dtype = torch.float32,
        use_dtype: bool = True,
    ):
        self.stop = stop
        self.dtype = dtype
        self.use_dtype = use_dtype
        dtype_name = str(dtype).split(".")[-1]
        if use_dtype:
            self.name = f"arange_{stop}_{dtype_name}"
        else:
            self.name = f"arange_{stop}_no_dtype"

    @classmethod
    def get_test_configs(cls) -> List["ArangeTest"]:
        return [
            # With explicit dtype
            cls(stop=10, dtype=torch.float32, use_dtype=True),
            cls(stop=32, dtype=torch.float32, use_dtype=True),
            cls(stop=100, dtype=torch.float32, use_dtype=True),
            cls(stop=16, dtype=torch.int32, use_dtype=True),
            cls(stop=16, dtype=torch.int64, use_dtype=True),
            # Without dtype (let MLX infer)
            cls(stop=10, dtype=torch.float32, use_dtype=False),
            cls(stop=32, dtype=torch.float32, use_dtype=False),
        ]

    def create_model(self) -> nn.Module:
        return ArangeModel(self.stop, use_dtype=self.use_dtype)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        if self.dtype in (torch.int32, torch.int64):
            x = torch.randint(1, 10, (self.stop,), dtype=self.dtype)
        else:
            x = torch.randn(self.stop, dtype=self.dtype)
        return (x,)


class UnaryOpModel(nn.Module):
    """Generic model that applies a single unary torch op."""

    def __init__(self, op_fn: Callable):
        super().__init__()
        self.op_fn = op_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op_fn(x)


def _input_fn(
    uniform: bool = False, scale: float = 1.0, offset: float = 0.0, abs: bool = False
):
    """Return a callable(shape, dtype) that generates a single-element input tuple.

    Args:
        uniform: Use torch.rand (uniform [0,1]) instead of torch.randn (normal).
        scale: Multiply the base tensor by this value.
        offset: Add this value after scaling.
        abs: Apply .abs() to the base tensor before scale/offset.
    """

    def fn(shape, dtype):
        base = (
            torch.rand(shape, dtype=dtype)
            if uniform
            else torch.randn(shape, dtype=dtype)
        )
        if abs:
            base = base.abs()
        return (base * scale + offset,)

    return fn


def _bool_input_fn():
    """Return a callable(shape, dtype) that generates a single-element bool tensor tuple."""

    def fn(shape, _dtype):
        return (torch.randint(0, 2, shape, dtype=torch.bool),)

    return fn


def _int_input_fn(low: int = -100, high: int = 100):
    """Return a callable(shape, dtype) that generates a single-element integer tensor tuple."""

    def fn(shape, dtype):
        return (torch.randint(low, high, shape, dtype=dtype),)

    return fn


def _nan_input_fn(nan_frac: float = 0.3):
    """Return a callable(shape, dtype) that generates inputs with some NaN values.

    Args:
        nan_frac: Fraction of elements to set to NaN (default 0.3 = 30%).
    """

    def fn(shape, dtype):
        x = torch.randn(shape, dtype=dtype)
        mask = torch.rand(shape) > (1.0 - nan_frac)
        x[mask] = float("nan")
        return (x,)

    return fn


def _inf_input_fn():
    """Return a callable(shape, dtype) that generates inputs with some inf values."""

    def fn(shape, dtype):
        x = torch.randn(shape, dtype=dtype)
        # Insert ~20% +inf and ~10% -inf using non-overlapping masks
        mask_pos = torch.rand(shape) > 0.8  # ~20% -> +inf
        mask_neg = (~mask_pos) & (torch.rand(shape) > 0.9)  # ~10% of remaining -> -inf
        x[mask_pos] = float("inf")
        x[mask_neg] = float("-inf")
        return (x,)

    return fn


# Standard shape and dtype configs used by unary tests.
_SHAPES_3 = [(16,), (4, 4), (2, 3, 4)]
_SHAPES_2 = [(16,), (4, 4)]
_UNARY_DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def _make_unary_op_test(
    op_name: str,
    op_fn: Callable,
    shapes: List[Tuple[int, ...]] = None,
    dtypes: List[torch.dtype] = None,
    input_fn: Callable = None,
) -> type:
    """Generate a registered OpTestCase subclass for a unary math op.

    Args:
        op_name: Name used for test registration and output directories.
        op_fn: The torch function to test (e.g. torch.floor).
        shapes: List of input shapes. Defaults to _SHAPES_2.
        dtypes: List of dtypes to test. Defaults to _UNARY_DTYPES.
        input_fn: Callable(shape, dtype) -> Tuple[Tensor, ...] that creates inputs.
                  Defaults to _input_fn() (standard randn).
    """
    if shapes is None:
        shapes = _SHAPES_2
    if dtypes is None:
        dtypes = _UNARY_DTYPES
    if input_fn is None:
        input_fn = _input_fn()

    class _Test(OpTestCase):
        name = op_name

        def __init__(
            self,
            shape: Tuple[int, ...],
            dtype: torch.dtype,
        ):
            self.shape = shape
            self.dtype = dtype
            shape_str = "x".join(str(s) for s in shape)
            dtype_str = str(dtype).replace("torch.", "")
            self.name = f"{op_name}_{shape_str}_{dtype_str}"

        @classmethod
        def get_test_configs(cls) -> List["_Test"]:
            return [cls(shape=s, dtype=d) for s in shapes for d in dtypes]

        def create_inputs(self) -> Tuple[torch.Tensor, ...]:
            return input_fn(self.shape, self.dtype)

        def create_model(self) -> nn.Module:
            return UnaryOpModel(op_fn)

    _Test.__name__ = f"{op_name.title().replace('_', '')}Test"
    _Test.__qualname__ = _Test.__name__
    return _Test


# fmt: off
# Each entry is a dict with required keys "op_name" and "op_fn".
# Optional keys: "shapes" (default _SHAPES_2), "dtypes" (default _UNARY_DTYPES),
#                "input_fn" (default _input_fn()).
# _input_fn(uniform, scale, offset) — uniform=True uses rand, False uses randn.
_UNARY_OP_TESTS = [
    {"op_name": "floor",      "op_fn": torch.floor,      "shapes": _SHAPES_3, "input_fn": _input_fn(scale=10)},
    {"op_name": "ceil",       "op_fn": torch.ceil,       "shapes": _SHAPES_3, "input_fn": _input_fn(scale=10)},
    {"op_name": "trunc",      "op_fn": torch.trunc,      "shapes": _SHAPES_3, "input_fn": _input_fn(scale=10)},
    {"op_name": "square",     "op_fn": torch.square,     "shapes": _SHAPES_3},
    {"op_name": "exp",        "op_fn": torch.exp,        "shapes": _SHAPES_3},
    {"op_name": "sin",        "op_fn": torch.sin,        "shapes": _SHAPES_3, "input_fn": _input_fn(scale=3.14159)},
    {"op_name": "cos",        "op_fn": torch.cos,        "shapes": _SHAPES_3, "input_fn": _input_fn(scale=3.14159)},
    {"op_name": "tan",        "op_fn": torch.tan,        "input_fn": _input_fn(scale=0.5)},
    {"op_name": "asin",       "op_fn": torch.asin,       "input_fn": _input_fn(uniform=True, scale=2, offset=-1)},
    {"op_name": "acos",       "op_fn": torch.acos,       "input_fn": _input_fn(uniform=True, scale=2, offset=-1)},
    {"op_name": "atan",       "op_fn": torch.atan},
    {"op_name": "sinh",       "op_fn": torch.sinh},
    {"op_name": "cosh",       "op_fn": torch.cosh},
    {"op_name": "asinh",      "op_fn": torch.asinh},
    {"op_name": "acosh",      "op_fn": torch.acosh,      "input_fn": _input_fn(uniform=True, offset=1.0)},
    {"op_name": "atanh",      "op_fn": torch.atanh,      "input_fn": _input_fn(uniform=True, scale=1.8, offset=-0.9)},
    {"op_name": "log2",       "op_fn": torch.log2,       "input_fn": _input_fn(uniform=True, offset=0.1)},
    {"op_name": "log10",      "op_fn": torch.log10,      "input_fn": _input_fn(uniform=True, offset=0.1)},
    {"op_name": "log1p",      "op_fn": torch.log1p,      "input_fn": _input_fn(uniform=True)},
    {"op_name": "erf",        "op_fn": torch.erf},
    {"op_name": "expm1",      "op_fn": torch.expm1},
    {"op_name": "round",      "op_fn": torch.round,      "input_fn": _input_fn(scale=10)},
    {"op_name": "reciprocal", "op_fn": torch.reciprocal, "input_fn": _input_fn(offset=1.0)},
    {"op_name": "sqrt",       "op_fn": torch.sqrt,       "input_fn": _input_fn(uniform=True, offset=0.1)},
    {"op_name": "abs",        "op_fn": torch.abs},
    {"op_name": "neg",        "op_fn": torch.neg},
    {"op_name": "logical_not","op_fn": torch.logical_not, "shapes": [(2, 3, 4), (10,), (4, 8)], "dtypes": [torch.bool], "input_fn": _bool_input_fn()},
    {"op_name": "bitwise_not_int", "op_fn": torch.bitwise_not, "shapes": _SHAPES_3, "dtypes": [torch.int32, torch.int64], "input_fn": _int_input_fn()},
    {"op_name": "isnan",      "op_fn": torch.isnan,      "shapes": _SHAPES_3, "dtypes": [torch.float32, torch.float16, torch.bfloat16], "input_fn": _nan_input_fn()},
    {"op_name": "isinf",      "op_fn": torch.isinf,      "shapes": _SHAPES_3, "dtypes": [torch.float32, torch.float16, torch.bfloat16], "input_fn": _inf_input_fn()},
    # activations
    {"op_name": "relu",    "op_fn": torch.relu,    "shapes": [(2, 3, 4), (10,), (4, 8), (2, 8, 16), (1, 128, 64)], "dtypes": [torch.float32], "input_fn": _input_fn(scale=2, offset=-1)},
    {"op_name": "sigmoid", "op_fn": torch.sigmoid, "shapes": [(2, 3, 4), (10,), (4, 8), (2, 8, 16), (1, 1, 128)],  "dtypes": [torch.float32], "input_fn": _input_fn(scale=2)},
    {"op_name": "tanh",    "op_fn": torch.tanh,    "shapes": [(2, 3, 4), (10,), (4, 8), (2, 8, 16), (1, 1, 128)],  "dtypes": [torch.float32], "input_fn": _input_fn(scale=3)},
    {"op_name": "silu",    "op_fn": nn.SiLU(),     "shapes": [(2, 16, 64), (4, 32, 128)], "dtypes": [torch.float32]},
    # math
    {"op_name": "rsqrt",   "op_fn": torch.rsqrt,   "shapes": [(2, 3, 4), (10,), (4, 8), (2, 8, 16), (1, 64)],     "dtypes": [torch.float32], "input_fn": _input_fn(uniform=True, offset=0.1)},
    {"op_name": "clone",   "op_fn": torch.clone,   "shapes": [(2, 3, 4), (8, 8), (16,)], "dtypes": [torch.float32]},
]
# fmt: on

# Generate and register all unary math op test classes.
for _entry in _UNARY_OP_TESTS:
    _cls = _make_unary_op_test(**_entry)
    register_test(_cls)
    globals()[_cls.__name__] = _cls


class BinaryOpModel(nn.Module):
    def __init__(self, op_fn: Callable):
        super().__init__()
        self.op_fn = op_fn

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.op_fn(a, b)


class PowerScalarModel(nn.Module):
    def __init__(self, exponent: float):
        super().__init__()
        self.exponent = exponent

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        return torch.pow(a, self.exponent)


_BINARY_DTYPES = [torch.float32]


def _make_binary_op_test(
    op_name: str,
    op_fn: Callable,
    shapes: List[Tuple[int, ...]] = None,
    dtypes: List[torch.dtype] = None,
    input_fn_a: Callable = None,
    input_fn_b: Callable = None,
) -> type:
    """Generate a registered OpTestCase subclass for a binary math op."""
    if shapes is None:
        shapes = _SHAPES_3
    if dtypes is None:
        dtypes = _BINARY_DTYPES
    if input_fn_a is None:
        input_fn_a = _input_fn()
    if input_fn_b is None:
        input_fn_b = _input_fn()

    class _Test(OpTestCase):
        name = op_name

        def __init__(
            self,
            shape: Tuple[int, ...],
            dtype: torch.dtype,
        ):
            self.shape = shape
            self.dtype = dtype
            shape_str = "x".join(str(s) for s in shape)
            dtype_str = str(dtype).replace("torch.", "")
            self.name = f"{op_name}_{shape_str}_{dtype_str}"

        @classmethod
        def get_test_configs(cls) -> List["_Test"]:
            return [cls(shape=s, dtype=d) for s in shapes for d in dtypes]

        def create_inputs(self) -> Tuple[torch.Tensor, ...]:
            return input_fn_a(self.shape, self.dtype) + input_fn_b(
                self.shape, self.dtype
            )

        def create_model(self) -> nn.Module:
            return BinaryOpModel(op_fn)

    _Test.__name__ = f"{op_name.title().replace('_', '')}Test"
    _Test.__qualname__ = _Test.__name__
    return _Test


# fmt: off
_BINARY_OP_TESTS = [
    # math
    {"op_name": "maximum",       "op_fn": torch.maximum},
    {"op_name": "minimum",       "op_fn": torch.minimum},
    {"op_name": "atan2",         "op_fn": torch.atan2},
    {"op_name": "logaddexp",     "op_fn": torch.logaddexp},
    {"op_name": "floor_divide",      "op_fn": torch.floor_divide, "input_fn_a": _input_fn(scale=10), "input_fn_b": _input_fn(abs=True, offset=1)},
    {"op_name": "floor_divide_int",  "op_fn": torch.floor_divide, "dtypes": [torch.int32], "input_fn_a": _int_input_fn(-100, 100), "input_fn_b": _int_input_fn(1, 10)},
    {"op_name": "remainder",         "op_fn": torch.remainder,    "input_fn_a": _input_fn(scale=10), "input_fn_b": _input_fn(abs=True, offset=1)},
    {"op_name": "remainder_int",     "op_fn": torch.remainder,    "dtypes": [torch.int32], "input_fn_a": _int_input_fn(-100, 100), "input_fn_b": _int_input_fn(1, 10)},
    {"op_name": "power",         "op_fn": torch.pow,          "input_fn_a": _input_fn(uniform=True, offset=0.5), "input_fn_b": _input_fn(uniform=True, scale=2)},
    # comparison
    {"op_name": "less",          "op_fn": torch.lt, "shapes": [(2, 3, 4), (10,), (4, 8)], "dtypes": [torch.float32, torch.bfloat16]},
    {"op_name": "less_equal",    "op_fn": torch.le, "shapes": [(2, 3, 4), (10,)], "dtypes": [torch.float32]},
    {"op_name": "greater",       "op_fn": torch.gt, "shapes": [(2, 3, 4), (10,)], "dtypes": [torch.float32]},
    {"op_name": "greater_equal", "op_fn": torch.ge, "shapes": [(2, 3, 4), (10,)], "dtypes": [torch.float32]},
    {"op_name": "equal",         "op_fn": torch.eq, "shapes": [(2, 3, 4), (10,)], "dtypes": [torch.float32]},
    {"op_name": "not_equal",     "op_fn": torch.ne, "shapes": [(2, 3, 4), (10,)], "dtypes": [torch.float32]},
    # logical
    {"op_name": "bitwise_and_bool", "op_fn": torch.bitwise_and, "shapes": _SHAPES_3, "dtypes": [torch.bool], "input_fn_a": _bool_input_fn(), "input_fn_b": _bool_input_fn()},
    {"op_name": "bitwise_and_int",  "op_fn": torch.bitwise_and, "shapes": _SHAPES_3, "dtypes": [torch.int32, torch.int64], "input_fn_a": _int_input_fn(0, 256), "input_fn_b": _int_input_fn(0, 256)},
    {"op_name": "bitwise_or_bool",  "op_fn": torch.bitwise_or,  "shapes": _SHAPES_3, "dtypes": [torch.bool], "input_fn_a": _bool_input_fn(), "input_fn_b": _bool_input_fn()},
    {"op_name": "bitwise_or_int",   "op_fn": torch.bitwise_or,  "shapes": _SHAPES_3, "dtypes": [torch.int32, torch.int64], "input_fn_a": _int_input_fn(0, 256), "input_fn_b": _int_input_fn(0, 256)},
    {"op_name": "bitwise_xor_bool", "op_fn": torch.bitwise_xor, "shapes": _SHAPES_3, "dtypes": [torch.bool], "input_fn_a": _bool_input_fn(), "input_fn_b": _bool_input_fn()},
    {"op_name": "bitwise_xor_int",  "op_fn": torch.bitwise_xor, "shapes": _SHAPES_3, "dtypes": [torch.int32, torch.int64], "input_fn_a": _int_input_fn(0, 256), "input_fn_b": _int_input_fn(0, 256)},
    {"op_name": "logical_and",   "op_fn": torch.logical_and, "shapes": [(2, 3, 4), (10,), (4, 8)], "dtypes": [torch.bool], "input_fn_a": _bool_input_fn(), "input_fn_b": _bool_input_fn()},
    {"op_name": "logical_or",    "op_fn": torch.logical_or,  "shapes": [(2, 3, 4), (10,), (4, 8)], "dtypes": [torch.bool], "input_fn_a": _bool_input_fn(), "input_fn_b": _bool_input_fn()},
]
# fmt: on


for _entry in _BINARY_OP_TESTS:
    _cls = _make_binary_op_test(**_entry)
    register_test(_cls)
    globals()[_cls.__name__] = _cls


class BitwiseAndScalarModel(nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        return torch.bitwise_and(a, self.scalar)


@register_test
class BitwiseAndScalarTest(OpTestCase):
    """Test case for aten.bitwise_and op (Tensor_Scalar variant)."""

    name = "bitwise_and_scalar"

    def __init__(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
        scalar,
    ):
        self.shape = shape
        self.dtype = dtype
        self.scalar = scalar
        shape_str = "x".join(str(s) for s in shape)
        dtype_str = str(dtype).replace("torch.", "")
        self.name = f"bitwise_and_scalar_{shape_str}_{dtype_str}"

    @classmethod
    def get_test_configs(cls) -> List["BitwiseAndScalarTest"]:
        return [
            cls(shape=(16,), dtype=torch.bool, scalar=True),
            # Eager computes bool & 2 in int64, so True & 2 is 0.
            cls(shape=(4, 4), dtype=torch.bool, scalar=2),
            cls(shape=(4, 4), dtype=torch.int32, scalar=7),
            cls(shape=(2, 3, 4), dtype=torch.int64, scalar=13),
        ]

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        if self.dtype == torch.bool:
            return _bool_input_fn()(self.shape, self.dtype)
        return _int_input_fn(0, 256)(self.shape, self.dtype)

    def create_model(self) -> nn.Module:
        return BitwiseAndScalarModel(self.scalar)


class BitwiseOrScalarModel(nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        return torch.bitwise_or(a, self.scalar)


@register_test
class BitwiseOrScalarTest(OpTestCase):
    """Test case for aten.bitwise_or op (Tensor_Scalar variant)."""

    name = "bitwise_or_scalar"

    def __init__(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
        scalar,
    ):
        self.shape = shape
        self.dtype = dtype
        self.scalar = scalar
        shape_str = "x".join(str(s) for s in shape)
        dtype_str = str(dtype).replace("torch.", "")
        self.name = f"bitwise_or_scalar_{shape_str}_{dtype_str}"

    @classmethod
    def get_test_configs(cls) -> List["BitwiseOrScalarTest"]:
        return [
            cls(shape=(16,), dtype=torch.bool, scalar=True),
            # Eager computes bool | 2 in int64, so True | 2 is 3.
            cls(shape=(4, 4), dtype=torch.bool, scalar=2),
            cls(shape=(4, 4), dtype=torch.int32, scalar=7),
            cls(shape=(2, 3, 4), dtype=torch.int64, scalar=13),
        ]

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        if self.dtype == torch.bool:
            return _bool_input_fn()(self.shape, self.dtype)
        return _int_input_fn(0, 256)(self.shape, self.dtype)

    def create_model(self) -> nn.Module:
        return BitwiseOrScalarModel(self.scalar)


class BitwiseXorScalarModel(nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        return torch.bitwise_xor(a, self.scalar)


@register_test
class BitwiseXorScalarTest(OpTestCase):
    """Test case for aten.bitwise_xor op (Tensor_Scalar variant)."""

    name = "bitwise_xor_scalar"

    def __init__(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
        scalar,
    ):
        self.shape = shape
        self.dtype = dtype
        self.scalar = scalar
        shape_str = "x".join(str(s) for s in shape)
        dtype_str = str(dtype).replace("torch.", "")
        self.name = f"bitwise_xor_scalar_{shape_str}_{dtype_str}"

    @classmethod
    def get_test_configs(cls) -> List["BitwiseXorScalarTest"]:
        return [
            cls(shape=(16,), dtype=torch.bool, scalar=True),
            # Eager computes bool ^ 2 in int64, so True ^ 2 is 3.
            cls(shape=(4, 4), dtype=torch.bool, scalar=2),
            cls(shape=(4, 4), dtype=torch.int32, scalar=7),
            cls(shape=(2, 3, 4), dtype=torch.int64, scalar=13),
        ]

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        if self.dtype == torch.bool:
            return _bool_input_fn()(self.shape, self.dtype)
        return _int_input_fn(0, 256)(self.shape, self.dtype)

    def create_model(self) -> nn.Module:
        return BitwiseXorScalarModel(self.scalar)


@register_test
class PowerScalarTest(OpTestCase):
    """Test case for aten.pow op (Tensor_Scalar variant)."""

    name = "power_scalar"

    def __init__(
        self,
        shape: Tuple[int, ...] = (4, 4),
        exponent: float = 2.0,
        dtype: torch.dtype = torch.float32,
    ):
        self.shape = shape
        self.exponent = exponent
        self.dtype = dtype
        shape_str = "x".join(str(s) for s in shape)
        dtype_str = str(dtype).replace("torch.", "")
        self.name = f"power_scalar_{shape_str}_exp{exponent}_{dtype_str}"

    @classmethod
    def get_test_configs(cls) -> List["PowerScalarTest"]:
        return [
            cls(shape=(16,), exponent=2.0, dtype=torch.float32),
            cls(shape=(4, 4), exponent=0.5, dtype=torch.float32),
            cls(shape=(4, 4), exponent=3.0, dtype=torch.float32),
            cls(shape=(2, 3, 4), exponent=-1.0, dtype=torch.float32),
        ]

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.rand(self.shape, dtype=self.dtype) + 0.5,)

    def create_model(self) -> nn.Module:
        return PowerScalarModel(self.exponent)


class CompareScalarModel(nn.Module):
    def __init__(self, op_fn: Callable, scalar: float):
        super().__init__()
        self.op_fn = op_fn
        self.scalar = scalar

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        return self.op_fn(a, self.scalar)


def _make_compare_scalar_test(
    op_name: str,
    op_fn: Callable,
    int_scalar: float,
) -> type:
    """Generate a registered OpTestCase subclass for a comparison Scalar op."""

    class _Test(OpTestCase):
        name = op_name

        def __init__(
            self,
            shape: Tuple[int, ...],
            scalar: float,
            dtype: torch.dtype,
        ):
            self.shape = shape
            self.scalar = scalar
            self.dtype = dtype
            shape_str = "x".join(str(s) for s in shape)
            dtype_str = str(dtype).replace("torch.", "")
            self.name = f"{op_name}_{shape_str}_s{scalar}_{dtype_str}"

        @classmethod
        def get_test_configs(cls) -> List["_Test"]:
            return [
                cls(shape=(16,), scalar=0.0, dtype=torch.float32),
                cls(shape=(4, 4), scalar=0.5, dtype=torch.float32),
                cls(shape=(2, 3, 4), scalar=-1.0, dtype=torch.float32),
                # Eager compares an int tensor with a fractional scalar in float32.
                cls(shape=(16,), scalar=int_scalar, dtype=torch.int64),
            ]

        def create_inputs(self) -> Tuple[torch.Tensor, ...]:
            if not self.dtype.is_floating_point:
                # Holds 0, the only int where truncating the scalar changes the result.
                return (torch.arange(-8, 8, dtype=self.dtype).reshape(self.shape),)
            return (torch.randn(self.shape, dtype=self.dtype),)

        def create_model(self) -> nn.Module:
            return CompareScalarModel(op_fn, self.scalar)

    _Test.__name__ = f"{op_name.title().replace('_', '')}Test"
    _Test.__qualname__ = _Test.__name__
    return _Test


# Lifted as an int, int_scalar would be 0, which changes each result at 0:
# 0 < 0.5 is True, 0 < 0 is not. For <= and >, only a negative scalar does.
_COMPARE_SCALAR_TESTS = [
    {"op_name": "less_scalar", "op_fn": torch.lt, "int_scalar": 0.5},
    {"op_name": "less_equal_scalar", "op_fn": torch.le, "int_scalar": -0.5},
    {"op_name": "greater_scalar", "op_fn": torch.gt, "int_scalar": -0.5},
    {"op_name": "greater_equal_scalar", "op_fn": torch.ge, "int_scalar": 0.5},
    {"op_name": "equal_scalar", "op_fn": torch.eq, "int_scalar": 0.5},
    {"op_name": "not_equal_scalar", "op_fn": torch.ne, "int_scalar": -0.5},
]

for _entry in _COMPARE_SCALAR_TESTS:
    _cls = _make_compare_scalar_test(**_entry)
    register_test(_cls)
    globals()[_cls.__name__] = _cls


class ReductionOpModel(nn.Module):
    def __init__(self, op_fn: Callable, dim=None, keepdim: bool = False):
        super().__init__()
        self.op_fn = op_fn
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dim is None:
            return self.op_fn(x)
        return self.op_fn(x, dim=self.dim, keepdim=self.keepdim)


class CorrectionReductionOpModel(nn.Module):
    def __init__(
        self, op_fn: Callable, dim=None, keepdim: bool = False, correction: int = 1
    ):
        super().__init__()
        self.op_fn = op_fn
        self.dim = dim
        self.keepdim = keepdim
        self.correction = correction

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dim is None:
            return self.op_fn(x, correction=self.correction)
        return self.op_fn(
            x, dim=self.dim, keepdim=self.keepdim, correction=self.correction
        )


def _make_reduction_op_test(
    op_name: str,
    op_fn: Callable,
    configs: List[dict],
    input_fn: Callable = None,
    has_correction: bool = False,
) -> type:
    """Generate a registered OpTestCase subclass for a reduction op.

    Args:
        op_name: Name used for test registration.
        op_fn: The torch function (e.g. torch.sum).
        configs: List of dicts with keys: shape, dim, keepdim, dtype, and
                 optionally correction (for var/std).
        input_fn: Callable(shape, dtype) -> Tuple[Tensor, ...].
        has_correction: If True, use CorrectionReductionOpModel.
    """
    if input_fn is None:
        input_fn = _input_fn()

    class _Test(OpTestCase):
        name = op_name

        def __init__(self, shape, dim, keepdim, dtype, correction=1):
            self.shape = shape
            self.dim = dim
            self.keepdim = keepdim
            self.dtype = dtype
            self.correction = correction
            shape_str = "x".join(str(s) for s in shape)
            dtype_str = str(dtype).replace("torch.", "")
            dim_str = f"_dim{dim}" if dim is not None else "_all"
            kd_str = "_kd" if keepdim else ""
            corr_str = f"_corr{correction}" if has_correction else ""
            self.name = f"{op_name}_{shape_str}{dim_str}{kd_str}{corr_str}_{dtype_str}"

        @classmethod
        def get_test_configs(cls) -> List["_Test"]:
            return [cls(**c) for c in configs]

        def create_inputs(self) -> Tuple[torch.Tensor, ...]:
            return input_fn(self.shape, self.dtype)

        def create_model(self) -> nn.Module:
            if has_correction:
                return CorrectionReductionOpModel(
                    op_fn,
                    dim=self.dim,
                    keepdim=self.keepdim,
                    correction=self.correction,
                )
            return ReductionOpModel(op_fn, dim=self.dim, keepdim=self.keepdim)

    _Test.__name__ = f"{op_name.title().replace('_', '')}Test"
    _Test.__qualname__ = _Test.__name__
    return _Test


_REDUCTION_CONFIGS_6 = [
    {"shape": (16,), "dim": 0, "keepdim": False, "dtype": torch.float32},
    {"shape": (4, 4), "dim": -1, "keepdim": False, "dtype": torch.float32},
    {"shape": (4, 4), "dim": 0, "keepdim": False, "dtype": torch.float32},
    {"shape": (4, 4), "dim": -1, "keepdim": True, "dtype": torch.float32},
    {"shape": (2, 3, 4), "dim": 1, "keepdim": False, "dtype": torch.float32},
    {"shape": (4, 4), "dim": None, "keepdim": False, "dtype": torch.float32},
]

_REDUCTION_CONFIGS_5 = [
    {"shape": (16,), "dim": 0, "keepdim": False, "dtype": torch.float32},
    {"shape": (4, 4), "dim": -1, "keepdim": False, "dtype": torch.float32},
    {"shape": (4, 4), "dim": -1, "keepdim": True, "dtype": torch.float32},
    {
        "shape": (4, 4),
        "dim": -1,
        "keepdim": False,
        "dtype": torch.float32,
        "correction": 0,
    },
    {"shape": (2, 3, 4), "dim": 1, "keepdim": False, "dtype": torch.float32},
]

_MEAN_CONFIGS = _REDUCTION_CONFIGS_6 + [
    {"shape": (8, 4, 1, 32), "dim": -2, "keepdim": False, "dtype": torch.bfloat16},
    {"shape": (8, 4, 1, 32), "dim": 2, "keepdim": True, "dtype": torch.float16},
    {"shape": (8, 4, 4, 32), "dim": 2, "keepdim": False, "dtype": torch.bfloat16},
    {"shape": (8, 4, 3, 32), "dim": 2, "keepdim": True, "dtype": torch.float16},
    {"shape": (4, 8), "dim": None, "keepdim": False, "dtype": torch.bfloat16},
]

_PROD_CONFIGS = [
    {"shape": (8,), "dim": 0, "keepdim": False, "dtype": torch.float32},
    {"shape": (4, 4), "dim": -1, "keepdim": False, "dtype": torch.float32},
    {"shape": (4, 4), "dim": 0, "keepdim": False, "dtype": torch.float32},
    {"shape": (4, 4), "dim": -1, "keepdim": True, "dtype": torch.float32},
    {"shape": (2, 3, 4), "dim": 1, "keepdim": False, "dtype": torch.float32},
]

_LOGSUMEXP_CONFIGS = [
    {"shape": (16,), "dim": 0, "keepdim": False, "dtype": torch.float32},
    {"shape": (4, 4), "dim": -1, "keepdim": False, "dtype": torch.float32},
    {"shape": (4, 4), "dim": 0, "keepdim": False, "dtype": torch.float32},
    {"shape": (4, 4), "dim": -1, "keepdim": True, "dtype": torch.float32},
    {"shape": (2, 3, 4), "dim": 1, "keepdim": False, "dtype": torch.float32},
]

# fmt: off
_REDUCTION_OP_TESTS = [
    {"op_name": "sum",       "op_fn": torch.sum,       "configs": _REDUCTION_CONFIGS_6},
    {"op_name": "mean",      "op_fn": torch.mean,      "configs": _MEAN_CONFIGS},
    {"op_name": "amax",      "op_fn": torch.amax,      "configs": _REDUCTION_CONFIGS_6},
    {"op_name": "amin",      "op_fn": torch.amin,      "configs": _REDUCTION_CONFIGS_6},
    {"op_name": "argmax",    "op_fn": torch.argmax,    "configs": _REDUCTION_CONFIGS_6},
    {"op_name": "argmin",    "op_fn": torch.argmin,    "configs": _REDUCTION_CONFIGS_6},
    {"op_name": "prod",      "op_fn": torch.prod,      "configs": _PROD_CONFIGS, "input_fn": _input_fn(scale=0.5, offset=1.0)},
    {"op_name": "var",       "op_fn": torch.var,       "configs": _REDUCTION_CONFIGS_5, "has_correction": True},
    {"op_name": "std",       "op_fn": torch.std,       "configs": _REDUCTION_CONFIGS_5, "has_correction": True},
    {"op_name": "logsumexp", "op_fn": torch.logsumexp, "configs": _LOGSUMEXP_CONFIGS},
]
# fmt: on

for _entry in _REDUCTION_OP_TESTS:
    _cls = _make_reduction_op_test(**_entry)
    register_test(_cls)
    globals()[_cls.__name__] = _cls


class ArgDifferenceModel(nn.Module):
    def __init__(self, dim: Optional[int], keepdim: bool):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim
        self.flip_dims = (0, 1) if dim is None else (dim,)

    def forward(self, x: torch.Tensor):
        # Comparing x with its flip makes every difference negative somewhere,
        # which unsigned indices would wrap.
        flipped = x.flip(self.flip_dims)
        d, k = self.dim, self.keepdim
        return (
            torch.argmax(x, d, k) - torch.argmax(flipped, d, k),
            torch.argmin(flipped, d, k) - torch.argmin(x, d, k),
        )


@register_test
class ArgDifferenceTest(OpTestCase):
    name = "arg_difference"
    expected_node_counts = {"AsTypeNode": 4, "SubtractNode": 2}

    def __init__(self, dim: Optional[int] = 1, keepdim: bool = False):
        self.dim = dim
        self.keepdim = keepdim
        self.name = f"arg_difference_{'all' if dim is None else f'dim{dim}'}"
        if keepdim:
            self.name += "_keepdim"

    @classmethod
    def get_test_configs(cls) -> List["ArgDifferenceTest"]:
        return [cls(1), cls(None), cls(None, keepdim=True)]

    def create_model(self) -> nn.Module:
        return ArgDifferenceModel(self.dim, self.keepdim)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.arange(24.0, 0.0, -1.0).reshape(4, 6)
        x[1::2] = x[1::2].flip(1)
        return (x,)


# --- Global max (aten.max.default) - no dim argument ---


class MaxGlobalModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.max(x)


@register_test
class MaxGlobalTest(OpTestCase):
    name = "max_global"

    def __init__(self, shape=(3, 4), dtype=torch.float32):
        self.shape = shape
        self.dtype = dtype

    @classmethod
    def get_test_configs(cls):
        return [
            cls(shape=(16,)),
            cls(shape=(3, 4)),
            cls(shape=(2, 3, 4)),
            cls(shape=(3, 4), dtype=torch.bfloat16),
        ]

    def create_model(self):
        return MaxGlobalModel()

    def create_inputs(self):
        return (torch.randn(self.shape, dtype=self.dtype),)


class MinGlobalModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.min(x)


@register_test
class MinGlobalTest(OpTestCase):
    name = "min_global"

    def __init__(self, shape=(3, 4), dtype=torch.float32):
        self.shape = shape
        self.dtype = dtype

    @classmethod
    def get_test_configs(cls):
        return [
            cls(shape=(16,)),
            cls(shape=(3, 4)),
            cls(shape=(2, 3, 4)),
            cls(shape=(3, 4), dtype=torch.bfloat16),
        ]

    def create_model(self):
        return MinGlobalModel()

    def create_inputs(self):
        return (torch.randn(self.shape, dtype=self.dtype),)


class MaxMinDimModel(nn.Module):
    def __init__(self, op_fn, dim: int, keepdim: bool, outputs: str):
        super().__init__()
        self.op_fn = op_fn
        self.dim = dim
        self.keepdim = keepdim
        self.outputs = outputs

    def forward(self, x: torch.Tensor):
        values, indices = self.op_fn(x, self.dim, self.keepdim)
        if self.outputs == "values":
            return values
        if self.outputs == "indices":
            return indices
        if self.outputs == "index_math":
            # Some differences are negative, which unsigned indices would wrap.
            return indices - self.op_fn(-x, self.dim, self.keepdim)[1]
        if self.outputs == "nan":
            # NaN never compares equal, so check where the NaN values are instead.
            return values.isnan(), indices
        return values, indices


@register_test
class MaxMinDimTest(OpTestCase):
    name = "max_min_dim"

    def __init__(
        self,
        op="max",
        shape=(4, 6),
        dim=-1,
        keepdim=False,
        outputs="both",
        dtype=torch.float32,
        data="permutation",
    ):
        self.op = op
        self.shape = shape
        self.dim = dim
        self.keepdim = keepdim
        self.outputs = outputs
        self.dtype = dtype
        self.data = data
        shape_str = "x".join(str(s) for s in shape)
        dtype_str = str(dtype).replace("torch.", "")
        self.name = (
            f"{op}_dim{dim}_keep{int(keepdim)}_{shape_str}_{outputs}_{dtype_str}_{data}"
        )
        # Only the outputs the graph uses are computed.
        reduce, arg = (
            ("MaxNode", "ArgmaxNode") if op == "max" else ("MinNode", "ArgminNode")
        )
        # Each indices result is cast to int64. The runtime converts delegate
        # outputs to the expected dtype anyway, so only index math or this count
        # catches a missing cast.
        self.expected_node_counts = {
            "AsTypeNode": {"values": 0, "index_math": 2}.get(outputs, 1)
        }
        if outputs == "values":
            self.expected_node_counts.update({reduce: 1, arg: 0})
        elif outputs == "indices":
            self.expected_node_counts.update({reduce: 0, arg: 1})
        elif outputs == "index_math":
            # A CPU subtraction would still give one MLX segment.
            self.expected_node_counts["SubtractNode"] = 1
        elif outputs == "nan":
            # The delegated isnan alone would pass the one-segment check.
            self.expected_node_counts.update({reduce: 1, arg: 1})

    @classmethod
    def get_test_configs(cls) -> List["MaxMinDimTest"]:
        return [
            cls(op, shape, dim, keepdim, outputs, dtype, data)
            for op in ("max", "min")
            for shape, dim, keepdim, outputs, dtype, data in (
                ((4, 6), -1, False, "both", torch.float32, "permutation"),
                ((4, 6), 0, True, "both", torch.float32, "permutation"),
                ((2, 3, 5), 1, False, "values", torch.float32, "permutation"),
                ((2, 3, 5), 1, False, "indices", torch.float32, "permutation"),
                ((4, 6), 1, False, "index_math", torch.float32, "permutation"),
                ((6,), 0, False, "both", torch.float32, "permutation"),
                ((4, 6), -1, False, "both", torch.bfloat16, "permutation"),
                ((3, 5), 1, False, "both", torch.float32, "ties"),
                ((3, 5), 0, False, "both", torch.float32, "ties"),
                ((3, 5), 1, False, "both", torch.bfloat16, "ties"),
                ((3, 5), 1, False, "both", torch.int64, "ties"),
                ((3, 5), 0, False, "both", torch.bool, "ties"),
                ((3, 5), 1, False, "nan", torch.float32, "nan"),
                ((3, 5), 1, False, "nan", torch.bfloat16, "nan"),
            )
        ]

    def create_model(self) -> nn.Module:
        op_fn = torch.max if self.op == "max" else torch.min
        return MaxMinDimModel(op_fn, self.dim, self.keepdim, self.outputs)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        nan = float("nan")
        if self.data == "ties":
            # Repeated maxima and minima in rows and columns: PyTorch returns
            # the index of the first one.
            x = torch.tensor(
                [
                    [1.0, 3.0, 3.0, 0.0, 0.0],
                    [2.0, 3.0, 3.0, 2.0, 2.0],
                    [-1.0, 5.0, -1.0, 5.0, 4.0],
                ]
            )
        elif self.data == "nan":
            # PyTorch returns NaN as both the max and the min, at the first NaN.
            x = torch.tensor(
                [
                    [1.0, nan, 3.0, nan, 0.0],
                    [nan, 2.0, 2.0, 2.0, 2.0],
                    [-1.0, 5.0, 4.0, 3.0, nan],
                ]
            )
        else:
            # A permutation has no ties, so the index of the max and min is unique.
            # bf16 holds every integer up to 256 exactly.
            numel = 1
            for size in self.shape:
                numel *= size
            x = torch.randperm(numel).reshape(self.shape)
        return (x.to(self.dtype),)


class TriangularModel(nn.Module):
    def __init__(self, mode: str = "tril", diagonal: int = 0):
        super().__init__()
        self.op_fn = torch.tril if mode == "tril" else torch.triu
        self.diagonal = diagonal

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op_fn(x, diagonal=self.diagonal)


_TRIANGULAR_CONFIGS = [
    {"shape": (4, 4), "diagonal": 0, "dtype": torch.float32},
    {"shape": (8, 8), "diagonal": 0, "dtype": torch.float32},
    {"shape": (4, 6), "diagonal": 0, "dtype": torch.float32},
    {"shape": (6, 4), "diagonal": 0, "dtype": torch.float32},
    {"shape": (4, 4), "diagonal": 1, "dtype": torch.float32},
    {"shape": (4, 4), "diagonal": -1, "dtype": torch.float32},
    {"shape": (4, 4), "diagonal": 2, "dtype": torch.float32},
    {"shape": (4, 4), "diagonal": 0, "dtype": torch.bfloat16},
    {"shape": (2, 4, 4), "diagonal": 0, "dtype": torch.float32},
    {"shape": (2, 3, 4, 4), "diagonal": 0, "dtype": torch.float32},
]


def _make_triangular_test(mode: str) -> type:
    """Generate a registered OpTestCase subclass for tril or triu."""

    class _Test(OpTestCase):
        name = mode

        def __init__(
            self,
            shape: Tuple[int, ...] = (4, 4),
            diagonal: int = 0,
            dtype: torch.dtype = torch.float32,
        ):
            self.shape = shape
            self.diagonal = diagonal
            self.dtype = dtype
            shape_str = "x".join(str(s) for s in shape)
            dtype_str = str(dtype).replace("torch.", "")
            diag_str = f"d{diagonal}" if diagonal != 0 else ""
            self.name = f"{mode}_{shape_str}_{dtype_str}{diag_str}"

        @classmethod
        def get_test_configs(cls) -> List["_Test"]:
            return [cls(**c) for c in _TRIANGULAR_CONFIGS]

        def create_inputs(self) -> Tuple[torch.Tensor, ...]:
            return (torch.randn(self.shape, dtype=self.dtype),)

        def create_model(self) -> nn.Module:
            return TriangularModel(mode=mode, diagonal=self.diagonal)

    _Test.__name__ = f"{mode.title()}Test"
    _Test.__qualname__ = _Test.__name__
    return _Test


TrilTest = _make_triangular_test("tril")
TriuTest = _make_triangular_test("triu")
register_test(TrilTest)
register_test(TriuTest)


class ZerosLikeModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)


class OnesLikeModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(x)


class FullLikeModel(nn.Module):
    def __init__(self, fill_value: float, dtype: Optional[torch.dtype] = None):
        super().__init__()
        self.fill_value = fill_value
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = torch.full_like(x, self.fill_value, dtype=self.dtype)
        if self.dtype is not None and self.dtype != x.dtype:
            return x * t.to(x.dtype)
        return t


@register_test
class ZerosLikeTest(OpTestCase):
    """Test case for aten.zeros_like op."""

    name = "zeros_like"

    def __init__(
        self,
        shape: Tuple[int, ...] = (4, 4),
        dtype: torch.dtype = torch.float32,
    ):
        self.shape = shape
        self.dtype = dtype
        shape_str = "x".join(str(s) for s in shape)
        dtype_str = str(dtype).replace("torch.", "")
        self.name = f"zeros_like_{shape_str}_{dtype_str}"

    @classmethod
    def get_test_configs(cls) -> List["ZerosLikeTest"]:
        return [
            cls(shape=(16,), dtype=torch.float32),
            cls(shape=(4, 4), dtype=torch.float32),
            cls(shape=(2, 3, 4), dtype=torch.float32),
            cls(shape=(4, 4), dtype=torch.bfloat16),
        ]

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(self.shape, dtype=self.dtype),)

    def create_model(self) -> nn.Module:
        return ZerosLikeModel()


@register_test
class OnesLikeTest(OpTestCase):
    """Test case for aten.ones_like op."""

    name = "ones_like"

    def __init__(
        self,
        shape: Tuple[int, ...] = (4, 4),
        dtype: torch.dtype = torch.float32,
    ):
        self.shape = shape
        self.dtype = dtype
        shape_str = "x".join(str(s) for s in shape)
        dtype_str = str(dtype).replace("torch.", "")
        self.name = f"ones_like_{shape_str}_{dtype_str}"

    @classmethod
    def get_test_configs(cls) -> List["OnesLikeTest"]:
        return [
            cls(shape=(16,), dtype=torch.float32),
            cls(shape=(4, 4), dtype=torch.float32),
            cls(shape=(2, 3, 4), dtype=torch.float32),
            cls(shape=(4, 4), dtype=torch.bfloat16),
        ]

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(self.shape, dtype=self.dtype),)

    def create_model(self) -> nn.Module:
        return OnesLikeModel()


@register_test
class FullLikeTest(OpTestCase):
    """Test case for aten.full_like op."""

    name = "full_like"

    def __init__(
        self,
        shape: Tuple[int, ...] = (4, 4),
        fill_value: float = 3.14,
        dtype: torch.dtype = torch.float32,
        fill_dtype: Optional[torch.dtype] = None,
        rtol: Optional[float] = None,
        atol: Optional[float] = None,
    ):
        self.shape = shape
        self.fill_value = fill_value
        self.dtype = dtype
        self.fill_dtype = fill_dtype
        if rtol is not None:
            self.rtol = rtol
        if atol is not None:
            self.atol = atol
        shape_str = "x".join(str(s) for s in shape)
        dtype_str = str(dtype).replace("torch.", "")
        fill_dtype_str = (
            f"_as_{str(fill_dtype).replace('torch.', '')}" if fill_dtype else ""
        )
        self.name = f"full_like_{shape_str}_v{fill_value}_{dtype_str}{fill_dtype_str}"

    @classmethod
    def get_test_configs(cls) -> List["FullLikeTest"]:
        return [
            cls(shape=(16,), fill_value=3.14, dtype=torch.float32),
            cls(shape=(4, 4), fill_value=2.71, dtype=torch.float32),
            cls(shape=(2, 3, 4), fill_value=-1.0, dtype=torch.float32),
            cls(shape=(4, 4), fill_value=0.5, dtype=torch.bfloat16),
            # Explicit fill_dtype exercises scalar_type serialization (optional_int).
            # 1.005859375 rounds differently in bf16 vs f32, so the model multiplies
            # the bf16 mask back into the f32 input to make the precision loss observable.
            cls(
                shape=(4, 4),
                fill_value=1.005859375,
                fill_dtype=torch.bfloat16,
                rtol=0.0,
                atol=0.0,
            ),
        ]

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        if self.fill_dtype is not None:
            torch.manual_seed(42)
            return (torch.randn(self.shape, dtype=self.dtype) * 100,)
        return (torch.randn(self.shape, dtype=self.dtype),)

    def create_model(self) -> nn.Module:
        return FullLikeModel(fill_value=self.fill_value, dtype=self.fill_dtype)


class FullModel(nn.Module):
    def __init__(
        self, shape: Tuple[int, ...], fill_value: float, dtype: Optional[torch.dtype]
    ):
        super().__init__()
        self.shape = shape
        self.fill_value = fill_value
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full(self.shape, self.fill_value, dtype=self.dtype)


class ZerosModel(nn.Module):
    def __init__(self, shape: Tuple[int, ...], dtype: torch.dtype):
        super().__init__()
        self.shape = shape
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(self.shape, dtype=self.dtype)


class OnesModel(nn.Module):
    def __init__(self, shape: Tuple[int, ...], dtype: torch.dtype):
        super().__init__()
        self.shape = shape
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ones(self.shape, dtype=self.dtype)


@register_test
class FullTest(OpTestCase):
    """Test case for aten.full op."""

    name = "full"
    rtol = 1e-3
    atol = 1e-3

    def __init__(
        self,
        shape: Tuple[int, ...] = (2, 3, 4),
        fill_value: float = 1.5,
        dtype: Optional[torch.dtype] = torch.float32,
    ):
        self.shape = shape
        self.fill_value = fill_value
        self.dtype = dtype
        shape_str = "x".join(str(s) for s in shape)
        dtype_str = str(dtype).replace("torch.", "")
        self.name = f"full_{shape_str}_{fill_value}_{dtype_str}"
        if dtype is None or not dtype.is_floating_point:
            self.rtol = self.atol = 0.0

    @classmethod
    def get_test_configs(cls) -> List["FullTest"]:
        return [
            cls(shape=(2, 3, 4), fill_value=1.5, dtype=torch.float32),
            cls(shape=(10,), fill_value=0.0, dtype=torch.float32),
            cls(shape=(1, 128), fill_value=-2.5, dtype=torch.float32),
            cls(shape=(4, 8, 16), fill_value=3.14159, dtype=torch.float32),
            cls(shape=(2, 3, 4), fill_value=1.0, dtype=torch.bfloat16),
            cls(shape=(8, 16), fill_value=-1.0, dtype=torch.bfloat16),
            cls(shape=(2, 3, 4), fill_value=2.0, dtype=torch.float16),
            # Integer fill values (matching individual test file)
            cls(shape=(2, 3, 4), fill_value=0.0, dtype=torch.float32),
            cls(shape=(2, 3, 4), fill_value=1.0, dtype=torch.float32),
            cls(shape=(2, 3, 4), fill_value=-1.0, dtype=torch.float32),
            # float32 would hold it as 16777216.
            cls(shape=(2,), fill_value=16777217, dtype=torch.int64),
            cls(shape=(2,), fill_value=16777217, dtype=None),
            # A double would hold it as -2^53.
            cls(shape=(2,), fill_value=-(2**53 + 1), dtype=torch.int64),
            # Eager wraps -1 to 255.
            cls(shape=(4,), fill_value=-1, dtype=torch.uint8),
            # Through int64, 0.5 would give False.
            cls(shape=(2,), fill_value=0.5, dtype=torch.bool),
        ]

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(1, dtype=torch.float32)
        return (x,)

    def create_model(self) -> nn.Module:
        return FullModel(self.shape, self.fill_value, self.dtype)


@register_test
class ZerosTest(OpTestCase):
    """Test case for aten.zeros op."""

    name = "zeros"
    rtol = 1e-3
    atol = 1e-3

    def __init__(
        self,
        shape: Tuple[int, ...] = (2, 3, 4),
        dtype: torch.dtype = torch.float32,
    ):
        self.shape = shape
        self.dtype = dtype
        shape_str = "x".join(str(s) for s in shape)
        dtype_str = str(dtype).replace("torch.", "")
        self.name = f"zeros_{shape_str}_{dtype_str}"

    @classmethod
    def get_test_configs(cls) -> List["ZerosTest"]:
        return [
            cls(shape=(2, 3, 4), dtype=torch.float32),
            cls(shape=(10,), dtype=torch.float32),
            cls(shape=(1, 128), dtype=torch.float32),
            cls(shape=(4, 8, 16), dtype=torch.float32),
            cls(shape=(2, 3, 4), dtype=torch.bfloat16),
            cls(shape=(8, 16), dtype=torch.bfloat16),
            cls(shape=(2, 3, 4), dtype=torch.float16),
        ]

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(1, dtype=torch.float32)
        return (x,)

    def create_model(self) -> nn.Module:
        return ZerosModel(self.shape, self.dtype)


@register_test
class OnesTest(OpTestCase):
    """Test case for aten.ones op."""

    name = "ones"
    rtol = 1e-3
    atol = 1e-3

    def __init__(
        self,
        shape: Tuple[int, ...] = (2, 3, 4),
        dtype: torch.dtype = torch.float32,
    ):
        self.shape = shape
        self.dtype = dtype
        shape_str = "x".join(str(s) for s in shape)
        dtype_str = str(dtype).replace("torch.", "")
        self.name = f"ones_{shape_str}_{dtype_str}"

    @classmethod
    def get_test_configs(cls) -> List["OnesTest"]:
        return [
            cls(shape=(2, 3, 4), dtype=torch.float32),
            cls(shape=(10,), dtype=torch.float32),
            cls(shape=(1, 128), dtype=torch.float32),
            cls(shape=(4, 8, 16), dtype=torch.float32),
            cls(shape=(2, 3, 4), dtype=torch.bfloat16),
            cls(shape=(8, 16), dtype=torch.bfloat16),
            cls(shape=(2, 3, 4), dtype=torch.float16),
        ]

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(1, dtype=torch.float32)
        return (x,)

    def create_model(self) -> nn.Module:
        return OnesModel(self.shape, self.dtype)


class CastChainModel(nn.Module):
    def __init__(self, intermediate_dtype: torch.dtype, output_dtype: torch.dtype):
        super().__init__()
        self.intermediate_dtype = intermediate_dtype
        self.output_dtype = output_dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Keep a delegated op even if the cast chain is incorrectly removed.
        return x.to(self.intermediate_dtype).to(self.output_dtype) + 1


@register_test
class CastChainTest(OpTestCase):
    """Default passes must preserve rounding and truncation in cast chains."""

    name = "cast_chain"
    rtol = 0
    atol = 0

    def __init__(
        self,
        intermediate_dtype: torch.dtype = torch.int32,
        source_dtype: torch.dtype = torch.float32,
        dynamic: bool = False,
    ):
        self.intermediate_dtype = intermediate_dtype
        self.source_dtype = source_dtype
        self.dynamic = dynamic
        self.name = f"cast_chain_{source_dtype}_{intermediate_dtype}_{dynamic}"

    @classmethod
    def get_test_configs(cls) -> List["CastChainTest"]:
        return [
            cls(dtype, dynamic=dynamic)
            for dtype in (torch.int32, torch.float16, torch.bfloat16)
            for dynamic in (False, True)
        ] + [
            cls(torch.float32, source_dtype=dtype)
            for dtype in (torch.float16, torch.bfloat16)
        ]

    def create_model(self) -> nn.Module:
        return CastChainModel(self.intermediate_dtype, self.source_dtype)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.tensor([1.9, -2.9, 3.7, 0.1], dtype=self.source_dtype),)

    def create_test_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = self.create_inputs()[0]
        return (torch.cat((x, x)) if self.dynamic else x,)

    def get_dynamic_shapes(self) -> Optional[Dict]:
        return {"x": {0: Dim("length", min=2, max=16)}} if self.dynamic else None

    def get_edge_compile_config(self) -> Optional[exir.EdgeCompileConfig]:
        return exir.EdgeCompileConfig(_check_ir_validity=False, _skip_dim_order=True)

    def get_transform_passes(self) -> Optional[list]:
        from executorch.backends.mlx.passes import get_default_passes

        return get_default_passes()


class ToDtypeModel(nn.Module):
    def __init__(self, target_dtype: torch.dtype):
        super().__init__()
        self.target_dtype = target_dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.to(self.target_dtype)


@register_test
class ToDtypeTest(OpTestCase):
    """Test case for to.dtype op."""

    name = "to_dtype"
    rtol = 1e-3
    atol = 1e-3

    def __init__(
        self,
        shape: Tuple[int, ...] = (2, 3, 4),
        source_dtype: torch.dtype = torch.float32,
        target_dtype: torch.dtype = torch.bfloat16,
    ):
        self.shape = shape
        self.source_dtype = source_dtype
        self.target_dtype = target_dtype
        shape_str = "x".join(str(s) for s in shape)
        src_str = str(source_dtype).replace("torch.", "")
        tgt_str = str(target_dtype).replace("torch.", "")
        self.name = f"to_dtype_{shape_str}_{src_str}_to_{tgt_str}"

    @classmethod
    def get_test_configs(cls) -> List["ToDtypeTest"]:
        return [
            cls(
                shape=(2, 3, 4), source_dtype=torch.float32, target_dtype=torch.bfloat16
            ),
            cls(shape=(10,), source_dtype=torch.float32, target_dtype=torch.bfloat16),
            cls(
                shape=(1, 128), source_dtype=torch.float32, target_dtype=torch.bfloat16
            ),
            cls(
                shape=(2, 3, 4), source_dtype=torch.bfloat16, target_dtype=torch.float32
            ),
            cls(
                shape=(4, 8, 16),
                source_dtype=torch.bfloat16,
                target_dtype=torch.float32,
            ),
            cls(
                shape=(2, 3, 4), source_dtype=torch.float32, target_dtype=torch.float16
            ),
            cls(
                shape=(2, 3, 4), source_dtype=torch.float16, target_dtype=torch.float32
            ),
            cls(shape=(2, 3, 4), source_dtype=torch.float32, target_dtype=torch.int32),
            cls(shape=(2, 3, 4), source_dtype=torch.int32, target_dtype=torch.float32),
            cls(shape=(2, 3, 4), source_dtype=torch.float32, target_dtype=torch.int64),
            cls(shape=(2, 3, 4), source_dtype=torch.int64, target_dtype=torch.float32),
        ]

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        if self.source_dtype in (torch.int32, torch.int64):
            x = torch.randint(-100, 100, self.shape, dtype=self.source_dtype)
        else:
            x = torch.randn(self.shape, dtype=self.source_dtype)
        return (x,)

    def create_model(self) -> nn.Module:
        return ToDtypeModel(self.target_dtype)


class BatchNormModel(nn.Module):
    def __init__(self, num_features: int, dtype: torch.dtype, affine: bool = True):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features, affine=affine, dtype=dtype)
        self.bn.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(x)


class BatchNorm1dModel(nn.Module):
    def __init__(self, num_features: int, dtype: torch.dtype, affine: bool = True):
        super().__init__()
        self.bn = nn.BatchNorm1d(num_features, affine=affine, dtype=dtype)
        self.bn.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(x)


@register_test
class BatchNorm2dTest(OpTestCase):
    """Test case for aten._native_batch_norm_legit_no_training op with 2D input."""

    name = "batch_norm_2d"
    rtol = 1e-3
    atol = 1e-3

    def __init__(
        self,
        batch_size: int = 2,
        num_features: int = 16,
        height: int = 8,
        width: int = 8,
        dtype: torch.dtype = torch.float32,
        affine: bool = True,
    ):
        self.batch_size = batch_size
        self.num_features = num_features
        self.height = height
        self.width = width
        self.dtype = dtype
        self.affine = affine
        dtype_str = str(dtype).replace("torch.", "")
        prefix = "batch_norm_2d_no_affine" if not affine else "batch_norm_2d"
        self.name = f"{prefix}_{batch_size}x{num_features}x{height}x{width}_{dtype_str}"

    @classmethod
    def get_test_configs(cls) -> List["BatchNorm2dTest"]:
        return [
            cls(batch_size=1, num_features=16, height=8, width=8, dtype=torch.float32),
            cls(
                batch_size=2, num_features=32, height=16, width=16, dtype=torch.float32
            ),
            cls(batch_size=4, num_features=64, height=4, width=4, dtype=torch.float32),
            cls(batch_size=2, num_features=16, height=8, width=8, dtype=torch.bfloat16),
            cls(batch_size=1, num_features=32, height=4, width=4, dtype=torch.bfloat16),
            cls(batch_size=2, num_features=16, height=8, width=8, dtype=torch.float16),
            # No-affine variants (no weight/bias)
            cls(
                batch_size=1,
                num_features=16,
                height=8,
                width=8,
                dtype=torch.float32,
                affine=False,
            ),
            cls(
                batch_size=2,
                num_features=32,
                height=4,
                width=4,
                dtype=torch.bfloat16,
                affine=False,
            ),
        ]

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(
            self.batch_size,
            self.num_features,
            self.height,
            self.width,
            dtype=self.dtype,
        )
        return (x,)

    def create_model(self) -> nn.Module:
        return BatchNormModel(self.num_features, self.dtype, affine=self.affine)


@register_test
class BatchNorm1dTest(OpTestCase):
    """Test case for aten._native_batch_norm_legit_no_training op with 1D input."""

    name = "batch_norm_1d"
    rtol = 1e-3
    atol = 1e-3

    def __init__(
        self,
        batch_size: int = 2,
        num_features: int = 16,
        seq_len: int = 32,
        dtype: torch.dtype = torch.float32,
        affine: bool = True,
    ):
        self.batch_size = batch_size
        self.num_features = num_features
        self.seq_len = seq_len
        self.dtype = dtype
        self.affine = affine
        dtype_str = str(dtype).replace("torch.", "")
        prefix = "batch_norm_1d_no_affine" if not affine else "batch_norm_1d"
        self.name = f"{prefix}_{batch_size}x{num_features}x{seq_len}_{dtype_str}"

    @classmethod
    def get_test_configs(cls) -> List["BatchNorm1dTest"]:
        return [
            cls(batch_size=1, num_features=16, seq_len=32, dtype=torch.float32),
            cls(batch_size=2, num_features=32, seq_len=64, dtype=torch.float32),
            cls(batch_size=2, num_features=16, seq_len=32, dtype=torch.bfloat16),
            cls(batch_size=2, num_features=16, seq_len=32, dtype=torch.float16),
            # No-affine variants (no weight/bias)
            cls(
                batch_size=1,
                num_features=16,
                seq_len=32,
                dtype=torch.float32,
                affine=False,
            ),
            cls(
                batch_size=2,
                num_features=32,
                seq_len=64,
                dtype=torch.bfloat16,
                affine=False,
            ),
        ]

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(
            self.batch_size, self.num_features, self.seq_len, dtype=self.dtype
        )
        return (x,)

    def create_model(self) -> nn.Module:
        return BatchNorm1dModel(self.num_features, self.dtype, affine=self.affine)


class SDPAModel(nn.Module):
    """Basic scaled dot product attention."""

    def __init__(self, is_causal: bool = False):
        super().__init__()
        self.is_causal = is_causal

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        return torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=self.is_causal
        )


class SDPAWithMaskModel(nn.Module):
    """SDPA with explicit attention mask (additive float format)."""

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)


class SDPAWithBoolMaskModel(nn.Module):
    """SDPA with boolean attention mask.

    This tests the case where a boolean mask is passed to SDPA.
    PyTorch expects: True = attend, False = masked out.
    """

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)


class GQAModel(nn.Module):
    """Grouped Query Attention - fewer KV heads than Q heads."""

    def __init__(self, num_heads: int, num_kv_heads: int, is_causal: bool = False):
        super().__init__()
        self.num_groups = num_heads // num_kv_heads
        self.is_causal = is_causal

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        k = k.repeat_interleave(self.num_groups, dim=1)
        v = v.repeat_interleave(self.num_groups, dim=1)
        return torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=self.is_causal
        )


@register_test
class SDPATest(OpTestCase):
    """Test case for SDPA."""

    name = "sdpa"
    rtol = 1e-3
    atol = 1e-3
    expected_node_counts = {"SdpaNode": 1, "ExpandDimsNode": 0, "RepeatNode": 0}

    def __init__(
        self,
        batch_size: int = 2,
        num_heads: int = 8,
        seq_len: int = 32,
        head_dim: int = 64,
        num_kv_heads: Optional[int] = None,
        is_causal: bool = False,
        use_mask: bool = False,
        use_bool_mask: bool = False,
        kv_seq_len: Optional[int] = None,
    ):
        self.batch_size = batch_size
        self.num_heads = num_heads
        self.seq_len = seq_len
        self.head_dim = head_dim
        self.num_kv_heads = num_kv_heads
        self.is_causal = is_causal
        self.use_mask = use_mask
        self.use_bool_mask = use_bool_mask
        self.kv_seq_len = kv_seq_len if kv_seq_len is not None else seq_len

        parts = ["sdpa"]
        if num_kv_heads is not None:
            parts.append(f"gqa{num_kv_heads}")
        if is_causal:
            parts.append("causal")
        if self.kv_seq_len != seq_len:
            parts.append(f"q{seq_len}kv{self.kv_seq_len}")
        if use_mask:
            parts.append("mask")
        if use_bool_mask:
            parts.append("bool_mask")
        self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["SDPATest"]:
        return [
            cls(),
            cls(is_causal=True),
            cls(num_kv_heads=4),
            cls(use_mask=True),
            cls(use_bool_mask=True),  # Test boolean mask conversion
            # A decode step against a longer key cache. MLX anchors its causal mask at
            # the bottom right and torch at the top left, so they only agree when the
            # lengths match.
            cls(is_causal=True, seq_len=1, kv_seq_len=32),
            cls(is_causal=True, seq_len=6, kv_seq_len=32),
        ]

    def get_transform_passes(self) -> Optional[list]:
        from executorch.backends.mlx.passes import get_default_passes

        return get_default_passes()

    def create_model(self) -> nn.Module:
        if self.use_mask:
            return SDPAWithMaskModel()
        elif self.use_bool_mask:
            return SDPAWithBoolMaskModel()
        elif self.num_kv_heads is not None:
            return GQAModel(self.num_heads, self.num_kv_heads, self.is_causal)
        else:
            return SDPAModel(self.is_causal)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        q = torch.randn(self.batch_size, self.num_heads, self.seq_len, self.head_dim)
        kv_heads = self.num_kv_heads if self.num_kv_heads else self.num_heads
        k = torch.randn(self.batch_size, kv_heads, self.kv_seq_len, self.head_dim)
        v = torch.randn(self.batch_size, kv_heads, self.kv_seq_len, self.head_dim)

        if self.use_mask:
            # Additive float mask: 0 = attend, -inf = masked
            mask = torch.zeros(self.batch_size, 1, self.seq_len, self.kv_seq_len)
            mask[:, :, :, : self.kv_seq_len // 4] = float("-inf")
            return (q, k, v, mask)
        elif self.use_bool_mask:
            # Boolean mask: True = attend, False = masked
            # This tests that the backend correctly converts bool -> additive format
            mask = torch.ones(
                self.batch_size, 1, self.seq_len, self.kv_seq_len, dtype=torch.bool
            )
            mask[:, :, :, : self.kv_seq_len // 4] = False  # Mask out first quarter
            return (q, k, v, mask)
        return (q, k, v)


class MaskedRowsSDPAModel(nn.Module):
    def __init__(self, custom: bool):
        super().__init__()
        self.custom = custom

    def forward(self, q, k, v, mask):
        if self.custom:
            return torch.ops.mlx.custom_sdpa(
                q, k, v, start_pos=0, attn_mask=mask, is_causal=False
            )
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, mask)


@register_test
class SDPAMaskedRowsTest(OpTestCase):
    """Empty rows must be zero, without zeroing finite biases or partial rows."""

    name = "sdpa_masked_rows"
    rtol = 0
    atol = 0
    expected_node_counts = {"SdpaNode": 1}

    def __init__(
        self,
        mask_kind: str = "bool",
        dtype: torch.dtype = torch.float32,
        head_dim: int = 8,
        seq_len: int = 4,
        custom: bool = False,
        per_batch: bool = False,
    ):
        self.mask_kind = mask_kind
        self.dtype = dtype
        self.head_dim = head_dim
        self.seq_len = seq_len
        self.custom = custom
        self.per_batch = per_batch
        self.name = (
            f"sdpa_masked_rows_{mask_kind}_{dtype}_d{head_dim}_s{seq_len}"
            f"_custom{custom}_batch{per_batch}"
        )

    @classmethod
    def get_test_configs(cls) -> List["SDPAMaskedRowsTest"]:
        return (
            [
                cls(mask_kind, dtype, head_dim, seq_len)
                for mask_kind in ("bool", "additive")
                for dtype in (torch.float32, torch.float16, torch.bfloat16)
                for head_dim, seq_len in ((8, 4), (64, 4), (64, 16))
            ]
            + [
                cls("finite", dtype)
                for dtype in (torch.float32, torch.float16, torch.bfloat16)
            ]
            + [cls(mask_kind, custom=True) for mask_kind in ("bool", "additive")]
            + [cls(mask_kind, per_batch=True) for mask_kind in ("bool", "additive")]
        )

    def create_model(self) -> nn.Module:
        return MaskedRowsSDPAModel(self.custom)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        shape = (2, 2, self.seq_len, self.head_dim)
        q = torch.zeros(shape, dtype=self.dtype)
        k = torch.zeros_like(q)
        v = (
            torch.arange(1, self.seq_len + 1, dtype=self.dtype)
            .view(1, 1, -1, 1)
            .expand(shape)
            .contiguous()
        )
        allowed = torch.ones(self.seq_len, self.seq_len, dtype=torch.bool)
        allowed[0] = False
        allowed[2, 1:] = False
        if self.per_batch:
            allowed = allowed.expand(2, 1, -1, -1).clone()
            allowed[1, :, 0] = True
        if self.mask_kind == "bool":
            mask = allowed
        else:
            masked_value = (
                torch.finfo(self.dtype).min
                if self.mask_kind == "finite"
                else float("-inf")
            )
            mask = torch.zeros(allowed.shape, dtype=self.dtype)
            mask.masked_fill_(~allowed, masked_value)
        return q, k, v, mask

    def get_transform_passes(self) -> Optional[list]:
        from executorch.backends.mlx.passes import get_default_passes

        return get_default_passes()


@register_test
class SDPARank3Test(OpTestCase):
    """Attention on rank-3 tensors, which PyTorch accepts and the fused kernel does not.

    The node counts are the point of the test: they assert the fused kernel is still
    used, rather than the operator having been decomposed into primitives.
    """

    name = "sdpa_rank3"
    rtol = 1e-3
    atol = 1e-3
    expected_node_counts = {
        "SdpaNode": 1,
        "ExpandDimsNode": 3,
        "SqueezeNode": 1,
    }

    def create_model(self) -> nn.Module:
        return SDPAModel()

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return tuple(torch.randn(2, 16, 64) for _ in range(3))


class CustomSDPAModel(nn.Module):
    """
    Test model for mlx::custom_sdpa with KVCache.

    Simulates a single attention layer: updates the KV cache, then calls
    mlx::custom_sdpa which slices K/V to [0:start_pos+seq_len] and runs SDPA.
    """

    def __init__(
        self,
        max_context_length: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.cache = KVCache(
            max_batch_size=1,
            max_context_length=max_context_length,
            n_heads=n_kv_heads,
            head_dim=head_dim,
            enable_dynamic_shape=True,
        )

    def forward(
        self,
        input_pos: torch.Tensor,  # [S] position indices
        q: torch.Tensor,  # [B, n_heads, S, D]
        k_val: torch.Tensor,  # [B, n_kv_heads, S, D]
        v_val: torch.Tensor,  # [B, n_kv_heads, S, D]
    ) -> torch.Tensor:
        # Update KV cache and get full cache tensors
        k_cache, v_cache = self.cache.update(input_pos, k_val, v_val)

        start_pos = input_pos[0].item()

        output = torch.ops.mlx.custom_sdpa(
            q,
            k_cache,
            v_cache,
            start_pos=start_pos,
            is_causal=True,
            scale=self.head_dim**-0.5,
        )
        return output


@register_test
class CustomSDPATest(OpTestCase):
    """
    Test case for mlx::custom_sdpa with KV cache slicing.

    Verifies that custom_sdpa:
    1. Correctly slices K/V cache to [0:start_pos+seq_len]
    2. Produces numerically correct attention output
    3. Handles GQA (fewer KV heads than Q heads)
    4. Works with dynamic shapes (varying seq_len and start_pos)
    """

    name = "custom_sdpa"
    rtol = 1e-3
    atol = 1e-3
    expected_node_counts = {
        "SdpaNode": 1,
        "SliceUpdateNode": 2,
        "SliceNode": 2,
        "IdCopyNode": 2,
        "ExpandDimsNode": 0,
    }

    def __init__(
        self,
        n_heads: int = 8,
        n_kv_heads: int = 8,
        head_dim: int = 64,
        max_context_length: int = 128,
        seq_len: int = 8,
    ):
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.max_context_length = max_context_length
        self.seq_len = seq_len

        parts = ["custom_sdpa"]
        if n_kv_heads != n_heads:
            parts.append(f"gqa{n_kv_heads}")
        self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["CustomSDPATest"]:
        return [
            cls(),  # MHA
            cls(n_kv_heads=4),  # GQA (8 Q heads, 4 KV heads)
            cls(n_kv_heads=1),  # MQA (8 Q heads, 1 KV head)
        ]

    def create_model(self) -> nn.Module:
        return CustomSDPAModel(
            max_context_length=self.max_context_length,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
        )

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        input_pos = torch.tensor([0], dtype=torch.int64)
        q = torch.randn(1, self.n_heads, self.seq_len, self.head_dim)
        k = torch.randn(1, self.n_kv_heads, self.seq_len, self.head_dim)
        v = torch.randn(1, self.n_kv_heads, self.seq_len, self.head_dim)
        return (input_pos, q, k, v)

    def create_test_inputs(self) -> Tuple[torch.Tensor, ...]:
        test_seq_len = self.seq_len + 4
        input_pos = torch.tensor([16], dtype=torch.int64)
        q = torch.randn(1, self.n_heads, test_seq_len, self.head_dim)
        k = torch.randn(1, self.n_kv_heads, test_seq_len, self.head_dim)
        v = torch.randn(1, self.n_kv_heads, test_seq_len, self.head_dim)
        return (input_pos, q, k, v)

    def get_dynamic_shapes(self) -> Optional[Dict[str, any]]:
        seq_dim = Dim("seq_len", min=1, max=self.max_context_length)
        return {
            "input_pos": None,
            "q": {2: seq_dim},
            "k_val": {2: seq_dim},
            "v_val": {2: seq_dim},
        }


@register_test
class QuantizedLinearTest(OpTestCase):
    """Test case for TorchAO int4 quantized nn.Linear."""

    name = "quantized_linear"
    rtol = 0.1
    atol = 0.1

    def __init__(
        self,
        in_features: int = 128,
        out_features: int = 128,
        batch_size: int = 2,
        seq_len: int = 16,
        bias: bool = True,
        group_size: int = 32,
        dtype: torch.dtype = torch.bfloat16,
        qdtype: torch.dtype = torch.int4,
    ):
        self.in_features = in_features
        self.out_features = out_features
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.bias = bias
        self.group_size = group_size
        self.dtype = dtype
        self.qdtype = qdtype

        parts = ["quantized_linear", f"{qdtype}", f"g{group_size}"]
        if not bias:
            parts.append("no_bias")
        self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["QuantizedLinearTest"]:
        return [
            cls(),
            cls(bias=False),
            cls(group_size=64),
            cls(group_size=128),
            cls(qdtype=torch.int2),
            cls(qdtype=torch.int8),
            cls(qdtype=torch.int6),
            cls(qdtype=torch.int6, group_size=128),
        ]

    def create_model(self) -> nn.Module:
        model = LinearModel(self.in_features, self.out_features, bias=self.bias)
        model = model.to(self.dtype)

        from torchao.quantization.granularity import PerGroup
        from torchao.quantization.quant_api import IntxWeightOnlyConfig, quantize_

        quantize_(
            model,
            IntxWeightOnlyConfig(
                weight_dtype=self.qdtype, granularity=PerGroup(self.group_size)
            ),
        )

        return model

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(
            self.batch_size, self.seq_len, self.in_features, dtype=self.dtype
        )
        return (x,)


@torch.library.custom_op("mlx_test::vadd", mutates_args=())
def vadd(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Element-wise vector add via custom Metal kernel (reference impl)."""
    return a + b


@torch.library.register_fake("mlx_test::vadd")
def vadd_fake(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(a)


@torch.library.custom_op("mlx_test::vsub", mutates_args=())
def vsub(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Element-wise vector subtract via a custom Metal kernel named like vadd's
    (reference impl)."""
    return a - b


@torch.library.register_fake("mlx_test::vsub")
def vsub_fake(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(a)


@torch.library.custom_op("mlx_test::vaxpy", mutates_args=())
def vaxpy(a: torch.Tensor, b: torch.Tensor, swap: bool) -> torch.Tensor:
    """X * a + Y * b via a custom Metal kernel named like vadd's, with template
    arguments X = 1, Y = 2, or with swap Y = 1, X = 2 (reference impl)."""
    return 2 * a + b if swap else a + 2 * b


@torch.library.register_fake("mlx_test::vaxpy")
def vaxpy_fake(a: torch.Tensor, b: torch.Tensor, swap: bool) -> torch.Tensor:
    return torch.empty_like(a)


class MetalKernelVaddModel(nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.ops.mlx_test.vadd(a, b)


def _register_vadd_handler():
    """Register MLX op handlers that emit MetalKernelNodes for vadd, vsub and
    vaxpy."""
    from executorch.backends.mlx.builder.op_helpers import torch_dtype_to_scalar_type
    from executorch.backends.mlx.builder.op_registry import REGISTRY
    from executorch.backends.mlx.builder.program_builder import MLXProgramBuilder
    from executorch.backends.mlx.builder.slot_manager import Slot
    from executorch.backends.mlx.serialization.mlx_graph_schema import (
        IntOrVid,
        MetalKernelNode,
    )

    vadd_source = """
        uint idx = thread_position_in_grid.x;
        if (idx < a_shape[0]) {
            out[idx] = a[idx] + b[idx];
        }
    """

    def _emit_vadd(
        P: MLXProgramBuilder,
        n: "torch.fx.node.Node",
        source: str,
        template_args: Tuple[Tuple[str, int], ...] = (),
    ) -> Slot:
        args = P.args(n)
        a_slot, b_slot = args[0], args[1]
        out = P.make_or_get_slot(n)

        a_meta = n.args[0].meta.get("val")
        numel = a_meta.numel()
        dtype_int = torch_dtype_to_scalar_type(a_meta.dtype)

        P.emit(
            MetalKernelNode(
                name="vadd",
                source=source,
                inputs=[P.slot_to_tid(a_slot), P.slot_to_tid(b_slot)],
                outputs=[P.slot_to_tid(out)],
                grid=[
                    IntOrVid.from_literal(numel),
                    IntOrVid.from_literal(1),
                    IntOrVid.from_literal(1),
                ],
                threadgroup=[
                    IntOrVid.from_literal(256),
                    IntOrVid.from_literal(1),
                    IntOrVid.from_literal(1),
                ],
                input_names=["a", "b"],
                output_names=["out"],
                output_shapes_flat=[IntOrVid.from_literal(d) for d in a_meta.shape],
                output_shape_lengths=[len(a_meta.shape)],
                output_dtypes=[dtype_int],
                template_arg_names=[name for name, _ in template_args],
                template_arg_kinds=[0] * len(template_args),
                template_arg_values=[value for _, value in template_args],
            )
        )
        return out

    @REGISTRY.register(target=[torch.ops.mlx_test.vadd.default])
    def _vadd_handler(P: MLXProgramBuilder, n: "torch.fx.node.Node") -> Slot:
        return _emit_vadd(P, n, vadd_source)

    # Same kernel name as vadd, different source.
    @REGISTRY.register(target=[torch.ops.mlx_test.vsub.default])
    def _vsub_handler(P: MLXProgramBuilder, n: "torch.fx.node.Node") -> Slot:
        return _emit_vadd(P, n, vadd_source.replace("+", "-"))

    # Both swaps emit one source with template argument values 1 and 2; only
    # the order of the names differs.
    @REGISTRY.register(target=[torch.ops.mlx_test.vaxpy.default])
    def _vaxpy_handler(P: MLXProgramBuilder, n: "torch.fx.node.Node") -> Slot:
        source = vadd_source.replace("a[idx] + b[idx]", "X * a[idx] + Y * b[idx]")
        names = ("Y", "X") if n.args[2] else ("X", "Y")
        return _emit_vadd(P, n, source, tuple(zip(names, (1, 2))))


_register_vadd_handler()


@register_test
class MetalKernelTest(OpTestCase):
    name = "metal_kernel"
    rtol = 1e-5
    atol = 1e-5

    def __init__(self, size=1024):
        self.size = size
        self.name = f"metal_kernel_{size}"

    @classmethod
    def get_test_configs(cls) -> List["MetalKernelTest"]:
        return [
            cls(size=1024),
            cls(size=4096),
        ]

    def create_model(self) -> nn.Module:
        return MetalKernelVaddModel()

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(self.size), torch.randn(self.size))


class MetalKernelReuseModel(nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        x = torch.ops.mlx_test.vadd(a, b)
        return (
            torch.ops.mlx_test.vadd(x, b),
            torch.ops.mlx_test.vsub(a, b),
            torch.ops.mlx_test.vaxpy(a, b, False),
            torch.ops.mlx_test.vaxpy(a, b, True),
        )


@register_test
class MetalKernelReuseTest(OpTestCase):
    """Two nodes run vadd's kernel, vsub's kernel has vadd's name but not its
    source, and the two vaxpy kernels differ only in the order of their
    template argument names."""

    name = "metal_kernel_reuse"
    expected_node_counts = {"MetalKernelNode": 5}

    @classmethod
    def get_test_configs(cls) -> List["MetalKernelReuseTest"]:
        return [cls()]

    def create_model(self) -> nn.Module:
        return MetalKernelReuseModel()

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(1024), torch.randn(1024))


class SwitchLinearModel(nn.Module):
    """Model using SwitchLinear for expert selection + matmul."""

    def __init__(self, num_experts: int, in_features: int, out_features: int):
        super().__init__()
        from executorch.backends.mlx.llm.switch import SwitchLinear

        self.switch = SwitchLinear(in_features, out_features, num_experts)
        self.switch.pack()

    def forward(self, x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        return self.switch(x, indices)


@register_test
class SwitchLinearTest(OpTestCase):
    """Test case for SwitchLinear (unquantized)."""

    name = "switch_linear"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        num_experts: int = 4,
        in_features: int = 64,
        out_features: int = 128,
        batch_size: int = 2,
        dtype: torch.dtype = torch.float32,
    ):
        self.num_experts = num_experts
        self.in_features = in_features
        self.out_features = out_features
        self.batch_size = batch_size
        self.dtype = dtype

        parts = [
            "switch_linear",
            f"e{num_experts}",
            f"i{in_features}",
            f"o{out_features}",
        ]
        if dtype != torch.float32:
            parts.append(str(dtype).split(".")[-1])
        if batch_size != 2:
            parts.append(f"b{batch_size}")
        self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["SwitchLinearTest"]:
        return [
            cls(),
            cls(num_experts=8, in_features=128, out_features=256),
            cls(dtype=torch.bfloat16),
            cls(batch_size=1),
        ]

    def create_model(self) -> nn.Module:
        model = SwitchLinearModel(self.num_experts, self.in_features, self.out_features)
        return model.to(self.dtype)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.batch_size, self.in_features, dtype=self.dtype)
        indices = torch.randint(0, self.num_experts, (self.batch_size,))
        return (x, indices)


class QuantizedSwitchLinearModel(nn.Module):
    """Model using quantized SwitchLinear for expert selection + matmul."""

    def __init__(
        self,
        num_experts: int,
        in_features: int,
        out_features: int,
        group_size: int = 32,
    ):
        super().__init__()
        from executorch.backends.mlx.llm.quantization import quantize_model_
        from executorch.backends.mlx.llm.switch import SwitchLinear

        self.switch = SwitchLinear(in_features, out_features, num_experts)
        quantize_model_(
            nn.ModuleDict({"switch": self.switch}),
            qlinear_config="4w",
            qlinear_group_size=group_size,
        )
        self.switch.pack()

    def forward(self, x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        return self.switch(x, indices)


@register_test
class QuantizedSwitchLinearTest(OpTestCase):
    """Test case for SwitchLinear (quantized)."""

    name = "quantized_switch_linear"
    rtol = 0.1
    atol = 0.1

    def __init__(
        self,
        num_experts: int = 4,
        in_features: int = 64,
        out_features: int = 128,
        batch_size: int = 2,
        group_size: int = 32,
        dtype: torch.dtype = torch.float32,
    ):
        self.num_experts = num_experts
        self.in_features = in_features
        self.out_features = out_features
        self.batch_size = batch_size
        self.group_size = group_size
        self.dtype = dtype

        parts = [
            "quantized_switch_linear",
            f"e{num_experts}",
            f"i{in_features}",
            f"o{out_features}",
        ]
        if dtype != torch.float32:
            parts.append(str(dtype).split(".")[-1])
        if batch_size != 2:
            parts.append(f"b{batch_size}")
        self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["QuantizedSwitchLinearTest"]:
        return [
            cls(),
            cls(num_experts=8, in_features=128, out_features=256),
            cls(dtype=torch.bfloat16),
            cls(batch_size=1),
        ]

    def get_edge_compile_config(self):
        from executorch.exir import EdgeCompileConfig

        return EdgeCompileConfig(_check_ir_validity=False)

    def create_model(self) -> nn.Module:
        model = QuantizedSwitchLinearModel(
            self.num_experts,
            self.in_features,
            self.out_features,
            self.group_size,
        )
        return model.to(self.dtype)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.batch_size, self.in_features, dtype=self.dtype)
        indices = torch.randint(0, self.num_experts, (self.batch_size,))
        return (x, indices)


class GatherMmModel(nn.Module):
    """Model using mlx::gather_mm for expert selection + matmul."""

    def __init__(
        self,
        num_experts: int,
        in_features: int,
        out_features: int,
        sorted_indices: bool = False,
    ):
        super().__init__()
        self.register_buffer(
            "weight",
            torch.randn(num_experts, out_features, in_features),
        )
        # sorted_indices is Optional[Tensor] (0-d int32) rather than a bool.
        # Store as buffer so it is part of the exported graph and exercises
        # the IntOrVid runtime path in the handler.
        if sorted_indices:
            self.register_buffer(
                "sorted_flag",
                torch.ones((), dtype=torch.int32),
            )
        else:
            self.sorted_flag = None

    def forward(self, x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        import executorch.backends.mlx.custom_ops as _  # noqa

        # Unsqueeze x to [N, 1, K] for gather_mm (MLX expects [..., M, K])
        # Transpose weight from [E, out, in] to [E, in, out]
        # gather_mm returns [N, 1, out], squeeze dim -2
        return torch.ops.mlx.gather_mm(
            x.unsqueeze(-2),
            self.weight.transpose(-1, -2),
            rhs_indices=indices,
            sorted_indices=self.sorted_flag,
        ).squeeze(-2)


@register_test
class GatherMmTest(OpTestCase):
    """Test case for mlx::gather_mm.

    Includes a sorted=True config to exercise the Optional[Tensor] ->
    IntOrVid runtime path in _gather_mm_handler.
    """

    name = "gather_mm"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        num_experts: int = 4,
        in_features: int = 64,
        out_features: int = 128,
        batch_size: int = 2,
        dtype: torch.dtype = torch.float32,
        sorted_indices: bool = False,
    ):
        self.num_experts = num_experts
        self.in_features = in_features
        self.out_features = out_features
        self.batch_size = batch_size
        self.dtype = dtype
        self.sorted_indices = sorted_indices

        parts = ["gather_mm", f"e{num_experts}", f"i{in_features}", f"o{out_features}"]
        if dtype != torch.float32:
            parts.append(str(dtype).split(".")[-1])
        if sorted_indices:
            parts.append("sorted")
        self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["GatherMmTest"]:
        return [
            cls(),
            cls(num_experts=8, in_features=128, out_features=256),
            cls(dtype=torch.bfloat16),
            cls(batch_size=1),
            # Exercise sorted_indices=Tensor (IntOrVid runtime path)
            cls(sorted_indices=True),
            cls(sorted_indices=True, dtype=torch.bfloat16),
        ]

    def create_model(self) -> nn.Module:
        model = GatherMmModel(
            self.num_experts,
            self.in_features,
            self.out_features,
            sorted_indices=self.sorted_indices,
        )
        return model.to(self.dtype)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.batch_size, self.in_features, dtype=self.dtype)
        indices = torch.randint(0, self.num_experts, (self.batch_size,))
        # sorted_indices=True is a contract with the MLX kernel: indices must
        # actually be sorted. Eager ignores the flag; unsorted + sorted=True
        # yields large localized numeric errors (max_diff ~ tens).
        if self.sorted_indices:
            indices, _ = torch.sort(indices)
        return (x, indices)


class GatherQmmModel(nn.Module):
    """Model using mlx::gather_qmm for quantized expert selection + matmul.

    Uses pack_experts() from UnfusedMoEExperts to create properly quantized
    stacked expert weights.
    """

    def __init__(
        self,
        num_experts: int,
        in_features: int,
        out_features: int,
        group_size: int = 32,
        packed: bool = False,
        sorted_indices: bool = False,
    ):
        super().__init__()
        self.out_features = out_features
        self.group_size = group_size
        # Same pattern as GatherMmModel
        if sorted_indices:
            self.register_buffer("sorted_flag", torch.ones((), dtype=torch.int32))
        else:
            self.sorted_flag = None

        # Create per-expert nn.Linear, quantize, extract inner tensors
        from executorch.backends.mlx.llm.quantization import quantize_model_

        experts = nn.ModuleList(
            [
                nn.Linear(in_features, out_features, bias=False)
                for _ in range(num_experts)
            ]
        )
        # Quantize
        wrapper = nn.ModuleDict({"experts": experts})
        quantize_model_(wrapper, qlinear_config="4w", qlinear_group_size=group_size)

        # Extract and stack quantized inner tensors
        qdata = torch.stack([e.weight.qdata for e in experts])  # int8 [E, out, in]
        if packed:
            # Nibble-pack to uint8 [E, out, in//2] (value = signed q + 8), the
            # end-to-end packed layout produced by SwitchLinear.pack().
            qu = (qdata.to(torch.int16) + 8).to(torch.uint8)
            qu = qu.reshape(num_experts, out_features, in_features // 2, 2)
            qdata = (qu[..., 0] | (qu[..., 1] << 4)).contiguous()
        self.register_buffer("qdata", qdata)
        self.register_buffer(
            "scale",
            torch.stack([e.weight.scale for e in experts]),
        )
        self.register_buffer(
            "zero_point",
            torch.stack([e.weight.zero_point for e in experts]),
        )

    def forward(self, x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        import executorch.backends.mlx.custom_ops as _  # noqa

        # Unsqueeze x to [N, 1, K] for gather_qmm (MLX expects [..., M, K])
        # gather_qmm returns [N, 1, out], squeeze dim -2
        return torch.ops.mlx.gather_qmm(
            x.unsqueeze(-2),
            self.qdata,
            self.scale,
            biases=self.zero_point,
            rhs_indices=indices,
            group_size=self.group_size,
            sorted_indices=self.sorted_flag,
        ).squeeze(-2)


@register_test
class GatherQmmTest(OpTestCase):
    """Test case for mlx::gather_qmm.

    Includes a sorted=True config to exercise the Optional[Tensor] ->
    IntOrVid runtime path in _gather_qmm_handler.
    """

    name = "gather_qmm"
    rtol = 0.1
    atol = 0.1

    def __init__(
        self,
        num_experts: int = 4,
        in_features: int = 64,
        out_features: int = 128,
        batch_size: int = 2,
        group_size: int = 32,
        dtype: torch.dtype = torch.float32,
        packed: bool = False,
        sorted_indices: bool = False,
    ):
        self.num_experts = num_experts
        self.in_features = in_features
        self.out_features = out_features
        self.batch_size = batch_size
        self.group_size = group_size
        self.dtype = dtype
        self.packed = packed
        self.sorted_indices = sorted_indices

        parts = [
            "gather_qmm",
            f"e{num_experts}",
            f"i{in_features}",
            f"o{out_features}",
            f"g{group_size}",
        ]
        if packed:
            parts.append("packed")
        if dtype != torch.float32:
            parts.append(str(dtype).split(".")[-1])
        if sorted_indices:
            parts.append("sorted")
        self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["GatherQmmTest"]:
        return [
            cls(),
            cls(num_experts=8, in_features=128, out_features=256),
            cls(dtype=torch.bfloat16),
            cls(batch_size=1),
            # Packed int4 experts (uint8 nibble-packed) — exercises the
            # to_mlx_qparams prepacked (view -> uint32) lowering path.
            cls(packed=True),
            cls(packed=True, dtype=torch.bfloat16),
            # Exercise sorted_indices=Tensor (IntOrVid runtime path)
            cls(sorted_indices=True),
            cls(sorted_indices=True, dtype=torch.bfloat16),
        ]

    def get_edge_compile_config(self):
        from executorch.exir import EdgeCompileConfig

        return EdgeCompileConfig(_check_ir_validity=False)

    def create_model(self) -> nn.Module:
        model = GatherQmmModel(
            self.num_experts,
            self.in_features,
            self.out_features,
            self.group_size,
            packed=self.packed,
            sorted_indices=self.sorted_indices,
        )
        return model.to(self.dtype)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.batch_size, self.in_features, dtype=self.dtype)
        indices = torch.randint(0, self.num_experts, (self.batch_size,))
        if self.sorted_indices:
            indices, _ = torch.sort(indices)
        return (x, indices)


class ScatterAddModel(nn.Module):
    """Model that performs scatter_add along a dimension."""

    def __init__(self, dim: int = 0):
        super().__init__()
        self.dim = dim

    def forward(
        self, x: torch.Tensor, index: torch.Tensor, src: torch.Tensor
    ) -> torch.Tensor:
        return x.scatter_add(self.dim, index, src)


@register_test
class ScatterAddTest(OpTestCase):
    """Test case for aten.scatter_add op.

    scatter_add(self, dim, index, src) accumulates src values into self
    at positions given by index along the specified dimension.
    """

    name = "scatter_add"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        shape: Tuple[int, ...] = (4, 8),
        dim: int = 1,
        num_indices: int = 3,
    ):
        self.shape = shape
        self.dim = dim
        self.num_indices = num_indices
        shape_str = "x".join(str(s) for s in shape)
        self.name = f"scatter_add_{shape_str}_dim{dim}_idx{num_indices}"

    @classmethod
    def get_test_configs(cls) -> List["ScatterAddTest"]:
        return [
            # 2D, scatter along dim 1
            cls(shape=(4, 8), dim=1, num_indices=3),
            # 2D, scatter along dim 0
            cls(shape=(4, 8), dim=0, num_indices=3),
            # 3D, scatter along last dim
            cls(shape=(2, 4, 8), dim=2, num_indices=4),
            # 3D, scatter along dim 1
            cls(shape=(2, 4, 8), dim=1, num_indices=2),
        ]

    def create_model(self) -> nn.Module:
        return ScatterAddModel(dim=self.dim)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.shape)
        src_shape = list(self.shape)
        src_shape[self.dim] = self.num_indices
        src = torch.randn(src_shape)
        dim_size = self.shape[self.dim]
        index = torch.randint(0, dim_size, src_shape, dtype=torch.long)
        return (x, index, src)


def _dynamic_tag(dynamic: Dict[str, Dict[int, tuple]]) -> str:
    return "dyn_" + "_".join(
        f"{name}{axis}{spec[0]}"
        for name, axes in dynamic.items()
        for axis, spec in axes.items()
    )


def _dynamic_shapes(
    dynamic: Dict[str, Dict[int, tuple]], inputs: Tuple[str, ...]
) -> Dict[str, any]:
    """Build dynamic_shapes from {input: {axis: (name, run size[, min, max])}}.

    Inputs that share a dim name share one Dim, so they get the same symbol.
    """
    dims = {}
    for axes in dynamic.values():
        for name, _, *bounds in axes.values():
            dims.setdefault(
                name,
                (
                    Dim(name, min=bounds[0], max=bounds[1])
                    if bounds
                    else Dim(name, min=1, max=16)
                ),
            )
    return {
        inp: (
            {axis: dims[spec[0]] for axis, spec in dynamic[inp].items()}
            if inp in dynamic
            else None
        )
        for inp in inputs
    }


def _run_shape(
    shape: Tuple[int, ...], dynamic: Optional[Dict[int, tuple]]
) -> Tuple[int, ...]:
    shape = list(shape)
    for axis, spec in (dynamic or {}).items():
        shape[axis] = spec[1]
    return tuple(shape)


class ScatterModel(nn.Module):
    """Model that scatters src, a constant value or src.item() into x along a dim."""

    def __init__(self, dim: int = 0, value: Optional[float] = None, item=False):
        super().__init__()
        self.dim = dim
        self.value = value
        self.item = item

    def forward(self, x: torch.Tensor, index: torch.Tensor, src: torch.Tensor):
        if self.item:
            return x.scatter(self.dim, index, src.item())
        if self.value is not None:
            return x.scatter(self.dim, index, self.value)
        return x.scatter(self.dim, index, src)


@register_test
class ScatterTest(OpTestCase):
    """Test case for aten.scatter.src and aten.scatter.value.

    scatter(self, dim, index, src) writes src at index positions along dim.
    The index may be smaller than self on the other axes and smaller than
    src on every axis. ``dynamic`` maps an input to
    ``{axis: (dim name, run size[, min, max])}``: the model is exported at the
    static shapes and run at the run sizes. Indices are unique along dim so
    the result is well-defined, and the comparison is exact.
    """

    name = "scatter"
    rtol = 0
    atol = 0

    def __init__(
        self,
        shape: Tuple[int, ...] = (4, 8),
        dim: int = 1,
        num_indices: int = 3,
        index_shape: Optional[Tuple[int, ...]] = None,
        src_shape: Optional[Tuple[int, ...]] = None,
        value: Optional[float] = None,
        item: bool = False,
        dtype: torch.dtype = torch.float32,
        dynamic: Optional[Dict[str, Dict[int, tuple]]] = None,
        expected_node_counts: Optional[Dict[str, int]] = None,
        bad_index: Optional[List[List[int]]] = None,
    ):
        self.shape = shape
        self.dim = dim
        self.num_indices = num_indices
        self.bad_index = bad_index
        self.index_shape = index_shape
        self.src_shape = src_shape
        self.value = value
        self.item = item
        self.dtype = dtype
        self.dynamic = dynamic
        self.expected_node_counts = expected_node_counts
        parts = ["scatter", "x".join(str(s) for s in shape), f"dim{dim}"]
        parts.append(f"idx{num_indices}")
        if index_shape is not None:
            parts.append("ishape" + "x".join(str(s) for s in index_shape))
        if src_shape is not None:
            parts.append("src" + "x".join(str(s) for s in src_shape))
        if value is not None:
            parts.append("value")
        if item:
            parts.append("item")
        if dtype != torch.float32:
            parts.append(str(dtype).replace("torch.", ""))
        if dynamic:
            parts.append(_dynamic_tag(dynamic))
        if bad_index is not None:
            parts.append("clamp")
        self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["ScatterTest"]:
        narrowed = {"SliceNode": 1, "PutAlongAxisNode": 1, "SliceUpdateNode": 1}
        return [
            # 1D
            cls(shape=(8,), dim=0, num_indices=5),
            # 2D, each axis, negative dim, full permutation along dim
            cls(shape=(4, 8), dim=1, num_indices=3),
            cls(shape=(4, 8), dim=0, num_indices=2),
            cls(shape=(4, 8), dim=-1, num_indices=8),
            # 3D and 4D
            cls(shape=(2, 4, 8), dim=1, num_indices=2),
            cls(shape=(2, 3, 4, 8), dim=-1, num_indices=4),
            # index smaller than self on the non-scatter axes, including size 1
            # (broadcasting would write every row) and two axes at once
            cls(
                shape=(4, 8),
                dim=1,
                num_indices=3,
                index_shape=(2, 3),
                expected_node_counts=narrowed,
            ),
            cls(
                shape=(4, 8),
                dim=1,
                num_indices=3,
                index_shape=(1, 3),
                expected_node_counts=narrowed,
            ),
            cls(
                shape=(2, 4, 8),
                dim=0,
                num_indices=1,
                index_shape=(1, 3, 5),
                expected_node_counts={"SliceNode": 2, "SliceUpdateNode": 2},
            ),
            cls(shape=(2, 4, 8), dim=-1, num_indices=3, index_shape=(2, 2, 3)),
            # src larger than index
            cls(shape=(4, 8), dim=1, num_indices=3, src_shape=(4, 6)),
            cls(shape=(4, 8), dim=0, num_indices=2, src_shape=(3, 8)),
            # src larger and index smaller than self at once
            cls(
                shape=(4, 8),
                dim=-1,
                num_indices=3,
                index_shape=(2, 3),
                src_shape=(3, 5),
            ),
            # zero indices along dim: output is self
            cls(shape=(4, 8), dim=1, num_indices=0),
            # An empty index may have more rows than self or src.
            cls(
                shape=(2, 4),
                dim=1,
                num_indices=0,
                index_shape=(3, 0),
                expected_node_counts={"PutAlongAxisNode": 1},
            ),
            cls(
                shape=(3, 4),
                dim=1,
                num_indices=0,
                src_shape=(2, 0),
                expected_node_counts={"PutAlongAxisNode": 1},
            ),
            # An empty scatter axis has no valid index to clamp to.
            cls(
                shape=(4, 0),
                dim=1,
                num_indices=0,
                expected_node_counts={"PutAlongAxisNode": 1},
            ),
            # scalar value (aten.scatter.value)
            cls(shape=(4, 8), dim=1, num_indices=3, value=2.5),
            cls(shape=(2, 4, 8), dim=0, num_indices=1, value=-1.0),
            cls(shape=(4, 8), dim=1, num_indices=3, index_shape=(1, 3), value=2.5),
            # runtime scalar value from .item(), lowered to a FullNode
            cls(
                shape=(4, 8),
                dim=1,
                num_indices=3,
                item=True,
                expected_node_counts={"ItemIntNode": 1, "FullNode": 1},
            ),
            # half precision, bool, and a float value cast into an int32 self
            cls(shape=(4, 8), dim=1, num_indices=3, dtype=torch.float16),
            cls(shape=(4, 8), dim=0, num_indices=2, dtype=torch.bfloat16),
            cls(shape=(4, 8), dim=1, num_indices=3, dtype=torch.bool),
            cls(shape=(4, 8), dim=1, num_indices=3, value=2.5, dtype=torch.int32),
            # dynamic batch shared by all three inputs: nothing to narrow
            cls(
                shape=(4, 8),
                dim=1,
                num_indices=3,
                dynamic={
                    "x": {0: ("batch", 7)},
                    "index": {0: ("batch", 7)},
                    "src": {0: ("batch", 7)},
                },
                expected_node_counts={"SliceNode": 0, "SliceUpdateNode": 0},
            ),
            # dynamic self, static index: static slice stop
            cls(
                shape=(4, 8),
                dim=1,
                num_indices=3,
                index_shape=(2, 3),
                dynamic={"x": {0: ("batch", 7)}},
                expected_node_counts={**narrowed, "SymSizeNode": 0},
            ),
            # self dynamic along the scatter axis
            cls(
                shape=(4, 8),
                dim=1,
                num_indices=3,
                dynamic={"x": {1: ("seq", 13)}},
                expected_node_counts={"SliceNode": 0, "SliceUpdateNode": 0},
            ),
            # dynamic src larger than a static index
            cls(
                shape=(4, 8),
                dim=1,
                num_indices=3,
                src_shape=(4, 6),
                dynamic={"src": {1: ("width", 9, 3, 16)}},
                expected_node_counts={"SliceNode": 1, "SliceUpdateNode": 0},
            ),
            # different symbols on self, index and src: stops read from the index
            cls(
                shape=(4, 8),
                dim=1,
                num_indices=3,
                index_shape=(2, 3),
                src_shape=(3, 3),
                dynamic={
                    "x": {0: ("a", 7)},
                    "index": {0: ("b", 3)},
                    "src": {0: ("c", 5)},
                },
                expected_node_counts={
                    "SliceNode": 2,
                    "SliceUpdateNode": 1,
                    "SymSizeNode": 2,
                },
            ),
            # symbolic index against a static self
            cls(
                shape=(4, 8),
                dim=1,
                num_indices=3,
                index_shape=(2, 3),
                dynamic={
                    "index": {0: ("rows", 3, 1, 4)},
                    "src": {0: ("rows", 3, 1, 4)},
                },
                expected_node_counts={**narrowed, "SymSizeNode": 1},
            ),
            # Out-of-range and negative indices at run time. Eager raises on 9
            # and -9; the runtime clamps them to the nearest end, and -2 counts
            # from the end. The clamped targets stay unique per row.
            cls(
                shape=(2, 8),
                dim=1,
                num_indices=3,
                bad_index=[[9, 0, -2], [-9, 3, 1]],
                expected_node_counts={"PutAlongAxisNode": 1},
            ),
        ]

    def create_model(self) -> nn.Module:
        return ScatterModel(dim=self.dim, value=self.value, item=self.item)

    def get_dynamic_shapes(self) -> Optional[Dict[str, any]]:
        if not self.dynamic:
            return None
        return _dynamic_shapes(self.dynamic, ("x", "index", "src"))

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return self._make_inputs(self.shape, self._index_shape(), self._src_shape(), 5)

    def create_test_inputs(self) -> Tuple[torch.Tensor, ...]:
        if self.bad_index is not None:
            x, _, src = self.create_inputs()
            return (x, torch.tensor(self.bad_index), src)
        if not self.dynamic and not self.item:
            return self.create_inputs()
        dynamic = self.dynamic or {}
        return self._make_inputs(
            _run_shape(self.shape, dynamic.get("x")),
            _run_shape(self._index_shape(), dynamic.get("index")),
            _run_shape(self._src_shape(), dynamic.get("src")),
            -3,
        )

    def compute_expected_outputs(self, model, test_inputs):
        if self.bad_index is None:
            return model(*test_inputs)
        x, index, src = test_inputs
        size = x.shape[self.dim]
        return model(x, index.clamp(-size, size - 1) % size, src)

    def _index_shape(self) -> Tuple[int, ...]:
        index_shape = list(self.index_shape or self.shape)
        index_shape[self.dim % len(self.shape)] = self.num_indices
        return tuple(index_shape)

    def _src_shape(self) -> Tuple[int, ...]:
        return self.src_shape or self._index_shape()

    def _make_inputs(
        self,
        shape: Tuple[int, ...],
        index_shape: Tuple[int, ...],
        src_shape: Tuple[int, ...],
        item_value: int,
    ) -> Tuple[torch.Tensor, ...]:
        def rand(s):
            if self.dtype.is_floating_point:
                return torch.randn(s, dtype=self.dtype)
            if self.dtype == torch.bool:
                return torch.rand(s) > 0.5
            return torch.randint(-8, 8, s, dtype=self.dtype)

        x = rand(shape)
        dim = self.dim % len(shape)
        # A random permutation along dim, cut to num_indices, gives unique
        # targets per output position.
        perm_shape = list(index_shape)
        perm_shape[dim] = shape[dim]
        index = (
            torch.rand(perm_shape).argsort(dim).narrow(dim, 0, self.num_indices)
        ).contiguous()
        src = torch.tensor(item_value) if self.item else rand(src_shape)
        return (x, index, src)


class ScatterItemModel(nn.Module):
    def forward(self, x, index, narrow, wide, flag):
        value = wide.item()
        return (
            x.scatter(1, index, narrow[0].item()),
            x.scatter(1, index, value),
            x.scatter(1, index, value + 2**32),
            x.scatter(1, index, (value - 1) * 3 // -5 % (2**32 + 1)),
            x.scatter(1, index, flag.item()),
        )


@register_test
class ScatterItemTest(OpTestCase):
    """Read the actual integer dtype and preserve its width until the fill."""

    name = "scatter_item"
    rtol = 0
    atol = 0
    expected_node_counts = {
        "PutAlongAxisNode": 5,
        "ItemIntNode": 3,
        "FullNode": 5,
        "AddIntNode": 1,
    }

    def create_model(self) -> nn.Module:
        return ScatterItemModel()

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (
            torch.zeros(2, 4),
            torch.tensor([[0, 2], [3, 1]]),
            torch.ones(4, dtype=torch.uint8),
            torch.tensor(5, dtype=torch.int64),
            torch.tensor(False),
        )

    def create_test_inputs(self) -> Tuple[torch.Tensor, ...]:
        x, index, _, _, _ = self.create_inputs()
        return (
            x,
            index,
            torch.tensor([3, 2, 1, 0], dtype=torch.uint8),
            torch.tensor(2**31, dtype=torch.int64),
            torch.tensor(True),
        )


class ScatterValueReuseModel(nn.Module):
    """Scatters 2.5 into an int32 x, then scales a float y by alpha=2.5."""

    def forward(self, x: torch.Tensor, index: torch.Tensor, y: torch.Tensor):
        return x.scatter(1, index, 2.5), torch.add(y, y, alpha=2.5)


@register_test
class ScatterValueReuseTest(OpTestCase):
    """The same scalar lifted for an int32 scatter and for a float op.

    scatter lifts 2.5 as an int32 constant (2) and add lifts alpha as float32.
    The two must not share one constant, or the add computes y + y * 2. alpha
    is used because edge already turns the 2.5 in ``y * 2.5`` into a tensor.
    """

    name = "scatter_value_reuse"
    expected_node_counts = {"PutAlongAxisNode": 1, "MultiplyNode": 1, "AddNode": 1}

    def create_model(self) -> nn.Module:
        return ScatterValueReuseModel()

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randint(-8, 8, (4, 8), dtype=torch.int32)
        index = torch.rand(4, 8).argsort(1)[:, :3].contiguous()
        y = torch.randn(4, 8)
        return (x, index, y)


@register_test
class QuantizedEmbeddingTest(OpTestCase):
    """Test case for TorchAO int4 quantized nn.Embedding."""

    name = "quantized_embedding"
    rtol = 0.1
    atol = 0.1

    def __init__(
        self,
        num_embeddings: int = 1000,
        embedding_dim: int = 128,
        batch_size: int = 2,
        seq_len: int = 16,
        group_size: int = 32,
        dtype: torch.dtype = torch.bfloat16,
        qdtype: torch.dtype = torch.int4,
    ):
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.group_size = group_size
        self.dtype = dtype
        self.qdtype = qdtype

        parts = ["quantized_embedding", f"{qdtype}", f"g{group_size}"]
        self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["QuantizedEmbeddingTest"]:
        return [
            cls(),
            cls(group_size=64),
            cls(group_size=128),
            cls(qdtype=torch.int2),
            cls(qdtype=torch.int8),
        ]

    def create_model(self) -> nn.Module:
        model = EmbeddingModel(self.num_embeddings, self.embedding_dim)
        model = model.to(self.dtype)

        from torchao.quantization.granularity import PerGroup
        from torchao.quantization.quant_api import IntxWeightOnlyConfig, quantize_

        def embedding_filter(module: nn.Module, fqn: str) -> bool:
            return isinstance(module, nn.Embedding)

        quantize_(
            model,
            IntxWeightOnlyConfig(
                weight_dtype=torch.int4, granularity=PerGroup(self.group_size)
            ),
            embedding_filter,
        )

        return model

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randint(0, self.num_embeddings, (self.batch_size, self.seq_len))
        return (x,)


class DequantizeConv2dModel(nn.Module):
    """Conv2d layer whose weight will be quantized.

    The pattern matcher only fuses dequantize_affine with linear and embedding.
    A quantized Conv2d produces a standalone dequantize_affine node in the graph,
    exercising the DequantizeNode path.
    """

    def __init__(
        self,
        in_channels: int = 32,
        out_channels: int = 64,
        kernel_size: int = 3,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, padding=1, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


@register_test
class DequantizeTest(OpTestCase):
    """Test case for standalone TorchAO dequantize_affine (DequantizeNode).

    Uses a quantized Conv2d to produce a standalone dequantize_affine node,
    since the pattern matcher only fuses dequantize with linear/embedding.
    """

    name = "dequantize"
    rtol = 0.1
    atol = 0.1

    def __init__(
        self,
        in_channels: int = 32,
        out_channels: int = 64,
        kernel_size: int = 3,
        height: int = 8,
        width: int = 8,
        batch_size: int = 1,
        group_size: int = 32,
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.height = height
        self.width = width
        self.batch_size = batch_size
        self.group_size = group_size
        self.dtype = dtype

        parts = ["dequantize", f"g{group_size}"]
        self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["DequantizeTest"]:
        return [
            cls(),
        ]

    def create_model(self) -> nn.Module:
        model = DequantizeConv2dModel(
            self.in_channels, self.out_channels, self.kernel_size
        )
        model = model.to(self.dtype)

        from torchao.quantization.granularity import PerGroup
        from torchao.quantization.quant_api import IntxWeightOnlyConfig, quantize_

        def conv2d_filter(module: nn.Module, fqn: str) -> bool:
            return isinstance(module, nn.Conv2d)

        quantize_(
            model,
            IntxWeightOnlyConfig(
                weight_dtype=torch.int4, granularity=PerGroup(self.group_size)
            ),
            conv2d_filter,
        )

        return model

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(
            self.batch_size,
            self.in_channels,
            self.height,
            self.width,
            dtype=self.dtype,
        )
        return (x,)


class CumsumModel(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cumsum(x, dim=self.dim)


@register_test
class CumsumTest(OpTestCase):
    name = "cumsum"
    rtol = 1e-5
    atol = 1e-5

    def __init__(self, shape: Tuple[int, ...] = (3, 4), dim: int = 0):
        self.shape = shape
        self.dim = dim
        shape_str = "x".join(str(s) for s in shape)
        self.name = f"cumsum_dim{dim}_{shape_str}"

    @classmethod
    def get_test_configs(cls) -> List["CumsumTest"]:
        return [
            cls(shape=(8,), dim=0),
            cls(shape=(3, 4), dim=0),
            cls(shape=(3, 4), dim=1),
            cls(shape=(2, 3, 4), dim=-1),
        ]

    def create_model(self) -> nn.Module:
        return CumsumModel(self.dim)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(self.shape),)


class CummaxModel(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cummax(x, dim=self.dim).values


@register_test
class CummaxTest(OpTestCase):
    name = "cummax"
    rtol = 1e-5
    atol = 1e-5

    def __init__(self, shape: Tuple[int, ...] = (3, 4), dim: int = 0):
        self.shape = shape
        self.dim = dim
        shape_str = "x".join(str(s) for s in shape) or "scalar"
        self.name = f"cummax_dim{dim}_{shape_str}"

    @classmethod
    def get_test_configs(cls) -> List["CummaxTest"]:
        return [
            cls(shape=(8,), dim=0),
            cls(shape=(3, 4), dim=0),
            cls(shape=(3, 4), dim=1),
            cls(shape=(2, 3, 4), dim=-1),
            cls(shape=(), dim=0),
            cls(shape=(), dim=-1),
        ]

    def get_edge_compile_config(self) -> Optional[exir.EdgeCompileConfig]:
        # cummax is not in the core ATen opset. The partitioner preserves it
        # through ops_to_not_decompose, but exir still runs the core-ATen
        # verifier over the result, so the op has to be excused explicitly.
        return exir.EdgeCompileConfig(
            _core_aten_ops_exception_list=[torch.ops.aten.cummax.default]
        )

    def create_model(self) -> nn.Module:
        return CummaxModel(self.dim)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(self.shape),)


class StackModel(nn.Module):
    def __init__(self, dim: int = 0, n: int = 3):
        super().__init__()
        self.dim = dim
        self.n = n

    def forward(self, *tensors: torch.Tensor) -> torch.Tensor:
        return torch.stack(tensors[: self.n], dim=self.dim)


@register_test
class StackTest(OpTestCase):
    name = "stack"
    rtol = 1e-5
    atol = 1e-5

    def __init__(self, shape: Tuple[int, ...] = (3, 4), dim: int = 0, n: int = 3):
        self.shape = shape
        self.dim = dim
        self.n = n
        shape_str = "x".join(str(s) for s in shape)
        self.name = f"stack_dim{dim}_n{n}_{shape_str}"

    @classmethod
    def get_test_configs(cls) -> List["StackTest"]:
        return [
            cls(shape=(3, 4), dim=0, n=3),
            cls(shape=(3, 4), dim=1, n=2),
            cls(shape=(2, 3), dim=-1, n=4),
        ]

    def create_model(self) -> nn.Module:
        return StackModel(dim=self.dim, n=self.n)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return tuple(torch.randn(self.shape) for _ in range(self.n))


class SignModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sign(x)


@register_test
class SignTest(OpTestCase):
    name = "sign"
    rtol = 0.0
    atol = 0.0

    def __init__(self, shape: Tuple[int, ...] = (3, 4)):
        self.shape = shape
        shape_str = "x".join(str(s) for s in shape)
        self.name = f"sign_{shape_str}"

    @classmethod
    def get_test_configs(cls) -> List["SignTest"]:
        return [
            cls(shape=(8,)),
            cls(shape=(3, 4)),
            cls(shape=(2, 3, 4)),
        ]

    def create_model(self) -> nn.Module:
        return SignModel()

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(self.shape),)


class AnyModel(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.any(x, dim=self.dim)


@register_test
class AnyTest(OpTestCase):
    name = "any"
    rtol = 0.0
    atol = 0.0

    def __init__(self, shape: Tuple[int, ...] = (3, 4), dim: int = 0):
        self.shape = shape
        self.dim = dim
        shape_str = "x".join(str(s) for s in shape)
        self.name = f"any_dim{dim}_{shape_str}"

    @classmethod
    def get_test_configs(cls) -> List["AnyTest"]:
        return [
            cls(shape=(4, 6), dim=0),
            cls(shape=(4, 6), dim=1),
            cls(shape=(2, 3, 4), dim=-1),
        ]

    def create_model(self) -> nn.Module:
        return AnyModel(self.dim)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        # Mix of True/False values
        return (torch.randint(0, 2, self.shape).bool(),)


class AllModel(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.all(x, dim=self.dim)


@register_test
class AllTest(OpTestCase):
    name = "all"
    rtol = 0.0
    atol = 0.0

    def __init__(self, shape: Tuple[int, ...] = (3, 4), dim: int = 0):
        self.shape = shape
        self.dim = dim
        shape_str = "x".join(str(s) for s in shape)
        self.name = f"all_dim{dim}_{shape_str}"

    @classmethod
    def get_test_configs(cls) -> List["AllTest"]:
        return [
            cls(shape=(4, 6), dim=0),
            cls(shape=(4, 6), dim=1),
            cls(shape=(2, 3, 4), dim=-1),
        ]

    def create_model(self) -> nn.Module:
        return AllModel(self.dim)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        # Mostly True with some False
        x = torch.ones(self.shape, dtype=torch.bool)
        x[0] = False
        return (x,)


class RepeatInterleaveModel(nn.Module):
    def __init__(self, repeats: int, dim: Optional[int]):
        super().__init__()
        self.repeats = repeats
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.repeat_interleave(self.repeats, dim=self.dim)


@register_test
class RepeatInterleaveTest(OpTestCase):
    name = "repeat_interleave"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        shape: Tuple[int, ...] = (2, 3, 4),
        repeats: int = 2,
        dim: Optional[int] = 0,
    ):
        self.shape = shape
        self.repeats = repeats
        self.dim = dim
        shape_str = "x".join(str(s) for s in shape)
        self.name = f"repeat_interleave_r{repeats}_dim{dim}_{shape_str}"

    @classmethod
    def get_test_configs(cls) -> List["RepeatInterleaveTest"]:
        return [
            cls(shape=(2, 4), repeats=3, dim=0),
            cls(shape=(2, 4), repeats=2, dim=1),
            cls(shape=(1, 8, 4, 16), repeats=4, dim=1),  # GQA-like pattern
            # dim=None repeats the elements of the flattened input.
            cls(shape=(6,), repeats=2, dim=None),
            cls(shape=(2, 3), repeats=2, dim=None),
            cls(shape=(2, 3, 4), repeats=3, dim=None),
        ]

    def create_model(self) -> nn.Module:
        return RepeatInterleaveModel(self.repeats, self.dim)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(self.shape),)


class SortModel(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Only return sorted values
        return torch.sort(x, dim=self.dim)[0]


class SortIndicesModel(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Only return sort indices
        return torch.sort(x, dim=self.dim)[1]


class SortBothModel(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        values, indices = torch.sort(x, dim=self.dim)
        return values, indices


@register_test
class SortTest(OpTestCase):
    name = "sort"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        shape: Tuple[int, ...] = (3, 4),
        dim: int = -1,
        output: str = "values",
    ):
        self.shape = shape
        self.dim = dim
        self.output = output
        shape_str = "x".join(str(s) for s in shape)
        self.name = f"sort_{output}_dim{dim}_{shape_str}"

    @classmethod
    def get_test_configs(cls) -> List["SortTest"]:
        return [
            cls(shape=(8,), dim=0, output="values"),
            cls(shape=(3, 4), dim=-1, output="values"),
            cls(shape=(3, 4), dim=0, output="indices"),
            cls(shape=(2, 3, 4), dim=1, output="both"),
        ]

    def create_model(self) -> nn.Module:
        if self.output == "values":
            return SortModel(self.dim)
        elif self.output == "indices":
            return SortIndicesModel(self.dim)
        else:
            return SortBothModel(self.dim)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(self.shape),)

    def get_expected_node_counts(self) -> Optional[Dict[str, int]]:
        if self.output == "values":
            return {"SortNode": 1, "ArgsortNode": 0}
        elif self.output == "indices":
            return {"SortNode": 0, "ArgsortNode": 1}
        else:
            return {"SortNode": 1, "ArgsortNode": 1}


class ArgsortModel(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.argsort(x, dim=self.dim)


@register_test
class ArgsortTest(OpTestCase):
    name = "argsort"
    rtol = 0.0
    atol = 0.0

    def __init__(self, shape: Tuple[int, ...] = (3, 4), dim: int = -1):
        self.shape = shape
        self.dim = dim
        shape_str = "x".join(str(s) for s in shape)
        self.name = f"argsort_dim{dim}_{shape_str}"

    @classmethod
    def get_test_configs(cls) -> List["ArgsortTest"]:
        return [
            cls(shape=(8,), dim=0),
            cls(shape=(3, 4), dim=-1),
            cls(shape=(3, 4), dim=0),
        ]

    def create_model(self) -> nn.Module:
        return ArgsortModel(self.dim)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(self.shape),)


class TopKValuesModel(nn.Module):
    def __init__(self, k: int, dim: int, largest: bool = True):
        super().__init__()
        self.k = k
        self.dim = dim
        self.largest = largest

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.topk(x, self.k, dim=self.dim, largest=self.largest)[0]


class TopKIndicesModel(nn.Module):
    def __init__(self, k: int, dim: int, largest: bool = True):
        super().__init__()
        self.k = k
        self.dim = dim
        self.largest = largest

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.topk(x, self.k, dim=self.dim, largest=self.largest)[1]


class TopKBothModel(nn.Module):
    def __init__(self, k: int, dim: int, largest: bool = True):
        super().__init__()
        self.k = k
        self.dim = dim
        self.largest = largest

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        values, indices = torch.topk(x, self.k, dim=self.dim, largest=self.largest)
        return values, indices


class TopKDynamicKModel(nn.Module):
    """TopK with k derived from a dynamic tensor shape (exercises dynamic k path)."""

    def __init__(self, dim: int, largest: bool = True):
        super().__init__()
        self.dim = dim
        self.largest = largest

    def forward(self, x: torch.Tensor, k_source: torch.Tensor) -> torch.Tensor:
        k = k_source.shape[0]
        return torch.topk(x, k, dim=self.dim, largest=self.largest)[0]


@register_test
class TopKTest(OpTestCase):
    name = "topk"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        shape: Tuple[int, ...] = (3, 8),
        k: int = 3,
        dim: int = -1,
        output: str = "values",
        largest: bool = True,
    ):
        self.shape = shape
        self.k = k
        self.dim = dim
        self.output = output
        self.largest = largest
        shape_str = "x".join(str(s) for s in shape)
        self.name = f"topk_k{k}_dim{dim}_{output}_{shape_str}"
        if not largest:
            self.name += "_smallest"

    @classmethod
    def get_test_configs(cls) -> List["TopKTest"]:
        return [
            # Values only
            cls(shape=(16,), k=5, dim=0, output="values"),
            cls(shape=(4, 8), k=3, dim=-1, output="values"),
            cls(shape=(2, 4, 16), k=4, dim=-1, output="values"),
            # Indices only
            cls(shape=(4, 8), k=3, dim=-1, output="indices"),
            # Both values and indices
            cls(shape=(4, 8), k=3, dim=-1, output="both"),
            # Smallest values and indices
            cls(shape=(16,), k=5, dim=0, output="values", largest=False),
            cls(shape=(4, 8), k=3, dim=-1, output="indices", largest=False),
            cls(shape=(4, 8), k=3, dim=-1, output="both", largest=False),
            # Dynamic k
            cls(shape=(4, 8), k=3, dim=-1, output="dynamic_k"),
            cls(shape=(4, 8), k=3, dim=-1, output="dynamic_k", largest=False),
        ]

    def create_model(self) -> nn.Module:
        if self.output == "values":
            return TopKValuesModel(self.k, self.dim, self.largest)
        elif self.output == "indices":
            return TopKIndicesModel(self.k, self.dim, self.largest)
        elif self.output == "dynamic_k":
            return TopKDynamicKModel(self.dim, self.largest)
        else:
            return TopKBothModel(self.k, self.dim, self.largest)

    def get_dynamic_shapes(self) -> Optional[Dict[str, any]]:
        if self.output == "dynamic_k":
            k_dim = Dim("k", min=1, max=self.shape[self.dim])
            return {"x": None, "k_source": {0: k_dim}}
        return None

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        if self.output == "dynamic_k":
            return (torch.randn(self.shape), torch.randn(self.k))
        return (torch.randn(self.shape),)


class NVFP4QuantizedLinearModel(nn.Module):
    """Simple linear layer that will be quantized with NVFP4."""

    def __init__(
        self, in_features: int = 64, out_features: int = 128, bias: bool = True
    ):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


@register_test
class NVFP4QuantizedLinearTest(OpTestCase):
    """Test case for NVFP4 quantized nn.Linear."""

    name = "nvfp4_quantized_linear"
    rtol = 0.1
    atol = 0.1

    def __init__(
        self,
        in_features: int = 64,
        out_features: int = 128,
        batch_size: int = 2,
        seq_len: int = 16,
        bias: bool = True,
        use_per_tensor_scale: bool = True,
        dtype: torch.dtype = torch.float32,
    ):
        self.in_features = in_features
        self.out_features = out_features
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.bias = bias
        self.use_per_tensor_scale = use_per_tensor_scale
        self.dtype = dtype

        parts = ["nvfp4_quantized_linear"]
        if not bias:
            parts.append("no_bias")
        if not use_per_tensor_scale:
            parts.append("no_pts")
        if dtype != torch.float32:
            parts.append(str(dtype).split(".")[-1])
        self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["NVFP4QuantizedLinearTest"]:
        return [
            cls(),
            cls(bias=False),
            cls(use_per_tensor_scale=False),
            cls(bias=False, use_per_tensor_scale=False),
            cls(dtype=torch.bfloat16),
            cls(bias=False, dtype=torch.bfloat16),
            cls(use_per_tensor_scale=False, dtype=torch.bfloat16),
            cls(bias=False, use_per_tensor_scale=False, dtype=torch.bfloat16),
        ]

    def get_edge_compile_config(self):
        from executorch.exir import EdgeCompileConfig

        return EdgeCompileConfig(_check_ir_validity=False)

    def create_model(self) -> nn.Module:
        model = NVFP4QuantizedLinearModel(
            self.in_features, self.out_features, bias=self.bias
        )
        model = model.to(self.dtype)

        from executorch.extension.llm.export.nvfp4 import ExportableNVFP4Config
        from torchao.quantization import quantize_

        quantize_(
            model,
            ExportableNVFP4Config(use_per_tensor_scale=self.use_per_tensor_scale),
        )

        return model

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(
            self.batch_size, self.seq_len, self.in_features, dtype=self.dtype
        )
        return (x,)


class MXFP8QuantizedLinearModel(nn.Module):
    """Simple linear layer that will be quantized with MXFP8."""

    def __init__(
        self, in_features: int = 64, out_features: int = 128, bias: bool = True
    ):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


@register_test
class MXFP8QuantizedLinearTest(OpTestCase):
    """Test case for MXFP8 quantized nn.Linear (mode="mxfp8", group_size 32)."""

    name = "mxfp8_quantized_linear"
    rtol = 0.1
    atol = 0.1

    def __init__(
        self,
        in_features: int = 64,
        out_features: int = 128,
        batch_size: int = 2,
        seq_len: int = 16,
        bias: bool = True,
        dtype: torch.dtype = torch.float32,
    ):
        self.in_features = in_features
        self.out_features = out_features
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.bias = bias
        self.dtype = dtype

        parts = ["mxfp8_quantized_linear"]
        if not bias:
            parts.append("no_bias")
        if dtype != torch.float32:
            parts.append(str(dtype).split(".")[-1])
        self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["MXFP8QuantizedLinearTest"]:
        return [
            cls(),
            cls(bias=False),
            cls(dtype=torch.bfloat16),
            cls(bias=False, dtype=torch.bfloat16),
        ]

    def get_edge_compile_config(self):
        from executorch.exir import EdgeCompileConfig

        return EdgeCompileConfig(_check_ir_validity=False)

    def create_model(self) -> nn.Module:
        model = MXFP8QuantizedLinearModel(
            self.in_features, self.out_features, bias=self.bias
        )
        model = model.to(self.dtype)

        from executorch.extension.llm.export.mx import ExportableMXConfig
        from torchao.quantization import quantize_

        quantize_(model, ExportableMXConfig())

        return model

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(
            self.batch_size, self.seq_len, self.in_features, dtype=self.dtype
        )
        return (x,)


def _make_int4_quantized_weight(weight: torch.Tensor, group_size: int) -> torch.Tensor:
    """Groupwise affine 4-bit quantize a ``(N, K)`` weight into an
    ``ExportableInt4Tensor`` (torchao ``Int4Tensor`` packed layout)."""
    from executorch.extension.llm.export.int4 import ExportableInt4Tensor
    from torchao.quantization.quantize_.workflows.int4.int4_tensor import Int4Tensor

    N, K = weight.shape
    dtype = weight.dtype
    w = weight.float().reshape(N, K // group_size, group_size)
    wmin = w.amin(dim=-1)
    wmax = w.amax(dim=-1)
    scale = ((wmax - wmin) / 15.0).clamp(min=1e-8)
    # Fractional zero-point (HQQ-style), exercises the float zero_point repack path.
    zero = (-wmin / scale).clamp(0, 15)
    q = torch.round(w / scale.unsqueeze(-1) + zero.unsqueeze(-1)).clamp(0, 15)
    q = q.reshape(N, K).to(torch.uint8)
    # Two nibbles/byte: even index -> low nibble.
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).to(torch.uint8)
    it = Int4Tensor(
        qdata=packed,
        scale=scale.t().contiguous().to(dtype),
        zero_point=zero.t().contiguous().to(dtype),
        block_size=[1, group_size],
        shape=torch.Size([N, K]),
    )
    return ExportableInt4Tensor.from_int4_tensor(it)


class Int4QuantizedLinearModel(nn.Module):
    """Linear layer whose weight is an ``ExportableInt4Tensor``."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


@register_test
class Int4QuantizedLinearTest(OpTestCase):
    """ExportableInt4Tensor nn.Linear -> MLX 4-bit affine quantized matmul."""

    name = "int4_quantized_linear"
    rtol = 0.1
    atol = 0.1

    def __init__(
        self,
        in_features: int = 64,
        out_features: int = 128,
        batch_size: int = 2,
        seq_len: int = 16,
        bias: bool = True,
        group_size: int = 32,
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.in_features = in_features
        self.out_features = out_features
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.bias = bias
        self.group_size = group_size
        self.dtype = dtype

        parts = ["int4_quantized_linear", f"g{group_size}"]
        if not bias:
            parts.append("no_bias")
        if dtype != torch.bfloat16:
            parts.append(str(dtype).split(".")[-1])
        self.name = "_".join(parts)

    @classmethod
    def get_test_configs(cls) -> List["Int4QuantizedLinearTest"]:
        return [
            cls(),
            cls(bias=False),
            cls(group_size=64),
            cls(dtype=torch.float32),
        ]

    def get_edge_compile_config(self):
        from executorch.exir import EdgeCompileConfig

        return EdgeCompileConfig(_check_ir_validity=False)

    def create_model(self) -> nn.Module:
        model = Int4QuantizedLinearModel(
            self.in_features, self.out_features, bias=self.bias
        ).to(self.dtype)
        model.linear.weight = nn.Parameter(
            _make_int4_quantized_weight(model.linear.weight.data, self.group_size),
            requires_grad=False,
        )
        return model

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(
            self.batch_size, self.seq_len, self.in_features, dtype=self.dtype
        )
        return (x,)


@register_test
class TorchAO8da4wLinearTest(OpTestCase):
    """Compare the delegated packed linear with the eager TorchAO tensor subclass."""

    name = "torchao_8da4w_linear"
    rtol = atol = 0
    expected_node_counts = {"MetalKernelNode": 3, "QuantizedMatmulNode": 1}

    def __init__(self, rows: int = 2, *, dtype=torch.bfloat16):
        self.rows = rows
        self.dtype = dtype
        self.name = f"torchao_8da4w_linear_m{rows}"
        if dtype == torch.float32:
            self.name += "_fp32"

    @classmethod
    def get_test_configs(cls) -> List["TorchAO8da4wLinearTest"]:
        return [*(cls(rows) for rows in (1, 4, 5, 16)), cls(2, dtype=torch.float32)]

    def create_model(self) -> nn.Module:
        from executorch.examples.models.muse_glimmer.export.common import (
            transform_torchao_model_for_mlx,
        )
        from executorch.examples.models.muse_glimmer.model.torchao_8da4w_reference import (
            Int4WeightInt8ActTensor,
        )

        # Exact token scales and affine coefficients let all three kernels
        # compare directly to eager through the production model transform.
        codes = torch.zeros(64, 256, dtype=torch.uint8)
        codes[0, :2] = torch.tensor([0x21, 0x03])
        codes[1].fill_(0x11)
        codes[1, :2] = torch.tensor([0x22, 0x10])
        codes[2, 128:] = 0x43
        scale = torch.ones(64, 2, dtype=torch.float16)
        scale[0, 0] = 0.125
        scale[2] = torch.tensor([0.5, 0.25])
        offset = torch.zeros_like(scale)
        offset[1].fill_(-1)
        offset[2] = torch.tensor([0.5, -1.5])
        self.reference_weight = Int4WeightInt8ActTensor(codes, scale, offset, 256)
        model = nn.Sequential(nn.Linear(512, 64, bias=False))
        model[0].weight = nn.Parameter(self.reference_weight, requires_grad=False)
        transform_torchao_model_for_mlx(model)
        return model

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.zeros(self.rows, self.reference_weight.shape[1], dtype=self.dtype)
        x[::2, :4] = torch.tensor([1, -2, 1, 127], dtype=x.dtype)
        x[1::2, :4] = torch.tensor([0.5, 1.5, -1.5, 12.7], dtype=x.dtype)
        x[:, 256:258] = torch.tensor([1, -2], dtype=x.dtype)
        x[:, -1] = 127
        return (x,)

    def compute_expected_outputs(self, model, test_inputs):
        return nn.functional.linear(test_inputs[0], self.reference_weight)


@register_test
class Int4QuantizedEmbeddingTest(OpTestCase):
    """ExportableInt4Tensor nn.Embedding -> MLX 4-bit affine quantized gather."""

    name = "int4_quantized_embedding"
    rtol = 0.1
    atol = 0.1

    def __init__(
        self,
        num_embeddings: int = 1000,
        embedding_dim: int = 128,
        batch_size: int = 2,
        seq_len: int = 16,
        group_size: int = 32,
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.group_size = group_size
        self.dtype = dtype
        self.name = f"int4_quantized_embedding_g{group_size}"

    @classmethod
    def get_test_configs(cls) -> List["Int4QuantizedEmbeddingTest"]:
        return [
            cls(),
            cls(group_size=64),
            cls(group_size=128),
        ]

    def get_edge_compile_config(self):
        from executorch.exir import EdgeCompileConfig

        return EdgeCompileConfig(_check_ir_validity=False)

    def create_model(self) -> nn.Module:
        model = EmbeddingModel(self.num_embeddings, self.embedding_dim)
        model = model.to(self.dtype)
        model.embedding.weight = nn.Parameter(
            _make_int4_quantized_weight(model.embedding.weight.data, self.group_size),
            requires_grad=False,
        )
        return model

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randint(0, self.num_embeddings, (self.batch_size, self.seq_len))
        return (x,)


class _LogitsPassthrough(nn.Module):
    """Stand-in for a model returning logits [B, vocab]."""

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits


# Baked constants for sampling params a fixture does not expose as a runtime
# input: keep-all top_k and top_p=off.
_KEEP_ALL_TOP_K = torch.tensor(torch.iinfo(torch.int64).max, dtype=torch.int64)
_TOP_P_OFF = torch.tensor(1.0)


class SeededSampleModel(nn.Module):
    """SamplingHead with temperature AND seed as runtime forward inputs."""

    def __init__(self):
        super().__init__()
        self.head = SamplingHead(_LogitsPassthrough())

    def forward(self, logits, temperature, seed):
        return self.head(logits, temperature, _KEEP_ALL_TOP_K, _TOP_P_OFF, seed)


class UnseededSampleModel(nn.Module):
    """SamplingHead with temperature as a runtime input and no seed."""

    def __init__(self):
        super().__init__()
        self.head = SamplingHead(_LogitsPassthrough())

    def forward(self, logits, temperature):
        return self.head(logits, temperature, _KEEP_ALL_TOP_K, _TOP_P_OFF, None)


class TopPSampleModel(nn.Module):
    """SamplingHead with temperature, seed, and top_p as runtime inputs."""

    def __init__(self):
        super().__init__()
        self.head = SamplingHead(_LogitsPassthrough())

    def forward(self, logits, temperature, seed, top_p):
        return self.head(logits, temperature, _KEEP_ALL_TOP_K, top_p, seed)


class TopKSampleModel(nn.Module):
    """SamplingHead with temperature, seed, and top_k as runtime inputs."""

    def __init__(self):
        super().__init__()
        self.head = SamplingHead(_LogitsPassthrough())

    def forward(self, logits, temperature, seed, top_k):
        return self.head(logits, temperature, top_k, _TOP_P_OFF, seed)


@register_test
class SampleSeededTest(OpTestCase):
    """Seeded sample lowers to one MLX segment; seed threads in via ItemIntNode."""

    name = "sample_seeded"
    skip_comparison = True  # sampling RNG is not host/device bit-identical
    expected_node_counts = {
        "IfNode": 1,  # temperature==0 greedy branch
        "RandomBitsNode": 1,
        "ArgmaxNode": 2,  # sampling branch + greedy branch
        "ItemIntNode": 3,  # seed + top_k + temperature>0 condition
        "SoftmaxNode": 1,  # top-p nucleus chain
        "SortNode": 2,  # top-k threshold + top-p nucleus chain
        "CumsumNode": 1,
        "MinNode": 1,
        "TakeNode": 1,  # top-k threshold gather
        "ExpandDimsNode": 1,
        "WhereNode": 3,
    }

    def create_model(self) -> nn.Module:
        return SeededSampleModel()

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (
            torch.randn(1, 256),
            torch.tensor(0.8),
            torch.tensor(0, dtype=torch.int64),
        )


@register_test
class SampleUnseededTest(OpTestCase):
    """Unseeded sample lowers without a seed field (only the cond ItemIntNode)."""

    name = "sample_unseeded"
    skip_comparison = True  # sampling RNG is not host/device bit-identical
    expected_node_counts = {
        "IfNode": 1,
        "RandomBitsNode": 1,
        "ArgmaxNode": 2,
        "ItemIntNode": 2,  # top_k + temperature>0 condition only (no seed)
        "SoftmaxNode": 1,  # top-p nucleus chain (top_p defaults to 1.0)
    }

    def create_model(self) -> nn.Module:
        return UnseededSampleModel()

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(1, 256), torch.tensor(0.8))


@register_test
class SampleTopPTest(OpTestCase):
    """Top-p sample emits the nucleus chain (softmax/sort/cumsum/min/where)."""

    name = "sample_top_p"
    skip_comparison = True  # sampling RNG is not host/device bit-identical
    expected_node_counts = {
        "IfNode": 1,
        "RandomBitsNode": 1,
        "ArgmaxNode": 2,
        "ItemIntNode": 3,
        "SoftmaxNode": 1,
        "SortNode": 2,
        "CumsumNode": 1,
        "MinNode": 1,
        "TakeNode": 1,  # top-k threshold gather
        "ExpandDimsNode": 1,
        "WhereNode": 3,
    }

    def create_model(self) -> nn.Module:
        return TopPSampleModel()

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (
            torch.randn(1, 256),
            torch.tensor(0.8),
            torch.tensor(0, dtype=torch.int64),
            torch.tensor(0.9),
        )


@register_test
class SampleTopKTest(OpTestCase):
    """Top-k sample emits the threshold before the top-p nucleus chain."""

    name = "sample_top_k"
    skip_comparison = True  # sampling RNG is not host/device bit-identical
    expected_node_counts = {
        "IfNode": 1,
        "RandomBitsNode": 1,
        "ArgmaxNode": 2,
        "ItemIntNode": 3,  # seed + top_k + temperature>0 condition
        "SoftmaxNode": 1,
        "SortNode": 2,
        "CumsumNode": 1,
        "MinNode": 1,
        "TakeNode": 1,  # top-k threshold gather
        "ExpandDimsNode": 1,
        "LogicalOrNode": 0,
        "WhereNode": 3,
    }

    def create_model(self) -> nn.Module:
        return TopKSampleModel()

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (
            torch.randn(1, 256),
            torch.tensor(0.8),
            torch.tensor(0, dtype=torch.int64),
            torch.tensor(2, dtype=torch.int64),
        )


@register_test
class SampleGreedyTest(OpTestCase):
    """Greedy argmax(logits) is bit-exact host/device, so verify the token with the
    normal compare. Covers temperature=0, tiny temperature, bf16 logits, and a
    batch (per-row argmax -> [B] on device)."""

    name = "sample_greedy"

    def __init__(
        self,
        temperature: float = 0.0,
        dtype: torch.dtype = torch.float32,
        batch: int = 1,
        tag: str = "",
    ):
        self.temperature = temperature
        self.dtype = dtype
        self.batch = batch
        self.name = f"sample_greedy_{tag}" if tag else "sample_greedy"

    @classmethod
    def get_test_configs(cls) -> List["SampleGreedyTest"]:
        return [
            cls(temperature=0.0),
            cls(temperature=1e-4, tag="eps"),
            cls(temperature=-1.0, tag="neg"),  # negative -> greedy on both paths
            cls(temperature=1e-4, dtype=torch.bfloat16, tag="bf16"),
            cls(temperature=0.0, batch=4, tag="batch"),  # per-row argmax over a batch
        ]

    def create_model(self) -> nn.Module:
        return SeededSampleModel()

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        logits = torch.randn(self.batch, 1024, dtype=self.dtype)
        if self.dtype == torch.bfloat16:
            logits[0, 512] = 50.0  # dominant -> unambiguous bf16 argmax
        return (
            logits,
            torch.tensor(self.temperature),
            torch.tensor(0, dtype=torch.int64),
        )


class IndexDifferenceModel(nn.Module):
    def forward(self, x: torch.Tensor, temperature: torch.Tensor):
        # Comparing x with its flip makes every difference negative somewhere,
        # which unsigned indices would wrap.
        flipped = x.flip(1)

        def sample(logits: torch.Tensor) -> torch.Tensor:
            return torch.ops.mlx.sample(
                logits, temperature, _KEEP_ALL_TOP_K, _TOP_P_OFF, None
            )

        return (
            torch.sort(x, 1)[1] - torch.sort(flipped, 1)[1],
            torch.argsort(flipped, 1) - torch.argsort(x, 1),
            torch.topk(x, 3, 1)[1] - torch.topk(flipped, 3, 1)[1],
            sample(x) - sample(flipped),
        )


@register_test
class IndexDifferenceTest(OpTestCase):
    """Indices from sort, argsort, topk and greedy sample stay signed."""

    name = "index_difference"
    expected_node_counts = {"AsTypeNode": 12, "SubtractNode": 6}

    def create_model(self) -> nn.Module:
        return IndexDifferenceModel()

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.arange(24.0, 0.0, -1.0).reshape(4, 6)
        x[1::2] = x[1::2].flip(1)
        return (x, torch.tensor(0.0))


# ---------------------------------------------------------------------------
# MoE runtime expert-sort for decode: moe_gather_inputs / moe_scatter_outputs
# ---------------------------------------------------------------------------


class MoeGatherInputsModel(nn.Module):
    """Wraps moe_gather_inputs to make it exportable as a single-output model.
    Returns only x_input (the first of the four outputs) so OpTestCase can
    compare it against the eager reference using its standard allclose check.
    The remaining outputs (idx, sort_experts, inv_order) are validated in
    MoeScatterOutputsModel below via the round-trip prefill test.
    """

    def __init__(self, top_k: int = 2, sort_cutoff: int = 1):
        super().__init__()
        self.top_k = top_k
        self.sort_cutoff = sort_cutoff

    def forward(self, x: torch.Tensor, expert_indices: torch.Tensor) -> torch.Tensor:
        import executorch.backends.mlx.custom_ops as _  # noqa: F401

        x_input = torch.ops.mlx.moe_gather_inputs(
            x, expert_indices, self.top_k, self.sort_cutoff
        )[0]
        return x_input


@register_test
class MoeGatherInputsTest(OpTestCase):
    """Test case for mlx::moe_gather_inputs.

    Static configs cover the N=1 (decode, unsorted) and N>sort_cutoff
    (prefill, sorted) folded paths; the dynamic config keeps N symbolic so
    both branches and the runtime IfNode selection are exercised from a
    single exported artifact (the actual point of the runtime sort).
    """

    name = "moe_gather_inputs"
    rtol = 1e-5
    atol = 1e-5

    def __init__(
        self,
        batch_size: int = 4,
        hidden_size: int = 32,
        num_experts: int = 8,
        top_k: int = 2,
        sort_cutoff: int = 1,
        dynamic_batch: bool = False,
        tag: str = "",
    ):
        self.batch_size = batch_size
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.sort_cutoff = sort_cutoff
        self.dynamic_batch = dynamic_batch

        parts = ["moe_gather_inputs", f"N{batch_size}", f"E{num_experts}", f"k{top_k}"]
        if tag:
            parts.append(tag)
        self.name = "_".join(parts)
        self.expected_node_counts = self.get_expected_node_counts()

    @classmethod
    def get_test_configs(cls) -> List["MoeGatherInputsTest"]:
        return [
            cls(batch_size=4, tag="prefill"),  # N > sort_cutoff -> sorted path
            cls(batch_size=1, tag="decode"),  # N <= sort_cutoff -> unsorted path
            cls(batch_size=4, num_experts=16, top_k=4, tag="top4"),
            # Symbolic N: emits both branches behind an IfNode; exported at
            # N=4 (sorted at runtime), re-run at N=1 (unsorted at runtime).
            cls(batch_size=4, dynamic_batch=True, tag="dyn"),
        ]

    def get_expected_node_counts(self) -> Optional[Dict[str, int]]:
        if self.dynamic_batch:
            # Both branches are present behind an IfNode; per-branch node
            # counts depend on how the counter treats branch chains, so only
            # the runtime-selection structure is asserted elsewhere.
            return None
        if self.batch_size > self.sort_cutoff:
            # sorted path only (condition folds at export time)
            return {
                "ArgsortNode": 2,
                "TakeNode": 2,
                "FloorDivideNode": 1,
                "RepeatNode": 0,
                "ARangeNode": 0,
                "IfNode": 0,
            }
        # unsorted path only
        return {
            "ArgsortNode": 0,
            "TakeNode": 0,
            "RepeatNode": 1,
            "ARangeNode": 1,
            "IfNode": 0,
        }

    def create_model(self) -> nn.Module:
        return MoeGatherInputsModel(top_k=self.top_k, sort_cutoff=self.sort_cutoff)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.batch_size, self.hidden_size)
        expert_indices = torch.randint(
            0, self.num_experts, (self.batch_size, self.top_k)
        )
        return (x, expert_indices)

    def create_test_inputs(self) -> Tuple[torch.Tensor, ...]:
        if not self.dynamic_batch:
            return self.create_inputs()
        # Decode-shaped inputs: forces the runtime IfNode onto the unsorted
        # branch of the artifact exported at batch_size.
        x = torch.randn(1, self.hidden_size)
        expert_indices = torch.randint(0, self.num_experts, (1, self.top_k))
        return (x, expert_indices)

    def get_dynamic_shapes(self) -> Optional[Dict[str, any]]:
        if not self.dynamic_batch:
            return None
        batch_dim = Dim("moe_batch", min=1, max=16)
        return {
            "x": {0: batch_dim},
            "expert_indices": {0: batch_dim},
        }


class MoeScatterOutputsModel(nn.Module):
    """Round-trip: moe_gather_inputs -> identity down_proj -> moe_scatter_outputs.
    Returns the final [N, top_k, hidden] tensor so OpTestCase can verify
    the full gather/sort/scatter pipeline end-to-end.
    """

    def __init__(self, top_k: int = 2, sort_cutoff: int = 1, hidden_out: int = 16):
        super().__init__()
        self.top_k = top_k
        self.sort_cutoff = sort_cutoff
        self.hidden_out = hidden_out

    def forward(self, x: torch.Tensor, expert_indices: torch.Tensor) -> torch.Tensor:
        import executorch.backends.mlx.custom_ops as _  # noqa: F401

        x_input, idx, sort_experts, inv_order = torch.ops.mlx.moe_gather_inputs(
            x, expert_indices, self.top_k, self.sort_cutoff
        )
        # Simulate a down_proj output: [N*top_k, 1, hidden_out]. A plain
        # slice keeps the per-row values distinct, so a wrong or missing
        # inverse permutation in the lowering shows up as a mismatch.
        down = x_input[..., : self.hidden_out].contiguous()
        return torch.ops.mlx.moe_scatter_outputs(
            down, sort_experts, inv_order, self.top_k
        )


@register_test
class MoeScatterOutputsTest(OpTestCase):
    """Test case for mlx::moe_scatter_outputs.

    Validates the round-trip shape and that the unsorted (decode) path
    produces a result consistent with the sorted (prefill) path. The dynamic
    config runs both runtime branches from one artifact.
    """

    name = "moe_scatter_outputs"
    rtol = 1e-4
    atol = 1e-4

    def __init__(
        self,
        batch_size: int = 4,
        hidden_size: int = 32,
        hidden_out: int = 16,
        num_experts: int = 8,
        top_k: int = 2,
        sort_cutoff: int = 1,
        dynamic_batch: bool = False,
        tag: str = "",
    ):
        self.batch_size = batch_size
        self.hidden_size = hidden_size
        self.hidden_out = hidden_out
        self.num_experts = num_experts
        self.top_k = top_k
        self.sort_cutoff = sort_cutoff
        self.dynamic_batch = dynamic_batch

        parts = [
            "moe_scatter_outputs",
            f"N{batch_size}",
            f"E{num_experts}",
            f"k{top_k}",
        ]
        if tag:
            parts.append(tag)
        self.name = "_".join(parts)
        self.expected_node_counts = self.get_expected_node_counts()

    @classmethod
    def get_test_configs(cls) -> List["MoeScatterOutputsTest"]:
        return [
            cls(batch_size=4, tag="prefill"),
            cls(batch_size=1, tag="decode"),
            cls(batch_size=4, num_experts=16, top_k=4, hidden_out=32, tag="top4"),
            cls(batch_size=4, dynamic_batch=True, tag="dyn"),
        ]

    def get_expected_node_counts(self) -> Optional[Dict[str, int]]:
        if self.dynamic_batch:
            return None
        # With a static batch the sort condition folds at export time, and
        # the scatter reuses the same folded condition (via the builder's
        # sorted_indices_flag memo) — so no IfNode survives in either op.
        return {"IfNode": 0}

    def create_model(self) -> nn.Module:
        return MoeScatterOutputsModel(
            top_k=self.top_k,
            sort_cutoff=self.sort_cutoff,
            hidden_out=self.hidden_out,
        )

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        x = torch.randn(self.batch_size, self.hidden_size)
        expert_indices = torch.randint(
            0, self.num_experts, (self.batch_size, self.top_k)
        )
        return (x, expert_indices)

    def create_test_inputs(self) -> Tuple[torch.Tensor, ...]:
        if not self.dynamic_batch:
            return self.create_inputs()
        x = torch.randn(1, self.hidden_size)
        expert_indices = torch.randint(0, self.num_experts, (1, self.top_k))
        return (x, expert_indices)

    def get_dynamic_shapes(self) -> Optional[Dict[str, any]]:
        if not self.dynamic_batch:
            return None
        batch_dim = Dim("moe_batch", min=1, max=16)
        return {
            "x": {0: batch_dim},
            "expert_indices": {0: batch_dim},
        }


# Off-graph KV cache (kvcache::update_and_attend)
class UpdateAndAttendModel(nn.Module):
    """Multi-layer attention over the off-graph cache, one op call per layer."""

    def __init__(self, n_layers: int, head_dim: int, out_dtype: torch.dtype):
        super().__init__()
        self.n_layers = n_layers
        self.out_dtype = out_dtype
        self.scale = head_dim**-0.5

    def forward(self, q, k, v, position):
        # Layers are summed, not chained: a chained query would arrive in
        # out_dtype, and the two implementations disagree on compute precision
        # for a half-precision query -- the MLX handler attends in the query's
        # dtype, the eager reference always promotes to fp32. Keeping q as the
        # graph input holds both at fp32. Distinct K/V per layer keeps each
        # layer's cells apart.
        total = None
        for layer in range(self.n_layers):
            kv_scale = layer + 1
            out = torch.ops.kvcache.update_and_attend(
                q,
                k * kv_scale,
                v * kv_scale,
                position,
                layer,
                self.scale,
                self.out_dtype,
            )
            total = out if total is None else total + out
        return total


@register_test
class UpdateAndAttendTest(OpTestCase):
    """Eager reference cache vs MLX runtime, through the delegate."""

    name = "update_and_attend"
    rtol = 1e-3
    atol = 1e-3
    expected_node_counts = {"UpdateAndAttendNode": 2}

    n_layers = 2
    n_heads = 4
    n_kv_heads = 2
    head_dim = 8
    export_seq_len = 3
    capacity = 16

    def __init__(
        self,
        test_seq_len: int = 3,
        out_dtype: torch.dtype = torch.float32,
        kv_dtype: torch.dtype = torch.float32,
    ):
        self.test_seq_len = test_seq_len
        self.out_dtype = out_dtype
        self.kv_dtype = kv_dtype  # KV *storage* precision, not the op's output

        parts = [] if test_seq_len == self.export_seq_len else ["decode"]
        if out_dtype != torch.float32:
            parts.append(f"{str(out_dtype).split('.')[-1]}_out")
        if kv_dtype != torch.float32:
            parts.append(f"{str(kv_dtype).split('.')[-1]}_kv")
        self.name = "_".join(["update_and_attend", *parts])

        self.kv_cache = ",".join(
            str(x)
            for x in [
                self.capacity,
                self.n_layers,
                self.n_kv_heads,
                self.head_dim,
                torch_dtype_to_scalar_type(kv_dtype),
            ]
        )

    @classmethod
    def get_test_configs(cls) -> List["UpdateAndAttendTest"]:
        return [
            cls(),  # prefill: T=3, Causal
            cls(test_seq_len=1),  # decode-shaped: T=1, Mask::None
            cls(out_dtype=torch.float16),  # output contract != operand dtype
            cls(kv_dtype=torch.float16),  # KV stored as Half, computed in fp32
        ]

    def create_model(self) -> nn.Module:
        return UpdateAndAttendModel(self.n_layers, self.head_dim, self.out_dtype)

    def _inputs(self, seq_len: int) -> Tuple[torch.Tensor, ...]:
        return (
            torch.randn(1, self.n_heads, seq_len, self.head_dim),
            torch.randn(1, self.n_kv_heads, seq_len, self.head_dim),
            torch.randn(1, self.n_kv_heads, seq_len, self.head_dim),
            torch.arange(seq_len, dtype=torch.int32).reshape(seq_len, 1),
        )

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return self._inputs(self.export_seq_len)

    def create_test_inputs(self) -> Tuple[torch.Tensor, ...]:
        return self._inputs(self.test_seq_len)

    def get_dynamic_shapes(self) -> Optional[Dict[str, any]]:
        # Prefill and decode run the same graph, so no length may be baked in.
        seq = Dim("kv_seq", min=1, max=self.capacity)
        return {
            "q": {2: seq},
            "k": {2: seq},
            "v": {2: seq},
            "position": {0: seq},
        }

    def compute_expected_outputs(self, model, test_inputs):
        # The op dispatches to whichever cache is active, so the eager run needs
        # an oracle cache installed for its duration.
        from executorch.extension.llm.cache.reference_cache import (
            CacheConfig,
            SequenceReferenceCache,
        )
        from executorch.extension.llm.cache.update_and_attend import REGISTRY

        key = f"{self.name}-oracle"
        REGISTRY.install(
            key,
            SequenceReferenceCache(
                CacheConfig(
                    n_layers=self.n_layers,
                    n_kv_heads=self.n_kv_heads,
                    head_dim=self.head_dim,
                    capacity=self.capacity,
                    dtype=self.kv_dtype,  # must match the runtime pool's storage
                )
            ),
        )
        try:
            with REGISTRY.active(key):
                return model(*test_inputs)
        finally:
            REGISTRY.uninstall(key)


class FlipModel(nn.Module):
    def __init__(self, dims: List[int]):
        super().__init__()
        self.dims = dims

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.flip(x, self.dims)


@register_test
class FlipTest(OpTestCase):
    name = "flip"

    def __init__(self, shape: Tuple[int, ...], dims: List[int]):
        self.shape = shape
        self.dims = dims
        dims_str = "_".join(str(d) for d in dims)
        shape_str = "x".join(str(s) for s in shape)
        self.name = f"flip_{shape_str}_dims{dims_str}"

    @classmethod
    def get_test_configs(cls) -> List["FlipTest"]:
        return [
            cls(shape=(4, 5), dims=[0]),
            cls(shape=(4, 5), dims=[1]),
            cls(shape=(4, 5), dims=[0, 1]),
            cls(shape=(3, 4, 5), dims=[-1]),
            cls(shape=(3, 4, 5), dims=[0, 2]),
            cls(shape=(3, 4, 5), dims=[0, 1, 2]),
        ]

    def create_model(self) -> nn.Module:
        return FlipModel(self.dims)

    def create_inputs(self) -> Tuple[torch.Tensor, ...]:
        return (torch.randn(self.shape),)
