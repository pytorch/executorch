# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import cast, Dict, Protocol, Tuple

import pytest
import torch

from executorch.backends.arm._passes.decompose_linalg_vector_norm_pass import (
    DecomposeLinalgVectorNormPass,
)
from executorch.backends.arm.test import common
from executorch.backends.arm.test.tester.test_pipeline import (
    PassPipeline,
    TosaPipelineFP,
)
from executorch.backends.arm.tosa.specification import (
    TosaLoweringContext,
    TosaSpecification,
)

input_t = Tuple[torch.Tensor]


class ModuleWithInputs(Protocol):
    ord: float | None

    def get_inputs(self) -> input_t: ...


class VectorNormModel(torch.nn.Module):
    """
    A test module with torch.linalg.vector_norm.
    https://pytorch.org/docs/stable/generated/torch.linalg.vector_norm.html

    We support only order 1 or 2.
    """

    def __init__(
        self,
        ord: float | None = None,
        dim=None,
        keepdim: bool = False,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.ord = ord
        self.dim = dim
        self.keepdim = keepdim
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.linalg.vector_norm(
            x,
            ord=2 if self.ord is None else self.ord,
            dim=self.dim,
            keepdim=self.keepdim,
            dtype=self.dtype,
        )

    def get_inputs(self) -> input_t:
        return (torch.rand(4, 4),)


modules = {
    # Default uses p=2 (l2 vector norm)
    "default_p2": VectorNormModel(dim=1),
    # p = 1: L1 norm over all elements
    "p1": VectorNormModel(ord=1, dim=1),
}


@common.parametrize("module", modules)
def test_decompose_linalg_vector_norm_tosa_INT(module: ModuleWithInputs) -> None:
    """This test creates a PassPipeline that applies the
    DecomposeLinalgVectorNormPass.

    The expected primitive ops vary depending on the norm order:
      - p == 1: should decompose to ABS and SUM.
      - p == 2 (default): should decompose to MUL, SUM, and SQRT.
      - Other p: should decompose to ABS, two instances of POW, and SUM.

    """
    ord_val = module.ord if module.ord is not None else 2.0

    ops_after_pass: Dict[str, int]
    if ord_val == 1:
        ops_after_pass = {
            "executorch_exir_dialects_edge__ops_aten_abs_default": 1,
            "executorch_exir_dialects_edge__ops_aten_sum_dim_IntList": 1,
        }
    elif ord_val == 2:
        ops_after_pass = {
            "executorch_exir_dialects_edge__ops_aten_pow_Tensor_Scalar": 2,
            "executorch_exir_dialects_edge__ops_aten_sum_dim_IntList": 1,
        }
    else:
        ops_after_pass = {
            "executorch_exir_dialects_edge__ops_aten_abs_default": 1,
            "executorch_exir_dialects_edge__ops_aten_pow_Tensor_Scalar": 2,
            "executorch_exir_dialects_edge__ops_aten_sum_dim_IntList": 1,
        }

    nn_module = cast(torch.nn.Module, module)
    pipeline = PassPipeline[input_t](
        nn_module,
        module.get_inputs(),
        # The op is decomposed in legalization aten -> edge, so we are not able to check ops before
        ops_before_pass=None,
        ops_not_before_pass=None,
        ops_after_pass=ops_after_pass,
        ops_not_after_pass=[
            "executorch_exir_dialects_edge__ops_aten_linarg_vector_norm_default",
        ],
        pass_list=[DecomposeLinalgVectorNormPass],
    )
    pipeline.run()


@pytest.mark.parametrize(
    "order, values",
    [(2, [1, 2, 3]), (2, [100, 200, 300]), (1, [-40000, 40000])],
    ids=["l2", "l2_square_overflow", "l1_sum_overflow"],
)
def test_decompose_linalg_vector_norm_dtype_tosa_FP(
    order: int, values: list[int]
) -> None:
    model = VectorNormModel(ord=order, dtype=torch.float32)
    inputs = (torch.tensor(values, dtype=torch.float16),)
    pipeline = TosaPipelineFP[input_t](
        model, inputs, "torch.ops.aten.linalg_vector_norm.default"
    )
    # Run the Arm decomposition before Edge legalization decomposes the norm.
    pipeline.add_stage_after(
        "check.aten", pipeline.tester.run_transform_for_annotation_pipeline
    )
    pipeline.add_stage_after(
        "to_edge_transform_and_lower",
        pipeline.tester.check_dtype_count,
        {"CAST": {"FP32": 1}, "REDUCE_SUM": {"FP32": 1}},
    )
    pipeline.run()


@pytest.mark.parametrize("dtype", [None, torch.float16, torch.bfloat16])
def test_vector_norm_preserves_input_dtype(dtype: torch.dtype | None) -> None:
    model = VectorNormModel(dim=-1, keepdim=True, dtype=dtype)
    x = torch.tensor([[3, 4]], dtype=dtype or torch.float16)
    exported = torch.export.export(model, (x,))
    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+FP+bf16")):
        result = DecomposeLinalgVectorNormPass()(exported.graph_module)
    assert result is not None
    assert not result.graph_module.graph.find_nodes(
        op="call_function", target=torch.ops.aten.to.dtype
    )
    (actual,) = result.graph_module(x)
    torch.testing.assert_close(actual, model(x))


@pytest.mark.parametrize(
    "input_dtype, dtype",
    [(torch.float16, torch.float64), (torch.bfloat16, torch.bfloat16)],
)
def test_vector_norm_rejects_unsupported_dtype(
    input_dtype: torch.dtype, dtype: torch.dtype
) -> None:
    model = VectorNormModel(dtype=dtype)
    x = torch.tensor([1, 2, 3], dtype=input_dtype)
    exported = torch.export.export(model, (x,))
    with TosaLoweringContext(TosaSpecification.create_from_string("TOSA-1.0+FP")):
        with pytest.raises(ValueError, match=f"Unsupported dtype {dtype}"):
            DecomposeLinalgVectorNormPass()(exported.graph_module)
