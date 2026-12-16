# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""NVFP4 weights with BF16 activations (``act_dtype="bf16"``)."""

import pytest
import torch
import torch.nn.functional as F
from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor
from executorch.backends.cuda.quantize_op_dispatch import nvfp4_dispatch
from executorch.backends.cuda.tests.nvfp4_test_utils import shards
from executorch.backends.cuda.triton.kernels import (
    nvfp4_dequant,
    nvfp4_quantized_gemm,
    nvfp4_small_m_gemm,
)
from torch._subclasses.fake_tensor import FakeTensorMode

LINEAR_OPS = {
    nvfp4_quantized_gemm: (
        "nvfp4_bf16_decode",
        "nvfp4_bf16_gemm",
        "nvfp4_nvfp4_decode",
        "nvfp4_nvfp4_gemm",
        "nvfp4_act_qdq",
    ),
    nvfp4_dequant: ("nvfp4_dequant",),
}


@pytest.fixture(autouse=True)
def default_policy(monkeypatch):
    for name in (
        "ET_CUDA_NVFP4_PREFILL_OUTPUT",
        "ET_CUDA_NVFP4_PREFILL_IMPL",
        "ET_CUDA_NVFP4_SMALL_M",
    ):
        monkeypatch.delenv(name, raising=False)


def record(monkeypatch, calls):
    def op(name):
        def run(x, *args, **kwargs):
            calls.append((name, x.dtype))
            if name == "nvfp4_act_qdq":
                y = x.new_empty(x.shape, dtype=torch.bfloat16)
                return y, x.new_empty(x.shape[0])
            if name == "nvfp4_dequant":
                shape = (x.shape[0], x.shape[1] * 2)
                return x.new_empty(shape, dtype=kwargs["output_dtype"])
            dtype = kwargs.get("output_dtype") or x.dtype
            return x.new_empty((x.shape[0], args[0].shape[0]), dtype=dtype)

        return run

    for module, names in LINEAR_OPS.items():
        for name in names:
            monkeypatch.setattr(module, name, op(name))

    def family_op(prefix):
        def bucket_op(bucket):
            def run(x, qdata, *args):
                calls.append((f"{prefix}{bucket}", x.dtype))
                return x.new_empty((x.shape[0], qdata.shape[0]))

            return run

        return bucket_op

    for family in ("NVFP4_BF16_SMALL_M", "NVFP4_NVFP4_SMALL_M"):
        prefix = family.lower().replace("_small_m", "_small_m_m")
        monkeypatch.setattr(
            getattr(nvfp4_small_m_gemm, family), "op", family_op(prefix)
        )


def weight(act):
    w = shards(192)[0]
    return CudaNVFP4Tensor(w.qdata, w.scale, w.per_tensor_scale, act_dtype=act)


@pytest.mark.parametrize(
    "act,native,rows,expected",
    [
        ("bf16", True, 1, ["nvfp4_bf16_decode"]),
        ("bf16", False, 1, ["nvfp4_bf16_decode"]),
        ("bf16", False, 8, ["nvfp4_bf16_small_m_m8"]),
        ("bf16", True, 37, ["nvfp4_bf16_small_m_m64"]),
        ("bf16", False, 37, ["nvfp4_bf16_small_m_m64"]),
        ("bf16", True, 200, ["nvfp4_bf16_gemm"]),
        ("bf16", False, 200, ["nvfp4_dequant"]),
    ],
)
def test_routes_keep_the_activation_dtype(act, native, rows, expected, monkeypatch):
    calls = []
    record(monkeypatch, calls)
    monkeypatch.setattr(nvfp4_dispatch, "_has_native_fp4", lambda: native)
    fake = FakeTensorMode()
    x = fake.from_tensor(torch.randn(rows, 192, dtype=torch.bfloat16))
    w = fake.from_tensor(weight(act))
    with fake:
        out = F.linear(x, w)
    assert [name for name, _ in calls] == expected
    assert out.shape == (rows, 31) and out.dtype == torch.bfloat16


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("rows", [1, 8, 200])
def test_fp32_activations_run_in_bf16(rows, native, monkeypatch):
    """BF16-activation weights cast FP32 activations to BF16 on every route and
    return FP32."""
    calls = []
    record(monkeypatch, calls)
    dequant = nvfp4_dequant.nvfp4_dequant

    def dequant_to(*args, **kwargs):
        calls.append(("nvfp4_dequant output", kwargs["output_dtype"]))
        return dequant(*args, **kwargs)

    monkeypatch.setattr(nvfp4_dequant, "nvfp4_dequant", dequant_to)
    monkeypatch.setattr(nvfp4_dispatch, "_has_native_fp4", lambda: native)
    fake = FakeTensorMode()
    x = fake.from_tensor(torch.randn(rows, 192, dtype=torch.float32))
    w = fake.from_tensor(weight("bf16"))
    with fake:
        out = F.linear(x, w)
    # The dequant route reads the codes; its output dtype is the matmul's.
    dtypes = [dtype for name, dtype in calls if name != "nvfp4_dequant"]
    assert dtypes and set(dtypes) == {torch.bfloat16}
    assert out.shape == (rows, 31) and out.dtype == torch.float32
