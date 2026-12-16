# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Output-channel fusion with distinct original NVFP4 global scales."""

import io
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor
from executorch.backends.cuda.quantize_op_dispatch.nvfp4_dispatch import (
    nvfp4_policy,
    NVFP4Policy,
)
from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
    nvfp4_bf16_decode,
    nvfp4_bf16_gemm,
    nvfp4_embedding,
    nvfp4_nvfp4_gemm,
)
from torch._subclasses.fake_tensor import FakeTensorMode

CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)


from executorch.backends.cuda.tests.nvfp4_test_utils import (
    dynamic_rows,
    folded_activations,
    nvfp4_activation_oracle,
    overflow_case,
    shards,
    single_product_case,
    sweep,
)


@pytest.fixture(autouse=True)
def default_policy(monkeypatch):
    for name in (
        "ET_CUDA_NVFP4_PREFILL_OUTPUT",
        "ET_CUDA_NVFP4_PREFILL_IMPL",
        "ET_CUDA_NVFP4_SMALL_M",
    ):
        monkeypatch.delenv(name, raising=False)


def test_cpu_fallback_matches_dequantized_weight(monkeypatch):
    from executorch.backends.cuda.quantize_op_dispatch import (
        _gemm_family_dispatch,
        nvfp4_dispatch,
    )

    # Dequantize the 97-row weight in 32-row chunks, as for a huge lm_head.
    monkeypatch.setattr(_gemm_family_dispatch, "_DEQUANT_N_THRESHOLD", 16)
    monkeypatch.setattr(_gemm_family_dispatch, "_DEQUANT_N_CHUNK", 32)
    chunks = []
    weight_rows = nvfp4_dispatch._weight_rows

    def record_chunk(w, rows):
        chunks.append((rows.start, rows.stop))
        return weight_rows(w, rows)

    w = CudaNVFP4Tensor.fuse_along_output(shards(192)).with_act_dtype("bf16")
    ids = torch.tensor([[0, 40], [96, 5]])
    assert torch.equal(F.embedding(ids, w), F.embedding(ids, w.dequantize()))
    for invalid in (-1, 97):
        with pytest.raises(IndexError, match="out of range for 97 rows"):
            F.embedding(torch.tensor([0, invalid]), w)
    x = torch.randn(5, 192, dtype=torch.bfloat16)
    with monkeypatch.context() as patch:
        patch.setattr(nvfp4_dispatch, "_weight_rows", record_chunk)
        expected = F.linear(x.float(), w.dequantize().float()).to(x.dtype)
        assert torch.equal(F.linear(x, w), expected)
    assert chunks == [(0, 32), (32, 64), (64, 96), (96, 97)]
    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_OUTPUT", "fp32")
    out = F.linear(x, w)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, F.linear(x.float(), w.dequantize().float()))
    # Decode (M <= 4) keeps the activation dtype under the FP32 policy.
    assert F.linear(x[:2], w).dtype == torch.bfloat16


def test_cpu_fallback_quantizes_nvfp4_activations():
    w = CudaNVFP4Tensor.fuse_along_output(shards(192))
    w = CudaNVFP4Tensor(
        w.qdata, w.scale, w.per_tensor_scale, act_per_tensor_scale=0.002
    )
    x = torch.randn(5, 192, dtype=torch.bfloat16)
    # A fake-quantized reference's activations (row scale folded in).
    act = folded_activations(x, w.act_per_tensor_scale).float()
    expected = (act @ w.dequantize().float().T).to(x.dtype)
    assert torch.equal(F.linear(x, w), expected)
    assert not torch.equal(F.linear(x, w), F.linear(x, w.dequantize()))


@pytest.mark.parametrize("case", [single_product_case, overflow_case])
def test_cpu_fallback_folds_the_row_scale_into_the_activations(case):
    # F.linear on independently materialized BF16 operands: a single nonzero
    # product (0.16015625, not 0.1611328125) and finite operands whose
    # deferred row scale would overflow FP32 (2**120).
    w, x, value = case(3, device="cpu")
    out = F.linear(x, w)
    operands = folded_activations(x).float(), w.dequantize(torch.bfloat16).float()
    assert torch.equal(out, F.linear(*operands).to(torch.bfloat16))
    assert (out[:, 0] == value).all()


def record_calls(monkeypatch, module, names, calls):
    def recorder(name):
        def op(x, qdata, *args, output_dtype=None, **kwargs):
            calls.append((name, output_dtype))
            dtype = output_dtype or x.dtype
            return x.new_empty((x.shape[0], qdata.shape[0]), dtype=dtype)

        return op

    for name in names:
        monkeypatch.setattr(module, name, recorder(name))


QDQ_DEQUANT = ["nvfp4_act_qdq", "nvfp4_dequant"]


@pytest.mark.parametrize(
    "act,native,rows,fp32,impl,expected",
    [
        ("bf16", False, 37, False, "auto", ["nvfp4_bf16_gemm"]),
        ("bf16", False, 1, False, "auto", ["nvfp4_bf16_decode"]),
        ("bf16", False, 37, True, "auto", ["nvfp4_bf16_gemm"]),
        # Without native FP4, auto dequantizes only above a static M of 128
        # (a dynamic bound of 64); NVFP4 weights quantize-dequantize the
        # activations first.
        ("nvfp4", False, 37, False, "auto", ["nvfp4_nvfp4_gemm"]),
        ("nvfp4", False, 128, False, "auto", ["nvfp4_nvfp4_gemm"]),
        ("nvfp4", False, 129, False, "auto", QDQ_DEQUANT),
        ("bf16", False, 129, False, "auto", ["nvfp4_dequant"]),
        ("nvfp4", False, 129, False, "kernel", ["nvfp4_nvfp4_gemm"]),
        ("bf16", False, 37, False, "dequant", ["nvfp4_dequant"]),
        ("nvfp4", True, 65, False, "dequant", QDQ_DEQUANT),
        ("nvfp4", False, 1, False, "dequant", ["nvfp4_nvfp4_decode"]),
        # The FP32 prefill policy keeps the fused kernels.
        ("nvfp4", False, 129, True, "auto", ["nvfp4_nvfp4_gemm"]),
        ("nvfp4", True, 65, False, "auto", ["nvfp4_nvfp4_gemm"]),
        ("nvfp4", True, 37, True, "auto", ["nvfp4_nvfp4_gemm"]),
        ("nvfp4", True, 1, True, "auto", ["nvfp4_nvfp4_decode"]),
        # A dynamic M is never statically small: prefill. Bounded by 64 it
        # keeps the fused kernels without native FP4; a wider bound dequantizes.
        ("nvfp4", True, ("dynamic", 64), True, "auto", ["nvfp4_nvfp4_gemm"]),
        ("bf16", False, ("dynamic", 64), False, "auto", ["nvfp4_bf16_gemm"]),
        ("nvfp4", False, ("dynamic", 128), False, "auto", QDQ_DEQUANT),
    ],
)
def test_linear_routing(act, native, rows, fp32, impl, expected, monkeypatch):
    # Export traces with fake tensors; record which ops each policy emits.
    from executorch.backends.cuda.quantize_op_dispatch import nvfp4_dispatch
    from executorch.backends.cuda.triton.kernels import (
        nvfp4_dequant,
        nvfp4_quantized_gemm,
    )

    calls = []
    record_calls(monkeypatch, nvfp4_quantized_gemm, LINEAR_OPS, calls)

    def dequant(qdata, scale, per_tensor_scale, output_dtype, global_scale=None):
        calls.append(("nvfp4_dequant", None))
        shape = (qdata.shape[0], qdata.shape[1] * 2)
        return qdata.new_empty(shape, dtype=output_dtype)

    def act_qdq(x, static_scale=None, fold_global_scale=False):
        calls.append(("nvfp4_act_qdq", None))
        return x.new_empty(x.shape), x.new_empty(x.shape[:1], dtype=torch.float32)

    monkeypatch.setattr(nvfp4_dequant, "nvfp4_dequant", dequant)
    monkeypatch.setattr(nvfp4_quantized_gemm, "nvfp4_act_qdq", act_qdq)
    monkeypatch.setattr(nvfp4_dispatch, "_has_native_fp4", lambda: native)
    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_OUTPUT", "fp32" if fp32 else "input")
    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_IMPL", impl)
    # The small-M buckets have their own routing test.
    monkeypatch.setenv("ET_CUDA_NVFP4_SMALL_M", "0")
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    w = shards(192)[0].with_act_dtype(act)
    fake = FakeTensorMode(shape_env=ShapeEnv())
    static = isinstance(rows, int)
    x = torch.randn(rows if static else 17, 192, dtype=torch.bfloat16)
    x = (
        fake.from_tensor(x, static_shapes=True)
        if static
        else dynamic_rows(fake, x, rows[1])
    )
    weight = fake.from_tensor(w)
    with fake:
        out = F.linear(x, weight)
    # Prefill (M not statically <= 4) takes the FP32 output policy; decode
    # keeps the activation dtype.
    output_dtype = torch.float32 if fp32 and (not static or rows > 4) else None
    assert [name for name, _ in calls] == expected
    if expected[-1] != "nvfp4_dequant":
        assert calls[-1][1] == output_dtype
    assert out.shape == (x.shape[0], w.shape[0])
    assert out.dtype == (output_dtype or torch.bfloat16)


LINEAR_OPS = (
    "nvfp4_bf16_decode",
    "nvfp4_bf16_gemm",
    "nvfp4_nvfp4_decode",
    "nvfp4_nvfp4_gemm",
)


@pytest.mark.parametrize("fp32", [False, True])
@pytest.mark.parametrize("rows", [1, 5])
@pytest.mark.parametrize("act", ["nvfp4", "bf16"])
def test_fp32_activations_never_run_unquantized(act, rows, fp32, monkeypatch):
    # FP32 activations reach the NVFP4 ops (which quantize them) or are rounded
    # to BF16 for weight-only weights; no dense path either way.
    from executorch.backends.cuda.triton.kernels import nvfp4_quantized_gemm

    calls = []

    def recorder(name):
        def op(x, qdata, *args, output_dtype=None, **kwargs):
            calls.append((name, x.dtype))
            return x.new_empty(
                (x.shape[0], qdata.shape[0]), dtype=output_dtype or x.dtype
            )

        return op

    for name in LINEAR_OPS:
        monkeypatch.setattr(nvfp4_quantized_gemm, name, recorder(name))
    monkeypatch.setenv("ET_CUDA_NVFP4_SMALL_M", "0")
    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_OUTPUT", "fp32" if fp32 else "input")
    fake = FakeTensorMode()
    x = fake.from_tensor(torch.randn(rows, 192))
    weight = fake.from_tensor(shards(192)[0].with_act_dtype(act))
    with fake:
        out = F.linear(x, weight)
    kind = "decode" if rows == 1 else "gemm"
    dtype = torch.float32 if act == "nvfp4" else torch.bfloat16
    assert calls == [(f"nvfp4_{act}_{kind}", dtype)]
    assert out.dtype == torch.float32


class _Linear(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.register_buffer("weight", weight)

    def forward(self, x):
        return F.linear(x, self.weight)


@pytest.mark.parametrize("fp32", [False, True])
@pytest.mark.parametrize("rows", [1, 3, 5, 37, 200])
def test_fp32_input_of_bf16_weight_is_stored_as_fp32(rows, fp32, monkeypatch):
    # The operands of a weight-only weight are BF16, but an FP32 input's result
    # must leave the op as FP32: widening a BF16 store loses its low bits.
    # [1, 2**-8] and the weights (1, 1) are exact in BF16; 1 + 2**-8 is not.
    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_OUTPUT", "fp32" if fp32 else "input")
    q = torch.zeros(16, 96, dtype=torch.uint8)
    q[0, 0] = 0x22
    s = torch.full((16, 12), 0x38, dtype=torch.uint8)
    model = _Linear(CudaNVFP4Tensor(q, s, torch.ones(1), act_dtype="bf16"))
    x = torch.zeros(rows, 192)
    x[:, 0], x[:, 1] = 1, 2**-8
    assert model(x)[:, 0].tolist() == [1.00390625] * rows
    ep = torch.export.export(model, (x,), strict=True)
    (op,) = [n for n in ep.graph.nodes if str(n.target).startswith("triton.nvfp4_")]
    assert str(op.target).startswith("triton.nvfp4_bf16_")
    assert op.args[0].meta["val"].dtype == torch.bfloat16
    assert op.meta["val"].dtype == torch.float32


@pytest.mark.parametrize(
    "dtype,output,error,match",
    [
        (torch.bfloat16, "fp16", ValueError, "ET_CUDA_NVFP4_PREFILL_OUTPUT"),
        # An invalid PREFILL_IMPL raises even where it would not be read.
        (torch.bfloat16, "bad_impl", ValueError, "ET_CUDA_NVFP4_PREFILL_IMPL"),
        (torch.int32, "input", TypeError, "BF16, FP16 or FP32"),
    ],
)
def test_linear_policy_errors(dtype, output, error, match, monkeypatch):
    import executorch.backends.cuda.quantize_op_dispatch  # noqa: F401

    if output == "bad_impl":
        monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_IMPL", "dequnat")
        output = "input"
    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_OUTPUT", output)
    fake = FakeTensorMode()
    x = fake.from_tensor(torch.ones(37, 192, dtype=dtype))
    weight = fake.from_tensor(shards(192)[0])
    with fake, pytest.raises(error, match=match):
        F.linear(x, weight)


# expected: (activation dtype family, bucket, static activation scale passed),
# or None.
@pytest.mark.parametrize(
    "act,native,rows,env,expected",
    [
        ("nvfp4", True, 8, {}, ("nvfp4", 8, True)),
        ("nvfp4", False, 2, {}, ("nvfp4", 2, True)),
        ("bf16", True, 8, {}, ("bf16", 8, False)),
        ("bf16", True, 16, {}, ("bf16", 16, False)),
        ("bf16", False, 4, {}, ("bf16", 4, False)),
        ("nvfp4", True, 1, {}, None),
        # With native FP4, NVFP4 activations above 16 rows keep the native
        # GEMM; the other activation dtypes take the buckets up to 64.
        ("nvfp4", True, 17, {}, None),
        ("nvfp4", False, 17, {}, ("nvfp4", 32, True)),
        ("bf16", True, 64, {}, ("bf16", 64, False)),
        ("nvfp4", True, 65, {}, None),
        ("bf16", False, 65, {}, None),
        ("nvfp4", True, 8, {"ET_CUDA_NVFP4_SMALL_M": "0"}, None),
        # The FP32 prefill policy and an explicit dequant keep M 5..64 off the
        # buckets; decode-size M keeps them.
        ("nvfp4", True, 8, {"ET_CUDA_NVFP4_PREFILL_OUTPUT": "fp32"}, None),
        ("nvfp4", True, 8, {"ET_CUDA_NVFP4_PREFILL_IMPL": "dequant"}, None),
        (
            "nvfp4",
            False,
            4,
            {"ET_CUDA_NVFP4_PREFILL_IMPL": "dequant"},
            ("nvfp4", 4, True),
        ),
        # Decode-size M 2..4 takes the buckets too.
        ("nvfp4", True, 4, {}, ("nvfp4", 4, True)),
        ("bf16", True, 2, {}, ("bf16", 2, False)),
        # A dynamic M bounded by a bucket takes it; a wider bound does not.
        ("nvfp4", True, ("dynamic", 16), {}, ("nvfp4", 16, True)),
        ("nvfp4", True, ("dynamic", 64), {}, None),
        ("bf16", True, ("dynamic", 64), {}, ("bf16", 64, False)),
        ("bf16", True, ("dynamic", 128), {}, None),
    ],
)
def test_small_m_routing(act, native, rows, env, expected, monkeypatch):
    from executorch.backends.cuda.quantize_op_dispatch import nvfp4_dispatch
    from executorch.backends.cuda.triton.kernels import nvfp4_small_m_gemm

    calls = []

    def family_op(name):
        def op(bucket):
            def run(x, qdata, scale, pts, *args):
                # nvfp4: (act_scale, unit_scale, global_scale, output_dtype).
                calls.append((name, bucket, args[0] is not None and len(args) == 4))
                return x.new_empty((x.shape[0], qdata.shape[0]))

            return run

        return op

    for name, family in (
        ("nvfp4", nvfp4_small_m_gemm.NVFP4_NVFP4_SMALL_M),
        ("bf16", nvfp4_small_m_gemm.NVFP4_BF16_SMALL_M),
    ):
        monkeypatch.setattr(family, "op", family_op(name))
    monkeypatch.setattr(nvfp4_dispatch, "_has_native_fp4", lambda: native)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    fake = FakeTensorMode(shape_env=ShapeEnv())
    static = isinstance(rows, int)
    x = torch.randn(rows if static else 3, 192, dtype=torch.bfloat16)
    x = (
        fake.from_tensor(x, static_shapes=True)
        if static
        else dynamic_rows(fake, x, rows[1])
    )
    w = shards(192)[0]
    w = CudaNVFP4Tensor(
        w.qdata,
        w.scale,
        w.per_tensor_scale,
        act_dtype=act,
        act_per_tensor_scale=torch.tensor(0.5),
    )
    weight = fake.from_tensor(w, static_shapes=True)
    with fake:
        F.linear(x, weight)
    assert calls == ([expected] if expected else [])


def test_saved_small_m_program_keeps_the_static_activation_scale(monkeypatch):
    # Traced without native FP4, the NVFP4 bucket op still takes the weight's
    # static activation scale, so a native FP4 GPU lowering the saved program
    # quantizes with it.
    from executorch.backends.cuda.quantize_op_dispatch import nvfp4_dispatch

    monkeypatch.setattr(nvfp4_dispatch, "_has_native_fp4", lambda: False)
    w = shards(192)[0]
    w = CudaNVFP4Tensor(
        w.qdata, w.scale, w.per_tensor_scale, act_per_tensor_scale=torch.tensor(0.5)
    )
    linear = torch.nn.Linear(192, w.shape[0], bias=False)
    linear.weight = torch.nn.Parameter(w, requires_grad=False)
    exported = torch.export.export(
        linear.eval(), (torch.randn(8, 192, dtype=torch.bfloat16),)
    )
    buffer = io.BytesIO()
    torch.export.save(exported, buffer)
    buffer.seek(0)
    loaded = torch.export.load(buffer)
    (op,) = [
        node
        for node in loaded.graph.nodes
        if node.target is torch.ops.triton.nvfp4_nvfp4_small_m_m8.default
    ]
    scale = op.args[4]
    assert scale.target is torch.ops.export.access_subclass_inner_tensor.default
    assert scale.args[1] == "act_per_tensor_scale"
    assert float(loaded.state_dict["weight"].act_per_tensor_scale) == 0.5


def test_small_m_rejects_a_bad_switch(monkeypatch):
    monkeypatch.setenv("ET_CUDA_NVFP4_SMALL_M", "true")
    x = torch.randn(2, 192, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="ET_CUDA_NVFP4_SMALL_M"):
        F.linear(x, shards(192)[0])


def test_policy_reads_the_environment(monkeypatch):
    assert nvfp4_policy() == NVFP4Policy(False, "auto", True)
    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_OUTPUT", "fp32")
    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_IMPL", "dequant")
    monkeypatch.setenv("ET_CUDA_NVFP4_SMALL_M", "0")
    assert nvfp4_policy() == NVFP4Policy(True, "dequant", False)


def test_transpose_keeps_activation_quantization():
    import executorch.backends.cuda.quantize_op_dispatch  # noqa: F401

    fake = FakeTensorMode()
    x = fake.from_tensor(torch.randn(5, 192, dtype=torch.bfloat16))
    w = shards(192)[0]
    weight = fake.from_tensor(w)
    with fake, pytest.raises(RuntimeError, match="activation quantization"):
        x @ weight.t()
    # Weight-only weights keep the dense transpose; real CPU tensors raise too.
    bf16 = w.with_act_dtype("bf16")
    assert torch.equal(bf16.t(), bf16.dequantize().t())
    with pytest.raises(RuntimeError, match="activation quantization"):
        w.t()


@pytest.mark.parametrize(
    "rows,op", [(37, "nvfp4_nvfp4_gemm"), (1, "nvfp4_nvfp4_decode")]
)
def test_calibrated_activation_scale_reaches_nvfp4_ops(rows, op, monkeypatch):
    # A ModelOpt input_scale must reach every NVFP4-activation op.
    from executorch.backends.cuda.triton.kernels import nvfp4_quantized_gemm

    calls = []

    def recorder(name):
        def fake_op(x, qdata, scale, per_tensor_scale, act_scale, *args, **kwargs):
            calls.append((name, act_scale))
            dtype = kwargs.get("output_dtype") or x.dtype
            return x.new_empty((x.shape[0], qdata.shape[0]), dtype=dtype)

        return fake_op

    for name in ("nvfp4_nvfp4_gemm", "nvfp4_nvfp4_decode"):
        monkeypatch.setattr(nvfp4_quantized_gemm, name, recorder(name))
    monkeypatch.setenv("ET_CUDA_NVFP4_SMALL_M", "0")
    w = shards(192)[0]
    w = CudaNVFP4Tensor(
        w.qdata, w.scale, w.per_tensor_scale, act_per_tensor_scale=0.002
    )
    fake = FakeTensorMode()
    x = fake.from_tensor(torch.randn(rows, 192, dtype=torch.bfloat16))
    weight = fake.from_tensor(w)
    with fake:
        F.linear(x, weight)
    assert [name for name, _ in calls] == [op]
    assert calls[0][1] is weight.act_per_tensor_scale


def test_embedding_routing(monkeypatch):
    from executorch.backends.cuda.triton.kernels import nvfp4_quantized_gemm

    calls = []

    def embedding(indices, qdata, scale, per_tensor_scale, output_dtype, gs=None):
        calls.append(tuple(indices.shape))
        return indices.new_empty((*indices.shape, qdata.shape[1] * 2)).to(output_dtype)

    monkeypatch.setattr(nvfp4_quantized_gemm, "nvfp4_embedding", embedding)
    w = shards(192)[0]
    with FakeTensorMode() as fake:
        ids = fake.from_tensor(torch.tensor([[0, 3]]))
        weight = fake.from_tensor(w)
        outputs = (
            F.embedding(ids, weight),
            torch.ops.aten.embedding.default(weight, ids),
        )
    assert calls == [(1, 2), (1, 2)]
    assert all(o.shape == (1, 2, 192) and o.dtype == w.dtype for o in outputs)


@pytest.mark.parametrize("positional", [False, True])
def test_embedding_rejects_max_norm_without_mutating_weights(positional):
    import executorch.backends.cuda.quantize_op_dispatch  # noqa: F401

    w = shards(192)[0]
    before = (w.qdata.clone(), w.scale.clone(), w.per_tensor_scale.clone())
    ids = torch.tensor([0, 1])
    with pytest.raises(ValueError, match="max_norm"):
        if positional:
            F.embedding(ids, w, None, 1.0)
        else:
            F.embedding(ids, w, max_norm=1.0)
    for actual, original in zip((w.qdata, w.scale, w.per_tensor_scale), before):
        assert torch.equal(actual, original)


@CUDA
@pytest.mark.parametrize("row_scales", [False, True])
def test_embedding_bf16_scale_rounding_boundary(row_scales):
    q = torch.full((3, 8), 0x33, dtype=torch.uint8, device="cuda")
    s = torch.full((3, 1), 0x0D, dtype=torch.uint8, device="cuda")
    pts = torch.tensor(
        [0x3E341A41] * (3 if row_scales else 1), dtype=torch.int32, device="cuda"
    ).view(torch.float32)
    w = CudaNVFP4Tensor(q, s, pts)
    ids = torch.tensor([2, 0, 1], device="cuda")
    actual = nvfp4_embedding(ids, q, s, pts, torch.bfloat16)
    expected = w.dequantize()[ids]
    assert torch.equal(
        expected.view(torch.int16), torch.full_like(expected.view(torch.int16), 0x3BDC)
    )
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@CUDA
@pytest.mark.parametrize("split", sweep([1, 2, 4, 8, 16, 32], [1, 8]))
@pytest.mark.parametrize("m", [1, 4])
def test_row_scale_gemv(m, split):
    w = CudaNVFP4Tensor.fuse_along_output(shards(2176, "cuda"))
    x = torch.randn(m, 2176, device="cuda", dtype=torch.bfloat16)
    expected = (x.float() @ w.dequantize().float().T).to(x.dtype)
    actual = nvfp4_bf16_decode(x, w.qdata, w.scale, w.per_tensor_scale, split_k=split)
    torch.testing.assert_close(actual, expected, rtol=0.015, atol=0.015)


@CUDA
@pytest.mark.parametrize("split", sweep([1, 2, 4, 8, 16, 32], [1, 8]))
@pytest.mark.parametrize("mode", ["nvfp4", "bf16"])
def test_row_scale_gemm(mode, split):
    k = 4224 if split == 32 else 2176
    w = CudaNVFP4Tensor.fuse_along_output(shards(k, "cuda"))
    generator = torch.Generator("cuda").manual_seed(split)
    x = torch.randn(17, k, device="cuda", dtype=torch.bfloat16, generator=generator)
    if mode == "nvfp4":
        expected = nvfp4_activation_oracle(x, w).to(x.dtype)
        actual = nvfp4_nvfp4_gemm(
            x, w.qdata, w.scale, w.per_tensor_scale, split_k=split
        )
    else:
        expected = (x.float() @ w.dequantize().float().T).to(x.dtype)
        actual = nvfp4_bf16_gemm(x, w.qdata, w.scale, w.per_tensor_scale, split_k=split)
    torch.testing.assert_close(actual, expected, rtol=0.025, atol=0.02)


@CUDA
def test_row_scale_embedding():
    w = CudaNVFP4Tensor.fuse_along_output(shards(192, "cuda"))
    w.per_tensor_scale[31] = 0.0
    ids = torch.tensor([[0, 30, 31, 49, 50, 96]], device="cuda")
    actual = nvfp4_embedding(ids, w.qdata, w.scale, w.per_tensor_scale, w.dtype)
    torch.testing.assert_close(actual, w.dequantize()[ids], rtol=0, atol=0)


class FusedLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("weight", CudaNVFP4Tensor.fuse_along_output(shards(192)))
        self.register_buffer("bias", torch.randn(97, dtype=torch.bfloat16))

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


@CUDA
@pytest.mark.parametrize("mode,m,dynamic", [("bf16", 1, False), ("nvfp4", 16, True)])
def test_fused_row_scale_pte(mode, m, dynamic):
    import executorch.backends.cuda.quantize_op_dispatch  # noqa: F401
    from executorch.backends.cuda.cuda_backend import CudaBackend
    from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
    from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
    from executorch.runtime import Runtime

    torch.manual_seed(m)
    module = FusedLinear().eval()
    if mode == "bf16":
        module.weight = module.weight.with_act_dtype("bf16")
    x = torch.randn(m, 192, dtype=torch.bfloat16)
    shapes = ({0: torch.export.Dim("tokens", min=1, max=64)},) if dynamic else None
    exported = torch.export.export(module, (x,), dynamic_shapes=shapes, strict=True)
    lowered = to_edge_transform_and_lower(
        exported,
        partitioner=[
            CudaPartitioner([CudaBackend.generate_method_name_compile_spec("forward")])
        ],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    ).to_executorch()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "fused.pte"
        with path.open("wb") as output:
            lowered.write_to_file(output)
        lowered.write_tensor_data_to_file(folder)
        data = next(Path(folder).glob("*.ptd"))
        from executorch.export.utils import is_fbcode

        if is_fbcode():
            # The in-process runtime in fbcode has no CUDA backend.
            return
        method = (
            Runtime.get()
            .load_program(str(path), data_path=str(data))
            .load_method("forward")
        )
        for rows in (1, 5, 37, 64) if dynamic else (m,):
            value = torch.randn(rows, 192, dtype=x.dtype)
            actual = method.execute([value])[0].cpu()
            if mode == "nvfp4":
                oracle = nvfp4_activation_oracle(value, module.weight)
                expected = oracle.to(x.dtype) + module.bias
            else:
                expected = F.linear(value, module.weight.dequantize(), module.bias)
            torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.03)
