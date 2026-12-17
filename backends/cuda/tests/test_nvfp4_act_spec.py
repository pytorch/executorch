# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""NVFP4 activation quantizers (the torch reference and the Triton kernel on
every route: native FP4, software E2M1, software E4M3) against an independent
port of the fake-quant reference ``_nvfp4_with_global_scale``, bit for bit on
codes and scale bytes.

The port keeps the reference's structure and operation order as it runs on
CUDA (``block_amax / 6.0`` is a multiply by float32(1/6) there; written out
here so CPU agrees): ``bs = e4m3(clamp((amax * float32(1/6)) * gs, 0, 448))``,
``q = rtne_e2m1(x * (gs / bs))`` where ``bs > 0`` (bucketized, ``copysign``),
else 0. ``training=True`` ports the diagnostic training convention
(``ET_CUDA_NVFP4_SCALE_CONVENTION=training``): ``(amax * gs) * float32(1/6)``
clamped to ``[2**-9, 448]``.
"""

import pytest
import torch
from executorch.backends.cuda.nvfp4_tensor import (
    CudaNVFP4Tensor,
    nvfp4_block_scale_reference,
    nvfp4_folded_activation_reference,
    nvfp4_quantize_activation_reference,
)

_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_CUTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_SIXTH = torch.tensor(1 / 6, dtype=torch.float32)


def _round_e2m1_rtne(v):
    grid = v.new_tensor(_GRID)
    cuts = v.new_tensor(_CUTS)
    mag = v.abs().clamp_max(6.0)
    idx = torch.bucketize(mag, cuts)
    tie_up = (
        (idx < cuts.numel())
        & ((idx & 1) == 1)
        & mag.eq(cuts[idx.clamp_max(cuts.numel() - 1)])
    )
    idx = idx + tie_up.to(idx.dtype)
    return torch.copysign(grid[idx], v)


def qat_nvfp4(x, gs, training=False):
    """Port of ``_nvfp4_with_global_scale`` for FP32 per-row global scales
    ``gs`` [M]: ``(packed codes, E4M3 scale bytes, dequantized values)``."""
    m, k = x.shape
    g = x.to(torch.bfloat16).float().reshape(m, k // 16, 16)
    gs = gs.float().reshape(m, 1, 1)
    gamax = g.abs().amax(dim=-1, keepdim=True)
    sixth = _SIXTH.to(x.device)
    if training:
        bscale = ((gamax * gs) * sixth).clamp(2**-9, 448.0)
    else:
        bscale = ((gamax * sixth) * gs).clamp(0.0, 448.0)
    bscale = bscale.to(torch.float8_e4m3fn)
    bf = bscale.float()
    nz = bf > 0
    safe_b = torch.where(nz, bf, torch.ones_like(bf))
    q = _round_e2m1_rtne(g * (gs / safe_b))
    q = torch.where(nz, q, torch.zeros_like(q))
    deq = torch.where(nz, q * (bf / gs), torch.zeros_like(g))
    # Codes from the rounded values: the grid index, sign bit from signbit
    # (copysign keeps -0, code 8; zero-scale blocks are +0).
    mag = q.abs()
    idx = (mag[..., None] == mag.new_tensor(_GRID)).to(torch.int64).argmax(-1)
    codes = (idx | (torch.signbit(q).long() << 3)).reshape(m, k).to(torch.uint8)
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    return packed, bscale.view(torch.uint8).reshape(m, k // 16), deq.reshape(m, k)


def dynamic_gs(x):
    """``(1 / max(row_amax, 1e-12)) * 2688``, as the per-token reference."""
    amax = x.float().abs().amax(-1).clamp_min(1e-12)
    return (torch.ones_like(amax) / amax) * 2688.0


def static_gs(x, act_scale):
    one = torch.ones(x.shape[0], device=x.device)
    return one / torch.full_like(one, act_scale)


def cases(device):
    """Activations covering rounding boundaries, tiny and zero blocks, signed
    zeros and wide dynamic ranges."""
    torch.manual_seed(2026)
    rows = []
    rows.append(torch.randn(4, 256))
    rows.append(torch.randn(2, 256) * 1e-6)
    outliers = torch.randn(2, 256)
    outliers[:, ::37] *= 300
    rows.append(outliers)
    tiny = torch.randn(2, 256)
    tiny[:, 16:48] *= 1e-7  # zero (default) or 2**-9 (training) block scales
    tiny[:, 64:80] = 0.0
    tiny[:, 80:96] = -0.0
    tiny[:, 96:112] *= -1e-30
    rows.append(tiny)
    # Exact E2M1 midpoints relative to a block maximum of 6 (block scale 1 at
    # gs 1) and their neighbours one BF16 ulp away.
    mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0])
    up = mids.bfloat16().view(torch.int16).add(1).view(torch.bfloat16).float()
    down = mids.bfloat16().view(torch.int16).sub(1).view(torch.bfloat16).float()
    block = torch.cat([mids, -mids, up, -down]).reshape(2, 16)
    block[:, 0] = 6.0
    rows.append(block.repeat(1, 16))
    x = torch.cat(rows).to(torch.bfloat16)
    return x.to(device)


def _check(x, gs, codes, scales, g=None, training=False):
    rq, rs, _ = qat_nvfp4(x, gs, training)
    assert torch.equal(scales, rs), (scales != rs).nonzero()[:8]
    assert torch.equal(codes, rq), (codes != rq).nonzero()[:8]
    if g is not None:
        assert torch.equal(g, torch.ones_like(gs) / gs)


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("static", [None, 1.0, 0.0123, 7.5e-4])
def test_torch_reference_matches_qat_port(static, training):
    x = cases("cpu")
    scale = None if static is None else torch.tensor([[static]])
    q, s, g = nvfp4_quantize_activation_reference(x, scale, training)
    gs = dynamic_gs(x) if static is None else static_gs(x, static)
    _check(x, gs, q, s, g, training)


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("static", [None, 1.0, 0.0123, 7.5e-4])
def test_folded_reference_matches_qat_port(static, training):
    # The reference's dequantized activations q * (bs / gs), rounded once to
    # BF16, bit for bit (signed zeros included).
    x = cases("cpu")
    scale = None if static is None else torch.tensor([[static]])
    gs = dynamic_gs(x) if static is None else static_gs(x, static)
    _, _, deq = qat_nvfp4(x, gs, training)
    folded = nvfp4_folded_activation_reference(x, scale, training)
    assert folded.dtype == torch.bfloat16
    expected = deq.to(torch.bfloat16).view(torch.int16)
    assert torch.equal(folded.view(torch.int16), expected)


def test_block_scale_order_and_floor():
    # 3.125 * float32(1/6) * 768 = 400.00003 -> 416 (0x7D) by default;
    # (3.125 * 768) * float32(1/6) = 400 exactly, an E4M3 tie -> 384 (0x7C),
    # in the training convention, which also floors scales at 2**-9 (0x01).
    amax = torch.tensor([3.125, 0.0, 1e-9, 1e9])
    gs = torch.tensor(768.0)
    s = nvfp4_block_scale_reference(amax, gs, False).view(torch.uint8)
    assert s.tolist() == [0x7D, 0x00, 0x00, 0x7E]
    s = nvfp4_block_scale_reference(amax, gs, True).view(torch.uint8)
    assert s.tolist() == [0x7C, 0x01, 0x01, 0x7E]


def test_negative_zero_codes_decode_to_negative_zero():
    x = torch.tensor([[-0.0, 0.0, -1e-4, 1e-4] + [1.0] * 12], dtype=torch.bfloat16)
    q, s, g = nvfp4_quantize_activation_reference(x, torch.tensor([[1.0]]))
    codes = torch.stack((q & 15, q >> 4), -1).reshape(-1)
    assert codes[:4].tolist() == [8, 0, 8, 0]
    one = torch.ones(1)
    values = CudaNVFP4Tensor(q, s, one, orig_dtype=torch.bfloat16).dequantize()
    bits = values.view(torch.int16)[0, :4].tolist()
    assert bits == [-32768, 0, -32768, 0]


def midpoint_block(device="cpu"):
    """A block whose raw scale ``(amax * float32(1/6)) * gs`` is exactly 168,
    the E4M3 midpoint of 160 and 176, which rounds to even: 160 (0x72), as
    vLLM's quantizer gives (``amax / (6 * g)`` would give 176). Then 0.80078125
    normalizes to 3.53, code 6 (4.0), and the amax saturates to code 7."""
    x = torch.full((1, 16), 0.80078125, dtype=torch.bfloat16, device=device)
    x[0, 0] = 1.4296875
    return x, torch.tensor([[0.0014183407183736563]], device=device)


def test_midpoint_block_scale_rounds_to_even():
    x, act = midpoint_block()
    q, s, g = nvfp4_quantize_activation_reference(x, act)
    assert s[0, 0].item() == 0x72
    assert (q[0, 0] & 15).item() == 7 and (q[0, 0] >> 4).item() == 6
    _check(x, static_gs(x, act.item()), q, s, g)


def wide_rows(dtype, device="cpu"):
    """Rows of block maximum 6 (block scale 448 at the dynamic gs 448, 1 at
    the static gs 1) whose second element sits just below the E2M1 midpoint
    3.5 in ``dtype`` but rounds to 3.5 in BF16, followed by random rows off
    the BF16 grid."""
    below = {torch.float32: 3.499, torch.float16: 3.498046875}[dtype]
    x = torch.zeros(2, 32, dtype=dtype)
    x[:, 0] = 6.0
    x[:, 1] = below
    x[1] = -x[1]
    torch.manual_seed(7)
    x = torch.cat([x, (torch.randn(4, 32) * 3).to(dtype)])
    assert x[0, 1] != 3.5 and x[0, 1].bfloat16() == 3.5
    return x.to(device)


@pytest.mark.parametrize("static", [None, 1.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_torch_reference_quantizes_wide_inputs_as_bf16(dtype, static):
    # A fake-quant reference rounds FP16/FP32 activations to BF16 first: 3.499
    # becomes 3.5, the midpoint of 3 and 4, which rounds to even (code 6).
    x = wide_rows(dtype)
    scale = None if static is None else torch.tensor([[static]])
    q, s, g = nvfp4_quantize_activation_reference(x, scale)
    assert s[:2, 0].tolist() == [0x7E if static is None else 0x38] * 2
    assert (q[0, 0] >> 4).item() == 6 and (q[1, 0] >> 4).item() == 6 | 8
    for actual, expected in zip(
        (q, s, g), nvfp4_quantize_activation_reference(x.bfloat16(), scale)
    ):
        assert torch.equal(actual, expected)
    xb = x.bfloat16()
    gs = dynamic_gs(xb) if static is None else static_gs(xb, static)
    _check(xb, gs, q, s, g)


cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)


@cuda
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("software", [False, "e2m1", "all"])
@pytest.mark.parametrize("static", [None, 1.0, 0.0123, 7.5e-4])
def test_kernel_matches_qat_port(static, software, training, monkeypatch):
    from executorch.backends.cuda.triton.kernels import nvfp4_quantized_gemm as k

    monkeypatch.setattr(k, "nvfp4_training_scale_convention", lambda: training)
    if software:
        monkeypatch.setattr(k, "_has_native_fp4_conversion", lambda: False)
    if software == "all":
        monkeypatch.setattr(k, "_has_native_e4m3", lambda: False)
    if not software and not k._has_native_fp4_conversion():
        pytest.skip("the native quantizer needs native FP4")
    x = cases("cuda")
    scale = None if static is None else torch.tensor([[static]], device="cuda")
    q, s, g = k.nvfp4_quantize_activation(x, scale)
    gs = dynamic_gs(x) if static is None else static_gs(x, static)
    _check(x, gs, q, s, g, training)
    # Quantize-dequantize: e2m1 * block scale exactly; times g the values
    # differ from the reference's q * (bs / gs) at most by FP32 rounding.
    y, g2 = k.nvfp4_act_qdq(x, scale)
    assert torch.equal(g2, g)
    _, _, deq = qat_nvfp4(x, gs, training)
    torch.testing.assert_close(
        y.float() * g[:, None], deq, rtol=2**-22, atol=0, equal_nan=False
    )
    for actual, expected in zip(
        (q, s, g), nvfp4_quantize_activation_reference(x, scale, training)
    ):
        assert torch.equal(actual, expected)
    # With the global scale folded in, the values are the reference's
    # dequantized activations q * (bs / gs) rounded to BF16, bit for bit.
    folded, _ = k.nvfp4_act_qdq(x, scale, True)
    expected = deq.to(torch.bfloat16)
    assert torch.equal(folded.view(torch.int16), expected.view(torch.int16))
    torch_folded = nvfp4_folded_activation_reference(x, scale, training)
    assert torch.equal(folded.view(torch.int16), torch_folded.view(torch.int16))


@cuda
@pytest.mark.parametrize("software", [False, "e2m1", "all"])
def test_kernel_midpoint_block_scale_rounds_to_even(software, monkeypatch):
    from executorch.backends.cuda.triton.kernels import nvfp4_quantized_gemm as k

    if software:
        monkeypatch.setattr(k, "_has_native_fp4_conversion", lambda: False)
    if software == "all":
        monkeypatch.setattr(k, "_has_native_e4m3", lambda: False)
    if not software and not k._has_native_fp4_conversion():
        pytest.skip("the native quantizer needs native FP4")
    x, act = midpoint_block("cuda")
    q, s, _ = k.nvfp4_quantize_activation(x, act)
    assert s[0, 0].item() == 0x72
    assert (q[0, 0] & 15).item() == 7 and (q[0, 0] >> 4).item() == 6


@cuda
@pytest.mark.parametrize("software", [False, "e2m1", "all"])
@pytest.mark.parametrize("static", [None, 1.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_kernel_quantizes_wide_inputs_as_bf16(dtype, static, software, monkeypatch):
    from executorch.backends.cuda.triton.kernels import nvfp4_quantized_gemm as k

    if software:
        monkeypatch.setattr(k, "_has_native_fp4_conversion", lambda: False)
    if software == "all":
        monkeypatch.setattr(k, "_has_native_e4m3", lambda: False)
    if not software and not k._has_native_fp4_conversion():
        pytest.skip("the native quantizer needs native FP4")
    x = wide_rows(dtype, "cuda")
    scale = None if static is None else torch.tensor([[static]], device="cuda")
    q, s, g = k.nvfp4_quantize_activation(x, scale)
    assert (q[0, 0] >> 4).item() == 6 and (q[1, 0] >> 4).item() == 6 | 8
    for actual, expected in zip(
        (q, s, g), k.nvfp4_quantize_activation(x.bfloat16(), scale)
    ):
        assert torch.equal(actual, expected)
    # nvfp4_act_qdq keeps its output dtype (FP16 for FP16, BF16 for FP32)
    # and returns the values of the BF16 cast's quantization. Folded values
    # are rounded once to the output dtype, so an FP16 output keeps more
    # precision and rounds to the BF16 cast's output.
    out_dtype = torch.float16 if dtype == torch.float16 else torch.bfloat16
    for fold in (False, True):
        y, g2 = k.nvfp4_act_qdq(x, scale, fold)
        yb, gb = k.nvfp4_act_qdq(x.bfloat16(), scale, fold)
        assert y.dtype == out_dtype and torch.equal(g2, gb)
        assert torch.equal((y.bfloat16() if fold else y).float(), yb.float())
