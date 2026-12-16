# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
import re

import pytest
import torch
import triton
from executorch.backends.cuda.autotune.launch_params import (
    autotune_launch_params,
    clear_launch_param_cache,
)
from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor
from executorch.backends.cuda.tests.nvfp4_test_utils import (
    dynamic_rows,
    folded_activations,
    overflow_case,
    shards,
    single_product_case,
    split_k_scale_accumulator,
    split_k_scale_case,
    static_scale as act_scale,
    sweep,
    weight,
)
from executorch.backends.cuda.triton.kernels import nvfp4_quantized_gemm as kernels
from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
    _has_native_e4m3,
    _has_native_fp4_conversion,
    nvfp4_bf16_decode,
    nvfp4_bf16_gemm,
    nvfp4_embedding,
    nvfp4_nvfp4_gemm,
    nvfp4_quantize_activation,
    SPLIT_K_CANDIDATES,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)


@pytest.fixture(autouse=True)
def default_policy(monkeypatch):
    monkeypatch.delenv("ET_CUDA_NVFP4_PREFILL_OUTPUT", raising=False)


@pytest.mark.parametrize(
    "m,n,k", [(1, 71, 192), (2, 97, 80), (4, 65, 256), (16, 71, 192), (37, 97, 80)]
)
def test_w4a16(m, n, k):
    w = weight(n, k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    expected = (x.float() @ w.dequantize().float().T).to(x.dtype)
    actual = (
        nvfp4_bf16_decode(x, w.qdata, w.scale, w.per_tensor_scale, split_k=4)
        if m <= 4
        else nvfp4_bf16_gemm(x, w.qdata, w.scale, w.per_tensor_scale)
    )
    torch.testing.assert_close(actual, expected, rtol=0.015, atol=0.015)


def use_quantizer(monkeypatch, software):
    # Native E2M1 encoding needs SM120 and native E4M3 SM89; "e2m1" forces the
    # software E2M1 rounding, "all" also the software E4M3 encode and decode.
    if software:
        monkeypatch.setattr(kernels, "_has_native_fp4_conversion", lambda: False)
    if software == "all":
        monkeypatch.setattr(kernels, "_has_native_e4m3", lambda: False)
    if not software and not _has_native_fp4_conversion():
        pytest.skip("the native quantizer needs native FP4")


@pytest.mark.parametrize("software", [False, "e2m1", "all"])
@pytest.mark.parametrize("static", [None, 0.001])
def test_activation_reference(static, software, monkeypatch):
    from executorch.backends.cuda.nvfp4_tensor import (
        nvfp4_quantize_activation_reference,
    )

    use_quantizer(monkeypatch, software)
    torch.manual_seed(123)
    x = torch.randn(7, 192, device="cuda", dtype=torch.bfloat16)
    x[0] = 0
    x[1, ::3] = -0.0
    q, s, g = nvfp4_quantize_activation(x, act_scale(static))
    one = torch.ones(7, device="cuda")
    gs = (
        one / torch.full_like(one, static)
        if static
        else (one / x.float().abs().amax(1).clamp_min(1e-12)) * 2688.0
    )
    assert torch.equal(g, one / gs)
    if static:
        assert (s == 0x7E).any()
    # The zero row has zero block scales and +0 codes.
    assert (s[0] == 0).all() and (q[0] == 0).all()
    for actual, expected in zip(
        (q, s, g), nvfp4_quantize_activation_reference(x, act_scale(static))
    ):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("software", [False, "e2m1", "all"])
def test_activation_block_scale_tie(software, training, monkeypatch):
    # 3.125 * float32(1/6) * 768 is 400.00003 -> 416 (0x7D), the default
    # (fake-quant reference) order; (3.125 * 768) * float32(1/6) is 400
    # exactly, an E4M3 tie that rounds to even, 384 (0x7C), the training
    # convention. 1 / float32(1/768) is exactly 768.
    use_quantizer(monkeypatch, software)
    monkeypatch.setattr(kernels, "nvfp4_training_scale_convention", lambda: training)
    x = torch.full((1, 32), 0.5, device="cuda", dtype=torch.bfloat16)
    x[0, 0] = 3.125
    static = act_scale(1 / 768)
    q, s, g = nvfp4_quantize_activation(x, static)
    assert s[0, 0].item() == (0x7C if training else 0x7D)
    # 3.125 * 768 / 384 = 6.25 saturates to 6 (code 7), 0.5 * 2 = 1 (code 2);
    # 3.125 * 768 / 416 = 5.77 -> 6, 0.5 * 768 / 416 = 0.92 -> 1 (code 2).
    assert (q[0, 0] & 15).item() == 7 and (q[0, 0] >> 4).item() == 2
    assert g.item() == torch.tensor(1 / 768).item()


@pytest.mark.parametrize("software", [False, "e2m1", "all"])
def test_activation_rounding_boundaries(software, monkeypatch):
    use_quantizer(monkeypatch, software)
    # Every E2M1 midpoint, both signs; exact global/block scales make the
    # expected ties independent of floating-point scale calculation.
    positive = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0]
    x = torch.tensor(
        [positive + [-v for v in positive], [0.0, -0.0] * 8],
        device="cuda",
        dtype=torch.bfloat16,
    )
    q, s, g = nvfp4_quantize_activation(x, act_scale(1.0))
    actual = torch.stack((q & 15, q >> 4), dim=-1).reshape(2, 16)
    expected = torch.tensor(
        # A zero block has a zero scale: +0 codes for -0 too, as the reference.
        [[0, 2, 2, 4, 4, 6, 6, 7, 8, 10, 10, 12, 12, 14, 14, 15], [0] * 16],
        device="cuda",
        dtype=torch.uint8,
    )
    assert torch.equal(actual, expected)
    assert torch.equal(s, torch.tensor([[56], [0]], device="cuda", dtype=torch.uint8))
    torch.testing.assert_close(g, torch.ones_like(g), rtol=0, atol=0)


def test_fused_and_software_quantizers_match(monkeypatch):
    if not _has_native_fp4_conversion():
        pytest.skip("the fused quantizer needs native FP4")
    torch.manual_seed(7)
    x = torch.randn(9, 320, device="cuda", dtype=torch.bfloat16)
    x[0] = 0
    x[1, ::2] = -0.0
    x[2, :16] = 1e-30
    for static in (None, act_scale(0.002)):
        fused = nvfp4_quantize_activation(x, static)
        with monkeypatch.context() as patch:
            patch.setattr(kernels, "_has_native_fp4_conversion", lambda: False)
            patch.setattr(kernels, "_has_native_e4m3", lambda: False)
            software = nvfp4_quantize_activation(x, static)
        for a, b in zip(fused, software):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.parametrize("m,n,k", [(1, 71, 192), (16, 97, 80), (37, 65, 256)])
def test_native_w4a4(m, n, k):
    if not _has_native_fp4_conversion():
        pytest.skip("native FP4 required")
    w = weight(n, k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    q, s, g = nvfp4_quantize_activation(x)
    aw = CudaNVFP4Tensor(q, s, torch.ones((), device="cuda"), orig_dtype=torch.float32)
    expected = ((aw.dequantize() * g[:, None]) @ w.dequantize(torch.float32).T).to(
        x.dtype
    )
    actual = nvfp4_nvfp4_gemm(x, w.qdata, w.scale, w.per_tensor_scale)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)


def w4a4_reference(x, w, static_scale=None):
    q, s, g = nvfp4_quantize_activation(x, static_scale)
    one = torch.ones(1, device="cuda")
    a = CudaNVFP4Tensor(q, s, one, orig_dtype=torch.float32).dequantize()
    return (a * g[:, None]) @ w.dequantize(torch.float32).T


@pytest.mark.parametrize("split_k", [1, 4])
@pytest.mark.parametrize("static", [None, 0.002])
def test_w4a4_row_scale_static_scale_and_output_dtype(static, split_k):
    if not _has_native_fp4_conversion():
        pytest.skip("native FP4 required")
    # Fused shards keep one global scale per output row.
    w = CudaNVFP4Tensor.fuse_along_output(shards(512, device="cuda"))
    assert w.per_tensor_scale.numel() == w.shape[0]
    x = torch.randn(17, 512, device="cuda", dtype=torch.bfloat16)
    static_scale = act_scale(static)
    actual = nvfp4_nvfp4_gemm(
        x,
        w.qdata,
        w.scale,
        w.per_tensor_scale,
        static_scale,
        split_k=split_k,
        output_dtype=torch.float32,
    )
    assert actual.dtype == torch.float32
    expected = w4a4_reference(x, w, static_scale)
    torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.01)


def test_w4a4_autotuned_split_k():
    if not _has_native_fp4_conversion():
        pytest.skip("native FP4 required")
    w = weight(97, 2176)
    x = torch.randn(17, 2176, device="cuda", dtype=torch.bfloat16)
    clear_launch_param_cache()
    with autotune_launch_params() as stats:
        actual = nvfp4_nvfp4_gemm(x, w.qdata, w.scale, w.per_tensor_scale)
    picks = [pick for pick in stats.picks if pick.param == "split_k"]
    assert len(picks) == 1 and len(picks[0].times_us) > 1
    expected = nvfp4_nvfp4_gemm(x, w.qdata, w.scale, w.per_tensor_scale, split_k=1)
    torch.testing.assert_close(actual, expected, rtol=0.025, atol=0.02)


def test_static_scales_share_one_tuning():
    # Per-layer calibrated scales must not make each layer its own launch
    # tuning or Triton autotune key (the Inductor test below counts kernels).
    if not _has_native_fp4_conversion():
        pytest.skip("native FP4 required")
    w = weight(97, 2176)
    x = torch.randn(23, 2176, device="cuda", dtype=torch.bfloat16)
    clear_launch_param_cache()
    tuned = set(kernels._fused_activation.cache)
    with autotune_launch_params() as stats:
        for value in (0.002, 0.003):
            nvfp4_nvfp4_gemm(x, w.qdata, w.scale, w.per_tensor_scale, act_scale(value))
    assert (stats.measured, stats.cache_hits) == (1, 1)
    # At most one new key: an earlier run in this process may have tuned it.
    assert len(set(kernels._fused_activation.cache) - tuned) <= 1


def test_static_scales_share_one_inductor_kernel():
    from torch._inductor.utils import run_and_get_code

    def quantize(x, a, b):
        return (*nvfp4_quantize_activation(x, a), *nvfp4_quantize_activation(x, b))

    x = torch.randn(5, 192, device="cuda", dtype=torch.bfloat16)
    scales = act_scale(0.002), act_scale(0.003)
    compiled, code = run_and_get_code(
        torch.compile(quantize, fullgraph=True), x, *scales
    )
    names = set(re.findall(r"\b_fused_activation_\d+\b", code[0]))
    assert len(names) == 1, names
    for actual, expected in zip(compiled, quantize(x, *scales)):
        assert torch.equal(actual, expected)


def test_w4a4_unbounded_dynamic_m_tunes_only_split_1():
    if not _has_native_fp4_conversion():
        pytest.skip("native FP4 required")
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    w = weight(97, 2176)
    clear_launch_param_cache()
    mode = FakeTensorMode(shape_env=ShapeEnv())
    x = torch.randn(17, 2176, device="cuda", dtype=torch.bfloat16)
    x = dynamic_rows(mode, x, None)
    args = [mode.from_tensor(t) for t in (w.qdata, w.scale, w.per_tensor_scale)]
    with mode, autotune_launch_params() as stats:
        nvfp4_nvfp4_gemm(x, *args)
    (pick,) = [pick for pick in stats.picks if pick.param == "split_k"]
    assert pick.choice == 1 and set(pick.times_us) == {1}


def test_embedding_bias_dispatch(monkeypatch):
    import executorch.backends.cuda.quantize_op_dispatch  # noqa: F401

    w = weight(97, 192)
    ids = torch.tensor([[1, 3, 2, 1], [96, 0, 51, 72]], device="cuda")
    expected = w.dequantize()[ids]
    for actual in (
        torch.nn.functional.embedding(ids, w),
        torch.ops.aten.embedding.default(w, ids),
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    w = w.with_act_dtype("bf16")
    x = torch.randn(2, 3, 192, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(97, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(
        torch.nn.functional.linear(x, w, bias),
        torch.nn.functional.linear(x, w.dequantize(), bias),
        rtol=0.03,
        atol=0.02,
    )


def test_fp32_prefill_output_policy(monkeypatch):
    import executorch.backends.cuda.quantize_op_dispatch  # noqa: F401

    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_OUTPUT", "fp32")
    w = weight(97, 192).with_act_dtype("bf16")
    for dtype in (torch.bfloat16, torch.float32):
        x = torch.randn(17, 192, device="cuda", dtype=dtype)
        out = torch.nn.functional.linear(x, w)
        assert out.dtype == torch.float32
        mma = x.bfloat16().float() @ w.dequantize().float().T
        torch.testing.assert_close(out, mma, rtol=0.01, atol=0.01)
    # Decode (M statically <= 4) keeps the activation dtype.
    x = torch.randn(2, 192, device="cuda", dtype=torch.bfloat16)
    assert torch.nn.functional.linear(x, w).dtype == torch.bfloat16


@pytest.mark.parametrize("output", ["input", "fp32"])
@pytest.mark.parametrize("rows", [1, 3, 5, 64, 200])
def test_fp32_input_of_bf16_weight_keeps_fp32_result_bits(rows, output, monkeypatch):
    # [1, 2**-8] and the weights (1, 1) are exact in BF16, so the BF16
    # operands lose nothing; only a BF16 store would round 1 + 2**-8 to 1.
    import executorch.backends.cuda.quantize_op_dispatch  # noqa: F401

    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_OUTPUT", output)
    q = torch.zeros(16, 96, device="cuda", dtype=torch.uint8)
    q[0, 0] = 0x22
    s = torch.full((16, 12), 0x38, device="cuda", dtype=torch.uint8)
    w = CudaNVFP4Tensor(q, s, torch.ones(1, device="cuda"), act_dtype="bf16")
    x = torch.zeros(rows, 192, device="cuda")
    x[:, 0], x[:, 1] = 1, 2**-8
    out = torch.nn.functional.linear(x, w)
    assert out.dtype == torch.float32
    assert out[:, 0].tolist() == [1.00390625] * rows
    assert out[:, 1:].abs().max().item() == 0


@pytest.mark.parametrize("split_k", sweep([1, 2, 4, 8, 16, 32], [4, 32]))
@pytest.mark.parametrize("mode", ["nvfp4", "bf16"])
def test_gemm_split_k(mode, split_k):
    k = 4224 if split_k == 32 else 2176
    w = weight(97, k)
    x = torch.randn(17, k, device="cuda", dtype=torch.bfloat16)
    fn = nvfp4_nvfp4_gemm if mode == "nvfp4" else nvfp4_bf16_gemm
    expected = fn(x, w.qdata, w.scale, w.per_tensor_scale, split_k=1)
    actual = fn(x, w.qdata, w.scale, w.per_tensor_scale, split_k=split_k)
    torch.testing.assert_close(actual, expected, rtol=0.025, atol=0.02)


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("k", [256, 4096])
def test_w4a4_split_k_scale_order(k, wide):
    # Unsplit and split-K launches must scale the accumulator alike, or the
    # split count autotuning picks changes the output.
    if not _has_native_fp4_conversion():
        pytest.skip("native FP4 required")
    x, w, static = split_k_scale_case(k, wide)
    acc, g, pts = split_k_scale_accumulator(x, w, static)
    expected = (acc * (g * pts)).to(torch.bfloat16)
    assert torch.isfinite(expected).all()
    if wide:
        assert torch.isinf(acc * g * pts).all()
    else:
        assert not torch.equal((acc * g * pts).to(torch.bfloat16), expected)
    for split in SPLIT_K_CANDIDATES:
        if split <= triton.cdiv(k, 128):
            actual = nvfp4_nvfp4_gemm(
                x, w.qdata, w.scale, w.per_tensor_scale, static, split_k=split
            )
            assert torch.equal(actual, expected), split


@pytest.mark.parametrize("m", sweep([1, 2, 4], [1, 4]))
@pytest.mark.parametrize("split_k", sweep([1, 2, 4, 8, 16, 32], [1, 8]))
def test_gemv_split_k(m, split_k):
    w = weight(71, 2176)
    w = CudaNVFP4Tensor(w.qdata, w.scale, torch.tensor([0.37], device="cuda"))
    x = torch.randn(m, 2176, device="cuda", dtype=torch.bfloat16)
    expected = (x.float() @ w.dequantize().float().T).to(x.dtype)
    actual = nvfp4_bf16_decode(x, w.qdata, w.scale, w.per_tensor_scale, split_k=split_k)
    torch.testing.assert_close(actual, expected, rtol=0.015, atol=0.015)


def skip_unbuilt_variant(native, native_e4m3):
    """The launchers build NATIVE_E4M3 from the device: native E4M3 on SM89+,
    the software decode below (selectable anywhere); native FP4 implies both."""
    if native and not _has_native_fp4_conversion():
        pytest.skip("native FP4 required")
    if native_e4m3 and not _has_native_e4m3():
        pytest.skip("native E4M3 (SM89+) required")
    if native and not native_e4m3:
        pytest.skip("native FP4 always builds the native E4M3 decode")


def pinned_weight(row_pts, unit_scale):
    if row_pts:
        return CudaNVFP4Tensor.fuse_along_output(shards(512, device="cuda"))
    w = weight(97, 512)
    pts = torch.ones(1, device="cuda") if unit_scale else w.per_tensor_scale
    return CudaNVFP4Tensor(w.qdata, w.scale, pts)


def one_hot(w, m):
    """``m`` one-hot BF16 rows and the expected output: column j of row i is
    ``w.dequantize()[j, col_i]`` exactly (one nonzero product per dot)."""
    k = w.shape[1]
    cols = torch.randperm(k, generator=torch.Generator().manual_seed(m))[:m]
    x = torch.zeros(m, k, device="cuda", dtype=torch.bfloat16)
    x[torch.arange(m), cols.cuda()] = 1
    return x, w.dequantize(torch.bfloat16)[:, cols.cuda()].T.contiguous()


def lm_head_coefficient():
    """``lm_head.weight[1, 65]`` of nvidia/Muse-Glimmer-30B-NVFP4: E2M1 6 x
    E4M3 0x54 (12) x global scale 0.0014139811974018812. Decoded as value x
    (block scale x global scale), as ``dequantize()`` and the vLLM/SGLang
    decoders do, it is BF16 0.1015625; (value x block scale) x global scale
    gives 0.10205078125. Returns the weight and a one-hot activation for it."""
    q = torch.zeros(4, 256, device="cuda", dtype=torch.uint8)
    q[1, 32] = 0x70
    s = torch.full((4, 32), 0x54, device="cuda", dtype=torch.uint8)
    w = CudaNVFP4Tensor(q, s, torch.tensor([0.0014139811974018812], device="cuda"))
    x = torch.zeros(1, 512, device="cuda", dtype=torch.bfloat16)
    x[0, 65] = 1
    return w, x


def test_lm_head_coefficient_decodes_like_dequantize():
    w, x = lm_head_coefficient()
    assert w.dequantize(torch.bfloat16)[1, 65].item() == 0.1015625
    expected = torch.tensor([[0.0, 0.1015625, 0.0, 0.0]], device="cuda")
    for split in (1, 2, 4):
        for launch in (nvfp4_bf16_decode, nvfp4_bf16_gemm):
            actual = launch(x, w.qdata, w.scale, w.per_tensor_scale, split_k=split)
            assert torch.equal(actual.float(), expected), (launch, split)
    ids = torch.tensor([1], device="cuda")
    row = nvfp4_embedding(ids, w.qdata, w.scale, w.per_tensor_scale, torch.bfloat16)
    assert row[0, 65].item() == 0.1015625


def divisor_case():
    """Two one-hot weight rows, each with its own global scale gs, whose block
    factor rounds differently as ``e4m3 / gs`` and as ``e4m3 * (1 / gs)``:
    E2M1 1 at block scale byte 0x05 with gs bits 0x45E2ECDA (BF16 0x35B4
    divided, 0x35B5 multiplied), and at byte 0x54 with gs bits 0x4501B04C.
    ``per_tensor_scale`` is ``1 / gs``, the multiplier the ops use without
    ``global_scale``. Returns the weight and one-hot activations selecting
    each row's nonzero column."""
    gs = torch.tensor([0x45E2ECDA, 0x4501B04C], dtype=torch.int32)
    gs = gs.view(torch.float32).cuda()
    q = torch.zeros(2, 256, device="cuda", dtype=torch.uint8)
    s = torch.full((2, 32), 0x38, device="cuda", dtype=torch.uint8)
    q[0, 32], s[0, 4] = 0x02, 0x05  # column 64
    q[1, 104], s[1, 13] = 0x20, 0x54  # column 209
    w = CudaNVFP4Tensor(q, s, torch.ones_like(gs) / gs, global_scale=gs)
    x = torch.zeros(2, 512, device="cuda", dtype=torch.bfloat16)
    x[0, 64] = x[1, 209] = 1
    return w, x


def test_global_scale_divisor_decodes_like_dequantize():
    w, x = divisor_case()
    divided = w.dequantize(torch.bfloat16)
    one = CudaNVFP4Tensor(w.qdata, w.scale, w.per_tensor_scale)
    multiplied = one.dequantize(torch.bfloat16)
    assert divided[0, 64].view(torch.int16).item() == 0x35B4
    assert multiplied[0, 64].view(torch.int16).item() == 0x35B5
    assert divided[1, 209] != multiplied[1, 209]
    expected = x.float() @ divided.float().T
    gs = w.global_scale
    for split in (1, 2, 4):
        for launch in (nvfp4_bf16_decode, nvfp4_bf16_gemm):
            actual = launch(
                x, w.qdata, w.scale, w.per_tensor_scale, split_k=split, global_scale=gs
            )
            assert torch.equal(actual.float(), expected), (launch, split)
    ids = torch.tensor([0, 1], device="cuda")
    rows = nvfp4_embedding(
        ids, w.qdata, w.scale, w.per_tensor_scale, torch.bfloat16, global_scale=gs
    )
    assert torch.equal(rows.view(torch.int16), divided.view(torch.int16))


@pytest.mark.parametrize("case", [single_product_case, overflow_case])
@pytest.mark.parametrize("split", [1, 2])
@pytest.mark.parametrize("decode", [False, True])
def test_emulated_nvfp4_folds_the_row_scale_into_the_activations(
    decode, split, case, monkeypatch
):
    # Bit for bit F.linear on independently materialized BF16 operands: the
    # folded reference activations and dequantize()'s BF16 weights.
    monkeypatch.setattr(kernels, "_has_native_fp4_conversion", lambda: False)
    w, x, value = case(1 if decode else 5)
    op = kernels.nvfp4_nvfp4_decode if decode else nvfp4_nvfp4_gemm
    actual = op(
        x,
        w.qdata,
        w.scale,
        w.per_tensor_scale,
        split_k=split,
        global_scale=w.global_scale,
    )
    expected = torch.nn.functional.linear(
        folded_activations(x), w.dequantize(torch.bfloat16)
    )
    assert torch.equal(actual, expected)
    assert (actual[:, 0] == value).all()


def launch_pinned_gemv(x, w, native, half2, row_pts, unit_scale, split, native_e4m3):
    m, n, k = x.shape[0], w.shape[0], w.shape[1]
    y = torch.empty((m, n), device="cuda", dtype=x.dtype)
    partial = (
        torch.empty((split, m, n), device="cuda", dtype=torch.float32)
        if split > 1
        else y
    )
    kernels._gemv.fn[(triton.cdiv(n, 16), m, split)](
        x,
        w.qdata,
        w.scale,
        w.per_tensor_scale,
        w.per_tensor_scale,
        partial,
        m,
        n,
        k,
        split,
        BN=16,
        BK=256,
        NATIVE=native,
        NATIVE_E4M3=native_e4m3,
        HALF2=half2,
        ROW_PTS=row_pts,
        UNIT_SCALE=unit_scale,
        num_warps=4,
    )
    if split > 1:
        kernels._reduce_partials[(triton.cdiv(m * n, 256),)](
            partial, partial, partial, y, m, n, split, 0, 256, ROW_PTS=False
        )
    return y


# The autotuner picks the decode variant by timing; pin each one here.
@pytest.mark.parametrize("unit_scale", [False, True])
@pytest.mark.parametrize("row_pts", [False, True])
@pytest.mark.parametrize("native_e4m3", [False, True])
@pytest.mark.parametrize("native,half2", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("split", [1, 2])
def test_pinned_gemv_variants(native, half2, row_pts, unit_scale, split, native_e4m3):
    skip_unbuilt_variant(native, native_e4m3)
    if unit_scale and row_pts:
        pytest.skip("unit_scale requires a scalar global scale")
    w = pinned_weight(row_pts, unit_scale)
    # K = 512 with BK = 256 gives both splits real work.
    variant = (native, half2, row_pts, unit_scale, split, native_e4m3)
    x = torch.randn(3, w.shape[1], device="cuda", dtype=torch.bfloat16)
    expected = (x.float() @ w.dequantize().float().T).to(x.dtype)
    actual = launch_pinned_gemv(x, w, *variant)
    torch.testing.assert_close(actual, expected, rtol=0.015, atol=0.015)
    x, expected = one_hot(w, 3)
    assert torch.equal(launch_pinned_gemv(x, w, *variant), expected)


def launch_pinned_w4a16(x, w, native, row_pts, split, native_e4m3):
    m, n, k = x.shape[0], w.shape[0], w.shape[1]
    y = torch.empty((m, n), device="cuda", dtype=x.dtype)
    partial = (
        torch.empty((split, m, n), device="cuda", dtype=torch.float32)
        if split > 1
        else y
    )
    kernels._w4a16.fn[(triton.cdiv(m, 32) * triton.cdiv(n, 32), split)](
        x,
        w.qdata,
        w.scale,
        w.per_tensor_scale,
        w.per_tensor_scale,
        partial,
        m,
        n,
        k,
        split,
        BM=32,
        BN=32,
        BK=128,
        GROUP_M=1,
        NATIVE=native,
        NATIVE_E4M3=native_e4m3,
        ROW_PTS=row_pts,
        num_warps=4,
    )
    if split > 1:
        kernels._reduce_partials[(triton.cdiv(m * n, 256),)](
            partial, w.per_tensor_scale, w.per_tensor_scale, y, m, n, split, 0, 256
        )
    return y


@pytest.mark.parametrize("split", [1, 2])
@pytest.mark.parametrize("row_pts", [False, True])
@pytest.mark.parametrize("native_e4m3", [False, True])
@pytest.mark.parametrize("native", [False, True])
def test_pinned_w4a16_variants(native, row_pts, native_e4m3, split):
    skip_unbuilt_variant(native, native_e4m3)
    w = pinned_weight(row_pts, False)
    variant = (native, row_pts, split, native_e4m3)
    x = torch.randn(37, w.shape[1], device="cuda", dtype=torch.bfloat16)
    expected = (x.float() @ w.dequantize().float().T).to(x.dtype)
    actual = launch_pinned_w4a16(x, w, *variant)
    torch.testing.assert_close(actual, expected, rtol=0.015, atol=0.015)
    x, expected = one_hot(w, 37)
    assert torch.equal(launch_pinned_w4a16(x, w, *variant), expected)


@pytest.mark.parametrize("split_k", [1, 2])
@pytest.mark.parametrize("m", [1, 4, 37])
def test_row_global_scale(m, split_k):
    # Fused projections keep one global scale per output row.
    w = CudaNVFP4Tensor.fuse_along_output(shards(192, device="cuda"))
    assert w.per_tensor_scale.numel() == w.shape[0]
    x = torch.randn(m, 192, device="cuda", dtype=torch.bfloat16)
    expected = (x.float() @ w.dequantize().float().T).to(x.dtype)
    launch = nvfp4_bf16_decode if m <= 4 else nvfp4_bf16_gemm
    actual = launch(x, w.qdata, w.scale, w.per_tensor_scale, split_k=split_k)
    torch.testing.assert_close(actual, expected, rtol=0.015, atol=0.015)


@pytest.mark.parametrize("split_k", [1, 4])
@pytest.mark.parametrize("unit_scale", [False, True])
def test_gemv_unit_scale(unit_scale, split_k):
    w = weight(71, 192)
    w = CudaNVFP4Tensor(
        w.qdata, w.scale, torch.ones(1, device="cuda"), unit_scale=unit_scale
    )
    x = torch.randn(2, 192, device="cuda", dtype=torch.bfloat16)
    expected = (x.float() @ w.dequantize().float().T).to(x.dtype)
    actual = nvfp4_bf16_decode(
        x,
        w.qdata,
        w.scale,
        w.per_tensor_scale,
        split_k=split_k,
        unit_scale=unit_scale,
    )
    torch.testing.assert_close(actual, expected, rtol=0.015, atol=0.015)


@pytest.mark.parametrize("mode", ["nvfp4", "bf16"])
def test_split_workspace_exceeds_int32(mode):
    """Exercise a real-model workspace whose element offsets exceed 2**31."""
    from torch._library.triton import set_wrap_triton_enabled

    if mode == "nvfp4" and not _has_native_fp4_conversion():
        pytest.skip("native FP4 required")
    if torch.cuda.mem_get_info()[0] < 13 * 1024**3:
        pytest.skip("Large split workspace needs 13 GiB of free VRAM")
    m, n, k, split = 4096, 39936, 2048, 16
    x = torch.full((m, k), 0.5, device="cuda", dtype=torch.bfloat16)
    q = torch.full((n, k // 2), 0x11, device="cuda", dtype=torch.uint8)
    s = torch.full((n, k // 16), 56, device="cuda", dtype=torch.uint8)
    pts = torch.ones(1, device="cuda")
    partial = torch.empty((split, m, n), device="cuda", dtype=torch.float32)
    y = torch.empty((m, n), device="cuda", dtype=x.dtype)
    with set_wrap_triton_enabled(False):
        if mode == "nvfp4":
            a, sa, g = kernels.nvfp4_quantize_activation(x)
            kernels._w4a4.fn[(triton.cdiv(m, 64) * triton.cdiv(n, 128), split)](
                a,
                sa,
                g,
                q,
                s,
                pts,
                partial,
                m,
                n,
                k,
                split,
                BM=64,
                BN=128,
                BK=128,
                GROUP_M=1,
                num_warps=4,
                num_stages=3,
            )
        else:
            g = pts
            kernels._w4a16.fn[(triton.cdiv(m, 64) * triton.cdiv(n, 64), split)](
                x,
                q,
                s,
                pts,
                pts,
                partial,
                m,
                n,
                k,
                split,
                BM=64,
                BN=64,
                BK=64,
                GROUP_M=1,
                NATIVE=_has_native_fp4_conversion(),
                NATIVE_E4M3=_has_native_e4m3(),
                num_warps=4,
                num_stages=3,
            )
        kernels._reduce_partials[(triton.cdiv(m * n, 256),)](
            partial, g, pts, y, m, n, split, 2 if mode == "nvfp4" else 0, 256
        )
        torch.cuda.synchronize()
        assert bool((y == 512).all())


@pytest.mark.parametrize("software", [False, "e2m1", "all"])
@pytest.mark.parametrize("static", [None, 0.001])
def test_qdq_and_torch_reference_match_the_quantizer(static, software, monkeypatch):
    from executorch.backends.cuda.nvfp4_tensor import (
        CudaNVFP4Tensor,
        nvfp4_quantize_activation_reference,
    )

    use_quantizer(monkeypatch, software)
    torch.manual_seed(5)
    x = torch.randn(6, 256, device="cuda", dtype=torch.bfloat16)
    x[0] = 0
    x[1, ::3] = -0.0
    x[2, 5] = float("nan")
    x[3, :16] = float("nan")
    static = act_scale(static)
    q, s, g = nvfp4_quantize_activation(x, static)
    assert torch.equal(s[3, 0], torch.tensor(0, dtype=torch.uint8, device="cuda"))
    reference = nvfp4_quantize_activation_reference(x, static)
    for actual, expected in zip((q, s, g), reference):
        assert torch.equal(actual, expected)
    y, qdq_g = kernels.nvfp4_act_qdq(x, static)
    assert y.dtype == torch.bfloat16 and torch.equal(qdq_g, g)
    one = torch.ones(1, device="cuda")
    values = CudaNVFP4Tensor(q, s, one, orig_dtype=torch.float32).dequantize()
    assert torch.equal(y.float().view(torch.int32), values.view(torch.int32))


@pytest.mark.parametrize("software", [False, "e2m1", "all"])
def test_quantizer_infinities(software, monkeypatch):
    """An Inf block's scale saturates (0x7E) and Inf rounds to code 7 / 15,
    static or dynamic: the dynamic row amax counts an Inf as FLT_MAX, as the
    reference's nan_to_num, so the row's finite blocks get zero scales and
    +0 codes."""
    from executorch.backends.cuda.nvfp4_tensor import (
        nvfp4_quantize_activation_reference,
    )

    use_quantizer(monkeypatch, software)
    x = torch.ones(2, 64, device="cuda", dtype=torch.bfloat16)
    x[:, 3] = float("inf")
    x[:, 20] = -float("inf")
    for static in (act_scale(0.001), None):
        q, s, g = nvfp4_quantize_activation(x, static)
        reference = nvfp4_quantize_activation_reference(x, static)
        for actual, expected in zip((q, s, g), reference):
            assert torch.equal(actual, expected)
        codes = torch.stack((q & 15, q >> 4), dim=-1).reshape(2, 64)
        y, _ = kernels.nvfp4_act_qdq(x, static)
        assert (s[:, :2] == 0x7E).all()
        assert (codes[:, 3] == 7).all() and (codes[:, 20] == 15).all()
        assert y.isfinite().all() and g.isfinite().all()
        if static is None:
            assert (s[:, 2:] == 0).all()
            codes[:, 3] = 0
            codes[:, 20] = 0
            assert (codes == 0).all()


def test_embedding_non_contiguous_ids():
    w = weight(97, 192)
    ids = torch.tensor([[1, 3, 2, 1], [96, 0, 51, 72]], device="cuda").T
    torch.testing.assert_close(
        nvfp4_embedding(ids, w.qdata, w.scale, w.per_tensor_scale, w.dtype),
        w.dequantize()[ids],
        rtol=0,
        atol=0,
    )


def test_embedding_row_global_scale():
    w = CudaNVFP4Tensor.fuse_along_output(shards(192, device="cuda"))
    ids = torch.tensor([[0, 40, 96], [31, 50, 5]], device="cuda")
    torch.testing.assert_close(
        nvfp4_embedding(ids, w.qdata, w.scale, w.per_tensor_scale, torch.float32),
        w.dequantize(torch.float32)[ids],
        rtol=0,
        atol=0,
    )


def test_embedding_kernel_returns_zero_rows_for_invalid_ids():
    # Compiled graphs skip the host check; the kernel must not read past the table.
    w = weight(97, 192)
    ids = torch.tensor([3, -1, 97], device="cuda")
    out = torch.empty((3, 192), device="cuda", dtype=torch.float32)
    kernels._embedding[(3, 1)](
        ids,
        w.qdata,
        w.scale,
        w.per_tensor_scale,
        out,
        97,
        192,
        256,
        NATIVE_E4M3=_has_native_e4m3(),
    )
    torch.testing.assert_close(out[0], w.dequantize(torch.float32)[3], rtol=0, atol=0)
    assert not out[1:].any()


@pytest.mark.parametrize("bad", [-1, 97])
def test_embedding_rejects_out_of_range_ids(bad):
    w = weight(97, 192)
    ids = torch.tensor([0, bad], device="cuda")
    with pytest.raises(IndexError, match="out of range"):
        nvfp4_embedding(ids, w.qdata, w.scale, w.per_tensor_scale, w.dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_activation_dtypes(dtype):
    w = weight(97, 192)
    x = torch.randn(17, 192, device="cuda", dtype=dtype)
    args = (w.qdata, w.scale, w.per_tensor_scale)
    # The GEMV rounds weights to x.dtype; W4A16 computes FP32 inputs in BF16.
    gemv = nvfp4_bf16_decode(x[:2], *args)
    expected = x[:2].float() @ w.dequantize(dtype).float().T
    assert gemv.dtype == dtype
    torch.testing.assert_close(gemv.float(), expected, rtol=0.015, atol=0.015)
    w4a16 = nvfp4_bf16_gemm(x, *args)
    mma = torch.bfloat16 if dtype == torch.float32 else dtype
    expected = x.to(mma).float() @ w.dequantize(mma).float().T
    assert w4a16.dtype == dtype
    torch.testing.assert_close(w4a16.float(), expected, rtol=0.015, atol=0.015)


def test_w4a16_output_dtype():
    w = weight(97, 192)
    x = torch.randn(17, 192, device="cuda", dtype=torch.bfloat16)
    out = nvfp4_bf16_gemm(
        x, w.qdata, w.scale, w.per_tensor_scale, output_dtype=torch.float32
    )
    assert out.dtype == torch.float32
    expected = x.float() @ w.dequantize().float().T
    torch.testing.assert_close(out, expected, rtol=0.01, atol=0.01)


def test_gemv_autotuned_split_k():
    w = weight(71, 2176)
    x = torch.randn(2, 2176, device="cuda", dtype=torch.bfloat16)
    clear_launch_param_cache()
    with autotune_launch_params() as stats:
        actual = nvfp4_bf16_decode(x, w.qdata, w.scale, w.per_tensor_scale)
    (pick,) = [pick for pick in stats.picks if pick.param == "split_k"]
    assert len(pick.times_us) > 1
    expected = (x.float() @ w.dequantize().float().T).to(x.dtype)
    torch.testing.assert_close(actual, expected, rtol=0.015, atol=0.015)


def test_w4a16_output_offsets_exceed_int32():
    m, n, k = 32834, 65536, 64
    if torch.cuda.mem_get_info()[0] < 6 * 1024**3:
        pytest.skip("Needs 6 GiB of free VRAM")
    w = weight(n, k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    out = nvfp4_bf16_gemm(x, w.qdata, w.scale, w.per_tensor_scale, split_k=1)
    tail = nvfp4_bf16_gemm(x[-8:], w.qdata, w.scale, w.per_tensor_scale, split_k=1)
    torch.testing.assert_close(out[-8:], tail, rtol=0.01, atol=0.01)


@pytest.mark.parametrize("emulated", [False, True])
@pytest.mark.parametrize("static", [None, 0.002])
@pytest.mark.parametrize("m", [1, 3, 37])
def test_nvfp4_activation_ops_consume_the_quantized_activations(
    m, static, emulated, monkeypatch
):
    if emulated:
        monkeypatch.setattr(kernels, "_has_native_fp4_conversion", lambda: False)
    elif not _has_native_fp4_conversion():
        pytest.skip("native FP4 required")
    torch.manual_seed(m)
    w = weight(97, 256)
    x = torch.randn(m, 256, device="cuda", dtype=torch.bfloat16)
    x[0, :16] = 0
    static = act_scale(static)
    dense = w.dequantize(torch.bfloat16 if emulated else torch.float32)
    if emulated:
        # The fake-quantized reference: folded BF16 activations and weights.
        expected = folded_activations(x, static).double() @ dense.double().T
    else:
        y, g = kernels.nvfp4_act_qdq(x, static)
        expected = (y.double() @ dense.double().T) * g.double()[:, None]
    actual = (
        kernels.nvfp4_nvfp4_decode(x, w.qdata, w.scale, w.per_tensor_scale, static)
        if m <= 4
        else nvfp4_nvfp4_gemm(x, w.qdata, w.scale, w.per_tensor_scale, static)
    )
    assert actual.dtype == x.dtype
    torch.testing.assert_close(actual.double(), expected, rtol=0.008, atol=1e-3)
    raw = (x.double() @ dense.double().T).to(x.dtype)
    assert not torch.equal(actual, raw)


def test_embedding_kernel_invalid_ids_read_no_guard_rows():
    # Interior rows of a table with nonzero guard rows, into a NaN-filled
    # output: invalid ids write zero rows without reading past the view.
    w = weight(99, 192)
    ids = torch.tensor([3, -1, 97], device="cuda")
    out = torch.full((3, 192), float("nan"), device="cuda")
    kernels._embedding[(3, 1)](
        ids, w.qdata[1:-1], w.scale[1:-1], w.per_tensor_scale, out, 97, 192, 256
    )
    torch.testing.assert_close(out[0], w.dequantize(torch.float32)[4], rtol=0, atol=0)
    assert torch.equal(out[1:], torch.zeros_like(out[1:]))


def test_embedding_captured_invalid_ids_return_zero_rows():
    w = weight(97, 192)
    ids = torch.tensor([3, 0, 0], device="cuda")
    args = (w.qdata, w.scale, w.per_tensor_scale, torch.float32)
    nvfp4_embedding(ids, *args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = nvfp4_embedding(ids, *args)
    ids.copy_(torch.tensor([3, -1, 97]))
    out.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(out[0], w.dequantize(torch.float32)[3], rtol=0, atol=0)
    assert torch.equal(out[1:], torch.zeros_like(out[1:]))


def test_embedding_int32_ids():
    w = weight(97, 192)
    ids = torch.tensor([[0, 96], [51, 3]], device="cuda", dtype=torch.int32)
    torch.testing.assert_close(
        nvfp4_embedding(ids, w.qdata, w.scale, w.per_tensor_scale, w.dtype),
        w.dequantize()[ids.long()],
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("m", [1, 2, 4])
def test_w4a16_small_m(m):
    w = weight(71, 192)
    x = torch.randn(m, 192, device="cuda", dtype=torch.bfloat16)
    expected = x.float() @ w.dequantize().float().T
    actual = nvfp4_bf16_gemm(x, w.qdata, w.scale, w.per_tensor_scale)
    torch.testing.assert_close(actual.float(), expected, rtol=0.015, atol=0.015)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_partial_k_block_dtypes(dtype):
    # K = 592 leaves a partial block for every BK of 64 and above.
    w = weight(71, 592)
    x = torch.randn(17, 592, device="cuda", dtype=dtype)
    args = (w.qdata, w.scale, w.per_tensor_scale)
    gemv = nvfp4_bf16_decode(x[:3], *args)
    expected = x[:3].double() @ w.dequantize(dtype).double().T
    # FP32 GEMV math leaves only accumulation rounding.
    tol = 1e-4 if dtype == torch.float32 else 0.015
    torch.testing.assert_close(gemv.double(), expected, rtol=tol, atol=tol)
    mma = torch.bfloat16 if dtype == torch.float32 else dtype
    expected = x.to(mma).double() @ w.dequantize(mma).double().T
    w4a16 = nvfp4_bf16_gemm(x, *args)
    torch.testing.assert_close(w4a16.double(), expected, rtol=0.015, atol=0.015)


def test_weight_offsets_exceed_int32():
    # The last rows of a 2**31-byte packed weight decode as the same rows
    # packed alone.
    n, k = 2**26 + 32, 64
    if torch.cuda.mem_get_info()[0] < 12 * 1024**3:
        pytest.skip("Needs 12 GiB of free VRAM")
    w = weight(n, k)
    tail = (w.qdata[-32:], w.scale[-32:], w.per_tensor_scale)
    x = torch.randn(16, k, device="cuda", dtype=torch.bfloat16)
    args = (w.qdata, w.scale, w.per_tensor_scale)
    gemv = nvfp4_bf16_decode(x[:1], *args, split_k=1)[:, -32:]
    expected = nvfp4_bf16_decode(x[:1], *tail, split_k=1)
    torch.testing.assert_close(gemv, expected, rtol=0.01, atol=0.01)
    w4a16 = nvfp4_bf16_gemm(x, *args, split_k=1)[:, -32:]
    expected = nvfp4_bf16_gemm(x, *tail, split_k=1)
    torch.testing.assert_close(w4a16, expected, rtol=0.01, atol=0.01)
    ids = torch.tensor([n - 1], device="cuda")
    row = nvfp4_embedding(ids, *args, torch.float32)
    assert torch.equal(row, nvfp4_embedding(ids - n + 32, *tail, torch.float32))
