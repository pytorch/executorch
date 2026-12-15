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
    shards,
    split_k_scale_accumulator,
    split_k_scale_case,
    static_scale as act_scale,
    weight,
)
from executorch.backends.cuda.triton.kernels import nvfp4_quantized_gemm as kernels
from executorch.backends.cuda.triton.kernels.nvfp4_quantized_gemm import (
    _has_native_fp4_conversion,
    nvfp4_nvfp4_gemm,
    nvfp4_quantize_activation,
    SPLIT_K_CANDIDATES,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)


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


@pytest.mark.parametrize("split_k", [1, 2, 4, 8, 16, 32])
@pytest.mark.parametrize("mode", ["w4a4"])
def test_gemm_split_k(mode, split_k):
    if mode == "w4a4" and not _has_native_fp4_conversion():
        pytest.skip("native FP4 required")
    k = 4224 if split_k == 32 else 2176
    w = weight(97, k)
    x = torch.randn(17, k, device="cuda", dtype=torch.bfloat16)
    fn = nvfp4_nvfp4_gemm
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


@pytest.mark.parametrize("mode", ["w4a4"])
def test_split_workspace_exceeds_int32(mode):
    """Exercise a real-model workspace whose element offsets exceed 2**31."""
    import triton
    from executorch.backends.cuda.triton.kernels import nvfp4_quantized_gemm as kernels
    from torch._library.triton import set_wrap_triton_enabled

    if mode == "w4a4" and not _has_native_fp4_conversion():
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
        if mode == "w4a4":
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
        kernels._reduce_partials[(triton.cdiv(m * n, 256),)](
            partial, g, pts, y, m, n, split, mode == "w4a4", 256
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
