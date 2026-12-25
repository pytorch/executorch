# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from unittest import mock

import pytest
import torch
import triton
import triton.language as tl

from executorch.backends.cuda.autotune.launch_params import InvalidLaunchParam
from executorch.backends.cuda.tests.nvfp4_test_utils import (
    dynamic_rows,
    fake_gpu,
    ROCM_CAPABILITIES,
)
from executorch.backends.cuda.triton.kernels import (
    nvfp4_gated_gemm,
    nvfp4_kv,
    nvfp4_quantized_gemm as kernels,
    nvfp4_small_m_gemm,
)


@pytest.mark.parametrize("k", [1, 15, 17, 31, 33, 49])
def test_activation_rejects_partial_k16_group(k):
    x = torch.empty((2, k), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="K must be divisible by 16"):
        kernels.nvfp4_quantize_activation(x)


@pytest.mark.parametrize(
    "op", [kernels.nvfp4_nvfp4_gemm, kernels.nvfp4_bf16_gemm, kernels.nvfp4_bf16_decode]
)
@pytest.mark.parametrize(
    "invalid",
    [
        "k_mismatch",
        "scale_k",
        "scale_rows",
        "strided",
        "pts_len",
        "pts_dtype",
        "pts_strided",
        "x_3d",
        "x_int32",
        "x_device",
        "scale_device",
    ],
)
def test_rejects_malformed_operands(invalid, op):
    x = torch.empty((2, 64), dtype=torch.bfloat16)
    q = torch.empty((3, 32), dtype=torch.uint8)
    s = torch.empty((3, 4), dtype=torch.uint8)
    pts = torch.ones(1)
    if invalid == "k_mismatch":
        q = torch.empty((3, 16), dtype=torch.uint8)
        s = torch.empty((3, 2), dtype=torch.uint8)
    elif invalid == "scale_k":
        s = torch.empty((3, 2), dtype=torch.uint8)
    elif invalid == "scale_rows":
        s = torch.empty((2, 4), dtype=torch.uint8)
    elif invalid == "strided":
        x = torch.empty((64, 2), dtype=torch.bfloat16).t()
    elif invalid == "pts_len":
        pts = torch.ones(2)
    elif invalid == "pts_dtype":
        pts = torch.ones(1, dtype=torch.bfloat16)
    elif invalid == "x_3d":
        x = torch.empty((2, 1, 64), dtype=torch.bfloat16)
    elif invalid == "x_int32":
        x = torch.empty((2, 64), dtype=torch.int32)
    elif invalid == "x_device":
        x = torch.empty((2, 64), dtype=torch.bfloat16, device="meta")
    elif invalid == "scale_device":
        s = torch.empty((3, 4), dtype=torch.uint8, device="meta")
    else:
        pts = torch.ones(1).expand(3)
    with pytest.raises(ValueError, match="NVFP4"):
        op(x, q, s, pts)


@pytest.mark.parametrize(
    "static",
    [
        torch.ones(2),
        torch.ones(1, dtype=torch.float64),
        torch.ones(1, device="meta"),
        torch.tensor([0.0]),
        torch.tensor([-1.0]),
        torch.tensor([float("inf")]),
        torch.tensor([float("nan")]),
    ],
)
def test_activation_rejects_invalid_static_scale(static):
    x = torch.empty((2, 64), dtype=torch.bfloat16)
    q = torch.empty((3, 32), dtype=torch.uint8)
    s = torch.empty((3, 4), dtype=torch.uint8)
    with pytest.raises(ValueError, match="static activation scale"):
        kernels.nvfp4_quantize_activation(x, static)
    with pytest.raises(ValueError, match="static activation scale"):
        kernels.nvfp4_nvfp4_gemm(x, q, s, torch.ones(1), static)


@pytest.mark.parametrize(
    "dtype", [torch.float8_e4m3fn, torch.float8_e5m2, torch.float64, torch.int32]
)
def test_activation_quantizers_accept_only_bf16_fp16_fp32(dtype):
    x = torch.zeros((2, 64), dtype=dtype)
    match = "BF16, FP16 or FP32" + (".*2688" if dtype.itemsize == 1 else "")
    with pytest.raises(ValueError, match=match):
        kernels.nvfp4_act_qdq(x)
    with pytest.raises(ValueError, match=match):
        kernels.nvfp4_quantize_activation(x)


def test_static_scale_values_are_not_read_without_data():
    # Fake and meta tensors carry no values, so even a zero scale passes.
    from torch._subclasses.fake_tensor import FakeTensorMode

    mode = FakeTensorMode()
    x = mode.from_tensor(torch.empty((2, 64), dtype=torch.bfloat16))
    static = mode.from_tensor(torch.zeros((1, 1)))
    with mode:
        kernels._check_static_scale(static, x)
    meta = torch.empty((2, 64), dtype=torch.bfloat16, device="meta")
    kernels._check_static_scale(torch.zeros((1, 1), device="meta"), meta)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_static_scale_values_are_not_read_during_graph_capture():
    x = torch.empty((2, 64), dtype=torch.bfloat16, device="cuda")
    static = torch.zeros((1, 1), device="cuda")
    with torch.cuda.graph(torch.cuda.CUDAGraph()):
        kernels._check_static_scale(static, x)


@pytest.mark.parametrize("invalid", ["float_ids", "device"])
def test_embedding_rejects_malformed_ids(invalid):
    q = torch.empty((5, 32), dtype=torch.uint8)
    s = torch.empty((5, 4), dtype=torch.uint8)
    ids = (
        torch.tensor([1.0])
        if invalid == "float_ids"
        else torch.tensor([1], device="meta")
    )
    with pytest.raises(ValueError, match="NVFP4 embedding ids"):
        kernels.nvfp4_embedding(ids, q, s, torch.ones(1), torch.bfloat16)


def test_embedding_skips_id_check_under_fake_tensors():
    # Compiled graphs trace with fake ids, whose values are unknown.
    from torch._subclasses.fake_tensor import FakeTensorMode

    mode = FakeTensorMode()
    ids = mode.from_tensor(torch.tensor([[0, 99]]))
    q, s, pts = (
        mode.from_tensor(t)
        for t in (
            torch.zeros((5, 32), dtype=torch.uint8),
            torch.zeros((5, 4), dtype=torch.uint8),
            torch.ones(1),
        )
    )
    with mode:
        out = kernels.nvfp4_embedding(ids, q, s, pts, torch.bfloat16)
    assert out.shape == (1, 2, 64) and out.dtype == torch.bfloat16


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize(
    "op",
    [
        "nvfp4_nvfp4_gemm",
        "nvfp4_bf16_gemm",
        "nvfp4_bf16_decode",
        "nvfp4_nvfp4_decode",
        "nvfp4_embedding",
    ],
)
@pytest.mark.parametrize(
    "invalid",
    ["gs_len", "gs_dtype", "gs_device", "gs_strided", "output_dtype", "split_k"],
)
def test_rejects_malformed_options(invalid, op, native):
    x = torch.empty((2, 64), dtype=torch.bfloat16)
    q = torch.empty((3, 32), dtype=torch.uint8)
    s = torch.empty((3, 4), dtype=torch.uint8)
    pts = torch.ones(1)
    options = {"global_scale": torch.ones(1), "output_dtype": torch.bfloat16}
    if invalid == "gs_len":
        options["global_scale"] = torch.ones(2)
    elif invalid == "gs_dtype":
        options["global_scale"] = torch.ones(1, dtype=torch.float64)
    elif invalid == "gs_device":
        options["global_scale"] = torch.ones(1, device="meta")
    elif invalid == "gs_strided":
        options["global_scale"] = torch.ones(6)[::2]
    elif invalid == "output_dtype":
        options["output_dtype"] = torch.int32
    elif op == "nvfp4_embedding":
        pytest.skip("the embedding takes no split-K")
    else:
        options["split_k"] = -2
    match = {"output_dtype": "output dtype", "split_k": "split-K"}
    with mock.patch.object(
        kernels, "_has_native_fp4_conversion", return_value=native
    ), pytest.raises(ValueError, match=match.get(invalid, "global_scale")):
        if op == "nvfp4_embedding":
            kernels.nvfp4_embedding(torch.tensor([1]), q, s, pts, **options)
        elif op in ("nvfp4_nvfp4_gemm", "nvfp4_nvfp4_decode"):
            getattr(kernels, op)(x, q, s, pts, None, **options)
        else:
            getattr(kernels, op)(x, q, s, pts, **options)


def test_embedding_of_meta_tensors_reads_no_ids():
    ids = torch.tensor([[0, 99]], device="meta")
    q = torch.empty((5, 32), dtype=torch.uint8, device="meta")
    s = torch.empty((5, 4), dtype=torch.uint8, device="meta")
    pts = torch.ones(1, device="meta")
    out = kernels.nvfp4_embedding(ids, q, s, pts, torch.bfloat16)
    assert out.device.type == "meta"
    assert out.shape == (1, 2, 64) and out.dtype == torch.bfloat16


def symbolic_operands(upper):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    mode = FakeTensorMode(shape_env=ShapeEnv())
    x = dynamic_rows(mode, torch.empty(17, 64, dtype=torch.bfloat16), upper)
    weight = [
        mode.from_tensor(t)
        for t in (
            torch.empty((3, 32), dtype=torch.uint8),
            torch.empty((3, 4), dtype=torch.uint8),
            torch.ones(1),
        )
    ]
    return mode, x, weight


@pytest.mark.parametrize(
    "op,launch", [("gemv", "_launch_gemv"), ("w4a16", "_launch_w4a16")]
)
@pytest.mark.parametrize("upper", [None, 64])
def test_dynamic_m_bound_reaches_the_autotuned_launch(op, launch, upper):
    mode, x, weight = symbolic_operands(upper)
    call = kernels.nvfp4_bf16_decode if op == "gemv" else kernels.nvfp4_bf16_gemm
    with mode, mock.patch.object(
        kernels,
        launch,
        side_effect=lambda x, q, *args, **kwargs: x.new_empty((x.shape[0], q.shape[0])),
    ) as launched:
        if op == "gemv" and upper is None:
            # Grid axis 1 holds M, so the GEMV needs a bounded M.
            with pytest.raises(ValueError, match="65535 rows"):
                call(x, *weight)
            return
        call(x, *weight)
    assert launched.call_args.args[4] == upper


def test_gemv_rejects_more_rows_than_grid_axis_1():
    x = torch.empty((65536, 64), dtype=torch.bfloat16)
    q = torch.empty((3, 32), dtype=torch.uint8)
    s = torch.empty((3, 4), dtype=torch.uint8)
    with pytest.raises(ValueError, match="65535 rows"):
        kernels.nvfp4_bf16_decode(x, q, s, torch.ones(1))


@pytest.mark.parametrize("decode", [False, True])
def test_nvfp4_ops_emulate_with_folded_qdq_activations_without_native_fp4(decode):
    x = torch.empty((2, 64), dtype=torch.float32)
    q = torch.empty((3, 32), dtype=torch.uint8)
    s = torch.empty((3, 4), dtype=torch.uint8)
    pts, act = torch.ones(1), torch.full((1, 1), 0.5)
    y, g = torch.empty((2, 64), dtype=torch.bfloat16), torch.ones(2)
    launcher = "_launch_gemv_impl" if decode else "_launch_w4a16_impl"
    op = kernels.nvfp4_nvfp4_decode if decode else kernels.nvfp4_nvfp4_gemm
    with mock.patch.object(
        kernels, "_has_native_fp4_conversion", return_value=False
    ), mock.patch.object(
        kernels, "_qdq_activation", return_value=(y, g)
    ) as qdq, mock.patch.object(
        kernels, launcher, return_value=torch.empty(2, 3)
    ) as launch:
        op(x, q, s, pts, act, split_k=1)
    assert qdq.call_args.args == (x, act)
    assert qdq.call_args.kwargs == {"fold_global_scale": True}
    # The row scale is folded into y: no launch argument carries it.
    args, kwargs = launch.call_args
    assert args[0] is y and len(args) == (6 if decode else 5)
    assert all(a is not g for a in (*args, *kwargs.values()))
    assert kwargs["output_dtype"] == torch.float32


def test_split_workspace_boundary():
    with mock.patch.object(kernels, "_split_workspace_limit", return_value=64):
        kernels._check_split_workspace(2, 2, 4)
        with pytest.raises(InvalidLaunchParam, match="96 workspace bytes"):
            kernels._check_split_workspace(2, 3, 4)


def test_split_workspace_uses_dynamic_m_upper_bound():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    def rows(upper):
        mode = FakeTensorMode(shape_env=ShapeEnv())
        return dynamic_rows(mode, torch.empty(2), upper).shape[0]

    bounded = rows(3)
    with mock.patch.object(kernels, "_split_workspace_limit", return_value=64):
        # The hint (2 rows) fits; the upper bound (3 rows) does not.
        with pytest.raises(InvalidLaunchParam, match="96 workspace bytes"):
            kernels._check_split_workspace(2, bounded, 4)
        with pytest.raises(InvalidLaunchParam, match="bounded M"):
            kernels._check_split_workspace(2, rows(None), 4)
        with pytest.raises(InvalidLaunchParam, match="bounded M"):
            kernels._check_split_workspace(2, None, 4)


@pytest.mark.parametrize("upper", [None, 64])
def test_w4a4_passes_traced_m_bound_to_the_autotuned_launch(upper):
    # Timing sees hinted sizes; the bound must come from the traced M so the
    # timed candidates and the final traced call reject the same splits.
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    mode = FakeTensorMode(shape_env=ShapeEnv())
    x = dynamic_rows(mode, torch.empty(17, 64, dtype=torch.bfloat16), upper)
    q, s, pts = (
        mode.from_tensor(t)
        for t in (
            torch.empty((3, 32), dtype=torch.uint8),
            torch.empty((3, 4), dtype=torch.uint8),
            torch.ones(1),
        )
    )
    with mode, mock.patch.object(
        kernels, "_has_native_fp4_conversion", return_value=True
    ), mock.patch.object(
        kernels,
        "_launch_w4a4",
        side_effect=lambda x, q, *args: x.new_empty((x.shape[0], q.shape[0])),
    ) as launch:
        kernels.nvfp4_nvfp4_gemm(x, q, s, pts)
    assert launch.call_args.args[5] == upper


@pytest.mark.parametrize(
    "capability,sm100,native",
    [
        ((8, 9), False, False),
        ((9, 0), False, False),
        ((10, 0), True, True),
        ((10, 1), False, False),
        ((10, 3), True, True),
        ((12, 0), False, True),
    ],
)
def test_native_fp4_by_compute_capability(capability, sm100, native):
    with fake_gpu(capability):
        assert kernels.is_sm100() is sm100
        assert kernels._has_native_fp4_conversion() is native
        assert nvfp4_kv.cuda_arch() == 10 * capability[0] + capability[1]


@pytest.mark.parametrize("capability", ROCM_CAPABILITIES)
def test_rocm_never_takes_the_native_kernels(capability):
    x = torch.empty(2, 64)
    q, s = (torch.empty(8, k, dtype=torch.uint8) for k in (32, 4))
    with fake_gpu(capability, hip="6.2"):
        assert not kernels.is_sm100()
        assert not kernels._has_native_fp4_conversion()
        assert not kernels._has_native_e4m3()
        with pytest.raises(RuntimeError, match="NVIDIA GPU"):
            nvfp4_kv.cuda_arch()
        with pytest.raises(RuntimeError, match="gate/up GEMM requires"):
            nvfp4_gated_gemm.nvfp4_nvfp4_gate_up(x, q, s, torch.ones(1))


@pytest.mark.parametrize("sm100", [False, True])
@pytest.mark.parametrize("max_rows", [1, 16, 17, None])
def test_w4a4_tiles_follow_the_row_bound(max_rows, sm100):
    with mock.patch.object(kernels, "is_sm100", return_value=sm100), mock.patch.object(
        kernels, "launch_nvfp4_kernel"
    ) as launch:
        kernels._launch_w4a4_kernel(
            kernels._w4a4, max_rows, None, range(11), 7, ROW_PTS=False
        )
    kernel = launch.call_args.args[0]
    if not sm100:
        assert kernel is kernels._w4a4
    elif max_rows in (1, 16):
        assert kernel is kernels._w4a4_sm100_small
    else:
        assert kernel is kernels._w4a4_sm100
        assert not any(c.kwargs["WEIGHT_MAJOR"] for c in kernel.configs)
    # Decode keeps its candidates; only wider steps add the BK 256, 3-stage tile.
    prefill = [c for c in kernel.configs if c.kwargs["BK"] == 256 and c.num_stages == 3]
    if sm100:
        assert len(prefill) == (max_rows not in (1, 16))
    # PyTorch assumes that a kernel writes all its inputs unless the launch
    # and the config pass every argument, defaults included.
    names = kernel.fn.arg_names
    for config in kernel.configs:
        passed = [*names[:11], *launch.call_args.kwargs, *config.kwargs]
        assert sorted(passed) == sorted(names)


@pytest.mark.parametrize("capability", ROCM_CAPABILITIES)
@pytest.mark.parametrize("max_rows", [16, 4096, None])
def test_rocm_keeps_the_generic_tiles(max_rows, capability):
    with fake_gpu(capability, hip="6.2"), mock.patch.object(
        kernels, "launch_nvfp4_kernel"
    ) as launch:
        kernels._launch_w4a4_kernel(kernels._w4a4, max_rows, None, range(11), 7)
        assert launch.call_args.args[0] is kernels._w4a4
        assert (
            nvfp4_gated_gemm._gate_up_kernel(max_rows, 1024, 1)
            is nvfp4_gated_gemm._gate_up
        )


@pytest.mark.parametrize(
    "capability,hip,packed",
    [
        ((9, 0), None, False),
        ((10, 0), None, True),
        ((10, 3), None, True),
        ((12, 0), None, False),
        *((capability, "6.2", False) for capability in ROCM_CAPABILITIES),
    ],
)
def test_w4a16_packs_pairs_only_on_nvidia_sm100_and_sm103(capability, hip, packed):
    x = torch.empty(16, 1024, dtype=torch.bfloat16)
    q, s = (torch.empty(512, k, dtype=torch.uint8) for k in (512, 64))
    with fake_gpu(capability, hip), mock.patch.object(
        nvfp4_small_m_gemm, "launch_nvfp4_kernel"
    ) as launch:
        nvfp4_small_m_gemm.launch_w4a16(16, x, q, s, torch.ones(1), False, 1)
    assert launch.call_args.kwargs["PACKED"] is packed
    # The PTX decoders, packed or not, are for NVIDIA GPUs.
    assert launch.call_args.kwargs["PERMUTE"] is (hip is None)


def test_unsplit_launch_needs_no_partial_workspace():
    with mock.patch.object(
        kernels, "_split_workspace_limit", side_effect=AssertionError("queried")
    ):
        assert kernels._check_split_workspace(1, 4096, 39936) is None


def test_prune_nvfp4_stages():
    from executorch.backends.cuda.triton.kernels.nvfp4_tuning import prune_nvfp4_stages

    def config(bk, stages, half2=False):
        return triton.Config({"BK": bk, "HALF2": half2}, num_stages=stages)

    one, three, wide = config(64, 1), config(64, 3), config(256, 2)
    half2 = config(64, 1, True)
    configs = [one, three, wide, half2]
    # Stages are bounded by the K steps per split; HALF2 needs native FP4.
    assert prune_nvfp4_stages(configs, {"K": 128}) == [one]
    assert prune_nvfp4_stages(configs, {"K": 128}, NATIVE=True) == [one, half2]
    assert prune_nvfp4_stages(configs, {"K": 512}) == [one, three, wide]
    assert prune_nvfp4_stages(configs, {"K": 512, "SPLIT_K": 2}) == [one, three]
    assert prune_nvfp4_stages(configs, {"K": 512, "SPLIT": 4}) == [one]
    # Nothing fits: the fewest-stage eligible config.
    two = config(64, 2)
    assert prune_nvfp4_stages([three, two], {"K": 16}) == [two]


def test_prune_w4a4_keeps_small_m_configs_only_for_small_m():
    small = kernels._SMALL_M_CONFIGS[0]
    large = triton.Config({"BM": 64, "BN": 64, "BK": 64, "GROUP_M": 1}, num_stages=1)
    for m, expected in ((1, [small, large]), (4, [small, large]), (5, [large])):
        assert kernels._prune_w4a4([small, large], {"M": m, "K": 4096}) == expected


def test_gemm_still_rejects_illegal_short_k_split():
    with pytest.raises(InvalidLaunchParam, match="Illegal NVFP4 split-K"):
        kernels._check_split(80, 4)


def test_gemv_workspace_rejected_before_output_allocation():
    x = torch.empty((2, 80), dtype=torch.bfloat16)
    q = torch.empty((3, 40), dtype=torch.uint8)
    s = torch.empty((3, 5), dtype=torch.uint8)
    pts = torch.ones(1)
    with (
        mock.patch.object(kernels, "_split_workspace_limit", return_value=1),
        mock.patch.object(torch, "empty", side_effect=AssertionError("allocated")),
        pytest.raises(InvalidLaunchParam, match="768 workspace bytes"),
    ):
        kernels._launch_gemv_impl(x, q, s, pts, 2, split_k=32)


@pytest.mark.parametrize("k", [16, 80, 192])
@pytest.mark.parametrize("split", [4, 32])
def test_gemv_keeps_legal_short_k_splits(k, split):
    x = torch.empty((2, k), dtype=torch.bfloat16)
    q = torch.empty((3, k // 2), dtype=torch.uint8)
    s = torch.empty((3, k // 16), dtype=torch.uint8)
    pts = torch.ones(1)
    token = kernels._QUEUING_ONLY.set(True)
    try:
        with (
            mock.patch.object(kernels, "_split_workspace_limit", return_value=2**20),
            mock.patch.object(
                kernels, "_has_native_fp4_conversion", return_value=False
            ),
            mock.patch.object(kernels, "launch_nvfp4_kernel") as launch,
        ):
            out = kernels._launch_gemv_impl(x, q, s, pts, 2, split_k=split)
        assert out.shape == (2, 3)
        assert launch.call_args.args[2][-1] == split
    finally:
        kernels._QUEUING_ONLY.reset(token)


@triton.jit
def _offset_probe(
    OUT, M, SPLIT, N: tl.constexpr, BASE: tl.constexpr, BLOCK: tl.constexpr
):
    lane = tl.arange(0, BLOCK)
    index = lane.to(tl.int64) + BASE
    offsets, plane = kernels._partial_offsets(SPLIT, index, M, N)
    tl.store(OUT + lane, offsets)
    tl.store(OUT + BLOCK + lane, index < plane)


@triton.jit
def _constexpr_offset_probe(
    OUT,
    M: tl.constexpr,
    SPLIT: tl.constexpr,
    N: tl.constexpr,
    BASE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    _offset_probe(OUT, M, SPLIT, N, BASE, BLOCK)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("constant", [False, True])
@pytest.mark.parametrize(
    "m,n,split,base",
    [
        (1, 128, 1, 124),
        (4096, 39936, 15, 4096 * 39936 - 4),
        (3, 715827886, 2, 2**31 + 6),
        # The small-M rows kernel's last split at M 16, N 9e6.
        (16, 9_000_000, 15, 16 * 9_000_000 - 4),
    ],
)
def test_partial_offsets_and_masks_are_int64(m, n, split, base, constant):
    out = torch.empty(16, device="cuda", dtype=torch.int64)
    probe = _constexpr_offset_probe if constant else _offset_probe
    probe[(1,)](out, m, split, N=n, BASE=base, BLOCK=8)
    index = torch.arange(base, base + 8, device="cuda", dtype=torch.int64)
    torch.testing.assert_close(out[:8], split * m * n + index, rtol=0, atol=0)
    torch.testing.assert_close(out[8:], (index < m * n).to(torch.int64), rtol=0, atol=0)


@pytest.mark.parametrize("native", [False, True])
def test_small_m_nvfp4_family_quantizes_its_activations_once(native, monkeypatch):
    # Native FP4 runs the NVFP4 GEMM candidates on x; elsewhere one folded
    # quantize-dequantize feeds every BF16-activation candidate, with no row
    # scale after the dot. Runs anywhere.
    from executorch.backends.cuda.triton.kernels import nvfp4_small_m_gemm as small_m

    x = torch.zeros(8, 256, dtype=torch.bfloat16)
    q = torch.zeros(64, 128, dtype=torch.uint8)
    s = torch.zeros(64, 16, dtype=torch.uint8)
    pts, act = torch.ones(1), torch.full((1, 1), 0.5)
    y, g = torch.zeros_like(x), torch.ones(8)
    calls = []
    monkeypatch.setattr(small_m, "_has_native_fp4_conversion", lambda: native)
    monkeypatch.setattr(
        small_m, "_qdq_activation", lambda *a, **kw: calls.append((a, kw)) or (y, g)
    )
    monkeypatch.setattr(small_m, "_launch", lambda *a: calls.append(a))
    monkeypatch.setattr(small_m, "_launch_native", lambda *a: calls.append(a))
    small_m._nvfp4_launch(8, x, q, s, pts, act, False, None, None)
    if native:
        assert calls == [(8, x, q, s, pts, act, None)]
    else:
        assert calls == [
            ((x, act), {"fold_global_scale": True}),
            (8, y, q, s, pts, False, None, None, None),
        ]


@pytest.mark.parametrize(
    "launcher,bucket,m,n",
    [("rows", 4, 1, 8192), ("w4a16", 16, 3, 4096), ("w4a4", 16, 3, 4096)],
)
def test_small_m_split_workspace_fits_the_bucket(launcher, bucket, m, n, monkeypatch):
    # Timing runs a concrete M below the bucket, but the traced call can run
    # the bucket's rows: a split whose workspace fits only the concrete M is
    # rejected.
    from executorch.backends.cuda.triton.kernels import nvfp4_small_m_gemm as small_m

    x = torch.empty(m, 4096, dtype=torch.bfloat16)
    q = torch.empty(n, 2048, dtype=torch.uint8)
    s = torch.empty(n, 256, dtype=torch.uint8)
    pts = torch.ones(1)
    monkeypatch.setattr(kernels, "_split_workspace_limit", lambda: 2**20)
    monkeypatch.setattr(
        small_m, "_has_native_fp4_conversion", lambda: launcher == "w4a4"
    )
    kernels._check_split(4096, 16, m=m, n=n)
    launch = {
        "rows": lambda: small_m.launch_rows(bucket, x, q, s, pts, False, 16),
        "w4a16": lambda: small_m.launch_w4a16(bucket, x, q, s, pts, False, 16),
        "w4a4": lambda: small_m.launch_w4a4(bucket, x, q, s, pts, None, 16),
    }[launcher]
    with pytest.raises(InvalidLaunchParam, match="workspace"):
        launch()


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("act", ["bf16", "nvfp4"])
@pytest.mark.parametrize(
    "invalid", ["gs_len", "gs_dtype", "gs_device", "gs_strided", "output_dtype"]
)
def test_small_m_bucket_ops_reject_malformed_options(invalid, act, native):
    from executorch.backends.cuda.triton.kernels import nvfp4_small_m_gemm as small_m

    x = torch.empty((2, 64), dtype=torch.bfloat16)
    q = torch.empty((3, 32), dtype=torch.uint8)
    s = torch.empty((3, 4), dtype=torch.uint8)
    pts = torch.ones(1)
    gs, output_dtype = torch.ones(1), torch.bfloat16
    if invalid == "gs_len":
        gs = torch.ones(2)
    elif invalid == "gs_dtype":
        gs = torch.ones(1, dtype=torch.float64)
    elif invalid == "gs_device":
        gs = torch.ones(1, device="meta")
    elif invalid == "gs_strided":
        gs = torch.ones(6)[::2]
    else:
        output_dtype = torch.int32
    match = "output dtype" if invalid == "output_dtype" else "global_scale"
    # The ops' bodies, called directly: a meta global_scale would send the op
    # call to its fake kernel.
    with mock.patch.object(
        small_m, "_has_native_fp4_conversion", return_value=native
    ), pytest.raises(ValueError, match=match):
        if act == "nvfp4":
            small_m._nvfp4_launch(2, x, q, s, pts, None, False, gs, output_dtype)
        else:
            small_m._bf16_launch(2, x, q, s, pts, False, gs, output_dtype)
