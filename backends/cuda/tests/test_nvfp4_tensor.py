# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""CPU-only NVFP4 packing, fusion and serialized metadata contracts."""

import io
import math
import os
import re
import subprocess
import sys

import pytest
import torch
from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor
from executorch.backends.cuda.tests.nvfp4_test_utils import (
    portable_weight as weight,
    shards,
)
from executorch.extension.llm.export.nvfp4 import (
    ExportableNVFP4Config,
    ExportableNVFP4Tensor,
)
from torch._subclasses.fake_tensor import FakeTensorMode, is_fake
from torchao.quantization import quantize_


@pytest.mark.parametrize("use_per_tensor_scale", [False, True])
def test_from_exportable_matches_portable_dequantize(use_per_tensor_scale):
    torch.manual_seed(0)
    linear = torch.nn.Linear(96, 48, bias=False, dtype=torch.bfloat16)
    quantize_(linear, ExportableNVFP4Config(use_per_tensor_scale=use_per_tensor_scale))
    w = linear.weight
    packed = CudaNVFP4Tensor.from_exportable(w)
    # A scalar stays a 2-D (1, 1) weight constant (see the class docstring).
    assert w.per_tensor_scale.ndim == 0 and packed.per_tensor_scale.shape == (1, 1)
    assert packed.unit_scale is not use_per_tensor_scale
    assert torch.equal(packed.dequantize(), w.dequantize())
    assert torch.equal(
        packed.dequantize(torch.float32), w.dequantize(output_dtype=torch.float32)
    )


def test_importing_the_backend_leaves_cuda_uninitialized():
    """A process that imports the CUDA backend can still fork CUDA workers.
    With no visible GPU, any device query made at import fails instead."""
    if not hasattr(torch.version, "git_version"):
        pytest.skip("a Buck test's child interpreter cannot import executorch")
    if torch.version.hip is not None:
        pytest.skip("the CUDA backend's NVFP4 kernels are NVIDIA-only")
    pytest.importorskip("triton")
    script = (
        "import torch\n"
        "if not torch.cuda.is_available():\n"
        "    def refuse():\n"
        "        raise RuntimeError('CUDA initialized at import')\n"
        "    torch.cuda.is_available = lambda: True\n"
        "    torch.cuda._lazy_init = refuse\n"
        "import executorch.backends.cuda.cuda_backend\n"
        "assert not torch.cuda.is_initialized()\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    assert result.returncode == 0, result.stderr[-4000:]


@pytest.mark.parametrize("row_scales", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fusion_preserves_original_rows(dtype, row_scales):
    # Differing scalar global scales (0.25, 0.37, 0.083) also become per-row.
    pieces = shards(192, dtype=dtype)
    if row_scales:
        pieces[1] = CudaNVFP4Tensor(
            pieces[1].qdata,
            pieces[1].scale,
            torch.linspace(0.01, 0.035, 19),
            orig_dtype=dtype,
        )
    fused = CudaNVFP4Tensor.fuse_along_output(pieces)
    assert fused.per_tensor_scale.shape == (97,)
    assert torch.equal(fused.qdata, torch.cat([w.qdata for w in pieces]))
    assert torch.equal(fused.scale, torch.cat([w.scale for w in pieces]))
    assert torch.equal(fused.dequantize(), torch.cat([w.dequantize() for w in pieces]))
    moved = fused.to(dtype=torch.float16)
    assert torch.equal(moved.qdata, fused.qdata)
    assert torch.equal(moved.scale, fused.scale)
    assert torch.equal(moved.per_tensor_scale, fused.per_tensor_scale)
    assert moved.dtype == torch.float16


def test_fusion_preserves_scalar_scale_and_rejects_mismatched_activation_scale():
    pieces = shards(192)
    pts = pieces[0].per_tensor_scale
    pieces = [CudaNVFP4Tensor(w.qdata, w.scale, pts) for w in pieces]
    fused = CudaNVFP4Tensor.fuse_along_output(pieces)
    assert fused.per_tensor_scale.numel() == 1
    assert torch.equal(fused.dequantize(), torch.cat([w.dequantize() for w in pieces]))
    pieces[1] = CudaNVFP4Tensor(
        pieces[1].qdata, pieces[1].scale, pts, act_per_tensor_scale=0.001
    )
    with pytest.raises(ValueError, match="activation scale"):
        CudaNVFP4Tensor.fuse_along_output(pieces)


def test_fusion_rejects_incompatible_weights():
    a, b, _ = shards(192)
    k_mismatch = shards(384)[1]
    float_b = CudaNVFP4Tensor(
        b.qdata, b.scale, b.per_tensor_scale, orig_dtype=torch.float32
    )
    for weights in ([], [a, k_mismatch], [a, float_b], [a, a.to("meta")]):
        with pytest.raises(ValueError, match="CUDA NVFP4 fusion"):
            CudaNVFP4Tensor.fuse_along_output(weights)
    with pytest.raises(TypeError, match="CUDA NVFP4 fusion"):
        CudaNVFP4Tensor.fuse_along_output([a, b.dequantize()])


def test_to_meta_keeps_layout():
    w = CudaNVFP4Tensor.from_exportable(weight())
    meta = w.to("meta")
    assert meta.device.type == "meta"
    assert meta.qdata.device.type == "meta" and meta.scale.device.type == "meta"
    assert meta.shape == w.shape and meta.unit_scale


def test_reloading_the_source_cannot_make_unit_scale_stale():
    torch.manual_seed(0)
    source = torch.nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)
    quantize_(source, ExportableNVFP4Config(use_per_tensor_scale=False))
    other = torch.nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)
    quantize_(other, ExportableNVFP4Config(use_per_tensor_scale=True))
    packed = CudaNVFP4Tensor.from_exportable(source.weight)
    assert packed.unit_scale
    source.load_state_dict(other.state_dict())
    assert not torch.equal(source.weight.per_tensor_scale, torch.ones(()))
    assert torch.equal(packed.per_tensor_scale, torch.ones((1, 1)))


def test_reloading_the_source_cannot_change_the_packed_scales():
    torch.manual_seed(0)
    source = torch.nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)
    quantize_(source, ExportableNVFP4Config())
    w = source.weight
    packed = CudaNVFP4Tensor.from_exportable(w)
    scale, expected = packed.scale.clone(), packed.dequantize()
    nan_scale = w.scale.clone()
    nan_scale[3, 1] = 0x7F
    reloaded = ExportableNVFP4Tensor(
        w.qdata.clone(), nan_scale, w.per_tensor_scale, w.block_size, w.orig_dtype
    )
    source.load_state_dict({"weight": reloaded})
    assert source.weight.scale[3, 1] == 0x7F
    # qdata stays shared (no weight-sized copy); the checked scales do not.
    assert packed.qdata.data_ptr() == source.weight.qdata.data_ptr()
    assert torch.equal(packed.scale, scale)
    assert torch.equal(packed.dequantize(), expected)


def test_meta_and_fake_weights_check_a_number_scale_but_not_tensor_values():
    w = shards(192)[0]
    cpu = (w.qdata, w.scale, w.per_tensor_scale)
    moved = CudaNVFP4Tensor(*cpu, act_per_tensor_scale=0.5).to("meta")
    assert moved.act_per_tensor_scale.device.type == "meta"
    meta = tuple(t.to("meta") for t in cpu)
    # A meta tensor carries no value to read, so even zero is accepted.
    CudaNVFP4Tensor(*meta, act_per_tensor_scale=torch.zeros(1, device="meta"))
    # A Python number is checked on the host, for meta and fake weights too.
    with pytest.raises(ValueError, match="finite and positive"):
        CudaNVFP4Tensor(*meta, act_per_tensor_scale=0.0)
    mode = FakeTensorMode()
    fake = tuple(mode.from_tensor(t) for t in cpu)
    with mode, pytest.raises(ValueError, match="finite and positive"):
        CudaNVFP4Tensor(*fake, act_per_tensor_scale=-1.0)
    portable = weight()
    meta_portable = ExportableNVFP4Tensor(
        *(t.to("meta") for t in (portable.qdata, portable.scale)),
        portable.per_tensor_scale.to("meta"),
        16,
        torch.bfloat16,
        act_per_tensor_scale=0.0,
    )
    with pytest.raises(ValueError, match="finite and positive"):
        CudaNVFP4Tensor.from_exportable(meta_portable)


def test_number_scales_follow_fake_weights_outside_the_mode():
    w = shards(192)[0]
    mode = FakeTensorMode()
    fake = tuple(mode.from_tensor(t) for t in (w.qdata, w.scale, w.per_tensor_scale))
    packed = CudaNVFP4Tensor(*fake, act_per_tensor_scale=0.5, global_scale=2.0)
    assert is_fake(packed.act_per_tensor_scale) and is_fake(packed.global_scale)


def test_activation_scale_is_a_scalar_tensor():
    w = shards(192)[0]
    w = CudaNVFP4Tensor(
        w.qdata, w.scale, w.per_tensor_scale, act_per_tensor_scale=torch.tensor([0.5])
    )
    for t in (
        w,
        CudaNVFP4Tensor.fuse_along_output([w, w]),
        w.to(dtype=torch.float16),
    ):
        act = t.act_per_tensor_scale
        assert act.shape == (1, 1) and act.dtype == torch.float32
        assert act.item() == 0.5
    other = CudaNVFP4Tensor(
        w.qdata, w.scale, w.per_tensor_scale, act_per_tensor_scale=0.25
    )
    with pytest.raises(ValueError, match="activation scale"):
        CudaNVFP4Tensor.fuse_along_output([w, other])
    stream = io.BytesIO()
    torch.save(w, stream)
    stream.seek(0)
    assert torch.load(stream, weights_only=True).act_per_tensor_scale.item() == 0.5
    with FakeTensorMode() as mode:
        assert is_fake(mode.from_tensor(w).act_per_tensor_scale)


@pytest.mark.parametrize(
    "act",
    [
        0.0,
        -1.0,
        math.inf,
        math.nan,
        1e39,
        1e-39,
        torch.tensor(0.0),
        torch.tensor(-1.0),
        torch.tensor(math.inf),
        torch.tensor(math.nan),
        torch.tensor(1e-39),
        torch.ones(2),
        torch.ones(1, dtype=torch.bfloat16),
        torch.ones(1, device="meta"),
    ],
)
def test_invalid_activation_scale_rejected(act):
    w = shards(192)[0]
    with pytest.raises(ValueError, match="act_per_tensor_scale"):
        CudaNVFP4Tensor(w.qdata, w.scale, w.per_tensor_scale, act_per_tensor_scale=act)


@pytest.mark.parametrize("byte", [0x7F, 0xFF])
def test_from_exportable_rejects_nan_scales(byte):
    # Kernels assume finite E4M3 scales.
    w = weight()
    w.scale[3, 5] = byte
    w.scale[7, 1] = byte
    shape = re.escape(str(tuple(w.scale.shape)))
    with pytest.raises(ValueError, match=f"finite.*{shape}.*row 3, block 5$"):
        CudaNVFP4Tensor.from_exportable(w)


def test_all_zero_weight_packs_as_zeros():
    # The quantizer gives an all-zero weight a unit global scale, not 0/0 = NaN
    # block scales, so it packs and runs as zeros.
    linear = torch.nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)
    linear.weight.data.zero_()
    quantize_(linear, ExportableNVFP4Config())
    packed = CudaNVFP4Tensor.from_exportable(linear.weight)
    assert torch.equal(packed.dequantize(), torch.zeros_like(packed.dequantize()))


def test_from_exportable_carries_activation_scale():
    portable = weight()
    fields = (portable.qdata, portable.scale, portable.per_tensor_scale, 16)
    packed = CudaNVFP4Tensor.from_exportable(
        ExportableNVFP4Tensor(*fields, torch.bfloat16, act_per_tensor_scale=0.02)
    )
    act = packed.act_per_tensor_scale
    assert act.shape == (1, 1) and act.dtype == torch.float32
    assert act.item() == torch.tensor(0.02).item()
    # The portable class accepts a zero scale; packing rejects it.
    zero = ExportableNVFP4Tensor(*fields, torch.bfloat16, act_per_tensor_scale=0.0)
    with pytest.raises(ValueError, match="finite and positive"):
        CudaNVFP4Tensor.from_exportable(zero)


@pytest.mark.parametrize(
    "pts,scale_byte,expected",
    [
        (1.0, 0, True),
        (1.0, 126, True),
        (0.5, 40, False),
        # Negative scales keep the products exact in BF16 too.
        (1.0, 128, True),
        (1.0, 0xA0, True),
    ],
)
def test_unit_scale_inferred_only_for_exact_domain(pts, scale_byte, expected):
    actual = CudaNVFP4Tensor.from_exportable(weight(pts, scale_byte))
    assert actual.unit_scale is expected


def test_unit_scale_metadata_survives_fake_to_fusion_and_serialization():
    unit = CudaNVFP4Tensor.from_exportable(weight())
    nonunit = CudaNVFP4Tensor.from_exportable(weight(0.5))
    assert unit.to(dtype=torch.float16).unit_scale
    assert CudaNVFP4Tensor.fuse_along_output([unit, unit]).unit_scale
    assert not CudaNVFP4Tensor.fuse_along_output([unit, nonunit]).unit_scale
    stream = io.BytesIO()
    torch.save(unit, stream)
    stream.seek(0)
    restored = torch.load(stream, weights_only=True)
    assert type(restored) is CudaNVFP4Tensor
    assert restored.unit_scale and restored.act_per_tensor_scale is None
    assert (restored.shape, restored.dtype) == (unit.shape, unit.dtype)
    assert torch.equal(restored.qdata, unit.qdata)
    assert torch.equal(restored.scale, unit.scale)
    assert torch.equal(restored.per_tensor_scale, unit.per_tensor_scale)
    with FakeTensorMode() as mode:
        fake = mode.from_tensor(unit)
        assert is_fake(fake.qdata) and fake.unit_scale
        # A new fake weight cannot prove scale values. Reconstruction of an
        # already materialized weight instead preserves the serialized flag.
        unknown = CudaNVFP4Tensor.from_exportable(weight())
        assert not unknown.unit_scale


@pytest.mark.parametrize("row_scales", [False, True])
def test_dequantize_low_nibble_first(row_scales):
    codes = torch.arange(16, dtype=torch.uint8).repeat(2, 1)
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    scales = torch.full((2, 1), 56, dtype=torch.uint8)
    pts = torch.tensor([0.25, 0.5] if row_scales else [0.25])
    tensor = CudaNVFP4Tensor(packed, scales, pts, orig_dtype=torch.float32)
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ]
    )
    torch.testing.assert_close(
        tensor.dequantize(), lut.repeat(2, 1) * pts[:, None], rtol=0, atol=0
    )
    assert tensor.qdata.is_contiguous() and tensor.scale.is_contiguous()
    assert tensor.per_tensor_scale.shape == ((2,) if row_scales else (1, 1))


@pytest.mark.parametrize(
    "invalid",
    [
        "qdata_dtype",
        "qdata_shape",
        "block_size",
        "scale_shape",
        "scale_dtype",
        "global_scale",
        "global_scale_dtype",
        "device",
        "scale_device",
        "k_multiple",
        "orig_dtype",
    ],
)
def test_invalid_layout_rejected(invalid):
    q = torch.zeros((2, 8), dtype=torch.uint8)
    s = torch.full((2, 1), 56, dtype=torch.uint8)
    pts = torch.ones(1)
    block = 16
    orig_dtype = torch.bfloat16
    if invalid == "qdata_dtype":
        q = q.float()
    elif invalid == "qdata_shape":
        q = q.flatten()
    elif invalid == "block_size":
        block = 32
    elif invalid == "scale_shape":
        s = torch.zeros((2, 2), dtype=torch.uint8)
    elif invalid == "scale_dtype":
        s = s.float()
    elif invalid == "global_scale_dtype":
        pts = torch.ones(1, dtype=torch.float64)
    elif invalid == "device":
        pts = torch.ones(1, device="meta")
    elif invalid == "scale_device":
        s = s.to("meta")
    elif invalid == "k_multiple":
        q = torch.zeros((2, 12), dtype=torch.uint8)
    elif invalid == "orig_dtype":
        orig_dtype = torch.int8
    else:
        pts = torch.ones(3)
    with pytest.raises(ValueError, match="NVFP4"):
        CudaNVFP4Tensor(q, s, pts, block_size=block, orig_dtype=orig_dtype)


def test_act_dtype_is_validated_preserved_and_serialized():
    w = shards(192)[0]
    assert w.act_dtype == "nvfp4"
    with pytest.raises(ValueError, match="act_dtype"):
        w.with_act_dtype("fp4")
    bf16 = w.with_act_dtype("bf16")
    assert bf16.act_dtype == "bf16" and torch.equal(bf16.qdata, w.qdata)
    assert bf16.to(dtype=torch.float16).act_dtype == "bf16"
    assert CudaNVFP4Tensor.fuse_along_output([bf16, bf16]).act_dtype == "bf16"
    with pytest.raises(ValueError, match="activation dtype"):
        CudaNVFP4Tensor.fuse_along_output([w, bf16])
    stream = io.BytesIO()
    torch.save(bf16, stream)
    stream.seek(0)
    assert torch.load(stream, weights_only=True).act_dtype == "bf16"
    with FakeTensorMode() as mode:
        assert mode.from_tensor(bf16).act_dtype == "bf16"


def _gs_case(n=64, k=256, seed=0):
    """Random codes and scale bytes with a global scale whose two decode
    orders (``s / gs`` and ``s * (1 / gs)``) differ in some BF16 weights."""
    g = torch.Generator().manual_seed(seed)
    q = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=g)
    s = torch.randint(0x08, 0x7E, (n, k // 16), dtype=torch.uint8, generator=g)
    # gs = 2688 / 0.370166: block scale byte 5 decodes differently in the two
    # orders (rare for random scales; common in fake-quantized checkpoints,
    # whose weights sit exactly on the s / gs grid).
    gs = torch.tensor(0x45E2ECDA, dtype=torch.int32).view(torch.float32)
    s[:, 0] = 5
    pts = torch.ones(()) / gs
    return q, s, gs, pts


def _spec_decode(q, s, gs):
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
        + [-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    )
    codes = torch.stack((q & 15, q >> 4), -1).reshape(q.shape[0], -1).long()
    sf = s.view(torch.float8_e4m3fn).float().repeat_interleave(16, 1)
    return (lut[codes] * (sf / torch.full_like(sf, float(gs)))).to(torch.bfloat16)


def test_global_scale_decodes_in_the_spec_order():
    q, s, gs, pts = _gs_case()
    expected = _spec_decode(q, s, gs)
    legacy = CudaNVFP4Tensor(q, s, pts.reshape(1)).dequantize(torch.bfloat16)
    # The orders really differ here, so the test tells them apart.
    assert not torch.equal(legacy.view(torch.int16), expected.view(torch.int16))
    portable = ExportableNVFP4Tensor(
        q.view(torch.uint32), s, pts, 16, torch.bfloat16, global_scale=float(gs)
    )
    assert portable.global_scale == float(gs)
    assert torch.equal(
        portable.dequantize().view(torch.int16), expected.view(torch.int16)
    )
    moved = portable.to(dtype=torch.float16)
    assert moved.global_scale == float(gs)
    packed = CudaNVFP4Tensor.from_exportable(portable)
    assert packed.global_scale.shape == (1, 1) and packed.global_scale.item() == float(
        gs
    )
    actual = packed.dequantize(torch.bfloat16)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(packed.with_act_dtype("bf16").global_scale, packed.global_scale)
    assert packed.to(dtype=torch.float16).global_scale.item() == float(gs)


def test_global_scale_fusion_and_serialization():
    q, s, gs, pts = _gs_case(32, 64)
    a = CudaNVFP4Tensor(q, s, pts.reshape(1), global_scale=gs)
    b = CudaNVFP4Tensor(q, s, pts.reshape(1), global_scale=gs * 2)
    same = CudaNVFP4Tensor.fuse_along_output([a, a])
    assert same.global_scale.shape == (1, 1)
    rows = CudaNVFP4Tensor.fuse_along_output([a, b])
    assert rows.global_scale.shape == (64,)
    assert torch.equal(rows.global_scale[32:], (gs * 2).expand(32))
    assert torch.equal(
        rows.dequantize()[32:].view(torch.int16), b.dequantize().view(torch.int16)
    )
    with pytest.raises(ValueError, match="global scales"):
        CudaNVFP4Tensor.fuse_along_output([a, CudaNVFP4Tensor(q, s, pts.reshape(1))])
    stream = io.BytesIO()
    torch.save(rows, stream)
    stream.seek(0)
    restored = torch.load(stream, weights_only=True)
    assert torch.equal(restored.global_scale, rows.global_scale)
    assert CudaNVFP4Tensor(q, s, pts.reshape(1)).global_scale is None
    for bad in (0.0, float("inf"), [1.0, 2.0]):
        with pytest.raises(ValueError):
            ExportableNVFP4Tensor(
                q.view(torch.uint32), s, pts, 16, torch.bfloat16, global_scale=bad
            )


def test_global_scale_range_and_unit_scale():
    """Global scales outside [2**-104, 2**125], where the kernels' e4m3 / gs
    decode is not exact, are rejected; a global scale other than 1 is never a
    unit scale, whatever ``per_tensor_scale`` holds."""
    q, s, _, pts = _gs_case()
    for bad in (2.0**-105, 2.0**126, float("nan"), -1.0):
        with pytest.raises(ValueError, match="2\\*\\*-104"):
            ExportableNVFP4Tensor(
                q.view(torch.uint32), s, pts, 16, torch.bfloat16, global_scale=bad
            )
        with pytest.raises(ValueError, match="2\\*\\*-104"):
            CudaNVFP4Tensor(q, s, pts.reshape(1), global_scale=bad)
        with pytest.raises(ValueError, match="2\\*\\*-104"):
            CudaNVFP4Tensor(
                q, s, pts.reshape(1), global_scale=torch.tensor([1.0, bad] * 32)
            )
    for edge in (2.0**-104, 2.0**125):
        assert CudaNVFP4Tensor(q, s, pts.reshape(1), global_scale=edge).global_scale
    one = torch.ones(())
    s[:] = 0x38
    for gs, unit in ((None, True), (1.0, True), (2.0, False)):
        portable = ExportableNVFP4Tensor(
            q.view(torch.uint32), s, one, 16, torch.bfloat16, global_scale=gs
        )
        assert CudaNVFP4Tensor.from_exportable(portable).unit_scale is unit
