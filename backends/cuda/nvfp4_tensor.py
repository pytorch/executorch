# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""CUDA NVFP4 weights: byte-packed E2M1 and N-major K16 E4M3 scales.

``act_dtype`` is the exact activation dtype every linear of the weight
computes with; the weights are always the exact NVFP4 values:

- ``nvfp4`` (default): activations quantized to NVFP4 (E2M1, one E4M3 scale
  per 16 elements along K, one FP32 global scale per row: dynamic, or the
  static ``act_per_tensor_scale``). Native FP4 tensor cores where they exist,
  an emulation elsewhere.
- ``mxfp8``: activations quantized to MXFP8 (E4M3, one UE8M0 scale per
  32 elements along K, ``ceil(log2(block_amax / 448))``) times the NVFP4
  weights converted to MXFP8 (up to half an E4M3 ulp off), on block-scaled FP8
  tensor cores for every M (``nvfp4_mxfp8``), an exact emulation of
  that grid elsewhere. Requires K % 32 == 0 and BF16/FP32 activations; the
  static ``act_per_tensor_scale`` is not used.
- ``mxfp8_prefill``: per linear, ``bf16`` when M is statically small (decode
  and small-M steps) and ``mxfp8`` otherwise (prefill); see
  ``nvfp4_dispatch``. Requires K % 32 == 0.
- ``bf16``: weight-only; activations keep the model's 16-bit dtype.
"""

import torch
from torch._subclasses.fake_tensor import is_fake
from torchao.utils import TorchAOBaseTensor

ACT_DTYPES = ("nvfp4", "mxfp8", "mxfp8_prefill", "bf16")


def _act_scale_tensor(act, qdata):
    """``act_per_tensor_scale`` as a checked float32 ``(1, 1)`` tensor: a
    finite, positive, normal value (a subnormal scale's reciprocal
    overflows)."""
    f32 = torch.finfo(torch.float32)
    if not isinstance(act, torch.Tensor):
        # Checked on the host, so meta and fake weights are checked too
        # and nothing is read back from the device.
        if not f32.tiny <= act <= f32.max:
            raise ValueError(
                "CUDA NVFP4 act_per_tensor_scale must be finite and positive"
            )
        act = qdata.new_full((), act, dtype=torch.float32)
    elif act.numel() != 1 or act.dtype != torch.float32 or act.device != qdata.device:
        raise ValueError(
            "CUDA NVFP4 act_per_tensor_scale must be a scalar or a "
            "one-element float32 tensor on the weight's device"
        )
    # Fake and meta tensors carry no values to check.
    elif (
        act.device.type != "meta"
        and not is_fake(act)
        and not bool(((act >= f32.tiny) & (act <= f32.max)).all())
    ):
        raise ValueError("CUDA NVFP4 act_per_tensor_scale must be finite and positive")
    return act.reshape(1, 1).contiguous()


# Global scales the kernels decode exactly: their ``e4m3 / gs`` (a
# reciprocal and one Markstein correction, the soft-decode path on
# 2**14-prescaled scales) equals IEEE division for gs in [2**-105, 2**126);
# one binade of margin on each side.
NVFP4_GLOBAL_SCALE_MIN = 2.0**-104
NVFP4_GLOBAL_SCALE_MAX = 2.0**125


def _global_scale_tensor(gs, qdata):
    """``global_scale`` as float32 ``(1, 1)`` (one value) or ``(N,)`` (per
    output row, after fusing weights with different scales), each value in
    [``NVFP4_GLOBAL_SCALE_MIN``, ``NVFP4_GLOBAL_SCALE_MAX``]."""
    message = (
        "CUDA NVFP4 global_scale must lie in [2**-104, 2**125], where the "
        "kernels' e4m3 / gs decode is exact"
    )
    if not isinstance(gs, torch.Tensor):
        # Checked on the host, so meta and fake weights are checked too.
        if not NVFP4_GLOBAL_SCALE_MIN <= float(gs) <= NVFP4_GLOBAL_SCALE_MAX:
            raise ValueError(message)
        gs = qdata.new_full((), float(gs), dtype=torch.float32)
    elif (
        gs.device.type != "meta"
        and not is_fake(gs)
        and gs.dtype == torch.float32
        and not bool(
            ((gs >= NVFP4_GLOBAL_SCALE_MIN) & (gs <= NVFP4_GLOBAL_SCALE_MAX)).all()
        )
    ):
        raise ValueError(message)
    if (
        gs.dtype != torch.float32
        or gs.device != qdata.device
        or gs.numel() not in (1, qdata.shape[0])
    ):
        raise ValueError(
            "CUDA NVFP4 global_scale must be float32 on the weight's device with "
            "one or N values"
        )
    return gs.reshape((1, 1) if gs.numel() == 1 else (-1,)).contiguous()


def nvfp4_block_scale_reference(amax, gs, training=None):
    """NVFP4 block scales as the kernels' ``_nvfp4_block_scale``, as a
    ``float8_e4m3fn`` tensor (``.view(torch.uint8)``: the bytes, ``.float()``:
    the values): ``e4m3(clamp((amax * float32(1/6)) * gs, 0, 448))``, the
    fake-quant reference as it runs on CUDA, or with ``training`` (default:
    ``ET_CUDA_NVFP4_SCALE_CONVENTION=training``)
    ``e4m3(clamp((amax * gs) * float32(1/6), 2**-9, 448))``."""
    if training is None:
        import os

        training = os.environ.get("ET_CUDA_NVFP4_SCALE_CONVENTION", "qat") == "training"
    sixth = torch.tensor(1 / 6, dtype=torch.float32, device=amax.device)
    if training:
        raw = ((amax.float() * gs) * sixth).clamp(2**-9, 448)
    else:
        raw = ((amax.float() * sixth) * gs).clamp(0, 448)
    return raw.to(torch.float8_e4m3fn)


def nvfp4_quantize_activation_reference(x, act_scale=None, training=None):
    """Torch NVFP4 activation quantizer with the kernels' semantics: ``(codes
    [M, K/2], E4M3 scale bytes [M, K/16], g [M])``. FP16 and FP32 inputs
    quantize as their BF16 casts, as the fake-quant reference does. NaN
    counts as 0. The
    global scale ``gs`` is ``1 / act_scale`` (static) or ``(1 / max(row_amax,
    1e-12)) * 2688`` (an Inf amax counts as FLT_MAX, as the reference's
    ``nan_to_num``), block scales ``bs`` are ``nvfp4_block_scale_reference``,
    codes ``rtne_e2m1(x * (gs / bs))`` saturating at 6 (+0 where ``bs`` is 0),
    and ``g = 1 / gs`` is the decode multiplier. Every division has a tensor
    divisor: CUDA divides by a Python scalar as a multiply by its rounded
    reciprocal, not the kernels' IEEE division."""
    codes, sf, gs = _activation_reference(x, act_scale, training)
    g = (torch.ones_like(gs) / gs).reshape(-1)
    return codes[:, ::2] | (codes[:, 1::2] << 4), sf.view(torch.uint8), g


def nvfp4_folded_activation_reference(x, act_scale=None, training=None):
    """The activations a fake-quantized reference computes, as
    ``nvfp4_act_qdq(..., fold_global_scale=True)``: the quantizer's codes
    times ``fl(bs / gs)`` (IEEE division), rounded once to x's dtype (BF16
    for FP32 inputs)."""
    codes, sf, gs = _activation_reference(x, act_scale, training)
    grid = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), device=x.device)
    magnitude = grid[(codes & 7).long()]
    e2m1 = torch.where(codes >= 8, -magnitude, magnitude)
    factor = (sf.float() / gs).repeat_interleave(16, 1)
    dtype = torch.bfloat16 if x.dtype == torch.float32 else x.dtype
    return (e2m1 * factor).to(dtype)


def _activation_reference(x, act_scale, training):
    """Unpacked E2M1 codes [M, K], ``float8_e4m3fn`` block scales [M, K/16]
    and global scales gs [M, 1] of ``nvfp4_quantize_activation_reference``."""
    m, k = x.shape
    x = x.to(torch.bfloat16).float()
    blocks = torch.where(x.isnan(), 0.0, x).reshape(m, k // 16, 16)
    block_max = blocks.abs().amax(2)
    one = torch.ones_like(block_max[:, :1])
    if act_scale is None:
        amax = block_max.amax(1, keepdim=True)
        amax = amax.clamp(1e-12, torch.finfo(torch.float32).max)
        gs = (one / amax) * 2688.0
    else:
        gs = one / act_scale.float().reshape(1, 1)
    sf = nvfp4_block_scale_reference(block_max, gs, training)
    sf32 = sf.float()
    nz = sf32 != 0
    multiplier = gs / torch.where(nz, sf32, 1.0)
    v = torch.where(nz[:, :, None], blocks * multiplier[:, :, None], 0.0)
    a = v.abs()
    codes = sum(
        (a > t) if strict else (a >= t)
        for t, strict in zip((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0), (1, 0) * 4)
    )
    codes = torch.where(v.isnan(), 0, codes | (v.signbit().long() << 3))
    return codes.reshape(m, k).to(torch.uint8), sf, gs


def mxfp8_qdq_reference(x):
    """Torch MXFP8 activation quantize-dequantize with the kernel's semantics
    (``nvfp4_mxfp8``), as FP32 values."""
    m, k = x.shape
    blocks = x.float().reshape(m, k // 32, 32)
    amax = torch.where(blocks.isnan(), 0.0, blocks.abs()).amax(2)
    mantissa, exponent = torch.frexp(amax / torch.full_like(amax, 448.0))
    e = torch.where(mantissa == 0.5, exponent - 1, exponent).clamp(-126, 127)
    e = torch.where(amax.isinf(), 127, e)
    scale = torch.exp2(e.float())[:, :, None]
    q = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (torch.where(blocks.isnan(), blocks, q) * scale).reshape(m, k)


def nvfp4_to_mxfp8_weight_reference(qdata, scale, global_scale=None):
    """Torch reference of ``nvfp4_mxfp8``'s weight conversion: the
    MXFP8 weight values as FP32 [N, K], ``per_tensor_scale`` excluded. Per K32
    group, block factors ``c = s16`` or ``s16 / global_scale``, ``e =
    ceil(log2(6 * max|c| / 448))`` clamped to [-126, 127], source values
    ``e2m1 * c`` (BF16-rounded with ``global_scale``: ``dequantize()``'s
    weights), then ``e4m3_rne_satfinite(value * 2**-e) * 2**e``."""
    from torchao.prototype.mx_formats.kernels import f4_unpacked_to_f32, unpack_uint4

    n, half_k = qdata.shape
    k = half_k * 2

    def pow2(e):
        return ((e + 127) << 23).to(torch.int32).view(torch.float32)

    codes = f4_unpacked_to_f32(unpack_uint4(qdata)).reshape(n, k // 16, 16)
    c = scale.view(torch.float8_e4m3fn).float()
    if global_scale is not None:
        c = c / global_scale.reshape(-1, 1).expand_as(c)
    cmax = c.abs().reshape(n, k // 32, 2).amax(2)
    bits = ((cmax * 6.0) / torch.full_like(cmax, 448.0)).view(torch.int32)
    ex = (bits >> 23) & 255
    e = ex - 127 + ((bits & 0x7FFFFF) != 0).int()
    e = torch.where(ex == 0, -126, e).clamp(-126, 127)
    values = codes * c[:, :, None]
    if global_scale is not None:
        values = values.bfloat16().float()
    values = values.reshape(n, k // 32, 32) * pow2(1 - e)[:, :, None] * 0.5
    w8 = values.clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (w8 * pow2(e)[:, :, None]).reshape(n, k)


class CudaNVFP4Tensor(TorchAOBaseTensor):
    """Layout read by the CUDA kernels: ``qdata`` is ``(N, K / 2)`` uint8 with
    element ``2j`` in the low nibble of byte ``j`` (torchao order, unlike
    GGML's eight-lows-then-eight-highs); ``scale`` is ``(N, K / 16)`` E4M3
    bytes, N-major; ``per_tensor_scale`` is float32 of shape ``(1, 1)`` or
    ``(N,)`` (``fuse_along_output`` picks per-row scales when the inputs'
    scalars differ), so kernels handle both. The scalar is 2-D because
    Inductor inlines 1-D constants of <= 8 elements as fill kernels that run on
    every call. ``act_per_tensor_scale``, the optional static activation
    global scale, is likewise a float32 ``(1, 1)`` tensor: kernels read it from
    memory, so layers with different scales share compiled kernels and tuning.
    Its value keeps the ``ExportableNVFP4Tensor`` convention, the ModelOpt
    ``input_scale`` ``amax / (6 * 448)`` (not its reciprocal); ``None`` means
    activations are scaled dynamically per row.

    ``global_scale``, optional, is the quantizer's weight global scale ``gs``
    (float32 ``(1, 1)``, or ``(N,)`` per row after fusing weights with
    different scales; ``per_tensor_scale`` is ``1 / gs``). With it, every path
    that produces 16-bit weight values decodes ``e2m1 * (e4m3 / gs)`` with
    the block factor an IEEE division, the order fake-quantized checkpoints
    were produced in, so their BF16 weights decode back bit-exactly; without
    it ``e2m1 * (e4m3 * per_tensor_scale)``. Kernels that keep ``e2m1 * e4m3``
    exact and scale the FP32 accumulator use ``per_tensor_scale`` either way.

    Kernels assume every scale byte is a finite E4M3 value: ``from_exportable``
    rejects the NaN bytes 0x7F/0xFF; the constructor trusts the bytes it is
    given.

    ``unit_scale`` asserts that ``per_tensor_scale`` is 1 and ``global_scale``
    is None or 1, so kernels may skip the global-scale multiply: with finite
    scales each E2M1 x E4M3 product has at most 6 significant bits and is
    exact in BF16 without rounding, whatever its sign. ``from_exportable`` sets
    it from the values; the constructor trusts the passed flag.
    """

    tensor_data_names = ["qdata", "scale", "per_tensor_scale"]
    tensor_attribute_names = [
        "block_size",
        "orig_dtype",
        "unit_scale",
        "act_dtype",
    ]
    optional_tensor_data_names = ["act_per_tensor_scale", "global_scale"]

    def __new__(
        cls,
        qdata,
        scale,
        per_tensor_scale,
        block_size=16,
        orig_dtype=torch.bfloat16,
        unit_scale=False,
        act_dtype="nvfp4",
        act_per_tensor_scale=None,
        global_scale=None,
    ):
        if qdata.dtype != torch.uint8 or qdata.ndim != 2 or block_size != 16:
            raise ValueError(
                "CUDA NVFP4 requires 2D packed uint8 weights and block_size=16"
            )
        n, half_k = qdata.shape
        if half_k % 8:
            raise ValueError("CUDA NVFP4 K must be a multiple of 16")
        if scale.shape != (n, half_k // 8) or scale.dtype != torch.uint8:
            raise ValueError("CUDA NVFP4 scale shape must be (N, K/16) uint8")
        if not orig_dtype.is_floating_point:
            raise ValueError("NVFP4 output dtype must be floating point")
        if act_dtype not in ACT_DTYPES:
            raise ValueError(f"CUDA NVFP4 act_dtype must be one of {ACT_DTYPES}")
        if act_dtype in ("mxfp8", "mxfp8_prefill") and half_k % 16:
            raise ValueError(f"CUDA NVFP4 act_dtype {act_dtype} requires K % 32 == 0")
        if per_tensor_scale.numel() not in (1, n):
            raise ValueError(
                "CUDA NVFP4 per_tensor_scale must be scalar or have N values"
            )
        if per_tensor_scale.dtype != torch.float32:
            raise ValueError("CUDA NVFP4 per_tensor_scale must be float32")
        if scale.device != qdata.device or per_tensor_scale.device != qdata.device:
            raise ValueError("CUDA NVFP4 fields must be on one device")
        if act_per_tensor_scale is not None:
            act_per_tensor_scale = _act_scale_tensor(act_per_tensor_scale, qdata)
        if global_scale is not None:
            global_scale = _global_scale_tensor(global_scale, qdata)
        qdata, scale = qdata.contiguous(), scale.contiguous()
        per_tensor_scale = per_tensor_scale.reshape(
            (1, 1) if per_tensor_scale.numel() == 1 else (-1,)
        ).contiguous()
        obj = torch.Tensor._make_wrapper_subclass(
            cls,
            (n, half_k * 2),
            dtype=orig_dtype,
            device=qdata.device,
            requires_grad=False,
        )
        obj.qdata, obj.scale, obj.per_tensor_scale = qdata, scale, per_tensor_scale
        obj.block_size, obj.orig_dtype = block_size, orig_dtype
        obj.unit_scale, obj.act_per_tensor_scale = unit_scale, act_per_tensor_scale
        obj.act_dtype = act_dtype
        obj.global_scale = global_scale
        return obj

    @classmethod
    def from_exportable(cls, w) -> "CudaNVFP4Tensor":
        """Repack a portable ``ExportableNVFP4Tensor`` (uint32 ``qdata``).

        Packing takes ownership of ``w``'s ``qdata``: the packed tensor aliases
        it without a copy, so mutating or reloading it afterwards is
        unsupported (the export flow replaces the module's weight, so nothing
        reloads it). ``scale`` and ``per_tensor_scale``, whose values packing
        checks once (``unit_scale`` is inferred from them), are copied, so
        reloading the source can neither bypass those checks nor change the
        packed weight; a source packed twice (e.g. a tied embedding and LM
        head) stores two scale copies."""
        # Infer once on materialized weights. Fake reconstruction receives the
        # serialized metadata through __new__, without reading tensor values.
        real = w.scale.device.type != "meta" and not is_fake(w.scale)
        global_scale = getattr(w, "global_scale", None)
        unit_scale = (
            real
            and not is_fake(w.per_tensor_scale)
            and bool(torch.all(w.per_tensor_scale == 1).item())
            and (global_scale is None or float(global_scale) == 1.0)
        )
        packed = cls(
            w.qdata.contiguous().view(torch.uint8),
            w.scale.clone(),
            w.per_tensor_scale.clone(),
            w.block_size,
            w.orig_dtype,
            unit_scale,
            act_per_tensor_scale=w.act_per_tensor_scale,
            global_scale=global_scale,
        )
        # After the constructor's dtype checks: the scale is uint8 here.
        nan = torch.nonzero((packed.scale & 0x7F) == 0x7F) if real else []
        if len(nan):
            row, block = nan[0].tolist()
            raise ValueError(
                "NVFP4 E4M3 scales must be finite (no 0x7F/0xFF bytes): scale "
                f"{tuple(packed.scale.shape)} has one at row {row}, block {block}"
            )
        return packed

    @classmethod
    def fuse_along_output(cls, weights):
        # Fusing projections (e.g. gate/up) requires concatenating their packed
        # data and block scales together. Keep differing global scales per output
        # row so the fused weights need no requantization.
        weights = list(weights)
        if not weights:
            raise ValueError("CUDA NVFP4 fusion requires at least one weight")
        if any(not isinstance(w, cls) for w in weights):
            raise TypeError("CUDA NVFP4 fusion requires NVFP4 weights")
        first = weights[0]
        act = first.act_per_tensor_scale
        if any(
            w.shape[1] != first.shape[1]
            or w.orig_dtype != first.orig_dtype
            or w.device != first.device
            or (w.act_per_tensor_scale is None) != (act is None)
            or (act is not None and not torch.equal(w.act_per_tensor_scale, act))
            or w.act_dtype != first.act_dtype
            for w in weights[1:]
        ):
            raise ValueError(
                "CUDA NVFP4 fusion requires matching K, dtype, device, activation "
                "scale and activation dtype"
            )
        if any(
            (w.global_scale is None) != (first.global_scale is None) for w in weights
        ):
            raise ValueError(
                "CUDA NVFP4 fusion requires global scales on all weights or none"
            )
        if len(weights) == 1:
            return first
        gs = first.global_scale
        if gs is not None and not all(
            w.global_scale.numel() == 1 and torch.equal(w.global_scale, gs)
            for w in weights
        ):
            gs = torch.cat(
                [w.global_scale.reshape(-1).expand(w.shape[0]) for w in weights]
            )
        pts = first.per_tensor_scale
        if not all(
            w.per_tensor_scale.numel() == 1 and torch.equal(w.per_tensor_scale, pts)
            for w in weights
        ):
            pts = torch.cat(
                [w.per_tensor_scale.reshape(-1).expand(w.shape[0]) for w in weights]
            )
        return cls(
            torch.cat([w.qdata for w in weights]),
            torch.cat([w.scale for w in weights]),
            pts,
            first.block_size,
            first.orig_dtype,
            all(w.unit_scale for w in weights),
            first.act_dtype,
            act_per_tensor_scale=act,
            global_scale=gs,
        )

    def dequantize(self, output_dtype=None):
        # Imported on use: torchao's mx_formats kernels may query the device
        # on import, which would initialize CUDA when the backend is imported.
        from torchao.prototype.mx_formats.kernels import (
            f4_unpacked_to_f32,
            unpack_uint4,
        )

        values = f4_unpacked_to_f32(unpack_uint4(self.qdata))
        s = self.scale.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=1)
        if self.global_scale is not None:
            factor = s / self.global_scale.reshape(-1, 1).expand_as(s)
        else:
            factor = s * self.per_tensor_scale.reshape(-1, 1)
        return (values * factor).to(output_dtype or self.orig_dtype)

    def with_act_dtype(self, act_dtype):
        return type(self)(
            self.qdata,
            self.scale,
            self.per_tensor_scale,
            self.block_size,
            self.orig_dtype,
            self.unit_scale,
            act_dtype,
            act_per_tensor_scale=self.act_per_tensor_scale,
            global_scale=self.global_scale,
        )

    def routed_as(self, act_dtype):
        """This weight computing with ``act_dtype``, for the dispatch to route
        an ``mxfp8_prefill`` linear: the same field tensors, without the
        constructor's normalizing views, so a traced graph gains no op."""
        if act_dtype not in ("bf16", "mxfp8"):
            raise ValueError("CUDA NVFP4 weights route only as bf16 or mxfp8")
        obj = torch.Tensor._make_wrapper_subclass(
            type(self),
            self.shape,
            dtype=self.dtype,
            device=self.device,
            requires_grad=False,
        )
        obj.qdata, obj.scale = self.qdata, self.scale
        obj.per_tensor_scale = self.per_tensor_scale
        obj.block_size, obj.orig_dtype = self.block_size, self.orig_dtype
        obj.unit_scale = self.unit_scale
        obj.act_per_tensor_scale = self.act_per_tensor_scale
        obj.act_dtype = act_dtype
        obj.global_scale = self.global_scale
        return obj

    def to(self, *args, **kwargs):
        kwargs = self._get_to_kwargs(*args, **kwargs)
        device, dtype = kwargs["device"], kwargs["dtype"]
        act = self.act_per_tensor_scale
        gs = self.global_scale
        return type(self)(
            self.qdata.to(device),
            self.scale.to(device),
            self.per_tensor_scale.to(device),
            self.block_size,
            dtype,
            self.unit_scale,
            self.act_dtype,
            act_per_tensor_scale=None if act is None else act.to(device),
            global_scale=None if gs is None else gs.to(device),
        )


torch.serialization.add_safe_globals([CudaNVFP4Tensor])
