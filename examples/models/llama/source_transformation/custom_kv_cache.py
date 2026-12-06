# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
import math
from enum import Enum
from typing import Optional, Tuple

import torch
import torch.nn as nn
from executorch.examples.models.llama.attention import (
    _create_causal_mask_for_ring_buffer,
    CachePositionsManager,
    KVCache,
    RingKVCache,
)

from torch.ao.quantization.fx._decomposed import quantized_decomposed_lib  # noqa: F401


"""
 Heavily "inspired" by AO's implementation of the same in torchao/_models/llama/model.py
"""


# Doesnt have to abide by affine quantizaiton laws
# However, if we do implement quantized sdpa, then this might be handy
class QuantizedCacheType(Enum):
    AffineSymmetric = 0
    AffineAsymmetric = 1
    AffineSymmetricGroupWise = 2
    AffineAsymmetricGroupWise = 3


class QuantizedKVCache(nn.Module):
    def __init__(
        self,
        max_batch_size,
        max_context_length,
        n_heads,
        head_dim,
        cache_type: QuantizedCacheType = QuantizedCacheType.AffineSymmetric,
        use_custom_update_cache_op: bool = False,
        return_float_values: bool = True,
    ):
        super().__init__()
        if cache_type not in (
            QuantizedCacheType.AffineSymmetric,
            QuantizedCacheType.AffineAsymmetric,
        ):
            raise ValueError(
                f"Only affine symmetric and asymmetric cache types are supported: got {cache_type}"
            )

        # For now supporting int8 only
        self.use_custom_update_cache_op = use_custom_update_cache_op
        self.quantized_cache_dtype = torch.int8
        self.cache_fp_type = torch.float32
        self.return_float_values = return_float_values
        self.max_context_length = max_context_length
        cache_shape = (max_batch_size, max_context_length, n_heads, head_dim)
        scale_shape = (max_batch_size, max_context_length, n_heads, 1)
        self.register_buffer(
            "k_cache", torch.zeros(cache_shape, dtype=self.quantized_cache_dtype)
        )
        self.register_buffer(
            "v_cache", torch.zeros(cache_shape, dtype=self.quantized_cache_dtype)
        )
        self.register_buffer(
            "k_cache_scales", torch.ones(scale_shape, dtype=torch.float32)
        )
        self.register_buffer(
            "v_cache_scales", torch.ones(scale_shape, dtype=torch.float32)
        )
        if cache_type == QuantizedCacheType.AffineAsymmetric:
            self.register_buffer(
                "k_cache_zero_points", torch.ones(scale_shape, dtype=torch.int8)
            )
            self.register_buffer(
                "v_cache_zero_points", torch.ones(scale_shape, dtype=torch.int8)
            )
        self.cache_type = cache_type

    def _quantize(self, value):
        (
            scales,
            zero_points,
        ) = torch.ops.quantized_decomposed.choose_qparams_per_token_asymmetric.default(
            value, self.quantized_cache_dtype
        )
        quantized_value = torch.ops.quantized_decomposed.quantize_per_token(
            value,
            scales,
            zero_points,
            torch.iinfo(self.quantized_cache_dtype).min,
            torch.iinfo(self.quantized_cache_dtype).max,
            self.quantized_cache_dtype,
        )
        return quantized_value, scales, zero_points

    def _quantize_and_update(self, input_pos, k_val, v_val, indices=None):
        quantized_k_val, k_scales, k_zero_points = self._quantize(k_val)
        quantized_v_val, v_scales, v_zero_points = self._quantize(v_val)

        k_scales = k_scales.to(torch.float32)
        k_zero_points = k_zero_points.to(self.quantized_cache_dtype)
        v_scales = v_scales.to(torch.float32)
        v_zero_points = v_zero_points.to(self.quantized_cache_dtype)

        if self.use_custom_update_cache_op:
            start_pos = input_pos[0].item()
            if indices is not None:
                _ = torch.ops.llama.update_cache_with_indices(
                    quantized_k_val, self.k_cache, start_pos, indices
                )
                _ = torch.ops.llama.update_cache_with_indices(
                    k_scales, self.k_cache_scales, start_pos, indices
                )
                _ = torch.ops.llama.update_cache_with_indices(
                    k_zero_points, self.k_cache_zero_points, start_pos, indices
                )
                _ = torch.ops.llama.update_cache_with_indices(
                    quantized_v_val, self.v_cache, start_pos, indices
                )
                _ = torch.ops.llama.update_cache_with_indices(
                    v_scales, self.v_cache_scales, start_pos, indices
                )
                _ = torch.ops.llama.update_cache_with_indices(
                    v_zero_points, self.v_cache_zero_points, start_pos, indices
                )
            else:
                _ = torch.ops.llama.update_cache(
                    quantized_k_val, self.k_cache, start_pos
                )
                _ = torch.ops.llama.update_cache(
                    k_scales, self.k_cache_scales, start_pos
                )
                _ = torch.ops.llama.update_cache(
                    k_zero_points, self.k_cache_zero_points, start_pos
                )
                _ = torch.ops.llama.update_cache(
                    quantized_v_val, self.v_cache, start_pos
                )
                _ = torch.ops.llama.update_cache(
                    v_scales, self.v_cache_scales, start_pos
                )
                _ = torch.ops.llama.update_cache(
                    v_zero_points, self.v_cache_zero_points, start_pos
                )
        else:
            assert indices is None, "Indices not supported for this path"
            # Following is also broken because in prefill input_pos = [0]
            # but we need to update some slice of cache
            self.k_cache[:, input_pos] = quantized_k_val
            self.k_cache_scales[:, input_pos] = k_scales
            self.k_cache_zero_points[:, input_pos] = k_zero_points
            self.v_cache[:, input_pos] = quantized_v_val
            self.v_cache_scales[:, input_pos] = v_scales
            self.v_cache_zero_points[:, input_pos] = v_zero_points

    def _update_and_return_float_values(self, input_pos, k_val, v_val, indices=None):
        self._quantize_and_update(input_pos, k_val, v_val, indices)

        k_out = torch.ops.quantized_decomposed.dequantize_per_token(
            self.k_cache,
            self.k_cache_scales.to(torch.float64),
            self.k_cache_zero_points.to(torch.int64),
            torch.iinfo(self.quantized_cache_dtype).min,
            torch.iinfo(self.quantized_cache_dtype).max,
            self.quantized_cache_dtype,
            self.cache_fp_type,
        )
        v_out = torch.ops.quantized_decomposed.dequantize_per_token(
            self.v_cache,
            self.v_cache_scales.to(torch.float64),
            self.v_cache_zero_points.to(torch.int64),
            torch.iinfo(self.quantized_cache_dtype).min,
            torch.iinfo(self.quantized_cache_dtype).max,
            self.quantized_cache_dtype,
            self.cache_fp_type,
        )

        # When returning float values we just use the last value
        # instead of dequantized value.
        start_pos = input_pos[0].item()
        if self.use_custom_update_cache_op:
            if indices is not None:
                _ = torch.ops.llama.update_cache_with_indices(
                    k_val, k_out, start_pos, indices
                )
                _ = torch.ops.llama.update_cache_with_indices(
                    v_val, v_out, start_pos, indices
                )
            else:
                _ = torch.ops.llama.update_cache(k_val, k_out, start_pos)
                _ = torch.ops.llama.update_cache(v_val, v_out, start_pos)
        else:
            k_out[:, input_pos] = k_val
            v_out[:, input_pos] = v_val

        return k_out, v_out

    def _update_and_return_quantized_values(
        self, input_pos, k_val, v_val, indices=None
    ):
        self._quantize_and_update(input_pos, k_val, v_val, indices)

        return self.k_cache, self.v_cache

    def update(self, input_pos, k_val, v_val, indices=None):
        """
        k_val, v_val: [B, H, S, D]
        return: [B, H, S, D]
        However the storage is [B, S, H, D] so we incur transpose in, transpose out
        This shall be removed by subsequent post-export graph pass
        """

        k_val = k_val.transpose(1, 2)
        v_val = v_val.transpose(1, 2)

        if self.return_float_values:
            k_out, v_out = self._update_and_return_float_values(
                input_pos, k_val, v_val, indices
            )
        else:
            k_out, v_out = self._update_and_return_quantized_values(
                input_pos, k_val, v_val, indices
            )
        return k_out.transpose(1, 2), v_out.transpose(1, 2)

    @classmethod
    def from_float(
        cls,
        kv_cache,
        cache_type: QuantizedCacheType,
        use_custom_update_cache_op: bool = False,
    ):
        max_batch_size, n_heads, max_context_length, head_dim = kv_cache.k_cache.shape
        if isinstance(kv_cache, CustomKVCache):
            # If replacing custom kv cache, then the shape is [B, S, H, D]
            max_batch_size, max_context_length, n_heads, head_dim = (
                kv_cache.k_cache.shape
            )
        return cls(
            max_batch_size,
            max_context_length,
            n_heads,
            head_dim,
            cache_type,
            use_custom_update_cache_op,
        )


class StaticQuantizedKVCache(nn.Module):
    def __init__(
        self,
        max_batch_size,
        max_context_length,
        n_heads,
        head_dim,
        scale: Optional[float] = None,
        use_custom_update_cache_op: bool = True,
        return_float_values: bool = True,
        use_per_channel: bool = True,
        dtype: torch.dtype = torch.float32,
        quantized_cache_dtype: torch.dtype = torch.int8,
    ):
        super().__init__()

        if quantized_cache_dtype not in (torch.int8, torch.int16):
            raise ValueError("Static KV cache storage must use INT8 or INT16")
        if scale is None:
            scale = 1.0 / torch.iinfo(quantized_cache_dtype).max
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Static KV cache scale must be finite and positive")

        self.use_custom_update_cache_op = use_custom_update_cache_op
        self.quantized_cache_dtype = quantized_cache_dtype
        self.return_float_values = return_float_values
        self.max_context_length = max_context_length
        self.use_per_channel = use_per_channel
        self.k_cache_scale = scale
        self.v_cache_scale = scale
        self.calibration_enabled = False
        cache_shape = (max_batch_size, max_context_length, n_heads, head_dim)
        scale_shape = (1, 1, 1, head_dim) if use_per_channel else (1,)
        self.register_buffer(
            "k_cache",
            torch.zeros(cache_shape, dtype=self.quantized_cache_dtype),
            persistent=False,
        )
        self.register_buffer(
            "v_cache",
            torch.zeros(cache_shape, dtype=self.quantized_cache_dtype),
            persistent=False,
        )
        self.register_buffer(
            "k_cache_scales",
            torch.full(scale_shape, scale, dtype=torch.float32),
        )
        self.register_buffer(
            "v_cache_scales",
            torch.full(scale_shape, scale, dtype=torch.float32),
        )
        self.register_buffer("k_calibration_cache", None, persistent=False)
        self.register_buffer("v_calibration_cache", None, persistent=False)
        self.register_buffer(
            "k_observed_max",
            torch.zeros(scale_shape, dtype=dtype),
            persistent=False,
        )
        self.register_buffer(
            "v_observed_max",
            torch.zeros(scale_shape, dtype=dtype),
            persistent=False,
        )

    def enable_calibration(self):
        self.calibration_enabled = True
        self.k_calibration_cache = self.k_observed_max.new_zeros(self.k_cache.shape)
        self.v_calibration_cache = self.v_observed_max.new_zeros(self.v_cache.shape)
        self.k_observed_max.zero_()
        self.v_observed_max.zero_()

    def finalize_calibration(self):
        if not self.calibration_enabled:
            raise RuntimeError("Static KV cache calibration is not enabled")
        if not torch.any(self.k_observed_max) or not torch.any(self.v_observed_max):
            raise RuntimeError("Static KV cache calibration observed no K/V values")

        qmax = torch.iinfo(self.quantized_cache_dtype).max
        k_scales = self.k_observed_max.to(self.k_cache_scales.dtype) / qmax
        v_scales = self.v_observed_max.to(self.v_cache_scales.dtype) / qmax
        if torch.any(k_scales == 0) or torch.any(v_scales == 0):
            qparam_scope = "channel" if self.use_per_channel else "cache"
            logging.warning(
                "Static KV cache calibration observed an all-zero K/V %s; "
                "using the smallest positive scale.",
                qparam_scope,
            )
        # This floor prevents division by zero; it is not an accuracy threshold.
        self.k_cache_scales.copy_(
            k_scales.clamp_min(torch.finfo(self.k_cache_scales.dtype).tiny)
        )
        self.v_cache_scales.copy_(
            v_scales.clamp_min(torch.finfo(self.v_cache_scales.dtype).tiny)
        )
        if not self.use_per_channel:
            self.k_cache_scale = self.k_cache_scales.item()
            self.v_cache_scale = self.v_cache_scales.item()
        self.calibration_enabled = False
        self.k_calibration_cache = None
        self.v_calibration_cache = None
        self.k_cache.zero_()
        self.v_cache.zero_()

    def _observe_and_update(self, input_pos, k_val, v_val):
        if self.k_calibration_cache is None or self.v_calibration_cache is None:
            raise RuntimeError("Static KV cache calibration is not enabled")
        if self.use_per_channel:
            k_max = k_val.detach().abs().amax(dim=(0, 1, 2), keepdim=True)
            v_max = v_val.detach().abs().amax(dim=(0, 1, 2), keepdim=True)
        else:
            k_max = k_val.detach().abs().amax().reshape_as(self.k_observed_max)
            v_max = v_val.detach().abs().amax().reshape_as(self.v_observed_max)
        self.k_observed_max.copy_(torch.maximum(self.k_observed_max, k_max))
        self.v_observed_max.copy_(torch.maximum(self.v_observed_max, v_max))
        self.k_calibration_cache[:, input_pos] = k_val
        self.v_calibration_cache[:, input_pos] = v_val
        return self.k_calibration_cache, self.v_calibration_cache

    def _quantize(self, value, scale):
        if self.use_per_channel:
            qmin = torch.iinfo(self.quantized_cache_dtype).min
            qmax = torch.iinfo(self.quantized_cache_dtype).max
            return torch.clamp(torch.round(value / scale), qmin, qmax).to(
                self.quantized_cache_dtype
            )
        return torch.ops.quantized_decomposed.quantize_per_tensor.default(
            value,
            scale,
            0,
            torch.iinfo(self.quantized_cache_dtype).min,
            torch.iinfo(self.quantized_cache_dtype).max,
            self.quantized_cache_dtype,
        )

    def _dequantize(self, value, scale, dtype):
        if self.use_per_channel:
            return value.to(dtype) * scale.to(dtype)
        dequantized = torch.ops.quantized_decomposed.dequantize_per_tensor.default(
            value,
            scale,
            0,
            torch.iinfo(self.quantized_cache_dtype).min,
            torch.iinfo(self.quantized_cache_dtype).max,
            self.quantized_cache_dtype,
        )
        return dequantized if dtype == torch.float32 else dequantized.to(dtype)

    def _update_cache(self, value, cache, input_pos, indices=None):
        start_pos = input_pos[0].item()
        if self.use_custom_update_cache_op:
            if indices is not None:
                _ = torch.ops.llama.update_cache_with_indices(
                    value, cache, start_pos, indices
                )
            else:
                _ = torch.ops.llama.update_cache(value, cache, start_pos)
        else:
            assert indices is None, "Indices not supported for this path"
            cache[:, input_pos] = value

    def _quantize_and_update(self, input_pos, k_val, v_val, indices=None):
        k_scale = self.k_cache_scales if self.use_per_channel else self.k_cache_scale
        v_scale = self.v_cache_scales if self.use_per_channel else self.v_cache_scale
        quantized_k_val = self._quantize(k_val, k_scale)
        quantized_v_val = self._quantize(v_val, v_scale)

        self._update_cache(quantized_k_val, self.k_cache, input_pos, indices)
        self._update_cache(quantized_v_val, self.v_cache, input_pos, indices)

    def _update_and_return_float_values(self, input_pos, k_val, v_val, indices=None):
        self._quantize_and_update(input_pos, k_val, v_val, indices)

        k_scale = self.k_cache_scales if self.use_per_channel else self.k_cache_scale
        v_scale = self.v_cache_scales if self.use_per_channel else self.v_cache_scale
        k_out = self._dequantize(self.k_cache, k_scale, k_val.dtype)
        v_out = self._dequantize(self.v_cache, v_scale, v_val.dtype)

        self._update_cache(k_val, k_out, input_pos, indices)
        self._update_cache(v_val, v_out, input_pos, indices)

        return k_out, v_out

    def _update_and_return_quantized_values(
        self, input_pos, k_val, v_val, indices=None
    ):
        self._quantize_and_update(input_pos, k_val, v_val, indices)

        return self.k_cache, self.v_cache

    def update(self, input_pos, k_val, v_val, indices=None):
        """
        k_val, v_val: [B, H, S, D]
        return: [B, H, S, D]
        Storage is [B, S, H, D], with static per-head-dim or per-tensor qparams.
        """

        k_val = k_val.transpose(1, 2)
        v_val = v_val.transpose(1, 2)

        if self.calibration_enabled:
            if indices is not None:
                raise ValueError("Static KV calibration does not support indices")
            k_out, v_out = self._observe_and_update(input_pos, k_val, v_val)
        elif self.return_float_values:
            k_out, v_out = self._update_and_return_float_values(
                input_pos, k_val, v_val, indices
            )
        else:
            k_out, v_out = self._update_and_return_quantized_values(
                input_pos, k_val, v_val, indices
            )
        return k_out.transpose(1, 2), v_out.transpose(1, 2)

    @classmethod
    def from_float(
        cls,
        kv_cache,
        scale: Optional[float] = None,
        use_custom_update_cache_op: bool = True,
        use_per_channel: bool = True,
        quantized_cache_dtype: torch.dtype = torch.int8,
    ):
        if isinstance(kv_cache, CustomKVCache):
            max_batch_size, max_context_length, n_heads, head_dim = (
                kv_cache.k_cache.shape
            )
        else:
            max_batch_size, n_heads, max_context_length, head_dim = (
                kv_cache.k_cache.shape
            )
        return cls(
            max_batch_size,
            max_context_length,
            n_heads,
            head_dim,
            scale=scale,
            use_custom_update_cache_op=use_custom_update_cache_op,
            use_per_channel=use_per_channel,
            dtype=kv_cache.k_cache.dtype,
            quantized_cache_dtype=quantized_cache_dtype,
        )


def replace_kv_cache_with_quantized_kv_cache(module):
    try:
        op = torch.ops.quantized_decomposed.quantize_per_token.out
        assert op is not None
    except:
        import glob

        import executorch
        from executorch.extension.pybindings import portable_lib  # noqa # usort: skip

        # Ideally package is installed in only one location but usage of
        # PYATHONPATH can result in multiple locations.
        # ATM this is mainly used in CI for qnn runner. Will need to revisit this
        executorch_package_path = executorch.__path__[-1]
        libs = list(
            glob.glob(
                f"{executorch_package_path}/**/*quantized_ops_aot_lib.*",
                recursive=True,
            )
        )
        assert len(libs) == 1, f"Expected 1 library but got {len(libs)}"
        logging.info(f"Loading custom ops library: {libs[0]}")
        torch.ops.load_library(libs[0])
        op = torch.ops.quantized_decomposed.quantize_per_token.out
        assert op is not None
    # This is needed to ensure that custom ops are registered
    from executorch.extension.llm.custom_ops import custom_ops  # noqa: F401

    logging.info(
        "Replacing KVCache with QuantizedKVCache. This modifies the model in place."
    )
    return _replace_kv_cache_with_quantized_kv_cache(module)


def _replace_kv_cache_with_quantized_kv_cache(module):
    for name, child in module.named_children():
        # The ring and sink caches subclass the plain caches matched last, and
        # a plain quantized cache would silently drop their ring and mask.
        if isinstance(child, QuantizedKVCache):
            continue
        elif isinstance(child, CustomKVCacheWithAttentionSink):
            setattr(
                module,
                name,
                QuantizedKVCacheWithAttentionSink.from_custom_kv_cache_with_attention_sink(
                    child,
                    QuantizedCacheType.AffineAsymmetric,
                    use_custom_update_cache_op=True,
                ),
            )
        elif isinstance(child, (CustomRingKVCache, RingKVCache)):
            setattr(
                module,
                name,
                QuantizedRingKVCache.from_float(
                    child,
                    QuantizedCacheType.AffineAsymmetric,
                    use_custom_update_cache_op=True,
                ),
            )
        elif getattr(child, "is_ring_buffer", False):
            raise NotImplementedError(
                f"{type(child).__name__} is a ring buffer with no quantized "
                "counterpart, and quantizing it as a plain cache would drop its "
                "ring and mask. Apply replace_kv_cache_with_custom_kv_cache "
                "first, or leave the KV cache in float."
            )
        elif isinstance(child, KVCache) or isinstance(child, CustomKVCache):
            setattr(
                module,
                name,
                QuantizedKVCache.from_float(
                    child,
                    QuantizedCacheType.AffineAsymmetric,
                    use_custom_update_cache_op=True,
                ),
            )
        else:
            _replace_kv_cache_with_quantized_kv_cache(child)
    return module


def replace_kv_cache_with_static_quantized_kv_cache(
    module,
    scale: Optional[float] = None,
    use_custom_update_cache_op: bool = True,
    use_per_channel: bool = True,
    quantized_cache_dtype: torch.dtype = torch.int8,
):
    if use_custom_update_cache_op:
        from executorch.extension.llm.custom_ops import custom_ops  # noqa: F401

    return _replace_kv_cache_with_static_quantized_kv_cache(
        module,
        scale,
        use_custom_update_cache_op,
        use_per_channel,
        quantized_cache_dtype,
    )


def _replace_kv_cache_with_static_quantized_kv_cache(
    module,
    scale: Optional[float],
    use_custom_update_cache_op: bool,
    use_per_channel: bool,
    quantized_cache_dtype: torch.dtype,
):
    for name, child in module.named_children():
        if isinstance(child, KVCache) or isinstance(child, CustomKVCache):
            if type(child) not in (KVCache, CustomKVCache):
                raise ValueError(
                    "Static quantized KV cache does not support specialized "
                    f"cache type {type(child).__name__}"
                )
            cache = StaticQuantizedKVCache.from_float(
                child,
                scale=scale,
                use_custom_update_cache_op=use_custom_update_cache_op,
                use_per_channel=use_per_channel,
                quantized_cache_dtype=quantized_cache_dtype,
            )
            setattr(module, name, cache)
            logging.debug(
                "Replacing KVCache with StaticQuantizedKVCache. This modifies the "
                "model in place. use_custom_update_cache_op=%s, use_per_channel=%s, "
                "quantized_cache_dtype=%s, initial_scale=%s",
                cache.use_custom_update_cache_op,
                cache.use_per_channel,
                cache.quantized_cache_dtype,
                cache.k_cache_scale,
            )
        else:
            _replace_kv_cache_with_static_quantized_kv_cache(
                child,
                scale,
                use_custom_update_cache_op,
                use_per_channel,
                quantized_cache_dtype,
            )
    return module


def enable_static_kv_cache_calibration(module):
    caches = [
        child for child in module.modules() if isinstance(child, StaticQuantizedKVCache)
    ]
    if not caches:
        raise ValueError("No StaticQuantizedKVCache modules found for calibration")
    for cache in caches:
        cache.enable_calibration()
    return caches


def finalize_static_kv_cache_calibration(module):
    caches = [
        child for child in module.modules() if isinstance(child, StaticQuantizedKVCache)
    ]
    if not caches:
        raise ValueError("No StaticQuantizedKVCache modules found for calibration")
    for cache in caches:
        cache.finalize_calibration()
    return caches


class CustomKVCache(nn.Module):
    def __init__(
        self,
        max_batch_size: int,
        max_context_length: int,
        n_heads: int,
        head_dim: int,
        dtype=torch.float32,
    ):
        super().__init__()
        self.max_context_length = max_context_length
        cache_shape = (max_batch_size, max_context_length, n_heads, head_dim)

        self.max_batch_size = max_batch_size
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.register_buffer(
            "k_cache", torch.zeros(cache_shape, dtype=dtype, device="cpu")
        )
        self.register_buffer(
            "v_cache", torch.zeros(cache_shape, dtype=dtype, device="cpu")
        )

    def update(
        self,
        input_pos: torch.Tensor,
        k_val: torch.Tensor,
        v_val: torch.Tensor,
        indices: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # input_pos: [S], k_val: [B, H, S, D]
        k_val = k_val.transpose(1, 2)
        v_val = v_val.transpose(1, 2)
        start_pos = input_pos[0].item()

        if indices is not None:
            _ = torch.ops.llama.update_cache_with_indices(
                k_val, self.k_cache, start_pos, indices
            )
            _ = torch.ops.llama.update_cache_with_indices(
                v_val, self.v_cache, start_pos, indices
            )
        else:
            _ = torch.ops.llama.update_cache(k_val, self.k_cache, start_pos)
            _ = torch.ops.llama.update_cache(v_val, self.v_cache, start_pos)

        return (
            self.k_cache.transpose(1, 2),
            self.v_cache.transpose(1, 2),
        )


def replace_kv_cache_with_custom_kv_cache(module):
    """
    Replace KVCache with CustomKVCache. This modifies the model in place.
    At the moment custom kv cache only supports cache with shape
    [B, S, H, D] as opposed to [B, H, S, D]
    This is because the custom op treats second dim as sequence dim.
    Future work: support [B, H, S, D]
    """
    logging.info(
        "Replacing KVCache with CustomKVCache. This modifies the model in place."
    )
    return _replace_kv_cache_with_custom_kv_cache(module)


def _replace_kv_cache_with_custom_kv_cache(module):
    # Import here to avoid circular imports
    from executorch.examples.models.llama.source_transformation.attention_sink import (
        KVCacheWithAttentionSink,
    )

    for name, child in module.named_children():
        if isinstance(child, KVCacheWithAttentionSink):
            # Replace with custom op variant for performance
            setattr(
                module,
                name,
                CustomKVCacheWithAttentionSink.from_kv_cache_with_attention_sink(child),
            )
            # If parent has SDPACustom, enable explicit mask mode
            sdpa = getattr(module, "SDPA", None)
            if sdpa is not None and hasattr(sdpa, "use_attention_mask"):
                sdpa.use_attention_mask = True
        elif isinstance(child, RingKVCache):
            # RingKVCache (e.g., from attention sink with sink_size=0) needs
            # CustomRingKVCache, not plain CustomKVCache
            setattr(
                module,
                name,
                CustomRingKVCache(
                    child.max_batch_size,
                    child.window_size,
                    child.n_heads,
                    child.head_dim,
                    dtype=child.k_cache.dtype,
                ),
            )
            sdpa = getattr(module, "SDPA", None)
            if sdpa is not None and hasattr(sdpa, "use_attention_mask"):
                sdpa.use_attention_mask = True
        elif isinstance(child, KVCache):
            cache_shape = child.k_cache.shape
            cache_dtype = child.k_cache.dtype
            max_batch_size, n_heads, max_context_length, head_dim = cache_shape
            setattr(
                module,
                name,
                CustomKVCache(
                    max_batch_size,
                    max_context_length,
                    n_heads,
                    head_dim,
                    dtype=cache_dtype,
                ),
            )
        else:
            _replace_kv_cache_with_custom_kv_cache(child)
    return module


class QuantizedRingKVCache(QuantizedKVCache):
    def __init__(
        self,
        max_batch_size,
        max_context_length,
        n_heads,
        head_dim,
        cache_type: QuantizedCacheType = QuantizedCacheType.AffineSymmetric,
        use_custom_update_cache_op: bool = False,
        return_float_values: bool = True,
    ):
        # Look at attention.py for explanation on why max_context_length * 2
        super().__init__(
            max_batch_size,
            max_context_length * 2,
            n_heads,
            head_dim,
            cache_type,
            use_custom_update_cache_op,
            return_float_values,
        )
        self.cache_positions_manager = CachePositionsManager(self.max_context_length)
        self.is_ring_buffer = True
        self.window_size = max_context_length

    def create_causal_mask_for_ring_buffer(self, start_pos, seq_len):
        cache_positions = self.cache_positions_manager.cache_positions
        return _create_causal_mask_for_ring_buffer(
            cache_positions, self.window_size, start_pos, seq_len
        )

    def update(self, input_pos, k_val, v_val):
        """
        k_val, v_val: [B, H, S, D]
        return: [B, H, S, D]
        However the storage is [B, S, H, D] so we incur transpose in, transpose out
        This shall be removed by subsequent post-export graph pass
        """
        # Need to transpose for two reasons
        # 1. kv cache is stored as [B, S, H, D]
        # 2. If seq_len = k_val.size(2), we wont be able be able to optimize
        #    away transpose at the output of k, v projection
        seq_len = k_val.transpose(1, 2).size(1)
        assert seq_len <= self.k_cache.size(
            1
        ), f"Update sequence length({seq_len}) for kv cache must be smaller than the cache size({self.k_cache.size(2)})"
        indices = self.cache_positions_manager.calculate_positions_and_update_indices(
            input_pos, seq_len
        )
        indices = indices.unsqueeze(0)

        return super().update(input_pos, k_val, v_val, indices)

    @classmethod
    def from_float(
        cls,
        kv_cache,
        cache_type: QuantizedCacheType,
        use_custom_update_cache_op: bool = False,
    ):
        if isinstance(kv_cache, CustomKVCache):
            max_batch_size, cache_size, n_heads, head_dim = kv_cache.k_cache.shape
        else:
            max_batch_size, n_heads, cache_size, head_dim = kv_cache.k_cache.shape
        assert cache_size == 2 * kv_cache.window_size, (
            f"Expected a ring of 2 * window_size={2 * kv_cache.window_size} "
            f"slots, got {cache_size}"
        )
        return cls(
            max_batch_size,
            kv_cache.window_size,
            n_heads,
            head_dim,
            cache_type,
            use_custom_update_cache_op,
        )

    @classmethod
    def from_quantized_kv_cache(
        cls,
        kv_cache,
        sliding_window_size,
    ):
        assert isinstance(
            kv_cache, QuantizedKVCache
        ), "For QuantizedRingKVCache expect QuantizedKVCache as input kv_cache"
        max_batch_size, _, n_heads, head_dim = kv_cache.k_cache.shape
        return cls(
            max_batch_size,
            sliding_window_size,
            n_heads,
            head_dim,
            kv_cache.cache_type,
            kv_cache.use_custom_update_cache_op,
            kv_cache.return_float_values,
        )


class QuantizedKVCacheWithAttentionSink(QuantizedKVCache):
    """Quantized counterpart of CustomKVCacheWithAttentionSink.

    Same slot layout, ring and mask. Entries are int8, quantized per token and
    head (affine asymmetric), with float32 scales and int8 zero points. Writes
    land at arbitrary slots through update_cache_with_indices.
    """

    def __init__(
        self,
        max_batch_size,
        max_context_length,
        n_heads,
        head_dim,
        window_size,
        sink_size,
        cache_type: QuantizedCacheType = QuantizedCacheType.AffineAsymmetric,
        use_custom_update_cache_op: bool = True,
        return_float_values: bool = True,
    ):
        if cache_type != QuantizedCacheType.AffineAsymmetric:
            raise ValueError(
                f"QuantizedKVCacheWithAttentionSink stores zero points, so it "
                f"needs AffineAsymmetric, got {cache_type}"
            )
        if not use_custom_update_cache_op:
            raise ValueError(
                "Attention sink writes to arbitrary slots, which needs "
                "use_custom_update_cache_op for update_cache_with_indices"
            )
        super().__init__(
            max_batch_size,
            max_context_length,
            n_heads,
            head_dim,
            cache_type,
            use_custom_update_cache_op,
            return_float_values,
        )
        from executorch.examples.models.llama.source_transformation.attention_sink import (
            CachePositionsManagerWithSink,
        )

        self.cache_positions_manager = CachePositionsManagerWithSink(
            max_context_length, sink_size
        )
        self.is_ring_buffer = True
        self.window_size = window_size
        self.sink_size = sink_size

    def create_causal_mask_for_ring_buffer(self, start_pos, seq_len):
        cache_positions = self.cache_positions_manager.cache_positions
        if self.sink_size > 0:
            from executorch.examples.models.llama.source_transformation.attention_sink import (
                _create_causal_mask_for_attention_sink,
            )

            return _create_causal_mask_for_attention_sink(
                cache_positions, self.window_size, self.sink_size, start_pos, seq_len
            )
        else:
            return _create_causal_mask_for_ring_buffer(
                cache_positions, self.window_size, start_pos, seq_len
            )

    def update(self, input_pos, k_val, v_val):
        seq_len = k_val.transpose(1, 2).size(1)
        assert seq_len <= self.k_cache.size(
            1
        ), f"Update sequence length({seq_len}) for kv cache must be smaller than the cache size({self.k_cache.size(1)})"
        # Window tokens exceeding the ring would give update_cache_with_indices
        # duplicate indices; see CustomKVCacheWithAttentionSink.update.
        start_pos = input_pos[0].item()
        num_sink_tokens = max(0, min(seq_len, self.sink_size - start_pos))
        num_window_tokens = seq_len - num_sink_tokens
        assert num_window_tokens <= self.cache_positions_manager.ring_size, (
            f"Window tokens ({num_window_tokens}) exceed ring buffer capacity "
            f"({self.cache_positions_manager.ring_size}), which would cause "
            f"non-deterministic behavior with update_cache_with_indices"
        )
        indices = self.cache_positions_manager.calculate_positions_and_update_indices(
            input_pos, seq_len
        )
        indices = indices.unsqueeze(0)

        return super().update(input_pos, k_val, v_val, indices)

    @classmethod
    def from_custom_kv_cache_with_attention_sink(
        cls,
        kv_cache,
        cache_type: QuantizedCacheType = QuantizedCacheType.AffineAsymmetric,
        use_custom_update_cache_op: bool = True,
    ):
        # Sized from the source cache, so the slot layout carries over exactly.
        max_batch_size, max_context_length, n_heads, head_dim = kv_cache.k_cache.shape
        return cls(
            max_batch_size,
            max_context_length,
            n_heads,
            head_dim,
            kv_cache.window_size,
            kv_cache.sink_size,
            cache_type,
            use_custom_update_cache_op,
        )


class CustomKVCacheWithAttentionSink(CustomKVCache):
    """
    CustomKVCache variant for attention sink models.

    Uses the custom update_cache_with_indices op for performance while
    supporting sink tokens (fixed slots) + ring buffer (sliding window).
    Modeled after CustomRingKVCache but with CachePositionsManagerWithSink.
    """

    def __init__(
        self,
        max_batch_size,
        n_heads,
        head_dim,
        window_size,
        sink_size,
        dtype=torch.float32,
    ):
        # Total cache size: sink slots + ring buffer (2x window for wrap safety)
        total_cache_size = sink_size + window_size * 2
        super().__init__(max_batch_size, total_cache_size, n_heads, head_dim, dtype)
        from executorch.examples.models.llama.source_transformation.attention_sink import (
            CachePositionsManagerWithSink,
        )

        self.cache_positions_manager = CachePositionsManagerWithSink(
            total_cache_size, sink_size
        )
        self.is_ring_buffer = True
        self.window_size = window_size
        self.sink_size = sink_size

    def create_causal_mask_for_ring_buffer(self, start_pos, seq_len):
        cache_positions = self.cache_positions_manager.cache_positions
        if self.sink_size > 0:
            from executorch.examples.models.llama.source_transformation.attention_sink import (
                _create_causal_mask_for_attention_sink,
            )

            return _create_causal_mask_for_attention_sink(
                cache_positions, self.window_size, self.sink_size, start_pos, seq_len
            )
        else:
            return _create_causal_mask_for_ring_buffer(
                cache_positions, self.window_size, start_pos, seq_len
            )

    def update(self, input_pos, k_val, v_val):
        seq_len = k_val.transpose(1, 2).size(1)
        assert seq_len <= self.k_cache.size(
            1
        ), f"Update sequence length({seq_len}) for kv cache must be smaller than the cache size({self.k_cache.size(1)})"
        # Verify that window tokens don't exceed ring_size, which would cause
        # duplicate indices in update_cache_with_indices (scatter-style update).
        start_pos = input_pos[0].item()
        num_sink_tokens = max(0, min(seq_len, self.sink_size - start_pos))
        num_window_tokens = seq_len - num_sink_tokens
        assert num_window_tokens <= self.cache_positions_manager.ring_size, (
            f"Window tokens ({num_window_tokens}) exceed ring buffer capacity "
            f"({self.cache_positions_manager.ring_size}), which would cause "
            f"non-deterministic behavior with update_cache_with_indices"
        )
        indices = self.cache_positions_manager.calculate_positions_and_update_indices(
            input_pos, seq_len
        )
        indices = indices.unsqueeze(0)

        return super().update(input_pos, k_val, v_val, indices)

    @classmethod
    def from_kv_cache_with_attention_sink(cls, kv_cache):
        """Create from an existing KVCacheWithAttentionSink."""
        max_batch_size, n_heads, _, head_dim = kv_cache.k_cache.shape
        return cls(
            max_batch_size,
            n_heads,
            head_dim,
            kv_cache.window_size,
            kv_cache.sink_size,
            dtype=kv_cache.k_cache.dtype,
        )


class CustomRingKVCache(CustomKVCache):
    def __init__(
        self,
        max_batch_size,
        max_context_length,
        n_heads,
        head_dim,
        dtype=torch.float32,
    ):
        # Look at attention.py for explanation on why max_context_length * 2
        super().__init__(
            max_batch_size, max_context_length * 2, n_heads, head_dim, dtype
        )
        self.cache_positions_manager = CachePositionsManager(self.max_context_length)
        self.is_ring_buffer = True
        self.window_size = max_context_length

    def create_causal_mask_for_ring_buffer(self, start_pos, seq_len):
        cache_positions = self.cache_positions_manager.cache_positions
        return _create_causal_mask_for_ring_buffer(
            cache_positions, self.window_size, start_pos, seq_len
        )

    def update(self, input_pos, k_val, v_val):
        """
        k_val, v_val: [B, H, S, D]
        return: [B, H, S, D]
        However the storage is [B, S, H, D] so we incur transpose in, transpose out
        This shall be removed by subsequent post-export graph pass
        """
        # Need to transpose for two reasons
        # 1. kv cache is stored as [B, S, H, D]
        # 2. If seq_len = k_val.size(2), we wont be able be able to optimize
        #    away transpose at the output of k, v projection
        seq_len = k_val.transpose(1, 2).size(1)
        assert seq_len <= self.k_cache.size(
            1
        ), f"Update sequence length({seq_len}) for kv cache must be smaller than the cache size({self.k_cache.size(2)})"
        indices = self.cache_positions_manager.calculate_positions_and_update_indices(
            input_pos, seq_len
        )
        indices = indices.unsqueeze(0)

        return super().update(input_pos, k_val, v_val, indices)

    @classmethod
    def from_custom_kv_cache(
        cls,
        kv_cache,
        sliding_window_size,
    ):
        max_batch_size, n_heads, _, head_dim = kv_cache.k_cache.shape
        if isinstance(kv_cache, CustomKVCache):
            # If replacing custom kv cache, then the shape is [B, S, H, D]
            max_batch_size, _, n_heads, head_dim = kv_cache.k_cache.shape
        return cls(
            max_batch_size,
            sliding_window_size,
            n_heads,
            head_dim,
            dtype=kv_cache.k_cache.dtype,
        )


def _replace_kv_cache_with_ring_kv_cache(attention, layer_size):
    sliding_window_size = layer_size
    assert (
        getattr(attention, "kv_cache", None) is not None
    ), "Attention module must have kv_cache module"
    kv_cache = attention.kv_cache
    if isinstance(kv_cache, KVCache):
        attention.kv_cache = RingKVCache(
            kv_cache.max_batch_size,
            sliding_window_size,
            kv_cache.n_heads,
            kv_cache.head_dim,
            kv_cache.enable_dynamic_shape,
            kv_cache.k_cache.dtype,
        )
    elif isinstance(kv_cache, CustomKVCache):
        attention.kv_cache = CustomRingKVCache.from_custom_kv_cache(
            kv_cache, layer_size
        )
    elif isinstance(kv_cache, QuantizedKVCache):
        attention.kv_cache = QuantizedRingKVCache.from_quantized_kv_cache(
            kv_cache, layer_size
        )


def replace_kv_cache_with_ring_kv_cache(module, layer_sizes):
    # This is needed to ensure that custom ops are registered
    from executorch.extension.llm.custom_ops import custom_ops  # noqa: F401

    assert len(module.layers) >= len(
        layer_sizes
    ), f"Length of layer sizes {len(layer_sizes)} must match the number of layers in the module {len(module.layers)}."
    multiplier = len(module.layers) // len(layer_sizes)
    modulo = len(module.layers) % len(layer_sizes)
    assert (
        modulo == 0
    ), f"num layers specified must be multiple of model layers in order to specify pattern. pattern: {layer_sizes} model's num layers {len(module.layers)}"
    layer_sizes = layer_sizes * multiplier
    logging.info(
        f"Applying local sliding window attention with following pattern {layer_sizes}."
    )
    assert len(layer_sizes) == len(
        module.layers
    ), f"Length of layer sizes {len(layer_sizes)} must match the number of layers in the module {len(module.layers)}."
    for i, transformer_block in enumerate(module.layers):
        sliding_window_size = layer_sizes[i]
        if sliding_window_size == 0:
            continue
        assert (
            getattr(transformer_block, "attention", None) is not None
        ), f"Transfomer block must have attention module. Transformer block {transformer_block}"
        attention = transformer_block.attention
        _replace_kv_cache_with_ring_kv_cache(attention, sliding_window_size)
        # if attention's sdpa is custom sdpa then we have to make sure
        # it is not doing causal attention
        if "SDPACustom" in attention.SDPA.__class__.__name__:
            attention.SDPA.use_attention_mask = True
        # QuantizedSDPA has to store kv_cache in order to obtrain
        # scales and zero points for k and v cache.
        # So if we replcaed attention module's quantized kv cache with
        # QuantizedRingKVCache then we also have to replace attention's
        # SDPA module kv_cache so that it refers to the same kv_cache
        if "QuantizedSDPA" in attention.SDPA.__class__.__name__:
            attention.SDPA.use_attention_mask = True
            attention.SDPA.kv_cache = attention.kv_cache
    return module
