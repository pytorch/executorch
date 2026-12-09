# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Recorded ops, keyed by the name their packages are written under."""

from collections.abc import Callable
from dataclasses import dataclass

from executorch.backends.native.test.samples import (
    argmax,
    bilinear_aa,
    attention,
    conv3d,
    core_ops,
    elu,
    embedding,
    gdn,
    gelu,
    global_max,
    glu,
    linear,
    log10,
    matmul,
    moe,
    pad_pool,
    reflection_pad,
    resize,
    silu,
)
from executorch.backends.native.test.samples.cases import Case
from executorch.backends.native.test.samples.record import DTYPES


@dataclass(frozen=True)
class Op:
    cases: Callable[[], list[Case]]
    dtypes: tuple[str, ...] = tuple(DTYPES)
    include_by_default: bool = True


def ops() -> dict[str, Op]:
    return {
        "conv3d": Op(conv3d.cases, dtypes=("f32",)),
        "high_rank_shape": Op(conv3d.shape_cases, dtypes=("f32",)),
        "bilinear_aa": Op(
            bilinear_aa.cases, dtypes=("f32",)
        ),
        "bicubic_aa": Op(resize.resize_cases, dtypes=("f32",)),
        "elu": Op(elu.cases),
        "embedding": Op(embedding.cases),
        "linear": Op(linear.cases),
        "matmul": Op(matmul.cases),
        "pad": Op(pad_pool.pad_cases),
        "max_pool2d": Op(pad_pool.max_pool2d_cases),
        "gelu": Op(gelu.cases),
        "cos": Op(core_ops.cos_cases),
        "sin": Op(core_ops.sin_cases),
        # F16 overflows to inf at these angles.
        "far_cos": Op(core_ops.far_cos_cases, dtypes=("f32", "bf16")),
        "far_sin": Op(core_ops.far_sin_cases, dtypes=("f32", "bf16")),
        "ne": Op(core_ops.ne_cases),
        "where": Op(core_ops.where_cases),
        "scalar_tensor": Op(core_ops.scalar_tensor_cases),
        "full": Op(core_ops.full_cases),
        "copy": Op(core_ops.copy_cases),
        "split": Op(core_ops.split_cases),
        "softplus": Op(core_ops.softplus_cases),
        "topk": Op(core_ops.topk_cases),
        "sum": Op(core_ops.sum_cases, ("f32",)),
        "mean": Op(core_ops.mean_cases, ("f32",)),
        "amax": Op(core_ops.amax_cases, ("f32",)),
        "softmax": Op(core_ops.softmax_cases, ("f32",)),
        "index_select": Op(core_ops.index_select_cases),
        "repeat_interleave": Op(core_ops.repeat_interleave_cases),
        "gdn": Op(gdn.cases, dtypes=("f32",)),
        "moe": Op(moe.cases, dtypes=("f32",)),
        "le": Op(attention.le_cases),
        "lt": Op(attention.lt_cases),
        "ge": Op(attention.ge_cases),
        "index_put": Op(attention.index_put_cases, dtypes=("f32",)),
        "sdpa": Op(attention.sdpa_cases, dtypes=("f32",)),
        "sdpa_grouped": Op(attention.sdpa_grouped_cases, dtypes=("f32", "f16")),
        "rms_norm": Op(core_ops.rms_norm_cases, dtypes=("f32",)),
        "reflection_pad1d": Op(reflection_pad.cases_1d),
        "reflection_pad2d": Op(reflection_pad.cases_2d),
        "reflection_pad3d": Op(reflection_pad.cases_3d),
        "log10": Op(log10.cases, dtypes=("f32",)),
        "global_max": Op(global_max.cases),
        "glu": Op(glu.cases, dtypes=("f32",)),
        "argmax": Op(argmax.cases),
        "silu": Op(silu.cases),
    }
