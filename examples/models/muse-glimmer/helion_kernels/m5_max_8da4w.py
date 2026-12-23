# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pinned Helion kernels for ``mlx::packed_8da4w_linear`` on Apple M5 Max.

Muse Glimmer 30B quantized by ``_quantize_ptq.py --scheme 8da4w --group-size
256``: its decoder's fused qkv, o, fused gate_up and down projections and the
output head. Per weight shape (N, K), ``KERNELS`` maps a row count to a
kernel of ``backends/mlx/helion/codegen/packed_8da4w_kernels.py`` compiled for
exactly those rows, as a pipeline of one or more launches. Every other row
count keeps the operator's lowering.

Each kernel reads what the operator's NAX decode reads: its FP16 activation
codes and their scales, its unsigned INT4 codes, and its scales and offsets
(group-major, as its NAX prefill keeps them). Each pick is the fastest of a
few configs per kernel on an M5 Max, timed against the operator's lowering by
GPU timestamps on cold weights, quantizer included (FP16 codes and QMV below
5 rows, INT8 codes and the INT8 x INT4 GEMM from 5), within 5e-3 of the float
result as the operator is; a row count keeps the operator where no kernel was
1.05x as fast, or where none was timed. The down projection keeps it at 1 row,
where its 1-row matvec is no faster.

For 5-8, 12, and 16 rows across all five shapes (plus 11 and 15 on ``lm_head``),
projections run two-launch centered INT8 16x16 NAX fragment pipelines
(``w4a8_quant_i8_g256`` with ``tile_xs = 128`` and ``w4a8_i8_centered`` with
``metal_matmul="fragment"``). For larger batched verify (24, 32, and 48 rows,
plus 21, 28, and 45 on ``lm_head``), projections run ``w4a8_quant_i8_g256``
with the stepped centered-nibble INT8 NAX MPP GEMM ``w4a8_i8_centered``.
``qkv`` and ``gate_up`` additionally capture fused ``w4a8_rmsnorm_quant_i8``
prologues (``rmsnorm_launch``), and ``down`` captures fused
``w4a8_swiglu_gu_quant_i8`` prologues (``swiglu_launch``).

Generate the kernels the export embeds (needs the Helion of ``HELION`` and an
MPS device), or export with ``--torchao-helion-kernels auto`` on an M5 Max::

    python -m executorch.backends.mlx.helion.tools.generate_packed_int4_kernels \\
        executorch.examples.models.muse_glimmer.helion_kernels.m5_max_8da4w \\
        /tmp/m5_max_8da4w_kernels.json
"""

#: The Helion commit these pipelines are captured and checked with (on
#: pytorch/helion main).
HELION = "d357bab86926e11943b3556cffc6d0168043a813"
#: The Metal device name of the GPU these pipelines are pinned for, which is
#: also the GPU that must capture them.
GPU = "Apple M5 Max"
GROUP = 256
#: Tuned against the operator's NAX kernels: on GPUs without NAX the
#: operator's lowering runs.
REQUIRES_NAX = True
KERNEL_MODULE = "executorch.backends.mlx.helion.codegen.packed_8da4w_kernels"

Q0 = {"block_sizes": [32, 1], "num_threads": [32, 1], "num_warps": 1}
Q1 = {"block_sizes": [32, 2], "num_threads": [32, 2], "num_warps": 2}
Q2 = {"block_sizes": [32, 4], "num_threads": [32, 4], "num_warps": 4}


def _activation_codes(m, k):
    return {"xq": ([m, k], "float16", "xq"), "s": ([m], "float32", "s")}


def _matvec(kernel, config, m, n, k):
    """A matvec reading the codes as int16 words in tiles of r rows
    (``w4a8_qmvc_v8_m<m>_r<r>``), with the coefficients in the same tiles."""
    g, r = k // GROUP, int(kernel.rsplit("_r", 1)[1])
    coefficients = ([g, n // r, r], "float16")
    args = {
        **_activation_codes(m, k),
        "w3": ([n // r, r, k // 4], "int16", "codes"),
        "sc3": (*coefficients, "scale"),
        "off3": (*coefficients, "offset"),
    }
    return _pipeline(kernel, config, args)


def _centered(m, n, k, block_sizes, num_warps, prologue=None):
    """Two-launch stepped centered-nibble INT8 NAX MPP pipeline: contiguous
    per-256-group quantization (``w4a8_quant_i8_g256``) followed by
    ``w4a8_i8_centered`` (``block_k`` fixed to ``GROUP = 256``)."""
    g = k // GROUP
    p = {
        "output": "launch1.out",
        "launches": [
            {
                "kernel": f"{KERNEL_MODULE}:w4a8_quant_i8_g256",
                "config": {"block_sizes": [2], "num_warps": 8},
                "args": {"x3": ([m, g, GROUP], "bfloat16", "x")},
            },
            {
                "kernel": f"{KERNEL_MODULE}:w4a8_i8_centered",
                "config": {
                    "block_sizes": list(block_sizes),
                    "metal_flat_threadgroup": True,
                    "metal_matmul": "mpp",
                    "metal_mpp_stage_buffers": 2,
                    "metal_mpp_stage_nibbles": 3,
                    "num_warps": num_warps,
                },
                "args": {
                    "xq": ([m, k], "int8", "launch0.xq3"),
                    "s": ([m], "float32", "launch0.s_out"),
                    "xsum": ([m, g], "float32", "launch0.xsum"),
                    "w_u8": ([n, k // 2], "uint8", "codes"),
                    "sc": ([g, n], "float16", "scale"),
                    "off": ([g, n], "float16", "offset"),
                },
            },
        ],
    }
    if prologue == "rmsnorm":
        p["rmsnorm_launch"] = {
            "kernel": f"{KERNEL_MODULE}:w4a8_rmsnorm_quant_i8",
            "config": {"block_sizes": [2], "num_warps": 8},
            "args": {
                "x3": ([m, g, GROUP], "bfloat16", "x"),
                "w2": ([g, GROUP], "float32", "norm_w"),
            },
        }
    elif prologue == "swiglu":
        p["swiglu_launch"] = {
            "kernel": f"{KERNEL_MODULE}:w4a8_swiglu_gu_quant_i8",
            "config": {"block_sizes": [2], "num_warps": 8},
            "args": {"gu4": ([m, 2, g, GROUP], "bfloat16", "x")},
        }
    return p


def _centered_frag(m, n, k, block_sizes, num_warps, tile_xs=128, prologue=None):
    """Two-launch centered-nibble INT8 16x16 NAX fragment pipeline (Helion
    PRs #5694 + #5695): contiguous per-tile_xs quantization
    (``w4a8_quant_i8_g256``) followed by ``w4a8_i8_centered`` with
    ``metal_matmul='fragment'`` (K-split across SIMD groups, zero K-loop
    barriers, packed_char4 activation loads, and 4-bit array windows)."""
    g = k // GROUP
    ng = k // tile_xs
    p = {
        "output": "launch1.out",
        "launches": [
            {
                "kernel": f"{KERNEL_MODULE}:w4a8_quant_i8_g256",
                "config": {"block_sizes": [4], "num_warps": 8},
                "args": {"x3": ([m, ng, tile_xs], "bfloat16", "x")},
            },
            {
                "kernel": f"{KERNEL_MODULE}:w4a8_i8_centered",
                "config": {
                    "block_sizes": list(block_sizes),
                    "metal_matmul": "fragment",
                    "num_warps": num_warps,
                },
                "args": {
                    "xq": ([m, k], "int8", "launch0.xq3"),
                    "s": ([m], "float32", "launch0.s_out"),
                    "xsum": ([m, ng], "float32", "launch0.xsum"),
                    "w_u8": ([n, k // 2], "uint8", "codes"),
                    "sc": ([g, n], "float16", "scale"),
                    "off": ([g, n], "float16", "offset"),
                },
            },
        ],
    }
    if prologue == "rmsnorm":
        p["rmsnorm_launch"] = {
            "kernel": f"{KERNEL_MODULE}:w4a8_rmsnorm_quant_i8",
            "config": {"block_sizes": [4], "num_warps": 8},
            "args": {
                "x3": ([m, ng, tile_xs], "bfloat16", "x"),
                "w2": ([ng, tile_xs], "float32", "norm_w"),
            },
        }
    elif prologue == "swiglu":
        p["swiglu_launch"] = {
            "kernel": f"{KERNEL_MODULE}:w4a8_swiglu_gu_quant_i8",
            "config": {"block_sizes": [4], "num_warps": 8},
            "args": {"gu4": ([m, 2, ng, tile_xs], "bfloat16", "x")},
        }
    return p


def _pipeline(kernel, config, args):
    return {
        "output": "launch0.out",
        "launches": [
            {
                "kernel": f"{KERNEL_MODULE}:{kernel}",
                "config": config,
                "args": args,
            }
        ],
    }


KERNELS = {
    # qkv
    (8704, 6656): {
        2: _matvec("w4a8_qmvc_v8_m2_r8", Q0, 2, 8704, 6656),
        3: _matvec("w4a8_qmvc_v8_m3_r8", Q0, 3, 8704, 6656),
        4: _matvec("w4a8_qmvc_v8_m4_r4", Q1, 4, 8704, 6656),
        5: _centered_frag(5, 8704, 6656, [16, 16], 8, prologue="rmsnorm"),
        6: _centered_frag(6, 8704, 6656, [16, 16], 8, prologue="rmsnorm"),
        7: _centered_frag(7, 8704, 6656, [16, 16], 8, prologue="rmsnorm"),
        8: _centered_frag(8, 8704, 6656, [16, 16], 8, prologue="rmsnorm"),
        12: _centered_frag(12, 8704, 6656, [16, 16], 8, prologue="rmsnorm"),
        16: _centered_frag(16, 8704, 6656, [16, 16], 8, prologue="rmsnorm"),
        24: _centered(24, 8704, 6656, [32, 32], 2, prologue="rmsnorm"),
        32: _centered(32, 8704, 6656, [32, 32], 2, prologue="rmsnorm"),
        48: _centered(48, 8704, 6656, [64, 64], 4, prologue="rmsnorm"),
    },
    # o
    (6656, 4096): {
        2: _matvec("w4a8_qmvc_v8_m2_r8", Q1, 2, 6656, 4096),
        3: _matvec("w4a8_qmvc_v8_m3_r8", Q1, 3, 6656, 4096),
        4: _matvec("w4a8_qmvc_v8_m4_r4", Q1, 4, 6656, 4096),
        5: _centered_frag(5, 6656, 4096, [16, 16], 8),
        6: _centered_frag(6, 6656, 4096, [16, 16], 8),
        7: _centered_frag(7, 6656, 4096, [16, 16], 8),
        8: _centered_frag(8, 6656, 4096, [16, 16], 8),
        12: _centered_frag(12, 6656, 4096, [16, 16], 8),
        16: _centered_frag(16, 6656, 4096, [16, 32], 4),
        24: _centered(24, 6656, 4096, [32, 32], 2),
        32: _centered(32, 6656, 4096, [32, 64], 4),
        48: _centered(48, 6656, 4096, [64, 64], 4),
    },
    # gate_up
    (39936, 6656): {
        2: _matvec("w4a8_qmvc_v8_m2_r8", Q0, 2, 39936, 6656),
        3: _matvec("w4a8_qmvc_v8_m3_r8", Q1, 3, 39936, 6656),
        4: _matvec("w4a8_qmvc_v8_m4_r4", Q1, 4, 39936, 6656),
        5: _centered_frag(5, 39936, 6656, [16, 16], 8, prologue="rmsnorm"),
        6: _centered_frag(6, 39936, 6656, [16, 16], 8, prologue="rmsnorm"),
        7: _centered_frag(7, 39936, 6656, [16, 16], 8, prologue="rmsnorm"),
        8: _centered_frag(8, 39936, 6656, [16, 16], 8, prologue="rmsnorm"),
        12: _centered_frag(12, 39936, 6656, [16, 16], 8, prologue="rmsnorm"),
        16: _centered_frag(16, 39936, 6656, [16, 16], 8, prologue="rmsnorm"),
        24: _centered(24, 39936, 6656, [32, 32], 2, prologue="rmsnorm"),
        32: _centered(32, 39936, 6656, [32, 32], 2, prologue="rmsnorm"),
        48: _centered(48, 39936, 6656, [64, 64], 4, prologue="rmsnorm"),
    },
    # down
    (6656, 19968): {
        2: _matvec("w4a8_qmvc_v8_m2_r8", Q1, 2, 6656, 19968),
        3: _matvec("w4a8_qmvc_v8_m3_r8", Q0, 3, 6656, 19968),
        4: _matvec("w4a8_qmvc_v8_m4_r4", Q1, 4, 6656, 19968),
        5: _centered_frag(5, 6656, 19968, [16, 16], 8, prologue="swiglu"),
        6: _centered_frag(6, 6656, 19968, [16, 16], 8, prologue="swiglu"),
        7: _centered_frag(7, 6656, 19968, [16, 16], 8, prologue="swiglu"),
        8: _centered_frag(8, 6656, 19968, [16, 16], 8, prologue="swiglu"),
        12: _centered_frag(12, 6656, 19968, [16, 16], 8, prologue="swiglu"),
        16: _centered_frag(16, 6656, 19968, [16, 16], 8, prologue="swiglu"),
        24: _centered(24, 6656, 19968, [32, 64], 4, prologue="swiglu"),
        32: _centered(32, 6656, 19968, [32, 64], 4, prologue="swiglu"),
        48: _centered(48, 6656, 19968, [32, 32], 2, prologue="swiglu"),
    },
    # lm_head (includes DFlash-2 draft proposal counts M=7, 11, 15, 21, 28, 45)
    (202048, 6656): {
        1: _matvec("w4a8_qmvc_v8_m1_r4", Q1, 1, 202048, 6656),
        2: _matvec("w4a8_qmvc_v8_m2_r8", Q0, 2, 202048, 6656),
        3: _matvec("w4a8_qmvc_v8_m3_r8", Q2, 3, 202048, 6656),
        4: _matvec("w4a8_qmvc_v8_m4_r4", Q1, 4, 202048, 6656),
        5: _centered_frag(5, 202048, 6656, [16, 32], 4),
        6: _centered_frag(6, 202048, 6656, [16, 32], 4),
        7: _centered_frag(7, 202048, 6656, [16, 32], 4),
        8: _centered_frag(8, 202048, 6656, [16, 32], 4),
        11: _centered_frag(11, 202048, 6656, [16, 32], 4),
        12: _centered_frag(12, 202048, 6656, [16, 32], 4),
        15: _centered_frag(15, 202048, 6656, [16, 32], 4),
        16: _centered_frag(16, 202048, 6656, [16, 32], 4),
        21: _centered(21, 202048, 6656, [32, 32], 2),
        24: _centered(24, 202048, 6656, [32, 32], 2),
        28: _centered(28, 202048, 6656, [32, 64], 4),
        32: _centered(32, 202048, 6656, [32, 64], 4),
        45: _centered(45, 202048, 6656, [64, 64], 4),
        48: _centered(48, 202048, 6656, [64, 64], 4),
    },
}
