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

At 16 rows each projection keeps its tuned ``w4a8_quant_groups`` + MPP GEMM
pipeline. For multi-session batched verify (12, 24, 32, and 48 rows across all
five shapes), projections run ``w4a8_quant_i8_g256`` with the stepped
centered-nibble INT8 NAX GEMM ``w4a8_i8_centered``.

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

F0 = {"block_sizes": [8, 16, 128], "metal_matmul": "fragment", "num_warps": 8}
F1 = {"block_sizes": [8, 32, 128], "metal_matmul": "fragment", "num_warps": 8}
F2 = {"block_sizes": [8, 64, 128], "metal_matmul": "fragment", "num_warps": 8}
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


def _fragment(kernel, config, m, n, k):
    """A fragment GEMM reading the codes as int16 words [N, K / 4]."""
    g = k // GROUP
    args = {
        **_activation_codes(m, k),
        "w16": ([n, k // 4], "int16", "codes"),
        "sc": ([g, n], "float16", "scale"),
        "off": ([g, n], "float16", "offset"),
    }
    return _pipeline(kernel, config, args)


#: The 16-row pipelines' configs: the quantizer (QG), the GEMM's MPP tiles over
#: K split or whole (S0, S1, S2), and the reduction of a split GEMM's parts (R0).
QG = {"block_sizes": [16, 16], "num_warps": 16, "num_threads": [16, 16]}
S0 = {"block_sizes": [16, 64], "num_warps": 2, "metal_matmul": "mpp"}
S1 = {"block_sizes": [16, 128], "num_warps": 2, "metal_matmul": "mpp"}
S2 = {"block_sizes": [16, 128], "num_warps": 4, "metal_matmul": "mpp"}
R0 = {"block_sizes": [16, 64], "num_warps": 4}


def _groups(m, k):
    """The activation as the quantizer reads it: each group of 256 as the 32
    lanes of 8 values a thread takes."""
    return {"x4": ([m, k // GROUP, 32, 8], "bfloat16", "x")}


def _split(quant, splits, m, n, k, qcfg=QG, gcfg=S0, rcfg=R0):
    """Quantize in one launch, run the GEMM over ``splits`` slices of K, then
    reduce the parts and scale by the row scale."""
    g = k // GROUP
    return {
        "output": "launch2.out",
        "launches": [
            {
                "kernel": f"{KERNEL_MODULE}:{quant}",
                "config": qcfg,
                "args": _groups(m, k),
            },
            {
                "kernel": f"{KERNEL_MODULE}:w4a8_i4_split",
                "config": gcfg,
                "args": {
                    "xq": ([m, k], "int8", "launch0.xq"),
                    "xsq": ([m, g], "float32", "launch0.xs"),
                    "wpt": ([n, k // 2], "uint8", "codes"),
                    "sc": ([g, n], "float16", "scale"),
                    "off": ([g, n], "float16", "offset"),
                    "part": ([splits, m, n], "float32", None),
                },
            },
            {
                "kernel": f"{KERNEL_MODULE}:w4a8_split_sum_bf16",
                "config": rcfg,
                "args": {
                    "part": ([splits, m, n], "float32", "launch1.part"),
                    "sx": ([m], "float16", "launch0.sx"),
                },
            },
        ],
    }


def _whole(quant, m, n, k, qcfg=QG, gcfg=S1):
    """Quantize in one launch, then one GEMM over the whole K."""
    g = k // GROUP
    return {
        "output": "launch1.out",
        "launches": [
            {
                "kernel": f"{KERNEL_MODULE}:{quant}",
                "config": qcfg,
                "args": _groups(m, k),
            },
            {
                "kernel": f"{KERNEL_MODULE}:w4a8_i4_bf16",
                "config": gcfg,
                "args": {
                    "xq": ([m, k], "int8", "launch0.xq"),
                    "sx": ([m], "float16", "launch0.sx"),
                    "xsq": ([m, g], "float32", "launch0.xs"),
                    "wpt": ([n, k // 2], "uint8", "codes"),
                    "sc": ([g, n], "float16", "scale"),
                    "off": ([g, n], "float16", "offset"),
                },
            },
        ],
    }


def _centered(m, n, k, block_sizes, num_warps):
    """Two-launch stepped centered-nibble INT8 NAX MPP pipeline: contiguous
    per-256-group quantization (``w4a8_quant_i8_g256``) followed by
    ``w4a8_i8_centered`` (``block_k`` fixed to ``GROUP = 256``)."""
    g = k // GROUP
    return {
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
        5: _fragment("w4a8_fragq2", F0, 5, 8704, 6656),
        6: _fragment("w4a8_fragq2", F0, 6, 8704, 6656),
        7: _fragment("w4a8_fragq2", F0, 7, 8704, 6656),
        8: _fragment("w4a8_fragq2", F0, 8, 8704, 6656),
        12: _centered(12, 8704, 6656, [16, 32], 2),
        16: _split("w4a8_quant_groups", 2, 16, 8704, 6656),
        24: _centered(24, 8704, 6656, [32, 32], 2),
        32: _centered(32, 8704, 6656, [32, 32], 2),
        48: _centered(48, 8704, 6656, [64, 64], 4),
    },
    # o
    (6656, 4096): {
        2: _matvec("w4a8_qmvc_v8_m2_r8", Q1, 2, 6656, 4096),
        3: _matvec("w4a8_qmvc_v8_m3_r8", Q1, 3, 6656, 4096),
        4: _matvec("w4a8_qmvc_v8_m4_r4", Q1, 4, 6656, 4096),
        5: _fragment("w4a8_fragq2", F0, 5, 6656, 4096),
        6: _fragment("w4a8_fragq2", F0, 6, 6656, 4096),
        7: _fragment("w4a8_fragq2", F0, 7, 6656, 4096),
        8: _fragment("w4a8_fragq2", F0, 8, 6656, 4096),
        12: _centered(12, 6656, 4096, [16, 64], 2),
        16: _split("w4a8_quant_groups", 2, 16, 6656, 4096, gcfg=S2),
        24: _centered(24, 6656, 4096, [32, 32], 2),
        32: _centered(32, 6656, 4096, [32, 64], 4),
        48: _centered(48, 6656, 4096, [64, 64], 4),
    },
    # gate_up
    (39936, 6656): {
        2: _matvec("w4a8_qmvc_v8_m2_r8", Q0, 2, 39936, 6656),
        3: _matvec("w4a8_qmvc_v8_m3_r8", Q1, 3, 39936, 6656),
        4: _matvec("w4a8_qmvc_v8_m4_r4", Q1, 4, 39936, 6656),
        5: _fragment("w4a8_fragq2", F0, 5, 39936, 6656),
        6: _fragment("w4a8_fragq2", F0, 6, 39936, 6656),
        7: _fragment("w4a8_fragq2", F0, 7, 39936, 6656),
        8: _fragment("w4a8_fragq2", F0, 8, 39936, 6656),
        12: _centered(12, 39936, 6656, [16, 64], 2),
        16: _whole("w4a8_quant_groups", 16, 39936, 6656, gcfg=S1),
        24: _centered(24, 39936, 6656, [32, 32], 2),
        32: _centered(32, 39936, 6656, [32, 32], 2),
        48: _centered(48, 39936, 6656, [64, 64], 4),
    },
    # down
    (6656, 19968): {
        2: _matvec("w4a8_qmvc_v8_m2_r8", Q1, 2, 6656, 19968),
        3: _matvec("w4a8_qmvc_v8_m3_r8", Q0, 3, 6656, 19968),
        4: _matvec("w4a8_qmvc_v8_m4_r4", Q1, 4, 6656, 19968),
        5: _fragment("w4a8_fragq2", F0, 5, 6656, 19968),
        6: _fragment("w4a8_fragq2", F0, 6, 6656, 19968),
        7: _fragment("w4a8_fragq2", F0, 7, 6656, 19968),
        8: _fragment("w4a8_fragq2", F0, 8, 6656, 19968),
        12: _centered(12, 6656, 19968, [16, 64], 2),
        16: _split("w4a8_quant_groups", 3, 16, 6656, 19968, gcfg=S2),
        24: _centered(24, 6656, 19968, [32, 64], 4),
        32: _centered(32, 6656, 19968, [32, 64], 4),
        48: _centered(48, 6656, 19968, [32, 32], 2),
    },
    # lm_head
    (202048, 6656): {
        1: _matvec("w4a8_qmvc_v8_m1_r4", Q1, 1, 202048, 6656),
        2: _matvec("w4a8_qmvc_v8_m2_r8", Q0, 2, 202048, 6656),
        3: _matvec("w4a8_qmvc_v8_m3_r8", Q2, 3, 202048, 6656),
        4: _matvec("w4a8_qmvc_v8_m4_r4", Q1, 4, 202048, 6656),
        5: _fragment("w4a8_fragq2", F1, 5, 202048, 6656),
        6: _fragment("w4a8_fragq2", F1, 6, 202048, 6656),
        7: _fragment("w4a8_fragq2", F2, 7, 202048, 6656),
        8: _fragment("w4a8_fragq2", F1, 8, 202048, 6656),
        12: _centered(12, 202048, 6656, [16, 64], 2),
        16: _whole("w4a8_quant_groups", 16, 202048, 6656, gcfg=S0),
        24: _centered(24, 202048, 6656, [32, 32], 2),
        32: _centered(32, 202048, 6656, [32, 64], 4),
        48: _centered(48, 202048, 6656, [64, 64], 4),
    },
}
