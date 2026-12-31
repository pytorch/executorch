# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pinned Helion kernels for ``mlx::packed_8da4w_linear`` on Apple GPUs without NAX.

Pipelines of ``backends/mlx/helion/codegen/packed_8da4w_kernels.py`` for
the 30B 8da4w (group 256) projections: per weight shape and row count, the
launches in order. On Apple GPUs without NAX (such as M4 and M2), activations
are quantized to FP16 code values with an FP32 row scale (``w4a8_quant``),
decode runs scalar matvecs on the weights' int16 words, 8 to 16 rows run FP32
fragment MMAs on the FP16 codes widened to FP32 and the weights dequantized in
FP32 (``w4a8_fragq2``), and from 24 rows half fragment MMAs (``w4a8_fragq2h``
with ``metal_fragment_native_dtype``) take the weights rounded once to FP16, as
MLX's quantized matmul does from 17 rows, and accumulate in FP32. These
pipelines run only where the runtime finds no NAX (``REQUIRES_NAX``); every
other row count, and every GPU with NAX, runs the operator's lowering.

Configs are selected jointly across Apple M4 Max and Apple M2 Air so a single
non-NAX target speeds up M4 without regressing M2 (every kept pipeline is faster
than the operator's lowering on both chips). Row counts where M2 regresses and
M4 gains little (``qkv`` at 508 and 512, and ``down`` and ``gate_up`` at 256,
508 and 512) keep the operator's lowering. Compiled for
exact rows, a pipeline serves no other row count. ``test_helion_8da4w_kernels.py``
checks against the 8da4w formula, on whatever Apple GPU runs it, the pipelines
of ``o`` at every row count, of ``down`` at 1 and 70 rows and of ``gate_up`` at
1 row, which together launch every kernel here; the others run the same kernels
at other configs. No pipeline runs ``w4a8_fragq7``, which folds 1024 into each
group's offset in FP32 and so loses FP16 offsets below FP32's step there; the
test runs every pipeline on such an offset.

Generate the kernels the export embeds (needs the Helion of ``HELION`` and an
MPS device), or export with ``--torchao-helion-kernels auto`` on an M4 Max::

    python -m executorch.backends.mlx.helion.tools.generate_packed_int4_kernels \
        executorch.examples.models.muse_glimmer.helion_kernels.m4_max_8da4w \
        /tmp/m4_max_8da4w_kernels.json
"""

#: The Helion commit these pipelines are captured and checked with (on
#: pytorch/helion main).
HELION = "d357bab86926e11943b3556cffc6d0168043a813"
#: The Metal device name of the GPU these pipelines are pinned for, which is
#: also the GPU that must capture them.
GPU = "Apple M4 Max"
GROUP = 256
REQUIRES_NAX = False
KERNEL_MODULE = "executorch.backends.mlx.helion.codegen.packed_8da4w_kernels"

KERNELS = {
    # o
    (6656, 4096): {
        1: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([1, 4096], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_qmvc_v8_m1_r4",
                    "config": {
                        "block_sizes": [32, 2],
                        "num_threads": [32, 2],
                        "num_warps": 2,
                    },
                    "args": {
                        "off3": ([16, 1664, 4], "float16", "offset"),
                        "s": ([1], "float32", "launch0.s_out"),
                        "sc3": ([16, 1664, 4], "float16", "scale"),
                        "w3": ([1664, 4, 1024], "int16", "codes"),
                        "xq": ([1, 4096], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        2: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([2, 4096], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_qmvc_v8_m2_r8",
                    "config": {
                        "block_sizes": [32, 1],
                        "num_threads": [32, 1],
                        "num_warps": 1,
                    },
                    "args": {
                        "off3": ([16, 832, 8], "float16", "offset"),
                        "s": ([2], "float32", "launch0.s_out"),
                        "sc3": ([16, 832, 8], "float16", "scale"),
                        "w3": ([832, 8, 1024], "int16", "codes"),
                        "xq": ([2, 4096], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        3: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([3, 4096], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_qmvc_v8_m3_r8",
                    "config": {
                        "block_sizes": [32, 2],
                        "num_threads": [32, 2],
                        "num_warps": 2,
                    },
                    "args": {
                        "off3": ([16, 832, 8], "float16", "offset"),
                        "s": ([3], "float32", "launch0.s_out"),
                        "sc3": ([16, 832, 8], "float16", "scale"),
                        "w3": ([832, 8, 1024], "int16", "codes"),
                        "xq": ([3, 4096], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        4: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([4, 4096], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_qmvc_v8_m4_r4",
                    "config": {
                        "block_sizes": [32, 2],
                        "num_threads": [32, 2],
                        "num_warps": 2,
                    },
                    "args": {
                        "off3": ([16, 1664, 4], "float16", "offset"),
                        "s": ([4], "float32", "launch0.s_out"),
                        "sc3": ([16, 1664, 4], "float16", "scale"),
                        "w3": ([1664, 4, 1024], "int16", "codes"),
                        "xq": ([4, 4096], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        8: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([8, 4096], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2",
                    "config": {
                        "block_sizes": [16, 32, 128],
                        "loop_orders": [[0, 1]],
                        "metal_matmul": "fragment",
                        "metal_tabulate_max_entries": 0,
                        "num_threads": [1, 1, 32],
                        "num_warps": 8,
                        "pid_type": "flat",
                        "range_num_stages": [0],
                    },
                    "args": {
                        "off": ([16, 6656], "float16", "offset"),
                        "s": ([8], "float32", "launch0.s_out"),
                        "sc": ([16, 6656], "float16", "scale"),
                        "w16": ([6656, 1024], "int16", "codes"),
                        "xq": ([8, 4096], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        12: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([12, 4096], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2",
                    "config": {
                        "block_sizes": [16, 16, 64],
                        "metal_matmul": "fragment",
                        "num_warps": 4,
                    },
                    "args": {
                        "off": ([16, 6656], "float16", "offset"),
                        "s": ([12], "float32", "launch0.s_out"),
                        "sc": ([16, 6656], "float16", "scale"),
                        "w16": ([6656, 1024], "int16", "codes"),
                        "xq": ([12, 4096], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        16: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([16, 4096], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2",
                    "config": {
                        "block_sizes": [16, 32, 64],
                        "metal_matmul": "fragment",
                        "num_warps": 8,
                    },
                    "args": {
                        "off": ([16, 6656], "float16", "offset"),
                        "s": ([16], "float32", "launch0.s_out"),
                        "sc": ([16, 6656], "float16", "scale"),
                        "w16": ([6656, 1024], "int16", "codes"),
                        "xq": ([16, 4096], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        24: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([24, 4096], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [32, 16, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 4,
                    },
                    "args": {
                        "off": ([16, 6656], "float16", "offset"),
                        "s": ([24], "float32", "launch0.s_out"),
                        "sc": ([16, 6656], "float16", "scale"),
                        "w16": ([6656, 1024], "int16", "codes"),
                        "xq": ([24, 4096], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        32: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([32, 4096], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [32, 16, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 4,
                    },
                    "args": {
                        "off": ([16, 6656], "float16", "offset"),
                        "s": ([32], "float32", "launch0.s_out"),
                        "sc": ([16, 6656], "float16", "scale"),
                        "w16": ([6656, 1024], "int16", "codes"),
                        "xq": ([32, 4096], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        48: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([48, 4096], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [16, 32, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 8,
                    },
                    "args": {
                        "off": ([16, 6656], "float16", "offset"),
                        "s": ([48], "float32", "launch0.s_out"),
                        "sc": ([16, 6656], "float16", "scale"),
                        "w16": ([6656, 1024], "int16", "codes"),
                        "xq": ([48, 4096], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        64: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([64, 4096], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [32, 16, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 4,
                    },
                    "args": {
                        "off": ([16, 6656], "float16", "offset"),
                        "s": ([64], "float32", "launch0.s_out"),
                        "sc": ([16, 6656], "float16", "scale"),
                        "w16": ([6656, 1024], "int16", "codes"),
                        "xq": ([64, 4096], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        70: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([70, 4096], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [16, 16, 128],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 4,
                    },
                    "args": {
                        "off": ([16, 6656], "float16", "offset"),
                        "s": ([70], "float32", "launch0.s_out"),
                        "sc": ([16, 6656], "float16", "scale"),
                        "w16": ([6656, 1024], "int16", "codes"),
                        "xq": ([70, 4096], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        128: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([128, 4096], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [32, 16, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 2,
                    },
                    "args": {
                        "off": ([16, 6656], "float16", "offset"),
                        "s": ([128], "float32", "launch0.s_out"),
                        "sc": ([16, 6656], "float16", "scale"),
                        "w16": ([6656, 1024], "int16", "codes"),
                        "xq": ([128, 4096], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        256: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([256, 4096], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [32, 16, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 2,
                    },
                    "args": {
                        "off": ([16, 6656], "float16", "offset"),
                        "s": ([256], "float32", "launch0.s_out"),
                        "sc": ([16, 6656], "float16", "scale"),
                        "w16": ([6656, 1024], "int16", "codes"),
                        "xq": ([256, 4096], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        508: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([508, 4096], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [32, 16, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 2,
                    },
                    "args": {
                        "off": ([16, 6656], "float16", "offset"),
                        "s": ([508], "float32", "launch0.s_out"),
                        "sc": ([16, 6656], "float16", "scale"),
                        "w16": ([6656, 1024], "int16", "codes"),
                        "xq": ([508, 4096], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        512: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([512, 4096], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [32, 32, 32],
                        "loop_orders": [[1, 0]],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "metal_tabulate_max_entries": 0,
                        "num_threads": [512, 0, 0],
                        "num_warps": 2,
                        "pid_type": "flat",
                        "range_num_stages": [0],
                    },
                    "args": {
                        "off": ([16, 6656], "float16", "offset"),
                        "s": ([512], "float32", "launch0.s_out"),
                        "sc": ([16, 6656], "float16", "scale"),
                        "w16": ([6656, 1024], "int16", "codes"),
                        "xq": ([512, 4096], "float16", "launch0.xq"),
                    },
                },
            ],
        },
    },
    # qkv
    (8704, 6656): {
        1: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([1, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_qmvc_v8_m1_r4",
                    "config": {
                        "block_sizes": [64, 1],
                        "num_threads": [0, 1024],
                        "num_warps": 32,
                        "pid_type": "flat",
                    },
                    "args": {
                        "off3": ([26, 2176, 4], "float16", "offset"),
                        "s": ([1], "float32", "launch0.s_out"),
                        "sc3": ([26, 2176, 4], "float16", "scale"),
                        "w3": ([2176, 4, 1664], "int16", "codes"),
                        "xq": ([1, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        2: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([2, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_qmvc_v8_m2_r8",
                    "config": {
                        "block_sizes": [32, 1],
                        "num_threads": [32, 1],
                        "num_warps": 1,
                    },
                    "args": {
                        "off3": ([26, 1088, 8], "float16", "offset"),
                        "s": ([2], "float32", "launch0.s_out"),
                        "sc3": ([26, 1088, 8], "float16", "scale"),
                        "w3": ([1088, 8, 1664], "int16", "codes"),
                        "xq": ([2, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        3: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([3, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_qmvc_v8_m3_r8",
                    "config": {
                        "block_sizes": [32, 1],
                        "num_threads": [32, 1],
                        "num_warps": 1,
                    },
                    "args": {
                        "off3": ([26, 1088, 8], "float16", "offset"),
                        "s": ([3], "float32", "launch0.s_out"),
                        "sc3": ([26, 1088, 8], "float16", "scale"),
                        "w3": ([1088, 8, 1664], "int16", "codes"),
                        "xq": ([3, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        4: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([4, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_qmvc_v8_m4_r4",
                    "config": {
                        "block_sizes": [32, 2],
                        "num_threads": [32, 2],
                        "num_warps": 2,
                    },
                    "args": {
                        "off3": ([26, 2176, 4], "float16", "offset"),
                        "s": ([4], "float32", "launch0.s_out"),
                        "sc3": ([26, 2176, 4], "float16", "scale"),
                        "w3": ([2176, 4, 1664], "int16", "codes"),
                        "xq": ([4, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        8: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([8, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2",
                    "config": {
                        "block_sizes": [8, 16, 128],
                        "metal_matmul": "fragment",
                        "num_warps": 8,
                    },
                    "args": {
                        "off": ([26, 8704], "float16", "offset"),
                        "s": ([8], "float32", "launch0.s_out"),
                        "sc": ([26, 8704], "float16", "scale"),
                        "w16": ([8704, 1664], "int16", "codes"),
                        "xq": ([8, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        12: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([12, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2",
                    "config": {
                        "block_sizes": [16, 32, 64],
                        "metal_matmul": "fragment",
                        "num_warps": 8,
                    },
                    "args": {
                        "off": ([26, 8704], "float16", "offset"),
                        "s": ([12], "float32", "launch0.s_out"),
                        "sc": ([26, 8704], "float16", "scale"),
                        "w16": ([8704, 1664], "int16", "codes"),
                        "xq": ([12, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        16: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([16, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2",
                    "config": {
                        "block_sizes": [16, 32, 64],
                        "metal_matmul": "fragment",
                        "num_warps": 8,
                    },
                    "args": {
                        "off": ([26, 8704], "float16", "offset"),
                        "s": ([16], "float32", "launch0.s_out"),
                        "sc": ([26, 8704], "float16", "scale"),
                        "w16": ([8704, 1664], "int16", "codes"),
                        "xq": ([16, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        24: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([24, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [32, 32, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 4,
                    },
                    "args": {
                        "off": ([26, 8704], "float16", "offset"),
                        "s": ([24], "float32", "launch0.s_out"),
                        "sc": ([26, 8704], "float16", "scale"),
                        "w16": ([8704, 1664], "int16", "codes"),
                        "xq": ([24, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        32: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([32, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [32, 16, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 4,
                    },
                    "args": {
                        "off": ([26, 8704], "float16", "offset"),
                        "s": ([32], "float32", "launch0.s_out"),
                        "sc": ([26, 8704], "float16", "scale"),
                        "w16": ([8704, 1664], "int16", "codes"),
                        "xq": ([32, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        48: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([48, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [16, 32, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 8,
                    },
                    "args": {
                        "off": ([26, 8704], "float16", "offset"),
                        "s": ([48], "float32", "launch0.s_out"),
                        "sc": ([26, 8704], "float16", "scale"),
                        "w16": ([8704, 1664], "int16", "codes"),
                        "xq": ([48, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        64: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([64, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [32, 16, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 2,
                    },
                    "args": {
                        "off": ([26, 8704], "float16", "offset"),
                        "s": ([64], "float32", "launch0.s_out"),
                        "sc": ([26, 8704], "float16", "scale"),
                        "w16": ([8704, 1664], "int16", "codes"),
                        "xq": ([64, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        70: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([70, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [16, 16, 128],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 4,
                    },
                    "args": {
                        "off": ([26, 8704], "float16", "offset"),
                        "s": ([70], "float32", "launch0.s_out"),
                        "sc": ([26, 8704], "float16", "scale"),
                        "w16": ([8704, 1664], "int16", "codes"),
                        "xq": ([70, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        128: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([128, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [32, 16, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 2,
                    },
                    "args": {
                        "off": ([26, 8704], "float16", "offset"),
                        "s": ([128], "float32", "launch0.s_out"),
                        "sc": ([26, 8704], "float16", "scale"),
                        "w16": ([8704, 1664], "int16", "codes"),
                        "xq": ([128, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        256: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([256, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [32, 16, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 2,
                    },
                    "args": {
                        "off": ([26, 8704], "float16", "offset"),
                        "s": ([256], "float32", "launch0.s_out"),
                        "sc": ([26, 8704], "float16", "scale"),
                        "w16": ([8704, 1664], "int16", "codes"),
                        "xq": ([256, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
    },
    # gate_up
    (39936, 6656): {
        1: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([1, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_qmvc_v8_m1_r8",
                    "config": {
                        "block_sizes": [32, 2],
                        "num_threads": [1024, 0],
                        "num_warps": 16,
                        "pid_type": "flat",
                    },
                    "args": {
                        "off3": ([26, 4992, 8], "float16", "offset"),
                        "s": ([1], "float32", "launch0.s_out"),
                        "sc3": ([26, 4992, 8], "float16", "scale"),
                        "w3": ([4992, 8, 1664], "int16", "codes"),
                        "xq": ([1, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        2: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([2, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_qmvc_v8_m2_r8",
                    "config": {
                        "block_sizes": [32, 1],
                        "num_threads": [32, 1],
                        "num_warps": 1,
                    },
                    "args": {
                        "off3": ([26, 4992, 8], "float16", "offset"),
                        "s": ([2], "float32", "launch0.s_out"),
                        "sc3": ([26, 4992, 8], "float16", "scale"),
                        "w3": ([4992, 8, 1664], "int16", "codes"),
                        "xq": ([2, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        3: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([3, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_qmvc_v8_m3_r8",
                    "config": {
                        "block_sizes": [32, 2],
                        "num_threads": [32, 2],
                        "num_warps": 2,
                    },
                    "args": {
                        "off3": ([26, 4992, 8], "float16", "offset"),
                        "s": ([3], "float32", "launch0.s_out"),
                        "sc3": ([26, 4992, 8], "float16", "scale"),
                        "w3": ([4992, 8, 1664], "int16", "codes"),
                        "xq": ([3, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        4: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([4, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_qmvc_v8_m4_r4",
                    "config": {
                        "block_sizes": [32, 2],
                        "num_threads": [32, 2],
                        "num_warps": 2,
                    },
                    "args": {
                        "off3": ([26, 9984, 4], "float16", "offset"),
                        "s": ([4], "float32", "launch0.s_out"),
                        "sc3": ([26, 9984, 4], "float16", "scale"),
                        "w3": ([9984, 4, 1664], "int16", "codes"),
                        "xq": ([4, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        8: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([8, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2",
                    "config": {
                        "block_sizes": [8, 32, 128],
                        "metal_matmul": "fragment",
                        "num_warps": 4,
                    },
                    "args": {
                        "off": ([26, 39936], "float16", "offset"),
                        "s": ([8], "float32", "launch0.s_out"),
                        "sc": ([26, 39936], "float16", "scale"),
                        "w16": ([39936, 1664], "int16", "codes"),
                        "xq": ([8, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        12: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([12, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2",
                    "config": {
                        "block_sizes": [16, 32, 64],
                        "metal_matmul": "fragment",
                        "num_warps": 8,
                    },
                    "args": {
                        "off": ([26, 39936], "float16", "offset"),
                        "s": ([12], "float32", "launch0.s_out"),
                        "sc": ([26, 39936], "float16", "scale"),
                        "w16": ([39936, 1664], "int16", "codes"),
                        "xq": ([12, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        16: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([16, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2",
                    "config": {
                        "block_sizes": [16, 32, 64],
                        "metal_matmul": "fragment",
                        "num_warps": 4,
                    },
                    "args": {
                        "off": ([26, 39936], "float16", "offset"),
                        "s": ([16], "float32", "launch0.s_out"),
                        "sc": ([26, 39936], "float16", "scale"),
                        "w16": ([39936, 1664], "int16", "codes"),
                        "xq": ([16, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        24: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([24, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [32, 32, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 4,
                    },
                    "args": {
                        "off": ([26, 39936], "float16", "offset"),
                        "s": ([24], "float32", "launch0.s_out"),
                        "sc": ([26, 39936], "float16", "scale"),
                        "w16": ([39936, 1664], "int16", "codes"),
                        "xq": ([24, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        32: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([32, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [32, 16, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 2,
                    },
                    "args": {
                        "off": ([26, 39936], "float16", "offset"),
                        "s": ([32], "float32", "launch0.s_out"),
                        "sc": ([26, 39936], "float16", "scale"),
                        "w16": ([39936, 1664], "int16", "codes"),
                        "xq": ([32, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        48: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([48, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [16, 32, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 8,
                    },
                    "args": {
                        "off": ([26, 39936], "float16", "offset"),
                        "s": ([48], "float32", "launch0.s_out"),
                        "sc": ([26, 39936], "float16", "scale"),
                        "w16": ([39936, 1664], "int16", "codes"),
                        "xq": ([48, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        64: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([64, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [32, 16, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 2,
                    },
                    "args": {
                        "off": ([26, 39936], "float16", "offset"),
                        "s": ([64], "float32", "launch0.s_out"),
                        "sc": ([26, 39936], "float16", "scale"),
                        "w16": ([39936, 1664], "int16", "codes"),
                        "xq": ([64, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        70: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([70, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [16, 16, 128],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 4,
                    },
                    "args": {
                        "off": ([26, 39936], "float16", "offset"),
                        "s": ([70], "float32", "launch0.s_out"),
                        "sc": ([26, 39936], "float16", "scale"),
                        "w16": ([39936, 1664], "int16", "codes"),
                        "xq": ([70, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        128: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([128, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [32, 16, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 2,
                    },
                    "args": {
                        "off": ([26, 39936], "float16", "offset"),
                        "s": ([128], "float32", "launch0.s_out"),
                        "sc": ([26, 39936], "float16", "scale"),
                        "w16": ([39936, 1664], "int16", "codes"),
                        "xq": ([128, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
    },
    # down
    (6656, 19968): {
        1: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([1, 19968], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_qmvc_v8_m1_r8",
                    "config": {
                        "block_sizes": [512, 1],
                        "num_threads": [512, 256],
                        "num_warps": 32,
                        "pid_type": "flat",
                    },
                    "args": {
                        "off3": ([78, 832, 8], "float16", "offset"),
                        "s": ([1], "float32", "launch0.s_out"),
                        "sc3": ([78, 832, 8], "float16", "scale"),
                        "w3": ([832, 8, 4992], "int16", "codes"),
                        "xq": ([1, 19968], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        2: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([2, 19968], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_qmvc_v8_m2_r8",
                    "config": {
                        "block_sizes": [32, 1],
                        "num_threads": [32, 1],
                        "num_warps": 1,
                    },
                    "args": {
                        "off3": ([78, 832, 8], "float16", "offset"),
                        "s": ([2], "float32", "launch0.s_out"),
                        "sc3": ([78, 832, 8], "float16", "scale"),
                        "w3": ([832, 8, 4992], "int16", "codes"),
                        "xq": ([2, 19968], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        3: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([3, 19968], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_qmvc_v8_m3_r8",
                    "config": {
                        "block_sizes": [32, 2],
                        "num_threads": [32, 2],
                        "num_warps": 2,
                    },
                    "args": {
                        "off3": ([78, 832, 8], "float16", "offset"),
                        "s": ([3], "float32", "launch0.s_out"),
                        "sc3": ([78, 832, 8], "float16", "scale"),
                        "w3": ([832, 8, 4992], "int16", "codes"),
                        "xq": ([3, 19968], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        4: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([4, 19968], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_qmvc_v8_m4_r4",
                    "config": {
                        "block_sizes": [32, 2],
                        "num_threads": [0, 1024],
                        "num_warps": 2,
                        "pid_type": "flat",
                    },
                    "args": {
                        "off3": ([78, 1664, 4], "float16", "offset"),
                        "s": ([4], "float32", "launch0.s_out"),
                        "sc3": ([78, 1664, 4], "float16", "scale"),
                        "w3": ([1664, 4, 4992], "int16", "codes"),
                        "xq": ([4, 19968], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        8: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([8, 19968], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2",
                    "config": {
                        "block_sizes": [16, 16, 128],
                        "loop_orders": [[0, 1]],
                        "metal_matmul": "fragment",
                        "metal_tabulate_max_entries": 0,
                        "num_threads": [1, 1, 32],
                        "num_warps": 8,
                        "pid_type": "flat",
                        "range_num_stages": [0],
                    },
                    "args": {
                        "off": ([78, 6656], "float16", "offset"),
                        "s": ([8], "float32", "launch0.s_out"),
                        "sc": ([78, 6656], "float16", "scale"),
                        "w16": ([6656, 4992], "int16", "codes"),
                        "xq": ([8, 19968], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        12: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([12, 19968], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2",
                    "config": {
                        "block_sizes": [16, 16, 64],
                        "metal_matmul": "fragment",
                        "num_warps": 8,
                    },
                    "args": {
                        "off": ([78, 6656], "float16", "offset"),
                        "s": ([12], "float32", "launch0.s_out"),
                        "sc": ([78, 6656], "float16", "scale"),
                        "w16": ([6656, 4992], "int16", "codes"),
                        "xq": ([12, 19968], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        16: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([16, 19968], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2",
                    "config": {
                        "block_sizes": [16, 16, 64],
                        "metal_matmul": "fragment",
                        "num_warps": 16,
                    },
                    "args": {
                        "off": ([78, 6656], "float16", "offset"),
                        "s": ([16], "float32", "launch0.s_out"),
                        "sc": ([78, 6656], "float16", "scale"),
                        "w16": ([6656, 4992], "int16", "codes"),
                        "xq": ([16, 19968], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        24: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([24, 19968], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [32, 16, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 4,
                    },
                    "args": {
                        "off": ([78, 6656], "float16", "offset"),
                        "s": ([24], "float32", "launch0.s_out"),
                        "sc": ([78, 6656], "float16", "scale"),
                        "w16": ([6656, 4992], "int16", "codes"),
                        "xq": ([24, 19968], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        32: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([32, 19968], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [32, 16, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 4,
                    },
                    "args": {
                        "off": ([78, 6656], "float16", "offset"),
                        "s": ([32], "float32", "launch0.s_out"),
                        "sc": ([78, 6656], "float16", "scale"),
                        "w16": ([6656, 4992], "int16", "codes"),
                        "xq": ([32, 19968], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        48: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([48, 19968], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [16, 32, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 8,
                    },
                    "args": {
                        "off": ([78, 6656], "float16", "offset"),
                        "s": ([48], "float32", "launch0.s_out"),
                        "sc": ([78, 6656], "float16", "scale"),
                        "w16": ([6656, 4992], "int16", "codes"),
                        "xq": ([48, 19968], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        64: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([64, 19968], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [32, 16, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 2,
                    },
                    "args": {
                        "off": ([78, 6656], "float16", "offset"),
                        "s": ([64], "float32", "launch0.s_out"),
                        "sc": ([78, 6656], "float16", "scale"),
                        "w16": ([6656, 4992], "int16", "codes"),
                        "xq": ([64, 19968], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        70: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([70, 19968], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [16, 16, 128],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 4,
                    },
                    "args": {
                        "off": ([78, 6656], "float16", "offset"),
                        "s": ([70], "float32", "launch0.s_out"),
                        "sc": ([78, 6656], "float16", "scale"),
                        "w16": ([6656, 4992], "int16", "codes"),
                        "xq": ([70, 19968], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        128: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([128, 19968], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [32, 16, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 2,
                    },
                    "args": {
                        "off": ([78, 6656], "float16", "offset"),
                        "s": ([128], "float32", "launch0.s_out"),
                        "sc": ([78, 6656], "float16", "scale"),
                        "w16": ([6656, 4992], "int16", "codes"),
                        "xq": ([128, 19968], "float16", "launch0.xq"),
                    },
                },
            ],
        },
    },
    # lm_head
    (202048, 6656): {
        1: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([1, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_qmvc_v8_m1_r4",
                    "config": {
                        "block_sizes": [128, 2],
                        "num_warps": 32,
                        "pid_type": "flat",
                    },
                    "args": {
                        "off3": ([26, 50512, 4], "float16", "offset"),
                        "s": ([1], "float32", "launch0.s_out"),
                        "sc3": ([26, 50512, 4], "float16", "scale"),
                        "w3": ([50512, 4, 1664], "int16", "codes"),
                        "xq": ([1, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        2: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([2, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_qmvc_v8_m2_r8",
                    "config": {
                        "block_sizes": [32, 1],
                        "num_threads": [0, 512],
                        "num_warps": 32,
                        "pid_type": "flat",
                    },
                    "args": {
                        "off3": ([26, 25256, 8], "float16", "offset"),
                        "s": ([2], "float32", "launch0.s_out"),
                        "sc3": ([26, 25256, 8], "float16", "scale"),
                        "w3": ([25256, 8, 1664], "int16", "codes"),
                        "xq": ([2, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        3: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([3, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_qmvc_v8_m3_r8",
                    "config": {
                        "block_sizes": [32, 8],
                        "num_threads": [256, 1024],
                        "num_warps": 8,
                        "pid_type": "flat",
                    },
                    "args": {
                        "off3": ([26, 25256, 8], "float16", "offset"),
                        "s": ([3], "float32", "launch0.s_out"),
                        "sc3": ([26, 25256, 8], "float16", "scale"),
                        "w3": ([25256, 8, 1664], "int16", "codes"),
                        "xq": ([3, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        4: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([4, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_qmvc_v8_m4_r4",
                    "config": {
                        "block_sizes": [32, 4],
                        "num_threads": [32, 4],
                        "num_warps": 4,
                    },
                    "args": {
                        "off3": ([26, 50512, 4], "float16", "offset"),
                        "s": ([4], "float32", "launch0.s_out"),
                        "sc3": ([26, 50512, 4], "float16", "scale"),
                        "w3": ([50512, 4, 1664], "int16", "codes"),
                        "xq": ([4, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        8: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([8, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2",
                    "config": {
                        "block_sizes": [16, 64, 128],
                        "loop_orders": [[0, 1]],
                        "metal_matmul": "fragment",
                        "metal_tabulate_max_entries": 0,
                        "num_threads": [2, 4, 4],
                        "num_warps": 2,
                        "pid_type": "flat",
                        "range_num_stages": [0],
                    },
                    "args": {
                        "off": ([26, 202048], "float16", "offset"),
                        "s": ([8], "float32", "launch0.s_out"),
                        "sc": ([26, 202048], "float16", "scale"),
                        "w16": ([202048, 1664], "int16", "codes"),
                        "xq": ([8, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        12: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([12, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2",
                    "config": {
                        "block_sizes": [16, 32, 64],
                        "metal_matmul": "fragment",
                        "num_warps": 4,
                    },
                    "args": {
                        "off": ([26, 202048], "float16", "offset"),
                        "s": ([12], "float32", "launch0.s_out"),
                        "sc": ([26, 202048], "float16", "scale"),
                        "w16": ([202048, 1664], "int16", "codes"),
                        "xq": ([12, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        16: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([16, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2",
                    "config": {
                        "block_sizes": [16, 32, 64],
                        "metal_matmul": "fragment",
                        "num_warps": 4,
                    },
                    "args": {
                        "off": ([26, 202048], "float16", "offset"),
                        "s": ([16], "float32", "launch0.s_out"),
                        "sc": ([26, 202048], "float16", "scale"),
                        "w16": ([202048, 1664], "int16", "codes"),
                        "xq": ([16, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        24: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([24, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [32, 32, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 4,
                    },
                    "args": {
                        "off": ([26, 202048], "float16", "offset"),
                        "s": ([24], "float32", "launch0.s_out"),
                        "sc": ([26, 202048], "float16", "scale"),
                        "w16": ([202048, 1664], "int16", "codes"),
                        "xq": ([24, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
        48: {
            "output": "launch1.out",
            "launches": [
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_quant",
                    "config": {
                        "block_sizes": [1024],
                        "num_warps": 32,
                    },
                    "args": {
                        "x": ([48, 6656], "bfloat16", "x"),
                    },
                },
                {
                    "kernel": f"{KERNEL_MODULE}:w4a8_fragq2h",
                    "config": {
                        "block_sizes": [16, 32, 64],
                        "metal_fragment_native_dtype": True,
                        "metal_matmul": "fragment",
                        "num_warps": 8,
                    },
                    "args": {
                        "off": ([26, 202048], "float16", "offset"),
                        "s": ([48], "float32", "launch0.s_out"),
                        "sc": ([26, 202048], "float16", "scale"),
                        "w16": ([202048, 1664], "int16", "codes"),
                        "xq": ([48, 6656], "float16", "launch0.xq"),
                    },
                },
            ],
        },
    },
}
