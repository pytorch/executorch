# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""NVFP4 launches using the INT4 family's compilation and tile selection."""

import torch
import triton

from executorch.backends.cuda.triton.kernels.quantized_gemm_tuning import (
    launch_tuned_kernel,
)

# Launches the config ``triton.autotune`` picked at M's size hint, or only
# queues the configs' compilation during a candidate prepass.
launch_nvfp4_kernel = launch_tuned_kernel


def prune_nvfp4_stages(configs, named_args, **kwargs):
    values = {**named_args, **kwargs}
    split = values.get("SPLIT_K", values.get("SPLIT", 1))
    eligible = [
        config
        for config in configs
        if not config.kwargs.get("HALF2", False) or values.get("NATIVE", False)
    ]
    kept = [
        config
        for config in eligible
        if config.num_stages
        <= (int(values["K"]) + config.kwargs["BK"] * split - 1)
        // (config.kwargs["BK"] * split)
    ]
    return kept or [min(eligible, key=lambda config: config.num_stages)]


@torch._dynamo.assume_constant_result
def is_sm100():
    """Whether the GPU has SM100's tensor cores: compute capability 10.0 or 10.3."""
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
    )


def sm100_scaled_gemm(kernel, weight_major=None, prefill=False):
    """``kernel`` on SM100's tiles. tcgen05 takes a 128-row tile even for decode;
    the kernels mask the extra rows on load and store. A tuner of its own keeps
    an untuned AOTI trace from picking a warp MMA tile or reusing its cache.
    ``weight_major``: the (BK, stages) of one more tile, for up to 16 rows, that
    puts 128 weight rows on tcgen05's fixed dimension instead. ``prefill`` adds
    the BK 256 tile that wins on a step of many rows."""
    flags = {"WEIGHT_MAJOR": False} if "WEIGHT_MAJOR" in kernel.arg_names else {}
    configs = [
        triton.Config(
            {"BM": 128, "BN": bn, "BK": bk, "GROUP_M": gm, **flags},
            num_warps=warps,
            num_stages=stages,
        )
        for bn, bk, gm, warps, stages in (
            (64, 128, 1, 4, 1),
            (64, 128, 1, 4, 2),
            (128, 128, 1, 4, 3),
            (128, 128, 8, 8, 2),
            (128, 256, 1, 4, 2),
            (256, 128, 8, 4, 3),
            *([(128, 256, 1, 4, 3)] if prefill else []),
        )
    ]
    if weight_major is not None:
        bk, stages = weight_major
        configs.append(
            triton.Config(
                {"BM": 16, "BN": 128, "BK": bk, "GROUP_M": 1, "WEIGHT_MAJOR": True},
                num_warps=4,
                num_stages=stages,
            )
        )
    return triton.autotune(
        configs=configs,
        key=kernel.keys,
        prune_configs_by={"early_config_prune": prune_nvfp4_stages},
        do_bench=kernel.do_bench,
    )(kernel.fn)
