# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""NVFP4 launches using the INT4 family's compilation and tile selection."""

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
