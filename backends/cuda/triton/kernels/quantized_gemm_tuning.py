# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Launches of autotuned quantized GEMM kernels outside ``QuantizedGemmFamily``,
with the family's parallel compilation and tile selection, and their timing:
splits and tiles are timed as the median of three cold CUDA-graph means."""

import functools

from executorch.backends.cuda.autotune.cuda_graph_timing import time_with_cuda_graph_us
from executorch.backends.cuda.autotune.launch_params import _size_hint
from executorch.backends.cuda.triton.kernels import quantized_gemm_utils
from executorch.backends.cuda.triton.kernels.quantized_gemm_family import (
    _async_compile,
    _parallel_compile_available,
    _precompile_untuned_configs,
    _queue_untuned_configs,
    _QUEUING_ONLY,
    _tuned_kernel,
)
from torch.library import wrap_triton

# ``do_bench`` of ``autotune_launch_param`` (splits) and ``triton.autotune``
# (tiles).
graph_launch_bench = functools.partial(
    time_with_cuda_graph_us, statistic="mean", replays=3
)
graph_tile_bench = functools.partial(
    quantized_gemm_utils.autotune_do_bench, statistic="mean", replays=3
)


def launch_tuned_kernel(kernel, grid, args, m_argument, **constexprs):
    """Launches autotuned ``kernel`` on ``grid`` with the config its autotuner
    picked for ``args`` with ``args[m_argument]`` (M) at its size hint, or
    only queues its configs' compilation during a candidate prepass."""
    if _QUEUING_ONLY.get():
        if (
            not _parallel_compile_available()
            or _async_compile.active_mode.get() is None
        ):
            raise RuntimeError("candidate prepass lost its active compile pool")
        _queue_untuned_configs(kernel, args, constexprs)
        return
    _precompile_untuned_configs(kernel, args, constexprs)
    hinted = list(args)
    hinted[m_argument] = _size_hint(hinted[m_argument])
    selected = _tuned_kernel(kernel, tuple(hinted), constexprs)
    wrap_triton(selected)[grid](*args, **constexprs)


def prune_stages(configs, named_args, **kwargs):
    """``early_config_prune`` keeping configs with at most as many stages as
    their K loop has trips per split (``K``, ``BK`` and ``SPLIT``), or else the
    config with the fewest stages."""
    values = {**named_args, **kwargs}
    split = values.get("SPLIT", 1)
    kept = [
        config
        for config in configs
        if config.num_stages
        <= (int(values["K"]) + config.kwargs["BK"] * split - 1)
        // (config.kwargs["BK"] * split)
    ]
    return kept or [min(configs, key=lambda config: config.num_stages)]
