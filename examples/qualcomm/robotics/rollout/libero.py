# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The lerobot LIBERO env configs to evaluate a policy exported with a static language
length and image size on, with run_eval."""

from __future__ import annotations

from collections.abc import Sequence

from executorch.examples.qualcomm.robotics.policies.language import fit_language_length
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.processor import PolicyProcessorPipeline
from libero.libero import benchmark

# The LIBERO benchmarks with tasks: get_benchmark_dict also registers libero_100,
# which has no task map, so it cannot be built.
LIBERO_BENCHMARKS = sorted(benchmark.task_maps)


def make_libero_env_cfgs(
    benchmark_names: Sequence[str],
    task_ids: Sequence[int],
    preprocessor: PolicyProcessorPipeline,
    policy_cfg: PreTrainedConfig,
    *,
    fps: int = 20,
) -> list[LiberoEnvConfig]:
    """The task_ids tasks of each benchmark, as lerobot applies task_ids to every suite,
    but those too long for the static language length of the policy. The cameras render
    at the image size of the policy, which the graphs are exported with, instead of
    LIBERO's 360x360: a lerobot policy may resize any image itself, the exported graphs
    do not. LiberoEnvConfig passes fps to robosuite as its control_freq, so it stays at
    robosuite's 20 Hz, which the LIBERO demonstrations are recorded at, unless the
    policy acts at another rate."""
    suites = {name: benchmark.get_benchmark_dict()[name]() for name in benchmark_names}
    num_tasks = {name: len(suite.tasks) for name, suite in suites.items()}
    if not all(0 <= task_id < min(num_tasks.values()) for task_id in task_ids):
        raise ValueError(
            f"task_ids {list(task_ids)} must be tasks of every benchmark: "
            + ", ".join(f"{name} has tasks 0-{n - 1}" for name, n in num_tasks.items())
        )
    _, image_height, image_width = next(iter(policy_cfg.image_features.values())).shape
    return [
        LiberoEnvConfig(
            task=name,
            task_ids=fit_language_length(
                preprocessor,
                {task_id: suite.get_task(task_id).language for task_id in task_ids},
                policy_cfg.tokenizer_max_length,
            ),
            observation_height=image_height,
            observation_width=image_width,
            fps=fps,
        )
        for name, suite in suites.items()
    ]
