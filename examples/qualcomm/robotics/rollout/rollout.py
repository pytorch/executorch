# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Closed-loop evaluation of a policy with lerobot_eval.eval_policy_all(), for any lerobot
env and any lerobot PreTrainedPolicy.

The rollout runs the saved policy preprocessor before the policy, and
the saved policy postprocessor after it, which turns the normalized actions it returns
into the robot units the env postprocessor takes.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import EnvConfig
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.envs.utils import close_envs
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.processor import PolicyProcessorPipeline
from lerobot.scripts.lerobot_eval import eval_policy_all
from torch import Tensor

logger = logging.getLogger(__name__)


def policy_inputs(batch: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the observation tensors and the task strings the policy consumes."""
    return {
        key: value
        for key, value in batch.items()
        if (key.startswith("observation.") and isinstance(value, Tensor))
        or key == "task"
    }


def run_eval(
    env_cfgs: list[EnvConfig],
    policy_cfg: PreTrainedConfig,
    policy: PreTrainedPolicy,
    preprocessor: PolicyProcessorPipeline,
    postprocessor: PolicyProcessorPipeline,
    *,
    name: str,
    n_episodes: int,
    start_seed: int,
    max_steps: int,
    videos_dir: Path,
    max_episodes_rendered: int,
) -> dict:
    """lerobot_eval.eval_policy_all() of n_episodes episodes of each task the env_cfgs
    select, all of them in one evaluation, seeded from start_seed, each at most max_steps
    steps or the env's own limit. The env_cfgs are of one env, as its processors are
    made from the first. The first max_episodes_rendered episodes of each task are
    written to videos_dir/<name>/<suite>_<task_id>/; with 0, only the metrics are
    computed."""
    # {suite: {task_id: env}} of every env_cfg.
    envs = {}
    for env_cfg in env_cfgs:
        envs.update(make_env(env_cfg, n_envs=1))
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(
        env_cfg=env_cfgs[0],
        policy_cfg=policy_cfg,
    )
    try:
        info = eval_policy_all(
            envs,
            policy,
            env_preprocessor,
            env_postprocessor,
            preprocessor,
            postprocessor,
            n_episodes,
            max_episodes_rendered=max_episodes_rendered,
            videos_dir=videos_dir / name if max_episodes_rendered > 0 else None,
            start_seed=start_seed,
            max_episode_steps=max_steps,
        )
    finally:
        close_envs(envs)

    for task in info["per_task"]:
        logger.info(
            "[%s] %s task=%d pc_success=%.1f (%d/%d)",
            name,
            task["task_group"],
            task["task_id"],
            task["pc_success"],
            task["n_success"],
            task["n_episodes"],
        )
    overall = info["overall"]
    logger.info(
        "[%s] overall pc_success=%.1f (%d/%d) ci95=%s",
        name,
        overall["pc_success"],
        overall["n_success"],
        overall["n_episodes"],
        overall["pc_success_ci95"],
    )
    if overall["video_paths"]:
        logger.info(
            "[%s] %d videos written to %s",
            name,
            len(overall["video_paths"]),
            videos_dir / name,
        )
    return info
