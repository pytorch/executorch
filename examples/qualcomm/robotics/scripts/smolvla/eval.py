# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Sequence
from multiprocessing.connection import Client
from pathlib import Path

from executorch.examples.qualcomm.robotics.scripts.requirements import (
    check_requirements,
)
from executorch.examples.qualcomm.robotics.scripts.stages import Stage

# The evals run the LIBERO simulator of lerobot[libero] in this process.
check_requirements()

# Must be set before the LIBERO env imports MuJoCo.
os.environ.setdefault("MUJOCO_GL", "glfw")

from executorch.examples.qualcomm.robotics.policies.smolvla.exporter import (
    make_exporter,
    make_policy_cfg,
    make_processors,
)
from executorch.examples.qualcomm.robotics.rollout.libero import (
    LIBERO_BENCHMARKS,
    make_libero_env_cfgs,
)
from executorch.examples.qualcomm.robotics.rollout.rollout import run_eval


FORMAT = "[%(levelname)s %(asctime)s %(filename)s:%(lineno)s] %(message)s"
logging.basicConfig(level=logging.INFO, format=FORMAT)
logging.getLogger().setLevel(logging.INFO)
logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="smolvla")
    parser.add_argument(
        "--stages",
        nargs="+",
        type=Stage,
        choices=list(POLICY_MAKERS),
        default=[Stage.EXPORTED],
        help="Stages of the graphs to evaluate, in order, under the same evaluation "
        "settings: " + ", ".join(POLICY_MAKERS) + ".",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed of the noise each action chunk is sampled from.",
    )
    parser.add_argument(
        "--max-lang-token-length",
        type=int,
        default=50,
        help="Static language token length of the exported graphs, which the tokenizer "
        "pads every task to; the longer tasks are dropped.",
    )
    parser.add_argument(
        "--n-action-steps",
        type=int,
        default=50,
        help="Actions of each chunk to execute.",
    )
    parser.add_argument(
        "--eval-benchmarks",
        nargs="+",
        choices=LIBERO_BENCHMARKS,
        default=["libero_10"],
        help="LIBERO benchmarks to evaluate, each of them: "
        + ", ".join(LIBERO_BENCHMARKS)
        + ".",
    )
    parser.add_argument(
        "--eval-task-ids",
        type=int,
        nargs="+",
        default=[9],
        help="Tasks of each --eval-benchmarks benchmark to evaluate, as lerobot task_ids. "
        "Each id must be a task of every benchmark.",
    )
    parser.add_argument("--eval-start-seed", type=int, default=0)
    parser.add_argument("--eval-max-episode-steps", type=int, default=300)
    parser.add_argument(
        "--eval-n-episodes",
        type=int,
        default=1,
        help="Episodes to evaluate each task with, seeded from --eval-start-seed.",
    )
    parser.add_argument(
        "--eval-max-episodes-rendered",
        type=int,
        default=1,
        help="Episodes of each task to write videos of; 0 computes only the metrics.",
    )
    parser.add_argument("--eval-output-dir", type=Path, default=Path("outputs"))

    # For CI, the eval.py script runs in a subprocess, and sends the metrics of each stage to the parent process.
    parser.add_argument("--ip", help="IP address to send the metrics of each stage to.")
    parser.add_argument(
        "--port",
        type=int,
        default=-1,
        help="Port to send the metrics of each stage to.",
    )
    return parser


# Each stage of the graphs to evaluate, with the function that makes its policy.
POLICY_MAKERS = {
    Stage.EXPORTED: lambda args: make_exporter(
        make_policy_cfg(args.max_lang_token_length),
        n_action_steps=args.n_action_steps,
        seed=args.seed,
    )
    .export()
    .policy,
}


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    metrics = {}
    try:
        # Each stage is evaluated on its own, with the processors and tasks of the
        # language length its graphs take.
        for stage in args.stages:
            logger.info(f"Make the {stage} graphs")
            policy = POLICY_MAKERS[stage](args)
            preprocessor, postprocessor = make_processors(policy.config)
            env_cfgs = make_libero_env_cfgs(
                args.eval_benchmarks, args.eval_task_ids, preprocessor, policy.config
            )

            logger.info(
                f"Evaluate the {stage} graphs, at a language length of "
                f"{policy.config.tokenizer_max_length} tokens"
            )
            info = run_eval(
                env_cfgs,
                policy.config,
                policy,
                preprocessor,
                postprocessor,
                name=f"{stage}_eval",
                n_episodes=args.eval_n_episodes,
                start_seed=args.eval_start_seed,
                max_steps=args.eval_max_episode_steps,
                videos_dir=args.eval_output_dir,
                max_episodes_rendered=args.eval_max_episodes_rendered,
            )
            metrics[stage] = info["overall"]
    except Exception as e:
        metrics = {"Error": str(e)}
        raise
    finally:
        if args.ip and args.port != -1:
            with Client((args.ip, args.port)) as conn:
                conn.send(json.dumps(metrics))


if __name__ == "__main__":
    main()
