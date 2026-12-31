# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import argparse
from dataclasses import dataclass

from executorch.examples.models.llama.runner.native import (
    add_generation_args,
    NativeLlamaRunner,
    validate_args as validate_runner_args,
)


@dataclass
class CompletionResult:
    method_name: str
    token_ids: list[int]
    text: str


def build_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare base and LoRA completions from one Qwen3 "
        "multimethod export."
    )
    add_generation_args(parser, required=True)
    parser.set_defaults(
        params="examples/models/qwen3/config/0_6b_config.json", temperature=0.0
    )
    parser.add_argument(
        "--base_method",
        default="base_forward",
        help="Method name for the base-model path.",
    )
    parser.add_argument(
        "--lora_method",
        default="lora_forward",
        help="Method name for the adapted-model path.",
    )
    parser.add_argument(
        "--require_difference",
        action="store_true",
        help="Fail when both methods generate identical token IDs.",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    validate_runner_args(args)
    if args.max_len <= 0:
        raise ValueError("--max_len must be positive for comparison runs.")
    if args.temperature != 0.0:
        raise ValueError(
            "Comparison helper requires --temperature 0.0 for deterministic runs."
        )
    if args.base_method == args.lora_method:
        raise ValueError(
            "--base_method and --lora_method must select distinct exported methods."
        )


def run_completion(
    args: argparse.Namespace,
    method_name: str,
) -> CompletionResult:
    runner = NativeLlamaRunner(args, method_name=method_name)
    token_ids = runner.text_completion(
        prompt=args.prompt,
        temperature=args.temperature,
    )
    return CompletionResult(
        method_name=method_name,
        token_ids=token_ids,
        text=runner.tokenizer.decode(token_ids),
    )


def _print_result(result: CompletionResult) -> None:
    print(f"[{result.method_name}] token_ids={result.token_ids}")
    print(f"[{result.method_name}] text={result.text!r}")


def main() -> int:
    parser = build_args_parser()
    args = parser.parse_args()
    validate_args(args)

    base_result = run_completion(args, args.base_method)
    lora_result = run_completion(args, args.lora_method)

    _print_result(base_result)
    _print_result(lora_result)

    if base_result.token_ids != lora_result.token_ids:
        print(
            f"Comparison: methods '{args.base_method}' and "
            f"'{args.lora_method}' differ."
        )
        return 0
    if not args.require_difference:
        print(
            f"Comparison: methods '{args.base_method}' and "
            f"'{args.lora_method}' match."
        )
        return 0
    print(
        f"Comparison failed: methods '{args.base_method}' and "
        f"'{args.lora_method}' produced identical completions."
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
