# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import json
from typing import Optional

import torch

from executorch.examples.models.llama.export_llama_lib import (
    EXECUTORCH_DEFINED_MODELS,
    TORCHTUNE_DEFINED_MODELS,
)
from executorch.exir.scalar_type import ScalarType

from executorch.extension.pybindings.portable_lib import _load_for_executorch

# Load custom ops and quantized ops.
from executorch.extension.pybindings import portable_lib  # noqa # usort: skip

from executorch.examples.models.llama.runner.generation import LlamaRunner

# Note: import this after portable_lib
from executorch.extension.llm.custom_ops import custom_ops  # noqa # usort: skip
from executorch.kernels import quantized  # noqa


class NativeLlamaRunner(LlamaRunner):
    """
    Runs llama via ExecuTorch with provided pte file.
    """

    def __init__(self, args, *, method_name: Optional[str] = None):
        with open(args.params, "r") as f:
            params = json.loads(f.read())
        self.model = _load_for_executorch(args.pte)
        method_names = self.model.method_names()
        self.method_name = "forward" if method_name is None else method_name
        if self.method_name not in method_names:
            raise ValueError(
                f"Method '{self.method_name}' not found in exported program. "
                f"Available methods: {sorted(method_names)}"
            )
        kv_cache = args.kv_cache
        vocab_size = params["vocab_size"]
        if method_name is not None:
            if "use_kv_cache" in method_names:
                kv_cache = bool(self.model.run_method("use_kv_cache")[0])
                if args.kv_cache and not kv_cache:
                    raise ValueError("-kv conflicts with exported use_kv_cache")
            if "get_vocab_size" in method_names:
                vocab_size = int(self.model.run_method("get_vocab_size")[0])
            if "get_max_seq_len" in method_names:
                self.step_limit = int(self.model.run_method("get_max_seq_len")[0])
            if kv_cache and "get_max_context_len" in method_names:
                self.context_limit = int(
                    self.model.run_method("get_max_context_len")[0]
                )
            self._validate_method(kv_cache, vocab_size)
        enable_dynamic_shape = False
        if "enable_dynamic_shape" in method_names:
            enable_dynamic_shape = bool(
                self.model.run_method("enable_dynamic_shape")[0]
            )
        super().__init__(
            tokenizer_path=args.tokenizer,
            tokenizer_config_path=args.tokenizer_config,
            max_seq_len=args.max_len,
            max_batch_size=1,
            use_kv_cache=kv_cache,
            vocab_size=vocab_size,
            enable_dynamic_shape=enable_dynamic_shape,
        )

    def _validate_method(self, kv_cache: bool, vocab_size: int) -> None:
        meta = self.model.method_meta(self.method_name)
        ranks = (2, 1) if kv_cache else (2,)
        if meta.num_inputs() != len(ranks):
            raise ValueError(
                f"{self.method_name} expects {meta.num_inputs()} inputs, incompatible with kv_cache={kv_cache}. Check -kv."
            )
        if not meta.num_outputs():
            raise ValueError(f"{self.method_name} has no outputs")
        try:
            for index, rank in enumerate(ranks):
                info = meta.input_tensor_meta(index)
                if len(info.sizes()) != rank or info.dtype() != ScalarType.LONG:
                    raise ValueError(
                        f"{self.method_name} input {index} must be a rank-{rank} int64 tensor"
                    )
            output = meta.output_tensor_meta(0)
        except (IndexError, RuntimeError, TypeError) as error:
            raise ValueError(
                f"{self.method_name} requires tensor inputs and a tensor output"
            ) from error
        shape = output.sizes()
        if len(shape) in (2, 3) and shape[0] != 1:
            raise ValueError(
                f"{self.method_name} requires logits with batch size 1, got {shape[0]}"
            )
        if (
            len(shape) not in (2, 3)
            or shape[-1] != vocab_size
            or output.dtype()
            not in (
                ScalarType.FLOAT,
                ScalarType.HALF,
                ScalarType.BFLOAT16,
                ScalarType.DOUBLE,
            )
        ):
            raise ValueError(
                f"{self.method_name} requires floating-point logits of rank 2 or 3 with vocabulary size {vocab_size}"
            )

    def forward(
        self,
        tokens: torch.Tensor,
        input_pos: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return (
            self.model.run_method(self.method_name, (tokens, input_pos))
            if input_pos is not None
            else self.model.run_method(self.method_name, (tokens,))
        )[0]


def validate_args(args) -> None:
    if args.tokenizer and args.tokenizer.endswith(".json"):
        if not args.tokenizer_config:
            raise TypeError(
                "Json tokenizers require an accompanying tokenizer config (--tokenizer_config) to be specified."
            )


def build_args_parser() -> argparse.ArgumentParser:
    # TODO: merge these with build_args_parser from export_llama_lib.
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="llama3",
        choices=EXECUTORCH_DEFINED_MODELS + TORCHTUNE_DEFINED_MODELS,
    )

    add_generation_args(parser)
    parser.add_argument(
        "--method_name",
        type=str,
        help="Method name to execute from the exported program (default: forward).",
    )

    return parser


def add_generation_args(parser, *, required=False):
    parser.add_argument(
        "-f",
        "--pte",
        required=required,
        type=str,
        default=None,
        help="path to exported executorch .pte file",
    )

    parser.add_argument(
        "-p", "--params", type=str, default=None, help="model params file"
    )

    parser.add_argument(
        "-t",
        "--tokenizer",
        required=required,
        type=str,
        default=None,
    )

    parser.add_argument(
        "--tokenizer_config",
        required=required,
        type=str,
        default=None,
        help="Path to an accompanying tokenizer_config.json, which provides metadata for the main tokenizer.json",
    )

    parser.add_argument(
        "--prompt",
        required=required,
        type=str,
        default="Hello",
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.6,
    )

    parser.add_argument(
        "-kv",
        "--kv_cache",
        action="store_true",
    )

    parser.add_argument(
        "--max_len",
        type=int,
        default=128,
        help="Maximum tokens per call, including the prompt.",
    )


def main() -> None:
    parser = build_args_parser()
    args = parser.parse_args()
    validate_args(args)
    runner = NativeLlamaRunner(args, method_name=args.method_name)
    generated_tokens = runner.text_completion(
        prompt=args.prompt,
        temperature=args.temperature,
    )
    print(f"Response: {generated_tokens}")


if __name__ == "__main__":
    main()  # pragma: no cover
