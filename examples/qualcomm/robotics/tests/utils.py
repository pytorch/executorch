# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The language steps of the saved SmolVLA preprocessor, with the SmolVLM tokenizer."""

import functools

from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.processor import (
    NewLineTaskProcessorStep,
    PolicyProcessorPipeline,
    TokenizerProcessorStep,
)
from transformers import AutoTokenizer


@functools.cache
def tokenizer():
    return AutoTokenizer.from_pretrained(SmolVLAConfig().vlm_model_name)


def num_tokens(text: str) -> int:
    return len(tokenizer()(text)["input_ids"])


def make_preprocessor(
    max_length: int, *, newline: bool = True, **tokenizer_overrides
) -> PolicyProcessorPipeline:
    """The language steps of the saved SmolVLA preprocessor, padding every task to
    max_length without truncation unless tokenizer_overrides say otherwise."""
    steps = [NewLineTaskProcessorStep()] if newline else []
    steps.append(
        TokenizerProcessorStep(
            tokenizer=tokenizer(),
            **{
                "max_length": max_length,
                "padding": "max_length",
                "truncation": False,
                **tokenizer_overrides,
            },
        )
    )
    return PolicyProcessorPipeline(steps=steps)
