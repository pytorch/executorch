# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import logging
from collections.abc import Mapping

from lerobot.processor import (
    NewLineTaskProcessorStep,
    PolicyProcessorPipeline,
    TokenizerProcessorStep,
)

logger = logging.getLogger(__name__)


def fit_language_length(
    preprocessor: PolicyProcessorPipeline,
    tasks: Mapping[int, str],
    language_length: int,
) -> list[int]:
    """The ids of tasks whose instruction fits language_length, the static language
    length the graphs are exported with: tokenized as the saved preprocessor does, with
    the newline its NewLineTaskProcessorStep appends if it has one, at most
    language_length tokens. As the tokenizer does not truncate, the other tasks are
    dropped and logged."""
    tokenizer = next(
        (
            step
            for step in preprocessor.steps
            if isinstance(step, TokenizerProcessorStep)
        ),
        None,
    )
    if tokenizer is None:
        raise ValueError("The preprocessor must tokenize with TokenizerProcessorStep")
    # Due to the limitation of HTP backend, the graphs are exported with a static
    # language length, which the tokenizer must pad every task to; it must not
    # truncate, so a longer task is dropped here instead.
    if not (
        tokenizer.padding == "max_length"
        and not tokenizer.truncation
        and tokenizer.max_length == language_length
    ):
        raise ValueError(
            f"The tokenizer_processor must pad to max_length={language_length} "
            f"without truncation, got padding={tokenizer.padding!r}, "
            f"truncation={tokenizer.truncation}, max_length={tokenizer.max_length}; "
            "override it with the --max-lang-token-length the graphs are exported with"
        )
    appends_newline = any(
        isinstance(step, NewLineTaskProcessorStep) for step in preprocessor.steps
    )
    kept = []
    for task_id, task in tasks.items():
        text = f"{task}\n" if appends_newline and not task.endswith("\n") else task
        length = len(tokenizer.input_tokenizer(text)["input_ids"])
        if length <= language_length:
            kept.append(task_id)
        else:
            logger.debug(
                "Dropped task %d %r: its %d tokens are more than "
                "--max-lang-token-length=%d",
                task_id,
                task,
                length,
                language_length,
            )
    if len(kept) < len(tasks):
        logger.info(
            "Dropped %d of %d tasks: their instructions are longer than "
            "--max-lang-token-length=%d tokens",
            len(tasks) - len(kept),
            len(tasks),
            language_length,
        )
    if not kept:
        raise ValueError(
            f"None of the {len(tasks)} tasks fits --max-lang-token-length="
            f"{language_length} tokens"
        )
    return kept
