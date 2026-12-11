# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Checkpoint resolution for the registered audio families."""

from pathlib import Path

from .registry import specs
from .source import Checkpoint, inspect_checkpoint
from .spec import ModelOptions


def resolve_checkpoint(
    source: str | Path,
    *,
    family: str | None = None,
    revision: str | None = None,
    options: ModelOptions | dict | None = None,
    runtime: str = "ptn",
    metadata_only: bool = False
) -> Checkpoint:
    checkpoint = inspect_checkpoint(source, specs(), family=family, revision=revision)
    return checkpoint.resolve(
        checkpoint.spec.options(options or {}),
        runtime=runtime,
        metadata_only=metadata_only,
    )
