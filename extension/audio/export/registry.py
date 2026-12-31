# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from importlib import import_module

from .source import inspect_checkpoint
from .spec import ModelSpec

FAMILIES = ("phonon", "pocket_tts", "qwen3_tts", "supertonic", "whisper")


def specs() -> tuple[ModelSpec, ...]:
    return tuple(import_module(f".{name}.spec", __package__).SPEC for name in FAMILIES)


def model_family(source: str, family: str | None = None) -> str:
    return inspect_checkpoint(source, specs(), family=family).spec.name
