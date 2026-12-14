# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import replace
from functools import partial
from pathlib import Path

from ..flow_lm.adapter import FlowLMAdapter
from .model import PocketTTS
from .spec import SPEC, WEIGHTS
from .voice import load_voice


class Adapter(FlowLMAdapter):
    spec = SPEC
    dense_xnnpack_convs = True

    def load(self, checkpoint: Path, options):
        return PocketTTS.from_checkpoint(checkpoint / WEIGHTS)

    def package_assets(self, model, runtime):
        validate_voice = partial(load_voice, dim=model.cfg.dim)
        return tuple(
            (
                replace(asset, validate=validate_voice)
                if asset.role == "default_voice"
                else asset
            )
            for asset in self.spec.assets(runtime)
        )

    def manifest_fields(self, cfg, options, target):
        return {
            "model": "pocket-tts-b6369a24",
            "quantize_group_size": None,
        }
