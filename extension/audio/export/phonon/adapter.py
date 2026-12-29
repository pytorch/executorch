# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
from pathlib import Path

from ..flow_lm.adapter import FlowLMAdapter
from .checkpoint import from_transformers
from .model import Phonon
from .spec import SPEC


class Adapter(FlowLMAdapter):
    spec = SPEC

    def load(self, checkpoint: Path, options):
        if (
            json.loads((checkpoint / "config.json").read_text()).get("model_type")
            == "gradium_phonon_tts"
        ):
            return from_transformers(checkpoint)
        return Phonon.from_checkpoint(checkpoint / "model.safetensors")

    def manifest_fields(self, cfg, options):
        return {
            "dynamic": {"S": [1, cfg.max_prefill]},
            **options.manifest_fields(),
        }
