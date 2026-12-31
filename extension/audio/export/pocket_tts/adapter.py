# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

from ..flow_lm.adapter import FlowLMAdapter
from ..flow_lm.step import KvInputFlowLMStep
from .model import PocketTTS
from .spec import catalog_assets, catalog_path, SPEC


class Adapter(FlowLMAdapter):
    spec = SPEC
    step_type = KvInputFlowLMStep

    def load(self, checkpoint: Path, options):
        return PocketTTS.from_checkpoint(
            checkpoint / catalog_path(options.language) / "model.safetensors"
        )

    def package_assets(self, model, options, runtime):
        return catalog_assets(options.language, self.hub_files)

    def manifest_fields(self, cfg, options):
        return {"model": f"pocket-tts-{options.language}", "quantize_group_size": None}
