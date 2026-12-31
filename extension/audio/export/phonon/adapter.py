# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import warnings
from dataclasses import replace
from functools import partial
from pathlib import Path

import httpx
import torch
from safetensors.torch import load_file

from ..flow_lm.adapter import FlowLMAdapter
from ..spec import voice_catalog_asset
from .checkpoint import from_transformers
from .model import Phonon
from .spec import SPEC
from .voices import preset_voices, VOICE_DIM, VOICES_REPO


def _validate_voice(path: Path, dim: int, max_prefill: int) -> None:
    voice = load_file(str(path)).get("speaker_wavs")
    if (
        voice is None
        or voice.ndim != 3
        or voice.shape[:2] != (1, dim)
        or not 0 < voice.shape[2] <= max_prefill
        or voice.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        or not torch.isfinite(voice).all()
    ):
        raise ValueError(
            f"{path}: expected finite speaker_wavs shaped [1, {dim}, 1..{max_prefill}] in F32, F16 or BF16"
        )


class Adapter(FlowLMAdapter):
    spec = SPEC

    def load(self, checkpoint: Path, options):
        if (
            json.loads((checkpoint / "config.json").read_text()).get("model_type")
            == "gradium_phonon_tts"
        ):
            model = from_transformers(checkpoint)
        else:
            model = Phonon.from_checkpoint(checkpoint / "model.safetensors")
        _validate_voice(
            checkpoint / "default-voice.safetensors",
            model.voice_embedding().input_dim,
            model.cfg.max_prefill,
        )
        return model

    def package_assets(self, model, options, runtime):
        cfg = model.cfg
        dim = model.voice_embedding().input_dim
        assets = {asset.role: asset for asset in self.spec.assets(runtime)}
        default = assets["default_voice"]
        presets = {}
        if self.hub_files and cfg.languages and dim == VOICE_DIM:
            try:
                presets = preset_voices(cfg.languages)
            except (httpx.HTTPError, OSError) as error:
                warnings.warn(
                    f"Couldn't list the voices in {VOICES_REPO}, so voices.json has "
                    f"only the bundled voice: {error}",
                    stacklevel=2,
                )
        bundled = self.hub_files.get(default.filename)
        name = next(
            (
                name
                for name, file in presets.items()
                if bundled is not None and file.sha256 == bundled.sha256
            ),
            "default",
        )
        assets["default_voice"] = default = replace(
            default,
            filename=f"voice-{name}.safetensors",
            source=default.source_path,
            validate=partial(_validate_voice, dim=dim, max_prefill=cfg.max_prefill),
        )
        catalog = voice_catalog_asset(cfg.languages, {name: default}, presets)
        return (*assets.values(), catalog)

    def manifest_fields(self, cfg, options):
        return {"dynamic": {"S": [1, cfg.max_prefill]}, **options.manifest_fields()}
