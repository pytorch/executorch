# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import torch
from executorch.examples.models.supertonic.export import common
from executorch.examples.models.supertonic.loaders.voice_style_loader import (
    load_voice_style,
)
from executorch.examples.models.supertonic.model.config import TTSConfig
from executorch.examples.models.supertonic.preprocessing import (
    AVAILABLE_LANGUAGES,
    UnicodeProcessor,
)
from safetensors.torch import save
from torch import nn, Tensor
from torch.export import Dim

from ..adapter import AudioAdapter, AudioExportBundle, PreparedMethod, TargetProfile
from ..spec import Asset, voice_catalog_asset
from .rewrites import prepare_models
from .spec import SPEC, SupertonicOptions, VOICES
from .unicode_table import encode_unicode_table


class Supertonic(nn.Module):
    def __init__(
        self,
        cfg: TTSConfig,
        models: dict[str, nn.Module],
        voices: dict[str, dict[str, Tensor]],
        unicode_table: bytes,
    ):
        super().__init__()
        self.cfg = cfg
        self.models = nn.ModuleDict(models)
        self.voices = voices
        self.unicode_table = unicode_table


def load_voices(checkpoint: Path) -> dict[str, dict[str, Tensor]]:
    voices = {}
    for name in VOICES:
        path = checkpoint / "voice_styles" / f"{name}.json"
        style = load_voice_style([path])
        tensors = {
            "style_dp": torch.from_numpy(style.dp),
            "style_ttl": torch.from_numpy(style.ttl),
        }
        if not all(torch.isfinite(value).all() for value in tensors.values()):
            raise ValueError(f"{path}: expected finite voice style tensors")
        voices[name] = tensors
    return voices


def _tensor_spec(name, shape, dtype="float32") -> dict:
    return {"name": name, "shape": list(shape), "dtype": dtype}


def _input_contract(names, inputs, shapes) -> list[dict]:
    result = []
    for name, value, dynamic in zip(names, inputs, shapes, strict=True):
        shape = list(value.shape)
        for axis, dim in (dynamic or {}).items():
            shape[axis] = getattr(dim, "__name__", "T")
        dtype = "int64" if value.dtype == torch.int64 else "float32"
        result.append(_tensor_spec(name, shape, dtype))
    return result


def _prepare_method(module, contract, args, shapes):
    args = tuple(
        value.float() if value.is_floating_point() else value for value in args
    )
    return PreparedMethod(
        module,
        args,
        shapes,
        {
            "inputs": _input_contract(contract.input_names, args, shapes),
            "outputs": [_tensor_spec(contract.output_name, contract.output_shape)],
        },
    )


def _assets(model: Supertonic) -> tuple[Asset, ...]:
    voices = {
        name: Asset(
            f"voice-{name}.safetensors", role=f"voice-{name}", content=save(tensors)
        )
        for name, tensors in model.voices.items()
    }
    return (
        Asset("unicode_tokens.bin", role="unicode_tokens", content=model.unicode_table),
        voice_catalog_asset(
            tuple(language for language in AVAILABLE_LANGUAGES if language != "na"),
            voices,
        ),
        *voices.values(),
    )


class Adapter(AudioAdapter[Supertonic, SupertonicOptions]):
    def load(self, checkpoint: Path, options: SupertonicOptions) -> Supertonic:
        config, models = common.load_models(checkpoint)
        vocab_size = common.text_vocabulary_size(models)
        indexer = UnicodeProcessor(
            checkpoint / "onnx" / "unicode_indexer.json", vocabulary_size=vocab_size
        )
        table = encode_unicode_table(indexer.indexer, vocab_size)
        return Supertonic(config, models, load_voices(checkpoint), table).eval()

    def prepare(
        self, model: Supertonic, target: TargetProfile, options: SupertonicOptions
    ) -> AudioExportBundle:
        bounds = common.ExportBounds(options.max_text_length, options.max_latent_length)
        vocab_size = common.text_vocabulary_size(model.models)
        metadata = {
            key.removeprefix("get_"): value
            for key, value in common.runtime_metadata(
                model.cfg, bounds, text_vocabulary_size=vocab_size
            ).items()
        }
        metadata["activation_dtype"] = "float32"
        sample_inputs = common.example_inputs(model.cfg, bounds)
        shapes = common.dynamic_shapes(bounds)
        text = Dim.AUTO(min=2, max=bounds.text_max)
        for name in ("duration_predictor", "text_encoder"):
            shapes[name] = ({1: text}, None, {2: text})
        contracts = common.method_contracts(model.cfg)
        methods = {
            name: _prepare_method(
                module, contracts[name], sample_inputs[name], shapes[name]
            )
            for name, module in prepare_models(
                model.models, target, bounds.text_max
            ).items()
        }
        return AudioExportBundle(
            SPEC.name,
            target,
            methods,
            metadata,
            assets=_assets(model),
            skip_dim_order=True,
        )
