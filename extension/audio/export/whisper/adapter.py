# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Prepare Whisper encoder, cross-attention K/V, and cached decoder methods."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch.export import Dim

from ..adapter import Asset, AudioAdapter, AudioExportBundle, PreparedMethod
from ..spec import tensor_spec
from .spec import WhisperOptions, assets

if TYPE_CHECKING:
    from transformers import WhisperConfig, WhisperForConditionalGeneration


def prompt_ids(
    model: WhisperForConditionalGeneration,
    input_features: torch.Tensor | None = None,
) -> list[int]:
    """Forced decoder prefix, detecting an unspecified language from the input."""
    ids = [model.config.decoder_start_token_id]
    forced = getattr(model.generation_config, "forced_decoder_ids", None) or []
    for position, token in sorted(forced):
        if position != len(ids):
            raise ValueError("forced_decoder_ids must form a contiguous prefix")
        if token is None:
            if position != 1:
                raise ValueError("only the language token at position 1 may be None")
            if input_features is None:
                raise ValueError("input_features required for language detection")
            token = int(
                model.detect_language(
                    input_features=input_features,
                    num_segment_frames=2 * model.config.max_source_positions,
                ).item()
            )
        ids.append(token)
    return ids


def example_input_features(config: WhisperConfig) -> torch.Tensor:
    """Seeded stand-in mel input; the feature extractor pads audio to this shape."""
    generator = torch.Generator().manual_seed(0)
    return torch.randn(
        (1, config.num_mel_bins, 2 * config.max_source_positions),
        generator=generator,
    )


def prepare_methods(model, example_features):
    from .transforms import (
        WhisperEncoder,
        WhisperCrossKV,
        WhisperDecoder,
        WhisperPositionEmbedding,
    )

    model = deepcopy(model, {id(p): p for p in model.parameters()}).eval()
    decoder_model = model.get_decoder()
    decoder_model.embed_positions = WhisperPositionEmbedding.from_pretrained(
        decoder_model.embed_positions.weight
    )
    config = model.config
    encoder = WhisperEncoder(model.get_encoder()).eval()
    cross_kv = WhisperCrossKV(model).eval()
    decoder = WhisperDecoder(model).eval()
    batch = example_features.shape[0]

    with torch.no_grad():
        hidden = encoder(example_features)
        cross = cross_kv(hidden)
        # Trace with a handful of tokens: a 1-token example would specialize
        # the dynamic token axis to a constant.
        example_ids = prompt_ids(model, example_features)
        example_ids += [example_ids[-1]] * max(0, 4 - len(example_ids))
        prefix = torch.tensor([example_ids], dtype=torch.long)
        prefix = prefix.expand(batch, -1).contiguous()
        cache_position = torch.arange(len(example_ids), dtype=torch.long)
        tokens = Dim("tokens", min=1, max=config.max_target_positions)
    frames = config.max_source_positions
    dim = config.d_model
    heads = config.decoder_attention_heads
    cross_spec = [
        tensor_spec(f"{kind}_{i}", [1, heads, frames, dim // heads])
        for kind in ("key", "value")
        for i in range(config.decoder_layers)
    ]
    hidden_spec = tensor_spec("encoder_hidden_states", [1, frames, dim])
    return {
        "encoder": PreparedMethod(
            encoder,
            (example_features,),
            None,
            {
                "inputs": [
                    tensor_spec("input_features", [1, config.num_mel_bins, 2 * frames])
                ],
                "outputs": [hidden_spec],
            },
        ),
        "cross_kv": PreparedMethod(
            cross_kv, (hidden,), None, {"inputs": [hidden_spec], "outputs": cross_spec}
        ),
        "decoder": PreparedMethod(
            decoder,
            (prefix, cache_position, *cross),
            ({1: tokens}, {0: tokens}, (None,) * len(cross)),
            {
                "inputs": [
                    tensor_spec("decoder_input_ids", [1, "S"], "int64"),
                    tensor_spec("cache_position", ["S"], "int64"),
                    *cross_spec,
                ],
                "outputs": [tensor_spec("logits", [1, "S", config.vocab_size])],
            },
            follow_up_calls=(
                ((prefix[:, -1:], cache_position[-1:] + 1, *cross),)
                if prefix.shape[1] < config.max_target_positions
                else ()
            ),
        ),
    }


class Adapter(AudioAdapter["WhisperForConditionalGeneration", WhisperOptions]):
    def load(self, checkpoint: Path, options: WhisperOptions):
        from transformers import (
            AutoConfig,
            GenerationConfig,
            WhisperConfig,
            WhisperForConditionalGeneration,
        )

        torch.manual_seed(0)
        config = AutoConfig.from_pretrained(checkpoint)
        if not isinstance(config, WhisperConfig):
            raise ValueError(
                f"{checkpoint} has a {type(config).__name__} configuration; expected Whisper"
            )
        if options.encoder_layers:
            config.encoder_layers = options.encoder_layers
        if options.decoder_layers:
            config.decoder_layers = options.decoder_layers
        if not options.random_weights:
            return WhisperForConditionalGeneration.from_pretrained(
                checkpoint,
                config=config,
                dtype=torch.float32,
                attn_implementation="sdpa",
            ).eval()
        model = WhisperForConditionalGeneration(config)
        if hasattr(model, "set_attn_implementation"):
            model.set_attn_implementation("sdpa")
        if (checkpoint / "generation_config.json").is_file():
            model.generation_config = GenerationConfig.from_pretrained(checkpoint)
        return model.eval()

    def prepare(self, model, target, options: WhisperOptions = WhisperOptions()):
        return AudioExportBundle(
            "whisper",
            target,
            prepare_methods(model, example_input_features(model.config)),
            {"model": "whisper", "sample_rate": 16000, "format_version": 1},
            strict=True,
            manifest_extra={"dtype": "fp32"},
            assets=(
                *assets(target.runtime),
                Asset(
                    "generation_config.json",
                    role="generation_config",
                    content=model.generation_config.to_json_string().encode(),
                ),
            ),
        )
