# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import json
import logging
from copy import deepcopy
import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch.export import Dim

from ..adapter import Asset, AudioAdapter, AudioExportBundle, PreparedMethod
from ..mel_config import MelConfig
from ..spec import tensor_spec
from .spec import assets, WhisperOptions

if TYPE_CHECKING:
    from transformers import WhisperConfig, WhisperForConditionalGeneration

logger: logging.Logger = logging.getLogger(__name__)


def decoder_prefix(model: WhisperForConditionalGeneration) -> list[int | None]:
    """Unlike `generate()`, names the transcribe task if the checkpoint sets none."""
    from transformers.models.whisper.tokenization_whisper import TO_LANGUAGE_CODE

    config = model.generation_config
    if getattr(config, "return_timestamps", False):
        raise ValueError(
            "Whisper export doesn't support return_timestamps in generation_config.json"
        )
    start = config.decoder_start_token_id
    prefix = [model.config.decoder_start_token_id if start is None else start]
    language = getattr(config, "language", None)
    task = getattr(config, "task", None)
    languages = getattr(config, "lang_to_id", None) or {}
    tasks = getattr(config, "task_to_id", None) or {}
    if language is None and task is None:
        forced = getattr(config, "forced_decoder_ids", None) or getattr(
            model.config, "forced_decoder_ids", None
        )
        for position, token in sorted(forced or [], key=lambda entry: entry[0]):
            if position != len(prefix):
                raise ValueError("forced_decoder_ids must form a contiguous prefix")
            if token is None and position != 1:
                raise ValueError("only the language token at position 1 may be None")
            prefix.append(token)
    if len(prefix) == 1:
        if language is not None:
            key = language.lower()
            if key not in languages:
                key = f"<|{TO_LANGUAGE_CODE.get(key, key)}|>"
            if key not in languages:
                raise ValueError(f"lang_to_id has no language {language!r}")
            prefix.append(languages[key])
        elif languages:
            prefix.append(None)
    has_language = len(prefix) > 1 and prefix[1] in (None, *languages.values())
    has_task = any(token in prefix for token in tasks.values())
    if task is None and tasks and has_language and not has_task:
        task = "transcribe"
    if task is not None:
        if task not in tasks:
            raise ValueError(f"task_to_id has no task {task!r}")
        prefix.insert(2, tasks[task])
    no_timestamps = getattr(config, "no_timestamps_token_id", None)
    if no_timestamps is not None and prefix[-1] != no_timestamps:
        prefix.append(no_timestamps)
    return prefix


def prompt_ids(
    model: WhisperForConditionalGeneration,
    input_features: torch.Tensor | None = None,
) -> list[int]:
    prefix = decoder_prefix(model)
    if None in prefix:
        if input_features is None:
            raise ValueError("input_features required for language detection")
        prefix[1] = int(
            model.detect_language(
                input_features=input_features,
                num_segment_frames=2 * model.config.max_source_positions,
            ).item()
        )
    return prefix


def example_input_features(config: WhisperConfig) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.randn(
        (1, config.num_mel_bins, 2 * config.max_source_positions),
        generator=generator,
    )


def prepare_methods(model, example_features):
    from .model import (
        WhisperCrossKV,
        WhisperDecoder,
        WhisperEncoder,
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
    decoder = WhisperDecoder(model, cross_kv.cross).eval()
    batch = example_features.shape[0]

    with torch.no_grad():
        hidden = encoder(example_features)
        # torch.export specializes length-one dimensions.
        example_ids = prompt_ids(model, example_features)
        example_ids += [example_ids[-1]] * max(0, 4 - len(example_ids))
        prefix = torch.tensor([example_ids], dtype=torch.long)
        prefix = prefix.expand(batch, -1).contiguous()
        cache_position = torch.arange(len(example_ids), dtype=torch.long)
        tokens = Dim("tokens", min=1, max=config.max_target_positions)
    frames = config.max_source_positions
    dim = config.d_model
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
            cross_kv, (hidden,), None, {"inputs": [hidden_spec], "outputs": []}
        ),
        "decoder": PreparedMethod(
            decoder,
            (prefix, cache_position),
            ({1: tokens}, {0: tokens}),
            {
                "inputs": [
                    tensor_spec("decoder_input_ids", [1, "S"], "int64"),
                    tensor_spec("cache_position", ["S"], "int64"),
                ],
                "outputs": [tensor_spec("logits", [1, "S", config.vocab_size])],
            },
            follow_up_calls=(
                ((prefix[:, -1:], cache_position[-1:] + 1),)
                if prefix.shape[1] < config.max_target_positions
                else ()
            ),
        ),
    }


def _whisper_mel_config(directory: Path | None, num_mel_bins: int) -> MelConfig:
    n_fft, hop_length = 400, 160
    has_config = False
    if directory is not None:
        has_config = (directory / "preprocessor_config.json").is_file()
        if not has_config and (directory / "processor_config.json").is_file():
            proc = json.loads((directory / "processor_config.json").read_text())
            has_config = isinstance(proc, dict) and (
                "feature_extractor" in proc or "audio_processor" in proc
            )
    if has_config:
        from transformers import WhisperFeatureExtractor

        fe = WhisperFeatureExtractor.from_pretrained(directory, local_files_only=True)
        if (
            fe.sampling_rate != 16000
            or fe.feature_size != num_mel_bins
            or fe.dither != 0.0
            or fe.padding_value != 0.0
            or fe.padding_side != "right"
        ):
            raise ValueError(
                f"Unsupported Whisper feature extractor settings in {directory}: "
                f"sampling_rate={fe.sampling_rate}, feature_size={fe.feature_size} "
                f"(expected {num_mel_bins}), dither={fe.dither}, "
                f"padding_value={fe.padding_value}, padding_side={fe.padding_side!r}"
            )
        n_fft, hop_length = fe.n_fft, fe.hop_length
    elif directory is not None:
        logger.warning(
            "No preprocessor config in %s; using default Whisper mel recipe", directory
        )
    return MelConfig(
        sample_rate=16000,
        n_mels=num_mel_bins,
        n_fft=n_fft,
        win_length=n_fft,
        hop_length=hop_length,
        preemphasis=0.0,
        periodic_window=True,
        pad_mode="reflect",
        log_base="log10",
        log_floor_mode="clamp",
        log_floor=1e-10,
        normalization="dynamic_range_affine",
        dynamic_range=8.0,
        affine_offset=4.0,
        affine_scale=0.25,
    )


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
        if options.encoder_layers > config.encoder_layers:
            raise ValueError(
                f"--encoder-layers ({options.encoder_layers}) exceeds {config.encoder_layers}"
            )
        if options.decoder_layers > config.decoder_layers:
            raise ValueError(
                f"--decoder-layers ({options.decoder_layers}) exceeds {config.decoder_layers}"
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

    def prepare(self, model, target, options: WhisperOptions | None = None):
        def in_vocabulary(tokens):
            return [t for t in tokens or [] if t < model.config.vocab_size]

        config = model.generation_config
        prefix = decoder_prefix(model)
        raw_languages = getattr(config, "lang_to_id", None) or {}
        languages = {}
        if len(prefix) > 1 and prefix[1] in (None, *raw_languages.values()):
            for name, token in raw_languages.items():
                if not (
                    len(name) > 4 and name.startswith("<|") and name.endswith("|>")
                ):
                    raise ValueError(
                        f"lang_to_id expected a name like <|en|>, got {name}"
                    )
                if token < model.config.vocab_size:
                    languages[name[2:-2]] = token
        if None in prefix and not languages:
            raise ValueError(
                "lang_to_id must map languages to token IDs to detect the language"
            )
        eos = config.eos_token_id
        if eos is None:
            eos = model.config.eos_token_id
        if eos is None:
            raise ValueError("Whisper requires eos_token_id")
        generation = {
            "prefix": prefix,
            "languages": languages,
            "eos_token_id": eos,
            "suppress_tokens": in_vocabulary(config.suppress_tokens),
            "begin_suppress_tokens": in_vocabulary(config.begin_suppress_tokens),
            "no_timestamps_token_id": getattr(config, "no_timestamps_token_id", None),
        }
        num_mel_bins = model.config.num_mel_bins
        return AudioExportBundle(
            "whisper",
            target,
            prepare_methods(model, example_input_features(model.config)),
            {"sample_rate": 16000},
            strict=True,
            manifest_extra={"dtype": "fp32"},
            assets=(
                *assets(target.runtime),
                Asset(
                    "generation_config.json",
                    role="generation_config",
                    content=json.dumps(generation, indent=2).encode(),
                ),
                Asset(
                    "mel_config.json",
                    role="mel_config",
                    content=lambda d: _whisper_mel_config(d, num_mel_bins)
                    .to_json()
                    .encode(),
                ),
            ),
        )
