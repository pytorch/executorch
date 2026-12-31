# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import math
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save
from torch import nn
from torch.export import Dim

from ..adapter import AudioAdapter, AudioExportBundle, PreparedMethod, TargetProfile
from ..spec import Asset, voice_catalog_asset
from .codec import load_codec_decoder
from .codec_model import CodecDecoder
from .config import parse_custom_voice_config
from .rewrites import prepare_codec_module, prepare_talker
from .spec import Qwen3TTSOptions, SPEC
from .talker import load_talker, Talker

_GROUPS = 16
_CODEC_VOCAB = 2048
_TALKER_VOCAB = 3072
_MAX_CODEC_FRAMES = 300 + 25
_PROMPT_TOKENS = (
    "tts_pad_token_id",
    "tts_bos_token_id",
    "tts_eos_token_id",
    "codec_pad_id",
    "codec_bos_id",
    "codec_eos_token_id",
    "codec_think_id",
    "codec_nothink_id",
    "codec_think_bos_id",
    "codec_think_eos_id",
)


class CustomVoice(nn.Module):
    def __init__(
        self,
        talker: Talker,
        codec: nn.Module,
        tokenizer: bytes,
        config: dict,
        voices: dict[str, int],
    ):
        super().__init__()
        self.talker = talker
        self.codec = codec
        self.tokenizer = tokenizer
        self.config = config
        self.voices = voices


def _read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def load_tokenizer_json(checkpoint: Path) -> bytes:
    from transformers import Qwen2TokenizerFast

    if _read_json(checkpoint / "tokenizer_config.json").get("add_bos_token", False):
        raise ValueError(
            "CustomVoice requires manually framed text without automatic BOS"
        )
    tokenizer = Qwen2TokenizerFast.from_pretrained(checkpoint)
    with tempfile.TemporaryDirectory() as temp:
        tokenizer.save_pretrained(temp)
        return (Path(temp) / "tokenizer.json").read_bytes()


def _generation_config(checkpoint: dict) -> dict:
    result = {}
    for prefix in ("", "subtalker_"):
        temperature = checkpoint.get(prefix + "temperature")
        top_k = checkpoint.get(prefix + "top_k")
        top_p = checkpoint.get(prefix + "top_p")
        if not (
            type(temperature) in (int, float)
            and math.isfinite(temperature)
            and temperature > 0
            and type(top_k) is int
            and 0 <= top_k <= _CODEC_VOCAB
            and type(top_p) in (int, float)
            and 0 < top_p <= 1
        ):
            raise ValueError(f"Invalid Qwen3-TTS {prefix}sampling settings")
        result.update(
            {
                prefix + "temperature": temperature,
                prefix + "top_k": top_k,
                prefix + "top_p": top_p,
            }
        )
    penalty = checkpoint.get("repetition_penalty")
    if type(penalty) not in (int, float) or not math.isfinite(penalty) or penalty <= 0:
        raise ValueError("Invalid Qwen3-TTS repetition penalty")
    result["repetition_penalty"] = penalty
    return result


def _config_file(config: dict, generation: dict) -> tuple[dict, dict[str, int]]:
    presets = parse_custom_voice_config(config)
    talker = config["talker_config"]
    predictor = talker["code_predictor_config"]
    if (
        talker["num_code_groups"] != _GROUPS
        or predictor["num_code_groups"] != _GROUPS
        or talker["vocab_size"] != _TALKER_VOCAB
        or predictor["vocab_size"] != _CODEC_VOCAB
        or config.get("tts_model_size") not in ("0b6", "1b7")
    ):
        raise ValueError("Expected the Qwen3-TTS 0.6B or 1.7B CustomVoice checkpoint")
    tokens = {
        name: (config if name.startswith("tts_") else talker)[name]
        for name in _PROMPT_TOKENS
    }
    for name, token in tokens.items():
        lower, upper = (
            (0, talker["text_vocab_size"])
            if name.startswith("tts_")
            else (_CODEC_VOCAB, _TALKER_VOCAB)
        )
        if type(token) is not int or not lower <= token < upper:
            raise ValueError(f"Invalid Qwen3-TTS token {name}: {token!r}")
    return (
        {
            "languages": {"und": None, **presets.language_ids},
            "dialects": {
                voice: presets.dialect_ids[dialect]
                for voice, dialect in presets.voice_dialects.items()
            },
            "tokens": tokens,
            "generation": _generation_config(generation),
        },
        dict(presets.voice_ids),
    )


def _tensor(name, shape, dtype="float32") -> dict:
    return {"name": name, "shape": shape, "dtype": dtype}


def _method(module, inputs, dynamic, ins, outs, *, follow_up=()) -> PreparedMethod:
    return PreparedMethod(
        module,
        inputs,
        dynamic,
        {"inputs": ins, "outputs": outs},
        follow_up_calls=follow_up,
    )


def prepare_codec_decode(
    decoder: CodecDecoder,
    target: TargetProfile,
    *,
    max_frames: int = _MAX_CODEC_FRAMES,
) -> PreparedMethod:
    cfg = decoder.config
    if not 1 <= max_frames <= cfg.max_position_embeddings:
        raise ValueError(
            f"Codec max_frames must be in [1, {cfg.max_position_embeddings}]"
        )
    frames = min(3, max_frames)
    shape = ({2: Dim("T", min=1, max=max_frames)},) if max_frames > 1 else None
    input_frames = "T" if shape is not None else frames
    output_samples = (
        f"T*{cfg.samples_per_frame}" if shape is not None else cfg.samples_per_frame
    )
    return PreparedMethod(
        prepare_codec_module(decoder, target, max_frames),
        (torch.zeros(1, cfg.num_quantizers, frames, dtype=torch.int64),),
        shape,
        {
            "inputs": [
                {
                    "name": "codes",
                    "shape": [1, cfg.num_quantizers, input_frames],
                    "dtype": "int64",
                }
            ],
            "outputs": [
                {
                    "name": "pcm",
                    "shape": [1, 1, output_samples],
                    "dtype": "float32",
                }
            ],
        },
    )


def _prepare_methods(
    model: CustomVoice, target: TargetProfile, options: Qwen3TTSOptions
):
    methods = prepare_talker(model.talker, target, options.max_context)
    width = model.talker.model.config.hidden_size
    s = Dim("S", min=1, max=options.max_text_length)
    p = Dim("P", min=1, max=2)
    positions = torch.arange(2)
    generator = torch.Generator().manual_seed(0)
    embeds = torch.randn(1, 2, width, generator=generator)
    next_embed = torch.randn(1, 1, width, generator=generator)
    next_position = torch.tensor([2])
    return {
        "text_embed": _method(
            methods["text_embed"],
            (torch.zeros(1, 2, dtype=torch.long),),
            ({1: s},),
            [_tensor("ids", [1, "S"], "int64")],
            [_tensor("embeddings", [1, "S", width])],
        ),
        "talker": _method(
            methods["talker"],
            (embeds, positions),
            ({1: s}, {0: s}),
            [_tensor("embeds", [1, "S", width]), _tensor("positions", ["S"], "int64")],
            [
                _tensor("hidden", [1, 1, width]),
                _tensor("logits", [1, 1, _TALKER_VOCAB]),
            ],
            follow_up=((next_embed, next_position),),
        ),
        "predictor": _method(
            methods["predictor"],
            (embeds, positions, torch.zeros(1, dtype=torch.long)),
            ({1: p}, {0: p}, None),
            [
                _tensor("embeds", [1, "P", width]),
                _tensor("positions", ["P"], "int64"),
                _tensor("head", [1], "int64"),
            ],
            [_tensor("logits", [1, 1, _CODEC_VOCAB])],
            follow_up=((next_embed, next_position, torch.tensor([1])),),
        ),
        "decode": prepare_codec_decode(model.codec, target),
    }


def _package_assets(model: CustomVoice) -> tuple[Asset, ...]:
    primary = model.talker.model.codec_embedding.weight.detach()
    additional = torch.stack(
        [
            item.weight.detach()
            for item in model.talker.code_predictor.model.codec_embedding
        ]
    )
    voices = {
        name: Asset(
            f"voice-{name}.safetensors",
            role=f"voice-{name}",
            content=save({"speaker_embedding": primary[token].clone()}),
        )
        for name, token in model.voices.items()
    }
    return (
        Asset("tokenizer.json", role="tokenizer", content=model.tokenizer),
        Asset(
            "custom_voice.json",
            role="custom_voice",
            content=json.dumps(model.config).encode("utf-8"),
        ),
        voice_catalog_asset(tuple(model.config["languages"]), voices),
        Asset(
            "codec_embeddings.safetensors",
            role="codec_embeddings",
            content=save({"primary": primary, "additional": additional}),
        ),
        *voices.values(),
    )


class Adapter(AudioAdapter[CustomVoice, Qwen3TTSOptions]):
    def load(self, checkpoint: Path, options: Qwen3TTSOptions) -> CustomVoice:
        config = _read_json(checkpoint / "config.json")
        voice_config, voices = _config_file(
            config, _read_json(checkpoint / "generation_config.json")
        )
        tokenizer = load_tokenizer_json(checkpoint)
        talker = load_talker(checkpoint / "model.safetensors", config["talker_config"])
        return CustomVoice(
            talker, load_codec_decoder(checkpoint), tokenizer, voice_config, voices
        ).eval()

    def prepare(
        self, model: CustomVoice, target: TargetProfile, options: Qwen3TTSOptions
    ) -> AudioExportBundle:
        metadata = {
            "sample_rate": 24000,
            "frame_samples": 1920,
            "talker_width": model.talker.model.config.hidden_size,
            "text_vocab_size": model.talker.model.text_embedding.num_embeddings,
            "max_context": options.max_context,
            "max_text_length": options.max_text_length,
            "max_codec_frames": _MAX_CODEC_FRAMES,
            "max_new_tokens": options.max_new_tokens,
            "codec_group_count": _GROUPS,
            "codec_vocab_size": _CODEC_VOCAB,
            "talker_vocab_size": _TALKER_VOCAB,
        }
        return AudioExportBundle(
            SPEC.name,
            target,
            _prepare_methods(model, target, options),
            metadata,
            strict=True,
            assets=_package_assets(model),
            skip_dim_order=True,
        )
