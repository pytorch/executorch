# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import json
import logging
import re
from typing import Dict, List, Sequence

from executorch.examples.qualcomm.oss_scripts.llama import LLMModelConfig
from executorch.examples.qualcomm.oss_scripts.llama.decoder_constants import (
    AUDIO_ENCODER,
    VISION_ENCODER,
)
from pytorch_tokenizers import get_tokenizer, TiktokenTokenizer
from pytorch_tokenizers.llama2c import Llama2cTokenizer as SentencePieceTokenizer
from transformers import AutoTokenizer

# Generic special tokens for multimodality, used for runtime identification.
IMG_TOKEN = "<image>"
AUDIO_TOKEN = "<audio>"

# Special tokens for Vision-Language Model
VLM_SPECIAL_TOKENS = {
    "lfm3-2b_vl": {
        IMG_TOKEN: "<|image|>",
        "fake_wrap_start": "",
        "fake_wrap_end": "",
    },
    "lfm3-2b_omni": {
        IMG_TOKEN: "<|image|>",
        "fake_wrap_start": "",
        "fake_wrap_end": "",
    },
    "smolvlm_500m_instruct": {
        IMG_TOKEN: "<image>",
        "global_img": "<global-img>",
        "fake_wrap_start": "<fake_token_around_image>",
        "fake_wrap_end": "<fake_token_around_image>",
    },
    "smolvlm_256m_instruct": {
        IMG_TOKEN: "<image>",
        "global_img": "<global-img>",
        "fake_wrap_start": "<fake_token_around_image>",
        "fake_wrap_end": "<fake_token_around_image>",
    },
    "internvl3_1b": {
        IMG_TOKEN: "<IMG_CONTEXT>",
        "fake_wrap_start": "<img>",
        "fake_wrap_end": "</img>",
    },
}
# Special tokens for Audio-Language Model
ALM_SPECIAL_TOKENS = {
    "granite_speech_3_3-2b": {
        AUDIO_TOKEN: "<|audio|>",
    },
    "lfm3-2b_omni": {
        AUDIO_TOKEN: "<|audio|>",
    },
}


class TokenizerWrapper:
    """
    A unified tokenization wrapper for multimodal models and LLM including:
    - Vision-Language Models (VLM) with image token handling
    - Audio-Language Models (ALM) with audio token handling (under development)
    - Text-only Language Models with standard tokenization

    This converting tokenizers from multiple sources into runtime tokenizers.
    The supported sources include: HuggingFace tokenizers, tokenizer_model, and tokenizer_bin,
    which are processed and transformed into runtime format based on the specific model requirements.
    """

    def __init__(self, control_args: argparse.Namespace, config: LLMModelConfig):
        self.artifact = control_args.artifact
        self.decoder_model = control_args.decoder_model
        self.verbose = control_args.verbose

        self.control_args = control_args
        self.config = config
        self.repo_id = config.repo_id
        self._instruct_model = config.instruct_model

        self.tokenizer = None
        self.chat_template = None

        params_path = (
            config.params_path if control_args.params is None else control_args.params
        )
        with open(params_path) as f:
            model_args = json.load(f)
        self.vocab_size = model_args.get("text_config", model_args)["vocab_size"]

        self.runtime_tokenizer_path = self._init_tokenizer(
            control_args.tokenizer_model, control_args.tokenizer_bin
        )

    def _init_tokenizer(self, tokenizer_model, tokenizer_bin) -> str:
        if self.decoder_model in {"stories110m", "stories260k"}:
            path, self.tokenizer = self._from_tokenizer_model_and_bin(
                tokenizer_model, tokenizer_bin
            )
        elif "llama3_2" in self.decoder_model:
            path, self.tokenizer = self._from_tokenizer_model(tokenizer_model)
        else:
            path, self.tokenizer, self.chat_template = self._from_hf()
        return path

    def _from_tokenizer_model_and_bin(self, tokenizer_model, tokenizer_bin):
        tokenizer = get_tokenizer(tokenizer_model)
        assert isinstance(
            tokenizer, SentencePieceTokenizer
        ), "Wrong tokenizer provided for stories."
        assert tokenizer_bin is not None, "Please provide tokenizer_bin for stories."
        runtime_tokenizer_path = tokenizer_bin
        return runtime_tokenizer_path, tokenizer

    def _from_tokenizer_model(self, tokenizer_model):
        tokenizer = get_tokenizer(tokenizer_model)
        assert isinstance(
            tokenizer, TiktokenTokenizer
        ), "Wrong tokenizer provided for llama3_2."
        runtime_tokenizer_path = tokenizer_model
        return runtime_tokenizer_path, tokenizer

    def _from_hf(self):
        tokenizer = AutoTokenizer.from_pretrained(self.repo_id)
        chat_template = (
            tokenizer.apply_chat_template
            if hasattr(tokenizer, "apply_chat_template") and self._instruct_model
            else None
        )
        tokenizer_artifacts = tokenizer.save_pretrained(self.artifact)
        tokenizer_config = tokenizer_artifacts[0]
        if self.decoder_model == "glm-1_5b":
            with open(tokenizer_config, "r+") as file:
                data = json.load(file)
                # Verified with HF flow and it uses <|user|> as eos condition
                data["bos_token"] = "<|user|>"
                data["eos_token"] = "<|user|>"
                file.seek(0)
                json.dump(data, file, indent=4)
                file.truncate()
        runtime_tokenizer_path = tokenizer_artifacts[-1]
        tokenizer = get_tokenizer(runtime_tokenizer_path, tokenizer_config)
        if self.decoder_model == "codegen2_1b":
            # Override the default BOS and EOS token IDs for codegen2_1b
            tokenizer.bos_id = 1
            tokenizer.eos_id = 2
        if self.decoder_model == "gemma4-e2b":
            # Override the default BOS and EOS token IDs for gemma4_e2b
            tokenizer.bos_id = 2
            tokenizer.eos_id = 1

        return runtime_tokenizer_path, tokenizer, chat_template

    @staticmethod
    def _assign_media_paths(prompts, marker, key, paths):
        count = sum(prompt.count(marker) for prompt in prompts)
        if count == 0 and paths:
            prompts[0] = marker * len(paths) + prompts[0]
        elif count != len(paths):
            raise ValueError(
                f"Number of {marker} tokens ({count}) does not match the "
                f"number of {key} paths ({len(paths)})."
            )
        idx = 0
        for prompt in prompts:
            n = prompt.count(marker)
            yield paths[idx : idx + n]
            idx += n

    def prepare_messages(self, prompts: List[str]):
        """Assign each media path to a turn using that modality's placeholders."""
        prompts = list(prompts)
        multiple_encoders = len(self.config.modality_encoders) > 1
        files_by_turn = [{} for _ in prompts]
        for modality, marker, key, paths in (
            (AUDIO_ENCODER, AUDIO_TOKEN, "audio", self.control_args.audio_path),
            (VISION_ENCODER, IMG_TOKEN, "image", self.control_args.image_path),
        ):
            if modality not in self.config.modality_encoders:
                continue
            if not paths and not multiple_encoders:
                raise ValueError(
                    f"No {key} path/URL provided. Please specify --{key}_path."
                )
            for files, turn_paths in zip(
                files_by_turn, self._assign_media_paths(prompts, marker, key, paths)
            ):
                if turn_paths:
                    files[key] = turn_paths

        messages = [
            {
                "id": i,
                "text": prompt,
                "files_path": (
                    files if multiple_encoders else next(iter(files.values()), [])
                ),
            }
            for i, (prompt, files) in enumerate(zip(prompts, files_by_turn))
        ]
        if self.control_args.verbose:
            logging.info("Simulation multi-turn: %s", messages)
        return messages

    def prepare_multimodal_prompt(
        self, prompt: str, audio_token_counts: Sequence[int] | None = None
    ) -> str:
        """Expand each native placeholder in the formatted calibration prompt."""
        audio = ALM_SPECIAL_TOKENS.get(self.decoder_model)
        vision = VLM_SPECIAL_TOKENS.get(self.decoder_model)
        if audio is None and vision is None:
            raise ValueError(
                f"No special tokens defined for model {self.decoder_model}"
            )

        if audio is not None:
            token = audio[AUDIO_TOKEN]
            if audio_token_counts is None:
                prompt = prompt.replace(
                    token, token * self.config.audio_encoder.audio_seq_len
                )
            else:
                parts = prompt.split(token)
                if len(parts) != len(audio_token_counts) + 1:
                    raise ValueError(
                        "Calibration audio placeholders must match the audio paths."
                    )
                prompt = parts[0] + "".join(
                    token * count + part
                    for count, part in zip(audio_token_counts, parts[1:])
                )
        if vision is not None:
            token = vision[IMG_TOKEN]
            image_prompt = (
                f"{vision['fake_wrap_start']}"
                f"{vision.get('global_img', '')}"
                f"{token * self.config.vision_encoder.img_seq_len}"
                f"{vision['fake_wrap_end']}"
            )
            prompt = prompt.replace(token, image_prompt)
        if self.verbose:
            logging.info("Prompt after expanding modality tokens: %s", prompt)
        return prompt

    def _split_prompt(self, prompt: str):
        """
        Split user prompt by special tokens.

        Args:
            prompt (str): Input prompt containing special tokens

        Returns:
            List[str]: List of prompt segments split by special tokens
        """
        split_tokens = set()
        if self.decoder_model in VLM_SPECIAL_TOKENS:
            split_tokens.add(IMG_TOKEN)
        if self.decoder_model in ALM_SPECIAL_TOKENS:
            split_tokens.add(AUDIO_TOKEN)

        if not split_tokens:
            return [prompt]
        pattern = f"({'|'.join(map(re.escape, split_tokens))})"
        return [part for part in re.split(pattern, prompt) if part]

    def make_chat_template(
        self,
        prompt: str,
        system_prompt: str = None,
        assistant_text: str = None,
    ) -> List[Dict]:
        """Build a HuggingFace-format message list for runtime evaluation.

        Converts a raw prompt into the structured message format expected by
        ``apply_chat_template``

        Args:
            prompt: Raw user prompt, may contain ``<image>`` or ``<audio>`` tokens.
            system_prompt: Optional system message appended to the message list.
            assistant_text: Optional assistant turn; disables generation prompt when set.

        Returns:
            HuggingFace-format message list
        """

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        message = {"role": "user", "content": prompt}
        if self.chat_template is None:
            messages.append(message)
            return messages

        if len(self.config.modality_encoders) > 1:
            # LFM3-Omni's tokenizer template accepts native markers in a string.
            message["content"] = "".join(
                (
                    f"<|vision_start|>{VLM_SPECIAL_TOKENS[self.decoder_model][IMG_TOKEN]}<|vision_end|>"
                    if part == IMG_TOKEN
                    else (
                        f"<|vision_start|>{ALM_SPECIAL_TOKENS[self.decoder_model][AUDIO_TOKEN]}<|vision_end|>"
                        if part == AUDIO_TOKEN
                        else part
                    )
                )
                for part in self._split_prompt(prompt)
            )
        elif self.decoder_model in VLM_SPECIAL_TOKENS:
            contents = self._split_prompt(prompt)
            message["content"] = []
            for content in contents:
                if content == IMG_TOKEN:
                    message["content"].append(
                        {"type": "image"},
                    )
                else:
                    message["content"].append(
                        {"type": "text", "text": content},
                    )
        elif self.decoder_model in ALM_SPECIAL_TOKENS:
            specials = ALM_SPECIAL_TOKENS[self.decoder_model]

            contents = self._split_prompt(prompt)
            message["content"] = ""
            for content in contents:
                if content == AUDIO_TOKEN:
                    message["content"] += specials[AUDIO_TOKEN]
                else:
                    message["content"] += content

        messages.append(message)
        if assistant_text is not None:
            messages.append({"role": "assistant", "content": assistant_text})

        return messages

    def apply_chat_template(
        self,
        messages: List[Dict],
    ) -> str:
        """Format a message list into a prompt string.

        Intended for calibration dataset formatting where the input is already
        a HuggingFace-format message list (e.g. loaded from --calib_samples JSON).

        If chat_template is not set (non-instruct or non-HF models), falls back
        to concatenating each message's 'content' field directly.
        """
        if self.chat_template is None:
            return "".join(m["content"] for m in messages)

        template_prompt = self.chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )

        # Gemma may produce unexpected output if the prompt contains an extra <bos> token.
        if self.decoder_model in {"gemma-2b", "gemma3-1b"}:
            template_prompt = template_prompt.replace("<bos>", "")

        return template_prompt
