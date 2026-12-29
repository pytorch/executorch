# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# decode qdq file name
DECODE_QDQ_FILENAME = "decode_qdq.pt2"


def validate_lfm3_mode(decoder_model, model_mode, use_attention_sink):
    if decoder_model in LFM3_DECODER_MODELS:
        if model_mode == "lookahead":
            raise ValueError("LFM3 decoder models do not support lookahead mode")
        if use_attention_sink is not None:
            raise ValueError("LFM3 decoder models do not support attention sink")


# eval methods
PROMPT_EVAL = "prompt_eval"
TASKS_EVAL = "tasks_eval"
SQNR_EVAL = "sqnr_eval"

# Component identifiers
AUDIO_ENCODER = "audio_encoder"
VISION_ENCODER = "vision_encoder"
TEXT_ENCODER = "text_encoder"
TOK_EMBEDDING = "tok_embedding"
TEXT_DECODER = "text_decoder"
ATTENTION_SINK_EVICTOR = "attention_sink_evictor"

# Mapping of input flags for the runner
MODALITY_INPUT_FLAG_MAP = {
    AUDIO_ENCODER: "audio_path",
    VISION_ENCODER: "image_path",
}

# Text embedding graph names
TOK_EMBEDDING_GRAPH_NAMES = [
    "tok_embedding_kv_forward",
    "tok_embedding_prefill_forward",
]
# Decoder graph names
DECODER_GRAPH_NAMES = ["kv_forward", "prefill_forward"]


# evaluation mode
EVAL_MODE = {
    "kv": 0,
    "hybrid": 1,
    "lookahead": 2,
}
# The dict's value is mainly for runner to decide what special tokens are required to wrap the prompt.
DECODER_MODEL_VERSION = {
    "stories260k": "llama2",
    "stories110m": "llama2",
    "llama3_2-1b_instruct": "llama3",
    "llama3_2-3b_instruct": "llama3",
    "codegen2_1b": "codegen",
    "gemma-2b": "gemma",
    "gemma2-2b": "gemma2",
    "gemma3-1b": "gemma3",
    "granite_3_3-2b_instruct": "granite",
    "granite_speech_3_3-2b": "granite_speech",
    "phi_4_mini": "phi_4_mini",
    "qwen2_5-0_5b": "qwen2_5",
    "qwen2_5-1_5b": "qwen2_5",
    "qwen3-0_6b": "qwen3",
    "qwen3-1_7b": "qwen3",
    "smollm2_135m": "smollm2_135m",
    "smollm3-3b": "smollm3",
    "glm-1_5b": "glm",
    "smolvlm_500m_instruct": "smolvlm",
    "smolvlm_256m_instruct": "smolvlm",
    "internvl3_1b": "internvl3",
    "gemma4-e2b": "gemma4",
    "lfm3-1_7b": "lfm3",
    "lfm3-1_7b_base": "lfm3_base",
    "lfm3-2b_vl": "lfm3",
    "lfm3-2b_omni": "lfm3_omni",
}

# Text decoders sharing the LFM3-1.7B backbone (multimodal variants: decoder only).
LFM3_DECODER_MODELS = {
    name
    for name, version in DECODER_MODEL_VERSION.items()
    if version.startswith("lfm3")
}
