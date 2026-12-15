# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Text-only causal LMs for models Transformers builds only with their vision
tower.

Transformers ships some multimodal models with a text model that has no LM
head and a ForConditionalGeneration that also builds the vision tower and scans
input_ids for image tokens, but no ForCausalLM (in Transformers 5.20: Muse
Glimmer, Qwen2-VL and Qwen3-VL). A module here wraps Transformers' own text
model and LM head under their Hugging Face parameter names and repeats only the
head's math, so an exporter can build the text decoder alone. Each is tested to
match the multimodal model exactly on text.
"""

from executorch.extension.llm.export.text_lm.muse_glimmer import MuseGlimmerTextLM
from transformers import AutoModelForImageTextToText

# By model type: the class that builds the model, and the text-only module to
# export instead.
TEXT_ONLY = {"muse_glimmer": (AutoModelForImageTextToText, MuseGlimmerTextLM)}

__all__ = ["MuseGlimmerTextLM", "TEXT_ONLY"]
