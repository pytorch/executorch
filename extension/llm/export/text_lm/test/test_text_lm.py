# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.extension.llm.export.text_lm import MuseGlimmerTextLM


class TextLmTest(unittest.TestCase):
    def test_muse_glimmer_matches_the_multimodal_model(self) -> None:
        try:
            from transformers import (
                MuseGlimmerConfig,
                MuseGlimmerForConditionalGeneration,
            )
        except ImportError:
            self.skipTest("transformers has no Muse Glimmer")
        config = MuseGlimmerConfig(
            text_config={
                "vocab_size": 128,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "sliding_window": 3,
                "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
                "layer_rope_theta": [10000.0] * 3 + [0],
                "output_multiplier": 3.0,
                # Below many of the logits, so the softcap is far from linear.
                "final_logit_softcapping": 0.5,
            },
            vision_config={
                "hidden_size": 32,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
            },
            projector_hidden_size=32,
            out_hidden_size=32,
        )
        torch.manual_seed(0)
        model = MuseGlimmerForConditionalGeneration(config).eval()
        text_lm = MuseGlimmerTextLM(model)
        ids = torch.tensor([[3, 4, 5, 6, 7]])

        for rows in (0, 2, torch.tensor([0, 3])):
            with self.subTest(logits_to_keep=rows), torch.no_grad():
                torch.testing.assert_close(
                    text_lm(ids, logits_to_keep=rows).logits,
                    model(ids, use_cache=False, logits_to_keep=rows).logits,
                    rtol=0,
                    atol=0,
                )
