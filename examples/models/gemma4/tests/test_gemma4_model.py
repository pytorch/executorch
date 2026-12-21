# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch
from executorch.examples.models.gemma4.text_decoder import Gemma4Config, Gemma4Model
from executorch.examples.models.gemma4.text_decoder.gemma4_transformer import (
    Gemma4ForCausalLM,
)
from executorch.extension.llm.export.config.llm_config import LlmConfig


class TestGemma4Model(unittest.TestCase):
    @torch.no_grad()
    def test_load_converted_checkpoint(self):
        config = Gemma4Config(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=3,
            num_attention_heads=2,
            head_dim=8,
            global_head_dim=16,
            vocab_size=32,
            vocab_size_per_layer_input=32,
            hidden_size_per_layer_input=4,
            layer_types=["sliding_attention", "full_attention", "sliding_attention"],
            num_kv_shared_layers=1,
            partial_rotary_factor=0.5,
            sliding_window=2,
            max_seq_len=8,
            use_custom_sdpa=False,
        )
        reference = Gemma4ForCausalLM(config).eval()
        llm = LlmConfig()
        llm.model.use_kv_cache = True
        llm.model.use_sdpa_with_kv_cache = False
        llm.model.enable_dynamic_shape = False
        llm.export.max_seq_length = llm.export.max_context_length = config.max_seq_len

        with tempfile.TemporaryDirectory() as directory:
            params = Path(directory) / "config.json"
            params.write_text(json.dumps(asdict(config)))
            llm.base.params = str(params)
            llm.base.checkpoint = str(Path(directory) / "weights.pt")
            torch.save(
                {name: p.detach() for name, p in reference.named_parameters()},
                llm.base.checkpoint,
            )
            decoder = Gemma4Model(llm_config=llm).get_eager_model()

        self.assertFalse(any(p.is_meta for p in decoder.parameters()))
        self.assertFalse(any(b.is_meta for b in decoder.buffers()))
        torch.testing.assert_close(
            dict(decoder.model.named_buffers()), dict(reference.named_buffers())
        )
        tokens = torch.tensor([[1, 2, 3]])
        torch.testing.assert_close(
            decoder(tokens, torch.tensor([0])),
            reference(tokens, input_pos=torch.arange(3)),
        )
