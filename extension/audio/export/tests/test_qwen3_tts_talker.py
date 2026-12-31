# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import tempfile
import unittest
from pathlib import Path

import torch
from executorch.exir.native import to_native
from executorch.extension.audio.export.adapter import TargetProfile
from executorch.extension.audio.export.qwen3_tts.rewrites import prepare_talker
from executorch.extension.audio.export.qwen3_tts.talker import load_talker, Talker
from safetensors.torch import save_file
from torch.export import Dim


def _config(width):
    transformer = {
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1e6,
        "attention_bias": False,
        "hidden_act": "silu",
        "num_code_groups": 4,
        "vocab_size": 16,
    }
    return {
        **transformer,
        "hidden_size": width,
        "text_hidden_size": 8,
        "text_vocab_size": 32,
        "code_predictor_config": transformer,
    }


class Qwen3TTSTalkerTest(unittest.TestCase):
    def test_loads_both_projection_layouts(self):
        for width in (8, 12):
            with self.subTest(width=width), tempfile.TemporaryDirectory() as folder:
                config = _config(width)
                eager = Talker(config)
                path = Path(folder) / "weights.safetensors"
                save_file(
                    {
                        f"talker.{name}": value
                        for name, value in eager.state_dict().items()
                    },
                    path,
                )
                loaded = load_talker(path, config)
                for name, value in eager.state_dict().items():
                    torch.testing.assert_close(loaded.state_dict()[name], value)
                self.assertFalse(loaded.training)
                self.assertTrue(all(not p.requires_grad for p in loaded.parameters()))

    def test_talker_cache_prefill_decode_and_restart(self):
        rng = torch.Generator().manual_seed(42)
        prompt = torch.randn(1, 3, 8, generator=rng)
        next_embed = torch.randn(1, 1, 8, generator=rng)
        model = Talker(_config(8)).eval()
        for backend in ("native", "xnnpack"):
            with self.subTest(backend=backend), torch.no_grad():
                modules = prepare_talker(model, TargetProfile.for_backend(backend), 8)
                talker = modules["talker"]
                tokens = Dim("tokens", min=1, max=4)
                program = torch.export.export(
                    talker,
                    (prompt, torch.arange(3)),
                    dynamic_shapes=({1: tokens}, {0: tokens}),
                    strict=True,
                ).module()
                _, prefill = program(prompt, torch.arange(3))
                prefill = prefill.clone()
                sequential = program(next_embed, torch.tensor([3]))
                joint = talker(torch.cat((prompt, next_embed), dim=1), torch.arange(4))
                torch.testing.assert_close(sequential, joint)
                _, restarted = program(prompt, torch.arange(3))
                torch.testing.assert_close(restarted, prefill)

    def test_talker_and_predictor_use_distinct_native_buffers(self):
        model = Talker(_config(12)).eval()
        methods = prepare_talker(model, TargetProfile.for_backend("native"), 8)
        embeds, positions = torch.zeros(1, 2, 12), torch.arange(2)
        with torch.no_grad():
            talker = torch.export.export(
                methods["talker"], (embeds, positions), strict=True
            )
            predictor = torch.export.export(
                methods["predictor"],
                (embeds, positions, torch.zeros(1, dtype=torch.long)),
                strict=True,
            )
        exported = to_native({"talker": talker, "predictor": predictor})
        self.assertIsNotNone(exported.lowered_program("talker"))
        self.assertIsNotNone(exported.lowered_program("predictor"))

    def test_predictor_uses_selected_head_after_projection(self):
        model = Talker(_config(12)).eval()
        predictor = model.code_predictor
        input_ = torch.randn(1, 2, 12, generator=torch.Generator().manual_seed(7))
        positions = torch.arange(2)
        with torch.no_grad():
            method = prepare_talker(model, TargetProfile.for_backend("native"), 8)[
                "predictor"
            ]
            actual = method(input_, positions, torch.tensor([1]))
            expected = predictor.lm_head[1](
                method.predictor_step(
                    predictor.small_to_mtp_projection(input_), positions
                )
            )
            torch.testing.assert_close(actual, expected)
