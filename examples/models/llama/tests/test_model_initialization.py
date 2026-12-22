# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from executorch.examples.models.llama.llama_transformer import construct_transformer
from executorch.examples.models.llama.model import Llama2Model
from executorch.examples.models.llama.model_args import ModelArgs
from executorch.examples.models.llama.rope import precompute_freqs_cis
from executorch.extension.llm.export.config.llm_config import LlmConfig


class TestModelInitialization(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.temp_dir = Path(temp_dir.name)
        self.params = {
            "dim": 16,
            "hidden_dim": 32,
            "n_layers": 1,
            "n_heads": 2,
            "n_kv_heads": 2,
            "vocab_size": 32,
        }
        params_path = self.temp_dir / "params.json"
        params_path.write_text(json.dumps(self.params))
        self.config = LlmConfig()
        self.config.base.params = str(params_path)
        self.config.export.max_seq_length = 3
        self.config.export.max_context_length = 8
        self.config.model.enable_dynamic_shape = False
        self.tokens = torch.tensor([[1, 2, 3]])

    def test_checkpoint_free_model_has_finite_outputs(self):
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        fill_uninitialized = torch.utils.deterministic.fill_uninitialized_memory
        try:
            # Make reads of uninitialized floating-point memory fail reliably.
            torch.use_deterministic_algorithms(True)
            torch.utils.deterministic.fill_uninitialized_memory = True
            model = Llama2Model(self.config).get_eager_model().eval()
            for name, tensor in list(model.named_parameters()) + list(
                model.named_buffers()
            ):
                with self.subTest(tensor=name):
                    self.assertTrue(torch.isfinite(tensor).all().item())
            with torch.no_grad():
                output = model(self.tokens)
            self.assertTrue(torch.isfinite(output).all().item())
        finally:
            torch.utils.deterministic.fill_uninitialized_memory = fill_uninitialized
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)

    def test_checkpoint_free_model_with_cuda_params_stays_on_cpu(self):
        self.params["device"] = "cuda"
        Path(self.config.base.params).write_text(json.dumps(self.params))

        def precompute_on_cpu(*args, **kwargs):
            self.assertEqual(kwargs["device"], "cpu")
            return precompute_freqs_cis(*args, **kwargs)

        with patch(
            "executorch.examples.models.llama.rope.precompute_freqs_cis",
            side_effect=precompute_on_cpu,
        ):
            model = Llama2Model(self.config).get_eager_model().eval()

        for tensor in list(model.parameters()) + list(model.buffers()):
            self.assertEqual(tensor.device.type, "cpu")
        with torch.no_grad():
            self.assertTrue(torch.isfinite(model(self.tokens)).all().item())

    def test_checkpoint_preserves_weights_and_outputs(self):
        reference = construct_transformer(
            ModelArgs(
                **self.params,
                max_seq_len=3,
                max_context_len=8,
                enable_dynamic_shape=False,
            )
        ).eval()
        checkpoint_path = self.temp_dir / "checkpoint.pth"
        torch.save(reference.state_dict(), checkpoint_path)
        self.config.base.checkpoint = str(checkpoint_path)

        model = Llama2Model(self.config).get_eager_model().eval()
        for name, expected in reference.state_dict().items():
            with self.subTest(parameter=name):
                torch.testing.assert_close(
                    model.state_dict()[name], expected, rtol=0, atol=0
                )
        with torch.no_grad():
            torch.testing.assert_close(
                model(self.tokens), reference(self.tokens), rtol=0, atol=0
            )
