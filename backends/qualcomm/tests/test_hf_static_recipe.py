# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, mock_open, patch

import torch
from executorch.backends.qualcomm.quantizer.llm_quant_recipe import (
    DefaultQuantRecipe,
    Qwen3_0_6B_HFQuantRecipe,
    Smollm2_HFQuantRecipe,
)
from executorch.backends.qualcomm.utils import hf_static
from executorch.examples.qualcomm.oss_scripts.llm_utils import llm_quant_recipe


class TestHfStaticRecipe(unittest.TestCase):
    def test_examples_reexport_the_same_recipes(self):
        self.assertIs(
            llm_quant_recipe.Qwen3_0_6B_HFQuantRecipe, Qwen3_0_6B_HFQuantRecipe
        )

    @unittest.skipIf(hf_static.DynamoExporter is None, "needs transformers.exporters")
    def test_export_selects_recipe_and_settings(self):
        for use_default, overrides, expected in (
            (True, {}, (True, 0)),
            (False, {}, (True, 0)),
            (False, {"seq_mse_candidates": 50}, (True, 50)),
            (False, {"masked_softmax": False, "seq_mse_candidates": 0}, (False, 0)),
        ):
            with self.subTest(use_default=use_default, overrides=overrides):
                default = DefaultQuantRecipe()
                recipe = Qwen3_0_6B_HFQuantRecipe()
                quantizer = Mock()
                model = Mock(
                    config=SimpleNamespace(vocab_size=32),
                    generation_config=SimpleNamespace(bos_token_id=1, eos_token_id=2),
                )
                tokenizer = Mock(return_value={"input_ids": torch.tensor([[1, 2]])})
                artifacts = SimpleNamespace(
                    components={"decode": SimpleNamespace(program=Mock())}
                )
                with (
                    patch.object(hf_static, "sliding_windows", return_value=[None]),
                    patch.object(hf_static, "DynamoExporter") as exporter,
                    patch.object(
                        hf_static, "_lower", return_value=(Mock(methods=[]), {}, None)
                    ) as lower,
                    patch(
                        "executorch.backends.qualcomm.export_utils.make_quantizer",
                        return_value=quantizer,
                    ),
                    patch(
                        "executorch.backends.qualcomm.quantizer.llm_quant_recipe.DefaultQuantRecipe",
                        return_value=default,
                    ) as make_default,
                ):
                    exporter.return_value.export_for_generation.return_value = artifacts
                    hf_static.export_hf_static(
                        model,
                        tokenizer,
                        "SM8750",
                        quantize=use_default,
                        recipe=None if use_default else recipe,
                        **overrides,
                    )
                self.assertEqual(make_default.call_count, int(use_default))
                quantizer.set_recipe.assert_called_once_with(
                    (default if use_default else recipe).recipe
                )
                quantizer.set_convert_linear_to_conv2d.assert_called_once_with(True)
                self.assertEqual(
                    (lower.call_args.args[4], lower.call_args.args[11]), expected
                )
                self.assertIs(lower.call_args.args[5], quantizer)

    def test_cli_selects_recipe_by_class_independent_of_model_id(self):
        for flags, recipe_class, masked_softmax, candidates in (
            (["--quantize"], None, None, 0),
            (
                ["--quantize", "--recipe", "Qwen3_0_6B_HFQuantRecipe"],
                Qwen3_0_6B_HFQuantRecipe,
                True,
                50,
            ),
            (["--recipe", "Smollm2_HFQuantRecipe"], Smollm2_HFQuantRecipe, False, 0),
        ):
            with (
                self.subTest(flags=flags),
                patch(
                    "sys.argv",
                    [
                        "hf_static",
                        "--model",
                        "/local/checkpoint",
                        "--output",
                        "model.pte",
                        *flags,
                    ],
                ),
                patch("transformers.AutoTokenizer.from_pretrained"),
                patch("transformers.AutoModelForCausalLM.from_pretrained"),
                patch.object(hf_static, "export_hf_static") as export,
                patch("builtins.open", mock_open()),
            ):
                hf_static.main()
                options = export.call_args.kwargs
                self.assertEqual(options["quantize"], "--quantize" in flags)
                self.assertIs(type(options["recipe"]), recipe_class or type(None))
                self.assertIs(options["masked_softmax"], masked_softmax)
                self.assertEqual(options["seq_mse_candidates"], candidates)

    def test_cli_rejects_model_id_as_recipe_before_loading(self):
        with (
            patch(
                "sys.argv",
                [
                    "hf_static",
                    "--model",
                    "Qwen/Qwen3-0.6B",
                    "--output",
                    "model.pte",
                    "--recipe",
                    "Qwen/Qwen3-0.6B",
                ],
            ),
            patch("transformers.AutoTokenizer.from_pretrained") as load_tokenizer,
            contextlib.redirect_stderr(io.StringIO()) as stderr,
            self.assertRaises(SystemExit) as error,
        ):
            hf_static.main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("invalid choice", stderr.getvalue())
        load_tokenizer.assert_not_called()

    def test_recipe_and_quantizer_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, "not both"):
            hf_static.export_hf_static(
                Mock(), Mock(), "SM8750", quantizer=Mock(), recipe=DefaultQuantRecipe()
            )
