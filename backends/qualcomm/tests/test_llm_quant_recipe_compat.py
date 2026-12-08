# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import json
import unittest

import torch
from executorch.backends.qualcomm.quantizer.quant_recipe import (
    ByNameRegex,
    ByNodeTarget,
)
from executorch.examples.qualcomm.oss_scripts.llm_utils import llm_quant_recipe


def _recipe_config(recipe_class, verbose):
    instance = recipe_class(verbose=verbose)
    recipe = instance.recipe
    recipe.initialize_default_strategy_ops([torch.ops.aten.conv2d.default])
    strategies = []
    for strategy in [recipe._default_strategy, *recipe._strategies]:
        strategy_config = {
            "kind": type(strategy).__name__,
            "dtype": strategy.quant_dtype.name,
            "qat": strategy.is_qat,
            "granularity": strategy.granularity.name,
            "activation_observer": strategy.act_observer.__qualname__,
            "activation_symmetric": strategy.act_symmetric,
            "options": strategy.extra_kwargs,
            "note": strategy.note,
            "priority": strategy.priority,
        }
        if isinstance(strategy, ByNodeTarget):
            strategy_config["targets"] = sorted(map(str, strategy.targets))
        elif isinstance(strategy, ByNameRegex):
            strategy_config["patterns"] = sorted(strategy.patterns)
        strategies.append(strategy_config)
    return {
        "dtype": instance.default_quant_dtype.name,
        "kv_bits": instance.get_kv_io_bit_width(),
        "logits_bits": instance.get_logits_output_bit_width(),
        "seq_mse_candidates": getattr(instance, "seq_mse_candidates", None),
        "masked_softmax": getattr(instance, "masked_softmax", None),
        "verbose": recipe.verbose,
        "annotations": [f.__qualname__ for f in recipe.custom_quant_annotations],
        "strategies": strategies,
    }


# SHA-256 of the effective configs produced by the original Qualcomm examples
# recipe file (before it moved to the backend), with verbose off and on.
_PRE_MOVE_CONFIG_HASHES = {
    "DefaultQuantRecipe": "95281a5b91999995f2defa34dedaa03e9ac8c94c903145451dcfefe69182944b",
    "Granite_3_3_2B_Instruct_HFQuantRecipe": "985724417e1a3e7450cb5a330466154885f10f4fc66f4439b320909be2b01b80",
    "Llama3_2_1B_HFQuantRecipe": "8d4bacf88f90af5520ae4c6787e8ccc17debb0236cce61d96178e502ebccf54d",
    "Qwen2_5_0_5B_HFQuantRecipe": "c4b80df4777fc64fe37eb9311a582565ebb70e3fd4bd29ce21f81e4cc8dd9e03",
    "Qwen2_5_1_5B_HFQuantRecipe": "c4b80df4777fc64fe37eb9311a582565ebb70e3fd4bd29ce21f81e4cc8dd9e03",
    "Qwen3_0_6B_HFQuantRecipe": "3f31c8273e69fca08dcbf59bbfd245fc2d89cb1693620e45e1140b51af114ce8",
    "Smollm2_HFQuantRecipe": "6c313a8ca933b1aa8f3e47ca5fa3bc5ada1840ad86dc0d929a44fbdd297ef1a5",
}


class TestQualcommExampleRecipeCompatibility(unittest.TestCase):
    def test_head_pattern_override_does_not_change_legacy_default(self):
        recipe_class = llm_quant_recipe.Llama3_2_1B_HFQuantRecipe
        override = r"(?:^|\.)lm_head\.conv"
        explicit = recipe_class(head_pattern=override)
        explicit_patterns = explicit.recipe._strategies[-1].patterns
        self.assertIn(override, explicit_patterns)
        self.assertNotIn(r"model\.lm_head\.conv", explicit_patterns)
        legacy_patterns = recipe_class().recipe._strategies[-1].patterns
        self.assertIn(r"model\.lm_head\.conv", legacy_patterns)
        self.assertNotIn(override, legacy_patterns)

    def test_legacy_import_recipe_configs_match_pre_move(self):
        recipe_classes = {
            cls.__name__: cls
            for cls in vars(llm_quant_recipe).values()
            if isinstance(cls, type)
            and issubclass(cls, llm_quant_recipe.LLMQuantRecipe)
            and cls is not llm_quant_recipe.LLMQuantRecipe
        }
        self.assertEqual(recipe_classes.keys(), _PRE_MOVE_CONFIG_HASHES.keys())
        for name, recipe_class in recipe_classes.items():
            with self.subTest(recipe=name):
                configs = [
                    _recipe_config(recipe_class, verbose) for verbose in (False, True)
                ]
                encoded = json.dumps(configs, sort_keys=True, separators=(",", ":"))
                self.assertEqual(
                    hashlib.sha256(encoded.encode()).hexdigest(),
                    _PRE_MOVE_CONFIG_HASHES[name],
                    encoded,
                )
