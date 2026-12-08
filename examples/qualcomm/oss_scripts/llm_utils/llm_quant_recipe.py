# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from executorch.backends.qualcomm.quantizer.llm_quant_recipe import (
    DefaultQuantRecipe,
    Granite_3_3_2B_Instruct_HFQuantRecipe,
    Llama3_2_1B_HFQuantRecipe,
    LLMQuantRecipe,
    Qwen2_5_0_5B_HFQuantRecipe,
    Qwen2_5_1_5B_HFQuantRecipe,
    Qwen3_0_6B_HFQuantRecipe,
    Smollm2_HFQuantRecipe,
)

__all__ = [
    "DefaultQuantRecipe",
    "Granite_3_3_2B_Instruct_HFQuantRecipe",
    "Llama3_2_1B_HFQuantRecipe",
    "LLMQuantRecipe",
    "Qwen2_5_0_5B_HFQuantRecipe",
    "Qwen2_5_1_5B_HFQuantRecipe",
    "Qwen3_0_6B_HFQuantRecipe",
    "Smollm2_HFQuantRecipe",
]
