# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.examples.models.llama import export_llama_lib
from executorch.examples.models.llama.attention import AttentionGatedDeltaNet, KVCache
from executorch.examples.models.llama.model_args import ModelArgs
from executorch.examples.models.llama.rope import Rope
from executorch.extension.llm.export.builder import LLMEdgeManager


class VgfQwenStateTest(unittest.TestCase):
    def test_reset_selected_fp32_state(self):
        class Model(torch.nn.Module):
            def __init__(self, persistent):
                super().__init__()
                self.register_buffer(
                    "state", torch.full((2,), 3.0), persistent=persistent
                )
                self.register_buffer(
                    "other", torch.full((2,), 5.0), persistent=persistent
                )

            def forward(self, value):
                self.state.add_(value)
                self.other.add_(value)
                return self.state + self.other

        for persistent in (False, True):
            with self.subTest(persistent=persistent):
                builder = LLMEdgeManager(
                    model=Model(persistent),
                    modelname="float_state",
                    max_seq_len=1,
                    use_kv_cache=True,
                    example_inputs=(torch.ones(2),),
                ).export()
                export_llama_lib._reset_vgf_mutable_buffers(builder, {"state"})
                module = builder.pre_autograd_graph_module
                torch.testing.assert_close(module.get_buffer("state"), torch.zeros(2))
                torch.testing.assert_close(
                    module.get_buffer("other"), torch.full((2,), 5.0)
                )
                with self.assertRaisesRegex(ValueError, "absent"):
                    export_llama_lib._reset_vgf_mutable_buffers(builder, {"missing"})

    def test_qwen_state_selection_excludes_unrelated_buffers(self):
        args = ModelArgs(dim=8, n_heads=2, hidden_dim=16)
        model = torch.nn.ModuleDict(
            {
                "linear_attention": AttentionGatedDeltaNet(args, 0, Rope(args)),
                "full_attention_cache": KVCache(1, 4, 1, 2, False),
                "unrelated": torch.nn.BatchNorm1d(2),
            }
        )
        self.assertEqual(
            export_llama_lib._vgf_mutable_buffer_names(model),
            {
                "linear_attention.conv_state",
                "linear_attention.recurrent_state",
                "full_attention_cache.k_cache",
                "full_attention_cache.v_cache",
            },
        )
