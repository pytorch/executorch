# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import tempfile
import unittest
from importlib.resources import files
from pathlib import Path

import torch
from executorch.backends.vulkan.serialization.vulkan_graph_serialize import (
    extract_vk_flatbuffer,
    flatbuffer_to_vk_graph,
)
from executorch.examples.models.lfm3.test_utils import generic_model, tiny_meta_config
from executorch.examples.models.llama.attention import (
    AttentionMHA,
    KVCache,
    RingKVCache,
)
from executorch.examples.models.llama.export_llama_lib import (
    export_llama,
    get_llama_model,
)
from executorch.examples.models.llama.model import Llama2Model
from executorch.exir._serialize._program import deserialize_pte_binary
from executorch.exir.schema import Tensor
from executorch.extension.llm.export.config.llm_config import LlmConfig
from omegaconf import OmegaConf


class VulkanAttentionTest(unittest.TestCase):
    def test_ring_cache_policy_is_independent_of_backend(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_checkpoint(root)
            config = LlmConfig()
            self.assertTrue(config.model.use_ring_kv_cache)
            config.base.params = str(root / "params.json")
            config.base.checkpoint = str(root / "consolidated.pth")
            config.model.use_kv_cache = True
            config.export.max_seq_length = tiny_meta_config()["sliding_window"]
            config.export.max_context_length = 64
            for backend in ("cpu", "xnnpack", "vulkan"):
                with self.subTest(backend=backend):
                    config.backend.xnnpack.enabled = backend == "xnnpack"
                    config.backend.vulkan.enabled = backend == "vulkan"
                    for use_ring in (True, False):
                        config.model.use_ring_kv_cache = use_ring
                        model = Llama2Model(config).get_eager_model()
                        sliding_cache_types = [
                            type(module.kv_cache)
                            for module in model.modules()
                            if isinstance(module, AttentionMHA) and module.is_sliding
                        ]
                        self.assertEqual(
                            sliding_cache_types, [RingKVCache if use_ring else KVCache]
                        )

    def test_disabling_ring_cache_requires_vulkan_sdpa_with_kv_cache(self) -> None:
        for backend, use_kv_cache, use_sdpa in (
            ("cpu", True, True),
            ("xnnpack", True, True),
            ("vulkan", True, False),
            ("vulkan", False, True),
        ):
            with self.subTest(
                backend=backend, use_kv_cache=use_kv_cache, use_sdpa=use_sdpa
            ):
                config = LlmConfig()
                config.backend.vulkan.enabled = backend == "vulkan"
                config.backend.xnnpack.enabled = backend == "xnnpack"
                config.model.use_ring_kv_cache = False
                config.model.use_kv_cache = use_kv_cache
                config.model.use_sdpa_with_kv_cache = use_sdpa
                with self.assertRaisesRegex(
                    ValueError, "use_ring_kv_cache=False requires Vulkan"
                ):
                    get_llama_model(config)

    def test_lfm3_vulkan_recipe_exports_beyond_ring_cache(self) -> None:
        recipe = files("executorch.examples.models.lfm3").joinpath(
            "config/lfm3_vulkan_q8da4w.yaml"
        )
        with recipe.open() as config_file:
            config = OmegaConf.load(config_file)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_checkpoint(root)
            config.base.params = str(root / "params.json")
            config.base.checkpoint = str(root / "consolidated.pth")
            config.export.max_seq_length = 4 * tiny_meta_config()["sliding_window"]
            config.export.max_context_length = 64
            config.export.output_dir = directory
            program = deserialize_pte_binary(Path(export_llama(config)).read_bytes())

        forward = next(
            plan for plan in program.program.execution_plan if plan.name == "forward"
        )
        self.assertEqual(
            [delegate.id for delegate in forward.delegates], ["VulkanBackend"]
        )
        self.assertEqual(forward.operators, [])
        tokens = forward.values[forward.inputs[0]].val
        assert isinstance(tokens, Tensor)
        self.assertEqual(tokens.sizes, [1, config.export.max_seq_length])
        delegate = forward.delegates[0]
        payload = program.program.backend_delegate_data[delegate.processed.index].data
        graph = flatbuffer_to_vk_graph(extract_vk_flatbuffer(payload))
        self.assertEqual(len(graph.output_ids), len(forward.outputs))
        ops = {op.name for op in graph.chain}
        self.assertIn("et_vk.linear_dq8ca_q4gsw.default", ops)
        self.assertIn("et_vk.choose_qparams_affine_for_linear.default", ops)
        self.assertIn("et_vk.embedding_q4gsw.default", ops)

    @staticmethod
    def _write_checkpoint(root: Path) -> None:
        (root / "params.json").write_text(json.dumps(tiny_meta_config()))
        torch.save(
            {
                name: param.to(torch.bfloat16)
                for name, param in generic_model().named_parameters()
            },
            root / "consolidated.pth",
        )
