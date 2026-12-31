# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The four SmolVLA graphs against lerobot SmolVLAPolicy, on a small SmolVLA with random
weights: the split and the export do not depend on the checkpoint."""

import unittest

import pytest

# lerobot is not an ExecuTorch dependency.
pytest.importorskip("lerobot", reason="requires lerobot[libero]")

import torch

from executorch.examples.qualcomm.robotics.policies.smolvla.exporter import (
    SmolVLAExporter,
)
from executorch.examples.qualcomm.robotics.policies.smolvla.source_transform import (
    replace_rope_with_table_rope,
)
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla import smolvlm_with_expert
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import (
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)

N_ACTION_STEPS = 3


def make_policy() -> SmolVLAPolicy:
    """Two cameras, so the prefix embed takes several images, and two VLM layers, so
    the action expert has a self-attention and a cross-attention layer."""
    torch.manual_seed(0)
    image = PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64))
    config = SmolVLAConfig(
        input_features={
            "observation.images.image": image,
            "observation.images.image2": image,
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(8,)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
        device="cpu",
        load_vlm_weights=False,
        num_vlm_layers=2,
        chunk_size=8,
        n_action_steps=N_ACTION_STEPS,
        num_steps=2,
        resize_imgs_with_padding=(64, 64),
        tokenizer_max_length=16,
    )
    return SmolVLAPolicy(config).to(torch.float32).eval()


def make_batch(policy: SmolVLAPolicy, seed: int) -> dict[str, torch.Tensor]:
    """A batch as the saved preprocessor gives it, other than the export example inputs."""
    generator = torch.Generator().manual_seed(seed)
    config = policy.config
    batch = {
        key: torch.rand(1, *feature.shape, generator=generator)
        for key, feature in config.image_features.items()
    }
    length = config.tokenizer_max_length
    vocab_size = policy.model.vlm_with_expert.config.text_config.vocab_size
    batch[OBS_LANGUAGE_TOKENS] = torch.randint(
        0, vocab_size, (1, length), generator=generator
    )
    batch[OBS_LANGUAGE_ATTENTION_MASK] = torch.arange(length)[None] < length - 3
    batch[OBS_STATE] = torch.randn(
        1, config.robot_state_feature.shape[0], generator=generator
    )
    return batch


class TestSmolVLAExporter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lerobot_policy = make_policy()
        cls.exporter = SmolVLAExporter(
            cls.lerobot_policy, n_action_steps=N_ACTION_STEPS, seed=0
        )
        cls.exporter.export()

    def test_export(self):
        # setUpClass exported them, and export() raises unless the exported graphs match
        # lerobot bit for bit.
        for graph in (
            self.exporter.prefix_embed,
            self.exporter.language_model,
            self.exporter.action_head,
            self.exporter.action_chunk,
        ):
            self.assertIsInstance(graph, torch.fx.GraphModule)

    def test_predict_action_chunk_matches_lerobot(self):
        batch = make_batch(self.lerobot_policy, seed=1)
        config = self.lerobot_policy.config
        noise = torch.randn(1, config.chunk_size, config.max_action_dim)

        actions = self.exporter.policy.predict_action_chunk(dict(batch), noise=noise)
        expected = self.lerobot_policy.predict_action_chunk(
            {**batch, OBS_STATE: batch[OBS_STATE].clone()}, noise=noise
        )
        self.assertTrue(torch.equal(actions, expected))

    def test_select_action_executes_the_first_n_action_steps(self):
        batch = make_batch(self.lerobot_policy, seed=2)
        # A policy of the same seed samples the same noise, chunk after chunk.
        reference = self.exporter.policy
        chunks = [reference.predict_action_chunk(batch) for _ in range(2)]

        policy = self.exporter.policy
        for step in range(N_ACTION_STEPS):
            self.assertTrue(
                torch.equal(policy.select_action(batch), chunks[0][:, step])
            )
        self.assertTrue(torch.equal(policy.select_action(batch), chunks[1][:, 0]))

    def test_reset_drops_the_actions_left(self):
        batch = make_batch(self.lerobot_policy, seed=3)
        reference = self.exporter.policy
        chunks = [reference.predict_action_chunk(batch) for _ in range(2)]

        policy = self.exporter.policy
        policy.select_action(batch)
        policy.reset()
        self.assertTrue(torch.equal(policy.select_action(batch), chunks[1][:, 0]))

    def test_rejects_zero_n_action_steps(self):
        with self.assertRaises(ValueError):
            SmolVLAExporter(self.lerobot_policy, n_action_steps=0, seed=0)

    def test_replaces_apply_rope_within_the_context_only(self):
        num_positions = self.lerobot_policy.config.tokenizer_max_length
        lerobot_apply_rope = smolvlm_with_expert.apply_rope
        with replace_rope_with_table_rope(self.lerobot_policy, num_positions):
            self.assertIsNot(smolvlm_with_expert.apply_rope, lerobot_apply_rope)
        self.assertIs(smolvlm_with_expert.apply_rope, lerobot_apply_rope)

        with self.assertRaises(RuntimeError):
            with replace_rope_with_table_rope(self.lerobot_policy, num_positions):
                raise RuntimeError
        self.assertIs(smolvlm_with_expert.apply_rope, lerobot_apply_rope)
