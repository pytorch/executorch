# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from collections.abc import Iterator
from contextlib import contextmanager

import torch
from executorch.examples.qualcomm.robotics.policies.smolvla.policy import (
    ACTION_CHUNK_GRAPH_NAME,
    ACTION_HEAD_GRAPH_NAME,
    LANGUAGE_MODEL_GRAPH_NAME,
    PREFIX_EMBED_GRAPH_NAME,
    SmolVLAActionChunk,
    SmolVLAActionHead,
    SmolVLAExportablePolicy,
    SmolVLALanguageModel,
    SmolVLAPrefixEmbed,
)

from executorch.examples.qualcomm.robotics.policies.smolvla.source_transform import (
    replace_rope_with_table_rope,
)
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.common.flow_matching import euler_integrate
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor import PolicyProcessorPipeline
from lerobot.utils.constants import (
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)
from torch import nn


class SmolVLAExporter:
    """Splits a lerobot SmolVLAPolicy into four graphs and exports them.

    - Graphs:
        - prefix_embed (images, language and state to the prefix embeddings)
        - language_model (the prefix to the K/V cache of every layer)
        - action_head (the flow matching velocity at x_t)
        - action_chunk (x_t to the action chunk).
      Each holds its graph at the current stage, eager until export().
    """

    def __init__(
        self,
        policy: SmolVLAPolicy,
        *,
        n_action_steps: int,
        seed: int,
    ) -> None:
        # Checked here rather than when the policy is built, after the export. More than
        # the chunk size executes the whole chunk.
        if n_action_steps < 1:
            raise ValueError(f"n_action_steps must be at least 1, got {n_action_steps}")
        # Lerobot's SmolVLAPolicy
        self.lerobot_policy = policy

        # Modules
        self.prefix_embed: nn.Module = (
            SmolVLAPrefixEmbed(policy).to(torch.float32).eval()
        )
        self.language_model: nn.Module = (
            SmolVLALanguageModel(policy).to(torch.float32).eval()
        )
        self.action_head: nn.Module = SmolVLAActionHead(policy).to(torch.float32).eval()
        self.action_chunk: nn.Module = (
            SmolVLAActionChunk(policy).to(torch.float32).eval()
        )

        # example inputs
        self._example_inputs: dict[str, tuple] = {}
        self.n_action_steps = n_action_steps
        self.seed = seed

    @property
    def policy(self) -> SmolVLAExportablePolicy:
        """The graphs of the current stage run as lerobot SmolVLAPolicy, its noise from seed,
        returning the first n_action_steps actions of each chunk."""
        return SmolVLAExportablePolicy(
            self.prefix_embed,
            self.language_model,
            self.action_head,
            self.action_chunk,
            self.lerobot_policy,
            n_action_steps=self.n_action_steps,
            seed=self.seed,
        )

    @torch.no_grad()
    def get_example_inputs(self) -> dict[str, tuple]:
        """Each graph's example inputs, by graph name: random prefix embed inputs at the
        static sizes the graphs are exported with ([0, 1] images, task tokens and masks, and
        a normalized state), then what the graphs before it return. The action head takes
        random noise at the first Euler step, and the action chunk a random x_t."""
        # TODO: Only batch size 1 is supported for now; multi-batch quantization and
        # multi-batch eval will be supported later PR.
        batch_size = 1
        config = self.lerobot_policy.config
        images = tuple(
            torch.rand(batch_size, *feature.shape)
            for feature in config.image_features.values()
        )
        length = config.tokenizer_max_length
        vocab_size = (
            self.lerobot_policy.model.vlm_with_expert.config.text_config.vocab_size
        )
        tokens = torch.randint(0, vocab_size, (batch_size, length))
        masks = (torch.arange(length) < length // 2).repeat(batch_size, 1)
        state = torch.randn(batch_size, config.robot_state_feature.shape[0])
        prefix_embed_inputs = (images, tokens, masks, state)

        prefix = self.prefix_embed(*prefix_embed_inputs)
        prefix_keys, prefix_values = self.language_model(*prefix)
        noise = torch.randn(batch_size, config.chunk_size, config.max_action_dim)
        return {
            PREFIX_EMBED_GRAPH_NAME: prefix_embed_inputs,
            LANGUAGE_MODEL_GRAPH_NAME: prefix,
            ACTION_HEAD_GRAPH_NAME: (
                noise,
                torch.ones(batch_size),
                prefix[1],
                prefix_keys,
                prefix_values,
            ),
            ACTION_CHUNK_GRAPH_NAME: (
                torch.randn(batch_size, config.chunk_size, config.max_action_dim),
            ),
        }

    def export(self) -> "SmolVLAExporter":
        """Export each graph with its example inputs, then verify the exported graphs, and
        return the exporter."""
        self._example_inputs = self.get_example_inputs()
        with self._source_transform():
            self.prefix_embed = torch.export.export(
                self.prefix_embed,
                self._example_inputs[PREFIX_EMBED_GRAPH_NAME],
                strict=True,
            ).module()
            self.language_model = torch.export.export(
                self.language_model,
                self._example_inputs[LANGUAGE_MODEL_GRAPH_NAME],
                strict=True,
            ).module()
            self.action_head = torch.export.export(
                self.action_head,
                self._example_inputs[ACTION_HEAD_GRAPH_NAME],
                strict=True,
            ).module()
            self.action_chunk = torch.export.export(
                self.action_chunk,
                self._example_inputs[ACTION_CHUNK_GRAPH_NAME],
                strict=True,
            ).module()
        self._verify_exported_modules()
        return self

    @contextmanager
    def _source_transform(self) -> Iterator[None]:
        num_positions = (
            self._example_inputs[LANGUAGE_MODEL_GRAPH_NAME][1].shape[1]
            + self.lerobot_policy.config.chunk_size
        )
        with replace_rope_with_table_rope(self.lerobot_policy, num_positions):
            yield

    @torch.no_grad()
    def _verify_exported_modules(self) -> None:
        """Raise unless the exported graphs compute what lerobot SmolVLAPolicy
        predict_action_chunk does for the example prefix embed inputs and noise, bit for
        bit, on the batch the saved preprocessor gives."""
        policy = self.lerobot_policy
        config = policy.config
        prefix_embed_inputs = self._example_inputs[PREFIX_EMBED_GRAPH_NAME]
        noise = self._example_inputs[ACTION_HEAD_GRAPH_NAME][0]

        prefix = self.prefix_embed(*prefix_embed_inputs)
        prefix_keys, prefix_values = self.language_model(*prefix)
        x_t = euler_integrate(
            lambda x_t, timestep: self.action_head(
                x_t, timestep, prefix[1], prefix_keys, prefix_values
            ),
            noise,
            config.num_steps,
        )
        actions = self.action_chunk(x_t)

        images, tokens, masks, state = prefix_embed_inputs
        batch = dict(zip(config.image_features, images))
        batch[OBS_LANGUAGE_TOKENS] = tokens
        batch[OBS_LANGUAGE_ATTENTION_MASK] = masks
        batch[OBS_STATE] = state.clone()
        expected = policy.predict_action_chunk(batch, noise=noise)
        if not torch.equal(actions, expected):
            raise ValueError(
                "The exported graphs compute other actions than lerobot SmolVLAPolicy "
                "predict_action_chunk, so they do not export this checkpoint."
            )


def make_exporter(
    policy_cfg: PreTrainedConfig,
    *,
    n_action_steps: int,
    seed: int,
) -> SmolVLAExporter:
    lerobot_policy = (
        SmolVLAPolicy.from_pretrained("lerobot/smolvla_libero", config=policy_cfg)
        .to(torch.float32)
        .eval()
    )
    return SmolVLAExporter(lerobot_policy, n_action_steps=n_action_steps, seed=seed)


def make_policy_cfg(max_lang_token_length: int) -> PreTrainedConfig:
    """The lerobot/smolvla_libero config on the CPU at the static language length."""
    policy_cfg = PreTrainedConfig.from_pretrained("lerobot/smolvla_libero")
    policy_cfg.device = "cpu"
    policy_cfg.tokenizer_max_length = max_lang_token_length
    return policy_cfg


def make_processors(
    policy_cfg: PreTrainedConfig,
) -> tuple[PolicyProcessorPipeline, PolicyProcessorPipeline]:
    """The saved preprocessor and postprocessor of lerobot/smolvla_libero, the tokenizer
    padding every task to the static language length of policy_cfg."""
    return make_pre_post_processors(
        policy_cfg,
        pretrained_path="lerobot/smolvla_libero",
        preprocessor_overrides={
            "device_processor": {"device": "cpu"},
            # Due to the limitation of HTP backend, the graphs are exported with a
            # static language length, which every task is padded to. A longer task
            # must not be truncated: the policy would act on an instruction cut
            # short, and its success rate would not be the one of the task.
            # fit_language_length drops such tasks from the evaluation instead.
            "tokenizer_processor": {
                "padding": "max_length",
                "max_length": policy_cfg.tokenizer_max_length,
                "truncation": False,
            },
        },
    )
