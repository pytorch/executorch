# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""lerobot SmolVLAPolicy as the four graphs one action chunk runs through:

    SmolVLAPrefixEmbed    the images, task, and state -> the prefix embeddings and masks
    SmolVLALanguageModel  the prefix -> the K/V cache of every layer
    SmolVLAActionHead     x_t, the timestep, and the prefix -> the flow matching velocity
    SmolVLAActionChunk    the sampled x_t -> the normalized action chunk

SmolVLAExportablePolicy runs them as lerobot SmolVLAPolicy does, each graph eager or
exported; SmolVLAExporter in exporter.py splits a SmolVLAPolicy into them and exports them.
The host runs SmolVLAActionHead once per Euler step, so num_steps stays a runtime choice,
and the graphs return the whole chunk, so does how many of its actions to execute.
The graphs hold SmolVLAPolicy: the model and its own steps around it. lerobot_eval runs
the saved preprocessor before them on the host, which gives the graphs normalized states
and tokenized tasks, and the saved postprocessor after them, on the normalized actions
they return.
"""

from collections import deque

import torch

from executorch.examples.qualcomm.robotics.rollout.rollout import policy_inputs
from lerobot.policies.common.flow_matching import euler_integrate
from lerobot.policies.common.vla_utils import make_att_2d_masks
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import (
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)
from torch import nn, Tensor
from transformers import DynamicCache

# Graph names in SmolVLAExportablePolicy.
PREFIX_EMBED_GRAPH_NAME = "prefix_embed"
LANGUAGE_MODEL_GRAPH_NAME = "language_model"
ACTION_HEAD_GRAPH_NAME = "action_head"
ACTION_CHUNK_GRAPH_NAME = "action_chunk"
# In the order one action chunk runs them.
GRAPH_NAMES = (
    PREFIX_EMBED_GRAPH_NAME,
    LANGUAGE_MODEL_GRAPH_NAME,
    ACTION_HEAD_GRAPH_NAME,
    ACTION_CHUNK_GRAPH_NAME,
)


class SmolVLAPrefixEmbed(nn.Module):
    """The images, task, and state in; the prefix embeddings, padding mask and attention
    mask out.

    What SmolVLAPolicy does before the language model, on the batch the saved preprocessor
    gives: the [0, 1] [1, C, H, W] float images of preprocess_observation, in
    config.image_features order, the tokenized task, and the normalized state.
    SmolVLAPolicy._prepare_batch maps the state to the pi space under adapt_to_pi_aloha,
    and SmolVLAPolicy.prepare_images, prepare_state, and VLAFlowMatching.embed_prefix build
    the prefix.
    """

    def __init__(self, policy: SmolVLAPolicy) -> None:
        super().__init__()
        self.policy = policy
        self.config = policy.config

    def forward(
        self,
        images: tuple[Tensor, ...],
        lang_tokens: Tensor,
        lang_mask: Tensor,
        state: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        batch = dict(zip(self.config.image_features, images))
        # _prepare_batch writes the state in place, and it is the graph's input.
        batch[OBS_STATE] = state.clone() if self.config.adapt_to_pi_aloha else state
        batch = self.policy._prepare_batch(batch)
        images, img_masks = self.policy.prepare_images(batch)
        return self.policy.model.embed_prefix(
            images,
            img_masks,
            lang_tokens,
            lang_mask,
            state=self.policy.prepare_state(batch),
        )


class SmolVLALanguageModel(nn.Module):
    """The prefix embeddings and masks in; the K/V cache of every layer out.

    The prefix prefill of VLAFlowMatching.sample_actions. Each layer's keys and values are
    their own outputs, post-RoPE, [1, kv_heads, prefix, head_dim], so each keeps its own
    quantization encoding.
    """

    def __init__(self, policy: SmolVLAPolicy) -> None:
        super().__init__()
        self.policy = policy

    def forward(
        self, prefix_embs: Tensor, prefix_pad_masks: Tensor, prefix_att_masks: Tensor
    ) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        _, past_key_values = self.policy.model.vlm_with_expert.forward(
            attention_mask=make_att_2d_masks(prefix_pad_masks, prefix_att_masks),
            position_ids=torch.cumsum(prefix_pad_masks, dim=1) - 1,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        return (
            tuple(layer.keys for layer in past_key_values.layers),
            tuple(layer.values for layer in past_key_values.layers),
        )


class SmolVLAActionHead(nn.Module):
    """The action head: VLAFlowMatching.denoise_step, the flow matching velocity at x_t.

    The host does the Euler update, x_t + dt * velocity, in float, so num_steps stays a
    runtime choice and x_t is not requantized at every step. The prefix K/V are inputs, so
    every step starts from a fresh DynamicCache.
    """

    def __init__(self, policy: SmolVLAPolicy) -> None:
        super().__init__()
        self.policy = policy

    def forward(
        self,
        x_t: Tensor,
        timestep: Tensor,
        prefix_pad_masks: Tensor,
        prefix_keys: tuple[Tensor, ...],
        prefix_values: tuple[Tensor, ...],
    ) -> Tensor:
        past_key_values = DynamicCache()
        for layer_idx, (keys, values) in enumerate(zip(prefix_keys, prefix_values)):
            past_key_values.update(keys, values, layer_idx)
        return self.policy.model.denoise_step(
            x_t=x_t,
            prefix_pad_masks=prefix_pad_masks,
            past_key_values=past_key_values,
            timestep=timestep,
        )


class SmolVLAActionChunk(nn.Module):
    """The sampled x_t in; the action chunk out, normalized, as the saved postprocessor
    takes it.

    What SmolVLAPolicy._get_action_chunk does after sampling: it drops the max_action_dim
    padding and, under adapt_to_pi_aloha, maps the actions back to the ALOHA space.
    """

    def __init__(self, policy: SmolVLAPolicy) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, x_t: Tensor) -> Tensor:
        config = self.policy.config
        actions = x_t[:, :, : config.action_feature.shape[0]]
        if config.adapt_to_pi_aloha:
            actions = self.policy._pi_aloha_encode_actions(actions.clone())
        return actions


class SmolVLAExportablePolicy(PreTrainedPolicy):
    """lerobot SmolVLAPolicy over its four graphs.

    Each graph is the eager component or its exported graph, so one runner simulates
    every stage. Like SmolVLAPolicy, it takes the batch the saved
    preprocessor gives, and select_action executes the first n_action_steps actions of
    each chunk one by one.

    It is a PreTrainedPolicy because lerobot_eval.eval_policy only evaluates those, so
    lerobot evaluates each stage as it evaluates SmolVLAPolicy. It only runs inference.
    """

    # PreTrainedPolicy.__init_subclass__ raises TypeError for a subclass without them.
    config_class = SmolVLAConfig
    name = "smolvla_exportable"

    def __init__(
        self,
        prefix_embed: nn.Module,
        language_model: nn.Module,
        action_head: nn.Module,
        action_chunk: nn.Module,
        policy: SmolVLAPolicy,
        *,
        n_action_steps: int,
        seed: int,
    ) -> None:
        super().__init__(policy.config)
        config = policy.config
        if config.rtc_config:
            raise ValueError("RTC is not supported")

        self.prefix_embed = prefix_embed
        self.language_model = language_model
        self.action_head = action_head
        self.action_chunk = action_chunk
        self.policy = policy
        self.n_action_steps = n_action_steps
        self._generator = torch.Generator().manual_seed(seed)
        self._actions: deque[Tensor] = deque()

    def get_optim_params(self) -> dict:
        raise NotImplementedError("SmolVLAExportablePolicy only runs inference")

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict | None]:
        raise NotImplementedError("SmolVLAExportablePolicy only runs inference")

    def train(self, mode: bool = True) -> "SmolVLAExportablePolicy":
        # lerobot eval_policy calls eval() and then train() on the policy, which recurse
        # into its graphs, and an exported graph raises NotImplementedError on either.
        # The graphs are fixed for inference once exported, so the mode is left as is.
        return self

    def reset(self) -> None:
        self._actions.clear()

    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        if not self._actions:
            self._actions.extend(
                self.predict_action_chunk(policy_inputs(batch))[
                    :, : self.n_action_steps
                ].unbind(dim=1)
            )
        return self._actions.popleft()

    @torch.no_grad()
    def predict_action_chunk(
        self, batch: dict[str, Tensor], noise: Tensor | None = None
    ) -> Tensor:
        config = self.policy.config

        # Generate noise if not provided.
        if noise is None:
            noise = torch.randn(
                (1, config.chunk_size, config.max_action_dim), generator=self._generator
            )

        # Embed images, language instruction, robot state to prefix embeddings
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.prefix_embed(
            tuple(batch[key] for key in config.image_features),
            batch[OBS_LANGUAGE_TOKENS],
            batch[OBS_LANGUAGE_ATTENTION_MASK],
            batch[OBS_STATE],
        )

        # Run the language model to get the prefix K/V cache for every layer.
        prefix_keys, prefix_values = self.language_model(
            prefix_embs, prefix_pad_masks, prefix_att_masks
        )

        # Flow matching: integrate the action head's velocity at x_t, given the prefix
        # K/V cache and the timestep, from the noise over num_steps Euler steps.
        x_t = euler_integrate(
            lambda x_t, timestep: self.action_head(
                x_t, timestep, prefix_pad_masks, prefix_keys, prefix_values
            ),
            noise,
            config.num_steps,
        )

        # Get the normalized action chunk from the sampled x_t.
        return self.action_chunk(x_t)
