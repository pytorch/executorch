# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

"""
Gemma 4 Model wrapper for ExecuTorch export.

Provides interface for loading, configuring, and exporting the Gemma 4 text decoder.
"""

import logging
from typing import Any, Dict, Optional, Tuple

import torch
from executorch.examples.models.checkpoint import get_checkpoint_dtype
from executorch.extension.llm.export.config.llm_config import LlmConfig
from torch import nn

from .gemma4_config import Gemma4Config
from .gemma4_transformer import Gemma4ForCausalLM

logger = logging.getLogger(__name__)


class Gemma4TextDecoder(torch.nn.Module):
    """Accept the text runner's start position while preserving Gemma caches."""

    def __init__(self, model: Gemma4ForCausalLM, config: Gemma4Config):
        super().__init__()
        self.model = model
        self.max_seq_len = config.max_seq_len
        self.max_context_len = config.context_length
        self.n_layers = config.num_hidden_layers
        self.vocab_size = config.vocab_size
        self.num_kv_shared_layers = config.num_kv_shared_layers

    def forward(self, tokens: torch.Tensor, input_pos: torch.Tensor):
        positions = input_pos + torch.arange(tokens.shape[1], device=tokens.device)
        return self.model(tokens, input_pos=positions)


class Gemma4Model:
    """ExecuTorch-compatible Gemma 4 model wrapper.

    Handles:
    - Model configuration
    - Checkpoint loading with weight conversion
    - Example input generation for export

    Args:
        config: Optional Gemma4Config. If not provided, loads from E2B config.
        checkpoint_path: Optional path to checkpoint.
        dtype: Data type for model weights.
        use_kv_cache: Whether to use KV cache for generation.
        llm_config: Optional configuration for the shared text export pipeline.
    """

    def __init__(
        self,
        config: Optional[Gemma4Config] = None,
        checkpoint_path: Optional[str] = None,
        dtype: torch.dtype = torch.bfloat16,
        use_kv_cache: bool = True,
        llm_config: Optional[LlmConfig] = None,
    ):
        self.use_llm_export = llm_config is not None
        if llm_config is not None:
            config = Gemma4Config.from_json(llm_config.base.params)
            config.max_seq_len = llm_config.export.max_seq_length
            config.max_context_len = llm_config.export.max_context_length
            config.enable_dynamic_shape = llm_config.model.enable_dynamic_shape
            config.use_custom_sdpa = llm_config.model.use_sdpa_with_kv_cache
            config.generate_full_logits = llm_config.debug.generate_full_logits
            use_kv_cache = llm_config.model.use_kv_cache
            checkpoint_path = llm_config.base.checkpoint
            if not use_kv_cache:
                raise ValueError("Gemma text runner export requires a KV cache")
            # The shared runner assumes unequal lengths mean the cache wraps.
            if config.context_length != config.max_seq_len:
                raise ValueError(
                    "Gemma 4 export requires max_context_length == max_seq_length."
                )
            if config.enable_dynamic_shape and config.max_seq_len < 3:
                raise ValueError("Dynamic Gemma 4 export requires max_seq_length >= 3.")
        if config is None:
            config = Gemma4Config.from_e2b_config()

        config.use_kv_cache = use_kv_cache

        self.config = config
        self.dtype = dtype
        self.checkpoint_path = checkpoint_path

        if self.use_llm_export:
            with torch.device("meta"):
                self.model_ = Gemma4ForCausalLM(config)
            self._load_converted_checkpoint(checkpoint_path)
            self.model_ = Gemma4TextDecoder(self.model_.eval(), config)
            self.model_.checkpoint_dtype = self.dtype
        else:
            self.model_ = Gemma4ForCausalLM(config)
            if checkpoint_path is not None:
                self._load_checkpoint(checkpoint_path)
            else:
                self._init_random_weights()
            self.model_ = self.model_.to(dtype=dtype)

    def _load_converted_checkpoint(self, checkpoint_path: str) -> None:
        """Load validated text weights while preserving checkpoint dtype."""
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", mmap=True, weights_only=True
        )
        self.dtype = get_checkpoint_dtype(checkpoint)
        missing = set(dict(self.model_.named_parameters())) - checkpoint.keys()
        if missing:
            raise ValueError(f"Missing Gemma text weights: {sorted(missing)}")
        result = self.model_.load_state_dict(checkpoint, strict=False, assign=True)
        if result.unexpected_keys:
            raise ValueError(f"Unexpected Gemma text weights: {result.unexpected_keys}")
        self.model_.model.materialize_buffers(torch.device("cpu"))

    def _load_checkpoint(self, checkpoint_path: str) -> None:
        """Load checkpoint with weight conversion."""
        from .convert_weights import convert_hf_to_custom

        state_dict = convert_hf_to_custom(
            checkpoint_path, self.config, dtype=self.dtype
        )

        result = self.model_.load_state_dict(state_dict, strict=False)
        if result.missing_keys:
            logger.warning(
                f"Missing keys ({len(result.missing_keys)}): {result.missing_keys[:10]}"
            )
        if result.unexpected_keys:
            logger.warning(
                f"Unexpected keys ({len(result.unexpected_keys)}): {result.unexpected_keys[:10]}"
            )

        self._init_missing_parameters()

    def _init_missing_parameters(self) -> None:
        """Initialize any parameters that weren't loaded from checkpoint.

        Note: RMSNorm weights are initialized to zeros (offset convention)
        and loaded from checkpoint. No special initialization needed.
        """
        pass

    def _init_random_weights(self) -> None:
        """Initialize model with random weights for testing."""
        self.model_ = Gemma4ForCausalLM(self.config)

        def init_fn(module):
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)

        self.model_.apply(init_fn)

    def get_eager_model(self) -> nn.Module:
        """Get the eager PyTorch model."""
        return self.model_

    def get_example_inputs(self) -> Tuple[torch.Tensor, ...]:
        """Get example inputs for model tracing/export (single token decode)."""
        if self.use_llm_export:
            length = (
                min(3, self.config.max_seq_len - 1)
                if self.config.enable_dynamic_shape
                else 1
            )
            return torch.ones(1, length, dtype=torch.long), torch.tensor([0])
        input_ids = torch.tensor([[1]], dtype=torch.long)
        inputs_embeds = None

        if self.config.use_kv_cache:
            input_pos = torch.tensor([0], dtype=torch.long)
            return (input_ids, input_pos, inputs_embeds)
        else:
            return (input_ids, inputs_embeds)

    def get_example_inputs_prefill(self, seq_len: int = 10) -> Tuple[torch.Tensor, ...]:
        """Get example inputs for prefill (multiple tokens)."""
        input_ids = torch.ones((1, seq_len), dtype=torch.long)
        inputs_embeds = None

        if self.config.use_kv_cache:
            input_pos = torch.arange(seq_len, dtype=torch.long)
            return (input_ids, input_pos, inputs_embeds)
        else:
            return (input_ids, inputs_embeds)

    def get_example_inputs_with_audio(
        self, seq_len: int = 200, num_audio_tokens: int = 750
    ) -> Tuple[torch.Tensor, ...]:
        """Get example inputs for prefill with audio embeddings.

        Args:
            seq_len: Total number of tokens in the sequence (text + audio).
            num_audio_tokens: Number of audio tokens (default 750 for Gemma 4).
        """
        input_ids = torch.ones((1, seq_len), dtype=torch.long)

        inputs_embeds = torch.randn(
            1, seq_len, self.config.hidden_size, dtype=self.dtype
        )

        if self.config.use_kv_cache:
            input_pos = torch.arange(seq_len, dtype=torch.long)
            return (input_ids, input_pos, inputs_embeds)
        else:
            return (input_ids, inputs_embeds)

    def get_dynamic_shapes(
        self, with_audio_embeds: bool = False
    ) -> Optional[Dict[str, Any] | Tuple[Dict[int, Any], Dict[int, Any]]]:
        """Get dynamic shape specifications for export."""
        if not self.config.enable_dynamic_shape:
            return None

        from torch.export import Dim

        seq_len = Dim("seq_len", min=1, max=self.config.max_seq_len - 1)
        if self.use_llm_export:
            return ({1: seq_len}, {})

        if self.config.use_kv_cache:
            if with_audio_embeds:
                return {
                    "input_ids": {1: seq_len},
                    "input_pos": {0: seq_len},
                    "inputs_embeds": {1: seq_len},
                }
            else:
                return {
                    "input_ids": {1: seq_len},
                    "input_pos": {0: seq_len},
                }
        else:
            if with_audio_embeds:
                return {
                    "input_ids": {1: seq_len},
                    "inputs_embeds": {1: seq_len},
                }
            else:
                return {
                    "input_ids": {1: seq_len},
                }


def create_gemma4_model(
    config_path: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
    dtype: torch.dtype = torch.float32,
    use_kv_cache: bool = True,
) -> Gemma4Model:
    """Factory function to create Gemma4 model."""
    if config_path is not None:
        config = Gemma4Config.from_json(config_path)
    else:
        config = None

    return Gemma4Model(
        config=config,
        checkpoint_path=checkpoint_path,
        dtype=dtype,
        use_kv_cache=use_kv_cache,
    )
