# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass
from typing import Callable, List, Mapping, Optional, Sequence, Union

import torch
from executorch.examples.qualcomm.oss_scripts.llama.masking_utils import AttentionMask


def merge_modality_embeddings(
    input_ids: torch.Tensor,
    embeddings_by_token: Mapping[int, Sequence[torch.Tensor]],
    tok_embedding: torch.nn.Module,
) -> torch.Tensor:
    """Replace each modality's placeholders without disturbing prompt order."""
    inputs_embeds = tok_embedding(input_ids)
    for token_id, hidden_states in embeddings_by_token.items():
        mask = (input_ids == token_id).to(inputs_embeds.device)
        expected_count = int(mask.sum().item())
        actual_count = sum(states.shape[1] for states in hidden_states)
        if actual_count != expected_count:
            raise ValueError(
                f"Token {token_id} has {expected_count} placeholders but "
                f"{actual_count} encoder embedding rows."
            )
        if actual_count:
            embeddings = torch.cat(tuple(hidden_states), dim=1).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            inputs_embeds = inputs_embeds.masked_scatter(
                mask.unsqueeze(-1).expand_as(inputs_embeds), embeddings
            )
    return inputs_embeds


@dataclass
class DecoderInputs:
    pos_ids: torch.Tensor
    atten_mask: AttentionMask
    k_caches: List[torch.Tensor]
    v_caches: List[torch.Tensor]
    input_ids: Optional[torch.Tensor] = None
    inputs_embeds: Optional[torch.Tensor] = None

    def __iter__(self):
        # Yield order must match the compiled model's input signature:
        # (input_ids | inputs_embeds, *atten_mask, [pos_ids], *k_caches, *v_caches)
        yield self.input_ids if self.input_ids is not None else self.inputs_embeds
        yield from self.atten_mask
        yield self.pos_ids
        yield from self.k_caches
        yield from self.v_caches

    def __post_init__(self):
        if (self.input_ids is None) == (self.inputs_embeds is None):
            raise ValueError("Exactly one of input_ids or inputs_embeds must be set.")


class DecoderInference:
    """
    Single forward pass execution for LLM/MLLM decoders.

    Holds the execution context (pos_ids, KV cache placeholders, default
    attention mask) and handles multimodal embedding merging.

    tok_embedding is NOT stored here — it is passed at call time so callers
    always use the live (possibly re-prepared) module rather than a stale
    reference captured at construction.
    """

    def __init__(
        self,
        get_example_inputs: Callable,
        modality_token_ids: Mapping[str, int] | None = None,
        max_context_len: int = 1024,
        max_batch_size: int = 1,
        use_i64_token: bool = False,
    ):
        self.modality_token_ids = dict(modality_token_ids or {})
        if len(set(self.modality_token_ids.values())) != len(self.modality_token_ids):
            raise ValueError("Each modality must have a distinct token id.")
        self.max_context_len = max_context_len
        self.max_batch_size = max_batch_size
        self.pos_ids = (
            torch.arange(max_context_len, dtype=torch.int32)
            .unsqueeze(0)
            .expand(max_batch_size, -1)
            .contiguous()
        )
        self._dtype = torch.int64 if use_i64_token else torch.int32
        # Always require the with-KV-cache variant of get_example_inputs so
        # pos_ids and KV cache placeholders are available.  This is required
        # for encoding override: scale/zp collected on the CALIBRATE graph
        # must be copied to the DECODE graph, and both graphs share the same
        # input signature when KV caches are present.
        example_inputs = get_example_inputs()
        assert len(example_inputs) == 5, (
            f"DecoderInference requires get_example_inputs to return "
            f"(tokens, attn_mask, pos_ids, k_caches, v_caches) (5 elements); "
            f"got {len(example_inputs)}.  Pass the with KV-cache version."
        )
        _, self._default_attn_mask, _, self._k_caches, self._v_caches = example_inputs

    def get_inputs(
        self,
        input_ids: torch.Tensor,
        attn_mask: Optional[AttentionMask] = None,
        hidden_states: Mapping[str, Sequence[torch.Tensor]] | None = None,
        tok_embedding: Optional[torch.nn.Module] = None,
    ) -> "DecoderInputs":
        if attn_mask is None:
            attn_mask = self._default_attn_mask
        raw_input_ids: Optional[torch.Tensor] = None
        inputs_embeds: Optional[torch.Tensor] = None
        hidden_states = hidden_states or {}
        if hidden_states.keys() - self.modality_token_ids.keys():
            raise ValueError(
                "Modality embeddings were given without a configured token id."
            )
        if tok_embedding is None and hidden_states:
            raise ValueError("Modality embeddings require token embeddings.")
        if tok_embedding is not None:
            inputs_embeds = merge_modality_embeddings(
                input_ids,
                {
                    token: hidden_states.get(modality, ())
                    for modality, token in self.modality_token_ids.items()
                },
                tok_embedding,
            )
        else:
            raw_input_ids = input_ids
        return DecoderInputs(
            input_ids=raw_input_ids,
            inputs_embeds=inputs_embeds,
            pos_ids=self.pos_ids,
            atten_mask=attn_mask,
            k_caches=self._k_caches,
            v_caches=self._v_caches,
        )

    @torch.no_grad()
    def predict_step(
        self,
        module: Union[torch.nn.Module, torch.fx.GraphModule],
        input_ids: torch.Tensor,
        attn_mask: Optional[AttentionMask] = None,
        hidden_states: Mapping[str, Sequence[torch.Tensor]] | None = None,
        tok_embedding: Optional[torch.nn.Module] = None,
    ) -> torch.Tensor:
        """Single forward pass through the decoder; returns logits."""
        logits, *_ = module(
            *self.get_inputs(input_ids, attn_mask, hidden_states, tok_embedding)
        )
        return logits

    def make_forward_fn(self) -> Callable:
        k = self._k_caches
        v = self._v_caches
        pos = self.pos_ids

        def _forward(
            model: Union[torch.nn.Module, torch.fx.GraphModule],
            model_inputs: dict,
        ) -> torch.Tensor:
            input_ids = model_inputs["input_ids"]
            attn_masks = model_inputs["attention_mask"]
            out = model(input_ids, *attn_masks, pos, *k, *v)
            return out[0] if isinstance(out, (tuple, list)) else out

        return _forward
