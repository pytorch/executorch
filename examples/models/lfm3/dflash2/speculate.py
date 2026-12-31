# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Eager DFlash2 speculative decoding for LFM3 (greedy, chain verification).

This is the reference the exported programs are checked against: the target
recomputes the whole sequence every cycle (no KV or convolution cache), so the
output must equal the target's own greedy decoding token for token. It
measures acceptance, not speed.

    python -m executorch.examples.models.lfm3.dflash2.speculate \\
        --target LiquidAI/LFM3-1.7B --draft LiquidAI/LFM3-1.7B-DFlash2 \\
        --prompt "Explain how a refrigerator works."
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import torch
from executorch.examples.models.lfm3.convert_weights import (
    lfm_3_to_meta,
    load_checkpoint,
)
from executorch.examples.models.lfm3.dflash2.convert_draft import (
    load_lfm3_dflash2_draft,
)
from executorch.examples.models.llama.llama_transformer import (
    construct_transformer,
    Transformer,
)
from executorch.examples.models.llama.model_args import ModelArgs
from executorch.examples.models.muse_glimmer.model.dflash_model import DFlashDraftModel


class TapTarget(torch.nn.Module):
    """Run an LFM3 ``Transformer`` over a whole sequence and return the logits of
    every position plus the residual stream after the drafter's tap layers."""

    def __init__(self, model: Transformer, tap_layers: Sequence[int]):
        super().__init__()
        if model.use_kv_cache or not model.generate_full_logits:
            raise ValueError(
                "TapTarget needs use_kv_cache=False, generate_full_logits=True"
            )
        self.model = model
        self.tap_layers = list(tap_layers)
        self._taps: dict[int, torch.Tensor] = {}
        for layer in self.tap_layers:
            model.layers[layer].register_forward_hook(self._hook(layer))

    def _hook(self, layer: int):
        def save(_module, _inputs, output):
            self._taps[layer] = output[0] if isinstance(output, tuple) else output

        return save

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.model(tokens)
        logits = logits[0] if isinstance(logits, tuple) else logits
        taps = torch.cat([self._taps[layer] for layer in self.tap_layers], dim=-1)
        self._taps.clear()
        return logits, taps


def greedy_chain(candidate_ids: torch.Tensor, scores: torch.Tensor) -> list[int]:
    """Pick one token per drafted position: start from candidate 0 and follow
    the best-scoring successor of the previous choice (as dflash2_sampling.h)."""
    previous, chain = 0, []
    for step in range(candidate_ids.shape[1]):
        selected = int(scores[0, step, previous].argmax())
        chain.append(int(candidate_ids[0, step, selected]))
        previous = selected
    return chain


def reset_draft_cache(draft: DFlashDraftModel) -> None:
    for layer in draft.layers:
        for buffer in layer.self_attn.kv_cache.buffers():
            buffer.zero_()


@torch.no_grad()
def draft_block(
    draft: DFlashDraftModel,
    embeddings: torch.nn.Embedding,
    lm_head: torch.nn.Module,
    anchor: int,
    context_taps: torch.Tensor,
) -> list[int]:
    """Propose ``block_size - 1`` tokens after ``anchor`` from the target's taps
    for the positions before it."""
    config = draft.config
    block = torch.tensor(
        [[anchor] + [config.mask_token_id] * (config.block_size - 1)],
        device=context_taps.device,
    )
    dtype = next(draft.parameters()).dtype
    reset_draft_cache(draft)
    hidden = draft(
        embeddings(block).to(dtype),
        context_taps.to(dtype),
        torch.tensor([0], device=context_taps.device),
    )[:, 1:]
    logits = lm_head(hidden.to(lm_head.weight.dtype)).float()
    unary, candidate_ids = torch.topk(logits, config.selector_top_k)
    scores = draft.candidate_selector(candidate_ids, unary, hidden, block[:, 0])
    return greedy_chain(candidate_ids, scores)


def _stop(tokens: list[int], start: int, eos: set[int]) -> int | None:
    for i in range(start, len(tokens)):
        if tokens[i] in eos:
            return i + 1
    return None


@torch.no_grad()
def plain_greedy(
    target: TapTarget, prompt: Sequence[int], max_new: int, eos: set[int]
) -> list[int]:
    tokens = list(prompt)
    while len(tokens) - len(prompt) < max_new and tokens[-1] not in eos:
        logits, _ = target(torch.tensor([tokens]))
        tokens.append(int(logits[0, -1].argmax()))
    return tokens[len(prompt) :]


@torch.no_grad()
def speculative_greedy(
    target: TapTarget,
    draft: DFlashDraftModel,
    prompt: Sequence[int],
    max_new: int,
    eos: set[int],
) -> tuple[list[int], list[int]]:
    """Return the generated tokens and the tokens committed per cycle."""
    embeddings, lm_head = target.model.tok_embeddings, target.model.output
    tokens = list(prompt)
    logits, taps = target(torch.tensor([tokens]))
    tokens.append(int(logits[0, -1].argmax()))
    committed = []
    while (
        len(tokens) - len(prompt) < max_new and _stop(tokens, len(prompt), eos) is None
    ):
        anchor_pos = len(tokens) - 1  # taps cover positions [0, anchor_pos)
        proposal = draft_block(
            draft, embeddings, lm_head, tokens[-1], taps[:, :anchor_pos]
        )
        logits, taps = target(torch.tensor([tokens + proposal]))
        greedy = logits[0, anchor_pos:].argmax(-1).tolist()
        accepted = 0
        while accepted < len(proposal) and proposal[accepted] == greedy[accepted]:
            accepted += 1
        tokens += proposal[:accepted] + [greedy[accepted]]
        taps = taps[:, : len(tokens) - 1]
        committed.append(accepted + 1)
    end = _stop(tokens, len(prompt), eos) or len(tokens)
    return tokens[len(prompt) : min(end, len(prompt) + max_new)], committed


def load_lfm3_target(checkpoint_dir: str | Path, max_context_len: int) -> Transformer:
    """ExecuTorch's LFM3 ``Transformer`` from a Hugging Face checkpoint dir,
    configured for full-sequence forwards with every position's logits."""
    checkpoint_dir = Path(checkpoint_dir)
    hf_config = json.loads((checkpoint_dir / "config.json").read_text())
    with open(Path(__file__).parent.parent / "config" / "1_7b_config.json") as f:
        config = json.load(f)
    config.update(
        use_kv_cache=False,
        generate_full_logits=True,
        max_seq_len=max_context_len,
        max_context_len=max_context_len,
    )
    model = construct_transformer(ModelArgs(**config))
    state_dict = lfm_3_to_meta(load_checkpoint(str(checkpoint_dir)), hf_config)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if unexpected or set(missing) - set(dict(model.named_buffers())):
        raise ValueError(f"LFM3 weights: missing {missing}, unexpected {unexpected}")
    return model.eval()


def main() -> None:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--target", default="LiquidAI/LFM3-1.7B")
    parser.add_argument("--draft", default="LiquidAI/LFM3-1.7B-DFlash2")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--max-context-len", type=int, default=2048)
    parser.add_argument(
        "--check", action="store_true", help="Also run plain greedy and compare"
    )
    args = parser.parse_args()

    target_dir = Path(
        snapshot_download(args.target, allow_patterns=["*.json", "*.safetensors"])
    )
    draft_dir = Path(
        snapshot_download(args.draft, allow_patterns=["*.json", "*.safetensors"])
    )
    draft = load_lfm3_dflash2_draft(draft_dir, args.block_size, args.max_context_len)
    target = TapTarget(
        load_lfm3_target(target_dir, args.max_context_len), draft.config.target_layers
    )

    tokenizer = AutoTokenizer.from_pretrained(target_dir)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
    )["input_ids"]
    eos = {tokenizer.eos_token_id}

    out, committed = speculative_greedy(target, draft, prompt, args.max_new_tokens, eos)
    print(tokenizer.decode(out))
    print(
        f"\n{len(out)} tokens in {len(committed)} cycles, "
        f"{len(out) / max(len(committed), 1):.2f} tokens per cycle"
    )
    if args.check:
        reference = plain_greedy(target, prompt, args.max_new_tokens, eos)
        print("identical to plain greedy:", reference == out)


if __name__ == "__main__":
    main()
