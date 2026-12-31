# LFM3 DFlash2 speculative decoding

[LFM3-1.7B-DFlash2](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2) is Liquid AI's
block drafter for LFM3-1.7B. From the target's hidden states after layers 2, 6, 10, 18
and 22, it proposes 15 tokens in one forward pass: a block of `[anchor, <|pad|> x 15]`
goes through five attention layers, the target's LM head gives 16 candidates per
position, and a low-rank candidate selector scores which candidate follows which.

The architecture is the DFlash2 drafter already in
`examples/models/muse-glimmer/model/` (`DFlashDraftModel`, `DFlashGroupedConv`,
`CandidateSelector`). This directory only adapts LiquidAI's checkpoints to it and runs
the drafter against ExecuTorch's LFM3 `Transformer`.

## Loading the drafter

`convert_draft.py` maps the published checkpoint onto `DFlashDraftModel`:

- Renames `self_attn.out_proj` to `o_proj`, `q_layernorm`/`k_layernorm` to
  `q_norm`/`k_norm`, and `mlp.w1`/`w3`/`w2` to `gate_proj`/`up_proj`/`down_proj`.
- Reorders the rows of `q_proj`/`k_proj` and the `q_norm`/`k_norm` weights in every
  head from interleaved RoPE pairs (`rope_is_neox_style: false`) to the half-split
  layout `rotate_half` uses. Query and key get the same permutation, so attention
  scores are unchanged.
- Sets the mask token to `<|pad|>` (124893).

The drafter shares the target's token embeddings and LM head, which are not part
of its checkpoint.

## Eager reference

`speculate.py` runs greedy speculative decoding with chain verification: the
drafter proposes a block, the target checks it in one forward pass, and the longest
matching prefix plus the target's next token is kept. The target recomputes the
whole sequence every cycle, without a KV or convolution cache, so the output must
equal plain greedy decoding token for token. It measures acceptance, not speed.

```bash
python -m executorch.examples.models.lfm3.dflash2.speculate \
  --prompt "Write a Python function that returns the n-th Fibonacci number." \
  --max-new-tokens 128 --check
```

`--check` also runs plain greedy decoding and prints whether the two match.

On an M4 Pro (FP32), 128 tokens on the prompt above took 25 cycles (5.12 tokens
per cycle) and matched plain greedy. Over four prompts (code, math, an explanation
and a summary, 256 tokens each, block size 16) the mean was 4.29 tokens per cycle,
from 2.46 on the explanation to 7.28 on the math prompt. Liquid reports about 5.9
with tree verification, which this example does not do yet.

## Tests

```bash
python -m pytest examples/models/lfm3/dflash2/test_dflash2.py
```

The tests use a tiny random LFM3 target and drafter, so they run without
downloading weights. They check that every drafter parameter loads, that the RoPE
reordering preserves attention scores, and that speculative decoding equals plain
greedy decoding with random drafts, partly correct drafts and an early EOS.
