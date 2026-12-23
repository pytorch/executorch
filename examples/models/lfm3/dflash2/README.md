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

## Export to MLX

`export_mlx.py` writes one program with two methods, both fully delegated to MLX:

- `target(tokens [1, S], input_pos [1]) -> (argmax [1, S], taps [1, S, 10240])`
  runs prefill chunks, plain decoding and block verification. It returns each
  position's greedy token and the residual stream after the five tap layers.
- `draft(anchor [1], new_taps [1, n, 10240], input_pos [1]) -> tokens [block - 1]`
  proposes a block. The drafter caches its context, so each committed position's
  taps are sent once.

Rejected tokens need no rollback call. Attention KV caches already roll back by
position: the next call starts at the first rejected position and overwrites it.
`target.RewindableShortConv` gives LFM3's short convolutions the same property: it
keeps its inputs in a small ring indexed by absolute position and reads the state
for a call starting at `p` from positions `p - 6` to `p - 1`, which always hold
accepted tokens.

```bash
python -m executorch.examples.models.lfm3.dflash2.export_mlx \
  --output lfm3_dflash2_mlx.pte
python -m executorch.examples.models.lfm3.dflash2.run \
  --model lfm3_dflash2_mlx.pte \
  --prompt "Write a Python function that returns the n-th Fibonacci number."
```

The export quantizes the target, the drafter and the shared embeddings and LM
head to 4 bits (group size 64) with bf16 activations. `run.py` runs plain greedy
and speculative decoding with the same program and prints both speeds.

On an Apple M4 Pro, 256 tokens per prompt (plain decoding about 163 tok/s):

| Prompt | Block 8: tokens/cycle | Block 8: speedup | Block 16: tokens/cycle | Block 16: speedup |
|---|---|---|---|---|
| Code | 4.13 | 1.90x | 4.49 | 1.29x |
| Math | 5.69 | 2.66x | 6.74 | 1.94x |
| Explanation | 2.25 | 1.06x | 2.31 | 0.67x |
| Summary | 2.98 | 1.39x | 2.75 | 0.80x |

The prompts: "Write a Python function that returns the n-th Fibonacci number
iteratively, with a docstring.", "A train travels 180 km in 2.5 hours. What is its
average speed in km/h? Show your steps.", "Explain in a short paragraph how a
refrigerator keeps food cold." and "Summarize the plot of Romeo and Juliet in four
sentences."

Block 16 accepts more tokens per cycle but loses overall: on this machine a
target call takes about 6 ms for one token, 8.4 ms for 2 to 8 tokens and 13 ms
for 9 to 16, and the drafter takes 4.4 ms at block 8 and 7.2 ms at block 16. The
export defaults to `--block-size 8`.

With 4-bit weights and bf16 activations, verifying 8 tokens at once does not
round exactly like decoding them one at a time, so outputs can differ from plain
decoding at near ties (here on all four prompts at block 8, and on two at block
16).
An unquantized fp32 export (`--qlinear none --dtype fp32`) matched plain decoding
token for token on every prompt tried.

## Reduced draft vocabulary

The drafter scores each position against LFM3's full LM head, a large part of its
cost. `--draft-vocab` gives it a head over a subset of tokens instead: it can only
propose those, and verification is unchanged, so a target token outside the set
just ends the accepted run early.

`build_draft_vocab.py` keeps the tokenizer's added tokens and the most frequent
tokens in some text. Text close to what the model will write works best. Use
plenty: if it has fewer distinct tokens than the list, the lowest unseen ids fill
the rest, and they are a poor guess.

```bash
python -m executorch.examples.models.lfm3.dflash2.build_draft_vocab \
  --size 32768 --output draft_vocab.json samples/*.txt
python -m executorch.examples.models.lfm3.dflash2.export_mlx \
  --draft-vocab draft_vocab.json --output lfm3_dflash2_mlx_v32k.pte
```

The numbers below use 32,768 tokens counted from 32M tokens of chat, math and code
answers (the test split of `HuggingFaceTB/smoltalk`) and LFM3's own answers to 820
generated prompts (none of the four above), counted ten times. On the same M4 Pro
at block 8:

| Prompt | Full vocabulary: tokens/cycle | Speedup | 32k vocabulary: tokens/cycle | Speedup |
|---|---|---|---|---|
| Code | 4.13 | 1.93x | 4.13 | 2.20x |
| Math | 5.69 | 2.69x | 5.69 | 2.97x |
| Explanation | 2.25 | 1.07x | 2.23 | 1.18x |
| Summary | 2.98 | 1.37x | 2.72 | 1.42x |

On an iPhone 17 Pro with the same list, the drafter drops from 9.4 ms to 5.5 ms per
block and speculative decoding goes from 1.55x to 1.80x (96 to 113 tok/s).

The text matters more than the size. A 32k list from only 237k tokens missed 3.8%
of the tokens in answers to 50 other prompts, this one 1.0%. Text the list does not
cover (other languages, other domains) accepts fewer tokens.

## Tree verification

The chain checks one drafted continuation. `--tree-nodes N` checks a tree of the N
likeliest drafted tokens in one target call instead, so a wrong first choice does
not end the run when the drafter's second choice was right:

```bash
python -m executorch.examples.models.lfm3.dflash2.export_mlx \
  --block-size 16 --tree-nodes 15 --draft-vocab draft_vocab.json \
  --output lfm3_dflash2_mlx_tree15.pte
```

`run.py` and the C++ runner detect a tree program and need no extra flags. In
`tree.py`, each row attends to and convolves only its own ancestors, and the next
call first moves the accepted path's cache rows into place.

Whether it pays off depends on how much a 16-token target call costs over an
8-token one. On an iPhone 17 Pro (A19 Pro), with MLX's matrix-unit (NAX) kernels,
they cost about the same (18.7 and 18.2 ms) and the tree wins. On an M4 Pro they
do not, and the chain wins. Decoding speed in tok/s, both with the 32k vocabulary:

| Prompt | iPhone 17 Pro: chain, block 8 | 15-node tree | M4 Pro: chain, block 8 | 15-node tree |
|---|---|---|---|---|
| Code | 140 | 240 | 335 | 295 |
| Math | 213 | 243 | 460 | 345 |
| Explanation | 83 | 98 | 187 | 152 |
| Summary | 81 | 95 | 222 | 155 |

Plain decoding is slower in a tree program (54 against 63 tok/s on the iPhone), as
every call takes the tree inputs. The default stays the chain. An fp32 tree export
matched plain decoding token for token on all four prompts.

## C++ runner

`runner/` has the same decoding loop in C++, on the `Module` API. Build
ExecuTorch with the MLX backend and the LLM runner extension, then the runner:

```bash
cmake --preset mlx-release \
  -DEXECUTORCH_BUILD_EXTENSION_LLM_RUNNER=ON -DEXECUTORCH_BUILD_EXTENSION_LLM=ON
cmake --build cmake-out -j --target install
cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_FIND_ROOT_PATH=$PWD/cmake-out \
  -DCMAKE_PREFIX_PATH=$PWD/cmake-out \
  -S examples/models/lfm3/dflash2/runner \
  -B cmake-out/examples/models/lfm3/dflash2/runner
cmake --build cmake-out/examples/models/lfm3/dflash2/runner -j

cmake-out/examples/models/lfm3/dflash2/runner/lfm3_dflash2_runner \
  --model_path=lfm3_dflash2_mlx.pte --tokenizer_path=tokenizer.json \
  --prompt="Explain how a refrigerator works." --compare
```

`--compare` also runs plain greedy decoding and prints the speedup. The runner
applies the LFM3 chat template and starts every call from an empty cache.

On an iPhone 16 Pro (A18 Pro), the MLX 4-bit program at block 8, linked into an
iOS app with the runner, decodes 256 tokens at 43.3 tok/s plain and 74.1 tok/s
speculative over the four prompts above (1.71x; code 1.91x, math 3.03x,
explanation 1.19x, summary 1.55x).

## Tests

```bash
python -m pytest examples/models/lfm3/dflash2/test_dflash2.py \
  examples/models/lfm3/dflash2/test_tree.py
```

The tests use a tiny random LFM3 target and drafter, so they run without
downloading weights. They check that every drafter parameter loads, that the RoPE
reordering preserves attention scores, and that speculative decoding equals plain
greedy decoding with random drafts, partly correct drafts and an early EOS. With
KV caches and `RewindableShortConv`, they check that plain and speculative decoding
match the uncached model, including a rollback after every possible number of
accepted tokens, and that the exported drafter method proposes the same tokens as
the eager reference.
