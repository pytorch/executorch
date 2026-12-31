# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pick the tokens a reduced-vocabulary drafter may propose.

Keeps the tokenizer's added tokens (plain text has none, but every answer ends
with one) and the most frequent tokens in some text files, ``--size`` in all.
When the text has fewer distinct tokens, the lowest unseen ids fill the rest;
these are a poor guess, so use enough text to avoid them. Text close to what
the model will generate works best, e.g. its own outputs on representative
prompts.

    python -m executorch.examples.models.lfm3.dflash2.build_draft_vocab \\
        --size 32768 --output draft_vocab.json samples/*.txt
"""

import argparse
import json
from collections import Counter
from itertools import islice
from pathlib import Path
from typing import Iterable, Sequence

import torch


def build_draft_vocab(
    token_ids: Iterable[Sequence[int]],
    vocab_size: int,
    size: int,
    always: Iterable[int] = (),
) -> list[int]:
    if not 0 < size <= vocab_size:
        raise ValueError(f"size must be in [1, {vocab_size}]")
    chosen = sorted(set(always))
    if len(chosen) > size:
        raise ValueError(f"size is smaller than the {len(chosen)} tokens to keep")
    seen = set(chosen)
    counts = Counter()
    for ids in token_ids:
        counts.update(ids)
    frequent = (i for i, _ in counts.most_common() if i < vocab_size and i not in seen)
    chosen += islice(frequent, size - len(chosen))
    seen = set(chosen)
    filler = (i for i in range(vocab_size) if i not in seen)
    chosen += [next(filler) for _ in range(size - len(chosen))]
    return sorted(chosen)


def load_draft_vocab(path: str) -> torch.Tensor:
    return torch.tensor(json.loads(Path(path).read_text()), dtype=torch.long)


def main() -> None:
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("texts", nargs="+", help="Text files to count tokens in")
    parser.add_argument("--tokenizer", default="LiquidAI/LFM3-1.7B")
    parser.add_argument("--size", type=int, default=32768)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    texts = [Path(path).read_text() for path in args.texts]
    ids = [tokenizer.encode(text, add_special_tokens=False) for text in texts]
    added = tokenizer.get_added_vocab().values()
    vocab = build_draft_vocab(ids, len(tokenizer), args.size, always=added)
    counted = sum(len(x) for x in ids)
    distinct = len({i for x in ids for i in x})
    Path(args.output).write_text(json.dumps(vocab))
    print(
        f"{counted} tokens, {distinct} distinct; saved {len(vocab)} ids to {args.output}"
    )


if __name__ == "__main__":
    main()
