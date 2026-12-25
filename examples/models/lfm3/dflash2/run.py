# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run an exported LFM3 DFlash2 program from Python.

Runs plain greedy decoding and DFlash2 speculative decoding with the same
program, checks that they produce the same tokens, and prints decode speed.

    python -m executorch.examples.models.lfm3.dflash2.run \\
        --model lfm3_dflash2_mlx.pte \\
        --prompt "Write a Python function that returns the n-th Fibonacci number."
"""

import argparse
import time

from executorch.examples.models.lfm3.dflash2 import decode


class ProgramMethods:
    """The ``target`` and ``draft`` methods of a loaded program as callables."""

    def __init__(self, path: str):
        from executorch.runtime import Runtime, Verification

        program = Runtime.get().load_program(path, verification=Verification.Minimal)
        self._target = program.load_method("target")
        self._draft = program.load_method("draft")
        self.max_seq_len = self._constant(program, "get_max_seq_len")
        self.max_context_len = self._constant(program, "get_max_context_len")
        self.block_size = self._constant(program, "get_block_size")
        self.eos = {int(t) for t in program.load_method("get_eos_ids").execute([])}

    @staticmethod
    def _constant(program, name: str) -> int:
        return int(program.load_method(name).execute([])[0])

    def target(self, tokens, input_pos):
        out, taps = self._target.execute([tokens, input_pos])
        return out, taps

    def draft(self, anchor, new_taps, input_pos):
        return self._draft.execute([anchor, new_taps, input_pos])[0]


def main() -> None:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", default="LiquidAI/LFM3-1.7B")
    parser.add_argument("--prompt", action="append", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    methods = ProgramMethods(args.model)
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot_download(args.tokenizer, allow_patterns=["*.json"])
    )
    chunk = methods.max_seq_len

    for text in args.prompt:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
        )["input_ids"]
        decode.check_context(
            len(prompt),
            args.max_new_tokens,
            methods.block_size,
            methods.max_context_len,
        )
        decode.prefill(methods.target, prompt, chunk)  # warm-up
        start = time.perf_counter()
        decode.prefill(methods.target, prompt, chunk)
        prefill_s = time.perf_counter() - start

        start = time.perf_counter()
        plain = decode.plain_greedy(
            methods.target,
            prompt,
            args.max_new_tokens,
            methods.eos,
            chunk,
            methods.max_context_len,
        )
        plain_s = time.perf_counter() - start - prefill_s

        start = time.perf_counter()
        spec, committed = decode.speculative_greedy(
            methods.target,
            methods.draft,
            prompt,
            args.max_new_tokens,
            methods.eos,
            chunk,
            methods.max_context_len,
            methods.block_size,
        )
        spec_s = time.perf_counter() - start - prefill_s

        print(tokenizer.decode(spec))
        print(
            f"\nprompt {len(prompt)} tokens, prefill {prefill_s * 1000:.0f} ms\n"
            f"plain:       {len(plain)} tokens, {len(plain) / plain_s:.1f} tok/s\n"
            f"speculative: {len(spec)} tokens, {len(spec) / spec_s:.1f} tok/s, "
            f"{len(spec) / max(len(committed), 1):.2f} tokens per cycle\n"
            f"speedup {plain_s / spec_s * len(spec) / max(len(plain), 1):.2f}x, "
            f"identical: {plain == spec}\n"
        )
        if plain != spec:
            i = next(i for i, (a, b) in enumerate(zip(plain, spec)) if a != b)
            print(
                f"first difference at token {i}: "
                f"{tokenizer.decode(plain[max(0, i - 8):i + 4])!r} vs "
                f"{tokenizer.decode(spec[max(0, i - 8):i + 4])!r}"
            )


if __name__ == "__main__":
    main()
