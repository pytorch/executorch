# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export a tiny seeded Muse Glimmer with export_hf_llm and check the GGML LLM
runner's greedy tokens against eager Hugging Face, on the CPU or the GPU the
runner links; the engine refuses --device gpu without one. The package takes at
most EXPORT_STEP tokens a call while the runner's cache holds MAX_SEQ_LENGTH,
so each sliding layer's ring of window + EXPORT_STEP - 1 rows wraps."""

import argparse
import base64
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

MAX_SEQ_LENGTH = 48
EXPORT_STEP = 7
MAX_NEW_TOKENS = 8
BOS_ID = 256
# Smallest eager top-2 logit gap the fixture accepts, to keep GPU kernel
# rounding away from greedy ties.
MIN_MARGIN = 1e-2
PROMPTS = ("abc", "the quick brown fox")
# Its eager top-2 gaps are at least 0.03.
SEED = 8


def tiny_model() -> MuseGlimmerForConditionalGeneration:
    config = MuseGlimmerConfig(
        text_config={
            "vocab_size": 512,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            # GGML's GPU flash attention has no kernel for smaller heads.
            "head_dim": 64,
            "sliding_window": 3,
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
            "layer_rope_theta": [10000.0] * 3 + [0],
            "bos_token_id": BOS_ID,
            "eos_token_id": BOS_ID + 1,
            # Wider than the default init, so greedy tokens win by clear gaps.
            "initializer_range": 0.5,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
        },
        projector_hidden_size=32,
        out_hidden_size=32,
    )
    config._attn_implementation = "sdpa"
    model = MuseGlimmerForConditionalGeneration(config).eval()
    # Distinct norms, so that a GGUF loader mixing up norm slots changes tokens.
    for name, param in model.model.language_model.named_parameters():
        if name.endswith("norm.weight"):
            param.data.uniform_(-0.5, 0.5)
    return model


def eager_tokens(model: MuseGlimmerForConditionalGeneration, prompt: str) -> list[int]:
    """Greedy tokens, recomputing the whole prefix for each one."""
    tokens = [BOS_ID, *prompt.encode()]
    generated = []
    for step in range(MAX_NEW_TOKENS):
        logits = model(input_ids=torch.tensor([tokens]), use_cache=False).logits
        top = logits[0, -1].topk(2)
        gap = float(top.values[0] - top.values[1])
        if gap < MIN_MARGIN:
            raise AssertionError(
                f"{prompt!r} step {step}: eager top-2 gap {gap:.3g} < "
                f"{MIN_MARGIN}; reseed the fixture"
            )
        generated.append(int(top.indices[0]))
        tokens.append(generated[-1])
    return generated


# GGML_SCHED_DEBUG=2 prints each graph split's backend and each node's.
SCHED_SPLIT = re.compile(r"^## SPLIT #\d+: (\S+) ", re.MULTILINE)
SCHED_NODE = re.compile(
    r"^node #\s*\d+ \(\s*([^)]*)\): +(\S+) \([^)]*\) \[\s*(\S+)", re.MULTILINE
)
SCHED_LINE = re.compile(r"^(## SPLIT #|node #)")


def check_gpu_placement(log: str) -> None:
    splits = SCHED_SPLIT.findall(log)
    if not splits:
        raise AssertionError("The runner printed no ggml scheduler splits")
    on_cpu = sorted(
        {
            f"{op} {name}"
            for op, name, backend in SCHED_NODE.findall(log)
            if backend == "CPU"
        }
    )
    if "CPU" in splits or on_cpu:
        raise AssertionError(f"ggml ran graph nodes on the CPU: {on_cpu}")


def run_tokens(
    runner: Path,
    device: str,
    package: Path,
    tokenizer: Path,
    prompt: str,
    eos_id: int,
) -> list[int]:
    env = dict(os.environ)
    if device == "gpu":
        env["GGML_SCHED_DEBUG"] = "2"
    result = subprocess.run(
        [
            str(runner.resolve()),
            f"--device={device}",
            "--cpu_threads=4",
            f"--package={package}",
            f"--tokenizer={tokenizer}",
            f"--prompt={prompt}",
            f"--eos_ids={eos_id}",
            f"--max_new_tokens={MAX_NEW_TOKENS}",
            f"--max_seq_length={MAX_SEQ_LENGTH}",
            "--print_token_ids",
        ],
        env=env,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=300,
    )
    output = result.stdout + result.stderr
    for line in output.splitlines():
        if not SCHED_LINE.match(line):
            print(line)
    result.check_returncode()
    if device == "gpu":
        check_gpu_placement(output)
    match = re.search(r"^token_ids: ([0-9,]+)$", result.stdout, re.MULTILINE)
    if match is None:
        raise AssertionError("Runner did not report generated token IDs")
    return [int(token) for token in match[1].split(",")]


def export(root: Path) -> Path:
    package = root / "muse_glimmer.ptn"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "executorch.backends.native.examples.hf_llm.export_hf_llm",
            f"--model={root / 'model'}",
            "--offgraph_cache",
            f"--max_seq_length={EXPORT_STEP + 1}",
            f"--output={package}",
        ],
        check=True,
        timeout=600,
    )
    return package


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)

    torch.manual_seed(SEED)
    model = tiny_model()
    # An ID the model cannot generate, so every run makes MAX_NEW_TOKENS.
    eos_id = model.config.text_config.vocab_size
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        model.save_pretrained(root / "model")
        # The byte vocabulary puts BOS at 256, followed by 255 specials.
        tokenizer = root / "tokenizer.model"
        tokenizer.write_text(
            "".join(
                f"{base64.b64encode(bytes([i])).decode()} {i}\n" for i in range(256)
            )
        )
        package = export(root)
        for prompt in PROMPTS:
            expected = eager_tokens(model, prompt)
            actual = run_tokens(
                args.runner, args.device, package, tokenizer, prompt, eos_id
            )
            if actual != expected:
                raise AssertionError(f"{prompt!r}: tokens {actual} != eager {expected}")
            print(f"HF {prompt!r} on {args.device}: matched eager")


if __name__ == "__main__":
    main()
