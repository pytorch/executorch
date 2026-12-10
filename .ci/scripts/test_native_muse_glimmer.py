# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export a tiny seeded Muse Glimmer with export_hf_llm, from its Hugging Face
weights and from a Q8_0 GGUF of them, and check the GGML LLM runner's greedy
tokens against eager Hugging Face, on the CPU or the GPU the runner links; the
engine refuses --device gpu without one. Packages take at most
EXPORT_STEP tokens a call while the runner's cache holds MAX_SEQ_LENGTH, so
each sliding layer's ring of window + EXPORT_STEP - 1 rows wraps."""

import argparse
import base64
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import gguf
import torch
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

MAX_SEQ_LENGTH = 48
EXPORT_STEP = 7
MAX_NEW_TOKENS = 8
BOS_ID = 256
# Smallest eager top-2 logit gap the fixture accepts, to keep GPU kernel
# rounding away from greedy ties.
MIN_MARGIN = 1e-2
# ggml quantizes the activations of quantized matmuls, so on near-ties its default
# path may pick eager's runner-up; each token must be within this of the best.
QUANT_TOLERANCE = 0.05
PROMPTS = ("abc", "the quick brown fox")
# A Q8_0 package is about a quarter of the float one; a float fallback is not.
MAX_Q8_0_SIZE_RATIO = 0.5
# Its eager top-2 gaps are at least 0.03 in float and 0.016 after Q8_0.
SEED = 8
# GGUF names of the text decoder's weights, as the GGUF converter writes them.
GGUF_TOP = {
    "model.language_model.embed_tokens": "token_embd",
    "model.language_model.norm": "output_norm",
    "lm_head": "output",
}
GGUF_BLOCK = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "self_attn.gate_proj": "attn_gate",
    "input_layernorm": "attn_norm",
    "post_attention_layernorm": "post_attention_norm",
    "pre_feedforward_layernorm": "ffn_norm",
    "post_feedforward_layernorm": "post_ffw_norm",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}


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


def gguf_names(layers: int) -> dict[str, str]:
    names = {f"{h}.weight": f"{g}.weight" for h, g in GGUF_TOP.items()}
    for i in range(layers):
        for h, g in GGUF_BLOCK.items():
            names[f"model.language_model.layers.{i}.{h}.weight"] = f"blk.{i}.{g}.weight"
    return names


def write_q8_0_gguf(model: MuseGlimmerForConditionalGeneration, path: Path) -> None:
    """Writes the text decoder with Q8_0 matrices, Q/K rows in the GGUF
    converter's interleaved-RoPE order, decoder layer norms offset by 1 and the
    query scale as the Q norm."""
    config = model.config.text_config
    heads = {
        "q_proj": config.num_attention_heads,
        "k_proj": config.num_key_value_heads,
    }
    q8_0 = gguf.GGMLQuantizationType.Q8_0
    writer = gguf.GGUFWriter(str(path), "muse-glimmer")
    params = dict(model.named_parameters())
    for fqn, name in gguf_names(config.num_hidden_layers).items():
        value = params[fqn].detach()
        rows = heads.get(fqn.rsplit(".", 2)[-2])
        if rows:
            value = (
                value.reshape(rows, 2, value.shape[0] // rows // 2, -1)
                .swapaxes(1, 2)
                .reshape(value.shape)
            )
        if fqn.endswith("layernorm.weight"):
            value = value + 1
        if value.dim() == 1:
            writer.add_tensor(name, value.numpy())
        else:
            blocks = gguf.quants.quantize(value.numpy(), q8_0)
            writer.add_tensor(name, blocks, raw_dtype=q8_0)
    for i in range(config.num_hidden_layers):
        query_scale = torch.full((config.head_dim,), config.qk_scale_factor)
        writer.add_tensor(f"blk.{i}.attn_q_norm.weight", query_scale.numpy())
        writer.add_tensor(
            f"blk.{i}.attn_k_norm.weight", torch.ones(config.head_dim).numpy()
        )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def round_to_q8_0(model: MuseGlimmerForConditionalGeneration) -> None:
    """Rounds the GGUF's matrices in the model as Q8_0 does, for eager."""
    q8_0 = gguf.GGMLQuantizationType.Q8_0
    params = dict(model.named_parameters())
    for fqn in gguf_names(model.config.text_config.num_hidden_layers):
        param = params[fqn]
        if param.dim() == 2:
            blocks = gguf.quants.quantize(param.detach().numpy(), q8_0)
            param.copy_(torch.from_numpy(gguf.quants.dequantize(blocks, q8_0)))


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


def eager_deficits(
    model: MuseGlimmerForConditionalGeneration, prompt: str, generated: list[int]
) -> list[float]:
    """How far each token's eager logit is below the best, eager following them."""
    tokens = [BOS_ID, *prompt.encode()]
    deficits = []
    for token in generated:
        logits = model(input_ids=torch.tensor([tokens]), use_cache=False).logits
        deficits.append(float(logits[0, -1].max() - logits[0, -1, token]))
        tokens.append(token)
    return deficits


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
    *flags: str,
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
            *flags,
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


def export(root: Path, *flags: str) -> Path:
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
            *flags,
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

    sizes = {}
    for quantized in (False, True):
        source = "GGUF" if quantized else "HF"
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
            if quantized:
                write_q8_0_gguf(model, root / "model.gguf")
                round_to_q8_0(model)
                package = export(root, f"--gguf={root / 'model.gguf'}")
            else:
                package = export(root)
            sizes[source] = package.stat().st_size
            for prompt in PROMPTS:
                expected = eager_tokens(model, prompt)
                run = [args.runner, args.device, package, tokenizer, prompt, eos_id]
                # GGML quantizes the activations of quantized matmuls; its
                # testing option runs them in F32, as eager does.
                actual = run_tokens(
                    *run,
                    *(["--dequantize_weight_only_for_testing"] if quantized else []),
                )
                if actual != expected:
                    raise AssertionError(
                        f"{prompt!r}: tokens {actual} != eager {expected}"
                    )
                if quantized:
                    default = run_tokens(*run)
                    deficit = max(eager_deficits(model, prompt, default), default=0)
                    if len(default) != MAX_NEW_TOKENS or deficit > QUANT_TOLERANCE:
                        raise AssertionError(
                            f"{prompt!r}: default ggml tokens {default} trail eager's "
                            f"best logit by up to {deficit:.3g}"
                        )
                    print(f"{source} {prompt!r} default path: within {deficit:.3g}")
                print(f"{source} {prompt!r} on {args.device}: matched eager")
    ratio = sizes["GGUF"] / sizes["HF"]
    if ratio > MAX_Q8_0_SIZE_RATIO:
        raise AssertionError(
            f"GGUF package is {ratio:.2f} of the float one's size; Q8_0 "
            f"weights should keep it under {MAX_Q8_0_SIZE_RATIO}"
        )
    print(f"GGUF package size: {ratio:.2f} of the float package")


if __name__ == "__main__":
    main()
