#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Analyze ETDump profiling data from ExecuTorch LLM (llama_main) runs.

Supports both Vulkan and XNNPACK backends. Generates operator-by-operator
profiling reports with cross-backend comparison.

Usage:
    python analyze_llm_etdump.py --config config.json --output report.txt

Config JSON format:
    {
        "models": [
            {
                "label": "Llama3.2-1B Vulkan g32",
                "short": "Llama1B-Vulkan",
                "etdump": "/path/to/etdump.etdump",
                "backend": "vulkan",
                "prefill_toks": 873.72,
                "decode_toks": 54.92,
                "prompt_tokens": 256,
                "generated_tokens": 256
            }
        ],
        "decode_steps": 256,
        "has_warmup": false
    }

Or use directly from Python:
    from analyze_llm_etdump import extract_vulkan_profile, extract_xnnpack_profile

Requirements:
    - ExecuTorch devtools: `from executorch.devtools import Inspector`
    - ETDump files collected with `--etdump_path` flag on llama_main
    - llama_main must be built with `-DEXECUTORCH_ENABLE_EVENT_TRACER=ON`

Notes:
    - ALWAYS run llama_main WITHOUT --warmup when collecting ETDump for analysis.
      Using --warmup=1 doubles the raw entries in the ETDump, producing incorrect
      per-step timings. If warmup data is present, set "has_warmup": true in config.
    - DELEGATE_CALL is always excluded from XNNPACK totals (it's the outer wrapper
      that would double-count all individual XNNPACK ops).
"""

import argparse
import json
import warnings
from collections import defaultdict

warnings.filterwarnings("ignore")

from executorch.devtools import Inspector

# ── Events to skip in kernel tables ──────────────────────────────────────────

VULKAN_SKIP_EVENTS = {
    "Method::execute",
    "DELEGATE_CALL",
    "ETVK_EXECUTE",
    "ETVK_COMPUTE_GRAPH_EXECUTE",
    "ETVK_COPY_INPUTS",
    "ETVK_COPY_OUTPUTS",
    "ETVK_RESIZE",
}

VULKAN_OVERHEAD_EVENTS = [
    "ETVK_COPY_INPUTS",
    "ETVK_RESIZE",
    "ETVK_COMPUTE_GRAPH_EXECUTE",
    "ETVK_COPY_OUTPUTS",
    "ETVK_EXECUTE",
]

XNNPACK_SKIP_EVENTS = {
    "OPERATOR_CALL",
    "Method::execute",
    "DELEGATE_CALL",
}


# ── Operator categorization ──────────────────────────────────────────────────


def categorize_vulkan_kernel(name: str) -> str:
    if name == "ETVK_BARRIER":
        return "Barrier"
    n = name.lower()
    if "linear_dq8ca_q4gsw" in n or "linear_dq8ca_q8csw" in n:
        return "Linear (FC/GEMM)"
    if "sdpa_kv_cache_update" in n:
        return "KV cache"
    if name.startswith("sdpa_"):
        return "SDPA (attention)"
    if "choose_qparams_per_row" in n or "quantize_and_pack" in n:
        return "Dynamic quantization"
    if any(x in n for x in ("binary_mul", "binary_add", "sigmoid")):
        return "Elementwise"
    if "mean_per_row" in n or "rsqrt" in n:
        return "RMSNorm"
    if "rotary_embedding" in n:
        return "Rotary embedding"
    if "embedding_q4gsw" in n or "embedding_q8csw" in n:
        return "Embedding"
    if any(
        n.startswith(x)
        for x in (
            "view",
            "clone",
            "buffer_to_nchw",
            "nchw_to_buffer",
            "nchw_to_image",
            "select_",
            "slice_",
        )
    ):
        return "Data movement"
    return "Other"


def categorize_xnnpack_op(name: str) -> str:
    n = name.lower()
    if "fully connected" in n:
        return "Linear (FC/GEMM)"
    if "llama::custom_sdpa" in n:
        return "SDPA (attention)"
    if "llama::update_cache" in n:
        return "KV cache"
    if any(x in n for x in ("multiply", "add (", "sigmoid", "subtract", "square")):
        return "Elementwise"
    if "native_call_mean" in n or "reciprocal square root" in n:
        return "RMSNorm"
    if "native_call_embedding_4bit" in n:
        return "Embedding"
    if any(
        x in n
        for x in (
            "copy",
            "native_call_slice_copy",
            "native_call_unsqueeze_copy",
            "native_call_squeeze_copy",
            "native_call_select_copy",
        )
    ):
        return "Data movement"
    return "Other"


# ── Kernel name extraction ───────────────────────────────────────────────────


def extract_kernel_name(event_name: str) -> str:
    if not event_name.startswith("{"):
        return event_name
    try:
        data = json.loads(event_name)
        return data.get("kernel_name", event_name)
    except Exception:
        return event_name


# ── Profile extraction ───────────────────────────────────────────────────────


def extract_vulkan_profile(  # noqa: C901
    etdump_path: str,
    decode_steps: int = 256,
    has_warmup: bool = False,
) -> dict:
    """
    Extract prefill and decode operator profiles from a Vulkan ETDump.

    Block structure (no warmup):
        Block 2 = prefill (raw_len=1)
        Block 3 = decode (raw_len=decode_steps)

    Block structure (with warmup):
        Block 2 = prefill (raw_len=2: [warmup, actual])
        Block 3 = decode (raw_len=2*decode_steps: [warmup..., actual...])
    """
    insp = Inspector(etdump_path=etdump_path)

    prefill_block = insp.event_blocks[2]
    decode_block = insp.event_blocks[3]

    # Determine prefill index and decode slice
    if has_warmup:
        prefill_idx = 1  # raw[1] = actual prefill
        # decode raw has 2*decode_steps entries; second half is actual

        def decode_slice(raw):
            return raw[len(raw) // 2 :]

    else:
        prefill_idx = 0

        def decode_slice(raw):
            return raw

    # Prefill kernels
    prefill_kernels = {}
    prefill_compute_ms = 0.0
    prefill_overhead = {k: 0.0 for k in VULKAN_OVERHEAD_EVENTS}

    for ev in prefill_block.events:
        raw = ev.perf_data.raw
        if not raw:
            continue
        name = ev.name

        if name in VULKAN_OVERHEAD_EVENTS:
            prefill_overhead[name] = raw[prefill_idx] if len(raw) > prefill_idx else 0.0
            if name == "ETVK_COMPUTE_GRAPH_EXECUTE":
                prefill_compute_ms = raw[prefill_idx]
        if name in VULKAN_SKIP_EVENTS:
            continue

        kernel_name = extract_kernel_name(name)
        val = raw[prefill_idx] if len(raw) > prefill_idx else raw[0]

        if kernel_name not in prefill_kernels:
            prefill_kernels[kernel_name] = {"total_ms": 0.0, "count": 0}
        prefill_kernels[kernel_name]["total_ms"] += val
        prefill_kernels[kernel_name]["count"] += 1

    # Decode kernels
    decode_kernels = {}
    decode_compute_ms = 0.0
    decode_overhead_total = {k: 0.0 for k in VULKAN_OVERHEAD_EVENTS}

    for ev in decode_block.events:
        raw = ev.perf_data.raw
        if not raw:
            continue
        name = ev.name
        actual = decode_slice(raw)

        if name in VULKAN_OVERHEAD_EVENTS:
            decode_overhead_total[name] = sum(actual)
            if name == "ETVK_COMPUTE_GRAPH_EXECUTE":
                decode_compute_ms = sum(actual)
        if name in VULKAN_SKIP_EVENTS:
            continue

        kernel_name = extract_kernel_name(name)

        if kernel_name not in decode_kernels:
            decode_kernels[kernel_name] = {"total_ms": 0.0, "count": 0}
        decode_kernels[kernel_name]["total_ms"] += sum(actual)
        decode_kernels[kernel_name]["count"] += len(actual)

    return {
        "prefill": prefill_kernels,
        "decode": decode_kernels,
        "prefill_compute_ms": prefill_compute_ms,
        "prefill_overhead": prefill_overhead,
        "decode_compute_ms": decode_compute_ms,
        "decode_overhead_total": decode_overhead_total,
        "decode_compute_ms_per_step": decode_compute_ms / decode_steps,
        "decode_steps": decode_steps,
    }


def extract_xnnpack_profile(
    etdump_path: str,
    decode_steps: int = 256,
    has_warmup: bool = False,
) -> dict:
    """
    Extract operator profiles from an XNNPACK ETDump.

    Block structure (no warmup):
        Block 2 = all forward passes (raw_len = 1 + decode_steps)
            raw[0] = prefill, raw[1:] = decode steps

    Block structure (with warmup):
        Block 2 = all forward passes (raw_len = 2 + 2*decode_steps)
            raw[0] = warmup prefill, raw[1] = actual prefill
            raw[2:2+decode_steps] = warmup decode
            raw[2+decode_steps:] = actual decode
    """
    insp = Inspector(etdump_path=etdump_path)
    op_block = insp.event_blocks[2]

    if has_warmup:
        prefill_idx = 1

        def decode_slice(raw):
            return raw[2 + decode_steps :] if len(raw) > 2 + decode_steps else raw[2:]

    else:
        prefill_idx = 0

        def decode_slice(raw):
            return raw[1:] if len(raw) > 1 else []

    prefill_kernels = {}
    decode_kernels = {}

    for ev in op_block.events:
        raw = ev.perf_data.raw
        if not raw or ev.name in XNNPACK_SKIP_EVENTS:
            continue
        name = ev.name

        prefill_val = raw[prefill_idx] if len(raw) > prefill_idx else 0.0
        decode_vals = decode_slice(raw)

        if name not in prefill_kernels:
            prefill_kernels[name] = {"total_ms": 0.0, "count": 0}
        prefill_kernels[name]["total_ms"] += prefill_val
        prefill_kernels[name]["count"] += 1

        if decode_vals:
            if name not in decode_kernels:
                decode_kernels[name] = {"total_ms": 0.0, "count": 0}
            decode_kernels[name]["total_ms"] += sum(decode_vals)
            decode_kernels[name]["count"] += len(decode_vals)

    prefill_total = sum(v["total_ms"] for v in prefill_kernels.values())
    decode_total = sum(v["total_ms"] for v in decode_kernels.values())

    return {
        "prefill": prefill_kernels,
        "decode": decode_kernels,
        "prefill_compute_ms": prefill_total,
        "decode_compute_ms": decode_total,
        "decode_compute_ms_per_step": (
            decode_total / decode_steps if decode_steps else 0
        ),
        "decode_steps": decode_steps,
    }


# ── Category aggregation ─────────────────────────────────────────────────────


def aggregate_by_category(kernel_dict: dict, backend: str) -> dict:
    cats = defaultdict(float)
    categorize = (
        categorize_vulkan_kernel if backend == "vulkan" else categorize_xnnpack_op
    )
    for name, kd in kernel_dict.items():
        cats[categorize(name)] += kd["total_ms"]
    return dict(cats)


# ── Report generation ─────────────────────────────────────────────────────────

CATEGORIES = [
    "Linear (FC/GEMM)",
    "SDPA (attention)",
    "KV cache",
    "Dynamic quantization",
    "Elementwise",
    "RMSNorm",
    "Rotary embedding",
    "Embedding",
    "Data movement",
    "Barrier",
    "Other",
]


def generate_grouped_decode_table(
    models_data: list[tuple[dict, dict]],
    decode_steps: int = 256,
) -> str:
    """Generate a grouped cross-backend decode comparison table."""
    lines = []

    all_shorts = [cfg["short"] for cfg, _ in models_data]
    model_map = {cfg["short"]: (cfg, prof) for cfg, prof in models_data}

    # Compute category totals
    cat_totals = {}
    grand_totals = {}
    for short in all_shorts:
        cfg, prof = model_map[short]
        ct = aggregate_by_category(prof["decode"], cfg["backend"])
        cat_totals[short] = ct
        grand_totals[short] = sum(ct.values())

    # Header
    col = 18
    hdr = f"{'Category':<30}"
    for s in all_shorts:
        hdr += f" | {s:>{col}}"
    lines.append(hdr)
    lines.append("-" * len(hdr))

    for cat in CATEGORIES:
        row = f"{cat:<30}"
        for short in all_shorts:
            t = cat_totals[short].get(cat, 0.0)
            grand = grand_totals[short]
            if t > 0:
                per_step = t / decode_steps
                pct = 100.0 * t / grand if grand else 0
                row += f" | {per_step:>{col - 7}.3f} ({pct:4.1f}%)"
            else:
                row += f" | {'—':>{col}}"
        lines.append(row)

    lines.append("-" * len(hdr))
    row = f"{'TOTAL (ms/step)':<30}"
    for short in all_shorts:
        per_step = grand_totals[short] / decode_steps
        row += f" | {per_step:>{col - 7}.3f} (100%)"
    lines.append(row)

    return "\n".join(lines)


def generate_per_kernel_table(
    models_data: list[tuple[dict, dict]],
    phase: str,
    decode_steps: int = 256,
) -> str:
    """Generate a per-kernel comparison table for a given phase (prefill/decode)."""
    lines = []
    all_shorts = [cfg["short"] for cfg, _ in models_data]
    model_map = {cfg["short"]: (cfg, prof) for cfg, prof in models_data}

    # Collect all kernel names
    all_kernels = set()
    for _, prof in models_data:
        all_kernels.update(prof[phase].keys())

    # Sort by total time across all models
    sorted_kernels = sorted(
        all_kernels,
        key=lambda k: sum(
            prof[phase].get(k, {}).get("total_ms", 0.0) for _, prof in models_data
        ),
        reverse=True,
    )

    # Compute totals
    totals = {}
    for short in all_shorts:
        _, prof = model_map[short]
        totals[short] = sum(v["total_ms"] for v in prof[phase].values())

    col = 20
    hdr = f"{'Kernel':<56}"
    for s in all_shorts:
        hdr += f" | {s:>{col}}"
    lines.append(hdr)

    for kernel in sorted_kernels:
        name = kernel if len(kernel) <= 56 else kernel[:53] + "..."
        row = f"{name:<56}"
        for short in all_shorts:
            _, prof = model_map[short]
            kd = prof[phase].get(kernel)
            if kd:
                t = kd["total_ms"]
                total = totals[short]
                pct = 100.0 * t / total if total else 0
                if phase == "decode":
                    per_step = t / decode_steps
                    row += f" | {per_step:>8.3f} ({pct:4.1f}%){' ':>4}"
                else:
                    row += f" | {t:>8.3f} ({pct:4.1f}%){' ':>4}"
            else:
                row += f" | {'—':>{col}}"
        lines.append(row)

    return "\n".join(lines)


# ── CLI ───────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Analyze ETDump LLM profiling data")
    parser.add_argument("--config", required=True, help="Config JSON file")
    parser.add_argument(
        "--output", default=None, help="Output report path (default: stdout)"
    )
    args = parser.parse_args()

    with open(args.config) as f:
        config = json.load(f)

    decode_steps = config.get("decode_steps", 256)
    has_warmup = config.get("has_warmup", False)

    models_data = []
    for model_cfg in config["models"]:
        print(f"Loading {model_cfg['short']}...")
        if model_cfg["backend"] == "vulkan":
            prof = extract_vulkan_profile(model_cfg["etdump"], decode_steps, has_warmup)
        else:
            prof = extract_xnnpack_profile(
                model_cfg["etdump"], decode_steps, has_warmup
            )
        models_data.append((model_cfg, prof))
        print(f"  Prefill: {prof['prefill_compute_ms']:.2f} ms")
        print(f"  Decode/step: {prof['decode_compute_ms_per_step']:.2f} ms")

    # Generate report sections
    sections = []
    sections.append("=" * 80)
    sections.append("LLM OPERATOR PROFILE COMPARISON")
    sections.append("=" * 80)
    sections.append("")

    # Performance summary
    sections.append("PERFORMANCE SUMMARY")
    sections.append("-" * 80)
    sections.append(
        f"{'Model':<26} {'Backend':<10} {'Prefill tok/s':>14} {'Decode tok/s':>14}"
    )
    sections.append("-" * 80)
    for cfg, _ in models_data:
        sections.append(
            f"{cfg['short']:<26} {cfg['backend']:<10} "
            f"{cfg.get('prefill_toks', 0):>14.2f} {cfg.get('decode_toks', 0):>14.2f}"
        )
    sections.append("")

    # Grouped decode comparison
    sections.append("GROUPED DECODE COMPARISON (ms/step)")
    sections.append("=" * 80)
    sections.append(generate_grouped_decode_table(models_data, decode_steps))
    sections.append("")

    # Per-kernel decode
    sections.append("PER-KERNEL DECODE BREAKDOWN (ms/step)")
    sections.append("=" * 80)
    sections.append(generate_per_kernel_table(models_data, "decode", decode_steps))
    sections.append("")

    # Per-kernel prefill
    sections.append("PER-KERNEL PREFILL BREAKDOWN (ms)")
    sections.append("=" * 80)
    sections.append(generate_per_kernel_table(models_data, "prefill", decode_steps))
    sections.append("")

    # Vulkan overhead
    vulkan_models = [(c, p) for c, p in models_data if c["backend"] == "vulkan"]
    if vulkan_models:
        sections.append("VULKAN DELEGATE OVERHEAD (per decode step)")
        sections.append("-" * 80)
        for ev_name in VULKAN_OVERHEAD_EVENTS:
            row = f"  {ev_name:<40}"
            for cfg, prof in vulkan_models:
                t = prof.get("decode_overhead_total", {}).get(ev_name, 0.0)
                per_step = t / decode_steps
                row += f"  {cfg['short']}: {per_step:.3f} ms"
            sections.append(row)
        sections.append("")

    report = "\n".join(sections)

    if args.output:
        with open(args.output, "w") as f:
            f.write(report)
        print(f"\nReport written to {args.output}")
    else:
        print(report)


if __name__ == "__main__":
    main()
