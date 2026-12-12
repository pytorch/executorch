"""Branch-only gfx950 fused K-norm diagnostic (D256, outliers, seed 0).

Reproduce the production store and the test's unpinned Inductor norm, then
measure each eligible persistent reduction separately. Print bounded structured
observations only; keep the same report in a private temporary directory.
"""

import argparse
import contextlib
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock

import numpy as np
import torch

F32 = np.float32
D = 256
N = 1 << 14
KIND = "outliers"


# --------------------------------------------------------------- emulation --
def fused_order_sum(sq: np.ndarray) -> np.ndarray:
    """quant_kv._bf16_rms_norm's sum, operation for operation: element pairs
    (2m, 2m+1), then _add_pairs twice, then _add_halves down to one."""
    s = sq[:, 0::2] + sq[:, 1::2]
    s = s[:, 0::2] + s[:, 1::2]
    s = s[:, 0::2] + s[:, 1::2]
    while s.shape[1] > 1:
        h = s.shape[1] // 2
        s = s[:, :h] + s[:, h:]
    return s[:, 0]


def _combine(acc: np.ndarray, order: str) -> np.ndarray:
    """Reduce axis 1 (a power of two) to one: 'halves' = xor offsets largest
    first (Triton's shuffle butterfly), 'pairs' = smallest first (adjacent
    lanes first, as DPP quad/row steps do up to commutativity)."""
    while acc.shape[1] > 1:
        h = acc.shape[1] // 2
        if order == "halves":
            acc = acc[:, :h] + acc[:, h:]
        else:
            acc = acc[:, 0::2] + acc[:, 1::2]
    return acc[:, 0]


def layout_order_sum(sq, spt, lanes, warps, within, lane_order, warp_order):
    """Sum of a row of R elements reduced by a blocked layout along R: each
    thread holds `spt` contiguous elements per repetition, `lanes` threads and
    `warps` warps tile R, repetitions every spt*lanes*warps. Within a thread
    the registers (repetition-major) are combined 'seq' or 'tree'; then the
    lanes, then the warps' partials."""
    n, R = sq.shape
    tile = spt * lanes * warps
    if R % tile:
        raise ValueError(f"R={R} not a multiple of the tile {tile}")
    reps = R // tile
    # [n, rep, warp, lane, j] -> per thread registers ordered (rep, j)
    x = sq.reshape(n, reps, warps, lanes, spt).transpose(0, 2, 3, 1, 4)
    x = x.reshape(n, warps, lanes, reps * spt)
    if within in ("seq", "seq_fma"):
        acc = x[..., 0].copy()
        if within == "seq_fma":
            acc = acc * acc
        for i in range(1, x.shape[-1]):
            acc = fp32_fma_square_add(x[..., i], acc) if within == "seq_fma" else acc + x[..., i]
    else:
        acc = x
        while acc.shape[-1] > 1:
            if acc.shape[-1] % 2:
                raise ValueError("tree needs a power of two per thread")
            acc = acc[..., 0::2] + acc[..., 1::2]
        acc = acc[..., 0]
    per_warp = np.stack([_combine(acc[:, w], lane_order) for w in range(warps)], 1)
    return _combine(per_warp, warp_order)


BLOCKED = re.compile(
    r"#(\w+)\s*=\s*#(?:triton_gpu|ttg)\.blocked<\{sizePerThread = \[([\d, ]+)\], "
    r"threadsPerWarp = \[([\d, ]+)\], warpsPerCTA = \[([\d, ]+)\], order = \[([\d, ]+)\]"
)


def reduce_layouts(ttgir: str):
    """(layout name, sizePerThread, threadsPerWarp, warpsPerCTA, order, axis)
    of each tt.reduce operand."""
    layouts = {
        m.group(1): tuple(
            tuple(int(v) for v in m.group(i).split(",")) for i in (2, 3, 4, 5)
        )
        for m in BLOCKED.finditer(ttgir)
    }
    found = []
    for m in re.finditer(r'"tt\.reduce"\((.*?)\)\s*<\{axis = (\d+) : i32\}>.*?:\s*\((tensor<[^>]*>)', ttgir, re.S):
        tensor, axis = m.group(3), int(m.group(2))
        lm = re.search(r"#(\w+)", tensor)
        if lm and lm.group(1) in layouts:
            found.append((lm.group(1), *layouts[lm.group(1)], axis, tensor))
    if not found:  # newer textual form: tt.reduce(...) ({ ... }) {axis = 1} : (tensor<..>)
        for m in re.finditer(r"tt\.reduce.*?axis = (\d+).*?\((tensor<[^)]*?#(\w+)[^)]*?)\)", ttgir, re.S):
            if m.group(3) in layouts:
                found.append((m.group(3), *layouts[m.group(3)], int(m.group(1)), m.group(2)))
    return found


LANE_MARKERS = {
    "dpp_quad_perm": r"quad_perm",
    "dpp_row_shr": r"row_shr",
    "dpp_row_mirror": r"row_(?:half_)?mirror",
    "dpp_row_bcast": r"row_bcast",
    "ds_swizzle": r"ds_swizzle",
    "ds_bpermute": r"ds_bpermute",
    "permlane": r"v_permlane",
    "readlane": r"v_readlane",
    "v_fma": r"\bv_(?:fma(?:mk|ak|c)?|mac)_f32(?:_e(?:32|64))?\b",
    "v_mul": r"\bv_mul_f32(?:_e(?:32|64))?\b",
    "v_add": r"\bv_add_f32(?:_(?:dpp|e32|e64))?\b",
    "v_rsq": r"\bv_rsq_f32(?:_e(?:32|64))?\b",
}


def lane_markers(asm: str) -> dict:
    return {k: len(re.findall(p, asm)) for k, p in LANE_MARKERS.items() if re.search(p, asm)}


# ---------------------------------------------------------------- GPU side --
def _gpu_kernels():
    import triton
    import triton.language as tl
    from executorch.backends.cuda.triton.kernels import quant_kv as q
    from triton.language.extra import libdevice

    @triton.jit
    def probe_fused(K, S_out, R_out, N_out, eps, D: tl.constexpr):
        """The fused norm on contiguous BF16 rows [n, D], from quant_kv's own
        helpers: the sum and rsqrt (copied from _bf16_rms_norm, which does
        not return them) and _bf16_rms_norm's normalized row."""
        row = tl.program_id(0).to(tl.int64)
        half = tl.arange(0, D // 2).to(tl.int64)
        ke = tl.load(K + row * D + 2 * half).to(tl.float32)
        ko = tl.load(K + row * D + 2 * half + 1).to(tl.float32)
        s = q._square_rn(ke) + q._square_rn(ko)
        s = q._add_pairs(q._add_pairs(s, D // 2), D // 4)
        for i in tl.static_range((D // 8).bit_length() - 1):
            s = q._add_halves(s, (D // 8) >> i)
        total = tl.sum(s, 0)
        tl.store(S_out + row, total)
        tl.store(R_out + row, libdevice.rsqrt(total / D + eps))
        ne, no = q._bf16_rms_norm(ke, ko, eps, D)
        tl.store(N_out + row * D + 2 * half, ne.to(tl.bfloat16))
        tl.store(N_out + row * D + 2 * half + 1, no.to(tl.bfloat16))

    @triton.jit
    def gpu_rsqrt(S, Fused, Ref, n, eps, D: tl.constexpr, BLOCK: tl.constexpr):
        """The fused helper's libdevice rsqrt and Torch 2.14 HIP's tl.rsqrt."""
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        operand = tl.load(S + i, m, 1.0) / D + eps
        tl.store(Fused + i, libdevice.rsqrt(operand), m)
        tl.store(Ref + i, tl.rsqrt(operand), m)

    return probe_fused, gpu_rsqrt


MAX_CANDIDATES = 6
MAX_KERNELS = 4
MAX_LAYOUTS = 4
MAX_THRESHOLDS = 12
MAX_REPORT_BYTES = 65536


class ProbeError(Exception):
    pass


def failure(exc):
    """Report known failure signatures, never a raw exception or traceback."""
    chain = []
    while exc is not None and len(chain) < 8:
        chain.append(exc)
        exc = exc.__cause__ or exc.__context__
    for error in chain:
        if isinstance(error, ProbeError):
            return str(error)  # Only fixed diagnostic codes are used below.
        msg = str(error)
        if "len(def_args)" in msg and "len(arg_types)" in msg:
            return "inductor_launcher_arity"
        if "mul_rn" in msg and "has no attribute" in msg:
            return "hip_libdevice_mul_rn_missing"
        if "out of resources" in msg.lower():
            return "triton_out_of_resources"
    for kind in (ImportError, AttributeError, AssertionError, TypeError, RuntimeError):
        if any(isinstance(item, kind) for item in chain):
            return kind.__name__
    return "unexpected_error"


def config_id(cfg):
    # These integer fields, rather than repr(config), are safe to publish.
    return {"blocks": {k: int(cfg.kwargs[k]) for k in ("XBLOCK", "YBLOCK", "R0_BLOCK", "R1_BLOCK")
                       if k in cfg.kwargs},
            "warps": int(cfg.num_warps), "stages": int(cfg.num_stages), "ctas": int(cfg.num_ctas)}


def assembly_summary(binary):
    asm = binary.asm
    ir, isa = asm.get("ttgir"), asm.get("amdgcn")
    layouts = reduce_layouts(ir) if isinstance(ir, str) else []
    return {
        "ttgir": "parsed" if layouts else "no_blocked_reduce" if isinstance(ir, str) else "missing",
        "amdgcn": "parsed" if isinstance(isa, str) and isa.strip() else "missing",
        "reduce_count": len(re.findall(r'\btt\.reduce(?=["(\s])', ir)) if isinstance(ir, str) else 0,
        "blocked_count": len(layouts),
        "layouts": [{"spt": spt, "lanes": tpw, "warps": wpc, "order": order, "axis": axis}
                    for _, spt, tpw, wpc, order, axis, _ in layouts[:MAX_LAYOUTS]],
        "lane_ops": lane_markers(isa) if isinstance(isa, str) else {},
    }


@contextlib.contextmanager
def capture_reference(th, trace):
    # 2.14 static launcher results don't hold a CompiledKernel. Capture at
    # triton.compile while inside the persistent autotuner's precompile call.
    active = []
    original_compile = th.triton.compile
    original_precompile = th.CachingAutotuner._precompile_config
    original_bench = th.CachingAutotuner.benchmark_all_configs
    original_run = th.CachingAutotuner.run

    def is_persistent(tuner):
        return tuner.heuristic_type == th.HeuristicType.PERSISTENT_REDUCTION

    def compile_binary(*a, **kw):
        binary = original_compile(*a, **kw)
        if active:
            trace["kernel_count"] += 1
            if len(trace["kernels"]) < MAX_KERNELS:
                entry = {"config": config_id(active[-1]),
                         "enable_fp_fusion": kw.get("options", {}).get("enable_fp_fusion")}
                try:
                    entry.update(assembly_summary(binary))
                except Exception as exc:
                    entry["error"] = failure(exc)
                trace["kernels"].append(entry)
        return binary

    def precompile(self, cfg, *a, **kw):
        if not is_persistent(self):
            return original_precompile(self, cfg, *a, **kw)
        active.append(cfg)
        try:
            return original_precompile(self, cfg, *a, **kw)
        finally:
            active.pop()

    def benchmark(self, *a, **kw):
        timings = original_bench(self, *a, **kw)
        if is_persistent(self):
            trace["benchmark_calls"] += 1
            trace["timing_count"] = len(timings)
            trace["timings_ms"] = [
                {"config": config_id(launcher.config), "ms": round(float(ms), 7)
                 if math.isfinite(ms) else None, "status": "ok" if math.isfinite(ms) else "nonfinite"}
                for launcher, ms in list(timings.items())[:MAX_CANDIDATES]
            ]
        return timings

    def run(self, *a, **kw):
        try:
            return original_run(self, *a, **kw)
        finally:
            if is_persistent(self) and len(self.launchers) == 1:
                trace["selected"] = config_id(self.launchers[0].config)

    with (mock.patch.object(th.triton, "compile", compile_binary),
          mock.patch.object(th.CachingAutotuner, "_precompile_config", precompile),
          mock.patch.object(th.CachingAutotuner, "benchmark_all_configs", benchmark),
          mock.patch.object(th.CachingAutotuner, "run", run)):
        yield


def ref_trace():
    return {"inventory_calls": 0, "eligible": 0, "inventory": [], "inventory_changed": False,
            "kernel_count": 0, "kernels": [], "benchmark_calls": 0,
            "timing_count": 0, "timings_ms": [], "selected": None}


def compile_reference(th, utils, k, eps, trace, index=None):
    original = th._persistent_reduction_configs

    def select(size_hints, *a, **kw):
        every = original({**size_hints, "x": 4096}, *a, **kw)
        options = [c for c in every if c.kwargs["XBLOCK"] != 1]
        inventory = [config_id(c) for c in options[:MAX_CANDIDATES]]
        if trace["inventory_calls"] and (trace["inventory"] != inventory or trace["eligible"] != len(options)):
            trace["inventory_changed"] = True
        trace.update(eligible=len(options), inventory=inventory)
        trace["inventory_calls"] += 1
        if not options:
            raise ProbeError("no_multirow_candidate")
        if index is None and len(options) > MAX_CANDIDATES:
            raise ProbeError("autotune_candidate_cap")  # Don't call a truncated search unpinned.
        if index is not None and index >= len(options):
            raise ProbeError("candidate_disappeared")
        return options if index is None else options[index:index + 1]

    # Use the production test context (settings, function, and XBLOCK filtering).
    # Clear the cached module between observations so each repeat really tunes.
    from torch._inductor.codecache import PyCodeCache

    torch._dynamo.reset()
    PyCodeCache.cache_clear()
    with (mock.patch.object(th, "_persistent_reduction_configs", select),
          capture_reference(th, trace), utils.inductor_rms_norms() as compiled):
        first = compiled(k, eps)
        again = compiled(k, eps)
        torch.cuda.synchronize()
    return first, bool(torch.equal(first, again))


def row_diffs(a, b):
    return int((a != b).flatten(2).any(-1).sum())


def exact_norm_row(x, eps):
    x = x.astype(np.float64)
    # BF16 squares are exactly representable in FP64. fsum avoids depending on
    # a particular reduction tree; no rounded FP32 sum/rsqrt enters this path.
    return x / math.sqrt(math.fsum(float(y * y) for y in x) / x.size + eps)


def fp32_fma_square_add(x, acc):
    # Inputs here are BF16 values spread over the seeded outlier distribution.
    # The exact BF16 square and FP32 accumulator overlap in binary64. Handle
    # the only FP64 double-rounding hazard (an FP32 midpoint) via TwoSum's residual.
    square, addend = x.astype(np.float64) ** 2, acc.astype(np.float64)
    total = square + addend
    z = total - square
    residual = (square - (total - z)) + (addend - z)
    rounded = total.astype(F32)
    neighbor = np.nextafter(rounded, np.where(total > rounded, F32(np.inf), F32(-np.inf)))
    midpoint = (rounded.astype(np.float64) + neighbor.astype(np.float64)) * 0.5
    away = ((total > rounded) & (residual > 0)) | ((total < rounded) & (residual < 0))
    return np.where((total == midpoint) & away, neighbor, rounded)


def report_rows(k, out, probe_cpu, fused_pack, ref_pack, eps, limit=MAX_THRESHOLDS):
    heads = k.shape[2]
    fused = fused_pack[0][:, :k.shape[1]].flatten(0, 2).cpu().numpy()
    ref = ref_pack[0][:, :k.shape[1]].flatten(0, 2).cpu().numpy()
    different = np.flatnonzero((fused != ref).any(-1))
    out = out.reshape(-1, D).cpu()
    rows = k.reshape(-1, D).cpu()
    details = []
    for r in different[:limit]:
        a = probe_cpu[r].float().numpy() if probe_cpu is not None else None
        b = out[r].float().numpy()
        item = {"row": int(r), "token": int(r) // heads, "head": int(r) % heads}
        if a is not None:
            exact = exact_norm_row(rows[r].float().numpy(), eps)
            cols = np.flatnonzero(a.view(np.uint32) != b.view(np.uint32))
            item["bf16_cols_total"] = len(cols)
            item["bf16_cols"] = []
            for c in cols[:4]:
                lo, hi = sorted((float(a[c]), float(b[c])))
                item["bf16_cols"].append({"col": int(c), "fused": float(a[c]), "ref": float(b[c]),
                                         "fp64": float(exact[c]),
                                         "fp64_minus_mid_over_gap": float((exact[c] - (lo + hi) / 2) / (hi - lo))
                                         if hi > lo else None})
        delta = np.flatnonzero(fused[r] != ref[r])
        item["q4_bytes_total"] = len(delta)
        item["q4_bytes"] = [{"byte": int(c), "group": int(c // 16 if c < D // 2 else (c - D // 2) // 4),
                             "kind": "codes" if c < D // 2 else "fp16_metadata",
                             "fused": int(fused[r, c]), "ref": int(ref[r, c])} for c in delta[:6]]
        details.append(item)
    return {"rows_total": len(different), "rows": details,
            "bf16_status": "available" if probe_cpu is not None else "fused_probe_unavailable"}


def run_gpu(report):
    import triton
    import torchao
    from executorch.backends.cuda.tests import offgraph_kv_test_utils as utils
    from executorch.backends.cuda.tests.test_q4_gs32_zpf16_kv import EPS, FusedKNormTest, _stored
    from torch._inductor.runtime import triton_heuristics as th

    if not torch.cuda.is_available():
        raise ProbeError("no_gpu")
    props = torch.cuda.get_device_properties(0)
    if (torch.__version__ != "2.14.0+rocm7.2" or not (torch.version.hip or "").startswith("7.2.")
            or triton.__version__ != "3.8.0" or "+rocm7.2" not in torchao.__version__
            or props.gcnArchName.split(":", 1)[0] != "gfx950" or props.warp_size != 64
            or not torch.cuda.is_bf16_supported() or "gfx950" not in torch.cuda.get_arch_list()):
        raise ProbeError("unexpected_pinned_runtime_or_target")
    report.emit("target", {"arch": "gfx950", "warp_size": 64, "cu_count": props.multi_processor_count,
                           "torch": "2.14.0+rocm7.2", "triton": "3.8.0", "hip": "7.2",
                           "row_budget": utils.fused_k_norm_row_budget(N),
                           "d": D, "rows": N, "kind": KIND, "seed": 0})
    test = FusedKNormTest("test_store_matches_the_prefill_norm")
    k, v = test._kv(KIND, N, D, seed=0)
    ks, vs = test._kv(KIND, N, D, seed=0)
    seeded_equal = bool(torch.equal(k, ks) and torch.equal(v, vs))
    del ks, vs
    fused = _stored(k.transpose(1, 2), v.transpose(1, 2), EPS)
    again = _stored(k.transpose(1, 2), v.transpose(1, 2), EPS)
    report.emit("production_store", {"seeded_inputs_repeatable": seeded_equal,
                                      "packed_k_repeatable": bool(torch.equal(fused[0], again[0])),
                                      "packed_v_repeatable": bool(torch.equal(fused[1], again[1]))})

    def store(normed):
        return _stored(normed.transpose(1, 2), v.transpose(1, 2))

    rows = k.reshape(-1, D).contiguous()
    x32 = rows.float().cpu().numpy()
    sq = x32 * x32
    probe_cpu = None
    gpu_rsqrt = None
    rsqrt_kernel = None

    def rsqrt_gpu(total):
        s = torch.from_numpy(total.astype(F32)).cuda()
        fused_r, ref_r = torch.empty_like(s), torch.empty_like(s)
        rsqrt_kernel[(triton.cdiv(N, 1024),)](s, fused_r, ref_r, N, EPS, D=D, BLOCK=1024)
        return fused_r.cpu().numpy(), ref_r.cpu().numpy()

    try:
        fused_probe, rsqrt_kernel = _gpu_kernels()
        sums = torch.empty(N, device="cuda", dtype=torch.float32)
        rsqrt = torch.empty_like(sums)
        normed = torch.empty_like(rows)
        probe_binary = fused_probe[(N,)](rows, sums, rsqrt, normed, EPS, D=D, num_warps=1)
        candidate = normed.cpu()
        packed_probe = store(normed.reshape(k.shape))
        delta_pack = row_diffs(packed_probe[0], fused[0])
        s, r = sums.cpu().numpy(), rsqrt.cpu().numpy()
        ref_r = 1.0 / np.sqrt((s / D + F32(EPS)).astype(np.float64))
        norm_with_r = torch.from_numpy(x32 * r[:, None]).to(torch.bfloat16)
        entry = {"sum_vs_cpu_rows": int((s != fused_order_sum(sq)).sum()),
                 "rsqrt_ulp_max_at_fp32_operand": float(np.max(np.abs(r - ref_r) / np.spacing(ref_r.astype(F32)))),
                 "norm_vs_cpu_with_gpu_rsqrt_rows": int((candidate != norm_with_r).any(-1).sum()),
                 "packed_k_vs_production_rows": delta_pack}
        if delta_pack == 0:
            probe_cpu = candidate
        try:
            entry["assembly"] = assembly_summary(probe_binary)
        except Exception as exc:
            entry["assembly_error"] = failure(exc)
        try:
            libdevice_r, tl_r = rsqrt_gpu(s)
            entry["rsqrt_vs_standalone_rows"] = int((libdevice_r != r).sum())
            entry["libdevice_vs_tl_rsqrt_rows"] = int((libdevice_r != tl_r).sum())
            entry["norm_vs_correctly_rounded_rsqrt_rows"] = int((
                norm_with_r != torch.from_numpy(x32 * ref_r.astype(F32)[:, None]).to(torch.bfloat16)
            ).any(-1).sum())
            gpu_rsqrt = rsqrt_gpu
        except Exception as exc:
            entry["standalone_rsqrt_error"] = failure(exc)
        report.emit("fused_probe", entry)
    except Exception as exc:
        report.emit("fused_probe", {"error": failure(exc)})
        # Independent kernel: it may still support candidate emulation.
        try:
            if rsqrt_kernel is None:
                raise ProbeError("standalone_rsqrt_not_constructed")
            rsqrt_gpu(fused_order_sum(sq))
            gpu_rsqrt = rsqrt_gpu
        except Exception as fallback_exc:
            report.emit("standalone_rsqrt", {"error": failure(fallback_exc)})

    inventory = None
    succeeded = 0
    pinned_ok = 0
    budget = utils.fused_k_norm_row_budget(N)
    # Run unpinned first; this keeps the primary repro even if optional pinned
    # analysis later exhausts the time budget. Don't compile a fourth reference.
    for rep in range(report.repeats):
        trace = ref_trace()
        try:
            out, repeatable = compile_reference(th, utils, k, EPS, trace)
            packed = store(out)
            trace.update(repeatable=repeatable, k_rows=row_diffs(packed[0], fused[0]),
                         v_rows=row_diffs(packed[1], fused[1]))
            trace["thresholds"] = report_rows(k, out, probe_cpu, fused, packed, EPS,
                                              MAX_THRESHOLDS if rep == 0 else 4)
            trace["over_test_budget"] = max(trace["k_rows"], trace["v_rows"]) > budget
            if not trace["benchmark_calls"]:
                trace["benchmark_status"] = ("single_candidate" if trace["eligible"] == 1 and trace["selected"]
                                             else "benchmark_not_observed")
            if not trace["selected"]:
                trace["selection_status"] = "persistent_launcher_not_observed"
            if not trace["inventory_calls"] or not trace["inventory"]:
                raise ProbeError("inventory_unavailable")
            if (trace["inventory_changed"] or trace["eligible"] != len(trace["inventory"])
                    or (inventory is not None and trace["inventory"] != inventory)):
                raise ProbeError("inventory_not_verified")
            if trace["selected"] not in trace["inventory"]:
                raise ProbeError("selection_not_verified")
            if not any(kernel["config"] == trace["selected"] for kernel in trace["kernels"]):
                raise ProbeError("compile_capture_unavailable")
            if trace["eligible"] > 1 and not trace["timings_ms"]:
                raise ProbeError("benchmark_not_observed")
            succeeded += 1
        except Exception as exc:
            trace["error"] = failure(exc)
        if inventory is None and trace["inventory"]:
            inventory = trace["inventory"]
        report.emit("autotuned", {"repeat": rep, **trace})

    if not inventory:
        # If the private hook is unavailable there is no honest pin to measure.
        report.emit("pinned_plan", {"status": "inventory_unavailable"})
        report.emit("summary", {"unpinned_ok": succeeded, "unpinned_requested": report.repeats,
                                "pinned_ok": 0, "status": "incomplete"})
        return 1
    report.emit("pinned_plan", {"count": len(inventory), "cap": MAX_CANDIDATES})
    for index, cfg in enumerate(inventory):
        if time.monotonic() - report.started > 9 * 60:
            report.emit("pinned_remaining", {"status": "time_budget", "count": len(inventory) - index})
            break
        trace = ref_trace()
        try:
            out, repeatable = compile_reference(th, utils, k, EPS, trace, index=index)
            if (not trace["inventory_calls"] or trace["inventory_changed"]
                    or index >= len(trace["inventory"])
                    or trace["inventory"][index] != cfg or trace["selected"] != cfg):
                raise ProbeError("pin_not_verified")
            if not trace["benchmark_calls"]:
                trace["benchmark_status"] = "single_candidate"
            packed = store(out)
            ref_rows = out.reshape(-1, D).cpu()
            trace.update(repeatable=repeatable, k_rows=row_diffs(packed[0], fused[0]),
                         v_rows=row_diffs(packed[1], fused[1]),
                         bf16_rows_vs_fused=None if probe_cpu is None else int((ref_rows != probe_cpu).any(-1).sum()))
            trace["over_test_budget"] = max(trace["k_rows"], trace["v_rows"]) > budget
            trace["emulation"] = emulate_layouts(trace, x32, sq, gpu_rsqrt, ref_rows)
            if trace["emulation"]["status"] == "ok":
                pinned_ok += 1
        except Exception as exc:
            trace["error"] = failure(exc)
        report.emit("pinned", {"index": index, "requested": cfg, **trace})
    complete = succeeded == report.repeats and pinned_ok == len(inventory)
    report.emit("summary", {"unpinned_ok": succeeded, "unpinned_requested": report.repeats,
                            "pinned_ok": pinned_ok, "pinned_requested": len(inventory),
                            "status": "ok" if complete else "incomplete"})
    return int(not complete)


def emulate_layouts(trace, x32, sq, gpu_rsqrt, ref_rows):
    kernels = [kernel for kernel in trace["kernels"] if kernel["config"] == trace["selected"]]
    if not kernels:
        return {"status": "compile_capture_unavailable"}
    kernels = [kernel for kernel in kernels if kernel.get("amdgcn") == "parsed"]
    if not kernels:
        return {"status": "amdgcn_unavailable"}
    layouts = set()
    for kernel in kernels:
        if kernel.get("ttgir") != "parsed":
            continue
        for layout in kernel.get("layouts", []):
            axis = layout["axis"]
            if 0 <= axis < min(len(layout[k]) for k in ("spt", "lanes", "warps")):
                dims = tuple(layout[k][axis] for k in ("spt", "lanes", "warps"))
                if all(d > 0 and d & (d - 1) == 0 for d in dims):
                    layouts.add(dims)
    if not layouts:
        return {"status": "no_supported_blocked_reduce"}
    if gpu_rsqrt is None:
        return {"status": "standalone_rsqrt_unavailable"}
    entries = []
    numerical_results = 0
    for spt, lanes, warps in sorted(layouts)[:MAX_LAYOUTS]:
        # Triton can allocate more hardware lanes/warps than there are
        # elements along this axis. Those excess coordinates replicate data.
        s = min(spt, D)
        l = min(lanes, D // s)
        w = min(warps, D // (s * l))
        entry = {"dimensions": [spt, lanes, warps], "effective": [s, l, w], "variants": {}}
        for within, source in (("seq", sq), ("tree", sq), ("seq_fma", x32)):
            for lane in ("halves", "pairs"):
                for warp in (("halves", "pairs") if w > 2 else ("halves",)):
                    key = f"{within}-{lane}-{warp}"
                    try:
                        total = layout_order_sum(source, s, l, w, within, lane, warp)
                        _, r = gpu_rsqrt(total)
                        expect = torch.from_numpy(x32 * r[:, None]).to(torch.bfloat16)
                        entry["variants"][key] = int((expect != ref_rows).any(-1).sum())
                        numerical_results += 1
                    except Exception as exc:
                        entry["variants"][key] = failure(exc)
        entries.append(entry)
    return {"status": "ok" if numerical_results else "emulation_failed",
            "layout_count": len(layouts), "layouts": entries}


class Report:
    def __init__(self, path, repeats, stream):
        self.started = time.monotonic()
        self.repeats, self.stream = repeats, stream
        self.events = []
        self.path = Path(path)
        root = Path(tempfile.gettempdir()).resolve()
        if self.path.parent.resolve() != root or root.stat().st_mode & 0o077:
            raise ProbeError("out_requires_private_tmpdir")
        # Keep a single valid JSON document even when a later stage times out.
        # The directory is private and the final path must not already exist.
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(fd)

    def emit(self, stage, data):
        event = {"stage": stage, **data}
        line = json.dumps(event, separators=(",", ":"), allow_nan=False)
        if sum(len(v) + 1 for v in self.events) + len(line) > MAX_REPORT_BYTES - 256:
            raise ProbeError("report_limit")
        self.events.append(line)
        with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent, delete=False) as f:
            f.write("[\n" + ",\n".join(self.events) + "\n]\n")
        os.replace(f.name, self.path)
        print("knorm:", line, file=self.stream, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out")
    p.add_argument("--repeats", type=int, choices=range(1, 4), default=3)
    p.add_argument("--cpu-selftest", action="store_true")
    args = p.parse_args()
    if args.cpu_selftest:
        cpu_selftest()
        return 0
    if not args.out:
        p.error("--out is required for GPU diagnostics")
    # Native/Triton/Inductor logging may include source, paths, and IR. Route
    # both process descriptors away; only report events use the saved stream.
    with os.fdopen(os.dup(1), "w") as stream, open(os.devnull, "w") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
        report = None
        try:
            report = Report(args.out, args.repeats, stream)
            return run_gpu(report)
        except Exception as exc:
            data = {"error": failure(exc)}
            if report is not None and data["error"] != "report_limit":
                try:
                    report.emit("fatal", data)
                    return 1
                except Exception:
                    pass
            print("knorm: fatal", json.dumps(data), file=stream, flush=True)
            return 1


def cpu_selftest():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4096, D)).astype(F32)
    sq = (x * x).astype(F32)
    # The fused order is the layout order of 8 contiguous elements per thread
    # (pairwise tree), 32 lanes combined halves first, one warp.
    ref = fused_order_sum(sq)
    alt = layout_order_sum(sq, 8, 32, 1, "tree", "halves", "halves")
    assert np.array_equal(ref, alt), "fused order != its layout form"
    other = layout_order_sum(sq, 4, 64, 1, "seq", "pairs", "pairs")
    print("cpu-selftest: fused order == spt8/lanes32/tree/halves:", True,
          "| rows differing from a wave64 pairs-first order:", int((other != ref).sum()))
    sample = (
        '#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 64], '
        'warpsPerCTA = [1, 2], order = [1, 0]}>\n'
        '%9 = "tt.reduce"(%8) <{axis = 1 : i32}> ({\n^bb0(%a: f32, %b: f32):\n'
        '  %s = arith.addf %a, %b : f32\n  tt.reduce.return %s : f32\n'
        '}) : (tensor<8x256xf32, #blocked>) -> tensor<8xf32, #ttg.slice<{dim = 1, parent = #blocked}>>\n'
    )
    parsed = reduce_layouts(sample)
    assert [row[:6] for row in parsed] == [("blocked", (1, 4), (1, 64), (1, 2), (1, 0), 1)]
    assert lane_markers("v_add_f32_dpp row_shr:1\nv_fmamk_f32\nv_rsq_f32_e32") == {
        "dpp_row_shr": 1, "v_add": 1, "v_fma": 1, "v_rsq": 1,
    }
    # Non-BF16 control demonstrates one rounding rather than mul/add double rounding.
    one_up = np.nextafter(F32(1), F32(2))
    addend = F32(-1 - 2**-22)
    result = fp32_fma_square_add(np.array([one_up]), np.array([addend]))
    assert result.item() == 2**-46 and F32(one_up * one_up + addend) == 0
    exact = exact_norm_row(np.array([3, 4], dtype=F32), 0.0)
    assert np.array_equal(exact, np.array([3, 4]) / math.sqrt(12.5))
    assert failure(RuntimeError("/secret/path and unrelated payload")) == "RuntimeError"
    print("cpu-selftest: PASS (TTGIR, ISA counts, FP64 and one-round FMA controls)")


if __name__ == "__main__":
    sys.exit(main())
