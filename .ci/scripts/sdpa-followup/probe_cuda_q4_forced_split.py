"""Reproduce the gfx950 wide packed-Q4 timing geometry on NVIDIA CUDA.

The production launch and device split planner are used unchanged. This is a
strict check, not a throughput benchmark; any exact or oracle failure exits 1.
"""

import argparse
import time
from unittest import mock

import torch
import triton
import triton.language as tl
from executorch.backends.cuda.autotune.launch_params import _timing_arguments
from executorch.backends.cuda.triton.kernels import sdpa_varlen as sdpa
from executorch.backends.cuda.triton.kernels.quant_kv import (
    KV_FORMAT_BF16,
    KV_FORMAT_Q4_GS32_ZPF16,
    q4_gs32_zpf16_kv_dequantize_reference as unpack,
    q4_gs32_zpf16_kv_quantize_reference as pack,
)
from executorch.backends.cuda.triton.kernels.sdpa_varlen import _generic_plan


@triton.jit
def _report_plan(
    Info,
    Plan,
    BLOCK_S: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    WAVE_CTAS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    SPLIT_TILES: tl.constexpr,
    SPLIT_OVERHEAD: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_S)
    q_len = tl.load(Info + 4 * offs + 1)
    end = tl.load(Info + 4 * offs + 3)
    _, total, splits = _generic_plan(
        q_len,
        end,
        BLOCK_M,
        BLOCK_N,
        NUM_GROUPS,
        0,
        WAVE_CTAS,
        NUM_SPLITS,
        SPLIT_TILES,
        SPLIT_OVERHEAD,
    )
    # Use the same grid_y as the launch; the planner reads num_programs(1).
    if tl.program_id(1) == 0:
        tl.store(Plan, total)
        tl.store(Plan + 1, splits)


def make_inputs(wide, seed):
    torch.manual_seed(seed)
    hq, hkv, depth, t, rows, cols = 8, 2, 128, 4096, 1024, 4
    mask = (True, False, False, 0, 0)
    launch = sdpa._launch_generic
    # Advance RNG exactly as the BF16 generic case immediately preceding the
    # Q4 case in test_timing_reads_only_the_rows_it_holds does.
    for fmt in (KV_FORMAT_BF16, KV_FORMAT_Q4_GS32_ZPF16):
        held = tuple(
            torch.randn(rows, cols, hkv, depth, device="cuda", dtype=torch.bfloat16)
            for _ in range(2)
        )
        scratch = 0
        tiles = sdpa._generic_tiles(KV_FORMAT_BF16, depth)
        if fmt == KV_FORMAT_Q4_GS32_ZPF16:
            held = tuple(pack(x) for x in held)
            scratch, tiles = 2, (wide,)
        q = torch.randn(1, hq, t, depth, device="cuda", dtype=torch.bfloat16)
        info = torch.zeros(4, 4, device="cuda", dtype=torch.int32)
        args, _ = _timing_arguments(
            launch,
            (
                q,
                *held,
                q.clone(),
                info,
                depth**-0.5,
                rows,
                *mask,
                fmt,
                scratch,
                0,
                tiles,
            ),
            {},
            sdpa._timing_step,
        )
    return args, held


def fp32_reference(q, held, scale):
    # Match the test's attention math without forming 4096 x 4096 scores.
    groups = q.shape[1] // held[0].shape[2]
    k, v = (
        unpack(x[:, 0]).repeat_interleave(groups, dim=1).transpose(0, 1).float()
        for x in held
    )
    positions = torch.arange(k.shape[1], device=q.device)
    out = torch.empty_like(q, dtype=torch.float32)
    for start in range(0, q.shape[2], 128):
        stop = min(start + 128, q.shape[2])
        # This geometry's logical segment starts at KV position zero (end=T).
        visible = (
            positions[None, :] <= torch.arange(start, stop, device=q.device)[:, None]
        )
        scores = q[0, :, start:stop].float() @ k.transpose(1, 2) * scale
        out[0, :, start:stop] = (
            scores.masked_fill(~visible, -float("inf")).softmax(-1) @ v
        )
    return out


def summarize_diff(actual, expected):
    bad = (actual != expected).nonzero()
    diff = (actual.float() - expected.float()).abs()
    finite = diff.isfinite()
    return (
        f"mismatches={bad.shape[0]}/{actual.numel()} "
        f"first={tuple(bad[0].tolist()) if len(bad) else '-'} "
        f"nonfinite={int((~actual.isfinite()).sum())} "
        f"max_finite_abs={float(torch.where(finite, diff, 0).max()):.8g}"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeats", type=int, choices=range(5, 11), default=8)
    p.add_argument("--seed", type=int, default=38)
    p.add_argument("--expect-device", help="Required substring of the CUDA device name")
    opts = p.parse_args()
    assert (
        torch.cuda.is_available() and torch.version.hip is None
    ), "NVIDIA CUDA required"
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if opts.expect_device:
        assert opts.expect_device in props.name, props.name
    torch.set_float32_matmul_precision("highest")
    now = time.perf_counter()
    wide = (256, 32, 8, 1)
    sm_count = 256
    block_m, block_n, warps, per_sm = wide
    args, held = make_inputs(wide, opts.seed)
    q, key, _, out, info, scale, rows = args[:7]
    hkv = key.shape[2]
    assert (q.shape[2], key.shape[0], rows, info[0].tolist()) == (
        4096,
        1024,
        1024,
        [0, 4096, 0, 4096],
    )
    assert args[-3:] == (2, 0, (wide,))  # packed inline pass, never BF16 scratch
    plan = torch.empty(2, device=q.device, dtype=torch.int32)
    _report_plan[(1, hkv)](
        info,
        plan,
        info.shape[0],
        block_m,
        block_n,
        q.shape[1] // hkv,
        per_sm * sm_count,
        sdpa._GENERIC_MAX_SPLITS,
        triton.cdiv(sdpa._GENERIC_SPLIT_WAVES * per_sm * sm_count, hkv),
        sdpa._GENERIC_SPLIT_OVERHEAD,
        num_warps=warps,
    )
    total, splits = plan.tolist()
    assert (total, splits) == (64, 2), (total, splits)
    print(
        f"device={props.name} real_sm={props.multi_processor_count} "
        f"torch={torch.__version__} triton={triton.__version__} tile={wide} "
        f"mock_sm={sm_count} device_plan_tiles={total} device_plan_splits={splits}",
        flush=True,
    )
    want = fp32_reference(q, held, scale)
    backing = tuple(x.new_empty((2 * rows, *x.shape[1:])) for x in held)
    padded = tuple(x[:rows] for x in backing)
    alternate = tuple(x.flip(0) for x in held)
    for view, src in zip(padded, held):
        view.copy_(src)
        assert view.stride() == src.stride() and torch.equal(view, src)
    failure = False
    baseline = None
    with mock.patch.object(sdpa, "_sm_count", return_value=sm_count) as config:
        for i in range(opts.repeats):
            suffix = ("nan", "zero", "finite")[i % 3]
            for buf, alt in zip(backing, alternate):
                if suffix == "finite":
                    buf[rows:].copy_(alt)
                else:
                    buf[rows:].fill_(255 if suffix == "nan" else 0)
            same_repeat = None
            for name, kv in (("held", held), (f"padded-{suffix}", padded)):
                out.zero_()
                sdpa._launch_generic.__wrapped__(q, *kv, *args[3:], choice=0)
                if baseline is None:
                    baseline = out.clone()
                if name == "held":
                    same_repeat = out.clone()
                exact = torch.equal(out, baseline) and torch.equal(out, same_repeat)
                if not exact:
                    failure = True
                    print(
                        f"FAIL repeat={i} input={name}: {summarize_diff(out, baseline)}",
                        flush=True,
                    )
                try:
                    torch.testing.assert_close(out.float(), want, atol=2e-2, rtol=2e-2)
                except AssertionError as error:
                    failure = True
                    print(f"FAIL repeat={i} input={name} FP32: {error}", flush=True)
                else:
                    if exact:
                        print(
                            f"PASS repeat={i} input={name} exact_and_fp32", flush=True
                        )
        assert config.call_count == 2 * opts.repeats
        config.assert_called_with(q.device)
    torch.cuda.synchronize()
    print(
        f"{'FAIL' if failure else 'PASS'} repetitions={opts.repeats} wall_s={time.perf_counter() - now:.2f}",
        flush=True,
    )
    raise SystemExit(int(failure))


if __name__ == "__main__":
    main()
