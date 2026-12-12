# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Branch-only gfx950 Q4 compute probe; requires the editable checkout install.

Uses synthetic inputs and compares repeats, same-pointer suffix mutations, or
same-pointer partial prefill mutations bitwise. Does not change the kernel or
replace its regression tests.
"""

import argparse
import importlib
import itertools
from pathlib import Path
from unittest import mock


def build(sdpa, torch, pack, launch_params):
    t, rows, hq, hkv, depth = 4096, 1024, 8, 2, 128
    fmt = sdpa.KV_FORMAT_Q4_GS32_ZPF16
    torch.manual_seed(38)
    held = tuple(
        pack(torch.randn(rows, 4, hkv, depth, device="cuda", dtype=torch.bfloat16))
        for _ in range(2)
    )
    backing = tuple(x.new_empty((2 * rows, *x.shape[1:])) for x in held)
    for src, dst in zip(held, backing):
        dst[:rows].copy_(src)
    q = torch.randn(1, hq, t, depth, device="cuda", dtype=torch.bfloat16)
    info = torch.zeros(4, 4, device="cuda", dtype=torch.int32)
    # Like the exact repro, take timing query/metadata but supply valid packed
    # K/V, not the arbitrary uint8 buffers produced by _timing_arguments.
    args, kwargs = launch_params._timing_arguments(
        sdpa._launch_generic,
        (
            q,
            *held,
            q.clone(),
            info,
            depth**-0.5,
            rows,
            True,
            False,
            False,
            0,
            0,
            fmt,
            2,
            0,
            sdpa._generic_tiles(fmt, depth),
        ),
        {},
        sdpa._timing_step,
    )
    if (
        kwargs
        or args[6] != rows
        or args[4].tolist() != [[0, t, 0, t], [0] * 4, [0] * 4, [0] * 4]
        or args[-4:-1] != (fmt, 2, 0)
    ):
        raise RuntimeError("unexpected timing-step arguments")
    args = (args[0], *held, *args[3:])
    backed = tuple(x[:rows] for x in backing)
    if any(
        dst.data_ptr() != buf.data_ptr()
        or dst.data_ptr() == src.data_ptr()
        or dst.stride() != src.stride()
        or not torch.equal(dst, src)
        for src, dst, buf in zip(held, backed, backing)
    ):
        raise RuntimeError("invalid held/backed input pair")
    return args, backing, backed


def reference(torch, unpack, q, kv, rows, scale):
    groups = q.shape[1] // kv[0].shape[2]
    k, v = (
        unpack(x[:, 0]).repeat_interleave(groups, 1).transpose(0, 1).float() for x in kv
    )
    positions = torch.arange(rows, device=q.device)
    out = torch.empty_like(q, dtype=torch.float32)
    # Chunk the reference to keep score storage small; use explicit FP32 math.
    for start in range(0, q.shape[2], 128):
        stop = min(start + 128, q.shape[2])
        queried = torch.arange(start, stop, device=q.device)
        visible = positions[None, :] <= queried[:, None]
        scores = (q[0, :, start:stop].float() @ k.transpose(-1, -2)) * scale
        out[0, :, start:stop] = (
            scores.masked_fill(~visible, -float("inf")).softmax(-1) @ v
        )
    return out


class KernelProbe:
    def __init__(self, kernel, stages, slots):
        self.kernel = kernel
        self.stages = stages
        self.slots = slots
        self.poison = None
        self.storage = None
        self.phases = []
        self.partials = ()
        self.shared = []

    def __call__(self, fn):
        if fn is not self.kernel:
            raise RuntimeError("unexpected kernel in generic launch")
        return self

    def __getitem__(self, grid):
        def run(*args, **kwargs):
            split = kwargs["SPLIT"]
            if self.phases != ([] if split else [True]):
                raise RuntimeError("expected split writer followed by generic consumer")
            self.phases.append(split)
            kwargs["num_stages"] = self.stages
            original = tuple(x.data_ptr() for x in args[4:7])
            if split:
                self.original = original
            elif original != self.original:
                raise RuntimeError(
                    "generic writer/consumer did not share launch partials"
                )
            if self.poison is not None:
                if split:
                    if self.storage is None:
                        self.storage = args[4:7]
                    for x in self.storage:
                        x.fill_(self.poison)
                # Both SPLIT=True (MODE 1) and SPLIT=False (MODE 2 when split)
                # must see the same replacement O/M/L pointers for this trial.
                args = (*args[:4], *self.storage, *args[7:])
            compiled = self.kernel[grid](*args, **kwargs)
            self.shared.append(compiled.metadata.shared)
            if split and self.poison is not None:
                o, m, l = (x[: self.slots] for x in self.storage)
                m_unwritten = m == self.poison
                live = m.isfinite() & ~m_unwritten
                self.partials = (
                    int(live.sum()),
                    int(m_unwritten.sum()),
                    int((l == self.poison).sum()),
                    int(((o == self.poison) & live[..., None]).sum()),
                    int((~o.isfinite() & live[..., None]).sum()),
                )
            return compiled

        return run


def planned_splits(sdpa, triton, t, end, groups, hkv, sm, tile):
    m, n, _, resident = tile
    tiles = triton.cdiv(t * groups, m)
    wave = sm * resident
    limit = triton.cdiv(sdpa._GENERIC_SPLIT_WAVES * wave, hkv)
    splits = min(
        range(1, 1 + sdpa._GENERIC_MAX_SPLITS),
        key=lambda s: (
            triton.cdiv(tiles * hkv * s, wave)
            * (
                triton.cdiv(end, s * n) * n
                + (sdpa._GENERIC_SPLIT_OVERHEAD if s > 1 else 0)
            )
            if s == 1 or tiles * s <= limit
            else float("inf")
        ),
    )
    return splits, tiles * hkv * splits if splits > 1 else 0


def trial(sdpa, torch, triton, args, backing, backed, want, sm, choice, stages, opts):
    q, k, v, out, info, _, rows = args[:7]
    tile = args[-1][choice]
    hkv = k.shape[2]
    splits, slots = planned_splits(
        sdpa, triton, q.shape[2], int(info[0, 3]), q.shape[1] // hkv, hkv, sm, tile
    )
    case = f"sm={sm} choice={choice} stages={stages}"
    print(
        f"CASE {case} tile={tile} planned_splits={splits} slots={slots} poison={opts.scratch_poison}"
    )
    if opts.scratch_poison and splits == 1:
        raise ValueError("scratch poisoning requires a split case")
    probe = KernelProbe(sdpa._sdpa_varlen_kernel, stages, slots)
    pointers = tuple(x.data_ptr() for x in backed)
    if opts.scratch_poison:
        modes = [(255, -8192 if i % 2 == 0 else 8192) for i in range(opts.repeat)]
        for x in backing:
            x[rows:].fill_(255)
    else:
        modes = [(None, None)] * opts.repeat + [
            (suffix, None) for suffix in (255, 0, 255)
        ]

    failed = False
    baseline = {}
    with (
        mock.patch.object(sdpa, "_sm_count", return_value=sm),
        mock.patch.object(sdpa, "wrap_triton", new=probe),
    ):
        for index, (suffix, poison) in enumerate(modes):
            if suffix is None:
                kv = (k, v)
                label = "held"
            else:
                kv = backed
                label = "same-pointer"
                if not opts.scratch_poison:
                    for x in backing:
                        x[rows:].fill_(suffix)
                if tuple(x.data_ptr() for x in kv) != pointers or any(
                    not bool((x[rows:] == suffix).all()) for x in backing
                ):
                    raise RuntimeError(
                        "backing pointer or suffix control changed unexpectedly"
                    )
            probe.phases.clear()
            probe.shared.clear()
            probe.poison = poison
            out.zero_()
            sdpa._launch_generic.__wrapped__(q, *kv, *args[3:], choice=choice)
            if probe.phases != [True, False]:
                raise RuntimeError("generic kernel did not run both launch phases")
            if label not in baseline:
                baseline[label] = out.clone()
            first = baseline[label]
            mismatch = int((out.view(torch.int16) != first.view(torch.int16)).sum())
            held_delta = (
                int((out.view(torch.int16) != baseline["held"].view(torch.int16)).sum())
                if "held" in baseline and label != "held"
                else 0
            )
            actual = out.float()
            finite = bool(actual.isfinite().all())
            close = torch.allclose(actual, want, atol=2e-2, rtol=2e-2)
            failed |= bool(mismatch or held_delta or not finite or not close)
            partials = ""
            if opts.scratch_poison:
                live, m, l, o, nonfinite = probe.partials
                failed |= not live or bool(m or l or o or nonfinite)
                partials = f" live={live} unwritten_m/l/live_o={m}/{l}/{o} nonfinite_live_o={nonfinite}"
            print(
                f"RESULT {case} run={index} {label} suffix={suffix} poison={poison} "
                f"bits_changed={mismatch} bits_vs_held={held_delta} finite={finite} "
                f"fp32_close={close} fp32_max_abs={float((actual - want).abs().max()):.6g} "
                f"lds_writer/consumer={probe.shared[0]}/{probe.shared[1]}{partials}"
            )
    if any(not torch.equal(x, y) for x, y in zip(backed, (k, v))):
        raise RuntimeError("live backed K/V contents changed during the trial")
    if failed:
        print(
            f"ERROR {case} failed output invariance, FP32 reference, or partial checks"
        )
    return not failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sm", nargs="+", type=int, default=[72, 256])
    parser.add_argument("--choice", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--stages", nargs="+", type=int, default=[2, 1])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--scratch-poison", action="store_true")
    opts = parser.parse_args()
    if min(*opts.sm, *opts.stages) < 1 or opts.repeat < 2 or min(opts.choice) < 0:
        parser.error("SM and stages must be positive, repeat >= 2, and choice >= 0")

    import torch
    import triton
    from executorch.backends.cuda.autotune import launch_params
    from executorch.backends.cuda.triton.kernels.quant_kv import (
        q4_gs32_zpf16_kv_dequantize_reference as unpack,
        q4_gs32_zpf16_kv_quantize_reference as pack,
    )

    name = "executorch.backends.cuda.triton.kernels.sdpa_varlen"
    sdpa = importlib.import_module(name)
    checkout = Path(__file__).resolve().parents[2]
    if (
        Path(sdpa.__file__).resolve()
        != checkout / "backends/cuda/triton/kernels/sdpa_varlen.py"
    ):
        raise RuntimeError("expected sdpa_varlen from this editable checkout")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    args, backing, backed = build(sdpa, torch, pack, launch_params)
    if max(opts.choice) >= len(args[-1]):
        parser.error(f"choices must be less than {len(args[-1])}")
    want = reference(torch, unpack, args[0], args[1:3], args[6], args[5])
    failed = False
    for sm, choice, stages in itertools.product(opts.sm, opts.choice, opts.stages):
        try:
            failed |= not trial(
                sdpa,
                torch,
                triton,
                args,
                backing,
                backed,
                want,
                sm,
                choice,
                stages,
                opts,
            )
        except Exception as error:
            detail = " ".join(str(error).split())[:220]
            print(
                f"ERROR sm={sm} choice={choice} stages={stages} {type(error).__name__}: {detail}"
            )
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
