"""Compare old/new BF16 D=256 SDPA decode kernels on uncapped HIP hardware.

Prints the actual LDS limit consulted by Triton, the LDS selected by each
kernel, independent FP32 validation, and synchronized event timings. Kernel
source and tile routing are not edited; candidates are pinned for this probe.
"""

import argparse
import functools
import itertools
import statistics
from unittest import mock

import torch
import triton
from executorch.backends.cuda.triton.kernels import sdpa_varlen as sdpa
from executorch.backends.cuda.triton.kernels.quant_kv import KV_FORMAT_BF16
from triton.runtime.driver import driver
from triton.runtime.errors import OutOfResources


class InspectLaunch:
    def __init__(self, fn, seen):
        self.fn, self.seen = fn, seen

    def __getitem__(self, grid):
        def run(*args, **kwargs):
            kernel = self.fn[grid](*args, **kwargs)
            self.seen[self.fn.__name__] = kernel.metadata.shared
            return kernel

        return run


def fp32_reference(q, k, v, scale):
    _, hq, batch, d = q.shape
    hkv = k.shape[2]
    ans = torch.empty_like(q, dtype=torch.float32)
    for i in range(batch):
        query = q[0, :, i].float().reshape(hkv, hq // hkv, d)
        key = k[:, i].transpose(0, 1).float()
        value = v[:, i].transpose(0, 1).float()
        weights = (query @ key.transpose(1, 2) * scale).softmax(-1)
        ans[0, :, i] = (weights @ value).reshape(hq, d)
    return ans


def elapsed_us(run, iters):
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        run()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) * 1000 / iters


def run_case(length, batch, hq, hkv, opts, native_lds_limit):
    depth = 256
    q = torch.randn(1, hq, batch, depth, dtype=torch.bfloat16, device="cuda")
    k, v = (
        torch.randn(length, batch, hkv, depth, dtype=q.dtype, device=q.device)
        for _ in range(2)
    )
    seq_info = torch.tensor(
        [(i, 1, i, length) for i in range(batch)], dtype=torch.int32, device=q.device
    )
    scale = depth**-0.5
    want = fp32_reference(q, k, v, scale)
    label = f"len={length} batch={batch} hq={hq} hkv={hkv} by_segment={opts.by_segment}"
    runs = {}
    for n in (64, 32):
        out = torch.empty_like(q)
        run = functools.partial(
            sdpa._launch_decode.__wrapped__,
            q,
            k,
            v,
            out,
            seq_info,
            scale,
            length,
            True,
            False,
            False,
            0,
            0,
            KV_FORMAT_BF16,
            opts.by_segment,
            ((n, 4, 2),),
            choice=0,
        )
        actual_lds = {}
        try:
            with mock.patch.object(
                sdpa,
                "wrap_triton",
                side_effect=lambda fn: InspectLaunch(fn, actual_lds),
            ):
                run()
            torch.cuda.synchronize()
        except OutOfResources as error:
            if not (
                n == 64
                and error.name == "shared memory"
                and error.required > error.limit == native_lds_limit
            ):
                raise
            print(f"{label} n={n} UNSUPPORTED_NATIVE_LDS: {error}", flush=True)
            continue
        torch.testing.assert_close(out.float(), want, atol=2e-2, rtol=2e-2)
        print(f"{label} n={n} shared_bytes={actual_lds} FP32=PASS", flush=True)
        for _ in range(opts.warmup):
            run()
        torch.cuda.synchronize()
        if opts.graph:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run()
            runs[n] = graph.replay
        else:
            runs[n] = run
    if not runs:
        raise RuntimeError(f"{label} neither launch fits the native limit")
    torch.cuda.synchronize()
    samples = {n: [] for n in runs}
    order = list(runs)
    for i in range(opts.samples):
        for n in (order if i % 2 == 0 else reversed(order)):
            samples[n].append(elapsed_us(runs[n], opts.iters))
    for n, values in samples.items():
        print(
            f"{label} n={n} median_us={statistics.median(values):.3f} "
            f"min_us={min(values):.3f} max_us={max(values):.3f}",
            flush=True,
        )
    if len(samples) == 2:
        print(
            f"{label} ratio_n32_over_n64={statistics.median(samples[32]) / statistics.median(samples[64]):.3f}",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lengths", type=int, nargs="+", default=[512, 4096, 32768])
    p.add_argument("--batch", type=int, nargs="+", default=[1, 8])
    p.add_argument("--heads", nargs="+", default=["8:2", "32:2"], help="Hq:Hkv list")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--samples", type=int, default=7)
    p.add_argument("--iters", type=int, default=25)
    p.add_argument("--by-segment", action="store_true")
    p.add_argument(
        "--graph", action="store_true", help="Time graph replay, if supported"
    )
    p.add_argument("--expect-arch", help="Optional required AMD arch, e.g. gfx950")
    opts = p.parse_args()
    heads = [tuple(map(int, hs.split(":"))) for hs in opts.heads]
    assert all(hkv > 0 and hq > 0 and hq % hkv == 0 for hq, hkv in heads)
    assert (
        all(n > 0 for n in (*opts.lengths, opts.samples, opts.iters))
        and opts.warmup >= 0
    )
    assert all(1 <= n <= 64 for n in opts.batch)
    assert (
        torch.version.hip is not None and torch.cuda.is_available()
    ), "ROCm GPU required"
    torch.manual_seed(12)
    torch.set_float32_matmul_precision("highest")
    index = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    native = driver.active.utils.get_device_properties(index)
    if opts.expect_arch:
        assert native["arch"].split(":", 1)[0] == opts.expect_arch, native
    print(
        f"torch={torch.__version__} hip={torch.version.hip} triton={triton.__version__} "
        f"device={props.name} arch={native['arch']} cu={props.multi_processor_count} "
        f"native_max_shared_bytes={native['max_shared_mem']} graph={opts.graph}",
        flush=True,
    )
    print(
        "Timings cover decode and reduction, on warm reused KV; no artificial LDS cap.",
        flush=True,
    )
    native_lds_limit = native["max_shared_mem"]
    assert native_lds_limit > 0
    for length, batch, (hq, hkv) in itertools.product(opts.lengths, opts.batch, heads):
        run_case(length, batch, hq, hkv, opts, native_lds_limit)


if __name__ == "__main__":
    main()
