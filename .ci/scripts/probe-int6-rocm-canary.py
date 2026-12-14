#!/usr/bin/env python3
"""Branch-only adaptation of the gfx950 Int6 candidate locator."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

CASES = ("k256-m16", "k256-m15", "k5376-m16", "k5376-m15")
CASE_TIMEOUT = 120
REPLAY_TIMEOUT = 360
MISMATCH = 3


def mark(message):
    print(f"[int6-locator] {message}", flush=True)


def check_runtime(torch, triton):
    actual = (
        torch.__version__, torch.version.git_version, torch.version.hip,
        torch.version.rocm, triton.__version__,
    )
    expected = (
        "2.16.0+rocm10.1", "3136e671b6655d0fc6b0ac390914ce030fdb473c",
        "7.16.26385", "10.1.0", "3.9.0",
    )
    if actual != expected or not torch.cuda.is_available():
        raise RuntimeError(f"Wrong dependency tuple or GPU unavailable: {actual}")
    props = torch.cuda.get_device_properties(0)
    target = triton.runtime.driver.active.get_current_target()
    if (
        props.gcnArchName.split(":", 1)[0] != "gfx950"
        or props.warp_size != 64
        or target.backend != "hip"
        or target.arch.split(":", 1)[0] != "gfx950"
    ):
        raise RuntimeError(f"Expected gfx950/wave64 HIP, got {props} {target}")


def run_case(torch, test, case, raw):
    k, m = (int(field[1:]) for field in case.split("-"))
    n, bucket, split = 257, 16, 1
    config = test._sampled(test.legal_configs(bucket, k, split))[4]
    if (config.kwargs, config.num_warps, config.num_stages) != (
        {"BLOCK_M": 16, "BLOCK_N": 64, "PIPELINE_STAGES": 1}, 4, 1,
    ):
        raise RuntimeError(f"Unexpected fifth sampled candidate: {config}")
    mark(f"CASE {case} N={n} split={split} config={config} raw={raw}")

    weights = test.packed_weights(n, k, seed=n ^ k)
    # Match the RNG position at M=15 in the original test.
    if m == 15:
        torch.randn(bucket, k, dtype=torch.bfloat16, device="cuda")
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    torch.cuda.synchronize(0)
    mark("INPUTS_OK")
    ref = test._unit_dq_mm_int6(x, *weights, test.GROUP_SIZE)
    torch.cuda.synchronize(0)
    mark("REFERENCE_OK")

    mark("LAUNCH_BEGIN")
    if raw:
        out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
        strides = [s for t in (x, *weights) for s in t.stride()]
        test.kernels._int6_w6a16_tile_kernel[(5, 1, 1)](
            x, *weights, out, m, n, k, *strides, 0, *out.stride(),
            SPLIT_K=split, **config.kwargs,
            num_warps=config.num_warps, num_stages=config.num_stages,
        )
    else:
        out = test.kernels._launch_w6a16(
            bucket, x, *weights, test.GROUP_SIZE, split_k=split, config=config,
        )
    mark("LAUNCH_RETURN")
    torch.cuda.synchronize(0)
    mark("KERNEL_SYNC_OK")
    if out.shape != (m, n) or out.dtype != torch.bfloat16:
        raise AssertionError(f"Unexpected output: {out.shape}, {out.dtype}")
    try:
        test.assert_close(unittest.TestCase(), out, ref)
    except AssertionError as error:
        # Compare raw only after a clean sync with a numerical mismatch, never
        # after a device fault, signal, timeout or asynchronous validation error.
        torch.cuda.synchronize(0)
        mark(f"SYNCED_NUMERICAL_MISMATCH {error}")
        return MISMATCH
    torch.cuda.synchronize(0)
    mark("NUMERICS_OK")
    return 0


def replay_bucket16(test):
    import pytest

    original_launch = test.kernels._launch_w6a16
    count = 0
    nodeid = (
        "backends/cuda/tests/test_int6_large_quantized_gemm.py::"
        "Int6LargeNumericsTest::test_bucket_16_configs"
    )

    def launch(bucket, x, ql, *args, split_k, config, **kwargs):
        nonlocal count
        count += 1
        replay_mark(
            f"REPLAY index={count} bucket={bucket} M={x.shape[0]} N={ql.shape[0]} "
            f"K={x.shape[1]} split={split_k} config={config} phase=launch"
        )
        out = original_launch(bucket, x, ql, *args, split_k=split_k, config=config, **kwargs)
        replay_mark(f"REPLAY index={count} phase=launch-return; not synchronized by probe")
        return out

    class Result:
        def __init__(self):
            self.calls = []

        def pytest_runtest_logreport(self, report):
            if report.nodeid == nodeid and report.when == "call":
                self.calls.append(report.passed and not hasattr(report, "wasxfail"))

    mark(
        "REPLAY uses stock pytest test and sync points; "
        f"HIP_LAUNCH_BLOCKING={os.environ.get('HIP_LAUNCH_BLOCKING', 'unset')} "
        f"AMD_SERIALIZE_KERNEL={os.environ.get('AMD_SERIALIZE_KERNEL', 'unset')}"
    )
    test.kernels._launch_w6a16 = launch
    result = Result()
    # Pytest captures fd 1; keep phase breadcrumbs in the parent pipe even if
    # a device fault ends the worker before pytest can print a captured report.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1) as live_log:
        def replay_mark(message):
            print(f"[int6-locator] {message}", file=live_log, flush=True)

        # Stop after the first reported failure; don't add device fences here.
        status = pytest.main(
            ["-v", "-x", "-o", "addopts=", "-p", "no:rerunfailures", nodeid],
            plugins=[result],
        )
    if status != 0 or result.calls != [True] or count == 0:
        return 1
    mark(f"REPLAY_PASSED launches={count}")
    return 0


def worker(mode, case):
    import torch
    import triton
    from executorch.backends.cuda.tests import test_int6_large_quantized_gemm as test

    check_runtime(torch, triton)
    if mode == "replay":
        return replay_bucket16(test)
    return run_case(torch, test, case, raw=(mode == "raw"))


def invoke(mode, case, tmp):
    time_limit = REPLAY_TIMEOUT if mode == "replay" else CASE_TIMEOUT
    work = Path(tmp) / f"{mode}-{case or 'bucket16'}"
    env = dict(
        os.environ, PYTHONDONTWRITEBYTECODE="1", HIP_VISIBLE_DEVICES="0",
        CUDA_VISIBLE_DEVICES="0", TORCHINDUCTOR_COMPILE_THREADS="1",
        TORCHINDUCTOR_CACHE_DIR=str(work / "inductor"), TRITON_CACHE_DIR=str(work / "triton"),
    )
    env.pop("PYTEST_ADDOPTS", None)
    cmd = ["timeout", "--kill-after=5s", f"{time_limit}s", sys.executable,
           "-u", str(Path(__file__).resolve()), "--worker", mode]
    if case is not None:
        cmd.extend(["--case", case])
    mark(f"START mode={mode} case={case} max_seconds={time_limit}")
    seen = set()
    with subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        errors="replace", bufsize=1,
    ) as child:
        for line in child.stdout:
            print(line, end="", flush=True)
            for phase in ("KERNEL_SYNC_OK", "SYNCED_NUMERICAL_MISMATCH", "NUMERICS_OK", "REPLAY_PASSED"):
                if line.startswith(f"[int6-locator] {phase}"):
                    seen.add(phase)
        status = child.wait()
    mark(f"EXIT mode={mode} case={case} status={status}")
    if status == MISMATCH and not {"KERNEL_SYNC_OK", "SYNCED_NUMERICAL_MISMATCH"} <= seen:
        mark("Unverified numerical failure; do not launch raw")
        return 1
    if status == 0 and ("REPLAY_PASSED" if mode == "replay" else "NUMERICS_OK") not in seen:
        mark("Missing successful completion marker")
        return 1
    return status


def diagnose(tmp):
    for case in CASES:
        status = invoke("eager", case, tmp)
        if status == MISMATCH:
            raw_status = invoke("raw", case, tmp)
            mark(f"FIRST_FAILURE case={case} eager_status={status} raw_status={raw_status}")
            return 1
        if status != 0:
            mark(f"STOP case={case} status={status}; no raw launch after unsafe or unknown result")
            return 1
    mark("ISOLATED_CASES_PASSED; replaying the original bucket-16 test only")
    return invoke("replay", None, tmp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("eager", "raw", "replay"), help=argparse.SUPPRESS)
    parser.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.worker in ("eager", "raw")) != (args.case is not None):
        parser.error("Select one case for an eager/raw worker only")
    if not (
        os.environ.get("GITHUB_ACTIONS") == "true"
        and os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
        and os.environ.get("GITHUB_REPOSITORY") == "pytorch/executorch"
        and os.environ.get("GITHUB_REF") == "refs/heads/diagnostic/torch216-rocm101-followup-ac43fca1"
    ):
        parser.error("Only the exact official same-repo workflow can run this probe")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, timeout=10).strip()
    if sha != os.environ.get("GITHUB_SHA"):
        parser.error("Checkout does not match the reviewed event SHA")
    if os.environ.get("INT6_LARGE_TEST_ALL_CONFIGS") == "1":
        parser.error("Use stock sampled configurations")
    if args.worker:
        return worker(args.worker, args.case)
    with tempfile.TemporaryDirectory(prefix="et-int6-probe-") as tmp:
        return diagnose(tmp)


if __name__ == "__main__":
    sys.exit(main())
