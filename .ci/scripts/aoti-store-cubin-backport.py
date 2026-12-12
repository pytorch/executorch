#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Apply or exercise the diagnostic AOTInductor store_cubin backport."""

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import re
import stat
import sys
import sysconfig
import tempfile
import weakref
from collections import Counter
from pathlib import Path
from types import CodeType

UPSTREAM_COMMIT = "24301e2cc1a28005584f72420ae4e79b274eefb3"
UPSTREAM_PARENT = "8646abda04925953cd39f3103cd42e894dcdf3af"
UPSTREAM_PR = 199627
UPSTREAM_URL = f"https://github.com/pytorch/pytorch/commit/{UPSTREAM_COMMIT}"
UPSTREAM_REGRESSION = "test/inductor/test_aot_inductor.py"
UPSTREAM_PATCH_SHA256 = (
    "6e9e6e1bbf2ed04601f49278f5cf498ef9042e70294a36e91d6e8bd6df64e7f2"
)
UPSTREAM_REGRESSION_SHA256 = (
    "e549413bc63bcaff8f8c94909b0d4a194aedd38fdcc3053779e0a091e97b2395"
)
HUNK = "CachingAutotuner.run: do not cache a launcher with store_cubin"
TORCH_SOURCE = Path("_inductor/runtime/triton_heuristics.py")
EXPECTED_SHA_ENV = "AOTI_BACKPORT_EXPECTED_SHA256"
PREIMAGE = b"""        if (
            self._cached_launcher is None
            and self._cache_eligible
            and not benchmark_run
            and not debug_mode
            and not autograd_profiler._is_profiler_enabled
            and len(self.launchers) == 1
        ):
            self._cached_launcher = self._build_fast_launcher(launcher) or launcher
"""
UPSTREAM_INSERTION = b"""            # The fast path skips save_gpu_kernel. A later AOTI compile that reuses
            # this kernel must save its params again, because CudaKernelParamCache
            # is keyed by kernel name and shared by every compile in the process.
            and not launcher.store_cubin
"""
POSTIMAGE = PREIMAGE.replace(b"        ):\n", UPSTREAM_INSERTION + b"        ):\n")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def upstream_identity():
    return {
        "upstream_commit": UPSTREAM_COMMIT,
        "upstream_parent": UPSTREAM_PARENT,
        "upstream_pr": UPSTREAM_PR,
        "upstream_url": UPSTREAM_URL,
        "upstream_patch_sha256": UPSTREAM_PATCH_SHA256,
        "upstream_regression_patch_sha256": UPSTREAM_REGRESSION_SHA256,
    }


def verify_upstream(directory):
    commit = json.loads((directory / "pytorch-upstream-commit.json").read_bytes())
    compare = json.loads((directory / "pytorch-upstream-compare.json").read_bytes())
    if commit.get("sha") != UPSTREAM_COMMIT or commit.get("parents") != [
        UPSTREAM_PARENT
    ]:
        raise ValueError("unexpected upstream commit or parent")
    if (
        compare.get("merge_base") != UPSTREAM_COMMIT
        or compare.get("status") != "ahead"
        or compare.get("behind_by") != 0
        or not isinstance(compare.get("ahead_by"), int)
        or compare["ahead_by"] <= 0
    ):
        raise ValueError("saved compare does not show upstream commit as an ancestor")

    files = commit["files"]
    if len(files) != 2:
        raise ValueError("unexpected upstream commit file count")
    patches = {entry["filename"]: entry["patch"].encode() for entry in files}
    runtime = patches.get(f"torch/{TORCH_SOURCE}", b"")
    if (
        sha256(runtime) != UPSTREAM_PATCH_SHA256
        or sha256(patches.get(UPSTREAM_REGRESSION, b"")) != UPSTREAM_REGRESSION_SHA256
    ):
        raise ValueError("unexpected upstream runtime or regression diff")
    lines = runtime.splitlines(keepends=True)[1:]
    before = b"".join(line[1:] for line in lines if line.startswith(b" "))
    after = b"".join(line[1:] for line in lines)
    # The diff has trailing context outside our replacement, and no removals.
    before = before.removesuffix(b"        return result")
    after = after.removesuffix(b"        return result")
    if not PREIMAGE.endswith(before) or not POSTIMAGE.endswith(after):
        raise ValueError("backport preimage/postimage does not match the upstream hunk")
    print(
        json.dumps(
            {
                "event": "aoti_store_cubin_upstream_verified",
                **upstream_identity(),
                "compare": compare,
                "hunk": HUNK,
            },
            sort_keys=True,
        ),
        flush=True,
    )


def hunk_offset(source, hunk):
    if source.count(hunk) != 1:
        raise ValueError("expected exactly one byte-for-byte launcher hunk")
    offset = source.index(hunk)
    first_line = source.count(b"\n", 0, offset) + 1
    last_line = first_line + hunk.count(b"\n") - 1
    tree = ast.parse(source, filename=str(TORCH_SOURCE))
    classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "CachingAutotuner"
    ]
    if len(classes) != 1:
        raise ValueError("expected one top-level CachingAutotuner class")
    runs = [
        node
        for node in classes[0].body
        if isinstance(node, ast.FunctionDef) and node.name == "run"
    ]
    if len(runs) != 1 or not any(
        isinstance(node, ast.If)
        and node.col_offset == 8
        and node.lineno == first_line
        and node.end_lineno == last_line
        for node in runs[0].body
    ):
        raise ValueError("launcher hunk is not the expected if in CachingAutotuner.run")
    return offset


def patched_source(before):
    if POSTIMAGE in before:
        raise ValueError("store_cubin postimage already present; refusing to patch")
    offset = hunk_offset(before, PREIMAGE)
    after = before[:offset] + POSTIMAGE + before[offset + len(PREIMAGE) :]
    if PREIMAGE in after or hunk_offset(after, POSTIMAGE) != offset:
        raise ValueError("postimage validation failed")
    if after.replace(POSTIMAGE, PREIMAGE, 1) != before:
        raise ValueError("postimage changes bytes outside the expected hunk")
    return after


def disposable_prefix():
    prefix = Path(sys.prefix).resolve(strict=True)
    conda = os.environ.get("CONDA_PREFIX")
    venv = os.environ.get("VIRTUAL_ENV")
    conda_exe = os.environ.get("CONDA_EXE")
    active_conda = (
        conda
        and Path(conda).resolve() == prefix
        and (prefix / "conda-meta/history").is_file()
        and os.environ.get("CONDA_DEFAULT_ENV") not in (None, "base", "root")
        and (not conda_exe or Path(conda_exe).resolve().parent.parent != prefix)
    )
    active_venv = (
        venv
        and Path(venv).resolve() == prefix
        and (prefix / "pyvenv.cfg").is_file()
        and prefix != Path(sys.base_prefix).resolve()
    )
    if not (active_conda or active_venv):
        raise ValueError("activate a fresh non-base conda environment or venv first")

    temp_roots = [Path("/tmp"), Path("/var/tmp")]
    if runner_temp := os.environ.get("RUNNER_TEMP"):
        temp_roots.append(Path(runner_temp))
    attested = os.environ.get("AOTI_BACKPORT_DISPOSABLE_PREFIX") == str(prefix)
    if not attested and not any(
        root.resolve() in prefix.parents for root in temp_roots if root.is_absolute()
    ):
        raise ValueError(
            "use a fresh environment under /tmp or RUNNER_TEMP, or explicitly set "
            f"AOTI_BACKPORT_DISPOSABLE_PREFIX={prefix} for a fresh named environment"
        )
    if prefix.stat().st_uid != os.geteuid():
        raise ValueError(f"active environment is not owned by this user: {prefix}")
    return prefix


def torch_source_path(torch, prefix):
    torch_root = Path(torch.__file__).parent
    install_roots = {Path(sysconfig.get_path(key)) for key in ("purelib", "platlib")}
    if (
        torch_root.name != "torch"
        or torch_root.parent not in install_roots
        or prefix not in torch_root.parents
    ):
        raise ValueError(
            f"Torch is not installed in active prefix {prefix}: {torch_root}"
        )

    source = torch_root / TORCH_SOURCE
    spec = importlib.util.find_spec("torch._inductor.runtime.triton_heuristics")
    if (
        spec is None
        or spec.origin is None
        or Path(spec.origin) != source
        or source.resolve(strict=True) != source
        or source.lstat().st_uid != os.geteuid()
        or not stat.S_ISREG(source.lstat().st_mode)
    ):
        raise ValueError(
            f"not an owned regular Torch module in the active env: {source}"
        )
    return source


def torch_provenance(torch):
    commit = torch.version.git_version
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"Torch did not report a full Git commit: {commit!r}")
    return {
        "torch_version": str(torch.__version__),
        "torch_git_version": commit,
        "torch_cuda_version": torch.version.cuda,
        "torch_hip_version": torch.version.hip,
        "python_version": sys.version,
        "python_executable": sys.executable,
        "prefix": sys.prefix,
    }


def patch():
    prefix = disposable_prefix()
    import torch

    provenance = torch_provenance(torch)
    source = torch_source_path(torch, prefix)
    before = source.read_bytes()
    after = patched_source(before)
    mode = stat.S_IMODE(source.stat().st_mode)
    with tempfile.NamedTemporaryFile(dir=source.parent, delete=False) as staged:
        stage = Path(staged.name)
    try:
        stage.write_bytes(after)
        stage.chmod(mode)
        if stage.read_bytes() != after or source.read_bytes() != before:
            raise ValueError(
                "staged postimage or original source changed before install"
            )
        stage.replace(source)
    finally:
        stage.unlink(missing_ok=True)

    installed = source.read_bytes()
    if installed != after:
        raise ValueError("installed source does not match the validated postimage")
    hunk_offset(installed, POSTIMAGE)
    print(
        json.dumps(
            {
                "event": "aoti_store_cubin_backport_applied",
                **provenance,
                "source": str(source),
                **upstream_identity(),
                "hunk": HUNK,
                "preimage_sha256": sha256(PREIMAGE),
                "postimage_sha256": sha256(POSTIMAGE),
                "file_before_sha256": sha256(before),
                "file_after_sha256": sha256(installed),
            },
            sort_keys=True,
        )
    )


def code_child(parent, name):
    children = [
        item
        for item in parent.co_consts
        if isinstance(item, CodeType) and item.co_name == name
    ]
    if len(children) != 1:
        raise ValueError(f"expected one code object for {parent.co_name}.{name}")
    return children[0]


def verify_live_patch():
    expected = os.environ.get(EXPECTED_SHA_ENV)
    if expected is None:
        return
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError(f"{EXPECTED_SHA_ENV} must be a lowercase SHA-256 digest")

    import torch
    from torch._inductor.runtime import triton_heuristics

    source = torch_source_path(torch, Path(sys.prefix).resolve(strict=True))
    if Path(triton_heuristics.__file__) != source:
        raise ValueError("live triton_heuristics module is not the expected Torch file")
    data = source.read_bytes()
    digest = sha256(data)
    if digest != expected:
        raise ValueError(
            f"Torch source SHA-256 mismatch: expected {expected}, got {digest}"
        )
    hunk_offset(data, POSTIMAGE)
    module_code = compile(data, str(source), "exec", dont_inherit=True)
    run_code = code_child(code_child(module_code, "CachingAutotuner"), "run")
    live = triton_heuristics.CachingAutotuner.run
    if (
        live.__globals__ is not vars(triton_heuristics)
        or live.__code__.co_filename != str(source)
        or live.__code__ != run_code
    ):
        raise ValueError("live CachingAutotuner.run differs from verified source bytes")
    print(
        json.dumps(
            {
                "event": "aoti_store_cubin_live_verified",
                "status": "PASS",
                "sha256": digest,
                "source": str(source),
                "method": "CachingAutotuner.run",
            },
            sort_keys=True,
        ),
        flush=True,
    )


def aba():
    with tempfile.TemporaryDirectory(prefix="aoti-store-cubin-aba-") as tmp:
        root = Path(tmp)
        # Share one set of private scratch caches across the entire sequence.
        os.environ.update(
            TORCHINDUCTOR_CACHE_DIR=str(root / "inductor"),
            TRITON_CACHE_DIR=str(root / "triton"),
            CUDA_CACHE_PATH=str(root / "cuda"),
            TORCHINDUCTOR_COMPILE_THREADS="1",
            TORCHINDUCTOR_FX_GRAPH_CACHE="0",
            TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE="0",
            TORCHINDUCTOR_AUTOGRAD_CACHE="0",
            TORCHINDUCTOR_AUTOGRAD_REMOTE_CACHE="0",
            TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE="0",
            TORCHINDUCTOR_BUNDLED_AUTOTUNE_REMOTE_CACHE="0",
        )
        verify_live_patch()
        run_aba(root)


def run_aba(root):
    import torch
    from torch._inductor import aoti_compile_and_package, aoti_load_package
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    if not torch.cuda.is_available():
        raise ValueError("aba requires a CUDA or ROCm GPU")
    print(
        json.dumps(
            {
                "event": "aoti_store_cubin_aba_start",
                **torch_provenance(torch),
                **upstream_identity(),
                "device": str(torch.cuda.get_device_properties(0)),
            },
            sort_keys=True,
        ),
        flush=True,
    )

    class TwoOutputs(torch.nn.Module):
        def forward(self, x):
            return x * 2.0, x * 3.0

    class OneOutput(torch.nn.Module):
        def forward(self, x):
            return x * 2.0

    # Same graphs, shape, and serial A-B-A order as the upstream regression.
    inputs = (torch.randn(64, 128, device="cuda"),)
    save_code = CachingAutotuner.save_gpu_kernel.__code__
    tuner_ids = weakref.WeakKeyDictionary()
    next_id = 0
    saves = {}
    for phase, model in zip(
        ("A1", "B", "A2"), (TwoOutputs(), OneOutput(), TwoOutputs())
    ):
        calls = Counter()

        def observe(frame, event, arg):
            nonlocal next_id
            if event != "call" or frame.f_code is not save_code:
                return
            local = frame.f_locals
            tuner = local["self"]
            if tuner not in tuner_ids:
                next_id += 1
                tuner_ids[tuner] = next_id
            calls[(tuner.inductor_meta["kernel_name"], tuner_ids[tuner])] += 1

        print(f"{phase}: exporting and compiling", flush=True)
        exported = torch.export.export(model, inputs)
        previous_profile = sys.getprofile()
        sys.setprofile(observe)
        try:
            package = aoti_compile_and_package(
                exported,
                package_path=root / f"{phase}.pt2",
                inductor_configs={
                    "compile_threads": 1,
                    "fx_graph_cache": False,
                    "fx_graph_remote_cache": False,
                },
            )
        finally:
            sys.setprofile(previous_profile)
        saves[phase] = calls
        print(
            json.dumps(
                {
                    "event": "aoti_store_cubin_aba_save_calls",
                    "phase": phase,
                    "calls": [
                        {"kernel": name, "autotuner_id": tuner_id, "count": count}
                        for (name, tuner_id), count in sorted(calls.items())
                    ],
                },
                sort_keys=True,
            ),
            flush=True,
        )
        loaded = aoti_load_package(package)
        torch.testing.assert_close(loaded(*inputs), model(*inputs), rtol=0.0, atol=0.0)
        print(f"{phase}: eager parity PASS", flush=True)

    # Observes Python save calls in this thread, not writes or reads of the cache.
    collisions = sorted(
        {
            name
            for name, a_id in saves["A1"].keys() & saves["A2"].keys()
            if any(b_name == name and b_id != a_id for b_name, b_id in saves["B"])
        }
    )
    print(
        json.dumps(
            {
                "event": "aoti_store_cubin_aba_witness",
                "eager_parity": "PASS",
                "same_name_save_with_reused_a_autotuner": collisions,
                "reuse_witness": "OBSERVED" if collisions else "NOT_OBSERVED",
                "scope": "same-thread save_gpu_kernel call entries, not cache contents",
            },
            sort_keys=True,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="For patch, activate a fresh temporary environment or explicitly set "
        "AOTI_BACKPORT_DISPOSABLE_PREFIX to its resolved prefix.",
    )
    parser.add_argument("command", choices=("patch", "aba", "pytest", "provenance"))
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    try:
        if args.command == "pytest":
            sys.path.insert(0, str(Path.cwd()))
            verify_live_patch()
            import pytest

            sys.exit(pytest.main(args.arguments))
        if args.command == "provenance":
            if len(args.arguments) > 1:
                parser.error("provenance takes at most one directory argument")
            directory = (
                Path(args.arguments[0])
                if args.arguments
                else Path(__file__).resolve().parents[3]
            )
            verify_upstream(directory)
        else:
            if args.arguments:
                parser.error(f"{args.command} takes no arguments")
            (patch if args.command == "patch" else aba)()
    except (KeyError, OSError, SyntaxError, ValueError) as exc:
        parser.exit(1, f"{args.command}: {exc}\n")


if __name__ == "__main__":
    main()
