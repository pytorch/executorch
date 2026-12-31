# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Generate the Helion kernels ``mlx::packed_8da4w_linear_helion`` lowers to.

    python -m executorch.backends.mlx.helion.tools.generate_packed_int4_kernels \\
        executorch.examples.models.muse_glimmer.helion_kernels.m5_max_8da4w \\
        /tmp/m5_max_8da4w_kernels.json

Imports the target module: its ``HELION`` and ``GPU``, the Helion commit and
the GPU (Metal device name) it must be captured with, and its ``GROUP``,
``REQUIRES_NAX`` and ``KERNELS``,
per weight shape (N, K) a pipeline per row count. A pipeline is its launches
in order, each a Helion kernel (``module:function``, such as those of
``codegen/packed_8da4w_kernels.py``) at a config, with its arguments' shapes,
dtypes and sources: ``SOURCES``, an earlier launch's output, or None for one
it writes in place. Each launch is captured with Helion at those exact shapes
(``codegen/capture.py``: the Metal source and grid, nothing compiled or run;
needs Helion and an MPS device), as Helion's Metal kernels keep their tuned
tiling only with every size known: a pipeline serves its row count only, and
every other row count keeps the operator's lowering. The target's
``REQUIRES_NAX`` says which side of the runtime's NAX check its kernels run
on: where it finds NAX, or only where it finds none. The JSON it writes is
what ``custom_kernel_ops/packed_int4_linear_helion.py`` loads at export.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from executorch.backends.mlx.helion.registry import dtype_name
from executorch.backends.mlx.helion.tools.generate_cache_kernels import (
    capture_gpu,
    helion_commit,
)

#: Where a launch reads a tensor from: the activation ``x``, its FP16 codes
#: ``xq`` and their FP32 scales ``s`` (the operator's
#: ``activation_codes_fp16``), the operator's unsigned INT4 ``codes`` (even k
#: in the low nibble), its group-major ``scale`` and ``offset``, or an
#: earlier launch's output (``launch<i>.<name>``).
SOURCES = ("x", "norm_w", "xq", "s", "codes", "scale", "offset")


def _launch(name, kernel, config, mk, inputs_from) -> Dict[str, Any]:
    return {
        "name": name,
        "kernel": kernel,
        "config": config,
        "source": mk.source,
        "header": mk.header,
        "input_names": list(mk.input_names),
        "inputs_from": inputs_from,
        "output_names": list(mk.output_names),
        "output_shapes": [list(s) for s in mk.output_shapes],
        "output_dtypes": [dtype_name(d) for d in mk.output_dtypes],
        "threadgroup": list(mk.threadgroup),
        "grid": list(mk.grid),
    }


def capture(req: Dict[str, Any], args: Sequence[Tuple[List[int], str]]) -> Any:
    """The launch ``req`` captured on placeholder tensors of ``args``' shapes
    and dtypes, as MLX takes it (imported here: the capture imports Helion)."""
    from executorch.backends.mlx.helion.codegen import capture as helion_capture

    tensors = [
        torch.zeros(shape, dtype=getattr(torch, dtype), device=helion_capture.DEV)
        for shape, dtype in args
    ]
    return helion_capture.capture_launch(req, tensors).to_mlx(init_value=None)


def _capture_stage_launch(
    label: str, launch: Dict[str, Any], stage_idx: int, launch_name: str
) -> Dict[str, Any]:
    module, kernel = launch["kernel"].split(":")
    fn = vars(importlib.import_module(module))[kernel]
    params = list(inspect.signature(fn).parameters)
    args = launch["args"]
    if sorted(args) != sorted(params):
        raise ValueError(f"{label}: {kernel} takes {params}, given {sorted(args)}")
    for p in params:
        src = args[p][2]
        if src is not None and src not in SOURCES:
            at, _, out_name = src.partition(".")
            j = int(at.removeprefix("launch")) if at.startswith("launch") else -1
            if not 0 <= j < stage_idx or not out_name:
                raise ValueError(f"{label}: reads invalid source {src}")
    req = {"module": module, "kernel": kernel, "config": launch["config"]}
    mk = capture(req, [args[p][:2] for p in params])
    read = list(mk.input_names)
    if any(args[p][2] is None for p in read):
        raise ValueError(f"{label}: reads an argument with no source")
    inputs_from = [args[p][2] for p in read]
    return _launch(launch_name, launch["kernel"], launch["config"], mk, inputs_from)


def _capture_fused_prologue_launch(
    name: str, key: str, fused: Dict[str, Any], base_l0: Dict[str, Any]
) -> Dict[str, Any]:
    fused_launch = _capture_stage_launch(
        f"{name}/{key}", fused, stage_idx=0, launch_name=f"{name}_{key}"
    )
    for field in ("output_names", "output_shapes", "output_dtypes"):
        if fused_launch[field] != base_l0[field]:
            raise ValueError(
                f"{name}/{key}: {field} {fused_launch[field]} != "
                f"launch0 {base_l0[field]}"
            )
    return fused_launch


def pipeline_spec(name: str, pipeline: Dict[str, Any]) -> Dict[str, Any]:
    """A pipeline of kernels for one row count: each launch a kernel at a
    config, captured at its arguments' exact shapes, the tensors it reads
    wired from ``SOURCES`` or an earlier launch's outputs (byte views: a
    source's shape is the launch's own), and ``output`` the launch output
    that is the linear's result."""
    launches = [
        _capture_stage_launch(f"{name}: launch {i}", launch, i, f"{name}_l{i}")
        for i, launch in enumerate(pipeline["launches"])
    ]
    at, _, out_name = pipeline["output"].partition(".")
    last = int(at.removeprefix("launch"))
    if last != len(launches) - 1 or out_name not in launches[last]["output_names"]:
        raise ValueError(
            f"{name}: the result {pipeline['output']} is not the last launch's"
        )
    spec: Dict[str, Any] = {"launches": launches, "output": [last, out_name]}
    for key in ("rmsnorm_launch", "swiglu_launch"):
        fused = pipeline.get(key)
        if fused is not None:
            spec[key] = _capture_fused_prologue_launch(name, key, fused, launches[0])
    return spec


def check_capture(target, gpu: str) -> None:
    """Refuse to capture ``target`` on any GPU but the one it is pinned for
    (``GPU``, a Metal device name: Helion writes a kernel for the GPU that
    captures it) or with any Helion but the commit it pins (``HELION``: its
    pipelines are checked against the formula with that commit's kernels, and
    another commit may write them differently). Both pins are read from the
    imported module, whatever name it was imported by."""
    if gpu != target.GPU:
        raise RuntimeError(
            f"{target.__name__} is pinned for {target.GPU}; capture it there, "
            f"not on {gpu or 'this GPU'}"
        )
    installed = helion_commit()
    if installed != target.HELION:
        raise RuntimeError(
            f"{target.__name__} pins Helion {target.HELION}, not the installed "
            f"{installed}: pip install --no-deps "
            f"'helion @ git+https://github.com/pytorch/helion.git@{target.HELION}'"
        )


def generate(target) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for (n, k), pipelines in target.KERNELS.items():
        exact = [
            {
                "rows": rows,
                **pipeline_spec(f"packed_8da4w_helion_n{n}_k{k}_m{rows}", pipeline),
            }
            for rows, pipeline in sorted(pipelines.items())
        ]
        out[f"{n},{k},{target.GROUP}"] = {"exact": exact, "nax": target.REQUIRES_NAX}
    return out


def main(argv: Optional[Tuple[str, ...]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("target", help="module with GROUP, REQUIRES_NAX and KERNELS")
    ap.add_argument("out", type=Path, help="kernels JSON to write")
    a = ap.parse_args(argv)
    target = importlib.import_module(a.target)
    check_capture(target, capture_gpu())
    kernels = generate(target)
    a.out.write_text(json.dumps(kernels, sort_keys=True))
    count = sum(len(v["exact"]) for v in kernels.values())
    print(f"wrote {count} pipelines for {len(kernels)} weight shapes to {a.out}")


if __name__ == "__main__":
    main()
