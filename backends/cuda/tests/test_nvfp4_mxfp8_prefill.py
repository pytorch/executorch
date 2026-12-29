# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""``act_dtype="mxfp8_prefill"``: per linear, exactly the ``bf16`` path for an
M statically at most ``MXFP8_PREFILL_BF16_MAX_ROWS`` and exactly the
``mxfp8`` path for any other M."""

import io
import tempfile
from pathlib import Path

import executorch.backends.cuda.quantize_op_dispatch  # noqa: F401
import pytest
import torch
import torch.nn.functional as F
from executorch.backends.cuda.nvfp4_tensor import ACT_DTYPES, CudaNVFP4Tensor
from executorch.backends.cuda.quantize_op_dispatch import nvfp4_dispatch
from executorch.backends.cuda.quantize_op_dispatch.nvfp4_dispatch import (
    MXFP8_PREFILL_BF16_MAX_ROWS,
    nvfp4_gated_linear,
    nvfp4_policy,
)

CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)
POLICY_VARIABLES = (
    "ET_CUDA_NVFP4_PREFILL_OUTPUT",
    "ET_CUDA_NVFP4_PREFILL_IMPL",
    "ET_CUDA_NVFP4_SMALL_M",
)
# (rows of the example input, upper bound of a dynamic M or None for a static
# M, the path the M class takes)
M_CLASSES = [
    (1, None, "bf16"),
    (4, None, "bf16"),
    (16, None, "bf16"),
    (17, None, "bf16"),
    (64, None, "bf16"),
    (65, None, "mxfp8"),
    (200, None, "mxfp8"),
    (8, 16, "bf16"),
    (32, 64, "bf16"),
    (32, 65, "mxfp8"),
    (64, 4096, "mxfp8"),
    (64, "unbounded", "mxfp8"),
]


@pytest.fixture(autouse=True)
def default_policy(monkeypatch):
    for name in POLICY_VARIABLES:
        monkeypatch.delenv(name, raising=False)


def weight(act, n=64, k=256, seed=0, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    q = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8)
    s = torch.randint(40, 56, (n, k // 16), generator=g, dtype=torch.uint8)
    return CudaNVFP4Tensor(
        q.to(device),
        s.to(device),
        torch.tensor([0.5], device=device),
        act_dtype=act,
        global_scale=torch.tensor([2.0], device=device),
    )


def gate_up(act, device="cpu"):
    return CudaNVFP4Tensor.fuse_along_output(
        [weight(act, device=device), weight(act, seed=1, device=device)]
    )


def as_act(w, act):
    return CudaNVFP4Tensor(
        w.qdata,
        w.scale,
        w.per_tensor_scale,
        act_dtype=act,
        global_scale=w.global_scale,
    )


class _Linear(torch.nn.Module):
    def __init__(self, w, gated=False):
        super().__init__()
        self.gated = gated
        self.register_buffer("weight", w)

    def forward(self, x):
        if self.gated:
            return nvfp4_gated_linear(x, self.weight, *nvfp4_policy())
        return F.linear(x, self.weight)


def dynamic_shapes(upper):
    if upper is None:
        return None
    if upper == "unbounded":
        return ({0: torch.export.Dim("m", min=1)},)
    return ({0: torch.export.Dim("m", min=1, max=upper)},)


def exported_graph(module, x, upper):
    ep = torch.export.export(
        module, (x,), dynamic_shapes=dynamic_shapes(upper), strict=True
    ).run_decompositions({})
    return [(node.op, str(node.target)) for node in ep.graph.nodes]


def triton_ops(graph):
    return {
        target.split(".")[1]
        for op, target in graph
        if op == "call_function" and target.startswith("triton.")
    }


def test_act_dtype_attribute():
    assert "mxfp8_prefill" in ACT_DTYPES
    assert MXFP8_PREFILL_BF16_MAX_ROWS == 64
    w = weight("mxfp8_prefill")
    assert w.to(torch.float32).act_dtype == "mxfp8_prefill"
    assert gate_up("mxfp8_prefill").act_dtype == "mxfp8_prefill"
    buffer = io.BytesIO()
    torch.save(w, buffer)
    buffer.seek(0)
    assert torch.load(buffer, weights_only=True).act_dtype == "mxfp8_prefill"
    with pytest.raises(ValueError, match="K % 32"):
        weight("mxfp8_prefill", k=48)
    with pytest.raises(RuntimeError, match="transposing"):
        w.t()
    for act in ("nvfp4", "mxfp8_prefill"):
        with pytest.raises(ValueError, match="route only"):
            w.routed_as(act)
    routed = w.routed_as("bf16")
    assert routed.act_dtype == "bf16" and w.act_dtype == "mxfp8_prefill"
    assert routed.qdata is w.qdata and routed.global_scale is w.global_scale


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("rows,upper,path", M_CLASSES)
def test_export_takes_exactly_one_existing_path(
    rows, upper, path, gated, native, monkeypatch
):
    """The traced graph equals, node for node, the graph of the same weight
    with ``act_dtype`` = the M class's path, with and without native FP4."""
    monkeypatch.setattr(nvfp4_dispatch, "_has_native_fp4", lambda: native)
    make = gate_up if gated else weight
    x = torch.randn(rows, 256, dtype=torch.bfloat16)
    graph = exported_graph(_Linear(make("mxfp8_prefill"), gated), x, upper)
    assert graph == exported_graph(_Linear(make(path), gated), x, upper)
    ops = triton_ops(graph) - {"nvfp4_silu_mul"}
    if path == "bf16":
        assert ops and all(op.startswith("nvfp4_bf16_") for op in ops), ops
    else:
        assert ops == {"nvfp4_mxfp8"}, ops


@pytest.mark.parametrize(
    "env",
    [
        {"ET_CUDA_NVFP4_PREFILL_IMPL": "dequant"},
        {"ET_CUDA_NVFP4_PREFILL_IMPL": "kernel"},
        {"ET_CUDA_NVFP4_SMALL_M": "0"},
        {"ET_CUDA_NVFP4_PREFILL_OUTPUT": "fp32"},
    ],
)
@pytest.mark.parametrize(
    "rows,upper,path",
    [(4, None, "bf16"), (32, 64, "bf16"), (200, None, "mxfp8")],
)
def test_every_policy_keeps_the_path(rows, upper, path, env, monkeypatch):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    x = torch.randn(rows, 256, dtype=torch.bfloat16)
    graph = exported_graph(_Linear(weight("mxfp8_prefill")), x, upper)
    assert graph == exported_graph(_Linear(weight(path)), x, upper)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("rows", [1, 4, 16, 64, 65, 200])
def test_cpu_fallback_matches_the_path_reference(rows, gated, dtype):
    """Real CPU tensors route by their concrete M: the result is bit-equal to
    the same weight's with ``bf16`` (M <= 64) or ``mxfp8`` activations,
    and the two references differ."""
    make = gate_up if gated else weight
    path = "bf16" if rows <= MXFP8_PREFILL_BF16_MAX_ROWS else "mxfp8"
    other = "mxfp8" if path == "bf16" else "bf16"
    x = torch.randn(rows, 256, generator=torch.Generator().manual_seed(rows))
    x = x.to(dtype)

    def run(act):
        if gated:
            return nvfp4_gated_linear(x, make(act), *nvfp4_policy())
        return F.linear(x, make(act))

    out = run("mxfp8_prefill")
    assert out.dtype == dtype
    assert torch.equal(out, run(path))
    assert not torch.equal(out, run(other))


def test_fp16_activations_follow_the_path():
    w = weight("mxfp8_prefill")
    small = torch.randn(4, 256, dtype=torch.float16)
    assert torch.equal(F.linear(small, w), F.linear(small, as_act(w, "bf16")))
    with pytest.raises(TypeError, match="MXFP8"):
        F.linear(torch.randn(65, 256, dtype=torch.float16), w)


class _Toy(torch.nn.Module):
    """One attention-like projection and an output projection."""

    def __init__(self, act, device):
        super().__init__()
        self.register_buffer("qkv", weight(act, 128, 256, device=device))
        self.register_buffer("o", weight(act, 256, 128, seed=1, device=device))

    def forward(self, x):
        return F.linear(F.linear(x, self.qkv), self.o)


def toy_programs(module, device):
    """A static M = 1 decode method and a prefill method whose dynamic M is
    bounded by 256."""
    decode = torch.export.export(
        module, (torch.randn(1, 256, dtype=torch.bfloat16, device=device),)
    )
    prefill = torch.export.export(
        module,
        (torch.randn(96, 256, dtype=torch.bfloat16, device=device),),
        dynamic_shapes=({0: torch.export.Dim("m", min=1, max=256)},),
    )
    return {"decode": decode, "prefill": prefill}


def test_toy_methods_take_both_paths():
    programs = toy_programs(_Toy("mxfp8_prefill", "cpu"), "cpu")
    ops = {
        name: triton_ops([(n.op, str(n.target)) for n in ep.graph.nodes])
        for name, ep in programs.items()
    }
    assert ops == {"decode": {"nvfp4_bf16_decode"}, "prefill": {"nvfp4_mxfp8"}}


def assert_matches(actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    diff = (actual.float() - expected.float()).abs().max()
    ulp = torch.finfo(torch.bfloat16).eps * expected.float().abs().max()
    assert diff <= 2 * ulp, (diff, ulp)


@CUDA
def test_toy_program_runs_both_paths():
    """Both methods in one ExecuTorch program: decode runs the BF16-activation
    GEMV, prefill the MXFP8 op at every M it is called with (rows <= 64
    included, unlike eager, which routes by the concrete M)."""
    from executorch.backends.cuda.cuda_backend import CudaBackend
    from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
    from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
    from executorch.export.utils import is_fbcode

    module = _Toy("mxfp8_prefill", "cuda").eval()
    programs = toy_programs(module, "cuda")
    lowered = to_edge_transform_and_lower(
        programs,
        partitioner={
            name: [
                CudaPartitioner([CudaBackend.generate_method_name_compile_spec(name)])
            ]
            for name in programs
        },
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    ).to_executorch()
    assert set(lowered.methods) == {"decode", "prefill"}
    if is_fbcode():
        # The in-process runtime in fbcode has no CUDA backend.
        return
    from executorch.runtime import Runtime

    references = {act: _Toy(act, "cuda").eval() for act in ("bf16", "mxfp8")}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "mxfp8_prefill.pte"
        with path.open("wb") as f:
            lowered.write_to_file(f)
        lowered.write_tensor_data_to_file(tmp)
        data = next(Path(tmp).glob("*.ptd"))
        program = Runtime.get().load_program(str(path), data_path=str(data))
        decode = program.load_method("decode")
        x = torch.randn(1, 256, dtype=torch.bfloat16)
        actual = decode.execute([x])[0].cpu()
        assert_matches(actual, references["bf16"](x.cuda()).cpu())
        assert_matches(actual, module(x.cuda()).cpu())
        prefill = program.load_method("prefill")
        for rows in (5, 64, 200):
            x = torch.randn(rows, 256, dtype=torch.bfloat16)
            actual = prefill.execute([x])[0].cpu()
            assert_matches(actual, references["mxfp8"](x.cuda()).cpu())
