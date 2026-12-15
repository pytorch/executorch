# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Trace-time NVFP4 policy (CPU): in an exported program every linear of an
NVFP4 weight computes with the weight's activation dtype, for every GPU
class, row count and environment, and the same-precision tuning stays."""

import itertools
import operator

import pytest
import torch
import torch.nn.functional as F
from executorch.backends.cuda.nvfp4_tensor import CudaNVFP4Tensor
from executorch.backends.cuda.quantize_op_dispatch import nvfp4_dispatch
from executorch.backends.cuda.quantize_op_dispatch.nvfp4_dispatch import (
    nvfp4_gated_linear,
    nvfp4_policy,
)
from executorch.backends.cuda.tests.nvfp4_test_utils import shards, sweep
from executorch.backends.cuda.triton.kernels import (
    nvfp4_dp4a_gemv,
    nvfp4_gated_gemm,
    nvfp4_output,
    nvfp4_quantized_gemm as kernels,
    nvfp4_small_m_gemm,
)

aten = torch.ops.aten
# aten.mm.dtype: the dequant route's FP32-output matmul (torch.mm out_dtype).
DENSE = (aten.mm.default, aten.mm.dtype, aten.addmm.default, aten.bmm.default)
QDQ = {"nvfp4": torch.ops.triton.nvfp4_act_qdq.default}
# Ops that move an activation without changing its values.
LAYOUT = (
    aten.view.default,
    aten.reshape.default,
    aten.permute.default,
    aten.clone.default,
    aten._to_copy.default,
    aten.expand.default,
)
STATIC_ROWS = (1, 3, 8, 37, 200)
DYNAMIC_ROWS = (64, 4096)
POLICY_VARIABLES = (
    "ET_CUDA_NVFP4_PREFILL_IMPL",
    "ET_CUDA_NVFP4_PREFILL_OUTPUT",
    "ET_CUDA_NVFP4_SMALL_M",
)
POLICIES = sweep(
    [
        dict(zip(POLICY_VARIABLES, values))
        for values in itertools.product(
            ("auto", "kernel", "dequant"), ("input", "fp32"), ("1", "0")
        )
    ],
    [
        {},
        {"ET_CUDA_NVFP4_PREFILL_IMPL": "dequant"},
        {"ET_CUDA_NVFP4_PREFILL_IMPL": "kernel"},
        {"ET_CUDA_NVFP4_PREFILL_OUTPUT": "fp32"},
        {"ET_CUDA_NVFP4_SMALL_M": "0"},
    ],
)


@pytest.fixture(autouse=True)
def default_policy(monkeypatch):
    for name in POLICY_VARIABLES:
        monkeypatch.delenv(name, raising=False)


class Linears(torch.nn.Module):
    """A linear and a gated projection per activation dtype, applied to every
    input (BF16 and FP32, several row counts)."""

    def __init__(self):
        super().__init__()
        nvfp4, up, bf16 = shards(256)
        gate_up = CudaNVFP4Tensor.fuse_along_output([nvfp4, up])
        weights = {
            "nvfp4": nvfp4,
            "bf16": bf16.with_act_dtype("bf16"),
            "gated_nvfp4": gate_up,
            "gated_bf16": gate_up.with_act_dtype("bf16"),
        }
        self.weights = torch.nn.ParameterDict(
            {
                name: torch.nn.Parameter(w, requires_grad=False)
                for name, w in weights.items()
            }
        )

    def forward(self, xs):
        outs = []
        for x in xs:
            for name, w in self.weights.items():
                if name.startswith("gated"):
                    outs.append(nvfp4_gated_linear(x, w, *nvfp4_policy()))
                else:
                    outs.append(F.linear(x, w))
        return outs


def source(node):
    while node.target in LAYOUT:
        node = node.args[0]
    return node


def check_activation(matmul, weight_nodes, act, where):
    operands = matmul.args[1:] if matmul.target is aten.addmm.default else matmul.args
    (activation,) = [
        a for a in operands if isinstance(a, torch.fx.Node) and a not in weight_nodes
    ]
    origin = source(activation)
    if act == "bf16":
        assert origin.target not in QDQ.values(), where
        return
    assert origin.target is operator.getitem, where
    assert origin.args[1] == 0, where
    assert origin.args[0].target is QDQ[act], where


def check_provenance(exported, acts):
    """Walks from each NVFP4 weight's packed codes through any op chain: every
    ``triton`` op that consumes them is an ``nvfp4_<act>_*`` op (or the
    whole-weight dequant), and every dense matmul they reach takes its
    activation from the matching quantize-dequantize op."""
    inputs = exported.graph_signature.inputs_to_parameters
    placeholders = {n.name: n for n in exported.graph.nodes if n.op == "placeholder"}
    consumers = 0
    for name, fqn in inputs.items():
        weight, _, field = fqn.rpartition(".")
        if field != "original0":
            continue
        act = acts[weight.replace("parametrizations.", "")]
        reached, frontier = set(), [placeholders[name]]
        while frontier:
            node = frontier.pop()
            reached.add(node)
            for user in node.users:
                target = user.target
                where = (fqn, user.format_node())
                if isinstance(target, torch._ops.OpOverload) and (
                    target.namespace == "triton"
                ):
                    op = target._opname
                    if op == "nvfp4_dequant":
                        frontier.append(user)
                        continue
                    if op == "nvfp4_silu_mul":
                        # SiLU-gating of a gated linear's FP32 output.
                        continue
                    assert op.startswith(f"nvfp4_{act}_"), where
                    consumers += 1
                elif target in DENSE:
                    check_activation(user, reached, act, where)
                    consumers += 1
                else:
                    frontier.append(user)
    assert consumers


def export(native, dynamic, monkeypatch):
    monkeypatch.setattr(nvfp4_dispatch, "_has_native_fp4", lambda: native)
    for module in (kernels, nvfp4_small_m_gemm, nvfp4_gated_gemm):
        monkeypatch.setattr(module, "_has_native_fp4_conversion", lambda: native)
    model = Linears().eval()
    acts = {f"weights.{n}": w.act_dtype for n, w in model.weights.items()}
    rows = DYNAMIC_ROWS if dynamic else STATIC_ROWS
    xs = [torch.randn(m, 256, dtype=torch.bfloat16) for m in rows]
    xs += [torch.randn(m, 256) for m in rows[:2]]
    shapes = None
    if dynamic:
        shapes = (
            [
                {0: torch.export.Dim(f"rows{i}", min=1, max=rows[i % 2])}
                for i in range(len(xs))
            ],
        )
    exported = torch.export.export(model, (xs,), dynamic_shapes=shapes)
    return exported.run_decompositions(), acts


@pytest.mark.parametrize("policy", POLICIES, ids=str)
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("dynamic", [False, True])
def test_exported_linears_compute_with_their_activation_dtype(
    dynamic, native, policy, monkeypatch
):
    for name, value in policy.items():
        monkeypatch.setenv(name, value)
    exported, acts = export(native, dynamic, monkeypatch)
    check_provenance(exported, acts)


def test_provenance_check_detects_unquantized_activations(monkeypatch):
    # NVFP4 prefill on the BF16-activation GEMM fails the check.
    def bf16_gemm(x, qdata, scale, pts, static_scale, output_dtype=None, **kwargs):
        return kernels.nvfp4_bf16_gemm(
            x, qdata, scale, pts, output_dtype=output_dtype, **kwargs
        )

    monkeypatch.setattr(kernels, "nvfp4_nvfp4_gemm", bf16_gemm)
    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_IMPL", "kernel")
    monkeypatch.setenv("ET_CUDA_NVFP4_SMALL_M", "0")
    exported, acts = export(False, False, monkeypatch)
    with pytest.raises(AssertionError, match="nvfp4_bf16_gemm"):
        check_provenance(exported, acts)


def test_provenance_check_detects_a_dequant_route_without_quantizer(monkeypatch):
    monkeypatch.setenv("ET_CUDA_NVFP4_PREFILL_IMPL", "dequant")
    monkeypatch.setattr(
        kernels,
        "nvfp4_act_qdq",
        lambda x, scale, fold_global_scale=False: (
            x,
            x.new_ones(x.shape[0], dtype=torch.float32),
        ),
    )
    exported, acts = export(False, False, monkeypatch)
    with pytest.raises(AssertionError, match="mm"):
        check_provenance(exported, acts)


def test_same_precision_tuning_is_kept():
    # Each op still tunes split-K and its kernel configurations; only timing
    # one activation dtype against another is gone.
    assert kernels.SPLIT_K_CANDIDATES == (1, 2, 4, 8, 16, 32)
    gemv = kernels._gemv.configs
    assert len(gemv) == 60
    assert {(16, 1024, 8), (32, 256, 4)} <= {
        (c.kwargs["BN"], c.kwargs["BK"], c.num_warps) for c in gemv
    }
    assert {c.kwargs["HALF2"] for c in gemv} == {False, True}
    assert len(kernels._w4a16.configs) == 36
    assert len(kernels._w4a4.configs) == 54
    assert len(nvfp4_dp4a_gemv._dp4a_gemv.configs) == 24
    assert nvfp4_output.NVFP4_DECODE_MAX_ROWS == 4
    assert nvfp4_output.NVFP4_FUSED_PREFILL_MAX_ROWS == 128
    assert nvfp4_output.NVFP4_FUSED_PREFILL_MAX_DYNAMIC_ROWS == 64
    small_m = nvfp4_small_m_gemm
    assert small_m.SMALL_M_BUCKETS == (2, 4, 8, 16, 32, 64)
    assert small_m.SMALL_M_SPLITS == (1, 2, 4, 8, 16)
    assert len(small_m._CANDIDATES) == 2 * len(small_m.SMALL_M_SPLITS)
    assert len(small_m._w4a16_permute.configs) == 36
    assert len(small_m._gemv_rows.configs) == 12
    assert len(small_m._W4A4_SMALL.configs) == 23
    assert nvfp4_dispatch._NATIVE_SMALL_M_MAX_ROWS == 16
