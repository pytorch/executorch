# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Dynamic tensor-shape (Option 2) export tests via VulkanPartitioner.

Exports ONE graph built at the upper-bound seq-len MAXS that the native runtime
(`test/native/test_dynamic_shape.cpp`) then runs at several live S, asserting the
output matches the torch golden and that the static path is unchanged. Numerics
are checked in the native test; this verifies the dynamic export side + writes
goldens.
"""

import copy
import math
import os
import unittest

import torch
from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner
from executorch.backends.webgpu.partitioner import WebGPUPartitioner
from executorch.backends.webgpu.test.ops.test_bool_reduce import (
    BoolReduceFromFloatModule,
)
from executorch.backends.webgpu.test.ops.test_conv1d_pw import Conv1dModule
from executorch.backends.webgpu.test.ops.test_erf import ErfGeluModule
from executorch.backends.webgpu.test.ops.test_gelu import GeluModule
from executorch.backends.webgpu.test.ops.test_mul import MulScalarModule
from executorch.exir import to_edge_transform_and_lower
from executorch.exir.backend.utils import get_delegates, get_non_lowered_nodes

MAXS = 128  # upper bound for the dynamic seq-len dim (within the 1D dispatch cap)
HIDDEN = 64
_Q4_DECODE_ROUTE_SPEC = "webgpu_record_q4gsw_decode_route"


def _rms(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x_f32 = x.to(torch.float32)
    var = x_f32.pow(2).mean(dim=-1, keepdim=True)
    return (x_f32 * torch.rsqrt(var + eps)) * weight


class RmsNormModule(torch.nn.Module):
    def __init__(self, hidden: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.linspace(0.5, 1.5, hidden, dtype=torch.float32)
        )
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms(x, self.weight, self.eps)


class RmsChainModule(torch.nn.Module):
    """rms(rms(x)) — two ops; exercises the resize-cascade (DD-4)."""

    def __init__(self, hidden: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.w1 = torch.nn.Parameter(
            torch.linspace(0.5, 1.5, hidden, dtype=torch.float32)
        )
        self.w2 = torch.nn.Parameter(
            torch.linspace(1.5, 0.5, hidden, dtype=torch.float32)
        )
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms(_rms(x, self.w1, self.eps), self.w2, self.eps)


class RmsResidualModule(torch.nn.Module):
    """rms(x) + x — rms op feeding an add op; proves the cross-op resize cascade."""

    def __init__(self, hidden: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(
            torch.linspace(0.5, 1.5, hidden, dtype=torch.float32)
        )
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms(x, self.w, self.eps) + x


class RmsMulModule(torch.nn.Module):
    """rms(x) * x — exercises the mul op (two same-shape dynamic operands)."""

    def __init__(self, hidden: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(
            torch.linspace(0.5, 1.5, hidden, dtype=torch.float32)
        )
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms(x, self.w, self.eps) * x


class SigmoidModule(torch.nn.Module):
    """sigmoid(x) — elementwise; resize hook recomputes dispatch from live numel."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x)


class LayerNormStatsModule(torch.nn.Module):
    """native_layer_norm returning (out [+ x], mean, rstd), so the live dims of
    all three outputs are checked; the residual add only resizes if they do."""

    def __init__(self, hidden: int, residual: bool) -> None:
        super().__init__()
        self.hidden = hidden
        self.residual = residual
        self.weight = torch.nn.Parameter(torch.linspace(0.5, 1.5, hidden))
        self.bias = torch.nn.Parameter(torch.linspace(-0.25, 0.25, hidden))

    def forward(self, x: torch.Tensor):
        out, mean, rstd = torch.ops.aten.native_layer_norm.default(
            x, [self.hidden], self.weight, self.bias, 1e-5
        )
        return (out + x if self.residual else out), mean, rstd


class MeanKeepdimModule(torch.nn.Module):
    """mean.dim with keepdim=True over the hidden dim and the dynamic S dim, a
    broadcast consumer of the kept dim, and a keepdim=False mean."""

    def forward(self, x: torch.Tensor):
        m = x.mean(dim=-1, keepdim=True)
        return m, x.mean(dim=2, keepdim=True), x - m, x.mean(dim=-1)


class EluSiluModule(torch.nn.Module):
    """elu(x, alpha=0.5) + silu(x) — both unary resize hooks on a dynamic S."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.elu(x, alpha=0.5) + torch.nn.functional.silu(x)


class SwiGluModule(torch.nn.Module):
    def __init__(
        self,
        reverse_inner: bool = False,
        reverse_outer: bool = False,
        extra_gate_consumer: bool = False,
        extra_sigmoid_consumer: bool = False,
        extra_silu_consumer: bool = False,
        expose_intermediates: bool = False,
        graph_output: str = "",
        separate_inputs: bool = False,
        interleaved_projection: bool = False,
        qkv_overlap: bool = False,
        width: int = 8192,
        input_width: int = 64,
        group_size: int = 32,
    ) -> None:
        super().__init__()
        from torchao.quantization.granularity import PerGroup
        from torchao.quantization.quant_api import IntxWeightOnlyConfig, quantize_

        def make_q4(seed: int, output_width: int = width):
            torch.manual_seed(seed)
            linear = torch.nn.Linear(input_width, output_width, bias=False).eval()
            quantize_(
                linear,
                IntxWeightOnlyConfig(
                    weight_dtype=torch.int4, granularity=PerGroup(group_size)
                ),
            )
            return linear

        self.gate_proj = make_q4(0)
        self.up_proj = make_q4(1)
        self.interleaved_proj = make_q4(2) if interleaved_projection else None
        self.overlap_q_proj = make_q4(3, 2048) if qkv_overlap else None
        self.reverse_inner = reverse_inner
        self.reverse_outer = reverse_outer
        self.extra_gate_consumer = extra_gate_consumer
        self.extra_sigmoid_consumer = extra_sigmoid_consumer
        self.extra_silu_consumer = extra_silu_consumer
        self.expose_intermediates = expose_intermediates
        self.graph_output = graph_output
        self.separate_inputs = separate_inputs
        self.interleaved_projection = interleaved_projection
        self.qkv_overlap = qkv_overlap
        self.input_width = input_width

    def forward(self, x: torch.Tensor, up_input: torch.Tensor | None = None):
        overlap_q = torch.sigmoid(self.overlap_q_proj(x)) if self.qkv_overlap else None
        gate = self.gate_proj(x)
        up = self.up_proj(up_input if self.separate_inputs else x)
        sigmoid = torch.sigmoid(gate)
        silu = sigmoid * gate if self.reverse_inner else gate * sigmoid
        interleaved = self.interleaved_proj(x) if self.interleaved_projection else None
        output = up * silu if self.reverse_outer else silu * up
        if self.extra_gate_consumer:
            return output + gate
        if self.extra_sigmoid_consumer:
            return output + sigmoid
        if self.extra_silu_consumer:
            return output + silu
        if self.expose_intermediates:
            return output, gate, sigmoid, silu
        if self.graph_output == "gate":
            return output, gate
        if self.graph_output == "sigmoid":
            return output, sigmoid
        if self.graph_output == "silu":
            return output, silu
        if interleaved is not None:
            return output + interleaved
        if overlap_q is not None:
            return overlap_q, output
        return output


class SelectModule(torch.nn.Module):
    """x.select(0, -1) — negative index resolved live + dynamic output dispatch."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.select(0, -1)


class DynamicExpandCopyModule(torch.nn.Module):
    """expand_copy on a dynamic S: SymInt targets, -1 targets, a bool attention
    mask expanded to [1, -1, S, S] as Hugging Face builds it, and an input of
    fixed shape whose output follows a SymInt target."""

    def forward(self, x: torch.Tensor):
        s = x.shape[2]
        col = x[:, :, :, :1]
        return (
            col.expand(1, 3, s, HIDDEN).clone(),
            (col > 0).expand(1, -1, s, s).float(),
            x[:, :, :1, :1].expand(2, -1, s, -1).clone(),
        )


class ViewFamilyModule(torch.nn.Module):
    """view / unsqueeze / squeeze / clone on a dynamic S, including views with
    two dynamic dims ([S, S]) and a SymInt product (S * S), and flat copies of
    a bool tensor. The live output shapes come from each op's own shape rule."""

    def forward(self, x: torch.Tensor):
        s = x.shape[2]
        a = x.view(s, HIDDEN)
        col = a[:, :1]
        outer = col * col.view(1, s)
        mask = (outer > 0.25).unsqueeze(0)
        return (
            outer.view(1, 1, s, s),
            mask.view(1, s * s).float(),
            outer.view(-1).view(s, s).unsqueeze(0).squeeze(0).clone(),
        )


class SymIntScalarsModule(torch.nn.Module):
    """Positions arange(S) (a SymInt end) and a mean as sum / S (a SymInt
    divisor, lowered to scalar_tensor(sym_size)) on a dynamic S."""

    def forward(self, x: torch.Tensor):
        s = x.shape[2]
        pos = torch.arange(s).float()
        return x + pos[None, None, :, None], x.sum(2, keepdim=True) / s


ATTN_VOCAB = 33
ATTN_HEADS = 4
ATTN_HEAD_DIM = 8
ATTN_MAXS = 16


class TokenAttentionModule(torch.nn.Module):
    """Token ids -> embedding -> heads (view + permute) -> softmax(q q^T) @ q
    (the second bmm contracts over the dynamic S) + full_like -> back to
    [1, S, hidden]: the resize path of a BERT-style encoder block."""

    def __init__(self) -> None:
        super().__init__()
        hidden = ATTN_HEADS * ATTN_HEAD_DIM
        self.emb = torch.nn.Embedding(ATTN_VOCAB, hidden)
        with torch.no_grad():
            self.emb.weight.copy_(
                torch.sin(
                    torch.arange(ATTN_VOCAB * hidden, dtype=torch.float32)
                ).reshape(ATTN_VOCAB, hidden)
            )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        s = tokens.shape[1]
        q = self.emb(tokens).view(1, s, ATTN_HEADS, ATTN_HEAD_DIM).permute(0, 2, 1, 3)
        attn = torch.softmax(q @ q.transpose(-1, -2), dim=-1)
        out = attn @ q + torch.full_like(q, 0.5)
        return out.permute(0, 2, 1, 3).reshape(1, s, ATTN_HEADS * ATTN_HEAD_DIM)


class SplitWithSizesModule(torch.nn.Module):
    """split_with_sizes over the static hidden dim of a dynamic-S input."""

    def forward(self, x: torch.Tensor):
        a, b = torch.split(x, [24, HIDDEN - 24], dim=-1)
        return a * 2.0, b + 1.0


def _ramp(shape) -> torch.Tensor:
    n = 1
    for d in shape:
        n *= d
    return torch.linspace(-1.0, 1.0, n, dtype=torch.float32).reshape(shape)


def _lower_fully_delegated(
    ep,
    label: str,
    compile_options=None,
    *,
    expect_q4_decode_route: bool = False,
    partitioner_cls=VulkanPartitioner,
):
    edge = to_edge_transform_and_lower(
        ep,
        partitioner=[partitioner_cls(compile_options=compile_options)],
    )
    graph = edge.exported_program().graph_module.graph
    delegates = get_delegates(graph)
    portable = get_non_lowered_nodes(graph)
    if len(delegates) != 1:
        raise RuntimeError(f"{label}: expected one delegate, got {len(delegates)}")
    if portable:
        raise RuntimeError(f"{label}: non-lowered nodes: {portable}")
    et = edge.to_executorch()
    delegate_ids = [
        delegate.id
        for plan in et.executorch_program.execution_plan
        for delegate in plan.delegates
    ]
    if delegate_ids != ["VulkanBackend"]:
        raise RuntimeError(f"{label}: serialized delegates: {delegate_ids}")
    route_values = [
        spec.value
        for plan in et.executorch_program.execution_plan
        for delegate in plan.delegates
        for spec in delegate.compile_specs
        if spec.key == _Q4_DECODE_ROUTE_SPEC
    ]
    expected_route_values = [b"\x01"] if expect_q4_decode_route else []
    if route_values != expected_route_values:
        raise RuntimeError(
            f"{label}: {_Q4_DECODE_ROUTE_SPEC}: "
            f"expected {expected_route_values}, got {route_values}"
        )
    return et


def _export(
    model, example_inputs, dynamic_shapes, path: str, partitioner_cls=None
) -> None:
    ep = torch.export.export(model, example_inputs, dynamic_shapes=dynamic_shapes)
    et = _lower_fully_delegated(
        ep, path, partitioner_cls=partitioner_cls or VulkanPartitioner
    )
    with open(path, "wb") as f:
        f.write(et.buffer)
    print(f"Exported {path}")


def _write_goldens(model, prefix: str, out_dir: str, s_values) -> None:
    for s in s_values:
        x = _ramp((1, 1, s, HIDDEN))
        with torch.no_grad():
            g = model(x)
        x.detach().numpy().astype("<f4").tofile(
            os.path.join(out_dir, f"{prefix}.S{s}.input.bin")
        )
        g.detach().numpy().astype("<f4").tofile(
            os.path.join(out_dir, f"{prefix}.S{s}.golden.bin")
        )
        print(f"  golden {prefix} S={s}")


def export_dynamic_conv1d_cases(out_dir: str) -> None:
    """Write one dynamic Conv1d program and live-length runtime fixtures."""
    os.makedirs(out_dir, exist_ok=True)
    max_length = 16
    lengths = (max_length, 9, 5)
    model = Conv1dModule(
        in_channels=3,
        out_channels=4,
        kernel_size=3,
        stride=2,
        padding=1,
        dilation=2,
        bias=True,
    ).eval()
    length_dim = torch.export.Dim("conv1d_length", min=5, max=max_length)
    _export(
        model,
        (_ramp((1, 3, max_length)),),
        {"x": {2: length_dim}},
        os.path.join(out_dir, "dyn_conv1d.pte"),
    )
    for length in lengths:
        x = _ramp((1, 3, length))
        with torch.no_grad():
            golden = model(x)
        prefix = os.path.join(out_dir, f"dyn_conv1d.S{length}")
        x.detach().numpy().astype("<f4").tofile(prefix + ".input.bin")
        golden.detach().numpy().astype("<f4").tofile(prefix + ".golden.bin")


def _wave(shape, s: int) -> torch.Tensor:
    """Deterministic input whose short rows still have O(1) variance. Phase and
    sign depend on `s`, so a smaller input is not a prefix of a larger one and a
    stale output from an earlier run cannot match."""
    n = 1
    for d in shape:
        n *= d
    i = torch.arange(n, dtype=torch.float64)
    x = torch.sin(0.37 * i + 0.1 * s) + 0.25 * torch.cos(1.3 * i - 0.05 * s)
    return ((-1.0) ** s * x).float().reshape(shape)


def _export_multi_output_case(
    model,
    prefix: str,
    out_dir: str,
    shape_of_s,
    dim: int,
    s_dim,
    s_values,
    partitioner_cls=None,
) -> None:
    """Export `model` with input dim `dim` dynamic, then write
    <prefix>.S<s>.input.bin and one <prefix>.S<s>.golden<i>.bin per output."""
    _export(
        model,
        (_wave(shape_of_s(s_dim.max), s_dim.max),),
        {"x": {dim: s_dim}},
        os.path.join(out_dir, f"{prefix}.pte"),
        partitioner_cls=partitioner_cls,
    )
    for s in s_values:
        x = _wave(shape_of_s(s), s)
        with torch.no_grad():
            goldens = copy.deepcopy(model).double()(x.double())
        base = os.path.join(out_dir, f"{prefix}.S{s}.")
        x.numpy().astype("<f4").tofile(base + "input.bin")
        for index, golden in enumerate(goldens):
            golden.numpy().astype("<f4").tofile(base + f"golden{index}.bin")


LAYER_NORM_ROWS_MAX = 70000  # above the 65535 1D grid limit: 2D row grid


def export_dynamic_layer_norm_cases(out_dir: str, s_dim) -> None:
    _export_multi_output_case(
        LayerNormStatsModule(HIDDEN, residual=True),
        "dyn_layer_norm",
        out_dir,
        lambda s: (1, 1, s, HIDDEN),
        2,
        s_dim,
        (MAXS, 125, 7, 1),
    )
    _export_multi_output_case(
        LayerNormStatsModule(4, residual=False),
        "dyn_layer_norm_rows",
        out_dir,
        lambda s: (1, s, 4),
        1,
        torch.export.Dim("ln_rows", min=1, max=LAYER_NORM_ROWS_MAX),
        (LAYER_NORM_ROWS_MAX, 1000, 1),
    )


def export_dynamic_mean_keepdim_cases(out_dir: str, s_dim) -> None:
    _export_multi_output_case(
        MeanKeepdimModule(),
        "dyn_mean_keepdim",
        out_dir,
        lambda s: (1, 1, s, HIDDEN),
        2,
        s_dim,
        (MAXS, 125, 7, 1),
    )


def export_dynamic_gelu_boundary_cases(out_dir: str) -> None:
    """Write a dynamic GELU fixture crossing the old 1D dispatch cap."""
    os.makedirs(out_dir, exist_ok=True)
    max_elements = 4 * 64 * 65535 + 1
    model = GeluModule("none").eval()
    elements_dim = torch.export.Dim("gelu_elements", min=1024, max=max_elements)
    _export(
        model,
        (torch.empty((max_elements,), dtype=torch.float32),),
        {"x": {0: elements_dim}},
        os.path.join(out_dir, "dyn_gelu_2d.pte"),
    )


def export_dynamic_expand_copy_cases(out_dir: str, s_dim) -> None:
    _export_multi_output_case(
        DynamicExpandCopyModule(),
        "dyn_expand_copy",
        out_dir,
        lambda s: (1, 1, s, HIDDEN),
        2,
        s_dim,
        (MAXS, 125, 7, 1),
        partitioner_cls=WebGPUPartitioner,
    )


def export_dynamic_erf_gelu_cases(out_dir: str, s_dim) -> None:
    erf_gelu = ErfGeluModule()
    _export(
        erf_gelu,
        (_ramp((1, 1, MAXS, HIDDEN)),),
        {"x": {2: s_dim}},
        os.path.join(out_dir, "dyn_erf_gelu.pte"),
        partitioner_cls=WebGPUPartitioner,
    )
    _write_goldens(erf_gelu, "dyn_erf_gelu", out_dir, [MAXS, 125, 7, 1])


def export_dynamic_mul_scalar_cases(out_dir: str, s_dim) -> None:
    mul_scalar = MulScalarModule(0.125)
    _export(
        mul_scalar,
        (_ramp((1, 1, MAXS, HIDDEN)),),
        {"x": {2: s_dim}},
        os.path.join(out_dir, "dyn_mul_scalar.pte"),
        partitioner_cls=WebGPUPartitioner,
    )
    _write_goldens(mul_scalar, "dyn_mul_scalar", out_dir, [MAXS, 125, 7, 1])


def export_dynamic_view_family_cases(out_dir: str, s_dim) -> None:
    _export_multi_output_case(
        ViewFamilyModule(),
        "dyn_view_family",
        out_dir,
        lambda s: (1, 1, s, HIDDEN),
        2,
        s_dim,
        (MAXS, 125, 7, 1),
        partitioner_cls=WebGPUPartitioner,
    )


def export_dynamic_bool_reduce_cases(out_dir: str, s_dim) -> None:
    _export_multi_output_case(
        BoolReduceFromFloatModule(),
        "dyn_bool_reduce",
        out_dir,
        lambda s: (1, 1, s, HIDDEN),
        2,
        s_dim,
        (MAXS, 125, 7, 1),
        partitioner_cls=WebGPUPartitioner,
    )


def export_dynamic_symint_scalars_cases(out_dir: str, s_dim) -> None:
    _export_multi_output_case(
        SymIntScalarsModule(),
        "dyn_symint_scalars",
        out_dir,
        lambda s: (1, 1, s, HIDDEN),
        2,
        s_dim,
        (MAXS, 125, 7, 1),
        partitioner_cls=WebGPUPartitioner,
    )


def export_dynamic_token_attention_cases(out_dir: str) -> None:
    model = TokenAttentionModule().eval()
    s_dim = torch.export.Dim("tokens", min=1, max=ATTN_MAXS)
    _export(
        model,
        (torch.zeros(1, ATTN_MAXS, dtype=torch.long),),
        {"tokens": {1: s_dim}},
        os.path.join(out_dir, "dyn_token_attention.pte"),
        partitioner_cls=WebGPUPartitioner,
    )
    for s in (ATTN_MAXS, 12, 5, 1):
        tokens = ((torch.arange(s) * 7 + s) % ATTN_VOCAB).reshape(1, s)
        with torch.no_grad():
            golden = copy.deepcopy(model).double()(tokens)
        base = os.path.join(out_dir, f"dyn_token_attention.S{s}.")
        tokens.numpy().astype("<i8").tofile(base + "idx.bin")
        golden.float().numpy().astype("<f4").tofile(base + "golden.bin")


def export_dynamic_split_with_sizes_cases(out_dir: str, s_dim) -> None:
    _export_multi_output_case(
        SplitWithSizesModule(),
        "dyn_split_with_sizes",
        out_dir,
        lambda s: (1, 1, s, HIDDEN),
        2,
        s_dim,
        (MAXS, 125, 7, 1),
        partitioner_cls=WebGPUPartitioner,
    )


def export_dynamic_8da4w_linear_cases(out_dir: str) -> None:
    """8da4w linear (choose_qparams_affine + linear_dq8ca_q4gsw) over a
    dynamic row count; goldens are the converted module's fake-quant forward."""
    from executorch.backends.webgpu.test.ops.test_linear_dq8ca_q4gsw import (
        make_linear_dq8ca_q4gsw_module,
    )

    model = make_linear_dq8ca_q4gsw_module(LIN_K, LIN_N, LIN_MAXM, LIN_GROUP)
    m_dim = torch.export.Dim("m", min=1, max=LIN_MAXM)
    _export(
        model,
        (_ramp((LIN_MAXM, LIN_K)),),
        ({0: m_dim},),
        os.path.join(out_dir, "dyn_linear_8da4w.pte"),
        partitioner_cls=WebGPUPartitioner,
    )
    for m in (LIN_MAXM, 32, 1):
        x = _ramp((m, LIN_K))
        with torch.no_grad():
            golden = model(x)
        base = os.path.join(out_dir, f"dyn_linear_8da4w.S{m}.")
        x.numpy().astype("<f4").tofile(base + "input.bin")
        golden.numpy().astype("<f4").tofile(base + "golden0.bin")


def export_dynamic_shape_cases(out_dir: str) -> None:
    """Write the dynamic + static .pte's and per-S goldens for the native test."""
    os.makedirs(out_dir, exist_ok=True)
    export_dynamic_conv1d_cases(out_dir)
    if os.environ.get("WEBGPU_TEST_HEAVY"):
        export_dynamic_gelu_boundary_cases(out_dir)
    s_dim = torch.export.Dim("s", min=1, max=MAXS)

    # 1) Single dynamic rms_norm, graph built at S=MAXS (upper bound).
    rms = RmsNormModule(HIDDEN)
    _export(
        rms,
        (_ramp((1, 1, MAXS, HIDDEN)),),
        {"x": {2: s_dim}},
        os.path.join(out_dir, "dyn_rms.pte"),
    )
    _write_goldens(rms, "dyn_rms", out_dir, [MAXS, 64, 8, 1])

    # 2) Two-op chain (cascade): rms(rms(x)).
    chain = RmsChainModule(HIDDEN)
    _export(
        chain,
        (_ramp((1, 1, MAXS, HIDDEN)),),
        {"x": {2: s_dim}},
        os.path.join(out_dir, "dyn_rms_chain.pte"),
    )
    _write_goldens(chain, "dyn_rms_chain", out_dir, [MAXS, 16, 1])

    # 2b) rms(x)+x residual — cross-op (rms->add) cascade.
    resid = RmsResidualModule(HIDDEN)
    _export(
        resid,
        (_ramp((1, 1, MAXS, HIDDEN)),),
        {"x": {2: s_dim}},
        os.path.join(out_dir, "dyn_residual.pte"),
    )
    _write_goldens(resid, "dyn_residual", out_dir, [MAXS, 32, 1])

    # 2c) rms(x)*x — exercises the mul op resize.
    rmsmul = RmsMulModule(HIDDEN)
    _export(
        rmsmul,
        (_ramp((1, 1, MAXS, HIDDEN)),),
        {"x": {2: s_dim}},
        os.path.join(out_dir, "dyn_rmsmul.pte"),
    )
    _write_goldens(rmsmul, "dyn_rmsmul", out_dir, [MAXS, 32, 1])

    # 2d) fp32 linear with a dynamic rows (M) dim.
    export_dynamic_fp32_linear_cases(out_dir)

    # 2d.1) 4-bit quantized linear with a DYNAMIC rows (M) dim — prefill GEMM
    # (register-tiled N=128) + a shmem-GEMM-routed variant (N=2048).
    _export_dynamic_linear(out_dir)
    _export_dynamic_linear(
        out_dir,
        n=LIN_SHMEM_N,
        prefix="dyn_linear_shmem",
        k=LIN_ALT_K,
        group=LIN_ALT_GROUP,
    )
    _export_dynamic_linear(
        out_dir,
        prefix="dyn_linear_tiled",
        k=LIN_ALT_K,
        group=LIN_ALT_GROUP,
    )
    export_dynamic_linear_routes(out_dir)
    _export_static_linear(out_dir, 1, "static_linear_m1")
    _export_static_linear(out_dir, 32, "static_linear_m32")
    _export_dynamic_bk64_linear_cases(out_dir)

    # 2e) Fused SDPA with a DYNAMIC seq-len S (prefill, input_pos=0).
    _export_dynamic_sdpa(out_dir)
    _export_dynamic_k16_sdpa_cases(out_dir)
    _export_combined_routes(out_dir)
    _export_dynamic_qkv_routes(out_dir)
    _export_dynamic_sdpa_wide(out_dir)
    _export_static_sdpa(out_dir, 1, "static_sdpa_s1")
    _export_static_sdpa(out_dir, 16, "static_sdpa_s16")
    # Sliding-window attn_mask: materialized prefill and FlashDecoding decode.
    _export_masked_sdpa(out_dir, 12, 0, "sdpa_mask_prefill")
    _export_masked_sdpa(out_dir, 1, 9, "sdpa_mask_decode")

    # 2f) 4-bit embedding with a DYNAMIC token count (int64 indices).
    export_dynamic_embedding_cases(out_dir)

    # 2g) Interleaved RoPE with a DYNAMIC seq-len S (two outputs xq/xk).
    _export_dynamic_rope(out_dir)

    # 2h) Elementwise sigmoid with a DYNAMIC seq-len S.
    sig = SigmoidModule()
    _export(
        sig,
        (_ramp((1, 1, MAXS, HIDDEN)),),
        {"x": {2: s_dim}},
        os.path.join(out_dir, "dyn_sigmoid.pte"),
    )
    _write_goldens(sig, "dyn_sigmoid", out_dir, [MAXS, 32, 1])

    # 2h.1) native_layer_norm (out + x, mean, rstd) with a DYNAMIC seq-len S,
    # and with a dynamic row count past the 1D grid limit.
    export_dynamic_layer_norm_cases(out_dir, s_dim)

    # 2h.2) mean.dim(keepdim=True/False) over the hidden dim and the DYNAMIC S.
    export_dynamic_mean_keepdim_cases(out_dir, s_dim)

    # 2h.3) elu + silu with a DYNAMIC seq-len S.
    elu_silu = EluSiluModule()
    _export(
        elu_silu,
        (_ramp((1, 1, MAXS, HIDDEN)),),
        {"x": {2: s_dim}},
        os.path.join(out_dir, "dyn_elu_silu.pte"),
        partitioner_cls=WebGPUPartitioner,
    )
    _write_goldens(elu_silu, "dyn_elu_silu", out_dir, [MAXS, 32, 1])

    # 2h.4) The hand-written exact GELU of ESM-2 / BERT (erf) with a DYNAMIC S.
    export_dynamic_erf_gelu_cases(out_dir, s_dim)

    # 2h.5) aten.mul.Scalar (from SDPA's math decomposition) with a DYNAMIC S.
    export_dynamic_mul_scalar_cases(out_dir, s_dim)

    # 2h.5b) expand_copy with SymInt / -1 targets and a bool mask, DYNAMIC S.
    export_dynamic_expand_copy_cases(out_dir, s_dim)

    # 2h.5c) arange(S) and scalar_tensor(S) from a SymInt, DYNAMIC S.
    export_dynamic_symint_scalars_cases(out_dir, s_dim)

    # 2h.5d) embedding -> permute -> bmm (dynamic K) -> full_like on tokens.
    export_dynamic_token_attention_cases(out_dir)

    # 2h.6) view / unsqueeze / squeeze / clone (incl. bool) with a DYNAMIC S.
    export_dynamic_view_family_cases(out_dir, s_dim)

    # 2h.7) any / true-count over bool tensors with a DYNAMIC S.
    export_dynamic_bool_reduce_cases(out_dir, s_dim)

    # 2h.8) split_with_sizes over a static dim of a DYNAMIC-S input.
    export_dynamic_split_with_sizes_cases(out_dir, s_dim)

    # 2h.9) 8da4w linear (dynamic activation quant) with a DYNAMIC row count.
    export_dynamic_8da4w_linear_cases(out_dir)

    # 2i) Dynamic SwiGLU graph patterns. The Llama-width fixture forces a 2D
    # fused dispatch at M=512; compact variants isolate commutative matching and
    # graph/intermediate ownership guards around same-input q4 projections.
    _export_dynamic_swiglu(out_dir)

    # 2j) select_copy(0, -1) over a DYNAMIC seq-len S (negative live index).
    _export_dynamic_select(out_dir)

    # 3) Static rms_norm (no dynamic dim) — regression: must stay byte-identical.
    static = RmsNormModule(HIDDEN)
    _export(
        static,
        (_ramp((1, 1, 8, HIDDEN)),),
        None,
        os.path.join(out_dir, "static_rms.pte"),
    )
    _write_goldens(static, "static_rms", out_dir, [8])


# Quantized linear: K x N weight, dynamic rows M; input [M, K], output [M, N].
LIN_K = 64
LIN_N = 128
LIN_ALT_K = 72  # K%16 != 0 disables Steel while K%8 keeps bicol eligible.
LIN_ALT_GROUP = 24
LIN_SHMEM_N = 2048
LIN_GROUP = 32
LIN_MAXM = 128

FP32_LINEAR_N = 32
FP32_LINEAR_MAXM = 128
FP32_LINEAR_M_VALUES = (FP32_LINEAR_MAXM, 32, 1)

BK64_K = 2048
BK64_N = 2048
BK64_KV_N = 512
BK64_GATE_N = 8192
BK64_DOWN_K = 8192
BK64_GROUP = 64
BK64_MAXM = 512
BK64_LIVE_M = (BK64_MAXM, 511, 508, 128, 127, 1)
BK64_OPTIMIZED_M = (BK64_MAXM, 508, 128)
BK64_QKV_LIVE_M = (BK64_MAXM, 511, 508, 128, 127, 16, 2, 1)


SWIGLU_MAXM = 512
SWIGLU_WIDTH = 8192
SWIGLU_SMALL_WIDTH = 64
SWIGLU_QKV_OVERLAP_WIDTH = 512
SWIGLU_K = 64


def _swiglu_inputs(model: SwiGluModule, m: int):
    x = _ramp((m, model.input_width))
    if model.separate_inputs:
        return x, torch.flip(x, dims=[-1]).contiguous()
    return (x,)


def _write_swiglu_goldens(
    model: SwiGluModule,
    prefix: str,
    out_dir: str,
    m_values,
) -> None:
    for m in m_values:
        inputs = _swiglu_inputs(model, m)
        with torch.no_grad():
            golden = model(*inputs)
        base = os.path.join(out_dir, f"{prefix}.S{m}.")
        inputs[0].detach().numpy().astype("<f4").tofile(base + "input.bin")
        if model.separate_inputs:
            inputs[1].detach().numpy().astype("<f4").tofile(base + "up_input.bin")
        if isinstance(golden, tuple):
            for index, output in enumerate(golden):
                output.detach().numpy().astype("<f4").tofile(
                    base + f"golden{index}.bin"
                )
        else:
            golden.detach().numpy().astype("<f4").tofile(base + "golden.bin")
        print(f"  golden {prefix} M={m}")


def _export_swiglu_case(
    out_dir: str,
    prefix: str,
    model: SwiGluModule,
    m_values,
) -> None:
    inputs = _swiglu_inputs(model, SWIGLU_MAXM)
    m_dim = torch.export.Dim("m", min=1, max=SWIGLU_MAXM)
    dynamic_shapes = tuple({0: m_dim} for _ in inputs)
    ep = torch.export.export(
        model.eval(),
        inputs,
        dynamic_shapes=dynamic_shapes,
    )
    et = _lower_fully_delegated(ep, prefix)
    with open(os.path.join(out_dir, f"{prefix}.pte"), "wb") as f:
        f.write(et.buffer)
    print(f"Exported {prefix}.pte")
    _write_swiglu_goldens(model, prefix, out_dir, m_values)


def _export_dynamic_swiglu(out_dir: str) -> None:
    _export_swiglu_case(
        out_dir,
        "dyn_swiglu",
        SwiGluModule(width=SWIGLU_WIDTH),
        [SWIGLU_MAXM, 128, 1],
    )
    _export_swiglu_case(
        out_dir,
        "dyn_swiglu_inner_reversed",
        SwiGluModule(reverse_inner=True, width=SWIGLU_SMALL_WIDTH),
        [128],
    )
    for prefix, kwargs in (
        ("dyn_swiglu_extra_sigmoid_consumer", {"extra_sigmoid_consumer": True}),
        ("dyn_swiglu_extra_silu_consumer", {"extra_silu_consumer": True}),
        ("dyn_swiglu_gate_graph_output", {"graph_output": "gate"}),
        ("dyn_swiglu_sigmoid_graph_output", {"graph_output": "sigmoid"}),
        ("dyn_swiglu_silu_graph_output", {"graph_output": "silu"}),
        ("dyn_swiglu_different_inputs", {"separate_inputs": True}),
        (
            "dyn_swiglu_interleaved_q4",
            {"interleaved_projection": True},
        ),
    ):
        _export_swiglu_case(
            out_dir,
            prefix,
            SwiGluModule(width=SWIGLU_SMALL_WIDTH, **kwargs),
            [128],
        )
    _export_swiglu_case(
        out_dir,
        "dyn_swiglu_qkv_overlap",
        SwiGluModule(
            qkv_overlap=True,
            width=SWIGLU_QKV_OVERLAP_WIDTH,
            input_width=BK64_K,
            group_size=BK64_GROUP,
        ),
        [128],
    )
    _export_swiglu_case(
        out_dir,
        "dyn_swiglu_outer_reversed",
        SwiGluModule(reverse_outer=True, width=SWIGLU_SMALL_WIDTH),
        [128],
    )
    _export_swiglu_case(
        out_dir,
        "dyn_swiglu_extra_gate_consumer",
        SwiGluModule(extra_gate_consumer=True, width=SWIGLU_SMALL_WIDTH),
        [128],
    )
    _export_swiglu_case(
        out_dir,
        "dyn_swiglu_graph_outputs",
        SwiGluModule(expose_intermediates=True, width=SWIGLU_SMALL_WIDTH),
        [128],
    )


def _export_dynamic_linear(
    out_dir: str,
    n: int = LIN_N,
    prefix: str = "dyn_linear",
    k: int = LIN_K,
    group: int = LIN_GROUP,
) -> None:
    from executorch.backends.webgpu.test.ops.test_quantized_linear import (
        _fp64_golden,
        _make_quantized_model,
    )

    model = _make_quantized_model(k, n, group)
    x = _ramp((LIN_MAXM, k))
    m_dim = torch.export.Dim("m", min=1, max=LIN_MAXM)
    ep = torch.export.export(model, (x,), dynamic_shapes=({0: m_dim},))
    et = _lower_fully_delegated(ep, prefix)
    with open(os.path.join(out_dir, f"{prefix}.pte"), "wb") as f:
        f.write(et.buffer)
    print(f"Exported {prefix}.pte")
    for m in [LIN_MAXM, 32, 1]:
        xm = _ramp((m, k))
        g = _fp64_golden(model, xm).astype("<f4")  # [m, N]
        xm.detach().numpy().astype("<f4").tofile(
            os.path.join(out_dir, f"{prefix}.S{m}.input.bin")
        )
        g.tofile(os.path.join(out_dir, f"{prefix}.S{m}.golden.bin"))
        print(f"  golden {prefix} M={m}")


# K = 1024 gives split-K four 256-deep K slices (it needs at least two).
LIN_ROUTES_K = 1024
LIN_ROUTES_N = 512
LIN_ROUTES_MAXM = 300
# M on both sides of each prefill route boundary: small-M GEMV (2..8), the
# short-M split-K GEMM (9..64), split-K (65..256), the tiled GEMM above that,
# and the M = 1 decode GEMV.
LIN_ROUTES_M = (300, 256, 200, 65, 64, 25, 24, 20, 9, 8, 7, 2, 1)


def export_dynamic_linear_routes(out_dir: str) -> None:
    from executorch.backends.webgpu.test.ops.test_quantized_linear import (
        _fp64_golden,
        _make_quantized_model,
    )

    prefix = "dyn_linear_routes"
    model = _make_quantized_model(LIN_ROUTES_K, LIN_ROUTES_N, LIN_GROUP)
    m_dim = torch.export.Dim("m", min=1, max=LIN_ROUTES_MAXM)
    ep = torch.export.export(
        model,
        (_ramp((LIN_ROUTES_MAXM, LIN_ROUTES_K)),),
        dynamic_shapes=({0: m_dim},),
    )
    # A plain linear has no SymInt, so the graph only records the extra
    # routes when asked to.
    et = _lower_fully_delegated(
        ep,
        prefix,
        compile_options={_Q4_DECODE_ROUTE_SPEC: True},
        expect_q4_decode_route=True,
    )
    with open(os.path.join(out_dir, f"{prefix}.pte"), "wb") as f:
        f.write(et.buffer)
    for m in LIN_ROUTES_M:
        xm = _ramp((m, LIN_ROUTES_K))
        _fp64_golden(model, xm).astype("<f4").tofile(
            os.path.join(out_dir, f"{prefix}.S{m}.golden.bin")
        )
        xm.numpy().astype("<f4").tofile(
            os.path.join(out_dir, f"{prefix}.S{m}.input.bin")
        )
    print(f"Exported {prefix}.pte")


def _export_dynamic_fp32_linear_case(
    out_dir: str,
    *,
    k: int,
    bias: bool,
    prefix: str,
) -> None:
    from executorch.backends.webgpu.test.ops.test_linear_fp32 import make_linear

    model = make_linear(k, FP32_LINEAR_N, bias=bias).eval()
    x = _ramp((FP32_LINEAR_MAXM, k))
    m_dim = torch.export.Dim("m", min=1, max=FP32_LINEAR_MAXM)
    ep = torch.export.export(model, (x,), dynamic_shapes=({0: m_dim},))
    et = _lower_fully_delegated(ep, prefix)
    with open(os.path.join(out_dir, f"{prefix}.pte"), "wb") as f:
        f.write(et.buffer)

    weight = model.fc.weight.detach().double()
    bias_value = model.fc.bias.detach().double() if model.fc.bias is not None else None
    for m in FP32_LINEAR_M_VALUES:
        xm = _ramp((m, k))
        golden = torch.nn.functional.linear(xm.double(), weight, bias_value)
        base = os.path.join(out_dir, f"{prefix}.S{m}")
        xm.detach().numpy().astype("<f4").tofile(base + ".input.bin")
        golden.to(torch.float32).numpy().astype("<f4").tofile(base + ".golden.bin")


def export_dynamic_fp32_linear_cases(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for route, k in (("vec4", 64), ("tiled", 63)):
        for bias in (True, False):
            suffix = "bias" if bias else "no_bias"
            _export_dynamic_fp32_linear_case(
                out_dir,
                k=k,
                bias=bias,
                prefix=f"dyn_linear_fp32_{route}_{suffix}",
            )


def _make_bk64_model(
    *,
    k: int = BK64_K,
    n: int = BK64_N,
    group: int = BK64_GROUP,
    bias: bool = False,
    seed: int = 11,
) -> torch.nn.Module:
    from torchao.quantization.granularity import PerGroup
    from torchao.quantization.quant_api import IntxWeightOnlyConfig, quantize_

    torch.manual_seed(seed)
    model = torch.nn.Linear(k, n, bias=bias).eval()
    if model.bias is not None:
        with torch.no_grad():
            model.bias.copy_(torch.linspace(-0.25, 0.25, n))
    quantize_(
        model,
        IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=PerGroup(group)),
    )
    return model


def _bk64_golden(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    golden = x.double() @ model.weight.dequantize().double().t()
    if model.bias is not None:
        golden = golden + model.bias.double()
    return golden.to(torch.float32)


def _bk64_input(m: int, k: int) -> torch.Tensor:
    flat = torch.arange(m * k, dtype=torch.int64)
    hashed = (flat * 37 + torch.div(flat, 16, rounding_mode="floor") * 53) % 257
    return ((hashed.to(torch.float32) - 128.0) / 128.0).reshape(m, k)


class Bk64ShapeAwareLinear(torch.nn.Module):
    def __init__(self, projection: torch.nn.Module, output_width: int) -> None:
        super().__init__()
        self.projection = projection
        self.output_width = output_width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(x).reshape(1, x.shape[0], self.output_width)


class Bk64Qkv(torch.nn.Module):
    def __init__(
        self,
        *,
        widths=(BK64_N, BK64_KV_N, BK64_KV_N),
        group: int = BK64_GROUP,
        bias: bool = False,
        separate_v_input: bool = False,
    ) -> None:
        super().__init__()
        self.q = _make_bk64_model(n=widths[0], group=group, bias=bias, seed=21)
        self.k = _make_bk64_model(n=widths[1], group=group, bias=bias, seed=22)
        self.v = _make_bk64_model(n=widths[2], group=group, bias=bias, seed=23)
        self.widths = widths
        self.separate_v_input = separate_v_input

    def forward(
        self,
        x: torch.Tensor,
        v_input: torch.Tensor | None = None,
    ):
        q = self.q(x).reshape(1, x.shape[0], self.widths[0])
        k = self.k(x).reshape(1, x.shape[0], self.widths[1])
        v_source = v_input if self.separate_v_input else x
        v = self.v(v_source).reshape(1, v_source.shape[0], self.widths[2])
        return q, k, v


def _export_bk64_program(
    model: torch.nn.Module,
    x: torch.Tensor,
    n: int,
    prefix: str,
):
    export_model = Bk64ShapeAwareLinear(model, n).eval()
    m_dim = torch.export.Dim("m", min=1, max=BK64_MAXM)
    ep = torch.export.export(export_model, (x,), dynamic_shapes=({0: m_dim},))
    if not any(node.target == torch.ops.aten.sym_size.int for node in ep.graph.nodes):
        raise RuntimeError(f"{prefix}: dynamic q4 fixture lost aten.sym_size.int")
    return ep


def _export_dynamic_bk64_linear_case(
    out_dir: str,
    prefix: str,
    *,
    k: int = BK64_K,
    n: int = BK64_N,
    group: int = BK64_GROUP,
    bias: bool = False,
    live_m=BK64_LIVE_M,
) -> None:
    model = _make_bk64_model(k=k, n=n, group=group, bias=bias)
    x = _bk64_input(BK64_MAXM, k)
    ep = _export_bk64_program(model, x, n, prefix)
    et = _lower_fully_delegated(ep, prefix)
    with open(os.path.join(out_dir, f"{prefix}.pte"), "wb") as f:
        f.write(et.buffer)
    print(f"Exported {prefix}.pte")
    for m in live_m:
        xm = _bk64_input(m, k)
        golden = _bk64_golden(model, xm)
        xm.detach().numpy().astype("<f4").tofile(
            os.path.join(out_dir, f"{prefix}.S{m}.input.bin")
        )
        golden.detach().numpy().astype("<f4").tofile(
            os.path.join(out_dir, f"{prefix}.S{m}.golden.bin")
        )
        print(f"  golden {prefix} M={m}")


def _export_dynamic_bk64_linear_cases(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    _export_dynamic_bk64_linear_case(out_dir, "dyn_linear_bk64")
    _export_dynamic_bk64_linear_case(
        out_dir,
        "dyn_linear_bk64_gate",
        n=BK64_GATE_N,
        live_m=BK64_OPTIMIZED_M,
    )
    _export_dynamic_bk64_linear_case(
        out_dir,
        "dyn_linear_bk64_down",
        k=BK64_DOWN_K,
        live_m=BK64_OPTIMIZED_M,
    )
    _export_dynamic_bk64_linear_case(
        out_dir,
        "dyn_linear_bk64_group32",
        group=32,
        live_m=[128],
    )
    _export_dynamic_bk64_linear_case(
        out_dir,
        "dyn_linear_bk64_bias",
        bias=True,
        live_m=[128],
    )
    _export_dynamic_bk64_linear_case(
        out_dir,
        "dyn_linear_bk64_kv_shape",
        n=BK64_KV_N,
        live_m=[128],
    )
    _export_dynamic_bk64_qkv_cases(out_dir)


def _export_dynamic_bk64_qkv_case(
    out_dir: str,
    prefix: str,
    model: Bk64Qkv,
    live_m,
    max_m: int = BK64_MAXM,
) -> None:
    inputs = (_bk64_input(max_m, BK64_K),)
    if model.separate_v_input:
        inputs += (torch.flip(inputs[0], dims=[-1]).contiguous(),)
    m_dim = torch.export.Dim("m", min=1, max=max_m)
    dynamic_shapes = tuple({0: m_dim} for _ in inputs)
    ep = torch.export.export(model.eval(), inputs, dynamic_shapes=dynamic_shapes)
    if not any(node.target == torch.ops.aten.sym_size.int for node in ep.graph.nodes):
        raise RuntimeError(f"{prefix}: dynamic QKV fixture lost aten.sym_size.int")
    et = _lower_fully_delegated(ep, prefix)
    with open(os.path.join(out_dir, f"{prefix}.pte"), "wb") as f:
        f.write(et.buffer)
    print(f"Exported {prefix}.pte")
    for m in live_m:
        x = _bk64_input(m, BK64_K)
        case_inputs = (x,)
        if model.separate_v_input:
            case_inputs += (torch.flip(x, dims=[-1]).contiguous(),)
        outputs = (
            _bk64_golden(model.q, case_inputs[0]),
            _bk64_golden(model.k, case_inputs[0]),
            _bk64_golden(model.v, case_inputs[-1]),
        )
        base = os.path.join(out_dir, f"{prefix}.S{m}.")
        case_inputs[0].detach().numpy().astype("<f4").tofile(base + "input.bin")
        if model.separate_v_input:
            case_inputs[1].detach().numpy().astype("<f4").tofile(base + "v_input.bin")
        for name, output in zip(("q", "k", "v"), outputs):
            output.detach().numpy().astype("<f4").tofile(base + name + ".bin")
        print(f"  golden {prefix} M={m}")


def _export_dynamic_bk64_qkv_cases(out_dir: str) -> None:
    _export_dynamic_bk64_qkv_case(
        out_dir,
        "dyn_qkv_bk64",
        Bk64Qkv(),
        BK64_QKV_LIVE_M,
    )
    # A max M the fused kernel doesn't cover: the fusion starts inactive and its
    # resize hook takes the fallback branch while the model loads.
    _export_dynamic_bk64_qkv_case(
        out_dir,
        "dyn_qkv_bk64_maxm511",
        Bk64Qkv(),
        [511, 1],
        max_m=511,
    )
    for prefix, model in (
        ("dyn_qkv_bk64_group32", Bk64Qkv(group=32)),
        ("dyn_qkv_bk64_bias", Bk64Qkv(bias=True)),
        (
            "dyn_qkv_bk64_wrong_width",
            Bk64Qkv(widths=(BK64_N, BK64_N, BK64_KV_N)),
        ),
        (
            "dyn_qkv_bk64_different_input",
            Bk64Qkv(separate_v_input=True),
        ),
    ):
        _export_dynamic_bk64_qkv_case(out_dir, prefix, model, [128])


def _export_static_linear(out_dir: str, m: int, prefix: str) -> None:
    from executorch.backends.webgpu.test.ops.test_quantized_linear import (
        _fp64_golden,
        _make_quantized_model,
    )

    model = _make_quantized_model(LIN_K, LIN_N, LIN_GROUP)
    x = _ramp((m, LIN_K))
    ep = torch.export.export(model, (x,))
    et = _lower_fully_delegated(ep, prefix)
    with open(os.path.join(out_dir, f"{prefix}.pte"), "wb") as f:
        f.write(et.buffer)
    x.detach().numpy().astype("<f4").tofile(
        os.path.join(out_dir, f"{prefix}.S{m}.input.bin")
    )
    _fp64_golden(model, x).astype("<f4").tofile(
        os.path.join(out_dir, f"{prefix}.S{m}.golden.bin")
    )
    print(f"Exported {prefix}.pte")


# Dynamic SDPA: GQA prefill (input_pos=0), q/k/v seq-len dynamic.
SD_HQ = 8
SD_HKV = 2
SD_D = 16
SD_CMAX = 64
SD_MAXS = 64

K16_HQ = 32
K16_HKV = 8
K16_D = 64
K16_CMAX = 525
K16_MAXS = 512
K16_INPUT_POS = 13
K16_PRIME_POS = 1
K16_PRIME_S = K16_INPUT_POS - K16_PRIME_POS
K16_POS_CONTROL = K16_INPUT_POS
K16_LIVE_S = (K16_MAXS, 508, 128, 127, 16, 1)
QWEN3_HQ = 16
QWEN3_HKV = 8
QWEN3_D = 128
QWEN3_LIVE_S = (128, 17, 1)


def _export_dynamic_sdpa(out_dir: str) -> None:
    from executorch.backends.webgpu.test.ops.test_sdpa import (
        _det_inputs,
        _golden,
        SdpaConfig,
        SdpaModule,
    )

    def cfg(s: int) -> "SdpaConfig":
        return SdpaConfig("dyn", SD_HQ, SD_HKV, SD_D, s, SD_CMAX, 0)

    model = SdpaModule(0)
    q, k, v, kc, vc = _det_inputs(cfg(SD_MAXS))
    s_dim = torch.export.Dim("s", min=1, max=SD_MAXS)
    ds = ({1: s_dim}, {1: s_dim}, {1: s_dim}, None, None)
    ep = torch.export.export(model, (q, k, v, kc, vc), dynamic_shapes=ds)
    et = _lower_fully_delegated(ep, "sdpa_dyn")
    with open(os.path.join(out_dir, "sdpa_dyn.pte"), "wb") as f:
        f.write(et.buffer)
    print("Exported sdpa_dyn.pte")
    for s in [SD_MAXS, 16, 1]:
        c = cfg(s)
        q, k, v, kc, vc = _det_inputs(c)
        g = _golden(c, q, k, v, kc, vc)
        for name, t in [
            ("q", q),
            ("k", k),
            ("v", v),
            ("kc", kc),
            ("vc", vc),
            ("golden", g),
        ]:
            t.detach().cpu().numpy().astype("<f4").tofile(
                os.path.join(out_dir, f"sdpa_dyn.S{s}.{name}.bin")
            )
        print(f"  golden sdpa_dyn S={s} (golden shape {tuple(g.shape)})")


def _write_f32_tensors(base, tensors) -> None:
    for name, tensor in tensors:
        tensor.detach().numpy().astype("<f4").tofile(base + name + ".bin")


def _zero_uninitialized_cache(initialized_cache, k_cache, v_cache) -> None:
    if not initialized_cache:
        k_cache.zero_()
        v_cache.zero_()


def _export_dynamic_k16_sdpa_case(
    out_dir: str,
    prefix: str,
    hq: int,
    hkv: int,
    live_s,
    d: int = K16_D,
    scale: float | None = None,
    cache_hkv: int | None = None,
    expect_runtime_reject: bool = False,
    denom: float = 16.0,
    kv_f16_golden: bool = False,
    initialized_cache: bool = False,
) -> None:
    from executorch.backends.webgpu.test.ops.test_sdpa import (
        _det_inputs,
        _golden,
        _round_kv_for_storage,
        SdpaConfig,
    )

    def cfg(s: int) -> "SdpaConfig":
        return SdpaConfig(
            prefix,
            hq,
            hkv,
            d,
            s,
            K16_CMAX,
            K16_INPUT_POS,
            denom,
            kv_f16=kv_f16_golden,
        )

    q, k, v, kc, vc = _det_inputs(cfg(K16_MAXS))
    if cache_hkv is not None:
        kc = torch.zeros(1, K16_CMAX, cache_hkv, d)
        vc = torch.zeros_like(kc)
    _zero_uninitialized_cache(initialized_cache, kc, vc)

    class K16SdpaModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("k_cache", kc)
            self.register_buffer("v_cache", vc)

        def forward(self, q, k, v, pos_control):
            input_pos = pos_control.shape[1]
            return torch.ops.llama.sdpa_with_kv_cache(
                q,
                k,
                v,
                self.k_cache,
                self.v_cache,
                input_pos,
                q.shape[1],
                None,
                0.0,
                True,
                scale,
            )

    model = K16SdpaModule().eval()
    inputs = (q, k, v, torch.zeros(1, K16_POS_CONTROL))
    s_dim = torch.export.Dim(f"{prefix}_s", min=1, max=K16_MAXS)
    pos_dim = torch.export.Dim(f"{prefix}_pos_control", min=1, max=K16_POS_CONTROL)
    ep = torch.export.export(
        model,
        inputs,
        dynamic_shapes=({1: s_dim}, {1: s_dim}, {1: s_dim}, {1: pos_dim}),
    )
    sym_sizes = [
        node for node in ep.graph.nodes if node.target == torch.ops.aten.sym_size.int
    ]
    if len(sym_sizes) < 2:
        raise RuntimeError(f"{prefix}: dynamic K16 fixture lost S/position symbols")
    et = _lower_fully_delegated(ep, prefix)
    with open(os.path.join(out_dir, f"{prefix}.pte"), "wb") as f:
        f.write(et.buffer)
    print(f"Exported {prefix}.pte")
    if expect_runtime_reject:
        return

    def reference(live_cfg, q, k, v, kc, vc):
        if scale is None:
            return _golden(live_cfg, q, k, v, kc, vc)
        k, v, kc, vc = _round_kv_for_storage(live_cfg, k, v, kc, vc)
        runtime_scale = float(torch.tensor(scale, dtype=torch.float32).item())
        context_len = live_cfg.s + live_cfg.input_pos
        g = hq // hkv
        k_full = torch.cat((kc[0, : live_cfg.input_pos].double(), k[0].double()), dim=0)
        v_full = torch.cat((vc[0, : live_cfg.input_pos].double(), v[0].double()), dim=0)
        q_heads = q[0].double().transpose(0, 1)
        k_heads = k_full.repeat_interleave(g, dim=1).transpose(0, 1)
        v_heads = v_full.repeat_interleave(g, dim=1).transpose(0, 1)
        mask = torch.full((live_cfg.s, context_len), float("-inf"), dtype=torch.float64)
        for token in range(live_cfg.s):
            mask[token, : live_cfg.input_pos + token + 1] = 0.0
        golden = torch.nn.functional.scaled_dot_product_attention(
            q_heads, k_heads, v_heads, attn_mask=mask, scale=runtime_scale
        )
        return golden.transpose(0, 1).reshape(1, live_cfg.s, hq, d).float().contiguous()

    if initialized_cache:
        initial_cfg = cfg(17)
        initial_q, initial_k, initial_v, initial_kc, initial_vc = _det_inputs(
            initial_cfg
        )
        initial_golden = reference(
            initial_cfg,
            initial_q,
            initial_k,
            initial_v,
            initial_kc,
            initial_vc,
        )
        initial_base = os.path.join(out_dir, f"{prefix}.initial.")
        _write_f32_tensors(
            initial_base,
            (
                ("q", initial_q),
                ("k", initial_k),
                ("v", initial_v),
                ("control", torch.zeros(1, K16_POS_CONTROL)),
                ("golden", initial_golden),
            ),
        )

    prime_cfg = SdpaConfig(
        prefix,
        hq,
        hkv,
        d,
        K16_PRIME_S,
        K16_CMAX,
        K16_PRIME_POS,
        denom,
        kv_f16=kv_f16_golden,
    )
    prime_q, prime_k, prime_v, prime_kc, prime_vc = _det_inputs(prime_cfg)
    _zero_uninitialized_cache(initialized_cache, prime_kc, prime_vc)
    prime_golden = reference(prime_cfg, prime_q, prime_k, prime_v, prime_kc, prime_vc)
    prime_base = os.path.join(out_dir, f"{prefix}.prime.")
    _write_f32_tensors(
        prime_base,
        (
            ("q", prime_q),
            ("k", prime_k),
            ("v", prime_v),
            ("control", torch.zeros(1, 1)),
            ("golden", prime_golden),
        ),
    )

    for s in live_s:
        live_cfg = cfg(s)
        q, k, v, kc, vc = _det_inputs(live_cfg)
        _zero_uninitialized_cache(initialized_cache, kc, vc)
        kc[0, K16_PRIME_POS:K16_INPUT_POS] = prime_k[0]
        vc[0, K16_PRIME_POS:K16_INPUT_POS] = prime_v[0]
        golden = reference(live_cfg, q, k, v, kc, vc)
        base = os.path.join(out_dir, f"{prefix}.S{s}.")
        _write_f32_tensors(
            base,
            (
                ("q", q),
                ("k", k),
                ("v", v),
                ("control", torch.zeros(1, K16_POS_CONTROL)),
                ("kc", kc),
                ("vc", vc),
                ("golden", golden),
            ),
        )
        print(f"  golden {prefix} S={s}")


def _export_dynamic_k16_sdpa_cases(out_dir: str) -> None:
    _export_dynamic_k16_sdpa_case(
        out_dir,
        "sdpa_k16_llama",
        K16_HQ,
        K16_HKV,
        K16_LIVE_S,
    )
    _export_dynamic_k16_sdpa_case(
        out_dir,
        "sdpa_k16_qwen3",
        QWEN3_HQ,
        QWEN3_HKV,
        QWEN3_LIVE_S,
        d=QWEN3_D,
        denom=10.0,
        kv_f16_golden=True,
        initialized_cache=True,
    )
    _export_dynamic_k16_sdpa_case(
        out_dir,
        "sdpa_k16_qwen3_near_scale",
        QWEN3_HQ,
        QWEN3_HKV,
        (128, 1),
        d=QWEN3_D,
        scale=1.0 / math.sqrt(float(QWEN3_D)) + 5e-7,
        denom=10.0,
        kv_f16_golden=True,
    )
    _export_dynamic_k16_sdpa_case(
        out_dir,
        "sdpa_k16_wrong_geometry",
        14,
        2,
        (128, 1),
    )
    _export_dynamic_k16_sdpa_case(
        out_dir,
        "sdpa_k16_wrong_d",
        K16_HQ,
        K16_HKV,
        (128, 1),
        d=128,
        scale=0.125,
    )
    _export_dynamic_k16_sdpa_case(
        out_dir,
        "sdpa_k16_wrong_scale",
        K16_HQ,
        K16_HKV,
        (128, 1),
        scale=0.25,
    )
    _export_dynamic_k16_sdpa_case(
        out_dir,
        "sdpa_k16_bad_cache_heads",
        K16_HQ,
        K16_HKV,
        (),
        cache_hkv=K16_HKV // 2,
        expect_runtime_reject=True,
    )


def _export_combined_routes(out_dir: str) -> None:
    from executorch.backends.webgpu.test.ops.test_quantized_linear import (
        _make_quantized_model,
    )
    from executorch.backends.webgpu.test.ops.test_sdpa import (
        _det_inputs,
        _golden,
        SdpaConfig,
    )
    from executorch.extension.llm.custom_ops import custom_ops  # noqa: F401

    class CombinedRoutes(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = _make_quantized_model(LIN_K, SD_HQ * SD_D, LIN_GROUP)

        def forward(self, x, q, k, v, k_cache, v_cache):
            projected = self.linear(x).reshape(1, x.shape[0], SD_HQ, SD_D)
            return torch.ops.llama.sdpa_with_kv_cache(
                q + projected,
                k,
                v,
                k_cache,
                v_cache,
                0,
                q.shape[1],
                None,
                0.0,
                True,
                None,
            )

    model = CombinedRoutes().eval()
    cfg = SdpaConfig("combined", SD_HQ, SD_HKV, SD_D, SD_MAXS, SD_CMAX, 0)
    q, k, v, kc, vc = _det_inputs(cfg)
    x = _ramp((SD_MAXS, LIN_K))
    s_dim = torch.export.Dim("s", min=1, max=SD_MAXS)
    ep = torch.export.export(
        model,
        (x, q, k, v, kc, vc),
        dynamic_shapes=(
            {0: s_dim},
            {1: s_dim},
            {1: s_dim},
            {1: s_dim},
            None,
            None,
        ),
    )
    et = _lower_fully_delegated(ep, "combined_routes")
    with open(os.path.join(out_dir, "combined_routes.pte"), "wb") as f:
        f.write(et.buffer)
    print("Exported combined_routes.pte")

    for s in [SD_MAXS, 16, 1]:
        live_cfg = SdpaConfig("combined", SD_HQ, SD_HKV, SD_D, s, SD_CMAX, 0)
        q, k, v, kc, vc = _det_inputs(live_cfg)
        x = _ramp((s, LIN_K))
        with torch.no_grad():
            projected = model.linear(x).reshape(1, s, SD_HQ, SD_D)
            golden = _golden(live_cfg, q + projected, k, v, kc, vc)
        base = os.path.join(out_dir, f"combined_routes.S{s}.")
        for name, tensor in (
            ("x", x),
            ("q", q),
            ("k", k),
            ("v", v),
            ("kc", kc),
            ("vc", vc),
            ("golden", golden),
        ):
            tensor.detach().numpy().astype("<f4").tofile(base + name + ".bin")
        print(f"  golden combined_routes S={s}")


QKV_NQ = 2048
QKV_NK = 512
QKV_NV = 512
QKV_MAXM = 16
QKV_BK64_K = 2048
QKV_BK64_GROUP = 64
QKV_BK64_MAXM = 128


def _export_dynamic_qkv_routes(out_dir: str) -> None:
    from executorch.backends.webgpu.test.ops.test_quantized_linear import (
        _make_quantized_model,
    )

    class QkvRoutes(torch.nn.Module):
        def __init__(self, k: int = LIN_K, group: int = LIN_GROUP):
            super().__init__()
            self.q = _make_quantized_model(k, QKV_NQ, group, seed=0)
            self.k = _make_quantized_model(k, QKV_NK, group, seed=1)
            self.v = _make_quantized_model(k, QKV_NV, group, seed=2)

        def forward(self, x):
            # Keep the linears internal so graph-output copies do not capture
            # the buffers that the runtime QKV pass later replaces.
            return (
                torch.sigmoid(self.q(x)),
                torch.sigmoid(self.k(x)),
                torch.sigmoid(self.v(x)),
            )

    model = QkvRoutes().eval()
    x = _ramp((QKV_MAXM, LIN_K))
    m_dim = torch.export.Dim("m", min=1, max=QKV_MAXM)
    ep = torch.export.export(model, (x,), dynamic_shapes=({0: m_dim},))
    et = _lower_fully_delegated(
        ep,
        "qkv_routes",
        compile_options={_Q4_DECODE_ROUTE_SPEC: True},
        expect_q4_decode_route=True,
    )
    with open(os.path.join(out_dir, "qkv_routes.pte"), "wb") as f:
        f.write(et.buffer)
    print("Exported qkv_routes.pte")

    for m in [QKV_MAXM, 1]:
        live_x = _ramp((m, LIN_K))
        with torch.no_grad():
            q, k, v = model(live_x)
        base = os.path.join(out_dir, f"qkv_routes.S{m}.")
        for name, tensor in (("input", live_x), ("q", q), ("k", k), ("v", v)):
            tensor.detach().numpy().astype("<f4").tofile(base + name + ".bin")
        print(f"  golden qkv_routes M={m}")

    # Route-topology-only fixture: the q projection is BK64-eligible, so QKV
    # coordination must suppress all three of its bicol/BK64/prefill routes.
    bk64_model = QkvRoutes(QKV_BK64_K, QKV_BK64_GROUP).eval()
    bk64_x = _ramp((QKV_BK64_MAXM, QKV_BK64_K))
    bk64_m_dim = torch.export.Dim("qkv_bk64_m", min=1, max=QKV_BK64_MAXM)
    bk64_ep = torch.export.export(
        bk64_model, (bk64_x,), dynamic_shapes=({0: bk64_m_dim},)
    )
    bk64_et = _lower_fully_delegated(
        bk64_ep,
        "qkv_bk64_routes",
        compile_options={_Q4_DECODE_ROUTE_SPEC: True},
        expect_q4_decode_route=True,
    )
    with open(os.path.join(out_dir, "qkv_bk64_routes.pte"), "wb") as f:
        f.write(bk64_et.buffer)
    for m in [QKV_BK64_MAXM, 1]:
        live_x = _ramp((m, QKV_BK64_K))
        live_x.detach().numpy().astype("<f4").tofile(
            os.path.join(out_dir, f"qkv_bk64_routes.S{m}.input.bin")
        )
    print("Exported qkv_bk64_routes.pte")


def _export_dynamic_sdpa_wide(out_dir: str) -> None:
    from executorch.backends.webgpu.test.ops.test_sdpa import (
        _det_inputs,
        _golden,
        SdpaConfig,
        SdpaModule,
    )

    hq, hkv, d, cmax, max_s = 8, 2, 132, 16, 16

    def cfg(s):
        return SdpaConfig("wide", hq, hkv, d, s, cmax, 0)

    model = SdpaModule(0)
    q, k, v, kc, vc = _det_inputs(cfg(max_s))
    s_dim = torch.export.Dim("s", min=1, max=max_s)
    ep = torch.export.export(
        model,
        (q, k, v, kc, vc),
        dynamic_shapes=({1: s_dim}, {1: s_dim}, {1: s_dim}, None, None),
    )
    et = _lower_fully_delegated(ep, "sdpa_wide")
    with open(os.path.join(out_dir, "sdpa_wide.pte"), "wb") as f:
        f.write(et.buffer)
    for s in [max_s, 1]:
        live = cfg(s)
        q, k, v, kc, vc = _det_inputs(live)
        golden = _golden(live, q, k, v, kc, vc)
        for name, tensor in (
            ("q", q),
            ("k", k),
            ("v", v),
            ("kc", kc),
            ("vc", vc),
            ("golden", golden),
        ):
            tensor.detach().numpy().astype("<f4").tofile(
                os.path.join(out_dir, f"sdpa_wide.S{s}.{name}.bin")
            )
    print("Exported sdpa_wide.pte")


def _export_static_sdpa(out_dir: str, s: int, prefix: str) -> None:
    from executorch.backends.webgpu.test.ops.test_sdpa import (
        _det_inputs,
        _golden,
        SdpaConfig,
        SdpaModule,
    )

    cfg = SdpaConfig(prefix, SD_HQ, SD_HKV, SD_D, s, SD_CMAX, 0)
    inputs = _det_inputs(cfg)
    ep = torch.export.export(SdpaModule(0), inputs)
    et = _lower_fully_delegated(ep, prefix)
    with open(os.path.join(out_dir, f"{prefix}.pte"), "wb") as f:
        f.write(et.buffer)
    golden = _golden(cfg, *inputs)
    for name, tensor in zip(("q", "k", "v", "kc", "vc"), inputs):
        tensor.detach().numpy().astype("<f4").tofile(
            os.path.join(out_dir, f"{prefix}.S{s}.{name}.bin")
        )
    golden.detach().numpy().astype("<f4").tofile(
        os.path.join(out_dir, f"{prefix}.S{s}.golden.bin")
    )
    print(f"Exported {prefix}.pte")


SD_MASK_WINDOW = 4


class MaskedSdpaModule(torch.nn.Module):
    """sdpa_with_kv_cache with an additive sliding-window attn_mask [S, CMAX]
    (is_causal=False, as llama.custom_sdpa requires with a mask)."""

    def __init__(self, input_pos: int, s: int) -> None:
        super().__init__()
        self.input_pos = input_pos
        mask = torch.full((s, SD_CMAX), float("-inf"))
        for i in range(s):
            p = input_pos + i
            mask[i, max(0, p - SD_MASK_WINDOW + 1) : p + 1] = 0.0
        self.register_buffer("mask", mask)

    def forward(self, q, k, v, k_cache, v_cache):
        return torch.ops.llama.sdpa_with_kv_cache(
            q,
            k,
            v,
            k_cache,
            v_cache,
            self.input_pos,
            q.shape[1],
            self.mask,
            0.0,
            False,
            None,
        )


def _masked_sdpa_golden(cfg, mask, q, k, v, k_cache, v_cache) -> torch.Tensor:
    context_len = cfg.input_pos + cfg.s
    g = cfg.hq // cfg.hkv
    k_full = torch.cat([k_cache[0, : cfg.input_pos], k[0]]).double()
    v_full = torch.cat([v_cache[0, : cfg.input_pos], v[0]]).double()
    qh = q[0].double().transpose(0, 1)  # [Hq, S, D]
    kh = k_full.repeat_interleave(g, dim=1).transpose(0, 1)  # [Hq, C, D]
    vh = v_full.repeat_interleave(g, dim=1).transpose(0, 1)
    scores = qh @ kh.transpose(1, 2) / math.sqrt(cfg.d)
    scores = scores + mask[:, :context_len].double()
    out = torch.softmax(scores, dim=-1) @ vh  # [Hq, S, D]
    return out.transpose(0, 1).unsqueeze(0).float()


def _export_masked_sdpa(out_dir: str, s: int, input_pos: int, prefix: str) -> None:
    from executorch.backends.webgpu.test.ops.test_sdpa import _det_inputs, SdpaConfig

    cfg = SdpaConfig(prefix, SD_HQ, SD_HKV, SD_D, s, SD_CMAX, input_pos)
    inputs = _det_inputs(cfg)
    model = MaskedSdpaModule(input_pos, s)
    golden = _masked_sdpa_golden(cfg, model.mask, *inputs)
    ep = torch.export.export(model, tuple(t.clone() for t in inputs))
    et = _lower_fully_delegated(ep, prefix, partitioner_cls=WebGPUPartitioner)
    with open(os.path.join(out_dir, f"{prefix}.pte"), "wb") as f:
        f.write(et.buffer)
    for name, tensor in zip(("q", "k", "v", "kc", "vc"), inputs):
        tensor.detach().numpy().astype("<f4").tofile(
            os.path.join(out_dir, f"{prefix}.S{s}.{name}.bin")
        )
    golden.numpy().astype("<f4").tofile(
        os.path.join(out_dir, f"{prefix}.S{s}.golden.bin")
    )
    print(f"Exported {prefix}.pte")


# Dynamic embedding: int64 token ids (dynamic count) -> [N, EMBED] fp32.
EMB_VOCAB = 64
EMB_DIM = 64
EMB_GROUP = 32
EMB_MAXN = 16


def _write_embedding_goldens(
    out_dir: str,
    prefix: str,
    weight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    is_linear: bool,
) -> None:
    for n in [EMB_MAXN, 8, 1]:
        idx = (torch.arange(n, dtype=torch.long) * 7) % EMB_VOCAB
        golden = torch.ops.et_vk.embedding_q4gsw.default(
            weight, scales, group_size, idx, is_linear
        )
        idx.detach().numpy().astype("<i8").tofile(
            os.path.join(out_dir, f"{prefix}.S{n}.idx.bin")
        )
        golden.detach().numpy().astype("<f4").tofile(
            os.path.join(out_dir, f"{prefix}.S{n}.golden.bin")
        )
        print(f"  golden {prefix} N={n} (shape {tuple(golden.shape)})")


class _PackedEmbedding(torch.nn.Module):
    def __init__(self, is_linear_weight: bool) -> None:
        super().__init__()
        packed = torch.arange(EMB_VOCAB * (EMB_DIM // 2), dtype=torch.int64).reshape(
            EMB_VOCAB, EMB_DIM // 2
        )
        self.register_buffer("weight", (packed % 256).to(torch.uint8))
        self.register_buffer("scales", torch.ones(EMB_VOCAB, EMB_DIM // EMB_GROUP))
        self.is_linear_weight = is_linear_weight

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        return torch.ops.et_vk.embedding_q4gsw.default(
            self.weight,
            self.scales,
            EMB_GROUP,
            indices,
            self.is_linear_weight,
        )


def _write_packed_embedding_goldens(
    out_dir: str, prefix: str, model: _PackedEmbedding
) -> None:
    for n in [EMB_MAXN, 8, 1]:
        idx = (torch.arange(n, dtype=torch.long) * 7) % EMB_VOCAB
        golden = model(idx)
        idx.detach().numpy().astype("<i8").tofile(
            os.path.join(out_dir, f"{prefix}.S{n}.idx.bin")
        )
        golden.detach().numpy().astype("<f4").tofile(
            os.path.join(out_dir, f"{prefix}.S{n}.golden.bin")
        )


def export_dynamic_embedding_cases(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    from executorch.backends.webgpu.test.ops.test_embedding_q4gsw import (
        _make_quantized_model,
        _quant_params,
        Shape,
    )

    shape = Shape("dyn", EMB_VOCAB, EMB_DIM, EMB_GROUP, list(range(EMB_MAXN)))
    qm = _make_quantized_model(shape)
    idx_max = torch.arange(EMB_MAXN, dtype=torch.long)
    n_dim = torch.export.Dim("n", min=1, max=EMB_MAXN)
    ep = torch.export.export(qm, (idx_max,), dynamic_shapes=({0: n_dim},))
    et = _lower_fully_delegated(ep, "emb_dyn")
    with open(os.path.join(out_dir, "emb_dyn.pte"), "wb") as f:
        f.write(et.buffer)
    print("Exported emb_dyn.pte")
    weight, scales, group_size = _quant_params(qm)
    _write_embedding_goldens(out_dir, "emb_dyn", weight, scales, group_size, False)

    packed_models = {
        "emb_dyn_linear": _PackedEmbedding(True).eval(),
        "emb_dyn_nonlinear": _PackedEmbedding(False).eval(),
    }
    linear_golden = packed_models["emb_dyn_linear"](idx_max)
    nonlinear_golden = packed_models["emb_dyn_nonlinear"](idx_max)
    if torch.equal(linear_golden, nonlinear_golden):
        raise RuntimeError("embedding layout fixtures must distinguish nibble order")
    for prefix, model in packed_models.items():
        _export(
            model,
            (idx_max,),
            ({0: n_dim},),
            os.path.join(out_dir, f"{prefix}.pte"),
        )
        _write_packed_embedding_goldens(out_dir, prefix, model)


# Dynamic RoPE: xq/xk + freqs all share a dynamic seq-len S.
ROPE_NH = 8
ROPE_NKV = 2
ROPE_HD = 64
ROPE_MAXS = 16


def _export_dynamic_rope(out_dir: str) -> None:
    from executorch.backends.webgpu.test.ops.test_rope import _golden, _inputs, Shape
    from executorch.examples.models.llama.rope import RotaryEmbedding

    xq, xk, fc, fs = _inputs(Shape("dyn", 1, ROPE_MAXS, ROPE_NH, ROPE_NKV, ROPE_HD))
    s_dim = torch.export.Dim("s", min=1, max=ROPE_MAXS)
    ds = ({1: s_dim}, {1: s_dim}, {0: s_dim}, {0: s_dim})
    ep = torch.export.export(
        RotaryEmbedding().eval(), (xq, xk, fc, fs), dynamic_shapes=ds
    )
    et = _lower_fully_delegated(ep, "rope_dyn")
    with open(os.path.join(out_dir, "rope_dyn.pte"), "wb") as f:
        f.write(et.buffer)
    print("Exported rope_dyn.pte")
    for s in [ROPE_MAXS, 8, 1]:
        xq, xk, fc, fs = _inputs(Shape("dyn", 1, s, ROPE_NH, ROPE_NKV, ROPE_HD))
        gq, gk = _golden(xq, xk, fc, fs)
        for name, t in [
            ("xq", xq),
            ("xk", xk),
            ("fc", fc),
            ("fs", fs),
            ("gq", gq),
            ("gk", gk),
        ]:
            t.detach().cpu().numpy().astype("<f4").tofile(
                os.path.join(out_dir, f"rope_dyn.S{s}.{name}.bin")
            )
        print(f"  golden rope_dyn S={s}")


# Dynamic select_copy: input [2, 1, S, HIDDEN], select(0, -1) -> [1, S, HIDDEN].
SEL_LEAD = 2


def _export_dynamic_select(out_dir: str) -> None:
    model = SelectModule()
    s_dim = torch.export.Dim("s", min=1, max=MAXS)
    ep = torch.export.export(
        model,
        (_ramp((SEL_LEAD, 1, MAXS, HIDDEN)),),
        dynamic_shapes=({2: s_dim},),
    )
    et = _lower_fully_delegated(ep, "dyn_select")
    with open(os.path.join(out_dir, "dyn_select.pte"), "wb") as f:
        f.write(et.buffer)
    print("Exported dyn_select.pte")
    for s in [MAXS, 32, 1]:
        x = _ramp((SEL_LEAD, 1, s, HIDDEN))
        with torch.no_grad():
            g = model(x)
        x.detach().numpy().astype("<f4").tofile(
            os.path.join(out_dir, f"dyn_select.S{s}.input.bin")
        )
        g.detach().numpy().astype("<f4").tofile(
            os.path.join(out_dir, f"dyn_select.S{s}.golden.bin")
        )
        print(f"  golden dyn_select S={s} (shape {tuple(g.shape)})")


class TestDynamicShapeExport(unittest.TestCase):
    def test_q4_route_compile_specs(self) -> None:
        import tempfile

        model = RmsNormModule(HIDDEN).eval()
        x = _ramp((1, 1, MAXS, HIDDEN))
        ep = torch.export.export(model, (x,))
        _lower_fully_delegated(ep, "q4_route_negative_control")

        with tempfile.TemporaryDirectory() as d:
            _export_dynamic_qkv_routes(d)
            self.assertTrue(os.path.exists(os.path.join(d, "qkv_routes.pte")))
            self.assertTrue(os.path.exists(os.path.join(d, "qkv_bk64_routes.pte")))

    def test_export_dynamic_rms(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            export_dynamic_shape_cases(d)
            self.assertTrue(os.path.exists(os.path.join(d, "dyn_rms.pte")))
            self.assertTrue(os.path.exists(os.path.join(d, "dyn_rms.S1.golden.bin")))
            expected = [
                "dyn_conv1d.pte",
                "dyn_conv1d.S16.input.bin",
                "dyn_conv1d.S16.golden.bin",
                "dyn_conv1d.S9.input.bin",
                "dyn_conv1d.S9.golden.bin",
                "dyn_conv1d.S5.input.bin",
                "dyn_conv1d.S5.golden.bin",
                "dyn_layer_norm.pte",
                "dyn_layer_norm.S125.input.bin",
                "dyn_layer_norm.S125.golden0.bin",
                "dyn_layer_norm.S125.golden2.bin",
                "dyn_layer_norm.S7.golden1.bin",
                "dyn_layer_norm_rows.pte",
                "dyn_layer_norm_rows.S70000.input.bin",
                "dyn_layer_norm_rows.S1000.golden2.bin",
                "dyn_mean_keepdim.pte",
                "dyn_mean_keepdim.S125.input.bin",
                "dyn_mean_keepdim.S125.golden0.bin",
                "dyn_mean_keepdim.S125.golden3.bin",
                "dyn_mean_keepdim.S7.golden2.bin",
                "dyn_elu_silu.pte",
                "dyn_elu_silu.S32.input.bin",
                "dyn_elu_silu.S32.golden.bin",
                "dyn_erf_gelu.pte",
                "dyn_erf_gelu.S125.input.bin",
                "dyn_erf_gelu.S7.golden.bin",
                "dyn_mul_scalar.pte",
                "dyn_mul_scalar.S125.input.bin",
                "dyn_mul_scalar.S7.golden.bin",
                "dyn_expand_copy.pte",
                "dyn_expand_copy.S125.input.bin",
                "dyn_expand_copy.S7.golden1.bin",
                "dyn_symint_scalars.pte",
                "dyn_symint_scalars.S125.input.bin",
                "dyn_symint_scalars.S7.golden1.bin",
                "dyn_token_attention.pte",
                "dyn_token_attention.S12.idx.bin",
                "dyn_token_attention.S5.golden.bin",
                "dyn_view_family.pte",
                "dyn_view_family.S125.input.bin",
                "dyn_view_family.S7.golden2.bin",
                "dyn_bool_reduce.pte",
                "dyn_bool_reduce.S125.input.bin",
                "dyn_bool_reduce.S7.golden2.bin",
                "dyn_linear_bk64.pte",
                "dyn_linear_bk64.S512.input.bin",
                "dyn_linear_bk64.S512.golden.bin",
                "dyn_linear_bk64.S511.input.bin",
                "dyn_linear_bk64.S511.golden.bin",
                "dyn_linear_bk64.S508.golden.bin",
                "dyn_linear_bk64.S128.golden.bin",
                "dyn_linear_bk64.S127.golden.bin",
                "dyn_linear_bk64.S1.golden.bin",
                "dyn_linear_bk64_gate.pte",
                "dyn_linear_bk64_gate.S512.input.bin",
                "dyn_linear_bk64_gate.S512.golden.bin",
                "dyn_linear_bk64_gate.S508.golden.bin",
                "dyn_linear_bk64_gate.S128.golden.bin",
                "dyn_linear_bk64_down.pte",
                "dyn_linear_bk64_down.S512.input.bin",
                "dyn_linear_bk64_down.S512.golden.bin",
                "dyn_linear_bk64_down.S508.golden.bin",
                "dyn_linear_bk64_down.S128.golden.bin",
                "dyn_linear_bk64_group32.pte",
                "dyn_linear_bk64_bias.pte",
                "dyn_linear_bk64_kv_shape.pte",
                "dyn_qkv_bk64.pte",
                "dyn_qkv_bk64.S512.input.bin",
                "dyn_qkv_bk64.S512.q.bin",
                "dyn_qkv_bk64.S512.k.bin",
                "dyn_qkv_bk64.S512.v.bin",
                "dyn_qkv_bk64.S511.input.bin",
                "dyn_qkv_bk64.S511.q.bin",
                "dyn_qkv_bk64.S511.k.bin",
                "dyn_qkv_bk64.S511.v.bin",
                "dyn_qkv_bk64.S508.q.bin",
                "dyn_qkv_bk64.S508.k.bin",
                "dyn_qkv_bk64.S508.v.bin",
                "dyn_qkv_bk64.S128.q.bin",
                "dyn_qkv_bk64.S127.q.bin",
                "dyn_qkv_bk64.S16.q.bin",
                "dyn_qkv_bk64.S2.q.bin",
                "dyn_qkv_bk64.S1.q.bin",
                "dyn_qkv_bk64_group32.pte",
                "dyn_qkv_bk64_bias.pte",
                "dyn_qkv_bk64_wrong_width.pte",
                "dyn_qkv_bk64_different_input.pte",
                "dyn_qkv_bk64_maxm511.pte",
                "dyn_qkv_bk64_maxm511.S511.input.bin",
                "dyn_qkv_bk64_maxm511.S1.q.bin",
                "sdpa_k16_bad_cache_heads.pte",
                "sdpa_k16_qwen3.pte",
                "sdpa_k16_qwen3_near_scale.pte",
            ]
            for name in expected:
                with self.subTest(artifact=name):
                    self.assertGreater(os.path.getsize(os.path.join(d, name)), 0)
            for prefix, live_s in (
                ("sdpa_k16_llama", K16_LIVE_S),
                ("sdpa_k16_qwen3", QWEN3_LIVE_S),
                ("sdpa_k16_qwen3_near_scale", (128, 1)),
                ("sdpa_k16_wrong_geometry", (128, 1)),
                ("sdpa_k16_wrong_d", (128, 1)),
                ("sdpa_k16_wrong_scale", (128, 1)),
            ):
                with self.subTest(artifact=f"{prefix}.pte"):
                    self.assertGreater(
                        os.path.getsize(os.path.join(d, f"{prefix}.pte")), 0
                    )
                for kind in ("q", "k", "v", "control", "golden"):
                    name = f"{prefix}.prime.{kind}.bin"
                    with self.subTest(artifact=name):
                        self.assertGreater(os.path.getsize(os.path.join(d, name)), 0)
                for s in live_s:
                    for kind in ("q", "k", "v", "control", "golden"):
                        name = f"{prefix}.S{s}.{kind}.bin"
                        with self.subTest(artifact=name):
                            self.assertGreater(
                                os.path.getsize(os.path.join(d, name)), 0
                            )
            for kind in ("q", "k", "v", "control", "golden"):
                name = f"sdpa_k16_qwen3.initial.{kind}.bin"
                with self.subTest(artifact=name):
                    self.assertGreater(os.path.getsize(os.path.join(d, name)), 0)


if __name__ == "__main__":
    unittest.main()
