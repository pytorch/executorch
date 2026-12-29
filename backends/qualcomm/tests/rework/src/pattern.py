# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import inspect
import io
import math
import operator
from contextlib import ExitStack
from functools import partial
from itertools import product
from typing import TYPE_CHECKING

import pytest
import torch

from executorch.backends.qualcomm import _passes
from executorch.backends.qualcomm._passes import (
    FuseBatchNormWithConv as FuseBatchNormWithConvQnn,
)

# Also registers torch.ops.qnn_custom.hadamard_transform (asserted in RecomposeHadamard.test).
from executorch.backends.qualcomm.builders.custom_ops import _hadamard_matrix
from executorch.backends.qualcomm.builders.node_visitor import dq_ops, q_ops
from executorch.backends.qualcomm.serialization.qc_schema import (
    QnnExecuTorchBackendType,
)
from executorch.backends.qualcomm.tests.rework.conftest import (
    calibrate,
    check_exception,
    EXCEPTION_FROM_PASSES,
)
from executorch.backends.qualcomm.utils.check_qnn_version import (
    is_qnn_sdk_version_less_than,
)
from executorch.backends.qualcomm.utils.constants import (
    QCOM_AXIS_ORDER,
    QCOM_FALLBACK_NODE,
    QCOM_PASS_ACTIVATE_KEY,
    QCOM_QUANT_ATTRS,
    QCOM_REQUANTIZE,
    QCOM_SCALE,
    QCOM_ZERO_POINT,
)
from executorch.exir import EdgeCompileConfig, to_edge
from executorch.exir.delegate import executorch_call_delegate
from executorch.exir.dialects._ops import ops as exir_ops
from torch._functorch._aot_autograd.descriptors import (
    ParamAOTInput,
    PlainAOTInput,
    TangentAOTInput,
)
from torch._functorch.aot_autograd import aot_export_joint_with_descriptors
from torch.fx.passes.utils.source_matcher_utils import get_source_partitions

# Mechanism to not import but provide type hint below in this file.
if TYPE_CHECKING:
    from executorch.backends.qualcomm.tests.rework.passes.passes_helper import (
        Assertions,
        PassPipeline,
    )


def unpack_pass_fixtures(func):
    params = inspect.signature(func).parameters

    def wrapper(request, kwargs):
        extra_fixtures = set(params.keys()) - set(kwargs.keys())
        new_kwargs = {key: request.getfixturevalue(key) for key in extra_fixtures}
        return func(
            **{k: v for k, v in {**kwargs, **new_kwargs}.items() if k in params}
        )

    return wrapper


class SimpleModel(torch.nn.Module):
    """
    Reusable model for general testing purpose
    """

    def __init__(self, kernel_size: int = 3) -> None:
        super().__init__()
        kernel_sz = 32
        self.conv1 = torch.nn.Conv2d(
            kernel_sz, kernel_sz, kernel_size, padding=1, bias=True
        )
        self.conv2 = torch.nn.Conv2d(
            kernel_sz, kernel_sz, kernel_size, padding=1, bias=True
        )
        self.conv3 = torch.nn.Conv2d(
            kernel_sz, kernel_sz, kernel_size, padding=1, bias=False
        )
        self.conv4 = torch.nn.Conv2d(
            kernel_sz, kernel_sz, kernel_size, padding=1, bias=False
        )
        self.hardtanh = torch.nn.Hardtanh(min_val=0, max_val=6)
        self.relu = torch.nn.ReLU()
        self.batch_norm = torch.nn.BatchNorm2d(kernel_sz)
        self.linear = torch.nn.Linear(4, 10)
        self.eval()

    def forward(self, x, y):
        x1 = self.conv1(x)
        x2 = self.batch_norm(x1)
        x3 = self.relu(x2)
        x4 = self.conv2(x3)
        x5 = self.relu(x4)
        y1 = self.conv3(y)
        y2 = self.batch_norm(y1)
        y3 = self.relu(y2)
        y4 = self.conv4(y3)
        y5 = self.relu(y4)
        z = torch.add(x5, y5)
        z1 = torch.permute(z, (0, 3, 2, 1))
        z2 = torch.mean(z1, [1, 2], True)
        z3 = torch.reshape(z2, (8, -1))
        z4 = self.linear(z3)
        z5 = self.hardtanh(z4)
        return z5


class AnnotateAvgPool1D:
    class _AvgPool1d(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = torch.nn.AvgPool1d(kernel_size=3, stride=1, padding=1)

        def forward(self, x):
            return self.pool(x)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = AnnotateAvgPool1D._AvgPool1d()
        inputs = (torch.randn(1, 4, 16),)
        target_pass = _passes.AnnotateAvgPool1D
        _ = assertions
        gm = pass_pipeline.lower_edge_ep(
            module=module,
            sample_input=inputs,
            backend_type=backend_type,
            compile_spec=compile_spec,
            target_pass=target_pass,
            quantizer=quantizer,
        ).graph_module
        partitions = get_source_partitions(gm.graph, target_pass._SOURCE_OPS)
        nodes = list(partitions.values())[0][0].nodes
        assert all(
            QCOM_QUANT_ATTRS in n.meta for n in nodes
        ), "avg_pool1d partition nodes should have QCOM_QUANT_ATTRS"


class AnnotateGetAttr:
    class _Conv1d(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv1d(4, 8, kernel_size=3, padding=1)

        def forward(self, x):
            return self.conv(x)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        # Workflow:
        # 1. CanonicalizeConv rewrites the conv1d weight into a new get_attr node
        #    (dq_ops-consuming, in the quantized flow) with QCOM_QUANT_ATTRS set.
        # 2. LayoutTransform rebuilds the GraphModule and drops the quant metadata.
        # 3. AnnotateGetAttr repopulates it on the corresponding get_attr node.
        # 4. lift_constant_tensor_pass converts get_attr node into a
        #    "_lifted_tensor_constant*" placeholder while preserving its metadata.
        module = AnnotateGetAttr._Conv1d()
        inputs = (torch.randn(1, 4, 16),)
        target_pass = _passes.AnnotateGetAttr
        _ = assertions
        gm = pass_pipeline.lower_edge_ep(
            module=module,
            sample_input=inputs,
            backend_type=backend_type,
            compile_spec=compile_spec,
            target_pass=target_pass,
            quantizer=quantizer,
        ).graph_module

        lifted_constant_nodes = [
            n
            for n in gm.graph.nodes
            if n.op == "placeholder"
            and n.name.startswith("_lifted_tensor_constant")
            and list(n.users)[0].target in dq_ops
        ]
        assert (
            len(lifted_constant_nodes) > 0
        ), "expected at least one lifted tensor constant feeding a dequantize op"
        assert all(
            QCOM_QUANT_ATTRS in n.meta for n in lifted_constant_nodes
        ), "lifted tensor constants feeding a dequantize op should have QCOM_QUANT_ATTRS after AnnotateGetAttr"


class AnnotateQuantAttrs:
    class _Basic(torch.nn.Module):
        def forward(self, x):
            return torch.relu(x)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = AnnotateQuantAttrs._Basic()
        inputs = (torch.randn(1, 4),)
        target_pass = _passes.AnnotateQuantAttrs
        _ = assertions
        gm = pass_pipeline.lower_edge_ep(
            module=module,
            sample_input=inputs,
            backend_type=backend_type,
            compile_spec=compile_spec,
            target_pass=target_pass,
            quantizer=quantizer,
        ).graph_module
        annotated = [
            n
            for n in gm.graph.nodes
            if n.op == "call_function" and QCOM_QUANT_ATTRS in n.meta
        ]
        assert (
            len(annotated) > 0
        ), "op nodes should have QCOM_QUANT_ATTRS after AnnotateQuantAttrs"


class AnnotateStack:
    class _Basic(torch.nn.Module):
        def forward(self, x, y):
            return torch.stack([x, y], dim=0)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = AnnotateStack._Basic()
        inputs = (
            torch.randn(
                4,
            ),
            torch.randn(
                4,
            ),
        )
        target_pass = _passes.AnnotateStack
        _ = assertions
        gm = pass_pipeline.lower_edge_ep(
            module=module,
            sample_input=inputs,
            backend_type=backend_type,
            compile_spec=compile_spec,
            target_pass=target_pass,
            quantizer=quantizer,
        ).graph_module
        partitions = get_source_partitions(gm.graph, target_pass._SOURCE_OPS)
        nodes = list(partitions.values())[0][0].nodes
        # TODO: update this once lpai starts to support pack
        if backend_type != QnnExecuTorchBackendType.kLpaiBackend:
            assert all(
                QCOM_QUANT_ATTRS in n.meta for n in nodes
            ), "stack partition nodes should have QCOM_QUANT_ATTRS"


class AnnotateUnbind:
    class _Basic(torch.nn.Module):
        def forward(self, x):
            return torch.unbind(x, dim=0)

    class _Constant(torch.nn.Module):
        # quantized flows dequantize the constant straight from its folded data
        def __init__(self):
            super().__init__()
            self.table = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])

        def forward(self, x):
            a, b = torch.unbind(self.table, dim=0)
            return x * a + b

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        target_pass = _passes.AnnotateUnbind
        _ = assertions
        for module in (AnnotateUnbind._Basic(), AnnotateUnbind._Constant()):
            gm = pass_pipeline.lower_edge_ep(
                module=module,
                sample_input=(torch.randn(4, 4),),
                backend_type=backend_type,
                compile_spec=compile_spec,
                target_pass=target_pass,
                quantizer=quantizer,
            ).graph_module
            # TODO: update this once lpai starts to support unpack
            if backend_type != QnnExecuTorchBackendType.kLpaiBackend:
                partitions = get_source_partitions(gm.graph, target_pass._SOURCE_OPS)
                partition = list(partitions.values())[0][0]
                assert all(
                    QCOM_QUANT_ATTRS in n.meta for n in partition.nodes
                ), "unbind partition nodes should have QCOM_QUANT_ATTRS"
                if isinstance(module, AnnotateUnbind._Constant):
                    # without folding this case would be the same as _Basic
                    dq = partition.input_nodes[0]
                    assert (
                        dq.target in dq_ops and dq.args[0].target not in q_ops
                    ), "the constant should feed its dq directly"
                    quant_attrs = partition.nodes[0].meta[QCOM_QUANT_ATTRS]
                    assert [
                        quant_attrs[QCOM_SCALE],
                        quant_attrs[QCOM_ZERO_POINT],
                    ] == list(dq.args[1:3]), "unbind qparams should match its dq"


class BuildQuantIo:
    class _Basic(torch.nn.Module):
        def forward(self, x, y):
            return torch.add(x, y)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        from executorch.backends.qualcomm.utils.constants import QCOM_QUANTIZED_IO

        module = BuildQuantIo._Basic()
        inputs = (torch.randn(1, 4), torch.randn(1, 4))
        _ = assertions
        gm = pass_pipeline.lower_edge_ep(
            module=module,
            sample_input=inputs,
            backend_type=backend_type,
            compile_spec=compile_spec,
            target_pass=None,
            quantizer=quantizer,
        ).graph_module
        # tag placeholders (IO) with QCOM_QUANTIZED_IO
        for node in gm.graph.nodes:
            if node.op == "placeholder":
                node.meta[QCOM_QUANTIZED_IO] = torch.uint8

        gm = _passes.BuildQuantIo()(gm).graph_module
        for node in gm.graph.nodes:
            if node.op == "placeholder" and QCOM_QUANTIZED_IO in node.meta:
                assert (
                    node.meta["val"].dtype == torch.uint8
                ), "val.dtype should be updated to the QCOM_QUANTIZED_IO dtype"


class CanonicalizeConv:
    # --- Group 1: conv1d canonicalization (conv1d → unsqueeze + conv2d + squeeze) ---
    class _Conv1d(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv1d(4, 8, kernel_size=3, padding=1)

        def forward(self, x):
            return self.conv(x)

    class _ConvTranspose1d(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.ConvTranspose1d(4, 8, kernel_size=3, padding=1)

        def forward(self, x):
            return self.conv(x)

    # --- Group 2: transpose conv dilation (kernel dilated manually, dilation arg calibrated) ---
    class _ConvTranspose1dDilation(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.ConvTranspose1d(4, 8, kernel_size=3, dilation=2)

        def forward(self, x):
            return self.conv(x)

    class _ConvTranspose2dDilation(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.ConvTranspose2d(4, 8, kernel_size=3, dilation=2)

        def forward(self, x):
            return self.conv(x)

    class _ConvTranspose3dDilation(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.ConvTranspose3d(4, 8, kernel_size=3, dilation=2)

        def forward(self, x):
            return self.conv(x)

    @staticmethod
    def _assert_no_dilation(gm):
        """Assert dilation arg has been calibrated from edge convolution op."""
        for node in gm.graph.nodes:
            if node.target is exir_ops.edge.aten.convolution.default:
                dilation = node.args[5]
                assert all(
                    d == 1 for d in dilation
                ), f"{node.target} dilation arg (index 5) should be all ones"

    @staticmethod
    @unpack_pass_fixtures
    def test(
        subtests,
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        target_pass = _passes.CanonicalizeConv
        conv = exir_ops.edge.aten.convolution.default

        # --- Group 1: conv1d → unsqueeze_copy + conv2d + squeeze_copy ---
        with subtests.test(msg="conv1d"):
            gm = pass_pipeline.lower_edge_ep(
                module=CanonicalizeConv._Conv1d(),
                sample_input=(torch.randn(1, 4, 16),),
                target_pass=target_pass,
                backend_type=backend_type,
                compile_spec=compile_spec,
                quantizer=quantizer,
            ).graph_module
            assertions.assert_target_count(gm, conv, 1)
            assertions.assert_target_count(
                gm, exir_ops.edge.aten.unsqueeze_copy.default, 1
            )
            assertions.assert_target_count(gm, exir_ops.edge.aten.squeeze_copy.dims, 1)

        with subtests.test(msg="conv1d_transpose"):
            gm = pass_pipeline.lower_edge_ep(
                module=CanonicalizeConv._ConvTranspose1d(),
                sample_input=(torch.randn(1, 4, 8),),
                target_pass=target_pass,
                backend_type=backend_type,
                compile_spec=compile_spec,
                quantizer=quantizer,
            ).graph_module
            assertions.assert_target_count(gm, conv, 1)
            assertions.assert_target_count(
                gm, exir_ops.edge.aten.unsqueeze_copy.default, 1
            )
            assertions.assert_target_count(gm, exir_ops.edge.aten.squeeze_copy.dims, 1)

        # --- Group 2: transpose conv dilation — kernel dilated, dilation arg calibrated ---
        with subtests.test(msg="conv_transpose1d_dilation"):
            gm = pass_pipeline.lower_edge_ep(
                module=CanonicalizeConv._ConvTranspose1dDilation(),
                sample_input=(torch.randn(1, 4, 8),),
                target_pass=target_pass,
                backend_type=backend_type,
                compile_spec=compile_spec,
                quantizer=quantizer,
            ).graph_module
            assertions.assert_target_count(gm, conv, 1)
            CanonicalizeConv._assert_no_dilation(gm)

        with subtests.test(msg="conv_transpose2d_dilation"):
            gm = pass_pipeline.lower_edge_ep(
                module=CanonicalizeConv._ConvTranspose2dDilation(),
                sample_input=(torch.randn(1, 4, 8, 8),),
                target_pass=target_pass,
                backend_type=backend_type,
                compile_spec=compile_spec,
                quantizer=quantizer,
            ).graph_module
            assertions.assert_target_count(gm, conv, 1)
            CanonicalizeConv._assert_no_dilation(gm)

        # TODO: update this once lpai starts to support transpose_conv3d
        if backend_type != QnnExecuTorchBackendType.kLpaiBackend:
            with subtests.test(msg="conv_transpose3d_dilation"):
                gm = pass_pipeline.lower_edge_ep(
                    module=CanonicalizeConv._ConvTranspose3dDilation(),
                    sample_input=(torch.randn(1, 4, 4, 4, 4),),
                    target_pass=target_pass,
                    backend_type=backend_type,
                    compile_spec=compile_spec,
                    quantizer=quantizer,
                ).graph_module
                assertions.assert_target_count(gm, conv, 1)
                CanonicalizeConv._assert_no_dilation(gm)


class ConstantFolding:
    # --- Group 1: foldable const chains ---
    class _ConstChain(torch.nn.Module):
        """relu(a*b) -> permute -> reshape: whole chain collapses to one const."""

        def __init__(self):
            super().__init__()
            self.register_buffer("a", torch.randn(1, 3, 4, 4))
            self.register_buffer("b", torch.randn(1, 3, 4, 4))

        def forward(self, x):
            t = torch.relu(self.a * self.b).permute(0, 1, 3, 2).reshape(1, 3, 4, 4)
            return x + t

    class _ComplicatedChain(torch.nn.Module):
        """Ensure the pass handles the case where mutli user and a user can be folded while another cannot."""

        def __init__(self):
            super().__init__()
            self.register_buffer("a", torch.randn(1, 3, 4, 4))
            self.register_buffer("b", torch.randn(1, 3, 4, 4))
            self.register_buffer("c", torch.randn(1, 3, 4, 4))

        def forward(self, x):
            const1 = self.a + self.b
            const2 = const1 + self.c
            non_const1 = x + const1
            return const2 + non_const1

    class _MultiUserConst(torch.nn.Module):
        """One folded const feeding two distinct real ops: fold once, share it."""

        def __init__(self):
            super().__init__()
            self.register_buffer("a", torch.randn(1, 3, 4, 4))
            self.register_buffer("b", torch.randn(1, 3, 4, 4))

        def forward(self, x, y):
            t = self.a * self.b
            return x + t, y - t

    class _Bicubic(torch.nn.Module):
        """Motivating case: bicubic upsample of a position-embedding buffer."""

        def __init__(self):
            super().__init__()
            self.register_buffer("pos_emb", torch.randn(1, 3, 4, 4))

        def forward(self, x):
            up = torch.nn.functional.interpolate(
                self.pos_emb, scale_factor=2.0, mode="bicubic"
            )
            return x + up

    class _ConstReduction(torch.nn.Module):
        """Reduction over a const view: shape args are ints, result is a tensor."""

        def __init__(self):
            super().__init__()
            self.register_buffer("a", torch.randn(2, 6))

        def forward(self, x):
            return x + self.a.reshape(2, 3, 2).sum(-1)

    class _ConstDtypeChange(torch.nn.Module):
        """Const compare + cast: the folded value changes dtype (bool) mid-chain,
        so the materialized constant must carry the final dtype, not the leaves'."""

        def __init__(self):
            super().__init__()
            self.register_buffer("a", torch.randn(4, 4))
            self.register_buffer("b", torch.randn(4, 4))

        def forward(self, x):
            return x + (self.a > self.b).to(torch.float32)

    class _ConstGraphOutput(torch.nn.Module):
        """A const chain that *is* a graph output folds up to its last op, which stays."""

        def __init__(self):
            super().__init__()
            self.register_buffer("a", torch.randn(4, 4))
            self.register_buffer("b", torch.randn(4, 4))

        def forward(self, x):
            return torch.relu(self.a * self.b), x + x

    # --- Group 2: chains that must NOT fold ---
    class _MutableBuffer(torch.nn.Module):
        """Ensure Mutable Buffer is not folded"""

        def __init__(self):
            super().__init__()
            self.register_buffer("cache", torch.zeros(1, 3, 4, 4))
            self.register_buffer("w", torch.randn(1, 3, 4, 4))

        def forward(self, x, idx):
            scaled = self.cache * self.w
            self.cache.index_put_((idx,), x)
            return x + scaled

    class _UserInputChain(torch.nn.Module):
        """Const mixed with a user input: the op depends on x, so it cannot fold."""

        def __init__(self):
            super().__init__()
            self.register_buffer("a", torch.randn(1, 3, 4, 4))

        def forward(self, x):
            return (self.a * x) + self.a

    class _Conv2D(torch.nn.Module):
        # Ensure weight and bias dq is not folded

        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, 3, padding=1, bias=True)

        def forward(self, x):
            return self.conv(x)

    class _ImpureOp(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.register_buffer("a", torch.randn(1, 3, 4, 4))
            self.register_buffer("b", torch.randn(1, 3, 4, 4))

        def forward(self, x):
            return x + (self.a * self.b) + torch.rand(1, 3, 4, 4)

    class _NonTensorBoundary(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.register_buffer("a", torch.randn(1, 3, 4, 4))

        def forward(self, x):
            return torch.clamp(x, min=self.a.min().item())

    @staticmethod
    def _lower(pass_pipeline, module, inputs, backend_type, compile_spec, quantizer):
        return pass_pipeline.lower_edge_ep(
            module=module,
            sample_input=inputs,
            target_pass=_passes.ConstantFolding,
            backend_type=backend_type,
            compile_spec=compile_spec,
            quantizer=quantizer,
        )

    # TODO: Make this a general helper test and verify in all passes.
    @staticmethod
    def _assert_numeric_match(edge_ep, module, inputs, is_fp):
        """
        Bigger tolerance for quantized since weights got quantized.
        """
        got = edge_ep.module()(*inputs)
        got = got if isinstance(got, (tuple, list)) else (got,)
        ref = module(*inputs)
        ref = ref if isinstance(ref, (tuple, list)) else (ref,)
        tolerance = 1e-5 if is_fp else 3e-1
        for i, (g, r) in enumerate(zip(got, ref)):
            assert torch.allclose(g, r, atol=tolerance, rtol=tolerance), (
                f"ConstantFolding changed output {i}: "
                f"max abs diff = {(g - r).abs().max().item()}"
            )

    @staticmethod
    @unpack_pass_fixtures
    def test(
        subtests,
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        lower = partial(
            ConstantFolding._lower,
            pass_pipeline,
            backend_type=backend_type,
            compile_spec=compile_spec,
            quantizer=quantizer,
        )
        is_fp = quantizer is None

        # --- Group 1: const chains that fold on an unquantized graph ---
        with subtests.test(msg="const_chain_collapses"):
            inputs = (torch.randn(1, 3, 4, 4),)
            module = ConstantFolding._ConstChain()
            edge_ep = lower(module, inputs)
            gm = edge_ep.graph_module
            for target in (
                exir_ops.edge.aten.mul.Tensor,
                exir_ops.edge.aten.relu.default,
                exir_ops.edge.aten.permute_copy.default,
                exir_ops.edge.aten.view_copy.default,
            ):
                assertions.assert_no_target(gm, target)
            assertions.assert_target_count(gm, exir_ops.edge.aten.add.Tensor, 1)
            ConstantFolding._assert_numeric_match(edge_ep, module, inputs, is_fp)

        with subtests.test(msg="complicated_chain"):
            inputs = (torch.randn(1, 3, 4, 4),)
            module = ConstantFolding._ComplicatedChain()
            edge_ep = lower(module, inputs)
            gm = edge_ep.graph_module
            assertions.assert_target_count(gm, exir_ops.edge.aten.add.Tensor, 2)
            ConstantFolding._assert_numeric_match(edge_ep, module, inputs, is_fp)

        with subtests.test(msg="upsample_bicubic2d"):
            inputs = (torch.randn(1, 3, 8, 8),)
            module = ConstantFolding._Bicubic()
            edge_ep = lower(module, inputs)
            gm = edge_ep.graph_module
            assertions.assert_no_target(gm, exir_ops.edge.aten.upsample_bicubic2d.vec)
            assertions.assert_target_count(gm, exir_ops.edge.aten.add.Tensor, 1)
            ConstantFolding._assert_numeric_match(edge_ep, module, inputs, is_fp)

        with subtests.test(msg="const_shared_by_two_users"):
            inputs = (torch.randn(1, 3, 4, 4), torch.randn(1, 3, 4, 4))
            module = ConstantFolding._MultiUserConst()
            edge_ep = lower(module, inputs)
            gm = edge_ep.graph_module
            # One fold serves both users; neither real op is duplicated.
            assertions.assert_no_target(gm, exir_ops.edge.aten.mul.Tensor)
            assertions.assert_target_count(gm, exir_ops.edge.aten.add.Tensor, 1)
            assertions.assert_target_count(gm, exir_ops.edge.aten.sub.Tensor, 1)
            ConstantFolding._assert_numeric_match(edge_ep, module, inputs, is_fp)

        with subtests.test(msg="const_reduction"):
            inputs = (torch.randn(2, 3),)
            module = ConstantFolding._ConstReduction()
            edge_ep = lower(module, inputs)
            gm = edge_ep.graph_module
            assertions.assert_no_target(gm, exir_ops.edge.aten.sum.dim_IntList)
            assertions.assert_target_count(gm, exir_ops.edge.aten.add.Tensor, 1)
            ConstantFolding._assert_numeric_match(edge_ep, module, inputs, is_fp)

        with subtests.test(msg="const_dtype_change"):
            inputs = (torch.randn(4, 4),)
            module = ConstantFolding._ConstDtypeChange()
            edge_ep = lower(module, inputs)
            gm = edge_ep.graph_module
            assertions.assert_no_target(gm, exir_ops.edge.aten.gt.Tensor)
            assertions.assert_target_count(gm, exir_ops.edge.aten.add.Tensor, 1)
            ConstantFolding._assert_numeric_match(edge_ep, module, inputs, is_fp)

        with subtests.test(msg="folded_const_as_graph_output"):
            inputs = (torch.randn(4, 4),)
            module = ConstantFolding._ConstGraphOutput()
            edge_ep = lower(module, inputs)
            gm = edge_ep.graph_module
            assertions.assert_no_target(gm, exir_ops.edge.aten.mul.Tensor)
            out_args = gm.graph.output_node().args[0]
            assert len(out_args) == 2, f"expected 2 graph outputs, got {len(out_args)}"
            const_out = out_args[0]
            assert const_out.target == exir_ops.edge.aten.relu.default, (
                f"a graph output should stay computed, "
                f"got {const_out.op} ({const_out.target})"
            )
            assert const_out.args[0].op in ("placeholder", "get_attr"), (
                f"the relu should read the folded mul, "
                f"got {const_out.args[0].op} ({const_out.args[0].target})"
            )
            ConstantFolding._assert_numeric_match(edge_ep, module, inputs, is_fp)

        # --- Group 2: chains that must never fold, quantized or not ---
        with subtests.test(msg="mutable_buffer_not_folded"):
            inputs = (torch.randn(1, 3, 4, 4), torch.tensor([0]))
            module = ConstantFolding._MutableBuffer()
            edge_ep = lower(module, inputs)
            gm = edge_ep.graph_module
            assertions.assert_target_count(gm, exir_ops.edge.aten.mul.Tensor, 1)
            cache_nodes = [
                n for n in gm.graph.nodes if n.op == "placeholder" and "cache" in n.name
            ]
            assert (
                len(cache_nodes) == 1
            ), "mutable buffer placeholder disappeared entirely"
            mul_nodes = [
                n
                for n in gm.graph.nodes
                if n.op == "call_function" and n.target == exir_ops.edge.aten.mul.Tensor
            ]
            assert len(mul_nodes) == 1, "mul node disappeared entirely"
            cache_node = cache_nodes[0]
            mul_node = mul_nodes[0]
            assert (
                len(cache_node.users) == 2
            ), "mutable buffer has no users left: should have multiply and index_put"
            assert cache_node in mul_node.args, (
                f"mul no longer reads the mutable buffer directly; "
                f"args={[getattr(a, 'name', a) for a in mul_node.args]}"
            )

        with subtests.test(msg="user_input_blocks_fold"):
            inputs = (torch.randn(1, 3, 4, 4),)
            module = ConstantFolding._UserInputChain()
            edge_ep = lower(module, inputs)
            gm = edge_ep.graph_module
            # `a * x` depends on x, so neither it nor the following add is folded.
            assertions.assert_target_count(gm, exir_ops.edge.aten.mul.Tensor, 1)
            assertions.assert_target_count(gm, exir_ops.edge.aten.add.Tensor, 1)
            ConstantFolding._assert_numeric_match(edge_ep, module, inputs, is_fp)

        with subtests.test(msg="impure_op_not_folded"):
            inputs = (torch.randn(1, 3, 4, 4),)
            module = ConstantFolding._ImpureOp()
            edge_ep = lower(module, inputs)
            gm = edge_ep.graph_module
            assertions.assert_target_count(gm, exir_ops.edge.aten.rand.default, 1)
            assertions.assert_no_target(gm, exir_ops.edge.aten.mul.Tensor)

        with subtests.test(msg="non_tensor_boundary_not_materialized"):
            inputs = (torch.randn(1, 3, 4, 4),)
            module = ConstantFolding._NonTensorBoundary()
            edge_ep = lower(module, inputs)
            gm = edge_ep.graph_module
            assert not [
                n
                for n in gm.graph.nodes
                if _passes.ConstantFolding._TENSOR_CONSTANT_PREFIX in n.name
            ], "the scalar boundary was materialized as a buffer"
            ConstantFolding._assert_numeric_match(edge_ep, module, inputs, is_fp)

        # --- Group 3: quantized-only invariant ---
        if quantizer is not None:
            with subtests.test(msg="preserve_conv_dq"):
                inputs = (torch.randn(1, 3, 8, 8),)
                module = ConstantFolding._Conv2D()
                edge_ep = lower(module, inputs)
                gm = edge_ep.graph_module
                assertions.assert_target_count(gm, dq_ops, 2)
                assertions.assert_target_count(
                    gm, exir_ops.edge.aten.convolution.default, 1
                )
                ConstantFolding._assert_numeric_match(edge_ep, module, inputs, is_fp)

            with subtests.test(msg="quantized_fold_boundary_keeps_quant_attrs"):
                inputs = (torch.randn(1, 3, 8, 8),)
                module = ConstantFolding._Bicubic()
                edge_ep = lower(module, inputs)
                gm = edge_ep.graph_module
                # The boundary here is upsample_bicubic2d, not a dq, so the folded
                # constant only stays quantized if it inherits the boundary's attrs.
                user_inputs = set(edge_ep.graph_signature.user_inputs)
                add_node = [
                    n
                    for n in gm.graph.nodes
                    if n.op == "call_function"
                    and n.target == exir_ops.edge.aten.add.Tensor
                ][0]
                folded = [
                    a
                    for a in add_node.args
                    if isinstance(a, torch.fx.Node)
                    and a.op == "placeholder"
                    and a.name not in user_inputs
                ]
                assert (
                    len(folded) == 1
                ), f"expected one folded constant feeding add, got {folded}"
                assert QCOM_QUANT_ATTRS in folded[0].meta, (
                    f"folded constant {folded[0].name} lost its quant attrs; a float "
                    f"value would reach add in a quantized graph"
                )

    @staticmethod
    @unpack_pass_fixtures
    def test_idempotent(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        pass_pipeline: PassPipeline,
    ):
        """Ensuring that running this pass 1 time V.S multiple times returns the same graph."""
        inputs = (torch.randn(1, 3, 4, 4),)
        edge_ep = ConstantFolding._lower(
            pass_pipeline,
            ConstantFolding._ConstChain(),
            inputs,
            backend_type=backend_type,
            compile_spec=compile_spec,
            quantizer=quantizer,
        )
        before = [n.name for n in edge_ep.graph.nodes]
        gm = _passes.ConstantFolding(edge_ep)(edge_ep.graph_module).graph_module
        after = [n.name for n in gm.graph.nodes]
        assert (
            before == after
        ), f"ConstantFolding is not idempotent:\nbefore={before}\nafter ={after}"


class ConvertBmmToMatmul:
    class _Basic(torch.nn.Module):
        def forward(self, x, y):
            return torch.bmm(x, y)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        from executorch.backends.qualcomm._passes.qnn_pass_manager import (
            get_qnn_pass_manager_cls,
        )

        passes_job = get_qnn_pass_manager_cls(backend_type).get_capture_program_passes()
        passes_job[_passes.ConvertBmmToMatmul][QCOM_PASS_ACTIVATE_KEY] = True
        module = ConvertBmmToMatmul._Basic()
        inputs = (torch.randn(2, 4, 8), torch.randn(2, 8, 4))
        target_pass = _passes.ConvertBmmToMatmul
        gm = pass_pipeline.lower_edge_ep(
            module=module,
            sample_input=inputs,
            backend_type=backend_type,
            compile_spec=compile_spec,
            target_pass=target_pass,
            quantizer=quantizer,
            passes_job=passes_job,
        ).graph_module
        assertions.assert_no_target(gm, exir_ops.edge.aten.bmm.default)
        assertions.assert_target_count(gm, exir_ops.edge.aten.matmul.default, 1)


class ConvertLinearToConv2d:
    class _Basic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(8, 4)

        def forward(self, x):
            return self.linear(x)

    class _SharedWeight(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(4, 8))

        def forward(self, x, y):
            return torch.nn.functional.linear(
                x, self.weight
            ) + torch.nn.functional.linear(y, self.weight)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        subtests,
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        target_pass = _passes.ConvertLinearToConv2d
        if quantizer is None:
            conv = exir_ops.edge.aten.convolution.default
            linear = exir_ops.edge.aten.linear.default
            view = exir_ops.edge.aten.view_copy.default
            permute = exir_ops.edge.aten.permute_copy.default

            def lower(module, sample_input):
                return pass_pipeline.lower_edge_ep(
                    module=module,
                    sample_input=sample_input,
                    backend_type=backend_type,
                    compile_spec=compile_spec,
                    target_pass=target_pass,
                    quantizer=quantizer,
                    convert_linear_to_conv2d=True,
                ).graph_module

        else:
            conv = torch.ops.aten.conv2d.default
            linear = torch.ops.aten.linear.default
            view = torch.ops.aten.reshape.default
            permute = torch.ops.aten.permute.default

            def lower(module, sample_input):
                aten_gm = pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=sample_input,
                    target_pass=target_pass,
                    backend_type=backend_type,
                    convert_linear_to_conv2d=True,
                )

                # This is an extra test to ensure nn_module_stack got propagated
                # to edge graph.
                prev_convert = quantizer._convert_linear_to_conv2d
                quantizer.set_convert_linear_to_conv2d(True)
                try:
                    # The quantizer fixture is cached and shared across tests, so the
                    # annotation-time flag is restored before returning.
                    edge_gm = pass_pipeline.lower_edge_ep(
                        module=module,
                        sample_input=sample_input,
                        backend_type=backend_type,
                        compile_spec=compile_spec,
                        target_pass=target_pass,
                        quantizer=quantizer,
                        convert_linear_to_conv2d=True,
                    ).graph_module
                finally:
                    quantizer.set_convert_linear_to_conv2d(prev_convert)

                edge_conv = exir_ops.edge.aten.convolution.default
                assertions.assert_target_count_at_least(edge_gm, edge_conv, 1)
                for node in edge_gm.graph.nodes:
                    if node.target == edge_conv:
                        stack = node.meta["nn_module_stack"]
                        assert any(
                            path.endswith(".conv") for path, _ in stack.values()
                        ), f"{node} lost annotation-phase .conv module path: {stack}"

                return aten_gm

        with subtests.test(msg="basic"):
            gm = lower(ConvertLinearToConv2d._Basic(), (torch.randn(2, 8),))
            assertions.assert_no_target(gm, linear)
            assertions.assert_target_count(gm, conv, 1)
            # rank-2 input: reshape×2 (input + output restore) + permute×2 (pre/post conv)
            assertions.assert_target_count(gm, view, 2)
            assertions.assert_target_count(gm, permute, 2)

        with subtests.test(msg="shared_weight"):
            gm = lower(
                ConvertLinearToConv2d._SharedWeight(),
                (torch.randn(2, 8), torch.randn(2, 8)),
            )
            assertions.assert_no_target(gm, linear)
            assertions.assert_target_count(gm, conv, 2)
            conv_weight_sources = {
                node.args[1] for node in gm.graph.nodes if node.target is conv
            }
            assert (
                len(conv_weight_sources) == 1
            ), f"expected both convolution nodes to share one weight source, got {conv_weight_sources}"


class ConvertMhaToSha:
    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        from executorch.backends.qualcomm.utils.utils import (
            convert_linear_to_conv2d as _cvt_linear,
        )
        from executorch.examples.models.llama.model_args import ModelArgs
        from executorch.examples.qualcomm.oss_scripts.llama.masking_utils import (
            CausalAttentionMask,
        )
        from executorch.examples.qualcomm.oss_scripts.llama.model.static_llama import (
            LlamaAttention,
        )

        _ = assertions
        args = ModelArgs()
        args.max_seq_len = 128
        args.max_context_len = 128
        args.ar_len = 32
        args.use_kv_cache = True
        args.dim = 32
        args.n_heads = 8
        args.n_kv_heads = 8
        args.n_layers = 2
        args.head_dim = args.dim // args.n_heads
        mod = _cvt_linear(LlamaAttention(0, args, True))

        hidden_states = torch.randn(args.max_batch_size, args.ar_len, args.dim)
        freqs_cos = torch.randn(args.ar_len, 1)
        freqs_sin = torch.randn(args.ar_len, 1)
        atten_mask = CausalAttentionMask(
            args.max_batch_size, args.ar_len, args.max_seq_len
        )
        k_cache = torch.zeros(
            args.max_batch_size,
            args.n_kv_heads,
            args.head_dim,
            args.max_seq_len - args.ar_len,
        )
        v_cache = torch.zeros(
            args.max_batch_size,
            args.n_kv_heads,
            args.max_seq_len - args.ar_len,
            args.head_dim,
        )
        sample_input = (
            hidden_states,
            freqs_cos,
            freqs_sin,
            atten_mask.mask,
            k_cache,
            v_cache,
        )

        # Phase 1: lower_edge_ep runs full edge pipeline (RemoveRedundancy,
        # ConvertBmmToMatmul, etc.); MHA→SHA is in preprocess so not yet run
        edge_ep = pass_pipeline.lower_edge_ep(
            module=mod,
            sample_input=sample_input,
            backend_type=backend_type,
            compile_spec=compile_spec,
            quantizer=quantizer,
        )
        conv_before = [
            n
            for n in edge_ep.graph.nodes
            if n.target == exir_ops.edge.aten.convolution.default
        ]
        assert (
            len(conv_before) == 4
        ), f"expected 4 conv nodes (WQ/WK/WV/O) before MHA→SHA, got {len(conv_before)}"

        # Phase 2: lower_preprocess_gm with use_mha2sha=True splits heads
        gm = pass_pipeline.lower_preprocess_gm(
            module=mod,
            sample_input=sample_input,
            backend_type=backend_type,
            compile_spec=compile_spec,
            target_pass=_passes.ConvertMhaToSha,
            quantizer=quantizer,
            use_mha2sha=True,
        )
        conv_after = [
            n
            for n in gm.graph.nodes
            if n.target == exir_ops.edge.aten.convolution.default
        ]
        # n_heads×3 (WQ, WK, WV per head) + 1 (O) = 8×3+1 = 25
        assert (
            len(conv_after) == 25
        ), f"expected 25 conv nodes after MHA→SHA, got {len(conv_after)}"


class ConvertSquareToPow:
    class _Basic(torch.nn.Module):
        def forward(self, x):
            return torch.square(x)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = ConvertSquareToPow._Basic()
        inputs = (torch.randn(3, 4),)
        target_pass = _passes.ConvertSquareToPow
        _ = compile_spec

        gm = pass_pipeline.lower_export_gm(
            module=module,
            sample_input=inputs,
            target_pass=target_pass,
            backend_type=backend_type,
            quantizer=quantizer,
        )
        assertions.assert_no_target(gm, torch.ops.aten.square.default)
        assertions.assert_target_count(gm, torch.ops.aten.pow.Tensor_Scalar, 1)
        for node in gm.graph.nodes:
            if node.target == torch.ops.aten.pow.Tensor_Scalar:
                assert node.args[1] == 2, "pow exponent should be 2"


class DecomposeAcos:
    class _Basic(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, x):
            return torch.acos(x)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = DecomposeAcos._Basic()
        inputs = (torch.rand(3, 4) * 2 - 1,)
        target_pass = _passes.DecomposeAcos

        if quantizer is None:
            gm = pass_pipeline.lower_edge_ep(
                module=module,
                sample_input=inputs,
                backend_type=backend_type,
                compile_spec=compile_spec,
                target_pass=target_pass,
                quantizer=quantizer,
            ).graph_module
        else:
            gm = pass_pipeline.lower_annotation_gm(
                module=module,
                sample_input=inputs,
                target_pass=target_pass,
                backend_type=backend_type,
            )
        assertions.assert_target_count(
            gm, {torch.ops.aten.asin.default, exir_ops.edge.aten.asin.default}, 1
        )


class DecomposeAddmm:
    class _WithAlphaBeta(torch.nn.Module):
        def __init__(self, alpha=1, beta=1):
            super().__init__()
            self.alpha = alpha
            self.beta = beta

        def forward(self, bias, x, w):
            return torch.addmm(bias, x, w, alpha=self.alpha, beta=self.beta)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        subtests,
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        # (alpha, beta, expected_mm, expected_add, expected_mul)
        cases = [
            ("default", 1, 1, 1, 1, 0),
            ("alpha_only", 2, 1, 1, 1, 1),
            ("beta_only", 1, 3, 1, 1, 1),
            ("alpha_and_beta", 2, 3, 1, 1, 2),
        ]
        inputs = (torch.randn(8), torch.randn(4, 3), torch.randn(3, 8))
        target_pass = _passes.DecomposeAddmm

        for label, alpha, beta, exp_mm, exp_add, exp_mul in cases:
            with subtests.test(msg=label):
                module = DecomposeAddmm._WithAlphaBeta(alpha=alpha, beta=beta)

                match backend_type:
                    case QnnExecuTorchBackendType.kGpuBackend:
                        gm = pass_pipeline.lower_edge_ep(
                            module=module,
                            sample_input=inputs,
                            backend_type=backend_type,
                            compile_spec=compile_spec,
                            target_pass=target_pass,
                        ).graph_module
                    case QnnExecuTorchBackendType.kHtpBackend:
                        if quantizer:
                            gm = pass_pipeline.lower_annotation_gm(
                                module=module,
                                sample_input=inputs,
                                target_pass=target_pass,
                                backend_type=backend_type,
                            )
                        else:
                            gm = pass_pipeline.lower_edge_ep(
                                module=module,
                                sample_input=inputs,
                                backend_type=backend_type,
                                compile_spec=compile_spec,
                                target_pass=target_pass,
                            ).graph_module
                    case QnnExecuTorchBackendType.kLpaiBackend:
                        gm = pass_pipeline.lower_annotation_gm(
                            module=module,
                            sample_input=inputs,
                            target_pass=target_pass,
                            backend_type=backend_type,
                        )
                    case _:
                        raise AssertionError(f"unhandled backend_type: {backend_type}")

                assertions.assert_no_target(
                    gm, {torch.ops.aten.addmm.default, exir_ops.edge.aten.addmm.default}
                )
                assertions.assert_target_count(
                    gm,
                    {torch.ops.aten.mm.default, exir_ops.edge.aten.mm.default},
                    exp_mm,
                )
                assertions.assert_target_count(
                    gm,
                    {torch.ops.aten.add.Tensor, exir_ops.edge.aten.add.Tensor},
                    exp_add,
                )
                assertions.assert_target_count(
                    gm,
                    {torch.ops.aten.mul.Tensor, exir_ops.edge.aten.mul.Tensor},
                    exp_mul,
                )


class DecomposeAny:
    class _WithDim(torch.nn.Module):
        def __init__(self, dim, keepdim=False):
            super().__init__()
            self.dim = dim
            self.keepdim = keepdim

        def forward(self, x):
            return torch.any(x, dim=self.dim, keepdim=self.keepdim)

    class _AllReduce(torch.nn.Module):
        def forward(self, x):
            return torch.any(x)

    @staticmethod
    def _get_gm(
        module,
        inputs,
        target_pass,
        pass_pipeline,
        backend_type,
        compile_spec,
    ):
        return pass_pipeline.lower_edge_ep(
            module=module,
            sample_input=inputs,
            backend_type=backend_type,
            compile_spec=compile_spec,
            target_pass=target_pass,
        ).graph_module

    @staticmethod
    @unpack_pass_fixtures
    def test(
        subtests,
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        inputs = (torch.randint(0, 2, (4, 4), dtype=torch.bool),)
        target_pass = _passes.DecomposeAny
        _ = quantizer

        # dim given, keepdim=False: _to_copy×2 + sum + ne, no flatten
        with subtests.test(msg="dim_keepdim_false"):
            gm = DecomposeAny._get_gm(
                DecomposeAny._WithDim(dim=0, keepdim=False),
                inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                compile_spec,
            )
            assertions.assert_no_target(gm, {exir_ops.edge.aten.any.dim})
            assertions.assert_target_count(gm, {exir_ops.edge.aten.sum.dim_IntList}, 1)
            assertions.assert_no_target(gm, {exir_ops.edge.aten.view_copy.default})

        # dim given, keepdim=True: same op set, sum preserves dimension
        with subtests.test(msg="dim_keepdim_true"):
            gm = DecomposeAny._get_gm(
                DecomposeAny._WithDim(dim=0, keepdim=True),
                inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                compile_spec,
            )
            assertions.assert_no_target(gm, {exir_ops.edge.aten.any.dim})
            assertions.assert_target_count(gm, {exir_ops.edge.aten.sum.dim_IntList}, 1)

        # dim=None (all-reduce): flatten inserted before cast+sum+ne
        with subtests.test(msg="dim_none"):
            gm = DecomposeAny._get_gm(
                DecomposeAny._AllReduce(),
                inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                compile_spec,
            )
            assertions.assert_no_target(gm, {exir_ops.edge.aten.any.default})
            assertions.assert_target_count(gm, {exir_ops.edge.aten.sum.dim_IntList}, 1)
            assertions.assert_target_count(
                gm, {exir_ops.edge.aten.view_copy.default}, 1
            )


class DecomposeAtan2:
    class _Basic(torch.nn.Module):
        def forward(self, y, x):
            return torch.atan2(y, x)

    @staticmethod
    def _assert_decomposed(gm, assertions, extra_to_copy=0):
        assertions.assert_no_target(
            gm, {torch.ops.aten.atan2.default, exir_ops.edge.aten.atan2.default}
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.atan.default, exir_ops.edge.aten.atan.default}, 1
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.div.Tensor, exir_ops.edge.aten.div.Tensor}, 1
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.add.Tensor, exir_ops.edge.aten.add.Tensor}, 1
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.where.self, exir_ops.edge.aten.where.self}, 6
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.eq.Tensor, exir_ops.edge.aten.eq.Tensor}, 2
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.lt.Tensor, exir_ops.edge.aten.lt.Tensor}, 1
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.ge.Tensor, exir_ops.edge.aten.ge.Tensor}, 1
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.gt.Tensor, exir_ops.edge.aten.gt.Tensor}, 1
        )
        if extra_to_copy:
            assertions.assert_target_count(
                gm,
                {torch.ops.aten._to_copy.default, exir_ops.edge.aten._to_copy.default},
                extra_to_copy,
            )

    @staticmethod
    @unpack_pass_fixtures
    def test(
        subtests,
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = DecomposeAtan2._Basic()
        target_pass = _passes.DecomposeAtan2

        cases = [
            ("float_inputs", (torch.randn(3, 4), torch.randn(3, 4)), 0),
            (
                "int_inputs",
                (torch.randint(-5, 5, (3, 4)), torch.randint(-5, 5, (3, 4))),
                2,
            ),
        ]

        for label, inputs, extra_to_copy in cases:
            with subtests.test(msg=label):
                match backend_type:
                    case QnnExecuTorchBackendType.kGpuBackend:
                        gm = pass_pipeline.lower_edge_ep(
                            module=module,
                            sample_input=inputs,
                            backend_type=backend_type,
                            compile_spec=compile_spec,
                            target_pass=target_pass,
                        ).graph_module
                    case QnnExecuTorchBackendType.kHtpBackend:
                        if quantizer:
                            gm = pass_pipeline.lower_annotation_gm(
                                module=module,
                                sample_input=inputs,
                                target_pass=target_pass,
                                backend_type=backend_type,
                            )
                        else:
                            gm = pass_pipeline.lower_edge_ep(
                                module=module,
                                sample_input=inputs,
                                backend_type=backend_type,
                                compile_spec=compile_spec,
                                target_pass=target_pass,
                            ).graph_module
                    case QnnExecuTorchBackendType.kLpaiBackend:
                        gm = pass_pipeline.lower_annotation_gm(
                            module=module,
                            sample_input=inputs,
                            target_pass=target_pass,
                            backend_type=backend_type,
                        )
                    case _:
                        raise AssertionError(f"unhandled backend_type: {backend_type}")
                DecomposeAtan2._assert_decomposed(
                    gm, assertions, extra_to_copy=extra_to_copy
                )


class DecomposeBinaryAlpha:
    class _TensorAdd(torch.nn.Module):
        def forward(self, x, y):
            return torch.add(x, y, alpha=2)

    class _TensorSub(torch.nn.Module):
        def forward(self, x, y):
            return torch.sub(x, y, alpha=2)

    class _ConstantAdd(torch.nn.Module):
        # alpha with a constant second operand: pass folds alpha in-place (no mul inserted)
        def forward(self, x):
            return torch.add(x, 3.0, alpha=2)

    class _ConstantSub(torch.nn.Module):
        def forward(self, x):
            return torch.sub(x, 3.0, alpha=2)

    @staticmethod
    def _get_gm(module, inputs, target_pass, pass_pipeline, backend_type, quantizer):
        match backend_type:
            case QnnExecuTorchBackendType.kGpuBackend:
                return pass_pipeline.lower_export_gm(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    target_pass=target_pass,
                )
            case QnnExecuTorchBackendType.kHtpBackend:
                if quantizer:
                    return pass_pipeline.lower_annotation_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                    )
                else:
                    return pass_pipeline.lower_export_gm(
                        module=module,
                        sample_input=inputs,
                        backend_type=backend_type,
                        target_pass=target_pass,
                    )
            case QnnExecuTorchBackendType.kLpaiBackend:
                return pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
            case _:
                raise AssertionError(f"unhandled backend_type: {backend_type}")

    @staticmethod
    @unpack_pass_fixtures
    def test(
        subtests,
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        target_pass = _passes.DecomposeBinaryAlpha
        tensor_inputs = (torch.randn(3, 4), torch.randn(3, 4))
        scalar_inputs = (torch.randn(3, 4),)
        _ = compile_spec

        # Tensor input2: mul.Scalar inserted, alpha kwarg removed
        with subtests.test(msg="add_tensor"):
            gm = DecomposeBinaryAlpha._get_gm(
                DecomposeBinaryAlpha._TensorAdd(),
                tensor_inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                quantizer,
            )
            assertions.assert_target_count(gm, torch.ops.aten.mul.Scalar, 1)
            for node in gm.graph.nodes:
                if node.op == "call_function" and node.target in {
                    torch.ops.aten.add.Tensor,
                    exir_ops.edge.aten.add.Tensor,
                }:
                    assert "alpha" not in node.kwargs
                    # args[1] must now be the mul node (not raw input2)
                    mul_node = node.args[1]
                    assert mul_node.target == torch.ops.aten.mul.Scalar
                    assert mul_node.args[1] == 2  # alpha value

        with subtests.test(msg="sub_tensor"):
            gm = DecomposeBinaryAlpha._get_gm(
                DecomposeBinaryAlpha._TensorSub(),
                tensor_inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                quantizer,
            )
            assertions.assert_target_count(gm, torch.ops.aten.mul.Scalar, 1)
            for node in gm.graph.nodes:
                if node.op == "call_function" and node.target in {
                    torch.ops.aten.sub.Tensor,
                    exir_ops.edge.aten.sub.Tensor,
                }:
                    assert "alpha" not in node.kwargs
                    mul_node = node.args[1]
                    assert mul_node.target == torch.ops.aten.mul.Scalar
                    assert mul_node.args[1] == 2  # alpha value

        # Constant input2: alpha folded into the constant in-place, no mul inserted
        with subtests.test(msg="add_constant"):
            gm = DecomposeBinaryAlpha._get_gm(
                DecomposeBinaryAlpha._ConstantAdd(),
                scalar_inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                quantizer,
            )
            assertions.assert_no_target(gm, torch.ops.aten.mul.Scalar)
            for node in gm.graph.nodes:
                if node.op == "call_function" and node.target in {
                    torch.ops.aten.add.Tensor,
                    exir_ops.edge.aten.add.Tensor,
                }:
                    assert "alpha" not in node.kwargs
                    assert node.args[1] == 6.0  # 3.0 * 2

        with subtests.test(msg="sub_constant"):
            gm = DecomposeBinaryAlpha._get_gm(
                DecomposeBinaryAlpha._ConstantSub(),
                scalar_inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                quantizer,
            )
            assertions.assert_no_target(gm, torch.ops.aten.mul.Scalar)
            for node in gm.graph.nodes:
                if node.op == "call_function" and node.target in {
                    torch.ops.aten.sub.Tensor,
                    exir_ops.edge.aten.sub.Tensor,
                }:
                    assert "alpha" not in node.kwargs
                    assert node.args[1] == 6.0  # 3.0 * 2


class DecomposeCDist:
    class _P2(torch.nn.Module):
        def forward(self, x, y):
            return torch.cdist(x, y)  # default p=2

    class _P1(torch.nn.Module):
        def forward(self, x, y):
            return torch.cdist(x, y, p=1)  # unsupported p-norm

    @staticmethod
    def _get_gm(
        module,
        inputs,
        target_pass,
        pass_pipeline,
        backend_type,
        quantizer,
    ):
        match backend_type:
            case QnnExecuTorchBackendType.kGpuBackend:
                return pass_pipeline.lower_export_gm(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    target_pass=target_pass,
                )
            case QnnExecuTorchBackendType.kHtpBackend:
                if quantizer:
                    return pass_pipeline.lower_annotation_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                    )
                else:
                    return pass_pipeline.lower_export_gm(
                        module=module,
                        sample_input=inputs,
                        backend_type=backend_type,
                        target_pass=target_pass,
                    )
            case QnnExecuTorchBackendType.kLpaiBackend:
                return pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
            case _:
                raise AssertionError(f"unhandled backend_type: {backend_type}")

    @staticmethod
    @unpack_pass_fixtures
    def test(
        subtests,
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        inputs = (torch.randn(4, 8), torch.randn(6, 8))
        target_pass = _passes.DecomposeCDist
        _ = compile_spec

        # p=2: decomposed into unsqueeze×2, sub, pow/mul, sum, sqrt
        with subtests.test(msg="p2"):
            gm = DecomposeCDist._get_gm(
                DecomposeCDist._P2(),
                inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                quantizer,
            )
            assertions.assert_no_target(
                gm,
                {torch.ops.aten.cdist.default, torch.ops.aten._cdist_forward.default},
            )
            assertions.assert_target_count(
                gm, {torch.ops.aten.sub.Tensor, exir_ops.edge.aten.sub.Tensor}, 1
            )
            assertions.assert_target_count(
                gm, {torch.ops.aten.sqrt.default, exir_ops.edge.aten.sqrt.default}, 1
            )
            assertions.assert_target_count(
                gm,
                {torch.ops.aten.sum.dim_IntList, exir_ops.edge.aten.sum.dim_IntList},
                1,
            )

        # p!=2: pass asserts p==2, wrapped by ExportPass into a generic Exception
        with subtests.test(msg="p1_unsupported"):
            with pytest.raises(  # noqa: B017
                Exception, check=check_exception(EXCEPTION_FROM_PASSES)
            ):
                DecomposeCDist._get_gm(
                    DecomposeCDist._P1(),
                    inputs,
                    target_pass,
                    pass_pipeline,
                    backend_type,
                    quantizer,
                )


class DecomposeColIm:
    class _Im2Col(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.unfold(x, kernel_size=2, stride=2)

    class _Col2Im(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.fold(
                x, output_size=(4, 4), kernel_size=2, stride=2
            )

    # im2col support models: stride == kernel_size goes straight to
    # space_to_depth; stride != kernel_size first gathers each spatial dim
    # with index_select so the result tiles the way space_to_depth expects.
    class _Im2ColOverlappingWindows(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.unfold(x, kernel_size=2, stride=1)

    class _Im2ColNonSquareKernel(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.unfold(x, kernel_size=(2, 3), stride=(2, 3))

    class _Im2ColNonSquareStrideMismatch(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.unfold(x, kernel_size=(4, 2), stride=(2, 2))

    # im2col violation models — each breaks exactly one remaining assertion
    # in _decompose_im2col
    class _Im2ColDilation(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.unfold(x, kernel_size=2, stride=2, dilation=2)

    # im2col with nonzero padding: constant_pad_nd zero-pads the input on
    # both sides of each spatial dim before the existing gather/space_to_depth
    # decomposition runs.
    class _Im2ColPadding(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.unfold(x, kernel_size=2, stride=2, padding=1)

    # im2col config whose stride is far smaller than its kernel: the gather
    # expansion factor (ceil(kernel/stride) per dim) exceeds
    # DecomposeColIm._MAX_GATHER_EXPANSION_FACTOR, so decomposition is
    # skipped instead of building an unbounded index_select gather.
    class _Im2ColExpansionFactorTooLarge(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.unfold(x, kernel_size=9, stride=2)

    # col2im violation models — each breaks exactly one assertion in _decompose_col2im
    class _Col2ImStrideMismatch(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.fold(
                x, output_size=(4, 4), kernel_size=2, stride=1
            )

    class _Col2ImNonSquareKernel(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.fold(
                x, output_size=(4, 6), kernel_size=(2, 3), stride=(2, 3)
            )

    class _Col2ImDilation(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.fold(
                x, output_size=(6, 6), kernel_size=2, stride=2, dilation=2
            )

    class _Col2ImPadding(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.fold(
                x, output_size=(4, 4), kernel_size=2, stride=2, padding=1
            )

    @staticmethod
    @unpack_pass_fixtures
    def test(
        subtests,
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        # DecomposeColIm now runs in the to_edge pipeline (see
        # QnnPassManager.get_default_pass_activations), so node targets are
        # exir_ops.edge.*, not plain torch.ops.aten.*.
        target_pass = _passes.DecomposeColIm
        im2col_op = exir_ops.edge.aten.im2col.default
        col2im_op = exir_ops.edge.aten.col2im.default
        space_to_depth_op = exir_ops.edge.qnn_custom.space_to_depth.default
        index_select_op = exir_ops.edge.aten.index_select.default
        pad_op = exir_ops.edge.aten.constant_pad_nd.default
        view_copy_op = exir_ops.edge.aten.view_copy.default
        pixel_shuffle_op = exir_ops.edge.aten.pixel_shuffle.default

        # im2col (unfold), stride == kernel_size: space_to_depth + view_copy
        with subtests.test(msg="im2col"):
            gm = pass_pipeline.lower_edge_ep(
                module=DecomposeColIm._Im2Col(),
                sample_input=(torch.randn(1, 4, 4, 4),),
                backend_type=backend_type,
                compile_spec=compile_spec,
                target_pass=target_pass,
                quantizer=quantizer,
            ).graph_module
            assertions.assert_no_target(gm, im2col_op)
            assertions.assert_no_target(gm, index_select_op)
            assertions.assert_target_count(gm, space_to_depth_op, 1)
            assertions.assert_target_count(gm, view_copy_op, 1)

        # im2col, stride != kernel_size: index_select gather (h, w) + space_to_depth + view_copy
        with subtests.test(msg="im2col_overlapping_windows"):
            gm = pass_pipeline.lower_edge_ep(
                module=DecomposeColIm._Im2ColOverlappingWindows(),
                sample_input=(torch.randn(1, 4, 4, 4),),
                backend_type=backend_type,
                compile_spec=compile_spec,
                target_pass=target_pass,
                quantizer=quantizer,
            ).graph_module
            assertions.assert_no_target(gm, im2col_op)
            assertions.assert_target_count(gm, index_select_op, 2)
            assertions.assert_target_count(gm, space_to_depth_op, 1)
            assertions.assert_target_count(gm, view_copy_op, 1)

        # im2col, non-square kernel, stride == kernel_size
        with subtests.test(msg="im2col_non_square_kernel"):
            gm = pass_pipeline.lower_edge_ep(
                module=DecomposeColIm._Im2ColNonSquareKernel(),
                sample_input=(torch.randn(1, 4, 4, 6),),
                backend_type=backend_type,
                compile_spec=compile_spec,
                target_pass=target_pass,
                quantizer=quantizer,
            ).graph_module
            assertions.assert_no_target(gm, im2col_op)
            assertions.assert_no_target(gm, index_select_op)
            assertions.assert_target_count(gm, space_to_depth_op, 1)
            assertions.assert_target_count(gm, view_copy_op, 1)

        # im2col, non-square kernel AND stride != kernel_size combined
        with subtests.test(msg="im2col_non_square_stride_mismatch"):
            gm = pass_pipeline.lower_edge_ep(
                module=DecomposeColIm._Im2ColNonSquareStrideMismatch(),
                sample_input=(torch.randn(1, 4, 8, 6),),
                backend_type=backend_type,
                compile_spec=compile_spec,
                target_pass=target_pass,
                quantizer=quantizer,
            ).graph_module
            assertions.assert_no_target(gm, im2col_op)
            assertions.assert_target_count(gm, index_select_op, 1)
            assertions.assert_target_count(gm, space_to_depth_op, 1)
            assertions.assert_target_count(gm, view_copy_op, 1)

        # im2col with nonzero padding: constant_pad_nd + space_to_depth + view_copy
        with subtests.test(msg="im2col_padding"):
            gm = pass_pipeline.lower_edge_ep(
                module=DecomposeColIm._Im2ColPadding(),
                sample_input=(torch.randn(1, 4, 4, 4),),
                backend_type=backend_type,
                compile_spec=compile_spec,
                target_pass=target_pass,
                quantizer=quantizer,
            ).graph_module
            assertions.assert_no_target(gm, im2col_op)
            assertions.assert_no_target(gm, index_select_op)
            assertions.assert_target_count(gm, pad_op, 1)
            assertions.assert_target_count(gm, space_to_depth_op, 1)
            assertions.assert_target_count(gm, view_copy_op, 1)

        # col2im (fold): view_copy + pixel_shuffle
        with subtests.test(msg="col2im"):
            x = torch.nn.functional.unfold(
                torch.randn(1, 4, 4, 4), kernel_size=2, stride=2
            )
            gm = pass_pipeline.lower_edge_ep(
                module=DecomposeColIm._Col2Im(),
                sample_input=(x,),
                backend_type=backend_type,
                compile_spec=compile_spec,
                target_pass=target_pass,
                quantizer=quantizer,
            ).graph_module
            assertions.assert_no_target(gm, col2im_op)
            assertions.assert_target_count(gm, pixel_shuffle_op, 1)
            assertions.assert_target_count(gm, view_copy_op, 1)

        # im2col configs the decomposition doesn't handle: each hits exactly
        # one skip condition in _decompose_im2col, so the node is left
        # undecomposed instead of being replaced.
        im2col_skip_cases = [
            (
                "im2col_dilation_not_one",
                DecomposeColIm._Im2ColDilation(),
                (torch.randn(1, 4, 8, 8),),
            ),
            (
                "im2col_expansion_factor_too_large",
                DecomposeColIm._Im2ColExpansionFactorTooLarge(),
                (torch.randn(1, 4, 20, 20),),
            ),
        ]
        for label, module, inputs in im2col_skip_cases:
            with subtests.test(msg=label):
                gm = pass_pipeline.lower_edge_ep(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    compile_spec=compile_spec,
                    target_pass=target_pass,
                    quantizer=quantizer,
                ).graph_module
                assertions.assert_target_count(gm, im2col_op, 1)
                assertions.assert_no_target(gm, space_to_depth_op)
                assertions.assert_no_target(gm, index_select_op)

        # col2im configs the decomposition doesn't handle: each hits exactly
        # one skip condition in _decompose_col2im, so the node is left
        # undecomposed instead of being replaced.
        col2im_skip_cases = [
            (
                "col2im_stride_mismatch",
                DecomposeColIm._Col2ImStrideMismatch(),
                (
                    torch.nn.functional.unfold(
                        torch.randn(1, 4, 4, 4), kernel_size=2, stride=1
                    ),
                ),
            ),
            (
                "col2im_non_square_kernel",
                DecomposeColIm._Col2ImNonSquareKernel(),
                (
                    torch.nn.functional.unfold(
                        torch.randn(1, 4, 4, 6), kernel_size=(2, 3), stride=(2, 3)
                    ),
                ),
            ),
            (
                "col2im_dilation_not_one",
                DecomposeColIm._Col2ImDilation(),
                (
                    torch.nn.functional.unfold(
                        torch.randn(1, 4, 6, 6), kernel_size=2, stride=2, dilation=2
                    ),
                ),
            ),
            (
                "col2im_nonzero_padding",
                DecomposeColIm._Col2ImPadding(),
                (
                    torch.nn.functional.unfold(
                        torch.randn(1, 4, 4, 4), kernel_size=2, stride=2, padding=1
                    ),
                ),
            ),
        ]
        for label, module, inputs in col2im_skip_cases:
            with subtests.test(msg=label):
                gm = pass_pipeline.lower_edge_ep(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    compile_spec=compile_spec,
                    target_pass=target_pass,
                    quantizer=quantizer,
                ).graph_module
                assertions.assert_target_count(gm, col2im_op, 1)
                assertions.assert_no_target(gm, pixel_shuffle_op)


class DecomposeDiagonal:
    class _Basic(torch.nn.Module):
        def forward(self, x):
            return torch.diagonal(x, offset=0, dim1=0, dim2=1)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = DecomposeDiagonal._Basic()
        inputs = (torch.randn(4, 4),)
        target_pass = _passes.DecomposeDiagonal

        if quantizer is None:
            gm = pass_pipeline.lower_edge_ep(
                module=module,
                sample_input=inputs,
                backend_type=backend_type,
                compile_spec=compile_spec,
                target_pass=target_pass,
                quantizer=quantizer,
            ).graph_module
        else:
            gm = pass_pipeline.lower_annotation_gm(
                module=module,
                sample_input=inputs,
                target_pass=target_pass,
                backend_type=backend_type,
            )
        # diagonal -> view + arange + index_select (dim1/dim2 already last two
        # dims, so no permute is inserted).
        assertions.assert_no_target(
            gm,
            {
                torch.ops.aten.diagonal.default,
                exir_ops.edge.aten.diagonal_copy.default,
            },
        )
        assertions.assert_target_count(
            gm,
            {
                torch.ops.aten.index_select.default,
                exir_ops.edge.aten.index_select.default,
            },
            1,
        )
        assertions.assert_target_count(
            gm,
            {torch.ops.aten.arange.start_step, exir_ops.edge.aten.arange.start_step},
            1,
        )
        assertions.assert_target_count(
            gm,
            {torch.ops.aten.view.default, exir_ops.edge.aten.view_copy.default},
            1,
        )


class DecomposeDivMode:
    class _DivMode(torch.nn.Module):
        def __init__(self, rounding_mode):
            super().__init__()
            self.rounding_mode = rounding_mode

        def forward(self, x, y):
            return torch.div(x, y, rounding_mode=self.rounding_mode)

    @staticmethod
    def _get_gm(
        module,
        inputs,
        target_pass,
        pass_pipeline,
        backend_type,
        compile_spec,
        quantizer,
    ):
        match backend_type:
            case QnnExecuTorchBackendType.kGpuBackend:
                return pass_pipeline.lower_edge_ep(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    compile_spec=compile_spec,
                    target_pass=target_pass,
                ).graph_module
            case QnnExecuTorchBackendType.kHtpBackend:
                if quantizer:
                    return pass_pipeline.lower_annotation_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                    )
                else:
                    return pass_pipeline.lower_edge_ep(
                        module=module,
                        sample_input=inputs,
                        backend_type=backend_type,
                        compile_spec=compile_spec,
                        target_pass=target_pass,
                    ).graph_module
            case QnnExecuTorchBackendType.kLpaiBackend:
                return pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
            case _:
                raise AssertionError(f"unhandled backend_type: {backend_type}")

    @staticmethod
    @unpack_pass_fixtures
    def test(
        subtests,
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        inputs = (torch.randn(3, 4), torch.randn(3, 4).abs() + 0.1)
        target_pass = _passes.DecomposeDivMode

        # rounding_mode=None: div.Tensor only, no rounding op
        with subtests.test(msg="none"):
            gm = DecomposeDivMode._get_gm(
                DecomposeDivMode._DivMode(rounding_mode=None),
                inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                compile_spec,
                quantizer,
            )
            assertions.assert_no_target(
                gm, {torch.ops.aten.div.Tensor_mode, exir_ops.edge.aten.div.Tensor_mode}
            )
            assertions.assert_target_count(
                gm, {torch.ops.aten.div.Tensor, exir_ops.edge.aten.div.Tensor}, 1
            )
            assertions.assert_no_target(
                gm, {torch.ops.aten.trunc.default, exir_ops.edge.aten.trunc.default}
            )
            assertions.assert_no_target(
                gm, {torch.ops.aten.floor.default, exir_ops.edge.aten.floor.default}
            )

        # rounding_mode="trunc": div.Tensor + trunc
        with subtests.test(msg="trunc"):
            gm = DecomposeDivMode._get_gm(
                DecomposeDivMode._DivMode(rounding_mode="trunc"),
                inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                compile_spec,
                quantizer,
            )
            assertions.assert_no_target(
                gm, {torch.ops.aten.div.Tensor_mode, exir_ops.edge.aten.div.Tensor_mode}
            )
            assertions.assert_target_count(
                gm, {torch.ops.aten.div.Tensor, exir_ops.edge.aten.div.Tensor}, 1
            )
            assertions.assert_target_count(
                gm, {torch.ops.aten.trunc.default, exir_ops.edge.aten.trunc.default}, 1
            )
            assertions.assert_no_target(
                gm, {torch.ops.aten.floor.default, exir_ops.edge.aten.floor.default}
            )

        # rounding_mode="floor": div.Tensor + floor
        with subtests.test(msg="floor"):
            gm = DecomposeDivMode._get_gm(
                DecomposeDivMode._DivMode(rounding_mode="floor"),
                inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                compile_spec,
                quantizer,
            )
            assertions.assert_no_target(
                gm, {torch.ops.aten.div.Tensor_mode, exir_ops.edge.aten.div.Tensor_mode}
            )
            assertions.assert_target_count(
                gm, {torch.ops.aten.div.Tensor, exir_ops.edge.aten.div.Tensor}, 1
            )
            assertions.assert_no_target(
                gm, {torch.ops.aten.trunc.default, exir_ops.edge.aten.trunc.default}
            )
            assertions.assert_target_count(
                gm, {torch.ops.aten.floor.default, exir_ops.edge.aten.floor.default}, 1
            )


# since it's hard to detect the exact operators given different equations
# prefer to keep it simple here
class DecomposeEinsum:
    class _OuterProduct(torch.nn.Module):
        def forward(self, x, y):
            return torch.einsum("i,j->ij", x, y)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = DecomposeEinsum._OuterProduct()
        inputs = (torch.randn(4), torch.randn(5))
        target_pass = _passes.DecomposeEinsum

        match backend_type:
            case QnnExecuTorchBackendType.kGpuBackend:
                gm = pass_pipeline.lower_edge_ep(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    compile_spec=compile_spec,
                ).graph_module
            case QnnExecuTorchBackendType.kHtpBackend:
                if quantizer:
                    gm = pass_pipeline.lower_annotation_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                    )
                else:
                    gm = pass_pipeline.lower_edge_ep(
                        module=module,
                        sample_input=inputs,
                        backend_type=backend_type,
                        compile_spec=compile_spec,
                    ).graph_module
            case QnnExecuTorchBackendType.kLpaiBackend:
                gm = pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
            case _:
                raise AssertionError(f"unhandled backend_type: {backend_type}")
        assertions.assert_no_target(gm, torch.ops.aten.einsum.default)


class DecomposeExpM1:
    class _Basic(torch.nn.Module):
        def forward(self, x):
            return torch.expm1(x)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = DecomposeExpM1._Basic()
        inputs = (torch.randn(3, 4),)
        target_pass = _passes.DecomposeExpM1
        _ = compile_spec

        match backend_type:
            case QnnExecuTorchBackendType.kGpuBackend:
                gm = pass_pipeline.lower_export_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
            case QnnExecuTorchBackendType.kHtpBackend:
                if quantizer:
                    gm = pass_pipeline.lower_annotation_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                    )
                else:
                    gm = pass_pipeline.lower_export_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                    )
            case QnnExecuTorchBackendType.kLpaiBackend:
                gm = pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
            case _:
                raise AssertionError(f"unhandled backend_type: {backend_type}")
        assertions.assert_no_target(gm, torch.ops.aten.special_expm1.default)
        assertions.assert_target_count(
            gm, {torch.ops.aten.exp.default, exir_ops.edge.aten.exp.default}, 1
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.sub.Tensor, exir_ops.edge.aten.sub.Tensor}, 1
        )


class DecomposeFill:
    class _Basic(torch.nn.Module):
        def forward(self, x):
            return torch.fill(x, 3.14)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = DecomposeFill._Basic()
        inputs = (torch.randn(3, 4),)
        target_pass = _passes.DecomposeFill

        match backend_type:
            case QnnExecuTorchBackendType.kGpuBackend:
                gm = pass_pipeline.lower_edge_ep(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    compile_spec=compile_spec,
                ).graph_module
            case QnnExecuTorchBackendType.kHtpBackend:
                if quantizer:
                    gm = pass_pipeline.lower_annotation_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                    )
                else:
                    gm = pass_pipeline.lower_edge_ep(
                        module=module,
                        sample_input=inputs,
                        backend_type=backend_type,
                        compile_spec=compile_spec,
                    ).graph_module
            case QnnExecuTorchBackendType.kLpaiBackend:
                gm = pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
            case _:
                raise AssertionError(f"unhandled backend_type: {backend_type}")
        assertions.assert_no_target(
            gm,
            {
                torch.ops.aten.fill.Scalar,
                torch.ops.aten.fill_.Scalar,
                exir_ops.edge.aten.fill.Scalar,
                exir_ops.edge.aten.fill_.Scalar,
            },
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.full.default, exir_ops.edge.aten.full.default}, 1
        )


class DecomposeGlu:
    class _Basic(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.glu(x, dim=-1)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = DecomposeGlu._Basic()
        inputs = (torch.randn(3, 8),)
        target_pass = _passes.DecomposeGlu

        match backend_type:
            case QnnExecuTorchBackendType.kGpuBackend:
                gm = pass_pipeline.lower_edge_ep(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    compile_spec=compile_spec,
                ).graph_module
            case QnnExecuTorchBackendType.kHtpBackend:
                if quantizer:
                    gm = pass_pipeline.lower_annotation_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                    )
                else:
                    gm = pass_pipeline.lower_edge_ep(
                        module=module,
                        sample_input=inputs,
                        backend_type=backend_type,
                        compile_spec=compile_spec,
                    ).graph_module
            case QnnExecuTorchBackendType.kLpaiBackend:
                gm = pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
            case _:
                raise AssertionError(f"unhandled backend_type: {backend_type}")
        assertions.assert_no_target(gm, torch.ops.aten.glu.default)


class DecomposeHardsigmoid:
    class _Basic(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.hardsigmoid(x)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = DecomposeHardsigmoid._Basic()
        inputs = (torch.randn(3, 4),)
        target_pass = _passes.DecomposeHardsigmoid
        gm = pass_pipeline.lower_annotation_gm(
            module=module,
            sample_input=inputs,
            target_pass=target_pass,
            backend_type=backend_type,
        )
        assertions.assert_no_target(gm, torch.ops.aten.hardsigmoid.default)


class DecomposeHyperbolicVariants:
    class _Basic(torch.nn.Module):
        def forward(self, x):
            return torch.sinh(x), torch.cosh(x), torch.asinh(x)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = DecomposeHyperbolicVariants._Basic()
        inputs = (torch.randn(3, 4).clamp(-0.9, 0.9),)
        target_pass = _passes.DecomposeHyperbolicVariants

        match backend_type:
            case QnnExecuTorchBackendType.kGpuBackend:
                gm = pass_pipeline.lower_edge_ep(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    compile_spec=compile_spec,
                    target_pass=target_pass,
                ).graph_module
            case QnnExecuTorchBackendType.kHtpBackend:
                if quantizer:
                    gm = pass_pipeline.lower_annotation_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                    )
                else:
                    gm = pass_pipeline.lower_edge_ep(
                        module=module,
                        sample_input=inputs,
                        backend_type=backend_type,
                        compile_spec=compile_spec,
                        target_pass=target_pass,
                    ).graph_module
            case QnnExecuTorchBackendType.kLpaiBackend:
                gm = pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
            case _:
                raise AssertionError(f"unhandled backend_type: {backend_type}")
        for op in (
            torch.ops.aten.sinh.default,
            torch.ops.aten.cosh.default,
            torch.ops.aten.asinh.default,
            exir_ops.edge.aten.sinh.default,
            exir_ops.edge.aten.cosh.default,
            exir_ops.edge.aten.asinh.default,
        ):
            assertions.assert_no_target(gm, op)
        # sinh: exp×2, neg×1, sub×1, mul×1
        # cosh: exp×2, neg×1, add×1, mul×1
        # asinh: mul×1(x²), add×1(x²+1), sqrt×1, add×1(x+sqrt), log×1
        assertions.assert_target_count(
            gm, {torch.ops.aten.exp.default, exir_ops.edge.aten.exp.default}, 4
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.neg.default, exir_ops.edge.aten.neg.default}, 2
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.sub.Tensor, exir_ops.edge.aten.sub.Tensor}, 1
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.add.Tensor, exir_ops.edge.aten.add.Tensor}, 3
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.mul.Tensor, exir_ops.edge.aten.mul.Tensor}, 3
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.sqrt.default, exir_ops.edge.aten.sqrt.default}, 1
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.log.default, exir_ops.edge.aten.log.default}, 1
        )


class DecomposeLinalgVectorNorm:
    class _Norm(torch.nn.Module):
        def __init__(self, ord, dim, keepdim=False):
            super().__init__()
            self.ord = ord
            self.dim = dim
            self.keepdim = keepdim

        def forward(self, x):
            return torch.linalg.vector_norm(
                x, ord=self.ord, dim=self.dim, keepdim=self.keepdim
            )

    @staticmethod
    def _get_gm(module, inputs, target_pass, pass_pipeline, backend_type, quantizer):
        match backend_type:
            case QnnExecuTorchBackendType.kGpuBackend:
                return pass_pipeline.lower_export_gm(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    target_pass=target_pass,
                )
            case QnnExecuTorchBackendType.kHtpBackend:
                if quantizer:
                    return pass_pipeline.lower_annotation_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                    )
                else:
                    return pass_pipeline.lower_export_gm(
                        module=module,
                        sample_input=inputs,
                        backend_type=backend_type,
                        target_pass=target_pass,
                    )
            case QnnExecuTorchBackendType.kLpaiBackend:
                return pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
            case _:
                raise AssertionError(f"unhandled backend_type: {backend_type}")

    @staticmethod
    @unpack_pass_fixtures
    def test(
        subtests,
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        inputs = (torch.randn(3, 4),)
        target_pass = _passes.DecomposeLinalgVectorNorm
        no_target = {
            torch.ops.aten.linalg_vector_norm.default,
            exir_ops.edge.aten.linalg_vector_norm.default,
        }
        _ = compile_spec

        # ord=2, dim given: abs + pow×2 + sum
        with subtests.test(msg="ord2_with_dim"):
            gm = DecomposeLinalgVectorNorm._get_gm(
                DecomposeLinalgVectorNorm._Norm(ord=2, dim=1),
                inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                quantizer,
            )
            assertions.assert_no_target(gm, no_target)
            assertions.assert_target_count(
                gm, {torch.ops.aten.abs.default, exir_ops.edge.aten.abs.default}, 1
            )
            assertions.assert_target_count(
                gm,
                {
                    torch.ops.aten.pow.Tensor_Scalar,
                    exir_ops.edge.aten.pow.Tensor_Scalar,
                },
                2,
            )
            assertions.assert_target_count(
                gm,
                {torch.ops.aten.sum.dim_IntList, exir_ops.edge.aten.sum.dim_IntList},
                1,
            )

        # ord=2, dim=None: flatten + abs + pow×2 + sum
        with subtests.test(msg="ord2_dim_none"):
            gm = DecomposeLinalgVectorNorm._get_gm(
                DecomposeLinalgVectorNorm._Norm(ord=2, dim=None),
                inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                quantizer,
            )
            assertions.assert_no_target(gm, no_target)
            assertions.assert_target_count(
                gm, {torch.ops.aten.abs.default, exir_ops.edge.aten.abs.default}, 1
            )
            assertions.assert_target_count(
                gm,
                {
                    torch.ops.aten.pow.Tensor_Scalar,
                    exir_ops.edge.aten.pow.Tensor_Scalar,
                },
                2,
            )
            assertions.assert_target_count(
                gm,
                {torch.ops.aten.sum.dim_IntList, exir_ops.edge.aten.sum.dim_IntList},
                1,
            )
            # flatten inserts a view_copy or reshape in the edge graph
            assertions.assert_target_count(
                gm,
                {
                    torch.ops.aten.flatten.using_ints,
                    exir_ops.edge.aten.view_copy.default,
                },
                1,
            )

        # ord=inf: abs + amax (no pow, no sum)
        with subtests.test(msg="ord_inf"):
            gm = DecomposeLinalgVectorNorm._get_gm(
                DecomposeLinalgVectorNorm._Norm(ord=float("inf"), dim=1),
                inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                quantizer,
            )
            assertions.assert_no_target(gm, no_target)
            assertions.assert_target_count(
                gm, {torch.ops.aten.abs.default, exir_ops.edge.aten.abs.default}, 1
            )
            assertions.assert_target_count(
                gm, {torch.ops.aten.amax.default, exir_ops.edge.aten.amax.default}, 1
            )
            assertions.assert_no_target(
                gm,
                {
                    torch.ops.aten.pow.Tensor_Scalar,
                    exir_ops.edge.aten.pow.Tensor_Scalar,
                },
            )
            assertions.assert_no_target(
                gm, {torch.ops.aten.sum.dim_IntList, exir_ops.edge.aten.sum.dim_IntList}
            )

        # ord=-inf: abs + amin (no pow, no sum)
        with subtests.test(msg="ord_neg_inf"):
            gm = DecomposeLinalgVectorNorm._get_gm(
                DecomposeLinalgVectorNorm._Norm(ord=float("-inf"), dim=1),
                inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                quantizer,
            )
            assertions.assert_no_target(gm, no_target)
            assertions.assert_target_count(
                gm, {torch.ops.aten.abs.default, exir_ops.edge.aten.abs.default}, 1
            )
            assertions.assert_target_count(
                gm, {torch.ops.aten.amin.default, exir_ops.edge.aten.amin.default}, 1
            )
            assertions.assert_no_target(
                gm,
                {
                    torch.ops.aten.pow.Tensor_Scalar,
                    exir_ops.edge.aten.pow.Tensor_Scalar,
                },
            )
            assertions.assert_no_target(
                gm, {torch.ops.aten.sum.dim_IntList, exir_ops.edge.aten.sum.dim_IntList}
            )


class DecomposeLogVariants:
    class _Log2(torch.nn.Module):
        def forward(self, x):
            return torch.log2(x)

    class _Log10(torch.nn.Module):
        def forward(self, x):
            return torch.log10(x)

    class _Log1p(torch.nn.Module):
        def forward(self, x):
            return torch.log1p(x)

    @staticmethod
    def _get_gm(
        module,
        inputs,
        target_pass,
        pass_pipeline,
        backend_type,
        compile_spec,
        quantizer,
    ):
        match backend_type:
            case QnnExecuTorchBackendType.kGpuBackend:
                return pass_pipeline.lower_edge_ep(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    compile_spec=compile_spec,
                    target_pass=target_pass,
                    quantizer=quantizer,
                ).graph_module
            case QnnExecuTorchBackendType.kHtpBackend:
                if quantizer:
                    return pass_pipeline.lower_annotation_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                    )
                else:
                    return pass_pipeline.lower_edge_ep(
                        module=module,
                        sample_input=inputs,
                        backend_type=backend_type,
                        compile_spec=compile_spec,
                        target_pass=target_pass,
                        quantizer=quantizer,
                    ).graph_module
            case QnnExecuTorchBackendType.kLpaiBackend:
                return pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
            case _:
                raise AssertionError(f"unhandled backend_type: {backend_type}")

    @staticmethod
    @unpack_pass_fixtures
    def test(
        subtests,
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        inputs = (torch.rand(3, 4) + 0.1,)
        target_pass = _passes.DecomposeLogVariants

        # log2(x) = log(x) / log(2) → log×1 + div×1
        with subtests.test(msg="log2"):
            gm = DecomposeLogVariants._get_gm(
                DecomposeLogVariants._Log2(),
                inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                compile_spec,
                quantizer,
            )
            assertions.assert_no_target(
                gm, {torch.ops.aten.log2.default, exir_ops.edge.aten.log2.default}
            )
            assertions.assert_target_count(
                gm, {torch.ops.aten.log.default, exir_ops.edge.aten.log.default}, 1
            )
            assertions.assert_target_count(
                gm, {torch.ops.aten.div.Tensor, exir_ops.edge.aten.div.Tensor}, 1
            )
            assertions.assert_no_target(
                gm, {torch.ops.aten.add.Tensor, exir_ops.edge.aten.add.Tensor}
            )

        # log10(x) = log(x) / log(10) → log×1 + div×1
        with subtests.test(msg="log10"):
            gm = DecomposeLogVariants._get_gm(
                DecomposeLogVariants._Log10(),
                inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                compile_spec,
                quantizer,
            )
            assertions.assert_no_target(
                gm, {torch.ops.aten.log10.default, exir_ops.edge.aten.log10.default}
            )
            assertions.assert_target_count(
                gm, {torch.ops.aten.log.default, exir_ops.edge.aten.log.default}, 1
            )
            assertions.assert_target_count(
                gm, {torch.ops.aten.div.Tensor, exir_ops.edge.aten.div.Tensor}, 1
            )
            assertions.assert_no_target(
                gm, {torch.ops.aten.add.Tensor, exir_ops.edge.aten.add.Tensor}
            )

        # log1p(x) = log(1 + x) → add×1 + log×1
        with subtests.test(msg="log1p"):
            gm = DecomposeLogVariants._get_gm(
                DecomposeLogVariants._Log1p(),
                inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                compile_spec,
                quantizer,
            )
            assertions.assert_no_target(
                gm, {torch.ops.aten.log1p.default, exir_ops.edge.aten.log1p.default}
            )
            assertions.assert_target_count(
                gm, {torch.ops.aten.log.default, exir_ops.edge.aten.log.default}, 1
            )
            assertions.assert_target_count(
                gm, {torch.ops.aten.add.Tensor, exir_ops.edge.aten.add.Tensor}, 1
            )
            assertions.assert_no_target(
                gm, {torch.ops.aten.div.Tensor, exir_ops.edge.aten.div.Tensor}
            )


class DecomposeMaxPool3d:
    class _WithoutIndices(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = torch.nn.MaxPool3d(kernel_size=2, stride=2)

        def forward(self, x):
            return self.pool(x)[0]

    class _WithIndices(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = torch.nn.MaxPool3d(kernel_size=2, stride=2, return_indices=True)

        def forward(self, x):
            return self.pool(x)

    @staticmethod
    def _get_gm(
        module,
        inputs,
        target_pass,
        pass_pipeline,
        backend_type,
        compile_spec,
        quantizer,
    ):
        match backend_type:
            case QnnExecuTorchBackendType.kGpuBackend:
                return pass_pipeline.lower_edge_ep(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    compile_spec=compile_spec,
                    target_pass=target_pass,
                ).graph_module
            case QnnExecuTorchBackendType.kHtpBackend:
                if quantizer:
                    return pass_pipeline.lower_annotation_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                    )
                else:
                    return pass_pipeline.lower_edge_ep(
                        module=module,
                        sample_input=inputs,
                        backend_type=backend_type,
                        compile_spec=compile_spec,
                        target_pass=target_pass,
                    ).graph_module
            case QnnExecuTorchBackendType.kLpaiBackend:
                return pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
            case _:
                raise AssertionError(f"unhandled backend_type: {backend_type}")

    @staticmethod
    @unpack_pass_fixtures
    def test(
        subtests,
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        inputs = (torch.randn(1, 4, 8, 8, 8),)
        target_pass = _passes.DecomposeMaxPool3d

        # return_indices=False: decomposed into permute×2, reshape×2, max_pool2d×2
        with subtests.test(msg="without_indices"):
            gm = DecomposeMaxPool3d._get_gm(
                DecomposeMaxPool3d._WithoutIndices(),
                inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                compile_spec,
                quantizer,
            )
            assertions.assert_no_target(
                gm,
                {
                    torch.ops.aten.max_pool3d.default,
                    torch.ops.aten.max_pool3d_with_indices.default,
                    exir_ops.edge.aten.max_pool3d.default,
                    exir_ops.edge.aten.max_pool3d_with_indices.default,
                },
            )
            assertions.assert_target_count(
                gm,
                {
                    torch.ops.aten.max_pool2d.default,
                    torch.ops.aten.max_pool2d_with_indices.default,
                    exir_ops.edge.aten.max_pool2d.default,
                    exir_ops.edge.aten.max_pool2d_with_indices.default,
                },
                2,
            )
            assertions.assert_target_count(
                gm,
                {
                    torch.ops.aten.permute.default,
                    exir_ops.edge.aten.permute_copy.default,
                },
                2,
            )
            assertions.assert_target_count(
                gm,
                {torch.ops.aten.reshape.default, exir_ops.edge.aten.view_copy.default},
                2,
            )

        # return_indices=True: pass returns early (unsupported), graph unchanged
        with subtests.test(msg="with_indices"):
            gm = DecomposeMaxPool3d._get_gm(
                DecomposeMaxPool3d._WithIndices(),
                inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                compile_spec,
                quantizer,
            )
            assertions.assert_target_count(
                gm,
                {
                    torch.ops.aten.max_pool3d_with_indices.default,
                    exir_ops.edge.aten.max_pool3d_with_indices.default,
                },
                1,
            )


class DecomposeMinMaxDim:
    class _Min(torch.nn.Module):
        def forward(self, x):
            val, idx = torch.min(x, dim=1)
            return val, idx

    class _Max(torch.nn.Module):
        def forward(self, x):
            val, idx = torch.max(x, dim=1)
            return val, idx

    class _MaxMethod(torch.nn.Module):
        # Tensor.max is not recorded as a torch.max call
        def forward(self, x):
            val, idx = x.max(dim=1)
            return val, idx

    @staticmethod
    @unpack_pass_fixtures
    def test(
        subtests,
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        inputs = (torch.randn(3, 4),)
        target_pass = _passes.DecomposeMinMaxDim

        # torch.min: min.dim×1 preserved (value), argmin×1 inserted (index)
        with subtests.test(msg="min"):
            gm = pass_pipeline.lower_edge_ep(
                module=DecomposeMinMaxDim._Min(),
                sample_input=inputs,
                backend_type=backend_type,
                compile_spec=compile_spec,
                target_pass=target_pass,
                quantizer=quantizer,
            ).graph_module
            assertions.assert_target_count(gm, exir_ops.edge.aten.min.dim, 1)
            assertions.assert_target_count(gm, exir_ops.edge.aten.argmin.default, 1)

        # torch.max: max.dim×1 preserved (value), argmax×1 inserted (index)
        with subtests.test(msg="max"):
            gm = pass_pipeline.lower_edge_ep(
                module=DecomposeMinMaxDim._Max(),
                sample_input=inputs,
                backend_type=backend_type,
                compile_spec=compile_spec,
                target_pass=target_pass,
                quantizer=quantizer,
            ).graph_module
            assertions.assert_target_count(gm, exir_ops.edge.aten.max.dim, 1)
            assertions.assert_target_count(gm, exir_ops.edge.aten.argmax.default, 1)

        # Tensor.max: same rewrite as torch.max
        with subtests.test(msg="max_method"):
            gm = pass_pipeline.lower_edge_ep(
                module=DecomposeMinMaxDim._MaxMethod(),
                sample_input=inputs,
                backend_type=backend_type,
                compile_spec=compile_spec,
                target_pass=target_pass,
                quantizer=quantizer,
            ).graph_module
            assertions.assert_target_count(gm, exir_ops.edge.aten.max.dim, 1)
            assertions.assert_target_count(gm, exir_ops.edge.aten.argmax.default, 1)


class DecomposePad:
    class _Reflect2d(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pad = torch.nn.ReflectionPad2d(1)

        def forward(self, x):
            return self.pad(x)

    @staticmethod
    def _get_gm(
        module,
        inputs,
        target_pass,
        pass_pipeline,
        backend_type,
        compile_spec,
        quantizer,
    ):
        match backend_type:
            case QnnExecuTorchBackendType.kGpuBackend:
                return pass_pipeline.lower_edge_ep(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    compile_spec=compile_spec,
                    target_pass=target_pass,
                    quantizer=quantizer,
                ).graph_module
            case QnnExecuTorchBackendType.kHtpBackend:
                if quantizer:
                    return pass_pipeline.lower_annotation_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                    )
                else:
                    return pass_pipeline.lower_edge_ep(
                        module=module,
                        sample_input=inputs,
                        backend_type=backend_type,
                        compile_spec=compile_spec,
                        target_pass=target_pass,
                        quantizer=quantizer,
                    ).graph_module
            case QnnExecuTorchBackendType.kLpaiBackend:
                return pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
            case _:
                raise AssertionError(f"unhandled backend_type: {backend_type}")

    @staticmethod
    @unpack_pass_fixtures
    def test(
        subtests,
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        target_pass = _passes.DecomposePad

        # reflect 2d (4 padding values): pad.default → reflection_pad2d
        with subtests.test(msg="reflect2d"):
            gm = DecomposePad._get_gm(
                DecomposePad._Reflect2d(),
                (torch.randn(1, 4, 8, 8),),
                target_pass,
                pass_pipeline,
                backend_type,
                compile_spec,
                quantizer,
            )
            assertions.assert_no_target(
                gm, {torch.ops.aten.pad.default, exir_ops.edge.aten.pad.default}
            )
            assertions.assert_target_count(
                gm,
                {
                    torch.ops.aten.reflection_pad2d.default,
                    exir_ops.edge.aten.reflection_pad2d.default,
                },
                1,
            )


class DecomposeReciprocal:
    class _Basic(torch.nn.Module):
        def forward(self, x):
            return torch.reciprocal(x)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = DecomposeReciprocal._Basic()
        inputs = (torch.rand(3, 4) + 0.1,)
        target_pass = _passes.DecomposeReciprocal
        _ = compile_spec

        match backend_type:
            case QnnExecuTorchBackendType.kGpuBackend:
                gm = pass_pipeline.lower_export_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                    quantizer=quantizer,
                )
            case QnnExecuTorchBackendType.kHtpBackend:
                if quantizer:
                    gm = pass_pipeline.lower_annotation_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                    )
                else:
                    gm = pass_pipeline.lower_export_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                        quantizer=quantizer,
                    )
            case QnnExecuTorchBackendType.kLpaiBackend:
                gm = pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
            case _:
                raise AssertionError(f"unhandled backend_type: {backend_type}")
        assertions.assert_no_target(gm, torch.ops.aten.reciprocal.default)
        assertions.assert_target_count(gm, torch.ops.aten.div.Tensor, 1)


class DecomposeRemainder:
    class _TensorDiv(torch.nn.Module):
        def forward(self, x, y):
            return torch.remainder(x, y)

    class _ScalarDiv(torch.nn.Module):
        def forward(self, x):
            return torch.remainder(x, 3.0)

    @staticmethod
    def _get_gm(
        module,
        inputs,
        target_pass,
        pass_pipeline,
        backend_type,
        compile_spec,
        quantizer,
    ):
        match backend_type:
            case QnnExecuTorchBackendType.kGpuBackend:
                return pass_pipeline.lower_edge_ep(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    compile_spec=compile_spec,
                    target_pass=target_pass,
                ).graph_module
            case QnnExecuTorchBackendType.kHtpBackend:
                if quantizer:
                    return pass_pipeline.lower_annotation_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                    )
                else:
                    return pass_pipeline.lower_edge_ep(
                        module=module,
                        sample_input=inputs,
                        backend_type=backend_type,
                        compile_spec=compile_spec,
                        target_pass=target_pass,
                    ).graph_module
            case QnnExecuTorchBackendType.kLpaiBackend:
                return pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
            case _:
                raise AssertionError(f"unhandled backend_type: {backend_type}")

    @staticmethod
    def _assert_decomposed(gm, assertions):
        no_target = {
            torch.ops.aten.remainder.Tensor,
            torch.ops.aten.remainder.Scalar,
            exir_ops.edge.aten.remainder.Tensor,
            exir_ops.edge.aten.remainder.Scalar,
        }
        assertions.assert_no_target(gm, no_target)
        # remainder(x, y) = x - floor(x / y) * y
        assertions.assert_target_count(
            gm, {torch.ops.aten.div.Tensor, exir_ops.edge.aten.div.Tensor}, 1
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.floor.default, exir_ops.edge.aten.floor.default}, 1
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.mul.Tensor, exir_ops.edge.aten.mul.Tensor}, 1
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.sub.Tensor, exir_ops.edge.aten.sub.Tensor}, 1
        )

    @staticmethod
    @unpack_pass_fixtures
    def test(
        subtests,
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        target_pass = _passes.DecomposeRemainder

        # Tensor divisor: y is a graph node — no get_attr inserted
        with subtests.test(msg="tensor_div"):
            gm = DecomposeRemainder._get_gm(
                DecomposeRemainder._TensorDiv(),
                (torch.randn(3, 4), torch.rand(3, 4) + 0.5),
                target_pass,
                pass_pipeline,
                backend_type,
                compile_spec,
                quantizer,
            )
            DecomposeRemainder._assert_decomposed(gm, assertions)
            const_attrs = [
                n
                for n in gm.graph.nodes
                if n.op == "get_attr" and "_remainder_const_" in n.target
            ]
            assert (
                len(const_attrs) == 0
            ), "tensor divisor should not produce get_attr const nodes"

        # Scalar divisor: y is a raw Python scalar — lifted to a get_attr const node in edge dialect
        with subtests.test(msg="scalar_div"):
            gm = DecomposeRemainder._get_gm(
                DecomposeRemainder._ScalarDiv(),
                (torch.randn(3, 4),),
                target_pass,
                pass_pipeline,
                backend_type,
                compile_spec,
                quantizer,
            )
            DecomposeRemainder._assert_decomposed(gm, assertions)
            const_attrs = [
                n
                for n in gm.graph.nodes
                if n.op == "get_attr" and "_remainder_const_" in n.target
            ]
            # getattr node only appears in cases using lower_edge_ep
            if len(const_attrs) > 0:
                assert (
                    len(const_attrs) == 1
                ), f"scalar divisor should produce exactly 1 get_attr const node, got {len(const_attrs)}"


class DecomposeRoll:
    class _WithDim(torch.nn.Module):
        def forward(self, x):
            return torch.roll(x, shifts=2, dims=1)

    class _WithoutDim(torch.nn.Module):
        def forward(self, x):
            # dims=None: flatten → cat two slices → view
            return torch.roll(x, shifts=2)

    class _MultiDim(torch.nn.Module):
        def forward(self, x):
            # two dims: each produces slice_copy×2 + cat×1
            return torch.roll(x, shifts=(2, 1), dims=(0, 1))

    @staticmethod
    def _get_gm(
        module,
        inputs,
        target_pass,
        pass_pipeline,
        backend_type,
        quantizer,
    ):
        match backend_type:
            case QnnExecuTorchBackendType.kGpuBackend:
                return pass_pipeline.lower_export_gm(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    target_pass=target_pass,
                )
            case QnnExecuTorchBackendType.kHtpBackend:
                if quantizer:
                    return pass_pipeline.lower_annotation_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                    )
                else:
                    return pass_pipeline.lower_export_gm(
                        module=module,
                        sample_input=inputs,
                        backend_type=backend_type,
                        target_pass=target_pass,
                    )
            case QnnExecuTorchBackendType.kLpaiBackend:
                return pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
            case _:
                raise AssertionError(f"unhandled backend_type: {backend_type}")

    @staticmethod
    @unpack_pass_fixtures
    def test(
        subtests,
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        inputs = (torch.randn(3, 8),)
        target_pass = _passes.DecomposeRoll
        no_roll = {torch.ops.aten.roll.default, exir_ops.edge.aten.roll.default}
        _ = compile_spec

        # single dim: slice_copy×2 + cat×1
        with subtests.test(msg="with_dim"):
            gm = DecomposeRoll._get_gm(
                DecomposeRoll._WithDim(),
                inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                quantizer,
            )
            assertions.assert_no_target(gm, no_roll)
            assertions.assert_target_count(
                gm, {torch.ops.aten.slice.Tensor, exir_ops.edge.aten.slice.Tensor}, 2
            )
            assertions.assert_target_count(
                gm, {torch.ops.aten.cat.default, exir_ops.edge.aten.cat.default}, 1
            )

        # no dim: flatten + slice_copy×2 + cat×1 + view/reshape
        with subtests.test(msg="without_dim"):
            gm = DecomposeRoll._get_gm(
                DecomposeRoll._WithoutDim(),
                inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                quantizer,
            )
            assertions.assert_no_target(gm, no_roll)
            assertions.assert_target_count(
                gm, {torch.ops.aten.slice.Tensor, exir_ops.edge.aten.slice.Tensor}, 2
            )
            assertions.assert_target_count(
                gm, {torch.ops.aten.cat.default, exir_ops.edge.aten.cat.default}, 1
            )
            # flatten inserts a view_copy/reshape before the slices
            assertions.assert_target_count(
                gm,
                {
                    torch.ops.aten.flatten.using_ints,
                    exir_ops.edge.aten.view_copy.default,
                },
                1,
            )

        # two dims: slice_copy×4 + cat×2
        with subtests.test(msg="multi_dim"):
            gm = DecomposeRoll._get_gm(
                DecomposeRoll._MultiDim(),
                inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                quantizer,
            )
            assertions.assert_no_target(gm, no_roll)
            assertions.assert_target_count(
                gm, {torch.ops.aten.slice.Tensor, exir_ops.edge.aten.slice.Tensor}, 4
            )
            assertions.assert_target_count(
                gm, {torch.ops.aten.cat.default, exir_ops.edge.aten.cat.default}, 2
            )


class DecomposeSelectScatter:
    class _Basic(torch.nn.Module):
        def forward(self, x, src):
            return x.select_scatter(src, dim=1, index=0)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = DecomposeSelectScatter._Basic()
        inputs = (torch.randn(3, 4, 5), torch.randn(3, 5))
        target_pass = _passes.DecomposeSelectScatter
        _ = compile_spec

        match backend_type:
            case QnnExecuTorchBackendType.kGpuBackend:
                gm = pass_pipeline.lower_export_gm(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    target_pass=target_pass,
                )
            case QnnExecuTorchBackendType.kHtpBackend:
                if quantizer:
                    gm = pass_pipeline.lower_annotation_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                    )
                else:
                    gm = pass_pipeline.lower_export_gm(
                        module=module,
                        sample_input=inputs,
                        backend_type=backend_type,
                        target_pass=target_pass,
                    )
            case QnnExecuTorchBackendType.kLpaiBackend:
                gm = pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
            case _:
                raise AssertionError(f"unhandled backend_type: {backend_type}")
        assertions.assert_no_target(
            gm,
            {
                torch.ops.aten.select_scatter.default,
                exir_ops.edge.aten.select_scatter.default,
            },
        )
        assertions.assert_target_count(
            gm,
            {
                torch.ops.aten.slice_scatter.default,
                exir_ops.edge.aten.slice_scatter.default,
            },
            1,
        )
        assertions.assert_target_count(
            gm,
            {
                torch.ops.aten.unsqueeze.default,
                exir_ops.edge.aten.unsqueeze_copy.default,
            },
            1,
        )


class DecomposeSilu:
    class _Basic(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.silu(x)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = DecomposeSilu._Basic()
        inputs = (torch.randn(3, 4),)
        target_pass = _passes.DecomposeSilu

        match backend_type:
            case QnnExecuTorchBackendType.kGpuBackend:
                gm = pass_pipeline.lower_edge_ep(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    compile_spec=compile_spec,
                    quantizer=quantizer,
                ).graph_module
            case QnnExecuTorchBackendType.kHtpBackend:
                if quantizer:
                    gm = pass_pipeline.lower_annotation_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                    )
                else:
                    gm = pass_pipeline.lower_edge_ep(
                        module=module,
                        sample_input=inputs,
                        backend_type=backend_type,
                        compile_spec=compile_spec,
                        quantizer=quantizer,
                    ).graph_module
            case QnnExecuTorchBackendType.kLpaiBackend:
                gm = pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
            case _:
                raise AssertionError(f"unhandled backend_type: {backend_type}")
        assertions.assert_no_target(
            gm, {torch.ops.aten.silu.default, torch.ops.aten.silu_.default}
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.sigmoid.default, exir_ops.edge.aten.sigmoid.default}, 1
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.mul.Tensor, exir_ops.edge.aten.mul.Tensor}, 1
        )


class DecomposeTan:
    class _Basic(torch.nn.Module):
        def forward(self, x):
            return torch.tan(x)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = DecomposeTan._Basic()
        inputs = (torch.rand(3, 4) * 2 - 1,)
        target_pass = _passes.DecomposeTan

        match backend_type:
            case QnnExecuTorchBackendType.kGpuBackend:
                gm = pass_pipeline.lower_edge_ep(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    compile_spec=compile_spec,
                    target_pass=target_pass,
                    quantizer=quantizer,
                ).graph_module
            case QnnExecuTorchBackendType.kHtpBackend:
                if quantizer:
                    gm = pass_pipeline.lower_annotation_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                    )
                else:
                    gm = pass_pipeline.lower_edge_ep(
                        module=module,
                        sample_input=inputs,
                        backend_type=backend_type,
                        compile_spec=compile_spec,
                        target_pass=target_pass,
                        quantizer=quantizer,
                    ).graph_module
            case QnnExecuTorchBackendType.kLpaiBackend:
                gm = pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
            case _:
                raise AssertionError(f"unhandled backend_type: {backend_type}")
        assertions.assert_no_target(
            gm, {torch.ops.aten.tan.default, exir_ops.edge.aten.tan.default}
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.sin.default, exir_ops.edge.aten.sin.default}, 1
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.cos.default, exir_ops.edge.aten.cos.default}, 1
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.div.Tensor, exir_ops.edge.aten.div.Tensor}, 1
        )


class DecomposeThreshold:
    class _Basic(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.threshold(x, threshold=0.5, value=0.0)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = DecomposeThreshold._Basic()
        inputs = (torch.randn(3, 4),)
        target_pass = _passes.DecomposeThreshold
        _ = compile_spec

        match backend_type:
            case QnnExecuTorchBackendType.kGpuBackend:
                gm = pass_pipeline.lower_export_gm(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    target_pass=target_pass,
                )
            case QnnExecuTorchBackendType.kHtpBackend:
                if quantizer:
                    gm = pass_pipeline.lower_annotation_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                    )
                else:
                    gm = pass_pipeline.lower_export_gm(
                        module=module,
                        sample_input=inputs,
                        backend_type=backend_type,
                        target_pass=target_pass,
                    )
            case QnnExecuTorchBackendType.kLpaiBackend:
                gm = pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
            case _:
                raise AssertionError(f"unhandled backend_type: {backend_type}")
        assertions.assert_no_target(
            gm, {torch.ops.aten.threshold.default, torch.ops.aten.threshold_.default}
        )


class DecomposeTriu:
    class _Basic(torch.nn.Module):
        def forward(self, x):
            return torch.triu(x)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = DecomposeTriu._Basic()
        inputs = (torch.randn(4, 4),)
        target_pass = _passes.DecomposeTriu
        _ = compile_spec

        match backend_type:
            case QnnExecuTorchBackendType.kGpuBackend:
                gm = pass_pipeline.lower_export_gm(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    target_pass=target_pass,
                )
            case QnnExecuTorchBackendType.kHtpBackend:
                if quantizer:
                    gm = pass_pipeline.lower_annotation_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                    )
                else:
                    gm = pass_pipeline.lower_export_gm(
                        module=module,
                        sample_input=inputs,
                        backend_type=backend_type,
                        target_pass=target_pass,
                    )
            case QnnExecuTorchBackendType.kLpaiBackend:
                gm = pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
            case _:
                raise AssertionError(f"unhandled backend_type: {backend_type}")
        assertions.assert_no_target(gm, torch.ops.aten.triu.default)


class DecomposeTrunc:
    class _Basic(torch.nn.Module):
        def forward(self, x):
            return torch.trunc(x)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = DecomposeTrunc._Basic()
        inputs = (torch.randn(3, 4),)
        target_pass = _passes.DecomposeTrunc

        match backend_type:
            case QnnExecuTorchBackendType.kGpuBackend:
                gm = pass_pipeline.lower_edge_ep(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    compile_spec=compile_spec,
                    target_pass=target_pass,
                ).graph_module
            case QnnExecuTorchBackendType.kHtpBackend:
                if quantizer:
                    gm = pass_pipeline.lower_annotation_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                    )
                else:
                    gm = pass_pipeline.lower_edge_ep(
                        module=module,
                        sample_input=inputs,
                        backend_type=backend_type,
                        compile_spec=compile_spec,
                        target_pass=target_pass,
                    ).graph_module
            case QnnExecuTorchBackendType.kLpaiBackend:
                gm = pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
            case _:
                raise AssertionError(f"unhandled backend_type: {backend_type}")
        assertions.assert_no_target(
            gm, {torch.ops.aten.trunc.default, exir_ops.edge.aten.trunc.default}
        )
        # trunc(x) = sign(x) * floor(abs(x))
        assertions.assert_target_count(
            gm, {torch.ops.aten.sign.default, exir_ops.edge.aten.sign.default}, 1
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.abs.default, exir_ops.edge.aten.abs.default}, 1
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.floor.default, exir_ops.edge.aten.floor.default}, 1
        )
        assertions.assert_target_count(
            gm, {torch.ops.aten.mul.Tensor, exir_ops.edge.aten.mul.Tensor}, 1
        )


class DecomposeVar:
    class _WithCorrection(torch.nn.Module):
        def forward(self, x):
            # correction=1 (Bessel's): scale = N/(N-1), adds mul by scalar
            return torch.var(x, dim=1, correction=1)

    class _NoCorrection(torch.nn.Module):
        def forward(self, x):
            # correction=0: biased variance, no scale step
            return torch.var(x, dim=1, correction=0)

    @staticmethod
    def _get_gm(module, inputs, target_pass, pass_pipeline, backend_type, quantizer):
        match backend_type:
            case QnnExecuTorchBackendType.kGpuBackend:
                return pass_pipeline.lower_export_gm(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    target_pass=target_pass,
                )
            case QnnExecuTorchBackendType.kHtpBackend:
                if quantizer:
                    return pass_pipeline.lower_annotation_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                    )
                else:
                    return pass_pipeline.lower_export_gm(
                        module=module,
                        sample_input=inputs,
                        backend_type=backend_type,
                        target_pass=target_pass,
                    )
            case QnnExecuTorchBackendType.kLpaiBackend:
                return pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
            case _:
                raise AssertionError(f"unhandled backend_type: {backend_type}")

    @staticmethod
    def _assert_common(gm, assertions):
        """Ops present in both correction and no-correction cases."""
        assertions.assert_no_target(
            gm,
            {
                torch.ops.aten.var.correction,
                torch.ops.aten.var.dim,
                exir_ops.edge.aten.var.correction,
                exir_ops.edge.aten.var.dim,
            },
        )
        # mean×2: mean_x (keepdim=True) + mean of squared diff
        assertions.assert_target_count(
            gm, {torch.ops.aten.mean.dim, exir_ops.edge.aten.mean.dim}, 2
        )
        # sub×1: x - mean_x
        assertions.assert_target_count(
            gm, {torch.ops.aten.sub.Tensor, exir_ops.edge.aten.sub.Tensor}, 1
        )

    @staticmethod
    @unpack_pass_fixtures
    def test(
        subtests,
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        inputs = (torch.randn(3, 4),)
        target_pass = _passes.DecomposeVar
        _ = compile_spec

        # correction=1: mean×2 + sub×1 + mul×2 (diff² + scale by scalar)
        with subtests.test(msg="with_correction"):
            gm = DecomposeVar._get_gm(
                DecomposeVar._WithCorrection(),
                inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                quantizer,
            )
            DecomposeVar._assert_common(gm, assertions)
            # mul×2: diff*diff + var_mean * scale
            assertions.assert_target_count(
                gm, {torch.ops.aten.mul.Tensor, exir_ops.edge.aten.mul.Tensor}, 2
            )

        # correction=0: mean×2 + sub×1 + mul×1 (diff² only), no scale step
        with subtests.test(msg="no_correction"):
            gm = DecomposeVar._get_gm(
                DecomposeVar._NoCorrection(),
                inputs,
                target_pass,
                pass_pipeline,
                backend_type,
                quantizer,
            )
            DecomposeVar._assert_common(gm, assertions)
            # mul×1: diff*diff only, no scale multiplication
            assertions.assert_target_count(
                gm, {torch.ops.aten.mul.Tensor, exir_ops.edge.aten.mul.Tensor}, 1
            )


class DecomposeWrapWithAutocast:
    class _WithAutocast(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.submodule = torch.nn.ReLU()

        @torch.amp.autocast("cpu")
        def forward(self, arg0_1):
            return self.submodule(arg0_1)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = DecomposeWrapWithAutocast._WithAutocast()
        inputs = (torch.randn(3, 4),)
        target_pass = _passes.DecomposeWrapWithAutocast
        _ = compile_spec

        match backend_type:
            case QnnExecuTorchBackendType.kGpuBackend:
                gm = pass_pipeline.lower_export_gm(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    target_pass=target_pass,
                )
            case QnnExecuTorchBackendType.kHtpBackend:
                if quantizer:
                    gm = pass_pipeline.lower_annotation_gm(
                        module=module,
                        sample_input=inputs,
                        target_pass=target_pass,
                        backend_type=backend_type,
                    )
                else:
                    gm = pass_pipeline.lower_export_gm(
                        module=module,
                        sample_input=inputs,
                        backend_type=backend_type,
                        target_pass=target_pass,
                    )
            case QnnExecuTorchBackendType.kLpaiBackend:
                gm = pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
            case _:
                raise AssertionError(f"unhandled backend_type: {backend_type}")
        for node in gm.graph.nodes:
            assert not isinstance(
                node.target, torch._higher_order_ops.wrap.WrapWithAutocast
            ), "WrapWithAutocast should be decomposed"
        assertions.assert_target_count(
            gm, {torch.ops.aten.relu.default, exir_ops.edge.aten.relu.default}, 1
        )


class ExpandBroadcastTensorShape:
    class _Add(torch.nn.Module):
        def forward(self, x, y):
            return x + y

    class _Expand(torch.nn.Module):
        def forward(self, y):
            return y.expand(3, 4)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
        subtests,
    ):
        target_pass = _passes.ExpandBroadcastTensorShape
        cases = [
            (
                "add",
                ExpandBroadcastTensorShape._Add(),
                (torch.randn(3, 4), torch.randn(4)),
                exir_ops.edge.aten.add.Tensor,
            ),
            (
                "expand",
                ExpandBroadcastTensorShape._Expand(),
                (torch.randn(4),),
                exir_ops.edge.aten.expand_copy.default,
            ),
        ]
        for name, module, inputs, broadcast_target in cases:
            with subtests.test(msg=name):
                gm = pass_pipeline.lower_edge_ep(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    compile_spec=compile_spec,
                    target_pass=target_pass,
                    quantizer=quantizer,
                ).graph_module
                assertions.assert_target_count(gm, broadcast_target, 1)
                # verify view_copy node exists as it does the broadcast.
                assertions.assert_target_count(
                    gm, exir_ops.edge.aten.view_copy.default, 1
                )


class FixedLinearKeepDim:
    class _Linear3D(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(8, 16)

        def forward(self, x):
            return self.linear(x)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        # Need an input tensor rank >= 3 to trigger the pass.
        module = FixedLinearKeepDim._Linear3D()
        inputs = (torch.randn(2, 4, 8),)
        target_pass = _passes.FixedLinearKeepDim
        gm = pass_pipeline.lower_edge_ep(
            module=module,
            sample_input=inputs,
            backend_type=backend_type,
            compile_spec=compile_spec,
            target_pass=target_pass,
            quantizer=quantizer,
        ).graph_module

        assertions.assert_target_count(gm, exir_ops.edge.aten.linear.default, 1)
        assertions.assert_target_count(gm, exir_ops.edge.aten.view_copy.default, 2)


class FoldParameterSplits:
    class _CrossAttention(torch.nn.Module):
        # With query != value, nn.MultiheadAttention chunks in_proj_weight at runtime.
        def __init__(self):
            super().__init__()
            self.attn = torch.nn.MultiheadAttention(16, 2, batch_first=True)

        def forward(self, x):
            q = x.sigmoid()
            return self.attn(q, q, x, need_weights=False)[0]

    class _SliceOfBuffer(torch.nn.Module):
        # The buffer is only sliced here and is updated outside the graph.
        def __init__(self):
            super().__init__()
            self.register_buffer("cache", torch.zeros(4, 8))

        def forward(self, x):
            return x + self.cache[0:2]

    class _TiedSplits(torch.nn.Module):
        # The parameter is read whole and through two overlapping slices.
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(8, 4))

        def forward(self, x):
            return x * self.weight + self.weight[0:6].sum() + self.weight[2:8].sum()

    class _SymbolicSplitSizes(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(8, 4))

        def forward(self, x):
            n = x.shape[0]
            a, b = torch.split(self.weight, [n, 8 - n])
            return x * a + b.sum()

    @staticmethod
    @unpack_pass_fixtures
    def test(
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
        subtests,
    ):
        from executorch.backends.qualcomm.export_utils import (
            make_quantizer,
            prepare_qat_pt2e,
        )

        target_pass = _passes.FoldParameterSplits
        inputs = (torch.randn(1, 5, 16),)

        with subtests.test(msg="cross_attention_per_channel_8a8w"):
            # A per-channel weight that is a split output has no scale in
            # AnnotateQuantAttrs (KeyError: 'scale').
            gm = pass_pipeline.lower_edge_ep(
                module=FoldParameterSplits._CrossAttention().eval(),
                sample_input=inputs,
                backend_type=backend_type,
                compile_spec=compile_spec,
                target_pass=_passes.AnnotateQuantAttrs,
                quantizer=make_quantizer(backend=backend_type, per_channel_linear=True),
            ).graph_module
            linears = [
                n
                for n in gm.graph.nodes
                if n.target == exir_ops.edge.aten.linear.default
            ]
            assert len(linears) == 4, f"expected q, k, v and out linears: {linears}"
            for linear in linears:
                weight = linear.args[1]
                assert weight.target in dq_ops, f"{linear} weight is {weight}"
                assert (
                    weight.args[0].op == "placeholder"
                ), f"{linear} weight is not a parameter"

        with subtests.test(msg="unused_source_removed"):
            module = FoldParameterSplits._CrossAttention().eval()
            gm = pass_pipeline.lower_annotation_gm(
                module, inputs, target_pass, backend_type=backend_type
            )
            names = dict(gm.named_parameters())
            assert "attn.in_proj_weight" not in names
            assert "attn.in_proj_bias" not in names
            assert torch.allclose(gm(*inputs), module(*inputs))

        with subtests.test(msg="qat_trains_folded_parameters"):
            module = FoldParameterSplits._CrossAttention().train()
            exported = torch.export.export(module, inputs, strict=True).module()
            prepared = prepare_qat_pt2e(
                exported,
                make_quantizer(
                    backend=backend_type, per_channel_linear=True, is_qat=True
                ),
            )
            names = dict(prepared.named_parameters())
            assert "attn.in_proj_weight" not in names
            folded = [p for n, p in names.items() if "in_proj" in n]
            assert folded, "expected folded in_proj parameters"
            prepared(*inputs).sum().backward()
            assert all(p.grad is not None for p in folded)

        with subtests.test(msg="slice_of_buffer"):
            module = FoldParameterSplits._SliceOfBuffer()
            x = torch.randn(2, 8)
            gm = torch.export.export(module, (x,), strict=True).module()
            assert not target_pass()(gm).modified
            gm.cache.fill_(1.0)
            assert torch.equal(gm(x), x + 1.0)

        with subtests.test(msg="tied_parameter_not_folded"):
            module = FoldParameterSplits._TiedSplits()
            x = torch.randn(8, 4)
            gm = torch.export.export(module, (x,), strict=True).module()
            assert not target_pass()(gm).modified
            assert "weight" in dict(gm.named_parameters())

        with subtests.test(msg="symbolic_split_sizes"):
            module = FoldParameterSplits._SymbolicSplitSizes()
            x = torch.randn(3, 4)
            gm = torch.export.export(
                module,
                (x,),
                dynamic_shapes={"x": {0: torch.export.Dim("n", min=2, max=6)}},
                strict=True,
            ).module()
            assert not target_pass()(gm).modified
            assertions.assert_target_count(
                gm, torch.ops.aten.split_with_sizes.default, 1
            )


class FoldQDQ:
    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
        subtests,
    ):
        module = SimpleModel()
        inputs = (torch.randn(1, 32, 8, 8), torch.randn(1, 32, 8, 8))
        target_pass = _passes.FoldQDQ
        q_targets = set(q_ops)
        dq_targets = set(dq_ops)

        # Stage 1: edge pipeline (force_fold=False).
        with subtests.test(msg="edge"):
            gm = pass_pipeline.lower_edge_ep(
                module=module,
                sample_input=inputs,
                backend_type=backend_type,
                compile_spec=compile_spec,
                target_pass=target_pass,
                quantizer=quantizer,
            ).graph_module
            # Q nodes are always folded; activation DQ too.
            assertions.assert_no_target(gm, q_targets)
            if quantizer:
                # DQ node after weights are preserved during stage 1.
                # 9 dq node = conv1 (weight+bias) + conv2 (weight+bias)
                #     + conv3 (weight-only) + conv4 (weight-only)
                #     + linear (weight+bias) + batch_norm (weight, shared)
                assertions.assert_target_count(gm, dq_targets, 9)
            else:
                assertions.assert_no_target(gm, dq_targets)

        # Stage 2: preprocess pipeline (force_fold=True).
        with subtests.test(msg="preprocess"):
            gm = pass_pipeline.lower_preprocess_gm(
                module=module,
                sample_input=inputs,
                backend_type=backend_type,
                compile_spec=compile_spec,
                target_pass=target_pass,
                quantizer=quantizer,
            )
            # Everything is force-folded after preprocess pass.
            assertions.assert_no_target(gm, q_targets)
            assertions.assert_no_target(gm, dq_targets)


class FuseBatchNormWithConv:
    """The shared backends/transforms fold, run from the QNN edge pipeline.

    Left in place, BatchNorm becomes a standalone QNN op whose per-channel
    scale multiplies the convolution's fp16 rounding error on HTP.
    """

    class _Conv1dBn(torch.nn.Module):
        def __init__(self, bias=True):
            super().__init__()
            self.conv = torch.nn.Conv1d(4, 8, kernel_size=3, bias=bias)
            self.bn = torch.nn.BatchNorm1d(8)
            self.eval()

        def forward(self, x):
            return self.bn(self.conv(x))

    class _DepthwiseConv2dBn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dw = torch.nn.Conv2d(8, 8, 3, groups=8, bias=False)
            self.bn1 = torch.nn.BatchNorm2d(8)
            self.pw = torch.nn.Conv2d(8, 4, 1)
            self.bn2 = torch.nn.BatchNorm2d(4)
            self.eval()

        def forward(self, x):
            x = torch.nn.functional.silu(self.bn1(self.dw(x)))
            return self.bn2(self.pw(x))

    class _ConvTranspose2dBn(torch.nn.Module):
        def __init__(self, cin=4, cout=8, groups=1, bias=True, dilation=1):
            super().__init__()
            self.conv = torch.nn.ConvTranspose2d(
                cin, cout, 3, groups=groups, bias=bias, dilation=dilation
            )
            self.bn = torch.nn.BatchNorm2d(cout)
            self.eval()

        def forward(self, x):
            return self.bn(self.conv(x))

    class _ConvTranspose1dBn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.ConvTranspose1d(4, 8, 3)
            self.bn = torch.nn.BatchNorm1d(8)
            self.eval()

        def forward(self, x):
            return self.bn(self.conv(x))

    class _ConvTranspose3dBn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.ConvTranspose3d(4, 8, 3)
            self.bn = torch.nn.BatchNorm3d(8)
            self.eval()

        def forward(self, x):
            return self.bn(self.conv(x))

    class _Conv3dBn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv3d(4, 8, kernel_size=3)
            self.bn = torch.nn.BatchNorm3d(8)
            self.eval()

        def forward(self, x):
            return self.bn(self.conv(x))

    # The pass matches both inference BatchNorm forms in the edge dialect.
    _BN_OPS = {
        exir_ops.edge.aten.native_batch_norm.default,
        exir_ops.edge.aten._native_batch_norm_legit_no_training.default,
    }

    @staticmethod
    def _seed_batch_norms(module: torch.nn.Module) -> torch.nn.Module:
        """Small running variances give the large BatchNorm scales that hurt
        HTP fp16; folding them away is the point of the pass."""
        with torch.no_grad():
            for m in module.modules():
                if not isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                    continue
                m.running_mean.uniform_(-2, 2)
                m.running_var.uniform_(1e-3, 1e-2)
                m.weight.uniform_(0.5, 2)
                m.bias.uniform_(-1, 1)
        return module

    @staticmethod
    @unpack_pass_fixtures
    def test(
        subtests,
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        target_pass = FuseBatchNormWithConvQnn
        conv = exir_ops.edge.aten.convolution.default

        cases = (
            ("conv1d_bn", FuseBatchNormWithConv._Conv1dBn(), (1, 4, 16), 1),
            (
                "conv1d_bn_no_bias",
                FuseBatchNormWithConv._Conv1dBn(bias=False),
                (1, 4, 16),
                1,
            ),
            (
                "depthwise_conv2d_bn",
                FuseBatchNormWithConv._DepthwiseConv2dBn(),
                (1, 8, 16, 16),
                2,
            ),
            ("conv3d_bn", FuseBatchNormWithConv._Conv3dBn(), (1, 4, 8, 8, 8), 1),
        )
        for msg, module, shape, conv_count in cases:
            with subtests.test(msg=msg):
                if (
                    backend_type == QnnExecuTorchBackendType.kLpaiBackend
                    and isinstance(module, FuseBatchNormWithConv._Conv3dBn)
                ):
                    pytest.skip("LPAI quantizer has no aten.conv3d.default annotation")
                gm = pass_pipeline.lower_edge_ep(
                    module=FuseBatchNormWithConv._seed_batch_norms(module),
                    sample_input=(torch.randn(*shape),),
                    target_pass=target_pass,
                    backend_type=backend_type,
                    compile_spec=compile_spec,
                    quantizer=quantizer,
                ).graph_module
                # The BatchNorm is gone and the convolutions it fed survive,
                # now carrying the folded weight and bias.
                assertions.assert_no_target(gm, FuseBatchNormWithConv._BN_OPS)
                assertions.assert_target_count(gm, conv, conv_count)

    @staticmethod
    @unpack_pass_fixtures
    def test_transposed(
        subtests,
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        torch.manual_seed(0)
        target_pass = FuseBatchNormWithConvQnn
        conv = exir_ops.edge.aten.convolution.default
        transpose_cases = (
            (
                "conv_transpose1d_bn",
                FuseBatchNormWithConv._ConvTranspose1dBn(),
                (1, 4, 8),
            ),
            (
                "conv_transpose2d_bn_unequal_channels",
                FuseBatchNormWithConv._ConvTranspose2dBn(cin=4, cout=8),
                (1, 4, 8, 8),
            ),
            (
                "conv_transpose2d_bn_equal_channels",
                FuseBatchNormWithConv._ConvTranspose2dBn(cin=8, cout=8),
                (1, 8, 8, 8),
            ),
            (
                "conv_transpose2d_bn_no_bias",
                FuseBatchNormWithConv._ConvTranspose2dBn(cin=8, cout=4, bias=False),
                (1, 8, 8, 8),
            ),
            (
                "grouped_conv_transpose2d_bn",
                FuseBatchNormWithConv._ConvTranspose2dBn(cin=8, cout=12, groups=2),
                (1, 8, 8, 8),
            ),
            (
                "depthwise_conv_transpose2d_bn",
                FuseBatchNormWithConv._ConvTranspose2dBn(cin=8, cout=8, groups=8),
                (1, 8, 8, 8),
            ),
            (
                "dilated_conv_transpose2d_bn",
                FuseBatchNormWithConv._ConvTranspose2dBn(dilation=2),
                (1, 4, 8, 8),
            ),
            (
                "conv_transpose3d_bn",
                FuseBatchNormWithConv._ConvTranspose3dBn(),
                (1, 4, 6, 6, 6),
            ),
        )
        for msg, module, shape in transpose_cases:
            with subtests.test(msg=msg):
                if (
                    backend_type == QnnExecuTorchBackendType.kLpaiBackend
                    and isinstance(module, FuseBatchNormWithConv._ConvTranspose3dBn)
                ):
                    pytest.skip(
                        "LPAI quantizer has no aten.conv_transpose3d.input annotation"
                    )
                if quantizer is not None and module.conv.groups > 1:
                    pytest.skip(
                        "torchao prepare_pt2e cannot fold grouped ConvTranspose "
                        "weights with BatchNorm's per-output-channel scale"
                    )
                sample_input = (torch.randn(*shape),)
                module = FuseBatchNormWithConv._seed_batch_norms(module)
                if quantizer is None:
                    expected = module(*sample_input)
                else:
                    with calibrate(module, [sample_input], quantizer) as quantized:
                        module = quantized
                    assertions.assert_target_count_at_least(
                        module,
                        torch.ops.quantized_decomposed.quantize_per_tensor.default,
                        1,
                    )
                    assertions.assert_target_count_at_least(
                        module,
                        torch.ops.quantized_decomposed.dequantize_per_tensor.default,
                        1,
                    )
                edge_ep = pass_pipeline.lower_edge_ep(
                    module=module,
                    sample_input=sample_input,
                    target_pass=target_pass,
                    backend_type=backend_type,
                    compile_spec=compile_spec,
                    quantizer=None,
                )
                gm = edge_ep.graph_module
                assertions.assert_no_target(gm, FuseBatchNormWithConv._BN_OPS)
                assertions.assert_target_count(gm, conv, 1)
                # FoldQDQ removes activation rounding before this pass, so PTQ
                # checks structure; only the FP pipeline has an eager oracle.
                if quantizer is None:
                    torch.testing.assert_close(
                        edge_ep.module()(*sample_input), expected
                    )


class FuseConsecutiveCast:
    class _ConsecutiveCast(torch.nn.Module):
        def forward(self, x):
            return x.to(torch.int32).to(torch.float) + 1.0

    # Both edge cast ops the pass recognises (op_map).
    _CAST_OPS = {
        exir_ops.edge.aten._to_copy.default,
        exir_ops.edge.dim_order_ops._to_dim_order_copy.default,
    }

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = FuseConsecutiveCast._ConsecutiveCast()
        inputs = (torch.randn(3, 4),)
        target_pass = _passes.FuseConsecutiveCast
        gm = pass_pipeline.lower_preprocess_gm(
            module=module,
            sample_input=inputs,
            backend_type=backend_type,
            compile_spec=compile_spec,
            target_pass=target_pass,
            quantizer=quantizer,
        )

        # Multiple casting nodes fused to a single cast node
        assertions.assert_no_consecutive(gm, FuseConsecutiveCast._CAST_OPS)
        assertions.assert_target_count_at_most(gm, FuseConsecutiveCast._CAST_OPS, 1)


class FuseConsecutiveReshape:
    class _ConsecutiveReshape(torch.nn.Module):
        def forward(self, x):
            a = torch.relu(x)
            b = a.view(2, 3, 4)
            c = b.view(6, 4)
            d = c.view(24)
            e = d.view(12, 2)
            return torch.relu(e)

    @staticmethod
    def _annotate_16a8w(wide_node_names):
        """This is to trigger requantize"""
        from executorch.backends.qualcomm.quantizer.qconfig import (
            get_16a8w_qnn_ptq_config,
        )
        from executorch.backends.qualcomm.quantizer.rules import Q_ANNOTATION_KEY
        from torchao.quantization.pt2e.quantizer import QuantizationAnnotation

        def annotate(gm: torch.fx.GraphModule):
            config = get_16a8w_qnn_ptq_config()
            for node in gm.graph.nodes:
                if node.name not in wide_node_names:
                    continue
                input_qspec_map = {
                    arg: config.input_activation
                    for arg in node.args
                    if isinstance(arg, torch.fx.Node)
                }
                node.meta[Q_ANNOTATION_KEY] = QuantizationAnnotation(
                    input_qspec_map=input_qspec_map,
                    output_qspec=config.output_activation,
                    _annotated=True,
                )

        return annotate

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
        subtests,
    ):
        from executorch.backends.qualcomm.export_utils import make_quantizer

        module = FuseConsecutiveReshape._ConsecutiveReshape()
        inputs = (torch.randn(4, 6),)
        target_pass = _passes.FuseConsecutiveReshape
        view = exir_ops.edge.aten.view_copy.default

        def lower(active_quantizer):
            return pass_pipeline.lower_edge_ep(
                module=module,
                sample_input=inputs,
                backend_type=backend_type,
                compile_spec=compile_spec,
                target_pass=target_pass,
                quantizer=active_quantizer,
            ).graph_module

        def assert_requantize_intact(gm):
            """Every QCOM_REQUANTIZE entry is keyed by consumer name, so each name
            must still be a real user after the fuse rewires args."""
            found = 0
            for node in gm.graph.nodes:
                requantize = node.meta.get(QCOM_REQUANTIZE)
                if not requantize:
                    continue
                found += 1
                users = {user.name for user in node.users}
                missing = set(requantize) - users
                assert not missing, (
                    f"{node} has QCOM_REQUANTIZE naming non-users {missing}; "
                    f"actual users {users}"
                )
                unnamed = users - set(requantize)
                assert not unnamed, (
                    f"{node} carries QCOM_REQUANTIZE but gained users {unnamed} "
                    f"that would read the un-requantized value"
                )
            assert found > 0, "expected a QCOM_REQUANTIZE boundary to be annotated"

        with subtests.test(msg="default"):
            gm = lower(quantizer)
            assertions.assert_no_consecutive(gm, view)
            assertions.assert_target_count(gm, view, 1)

        # Test requantize with FuseConsecutiveReshape
        if quantizer is None:
            return

        requantize_cases = [
            (
                "requantize_after_first_view",
                {"view_1", "view_2", "view_3", "relu_1"},
                4,
            ),
            (
                "requantize_at_first_relu",
                {"view", "view_1", "view_2", "view_3", "relu_1"},
                4,
            ),
            ("requantize_at_middle_view", {"view_2", "view_3", "relu_1"}, 3),
            ("requantize_at_output", {"relu_1"}, 1),
        ]
        for name, wide_node_names, expected_views in requantize_cases:
            with subtests.test(msg=name):
                mixed_quantizer = make_quantizer(
                    backend=backend_type,
                    custom_annotations=(
                        FuseConsecutiveReshape._annotate_16a8w(wide_node_names),
                    ),
                )
                gm = lower(mixed_quantizer)
                assertions.assert_target_count(gm, view, expected_views)
                assert_requantize_intact(gm)


class FuseConsecutiveTranspose:
    class _ConsecutivePermute(torch.nn.Module):
        def forward(self, x):
            a = x.permute(2, 0, 1)
            b = a.permute(1, 2, 0)
            return b + 1.0

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = FuseConsecutiveTranspose._ConsecutivePermute()
        inputs = (torch.randn(3, 4, 5),)
        target_pass = _passes.FuseConsecutiveTranspose
        permute = exir_ops.edge.aten.permute_copy.default
        gm = pass_pipeline.lower_preprocess_gm(
            module=module,
            sample_input=inputs,
            backend_type=backend_type,
            compile_spec=compile_spec,
            target_pass=target_pass,
            quantizer=quantizer,
        )

        # Multiple transpose nodes fused to a single transpose node
        assertions.assert_no_consecutive(gm, permute)
        assertions.assert_target_count_at_most(gm, permute, 1)


class I64toI32:
    class _ArgminViewSqueezeConv2D(torch.nn.Module):
        def __init__(self):
            # This model is mainly to test the PASS I64toI32
            super().__init__()
            self.conv = torch.nn.Conv2d(
                in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1
            )

        def forward(self, x, y):
            argmin_out = torch.argmin(x, dim=0, keepdim=True)
            index_out = y[argmin_out]
            conv_out = self.conv(index_out)

            view_out = argmin_out.view(-1)
            squeeze_out = view_out.squeeze(-1)
            return squeeze_out, conv_out

    class _AddmmIntAlpha(torch.nn.Module):
        # DecomposeAddmm turns the int64 alpha into a get_attr at the graph head
        def forward(self, b, x, y):
            return torch.addmm(b, x, y, alpha=2)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        subtests,
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = I64toI32._ArgminViewSqueezeConv2D()
        inputs = (torch.randn(32), torch.randn(32, 3, 32, 32))
        target_pass = _passes.I64toI32
        gm = pass_pipeline.lower_edge_ep(
            module=module,
            sample_input=inputs,
            backend_type=backend_type,
            compile_spec=compile_spec,
            target_pass=target_pass,
            quantizer=quantizer,
        ).graph_module

        # Quantized flow has an extra unnecessary cast after zero_point constant.
        # The reason is zero_point constant is i64, so the pass added a cast there.
        expected_casts = 2 if quantizer is None else 3
        assertions.assert_target_count(
            gm, exir_ops.edge.aten._to_copy.default, expected_casts
        )

        # The int32 cast of a constant must still follow it once the constant is lifted.
        # Unquantized only: the quantizer annotates the int64 addmm, so export fails first.
        if quantizer is None:
            with subtests.test(msg="constant_cast_order"):
                gm = pass_pipeline.lower_edge_ep(
                    module=I64toI32._AddmmIntAlpha(),
                    sample_input=tuple(torch.randint(0, 5, (2, 2)) for _ in range(3)),
                    backend_type=backend_type,
                    compile_spec=compile_spec,
                    target_pass=target_pass,
                    quantizer=quantizer,
                ).graph_module
                gm.graph.lint()


class InsertCastForFpActQuantizedWeight:
    class _Conv2d(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # 3x3: the HTP rejects it under fp16a8w, so it must stay valid on CPU
            self.conv = torch.nn.Conv2d(8, 16, kernel_size=3, padding=1)

        def forward(self, x):
            return self.conv(x)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        pass_pipeline: PassPipeline,
    ):
        from executorch.backends.qualcomm.export_utils import make_quantizer
        from executorch.backends.qualcomm.quantizer.quantizer import QuantDtype

        module = InsertCastForFpActQuantizedWeight._Conv2d()
        bias = module.conv.bias.detach().to(torch.float16)
        ep = pass_pipeline.lower_edge_ep(
            module=module,
            sample_input=(torch.randn(1, 8, 16, 16),),
            backend_type=backend_type,
            compile_spec=compile_spec,
            target_pass=_passes.InsertCastForFpActQuantizedWeight,
            quantizer=make_quantizer(
                quant_dtype=QuantDtype.use_fp16a8w, backend=backend_type
            ),
        )
        (conv,) = [
            n
            for n in ep.graph.nodes
            if n.target == exir_ops.edge.aten.convolution.default
        ]
        weight_dq, bias_node = conv.args[1], conv.args[2]
        assert weight_dq.target in dq_ops
        assert weight_dq.kwargs.get("out_dtype") == torch.float16
        assert weight_dq.meta["val"].dtype == torch.float16
        assert bias_node.meta["val"].dtype == torch.float16
        bias_name = ep.graph_signature.inputs_to_buffers[bias_node.name]
        assert torch.equal(ep.state_dict[bias_name], bias)


class InsertIOQDQ:
    class _Basic(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, x):
            return torch.relu(x)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        module = InsertIOQDQ._Basic()
        inputs = (torch.randn(1, 4),)
        target_pass = _passes.InsertIOQDQ
        gm = pass_pipeline.lower_preprocess_gm(
            module=module,
            sample_input=inputs,
            backend_type=backend_type,
            compile_spec=compile_spec,
            target_pass=target_pass,
            quantizer=quantizer,
        )
        match backend_type:
            case QnnExecuTorchBackendType.kHtpBackend:
                if quantizer:
                    assertions.assert_target_count(
                        gm,
                        exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
                        1,
                    )
                    assertions.assert_target_count(
                        gm,
                        exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
                        1,
                    )
                else:
                    assertions.assert_no_target(
                        gm,
                        exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
                    )
                    assertions.assert_no_target(
                        gm,
                        exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
                    )
            case _:
                raise AssertionError(f"unhandled backend_type: {backend_type}")

    @staticmethod
    @unpack_pass_fixtures
    def test_wide_activation_container_dtype_normalized(
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        from executorch.backends.qualcomm.export_utils import make_quantizer
        from executorch.backends.qualcomm.quantizer.quantizer import QuantDtype

        # use_16a8w declares activation boundaries with a torch.int32 container
        # holding a uint16 range (PyTorch has no native uint16). InsertIOQDQ
        # (shared by HTP/GPU) deduces/corrects that container to uint16, same
        # as LpaiPartitionFallbackSupport's boundary Q/DQ insertion.
        wide_quantizer = make_quantizer(
            backend=backend_type, quant_dtype=QuantDtype.use_16a8w
        )
        module = InsertIOQDQ._Basic()
        inputs = (torch.randn(1, 4),)
        target_pass = _passes.InsertIOQDQ
        gm = pass_pipeline.lower_preprocess_gm(
            module=module,
            sample_input=inputs,
            backend_type=backend_type,
            compile_spec=compile_spec,
            target_pass=target_pass,
            quantizer=wide_quantizer,
        )
        q_op = exir_ops.edge.quantized_decomposed.quantize_per_tensor.default
        dq_op = exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default
        assertions.assert_target_count(gm, q_op, 1)
        assertions.assert_target_count(gm, dq_op, 1)
        # Q's output *is* the quantized value, so its dtype must normalize to uint16.
        assertions.assert_target_dtype(gm, q_op, torch.uint16)
        # DQ's output is always the dequantized float value; the declared
        # container dtype instead lives in its "dtype" schema argument.
        dq_node = next(
            n for n in gm.graph.nodes if n.op == "call_function" and n.target == dq_op
        )
        dtype_idx = [a.name for a in dq_op._schema.arguments].index("dtype")
        assert (
            dq_node.args[dtype_idx] == torch.uint16
        ), f"{dq_node} expected dtype arg torch.uint16, got {dq_node.args[dtype_idx]}"


class InsertRequantize:
    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        from executorch.backends.qualcomm.export_utils import make_quantizer
        from executorch.backends.qualcomm.quantizer.quantizer import (
            get_submodule_type_predicate,
            ModuleQConfig,
            QuantDtype,
        )
        from executorch.backends.qualcomm.tests.models import SimpleSubModules

        # Uses a custom quantizer to achieve mix precision, which triggers requantize
        mixed_quantizer = make_quantizer(
            backend=backend_type,
            submodule_qconfig_list=[
                (
                    get_submodule_type_predicate("Add"),
                    ModuleQConfig(QuantDtype.use_16a16w),
                ),
            ],
        )
        module = SimpleSubModules()
        inputs = (
            torch.randn(1, 4),
            torch.randn(1, 4),
            torch.randn(1, 4),
            torch.randn(1, 4),
        )
        target_pass = _passes.InsertRequantize
        gm = pass_pipeline.lower_preprocess_gm(
            module=module,
            sample_input=inputs,
            backend_type=backend_type,
            compile_spec=compile_spec,
            target_pass=target_pass,
            quantizer=mixed_quantizer,
        )

        # 1 requantize to_copy node: Add(16a) -> to_copy -> Mul(8a).
        assertions.assert_target_count(gm, exir_ops.edge.aten._to_copy.default, 1)


class InsertReshapeForReduceOps:
    class _ArgmaxAll(torch.nn.Module):
        def forward(self, x):
            return torch.argmax(x)  # dim=None -> flatten then argmax(0)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        target_pass = _passes.InsertReshapeForReduceOps
        inputs = (torch.randn(3, 4),)
        argmax = torch.ops.aten.argmax.default
        reshape = torch.ops.aten.reshape.default

        # Mirror production stage selection: the annotation pipeline only runs
        # under prepare_pt2e (quantizer present). Without a quantizer (GPU,
        # htp_fp16) this pass runs in the export pipeline instead.
        if quantizer is None:
            gm = pass_pipeline.lower_export_gm(
                module=InsertReshapeForReduceOps._ArgmaxAll(),
                sample_input=inputs,
                target_pass=target_pass,
                backend_type=backend_type,
                quantizer=None,
            )
        else:
            gm = pass_pipeline.lower_annotation_gm(
                module=InsertReshapeForReduceOps._ArgmaxAll(),
                sample_input=inputs,
                target_pass=target_pass,
                backend_type=backend_type,
            )

        assertions.assert_target_count(gm, argmax, 1)
        assertions.assert_target_count(gm, reshape, 1)


class LayoutTransform:
    class _Conv1dRelu(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv1d(3, 8, 3, padding=1)
            self.relu = torch.nn.ReLU()

        def forward(self, x):
            return self.relu(self.conv(x))

    class _ConvBackward(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.randn(4, 3, 3, 3), requires_grad=False
            )

        def forward(self, grad_output, x):
            grad_input, grad_weight, _ = torch.ops.aten.convolution_backward.default(
                grad_output,
                x,
                self.weight,
                None,
                [2, 2],
                [1, 1],
                [1, 1],
                False,
                [0, 0],
                1,
                [True, True, False],
            )
            return grad_input.flatten(1), grad_weight.flatten(1)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
        subtests,
    ):
        from executorch.backends.qualcomm.utils.constants import QCOM_INSERTED_PERMUTE

        module = LayoutTransform._Conv1dRelu()
        inputs = (torch.randn(1, 3, 16),)
        target_pass = _passes.LayoutTransform
        conv = exir_ops.edge.aten.convolution.default
        permute = exir_ops.edge.aten.permute_copy.default

        # Phase 1 (edge stage): QCOM_AXIS_ORDER tagged on the conv node, no permute nodes inserted yet.
        with subtests.test(msg="edge"):
            gm = pass_pipeline.lower_edge_ep(
                module=module,
                sample_input=inputs,
                backend_type=backend_type,
                compile_spec=compile_spec,
                target_pass=target_pass,
                quantizer=quantizer,
            ).graph_module
            assertions.assert_meta_key_on_targets(gm, conv, QCOM_AXIS_ORDER)
            assertions.assert_no_target(gm, permute)

        # Phase 2 (preprocess stage): one permute inserted before and after
        # the conv node; every permute carries the QCOM_INSERTED_PERMUTE flag.
        # FP graph should look like: unsqueeze → permute → convolution → permute → squeeze → relu
        with subtests.test(msg="preprocess"):
            gm = pass_pipeline.lower_preprocess_gm(
                module=module,
                sample_input=inputs,
                backend_type=backend_type,
                compile_spec=compile_spec,
                target_pass=target_pass,
                quantizer=quantizer,
            )
            assertions.assert_target_count(gm, permute, 2)
            assertions.assert_meta_key_on_targets(gm, permute, QCOM_INSERTED_PERMUTE)

        with subtests.test(msg="conv_backward_tuple_outputs"):
            gm = pass_pipeline.lower_preprocess_gm(
                module=LayoutTransform._ConvBackward(),
                sample_input=(torch.randn(1, 4, 4, 4), torch.randn(1, 3, 8, 8)),
                backend_type=backend_type,
                compile_spec=compile_spec,
                target_pass=target_pass,
                quantizer=quantizer,
            )
            conv_backward = next(
                node
                for node in gm.graph.nodes
                if node.target == exir_ops.edge.aten.convolution_backward.default
            )
            getitems = [
                node
                for node in conv_backward.users
                if node.target is operator.getitem and node.args[1] in (0, 1)
            ]
            permutes = [
                node
                for node in gm.graph.nodes
                if node.target == exir_ops.edge.aten.permute_copy.default
            ]
            assert len(getitems) == 2
            assert all(
                any(permute_node.args[0] is getitem for permute_node in permutes)
                for getitem in getitems
            )
            assert not any(
                permute_node.args[0] is conv_backward for permute_node in permutes
            )


class LiftConstantScalarOperands:
    class _Pow(torch.nn.Module):
        def forward(self, x):
            return x**2

    class _LeakyRelu(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.leaky_relu(x, negative_slope=0.05)

    class _Hardtanh(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.hardtanh(x, min_val=-1.0, max_val=1.0)

    class _Where(torch.nn.Module):
        def forward(self, x):
            return torch.where(x > 0, 1.0, 0.0)

    class _HigherOrderOps(torch.nn.Module):
        def forward(self, x):
            with torch.no_grad():
                y = x + 1
            return y * 2

    class _IntFloorDivScalar(torch.nn.Module):
        def __init__(self, divisor):
            super().__init__()
            self.divisor = divisor

        def forward(self, x):
            return x // self.divisor

    class _SymbolicLt(torch.nn.Module):
        def forward(self, x):
            return x < x.shape[0]

    class _SymbolicLeakyRelu(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.leaky_relu(x, negative_slope=x.shape[0] / 8)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
        subtests,
    ):
        target_pass = _passes.LiftConstantScalarOperands
        inputs = (torch.randn(3, 4),)

        # Mirror production stage selection: the annotation pipeline only runs
        # under prepare_pt2e (quantizer present). Without a quantizer (GPU,
        # htp_fp16) this pass runs in the export pipeline instead.
        def lower(module, inputs=inputs):
            if quantizer is None:
                return pass_pipeline.lower_export_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                    quantizer=None,
                )
            return pass_pipeline.lower_annotation_gm(
                module=module,
                sample_input=inputs,
                target_pass=target_pass,
                backend_type=backend_type,
            )

        with subtests.test(msg="scalar_to_tensor"):
            gm = lower(LiftConstantScalarOperands._Pow())
            assertions.assert_no_target(gm, torch.ops.aten.pow.Tensor_Scalar)
            assertions.assert_target_count(gm, torch.ops.aten.pow.Tensor_Tensor, 1)

        with subtests.test(msg="leaky_relu_to_prelu"):
            gm = lower(LiftConstantScalarOperands._LeakyRelu())
            assertions.assert_no_target(gm, torch.ops.aten.leaky_relu.default)
            assertions.assert_target_count(gm, torch.ops.aten.prelu.default, 1)

        with subtests.test(msg="skip_list_hardtanh"):
            gm = lower(LiftConstantScalarOperands._Hardtanh())
            assertions.assert_target_count(gm, torch.ops.aten.hardtanh.default, 1)

        with subtests.test(msg="where_scalar_use_self_dtype"):
            gm = lower(LiftConstantScalarOperands._Where())
            assertions.assert_no_target(gm, torch.ops.aten.where.Scalar)
            assertions.assert_target_count(gm, torch.ops.aten.where.self, 1)
            where_node = next(
                n
                for n in gm.graph.nodes
                if n.op == "call_function" and n.target is torch.ops.aten.where.self
            )
            lifted = [
                a
                for a in where_node.args
                if isinstance(a, torch.fx.Node) and a.op == "get_attr"
            ]
            assert (
                len(lifted) == 2
            ), f"expected 2 lifted scalar get_attrs feeding where, found {len(lifted)}"
            for n in lifted:
                assert n.meta["val"].dtype == torch.float32, (
                    f"lifted scalar {n.name} expected float32, "
                    f"got {n.meta['val'].dtype} (use_self_dtype broken?)"
                )

        # Python scalar divisor, as in `indices // num_classes`
        int_inputs = (torch.randint(-10, 10, (3, 4), dtype=torch.int32),)
        for divisor in (3, -4):
            with subtests.test(msg=f"int_floor_divide_scalar_{divisor}"):
                module = LiftConstantScalarOperands._IntFloorDivScalar(divisor)
                gm = lower(module, int_inputs)
                floor_divide = next(
                    n
                    for n in gm.graph.nodes
                    if n.op == "call_function"
                    and n.target is torch.ops.aten.floor_divide.default
                )
                lifted = floor_divide.args[1]
                assert (
                    isinstance(lifted, torch.fx.Node) and lifted.op == "get_attr"
                ), f"divisor should be a lifted get_attr, got {lifted}"
                constant = getattr(gm, lifted.target)
                assert constant.dtype == torch.int32 and constant.item() == divisor
                output = gm(*int_inputs)
                output = output[0] if isinstance(output, (tuple, list)) else output
                torch.testing.assert_close(output, module(*int_inputs))

        for module, target in (
            (LiftConstantScalarOperands._SymbolicLt(), torch.ops.aten.lt.Scalar),
            (
                LiftConstantScalarOperands._SymbolicLeakyRelu(),
                torch.ops.aten.leaky_relu.default,
            ),
        ):
            with subtests.test(msg=f"symbolic_scalar_not_lifted_{target}"):
                gm = torch.export.export(
                    module,
                    inputs,
                    dynamic_shapes={"x": {0: torch.export.Dim("n", min=2, max=6)}},
                    strict=True,
                ).module()
                node = next(n for n in gm.graph.nodes if n.target is target)
                scalar = node.args[1]
                assert isinstance(scalar, torch.fx.Node)
                target_pass()(gm)
                assert node.target is target and node.args[1] is scalar

        with subtests.test(msg="skip_higher_order_ops"):
            # The pass reads node.target._schema; a higher-order op has none, so it
            # must be skipped rather than crash the annotation pipeline.
            gm = lower(LiftConstantScalarOperands._HigherOrderOps())
            assertions.assert_target_count(
                gm, torch.ops.higher_order.wrap_with_set_grad_enabled, 1
            )


class LpaiPartitionFallbackSupport:
    _SKIP_NODE_ID_SET = {"aten_add_tensor", "aten_mean_dim"}

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        from executorch.backends.qualcomm.builders.node_visitor import dq_ops, q_ops
        from executorch.backends.qualcomm.utils.constants import (
            QCOM_BYPASS_NODE,
            QCOM_FALLBACK_NODE,
        )

        module = SimpleModel()
        inputs = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        target_pass = _passes.LpaiPartitionFallbackSupport

        gm = pass_pipeline.lower_edge_ep(
            module=module,
            sample_input=inputs,
            backend_type=backend_type,
            compile_spec=compile_spec,
            target_pass=target_pass,
            quantizer=quantizer,
            skip_node_id_set=LpaiPartitionFallbackSupport._SKIP_NODE_ID_SET,
        ).graph_module

        #   Graph should look like
        #   prev -> Q[BP] -> DQ[FB] -> fallback source node[FB] -> Q[FB] -> DQ[BP] -> next
        for name in LpaiPartitionFallbackSupport._SKIP_NODE_ID_SET:
            assertions.assert_meta_key_on_named_node(gm, name, QCOM_FALLBACK_NODE)
            fallback_node = next(n for n in gm.graph.nodes if n.name == name)

            # Input side: -> Q -> DQ -> fallback_node
            # Q tagged as bypassed and DQ tagged as fallback.
            input_dqs = [
                i
                for i in fallback_node.all_input_nodes
                if i.op == "call_function" and i.target in dq_ops
            ]
            assert input_dqs, f"expected DQ inputs feeding {name}, found none"
            for dq in input_dqs:
                assertions.assert_meta_key_on_named_node(
                    gm, dq.name, QCOM_FALLBACK_NODE
                )
                q = dq.args[0]
                assertions.assert_meta_key_on_named_node(gm, q.name, QCOM_BYPASS_NODE)

            # Output side: fallback_node -> Q -> DQ ->
            # Q tagged as fallback and DQ tagged as bypassed.
            output_qs = [
                u
                for u in fallback_node.users
                if u.op == "call_function" and u.target in q_ops
            ]
            assert output_qs, f"expected Q consumers of {name}, found none"
            for q_out in output_qs:
                assertions.assert_meta_key_on_named_node(
                    gm, q_out.name, QCOM_FALLBACK_NODE
                )
                dq_downs = [
                    u
                    for u in q_out.users
                    if u.op == "call_function" and u.target in dq_ops
                ]
                assert dq_downs, f"expected DQ downstream of {q_out.name}, found none"
                for dq_out in dq_downs:
                    assertions.assert_meta_key_on_named_node(
                        gm, dq_out.name, QCOM_BYPASS_NODE
                    )

    @staticmethod
    @unpack_pass_fixtures
    def test_16a8w_normalizes_container_dtype(
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        from executorch.backends.qualcomm.export_utils import make_quantizer
        from executorch.backends.qualcomm.quantizer.quantizer import QuantDtype

        # use_16a8w declares activation boundaries with a torch.int32 container
        # holding a uint16 range (PyTorch has no native uint16).
        # LpaiPartitionFallbackSupport's boundary Q/DQ insertion must
        # deduce/correct that container to uint16, same as InsertIOQDQ
        # (HTP/GPU, see test_wide_activation_container_dtype_normalized).
        wide_quantizer = make_quantizer(
            backend=backend_type, quant_dtype=QuantDtype.use_16a8w
        )
        module = SimpleModel()
        inputs = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        target_pass = _passes.LpaiPartitionFallbackSupport

        gm = pass_pipeline.lower_edge_ep(
            module=module,
            sample_input=inputs,
            backend_type=backend_type,
            compile_spec=compile_spec,
            target_pass=target_pass,
            quantizer=wide_quantizer,
            skip_node_id_set=LpaiPartitionFallbackSupport._SKIP_NODE_ID_SET,
        ).graph_module

        def assert_dq_dtype_arg_normalized(dq):
            # dq.meta["val"] is only a copy of its input Q node's meta["val"]
            # (see insert_dequant_node -> _create_q_or_dq_node, which only
            # recomputes meta["val"] for a q_ops target); it doesn't reflect
            # anything about this dq node itself. The CPU dequantize kernel
            # asserts on the declared "dtype" schema argument instead, so
            # that's the signal to check here (same as InsertIOQDQ's
            # test_wide_activation_container_dtype_normalized).
            dtype_idx = [a.name for a in dq.target._schema.arguments].index("dtype")
            assert dq.args[dtype_idx] == torch.uint16, (
                f"expected {dq.name}'s int32-declared uint16-range boundary "
                f"to normalize to torch.uint16, got {dq.args[dtype_idx]}"
            )

        for name in LpaiPartitionFallbackSupport._SKIP_NODE_ID_SET:
            fallback_node = next(n for n in gm.graph.nodes if n.name == name)
            input_dqs = [
                i
                for i in fallback_node.all_input_nodes
                if i.op == "call_function" and i.target in dq_ops
            ]
            assert input_dqs, f"expected DQ inputs feeding {name}, found none"
            for dq in input_dqs:
                assert_dq_dtype_arg_normalized(dq)
                q = dq.args[0]
                assert q.meta["val"].dtype == torch.uint16, (
                    f"expected {q.name}'s int32-declared uint16-range "
                    f"boundary to normalize to torch.uint16, got "
                    f"{q.meta['val'].dtype}"
                )

        # preserve_io_qdq's output-boundary DQ (dq2, fed straight into the
        # graph's output) -- this is where the original accuracy bug was
        # found; the loop above only covers DQs feeding internal fallback
        # nodes, not this one.
        output_dqs = [
            n
            for n in gm.graph.output_node().all_input_nodes
            if n.op == "call_function" and n.target in dq_ops
        ]
        assert output_dqs, "expected a DQ feeding the graph output, found none"
        for dq in output_dqs:
            assert_dq_dtype_arg_normalized(dq)


class NormalizeDtype:
    @staticmethod
    def test(subtests):
        from executorch.backends.qualcomm._passes.utils import _normalize_dtype
        from executorch.backends.qualcomm.utils.constants import (
            QCOM_DTYPE,
            QCOM_QUANT_MAX,
            QCOM_QUANT_MIN,
        )

        corrected_cases = [
            (
                "unsigned_full_uint16_range_deduces_uint16",
                {QCOM_QUANT_MIN: 0, QCOM_QUANT_MAX: 65535, QCOM_DTYPE: torch.int32},
                torch.uint16,
            ),
            (
                "signed_int8_range_deduces_int8",
                {QCOM_QUANT_MIN: -128, QCOM_QUANT_MAX: 127, QCOM_DTYPE: torch.int32},
                torch.int8,
            ),
            (
                "signed_int16_range_deduces_int16",
                {
                    QCOM_QUANT_MIN: -32768,
                    QCOM_QUANT_MAX: 32767,
                    QCOM_DTYPE: torch.int32,
                },
                torch.int16,
            ),
            (
                "unsigned_4bit_range_deduces_uint8",
                {QCOM_QUANT_MIN: 0, QCOM_QUANT_MAX: 15, QCOM_DTYPE: torch.int32},
                torch.uint8,
            ),
            (
                "signed_4bit_range_deduces_int8",
                {QCOM_QUANT_MIN: -8, QCOM_QUANT_MAX: 7, QCOM_DTYPE: torch.int32},
                torch.int8,
            ),
        ]
        for label, quant_attrs, expected_dtype in corrected_cases:
            with subtests.test(msg=label):
                normalized = _normalize_dtype(quant_attrs)
                assert normalized[QCOM_DTYPE] == expected_dtype
                assert normalized is not quant_attrs

        with subtests.test(msg="full_int32_bias_range_keeps_declared_dtype"):
            quant_attrs = {
                QCOM_QUANT_MIN: torch.iinfo(torch.int32).min,
                QCOM_QUANT_MAX: torch.iinfo(torch.int32).max,
                QCOM_DTYPE: torch.int32,
            }
            normalized = _normalize_dtype(quant_attrs)
            assert normalized is quant_attrs
            assert normalized[QCOM_DTYPE] == torch.int32


class DeduceDtype:
    @staticmethod
    def test(subtests):
        from executorch.backends.qualcomm.builders.utils import deduce_dtype
        from executorch.backends.qualcomm.utils.constants import (
            QCOM_DTYPE,
            QCOM_QUANT_MAX,
            QCOM_QUANT_MIN,
        )

        deduced_cases = [
            (
                "unsigned_full_uint16_range_deduces_uint16",
                {QCOM_QUANT_MIN: 0, QCOM_QUANT_MAX: 65535},
                torch.uint16,
            ),
            (
                "signed_int8_range_deduces_int8",
                {QCOM_QUANT_MIN: -128, QCOM_QUANT_MAX: 127},
                torch.int8,
            ),
            (
                "signed_int16_range_deduces_int16",
                {QCOM_QUANT_MIN: -32768, QCOM_QUANT_MAX: 32767},
                torch.int16,
            ),
            (
                "unsigned_4bit_range_deduces_uint8",
                {QCOM_QUANT_MIN: 0, QCOM_QUANT_MAX: 15},
                torch.uint8,
            ),
            (
                "signed_4bit_range_deduces_int8",
                {QCOM_QUANT_MIN: -8, QCOM_QUANT_MAX: 7},
                torch.int8,
            ),
        ]
        for label, quant_infos, expected_dtype in deduced_cases:
            with subtests.test(msg=label):
                assert deduce_dtype(None, quant_infos) == expected_dtype

        with subtests.test(msg="wide_range_falls_back_to_dtype_key"):
            quant_infos = {
                QCOM_QUANT_MIN: torch.iinfo(torch.int32).min,
                QCOM_QUANT_MAX: torch.iinfo(torch.int32).max,
                QCOM_DTYPE: torch.int32,
            }
            assert deduce_dtype(None, quant_infos) == torch.int32

        with subtests.test(msg="wide_range_without_dtype_key_raises_value_error"):
            quant_infos = {
                QCOM_QUANT_MIN: torch.iinfo(torch.int32).min,
                QCOM_QUANT_MAX: torch.iinfo(torch.int32).max,
            }
            with pytest.raises(ValueError):
                deduce_dtype(None, quant_infos)

        with subtests.test(msg="quant_infos_takes_precedence_over_tensor"):
            quant_infos = {QCOM_QUANT_MIN: -128, QCOM_QUANT_MAX: 127}
            tensor = torch.zeros(1, dtype=torch.float32)
            assert deduce_dtype(tensor, quant_infos) == torch.int8

        with subtests.test(msg="falls_back_to_tensor_dtype_when_quant_infos_is_none"):
            tensor = torch.zeros(1, dtype=torch.float32)
            assert deduce_dtype(tensor, None) == torch.float32

        with subtests.test(msg="falls_back_to_tensor_dtype_when_quant_infos_is_empty"):
            tensor = torch.zeros(1, dtype=torch.float32)
            assert deduce_dtype(tensor, {}) == torch.float32

        with subtests.test(msg="no_quant_infos_or_tensor_raises_value_error"):
            with pytest.raises(ValueError):
                deduce_dtype(None, None)

        with subtests.test(msg="missing_quant_min_raises_key_error"):
            with pytest.raises(KeyError):
                deduce_dtype(None, {QCOM_QUANT_MAX: 127})

        with subtests.test(msg="missing_quant_max_raises_key_error"):
            with pytest.raises(KeyError):
                deduce_dtype(None, {QCOM_QUANT_MIN: -128})


class PartitionRuntimeScalar:
    """
    Size arithmetic on SymInts (Python builtins) and ops that take its result as
    a scalar argument stay on CPU; the rest still delegates.
    """

    class _DynamicSizes(torch.nn.Module):
        def forward(self, x):
            n = x.shape[0] // 2
            mask = (torch.arange(16) < n).float()
            return torch.relu(x[:n]).sum() + mask

    class _DynamicBicubic(torch.nn.Module):
        def forward(self, x):
            size = (x.shape[2] // 2, 8)
            return torch.nn.functional.interpolate(x, size=size, mode="bicubic")

    class _DynamicLeakyRelu(torch.nn.Module):
        def forward(self, x):
            slope = x.shape[0] / 8
            return torch.nn.functional.leaky_relu(torch.relu(x), slope)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        pass_pipeline: PassPipeline,
        subtests,
    ):
        from executorch.backends.qualcomm.partition.qnn_partitioner import (
            QnnPartitioner,
        )
        from executorch.backends.qualcomm.utils.qnn_manager_lifecycle import (
            QnnManagerContext,
        )

        def partition(module, sample_input, dynamic_shapes):
            ep = pass_pipeline.lower_edge_ep(
                module=module,
                sample_input=sample_input,
                backend_type=backend_type,
                compile_spec=compile_spec,
                quantizer=quantizer,
                dynamic_shapes=dynamic_shapes,
            )
            with QnnManagerContext({"forward": compile_spec}):
                QnnPartitioner(compile_spec).partition(ep)
            delegated, cpu = set(), set()
            for n in ep.graph.nodes:
                if n.op == "call_function":
                    (delegated if "delegation_tag" in n.meta else cpu).add(n.target)
            return delegated, cpu

        half = torch.export.Dim("half", min=2, max=8)
        with subtests.test(msg="size_arithmetic"):
            delegated, cpu = partition(
                PartitionRuntimeScalar._DynamicSizes(),
                (torch.randn(8),),
                {"x": {0: 2 * half}},
            )
            assert {
                operator.floordiv,
                exir_ops.edge.aten.slice_copy.Tensor,
                exir_ops.edge.aten.lt.Scalar,
            } <= cpu
            assert exir_ops.edge.aten.relu.default in delegated

        with subtests.test(msg="leaky_relu_keeps_its_slope"):
            delegated, cpu = partition(
                PartitionRuntimeScalar._DynamicLeakyRelu(),
                (torch.randn(8, 4),),
                {"x": {0: 2 * half}},
            )
            assert exir_ops.edge.aten.leaky_relu.default in cpu
            assert exir_ops.edge.aten.relu.default in delegated

        # An op that QNN keeps whole has to be decomposed when it stays on CPU.
        for dynamic in (True, False):
            with subtests.test(msg=f"bicubic_kept_whole_dynamic_{dynamic}"):
                ep = torch.export.export(
                    PartitionRuntimeScalar._DynamicBicubic(),
                    (torch.randn(1, 3, 8, 8),),
                    dynamic_shapes={"x": {2: 2 * half}} if dynamic else None,
                    strict=True,
                )
                bicubic = next(
                    n
                    for n in ep.graph.nodes
                    if n.target is torch.ops.aten.upsample_bicubic2d.vec
                )
                _, keep = QnnPartitioner(compile_spec).ops_to_not_decompose(ep)
                assert keep(bicubic) is not dynamic


class RecomposeHadamard:
    class _Linear(torch.nn.Module):
        def __init__(self, weight: torch.Tensor, bias: bool = False):
            super().__init__()
            dim = weight.shape[0]
            self.linear = torch.nn.Linear(dim, dim, bias=bias).eval()
            # nn.Linear computes x @ Wᵀ; a Hadamard matrix is symmetric so
            # x @ Hᵀ == x @ H, matching hadamard_transform(x).
            self.linear.weight.data.copy_(weight)

        def forward(self, x):
            return self.linear(x)

    class _MatMul(torch.nn.Module):
        def __init__(self, weight: torch.Tensor):
            super().__init__()
            self.register_buffer("weight", weight)

        def forward(self, x):
            return torch.matmul(x, self.weight)

    class _Conv(torch.nn.Module):
        def __init__(self, weight: torch.Tensor, bias: bool = False):
            super().__init__()
            dim = weight.shape[0]
            self.conv = torch.nn.Conv2d(dim, dim, kernel_size=1, bias=bias).eval()
            self.conv.weight.data.copy_(weight.reshape(dim, dim, 1, 1))

        def forward(self, x):
            return self.conv(x)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        subtests,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        if is_qnn_sdk_version_less_than("2.47"):
            pytest.skip("HadamardTransform requires QNN SDK 2.47 or newer")

        dim = 8
        target_pass = _passes.RecomposeHadamard
        hadamard = torch.ops.qnn_custom.hadamard_transform.default
        permute = torch.ops.aten.permute.default
        H = _hadamard_matrix(dim, "cpu", torch.float32) / math.sqrt(dim)
        vector_input = (torch.randn(1, dim),)
        image_input = (torch.randn(1, dim, 4, 4),)
        non_hadamard = torch.randn(dim, dim)
        # (label, module, source, inputs, exp_hadamard, exp_permute)
        cases = [
            (
                "linear",
                RecomposeHadamard._Linear(H),
                torch.ops.aten.linear.default,
                vector_input,
                1,
                0,
            ),
            (
                "matmul",
                RecomposeHadamard._MatMul(H),
                torch.ops.aten.matmul.default,
                vector_input,
                1,
                0,
            ),
            # conv mixes the channel dim, so the rewrite is wrapped in permutes.
            (
                "conv",
                RecomposeHadamard._Conv(H),
                torch.ops.aten.conv2d.default,
                image_input,
                1,
                2,
            ),
            # A bias makes the op more than a plain Hadamard product.
            (
                "linear_bias",
                RecomposeHadamard._Linear(H, bias=True),
                torch.ops.aten.linear.default,
                vector_input,
                0,
                0,
            ),
            (
                "non_hadamard",
                RecomposeHadamard._Linear(non_hadamard),
                torch.ops.aten.linear.default,
                vector_input,
                0,
                0,
            ),
        ]
        for label, module, source, inputs, exp_hadamard, exp_permute in cases:
            with subtests.test(msg=label):
                gm = pass_pipeline.lower_annotation_gm(
                    module=module,
                    sample_input=inputs,
                    target_pass=target_pass,
                    backend_type=backend_type,
                )
                assertions.assert_target_count(gm, hadamard, exp_hadamard)
                assertions.assert_target_count(gm, permute, exp_permute)
                assertions.assert_target_count(gm, source, 0 if exp_hadamard else 1)


class RecomposePadMaxPool2d:
    class _MaxPoolPadded(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = torch.nn.MaxPool2d(kernel_size=3, padding=1)

        def forward(self, x):
            return self.pool(x)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        inputs = (torch.randn(1, 3, 8, 8),)
        target_pass = _passes.RecomposePadMaxPool2d
        maxpool = exir_ops.edge.aten.max_pool2d_with_indices.default
        const_pad = exir_ops.edge.aten.constant_pad_nd.default

        gm = pass_pipeline.lower_edge_ep(
            module=RecomposePadMaxPool2d._MaxPoolPadded(),
            sample_input=inputs,
            backend_type=backend_type,
            compile_spec=compile_spec,
            target_pass=target_pass,
            quantizer=quantizer,
        ).graph_module
        assertions.assert_target_count(gm, const_pad, 1)
        mp_nodes = [
            n for n in gm.graph.nodes if n.op == "call_function" and n.target == maxpool
        ]
        assert len(mp_nodes) == 1, f"expected 1 max_pool2d, got {len(mp_nodes)}"
        assert tuple(mp_nodes[0].args[3]) == (0, 0), (
            f"expected max_pool2d padding to be (0, 0) after pass, "
            f"got {mp_nodes[0].args[3]}"
        )


class RecomposePixelUnshuffle:
    class _ManualPixelUnshuffle(torch.nn.Module):
        def forward(self, x):
            b, c, h, w = x.shape
            s = 2
            y = x.view(b, c, h // s, s, w // s, s)
            y = y.permute(0, 1, 3, 5, 2, 4)
            return y.reshape(b, c * s * s, h // s, w // s)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        inputs = (torch.randn(1, 4, 8, 8),)
        target_pass = _passes.RecomposePixelUnshuffle
        if quantizer is None:
            gm = pass_pipeline.lower_edge_ep(
                module=RecomposePixelUnshuffle._ManualPixelUnshuffle(),
                sample_input=inputs,
                backend_type=backend_type,
                compile_spec=compile_spec,
                target_pass=target_pass,
                quantizer=quantizer,
            ).graph_module
        else:
            gm = pass_pipeline.lower_annotation_gm(
                module=RecomposePixelUnshuffle._ManualPixelUnshuffle(),
                sample_input=inputs,
                target_pass=target_pass,
                backend_type=backend_type,
            )

        assertions.assert_target_count(
            gm,
            {
                torch.ops.aten.pixel_unshuffle.default,
                exir_ops.edge.aten.pixel_unshuffle.default,
            },
            1,
        )
        assertions.assert_no_target(
            gm,
            {torch.ops.aten.view_copy.default, exir_ops.edge.aten.view_copy.default},
        )
        assertions.assert_no_target(
            gm,
            {
                torch.ops.aten.permute_copy.default,
                exir_ops.edge.aten.permute_copy.default,
            },
        )


class RecomposeRmsNorm:
    class _OptionalWeightNorms(torch.nn.Module):
        def __init__(self, first, second, product_square):
            super().__init__()
            self.first_weight = torch.nn.Parameter(torch.rand(8)) if first else None
            self.second_weight = torch.nn.Parameter(torch.rand(8)) if second else None
            self.product_square = product_square

        def forward(self, x):
            scaled = x * (1 / 16)
            square = scaled * scaled if self.product_square else scaled.pow(2)
            variance = square.mean(-1, keepdim=True) + 1e-6 / 256
            inverse = variance.rsqrt() if self.product_square else variance.pow(-0.5)
            normalized = scaled * inverse
            first = normalized
            if self.first_weight is not None:
                first = first * self.first_weight
            second = first * (first.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt()
            if self.second_weight is not None:
                second = second * self.second_weight
            return first, second, normalized * x, inverse * (1 / 16)

    @staticmethod
    def _test_optional_weights(compile_spec, compile_specs, subtests):
        def check(model, weights, args, capture=False, spec=compile_spec, joint=False):
            args[0].reshape(-1, args[0].shape[-1])[0].zero_()
            args = tuple(arg.detach().requires_grad_(joint) for arg in args)
            program = torch.export.export(model, args)
            if joint:
                with ExitStack() as stack:
                    gm = aot_export_joint_with_descriptors(
                        stack, model, args
                    ).graph_module
                joint_inputs = []
                for node in gm.graph.find_nodes(op="placeholder"):
                    descriptor = node.meta["desc"]
                    if isinstance(descriptor, ParamAOTInput):
                        value = model.get_parameter(descriptor.target)
                    elif isinstance(descriptor, PlainAOTInput):
                        value = args[descriptor.idx]
                    else:
                        assert isinstance(descriptor, TangentAOTInput)
                        value = torch.randn(node.meta["val"].shape)
                    joint_inputs.append(value)
                expected = torch.fx.Interpreter(gm).run(*joint_inputs)
            else:
                if not capture:
                    program = to_edge(program).exported_program()
                gm = program.graph_module
                expected = model(*args)
            graph_pass = _passes.RecomposeRmsNorm(
                edge_program=program, quantization_capture=capture, compiler_specs=spec
            )
            graph_pass(gm)
            target = (
                torch.ops.aten.rms_norm.default
                if capture
                else exir_ops.edge.aten.rms_norm.default
            )
            assert [
                node.args[2] is not None
                for node in gm.graph.nodes
                if node.target == target
            ] == weights
            gm.graph.lint()
            actual = (
                torch.fx.Interpreter(gm).run(*joint_inputs)
                if joint
                else program.module()(*args)
            )
            torch.testing.assert_close(actual, expected)
            before = str(gm.graph)
            graph_pass(gm)
            assert str(gm.graph) == before

        inputs = (torch.randn(2, 4, 8),)
        for first, second, capture in product((False, True), repeat=3):
            joint = first and not second and not capture
            with subtests.test(
                first=first, second=second, capture=capture, joint=joint
            ):
                check(
                    RecomposeRmsNorm._OptionalWeightNorms(first, second, capture),
                    [first, second],
                    inputs,
                    capture=capture,
                    joint=joint,
                )

        unweighted = RecomposeRmsNorm._RmsNorm(8)
        unweighted.weight = None
        broadcast = RecomposeRmsNorm._RmsNorm(8, eps=torch.tensor([[1e-6]]))
        broadcast.weight = None
        for capture in (False, True):
            with subtests.test(msg="broadcast_epsilon", capture=capture):
                check(broadcast, [], (torch.randn(8),), capture=capture)
        for name, specs in (
            (
                "htp_quantized",
                compile_specs(QnnExecuTorchBackendType.kHtpBackend, use_fp16=False),
            ),
            ("missing_specs", None),
            (
                "gpu",
                compile_specs(QnnExecuTorchBackendType.kGpuBackend),
            ),
        ):
            with subtests.test(msg="htp_fp16_gate", case=name):
                check(unweighted, [], inputs, spec=specs)
        for dtype in (torch.float16, torch.bfloat16, torch.float64):
            with subtests.test(msg="float32_gate", dtype=dtype):
                check(unweighted, [], (torch.randn(2, 8, dtype=dtype),))

    class _BufferRmsNorm(torch.nn.Module):
        def __init__(
            self,
            square=2.0,
            eps=9.765625e-10,
            mutate=None,
            keepdim=True,
            detach_exponent=False,
        ):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(8))
            self.mutate = mutate
            self.keepdim = keepdim
            self.detach_exponent = detach_exponent
            if isinstance(square, torch.nn.Parameter):
                self.square = square
            else:
                self.register_buffer("square", torch.as_tensor(square))
            self.register_buffer("eps", torch.as_tensor(eps))
            if mutate == "buffer":
                self.register_buffer("alias", self.square.view(()))

        def forward(self, x):
            square, eps = self.square, self.eps
            if self.mutate == "literal":
                square, eps = 2, torch.tensor(1e-6)
                eps.view(()).add_(0.1)
            elif self.mutate == "buffer":
                self.alias.add_(2.0)
            elif self.mutate == "computed_epsilon":
                eps = x.sum()
                eps.add_(0.1)
            if self.detach_exponent:
                square = square.detach()
            statistic = x.pow(square).mean(-1, keepdim=self.keepdim)
            norm = x * torch.rsqrt(statistic + eps)
            output = norm * self.weight
            if self.mutate == "epsilon":
                self.eps.add_(0.1)
            elif self.mutate == "activation":
                output.mul_(0.75)
            elif self.mutate == "activation_reads_epsilon":
                output.mul_(self.eps)
            elif self.mutate == "scalar_activation":
                scalar = x.sum()
                scalar.add_(0.1)
                output = output + scalar
            return output

    @staticmethod
    def _test_saved(options, expected_count, assertions):
        model = RecomposeRmsNorm._BufferRmsNorm(**options)
        inputs = (torch.rand(2, 4, 8) + 0.5 if model.keepdim else torch.zeros(8),)
        archive = io.BytesIO()
        torch.export.save(torch.export.export(model, inputs), archive)
        archive.seek(0)
        source = torch.export.load(archive)
        # Exercise Edge re-export renaming and keep the original mutation graph.
        for node, spec in zip(
            source.graph.find_nodes(op="placeholder"),
            source.graph_signature.input_specs,
        ):
            if spec.target is not None:
                node.name = node.target = spec.target.replace(".", "_")
                spec.arg.name = node.name
        source.graph_module.recompile()
        # PyTorch cannot re-export the saved shared-buffer mutation graph.
        edge = options.get("mutate") != "buffer"
        program = (
            to_edge(
                source, compile_config=EdgeCompileConfig(_check_ir_validity=False)
            ).exported_program()
            if edge
            else source
        )
        for node in program.graph.nodes:
            if program.graph_signature.inputs_to_buffers.get(node.name) in {
                "square",
                "eps",
                "alias",
            }:
                assert node.meta["val"].constant is None
        gm = program.graph_module
        _passes.RecomposeRmsNorm(
            quantization_capture=not edge, edge_program=source
        ).call(gm)
        gm.graph.lint()
        target = (
            exir_ops.edge.aten.rms_norm.default
            if edge
            else torch.ops.aten.rms_norm.default
        )
        assertions.assert_target_count(gm, target, expected_count)
        actual = program.module()
        for _ in range(2 if options.get("mutate") else 1):
            torch.testing.assert_close(actual(*inputs), model(*inputs))
        if expected_count:
            rms = next(node for node in gm.graph.nodes if node.target == target)
            assert rms.args[3] == model.eps.item()
        if not options:
            x = inputs[0].detach().requires_grad_()
            actual_grad = torch.autograd.grad(actual(x).sum(), x)[0]
            expected_grad = torch.autograd.grad(model(x).sum(), x)[0]
            torch.testing.assert_close(actual_grad, expected_grad)

    class _RmsNorm(torch.nn.Module):
        def __init__(
            self,
            dim: int,
            eps: float = 1e-6,
            reduction_dim: int = -1,
            keepdim: bool = True,
            tensor_eps: bool = False,
        ):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(dim))
            self.eps = eps
            self.reduction_dim = reduction_dim
            self.keepdim = keepdim
            self.tensor_eps = tensor_eps

        def forward(self, x):
            norm = x * torch.rsqrt(
                x.pow(2).mean(self.reduction_dim, keepdim=self.keepdim)
                + (torch.tensor([self.eps]) if self.tensor_eps else self.eps)
            )
            return norm if self.weight is None else norm * self.weight

    class _Gemma4RmsNorm(_RmsNorm):
        def __init__(
            self,
            dim: int,
            reduction_dim: int = -1,
            negative_eps: bool = False,
            tensor_eps: bool = False,
            tensor_exponent: bool = False,
            eps_first: bool = False,
            activation_scale: float | None = None,
        ):
            super().__init__(dim)
            self.reduction_dim = reduction_dim
            self.negative_eps = negative_eps
            self.tensor_eps = tensor_eps
            self.tensor_exponent = tensor_exponent
            self.eps_first = eps_first
            if activation_scale is not None:
                self.register_buffer("layer_scalar", torch.tensor([activation_scale]))

        def forward(self, x, statistic_input=None):
            eps = torch.tensor(self.eps) if self.tensor_eps else self.eps
            exponent = torch.tensor(-0.5) if self.tensor_exponent else -0.5
            statistic_input = x if statistic_input is None else statistic_input
            statistic = statistic_input.pow(2).mean(self.reduction_dim, keepdim=True)
            eps = -eps if self.negative_eps else eps
            statistic = eps + statistic if self.eps_first else statistic + eps
            norm = x * torch.pow(statistic, exponent)
            output = norm * self.weight
            if hasattr(self, "layer_scalar"):
                output.mul_(self.layer_scalar)
            return output

    class _RmsNormWithIntermediate(_RmsNorm):
        def forward(self, x):
            norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
            return (norm + 1) * self.weight

    class _RmsNormWithParameterView(_RmsNorm):
        def forward(self, x):
            norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
            return norm * self.weight.view_as(self.weight)

    class _RmsNormWithRuntimeWeight(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.eps = 1e-6

        def forward(self, x, weight):
            norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
            return norm * weight

    class _RmsNormWithProductSquare(_RmsNorm):
        def forward(self, x, y):
            norm = x * torch.rsqrt((x * y).mean(-1, keepdim=True) + self.eps)
            return norm * self.weight

    class _RsqrtTensorSquareExponent(_RmsNorm):
        def forward(self, x):
            norm = x * torch.rsqrt(
                torch.pow(x, torch.tensor(4)).mean(-1, keepdim=True) + self.eps
            )
            return norm * self.weight

    class _Fp32RmsNorm(_RmsNorm):
        def forward(self, x):
            input_dtype = x.dtype
            x = x.float()
            norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
            return self.weight * norm.to(input_dtype)

    class _Gemma4Fp32RmsNorm(_Gemma4RmsNorm):
        def forward(self, x):
            input_dtype = x.dtype
            x = x.float()
            statistic = x.pow(2).mean(-1, keepdim=True) + self.eps
            norm = x * torch.pow(statistic, -0.5)
            return norm.to(input_dtype) * self.weight.to(input_dtype)

    class _LlamaFp32RmsNorm(_RmsNorm):
        def forward(self, x):
            output = x.float()
            output = output * torch.rsqrt(
                output.pow(2).mean(-1, keepdim=True) + self.eps
            )
            return output.type_as(x) * self.weight.type_as(x)

    @staticmethod
    @unpack_pass_fixtures
    def test_annotation(
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
        subtests,
    ):
        for name, model, shape in (
            (
                "shape_preserving_weight_view",
                RecomposeRmsNorm._RmsNormWithParameterView(16),
                (1, 4, 8, 16),
            ),
            ("identity_casts", RecomposeRmsNorm._Fp32RmsNorm(8), (2, 4, 8)),
            (
                "rank_one_known_tensor_epsilon",
                RecomposeRmsNorm._RmsNorm(
                    8, reduction_dim=None, keepdim=False, tensor_eps=True
                ),
                (8,),
            ),
        ):
            with subtests.test(msg=name):
                inputs = (torch.rand(shape) + 0.5,)
                if model.tensor_eps:
                    program = torch.export.export(model, inputs)
                    # Exercise scalar values available through constant metadata.
                    add = next(
                        node
                        for node in program.graph.nodes
                        if node.target
                        in {torch.ops.aten.add.Tensor, exir_ops.edge.aten.add.Tensor}
                    )
                    add.args[1].meta["val"].constant = torch.tensor([model.eps])
                    _passes.RecomposeRmsNorm(
                        quantization_capture=True, edge_program=program
                    ).call(program.graph_module)
                    gm = program.module()
                else:
                    gm = pass_pipeline.lower_annotation_gm(
                        module=model,
                        sample_input=inputs,
                        target_pass=_passes.RecomposeRmsNorm,
                        backend_type=backend_type,
                    )
                assertions.assert_target_count(gm, torch.ops.aten.rms_norm.default, 1)
                if name == "shape_preserving_weight_view":
                    assertions.assert_no_target(
                        gm,
                        {
                            torch.ops.aten.mean.dim,
                            torch.ops.aten.view.default,
                            torch.ops.aten.view_as.default,
                            torch.ops.aten.view_copy.default,
                        },
                    )
                    rms_norm = next(
                        node
                        for node in gm.graph.nodes
                        if node.target == torch.ops.aten.rms_norm.default
                    )
                    assert rms_norm.args[2].op == "get_attr"
                torch.testing.assert_close(gm(*inputs), model(*inputs))

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        compile_specs,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
        subtests,
    ):
        if backend_type == QnnExecuTorchBackendType.kHtpBackend and quantizer is None:
            RecomposeRmsNorm._test_optional_weights(
                compile_spec, compile_specs, subtests
            )

        for name, options, expected_count in (
            ("saved_buffers", {}, 1),
            ("activation_mutation", {"mutate": "activation"}, 1),
            (
                "activation_reads_epsilon",
                {"mutate": "activation_reads_epsilon"},
                1,
            ),
            (
                "fresh_scalar_mutation",
                {"mutate": "scalar_activation"},
                1,
            ),
            (
                "computed_epsilon_mutation",
                {"mutate": "computed_epsilon"},
                0,
            ),
            (
                "trainable_exponent",
                {
                    "square": torch.nn.Parameter(torch.tensor(2.0)),
                    "detach_exponent": True,
                },
                0,
            ),
            ("broadcast_epsilon", {"eps": torch.ones(1, 1, 1, 1)}, 0),
            (
                "aliased_buffer_mutation",
                {"mutate": "buffer", "detach_exponent": True},
                0,
            ),
            ("aliased_literal_mutation", {"mutate": "literal"}, 0),
            ("mutated_epsilon", {"mutate": "epsilon"}, 0),
            (
                "promoted_epsilon_dtype",
                {"eps": torch.tensor(1e-50, dtype=torch.float64), "keepdim": False},
                0,
            ),
        ):
            with subtests.test(msg=name):
                RecomposeRmsNorm._test_saved(options, expected_count, assertions)

        dim = 16
        inputs = (torch.randn(1, 4, 8, dim),)
        for name, module in (
            (
                "gemma_activation_mutation",
                RecomposeRmsNorm._Gemma4RmsNorm(dim, activation_scale=0.75),
            ),
            ("rsqrt", RecomposeRmsNorm._RmsNorm(dim)),
            (
                "shape_preserving_weight_view",
                RecomposeRmsNorm._RmsNormWithParameterView(dim),
            ),
            (
                "gemma_positive_last_reduction_dim",
                RecomposeRmsNorm._Gemma4RmsNorm(dim, reduction_dim=3),
            ),
            (
                "gemma_tensor_scalars_commuted_eps",
                RecomposeRmsNorm._Gemma4RmsNorm(
                    dim, tensor_exponent=True, tensor_eps=True, eps_first=True
                ),
            ),
        ):
            with subtests.test(msg=name):
                program = pass_pipeline.lower_edge_ep(
                    module=module,
                    sample_input=inputs,
                    backend_type=backend_type,
                    compile_spec=compile_spec,
                    target_pass=_passes.RecomposeRmsNorm,
                    quantizer=quantizer,
                )
                gm = program.graph_module
                assertions.assert_target_count(
                    gm, exir_ops.edge.aten.rms_norm.default, 1
                )
                assertions.assert_no_target(gm, exir_ops.edge.aten.mean.dim)
                rms_norm = next(
                    node
                    for node in gm.graph.nodes
                    if node.target == exir_ops.edge.aten.rms_norm.default
                )
                assert rms_norm.args[2].meta["val"].shape == (dim,)
                assert math.isclose(rms_norm.args[3], module.eps, rel_tol=0.02)
                if name == "shape_preserving_weight_view":
                    assertions.assert_no_target(
                        gm, exir_ops.edge.aten.view_copy.default
                    )
                if name == "rsqrt":
                    assertions.assert_no_target(gm, exir_ops.edge.aten.rsqrt.default)
                if name == "gemma_activation_mutation" and quantizer is None:
                    torch.testing.assert_close(
                        program.module()(*inputs), module(*inputs)
                    )

        wrong_weight_shape = RecomposeRmsNorm._RmsNorm(dim)
        wrong_weight_shape.weight = torch.nn.Parameter(torch.ones(1))
        for name, module, module_inputs in (
            (
                "rsqrt_tensor_square_exponent",
                RecomposeRmsNorm._RsqrtTensorSquareExponent(dim),
                inputs,
            ),
            (
                "gemma_wrong_reduction_dim",
                RecomposeRmsNorm._Gemma4RmsNorm(dim, reduction_dim=0),
                inputs,
            ),
            (
                "gemma_negative_eps",
                RecomposeRmsNorm._Gemma4RmsNorm(dim, negative_eps=True),
                inputs,
            ),
            (
                "intermediate_add",
                RecomposeRmsNorm._RmsNormWithIntermediate(dim),
                inputs,
            ),
            (
                "wrong_weight_shape_scalar_like",
                wrong_weight_shape,
                inputs,
            ),
            (
                "runtime_weight",
                RecomposeRmsNorm._RmsNormWithRuntimeWeight(),
                (inputs[0], torch.ones(dim)),
            ),
            (
                "product_square",
                RecomposeRmsNorm._RmsNormWithProductSquare(dim),
                (
                    torch.rand_like(inputs[0]) + 0.5,
                    torch.rand_like(inputs[0]) + 0.5,
                ),
            ),
            (
                "gemma_different_square_input",
                RecomposeRmsNorm._Gemma4RmsNorm(dim),
                (torch.randn(1, 4, 8, dim), torch.randn(1, 4, 8, dim)),
            ),
        ):
            with subtests.test(msg=name):
                gm = pass_pipeline.lower_edge_ep(
                    module=module,
                    sample_input=module_inputs,
                    backend_type=backend_type,
                    compile_spec=compile_spec,
                    target_pass=_passes.RecomposeRmsNorm,
                    quantizer=quantizer,
                ).graph_module
                normalization_only = (
                    backend_type == QnnExecuTorchBackendType.kHtpBackend
                    and quantizer is None
                    and name
                    in {
                        "intermediate_add",
                        "wrong_weight_shape_scalar_like",
                        "runtime_weight",
                    }
                )
                assertions.assert_target_count(
                    gm, exir_ops.edge.aten.rms_norm.default, int(normalization_only)
                )
                assertions.assert_target_count(
                    gm, exir_ops.edge.aten.mean.dim, int(not normalization_only)
                )
                if normalization_only:
                    rms_norm = next(
                        node
                        for node in gm.graph.nodes
                        if node.target == exir_ops.edge.aten.rms_norm.default
                    )
                    assert rms_norm.args[2] is None
                if name == "gemma_negative_eps":
                    assertions.assert_target_count(
                        gm,
                        {
                            exir_ops.edge.aten.add.Scalar,
                            exir_ops.edge.aten.add.Tensor,
                        },
                        1,
                    )

        if quantizer is None:
            for name, module in (
                ("qwen2_fp32_cast", RecomposeRmsNorm._Fp32RmsNorm(dim).half()),
                (
                    "gemma4_fp32_pow_neg_half_cast",
                    RecomposeRmsNorm._Gemma4Fp32RmsNorm(dim).half(),
                ),
                ("llama_fp32_cast", RecomposeRmsNorm._LlamaFp32RmsNorm(dim).half()),
            ):
                with subtests.test(msg=name):
                    gm = pass_pipeline.lower_edge_ep(
                        module=module,
                        sample_input=(torch.randn(1, 4, 8, dim, dtype=torch.float16),),
                        backend_type=backend_type,
                        compile_spec=compile_spec,
                        target_pass=_passes.RecomposeRmsNorm,
                        quantizer=quantizer,
                    ).graph_module
                    rms_norm = next(
                        node
                        for node in gm.graph.nodes
                        if node.target == exir_ops.edge.aten.rms_norm.default
                    )
                    assert rms_norm.args[0].meta["val"].dtype == torch.float16
                    assert rms_norm.args[2].meta["val"].dtype == torch.float16
                    assert rms_norm.meta["val"].dtype == torch.float16


class RemoveRedundancy:
    class _Clone(torch.nn.Module):
        def forward(self, x):
            return x.clone() + 1

    class _RmsNormParameterView(torch.nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(dim))

        def forward(self, x):
            return torch.ops.aten.rms_norm.default(
                x, [self.weight.numel()], self.weight.view_as(self.weight), 1e-6
            )

    class _RmsNormReshapedParameterView(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2, 8))

        def forward(self, x):
            return torch.ops.aten.rms_norm.default(x, [16], self.weight.view(16), 1e-6)

    class _RmsNormRuntimeWeightView(torch.nn.Module):
        def forward(self, x, weight):
            return torch.ops.aten.rms_norm.default(
                x, [weight.numel()], weight.view_as(weight), 1e-6
            )

    class _StaticWeightView(torch.nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(dim))

        def forward(self, x):
            return x + self.weight.view_as(self.weight)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
        subtests,
    ):
        inputs = (torch.randn(3, 4),)
        gm = pass_pipeline.lower_edge_ep(
            module=RemoveRedundancy._Clone(),
            sample_input=inputs,
            backend_type=backend_type,
            compile_spec=compile_spec,
            target_pass=_passes.RemoveRedundancy,
            quantizer=quantizer,
        ).graph_module
        assertions.assert_no_target(
            gm, exir_ops.edge.dim_order_ops._clone_dim_order.default
        )
        assertions.assert_target_count(gm, exir_ops.edge.aten.add.Tensor, 1)

        if quantizer is None:
            for name, module, module_inputs, expect_removed in (
                (
                    "rms_norm_parameter_view",
                    RemoveRedundancy._RmsNormParameterView(16),
                    (torch.randn(1, 4, 16),),
                    True,
                ),
                (
                    "rms_norm_reshaped_parameter_view",
                    RemoveRedundancy._RmsNormReshapedParameterView(),
                    (torch.randn(1, 4, 16),),
                    False,
                ),
                (
                    "rms_norm_runtime_weight_view",
                    RemoveRedundancy._RmsNormRuntimeWeightView(),
                    (torch.randn(1, 4, 16), torch.ones(16)),
                    False,
                ),
                (
                    "static_view_outside_rms_norm",
                    RemoveRedundancy._StaticWeightView(16),
                    (torch.randn(1, 4, 16),),
                    False,
                ),
            ):
                with subtests.test(msg=name):
                    gm = pass_pipeline.lower_edge_ep(
                        module=module,
                        sample_input=module_inputs,
                        backend_type=backend_type,
                        compile_spec=compile_spec,
                        target_pass=_passes.RemoveRedundancy,
                        quantizer=quantizer,
                    ).graph_module
                    if expect_removed:
                        rms_norm = next(
                            node
                            for node in gm.graph.nodes
                            if node.target == exir_ops.edge.aten.rms_norm.default
                        )
                        assert rms_norm.args[1] == [16]
                        assert rms_norm.args[2].op == "placeholder"
                    else:
                        assertions.assert_target_count(
                            gm, exir_ops.edge.aten.view_copy.default, 1
                        )


class ReplaceArangeArgs:
    class _Arange(torch.nn.Module):
        def forward(self, x):
            r = torch.arange(x.shape[-1], dtype=torch.float32)
            return x + r

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        gm = pass_pipeline.lower_annotation_gm(
            module=ReplaceArangeArgs._Arange(),
            sample_input=(torch.randn(3, 4),),
            target_pass=_passes.ReplaceArangeArgs,
            backend_type=backend_type,
        )

        # arange.default disappears in favor of arange.start_step with the
        # float step-size that hints fp dtype.
        assertions.assert_no_target(gm, torch.ops.aten.arange.default)
        assertions.assert_target_count(gm, torch.ops.aten.arange.start_step, 1)


class ResolveDebugHandle:
    """
    Assigns each call_function node its own unique DEBUG_HANDLE_KEY meta so
    intermediate-tensor debugging can key on it. getitem nodes inherit the
    handle from their producing tuple-output node.

    The pass manager runs it last, before only LpaiPartitionFallbackSupport on
    LPAI.

    Handle numbering is assigned by graph traversal order. The quantized flow
    prepends a dequantize node that takes handle 1, shifting every subsequent
    handle by one relative to the fp path; the test accounts for this offset.
    """

    class _TopKandIndex(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.idx_source = torch.rand(10, 3)

        def forward(self, x):
            a, b = torch.topk(x, 3)
            return a + self.idx_source[b]

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        from executorch.exir.debug_handle_utils import DEBUG_HANDLE_KEY

        # Base fp map. Extra DQ node for quantized flow due to self.idx_source.
        offset = 0 if quantizer is None else 1
        name_handle_map = {
            "aten_topk_default": 1 + offset,
            "getitem": 1 + offset,
            "getitem_1": 1 + offset,
            "aten_view_copy_default": 2 + offset,
            "aten__to_copy_default": 3 + offset,
            "aten_index_tensor": 4 + offset,
            "aten_add_tensor": 5 + offset,
        }
        if quantizer is not None:
            name_handle_map["quantized_decomposed_dequantize_per_tensor_default"] = 1

        inputs = (torch.randn(3, 10),)
        gm = pass_pipeline.lower_edge_ep(
            module=ResolveDebugHandle._TopKandIndex(),
            sample_input=inputs,
            backend_type=backend_type,
            compile_spec=compile_spec,
            target_pass=_passes.ResolveDebugHandle,
            quantizer=quantizer,
        ).graph_module

        for node in gm.graph.nodes:
            if node.name in name_handle_map:
                expected = name_handle_map.pop(node.name)
                got = node.meta[DEBUG_HANDLE_KEY]
                assert (
                    expected == got
                ), f"{node.name} expected handle {expected}, got {got}"
        assert (
            len(name_handle_map) == 0
        ), f"nodes not found in graph: {list(name_handle_map)}"


class Remove0DTensor:
    class _ZeroDim(torch.nn.Module):
        def forward(self, x, y):
            return y + torch.select(x, 0, 0)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
        pass_pipeline: PassPipeline,
    ):
        inputs = (torch.randn(1), torch.randn(3, 4))
        gm = pass_pipeline.lower_edge_ep(
            module=Remove0DTensor._ZeroDim(),
            sample_input=inputs,
            backend_type=backend_type,
            compile_spec=compile_spec,
            target_pass=_passes.Remove0DTensor,
            quantizer=quantizer,
        ).graph_module

        assertions.assert_no_target(gm, exir_ops.edge.aten.select_copy.int)
        assertions.assert_target_count(gm, exir_ops.edge.aten.add.Tensor, 1)


class SeqMSE:
    class _ConvSingle(torch.nn.Module):
        def __init__(self, in_channel: int = 512, out_channel: int = 32):
            super().__init__()
            self.conv = torch.nn.Conv2d(
                in_channel, out_channel, kernel_size=(1, 1), padding=0
            )

        def forward(self, x):
            return self.conv(x)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        backend_type: QnnExecuTorchBackendType,
        assertions: Assertions,
    ):
        from executorch.backends.qualcomm._passes.seq_mse import (
            SeqMSE as SeqMSEContext,
            SeqMseModule,
        )
        from executorch.backends.qualcomm.export_utils import make_quantizer
        from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

        module = SeqMSE._ConvSingle()
        sample_input = (torch.randn(1, 512, 1, 32),)
        quantizer = make_quantizer(backend=backend_type)
        exported = torch.export.export(module, sample_input, strict=True).module()
        prepared = prepare_pt2e(exported, quantizer)

        assertions.assert_target_count(prepared, torch.ops.aten.conv2d.default, 1)

        def _seq_mse_call_modules(gm):
            return [
                n
                for n in gm.graph.nodes
                if n.op == "call_module"
                and isinstance(getattr(gm, n.target, None), SeqMseModule)
            ]

        with SeqMSEContext(prepared, num_candidates=10):
            inside = _seq_mse_call_modules(prepared)
            assert len(inside) == 1, (
                f"expected 1 SeqMseModule call_module inside context, "
                f"got {len(inside)}"
            )
            prepared(*sample_input)

        after = _seq_mse_call_modules(prepared)
        assert len(after) == 0, (
            f"expected 0 SeqMseModule call_module after context exit, "
            f"got {len(after)}"
        )
        # convert_pt2e to ensure it doesn't break the module.
        convert_pt2e(prepared)


class TagPositionalSinCos:
    class _TimestepEmbedding(torch.nn.Module):
        def forward(self, t):
            angles = t[:, None] * torch.linspace(1, 1000, 8)
            return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

    @staticmethod
    @unpack_pass_fixtures
    def test(
        quantizer,
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
        pass_pipeline: PassPipeline,
    ):
        gm = pass_pipeline.lower_edge_ep(
            module=TagPositionalSinCos._TimestepEmbedding(),
            sample_input=(torch.tensor([1.0, 500.0]),),
            backend_type=backend_type,
            compile_spec=compile_spec,
            target_pass=_passes.TagPositionalSinCos,
            quantizer=quantizer,
        ).graph_module
        tagged = {
            node.target for node in gm.graph.nodes if node.meta.get(QCOM_FALLBACK_NODE)
        }
        # Float16 HTP computes a float angle in float16, so it moves the sin,
        # the cos and the ops of their angle to CPU. Quantized ops stay.
        if quantizer is None:
            assert {
                exir_ops.edge.aten.sin.default,
                exir_ops.edge.aten.cos.default,
                exir_ops.edge.aten.mul.Tensor,
            } <= tagged, tagged
            assert exir_ops.edge.aten.cat.default not in tagged
        else:
            assert not tagged, tagged


class TagQuantIO:
    class _Relu(torch.nn.Module):
        def forward(self, x):
            return torch.relu(x)

    @staticmethod
    def _delegate_output_arity(gm: torch.fx.GraphModule) -> dict[torch.fx.Node, int]:
        """Map every delegate users to the number of users, so we can ensure
        both the single-output and multi-output scenarios are covered."""
        arity = {}
        for n in gm.graph.nodes:
            if n.op == "call_function" and n.target is executorch_call_delegate:
                getitems = [u for u in n.users if u.target is operator.getitem]
                arity.update(dict.fromkeys(getitems, len(getitems)))
        return arity

    @staticmethod
    @unpack_pass_fixtures
    def test(
        compile_spec,
        backend_type: QnnExecuTorchBackendType,
    ):
        from executorch.backends.qualcomm._passes.qnn_pass_manager import (
            get_qnn_pass_manager_cls,
        )
        from executorch.backends.qualcomm.tests.models import SkipSplitToConcat
        from executorch.backends.qualcomm.utils.constants import (
            QCOM_PASS_ARGS_KWARGS_DEFAULTS_KEY,
            QCOM_QUANT_ATTRS,
            QCOM_QUANT_ATTRS_MAP,
            QCOM_QUANTIZED_IO,
        )
        from executorch.backends.qualcomm.utils.utils import (
            to_edge_transform_and_lower_to_qnn,
        )

        module = TagQuantIO._Relu()
        inputs = (torch.randn(3, 4),)
        ep = torch.export.export(module, inputs, strict=True)
        gm = ep.graph_module

        # Seed the graph with QCOM_QUANT_ATTRS on call_functions so the pass
        # populates QCOM_QUANT_ATTRS_MAP downstream.
        for n in gm.graph.nodes:
            if n.op == "call_function":
                n.meta[QCOM_QUANT_ATTRS] = {"scale": 0.1, "zero_point": 0}

        # Callback: tag placeholder inputs as uint8.
        def get_dtype(node):
            return torch.uint8 if node.op == "placeholder" else None

        _passes.TagQuantIO(get_dtype)(gm)

        # Trait 1: every input placeholder carries QCOM_QUANTIZED_IO with the
        # dtype the callback returned.
        placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
        assert placeholders, "expected at least one placeholder"
        for n in placeholders:
            assert (
                QCOM_QUANTIZED_IO in n.meta
            ), f"{n.name} missing {QCOM_QUANTIZED_IO!r}"
            assert (
                n.meta[QCOM_QUANTIZED_IO] == torch.uint8
            ), f"expected {n.name} tagged uint8, got {n.meta[QCOM_QUANTIZED_IO]}"

        # Trait 2: every output node carries QCOM_QUANT_ATTRS_MAP with one entry
        # per returned tensor that carried QCOM_QUANT_ATTRS.
        outputs = [n for n in gm.graph.nodes if n.op == "output"]
        assert outputs, "expected at least one output"
        for n in outputs:
            assert (
                QCOM_QUANT_ATTRS_MAP in n.meta
            ), f"{n.name} missing {QCOM_QUANT_ATTRS_MAP}"
            num_returned = len(n.args[0])
            assert len(n.meta[QCOM_QUANT_ATTRS_MAP]) == num_returned, (
                f"expected {num_returned} entries in QCOM_QUANT_ATTRS_MAP, "
                f"got {len(n.meta[QCOM_QUANT_ATTRS_MAP])}"
            )

        # Trait 3: QCOM_QUANTIZED_IO tags applied before to_backend survive on
        # delegate-output getitems. Keeping split/cat on CPU splits the graph so
        # that both the single-output and multi-output scenarios are covered.
        skip_targets = {
            exir_ops.edge.aten.split_with_sizes_copy.default,
            exir_ops.edge.aten.cat.default,
        }

        def get_boundary_dtype(node):
            targets = {node.target, *(u.target for u in node.users)}
            return torch.uint8 if targets & skip_targets else None

        passes_job = get_qnn_pass_manager_cls(backend_type).get_capture_program_passes()
        passes_job[_passes.TagQuantIO][QCOM_PASS_ACTIVATE_KEY] = True
        passes_job[_passes.TagQuantIO][QCOM_PASS_ARGS_KWARGS_DEFAULTS_KEY][
            "get_quant_io_dtype_fn"
        ] = get_boundary_dtype

        module = SkipSplitToConcat()
        inputs = (
            torch.randn(1, 4, 4, 6),
            torch.randn(1, 4, 4, 2),
            torch.randn(1, 4, 4, 2),
            torch.randn(1, 4, 4, 2),
        )
        edge_prog_mgr = to_edge_transform_and_lower_to_qnn(
            module,
            inputs,
            compile_spec,
            passes_job=passes_job,
            skip_node_op_set={t.__name__ for t in skip_targets},
        )

        gm = edge_prog_mgr.exported_program().graph_module
        arity = TagQuantIO._delegate_output_arity(gm)

        # get_boundary_dtype tagged the nodes feeding the CPU-side split/cat, so
        # after lowering, those delegate outputs must carry the QCOM_QUANTIZED_IO tag.
        expected = {n for n in arity if any(u.target in skip_targets for u in n.users)}
        assert expected, "no delegate-output getitem feeds the skipped nodes"

        tagged = {
            n: n.meta[QCOM_QUANTIZED_IO] for n in arity if QCOM_QUANTIZED_IO in n.meta
        }
        assert tagged == dict.fromkeys(expected, torch.uint8), (
            f"delegate outputs should be carrying {QCOM_QUANTIZED_IO!r} {tagged} "
            f"!= boundaries tagged uint8 before to_backend "
            f"{dict.fromkeys(expected, torch.uint8)}"
        )

        arities = {arity[n] for n in expected}
        assert 1 in arities and arities != {1}, (
            f"expected both single-output and multi-output delegates to be covered, "
            f"got output counts {sorted(arities)}"
        )
