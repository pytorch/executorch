# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import cast, ClassVar, Dict, Protocol, Tuple

import torch
from executorch.backends.arm._passes.fuse_batch_norm2d_pass import FuseBatchNorm2dPass
from executorch.backends.arm.common.source_handles import SOURCE_HANDLES
from executorch.backends.arm.test import common
from executorch.backends.arm.test.tester.test_pipeline import (
    PassPipeline,
    TosaPipelineFP,
)
from executorch.exir import EdgeCompileConfig, to_edge
from executorch.exir.dialects._ops import ops as exir_ops

input_t = Tuple[torch.Tensor]  # Input x


class ModuleWithBatchNormAttrs(Protocol):
    ops_before_pass: Dict[str, int]
    ops_after_pass: Dict[str, int]

    def get_inputs(self) -> input_t: ...


class MergeOneOfTwoBN(torch.nn.Module):
    ops_before_pass: ClassVar[Dict[str, int]] = {
        "executorch_exir_dialects_edge__ops_aten__native_batch_norm_legit_no_training_default": 2,
        "executorch_exir_dialects_edge__ops_aten_convolution_default": 1,
    }
    ops_after_pass: ClassVar[Dict[str, int]] = {
        "executorch_exir_dialects_edge__ops_aten__native_batch_norm_legit_no_training_default": 0,
        "executorch_exir_dialects_edge__ops_aten_convolution_default": 2,
    }

    def __init__(self, affine: bool):
        super().__init__()
        self.conv2d = torch.nn.Conv2d(
            in_channels=3, out_channels=3, kernel_size=3, stride=1, groups=1
        )
        self.batch_norm2d = torch.nn.BatchNorm2d(3, affine=affine)
        self.batch_norm2d.running_mean = torch.rand(3)
        self.batch_norm2d.running_var = torch.rand(3)
        if affine:
            self.batch_norm2d.weight = torch.nn.Parameter(torch.rand(3))
            self.batch_norm2d.bias = torch.nn.Parameter(torch.rand(3))
        self.relu6 = torch.nn.ReLU6()

    def get_inputs(self) -> input_t:
        return (torch.randn(1, 3, 256, 256),)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv2d(x)
        x = self.batch_norm2d(x)
        x = self.relu6(x)
        x = self.batch_norm2d(x)
        return x


class MergeOneOfTwoBNBf16(MergeOneOfTwoBN):
    ops_before_pass: ClassVar[Dict[str, int]] = MergeOneOfTwoBN.ops_before_pass
    ops_after_pass: ClassVar[Dict[str, int]] = MergeOneOfTwoBN.ops_before_pass

    def __init__(self, affine: bool):
        super().__init__(affine)
        self.to(torch.bfloat16)

    def get_inputs(self) -> input_t:
        return (torch.randn(1, 3, 256, 256, dtype=torch.bfloat16),)


class MergeTwosOfTwoBN(torch.nn.Module):
    ops_before_pass: ClassVar[Dict[str, int]] = {
        "executorch_exir_dialects_edge__ops_aten__native_batch_norm_legit_no_training_default": 2,
        "executorch_exir_dialects_edge__ops_aten_convolution_default": 2,
    }
    ops_after_pass: ClassVar[Dict[str, int]] = {
        "executorch_exir_dialects_edge__ops_aten__native_batch_norm_legit_no_training_default": 0,
        "executorch_exir_dialects_edge__ops_aten_convolution_default": 2,
    }

    def __init__(self, affine: bool):
        super().__init__()
        self.conv2d = torch.nn.Conv2d(
            in_channels=3, out_channels=3, kernel_size=3, stride=1, groups=1
        )
        self.conv2d2 = torch.nn.Conv2d(
            in_channels=3, out_channels=3, kernel_size=3, stride=1, groups=1
        )
        self.batch_norm2d = torch.nn.BatchNorm2d(3, affine=affine)
        self.batch_norm2d.running_mean = torch.rand(3)
        self.batch_norm2d.running_var = torch.rand(3)
        if affine:
            self.batch_norm2d.weight = torch.nn.Parameter(torch.rand(3))
            self.batch_norm2d.bias = torch.nn.Parameter(torch.rand(3))
        self.relu6 = torch.nn.ReLU6()

    def get_inputs(self) -> input_t:
        return (torch.randn(1, 3, 256, 256),)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv2d(x)
        x = self.batch_norm2d(x)
        x = self.relu6(x)
        x = self.conv2d2(x)
        x = self.batch_norm2d(x)
        return x


class MergeConvTransposeBN(torch.nn.Module):
    ops_before_pass: ClassVar[Dict[str, int]] = {
        "executorch_exir_dialects_edge__ops_aten__native_batch_norm_legit_no_training_default": 1,
        "executorch_exir_dialects_edge__ops_aten_convolution_default": 1,
    }
    ops_after_pass: ClassVar[Dict[str, int]] = {
        "executorch_exir_dialects_edge__ops_aten__native_batch_norm_legit_no_training_default": 0,
        "executorch_exir_dialects_edge__ops_aten_convolution_default": 1,
    }

    def __init__(
        self,
        groups: int = 1,
        bias: bool = False,
        affine: bool = True,
        in_channels: int = 4,
        out_channels: int = 6,
    ) -> None:
        super().__init__()
        self.conv_transpose2d = torch.nn.ConvTranspose2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=2,
            stride=2,
            groups=groups,
            bias=bias,
        )
        self.batch_norm2d = torch.nn.BatchNorm2d(out_channels, affine=affine)
        self.batch_norm2d.running_mean = torch.rand(out_channels)
        self.batch_norm2d.running_var = torch.rand(out_channels)
        if affine:
            self.batch_norm2d.weight = torch.nn.Parameter(torch.rand(out_channels))
            self.batch_norm2d.bias = torch.nn.Parameter(torch.rand(out_channels))

    def get_inputs(self) -> input_t:
        return (torch.randn(1, self.conv_transpose2d.in_channels, 8, 8),)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.batch_norm2d(self.conv_transpose2d(x))


class MergeMultipleUsersBN(torch.nn.Module):
    ops_before_pass: ClassVar[Dict[str, int]] = {
        "executorch_exir_dialects_edge__ops_aten__native_batch_norm_legit_no_training_default": 2,
        "executorch_exir_dialects_edge__ops_aten_convolution_default": 3,
    }
    ops_after_pass: ClassVar[Dict[str, int]] = {
        "executorch_exir_dialects_edge__ops_aten__native_batch_norm_legit_no_training_default": 0,
        "executorch_exir_dialects_edge__ops_aten_convolution_default": 4,
    }

    def __init__(self, affine: bool):
        super().__init__()
        self.conv2d = torch.nn.Conv2d(
            in_channels=3, out_channels=3, kernel_size=3, stride=1, groups=1
        )
        self.conv2d2 = torch.nn.Conv2d(
            in_channels=3, out_channels=3, kernel_size=3, stride=1, groups=1
        )
        self.batch_norm2d = torch.nn.BatchNorm2d(3, affine=affine)
        self.batch_norm2d.running_mean = torch.rand(3)
        self.batch_norm2d.running_var = torch.rand(3)
        if affine:
            self.batch_norm2d.weight = torch.nn.Parameter(torch.rand(3))
            self.batch_norm2d.bias = torch.nn.Parameter(torch.rand(3))
        self.relu6 = torch.nn.ReLU6()

    def get_inputs(self) -> input_t:
        return (torch.randn(1, 3, 256, 256),)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x1 = self.conv2d(x)
        x = self.batch_norm2d(
            x1
        )  # Replaces bn wih a new conv since x1 has multiple users
        x = self.relu6(x)
        y = self.conv2d2(x1)
        z = self.conv2d2(x)
        a = self.batch_norm2d(
            y
        )  # Can be fused despite parameters of conv2d2 having multiple users.

        return z, a


class SharedConvTwoBN(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv2d = torch.nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.batch_norm2d_1 = torch.nn.BatchNorm2d(4)
        self.batch_norm2d_2 = torch.nn.BatchNorm2d(4)
        for batch_norm in (self.batch_norm2d_1, self.batch_norm2d_2):
            batch_norm.running_mean = torch.rand(4) * 2 - 1
            batch_norm.running_var = torch.rand(4) + 0.5

    def forward(
        self, x: torch.Tensor, y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.batch_norm2d_1(self.conv2d(x)), self.batch_norm2d_2(self.conv2d(y))


modules: Dict[str, ModuleWithBatchNormAttrs] = {
    "merge_one_of_two_bn_affine": cast(ModuleWithBatchNormAttrs, MergeOneOfTwoBN(True)),
    "merge_one_of_two_bn": cast(ModuleWithBatchNormAttrs, MergeOneOfTwoBN(False)),
    "merge_two_of_two_bn_affine": cast(
        ModuleWithBatchNormAttrs, MergeTwosOfTwoBN(True)
    ),
    "merge_conv_transpose_bn": cast(ModuleWithBatchNormAttrs, MergeConvTransposeBN()),
    "merge_grouped_conv_transpose_bn": cast(
        ModuleWithBatchNormAttrs, MergeConvTransposeBN(groups=2)
    ),
    "merge_grouped_conv_transpose_bn_bias": cast(
        ModuleWithBatchNormAttrs, MergeConvTransposeBN(groups=2, bias=True)
    ),
    "merge_grouped_conv_transpose_bn_no_affine": cast(
        ModuleWithBatchNormAttrs, MergeConvTransposeBN(groups=2, affine=False)
    ),
    "merge_grouped_conv_transpose_bn_equal_channels": cast(
        ModuleWithBatchNormAttrs,
        MergeConvTransposeBN(groups=2, in_channels=4, out_channels=4),
    ),
    "merge_multiple_users_bn_affine": cast(
        ModuleWithBatchNormAttrs, MergeMultipleUsersBN(True)
    ),
}


@common.parametrize("module", modules)
def test_fuse_batch_norm2d_tosa_FP(module: ModuleWithBatchNormAttrs) -> None:
    """Test various cases where the batchnorm should either be fused with a
    previous conv, or converted to a new conv.
    """
    nn_module = cast(torch.nn.Module, module)
    pipeline = PassPipeline[input_t](
        nn_module,
        module.get_inputs(),
        quantize=False,
        ops_before_pass=module.ops_before_pass,
        ops_after_pass=module.ops_after_pass,
        passes_with_exported_program=[FuseBatchNorm2dPass],
    )
    pipeline.run()


def test_fuse_batch_norm2d_tosa_FP_bf16_skips_fusion() -> None:
    module = cast(ModuleWithBatchNormAttrs, MergeOneOfTwoBNBf16(True))
    nn_module = cast(torch.nn.Module, module)
    pipeline = PassPipeline[input_t](
        nn_module,
        module.get_inputs(),
        quantize=False,
        ops_before_pass=module.ops_before_pass,
        ops_after_pass=module.ops_after_pass,
        passes_with_exported_program=[FuseBatchNorm2dPass],
        tosa_extensions=["bf16"],
    )
    pipeline.run()


def test_fuse_batch_norm2d_tosa_FP_shared_conv() -> None:
    """One Conv2d is called twice and each call feeds its own batch norm, so the
    two folds share a weight but each needs its own fused weight and bias.
    """
    pipeline = TosaPipelineFP[Tuple[torch.Tensor, torch.Tensor]](
        SharedConvTwoBN().eval(),
        (torch.randn(1, 3, 8, 8), torch.randn(1, 3, 8, 8)),
        aten_op=[],
    )
    pipeline.count_tosa_ops({"CONV2D": 2, "MUL": 0, "SUB": 0})
    pipeline.run()


@common.parametrize("shared_conv", {"non_conv_input": False, "shared_conv_input": True})
def test_batch_norm_replacement_conv_preserves_provenance(shared_conv: bool) -> None:
    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.producer = (
                torch.nn.Conv2d(3, 3, kernel_size=1) if shared_conv else torch.nn.ReLU()
            )
            self.batch_norm = torch.nn.BatchNorm2d(3)

        def forward(self, x):
            y = self.producer(x)
            z = self.batch_norm(y)
            return (y, z) if shared_conv else (z,)

    model = Model().eval()
    ep = to_edge(
        torch.export.export(model, (torch.randn(1, 3, 8, 8),)),
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    ).exported_program()
    bn_op = exir_ops.edge.aten._native_batch_norm_legit_no_training.default
    conv_op = exir_ops.edge.aten.convolution.default
    bn_nodes = [node for node in ep.graph.nodes if node.target == bn_op]
    assert len(bn_nodes) == 1
    bn = bn_nodes[0]
    producer = bn.all_input_nodes[0]
    if shared_conv:
        assert producer.target == conv_op
        assert len(producer.users) > 1
    else:
        assert producer.target != conv_op
        assert len(producer.users) == 1

    original_stack = bn.meta.get("nn_module_stack")
    assert original_stack
    assert original_stack != producer.meta.get("nn_module_stack")
    original_source = [("batch_norm.forward", torch.nn.BatchNorm2d)]
    bn.meta["source_fn_stack"] = original_source
    bn.meta["stack_trace"] = "originating BatchNorm stack trace"
    bn.meta["debug_handle"] = 987654321
    producer.meta["debug_handle"] = 987654322

    result = FuseBatchNorm2dPass(ep)(ep.graph_module)
    assert result is not None and result.modified
    nodes = list(result.graph_module.graph.nodes)
    assert not any(node.target == bn_op for node in nodes)
    convs = [node for node in nodes if node.target == conv_op]
    assert len(convs) == (2 if shared_conv else 1)
    replacements = [
        node for node in convs if node.all_input_nodes[0].op == "call_function"
    ]
    assert len(replacements) == 1
    replacement = replacements[0]
    assert replacement.meta.get("nn_module_stack") == original_stack
    assert replacement.meta.get("source_fn_stack") == original_source
    assert "originating BatchNorm stack trace" in replacement.meta.get(
        "stack_trace", ""
    )
    assert replacement.meta.get("debug_handle") == 987654321
    assert replacement.all_input_nodes[0].meta.get("debug_handle") == 987654322
    assert isinstance(replacement.meta.get("val"), torch.Tensor)
    assert tuple(replacement.meta["val"].shape) == (1, 3, 8, 8)


def test_fused_batch_norm_merges_conv_and_batch_norm_handles() -> None:
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, 1), torch.nn.BatchNorm2d(4)
    ).eval()
    ep = to_edge(
        torch.export.export(model, (torch.randn(1, 3, 8, 8),)),
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    ).exported_program()
    conv_op = exir_ops.edge.aten.convolution.default
    bn_op = exir_ops.edge.aten._native_batch_norm_legit_no_training.default
    (conv,) = ep.graph.find_nodes(op="call_function", target=conv_op)
    (bn,) = ep.graph.find_nodes(op="call_function", target=bn_op)
    conv.meta[SOURCE_HANDLES] = (2,)
    bn.meta[SOURCE_HANDLES] = (5,)
    result = FuseBatchNorm2dPass(ep).call(ep.graph_module)
    assert result.modified
    (fused,) = result.graph_module.graph.find_nodes(op="call_function", target=conv_op)
    assert fused.meta[SOURCE_HANDLES] == (2, 5)
