# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
from unittest.mock import patch

import executorch.backends.arm.tosa.dialect  # noqa: F401
import pytest
import torch
from executorch.backends.arm._passes.fuse_conv_padding_pass import FuseConvPaddingPass
from executorch.backends.arm._passes.quant_args import QuantArgs
from executorch.backends.arm.test.tester.test_pipeline import (
    TosaPipelineFP,
    TosaPipelineINT,
)
from executorch.backends.arm.tosa.mapping import TosaSpecialDtype
from executorch.exir.dialects._ops import ops as exir_ops
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv


def _graph(pattern, depthwise, zero_point=79, existing=(0, 0, 0, 0), shared=False):
    tosa = exir_ops.backend.tosa
    graph = torch.fx.Graph()
    source_shape = [1, 5, 6, 2] if pattern == "direct" else [1, 2, 5, 6]
    if pattern == "reshape":
        source_shape[1] = 1
    padding = (
        [0, 0, 1, 2, 2, 1, 0, 0] if pattern == "direct" else [0, 0, 0, 0, 1, 2, 2, 1]
    )
    padded_shape = [
        s + sum(padding[2 * i : 2 * i + 2]) for i, s in enumerate(source_shape)
    ]
    channels = source_shape[-1] if pattern == "direct" else source_shape[1]
    weight_shape = [4, 4, channels, 2] if depthwise else [3, 4, 4, channels]
    source = graph.placeholder("x")
    source.meta["val"] = torch.zeros(source_shape, dtype=torch.int8)
    weight = graph.placeholder("weight")
    weight.meta["val"] = torch.ones(weight_shape, dtype=torch.int8)
    bias = graph.placeholder("bias")
    bias.meta["val"] = torch.zeros(channels * 2 if depthwise else 3, dtype=torch.int32)
    shape = graph.call_function(tosa.CONST_SHAPE.default, (padding,))
    shape.meta = {"val": padding, TosaSpecialDtype.meta_key(): TosaSpecialDtype.SHAPE}
    value = graph.call_function(tosa.CONST.default, ([zero_point], [1], torch.int8))
    value.meta["val"] = torch.tensor([zero_point], dtype=torch.int8)
    pad = graph.call_function(tosa.PAD.default, (source, shape, value))
    pad.meta["val"] = torch.zeros(padded_shape, dtype=torch.int8)
    transform = pad
    if pattern == "transpose":
        transform = graph.call_function(tosa.TRANSPOSE.default, (pad, [0, 2, 3, 1]))
    elif pattern == "reshape":
        output_shape = [1, 8, 9, 1]
        reshape_shape = graph.call_function(tosa.CONST_SHAPE.default, (output_shape,))
        reshape_shape.meta = {
            "val": output_shape,
            TosaSpecialDtype.meta_key(): TosaSpecialDtype.SHAPE,
        }
        transform = graph.call_function(tosa.RESHAPE.default, (pad, reshape_shape))
    transform.meta["val"] = torch.zeros([1, 8, 9, channels], dtype=torch.int8)
    target = tosa.DEPTHWISE_CONV2D.default if depthwise else tosa.CONV2D.default
    conv = graph.call_function(
        target,
        (transform, weight, bias, list(existing), [1, 1], [1, 1], zero_point, 0),
        {"acc_type": "INT32"},
    )
    conv.meta["val"] = torch.zeros(
        [1, 5 + sum(existing[:2]), 6 + sum(existing[2:]), bias.meta["val"].numel()],
        dtype=torch.int32,
    )
    conv.meta["input_qparams"] = {0: QuantArgs(1.0, zero_point, -128, 127, torch.int8)}
    graph.output((conv, pad, transform) if shared else (conv,))
    return torch.fx.GraphModule({}, graph), source, pad, transform, conv


@pytest.mark.parametrize("missing", ["convolution", "pad"])
def test_skips_incomplete_pattern(missing):
    """Skip the pass when either required operator is absent."""
    gm, source, pad, _, conv = _graph("direct", False)
    if missing == "convolution":
        gm.graph.output_node().args = ((pad,),)
    else:
        conv.update_arg(0, source)
    gm.graph.eliminate_dead_code()
    gm.recompile()

    fusion = FuseConvPaddingPass()
    with patch.object(fusion, "call", wraps=fusion.call) as call:
        result = fusion(gm)
        call.assert_not_called()
    assert result is not None and not result.modified
    assert result.graph_module is gm


@pytest.mark.parametrize("pattern", ["direct", "transpose", "reshape"])
@pytest.mark.parametrize("depthwise", [False, True])
@pytest.mark.parametrize("zero_point", [-8, 79])
@pytest.mark.parametrize("existing", [(0, 0, 0, 0), (1, 1, 1, 1)])
@pytest.mark.parametrize("shared", [False, True])
def test_fuses_padding(pattern, depthwise, zero_point, existing, shared):
    """Preserve shapes, quantization, and shared users while folding padding."""
    gm, source, pad, transform, conv = _graph(
        pattern, depthwise, zero_point, existing, shared
    )
    old_attributes = conv.args[4:]
    old_shape = list(conv.meta["val"].shape)
    old_qparams = copy.deepcopy(conv.meta["input_qparams"])
    result = FuseConvPaddingPass()(gm)
    assert result is not None and result.modified
    assert list(conv.args[3]) == [a + b for a, b in zip(existing, [1, 2, 2, 1])]
    assert conv.args[4:] == old_attributes
    assert list(conv.meta["val"].shape) == old_shape
    assert conv.meta["input_qparams"] == old_qparams
    if pattern == "direct":
        assert conv.args[0] is source
    else:
        replacement = conv.args[0]
        assert replacement is not transform and replacement.args[0] is source
        assert list(replacement.meta["val"].shape) == [
            1,
            5,
            6,
            1 if pattern == "reshape" else 2,
        ]
        if pattern == "reshape":
            assert list(replacement.args[1].args[0]) == [1, 5, 6, 1]
        else:
            assert list(replacement.args[1]) == [0, 2, 3, 1]
    assert (pad in gm.graph.nodes) == shared
    if shared:
        assert pad.args[0] is source
        assert tuple(
            next(n for n in gm.graph.nodes if n.op == "output").args[0][1:]
        ) == (pad, transform)
    assert not FuseConvPaddingPass().call(gm).modified


@pytest.mark.parametrize("pattern", ["transpose", "reshape"])
@pytest.mark.parametrize("depthwise", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_reuse_unpadded_transform(pattern, depthwise, mixed):
    """Share one unpadded transform across all eligible convolutions."""
    paddings = [[1, 1, 1, 1], [2, 0, 1, 1], [1, 1, 0, 2], [2, 0, 0, 2]]
    if mixed:
        # The combined bottom padding would span the entire kernel.
        paddings[-1] = [0, 2, 0, 2]
    gm, source, pad, transform, conv = _graph(pattern, depthwise, existing=paddings[0])
    graph = gm.graph
    output = graph.output_node()
    convs = [conv]
    with graph.inserting_before(output):
        for padding in paddings[1:]:
            branch = graph.node_copy(conv)
            branch.update_arg(3, padding)
            convs.append(branch)
    output.args = (tuple(convs),)

    assert FuseConvPaddingPass().call(gm).modified
    replacement = conv.args[0]
    assert replacement.target == transform.target
    assert replacement.args[0] is source
    eligible = convs[:-1] if mixed else convs
    for branch, padding in zip(eligible, paddings):
        assert branch.args[0] is replacement
        assert branch.args[3] == [a + b for a, b in zip(padding, [1, 2, 2, 1])]
    assert (pad in graph.nodes) == mixed
    assert (transform in graph.nodes) == mixed
    if mixed:
        assert convs[-1].args[0] is transform
        assert convs[-1].args[3] == paddings[-1]
        assert transform.args[0] is pad


@pytest.mark.parametrize("pattern", ["transpose", "reshape"])
@pytest.mark.parametrize("depthwise_first", [False, True])
def test_mixed_convolutions_share_transform(pattern, depthwise_first):
    """Reuse one unpadded transform in either convolution order."""
    gm, source, pad, transform, first = _graph(pattern, depthwise_first)
    _, _, _, other_transform, other = _graph(pattern, not depthwise_first)
    graph = gm.graph
    inputs = {other_transform: transform}
    with graph.inserting_before(pad):
        for arg in other.args[1:3]:
            inputs[arg] = graph.placeholder(f"other_{arg.name}")
            inputs[arg].meta = arg.meta.copy()
    output = graph.output_node()
    with graph.inserting_before(output):
        second = graph.node_copy(other, inputs.__getitem__)
    output.args = ((first, second),)
    gm.recompile()

    result = FuseConvPaddingPass()(gm)
    assert result is not None and result.modified
    graph.lint()
    (replacement,) = graph.find_nodes(op="call_function", target=transform.target)
    assert replacement.args[0] is source
    for conv in (first, second):
        assert conv.args[0] is replacement
        assert conv.args[3] == [1, 2, 2, 1]


def test_transpose_swaps_spatial_axes():
    """Follow the permutation when height and width change places."""
    gm, source, pad, transform, conv = _graph("transpose", False)
    transform.args = (pad,)
    transform.kwargs = {"perms": [0, 3, 2, 1]}
    transform.meta["val"] = torch.zeros([1, 9, 8, 2], dtype=torch.int8)
    conv.meta["val"] = torch.zeros([1, 6, 5, 3], dtype=torch.int32)

    assert FuseConvPaddingPass().call(gm).modified
    assert conv.args[3] == [2, 1, 1, 2]
    assert conv.args[0].args == (source,)
    assert conv.args[0].kwargs == transform.kwargs
    assert list(conv.args[0].meta["val"].shape) == [1, 6, 5, 2]


@pytest.mark.parametrize(
    "reason",
    [
        "value",
        "input_zero_point",
        "dynamic_padding",
        "negative",
        "large_halo",
        "nonspatial",
        "reshape_merge",
        "reshape_dynamic",
    ],
)
def test_rejects_unsupported_padding(reason):
    """Leave graphs unchanged when fusion cannot preserve their semantics."""
    pattern = "reshape" if reason.startswith("reshape") else "direct"
    gm, source, pad, transform, conv = _graph(pattern, False)
    if reason == "value":
        pad.args[2].args = ([78], [1], torch.int8)
    elif reason == "input_zero_point":
        conv.update_arg(6, 78)
    elif reason == "dynamic_padding":
        pad.args = (source, source, pad.args[2])
    elif reason == "negative":
        pad.args[1].args = ([0, 0, -1, 2, 2, 1, 0, 0],)
    elif reason == "large_halo":
        conv.update_arg(3, [3, 0, 0, 0])
    elif reason == "nonspatial":
        pad.args[1].args = ([1, 0, 1, 2, 2, 1, 0, 0],)
        pad.meta["val"] = torch.zeros([2, 8, 9, 2], dtype=torch.int8)
    elif reason == "reshape_merge":
        transform.args[1].args = ([1, 4, 18, 1],)
        transform.meta["val"] = torch.zeros([1, 4, 18, 1], dtype=torch.int8)
    else:
        transform.args = (pad, source)
    before = str(gm.graph)
    assert not FuseConvPaddingPass().call(gm).modified
    assert str(gm.graph) == before


class PaddedConv(torch.nn.Module):
    """Exercise asymmetric spatial padding before a convolution."""

    def __init__(self, channels, depthwise, stride, dilation, padding):
        super().__init__()
        self.conv = torch.nn.Conv2d(
            channels,
            channels * 2,
            4,
            stride=stride,
            dilation=dilation,
            padding=padding,
            groups=channels if depthwise else 1,
        )

    def forward(self, x):
        """Apply asymmetric padding and the convolution."""
        return self.conv(torch.nn.functional.pad(x, (2, 1, 1, 2)))


def test_rejects_symbolic_input_shape():
    """Reject dynamic dimensions without specializing their values."""
    gm, source, _, _, _ = _graph("direct", False)
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        source.meta["val"] = torch.empty(
            1, shape_env.create_unbacked_symint(), 6, 2, dtype=torch.int8
        )
    before = str(gm.graph)
    assert not FuseConvPaddingPass().call(gm).modified
    assert str(gm.graph) == before


@pytest.mark.parametrize(
    "dtype,zero_point,pad_value,expected",
    [
        (torch.int16, 79, 79, True),
        (torch.int16, 79, 0, False),
        (torch.float32, 0, 0.0, True),
        (torch.float32, 0, 1.0, False),
    ],
)
def test_padding_value_matches_real_zero(dtype, zero_point, pad_value, expected):
    """Require padding to encode real zero in the input dtype."""
    gm, source, pad, _, conv = _graph("direct", False, zero_point)
    source.meta["val"] = source.meta["val"].to(dtype)
    pad.meta["val"] = pad.meta["val"].to(dtype)
    pad.args[2].args = ([pad_value], [1], dtype)
    conv.meta["input_qparams"] = (
        {0: QuantArgs(1.0, zero_point, -32768, 32767, dtype)}
        if dtype == torch.int16
        else {}
    )
    assert FuseConvPaddingPass().call(gm).modified == expected


@pytest.mark.parametrize(
    "channels,depthwise", [(3, False), (3, True), (1, False), (1, True)]
)
@pytest.mark.parametrize("pipeline_type", [TosaPipelineFP, TosaPipelineINT])
@pytest.mark.parametrize("stride,dilation,padding", [(1, 1, 0), (2, 2, 1)])
def test_padding_tosa_reference_pipeline(
    channels, depthwise, pipeline_type, stride, dilation, padding
):
    """Compare lowered floating and quantized convolutions with PyTorch."""
    pipeline = pipeline_type(
        PaddedConv(channels, depthwise, stride, dilation, padding).eval(),
        (torch.randn(1, channels, 5, 6),),
        aten_op="torch.ops.aten.conv2d.default",
    )
    pipeline.pop_stage("to_executorch")
    conv_op = "DEPTHWISE_CONV2D" if depthwise or channels == 1 else "CONV2D"
    pipeline.count_tosa_ops({"PAD": 0, conv_op: 1})
    pipeline.run()
