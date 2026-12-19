# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from executorch.backends.cortex_m.edge_compile_config import (
    cortex_m_edge_compile_config,
)
from executorch.backends.cortex_m.passes.cortex_m_pass_manager import CortexMPassManager
from executorch.backends.cortex_m.passes.decompose_hardswish_pass import (
    DecomposeHardswishPass,
)
from executorch.backends.cortex_m.quantizer.quantizer import CortexMQuantizer
from executorch.backends.cortex_m.target_config import CortexM, CortexMTargetConfig
from executorch.exir import memory, to_edge, to_edge_transform_and_lower
from executorch.exir._serialize._program import deserialize_pte_binary
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e


def _quantize(model, inputs, use_explicit_layout=False, quantizer=None):
    if quantizer is None:
        quantizer = CortexMQuantizer(use_explicit_layout=use_explicit_layout)
    prepared = prepare_pt2e(
        torch.export.export(model.eval(), inputs).module(),
        quantizer,
    )
    with torch.no_grad():
        prepared(*inputs)
    quantized = convert_pt2e(prepared)
    expected = quantized(*inputs)
    output_scale = [
        node.args[1]
        for node in quantized.graph.nodes
        if node.target == torch.ops.quantized_decomposed.dequantize_per_tensor.default
    ][-1]
    return torch.export.export(quantized, inputs), expected, output_scale


def _count(program, target):
    return sum(
        node.op == "call_function" and node.target == target
        for node in program.graph.nodes
    )


def _run_cortex_m_passes(exported, final_pass, use_explicit_layout=False):
    pass_list = (
        CortexMPassManager.explicit_layout_pass_list
        if use_explicit_layout
        else CortexMPassManager.legacy_pass_list
    )
    edge = to_edge(exported, compile_config=cortex_m_edge_compile_config())
    pass_idx = pass_list.index(final_pass)
    return CortexMPassManager(
        edge.exported_program(),
        passes=pass_list[: pass_idx + 1],
    ).transform()


@pytest.mark.parametrize("use_explicit_layout", [False, True])
def test_positive_hardswish_uses_lut(use_explicit_layout):
    inputs = (torch.linspace(0, 1, 256),)
    exported, expected, scale = _quantize(
        torch.nn.Hardswish(), inputs, use_explicit_layout
    )
    lowered = to_edge(
        exported, compile_config=cortex_m_edge_compile_config()
    ).transform(CortexMPassManager(use_explicit_layout=use_explicit_layout))
    program = lowered.exported_program()
    assert _count(program, exir_ops.edge.cortex_m.quantized_activation.default) == 1
    assert _count(program, exir_ops.edge.cortex_m.quantized_mul.default) == 0
    torch.testing.assert_close(program.module()(*inputs), expected, rtol=0, atol=scale)


@pytest.mark.parametrize("use_explicit_layout", [False, True])
@pytest.mark.parametrize("entry_point", ["transform", "combined", "legacy"])
def test_lowers_and_serializes(entry_point, use_explicit_layout):
    model = torch.nn.Conv2d(3, 4, 3, padding=1)
    inputs = (torch.randn(1, 3, 8, 8),)
    if not use_explicit_layout:
        model = model.to(memory_format=torch.channels_last)
        inputs = (inputs[0].to(memory_format=torch.channels_last),)
    exported, expected, output_scale = _quantize(model, inputs, use_explicit_layout)
    config = cortex_m_edge_compile_config()
    manager = CortexMPassManager(use_explicit_layout=use_explicit_layout)

    if entry_point == "combined":
        lowered = to_edge_transform_and_lower(
            exported, compile_config=config, transform_passes=manager
        )
    else:
        lowered = to_edge(exported, compile_config=config)
        if entry_point == "transform":
            lowered = lowered.transform(manager)
        else:
            manager = CortexMPassManager(
                lowered.exported_program(), use_explicit_layout=use_explicit_layout
            )
            lowered._edge_programs["forward"] = manager.transform()

    program = lowered.exported_program()
    program.validate()
    conv = (
        exir_ops.edge.cortex_m.quantized_conv2d_packed_nhwc.default
        if use_explicit_layout
        else exir_ops.edge.cortex_m.quantized_conv2d_packed.default
    )
    assert sum(node.target == conv for node in program.graph.nodes) == 1
    assert all(node.op != "get_attr" for node in program.graph.nodes)
    torch.testing.assert_close(
        program.module()(*inputs), expected, rtol=0, atol=2 * output_scale
    )
    serialized = deserialize_pte_binary(lowered.to_executorch().buffer).program
    assert serialized.execution_plan[0].name == "forward"
    assert not serialized.execution_plan[0].delegates


def test_transform_uses_each_method_program():
    inputs = {
        "forward": (torch.randn(2, 4),),
        "other": (torch.randn(1, 8),),
    }
    models = {
        "forward": torch.nn.Linear(4, 3),
        "other": torch.nn.Linear(8, 2),
    }
    programs = {}
    expected = {}
    output_scales = {}
    for name, model in models.items():
        programs[name], expected[name], output_scales[name] = _quantize(
            model, inputs[name]
        )
    edge = to_edge(
        programs,
        compile_config=cortex_m_edge_compile_config(),
        constant_methods={"version": 17},
    )
    # A legacy bound program must not override the method supplied by transform().
    manager = CortexMPassManager(
        edge.exported_program(), target_config=CortexMTargetConfig(cpu=CortexM.M33)
    )
    lowered = edge.transform(manager)
    assert lowered.methods == {"forward", "other"}
    assert lowered.config_methods == {"version"}
    for name in models:
        program = lowered.exported_program(name)
        program.validate()
        [linear] = [
            node
            for node in program.graph.nodes
            if node.target == exir_ops.edge.cortex_m.quantized_linear.default
        ]
        assert linear.args[3] is None  # The M33 does not use the MVE kernel sum.
        torch.testing.assert_close(
            program.module()(*inputs[name]),
            expected[name],
            rtol=0,
            atol=2 * output_scales[name],
        )
    serialized = deserialize_pte_binary(lowered.to_executorch().buffer).program
    assert {plan.name for plan in serialized.execution_plan} == {
        "forward",
        "other",
        "version",
    }


@pytest.mark.parametrize("use_explicit_layout", [False, True])
def test_unquantized_hardswish_skips_decomposition(use_explicit_layout):
    class StandaloneHardswish(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.hardswish(x)

    inputs = (torch.randn(2, 3, 4, 5),)
    quantizer = CortexMQuantizer(
        use_explicit_layout=use_explicit_layout
    ).set_node_target(torch.ops.aten.hardswish.default, None)
    exported, expected, _ = _quantize(
        StandaloneHardswish(),
        inputs,
        use_explicit_layout,
        quantizer=quantizer,
    )
    program = _run_cortex_m_passes(
        exported, DecomposeHardswishPass, use_explicit_layout=use_explicit_layout
    )
    program.validate()

    assert _count(program, exir_ops.edge.aten.hardswish.default) == 1
    assert _count(program, exir_ops.edge.aten.minimum.default) == 0
    assert _count(program, exir_ops.edge.aten.mul.Tensor) == 0
    torch.testing.assert_close(program.module()(*inputs), expected)


def test_empty_pass_list_reports_no_change():
    inputs = (torch.tensor([-1.0, 2.0]),)
    edge = to_edge(torch.export.export(torch.nn.ReLU(), inputs))
    program = edge.exported_program()
    manager = CortexMPassManager(passes=[])
    assert not manager(program).modified
    assert edge.transform(manager).exported_program() is program
    assert CortexMPassManager(program, passes=[]).transform() is program
    with pytest.raises(ValueError, match="needs a real ExportedProgram"):
        manager.transform()


def test_empty_pass_list_preserves_unlifted_constants():
    class AddConstant(ExportPass):
        def call_operator(self, op, args, kwargs, meta):
            result = super().call_operator(op, args, kwargs, meta)
            return super().call_operator(
                exir_ops.edge.aten.add.Tensor,
                (result, torch.tensor([2.0])),
                {},
                meta,
            )

    inputs = (torch.tensor([-1.0, 2.0]),)
    edge = to_edge(torch.export.export(torch.nn.ReLU(), inputs))
    program = edge.transform([AddConstant()]).exported_program()
    assert any(node.op == "get_attr" for node in program.graph.nodes)

    result = CortexMPassManager(passes=[])(program)
    assert not result.modified
    assert result.exported_program.graph is program.graph
    assert result.exported_program.graph_signature is program.graph_signature
    program.validate()
    assert any(node.op == "get_attr" for node in program.graph.nodes)
    assert not program.graph_signature.buffers
    torch.testing.assert_close(program.module()(*inputs), torch.tensor([2.0, 4.0]))


@pytest.mark.parametrize(
    "channels_last,use_explicit_layout",
    [(False, False), (True, False), (False, True)],
)
def test_flatten_preserves_patch_tokens(channels_last, use_explicit_layout):
    class PatchTokens(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, 2, stride=2)

        def forward(self, x):
            return self.conv(x).flatten(2).transpose(1, 2)

    torch.manual_seed(0)
    model = PatchTokens().eval()
    inputs = (torch.randn(1, 3, 6, 6),)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
        inputs = (inputs[0].to(memory_format=torch.channels_last),)
    exported, expected, scale = _quantize(model, inputs, use_explicit_layout)
    edge = to_edge_transform_and_lower(
        exported,
        compile_config=cortex_m_edge_compile_config(),
        transform_passes=CortexMPassManager(use_explicit_layout=use_explicit_layout),
    )
    torch.testing.assert_close(
        edge.exported_program().module()(*inputs), expected, rtol=0, atol=2 * scale
    )
    program = edge.to_executorch().exported_program()
    views = [node for node in program.graph.nodes if node.target == memory.view]
    view_copies = [
        node
        for node in program.graph.nodes
        if node.target == torch.ops.aten.view_copy.out
    ]
    assert views or view_copies
    for node in views:
        assert (
            node.args[0].meta["val"].is_contiguous()
        ), "Runtime views must not alias channels-last storage as NCHW"
    if use_explicit_layout:
        assert not any(
            node.target == torch.ops.dim_order_ops._to_dim_order_copy.out
            for node in program.graph.nodes
        )


@pytest.mark.parametrize("use_explicit_layout", [False, True])
@pytest.mark.parametrize("ceil_mode,output_size", [(False, 2), (True, 3)])
def test_avg_pool2d_ceil_mode_output_shape(use_explicit_layout, ceil_mode, output_size):
    model = torch.nn.AvgPool2d(2, stride=2, ceil_mode=ceil_mode)
    inputs = (torch.arange(50, dtype=torch.float32).reshape(1, 2, 5, 5),)
    if not use_explicit_layout:
        model = model.to(memory_format=torch.channels_last)
        inputs = (inputs[0].to(memory_format=torch.channels_last),)
    exported, expected, scale = _quantize(model, inputs, use_explicit_layout)
    edge = to_edge_transform_and_lower(
        exported,
        compile_config=cortex_m_edge_compile_config(),
        transform_passes=CortexMPassManager(use_explicit_layout=use_explicit_layout),
    )
    target = (
        exir_ops.edge.cortex_m.quantized_avg_pool2d_nhwc.default
        if use_explicit_layout
        else exir_ops.edge.cortex_m.quantized_avg_pool2d.default
    )
    program = edge.exported_program()
    [pool] = [node for node in program.graph.nodes if node.target == target]
    shape = (
        (1, output_size, output_size, 2)
        if use_explicit_layout
        else (1, 2, output_size, output_size)
    )
    assert tuple(pool.meta["val"].shape) == shape
    torch.testing.assert_close(
        program.module()(*inputs), expected, rtol=0, atol=2 * scale
    )


@pytest.mark.parametrize("use_explicit_layout", [False, True])
def test_avg_pool2d_count_include_pad_ceil_uses_asymmetric_padding(
    use_explicit_layout,
):
    model = torch.nn.AvgPool2d(
        4, stride=3, padding=2, ceil_mode=True, count_include_pad=True
    )
    inputs = (torch.arange(70, dtype=torch.float32).reshape(1, 2, 7, 5),)
    if not use_explicit_layout:
        model = model.to(memory_format=torch.channels_last)
        inputs = (inputs[0].to(memory_format=torch.channels_last),)
    exported, expected, scale = _quantize(model, inputs, use_explicit_layout)
    edge = to_edge_transform_and_lower(
        exported,
        compile_config=cortex_m_edge_compile_config(),
        transform_passes=CortexMPassManager(use_explicit_layout=use_explicit_layout),
    )
    target = (
        exir_ops.edge.cortex_m.quantized_avg_pool2d_nhwc.default
        if use_explicit_layout
        else exir_ops.edge.cortex_m.quantized_avg_pool2d.default
    )
    program = edge.exported_program()
    [pad] = [
        node
        for node in program.graph.nodes
        if node.target == exir_ops.edge.cortex_m.pad.default
    ]
    [pool] = [node for node in program.graph.nodes if node.target == target]
    assert pad.args[1] == [0, 2, 2, 0]
    assert pad.args[2] == [0, 1, 2, 0]
    if use_explicit_layout:
        assert tuple(pool.meta["val"].shape) == (1, 3, 3, 2)
    else:
        assert tuple(pool.meta["val"].shape) == (1, 2, 3, 3)
    assert pool.args[3] == [0, 0]
    assert pool.args[4] is True
    torch.testing.assert_close(
        program.module()(*inputs), expected, rtol=0, atol=2 * scale
    )
