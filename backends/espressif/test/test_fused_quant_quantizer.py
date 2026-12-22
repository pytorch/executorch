# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import math
import operator
from dataclasses import replace

import pytest
import torch
from executorch.backends.espressif.lowering import get_esp_fused_quant_recipe
from executorch.backends.espressif.quantizer import get_esp_fused_quant_quantizer
from executorch.backends.espressif.test.tester import EspTester
from executorch.backends.transforms.fused_quant.graph_utils import get_qparams_from_node
from executorch.backends.transforms.permute_pass_utils import get_arg
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    get_symmetric_quantization_config,
)
from executorch.exir._serialize._program import deserialize_pte_binary
from executorch.export import export
from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e
from torchao.quantization.pt2e.quantizer import (
    FixedQParamsQuantizationSpec,
    QuantizationAnnotation,
    QuantizationSpec,
    SharedQuantizationSpec,
)
from torchao.quantization.pt2e.quantizer.quantizer import Q_ANNOTATION_KEY


@pytest.fixture
def linear():
    model = torch.nn.Linear(2, 3).eval()
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.2, -0.1], [0.03, 0.05], [-0.4, 0.1]]))
        model.bias.copy_(torch.tensor([0.125, -0.3, 0.6]))
    return model


def _quantize(model, inputs):
    program = EspTester(model, inputs).export_fused_quant().get_artifact()
    interpreter = torch.fx.Interpreter(program.module(), garbage_collect_values=False)
    interpreter.run(*inputs)
    return interpreter


@pytest.mark.parametrize(
    "owner",
    [
        torch.ops.aten.cat.default,
        torch.ops.aten.slice.Tensor,
        torch.ops.aten.copy_.default,
    ],
    ids=["concat", "update", "mutation"],
)
def test_state_updates_preserve_existing_annotations(owner):
    class History(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("state", torch.zeros(2))

        def forward(self, frame):
            window = torch.cat((self.state, frame))
            self.state.copy_(window[1:])
            return window

    module = torch.export.export(History(), (torch.ones(1),)).module()
    (node,) = module.graph.find_nodes(op="call_function", target=owner)
    annotation = QuantizationAnnotation()
    node.meta[Q_ANNOTATION_KEY] = annotation
    get_esp_fused_quant_quantizer().annotate(module)
    assert node.meta[Q_ANNOTATION_KEY] is annotation
    assert annotation.input_qspec_map == {}
    assert annotation.output_qspec is None
    assert all(
        Q_ANNOTATION_KEY not in other.meta
        for other in module.graph.nodes
        if other is not node
    )


def test_stateless_cat_is_unannotated():
    class Concat(torch.nn.Module):
        def forward(self, x, y):
            return torch.cat((x, y))

    module = torch.export.export(Concat(), (torch.ones(2), torch.ones(2))).module()
    get_esp_fused_quant_quantizer().annotate(module)
    (cat,) = module.graph.find_nodes(
        op="call_function", target=torch.ops.aten.cat.default
    )
    assert Q_ANNOTATION_KEY not in cat.meta


@torch.no_grad()
def test_state_updates_preserve_integer_writes():
    class IntegerState(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("state", torch.zeros(2, dtype=torch.int64))

        def forward(self, frame):
            before = self.state.clone()
            self.state.copy_(torch.cat((frame, frame))[:2])
            return before

    model = IntegerState()
    inputs = (torch.tensor([1.01, 100.0]),)
    module = torch.export.export(model, inputs).module()
    get_esp_fused_quant_quantizer().annotate(module)
    (cat,) = module.graph.find_nodes(
        op="call_function", target=torch.ops.aten.cat.default
    )
    assert Q_ANNOTATION_KEY not in cat.meta
    quantized = (
        EspTester(copy.deepcopy(model), inputs)
        .export_fused_quant()
        .get_artifact()
        .module()
    )
    for _ in range(3):
        torch.testing.assert_close(quantized(*inputs), model(*inputs), atol=0, rtol=0)
        torch.testing.assert_close(quantized.state, model.state, atol=0, rtol=0)


@pytest.mark.parametrize("update", ["concat", "shift_register", "producer"])
@torch.no_grad()
def test_state_write_patterns(update):
    class State(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("state", torch.zeros(4))

        def forward(self, frame):
            previous = self.state.relu()
            if update == "concat":
                value = torch.cat((frame, frame))
            elif update == "shift_register":
                value = torch.cat((self.state[2:], frame))
            else:
                value = (frame * frame).flatten()
            self.state.copy_(value)
            return previous

    model = State()
    frame = (
        torch.tensor([[0.0, 0.25], [0.5, 1.0]])
        if update == "producer"
        else torch.tensor([0.0, 1.0])
    )
    samples = [(frame,), (frame.flip(-1),), (torch.zeros_like(frame),)]
    program = (
        EspTester(copy.deepcopy(model), (frame,), calibration_samples=samples)
        .export_fused_quant()
        .get_artifact()
    )
    quantized = program.module()
    assert quantized.state.dtype == (
        torch.float32 if update == "shift_register" else torch.int8
    )
    output = next(node for node in program.graph.nodes if node.op == "output")
    dequantize = output.args[0][-1]
    assert (
        dequantize.target
        == torch.ops.quantized_decomposed.dequantize_per_tensor.default
    )
    assert torch.all(
        quantized.state == (0 if update == "shift_register" else dequantize.args[2])
    )
    for sample in samples:
        torch.testing.assert_close(
            quantized(*sample), model(*sample), atol=dequantize.args[1], rtol=0
        )


@torch.no_grad()
def test_state_updates_preserve_per_channel_owner_through_transpose():
    class History(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("state", torch.zeros(2, 3))

        def forward(self, frame):
            value = frame.relu()
            self.state.copy_(value.t())
            return value

    inputs = (torch.arange(6.0).reshape(3, 2),)
    module = torch.export.export(History(), inputs).module()
    (relu,) = module.graph.find_nodes(
        op="call_function", target=torch.ops.aten.relu.default
    )
    relu.meta[Q_ANNOTATION_KEY] = QuantizationAnnotation(
        output_qspec=get_symmetric_quantization_config(is_per_channel=True).weight,
        _annotated=True,
    )
    prepared = prepare_pt2e(module, get_esp_fused_quant_quantizer())
    torch.testing.assert_close(prepared(*inputs), inputs[0].relu())
    torch.testing.assert_close(prepared.state, inputs[0].relu().t())


@pytest.mark.parametrize("softmax_first", [False, True])
@torch.no_grad()
def test_state_cat_observes_values_outside_fixed_producer_grid(softmax_first):
    class History(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("state", torch.tensor([-5.0, 5.0]))

        def forward(self, frame):
            value = torch.softmax(frame, dim=-1).flatten()
            inputs = (value, self.state) if softmax_first else (self.state, value)
            window = torch.cat(inputs)
            self.state.copy_(window[1:])
            return window

    model = History()
    inputs = (torch.ones(1, 1),)
    quantized = (
        EspTester(copy.deepcopy(model), inputs)
        .export_fused_quant()
        .get_artifact()
        .module()
    )
    assert quantized.state.dtype == torch.int8
    for _ in range(3):
        torch.testing.assert_close(
            quantized(*inputs), model(*inputs), atol=10 / 255, rtol=0
        )


@pytest.mark.parametrize(
    "owner", [torch.ops.aten.constant_pad_nd.default, torch.ops.aten.relu.default]
)
def test_pad_preserves_existing_annotations(owner):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.relu(torch.nn.functional.pad(x, (0, 1, 0, 1)))

    module = (
        torch.export.export(Model(), (torch.ones(1, 3, 4, 5),))
        .run_decompositions()
        .module()
    )
    (node,) = module.graph.find_nodes(op="call_function", target=owner)
    qspec = get_symmetric_quantization_config().input_activation
    annotation = QuantizationAnnotation(
        input_qspec_map={node.args[0]: qspec}, output_qspec=qspec
    )
    node.meta[Q_ANNOTATION_KEY] = annotation
    get_esp_fused_quant_quantizer().annotate(module)
    assert node.meta[Q_ANNOTATION_KEY] is annotation
    assert annotation.input_qspec_map == {node.args[0]: qspec}
    assert annotation.output_qspec is qspec
    other_target = (
        torch.ops.aten.relu.default
        if owner == torch.ops.aten.constant_pad_nd.default
        else torch.ops.aten.constant_pad_nd.default
    )
    (other,) = module.graph.find_nodes(op="call_function", target=other_target)
    assert other.meta[Q_ANNOTATION_KEY].output_qspec is not None


@pytest.mark.parametrize(
    "owner", [torch.ops.aten.add.Tensor, torch.ops.aten.relu.default]
)
def test_activation_group_preserves_existing_annotations(owner):
    class Model(torch.nn.Module):
        def forward(self, x, y):
            return torch.relu(x + y)

    module = torch.export.export(Model(), (torch.ones(3), torch.ones(3))).module()
    (node,) = module.graph.find_nodes(op="call_function", target=owner)
    annotation = QuantizationAnnotation()
    node.meta[Q_ANNOTATION_KEY] = annotation
    get_esp_fused_quant_quantizer().annotate(module)
    assert node.meta[Q_ANNOTATION_KEY] is annotation
    assert annotation.input_qspec_map == {}
    assert annotation.output_qspec is None
    other_target = (
        torch.ops.aten.relu.default
        if owner == torch.ops.aten.add.Tensor
        else torch.ops.aten.add.Tensor
    )
    (other,) = module.graph.find_nodes(op="call_function", target=other_target)
    assert other.meta[Q_ANNOTATION_KEY].output_qspec is not None


@pytest.mark.parametrize(
    "owner, source",
    [
        (torch.ops.aten._softmax.default, torch.ops.aten._softmax.default),
        (torch.ops.aten.view.default, torch.ops.aten.view.default),
        (torch.ops.aten.mul.Tensor, None),
    ],
    ids=["softmax", "data_movement", "consumer"],
)
@pytest.mark.parametrize("allow_implicit_sharing", [True, False])
def test_shared_reads_preserve_existing_annotations(
    owner, source, allow_implicit_sharing
):
    class Model(torch.nn.Module):
        def forward(self, x, y):
            return torch.softmax(x, dim=-1).reshape(-1) * y

    module = (
        torch.export.export(Model(), (torch.ones(2, 3), torch.ones(6)))
        .run_decompositions()
        .module()
    )
    (node,) = module.graph.find_nodes(op="call_function", target=owner)
    qspec = get_symmetric_quantization_config().input_activation
    output_qspec = FixedQParamsQuantizationSpec(
        dtype=torch.int8,
        scale=1 / 256,
        zero_point=-128,
        quant_min=-128,
        quant_max=127,
        qscheme=torch.per_tensor_affine,
    )
    annotation = QuantizationAnnotation(
        input_qspec_map={node.args[0]: qspec},
        output_qspec=output_qspec,
        allow_implicit_sharing=allow_implicit_sharing,
        _annotated=True,
    )
    node.meta[Q_ANNOTATION_KEY] = annotation
    get_esp_fused_quant_quantizer().annotate(module)
    assert node.meta[Q_ANNOTATION_KEY] is annotation
    assert annotation.input_qspec_map == {node.args[0]: qspec}
    assert annotation.output_qspec is output_qspec
    assert annotation.allow_implicit_sharing == allow_implicit_sharing
    (mul,) = module.graph.find_nodes(
        op="call_function", target=torch.ops.aten.mul.Tensor
    )
    shared = mul.meta[Q_ANNOTATION_KEY].input_qspec_map[mul.args[0]]
    if source is None:
        assert shared is qspec
    else:
        (source_node,) = module.graph.find_nodes(op="call_function", target=source)
        assert isinstance(shared, SharedQuantizationSpec)
        assert shared.edge_or_node is source_node


@pytest.mark.parametrize(
    "dtype, quant_min, quant_max, shared",
    [
        (torch.int8, -128, 127, True),
        (torch.int8, -127, 127, False),
        (torch.int16, -32768, 32767, False),
    ],
    ids=["compatible", "different_range", "different_dtype"],
)
def test_shared_reads_from_caller_observed_output(dtype, quant_min, quant_max, shared):
    class Model(torch.nn.Module):
        def forward(self, x, y):
            return torch.relu(x).reshape(-1) * y

    module = (
        torch.export.export(Model(), (torch.ones(2, 3), torch.ones(6)))
        .run_decompositions()
        .module()
    )
    (source,) = module.graph.find_nodes(
        op="call_function", target=torch.ops.aten.relu.default
    )
    output_qspec = replace(
        get_symmetric_quantization_config().input_activation,
        dtype=dtype,
        quant_min=quant_min,
        quant_max=quant_max,
    )
    annotation = QuantizationAnnotation(output_qspec=output_qspec, _annotated=True)
    source.meta[Q_ANNOTATION_KEY] = annotation
    get_esp_fused_quant_quantizer().annotate(module)
    assert source.meta[Q_ANNOTATION_KEY] is annotation
    assert annotation.output_qspec is output_qspec

    (mul,) = module.graph.find_nodes(
        op="call_function", target=torch.ops.aten.mul.Tensor
    )
    qspec = mul.meta[Q_ANNOTATION_KEY].input_qspec_map[mul.args[0]]
    if shared:
        assert isinstance(qspec, SharedQuantizationSpec)
        assert qspec.edge_or_node is source
    else:
        assert isinstance(qspec, QuantizationSpec)
        assert qspec.dtype == torch.int8
        assert (qspec.quant_min, qspec.quant_max) == (-128, 127)


@pytest.mark.parametrize(
    "owner",
    [
        torch.ops.aten.split_with_sizes.default,
        operator.getitem,
        torch.ops.aten.avg_pool2d.default,
    ],
    ids=["split", "getitem", "pool"],
)
def test_shared_reads_preserve_annotated_splits_and_pools(owner):
    class Model(torch.nn.Module):
        def forward(self, x, y):
            result = torch.softmax(x, dim=-1).split(4, dim=-1)[0]
            return torch.nn.functional.avg_pool2d(result, 2) * y

    module = (
        torch.export.export(Model(), (torch.ones(1, 4, 2, 8), torch.ones(1, 4, 1, 2)))
        .run_decompositions()
        .module()
    )
    (node,) = module.graph.find_nodes(op="call_function", target=owner)
    qspec = get_symmetric_quantization_config().input_activation
    output_qspec = SharedQuantizationSpec((node.args[0], node))
    annotation = QuantizationAnnotation(
        input_qspec_map={node.args[0]: qspec}, output_qspec=output_qspec
    )
    node.meta[Q_ANNOTATION_KEY] = annotation
    get_esp_fused_quant_quantizer().annotate(module)
    assert node.meta[Q_ANNOTATION_KEY] is annotation
    assert annotation.input_qspec_map == {node.args[0]: qspec}
    assert annotation.output_qspec is output_qspec
    (mul,) = module.graph.find_nodes(
        op="call_function", target=torch.ops.aten.mul.Tensor
    )
    assert isinstance(
        mul.meta[Q_ANNOTATION_KEY].input_qspec_map[mul.args[0]], QuantizationSpec
    )


def test_softmax_sharing_preserves_weight_quantization():
    class Model(torch.nn.Module):
        def forward(self, x, weight):
            return torch.nn.functional.conv2d(x, torch.softmax(weight, dim=-1))

    module = (
        torch.export.export(Model(), (torch.ones(1, 1, 4, 4), torch.ones(3, 1, 2, 2)))
        .run_decompositions()
        .module()
    )
    get_esp_fused_quant_quantizer().annotate(module)
    (conv,) = module.graph.find_nodes(
        op="call_function", target=torch.ops.aten.convolution.default
    )
    weight = get_arg(conv, "weight")
    qspec = conv.meta[Q_ANNOTATION_KEY].input_qspec_map[weight]
    assert isinstance(qspec, QuantizationSpec)
    assert qspec.qscheme == torch.per_channel_symmetric


@pytest.mark.parametrize(
    "activation, target",
    [
        (torch.nn.Sigmoid, torch.ops.fused_quant.sigmoid.default),
        (torch.nn.SiLU, torch.ops.fused_quant.silu.default),
        (torch.nn.Hardswish, torch.ops.fused_quant.hardswish.default),
        (torch.nn.Hardsigmoid, torch.ops.fused_quant.hardsigmoid.default),
    ],
    ids=["sigmoid", "silu", "hardswish", "hardsigmoid"],
)
def test_lut_output_qparams_are_calibrated(activation, target):
    scales = []
    for low, high in [(-16, 16), (-3, -1)]:
        interpreter = _quantize(activation(), (torch.linspace(low, high, 257),))
        (node,) = interpreter.module.graph.find_nodes(op="call_function", target=target)
        params = get_qparams_from_node(node, "out")
        assert params.dtype == torch.int8
        assert (params.quant_min, params.quant_max) == (-128, 127)
        scales.append(interpreter.env[params.scale].item())
        assert interpreter.env[get_arg(node, "inp")].dtype == torch.int8
    assert scales[0] > scales[1]


def _check_bias(interpreter, node, original_bias):
    values = interpreter.env
    inp = get_qparams_from_node(node, "inp")
    weight = get_qparams_from_node(node, "weight")
    bias = get_qparams_from_node(node, "bias")
    scales = values[bias.scale]
    torch.testing.assert_close(
        scales, values[inp.scale] * values[weight.scale].flatten(), atol=0, rtol=0
    )
    assert torch.count_nonzero(values[bias.zero_point]) == 0
    stored = values[get_arg(node, "bias")]
    assert stored.dtype == torch.int32
    expected = torch.round(original_bias / scales).clamp(bias.quant_min, bias.quant_max)
    torch.testing.assert_close(stored, expected.to(torch.int32), atol=0, rtol=0)


def test_linear_bias_uses_softmax_output_scale(linear):
    model = torch.nn.Sequential(torch.nn.Softmax(dim=-1), linear)
    interpreter = _quantize(model, (torch.tensor([[-0.125, 0.25], [0.5, -0.25]]),))
    (node,) = interpreter.module.graph.find_nodes(
        op="call_function", target=torch.ops.fused_quant.linear.default
    )
    params = get_qparams_from_node(node, "inp")
    assert interpreter.env[params.scale].item() == 1 / 256
    assert interpreter.env[params.zero_point].item() == -128
    _check_bias(interpreter, node, linear.bias)


@pytest.mark.parametrize(
    "producer, target",
    [
        ("average", torch.ops.fused_quant.avg_pool2d.default),
        ("maximum", torch.ops.fused_quant.max_pool2d_with_indices.default),
        ("multiply", torch.ops.fused_quant.mul.default),
    ],
)
def test_shared_reads_through_slice_permute_and_flatten(producer, target):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(8, 3)

        def forward(self, x):
            if producer == "average":
                values = torch.nn.functional.avg_pool2d(x, 2)
            elif producer == "maximum":
                values = torch.nn.functional.max_pool2d(x, 2)
            else:
                values = x * x
            return self.linear(values[:, :2].transpose(2, 3).flatten(1))

    if producer == "multiply":
        x = torch.tensor([1.0, 2.0, 4.0, 8.0]).reshape(1, 4, 1, 1)
        x = x.expand(1, 4, 2, 2).contiguous()
    else:
        x = torch.tensor([-20.0, 20.0]).repeat(32).reshape(1, 4, 4, 4)
        x += torch.tensor([-3.0, -1.0, 1.0, 3.0]).reshape(1, 4, 1, 1)
    model = Model().eval()
    interpreter = _quantize(model, (x,))
    (source,) = interpreter.module.graph.find_nodes(op="call_function", target=target)
    (reader,) = interpreter.module.graph.find_nodes(
        op="call_function", target=torch.ops.fused_quant.linear.default
    )
    source_params = get_qparams_from_node(source, "out")
    reader_params = get_qparams_from_node(reader, "inp")
    for source_value, reader_value in (
        (source_params.scale, reader_params.scale),
        (source_params.zero_point, reader_params.zero_point),
    ):
        torch.testing.assert_close(
            interpreter.env[source_value].flatten(),
            interpreter.env[reader_value].flatten(),
            atol=0,
            rtol=0,
        )
    _check_bias(interpreter, reader, model.linear.bias)


@pytest.mark.parametrize("shape", [(2,), (3, 2), (2, 3, 2)])
@pytest.mark.parametrize(
    "activation", [torch.nn.Identity, torch.nn.ReLU, torch.nn.Hardtanh]
)
def test_linear_preservation_and_int32_bias(linear, shape, activation):
    inputs = (torch.linspace(-2, 3, math.prod(shape)).reshape(shape),)
    interpreter = _quantize(torch.nn.Sequential(linear, activation()), inputs)
    (node,) = interpreter.module.graph.find_nodes(
        op="call_function", target=torch.ops.fused_quant.linear.default
    )
    weight = interpreter.env[get_arg(node, "weight")]
    weight_qparams = get_qparams_from_node(node, "weight")
    assert weight.dtype == torch.int8
    assert interpreter.env[weight_qparams.scale].shape == (3, 1)
    assert torch.count_nonzero(interpreter.env[weight_qparams.zero_point]) == 0
    _check_bias(interpreter, node, linear.bias)
    assert interpreter.env[node].shape == (*shape[:-1], 3)
    assert (get_qparams_from_node(node, "out") is None) == (
        activation is not torch.nn.Identity
    )


def test_linear_without_bias():
    interpreter = _quantize(torch.nn.Linear(2, 3, bias=False), (torch.ones(1, 2),))
    (node,) = interpreter.module.graph.find_nodes(
        op="call_function", target=torch.ops.fused_quant.linear.default
    )
    assert get_arg(node, "bias") is None
    assert get_qparams_from_node(node, "bias") is None


@pytest.mark.parametrize("out_features", [1, 3])
def test_scalar_linear_bias_stays_float(out_features):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer(
                "weight", torch.arange(out_features * 2).reshape(out_features, 2) * 0.05
            )
            self.register_buffer("bias", torch.tensor(0.125))

        def forward(self, x):
            return torch.nn.functional.linear(x, self.weight, self.bias)

    inputs = (torch.tensor([[1.0, -2.0], [0.5, 3.0]]),)
    session = export(
        Model(), example_inputs=[inputs], export_recipe=get_esp_fused_quant_recipe()
    )
    reference = session.get_exported_program()
    (node,) = reference.graph.find_nodes(
        op="call_function", target=torch.ops.fused_quant.linear.default
    )
    assert get_qparams_from_node(node, "bias") is None
    buffer = session.get_executorch_program_manager().buffer
    operators = deserialize_pte_binary(buffer).program.execution_plan[0].operators
    assert any(op.name == "aten::addmm" for op in operators)
    assert all(
        not op.name.startswith(("esp_nn::", "fused_quant::")) for op in operators
    )
    portable = pytest.importorskip("executorch.extension.pybindings.portable_lib")
    runtime = portable._load_for_executorch_from_buffer(buffer)
    torch.testing.assert_close(
        runtime.forward(inputs)[0], reference.module()(*inputs), atol=1e-6, rtol=1e-6
    )


@pytest.mark.parametrize("groups", [1, 4])
@pytest.mark.parametrize(
    "activation", [torch.nn.Identity, torch.nn.ReLU, torch.nn.Hardtanh]
)
def test_convolution_preservation_and_int32_bias(groups, activation):
    conv = torch.nn.Conv2d(4, 8, 3, groups=groups)
    inputs = (torch.linspace(-2, 3, 4 * 5 * 7).reshape(1, 4, 5, 7),)
    interpreter = _quantize(torch.nn.Sequential(conv, activation()), inputs)
    (node,) = interpreter.module.graph.find_nodes(
        op="call_function", target=torch.ops.fused_quant.convolution.default
    )
    weights = interpreter.env[get_arg(node, "weight")]
    params = get_qparams_from_node(node, "weight")
    assert weights.dtype == torch.int8
    assert interpreter.env[params.scale].shape == (8, 1, 1, 1)
    assert torch.count_nonzero(interpreter.env[params.zero_point]) == 0
    _check_bias(interpreter, node, conv.bias)


def test_runtime_linear_weights_stay_float():
    class Model(torch.nn.Module):
        def forward(self, x, weight):
            return torch.nn.functional.linear(x, weight)

    interpreter = _quantize(Model(), (torch.ones(2, 4), torch.ones(3, 4)))
    (node,) = interpreter.module.graph.find_nodes(
        op="call_function", target=torch.ops.aten.linear.default
    )
    weight = get_arg(node, "weight")
    assert weight.op == "placeholder"
    assert interpreter.env[weight].dtype == torch.float32
    torch.testing.assert_close(interpreter.env[node], torch.full((2, 3), 4.0))


@pytest.mark.parametrize("shared_weight", [False, True])
def test_shared_bias_has_independent_scales_and_preserves_float_user(
    linear, shared_weight
):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = linear
            self.second = copy.deepcopy(linear)
            self.second.bias = linear.bias
            if shared_weight:
                self.second.weight = linear.weight

        def forward(self, x, y):
            return self.first(x), self.second(y), self.first.bias

    x = torch.tensor([[-2.0, 3.0]])
    interpreter = _quantize(Model().eval(), (x, x * 8))
    nodes = list(
        interpreter.module.graph.find_nodes(
            op="call_function", target=torch.ops.fused_quant.linear.default
        )
    )
    assert len(nodes) == 2
    for node in nodes:
        _check_bias(interpreter, node, linear.bias)
    assert get_arg(nodes[0], "bias") is not get_arg(nodes[1], "bias")
    scales = [interpreter.env[get_qparams_from_node(n, "bias").scale] for n in nodes]
    torch.testing.assert_close(scales[1], scales[0] * 8, atol=0, rtol=0)
    assert not list(
        interpreter.module.graph.find_nodes(
            op="call_function", target=torch.ops.aten.clone.default
        )
    )
    output = next(n for n in interpreter.module.graph.nodes if n.op == "output")
    torch.testing.assert_close(interpreter.env[output][2], linear.bias, atol=0, rtol=0)


def test_shared_runtime_bias_stays_float(linear):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = linear.weight

        def forward(self, x, y, bias):
            return (
                torch.nn.functional.linear(x, self.weight, bias),
                torch.nn.functional.linear(y, self.weight, bias),
                bias,
            )

    x = torch.tensor([[-2.0, 3.0]])
    interpreter = _quantize(Model().eval(), (x, x * 8, linear.bias.detach()))
    nodes = list(
        interpreter.module.graph.find_nodes(
            op="call_function", target=torch.ops.fused_quant.linear.default
        )
    )
    assert len(nodes) == 2
    for node in nodes:
        bias = get_arg(node, "bias")
        assert bias.op == "placeholder"
        assert interpreter.env[bias].dtype == torch.float32
        assert get_qparams_from_node(node, "bias") is None
    assert get_arg(nodes[0], "bias") is get_arg(nodes[1], "bias")
    assert not list(
        interpreter.module.graph.find_nodes(
            op="call_function", target=torch.ops.aten.clone.default
        )
    )


def test_bias_int32_boundaries(linear):
    with torch.no_grad():
        linear.weight.zero_()
        linear.bias.copy_(torch.tensor([127.0, 128.0, -128.0]))
    interpreter = _quantize(linear, (torch.zeros(1, 2),))
    (node,) = interpreter.module.graph.find_nodes(
        op="call_function", target=torch.ops.fused_quant.linear.default
    )
    torch.testing.assert_close(
        interpreter.env[get_arg(node, "bias")],
        torch.tensor([2130706432, 2147483520, -2147483648], dtype=torch.int32),
        atol=0,
        rtol=0,
    )


def test_bias_rounding_is_visible_in_fused_reference(linear):
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[1.0, 0.0]]).expand(3, -1))
        linear.bias.fill_(0.1)
    inputs = (torch.tensor([[0.0, 100000.0], [0.0, -100000.0]]),)
    interpreter = _quantize(linear, inputs)
    torch.testing.assert_close(linear(*inputs), torch.full((2, 3), 0.1), atol=0, rtol=0)
    torch.testing.assert_close(
        interpreter.module(*inputs), torch.zeros(2, 3), atol=0, rtol=0
    )


def test_bias_annotation_preserves_other_quantizers(linear):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = linear

        def forward(self, x):
            return self.linear(x), self.linear.bias

    module = torch.export.export(Model().eval(), (torch.ones(1, 2),)).module()
    (node,) = module.graph.find_nodes(
        op="call_function", target=torch.ops.aten.linear.default
    )
    annotation = QuantizationAnnotation(_annotated=True)
    node.meta[Q_ANNOTATION_KEY] = annotation
    bias = get_arg(node, "bias")
    get_esp_fused_quant_quantizer().annotate(module)
    assert node.meta[Q_ANNOTATION_KEY] is annotation
    assert not annotation.input_qspec_map
    assert get_arg(node, "bias") is bias
    assert not list(
        module.graph.find_nodes(op="call_function", target=torch.ops.aten.clone.default)
    )


@pytest.mark.parametrize("outputs,groups", [(3, 1), (2, 2), (6, 2)])
def test_convolution_int32_bias(outputs, groups):
    model = torch.nn.Conv2d(2, outputs, 1, groups=groups)
    interpreter = _quantize(model, (torch.ones(1, 2, 2, 2),))
    (node,) = interpreter.module.graph.find_nodes(
        op="call_function", target=torch.ops.fused_quant.convolution.default
    )
    _check_bias(interpreter, node, model.bias)
