# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import math

import pytest
import torch
from executorch.backends.espressif import get_esp_fused_quant_recipe
from executorch.backends.espressif.test.tester import EspTester
from executorch.examples.models.mlperf_tiny.streaming_wakeword import StreamingWakeWord
from executorch.exir import ExecutorchBackendConfig
from executorch.exir._serialize._program import deserialize_pte_binary
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.passes.init_mutable_pass import InitializedMutableBufferPass
from executorch.exir.schema import ScalarType, Tensor
from executorch.export import export

_FQ = exir_ops.edge.fused_quant
_ESP = exir_ops.edge.esp_nn
_ATEN = exir_ops.edge.aten
_QD = exir_ops.edge.quantized_decomposed

ops_before_transforms = {
    _FQ.convolution.default: 8,
    _FQ.relu.default: 4,
    _FQ.linear.default: 1,
    _FQ._softmax.default: 1,
    _ATEN.cat.default: 4,
    _ATEN.slice_copy.Tensor: 4,
}

ops_after_transforms = {
    _ESP.quantized_depthwise_conv2d_int8.default: 4,
    _ESP.quantized_conv2d_int8.default: 4,
    _ESP.quantized_linear_int8.default: 1,
    _ESP.quantized_softmax_int8.default: 1,
    _ATEN.cat.default: 4,
    _ATEN.slice_copy.Tensor: 4,
    _ATEN.permute_copy.default: 4,
    _QD.quantize_per_tensor.default: 1,
    # Scores and the four histories exposed for per-frame validation.
    _QD.dequantize_per_tensor.default: 5,
}


class StreamingWakeWordWithState(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = StreamingWakeWord(apply_softmax=True).eval()

    def forward(self, frame):
        scores = self.model(frame)
        return scores, *(block.history.clone() for block in self.model.blocks)


@pytest.fixture
@torch.no_grad()
def streaming_case():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = StreamingWakeWordWithState().eval()
        generator = torch.Generator().manual_seed(1)
        calibration = [
            (torch.rand(StreamingWakeWord.FRAME_SHAPE, generator=generator) * 2 - 1,)
            for _ in range(64)
        ]
        generator = torch.Generator().manual_seed(2)
        frames = [
            (torch.rand(StreamingWakeWord.FRAME_SHAPE, generator=generator) * 2 - 1,)
            for _ in range(64)
        ]
    tester = EspTester(
        model,
        frames[0],
        calibration,
        executorch_backend_config=ExecutorchBackendConfig(
            passes=[InitializedMutableBufferPass(["history"])],
        ),
    )
    return tester, frames


@torch.no_grad()
def test_dialect_streaming_wakeword(streaming_case):
    tester, frames = streaming_case
    tester.test_dialect(
        ops_before_transforms, ops_after_transforms, inputs=frames, qtol=1
    )
    program = tester.get_artifact().exported_program()
    histories = [
        program.state_dict[f"model.{name}"] for name in StreamingWakeWord.HISTORY_NAMES
    ]
    assert all(value.dtype == torch.int8 for value in histories)
    output = next(node for node in program.graph.nodes if node.op == "output")
    for history, dequantize in zip(histories, output.args[0][-len(histories) :]):
        assert dequantize.target == _QD.dequantize_per_tensor.default
        assert torch.all(history == dequantize.args[2])
    assert sum(value.nbytes for value in histories) == 3536
    for node in program.graph.nodes:
        if node.target in (_ATEN.cat.default, _ATEN.slice_copy.Tensor):
            assert node.meta["val"].dtype == torch.int8

    tester.to_executorch().serialize()
    serialized = deserialize_pte_binary(tester.get_artifact()).program
    initialized = [
        value.val
        for value in serialized.execution_plan[0].values
        if isinstance(value.val, Tensor)
        and value.val.allocation_info is not None
        and value.val.data_buffer_idx > 0
    ]
    assert len(initialized) == len(histories)
    assert all(value.scalar_type == ScalarType.CHAR for value in initialized)
    assert sorted(tuple(value.sizes) for value in initialized) == sorted(
        tuple(value.shape) for value in histories
    )


@pytest.mark.parametrize("expose_histories", [False, True])
@torch.no_grad()
def test_public_recipe_streaming_wakeword(streaming_case, expose_histories):
    tester, _ = streaming_case
    model = tester.original_module if expose_histories else tester.original_module.model
    session = export(
        copy.deepcopy(model),
        example_inputs=[tester.example_inputs],
        export_recipe=get_esp_fused_quant_recipe(
            calibration_inputs_fn=lambda: tester.calibration_samples,
            target=tester.target,
            kernel_mode=tester.kernel_mode,
        ),
    )
    program = session.get_edge_program_manager().exported_program()
    prefix = "model." if expose_histories else ""
    histories = [
        program.state_dict[f"{prefix}{name}"]
        for name in StreamingWakeWord.HISTORY_NAMES
    ]
    assert all(history.dtype == torch.int8 for history in histories)
    if expose_histories:
        output = next(node for node in program.graph.nodes if node.op == "output")
        for history, dequantize in zip(histories, output.args[0][-len(histories) :]):
            assert (
                dequantize.target
                == torch.ops.quantized_decomposed.dequantize_per_tensor.out
            )
            assert torch.all(history == dequantize.args[2])

    quantize = [
        node
        for node in program.graph.nodes
        if node.target == torch.ops.quantized_decomposed.quantize_per_tensor.out
    ]
    dequantize = [
        node
        for node in program.graph.nodes
        if node.target == torch.ops.quantized_decomposed.dequantize_per_tensor.out
    ]
    assert len(quantize) == 1
    assert len(dequantize) == (5 if expose_histories else 1)
    assert quantize[0].args[0].name in program.graph_signature.user_inputs
    assert all(user.op == "output" for node in dequantize for user in node.users)

    serialized = deserialize_pte_binary(session.get_executorch_program_manager().buffer)
    initialized = [
        value.val
        for value in serialized.program.execution_plan[0].values
        if isinstance(value.val, Tensor)
        and value.val.allocation_info is not None
        and value.val.data_buffer_idx > 0
    ]
    assert len(initialized) == len(histories)
    assert all(value.scalar_type == ScalarType.CHAR for value in initialized)
    assert serialized.mutable_data is not None
    assert sorted(
        (
            tuple(value.sizes),
            serialized.mutable_data[value.data_buffer_idx].storage[
                : math.prod(value.sizes)
            ],
        )
        for value in initialized
    ) == sorted(
        (tuple(history.shape), history.numpy().tobytes()) for history in histories
    )


@torch.no_grad()
def test_streaming_wakeword_replay_and_independent_instances(streaming_case):
    tester, frames = streaming_case
    tester.export_fused_quant().to_edge().run_passes()
    program = tester.get_artifact().exported_program()
    first = copy.deepcopy(program).module()
    independent = copy.deepcopy(program).module()

    def run(module, inputs):
        return [tuple(value.clone() for value in module(*sample)) for sample in inputs]

    warmup = StreamingWakeWord.RECEPTIVE_FIELD - 1
    first_outputs = run(first, frames[:warmup])
    independent_outputs = run(independent, frames)
    first_outputs.extend(run(first, frames[warmup:]))
    torch.testing.assert_close(first_outputs, independent_outputs, atol=0, rtol=0)

    for name in StreamingWakeWord.HISTORY_NAMES:
        buffer_name = f"model.{name}"
        assert not torch.equal(
            first.get_buffer(buffer_name), program.state_dict[buffer_name]
        )


@torch.no_grad()
def test_implementation_streaming_wakeword(streaming_case, pytestconfig):
    tester, frames = streaming_case
    tester.test_implementation(
        pytestconfig.rootpath, inputs=frames, atol=1e-6, rtol=1e-5
    )
