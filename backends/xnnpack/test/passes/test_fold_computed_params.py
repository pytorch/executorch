# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from unittest import mock

import torch
import torch.nn.functional as F
from executorch.backends.xnnpack.partition.config.gemm_configs import (
    AddmmConfig,
    GEMMConfig,
)
from executorch.backends.xnnpack.partition.config.generic_node_configs import MulConfig
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    get_symmetric_quantization_config,
)
from executorch.backends.xnnpack.test.tester import (
    Quantize,
    Tester,
    ToEdgeTransformAndLower,
)
from executorch.extension.pybindings.portable_lib import (
    _load_for_executorch_from_buffer,
)
from torch.nn.utils.parametrizations import weight_norm

# A custom op whose kernel is only available at runtime.
torch.library.define("xnnpack_test::fake_only", "(Tensor x) -> Tensor")


@torch.library.register_fake("xnnpack_test::fake_only")
def _(x):
    return torch.empty_like(x)


class TestFoldComputedParams(unittest.TestCase):
    def setUp(self):
        torch._dynamo.reset()

    class WeightNormConv1d(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = weight_norm(
                torch.nn.Conv1d(8, 8, 5, padding=2, groups=2), dim=2
            )

        def forward(self, x):
            return self.conv(x)

    class ComputedLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(4, 8))
            self.bias = torch.nn.Parameter(torch.randn(4))

        def forward(self, x):
            return F.linear(x, self.weight * 2, self.bias + 1)

    class ComputedBiasLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(8, 4)

        def forward(self, x):
            return F.linear(x, self.linear.weight, self.linear.bias * 2)

    class InputScaledBiasAddmm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(8, 4))
            self.offset = torch.nn.Parameter(torch.randn(8, 4))
            self.bias = torch.nn.Parameter(torch.randn(4))

        def forward(self, x):
            return torch.addmm(self.bias * x.mean(), x, self.weight * 2 + self.offset)

    class CustomOpWeight(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(4, 8))

        def forward(self, x):
            return F.linear(x, torch.ops.xnnpack_test.fake_only(self.weight))

    class FoldedNameCollision(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(4, 8))
            # The name the folded weight would get by default.
            self.aten_mul_tensor_folded = torch.nn.Parameter(torch.randn(4))

        def forward(self, x):
            return F.linear(x, self.weight * 2, self.aten_mul_tensor_folded)

    class MatmulWeightConv1d(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(3, 3))

        def forward(self, x):
            return F.conv1d(x, (self.weight @ self.weight).reshape(3, 3, 1))

    class NestedGemmWeightConv1d(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Parameter(torch.randn(3, 3))
            self.b = torch.nn.Parameter(torch.randn(3, 3))

        def forward(self, x):
            return F.conv1d(x, (self.a @ self.b.flip([1])).reshape(3, 3, 1))

    class ScaledConv1d(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(4, 4, 3))

        def forward(self, x):
            return F.conv1d(x, self.weight * 2)

    class ScaledAddmm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(8, 4))
            self.bias = torch.nn.Parameter(torch.randn(4))

        def forward(self, x):
            return torch.addmm(self.bias + 1, x, self.weight * 2, alpha=2, beta=3)

    class SourceUsedElsewhere(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(4, 8))

        def forward(self, x):
            return F.linear(x, self.weight * 2), self.weight.sum()

    class SourceRetainedByGemm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(16))

        def forward(self, x):
            return F.linear(x, (self.weight * 2).unsqueeze(1), self.weight)

    class WeightComputationFeedsActivation(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(16, 16))

        def forward(self, x):
            w = self.weight * 2
            return w @ (w * 2) + x

    class LowRankWeight(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Parameter(torch.randn(16, 2))
            self.b = torch.nn.Parameter(torch.randn(2, 16))

        def forward(self, x):
            return F.linear(x, self.a @ self.b)

    class MutatedBufferSource(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("weight", torch.randn(4, 4, 3))

        def forward(self, x):
            y = F.conv1d(x, self.weight * 2)
            self.weight.copy_(x.mean() * torch.ones(4, 4, 3))
            return y

    class PackedLinears(torch.nn.Module):
        # Each linear takes one part of a packed weight and bias.
        def __init__(self, weight, bias, unpack):
            super().__init__()
            self.weight = torch.nn.Parameter(weight)
            self.bias = torch.nn.Parameter(bias)
            self.unpack = unpack

        def forward(self, *inputs):
            parts = zip(inputs, self.unpack(self.weight), self.unpack(self.bias))
            return tuple(F.linear(x, w, b) for x, w, b in parts)

    class PackedBiasLinears(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weights = torch.nn.ParameterList(
                torch.nn.Parameter(torch.randn(4, 8)) for _ in range(3)
            )
            self.bias = torch.nn.Parameter(torch.randn(12))

        def forward(self, x):
            biases = self.bias.chunk(3)
            return tuple(F.linear(x, w, b) for w, b in zip(self.weights, biases))

    class PackedBiasAddmms(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(8, 4))
            self.bias = torch.nn.Parameter(torch.randn(3, 4))

        def forward(self, x):
            return tuple(torch.addmm(b, x, self.weight) for b in self.bias.split(1))

    class ConcatenatedBiasLinears(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linears = torch.nn.ModuleList(torch.nn.Linear(8, 4) for _ in range(3))

        def forward(self, x):
            biases = torch.cat([linear.bias for linear in self.linears]).chunk(3)
            return tuple(
                F.linear(x, linear.weight, bias)
                for linear, bias in zip(self.linears, biases)
            )

    class Attention(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.mha = torch.nn.MultiheadAttention(8, 2, batch_first=True, **kwargs)

        def forward(self, query, key, value=None):
            value = key if value is None else value
            return self.mha(query, key, value, need_weights=False)[0]

    class PackedWeightPartUsedElsewhere(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(8, 8))

        def forward(self, x, y):
            w1, w2 = self.weight.split([4, 4])
            return F.linear(x, w1), F.linear(y, w2), w2.sum()

    class PackedWeightGemmFeedsOther(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(16, 8))

        def forward(self, x):
            w1, w2 = self.weight.split([8, 8])
            # cumsum stays on portable, so one partition would have a cycle.
            return F.linear(F.linear(x, w1).cumsum(1), w2)

    class PackedWeightLargerThanSource(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(4, 8))

        def forward(self, x):
            # Folding would give three constants, each the size of the param.
            return tuple(F.linear(x, w) for w in self.weight.repeat(3, 1).chunk(3))

    class PackedWeightHighRankBias(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(8, 8))
            self.bias1 = torch.nn.Parameter(torch.randn(4))
            self.bias2 = torch.nn.Parameter(torch.randn(4))

        def forward(self, x):
            w1, w2 = self.weight.split([4, 4])
            # The second bias is computed with 7 dims, more than XNNPACK supports.
            bias2 = (self.bias2.view(1, 1, 1, 1, 1, 1, 4) * 2).view(4)
            return F.linear(x, w1, self.bias1), F.linear(x, w2, bias2)

    class PackedWeightConv1ds(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(6, 3, 1))

        def forward(self, x, y):
            w1, w2 = self.weight.split([3, 3])
            return F.conv1d(x, w1), F.conv1d(y, w2)

    def _test_fully_delegated(self, module, inputs, folded=(), linear_weights=()):
        tester = (
            Tester(module.eval(), inputs)
            .export()
            .to_edge_transform_and_lower()
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .check_not(["executorch_exir_dialects_edge__ops_"])
        )
        if folded or linear_weights:
            # XNNPACK can also run the computation and take a dynamic weight.
            lowered = (
                tester.get_artifact().exported_program().graph_module.lowered_module_0
            )
            expected = [tensor.detach().numpy().tobytes() for tensor in folded]
            for weight in linear_weights:
                rows, cols = weight.shape
                expected.append(
                    weight.detach().numpy().tobytes()
                    + f"linear:{weight.dtype}:{rows}:{cols}".encode()
                )
            self.assertCountEqual(lowered.named_data_store_output.buffers, expected)
        tester.to_executorch().serialize().run_method_and_compare_outputs()

    def test_fp32_weight_norm_conv1d(self):
        self._test_fully_delegated(self.WeightNormConv1d(), (torch.randn(1, 8, 16),))

    def test_fp32_computed_linear_weight_and_bias(self):
        module = self.ComputedLinear()
        self._test_fully_delegated(
            module,
            (torch.randn(2, 8),),
            folded=(module.bias + 1,),
            linear_weights=(module.weight * 2,),
        )

    def test_fp32_packed_gemm_params(self):
        for name, unpack in (
            ("split", lambda t: t.split([4, 8])),
            ("chunk", lambda t: t.chunk(3)),
        ):
            with self.subTest(name):
                module = self.PackedLinears(torch.randn(12, 8), torch.randn(12), unpack)
                self._test_fully_delegated(
                    module,
                    tuple(torch.randn(2, 8) for _ in unpack(module.bias)),
                    folded=unpack(module.bias),
                    linear_weights=unpack(module.weight),
                )
        with self.subTest("packed_bias"):
            module = self.PackedBiasLinears()
            self._test_fully_delegated(
                module,
                (torch.randn(2, 8),),
                folded=module.bias.chunk(3),
                linear_weights=module.weights,
            )
        with self.subTest("packed_addmm_bias"):
            module = self.PackedBiasAddmms()
            self._test_fully_delegated(
                module,
                (torch.randn(2, 8),),
                folded=(module.weight, *module.bias.split(1)),
            )
        with self.subTest("concatenated_bias"):
            module = self.ConcatenatedBiasLinears()
            self._test_fully_delegated(
                module,
                (torch.randn(2, 8),),
                folded=[linear.bias for linear in module.linears],
                linear_weights=[linear.weight for linear in module.linears],
            )

    def test_fp32_multihead_attention_in_projection(self):
        query, memory = torch.randn(1, 5, 8), torch.randn(1, 7, 8)
        dynamic_shapes = {
            "dynamic_lengths": (
                {1: torch.export.Dim("length", min=2, max=16)},
                {1: torch.export.Dim("memory_length", min=2, max=16)},
            )
        }
        for name, module, inputs in (
            ("cross_attention", self.Attention(), (query, memory)),
            ("dynamic_lengths", self.Attention(), (query, memory)),
            ("separate_key_and_value", self.Attention(), (query, memory, memory * 2)),
            (
                "kdim_and_vdim",
                self.Attention(kdim=6, vdim=4),
                (query, torch.randn(1, 7, 6), torch.randn(1, 7, 4)),
            ),
            (
                "decoder_layer",
                torch.nn.TransformerDecoderLayer(
                    8, 2, dim_feedforward=16, dropout=0.0, batch_first=True
                ),
                (query, memory),
            ),
        ):
            with self.subTest(name):
                # in_proj_bias starts at zero, which would hide a part given to
                # the wrong linear.
                for param_name, param in module.named_parameters():
                    if param_name.endswith("in_proj_bias"):
                        torch.nn.init.normal_(param)
                (
                    Tester(module.eval(), inputs, dynamic_shapes.get(name))
                    .export()
                    .to_edge_transform_and_lower()
                    .check_not(
                        [
                            "executorch_exir_dialects_edge__ops_aten_linear_default",
                            "executorch_exir_dialects_edge__ops_aten_addmm_default",
                            "executorch_exir_dialects_edge__ops_aten_mm_default",
                            "executorch_exir_dialects_edge__ops_aten_split_with_sizes_copy_default",
                        ]
                    )
                    .to_executorch()
                    .serialize()
                    .run_method_and_compare_outputs()
                )

    def test_fp32_folded_name_does_not_replace_param(self):
        module = self.FoldedNameCollision()
        self._test_fully_delegated(
            module,
            (torch.randn(2, 8),),
            folded=(module.aten_mul_tensor_folded,),
            linear_weights=(module.weight * 2,),
        )

    def test_quantized_computed_linear_bias(self):
        for is_dynamic, atol in ((False, 1e-3), (True, 5e-2)):
            with self.subTest(is_dynamic=is_dynamic):
                (
                    Tester(self.ComputedBiasLinear().eval(), (torch.randn(2, 8),))
                    .quantize(
                        Quantize(
                            quantization_config=get_symmetric_quantization_config(
                                is_per_channel=True, is_dynamic=is_dynamic
                            )
                        )
                    )
                    .export()
                    .to_edge_transform_and_lower()
                    .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
                    .check_not(
                        [
                            "executorch_exir_dialects_edge__ops_aten_mul_Tensor",
                            "executorch_exir_dialects_edge__ops_aten_linear_default",
                        ]
                    )
                    .to_executorch()
                    .serialize()
                    .run_method_and_compare_outputs(atol=atol)
                )

    def test_quantized_packed_linear_params(self):
        for is_dynamic, atol in ((False, 1e-3), (True, 5e-2)):
            for module, inputs in (
                (self.PackedBiasLinears(), (torch.randn(2, 8),)),
                (
                    self.PackedLinears(
                        torch.randn(12, 8), torch.randn(12), lambda t: t.split([4, 8])
                    ),
                    (torch.randn(2, 8), torch.randn(2, 8)),
                ),
            ):
                with self.subTest(module=type(module).__name__, is_dynamic=is_dynamic):
                    (
                        Tester(module.eval(), inputs)
                        .quantize(
                            Quantize(
                                quantization_config=get_symmetric_quantization_config(
                                    is_per_channel=True, is_dynamic=is_dynamic
                                )
                            )
                        )
                        .export()
                        .to_edge_transform_and_lower()
                        .check_count(
                            {"torch.ops.higher_order.executorch_call_delegate": 1}
                        )
                        .check_not(
                            [
                                "executorch_exir_dialects_edge__ops_aten_split_with_sizes_copy_default",
                                "executorch_exir_dialects_edge__ops_aten_linear_default",
                                "executorch_exir_dialects_edge__ops_aten_addmm_default",
                            ]
                        )
                        .to_executorch()
                        .serialize()
                        .run_method_and_compare_outputs(atol=atol)
                    )

    def test_fp32_packed_weight_of_rejected_gemm_not_folded(self):
        # The first conv1d is rejected for its two dynamic dims, so the second
        # one, which takes the other part of the weight, is rejected with it.
        dims = {
            0: torch.export.Dim("batch", min=1, max=4),
            2: torch.export.Dim("length", min=4, max=16),
        }
        (
            Tester(
                self.PackedWeightConv1ds().eval(),
                (torch.randn(2, 3, 8), torch.randn(1, 3, 8)),
                dynamic_shapes=(dims, None),
            )
            .export()
            .to_edge_transform_and_lower()
            .check_count(
                {"executorch_exir_dialects_edge__ops_aten_convolution_default": 2}
            )
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )

    def test_fp32_gemm_delegated_without_its_group_fails_clearly(self):
        # With each GEMM checked on its own, the second conv1d is delegated with
        # the split, and the first one, rejected for its two dynamic dims, takes
        # the other part of the weight from the delegate.
        dims = {
            0: torch.export.Dim("batch", min=1, max=4),
            2: torch.export.Dim("length", min=4, max=16),
        }
        tester = Tester(
            self.PackedWeightConv1ds().eval(),
            (torch.randn(2, 3, 8), torch.randn(1, 3, 8)),
            dynamic_shapes=(dims, None),
        ).export()
        with mock.patch.object(
            GEMMConfig,
            "check_constraints",
            lambda config, node, ep: config._check_gemm(node, ep) is not None,
        ):
            with self.assertRaisesRegex(Exception, "FoldComputedParamsPass") as caught:
                tester.to_edge_transform_and_lower()
        self.assertIsInstance(caught.exception.__cause__, RuntimeError)
        self.assertRegex(
            str(caught.exception.__cause__),
            "more than one output.*delegated without the GEMMs",
        )

    def test_gemm_configs_do_not_override_check_constraints(self):
        # check_constraints checks the other GEMMs of a group only with
        # _check_gemm, so they would skip checks added in an override.
        pending, overriding = [GEMMConfig], []
        while pending:
            for config in pending.pop().__subclasses__():
                pending.append(config)
                if "check_constraints" in vars(config):
                    overriding.append(config.__name__)
        self.assertEqual(overriding, [])

    def test_fp32_computed_weight_of_rejected_gemm_not_folded(self):
        # Conv1d with two dynamic dims is rejected after its weight was checked,
        # while the matmul computing the weight is still delegated on its own.
        dims = {
            0: torch.export.Dim("batch", min=1, max=4),
            2: torch.export.Dim("length", min=4, max=16),
        }
        for module in (self.MatmulWeightConv1d(), self.NestedGemmWeightConv1d()):
            with self.subTest(module=type(module).__name__):
                (
                    Tester(
                        module.eval(), (torch.randn(2, 3, 8),), dynamic_shapes=(dims,)
                    )
                    .export()
                    .to_edge_transform_and_lower()
                    .check(
                        ["executorch_exir_dialects_edge__ops_aten_convolution_default"]
                    )
                    .to_executorch()
                    .serialize()
                    .run_method_and_compare_outputs()
                )

    def test_fp32_scaled_addmm_not_delegated(self):
        (
            Tester(self.ScaledAddmm().eval(), (torch.randn(2, 8),))
            .export()
            .to_edge_transform_and_lower()
            .check(["executorch_exir_dialects_edge__ops_aten_addmm_default"])
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )

    def test_fp32_weight_computed_by_prior_delegate_not_folded(self):
        (
            Tester(self.ScaledConv1d().eval(), (torch.randn(1, 4, 8),))
            .export()
            .to_edge_transform_and_lower(
                ToEdgeTransformAndLower(
                    [XnnpackPartitioner(configs=[MulConfig]), XnnpackPartitioner()]
                )
            )
            .check(["executorch_exir_dialects_edge__ops_aten_convolution_default"])
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )

    def test_fp32_gemm_rejected_by_prior_partitioner(self):
        # The first partitioner tags the weight computation while checking the
        # addmm, rejects the addmm for its bias and delegates the mul. The second
        # one takes the addmm with a dynamic weight.
        (
            Tester(self.InputScaledBiasAddmm().eval(), (torch.randn(2, 8),))
            .export()
            .to_edge_transform_and_lower(
                ToEdgeTransformAndLower(
                    [
                        XnnpackPartitioner(configs=[AddmmConfig, MulConfig]),
                        XnnpackPartitioner(
                            force_non_static_weights_for_f32_linear=True
                        ),
                    ]
                )
            )
            .check_not(["executorch_exir_dialects_edge__ops_aten_addmm_default"])
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )

    def test_fp32_custom_op_weight_not_folded(self):
        (
            Tester(self.CustomOpWeight().eval(), (torch.randn(2, 8),))
            .export()
            .to_edge_transform_and_lower()
            .check(["executorch_exir_dialects_edge__ops_aten_mm_default"])
        )

    def test_fp32_mutated_buffer_source_not_folded(self):
        # The program holds no initial data for a mutated buffer, so it isn't run.
        (
            Tester(self.MutatedBufferSource().eval(), (torch.randn(1, 4, 8),))
            .export()
            .to_edge_transform_and_lower()
            .check(["executorch_exir_dialects_edge__ops_aten_convolution_default"])
        )

    def test_fp32_computed_weight_not_folded(self):
        for module, inputs, gemm in (
            (self.SourceUsedElsewhere(), (torch.randn(2, 8),), "aten_mm_default"),
            (self.LowRankWeight(), (torch.randn(2, 16),), "aten_mm_default"),
            (self.SourceRetainedByGemm(), (torch.randn(2, 1),), "aten_addmm_default"),
            (
                self.WeightComputationFeedsActivation(),
                (torch.randn(16, 16),),
                "aten_mm_default",
            ),
            (
                self.PackedWeightPartUsedElsewhere(),
                (torch.randn(2, 8), torch.randn(2, 8)),
                "aten_mm_default",
            ),
            (
                self.PackedWeightGemmFeedsOther(),
                (torch.randn(2, 8),),
                "aten_mm_default",
            ),
            (
                self.PackedWeightLargerThanSource(),
                (torch.randn(2, 8),),
                "aten_mm_default",
            ),
            (
                self.PackedWeightHighRankBias(),
                (torch.randn(2, 8),),
                "aten_addmm_default",
            ),
        ):
            with self.subTest(module=type(module).__name__):
                (
                    Tester(module.eval(), inputs)
                    .export()
                    .to_edge_transform_and_lower()
                    .check([f"executorch_exir_dialects_edge__ops_{gemm}"])
                    .to_executorch()
                    .serialize()
                    .run_method_and_compare_outputs()
                )

    def test_fp32_externally_stored_weight_not_folded(self):
        module = self.WeightNormConv1d().eval()
        inputs = (torch.randn(1, 8, 16),)
        tester = Tester(module, inputs)
        for node in tester.export().get_artifact().graph.nodes:
            if node.op == "placeholder" and node.name.startswith("p_"):
                node.meta["custom"] = {"delegate_constant_tag": "weights.ptd"}
        program = (
            tester.to_edge_transform_and_lower()
            .check(["executorch_exir_dialects_edge__ops_aten_convolution_default"])
            .to_executorch()
            .get_artifact()
        )
        # The serialize stage would run the PTE without its data file.
        executorch_module = _load_for_executorch_from_buffer(
            program.buffer, bytes(program._tensor_data["weights.ptd"])
        )
        torch.testing.assert_close(
            executorch_module.run_method("forward", inputs)[0],
            module(*inputs),
            atol=1e-3,
            rtol=1e-3,
        )
