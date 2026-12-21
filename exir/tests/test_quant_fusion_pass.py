# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import copy
import unittest

import torch
from executorch import exir
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import XNNPACKQuantizer
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer_utils import (
    QuantizationConfig,
)
from executorch.exir import EdgeCompileConfig, to_edge
from executorch.exir.passes.constant_prop_pass import constant_prop_pass
from executorch.exir.passes.quant_fusion_pass import (
    _get_node_value_dict,
    quant_fusion_and_const_prop_pass,
    QuantFusionPass,
)
from executorch.exir.tests.common import register_additional_test_aten_ops
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.export import export
from torch.nn import functional as F

from torch.testing import FileCheck
from torchao.quantization.granularity import PerAxis, PerGroup
from torchao.quantization.pt2e import MinMaxObserver
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
from torchao.quantization.pt2e.quantizer import QuantizationSpec, Quantizer
from torchao.quantization.pt2e.quantizer.embedding_quantizer import EmbeddingQuantizer
from torchao.quantization.quant_api import IntxWeightOnlyConfig, MappingType, quantize_
from torchao.quantization.utils import compute_error


def _quantize(
    m: torch.nn.Module,
    example_inputs: tuple[torch.Tensor, ...],
    quantizer: Quantizer,
    fold_quantize: bool = True,
) -> torch.fx.GraphModule:
    m = export(m, example_inputs, strict=True).module()
    m = prepare_pt2e(m, quantizer)  # pyre-fixme[6]
    m(*example_inputs)
    return convert_pt2e(m, fold_quantize=fold_quantize)


def _uint8_per_tensor_quantizer() -> XNNPACKQuantizer:
    # The quantized op fusion patterns match uint8 activations.
    act = QuantizationSpec(
        dtype=torch.uint8,
        quant_min=0,
        quant_max=255,
        qscheme=torch.per_tensor_affine,
        is_dynamic=False,
        observer_or_fake_quant_ctr=MinMaxObserver,
    )
    return XNNPACKQuantizer().set_global(
        QuantizationConfig(act, act, weight=None, bias=None, is_qat=False)
    )


class TestQuantFusionPass(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        register_additional_test_aten_ops()

    def test_add(self) -> None:
        class M(torch.nn.Module):
            def forward(self, x, y):
                # edge case, doesn't work yet, but we can add a fusion
                # pattern to enable it if needed
                # return x + x
                return x + y

        example_inputs = (torch.randn(1, 5), torch.randn(1, 5))
        m = _quantize(M().eval(), example_inputs, _uint8_per_tensor_quantizer())
        config = EdgeCompileConfig(_check_ir_validity=False)
        m = to_edge(export(m, example_inputs, strict=True), compile_config=config)
        # QuantFusionPass should be part of to_executorch() config, separating it out so that we can check the graph.
        m = m.transform([QuantFusionPass(_fix_node_meta_val=True)])
        # check that we are using functional variant of q/dq/add
        FileCheck().check(
            "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default"
        ).check(
            "executorch_exir_dialects_edge__ops_quantized_decomposed_add_default"
        ).check(
            "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default"
        ).run(
            m.exported_program().graph_module.code
        )
        m = m.to_executorch()
        # check that we are using out variant of q/dq/add
        FileCheck().check("torch.ops.quantized_decomposed.add.out").run(
            m.exported_program().graph_module.code
        )

    def test_reshape(self) -> None:
        class M(torch.nn.Module):
            def forward(self, x, y):
                x = x + y
                x = x.reshape(1, x.numel())
                return x

        example_inputs = (torch.randn(3, 5), torch.randn(3, 5))
        m = _quantize(M().eval(), example_inputs, _uint8_per_tensor_quantizer())
        config = EdgeCompileConfig(_check_ir_validity=False)
        m = to_edge(export(m, example_inputs, strict=True), compile_config=config)
        # QuantFusionPass should be part of to_executorch() config, separating it out so that we can check the graph.
        m = m.transform([QuantFusionPass(_fix_node_meta_val=True)])
        # check that the q/dq around add is fused into the functional quantized add
        # (only the two input quants come before it), followed by view_copy and a
        # single dequant after it. The reshape keeps its own dq/q: QuantFusionPass
        # has no view_copy pattern.
        FileCheck().check_count(
            "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default",
            2,
            exactly=True,
        ).check(
            "executorch_exir_dialects_edge__ops_quantized_decomposed_add_default"
        ).check(
            "executorch_exir_dialects_edge__ops_aten_view_copy_default"
        ).check_count(
            "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default",
            1,
            exactly=True,
        ).run(
            m.exported_program().graph_module.code
        )

        m = m.to_executorch(exir.ExecutorchBackendConfig(remove_view_copy=False))
        # check that we are using out variant of q/dq/add
        FileCheck().check("torch.ops.quantized_decomposed.add.out").check(
            "torch.ops.aten.view_copy.out"
        ).run(m.exported_program().graph_module.code)

    def test_slice(self) -> None:
        """We don't proactively quantize slice today, but we'll fuse the dq-slice-q

        pattern into a int8 slice operator, we can revist this later to
        see if proactively quantize slice is needed or not
        """

        class M(torch.nn.Module):
            def forward(self, x, y):
                x = x + y
                x = x[1:]
                y = y[1:]
                x = x + y
                return x

        example_inputs = (torch.randn(3, 5), torch.randn(3, 5))
        m = _quantize(M().eval(), example_inputs, _uint8_per_tensor_quantizer())
        config = EdgeCompileConfig(_check_ir_validity=False)
        m = to_edge(export(m, example_inputs, strict=True), compile_config=config)
        # QuantFusionPass should be part of to_executorch() config, separating it out so that we can check the graph.
        m = m.transform([QuantFusionPass(_fix_node_meta_val=True)])
        # check that we are using functional variant of q/dq/add/slice
        # make sure we only have one quant and one dequant since the q/dq around slice
        # should be fused
        FileCheck().check_count(
            "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default",
            2,
            exactly=True,
        ).check("executorch_exir_dialects_edge__ops_aten_slice_copy_Tensor").check(
            "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default"
        ).check(
            "executorch_exir_dialects_edge__ops_aten_slice_copy_Tensor"
        ).check(
            "executorch_exir_dialects_edge__ops_quantized_decomposed_add_default"
        ).check(
            "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default"
        ).run(
            m.exported_program().graph_module.code
        )

        m = m.to_executorch()
        # check that we are using out variant of add and slice_copy
        FileCheck().check("torch.ops.quantized_decomposed.add.out").check(
            "torch.ops.aten.slice_copy.Tensor_out"
        ).run(m.exported_program().graph_module.code)

    def test_cat(self) -> None:
        class M(torch.nn.Module):
            def forward(self, x, y):
                x = torch.cat([x, x], dim=0)
                return x

        example_inputs = (torch.randn(3, 5), torch.randn(3, 5))
        m = _quantize(M().eval(), example_inputs, _uint8_per_tensor_quantizer())
        config = EdgeCompileConfig(_check_ir_validity=False)
        m = to_edge(export(m, example_inputs, strict=True), compile_config=config)
        # QuantFusionPass should be part of to_executorch() config, separating it out so that we can check the graph.
        m = m.transform([QuantFusionPass()])
        # check that we are using functional variant of q/dq/cat
        FileCheck().check_count(
            "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default",
            1,
            exactly=True,
        ).check("executorch_exir_dialects_edge__ops_aten_cat_default").check_count(
            "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default",
            1,
            exactly=True,
        ).run(
            m.exported_program().graph_module.code
        )

        m = m.to_executorch()
        # Note: quantized add is not fused since the qparams are the same and current subgraph_rewriter
        # doesn't work for the case when single graph node map to two different pattern node
        # one work around would be to add new patterns for the case when qparams are the same
        # for quantized add pattern, but this may not be needed in real use case, we can
        # add this workaround if needed in another diff
        FileCheck().check_count(
            "torch.ops.quantized_decomposed.quantize_per_tensor.out", 1, exactly=True
        ).check("torch.ops.aten.cat.out").check_count(
            "torch.ops.quantized_decomposed.dequantize_per_tensor.out", 1, exactly=True
        ).run(
            m.exported_program().graph_module.code
        )

    def test_embedding_byte(self) -> None:
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = torch.nn.Embedding(num_embeddings=10, embedding_dim=12)

            def forward(self, indices):
                return self.emb(indices)

        m = M().eval()
        indices = torch.tensor(
            [
                9,
                6,
                5,
                7,
                8,
                8,
                9,
                2,
                8,
                6,
                6,
                9,
                1,
                6,
                8,
                8,
                3,
                2,
                3,
                6,
                3,
                6,
                5,
                7,
                0,
                8,
                4,
                6,
                5,
                8,
                2,
                3,
            ]
        )
        example_inputs = (indices,)
        m = _quantize(m, example_inputs, EmbeddingQuantizer(), fold_quantize=False)
        compile_config = EdgeCompileConfig(
            _check_ir_validity=False,
        )
        m = to_edge(
            export(m, example_inputs, strict=True), compile_config=compile_config
        )
        # QuantFusionPass should be part of to_executorch() config, separating it out so that we can check the graph.
        m = m.transform([QuantFusionPass(_fix_node_meta_val=True)])
        # check that we are using functional variant of q/dq/cat
        FileCheck().check(
            "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_channel_default",
        ).check(
            "executorch_exir_dialects_edge__ops_quantized_decomposed_embedding_byte_default"
        ).run(
            m.exported_program().graph_module.code
        )

        # TODO: enable after the out variants of quantize_per_channel is supported
        # m = m.to_executorch()
        # FileCheck().check(
        #     "executorch_exir_dialects_edge__ops_quantized_decomposed.quantize_per_channel.out",
        # ).check("executorch_exir_dialects_edge__ops_quantized_decomposed.embedding_byte.out"
        # ).run(
        #     m.dump_graph_module().code
        # )

    def test_embedding_byte_functional(self) -> None:
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.rand((3, 2))

            def forward(self, indices):
                return F.embedding(indices, self.weight)

        m = M().eval()
        indices = torch.tensor(
            [
                0,
            ]
        )
        example_inputs = (indices,)
        m = _quantize(m, example_inputs, EmbeddingQuantizer(), fold_quantize=False)
        compile_config = EdgeCompileConfig(
            _check_ir_validity=False,
        )
        m = to_edge(
            export(m, example_inputs, strict=True), compile_config=compile_config
        )
        # QuantFusionPass should be part of to_executorch() config, separating it out so that we can check the graph.
        m = m.transform([QuantFusionPass(_fix_node_meta_val=True)])
        # check that we are using functional variant of q/dq/cat
        FileCheck().check(
            "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_channel_default",
        ).check(
            "executorch_exir_dialects_edge__ops_quantized_decomposed_embedding_byte_default"
        ).run(
            m.exported_program().graph_module.code
        )

        # TODO: enable after the out variants of quantize_per_channel is supported
        # m = m.to_executorch()
        # FileCheck().check(
        #     "executorch_exir_dialects_edge__ops_quantized_decomposed.quantize_per_channel.out",
        # ).check("executorch_exir_dialects_edge__ops_quantized_decomposed.embedding_byte.out"
        # ).run(
        #     m.dump_graph_module().code
        # )

    def test_embedding_xbit_fake_dtype(self) -> None:
        # The variants without a dtype argument return the scales' dtype; their
        # fake kernels must report the same dtype, or export records the wrong one.
        indices = torch.tensor([1, 2, 3])
        for op, values_per_byte, quant_min, quant_max in (
            (torch.ops.quantized_decomposed.embedding_2bit.default, 4, -2, 1),
            (torch.ops.quantized_decomposed.embedding_4bit.default, 2, -8, 7),
        ):
            for scales_dtype in (torch.float16, torch.bfloat16, torch.float32):
                with self.subTest(op=str(op), scales_dtype=scales_dtype):
                    weight = torch.randint(
                        0, 256, (10, 32 // values_per_byte), dtype=torch.uint8
                    )
                    scales = torch.rand(10, dtype=scales_dtype) + 0.5
                    expected = op(weight, scales, None, quant_min, quant_max, indices)
                    with FakeTensorMode() as mode:
                        actual = op(
                            mode.from_tensor(weight),
                            mode.from_tensor(scales),
                            None,
                            quant_min,
                            quant_max,
                            mode.from_tensor(indices),
                        )
                    self.assertEqual(expected.dtype, scales_dtype)
                    self.assertEqual(actual.dtype, expected.dtype)
                    self.assertEqual(actual.shape, expected.shape)

    def test_embedding_torchao(self) -> None:
        for bit_width, use_dtype_variant, test_per_group, mapping_type in zip(
            [2, 4, 8],
            [True, False],
            [True, False],
            [MappingType.SYMMETRIC, MappingType.ASYMMETRIC],
        ):
            self._test_embedding_torchao(
                bit_width,
                use_dtype_variant,
                test_per_group,
                mapping_type,
                dtype=torch.float16,
            )

        # bfloat16 mirrors the float16 (dtype-variant) path across bit widths.
        for bit_width, test_per_group, mapping_type in zip(
            [2, 4, 8],
            [True, False, True],
            [
                MappingType.SYMMETRIC,
                MappingType.ASYMMETRIC,
                MappingType.SYMMETRIC,
            ],
        ):
            self._test_embedding_torchao(
                bit_width,
                use_dtype_variant=True,
                test_per_group=test_per_group,
                mapping_type=mapping_type,
                dtype=torch.bfloat16,
            )

    def _test_embedding_torchao(
        self,
        bit_width: int,
        use_dtype_variant: bool,
        test_per_group: bool,
        mapping_type: MappingType,
        dtype: torch.dtype,
    ) -> None:
        assert bit_width in [2, 4, 8]
        embedding_suffix = f"{bit_width}bit" if bit_width < 8 else "byte"
        if use_dtype_variant:
            embedding_suffix = f"{embedding_suffix}_dtype"

        indices = torch.tensor([1, 2, 3], dtype=torch.int64)
        model = torch.nn.Sequential(
            *[torch.nn.Embedding(10, 64), torch.nn.Linear(64, 8)]
        )
        example_inputs = (indices,)

        # torchao adds a dtype cast to match embeddings original weight type
        # this does not happen for float32 because it is the default dtype
        model = model.to(dtype) if use_dtype_variant else model

        # quantize the model
        granularity = PerGroup(32) if test_per_group else PerAxis(0)
        quantize_(
            model,
            IntxWeightOnlyConfig(
                weight_dtype=getattr(torch, f"int{bit_width}"),
                granularity=granularity,
                mapping_type=mapping_type,
            ),
            lambda m, fqn: isinstance(m, torch.nn.Embedding),
        )
        expected_outputs = model(*example_inputs)

        compile_config = EdgeCompileConfig(
            _check_ir_validity=False,
        )
        m = to_edge(
            export(model, example_inputs, strict=True), compile_config=compile_config
        )
        m_copy = copy.deepcopy(m)

        # Before pass, we see torchao dequantize and embedding ops
        FileCheck().check_count(
            "executorch_exir_dialects_edge__ops_torchao_dequantize_affine_default",
            1,
            exactly=True,
        ).check_count(
            "executorch_exir_dialects_edge__ops_aten_embedding_default",
            1,
            exactly=True,
        ).run(
            m.exported_program().graph_module.code
        )

        node_value_dict = _get_node_value_dict(m.exported_program())
        m = m.transform(
            [QuantFusionPass(_fix_node_meta_val=True, node_value_dict=node_value_dict)]
        )

        # After pass, we see packing op and quantized embedding op, but no torchao dequantize op
        FileCheck().check_count(
            "executorch_exir_dialects_edge__ops_quant_fusion__pack_embedding_weight_default",
            1 if bit_width < 8 else 0,
            exactly=True,
        ).check_count(
            f"executorch_exir_dialects_edge__ops_quantized_decomposed_embedding_{embedding_suffix}",
            1,
            exactly=True,
        ).check_not(
            "executorch_exir_dialects_edge__ops_torchao_dequantize_affine_default"
        ).run(
            m.exported_program().graph_module.code
        )

        constant_prop_pass(m.exported_program())

        found_embedding_node = False
        seeking_suffix = embedding_suffix.replace("_", ".")
        seeking = f"quantized_decomposed::embedding_{seeking_suffix}"
        for node in m.exported_program().graph.nodes:
            if node.op == "call_function" and node.target.name() == seeking:
                found_embedding_node = True
                if mapping_type == MappingType.SYMMETRIC:
                    assert (
                        node.args[2] is None
                    ), f"Expected zero_point=None for symmetric quantization, but got {node.args[2]}"
                else:
                    assert node.args[2] is not None
        assert (
            found_embedding_node
        ), f"Did not find embedding node with target {seeking}"

        # After constant prop, we see quantized embedding op, but no packing op
        FileCheck().check_count(
            f"executorch_exir_dialects_edge__ops_quantized_decomposed_embedding_{embedding_suffix}",
            1,
            exactly=True,
        ).check_not(
            "executorch_exir_dialects_edge__ops_quant_fusion__pack_embedding_weight_default",
        ).run(
            m.exported_program().graph_module.code
        )

        # Compare numerics
        actual_outputs = m.exported_program().module()(*example_inputs)
        sqnr = compute_error(expected_outputs, actual_outputs)
        self.assertTrue(sqnr >= 50, f"Got sqnr {sqnr}")

        # Can lower to executorch
        exec_prog = m.to_executorch()  # noqa

        # Alternative flow 2 using quant_fusion_pass on exported program
        quant_fusion_and_const_prop_pass(m_copy.exported_program())
        FileCheck().check_count(
            f"executorch_exir_dialects_edge__ops_quantized_decomposed_embedding_{embedding_suffix}",
            1,
            exactly=True,
        ).check_not(
            "executorch_exir_dialects_edge__ops_quant_fusion__pack_embedding_weight_default",
        ).run(
            m_copy.exported_program().graph_module.code
        )

        actual_outputs2 = m_copy.exported_program().module()(*example_inputs)
        sqnr = compute_error(expected_outputs, actual_outputs2)
        self.assertTrue(sqnr >= 50, f"Got sqnr {sqnr}")

        # Can lower to executorch
        exec_prog2 = m_copy.to_executorch()  # noqa
